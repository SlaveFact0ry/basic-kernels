"""Read-only check that the shared devices are free before a harness run (CONTEXT §1.7).

Usage: uv run python scripts/device_check.py BACKEND [BACKEND ...]
  BACKEND: cuda, vk (both run on the RTX 3090) or tt (the Tenstorrent p150a)

Prints one verdict line per backend, followed by its notes and limits.
Exit status: 0 when every requested backend is available, 1 otherwise.

To run a command on a device only when it is free, use scripts/with_device.py, which runs this check (check_backends)
and starts the command only when every named backend is available; the pytest session (tests/conftest.py) and
scripts/timer_check.py run the same check before their first runner starts.

The check only reads: `nvidia-smi` queries, /proc, /sys, device-node metadata, the
directory listing of the 1 GiB hugepage mount and the bytes of the Tenstorrent driver's
chip lock file. It never opens the Tenstorrent device, never takes, writes or maps the
lock, never resets a card, never stops a process and never starts GPU work.

Rules:
- RTX 3090: available for a correctness run only when every process on it is one of the display
  family (DISPLAY_FAMILY: Xorg, gnome-shell, rustdesk), whatever type `nvidia-smi` gives it
  (graphics-only G, compute C, or C+G); any other process on the card, or one whose name cannot
  be read, makes it busy. The processes are those `nvidia-smi -q -d PIDS` lists (with their
  type and memory) together with those `nvidia-smi --query-compute-apps` lists (gpu_processes);
  a process's name is the last component of the executable path `nvidia-smi` reports for it,
  compared with the names of DISPLAY_FAMILY exactly.
- p150a: busy when
  - the chip lock of the Tenstorrent user mode driver (UMD) names a live holder, of any
    user. The driver takes this lock, TT_UMD_LOCK.CHIP_IN_USE_0_PCIe in /dev/shm, for as
    long as a process has the card open and releases it when the card is closed; the file
    is world-readable and stays after the last process (the driver never removes it). It
    holds a process-shared robust pthread mutex (glibc, x86-64: 40 bytes, its futex word
    first: the holder's thread id, 0 when free, bit 30 set when a holder died holding it),
    then the driver's initialised flag and the holder's thread and process ids (56 bytes);
  - a process of this user has a TT device node open;
  - 1 GiB hugepages in use exceed the files in the hugepage mount, or any is reserved: the
    driver keeps one file there for the card's host memory (one page) after the last process
    ends, so those pages are counted as idle;
  and "cannot tell", which counts as busy, when the lock file is not 56 bytes, lacks the
  driver's initialised flag, names a holder thread that no longer exists, or records that
  its holder died holding it (the next process that opens the card recovers the lock; the
  check reports what it saw). No lock file means no process has opened the card since the
  machine started. The output states what is not visible without root: other users'
  device handles (their holder of the chip lock is visible).
"""

import argparse
import os
import stat
import struct
import subprocess
import sys
from dataclasses import dataclass, field

EXIT_AVAILABLE = 0
EXIT_NOT_AVAILABLE = 1

NVIDIA_SMI_TIMEOUT_S = 30

TT_DEVICE_DIR = "/dev/tenstorrent"
HUGEPAGE_1G_DIR = "/sys/kernel/mm/hugepages/hugepages-1048576kB"
HUGEPAGE_1G_MOUNT = "/dev/hugepages-1G"  # where the driver keeps its hugepage file
CHIP_LOCK = "/dev/shm/TT_UMD_LOCK.CHIP_IN_USE_0_PCIe"  # the driver's chip-in-use lock of PCIe device 0
PROC_DIR = "/proc"

# The chip lock file: UMD's robust mutex wrapper (a pthread_mutex_t, then uint64 initialised, pid_t owner_tid,
# pid_t owner_pid), little-endian.
LOCK_FILE_BYTES = 56
LOCK_INITIALISED = 0x5454554D444D5458  # "TTUMDMTX", the driver's flag of an initialised lock
FUTEX_TID_MASK = 0x3FFFFFFF
FUTEX_OWNER_DIED = 0x40000000

GPU_BACKENDS = ("cuda", "vk")
TT_BACKEND = "tt"
BACKENDS = (*GPU_BACKENDS, TT_BACKEND)


class CheckError(Exception):
    """A device state that could not be read; the device then counts as not available."""


@dataclass
class Verdict:
    available: bool
    reason: str
    notes: list[str] = field(default_factory=list)


# --- RTX 3090 (cuda, vk) -------------------------------------------------------------------


def run_nvidia_smi(*arguments: str) -> str:
    """Run one read-only nvidia-smi query and return its stdout."""
    command = ["nvidia-smi", *arguments]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_S, check=False
        )
    except FileNotFoundError as error:
        raise CheckError("nvidia-smi not found") from error
    except subprocess.TimeoutExpired as error:
        raise CheckError(f"nvidia-smi did not answer within {NVIDIA_SMI_TIMEOUT_S} s") from error
    if result.returncode != 0:
        lines = (result.stderr or result.stdout).strip().splitlines()
        detail = lines[0] if lines else "no output"
        raise CheckError(f"`{' '.join(command)}` failed (exit {result.returncode}): {detail}")
    return result.stdout


def query_gpu_names() -> list[str]:
    output = run_nvidia_smi("--query-gpu=name", "--format=csv,noheader")
    return [line.strip() for line in output.splitlines() if line.strip()]


# The display family (decided by the repository owner): the desktop's own processes on the RTX 3090, which a correctness
# run may share the card with, whatever type nvidia-smi gives them. Matched on the executable's name exactly
# (GpuProcess.name). Measurement mode has its own, narrower baseline (common/include/bk/power_state.h): Xorg and
# gnome-shell, graphics only.
DISPLAY_FAMILY = ("Xorg", "gnome-shell", "rustdesk")

# What nvidia-smi prints in place of a name it cannot give (its "N/A" and bracketed notes such as "[Not Found]").
UNREADABLE_NAMES = ("", "N/A")


@dataclass(frozen=True)
class GpuProcess:
    """A process on the RTX 3090 as nvidia-smi lists it. name: the last component of the executable path nvidia-smi
    reports ("" when it gives none: N/A or a bracketed note); kind: "G" (graphics only), "C" (compute) or "C+G", as
    nvidia-smi gives it; used_memory_mib: None when nvidia-smi gives no number."""

    pid: int
    name: str
    kind: str
    used_memory_mib: int | None

    def text(self) -> str:
        memory = "?" if self.used_memory_mib is None else str(self.used_memory_mib)
        return f"{self.name or '(name not readable)'} (pid {self.pid}, {self.kind}, {memory} MiB)"


def process_name(reported: str) -> str:
    """The executable's name in what nvidia-smi reports as a process's name (a path): its last component, or "" when
    nvidia-smi gives no name."""
    reported = reported.strip()
    if reported in UNREADABLE_NAMES or reported.startswith("["):
        return ""
    return os.path.basename(reported)


def _mib(text: str) -> int | None:
    number = text.strip().removesuffix("MiB").strip()
    return int(number) if number.isdigit() else None


def query_compute_processes() -> list[GpuProcess]:
    """Each process with a compute context (type C or C+G) on any NVIDIA GPU, from --query-compute-apps (its type
    there is "C": the query does not tell C from C+G)."""
    output = run_nvidia_smi(
        "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"
    )
    processes = []
    for line in output.splitlines():
        if not line.strip():
            continue
        # The process name sits between the first and the last field and may contain ", ".
        pid, _, rest = line.partition(", ")
        name, _, used_memory = rest.rpartition(", ")
        if not (pid.strip().isdigit() and used_memory):
            raise CheckError(f"unexpected nvidia-smi --query-compute-apps line: {line!r}")
        processes.append(GpuProcess(int(pid), process_name(name), "C", _mib(used_memory)))
    return processes


def query_listed_processes() -> list[GpuProcess]:
    """Each process `nvidia-smi -q -d PIDS` lists, of every type, with its type and memory."""
    output = run_nvidia_smi("-q", "-d", "PIDS")
    records: list[dict[str, str]] = []
    for line in output.splitlines():
        key, separator, value = line.partition(":")
        if not separator:
            continue
        key = key.strip()
        if key == "Process ID":
            records.append({})
        if records:
            records[-1][key] = value.strip()
    processes = []
    for record in records:
        pid = record.get("Process ID", "")
        if not pid.isdigit():
            raise CheckError(f"unexpected nvidia-smi -q -d PIDS process: {record!r}")
        processes.append(GpuProcess(int(pid), process_name(record.get("Name", "")), record.get("Type", "?"),
                                    _mib(record.get("Used GPU Memory", ""))))
    return processes


def gpu_processes() -> list[GpuProcess]:
    """What is on the RTX 3090: every process `nvidia-smi -q -d PIDS` lists, and any compute process that only
    --query-compute-apps lists, by pid. CheckError when either query fails. The verdict is check_nvidia_gpu's."""
    compute = query_compute_processes()  # first, as before -q: the order nvidia-smi is asked in stays the same
    listed = {process.pid: process for process in query_listed_processes()}
    for process in compute:
        if process.pid not in listed:
            listed[process.pid] = process
        elif not listed[process.pid].name and process.name:
            listed[process.pid] = GpuProcess(process.pid, process.name, listed[process.pid].kind,
                                             listed[process.pid].used_memory_mib)
    return list(listed.values())


def in_display_family(process: GpuProcess) -> bool:
    return process.name in DISPLAY_FAMILY


def check_nvidia_gpu() -> Verdict:
    try:
        gpu_names = query_gpu_names()
        if not gpu_names:
            return Verdict(False, "nvidia-smi lists no GPU")
        processes = gpu_processes()
    except CheckError as error:
        return Verdict(False, f"cannot read the GPU state: {error}")

    gpus = ", ".join(gpu_names)
    others = [process for process in processes if not in_display_family(process)]
    family = ", ".join(DISPLAY_FAMILY)
    if others:
        verdict = Verdict(False, f"busy: on {gpus}, outside the display family ({family}): "
                                 + "; ".join(process.text() for process in others))
    elif processes:
        verdict = Verdict(True, f"only display-family processes on {gpus}")
    else:
        verdict = Verdict(True, f"no process on {gpus}")
    verdict.notes.append("on the card: " + ("; ".join(process.text() for process in processes) or "nothing"))
    return verdict


# --- Tenstorrent p150a (tt) ----------------------------------------------------------------


def tt_device_nodes() -> list[str]:
    """Return the character device nodes directly under the TT device directory (lstat only)."""
    try:
        entries = list(os.scandir(TT_DEVICE_DIR))
    except FileNotFoundError:
        return []
    return sorted(
        entry.path for entry in entries if stat.S_ISCHR(entry.stat(follow_symlinks=False).st_mode)
    )


def read_text(path: str, default: str) -> str:
    try:
        with open(path, encoding="utf-8") as file:
            return file.read().strip()
    except OSError:
        return default


def processes_holding(device_nodes: list[str]) -> tuple[list[str], int]:
    """Find processes with an open file descriptor on one of the device nodes.

    Reads the /proc/<pid>/fd link targets only. Returns the holder descriptions and the
    number of processes whose descriptors could not be read (other users' processes).
    """
    targets = set(device_nodes)
    holders = []
    not_inspected = 0
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        fd_dir = os.path.join(entry.path, "fd")
        try:
            descriptors = os.listdir(fd_dir)
        except PermissionError:
            not_inspected += 1
            continue
        except (FileNotFoundError, ProcessLookupError):
            continue  # the process exited
        for descriptor in descriptors:
            try:
                target = os.readlink(os.path.join(fd_dir, descriptor))
            except OSError:
                continue  # the descriptor or the process went away
            if target in targets:
                command = read_text(os.path.join(entry.path, "comm"), "?")
                holders.append(f"pid {entry.name} ({command}) has {target} open")
                break
    return holders, not_inspected


def read_hugepage_counter(name: str) -> int:
    path = os.path.join(HUGEPAGE_1G_DIR, name)
    try:
        with open(path, encoding="ascii") as file:
            return int(file.read())
    except OSError as error:
        raise CheckError(f"{path}: {error.strerror}") from error
    except ValueError as error:
        raise CheckError(f"{path}: not an integer") from error


def hugepage_files() -> int:
    """The number of files in the 1 GiB hugepage mount (0 when it is not there)."""
    try:
        return sum(1 for entry in os.scandir(HUGEPAGE_1G_MOUNT) if entry.is_file(follow_symlinks=False))
    except FileNotFoundError:
        return 0
    except OSError as error:
        raise CheckError(f"{HUGEPAGE_1G_MOUNT}: {error.strerror}") from error


@dataclass
class ChipLock:
    """What the chip lock file says: state "absent", "free", "held" (by a live thread), or "unknown" (cannot tell:
    why); pid and tid of the holder recorded by the driver, and whether that process is this user's."""

    state: str
    why: str = ""
    pid: int = 0
    tid: int = 0
    this_user: bool = False

    def text(self) -> str:
        if self.state == "absent":
            return "no chip lock (no process has opened the card since the machine started)"
        if self.state == "free":
            return "chip lock free"
        if self.state == "held":
            owner = "this user" if self.this_user else "another user"
            return f"chip lock held by pid {self.pid} (thread {self.tid}, {owner})"
        return f"cannot tell from the chip lock: {self.why}"


def read_chip_lock() -> ChipLock:
    """The chip lock, read from the bytes of its file (opened read-only; never mapped, locked or written)."""
    try:
        with open(CHIP_LOCK, "rb") as file:
            data = file.read(LOCK_FILE_BYTES + 1)
    except FileNotFoundError:
        return ChipLock("absent")
    except OSError as error:
        return ChipLock("unknown", f"{CHIP_LOCK}: {error.strerror}")
    if len(data) != LOCK_FILE_BYTES:
        return ChipLock("unknown", f"{CHIP_LOCK} is {len(data)}{'+' if len(data) > LOCK_FILE_BYTES else ''} bytes, "
                                   f"not {LOCK_FILE_BYTES}")
    futex, initialised, owner_tid, owner_pid = (struct.unpack_from("<I", data, 0)[0],
                                                struct.unpack_from("<Q", data, 40)[0],
                                                *struct.unpack_from("<ii", data, 48))
    if initialised != LOCK_INITIALISED:
        return ChipLock("unknown", f"{CHIP_LOCK} lacks the driver's initialised flag")
    holder = futex & FUTEX_TID_MASK
    if futex & FUTEX_OWNER_DIED:
        return ChipLock("unknown", f"its holder (pid {owner_pid}, thread {owner_tid}) died holding it; the next "
                                   "process that opens the card recovers it")
    if holder == 0:
        return ChipLock("free")
    try:
        owner_uid = os.stat(os.path.join(PROC_DIR, str(holder))).st_uid
    except FileNotFoundError:
        return ChipLock("unknown", f"it names thread {holder} (pid {owner_pid}), which no longer exists")
    except OSError as error:
        return ChipLock("unknown", f"thread {holder} cannot be looked up: {error.strerror}")
    return ChipLock("held", pid=owner_pid, tid=holder, this_user=owner_uid == os.getuid())


def check_tt() -> Verdict:
    device_nodes = tt_device_nodes()
    holders, not_inspected = processes_holding(device_nodes)
    limits = [
        "limit: other users' processes cannot be inspected without root (their device handles are not visible; "
        f"their holder of the chip lock is); {not_inspected} process(es) could not be inspected"
    ]
    if not device_nodes:
        return Verdict(False, f"no Tenstorrent device node under {TT_DEVICE_DIR}", limits)

    try:
        total = read_hugepage_counter("nr_hugepages")
        in_use = total - read_hugepage_counter("free_hugepages")
        reserved = read_hugepage_counter("resv_hugepages")
        files = hugepage_files()
    except CheckError as error:
        return Verdict(False, f"cannot read the 1 GiB hugepage counters: {error}", limits)
    hugepages = (f"1 GiB hugepages in use: {in_use} of {total} ({files} held by the files in {HUGEPAGE_1G_MOUNT}), "
                 f"reserved: {reserved}")
    lock = read_chip_lock()

    nodes = ", ".join(device_nodes)
    if lock.state == "held":
        return Verdict(False, f"busy: {lock.text()}; {hugepages}", limits)
    if holders:
        return Verdict(False, "busy: " + "; ".join(holders) + f"; {lock.text()}; {hugepages}", limits)
    if in_use > files or reserved > 0:
        return Verdict(False, f"busy: {hugepages}; another process may hold {nodes}; {lock.text()}", limits)
    if lock.state == "unknown":
        return Verdict(False, f"busy: {lock.text()}; {hugepages}", limits)
    return Verdict(True, f"no process of this user has {nodes} open; {lock.text()}; {hugepages}", limits)


# --- Command line --------------------------------------------------------------------------


class ArgumentParser(argparse.ArgumentParser):
    """Usage errors also exit with EXIT_NOT_AVAILABLE: anything but 0 means "do not run"."""

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(EXIT_NOT_AVAILABLE, f"{self.prog}: error: {message}\n")


@dataclass
class Report:
    """The check of several backends: whether every one is available, and the lines main prints."""

    available: bool
    lines: list[str]


def check_backends(backends: list[str]) -> Report:
    """Check each backend (unique, in the given order; cuda and vk share the 3090, which is queried once)."""
    gpu_verdict = None
    available, lines = True, []
    for backend in dict.fromkeys(backends):
        if backend in GPU_BACKENDS:
            if gpu_verdict is None:
                gpu_verdict = check_nvidia_gpu()
            verdict = gpu_verdict
        elif backend == TT_BACKEND:
            verdict = check_tt()
        else:
            raise ValueError(f"unknown backend {backend!r} (known: {', '.join(BACKENDS)})")
        lines.append(f"{backend}: {'available' if verdict.available else 'NOT AVAILABLE'}: {verdict.reason}")
        lines += [f"{backend}:   {note}" for note in verdict.notes]
        available = available and verdict.available
    return Report(available, lines)


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Read-only check that the shared devices are free.")
    parser.add_argument(
        "backends", nargs="+", choices=BACKENDS, metavar="BACKEND", help="cuda, vk or tt"
    )
    arguments = parser.parse_args(argv)
    report = check_backends(arguments.backends)
    print("\n".join(report.lines))
    return EXIT_AVAILABLE if report.available else EXIT_NOT_AVAILABLE


if __name__ == "__main__":
    sys.exit(main())

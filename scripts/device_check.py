"""Read-only check that the shared devices are free before a harness run (CONTEXT §1.7).

Usage: uv run python scripts/device_check.py BACKEND [BACKEND ...]
  BACKEND: cuda, vk (both run on the RTX 3090) or tt (the Tenstorrent p150a)

Prints one verdict line per backend, followed by its notes and limits.
Exit status: 0 when every requested backend is available, 1 otherwise.

The check only reads: `nvidia-smi` queries, /proc, /sys, device-node metadata, the
directory listing of the 1 GiB hugepage mount and the bytes of the Tenstorrent driver's
chip lock file. It never opens the Tenstorrent device, never takes, writes or maps the
lock, never resets a card, never stops a process and never starts GPU work.

Rules:
- RTX 3090: busy when `nvidia-smi --query-compute-apps` lists a process, that is a process
  with a compute context (type C or C+G). Graphics-only processes (type G, such as the
  display server) are listed but not counted.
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


def query_compute_processes() -> list[str]:
    """Describe each process with a compute context (type C or C+G) on any NVIDIA GPU."""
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
        if not (pid and name and used_memory):
            raise CheckError(f"unexpected nvidia-smi --query-compute-apps line: {line!r}")
        processes.append(f"pid {pid} ({os.path.basename(name)}, {used_memory} MiB)")
    return processes


def query_graphics_only_processes() -> list[str]:
    """Describe each graphics-only process (type G) listed by `nvidia-smi -q -d PIDS`."""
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
    return [
        f"pid {record['Process ID']} ({os.path.basename(record.get('Name', '?'))})"
        for record in records
        if record.get("Type") == "G"
    ]


def check_nvidia_gpu() -> Verdict:
    try:
        gpu_names = query_gpu_names()
        if not gpu_names:
            return Verdict(False, "nvidia-smi lists no GPU")
        compute_processes = query_compute_processes()
    except CheckError as error:
        return Verdict(False, f"cannot read the GPU state: {error}")

    gpus = ", ".join(gpu_names)
    if compute_processes:
        listed = "; ".join(compute_processes)
        verdict = Verdict(False, f"busy: compute process on {gpus}: {listed}")
    else:
        verdict = Verdict(True, f"no compute process on {gpus}")

    try:
        graphics_processes = query_graphics_only_processes()
        listed = "; ".join(graphics_processes) if graphics_processes else "none"
        verdict.notes.append(f"graphics-only (type G) processes, not counted: {listed}")
    except CheckError as error:
        verdict.notes.append(f"graphics-only (type G) processes could not be listed: {error}")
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


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Read-only check that the shared devices are free.")
    parser.add_argument(
        "backends", nargs="+", choices=BACKENDS, metavar="BACKEND", help="cuda, vk or tt"
    )
    arguments = parser.parse_args(argv)

    gpu_verdict = None  # cuda and vk share the 3090: query it once
    all_available = True
    for backend in dict.fromkeys(arguments.backends):  # unique, in the given order
        if backend in GPU_BACKENDS:
            if gpu_verdict is None:
                gpu_verdict = check_nvidia_gpu()
            verdict = gpu_verdict
        else:
            verdict = check_tt()
        status = "available" if verdict.available else "NOT AVAILABLE"
        print(f"{backend}: {status}: {verdict.reason}")
        for note in verdict.notes:
            print(f"{backend}:   {note}")
        all_available = all_available and verdict.available
    return EXIT_AVAILABLE if all_available else EXIT_NOT_AVAILABLE


if __name__ == "__main__":
    sys.exit(main())

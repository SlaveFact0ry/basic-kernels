"""The verdicts of scripts/device_check.py on stand-ins. The RTX 3090's: nvidia-smi's answers given as text (what is on
the card: every process with its name, type and memory; the verdict of a correctness run: only the display family,
Xorg, gnome-shell and rustdesk, of any type, matched on the executable's name exactly). The p150a's: its paths (the
hugepage counters and mount, the driver's chip lock file, /proc) point into tmp_path, and the device node listing and
this user's handles are given.

The chip lock file is the user mode driver's robust mutex wrapper: a glibc x86-64 pthread_mutex_t (40 bytes, the
futex word first: the holder's thread id, 0 when free, bit 30 when a holder died holding it), the driver's initialised
flag (uint64) and the holder's thread and process ids (int32 each): 56 bytes. The stand-in files are read-only, so a
check that tried to open one for writing would fail here.
"""

import importlib.util
import os
import struct
from pathlib import Path

import pytest

DEVICE_CHECK = Path(__file__).resolve().parents[1] / "scripts" / "device_check.py"
INITIALISED = 0x5454554D444D5458
OWNER_DIED = 0x40000000


@pytest.fixture
def check(tmp_path, monkeypatch):
    """The device_check module on stand-ins: 4 hugepages, 1 file in the mount, a free chip lock; a function that
    writes the counters, files and lock as asked and returns the p150a verdict."""
    spec = importlib.util.spec_from_file_location("device_check_under_test", DEVICE_CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    counters, mount, proc = tmp_path / "counters", tmp_path / "hugepages-1G", tmp_path / "proc"
    for directory in (counters, mount, proc):
        directory.mkdir()
    monkeypatch.setattr(module, "HUGEPAGE_1G_DIR", str(counters))
    monkeypatch.setattr(module, "HUGEPAGE_1G_MOUNT", str(mount))
    monkeypatch.setattr(module, "CHIP_LOCK", str(tmp_path / "TT_UMD_LOCK.CHIP_IN_USE_0_PCIe"))
    monkeypatch.setattr(module, "PROC_DIR", str(proc))
    monkeypatch.setattr(module, "tt_device_nodes", lambda: ["/dev/tenstorrent/0"])
    monkeypatch.setattr(module, "processes_holding", lambda nodes: ([], 0))

    def verdict(in_use=1, files=1, reserved=0, lock=(0, 0, 0), flag=INITIALISED, size=None, alive=(), present=True):
        for name, value in (("nr_hugepages", 4), ("free_hugepages", 4 - in_use), ("resv_hugepages", reserved)):
            (counters / name).write_text(f"{value}\n")
        for i in range(files):
            (mount / f"file{i}").write_bytes(b"")
        for tid in alive:
            (proc / str(tid)).mkdir()
        path = Path(module.CHIP_LOCK)
        if present:
            futex, tid, pid = lock
            data = struct.pack("<I36x", futex) + struct.pack("<Qii", flag, tid, pid)
            path.write_bytes(data if size is None else (data + bytes(64))[:size])
            path.chmod(0o444)
        return module.check_tt()

    verdict.module = module
    return verdict


def test_a_free_lock_and_the_drivers_hugepage_file_are_available(check):
    verdict = check(in_use=1, files=1)
    assert verdict.available, verdict.reason
    assert "chip lock free" in verdict.reason and "1 GiB hugepages in use: 1 of 4 (1 held by the files" in verdict.reason


def test_no_lock_file_is_available(check):
    verdict = check(present=False)
    assert verdict.available, verdict.reason
    assert "no chip lock (no process has opened the card since the machine started)" in verdict.reason


def test_a_live_holder_is_busy(check):
    verdict = check(lock=(4242, 4242, 4240), alive=(4242,))
    assert not verdict.available
    assert verdict.reason.startswith("busy: chip lock held by pid 4240 (thread 4242, this user)"), verdict.reason


def test_a_live_holder_with_waiters_is_busy(check):
    verdict = check(lock=(0x80000000 | 4242, 4242, 4240), alive=(4242,))
    assert not verdict.available and "chip lock held by pid 4240" in verdict.reason, verdict.reason


def test_a_holder_thread_that_no_longer_exists_cannot_be_told(check):
    verdict = check(lock=(4242, 4242, 4240), alive=())
    assert not verdict.available
    assert "cannot tell from the chip lock: it names thread 4242 (pid 4240), which no longer exists" in verdict.reason


def test_a_holder_that_died_holding_the_lock_cannot_be_told(check):
    verdict = check(lock=(OWNER_DIED, 4242, 4240), alive=())
    assert not verdict.available
    assert "its holder (pid 4240, thread 4242) died holding it; the next process that opens the card recovers it" in (
        verdict.reason)


@pytest.mark.parametrize("size", [0, 40, 57])
def test_a_lock_file_of_another_size_cannot_be_told(check, size):
    verdict = check(size=size)
    assert not verdict.available and "cannot tell from the chip lock" in verdict.reason, verdict.reason
    assert "bytes, not 56" in verdict.reason, verdict.reason


def test_a_lock_without_the_drivers_flag_cannot_be_told(check):
    verdict = check(flag=0)
    assert not verdict.available and "lacks the driver's initialised flag" in verdict.reason, verdict.reason


@pytest.mark.parametrize("in_use, files, reserved", [(2, 1, 0), (1, 0, 0), (1, 1, 1)])
def test_hugepages_beyond_the_drivers_files_are_busy(check, in_use, files, reserved):
    verdict = check(in_use=in_use, files=files, reserved=reserved)
    assert not verdict.available
    assert verdict.reason.startswith(f"busy: 1 GiB hugepages in use: {in_use} of 4 ({files} held"), verdict.reason


def test_a_handle_of_this_user_is_busy(check, monkeypatch):
    monkeypatch.setattr(check.module, "processes_holding",
                        lambda nodes: (["pid 7 (bk_tt) has /dev/tenstorrent/0 open"], 0))
    verdict = check()
    assert not verdict.available
    assert verdict.reason.startswith("busy: pid 7 (bk_tt) has /dev/tenstorrent/0 open; chip lock free"), verdict.reason


def test_the_lock_file_is_only_read(check, tmp_path):
    """The stand-in is read-only (0444): a check that opened it for writing would fail and report so."""
    assert not check(lock=(4242, 4242, 4240), alive=(4242,)).available
    path = tmp_path / "TT_UMD_LOCK.CHIP_IN_USE_0_PCIe"
    before = (path.read_bytes(), os.stat(path).st_mtime_ns, os.stat(path).st_mode)
    assert check.module.read_chip_lock().state == "held"
    assert (path.read_bytes(), os.stat(path).st_mtime_ns, os.stat(path).st_mode) == before


# --- RTX 3090 ------------------------------------------------------------------------------------------------------

XORG = ("1374", "/usr/lib/xorg/Xorg", "G", "167")
GNOME_SHELL = ("1733", "/usr/bin/gnome-shell", "G", "9")


def smi_answers(processes):
    """nvidia-smi's three answers for processes (pid, reported name, type, MiB): --query-compute-apps lists those of
    type C or C+G, -q -d PIDS all of them."""
    compute = "".join(f"{pid}, {name}, {mib}\n" for pid, name, kind, mib in processes if "C" in kind)
    listed = "    Processes\n" + "".join(
        f"        GPU instance ID                   : N/A\n        Process ID                        : {pid}\n"
        f"            Type                          : {kind}\n            Name                          : {name}\n"
        f"            Used GPU Memory               : {mib} MiB\n" for pid, name, kind, mib in processes)
    return {"--query-gpu=name": "NVIDIA GeForce RTX 3090\n",
            "--query-compute-apps=pid,process_name,used_memory": compute, "-q": listed}


@pytest.fixture
def gpu(monkeypatch):
    """The device_check module with nvidia-smi answering for the processes given; a function that returns the 3090's
    verdict for them (failing: the query whose first argument it names exits 9)."""
    spec = importlib.util.spec_from_file_location("device_check_under_test", DEVICE_CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def verdict(*processes, failing=None):
        answers = smi_answers(processes)

        def run(*arguments):
            if arguments[0] == failing:
                raise module.CheckError(f"`nvidia-smi {' '.join(arguments)}` failed (exit 9): stand-in")
            return answers[arguments[0]]

        monkeypatch.setattr(module, "run_nvidia_smi", run)
        return module.check_nvidia_gpu()

    verdict.module = module
    return verdict


def test_the_display_family_is_the_owners_list(gpu):
    assert gpu.module.DISPLAY_FAMILY == ("Xorg", "gnome-shell", "rustdesk")


def test_the_desktop_alone_is_available_and_listed(gpu):
    verdict = gpu(XORG, GNOME_SHELL)
    assert verdict.available and verdict.reason == "only display-family processes on NVIDIA GeForce RTX 3090"
    assert verdict.notes == ["on the card: Xorg (pid 1374, G, 167 MiB); gnome-shell (pid 1733, G, 9 MiB)"]
    assert gpu().available and gpu().reason == "no process on NVIDIA GeForce RTX 3090"


@pytest.mark.parametrize("process", [("4242", "/usr/bin/rustdesk", "C", "260"), ("1374", "/usr/lib/xorg/Xorg", "C+G",
                                                                                    "167")],
                         ids=["rustdesk-compute", "xorg-compute-and-graphics"])
def test_a_display_family_process_of_any_type_is_available(gpu, process):
    verdict = gpu(GNOME_SHELL, process)
    assert verdict.available, verdict.reason


@pytest.mark.parametrize("process, shown", [
    (("4242", "/usr/bin/python3", "C", "1024"), "python3 (pid 4242, C, 1024 MiB)"),
    (("4243", "/opt/rd/rustdesk-helper", "C", "12"), "rustdesk-helper (pid 4243, C, 12 MiB)"),  # not "rustdesk"
    (("4244", "/usr/bin/Xorg2", "C", "12"), "Xorg2 (pid 4244, C, 12 MiB)"),
    (("4245", "/usr/lib/firefox/firefox", "G", "80"), "firefox (pid 4245, G, 80 MiB)"),  # graphics only, not family
    (("4246", "[Not Found]", "C", "64"), "(name not readable) (pid 4246, C, 64 MiB)"),
    (("4247", "N/A", "C", "64"), "(name not readable) (pid 4247, C, 64 MiB)"),
], ids=["another-program", "family-name-as-prefix", "family-name-extended", "graphics-of-another-program",
        "name-not-found", "name-not-available"])
def test_any_other_process_makes_the_card_busy(gpu, process, shown):
    """Matched on the executable's name exactly: a longer name that contains a family name is not one, and a name
    that cannot be read is no family name."""
    verdict = gpu(XORG, GNOME_SHELL, process)
    assert not verdict.available
    assert verdict.reason == ("busy: on NVIDIA GeForce RTX 3090, outside the display family (Xorg, gnome-shell, "
                              f"rustdesk): {shown}"), verdict.reason
    assert verdict.notes[0].startswith("on the card: Xorg (pid 1374, G, 167 MiB); gnome-shell (pid 1733, G, 9 MiB); ")


def test_a_compute_process_only_the_compute_query_lists_counts(gpu, monkeypatch):
    """gpu_processes takes both queries, by pid: a compute process that -q -d PIDS does not list still counts."""
    answers = smi_answers([XORG])
    answers["--query-compute-apps=pid,process_name,used_memory"] = "4242, /usr/bin/python3, 1024\n"
    monkeypatch.setattr(gpu.module, "run_nvidia_smi", lambda *arguments: answers[arguments[0]])
    processes = gpu.module.gpu_processes()
    assert [(process.pid, process.name, process.kind) for process in processes] == [(1374, "Xorg", "G"),
                                                                                    (4242, "python3", "C")]
    assert not gpu.module.check_nvidia_gpu().available


@pytest.mark.parametrize("failing", ["--query-gpu=name", "--query-compute-apps=pid,process_name,used_memory", "-q"])
def test_a_query_that_fails_makes_the_card_unavailable(gpu, failing):
    """Every query decides now (graphics-only processes count too): any of them failing means the state cannot be
    read, so the card is not available."""
    verdict = gpu(XORG, failing=failing)
    assert not verdict.available and verdict.reason.startswith("cannot read the GPU state: `nvidia-smi "), verdict


def test_check_backends_reports_every_backend_once(gpu, monkeypatch):
    """check_backends, the function scripts/with_device.py and scripts/timer_check.py call: one 3090 check for cuda
    and vk, tt's own, available only when every one is."""
    answers = smi_answers([XORG])
    calls = []
    monkeypatch.setattr(gpu.module, "run_nvidia_smi", lambda *arguments: calls.append(arguments[0]) or
                        answers[arguments[0]])
    monkeypatch.setattr(gpu.module, "check_tt", lambda: gpu.module.Verdict(False, "busy: chip lock held by pid 9"))
    report = gpu.module.check_backends(["cuda", "vk", "cuda", "tt"])
    assert not report.available and len(calls) == 3, calls
    assert report.lines == ["cuda: available: only display-family processes on NVIDIA GeForce RTX 3090",
                            "cuda:   on the card: Xorg (pid 1374, G, 167 MiB)",
                            "vk: available: only display-family processes on NVIDIA GeForce RTX 3090",
                            "vk:   on the card: Xorg (pid 1374, G, 167 MiB)",
                            "tt: NOT AVAILABLE: busy: chip lock held by pid 9"]
    assert gpu.module.check_backends(["vk"]).available

"""The p150a verdict of scripts/device_check.py on stand-in files: its paths (the hugepage counters and mount, the
driver's chip lock file, /proc) point into tmp_path, and the device node listing and this user's handles are given.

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

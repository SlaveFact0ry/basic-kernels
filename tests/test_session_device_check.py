"""The session's device check (tests/conftest.py, device_check and discover) stops a session whose device is not
available before any runner process starts, not even `list`: for each hardware backend, on stand-ins, never on a real
card's state.

Each session is `pytest --backends=<backend>` in a subprocess with stand-in runners (they log every call and do
nothing else) under --build-dir, no cases (so no dump check), and the card's state from stand-ins:
- cuda, vk: the stand-in nvidia-smi of tests/test_with_device.py first on PATH (the real scripts/device_check.py
  reads it): another program's compute process, or every query failing;
- tt: the real scripts/device_check.py run on stand-in files (its paths pointed into tmp_path by a wrapper script that
  the plugin below puts in place of the conftest's DEVICE_CHECK): the driver's chip lock held by a live thread, a
  handle of this user on the device node, or hugepage counters that cannot be read.
Two ways into the runners are taken, both before any runner starts: the collection of test_runner_case (its
parameters) and the fixture runner_lists behind `listed`, through tests/test_runner_iterations.py: the command that
ran on a busy card in S6 (`pytest --backends=vk tests/test_runner_iterations.py`). The controls: a free card, and for
the 3090 the display family on it as compute (rustdesk), start the runner's `list`.
"""

import os
import sys
from pathlib import Path

import pytest

from tests.test_runner_case import pytest_session
from tests.test_with_device import ANOTHER_PROGRAM, DESKTOP, write_nvidia_smi

REPOSITORY = Path(__file__).resolve().parents[1]

RUNNER = '''\
#!/bin/sh
echo "RUNNER $(basename "$0") $*" >> "$BK_STANDIN_LOG"
if [ "$1" = list ]; then echo "op00_saxpy passthrough passthrough fp32 det"; fi
exit 0
'''

# Puts the stand-in device check (its path in $BK_STANDIN_DEVICE_CHECK) in place of the conftest's DEVICE_CHECK.
PLUGIN = '''\
import os
from pathlib import Path


def pytest_sessionstart(session):
    for plugin in session.config.pluginmanager.get_plugins():
        if str(getattr(plugin, "__file__", "")).endswith(os.path.join("tests", "conftest.py")):
            plugin.DEVICE_CHECK = Path(os.environ["BK_STANDIN_DEVICE_CHECK"])
            return
    raise RuntimeError("tests/conftest.py is not loaded")
'''

# The real scripts/device_check.py with the p150a's paths in $BK_STANDIN_TT_ROOT, in the state $BK_STANDIN_TT:
# "free", "lock-held" (a live thread of this user holds the chip lock), "handle" (a process of this user has the
# device node open), "unreadable" (no hugepage counters).
TT_CHECK = '''\
import importlib.util, os, struct, sys
from pathlib import Path

with open(os.environ["BK_STANDIN_LOG"], "a") as log:
    log.write("device_check " + " ".join(sys.argv[1:]) + "\\n")
spec = importlib.util.spec_from_file_location("device_check", {real!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
root, state = Path(os.environ["BK_STANDIN_TT_ROOT"]), os.environ["BK_STANDIN_TT"]
counters, mount, proc = root / "counters", root / "mount", root / "proc"
for directory in (counters, mount, proc):
    directory.mkdir(parents=True, exist_ok=True)
if state != "unreadable":
    for name, value in (("nr_hugepages", 4), ("free_hugepages", 3), ("resv_hugepages", 0)):
        (counters / name).write_text(f"{{value}}\\n")
(mount / "file0").write_bytes(b"")
holder = os.getpid() if state == "lock-held" else 0
if holder:
    (proc / str(holder)).mkdir(exist_ok=True)
lock = root / "lock"
lock.write_bytes(struct.pack("<I36x", holder) + struct.pack("<Qii", 0x5454554D444D5458, holder, holder))
module.HUGEPAGE_1G_DIR, module.HUGEPAGE_1G_MOUNT, module.CHIP_LOCK, module.PROC_DIR = (str(counters), str(mount),
                                                                                        str(lock), str(proc))
module.tt_device_nodes = lambda: ["/dev/tenstorrent/0"]
module.processes_holding = lambda nodes: (["pid 777 (python3) has /dev/tenstorrent/0 open"] if state == "handle"
                                          else [], 0)
sys.exit(module.main(sys.argv[1:]))
'''

# The two ways into the runners: the collection of test_runner_case (only its runner tests, never this repository's
# session tests, so that a check that failed to stop cannot start sessions again), and `listed`.
ENTRIES = {"collection": ("tests/test_runner_case.py", "-k", "test_runner_case["),
           "listed": ("tests/test_runner_iterations.py",)}
STOPPED = "not every device is available; the session is stopped, no runner was started"


@pytest.fixture
def session(tmp_path):
    """run(backend, entry, card=None, tt="free") -> (completed process, log lines)."""
    build = tmp_path / "build" / "bin"
    build.mkdir(parents=True)
    for backend in ("cuda", "vk", "tt"):
        (build / f"bk_{backend}").write_text(RUNNER)
        (build / f"bk_{backend}").chmod(0o755)
    smi = write_nvidia_smi(tmp_path / "path")
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "standin_device_check.py").write_text(PLUGIN)
    tt_check = tmp_path / "tt_check.py"
    tt_check.write_text(TT_CHECK.format(real=str(REPOSITORY / "scripts" / "device_check.py")))
    state, log = tmp_path / "gpu-state", tmp_path / "calls.log"

    def run(backend, entry, card=DESKTOP, tt="free"):
        log.unlink(missing_ok=True)
        state.write_text("\n".join(card) + "\n")
        env = {"PATH": f"{smi.parent}{os.pathsep}{os.environ['PATH']}", "BK_STANDIN_LOG": str(log),
               "BK_STANDIN_GPU": str(state)}
        plugin = ()
        if backend == "tt":
            env.update(PYTHONPATH=os.pathsep.join(filter(None, [str(plugins), os.environ.get("PYTHONPATH")])),
                       BK_STANDIN_DEVICE_CHECK=str(tt_check), BK_STANDIN_TT_ROOT=str(tmp_path / "tt"),
                       BK_STANDIN_TT=tt)
            plugin = ("-p", "standin_device_check")
        done = pytest_session(*plugin, f"--backends={backend}", f"--build-dir={build.parent}",
                              f"--cases-dir={tmp_path / 'no-cases'}", f"--out-dir={tmp_path / 'out'}",
                              *ENTRIES[entry], env=env)
        return done, log.read_text().splitlines() if log.exists() else []

    return run


def runner_calls(calls):
    return [call for call in calls if call.startswith("RUNNER ")]


def assert_stopped(done, calls, reason):
    output = done.stdout + done.stderr
    assert done.returncode == 2, output
    assert runner_calls(calls) == [], calls
    assert STOPPED in output and reason in output and " passed" not in output, output


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("backend", ["cuda", "vk"])
def test_another_programs_process_on_the_3090_stops_the_session(session, backend, entry):
    done, calls = session(backend, entry, card=[*DESKTOP, ANOTHER_PROGRAM])
    assert_stopped(done, calls, f"{backend}: NOT AVAILABLE: busy: on NVIDIA GeForce RTX 3090, outside the display "
                                "family (Xorg, gnome-shell, rustdesk): python3 (pid 4242, C, 1024 MiB)")


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("backend", ["cuda", "vk"])
def test_a_3090_check_that_cannot_read_the_card_stops_the_session(session, backend, entry):
    done, calls = session(backend, entry, card=["fail"])
    assert_stopped(done, calls, f"{backend}: NOT AVAILABLE: cannot read the GPU state: `nvidia-smi --query-gpu=name")


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("state, reason", [
    ("lock-held", "tt: NOT AVAILABLE: busy: chip lock held by pid "),
    ("handle", "tt: NOT AVAILABLE: busy: pid 777 (python3) has /dev/tenstorrent/0 open"),
    ("unreadable", "tt: NOT AVAILABLE: cannot read the 1 GiB hugepage counters: "),
])
def test_a_p150a_that_is_not_available_stops_the_session(session, state, reason, entry):
    done, calls = session("tt", entry, tt=state)
    assert_stopped(done, calls, reason)
    assert calls[0] == "device_check tt", calls  # the stand-in check ran, with the session's backend


@pytest.mark.parametrize("backend, card", [("cuda", DESKTOP), ("vk", DESKTOP), ("tt", DESKTOP),
                                           ("vk", [DESKTOP[0], "4242|/usr/bin/rustdesk|C|260"])],
                         ids=["cuda-free", "vk-free", "tt-free", "vk-rustdesk-as-compute"])
def test_an_available_device_lets_the_runner_start(session, backend, card):
    """The controls: the check passes (its exit 0 line), then the runner's `list` is the first runner call."""
    done, calls = session(backend, "listed", card=card)
    assert f"scripts/device_check.py {backend}: exit 0" in done.stdout, done.stdout + done.stderr
    assert runner_calls(calls)[:1] == [f"RUNNER bk_{backend} list"], calls

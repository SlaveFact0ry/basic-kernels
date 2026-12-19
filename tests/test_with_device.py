"""scripts/with_device.py, the only way device commands are run: on stand-ins of nvidia-smi (first on PATH), never on
a real card's state.

The stand-in nvidia-smi (write_nvidia_smi) answers the three queries of scripts/device_check.py from a state file
($BK_STANDIN_GPU): one process per line, "pid|reported name|type|MiB"; a line "fail" makes every query exit 9;
"until N: pid|..." puts a process on the card for the first N checks only (a check is counted at its first query,
--query-gpu). Every call is logged to $BK_STANDIN_LOG.

- The command starts only when every named backend is available, by exec: its exit status is the wrapper's.
- A busy card (a compute process of another program), or a check that cannot read the card: the command is not
  started (a marker file it would create stays absent), exit 75, the check's lines on stderr.
- The display family of a correctness run (Xorg, gnome-shell, rustdesk, any type) is available.
- --wait: checks again every --poll seconds and starts the command once the card is free; gives up (75) when the
  wait has passed.
- Usage errors (no `--`, an empty command, an unknown backend) exit 64 before any check, printing the usage and the
  rule that the command goes after `--`; a command that cannot be started exits 127.
- Why the command goes after `--`: a pipeline around the wrapper loses its 75, so a command after `&&` runs; `&&`
  straight after the wrapper stops at 75; a command chained after it starts with no check of its own.
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
WITH_DEVICE = REPOSITORY / "scripts" / "with_device.py"

NVIDIA_SMI = '''\
#!{python}
import os, sys
from pathlib import Path

with open(os.environ["BK_STANDIN_LOG"], "a") as log:
    log.write("nvidia-smi " + " ".join(sys.argv[1:]) + "\\n")
state = Path(os.environ["BK_STANDIN_GPU"])
lines = state.read_text().splitlines() if state.exists() else []
if "fail" in lines:
    sys.exit("NVIDIA-SMI has failed (stand-in)")
counter = state.with_name(state.name + ".checks")
checks = int(counter.read_text()) if counter.exists() else 0
if sys.argv[1].startswith("--query-gpu"):
    checks += 1
    counter.write_text(str(checks))
    print("NVIDIA GeForce RTX 3090")
    sys.exit(0)
processes = []
for line in lines:
    until, separator, rest = line.partition(": ")
    if separator and until.startswith("until ") and checks > int(until.split()[1]):
        continue
    processes.append((rest if separator else line).split("|"))
if sys.argv[1].startswith("--query-compute-apps"):
    for pid, name, kind, mib in processes:
        if "C" in kind:
            print(f"{{pid}}, {{name}}, {{mib}}")
elif sys.argv[1] == "-q":
    print("    Processes")
    for pid, name, kind, mib in processes:
        print(f"        Process ID                        : {{pid}}")
        print(f"            Type                          : {{kind}}")
        print(f"            Name                          : {{name}}")
        print(f"            Used GPU Memory               : {{mib}} MiB")
'''

DESKTOP = ["1374|/usr/lib/xorg/Xorg|G|167", "1733|/usr/bin/gnome-shell|G|9"]
ANOTHER_PROGRAM = "4242|/usr/bin/python3|C|1024"


def write_nvidia_smi(directory):
    """The stand-in nvidia-smi in directory (put first on PATH)."""
    path = directory / "nvidia-smi"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(NVIDIA_SMI.format(python=sys.executable))
    path.chmod(0o755)
    return path


@pytest.fixture
def wrapper(tmp_path):
    """run(card, *arguments, shell=None) -> (completed process, log lines): with_device.py with the stand-in nvidia-smi
    first on PATH and card (lines of the state file) as the card's state; given shell, `sh -c shell` instead, in which
    "$1" "$2" start the wrapper."""
    smi = write_nvidia_smi(tmp_path / "path")
    state, log = tmp_path / "gpu-state", tmp_path / "calls.log"

    def run(card, *arguments, timeout=60, shell=None):
        state.write_text("\n".join(card) + "\n")
        for path in (log, state.with_name(state.name + ".checks")):
            path.unlink(missing_ok=True)
        command = ([sys.executable, str(WITH_DEVICE), *map(str, arguments)] if shell is None
                   else ["sh", "-c", shell, "sh", sys.executable, str(WITH_DEVICE)])
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, cwd=tmp_path,
                              env={**os.environ, "PATH": f"{smi.parent}{os.pathsep}{os.environ['PATH']}",
                                   "BK_STANDIN_GPU": str(state), "BK_STANDIN_LOG": str(log)})
        return done, log.read_text().splitlines() if log.exists() else []

    return run


def marker_command(marker, status=0):
    """A command that creates marker and exits with status: it ran exactly when marker exists."""
    return ["sh", "-c", f'touch "$1"; exit {status}', "sh", str(marker)]


def test_a_free_card_starts_the_command_and_its_status_is_the_wrappers(wrapper, tmp_path):
    done, calls = wrapper(DESKTOP, "cuda,vk", "--", *marker_command(tmp_path / "ran", status=3))
    assert done.returncode == 3 and (tmp_path / "ran").exists(), done.stderr
    assert done.stderr.splitlines()[:2] == [
        "with_device: cuda: available: only display-family processes on NVIDIA GeForce RTX 3090",
        "with_device: cuda:   on the card: Xorg (pid 1374, G, 167 MiB); gnome-shell (pid 1733, G, 9 MiB)"]
    assert len([call for call in calls if call.startswith("nvidia-smi --query-gpu")]) == 1  # one 3090 check


def test_a_busy_card_does_not_start_the_command(wrapper, tmp_path):
    done, _ = wrapper([*DESKTOP, ANOTHER_PROGRAM], "vk", "--", *marker_command(tmp_path / "ran"))
    assert done.returncode == 75 and not (tmp_path / "ran").exists(), done.stderr
    lines = done.stderr.splitlines()
    assert lines[0] == ("with_device: vk: NOT AVAILABLE: busy: on NVIDIA GeForce RTX 3090, outside the display family "
                        "(Xorg, gnome-shell, rustdesk): python3 (pid 4242, C, 1024 MiB)")
    assert lines[-1].startswith("with_device: not started: not every device of vk is available: sh -c")


def test_a_check_that_cannot_read_the_card_does_not_start_the_command(wrapper, tmp_path):
    done, _ = wrapper(["fail"], "cuda", "--", *marker_command(tmp_path / "ran"))
    assert done.returncode == 75 and not (tmp_path / "ran").exists(), done.stderr
    assert "cuda: NOT AVAILABLE: cannot read the GPU state: `nvidia-smi --query-gpu=name" in done.stderr


@pytest.mark.parametrize("process", ["4242|/usr/bin/rustdesk|C|260", "1374|/usr/lib/xorg/Xorg|C+G|167"],
                         ids=["rustdesk-compute", "xorg-compute"])
def test_the_display_family_of_any_type_lets_a_correctness_run_start(wrapper, tmp_path, process):
    done, _ = wrapper([DESKTOP[1], process], "vk", "--", *marker_command(tmp_path / "ran"))
    assert done.returncode == 0 and (tmp_path / "ran").exists(), done.stderr


def test_waiting_starts_the_command_once_the_card_is_free(wrapper, tmp_path):
    """Busy for the first two checks, then free: with --wait the third check passes and the command starts."""
    done, calls = wrapper([*DESKTOP, f"until 2: {ANOTHER_PROGRAM}"], "cuda", "--wait", "1", "--poll", "0.2", "--",
                          *marker_command(tmp_path / "ran"))
    assert done.returncode == 0 and (tmp_path / "ran").exists(), done.stderr
    assert len([call for call in calls if call.startswith("nvidia-smi --query-gpu")]) == 3, calls
    assert done.stderr.count("checking again in 0 s") == 2, done.stderr  # 0.2 s, shown rounded


def test_a_wait_that_runs_out_does_not_start_the_command(wrapper, tmp_path):
    done, calls = wrapper([*DESKTOP, ANOTHER_PROGRAM], "cuda", "--wait", "0.01", "--poll", "0.2", "--",
                          *marker_command(tmp_path / "ran"))
    assert done.returncode == 75 and not (tmp_path / "ran").exists(), done.stderr
    assert done.stderr.splitlines()[-1].startswith("with_device: not started after waiting 0.01 min: not every device")
    assert len([call for call in calls if call.startswith("nvidia-smi --query-gpu")]) >= 2, calls


@pytest.mark.parametrize("arguments, message", [
    (["cuda"], "no `--` before the command"),
    (["cuda", "--"], "the command after `--` is empty"),
    (["cuda,gpu", "--", "true"], "unknown backend 'gpu'"),
    (["cuda", "--wait", "-1", "--", "true"], "--wait must be 0 or more minutes"),
], ids=["no-separator", "empty-command", "unknown-backend", "negative-wait"])
def test_a_usage_error_checks_nothing_and_starts_nothing(wrapper, arguments, message):
    done, calls = wrapper(DESKTOP, *arguments)
    assert done.returncode == 64 and calls == [], done.stderr
    assert done.stderr.splitlines()[0].startswith("Usage: uv run python scripts/with_device.py BACKEND[,BACKEND...]")
    assert "\nThe command goes after `--`: it is the only command checked." in done.stderr, done.stderr
    assert done.stderr.splitlines()[-1].startswith(f"with_device.py: error: {message}"), done.stderr


def test_a_command_that_cannot_be_started_exits_127(wrapper, tmp_path):
    done, _ = wrapper(DESKTOP, "cuda", "--", str(tmp_path / "no-such-program"))
    assert done.returncode == 127 and "no-such-program could not be started" in done.stderr, done.stderr


def test_no_shell_reads_the_command(wrapper, tmp_path):
    """The command is executed as given: a shell's `&&`, `|` or `;` in it are arguments, not operators."""
    done, _ = wrapper(DESKTOP, "cuda", "--", "echo", "a", "&&", "touch", str(tmp_path / "ran"), "|", "head")
    assert done.returncode == 0 and done.stdout == f"a && touch {tmp_path / 'ran'} | head\n", done.stdout
    assert not (tmp_path / "ran").exists()


def test_only_the_command_after_the_separator_is_checked(wrapper, tmp_path):
    """Why the command goes after `--`. On a busy card a pipeline around the wrapper loses its 75 (the status is cat's)
    and the command after `&&` runs; `&&` straight after the wrapper stops at 75. On a card that is free at the check
    and that the wrapped command makes busy, the command chained after the wrapper starts all the same: the log has one
    check, the wrapper's."""
    busy = [*DESKTOP, ANOTHER_PROGRAM]
    piped, chained, later = (shlex.quote(str(tmp_path / name)) for name in ("piped", "chained", "later"))
    done, _ = wrapper(busy, shell=f'"$1" "$2" vk -- true | cat && touch {piped}')
    assert done.returncode == 0 and (tmp_path / "piped").exists(), done.stderr
    done, _ = wrapper(busy, shell=f'"$1" "$2" vk -- true && touch {chained}')
    assert done.returncode == 75 and not (tmp_path / "chained").exists(), done.stderr
    make_busy = shlex.quote(f'echo "{ANOTHER_PROGRAM}" >> "$BK_STANDIN_GPU"')
    done, calls = wrapper(DESKTOP, shell=f'"$1" "$2" vk -- sh -c {make_busy} && touch {later}')
    assert done.returncode == 0 and (tmp_path / "later").exists(), done.stderr
    assert (tmp_path / "gpu-state").read_text().splitlines()[-1] == ANOTHER_PROGRAM
    assert len([call for call in calls if call.startswith("nvidia-smi --query-gpu")]) == 1, calls

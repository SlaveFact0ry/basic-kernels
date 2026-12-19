"""The runner tests: every requested runner x listed (op, variant) x case, one run each, judged by the outcome table
of tests/conftest.py (CONTEXT §1.5, §7, §8).

test_runner_case is parametrised by tests/conftest.py, id backend/op/variant/case. With --backends=fake every
passthrough passes, every zeros passes (its comparison fails as required), every stub is an xfail.

The tests after it check the judging itself, Harness.check, on throwaway runners: small Python scripts written
here that misbehave in one way each, run on a tiny case of op02_softmax_ce (outputs loss (1,) and dx (4, 3))
written into a temporary directory, so that they need no dumped cases. They call Harness.check directly, so no
session and no dump check is involved; the outcome of whole pytest sessions (the counts, the skips of
--allow-missing-backend, the collection error without parameters, the dump check) is
tests/test_harness_meta.py's. Among them: the output directory a run is given is empty, whatever an earlier run
or anything else left at its path, and files an earlier run left cannot make a later run pass.

Then tests start pytest sessions in subprocesses for what a single test cannot see: that a path option written as
two arguments (`--build-dir DIR`) is the option's value and not a test path (tests/runner_options.py), that no
session can run tests without tests/conftest.py and its dump check (--noconftest and the like are refused), and
when the device check runs (tests/conftest.py, step 1), with stand-ins for nvidia-smi and bk_cuda that log
each call, so that no session here reads or uses a real device. The device-check sessions get a cases directory
that does not exist, so that they run no dump check (tests/conftest.py, step 0) and need no dump, except the one
that shows a dump check violation stopping the session before the device check. The last tests call the
conftest's own functions (fixture conftest_module) with a stand-in for pytest's config: the options,
BK_CASES_DIR, the dump check (with check_tree replaced where only its result matters), the device check that
cannot run, `list`, the missing runner's message, and the parameters against the case spec
(tests/case_files.dump_problems()).

The subprocess sessions inherit this process's environment, TMPDIR included, and get no --basetemp; they use no
tmp_path, so their temporary files, if any, stay under this session's temporary directory.

Every test that calls Harness.check asserts the outcome it gets (outcome(): passed, failed, skipped or xfailed),
so that a harness that skipped where it must fail fails the test instead of skipping it.
"""

import importlib.util
import itertools
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ref.dump_check import Violation
from tests import case_files, tolerances
from tests.compare import Tol
from tests.test_registry import CASE_MISFITS


def test_runner_case(runner_case, harness):
    """One run of a listed (op, variant) of a runner on one case, judged by the outcome table."""
    harness.check(runner_case)


# ---------------------------------------------------------------------------------------------------
# The judging on throwaway runners.

OP = "op02_softmax_ce"
CASE = "tiny"
LOSS = 1.25
PASSTHROUGH = f"{OP} passthrough passthrough fp32 det"
ZEROS = f"{OP} zeros zeros fp32 det"
STUB = f"{OP} stub stub fp32 det"
KERNEL = f"{OP} naive kernel fp32 det"
BF16 = f"{OP} passthrough_bf16 passthrough_bf16 bf16 det"
GOOD = "write_outputs()\nwrite_timing()"
WARMUP, ITERS = 10, 4

# The start of every throwaway runner; the test's body follows. It handles `run` only. A body that rounds to bfloat16
# imports the harness's one rounding, `from ref.bf16_case import round_to_bf16` (the repository is on sys.path; the
# import is left to such a body, so that the other runs do not pay for it at every start).
RUNNER = '''\
import json, os, signal, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # no BLAS thread pool per start
import numpy as np

sys.path.append(@REPOSITORY@)  # ref/bf16_case.py, for a body that rounds to bfloat16

op, options = sys.argv[2], dict(zip(sys.argv[3::2], sys.argv[4::2]))
variant, case, out = options["--variant"], Path(options["--case"]), Path(options["--out"])
manifest = json.loads((case / "manifest.json").read_text())
SENTINEL = f"BK_NOT_IMPLEMENTED op={op} variant={variant}"


def write_outputs(change=lambda name, array: array, names=None):
    """Each output's fp32 expected values, through change(name, array)."""
    for name, entry in manifest["expected"].items():
        if names is None or name in names:
            np.save(out / f"{name}.npy", change(name, np.load(case / entry["fp32"])))


def write_timing(drop=(), **changes):
    """A valid timing.json of a run without a device timer, with changes, without the keys in drop."""
    timing = {"backend": "fake", "op": op, "variant": variant, "case": manifest["case"], "timer": "none",
              "warmup": int(options["--warmup"]), "iters_ms": [], "median_ms": None, "host_wall_ms": None}
    timing.update(changes)
    for key in drop:
        del timing[key]
    (out / "timing.json").write_text(json.dumps(timing))


def write_envelopes(change=lambda name, key, array: array):
    """<name>.min.npy and <name>.max.npy of each output, key "min" or "max": its fp32 expected values, through
    change(name, key, array)."""
    for name, entry in manifest["expected"].items():
        for key in ("min", "max"):
            np.save(out / f"{name}.{key}.npy", change(name, key, np.load(case / entry["fp32"])))


def with_nan(array):
    """array with its middle element NaN."""
    array = array.copy()
    array.flat[array.size // 2] = np.nan
    return array


def ulp_up(array):
    """array with its middle element one ulp larger."""
    array = array.copy()
    array.flat[array.size // 2] = np.nextafter(array.flat[array.size // 2], np.float32(np.inf))
    return array


'''.replace("@REPOSITORY@", repr(str(Path(__file__).resolve().parents[1])))
ROUNDED_TO_BF16 = ("from ref.bf16_case import round_to_bf16\n"
                   "write_outputs(lambda name, array: round_to_bf16(array))\nwrite_timing()")  # passthrough_bf16's body


def write_case(directory, dx_scale, case=CASE, shape=(4, 3)):
    """The case <directory>/op02_softmax_ce/<case>, tiny by default: manifest with CONTEXT §6's eight keys, inputs x
    of shape and labels t, expected outputs loss = 1.25 and dx of shape, normal values times dx_scale, in fp64 and
    fp32."""
    case_dir = directory / OP / case
    case_dir.mkdir(parents=True)
    rows, classes = shape
    rng = np.random.default_rng(0)
    dx = rng.standard_normal(shape) * dx_scale
    arrays = {"x.npy": rng.standard_normal(shape).astype("<f4"), "t.npy": (np.arange(rows) % classes).astype("<i4"),
              "loss.f64.npy": np.array([LOSS]), "loss.f32.npy": np.array([LOSS], dtype="<f4"),
              "dx.f64.npy": dx, "dx.f32.npy": dx.astype("<f4")}
    for name, array in arrays.items():
        np.save(case_dir / name, array, allow_pickle=False)
    manifest = {"op": OP, "case": case, "seed": 0, "ref_commit": "0" * 40, "layout": "NCHW",
                "inputs": {"x": {"file": "x.npy", "dtype": "float32", "shape": [rows, classes]},
                           "t": {"file": "t.npy", "dtype": "int32", "shape": [rows]}},
                "expected": {"loss": {"fp64": "loss.f64.npy", "fp32": "loss.f32.npy", "shape": [1]},
                             "dx": {"fp64": "dx.f64.npy", "fp32": "dx.f32.npy", "shape": [rows, classes]}},
                "params": {}}
    (case_dir / "manifest.json").write_text(json.dumps(manifest))
    return case_dir


SPEC_CASES = ("model_b100", "model_b128")  # op02_softmax_ce's cases of ref/case_spec.py at case_files.DUMP_BATCHES


def write_spec_case(cases_root, case, dx_scale):
    """op02_softmax_ce's case `case` (SPEC_CASES) of the case spec, as write_case writes it with the spec's name and
    shapes: a case tests/case_files.dump_problems() finds as the spec has it (it compares names, the interface and
    the files, not values), with the values a test chooses."""
    shape = case_files.spec_cases()[(OP, case)].expected["dx"]
    return write_case(cases_root, dx_scale, case, tuple(shape))


# The `describe` entry of bk_tt's passthrough and zeros, besides their kind: every float32 tensor Float32.
TT_SKELETON_DESCRIPTION = {"math_fidelity": "none", "format": "Float32", "view": "last_two"}


@pytest.fixture
def throwaway(tmp_path, harness):
    """make(body, line, backend, dx_scale, manifest, drop, **changes) -> (harness, runner case): a throwaway runner
    that runs body, listed as line for backend, on the tiny case (its manifest updated with manifest, without the
    keys in drop), judged by a copy
    of the session's harness with its own output directory and record, --warmup 10, --iters 4 and changes. A tt
    runner's parameter carries the `describe` entry bk_tt gives its skeleton kinds (TT_SKELETON_DESCRIPTION, format
    Float32: no derived case), as discovery would give it (tests/conftest.py, step 1)."""
    count = itertools.count()

    def make(body, line=PASSTHROUGH, backend="fake", dx_scale=0.3, manifest=None, drop=(), **changes):
        directory = tmp_path / f"runner{next(count)}"
        case_dir = write_case(directory / "cases", dx_scale)
        if manifest is not None or drop:
            path = case_dir / "manifest.json"
            content = {**json.loads(path.read_text()), **(manifest or {})}
            for key in drop:
                del content[key]
            path.write_text(json.dumps(content))
        script = directory / "runner.py"
        script.write_text(RUNNER + textwrap.dedent(body) + "\n")
        settings = {"warmup": WARMUP, "iters": ITERS, "timeout": 60.0, **changes}
        judge = harness.isolated(directory / "out", **settings)
        description = {"kind": line.split(" ")[2], **TT_SKELETON_DESCRIPTION} if backend == "tt" else None
        return judge, judge.runner_case(backend, (sys.executable, str(script)), line, case_dir, description)

    return make


def outcome(call, *args):
    """(outcome, message) of call(*args): "passed" if it returns, else "failed", "skipped" or "xfailed" by the pytest
    outcome it raises, caught here, so that a test asserts the very outcome: under pytest.raises(pytest.fail.Exception)
    a skip would escape and end the test itself as a skip."""
    try:
        call(*args)
    except pytest.xfail.Exception as raised:  # an XFailed is a Failed: first
        return "xfailed", str(raised)
    except pytest.fail.Exception as raised:
        return "failed", str(raised)
    except pytest.skip.Exception as raised:
        return "skipped", str(raised)
    return "passed", ""


def failure(judge, rc):
    """The message of the failure Harness.check(rc) reports; any other outcome fails the test."""
    result, message = outcome(judge.check, rc)
    assert result == "failed", (result, message)
    return message


# --- runs that pass, the controls ------------------------------------------------------------------------


@pytest.mark.parametrize("line, body, backend", [
    (PASSTHROUGH, GOOD, "fake"),
    (ZEROS, "write_outputs(lambda name, array: np.zeros_like(array))\nwrite_timing()", "fake"),
    # loss is 1e-6 off, within its entry (atol 1.5e-6); dx exact
    (KERNEL, "write_outputs(lambda name, a: a + np.float32(1e-6) if name == 'loss' else a)\nwrite_timing()", "fake"),
    # bk_tt may leave its profiler directory next to the outputs
    (PASSTHROUGH, "write_outputs()\nwrite_timing(backend='tt')\n(out / 'tt_profiler').mkdir()", "tt"),
], ids=["passthrough", "zeros", "kernel-within-each-outputs-tolerance", "tt-profiler-directory"])
def test_a_run_that_keeps_the_contract_passes(throwaway, line, body, backend):
    judge, rc = throwaway(body, line, backend)
    assert outcome(judge.check, rc) == ("passed", "")
    assert judge.record.missing == [] and judge.record.bf16 == []


def test_passthrough_bf16_passes_and_its_error_is_recorded_for_the_summary(throwaway):
    judge, rc = throwaway(ROUNDED_TO_BF16, BF16)
    assert outcome(judge.check, rc) == ("passed", "")
    assert [(id, name) for id, name, _ in judge.record.bf16] == [(rc.id, "loss"), (rc.id, "dx")]
    dx = judge.record.bf16[1][2]
    assert dx.reason == "bitwise" and 0 < dx.max_rel <= 2.0**-8 and dx.n_over > 0


@pytest.mark.parametrize("line", [STUB, KERNEL], ids=["stub", "kernel"])
def test_exit_2_with_the_sentinel_is_an_xfail(throwaway, line):
    judge, rc = throwaway("print('compiling', file=sys.stderr)\nprint(SENTINEL, file=sys.stderr)\nsys.exit(2)", line)
    assert outcome(judge.check, rc) == ("xfailed", f"BK_NOT_IMPLEMENTED op={OP} variant={rc.row.variant}")


# --- runs that fail: how the runner ended ----------------------------------------------------------------

EXIT_FAILURES = {
    # key: (list line, body after a first stderr line "marker", what the failure says)
    "exit-2-without-sentinel": (STUB, "print('usage: run <op>', file=sys.stderr)\nsys.exit(2)",
                                "exit 2 without the sentinel"),
    "sentinel-not-the-last-line": (STUB, "print(SENTINEL, file=sys.stderr)\nprint('bye', file=sys.stderr)\n"
                                         "sys.exit(2)", "exit 2 without the sentinel"),
    "sentinel-with-a-trailing-blank-line": (STUB, "print(SENTINEL + '\\n', file=sys.stderr)\nsys.exit(2)",
                                            "exit 2 without the sentinel"),
    "sentinel-of-another-variant": (KERNEL, "print(SENTINEL.replace('naive', 'tiled'), file=sys.stderr)\n"
                                            "sys.exit(2)", "exit 2 without the sentinel"),
    "sentinel-on-stdout": (STUB, "print(SENTINEL)\nsys.exit(2)", "exit 2 without the sentinel"),
    "sentinel-from-a-skeleton-kind": (PASSTHROUGH, "print(SENTINEL, file=sys.stderr)\nsys.exit(2)",
                                      "from kind passthrough"),
    "sentinel-after-writing-timing-json": (STUB, "write_timing()\nprint(SENTINEL, file=sys.stderr)\nsys.exit(2)",
                                           "timing.json was written"),
    "exit-1": (PASSTHROUGH, "print('bk_fake: error: manifest.json: unknown key', file=sys.stderr)\nsys.exit(1)",
               "exited 1"),
    "exit-1-after-every-output": (PASSTHROUGH, f"{GOOD}\nsys.exit(1)", "the run failed (timing.json was written)"),
    "exit-3": (PASSTHROUGH, "sys.exit(3)", "exited 3"),
    "exit-3-with-the-sentinel": (STUB, "print(SENTINEL, file=sys.stderr)\nsys.exit(3)", "exited 3"),
    "killed-by-a-signal": (PASSTHROUGH, "os.kill(os.getpid(), signal.SIGKILL)", "killed by signal SIGKILL"),
    "killed-by-sigsegv": (PASSTHROUGH, "import resource\nresource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # no core\n"
                                       "os.kill(os.getpid(), signal.SIGSEGV)", "killed by signal SIGSEGV"),
    "exit-0-from-a-stub": (STUB, GOOD, "exit 0 from kind stub"),
}


@pytest.mark.parametrize("line, body, says", EXIT_FAILURES.values(), ids=EXIT_FAILURES.keys())
def test_a_run_that_ends_wrong_fails_with_the_tail_of_stderr(throwaway, line, body, says):
    judge, rc = throwaway(f"print('marker', file=sys.stderr)\n{body}", line)
    message = failure(judge, rc)
    assert says in message
    assert "\nstderr, last " in message and "\n    marker" in message  # the tail of stderr is attached


def alive(pid):
    """Whether pid is a process that has not exited (a zombie has)."""
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:  # no such file, or the process was reaped between open and read (ESRCH)
        return False


DEVICE_CHECK = Path(__file__).resolve().parent.parent / "scripts" / "device_check.py"


def process_report(pid):
    """What /proc shows of pid, bounded: from stat its state letter, ppid, pgrp, session, comm and start time (to tell
    a reused pid), its wchan, and the State and signal lines of its status; or why each could not be read."""
    parts = []
    try:
        with open(f"/proc/{pid}/stat") as file:
            stat = file.read()
        fields = stat.rsplit(")", 1)[1].split()
        comm = stat[stat.find("(") + 1:stat.rfind(")")][:32]
        parts.append(f"state {fields[0]}, ppid {fields[1]}, pgrp {fields[2]}, session {fields[3]}, comm {comm!r}, "
                     f"start {fields[19]} ticks after boot")
    except (OSError, IndexError) as error:
        parts.append(f"stat unreadable ({type(error).__name__})")
    try:
        with open(f"/proc/{pid}/wchan") as file:
            parts.append(f"wchan {file.read(64).strip() or '0'!r}")
    except OSError as error:
        parts.append(f"wchan unreadable ({type(error).__name__})")
    try:
        with open(f"/proc/{pid}/status") as file:
            keys = ("State", "SigQ", "SigPnd", "ShdPnd", "SigBlk", "SigIgn", "SigCgt")
            parts += [" ".join(line.split())[:60] for line in file if line.startswith(tuple(f"{k}:" for k in keys))]
    except OSError as error:
        parts.append(f"status unreadable ({type(error).__name__})")
    return "; ".join(parts)


def group_members(pgid, limit=8):
    """The processes now in process group pgid, as "pid (state)", at most limit of them, from /proc/*/stat."""
    members = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"/proc/{entry.name}/stat") as file:
                fields = file.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if fields[2] == str(pgid):
            members.append(f"{entry.name} ({fields[0]})")
    return ", ".join(members[:limit]) + (f" and {len(members) - limit} more" if len(members) > limit else "") \
        if members else "none"


def device_state(backend):
    """The device's state for a failure message: for a hardware backend the passive check of
    scripts/device_check.py (its own function: nvidia-smi's compute processes, or the p150a's device nodes, the
    driver's chip lock and hugepages; no device opened), for any other that it has none."""
    spec = importlib.util.spec_from_file_location("device_check", DEVICE_CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if backend in module.GPU_BACKENDS:
        verdict = module.check_nvidia_gpu()
    elif backend == module.TT_BACKEND:
        verdict = module.check_tt()
    else:
        return f"backend {backend}: no device (its runner opens none)"
    return "; ".join([f"{backend}: {verdict.reason}", *verdict.notes])


def group_line(child, group):
    """Whether the child is in the process group the signals went to, from its /proc/<pid>/stat."""
    try:
        with open(f"/proc/{child}/stat") as file:
            pgrp = int(file.read().rsplit(")", 1)[1].split()[2])
    except (OSError, IndexError, ValueError) as error:
        return f"the child's process group cannot be read ({type(error).__name__})"
    if group is None:
        return f"child's pgrp {pgrp}; the runner's group is unknown"
    if pgrp != group:
        return f"child's pgrp {pgrp} != runner's group {group}: the signals could not reach it"
    return f"child in the runner's group {group}: the signals were sent to it"


def held_output_report(child, done, polling_since, message, backend):
    """Why the child of test_a_runner_that_exits_while_a_child_holds_its_output_fails_as_such is still alive, bounded:
    the child (process_report), whether it is in the runner's process group (group_line), the runner's pid and
    process group with the group's members now, each signal sent to the group with its outcome, the times, the run's
    note and length, the load, the device, and the message the harness gave."""
    now = time.monotonic()
    signals = "; ".join(f"{signal.Signals(number).name} {outcome} {now - at:.2f} s ago"
                        for number, outcome, at in done.signals) if done else "unknown"
    since = f"{now - done.signals[0][2]:.2f} s" if done and done.signals else "never"
    return "\n".join([
        f"child {child} still alive: {process_report(child)}",
        group_line(child, done.pid if done else None),
        f"runner pid {done.pid if done else '?'}, its process group's id; members now: "
        f"{group_members(done.pid) if done else '?'}",
        f"killpg to that group: {signals or 'none'}",
        f"elapsed: {now - polling_since:.2f} s polling; since the group was first signalled: {since}",
        f"the run: {done.seconds:.2f} s, note {done.note!r}" if done else "the run: unknown",
        f"load average (1, 5, 15 min): {os.getloadavg()}",
        f"device: {device_state(backend)}",
        "the harness's message:",
        message,
    ])


def test_run_process_records_each_signal_to_the_group(conftest_module, throwaway, monkeypatch):
    """Completed.signals: a runner that exits by itself got none; one that ignores SIGTERM got SIGTERM and, the grace
    later, SIGKILL, both delivered; one that ends on SIGTERM got SIGTERM, and SIGKILL found no member
    (ProcessLookupError). Harness.check keeps its run (Record.last_run). A killpg the system refuses (os.killpg
    replaced here: no real group is refused to a process that started it) is recorded, then raised as before."""
    judge, rc = throwaway(GOOD)
    assert outcome(judge.check, rc) == ("passed", "")
    done = judge.record.last_run
    assert done.returncode == 0 and done.pid > 0 and done.signals == ()
    run_process = conftest_module.run_process
    body = "import signal, sys, time; {}print('started', flush=True); time.sleep(600)"
    for ignore, kill_outcome in ((True, "delivered"), (False, "ProcessLookupError")):
        ignored = "signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignore else ""
        done = run_process([sys.executable, "-c", body.format(ignored)], timeout=1.0, grace=0.3)
        assert done.timed_out and done.stdout == "started\n", done.describe()
        (term, term_outcome, term_at), (kill, outcome_, kill_at) = done.signals
        assert (term, term_outcome, kill, outcome_) == (signal.SIGTERM, "delivered", signal.SIGKILL, kill_outcome)
        assert kill_at - term_at >= (0.3 if ignore else 0), done.signals
    def refuse(pgid, number):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(conftest_module.os, "killpg", refuse)
    sent = []
    with pytest.raises(PermissionError):
        conftest_module._signal_group(SimpleNamespace(pid=12345), signal.SIGTERM, sent)
    assert [entry[:2] for entry in sent] == [(signal.SIGTERM, "PermissionError")]


def test_the_report_of_a_child_still_alive_reads_proc(conftest_module):
    """held_output_report, the failure message of the test below if its child outlives the deadline, on a sleeping
    process of a group of its own and on a pid that no longer exists: every line is there, and the message last."""
    done = conftest_module.run_process([sys.executable, "-c", "import time; time.sleep(600)"], timeout=0.5, grace=0.2)
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    try:
        time.sleep(0.2)
        report = held_output_report(sleeper.pid, done, time.monotonic() - 1, "the message", "fake").splitlines()
        in_its_group = group_line(sleeper.pid, sleeper.pid)  # the sleeper leads a group of its own
    finally:
        sleeper.kill()
        sleeper.wait()
    assert re.match(rf"child {sleeper.pid} still alive: state S, ppid {os.getpid()}, pgrp {sleeper.pid}, session "
                    rf"{sleeper.pid}, comm 'python[0-9.]*', start [0-9]+ ticks after boot; wchan '.+'; State: S "
                    r"\(sleeping\); SigQ: .*SigCgt: [0-9a-f]+$", report[0]), report[0]
    assert report[1] == f"child's pgrp {sleeper.pid} != runner's group {done.pid}: the signals could not reach it"
    assert in_its_group == f"child in the runner's group {sleeper.pid}: the signals were sent to it"
    assert report[2] == f"runner pid {done.pid}, its process group's id; members now: none", report
    assert re.fullmatch(r"killpg to that group: SIGTERM delivered [0-9.]+ s ago; SIGKILL ProcessLookupError [0-9.]+ "
                        r"s ago", report[3]), report
    assert re.fullmatch(r"elapsed: 1\.[0-9]{2} s polling; since the group was first signalled: [0-9.]+ s", report[4])
    assert report[5].startswith("the run: ") and report[6].startswith("load average (1, 5, 15 min): (")
    assert report[7:] == ["device: backend fake: no device (its runner opens none)", "the harness's message:",
                          "the message"]
    gone = held_output_report(sleeper.pid, done, time.monotonic(), "", "fake").splitlines()[0]
    assert gone == (f"child {sleeper.pid} still alive: stat unreadable (FileNotFoundError); wchan unreadable "
                    "(FileNotFoundError); status unreadable (FileNotFoundError)"), gone


def test_a_runner_that_hangs_is_ended_with_its_children_and_nothing_else(throwaway, tmp_path):
    """The runner starts a child, then ignores SIGTERM and sleeps: after --runner-timeout its process group gets
    SIGTERM (which ends the child) and SIGKILL (which ends the runner); a process outside the group survives."""
    body = '''
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        (out.parent / "pids").write_text(f"{os.getpid()} {child.pid}")
        print("hanging", file=sys.stderr, flush=True)
        time.sleep(600)
    '''
    judge, rc = throwaway(body, timeout=3.0, kill_grace=0.5)
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    try:
        started = time.monotonic()
        message = failure(judge, rc)
        assert time.monotonic() - started < 10
        assert "took longer than --runner-timeout 3 s" in message and "timed out after" in message
        assert "\n    hanging" in message
        pids = [int(pid) for pid in (judge.out_dir / "fake" / OP / "passthrough" / "pids").read_text().split()]
        deadline = time.monotonic() + 5
        while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not any(alive(pid) for pid in pids), pids
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_a_runner_that_exits_while_a_child_holds_its_output_fails_as_such(throwaway):
    """The runner writes every output and exits 0, but leaves a child that holds its stdout and stderr: the output
    is read until --runner-timeout, the group is ended (the child too), and the failure says the runner exited 0
    and a process in its group held the output, not that the runner took too long."""
    body = """
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])  # inherits stdout, stderr
        (out.parent / "pids").write_text(str(child.pid))
        print("leaving", file=sys.stderr, flush=True)
    """
    judge, rc = throwaway(textwrap.dedent(body) + GOOD, timeout=2.0, kill_grace=0.5)
    message = failure(judge, rc)
    assert "the runner exited 0 but a process in its group still holds its output: read until --runner-timeout 2 s" \
        in message and "exited 0, but a process in its group still held its output after" in message
    assert "took longer" not in message and "\n    leaving" in message
    child = int((judge.out_dir / "fake" / OP / "passthrough" / "pids").read_text())
    polling_since = time.monotonic()
    deadline = polling_since + 5
    while alive(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive(child), held_output_report(child, judge.record.last_run, polling_since, message, rc.backend)


# --- runs that exit 0 and fail: the files ----------------------------------------------------------------

OUTPUT_FAILURES = {
    # key: (list line, body, dx_scale, what the failure says)
    "passthrough-one-ulp-off": (PASSTHROUGH, "write_outputs(lambda n, a: ulp_up(a) if n == 'dx' else a)\n"
                                             "write_timing()", 0.3, "dx: not the fp32 expected output bit for bit"),
    "passthrough-float64": (PASSTHROUGH, "write_outputs(lambda n, a: a.astype(np.float64))\nwrite_timing()", 0.3,
                            "reason 'dtype'"),
    "passthrough-float16": (PASSTHROUGH, "write_outputs(lambda n, a: a.astype(np.float16))\nwrite_timing()", 0.3,
                            "dx: not the fp32 expected output bit for bit: reason 'dtype'"),
    # dx of the case is zeros (signed as rng's normals were): the negated zeros are equal in value, not in bits
    "passthrough-negative-zeros": (PASSTHROUGH, "write_outputs(lambda n, a: -a if n == 'dx' else a)\nwrite_timing()",
                                   0.0, "dx: not the fp32 expected output bit for bit: reason 'bitwise': 12 of 12"),
    "passthrough-nan": (PASSTHROUGH, "write_outputs(lambda n, a: with_nan(a) if n == 'dx' else a)\nwrite_timing()",
                        0.3, "dx: not the fp32 expected output bit for bit: reason 'nonfinite_actual'"),
    "passthrough-flattened": (PASSTHROUGH, "write_outputs(lambda n, a: a.ravel())\nwrite_timing()", 0.3,
                              "dx: not the fp32 expected output bit for bit: reason 'shape'"),
    "zeros-not-zero": (ZEROS, GOOD, 0.3, "elements are not 0"),
    "zeros-float64": (ZEROS, "write_outputs(lambda n, a: np.zeros(a.shape, np.float64))\nwrite_timing()", 0.3,
                      "dx: float64 (4, 3), not float32 (4, 3)"),
    "zeros-of-another-shape": (ZEROS, "write_outputs(lambda n, a: np.zeros(a.size, np.float32))\nwrite_timing()",
                               0.3, "dx: float32 (12,), not float32 (4, 3)"),
    # dx of the case is below its atol (1.6e-9): zeros pass dx's comparison, so the case cannot catch them
    "zeros-passing-the-comparison": (ZEROS, "write_outputs(lambda n, a: np.zeros_like(a))\nwrite_timing()", 1e-10,
                                     "this case cannot catch a kernel that writes zeros"),
    # 1e-6 is within loss's entry and far outside dx's: only dx fails (test below checks loss passes)
    "kernel-outside-dx-tolerance": (KERNEL, "write_outputs(lambda n, a: a + np.float32(1e-6))\nwrite_timing()", 0.3,
                                    "dx: compare() under Tol(ref='fp32', bound=isclose(rtol=5e-07, atol=1.6e-09))"),
    "kernel-nan": (KERNEL, "write_outputs(lambda n, a: np.full_like(a, np.nan))\nwrite_timing()", 0.3,
                   "reason 'nonfinite_actual'"),
    "kernel-without-a-tolerance-key": (f"{OP} atomic kernel fp32 nondet", GOOD, 0.3,
                                       "no PROVISIONAL key ('fake', 'fp32', 'nondet')"),
    "zeros-without-a-tolerance-key": (f"{OP} zeros zeros bf16 det", "write_outputs(lambda n, a: np.zeros_like(a))\n"
                                                                     "write_timing()", 0.3,
                                      "no tolerance for the zeros check"),
    "passthrough-bf16-nan": (BF16, "write_outputs(lambda n, a: np.full_like(a, np.nan))\nwrite_timing()", 0.3,
                             "elements are NaN or Inf"),
    "missing-output": (PASSTHROUGH, "write_outputs(names=['loss'])\nwrite_timing()", 0.3, "missing dx.npy"),
    "extra-file": (PASSTHROUGH, f"{GOOD}\n(out / 'dx.f32.npy').write_bytes(b'')", 0.3, "unexpected dx.f32.npy"),
    "extra-directory": (PASSTHROUGH, f"{GOOD}\n(out / 'tt_profiler').mkdir()", 0.3, "unexpected tt_profiler"),
    "output-not-npy": (PASSTHROUGH, f"{GOOD}\n(out / 'dx.npy').write_bytes(b'not npy')", 0.3,
                       "dx.npy cannot be read"),
    "output-is-a-directory": (PASSTHROUGH, "write_outputs(names=['loss'])\n(out / 'dx.npy').mkdir()\n"
                                           "write_timing()", 0.3, "dx.npy is not a regular file"),
    "timing-json-is-a-directory": (PASSTHROUGH, "write_outputs()\n(out / 'timing.json').mkdir()", 0.3,
                                   "timing.json is not a regular file"),
    "timing-json-older-than-an-output": (PASSTHROUGH, f"{GOOD}\nlater = time.time_ns() + 10**10\n"
                                                      "os.utime(out / 'dx.npy', ns=(later, later))", 0.3,
                                         "timing.json is older than dx.npy"),
}


@pytest.mark.parametrize("line, body, dx_scale, says", OUTPUT_FAILURES.values(), ids=OUTPUT_FAILURES.keys())
def test_a_run_with_wrong_outputs_fails(throwaway, line, body, dx_scale, says):
    judge, rc = throwaway(body, line, dx_scale=dx_scale)
    assert says in failure(judge, rc)


def test_a_kernel_is_judged_by_each_outputs_own_tolerance(throwaway):
    """The same offset, 1e-6, passes loss (atol 1.5e-6) and fails dx (atol 1.6e-9): lookup is per output."""
    judge, rc = throwaway("write_outputs(lambda n, a: a + np.float32(1e-6))\nwrite_timing()", KERNEL)
    problems = failure(judge, rc).split("\n`")[0].splitlines()
    assert [line.split(":")[0] for line in problems] == ["dx"]


# --- runs that exit 0 and fail: timing.json ----------------------------------------------------------------

TIMING_FAILURES = {
    # key: (list line, backend, timing.json body after write_outputs(), what the failure says)
    "missing": (PASSTHROUGH, "fake", "", "missing timing.json"),
    "not-json": (PASSTHROUGH, "fake", "(out / 'timing.json').write_text('{')", "timing.json is not JSON"),
    "not-an-object": (PASSTHROUGH, "fake", "(out / 'timing.json').write_text('[]')", "not an object"),
    "nan": (PASSTHROUGH, "fake", "write_timing(median_ms=float('nan'))", "NaN is not JSON"),
    "missing-key": (PASSTHROUGH, "fake", "write_timing(drop=['host_wall_ms'])", "missing 'host_wall_ms'"),
    "unknown-key": (PASSTHROUGH, "fake", "write_timing(spec={})", "unknown 'spec'"),
    "backend": (PASSTHROUGH, "fake", "write_timing(backend='cuda')", "\"backend\" is 'cuda', not 'fake'"),
    "op": (PASSTHROUGH, "fake", "write_timing(op='op00_saxpy')", "\"op\" is 'op00_saxpy'"),
    "variant": (PASSTHROUGH, "fake", "write_timing(variant='zeros')", "\"variant\" is 'zeros'"),
    "case-of-the-directory-not-the-manifest": (PASSTHROUGH, "fake", "write_timing(case='renamed')",
                                               "\"case\" is 'renamed', not 'tiny'"),
    "warmup": (PASSTHROUGH, "fake", "write_timing(warmup=3)", "\"warmup\" is 3"),
    "warmup-float": (PASSTHROUGH, "fake", "write_timing(warmup=10.0)", "\"warmup\" is 10.0"),
    "device-timer-without-a-loop": (PASSTHROUGH, "fake", "write_timing(timer='cudaEvent')", "\"timer\" is 'cudaEvent'"),
    "iters-ms-with-timer-none": (PASSTHROUGH, "fake", "write_timing(iters_ms=[1.0])", "\"iters_ms\" is [1.0]"),
    "median-with-timer-none": (PASSTHROUGH, "fake", "write_timing(median_ms=0.0)", "\"median_ms\" is 0.0"),
    "host-wall-with-timer-none": (PASSTHROUGH, "fake", "write_timing(host_wall_ms=0)", "\"host_wall_ms\" is 0"),
    # A kernel of bk_cuda or bk_vk: the test checks the timing.json line (and test_a_device_timer_that_keeps_the_schema
    # the absence of one).
    "kernel-without-its-device-timer": (KERNEL, "cuda", "write_timing(backend='cuda')", "\"timer\" is 'none'"),
    "iters-ms-not-iters-long": (KERNEL, "cuda", "write_timing(**{**CUDA, 'iters_ms': [1.0, 2.0, 3.0]})",
                                "\"iters_ms\" is not a list of 4"),
    "iters-ms-negative": (KERNEL, "cuda", "write_timing(**{**CUDA, 'iters_ms': [1.0, -2.0, 4.0, 3.0]})",
                          "\"iters_ms\" is not a list of 4"),
    "median-not-the-median": (KERNEL, "cuda", "write_timing(**{**CUDA, 'median_ms': 2.0})",
                              "\"median_ms\" is 2.0, the median of \"iters_ms\" is 2.5"),
    "median-null": (KERNEL, "cuda", "write_timing(**{**CUDA, 'median_ms': None})",
                    "\"median_ms\" is None, the median of \"iters_ms\" is 2.5"),
    "median-not-a-number": (KERNEL, "cuda", "write_timing(**{**CUDA, 'median_ms': '2.5'})",
                            "\"median_ms\" is '2.5', the median of \"iters_ms\" is 2.5"),
    "host-wall-null": (KERNEL, "cuda", "write_timing(**{**CUDA, 'host_wall_ms': None})", "\"host_wall_ms\" is None"),
    "power-state-missing": (KERNEL, "cuda", "write_timing(**CUDA, drop=('power_state',))", "missing 'power_state'"),
    "comparable-missing": (KERNEL, "cuda", "write_timing(**CUDA, drop=('comparable',))", "missing 'comparable'"),
    "power-state-on-an-untimed-run": (PASSTHROUGH, "cuda", "write_timing(backend='cuda', power_state=None)",
                                      "unknown 'power_state'"),
    "power-state-of-the-fake-runner": (KERNEL, "fake", "write_timing(**{**CUDA, 'backend': 'fake', 'timer': 'none', "
                                       "'iters_ms': [], 'median_ms': None, 'host_wall_ms': None})",
                                       "unknown 'power_state'"),
    "power-state-not-an-object": (KERNEL, "cuda", "write_timing(**{**CUDA, 'power_state': None})",
                                  '"power_state" is None, not an object'),
    "power-state-extra-key": (KERNEL, "cuda", "write_timing(**power(source='nvml'))", "not an object of exactly"),
    "power-state-settle-key": (KERNEL, "cuda", "write_timing(**power(settle_ms=0.0))", "not an object of exactly"),
    "comparable-not-recomputed": (KERNEL, "cuda", "write_timing(**power(after=P3, mem_clock_mhz_min=5001, "
                                                  "core_clock_mhz_min=780))",
                                  '"comparable" is True; recomputed from "power_state" it is False'),
    "comparable-from-before-and-after-only": (KERNEL, "cuda", "write_timing(**power(mem_clock_mhz_min=5001))",
                                              "the lowest memory clock 5001"),
    "comparable-false-for-the-reference-state": (KERNEL, "cuda", "write_timing(**CUDA | {'comparable': False})",
                                                 "recomputed from \"power_state\" it is True"),
    "comparable-on-another-card": (KERNEL, "cuda", "write_timing(**power(max_mem_clock_mhz=12000))",
                                   "recomputed from \"power_state\" it is False"),
    "comparable-not-a-bool": (KERNEL, "cuda", "write_timing(**CUDA | {'comparable': 1})", '"comparable" is 1'),
    "comparable-with-a-reason": (KERNEL, "cuda", "write_timing(**power(reason='a sample failed'))",
                                 "recomputed from \"power_state\" it is False"),
    # the rule: a timed sample that does not count leaves the state at the timed launches unobserved
    "comparable-with-a-sample-not-counted": (KERNEL, "cuda", "write_timing(**{**CUDA, 'power_state': COLD, "
                                                             "'comparable': True})",
                                             "recomputed from \"power_state\" it is False"),
    "not-counted-without-a-reason": (KERNEL, "cuda", "write_timing(**power(counted=4))",
                                     'has no "reason" but "samples" 5 and "counted" 4'),
    "before-not-counted-without-a-reason": (KERNEL, "cuda", "write_timing(**power(before={**P2, 'counted': False}))",
                                            '"before" does not count but there is no "reason"'),
    # a counted sample outside the lowest and highest clocks (the reviewer's file: before at 100 MHz)
    "before-below-min": (KERNEL, "cuda", "write_timing(**power(before={**P2, 'mem_clock_mhz': 100}))",
                         'the counted mem clocks of "before" and "after" [100, 9501] are not within'),
    "after-core-above-max": (KERNEL, "cuda", "write_timing(**power(after={**P2, 'core_clock_mhz': 2000}))",
                             'the counted core clocks of "before" and "after" [1695, 2000] are not within'),
    "ratio-not-the-harness-s": (KERNEL, "cuda", "write_timing(**power(min_mem_clock_ratio=0.5))",
                                '"min_mem_clock_ratio" is 0.5, not 0.97'),
    "samples-not-iters-plus-1": (KERNEL, "cuda", "write_timing(**power(samples=4, counted=4))",
                                 'has no "reason" but "samples" 4 and "counted" 4'),
    "counted-above-samples": (KERNEL, "cuda", "write_timing(**power(counted=6))", '"counted" 6'),
    "sample-without-counted": (KERNEL, "cuda", "write_timing(**power(before={'pstate': 2, 'mem_clock_mhz': 9501, "
                                               "'core_clock_mhz': 1695}))", '"before" is {'),
    "sample-counted-not-a-bool": (KERNEL, "cuda", "write_timing(**power(before={**P2, 'counted': 1}))",
                                  '"before" "counted" is 1'),
    "pstate-out-of-range": (KERNEL, "cuda", "write_timing(**power(after={**P2, 'pstate': 16}))",
                            '"after" "pstate" is 16, not null or 0 to 15'),
    "pstate-a-bool": (KERNEL, "cuda", "write_timing(**power(after={**P2, 'pstate': True}))", '"pstate" is True'),
    "clock-not-an-int": (KERNEL, "cuda", "write_timing(**power(before={**P2, 'mem_clock_mhz': 9501.0}))",
                         "has a clock that is not an int > 0"),
    "max-clock-zero": (KERNEL, "cuda", "write_timing(**power(max_mem_clock_mhz=0))",
                       '"max_mem_clock_mhz" is 0, not null or an int > 0'),
    "min-above-max": (KERNEL, "cuda", "write_timing(**power(mem_clock_mhz_min=9751, mem_clock_mhz_max=9501))",
                      "are not within"),
    "core-min-null-with-counted-samples": (KERNEL, "cuda", "write_timing(**power(core_clock_mhz_min=None))",
                                           '"core_clock_mhz_min" and "core_clock_mhz_max" are set exactly when'),
    "after-null-without-a-reason": (KERNEL, "cuda", "write_timing(**power(after=None))",
                                    '"after" is null but there is no "reason"'),
    "after-with-samples-missing": (KERNEL, "cuda", "write_timing(**{**CUDA, 'power_state': {**COLD, 'samples': 3, "
                                                   "'counted': 3, 'reason': '3 of 5 samples read'}, "
                                                   "'comparable': False})", '"after" is set but only 3 of 5'),
    "lead-in-unknown": (KERNEL, "cuda", "write_timing(**power(lead_in='skipped'))", '"lead_in" is \'skipped\''),
    "lead-in-negative": (KERNEL, "cuda", "write_timing(**power(lead_in_ms=-1.5))",
                         '"lead_in_ms" is -1.5, not a number >= 0'),
    "busy-stretches-negative": (KERNEL, "cuda", "write_timing(**power(busy_stretches=-1))",
                                '"busy_stretches" is -1, not an int >= 0'),
    "extra-launches-not-an-int": (KERNEL, "cuda", "write_timing(**power(extra_warmup_launches=1.5))",
                                  '"extra_warmup_launches" is 1.5, not an int >= 0'),
    "measure-missing": (KERNEL, "cuda", "write_timing(**CUDA, drop=('measure',))", "missing 'measure'"),
    "measure-not-a-bool": (KERNEL, "cuda", "write_timing(**CUDA | {'measure': 1})",
                           '"measure" is 1, not true or false'),
    "measure-on-an-untimed-run": (PASSTHROUGH, "cuda", "write_timing(backend='cuda', measure=False)",
                                  "unknown 'measure'"),
    "measure-off-with-work-done": (KERNEL, "cuda", "write_timing(**CUDA | {'measure': False})",
                                   '"measure" is false, but "power_state" records measurement mode\'s work'),
    "measure-off-with-busy-stretches": (KERNEL, "vk", "write_timing(**{**VK, 'measure': False, 'comparable': False, "
                                                      "'power_state': {**OFF, 'busy_stretches': 3}}, spec={})",
                                        "busy_stretches 3"),
    "measure-on-with-the-lead-in-off": (KERNEL, "cuda", "write_timing(**power(lead_in='off'))",
                                        '"measure" is true, but "power_state" "lead_in" is "off"'),
    "processes-missing": (KERNEL, "cuda", "write_timing(**{**CUDA, 'power_state': {key: value for key, value in "
                                          "POWER.items() if key != 'processes_reason'}})", "not an object of exactly"),
    "process-without-type": (KERNEL, "cuda", "write_timing(**power(processes_before=[{'name': 'Xorg', "
                                             "'used_memory_mib': 167}]))",
                             "not an object of exactly name, type, used_memory_mib"),
    "process-name-a-path": (KERNEL, "cuda", "write_timing(**power(processes_after=[{**XORG, 'name': "
                                            "'/usr/lib/xorg/Xorg'}, SHELL]))", "not null or an executable's name"),
    "process-type-unknown": (KERNEL, "cuda", "write_timing(**power(processes_after=[{**XORG, 'type': 'G'}, SHELL]))",
                             "holds the type 'G', not one of graphics, compute, compute+graphics"),
    "process-memory-negative": (KERNEL, "cuda", "write_timing(**power(processes_after=[{**XORG, "
                                                "'used_memory_mib': -1}]))", "holds the memory -1"),
    "processes-reason-empty": (KERNEL, "cuda", "write_timing(**power(processes_reason=''))",
                               '"processes_reason" is \'\', not null or a text'),
    "measure-off-with-processes": (KERNEL, "cuda", "write_timing(**{**CUDA, 'measure': False, 'comparable': False, "
                                                   "'power_state': {**OFF, 'processes_before': DESKTOP}})",
                                   '"measure" is false, but "power_state" records processes on the card'),
    # decided by the repository owner: anything besides Xorg and gnome-shell as graphics makes a measured run not
    # comparable
    "foreign-process-without-a-reason": (KERNEL, "cuda", "write_timing(**power(processes_after=[*DESKTOP, "
                                                         "RUSTDESK]))",
                                         'has no "processes_reason", but processes outside the baseline'),
    "foreign-process-yet-comparable": (KERNEL, "cuda", "write_timing(**power(processes_after=[*DESKTOP, RUSTDESK], "
                                                       "processes_reason='rustdesk (compute, 260 MiB) after'))",
                                       "recomputed from \"power_state\" it is False"),
    "baseline-name-as-compute": (KERNEL, "cuda", "write_timing(**power(processes_before=[{**XORG, 'type': "
                                                 "'compute+graphics'}, SHELL]))", 'has no "processes_reason"'),
    "baseline-name-extended": (KERNEL, "cuda", "write_timing(**power(processes_before=[{**XORG, 'name': 'Xorg2'}, "
                                               "SHELL]))", 'has no "processes_reason"'),
    "list-not-read-without-a-reason": (KERNEL, "cuda", "write_timing(**power(processes_before=None))",
                                       'has no "processes_reason", but processes_before not read'),
    "reason-with-the-baseline-alone": (KERNEL, "cuda", "write_timing(**{**power(processes_reason='made up'), "
                                                       "'comparable': False})",
                                       "but both lists were read and hold only the baseline"),
    "reason-empty": (KERNEL, "cuda", "write_timing(**{**CUDA, 'power_state': {**UNREAD, 'reason': ''}, "
                                     "'comparable': False})", '"reason" is \'\', not null or a text'),
    "vk-without-spec": (KERNEL, "vk", "write_timing(**VK)", "missing 'spec'"),
    "vk-spec-not-an-object": (KERNEL, "vk", "write_timing(**VK, spec=[64])", "\"spec\" is [64]"),
    "vk-spec-flat": (KERNEL, "vk", "write_timing(**VK, spec={'0': 64})",
                     "the value of shader '0' is 64, not an object of ids"),
    "vk-spec-flat-name": (KERNEL, "vk", "write_timing(**VK, spec={'x': 5})", "the value of shader 'x' is 5"),
    "vk-spec-not-a-shader-name": (KERNEL, "vk", "write_timing(**VK, spec={'a-b': {}})", "'a-b' is not a shader name"),
    "vk-spec-id-not-decimal": (KERNEL, "vk", "write_timing(**VK, spec={'s': {'x': 64}})",
                               "has the id 'x', not a decimal"),
    "vk-spec-id-leading-zero": (KERNEL, "vk", "write_timing(**VK, spec={'s': {'01': 64}})", "has the id '01'"),
    "vk-spec-id-too-large": (KERNEL, "vk", "write_timing(**VK, spec={'s': {'4294967296': 64}})",
                             "has the id '4294967296'"),
    "vk-spec-value-a-string": (KERNEL, "vk", "write_timing(**VK, spec={'s': {'0': '64'}})",
                               "id '0' is '64', not a number"),
    "vk-spec-value-null": (KERNEL, "vk", "write_timing(**VK, spec={'s': {'0': None}})", "id '0' is None"),
    "vk-spec-value-a-list": (KERNEL, "vk", "write_timing(**VK, spec={'s': {'0': [1]}})", "id '0' is [1]"),
    "vk-spec-of-a-built-in-kind": (PASSTHROUGH, "vk", "write_timing(backend='vk', spec={'s': {'0': 1}})",
                                   "a passthrough run creates no pipeline"),
}
DEVICE_TIMINGS = '''
P2 = {"pstate": 2, "mem_clock_mhz": 9501, "core_clock_mhz": 1695, "counted": True}
P3 = {"pstate": 3, "mem_clock_mhz": 5001, "core_clock_mhz": 780, "counted": True}
P8 = {"pstate": 8, "mem_clock_mhz": 405, "core_clock_mhz": 210, "counted": False}  # a stale idle reading
XORG = {"name": "Xorg", "type": "graphics", "used_memory_mib": 167}
SHELL = {"name": "gnome-shell", "type": "graphics", "used_memory_mib": 9}
RUSTDESK = {"name": "rustdesk", "type": "compute", "used_memory_mib": 260}
DESKTOP = [XORG, SHELL]  # the baseline: what is always on the card
POWER = {"reason": None, "max_mem_clock_mhz": 9751, "max_core_clock_mhz": 2100, "min_mem_clock_ratio": 0.97,
         "samples": 5, "counted": 5, "before": P2, "after": P2, "mem_clock_mhz_min": 9501, "mem_clock_mhz_max": 9501,
         "core_clock_mhz_min": 1695, "core_clock_mhz_max": 1695, "lead_in": "reached", "lead_in_ms": 1203.5,
         "busy_stretches": 0, "extra_warmup_launches": 412, "processes_before": DESKTOP, "processes_after": DESKTOP,
         "processes_reason": None}
CUDA = {"backend": "cuda", "timer": "cudaEvent", "iters_ms": [1.0, 2.0, 4.0, 3.0], "median_ms": 2.5,
        "host_wall_ms": 2.75, "measure": True, "power_state": POWER, "comparable": True}
VK = {**CUDA, "backend": "vk", "timer": "vk_timestamp"}
UNREAD = {**POWER, "reason": "NVML (libnvidia-ml.so.1, part of the NVIDIA driver) cannot be loaded",
          "max_mem_clock_mhz": None, "max_core_clock_mhz": None, "samples": 0, "counted": 0, "before": None,
          "after": None, "mem_clock_mhz_min": None, "mem_clock_mhz_max": None, "core_clock_mhz_min": None,
          "core_clock_mhz_max": None, "lead_in": "unavailable (NVML cannot be loaded)", "lead_in_ms": 0.0,
          "busy_stretches": 0, "extra_warmup_launches": 0, "processes_before": None, "processes_after": None,
          "processes_reason": "the processes on the card could not be read before the first timed launch: NVML ..."}
# a run on an idle card without a lead-in: its first sample is NVML's stale idle reading
COLD = {**POWER, "reason": "the state at the timed launches was not observed: 1 of 5 samples were taken within 1000 "
                           "ms of the reader's opening, when NVML can still report the state from before the run",
        "counted": 4, "before": P8, "lead_in": "unavailable (the runner has no work to keep the card busy with)",
        "lead_in_ms": 0.0, "busy_stretches": 0, "extra_warmup_launches": 0}
# measurement mode off (the harness's runs): nothing done before the timed launches, and here none of them counted
OFF = {**COLD, "reason": "the state at the timed launches was not observed: 5 of 5 samples ...", "counted": 0,
       "after": P8, "mem_clock_mhz_min": None, "mem_clock_mhz_max": None, "core_clock_mhz_min": None,
       "core_clock_mhz_max": None, "lead_in": "off", "processes_before": None, "processes_after": None,
       "processes_reason": None}
def power(**changes):
    return {**CUDA, "power_state": {**POWER, **changes}}
'''


def test_the_harness_ratio_is_the_runners(conftest_module):
    """The harness recomputes "comparable" with MIN_MEM_CLOCK_RATIO, the runners' kMinMemClockRatio
    (common/include/bk/power_state.h): one value."""
    header = (Path(__file__).resolve().parent.parent / "common" / "include" / "bk" / "power_state.h").read_text()
    (value,) = re.findall(r"inline constexpr double kMinMemClockRatio = ([0-9.]+);", header)
    assert float(value) == conftest_module.MIN_MEM_CLOCK_RATIO


def test_the_harness_process_baseline_is_the_runners(conftest_module):
    """The harness recomputes "processes_reason" and "comparable" with PROCESS_BASELINE, the runners'
    kBaselineProcesses (common/include/bk/power_state.h): one list, decided by the repository owner."""
    header = (Path(__file__).resolve().parent.parent / "common" / "include" / "bk" / "power_state.h").read_text()
    (names,) = re.findall(r"inline constexpr std::array<std::string_view, \d+> kBaselineProcesses\{([^}]*)\};", header)
    assert tuple(re.findall(r'"([^"]*)"', names)) == conftest_module.PROCESS_BASELINE == ("Xorg", "gnome-shell")


@pytest.mark.parametrize("line, backend, timing, says", TIMING_FAILURES.values(), ids=TIMING_FAILURES.keys())
def test_a_timing_json_out_of_the_schema_fails(throwaway, line, backend, timing, says):
    judge, rc = throwaway(f"{DEVICE_TIMINGS}\nwrite_outputs()\n{timing}", line, backend)
    assert says in failure(judge, rc)


@pytest.mark.parametrize("backend, timing", [
    ("cuda", "write_timing(**CUDA)"),
    ("vk", "write_timing(**VK, spec={'op00_saxpy_naive': {'0': 64}, 'other': {'1': -2, '2': 0.5, '3': True}})"),
    ("vk", "write_timing(**VK, spec={})"),
    ("vk", "write_timing(**{**VK, **power(before=P3, after=P2, mem_clock_mhz_min=5001, core_clock_mhz_min=780), "
           "'backend': 'vk', 'timer': 'vk_timestamp', 'comparable': False}, spec={})"),
    ("cuda", "write_timing(**{**CUDA, 'power_state': UNREAD, 'comparable': False})"),
    ("cuda", "write_timing(**power(before={**P2, 'pstate': None}))"),
    # a run whose first sample was taken too soon to count: not comparable, the stale sample shown as read
    ("cuda", "write_timing(**{**CUDA, 'power_state': COLD, 'comparable': False})"),
    ("vk", "write_timing(**{**VK, 'power_state': {**POWER, 'lead_in': 'timed out', 'lead_in_ms': 6000.2}}, spec={})"),
    # another card: comparable follows its own maximum (6800 of 7000 MHz)
    ("cuda", "write_timing(**power(max_mem_clock_mhz=7000, before={**P2, 'mem_clock_mhz': 6800}, "
             "after={**P2, 'mem_clock_mhz': 6800}, mem_clock_mhz_min=6800, mem_clock_mhz_max=6800))"),
    # measurement mode off, as in every run of the harness: not comparable, nothing done before the timed launches
    ("cuda", "write_timing(**{**CUDA, 'measure': False, 'power_state': OFF, 'comparable': False})"),
    # a measured run with rustdesk on the card as compute after its last launch: not comparable, the reason says why
    ("cuda", "write_timing(**{**power(processes_after=[*DESKTOP, RUSTDESK], processes_reason='processes on the card "
             "besides the baseline (Xorg and gnome-shell, graphics only): rustdesk (compute, 260 MiB) after the last "
             "timed launch'), 'comparable': False})"),
    # the lists could not be read: null, with the reason, not comparable
    ("cuda", "write_timing(**{**power(processes_before=None, processes_after=None, processes_reason='the processes "
             "on the card could not be read before the first timed launch: x; after the last timed launch: x'), "
             "'comparable': False})"),
], ids=["cuda", "vk", "vk-no-pipeline", "vk-not-comparable", "cuda-state-not-read", "cuda-pstate-unknown",
        "cuda-first-sample-not-counted", "vk-lead-in-timed-out-but-comparable", "cuda-another-card", "cuda-mode-off",
        "cuda-foreign-process", "cuda-processes-not-read"])
def test_a_device_timer_that_keeps_the_schema(throwaway, backend, timing):
    """A kernel's timing.json with its backend's timer: no timing.json problem. The run passes where
    tests/tolerances.py has the backend's key (cuda), and fails on "no tolerance" alone where it has none yet (vk)."""
    judge, rc = throwaway(f"{DEVICE_TIMINGS}\nwrite_outputs()\n{timing}", KERNEL, backend)
    if (backend, "fp32", "det") in tolerances.PROVISIONAL:
        assert outcome(judge.check, rc) == ("passed", "")
    else:
        problems = failure(judge, rc).split("\n`")[0].splitlines()
        assert problems and all(": no tolerance: tests/tolerances.py: no PROVISIONAL key" in line for line in problems)


# --- a kernel listed nondet: the envelope files ----------------------------------------------------------------

NONDET = f"{OP} atomic kernel fp32 nondet"  # bk_cuda's key ("cuda", "fp32", "nondet") judges it
DX_TOL = "Tol(ref='fp32', bound=isclose(rtol=5e-07, atol=1.6e-09))"  # dx's entry
ENVELOPE_RUNS = {
    # key: (list line, body after DEVICE_TIMINGS, what the failure says, or None for a run that passes)
    "nondet-with-its-envelope": (NONDET, "write_outputs()\nwrite_envelopes()\nwrite_timing(**CUDA)", None),
    # one element of dx's maximum one ulp up: within dx's tolerance, so the envelope need not be the output itself
    "nondet-envelope-within-the-bound": (
        NONDET, "write_outputs()\nwrite_envelopes(lambda n, k, a: ulp_up(a) if (n, k) == ('dx', 'max') else a)\n"
                "write_timing(**CUDA)", None),
    "nondet-without-its-envelope": (NONDET, "write_outputs()\nwrite_timing(**CUDA)", "missing dx.max.npy"),
    "nondet-without-one-envelope-file": (
        NONDET, "write_outputs()\nwrite_envelopes()\n(out / 'loss.min.npy').unlink()\nwrite_timing(**CUDA)",
        "missing loss.min.npy"),
    "nondet-maximum-out-of-the-bound": (
        NONDET, "write_outputs()\nwrite_envelopes(lambda n, k, a: a + np.float32(1e-6) if (n, k) == ('dx', 'max') "
                "else a)\nwrite_timing(**CUDA)",
        f"dx.max.npy (the maximum over every launch): compare() under {DX_TOL}: reason 'tolerance'"),
    "nondet-minimum-nan": (
        NONDET, "write_outputs()\nwrite_envelopes(lambda n, k, a: with_nan(a) if (n, k) == ('dx', 'min') else a)\n"
                "write_timing(**CUDA)",
        f"dx.min.npy (the minimum over every launch): compare() under {DX_TOL}: reason 'nonfinite_actual'"),
    "nondet-envelope-of-another-shape": (
        NONDET, "write_outputs()\nwrite_envelopes(lambda n, k, a: a.ravel() if (n, k) == ('dx', 'max') else a)\n"
                "write_timing(**CUDA)",
        "dx.max.npy (the maximum over every launch): float32 (12,), not float32 (4, 3)"),
    "nondet-envelope-not-npy": (
        NONDET, "write_outputs()\nwrite_envelopes()\n(out / 'dx.min.npy').write_bytes(b'not npy')\n"
                "write_timing(**CUDA)", "dx.min.npy cannot be read"),
    "nondet-envelope-newer-than-timing-json": (
        NONDET, "write_outputs()\nwrite_envelopes()\nwrite_timing(**CUDA)\nlater = time.time_ns() + 10**10\n"
                "os.utime(out / 'loss.max.npy', ns=(later, later))", "timing.json is older than loss.max.npy"),
    "det-kernel-with-an-envelope": (KERNEL, "write_outputs()\nwrite_envelopes()\nwrite_timing(**CUDA)",
                                    "unexpected dx.max.npy"),
    "passthrough-with-an-envelope": (PASSTHROUGH, "write_outputs()\nwrite_envelopes()\nwrite_timing()",
                                     "unexpected dx.min.npy"),
}


@pytest.mark.parametrize("line, body, says", ENVELOPE_RUNS.values(), ids=ENVELOPE_RUNS.keys())
def test_a_nondeterministic_kernel_is_judged_by_its_envelope_files(throwaway, line, body, says):
    """A kernel listed nondet writes <name>.min.npy and <name>.max.npy next to each output; each of the three files
    is judged with the output's tolerance and a failure names the file; a missing envelope file fails, and so does
    one written by a run of any other kind or determinism."""
    judge, rc = throwaway(f"{DEVICE_TIMINGS}\n{body}", line, "cuda")
    if says is None:
        assert outcome(judge.check, rc) == ("passed", "")
    else:
        message = failure(judge, rc)
        assert says in message, message
        if "compare() under" in says:  # that file alone fails
            assert len(message.split("\n`")[0].splitlines()) == 1, message


# --- the case manifest and the stand-ins -----------------------------------------------------------------


@pytest.mark.parametrize("manifest, drop, says", [
    ({"blas": [{"internal_api": "openblas"}]}, (), "unknown key 'blas'"),
    ({}, ("layout",), "keys must be exactly CONTEXT §6's eight: missing key 'layout'"),
    ({"op": "op01_relu_fwd"}, (), "\"op\" is 'op01_relu_fwd', the directory 'op02_softmax_ce'"),
    ({"case": "other"}, (), "\"case\" is 'other', the directory 'tiny'"),
    ({"expected": {"dx": {"fp32": "dx.f32.npy", "shape": [4, 3]}}}, (), "expected output 'dx' has keys"),
], ids=["unknown-key", "missing-key", "op-not-the-directory", "case-not-the-directory", "expected-entry-keys"])
def test_a_manifest_the_harness_cannot_rely_on_fails_before_the_run(throwaway, manifest, drop, says):
    judge, rc = throwaway(GOOD, manifest=manifest, drop=drop)
    assert says in failure(judge, rc)
    assert not judge.out_dir.exists()  # the runner was not started


def test_a_missing_runner_or_case_fails_and_is_a_skip_only_with_the_flag(harness, tmp_path):
    judge = harness.isolated(tmp_path, allow_missing=False)
    assert outcome(judge.stand_in, "cuda/no-runner", "runner bk_x is missing", True) == (
        "failed", "runner bk_x is missing")
    assert outcome(judge.stand_in, "cuda/list-error", "list failed", False) == ("failed", "list failed")
    assert judge.record.missing == [("cuda/no-runner", "runner bk_x is missing", False)]
    judge = harness.isolated(tmp_path, allow_missing=True)
    assert outcome(judge.stand_in, "fake/op/zeros/no-cases", "no cases", True) == ("skipped", "no cases")
    assert outcome(judge.stand_in, "cuda/list-error", "list failed", False) == ("failed", "list failed")
    assert judge.record.missing == [("fake/op/zeros/no-cases", "no cases", True)]


# The start of a runner body that records what its output directory held when it started (in out.parent / "seen")
# and whether it was a directory of its own.
SEE_OUT = ("(out.parent / 'seen').write_text(json.dumps([out.is_dir() and not out.is_symlink(), "
           "sorted(os.listdir(out))]))\n")


def _read_only_file(out):
    out.mkdir(parents=True)
    (out / "dx.npy").write_bytes(b"left by an earlier run")
    (out / "dx.npy").chmod(0o444)


def _read_only_directory(out):
    (out / "tt_profiler" / "device").mkdir(parents=True)
    (out / "tt_profiler" / "device" / "log.csv").write_text("left by an earlier run")
    (out / "tt_profiler" / "device").chmod(0o500)  # no write: its file cannot be removed until it is opened up
    (out / "tt_profiler").chmod(0o500)


def _files_directories_and_links(out, elsewhere):
    out.mkdir(parents=True)
    (out / "dx.npy").write_bytes(b"left by an earlier run")
    (out / "timing.json").write_text("{}")
    (out / "sub" / "deeper").mkdir(parents=True)
    (out / "sub" / "deeper" / "loss.npy").write_bytes(b"left")
    (out / "loss.npy").symlink_to(elsewhere / "kept.npy")  # a link to a file outside: the link goes, the file stays
    (out / "linked-dir").symlink_to(elsewhere, target_is_directory=True)


LEFT_AT_THE_OUTPUT_PATH = {
    # key: what is at the run's output directory before the run (out, a directory outside it that must survive)
    "nothing": lambda out, elsewhere: None,
    "files-directories-and-links": _files_directories_and_links,
    "a-read-only-file": lambda out, elsewhere: _read_only_file(out),
    "a-read-only-directory": lambda out, elsewhere: (out.mkdir(parents=True), _read_only_directory(out)),
    "a-link-to-a-directory": lambda out, elsewhere: (out.parent.mkdir(parents=True), out.symlink_to(elsewhere)),
    "a-file": lambda out, elsewhere: (out.parent.mkdir(parents=True), out.write_text("not a directory")),
}


@pytest.mark.parametrize("left", LEFT_AT_THE_OUTPUT_PATH.values(), ids=LEFT_AT_THE_OUTPUT_PATH.keys())
def test_the_runner_starts_with_an_empty_output_directory_of_its_own(throwaway, tmp_path, left):
    """Whatever is at the run's output path, the runner finds an empty directory there (not a link), and what lay
    outside it, behind a link, is untouched."""
    judge, rc = throwaway(SEE_OUT + GOOD)
    out = judge.out_dir / "fake" / OP / "passthrough" / CASE
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "kept.npy").write_bytes(b"outside the output directory")
    left(out, elsewhere)
    assert outcome(judge.check, rc) == ("passed", "")
    assert json.loads((out.parent / "seen").read_text()) == [True, []]
    assert sorted(path.name for path in out.iterdir()) == ["dx.npy", "loss.npy", "timing.json"]
    assert [path.name for path in elsewhere.iterdir()] == ["kept.npy"]
    assert (elsewhere / "kept.npy").read_bytes() == b"outside the output directory"


# The first run of a case (key) leaves every output and timing.json behind, then ends as the key says; the second
# run of the same case writes nothing and exits 0.
EARLIER_RUNS = {
    "passed": GOOD,
    "failed": f"{GOOD}\nsys.exit(1)",
    "timed-out": f"{GOOD}\nimport time\ntime.sleep(60)",
}


@pytest.mark.parametrize("earlier", EARLIER_RUNS.values(), ids=EARLIER_RUNS.keys())
def test_files_an_earlier_run_left_cannot_make_a_later_run_pass(throwaway, earlier):
    """A runner that writes nothing and exits 0 fails as missing every file, after an earlier run of the same case
    that wrote them all, whatever that run's outcome: the later run is not judged on the earlier run's files."""
    body = f"""
        marker = out.parent / "earlier-run-done"
        if not marker.exists():
            marker.touch()
            {textwrap.indent(earlier, " " * 12).lstrip()}
    """
    judge, rc = throwaway(textwrap.dedent(body), timeout=3.0, kill_grace=0.5)
    first = outcome(judge.check, rc)
    assert first[0] == ("passed" if earlier == GOOD else "failed"), first
    out = judge.out_dir / "fake" / OP / "passthrough" / CASE
    assert sorted(path.name for path in out.iterdir()) == ["dx.npy", "loss.npy", "timing.json"]
    problems = failure(judge, rc).split("\n`")[0].splitlines()
    assert problems == [f"missing {name} in {out}" for name in ("dx.npy", "loss.npy", "timing.json")]


def test_an_output_directory_that_is_not_empty_when_the_runner_would_start_fails(conftest_module, throwaway,
                                                                                 monkeypatch):
    """The check right before the run: with an emptying that leaves a file behind, the runner is not started."""
    judge, rc = throwaway("(out.parent / 'started').touch()\n" + GOOD)

    def leave_a_file(out, case_dir):
        out.mkdir(parents=True, exist_ok=True)
        (out / "dx.npy").write_bytes(b"left by an earlier run")

    monkeypatch.setattr(conftest_module.Harness, "_empty", staticmethod(leave_a_file))
    message = failure(judge, rc)
    assert "is not empty before the run: ['dx.npy']" in message
    assert not (judge.out_dir / "fake" / OP / "passthrough" / "started").exists()


def test_the_runner_is_given_the_runs_arguments(throwaway):
    judge, rc = throwaway("(out.parent / 'argv').write_text(json.dumps(sys.argv[1:]))\n" + GOOD)
    assert outcome(judge.check, rc) == ("passed", "")
    argv = json.loads((judge.out_dir / "fake" / OP / "passthrough" / "argv").read_text())
    case_dir, out = str(rc.case_dir), str(judge.out_dir / "fake" / OP / "passthrough" / CASE)
    assert argv == ["run", OP, "--variant", "passthrough", "--case", case_dir, "--out", out,
                    "--warmup", str(WARMUP), "--iters", str(ITERS)]
    assert os.path.isabs(case_dir) and os.path.isabs(out)


# ---------------------------------------------------------------------------------------------------
# Sessions: the path options and the device check (pytest in a subprocess, from the repository's configuration).

REPOSITORY = Path(__file__).resolve().parents[1]
PYTEST = Path(sys.executable).with_name("pytest")  # the console script `uv run pytest` runs
PATH_OPTIONS = {"--build-dir": "ref", "--cases-dir": "scripts", "--out-dir": "cmake",  # existing directories and
                "--fake-runner": "tests/fake_runner.py"}                               # a file of the repository

# A plugin (-p bk_probe) that records the parsed path options and the test paths pytest settled on, then ends
# the session before collection.
PROBE = '''\
import json, os
import pytest


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    names = ("build_dir", "cases_dir", "out_dir", "fake_runner")
    with open(os.environ["BK_PROBE_OUT"], "w") as out:
        json.dump({"options": {name: config.getoption(name) for name in names}, "args": config.args}, out)
    pytest.exit("probed", returncode=0)
'''


def pytest_session(*args, cwd=REPOSITORY, env=()):
    """`pytest -p no:cacheprovider <args>` in cwd, without PYTEST_ADDOPTS, BK_BUILD_DIR and BK_CASES_DIR (which
    this session sets when it was given --cases-dir; a session here that reads cases is given --cases-dir), with
    env added."""
    assert PYTEST.is_file(), PYTEST
    unset = ("PYTEST_ADDOPTS", "BK_BUILD_DIR", case_files.CASES_DIR_VARIABLE)
    environment = {key: value for key, value in os.environ.items() if key not in unset}
    return subprocess.run([str(PYTEST), "-p", "no:cacheprovider", *map(str, args)], cwd=cwd, capture_output=True,
                          text=True, env={**environment, **dict(env)}, timeout=300)


# The names of the files pytest takes for its configuration when it looks for one from a path argument, in that
# path's directory and each ancestor: pytest 9.2's _pytest/config/findpaths.py, CONFIG_LOADERS_BY_NAME (a
# pyproject.toml counts even without a [tool.pytest] table: pytest then roots there and reports it as the inifile).
# test_the_configuration_names_are_pytests pins this tuple to the installed pytest.
PYTEST_CONFIG_NAMES = ("pytest.toml", ".pytest.toml", "pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini",
                       "setup.cfg")


def configuration_files(path):
    """The pytest configuration files (PYTEST_CONFIG_NAMES, whatever they hold) in path and in its ancestors."""
    resolved = path.resolve()
    return [base / name for base in (resolved, *resolved.parents) for name in PYTEST_CONFIG_NAMES
            if (base / name).is_file()]


def outside_problem(path):
    """Why path cannot serve as a directory outside every pytest project, or None. The tests of paths outside the
    repository need pytest to find no configuration from there; a configuration file in path or above it (this
    repository's, or that of a project the repository or its copy sits in) would be found and used."""
    found = configuration_files(path)
    return f"{found[0]} is a pytest configuration file at or above {path}" if found else None


@pytest.fixture
def outside(tmp_path):
    """A directory outside every pytest project (outside_problem): in pytest's base temp, else in the system temp.
    When neither is (--basetemp or TMPDIR in this repository or in another project), the test is skipped with the
    reason, never passed without testing an outside path."""
    if outside_problem(tmp_path) is None:
        yield tmp_path / "elsewhere"
        return
    made = Path(tempfile.mkdtemp(prefix="bk-outside-"))
    try:
        if outside_problem(made) is not None:
            pytest.skip(f"no directory outside every pytest project is available from the temp location: "
                        f"{outside_problem(tmp_path)}; {outside_problem(made)}")
        yield made / "elsewhere"
    finally:
        shutil.rmtree(made, ignore_errors=True)


@pytest.mark.parametrize("name", PYTEST_CONFIG_NAMES)
def test_a_directory_below_a_pytest_configuration_file_is_not_outside(tmp_path, name):
    """The outside fixture's decision: a configuration file of any of the names above the candidate rules it out;
    a sibling tree without one adds nothing to what tmp_path's own ancestors hold."""
    (tmp_path / "project").mkdir()
    (tmp_path / "project" / name).write_text("")
    assert outside_problem(tmp_path / "project" / "a" / "b").startswith(f"{tmp_path.resolve() / 'project' / name} ")
    assert configuration_files(tmp_path / "clean" / "a") == configuration_files(tmp_path)
    assert configuration_files(REPOSITORY / "tests")[0] == REPOSITORY / "pyproject.toml"


def test_the_configuration_names_are_pytests():
    """PYTEST_CONFIG_NAMES is the installed pytest's list (a private name: this test is the pin, so that a pytest
    that adds a name fails here instead of making the outside fixture accept a directory it should not)."""
    from _pytest.config.findpaths import CONFIG_LOADERS_BY_NAME
    assert PYTEST_CONFIG_NAMES == tuple(CONFIG_LOADERS_BY_NAME)


@pytest.fixture
def probe(tmp_path):
    """probe(*args, cwd) -> (completed process, record or None): a session that only parses its command line."""
    (tmp_path / "probe").mkdir()
    (tmp_path / "probe" / "bk_probe.py").write_text(PROBE)
    record = tmp_path / "probe.json"

    def run(*args, cwd=REPOSITORY):
        record.unlink(missing_ok=True)
        done = pytest_session("-p", "bk_probe", "--backends", "fake", *args, cwd=cwd,
                              env={"PYTHONPATH": str(tmp_path / "probe"), "BK_PROBE_OUT": str(record)})
        return done, json.loads(record.read_text()) if record.exists() else None

    return run


def _path_option_cases():
    cases = []
    for option, inside in PATH_OPTIONS.items():
        for form, where, test_path in itertools.product(("space", "equals"), ("inside", "outside"), (False, True)):
            if (form, where, test_path) == ("space", "outside", False):
                continue  # pytest finds no configuration: test_an_outside_path_as_two_arguments_without_a_test_path
            cases.append(pytest.param(option, inside, form, where, test_path,
                                      id=f"{option[2:]}-{form}-{where}" + ("-with-test-path" if test_path else "")))
    return cases


@pytest.mark.parametrize("option, inside, form, where, test_path", _path_option_cases())
def test_a_path_option_is_its_value_and_not_a_test_path(probe, request, option, inside, form, where, test_path):
    """From the repository root: the option holds the path and the test paths are the given ones (or testpaths)."""
    if where == "inside":
        value = inside
    else:
        value = request.getfixturevalue("outside") / ("runner.py" if inside.endswith(".py") else "")
        value.parent.mkdir(parents=True, exist_ok=True)
        value.touch() if inside.endswith(".py") else value.mkdir(exist_ok=True)
        assert outside_problem(value) is None
        value = str(value)
    arguments = [option, value] if form == "space" else [f"{option}={value}"]
    tests = ["tests/test_registry.py"] if test_path else []
    done, record = probe(*arguments, *tests)
    assert done.returncode == 0 and record is not None, done.stdout + done.stderr
    assert record["options"][option[2:].replace("-", "_")] == value
    assert record["args"] == (tests or ["tests"])


def test_a_path_option_from_the_tests_directory(probe):
    """From tests/: an existing path inside the repository, as two arguments."""
    done, record = probe("--build-dir", "../ref", cwd=REPOSITORY / "tests")
    assert done.returncode == 0 and record is not None, done.stdout + done.stderr
    assert record["options"]["build_dir"] == "../ref" and record["args"] == [str(REPOSITORY / "tests")]


def test_an_outside_path_from_the_tests_directory_with_a_test_path(probe, outside):
    outside.mkdir()
    done, record = probe("--cases-dir", outside, "test_registry.py", cwd=REPOSITORY / "tests")
    assert done.returncode == 0 and record is not None, done.stdout + done.stderr
    assert record["options"]["cases_dir"] == str(outside) and record["args"] == ["test_registry.py"]


def test_an_outside_path_as_two_arguments_without_a_test_path(probe, outside):
    """The documented exception (tests/runner_options.py): pytest looks for its configuration from that path, finds
    none, loads no plugin of this repository and stops with "unrecognized arguments"; one argument works."""
    outside.mkdir()
    done, record = probe("--build-dir", outside)
    assert (done.returncode, record) == (4, None)
    assert "unrecognized arguments" in done.stderr and "inifile: None" in done.stderr
    done, record = probe(f"--build-dir={outside}")
    assert done.returncode == 0 and record["options"]["build_dir"] == str(outside) and record["args"] == ["tests"]


def test_without_the_options_plugin_the_session_stops_with_the_reason():
    done = pytest_session("-p", "no:tests.runner_options", "--collect-only", "tests/test_registry.py")
    assert done.returncode == 4, done.stdout + done.stderr
    assert "the runner options are not loaded" in done.stderr and "-p tests.runner_options" in done.stderr


NEEDS_CONFTEST = "the tests need tests/conftest.py: it runs the session's dump check of the cases"
DUMP_CHECK_STOP = "the session is stopped before any test reads the cases"


@pytest.mark.parametrize("arguments, code, says", [
    (["--noconftest", "tests/test_case_values.py"], 4, f"ERROR: --noconftest: {NEEDS_CONFTEST}"),
    (["ref"], 4, f"ERROR: tests/conftest.py is not loaded (a --confcutdir below tests/, or no test path in tests/?): "
                 f"{NEEDS_CONFTEST}"),
    (["-p", "no:conftest", "tests/test_case_values.py"], 2, DUMP_CHECK_STOP),
    (["--rootdir={tmp}", "tests/test_case_values.py"], 2, DUMP_CHECK_STOP),
], ids=["noconftest", "no-test-path-in-tests", "p-no-conftest", "another-rootdir"])
def test_a_session_cannot_leave_the_dump_check_out(tmp_path, arguments, code, says):
    """Cases that fail the dump check (op02_softmax_ce's two cases written here) and tests that read every case:
    a session without tests/conftest.py is refused by tests/runner_options.py (exit 4); the others still run the
    check, which stops them (exit 2). No test runs in any of them."""
    for name in SPEC_CASES:
        write_spec_case(tmp_path / "cases", name, 0.3)
    done = pytest_session(*(argument.format(tmp=tmp_path) for argument in arguments),
                          f"--cases-dir={tmp_path / 'cases'}", f"--out-dir={tmp_path / 'out'}")
    output = done.stdout + done.stderr
    assert done.returncode == code and says in output, output
    assert " passed" not in output and " failed" not in output


def test_a_session_without_the_conftest_is_refused_by_the_options_plugin(request):
    """tests/runner_options.py's check, in this process: this session has tests/conftest.py; a config without it
    (as with a --confcutdir below tests/, where pytest leaves it out) is a usage error."""
    from tests import runner_options

    runner_options.pytest_configure(request.config)
    without = SimpleNamespace(getoption={"noconftest": False}.__getitem__,
                              pluginmanager=SimpleNamespace(get_plugins=lambda: [runner_options, pytest]))
    with pytest.raises(pytest.UsageError, match=re.escape("tests/conftest.py is not loaded (a --confcutdir below")):
        runner_options.pytest_configure(without)


# Stand-ins: nvidia-smi answers the device check's three queries (a compute process listed when BK_STANDIN_GPU is
# busy), bk_cuda lists one pair; both log every call to $BK_STANDIN_LOG.
NVIDIA_SMI = '''\
#!/bin/sh
echo "nvidia-smi $*" >> "$BK_STANDIN_LOG"
case "$1" in
    --query-gpu=*) echo "NVIDIA GeForce RTX 3090" ;;
    --query-compute-apps=*) if [ "$BK_STANDIN_GPU" = busy ]; then echo "4242, /usr/bin/python3, 1024"; fi ;;
esac
exit 0
'''
BK_CUDA = '''\
#!/bin/sh
echo "bk_cuda $*" >> "$BK_STANDIN_LOG"
if [ "$1" = list ]; then echo "op00_saxpy passthrough passthrough fp32 det"; fi
exit 0
'''


@pytest.fixture
def stand_ins(tmp_path):
    """session(*args, gpu="free" or "busy", runner=True, cases=None) -> (completed process, log lines): a session
    with the stand-in nvidia-smi first on PATH, --build-dir=<a directory with the stand-in bk_cuda, if runner> and
    --cases-dir=<cases, else a directory that does not exist: no dump check>, --out-dir in tmp_path."""
    stand_in_files = {tmp_path / "path" / "nvidia-smi": NVIDIA_SMI, tmp_path / "build" / "bin" / "bk_cuda": BK_CUDA}
    for path, text in stand_in_files.items():
        path.parent.mkdir(parents=True)
        path.write_text(text)
        path.chmod(0o755)
    (tmp_path / "empty").mkdir()
    log = tmp_path / "calls.log"

    def session(*args, gpu="free", runner=True, cases=None):
        log.unlink(missing_ok=True)
        build = tmp_path / ("build" if runner else "empty")
        done = pytest_session(f"--build-dir={build}", f"--cases-dir={cases or tmp_path / 'no-cases'}",
                              f"--out-dir={tmp_path / 'out'}", *args,
                              env={"PATH": f"{tmp_path / 'path'}{os.pathsep}{os.environ['PATH']}",
                                   "BK_STANDIN_LOG": str(log), "BK_STANDIN_GPU": gpu})
        return done, log.read_text().splitlines() if log.exists() else []

    return session


DEVICE_CHECK_CALLS = ["nvidia-smi --query-gpu=name --format=csv,noheader",
                      "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits"]


def test_no_device_check_without_a_runner_test(stand_ins):
    """The default backends, bk_cuda there, but no test that needs a runner is collected: nothing is started."""
    done, calls = stand_ins("--collect-only", "tests/test_case_spec.py")
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls == []


def test_no_device_check_for_missing_runners(stand_ins):
    """The default backends with no runner built: test_runner_case is collected, nothing is checked or started."""
    done, calls = stand_ins("--collect-only", "-q", "tests/test_runner_case.py", runner=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls == [] and all(f"[{backend}/no-runner]" in done.stdout for backend in ("cuda", "vk", "tt"))


def test_no_device_check_for_the_fake_runner(stand_ins):
    done, calls = stand_ins("--backends=fake", "--collect-only", "tests/test_runner_case.py")
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls == []


def test_the_device_check_runs_once_before_the_runner_starts(stand_ins):
    """bk_cuda there, the device free: one check (at the collection of test_runner_case), then one `list`, which
    the registry test, run here, reads again without a second check or `list`."""
    done, calls = stand_ins("--backends=cuda", "tests/test_runner_case.py", "tests/test_registry.py",
                            "-k", "test_list_is_well_formed")
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls[:2] == DEVICE_CHECK_CALLS and calls[2].startswith("nvidia-smi -q") and calls[3:] == ["bk_cuda list"]
    assert "scripts/device_check.py cuda: exit 0" in done.stdout and "1 passed" in done.stdout


# For a session that runs tests of this module: only the runner tests and test_registry's, never this module's own
# session tests, so that a harness that failed to stop the session cannot make it start sessions again.
RUNNER_TESTS_ONLY = ("-k", "test_runner_case[ or test_list")


@pytest.mark.parametrize("tests", [["tests/test_runner_case.py", "tests/test_registry.py"], ["tests/test_registry.py"]],
                         ids=["at-collection", "at-the-registry-fixture"])
def test_a_busy_device_stops_the_session_before_the_runner_starts(stand_ins, tests):
    done, calls = stand_ins("--backends=cuda", *tests, *RUNNER_TESTS_ONLY, gpu="busy")
    assert done.returncode == 2, done.stdout + done.stderr
    assert calls[:2] == DEVICE_CHECK_CALLS and not any(call.startswith("bk_cuda") for call in calls)
    output = done.stdout + done.stderr
    assert "not every device is available; the session is stopped, no runner was started" in output
    assert "busy: on NVIDIA GeForce RTX 3090, outside the display family" in output and " passed" not in output


BACKEND_MODULES = ("tests/test_registry.py", "tests/test_runner_cli.py", "tests/test_runner_bad_cases.py",
                   "tests/test_runner_iterations.py")  # the modules whose tests take registry_backend


@pytest.mark.parametrize("allow", [False, True], ids=["fails", "skips-with-the-flag"])
def test_a_missing_runner_is_one_test_per_module(tmp_path, allow):
    """--backends=vk with no bk_vk: of the tests that take the backend, the first of each module stands for the
    missing runner (fails; skips with --allow-missing-backend) and the others are deselected; the summary section
    counts both and names the CPU-only command once. No cases directory: no dump check; no runner: no device check."""
    done = pytest_session("-v", "--backends=vk", f"--build-dir={tmp_path / 'no-build'}",
                          f"--cases-dir={tmp_path / 'no-cases'}", f"--out-dir={tmp_path / 'out'}", *BACKEND_MODULES,
                          *(["--allow-missing-backend"] if allow else []))
    output = done.stdout + done.stderr
    counts = {word: int(number) for number, word in re.findall(r"(\d+) (failed|passed|skipped|deselected)",
                                                                 output.splitlines()[-1])}
    outcome_word = "skipped" if allow else "failed"
    assert done.returncode == (0 if allow else 1), output
    assert counts.get(outcome_word) == len(BACKEND_MODULES) and counts.get("deselected", 0) > 100, output
    results = re.findall(r"^(tests/\w+\.py)::(\S+) (PASSED|FAILED|SKIPPED)", done.stdout, re.MULTILINE)
    stood = [(module, test) for module, test, result in results if result == outcome_word.upper()]
    assert sorted(module for module, _ in stood) == sorted(BACKEND_MODULES), output
    assert all("vk" in test for _, test in stood) and not any("vk" in test for _, test, result in results
                                                                if result == "PASSED"), output
    assert (f"{len(BACKEND_MODULES)} tests stand for a missing runner or missing cases: "
            f"{len(BACKEND_MODULES) if allow else 0} skipped") in output
    assert f"{counts['deselected']} more tests of a missing runner deselected" in output
    assert output.count("run the CPU-only checks: `uv run pytest --backends=fake`") == 1


# The tests of tests/test_registry.py that take one parameter per backend, as their node ids for vk.
REGISTRY_BACKEND_TESTS = (
    *(f"{name}[vk]" for name in ("test_list_is_well_formed", "test_listed_ops_are_the_backends_ops",
                                 "test_every_op_has_the_skeleton_variants",
                                 "test_every_op_has_a_stub_or_kernels_with_tolerances",
                                 "test_only_the_described_runners_were_described",
                                 "test_the_runners_own_kinds_are_described",
                                 "test_every_tt_kernel_states_its_math_fidelity_and_formats",
                                 "test_describe_without_arguments_has_one_line_per_key_of_every_variant")),
    *(f"test_a_tt_registration_that_does_not_fit_the_case_ends_the_run_before_the_device[vk-{variant}]"
      for variant in CASE_MISFITS))


@pytest.mark.parametrize("selection", ["k", "deselect", "k-collect-only"])
def test_a_selection_without_a_test_of_a_missing_runner_says_so(tmp_path, selection):
    """--backends=vk with no bk_vk, and a selection that leaves out every test of vk (-k "not vk", or --deselect of
    each): the other tests of tests/test_registry.py run and the session exits 0, and the summary section "missing
    runners and cases" says, as a statement and not a failure, that vk's runner is missing and that none of its tests
    was selected. No test stands for it, so no count of stand-ins is printed; under --collect-only, which runs
    nothing, the section says that no collected test stands for it and that none of vk's was collected."""
    build = tmp_path / "no-build"
    selected = (["-k", "not vk"] if selection.startswith("k") else
                [f"--deselect=tests/test_registry.py::{node}" for node in REGISTRY_BACKEND_TESTS])
    collect_only = selection.endswith("collect-only")
    done = pytest_session("-v", "--backends=vk", f"--build-dir={build}", f"--cases-dir={tmp_path / 'no-cases'}",
                          f"--out-dir={tmp_path / 'out'}", "tests/test_registry.py", *selected,
                          *(["--collect-only"] if collect_only else []))
    output = done.stdout + done.stderr
    assert done.returncode == 0 and (" collected" if collect_only else " passed") in output.splitlines()[-1], output
    assert "missing runners and cases" in output, output
    none = "none was collected for vk" if collect_only else "nothing ran for vk"
    assert (f"vk: runner {build / 'bin' / 'bk_vk'} is missing, and the selection (-k, -m or --deselect) left none of "
            f"its tests: {none} (a statement, not a failure)") in output, output
    assert "stand for a missing runner" not in output and "stands for a missing runner" not in output.replace(
        "no collected test stands for a missing runner", ""), output
    if collect_only:
        assert ("--collect-only: no test ran, and no collected test stands for a missing runner or missing cases"
                in output), output


def test_under_collect_only_the_summary_counts_the_collected_stand_ins(tmp_path):
    """--collect-only runs nothing: with no bk_vk, the section counts the tests collected to stand for the missing
    runner (one per module) instead of saying that none stood for it, next to the number deselected."""
    done = pytest_session("--collect-only", "-q", "--backends=vk", f"--build-dir={tmp_path / 'no-build'}",
                          f"--cases-dir={tmp_path / 'no-cases'}", f"--out-dir={tmp_path / 'out'}", *BACKEND_MODULES)
    output = done.stdout + done.stderr
    assert done.returncode == 0, output
    assert (f"--collect-only: no test ran; {len(BACKEND_MODULES)} collected tests would stand for a missing runner or "
            "missing cases") in output, output
    assert re.search(r"\d+ more tests of a missing runner deselected: one test per module and runner stands for it",
                     output), output
    assert "0 tests stand for" not in output, output


def test_a_dump_check_violation_stops_the_session_before_the_device_check(stand_ins, tmp_path):
    """A cases directory that fails the dump check (op02_softmax_ce's two cases written here: no environment.json,
    every other case missing): the session stops before collection, so before the device check and any runner."""
    for name in SPEC_CASES:
        write_spec_case(tmp_path / "cases", name, 0.3)
    done, calls = stand_ins("--backends=cuda", "tests/test_runner_case.py", "tests/test_registry.py",
                            *RUNNER_TESTS_ONLY, cases=tmp_path / "cases")
    assert done.returncode == 2, done.stdout + done.stderr
    assert calls == []
    assert "environment.json [environment]: missing" in done.stdout and "no tests ran" in done.stdout
    assert "the session is stopped before any test reads the cases" in done.stdout



# ---------------------------------------------------------------------------------------------------
# The harness's own functions (tests/conftest.py, through the fixture conftest_module) and more of Harness.check.


def test_the_runner_reads_dev_null_as_its_stdin(throwaway):
    """The runner's stdin is /dev/null, not this process's: a pipe is this process's fd 0 during the run."""
    judge, rc = throwaway("if not os.path.samestat(os.fstat(0), os.stat(os.devnull)):\n    sys.exit(5)\n" + GOOD)
    saved, (read_end, write_end) = os.dup(0), os.pipe()
    try:
        os.dup2(read_end, 0)
        result = outcome(judge.check, rc)
    finally:
        os.dup2(saved, 0)
        for descriptor in (saved, read_end, write_end):
            os.close(descriptor)
    assert result == ("passed", "")


@pytest.mark.parametrize("layout", ["the-case", "around-the-case", "in-the-case"])
def test_an_output_directory_over_its_case_fails_before_the_run(harness, tmp_path, layout):
    """The run's output directory <out>/fake/op02_softmax_ce/passthrough/tiny is the case directory, holds it, or
    lies in it: the run fails before the directory is emptied, and the case keeps every file."""
    source = write_case(tmp_path / "source", 0.3)
    run_out = tmp_path / "out" / "fake" / OP / "passthrough" / CASE
    case_in_cases = tmp_path / "cases" / OP / CASE
    out_dir, case_dir = {"the-case": (tmp_path / "out", run_out),
                         "around-the-case": (tmp_path / "out", run_out / "inner" / CASE),
                         "in-the-case": (case_in_cases / "runs", case_in_cases)}[layout]
    shutil.copytree(source, case_dir)
    before = {path.name: path.read_bytes() for path in case_dir.iterdir()}
    script = tmp_path / "runner.py"
    script.write_text(RUNNER + GOOD + "\n")
    judge = harness.isolated(out_dir, warmup=WARMUP, iters=ITERS, timeout=60.0)
    rc = judge.runner_case("fake", (sys.executable, str(script)), PASSTHROUGH, case_dir)
    assert "overlaps the case directory" in failure(judge, rc)
    assert {path.name: path.read_bytes() for path in case_dir.iterdir() if path.is_file()} == before


def test_a_runner_that_prints_tens_of_megabytes_is_read_in_bounded_memory(throwaway):
    """40 MiB on stderr, then the sentinel: an xfail, found as the true last line, while the harness holds at most a
    few MiB (tracemalloc's peak); the same output with exit 1 fails with the tail and the true line count."""
    body = r"""
        line = b"x" * 1023 + b"\n"
        for _ in range(40 * 1024):
            sys.stderr.buffer.write(line)
        sys.stderr.buffer.flush()
        print(LAST, file=sys.stderr)
        sys.exit(CODE)
    """
    sentinel = f"BK_NOT_IMPLEMENTED op={OP} variant=stub"
    for last, code, expected in (("SENTINEL", 2, ("xfailed", sentinel)), ("'bk: error: lost'", 1, None)):
        judge, rc = throwaway(body.replace("LAST", last).replace("CODE", str(code)), STUB)
        tracemalloc.start()
        try:
            result = outcome(judge.check, rc)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 8 * 2**20, peak
        if expected:
            assert result == expected
        else:
            assert result[0] == "failed" and len(result[1]) < 2 * 64 * 1024
            assert "stderr, last 20 of 40961 lines:" in result[1] and result[1].endswith("    bk: error: lost")


def test_a_last_stderr_line_longer_than_the_tail_is_not_the_sentinel(throwaway):
    """The sentinel at the end of a 100 kB line: the true last line is not the sentinel, and the kept tail does not
    pretend it is."""
    judge, rc = throwaway("print('y' * 100000 + SENTINEL, file=sys.stderr)\nsys.exit(2)", STUB)
    assert "exit 2 without the sentinel" in failure(judge, rc)


def stub_config(conftest_module, plugin=True, reporter=None, **options):
    """A stand-in for pytest's config, for the conftest functions that read options and the stash; reporter
    stands in for the terminal reporter (None: there is none). Its --out-dir is out/stub-config, never written,
    so that it overlaps no cases directory the session may have been given in out/."""
    values = {"backends": "fake", "build_dir": None, "cases_dir": None,
              "out_dir": str(REPOSITORY / "out" / "stub-config"), "warmup": 10, "iters": 100,
              "allow_missing_backend": False, "runner_timeout": 600.0, "fake_runner": None, "collectonly": False,
              **options}
    return SimpleNamespace(getoption=values.__getitem__, invocation_params=SimpleNamespace(dir=REPOSITORY),
                           stash=pytest.Stash(),
                           pluginmanager=SimpleNamespace(hasplugin=lambda name: plugin,
                                                         get_plugin=lambda name: reporter))


@pytest.mark.parametrize("line, says", [
    ("op02_softmax_ce passthrough passthrough fp32", "not five fields"),
    ("op02_softmax_ce passthrough passthrough fp32 det extra", "not five fields"),
    ("op02_softmax_ce  passthrough passthrough fp32 det", "not five fields"),
    ("op02-softmax passthrough passthrough fp32 det", "'op02-softmax' is not letters, digits and _"),
    ("op02_softmax_ce pass.through passthrough fp32 det", "'pass.through' is not letters, digits and _"),
    ("op02_softmax_ce passthrough passthrough fp-32 det", "'fp-32' is not letters, digits and _"),
    ("op02_softmax_ce naive kernal fp32 det", "kind 'kernal' is not one of"),
    ("op02_softmax_ce naive kernel fp32 deterministic", "determinism 'deterministic' is not one of"),
])
def test_parse_list_rejects_a_line_that_is_not_five_valid_fields(conftest_module, line, says):
    with pytest.raises(ValueError, match=re.escape(says)):
        conftest_module.parse_list(f"{PASSTHROUGH}\n{line}\n")
    rows = conftest_module.parse_list(f"{PASSTHROUGH}\n{KERNEL}\n")
    assert [(row.op, row.variant, row.kind, row.precision, row.determinism) for row in rows] == [
        (OP, "passthrough", "passthrough", "fp32", "det"), (OP, "naive", "kernel", "fp32", "det")]


@pytest.mark.parametrize("options, says", [
    ({"backends": "fake,metal"}, "--backends: unknown metal"),
    ({"iters": 0}, "--iters must be at least 1, got 0"),
    ({"warmup": -1}, "--warmup must be at least 0, got -1"),
    ({"runner_timeout": float("nan")}, "--runner-timeout must be a positive number of seconds, got nan"),
    ({"runner_timeout": 0.0}, "--runner-timeout must be a positive number of seconds, got 0.0"),
    ({"runner_timeout": -1.0}, "--runner-timeout must be a positive number of seconds, got -1.0"),
], ids=["unknown-backend", "iters-0", "warmup-negative", "timeout-nan", "timeout-0", "timeout-negative"])
def test_options_that_cannot_be_used_are_usage_errors(conftest_module, options, says):
    with pytest.raises(pytest.UsageError, match=re.escape(says)):
        conftest_module._options(stub_config(conftest_module, **options))
    assert conftest_module._options(stub_config(conftest_module)).backends == ("fake",)


def test_without_the_options_plugin_the_options_are_a_usage_error(conftest_module):
    with pytest.raises(pytest.UsageError, match="the runner options are not loaded"):
        conftest_module._options(stub_config(conftest_module, plugin=False))


@pytest.mark.parametrize("where", ["the-cases", "inside-the-cases", "around-the-cases", "inside-through-a-symlink"])
def test_an_out_dir_over_the_cases_is_a_usage_error(conftest_module, tmp_path, where):
    """Checked on a tiny cases directory written here, never the repository's."""
    cases = tmp_path / "cases"
    write_case(cases, 0.3)
    (tmp_path / "link").symlink_to(cases)
    out = {"the-cases": cases, "inside-the-cases": cases / OP / "runs", "around-the-cases": tmp_path,
           "inside-through-a-symlink": tmp_path / "link" / "runs"}[where]
    with pytest.raises(pytest.UsageError, match="overlap: the runs' outputs must neither be, lie in nor contain"):
        conftest_module._options(stub_config(conftest_module, cases_dir=str(cases), out_dir=str(out)))
    options = conftest_module._options(stub_config(conftest_module, cases_dir=str(cases), out_dir=str(tmp_path / "o")))
    assert (options.cases_dir, options.out_dir) == (cases, tmp_path / "o")


def test_an_out_dir_over_the_cases_stops_the_session(tmp_path):
    cases = tmp_path / "cases"
    write_case(cases, 0.3)
    done = pytest_session("--collect-only", "tests/test_registry.py", "--backends=fake", f"--cases-dir={cases}",
                          f"--out-dir={cases / OP}")
    assert done.returncode == 4 and "overlap" in done.stderr, done.stdout + done.stderr


@pytest.mark.parametrize("before", [None, "elsewhere"], ids=["unset-before", "set-before"])
def test_cases_dir_sets_bk_cases_dir_for_the_session_and_restores_it(conftest_module, monkeypatch, tmp_path, before):
    variable = case_files.CASES_DIR_VARIABLE
    if before is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, before)
    config = stub_config(conftest_module, cases_dir=str(tmp_path / "cases"), out_dir=str(tmp_path / "out"))
    conftest_module.pytest_configure(config)
    assert os.environ[variable] == str((tmp_path / "cases").resolve())
    assert case_files.cases_dir() == (tmp_path / "cases").resolve()
    conftest_module.pytest_unconfigure(config)
    assert os.environ.get(variable) == before
    config = stub_config(conftest_module, out_dir=str(tmp_path / "out"))  # no --cases-dir: the variable untouched
    conftest_module.pytest_configure(config)
    conftest_module.pytest_unconfigure(config)
    assert os.environ.get(variable) == before


SLEEP = "import time\ntime.sleep(30)\n"
MARK = "import pathlib, sys\npathlib.Path(sys.argv[0]).with_suffix('.ran').touch()\n"


@pytest.mark.parametrize("problem", ["missing-script", "cannot-start", "timeout"])
def test_a_device_check_that_cannot_run_stops_the_session_once(conftest_module, monkeypatch, tmp_path, problem):
    """The check fails to run: the session stops with the reason; asked again (the registry fixture after the
    collection), it stops with the same reason without running the check a second time."""
    config = stub_config(conftest_module)
    with monkeypatch.context() as patch:
        if problem == "missing-script":
            patch.setattr(conftest_module, "DEVICE_CHECK", tmp_path / "no-such-script.py")
        elif problem == "cannot-start":
            patch.setattr(conftest_module.sys, "executable", str(tmp_path / "no-such-python"))
        else:
            (tmp_path / "sleep.py").write_text(SLEEP)
            patch.setattr(conftest_module, "DEVICE_CHECK", tmp_path / "sleep.py")
            patch.setattr(conftest_module, "DEVICE_CHECK_TIMEOUT_S", 0.5)
        with pytest.raises(pytest.exit.Exception) as stopped:
            conftest_module.device_check(config, ["cuda"])
    says = {"missing-script": "exit 2, not every device is available", "cannot-start": "could not run (",
            "timeout": "could not run (Command"}[problem]
    assert says in str(stopped.value) and "the session is stopped, no runner was started" in str(stopped.value)
    (tmp_path / "mark.py").write_text(MARK)
    monkeypatch.setattr(conftest_module, "DEVICE_CHECK", tmp_path / "mark.py")
    with pytest.raises(pytest.exit.Exception) as again:
        conftest_module.device_check(config, ["cuda"])
    assert str(again.value) == str(stopped.value) and not (tmp_path / "mark.ran").exists()


def runner_params(conftest_module, monkeypatch, tmp_path, root, listing):
    """{id: RunnerCase} of test_runner_case for a fake runner whose `list` prints listing, on the cases root."""
    script = tmp_path / "lister.py"
    script.write_text(f"import sys\nsys.stdout.write({listing!r})\n")
    monkeypatch.setenv(case_files.CASES_DIR_VARIABLE, str(root))  # as --cases-dir does for a session
    config = stub_config(conftest_module, fake_runner=str(script), cases_dir=str(root), out_dir=str(tmp_path / "o"))
    config.stash[conftest_module.OPTIONS] = conftest_module._options(config)
    return {param.id: param for param in conftest_module.runner_cases(config)}


def _edit_manifest(path, **values):
    path.write_text(json.dumps({**json.loads(path.read_text()), **values}))


CASE_DIRECTORY_PROBLEMS = {
    # key: (change to a cases directory holding op02_softmax_ce's two spec cases, {id: (missing, text)} expected)
    "complete": (lambda root: None, {"model_b100": (False, None), "model_b128": (False, None)}),
    "a-missing-case": (lambda root: shutil.rmtree(root / OP / "model_b128"),
                       {"model_b100": (False, None), "model_b128": (True, "model_b128: missing")}),
    "an-extra-case-directory": (lambda root: shutil.copytree(root / OP / "model_b100", root / OP / "model_b64"),
                                {"model_b100": (False, None), "model_b128": (False, None),
                                 "model_b64": (False, f"model_b64: not a case of {OP}")}),
    "a-manifest-not-the-spec": (lambda root: _edit_manifest(root / OP / "model_b100" / "manifest.json",
                                                            params={"scale": 2}),
                                {"model_b100": (False, "model_b100/manifest.json: params"),
                                 "model_b128": (False, None)}),
    "a-stray-file": (lambda root: (root / OP / "model_b100" / "notes.txt").write_text("x"),
                     {"model_b100": (False, "files the manifest does not name: ['notes.txt']"),
                      "model_b128": (False, None)}),
    "a-missing-file": (lambda root: (root / OP / "model_b128" / "dx.f64.npy").unlink(),
                       {"model_b100": (False, None),
                        "model_b128": (False, "files the manifest names are missing: ['dx.f64.npy']")}),
    "no-case-of-the-op": (lambda root: shutil.rmtree(root / OP), {"no-cases": (True, f"no cases of {OP} in")}),
    "no-cases-directory": (lambda root: shutil.rmtree(root), {"no-cases": (True, f"no cases of {OP} in")}),
}


@pytest.mark.parametrize("change, expected", CASE_DIRECTORY_PROBLEMS.values(), ids=CASE_DIRECTORY_PROBLEMS.keys())
def test_the_cases_of_a_listed_op_are_checked_against_the_spec(conftest_module, monkeypatch, tmp_path, change,
                                                               expected):
    """tests/case_files.dump_problems() in the parameters: each problem of a listed op's cases replaces the
    parameter it concerns (a missing case: missing, a skip with --allow-missing-backend; any other: failing); no
    case of the op at all keeps the one no-cases parameter. The other ops (none here) are not this test's."""
    root = tmp_path / "cases"
    for name in SPEC_CASES:
        write_spec_case(root, name, 0.3)
    change(root)
    params = runner_params(conftest_module, monkeypatch, tmp_path, root, PASSTHROUGH + "\n")
    assert sorted(params) == sorted(f"fake/{OP}/passthrough/{name}" for name in expected)
    for name, (missing, text) in expected.items():
        param = params[f"fake/{OP}/passthrough/{name}"]
        assert param.missing == missing, (name, param)
        assert (param.problem is None) == (text is None) and (text is None or text in param.problem), (name, param)


def test_a_problem_of_no_op_is_its_own_failing_parameter(conftest_module, monkeypatch, tmp_path):
    root = tmp_path / "cases"
    for name in SPEC_CASES:
        write_spec_case(root, name, 0.3)
    (root / "junk").mkdir()
    params = runner_params(conftest_module, monkeypatch, tmp_path, root, PASSTHROUGH + "\n")
    assert "not an op of ref/case_spec.py's OPS" in params["cases/junk"].problem and not params["cases/junk"].missing
    assert params[f"fake/{OP}/passthrough/model_b100"].problem is None


@pytest.mark.parametrize("listing, says", [("", "printed no (op, variant)"),
                                           ("x" * (1024 * 1024 + 1), "bytes, more than 1048576")],
                         ids=["nothing", "more-than-the-limit"])
def test_a_list_that_prints_nothing_or_too_much_is_a_list_error(conftest_module, monkeypatch, tmp_path, listing, says):
    root = tmp_path / "cases"
    write_spec_case(root, SPEC_CASES[0], 0.3)
    params = runner_params(conftest_module, monkeypatch, tmp_path, root, listing)
    assert list(params) == ["fake/list-error"]
    assert says in params["fake/list-error"].problem and not params["fake/list-error"].missing


def test_no_device_check_for_a_runner_file_that_cannot_be_executed(conftest_module, monkeypatch, tmp_path):
    """bk_cuda is there but not executable: no device check, and a list-error; executable: checked, then listed."""
    runner = tmp_path / "build" / "bin" / "bk_cuda"
    runner.parent.mkdir(parents=True)
    runner.write_text(f"#!/bin/sh\necho '{PASSTHROUGH}'\n")
    runner.chmod(0o644)
    checked = []
    monkeypatch.setattr(conftest_module, "device_check", lambda config, backends: checked.append(list(backends)))
    for executable in (False, True):
        runner.chmod(0o755 if executable else 0o644)
        config = stub_config(conftest_module, backends="cuda", build_dir=str(tmp_path / "build"))
        config.stash[conftest_module.OPTIONS] = conftest_module._options(config)
        found = conftest_module.discover(config)["cuda"]
        if executable:
            assert checked == [["cuda"]] and found.problem is None and found.rows
        else:
            assert checked == [] and "cannot be started" in found.problem and not found.missing


class LinesReporter:
    """A stand-in for pytest's terminal reporter: the lines written, a section as "== <title>"."""

    def __init__(self):
        self.lines = []

    def write_line(self, line):
        self.lines.append(line)

    def section(self, title):
        self.lines.append(f"== {title}")


@pytest.mark.parametrize("backend", ["cuda", "vk", "tt", "fake"])
def test_a_missing_runner_points_to_the_cpu_only_command(conftest_module, tmp_path, backend):
    """A missing runner of a hardware backend fails with the way to build it and the CPU-only command, also in the
    summary section; a missing fake runner (--fake-runner) with neither."""
    config = stub_config(conftest_module, backends=backend, build_dir=str(tmp_path / "build"),
                         fake_runner=str(tmp_path / "no-runner.py"))
    options = conftest_module._options(config)
    found = conftest_module._discover(backend, conftest_module.runner_path(backend, options), options)
    hint = "for the CPU-only checks, without a GPU or the Tenstorrent card: `uv run pytest --backends=fake`"
    assert found.missing and (hint in found.problem) == (backend != "fake"), found.problem
    record = conftest_module.Record(missing=[(f"test_runner_case[{backend}/no-runner]", found.problem, False)])
    reporter = LinesReporter()
    conftest_module.pytest_terminal_summary(reporter, SimpleNamespace(stash={conftest_module.RECORD: record},
                                                                      getoption={"collectonly": False}.__getitem__))
    summary_line = ("Without a GPU or the Tenstorrent card, run the CPU-only checks: `uv run pytest --backends=fake` "
                    "(the NumPy fake runner; README, \"CPU-only checks\").")
    assert reporter.lines[0] == "== missing runners and cases"
    assert (reporter.lines[-1] == summary_line) == (backend != "fake"), reporter.lines


# ---------------------------------------------------------------------------------------------------
# The dump check (tests/conftest.py, step 0), in this process: check_tree replaced where only its result matters.


def checked_config(conftest_module, tmp_path, cases, **options):
    """(config, reporter): stub_config for the cases directory cases, with its Options and Record in the stash."""
    reporter = LinesReporter()
    config = stub_config(conftest_module, reporter=reporter, cases_dir=str(cases), out_dir=str(tmp_path / "out"),
                         **options)
    config.stash[conftest_module.OPTIONS] = conftest_module._options(config)
    config.stash[conftest_module.RECORD] = conftest_module.Record()
    return config, reporter


@pytest.mark.parametrize("state", ["missing", "empty", "a-file", "collect-only"])
def test_no_dump_check_without_cases_or_under_collect_only(conftest_module, monkeypatch, tmp_path, state):
    """A missing, empty or non-directory cases directory: one line says the check was not run; --collect-only:
    nothing at all. check_tree is never called."""
    cases = tmp_path / "cases"
    if state == "empty":
        cases.mkdir()
    elif state == "a-file":
        cases.write_text("")
    elif state == "collect-only":
        write_case(cases, 0.3)
    called = []
    monkeypatch.setattr(conftest_module, "check_tree", called.append)
    config, reporter = checked_config(conftest_module, tmp_path, cases, collectonly=state == "collect-only")
    conftest_module.dump_check(config)
    assert called == []
    why = {"missing": "missing", "empty": "empty", "a-file": "not a directory"}.get(state)
    assert reporter.lines == ([] if why is None else [f"ref.dump --check {cases}: not run, the cases directory is "
                                                      f"{why} (the tests that read the cases fail on that)"])


@pytest.mark.parametrize("count", [1, 20, 21, 63])
def test_a_dump_check_violation_stops_the_session_with_the_first_violations(conftest_module, monkeypatch, tmp_path,
                                                                            count):
    """Violations: pytest.exit with exit 2, the count, the first DUMP_CHECK_SHOWN violations, how many more, and
    the command that prints them all; the notes are kept for the summary."""
    cases = tmp_path / "cases"
    write_case(cases, 0.3)
    violations = [Violation(f"{OP}/case{index}", "finite", "dx.f32.npy", "1 of 12 elements are NaN or Inf")
                  for index in range(count)]
    monkeypatch.setattr(conftest_module, "check_tree", lambda root: (violations, [], 2, ["note: another numpy"]))
    config, reporter = checked_config(conftest_module, tmp_path, cases)
    with pytest.raises(pytest.exit.Exception) as stopped:
        conftest_module.dump_check(config)
    assert stopped.value.returncode == pytest.ExitCode.INTERRUPTED and reporter.lines == []
    first, *shown, last = str(stopped.value).splitlines()
    assert re.fullmatch(rf"ref\.dump --check {re.escape(str(cases))}: {count} violations?, 2 case directories "
                        r"checked in \d+\.\d s; the session is stopped before any test reads the cases "
                        r"\(CONTEXT §1\.5\)", first), first
    assert shown == [f"    {violation.line()}" for violation in violations[:20]]
    command = f"`uv run python -m ref.dump --check {shlex.quote(str(cases))}` prints them all"
    assert last == (f"    ... {count - 20} more; {command}" if count > 20 else f"    {command}")
    assert config.stash[conftest_module.RECORD].dump_notes == ["note: another numpy"]


def test_a_dump_check_that_cannot_run_stops_the_session(conftest_module, monkeypatch, tmp_path):
    cases = tmp_path / "cases"
    write_case(cases, 0.3)

    def broken(root):
        raise PermissionError(13, "Permission denied", str(root / OP))

    monkeypatch.setattr(conftest_module, "check_tree", broken)
    config, _ = checked_config(conftest_module, tmp_path, cases)
    with pytest.raises(pytest.exit.Exception) as stopped:
        conftest_module.dump_check(config)
    assert stopped.value.returncode == pytest.ExitCode.INTERRUPTED
    assert str(stopped.value).startswith(f"ref.dump --check {cases} could not run (PermissionError: ")
    assert str(stopped.value).endswith("the session is stopped before any test reads the cases (CONTEXT §1.5)")


def test_a_dump_check_that_passes_reports_one_line_and_its_notes_in_the_summary(conftest_module, monkeypatch,
                                                                                 tmp_path):
    cases = tmp_path / "cases"
    write_case(cases, 0.3)
    note = "note: environment.json records another environment than this one (numpy: ...)"
    monkeypatch.setattr(conftest_module, "check_tree", lambda root: ([], [], 3, [note]))
    config, reporter = checked_config(conftest_module, tmp_path, cases)
    conftest_module.dump_check(config)
    (line,) = reporter.lines
    assert re.fullmatch(rf"ref\.dump --check {re.escape(str(cases))}: no violation, 3 case directories checked in "
                        r"\d+\.\d s; 1 note in the summary", line), line
    conftest_module.pytest_terminal_summary(reporter, config)
    assert reporter.lines[1:] == ["== dump check notes (ref.dump --check: information, not violations)", note]


# ---------------------------------------------------------------------------------------------------
# Tolerance overrides (tests/tolerances.py, OVERRIDES), fabricated here: the judgement of a kernel variant, the
# summary section "tolerance overrides" and the fixture override_report.

LOOSE = f"{OP} loose kernel fp32 det"
FAKE_KEY = ("fake", "fp32", "det")
LOOSE_DX = tolerances.Override(Tol(ref="fp32", bound=tolerances.isclose(1e-4, 1e-5)),
                               "fabricated: a correct but less accurate dx")
DX_OFF = "write_outputs(lambda n, a: a + np.float32({offset}) if n == 'dx' else a)\nwrite_timing()"


@pytest.mark.parametrize("line, offset, wanted", [
    (LOOSE, 1e-6, None),
    (KERNEL, 1e-6, "dx: compare() under Tol(ref='fp32', bound=isclose(rtol=5e-07, atol=1.6e-09)): reason "),
    (LOOSE, 1e-3, "dx: compare() under Tol(ref='fp32', bound=isclose(rtol=0.0001, atol=1e-05)) (the override of "
                  "variant loose, in place of Tol(ref='fp32', bound=isclose(rtol=5e-07, atol=1.6e-09))): reason "),
], ids=["override-passes", "another-variant-has-the-tables-entry", "override-fails-and-says-so"])
def test_a_kernel_is_judged_under_its_variants_override(throwaway, monkeypatch, line, offset, wanted):
    """dx 1e-6 off (dx about 0.3): within the override of variant loose, not within the table's entry, which judges
    the variant naive; 1e-3 off fails the override too, and the failure names it."""
    monkeypatch.setattr(tolerances, "OVERRIDES", {FAKE_KEY: {(OP, "loose", "dx"): LOOSE_DX}})
    judge, rc = throwaway(DX_OFF.format(offset=offset), line)
    if wanted is None:
        assert outcome(judge.check, rc) == ("passed", "")
    else:
        problems = failure(judge, rc).split("\n`")[0].splitlines()
        assert len(problems) == 1 and problems[0].startswith(wanted), problems


def test_a_skeleton_kind_never_uses_an_override(throwaway, monkeypatch):
    """An override under the variant name zeros (invalid, fabricated) that zeros would pass: the zeros check still
    looks up the table's entry, which zeros fail, so the run passes."""
    everything = tolerances.Override(Tol(ref="fp32", bound=tolerances.isclose(10.0, 10.0)), "fabricated")
    monkeypatch.setattr(tolerances, "OVERRIDES", {FAKE_KEY: {(OP, "zeros", name): everything
                                                             for name in ("loss", "dx")}})
    judge, rc = throwaway("write_outputs(lambda name, array: np.zeros_like(array))\nwrite_timing()", ZEROS)
    assert outcome(judge.check, rc) == ("passed", "")


def summary_config(conftest_module, backends, listing=None, missing=False):
    """stub_config with the Options of backends and a Record; with listing, the Discovery of each backend: its
    runner lists listing (missing: no runner)."""
    config = stub_config(conftest_module, backends=backends)
    config.stash[conftest_module.OPTIONS] = conftest_module._options(config)
    config.stash[conftest_module.RECORD] = conftest_module.Record()
    if listing is not None:
        config.stash[conftest_module.DISCOVERY] = {
            backend: conftest_module.Discovery(backend, Path("bk"), problem="missing", missing=True) if missing
            else conftest_module.Discovery(backend, Path("bk"), rows=conftest_module.parse_list(listing))
            for backend in config.stash[conftest_module.OPTIONS].backends}
    return config


def overrides_section(conftest_module, config):
    reporter = LinesReporter()
    conftest_module._overrides_section(reporter, config, config.stash[conftest_module.RECORD])
    return reporter.lines


SECTION = "== tolerance overrides (tests/tolerances.py, OVERRIDES: in force in this session)"
LOOSE_LINE = ("(fake, fp32, det) op02_softmax_ce variant loose, output dx: isclose(rtol=0.0001, atol=1e-05) against "
              "fp32 in place of isclose(rtol=5e-07, atol=1.6e-09) against fp32")


def test_the_overrides_section_lists_each_override_its_use_and_what_it_admits(conftest_module, monkeypatch):
    other = tolerances.Override(Tol(ref="fp32", bound=tolerances.isclose(1e-3, 1e-3)), "fabricated: another")
    welford = tolerances.Override(Tol(ref="fp64", bound=tolerances.isclose(1e-5, 0.0)), "fabricated: Welford")
    monkeypatch.setattr(tolerances, "OVERRIDES", {
        FAKE_KEY: {(OP, "loose", "dx"): LOOSE_DX, (OP, "loose", "loss"): other, (OP, "atomic", "dx"): other,
                   (OP, "unlisted", "dx"): other, ("op03_bn_fwd", "welford", "var"): welford},
        ("cuda", "fp64", "det"): {(OP, "loose", "dx"): LOOSE_DX}})  # a key without a table
    config = summary_config(conftest_module, "fake", f"{LOOSE}\n{OP} atomic kernel fp32 nondet\n")
    report = conftest_module.OverrideReport(config.stash[conftest_module.RECORD])
    # In the order the candidate test might report them; the summary lists the must-fail ones first. The roles
    # are tests/fp32_candidates.py's: "loss without +1e-7" is wrong but must fail nowhere, the other two wrong
    # ones must fail everywhere.
    for computation, case, ratio in (("loss without +1e-7", "model_b100", 0.31), ("unknown", "model_b100", 0.5),
                                     ("no row-max subtraction", "model_b100", 0.4213),
                                     ("dx not divided by the batch size", "model_b128", 0.9)):
        report.admits(list(FAKE_KEY), OP, "loose", "dx", computation, case, ratio)
    report.admits(FAKE_KEY, "op03_bn_fwd", "welford", "var", "Welford, sequential", "stress_b100", 0.2)
    report.admits(FAKE_KEY, "op03_bn_fwd", "welford", "var", "one-pass variance, pairwise sums", "benign_b100", 0.3)
    report.admits(FAKE_KEY, "op03_bn_fwd", "welford", "var", "one-pass variance, pairwise sums", "stress_b100", 0.894)
    assert overrides_section(conftest_module, config) == [
        SECTION,
        LOOSE_LINE,
        "    reason: fabricated: a correct but less accurate dx",
        "    listed: used: the fake runner lists op02_softmax_ce loose, a kernel under this key",
        "    admits (must fail under the table): no row-max subtraction on model_b100 (dx, ratio 0.421)",
        "    admits (must fail under the table): dx not divided by the batch size on model_b128 (dx, ratio 0.9)",
        "    admits (not detectable under the table): loss without +1e-7 on model_b100 (dx, ratio 0.31)",
        "    admits (not a computation of tests/fp32_candidates.py for op02_softmax_ce): unknown on model_b100 (dx, "
        "ratio 0.5)",
        "(fake, fp32, det) op02_softmax_ce variant loose, output loss: isclose(rtol=0.001, atol=0.001) against fp32 "
        "in place of isclose(rtol=5.2e-07, atol=1.5e-06) against fp32",
        "    reason: fabricated: another",
        "    listed: used: the fake runner lists op02_softmax_ce loose, a kernel under this key",
        "    admits: no wrong computation recorded by the candidate tests that ran in this session",
        "(fake, fp32, det) op02_softmax_ce variant atomic, output dx: isclose(rtol=0.001, atol=0.001) against fp32 "
        "in place of isclose(rtol=5e-07, atol=1.6e-09) against fp32",
        "    reason: fabricated: another",
        "    listed: not used by any listed variant (op02_softmax_ce atomic is listed as kernel fp32 nondet)",
        "    admits: no wrong computation recorded by the candidate tests that ran in this session",
        "(fake, fp32, det) op02_softmax_ce variant unlisted, output dx: isclose(rtol=0.001, atol=0.001) against "
        "fp32 in place of isclose(rtol=5e-07, atol=1.6e-09) against fp32",
        "    reason: fabricated: another",
        "    listed: not used by any listed variant",
        "    admits: no wrong computation recorded by the candidate tests that ran in this session",
        "(fake, fp32, det) op03_bn_fwd variant welford, output var: isclose(rtol=1e-05, atol=0.0) against fp64 in "
        "place of isclose(rtol=1.8e-07, atol=0.0) against fp64",
        "    reason: fabricated: Welford",
        "    listed: not used by any listed variant",
        "    admits (must fail under the table): one-pass variance, pairwise sums on stress_b100 (var, ratio 0.894)",
        "    admits (not detectable under the table): one-pass variance, pairwise sums on benign_b100 (var, ratio "
        "0.3)",
        "    admits (a correct computation the table rejects): Welford, sequential on stress_b100 (var, ratio 0.2)",
        "(cuda, fp64, det) op02_softmax_ce variant loose, output dx: isclose(rtol=0.0001, atol=1e-05) against fp32 "
        "in place of no table entry",
        "    reason: fabricated: a correct but less accurate dx",
        "    listed: backend not requested",
        "    admits: no wrong computation recorded by the candidate tests that ran in this session"]


@pytest.mark.parametrize("listing, missing, use", [
    (None, False, "not known: no runner was listed in this session (no runner test was collected)"),
    ("", True, "not used by any listed variant: the fake runner is missing"),
], ids=["no-runner-listed", "runner-missing"])
def test_an_override_whose_use_is_not_known_or_whose_runner_is_missing(conftest_module, monkeypatch, listing,
                                                                       missing, use):
    """Also: no candidate test ran (no override_report), so nothing was evaluated."""
    monkeypatch.setattr(tolerances, "OVERRIDES", {FAKE_KEY: {(OP, "loose", "dx"): LOOSE_DX}})
    config = summary_config(conftest_module, "fake", listing, missing)
    assert overrides_section(conftest_module, config) == [
        SECTION, LOOSE_LINE, "    reason: fabricated: a correct but less accurate dx", f"    listed: {use}",
        "    admits: not evaluated in this session (no candidate test ran)"]


def test_no_overrides_section_without_an_override(conftest_module, monkeypatch):
    monkeypatch.setattr(tolerances, "OVERRIDES", {})
    config = summary_config(conftest_module, "fake", f"{LOOSE}\n")
    conftest_module.OverrideReport(config.stash[conftest_module.RECORD]).admits(FAKE_KEY, OP, "loose", "dx", "x",
                                                                                "model_b100", 1.0)
    assert overrides_section(conftest_module, config) == []
    reporter = LinesReporter()
    conftest_module.pytest_terminal_summary(reporter, config)
    assert reporter.lines == []


def test_override_report_is_a_session_fixture():
    """The candidate tests of tests/test_tolerances.py request it by this name; one instance per session."""
    done = pytest_session("--fixtures", "-v", "tests/test_registry.py")
    assert done.returncode == 0, done.stdout + done.stderr
    assert re.search(r"^override_report \[session scope\] -- tests/conftest\.py:\d+$", done.stdout, re.MULTILINE), \
        done.stdout

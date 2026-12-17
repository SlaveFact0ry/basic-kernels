"""The runner tests: every requested runner x listed (op, variant) x case, one run each, judged by the outcome table
of tests/conftest.py (blueprint "pytest Discovery and Outcomes", "Registry and Variant Kinds"; CONTEXT §1.5, §8).

test_runner_case is parametrised by tests/conftest.py, id backend/op/variant/case. With --backends=fake every
passthrough passes, every zeros passes (its comparison fails as required), every stub is an xfail.

The tests after it check the judging itself, Harness.check, on throwaway runners: small Python scripts written
here that misbehave in one way each, run on a tiny case of op02_softmax_ce (outputs loss (1,) and dx (4, 3))
written into a temporary directory, so that they need no dumped cases. They call Harness.check directly; the
outcome of whole pytest sessions (the counts, the skips of --allow-missing-backend, the collection error without
parameters) is tests/test_harness_meta.py's (task 024).

Then tests start pytest sessions in subprocesses for two things a single test cannot see: that a path option
written as two arguments (`--build-dir DIR`) is the option's value and not a test path (tests/runner_options.py),
and when the device check runs (tests/conftest.py, step 1), with stand-ins for nvidia-smi and bk_cuda that log
each call, so that no session here reads or uses a real device. The last tests call the conftest's own functions
(fixture conftest_module) with a stand-in for pytest's config: the options, BK_CASES_DIR, the device check that
cannot run, `list`, and the parameters against the case spec (tests/case_files.dump_problems()).

Every test that calls Harness.check asserts the outcome it gets (outcome(): passed, failed, skipped or xfailed),
so that a harness that skipped where it must fail fails the test instead of skipping it.
"""

import itertools
import json
import os
import re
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

from tests import case_files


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

# The start of every throwaway runner; the test's body follows. It handles `run` only.
RUNNER = '''\
import json, os, signal, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # no BLAS thread pool per start
import numpy as np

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


def to_bf16(array):
    """array rounded to bfloat16 (to nearest, ties to even) and back to float32."""
    bits = array.astype(np.float32).view(np.uint32).astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)


'''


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


@pytest.fixture
def throwaway(tmp_path, harness):
    """make(body, line, backend, dx_scale, manifest, drop, **changes) -> (harness, runner case): a throwaway runner
    that runs body, listed as line for backend, on the tiny case (its manifest updated with manifest, without the
    keys in drop), judged by a copy
    of the session's harness with its own output directory and record, --warmup 10, --iters 4 and changes."""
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
        return judge, judge.runner_case(backend, (sys.executable, str(script)), line, case_dir)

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
    judge, rc = throwaway("write_outputs(lambda name, array: to_bf16(array))\nwrite_timing()", BF16)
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
    deadline = time.monotonic() + 5
    while alive(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not alive(child)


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
    # A kernel of bk_cuda: tests/tolerances.py has no cuda key yet, so these runs also fail on "no tolerance";
    # the test checks the timing.json line (and test_a_device_timer_that_keeps_the_schema the absence of one).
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
    "vk-without-spec": (KERNEL, "vk", "write_timing(**VK)", "missing 'spec'"),
    "vk-spec-not-an-object": (KERNEL, "vk", "write_timing(**VK, spec=[64])", "\"spec\" is [64]"),
}
DEVICE_TIMINGS = '''
CUDA = {"backend": "cuda", "timer": "cudaEvent", "iters_ms": [1.0, 2.0, 4.0, 3.0], "median_ms": 2.5,
        "host_wall_ms": 2.75}
VK = {**CUDA, "backend": "vk", "timer": "vk_timestamp"}
'''


@pytest.mark.parametrize("line, backend, timing, says", TIMING_FAILURES.values(), ids=TIMING_FAILURES.keys())
def test_a_timing_json_out_of_the_schema_fails(throwaway, line, backend, timing, says):
    judge, rc = throwaway(f"{DEVICE_TIMINGS}\nwrite_outputs()\n{timing}", line, backend)
    assert says in failure(judge, rc)


@pytest.mark.parametrize("backend, timing", [("cuda", "write_timing(**CUDA)"),
                                             ("vk", "write_timing(**VK, spec={'0': 64})")])
def test_a_device_timer_that_keeps_the_schema(throwaway, backend, timing):
    """A kernel's timing.json with its backend's timer: no timing.json problem (the run fails on "no tolerance"
    alone, as tests/tolerances.py has no key of these backends yet)."""
    judge, rc = throwaway(f"{DEVICE_TIMINGS}\nwrite_outputs()\n{timing}", KERNEL, backend)
    problems = failure(judge, rc).split("\n`")[0].splitlines()
    assert problems and all(": no tolerance: tests/tolerances.py: no PROVISIONAL key" in line for line in problems)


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


def test_the_output_directory_is_emptied_before_the_run(throwaway):
    judge, rc = throwaway(GOOD)
    out = judge.out_dir / "fake" / OP / "passthrough" / CASE
    out.mkdir(parents=True)
    (out / "dx.npy").write_bytes(b"left by an earlier run")
    (out / "timing.json").write_text("{}")
    (out / "notes.txt").write_text("left by an earlier run")
    assert outcome(judge.check, rc) == ("passed", "")
    assert sorted(path.name for path in out.iterdir()) == ["dx.npy", "loss.npy", "timing.json"]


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
    """`pytest -p no:cacheprovider <args>` in cwd, without PYTEST_ADDOPTS and BK_BUILD_DIR, with env added."""
    assert PYTEST.is_file(), PYTEST
    environment = {key: value for key, value in os.environ.items() if key not in ("PYTEST_ADDOPTS", "BK_BUILD_DIR")}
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
    """session(*args, gpu="free" or "busy", runner=True) -> (completed process, log lines): a session with the
    stand-in nvidia-smi first on PATH and --build-dir=<a directory with the stand-in bk_cuda, if runner>."""
    stand_in_files = {tmp_path / "path" / "nvidia-smi": NVIDIA_SMI, tmp_path / "build" / "bin" / "bk_cuda": BK_CUDA}
    for path, text in stand_in_files.items():
        path.parent.mkdir(parents=True)
        path.write_text(text)
        path.chmod(0o755)
    (tmp_path / "empty").mkdir()
    log = tmp_path / "calls.log"

    def session(*args, gpu="free", runner=True):
        log.unlink(missing_ok=True)
        build = tmp_path / ("build" if runner else "empty")
        done = pytest_session(f"--build-dir={build}", *args,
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


@pytest.mark.parametrize("tests", [["tests/test_runner_case.py", "tests/test_registry.py"], ["tests/test_registry.py"]],
                         ids=["at-collection", "at-the-registry-fixture"])
def test_a_busy_device_stops_the_session_before_the_runner_starts(stand_ins, tests):
    done, calls = stand_ins("--backends=cuda", *tests, gpu="busy")
    assert done.returncode == 2, done.stdout + done.stderr
    assert calls[:2] == DEVICE_CHECK_CALLS and not any(call.startswith("bk_cuda") for call in calls)
    output = done.stdout + done.stderr
    assert "not every device is available; the session is stopped, no runner was started" in output
    assert "busy: compute process" in output and " passed" not in output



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


def stub_config(conftest_module, plugin=True, **options):
    """A stand-in for pytest's config, for the conftest functions that read options and the stash."""
    values = {"backends": "fake", "build_dir": None, "cases_dir": None, "out_dir": None, "warmup": 10, "iters": 100,
              "allow_missing_backend": False, "runner_timeout": 600.0, "fake_runner": None, **options}
    return SimpleNamespace(getoption=values.__getitem__, invocation_params=SimpleNamespace(dir=REPOSITORY),
                           stash=pytest.Stash(),
                           pluginmanager=SimpleNamespace(hasplugin=lambda name: plugin, get_plugin=lambda name: None))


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

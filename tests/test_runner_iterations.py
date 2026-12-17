"""The iteration path of the C++ runners (CONTEXT §7, and tests/conftest.py's runner contract): a kernel, and every
kind but stub under --selftest skip-op, runs its prepare once and then, for each of the --warmup and --iters iterations,
a reset outside the device timer (every in-place tensor restored from a device copy of its input, every other output
filled with 0xFF bytes, a float32 NaN) and the op body inside it, left out under skip-op; the outputs are those of
the last iteration, and a skip-op run writes timer "none" with no times.

Each test takes one requested backend through the fixture listed (tests/conftest.py: the runner and its `list`, after
the session's device check). A missing runner fails the first test of the module (a skip with
--allow-missing-backend), which stands for it, and the others are deselected (tests/conftest.py,
one_stand_in_per_module). The fake runner has no iteration path: for it, each test asserts only that it has none,
that it lists no kernel and refuses --selftest (iteration_command).

- The poison: every case of op01_relu_fwd, whose output is not in place, under skip-op gives an output of 0xFF bytes
  only, with passthrough and with zeros. The device buffers are zero-filled when allocated, so a missing poison would
  leave zeros (and a body that ran would leave the fp32 expected values or zeros).
- The restore: op00_saxpy's n1x (y in place) and an op01_adam case (p, m, v in place) under skip-op give every output
  equal to its input bit for bit, for every listed variant of the op. Nothing writes the tensors under skip-op, so
  this shows that the restore copies the input back, not that it runs: test_the_restore_is_needed_for_saxpy_to_pass
  shows that.
- Kernel runs: op00_saxpy naive with --warmup 0 --iters 1 and other counts passes Harness.check (the outcome table,
  timing.json's schema for a device timer); its times are positive. It also passes on cases written here whose sizes
  leave a last, partial block, which the dumped cases do not (test_saxpy_writes_the_last_partial_block).
- The check runner, <build>/checks/bk_<backend>_iteration_checks: a copy of the runner with the variants of
  backends/<backend>/checks/iteration_variants.* (a backend without one fails here; its stage adds it). A kernel that
  writes nothing fails the comparison: NaN where its output is not in place, its input where it is. "Not
  implemented" from prepare or launch is exit 2 with the sentinel, an xfail, also under skip-op for prepare. A
  launch the device refuses, alloc outside prepare, a tensor the case lacks and the wrong element type are exit 1
  with one line on stderr, "<op> <variant>: " before the reason. Under skip-op a launch that is not implemented is
  never called (exit 0). The output is the last iteration's: a variant that writes its launch count gives
  --warmup + --iters. The timed interval, bounded from below: a kernel that keeps the device busy for SPIN_MS has
  device times of at least that; and from above: on tensors of LARGE elements an empty launch's interval is at most
  EMPTY_FRACTION of one copy of the in-place tensor and of one fill of the other output, so that a restore or a
  poison moved into the interval fails.
"""

import json
import shutil
import statistics
import subprocess

import numpy as np
import pytest

from ref.case_spec import BACKENDS as CPP_BACKENDS
from tests import case_files
from tests.compare import Refs, compare
from tests.test_fake_runner import manifest_of
from tests.test_runner_case import outcome
from tests.tolerances import lookup

TIMEOUT = 120  # seconds; a run here takes about one
SENTINEL = "BK_NOT_IMPLEMENTED op={op} variant={variant}"
POISON = 0xFF  # every byte of an output that is not in place, at the start of every iteration
SPIN_MS = 2.0  # the device time of the check variant spin_2ms (backends/cuda/checks/iteration_variants.cu)
# The timed interval from above (test_the_timed_interval_holds_neither_restore_nor_poison). Measured on the RTX 3090
# with CUDA 12.4, median of 20 iterations: an empty launch's interval 0.0031 ms; one device-to-device copy of a
# tensor of 2**24 float32 (64 MiB) 0.163 ms, one fill of it 0.079 ms: ratios 0.019 and 0.039, so the bound 0.25
# leaves more than six times the measured ratio. At 2**22 elements the fill ratio is 0.14, too close to a bound.
LARGE = 2**24
EMPTY_FRACTION = 0.25

RELU = "op01_relu_fwd"  # one input x, one output out (not in place)
SAXPY = "op00_saxpy"  # y in place
ADAM = ("op01_adam", "W2")  # p, m, v in place, and no other output
RELU_CASES = sorted(name for op, name in case_files.spec_cases() if op == RELU)


def write_case(root, op, name, inputs, outputs, params, values=None):
    """root/op/name, a case with a manifest of CONTEXT §6's eight keys: inputs {name: float32 array}, written as
    <name>.npy; outputs {name: shape}; params {name: number}. values {output: (fp32 array, fp64 array)} writes the
    expected files; without it only their manifest entries exist, for a kernel run, which reads none of them."""
    path = root / op / name
    path.mkdir(parents=True)
    manifest = {"op": op, "case": name, "seed": 0, "ref_commit": "", "layout": "NCHW",
                "inputs": {key: {"file": f"{key}.npy", "dtype": "float32", "shape": list(array.shape)}
                           for key, array in inputs.items()},
                "expected": {key: {"fp64": f"{key}.f64.npy", "fp32": f"{key}.f32.npy", "shape": list(shape)}
                             for key, shape in outputs.items()},
                "params": params}
    (path / "manifest.json").write_text(json.dumps(manifest))
    for key, array in inputs.items():
        np.save(path / f"{key}.npy", array)
    for key, (fp32, fp64) in (values or {}).items():
        np.save(path / f"{key}.f32.npy", fp32.astype(np.float32))
        np.save(path / f"{key}.f64.npy", fp64.astype(np.float64))
    return path


def case_dir(op, name):
    path = case_files.cases_dir() / op / name
    assert (path / "manifest.json").is_file(), f"{path} is missing ({case_files.missing_message()})"
    return path


def describe(done):
    return f"{' '.join(map(str, done.args))}: exit {done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}"


def run(command, op, variant, case, out, *options):
    return subprocess.run([*map(str, command), "run", op, "--variant", variant, "--case", str(case), "--out",
                           str(out), *options], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=TIMEOUT)


def iteration_command(found, tmp_path):
    """The runner's command if it has the iteration path (the C++ runners). The fake runner has none: assert that it
    lists no kernel and refuses --selftest skip-op (exit 1), and return None."""
    if found.backend in CPP_BACKENDS:
        return found.command
    assert not [row for row in found.rows if row.kind == "kernel"]
    done = run(found.command, RELU, "passthrough", case_dir(RELU, RELU_CASES[0]), tmp_path / "out", "--selftest",
               "skip-op")
    assert done.returncode == 1 and "--selftest" in done.stderr.splitlines()[-1], describe(done)
    return None


def check_command(found):
    """The check runner of found's backend, next to its build's bin/ directory."""
    path = found.runner.parent.parent / "checks" / f"bk_{found.backend}_iteration_checks"
    assert path.is_file(), f"{path} is missing: it is built with the runner (backends/{found.backend}/checks/)"
    return (str(path),)


def timing_of(out):
    return json.loads((out / "timing.json").read_text())


def assert_untimed(out):
    timing = timing_of(out)
    assert (timing["timer"], timing["iters_ms"], timing["median_ms"], timing["host_wall_ms"]) == ("none", [], None,
                                                                                                    None), timing


# --- skip-op: the poison and the restore ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["passthrough", "zeros"])
@pytest.mark.parametrize("case", RELU_CASES)
def test_skip_op_poisons_every_output_that_is_not_in_place(listed, tmp_path, case, variant):
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    source, out = case_dir(RELU, case), tmp_path / "out"
    done = run(command, RELU, variant, source, out, "--selftest", "skip-op")
    assert done.returncode == 0, describe(done)
    manifest = manifest_of(source)
    for name, entry in manifest["expected"].items():
        assert name not in manifest["inputs"]
        output = np.load(out / f"{name}.npy")
        assert output.dtype == np.float32 and output.shape == tuple(entry["shape"]) and output.size > 0
        assert (output.view(np.uint8) == POISON).all(), f"{name}: {np.count_nonzero(output.view(np.uint8) != POISON)} "\
                                                        f"bytes are not {POISON:#x}"
    assert_untimed(out)


@pytest.mark.parametrize("op, case", [(SAXPY, "n1x"), ADAM], ids=["op00_saxpy-n1x", "-".join(ADAM)])
def test_skip_op_restores_every_in_place_tensor(listed, tmp_path, op, case):
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    source = case_dir(op, case)
    manifest = manifest_of(source)
    assert set(manifest["expected"]) <= set(manifest["inputs"])  # every output is in place
    variants = sorted(row.variant for row in found.rows if row.op == op and row.kind != "stub")
    assert {"passthrough", "zeros"} <= set(variants)
    for variant in variants:
        out = tmp_path / variant
        done = run(command, op, variant, source, out, "--selftest", "skip-op")
        assert done.returncode == 0, describe(done)
        for name in manifest["expected"]:
            given = np.load(source / manifest["inputs"][name]["file"])
            written = np.load(out / f"{name}.npy")
            assert given.size > 0 and written.dtype == given.dtype and written.shape == given.shape, (variant, name)
            assert written.tobytes() == given.tobytes(), (variant, name)
        assert_untimed(out)


# --- kernel runs ---------------------------------------------------------------------------------------------------


def saxpy_naive(found):
    """op00_saxpy naive's row of found's list, which every C++ runner has (CONTEXT §5)."""
    rows = [row for row in found.rows if (row.op, row.variant, row.kind) == (SAXPY, "naive", "kernel")]
    assert rows, f"{found.runner} lists no kernel {SAXPY} naive"
    return rows[0]


def line_of(row):
    return " ".join((row.op, row.variant, row.kind, row.precision, row.determinism))


def test_the_restore_is_needed_for_saxpy_to_pass(listed, harness, tmp_path):
    """saxpy updates y in place, so without the restore a run's second iteration starts from the first one's y. That
    fails the comparison: y after two saxpy steps is outside the tolerance (and the expected y is not the input y,
    which ref.dump --check guarantees). A run of two iterations, one of them warm-up, passes: the restore ran between
    them. (test_runner_case runs the same with the default 10 + 100.)"""
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    row = saxpy_naive(found)
    source = case_dir(SAXPY, "n1x")
    x, y = np.load(source / "x.npy"), np.load(source / "y.npy")
    refs = Refs(np.load(source / "y.f32.npy"), np.load(source / "y.f64.npy"))
    a = np.float32(manifest_of(source)["params"]["a"])
    tol = lookup(found.backend, row.precision, row.determinism, SAXPY, "y", variant=row.variant)
    assert not np.array_equal(refs.fp32, y)
    assert compare((a * x + y) + a * x, refs, tol).reason == "tolerance"
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=1)
    result, message = outcome(judge.check, judge.runner_case(found.backend, command, line_of(row), source))
    assert result == "passed", message


@pytest.mark.parametrize("warmup, iters", [(0, 1), (1, 2), (3, 5)])
def test_a_kernel_run_has_iters_device_times_and_their_median(listed, harness, tmp_path, warmup, iters):
    """Judged by Harness.check (timing.json: timer cudaEvent for bk_cuda, iters_ms of --iters times, median_ms their
    median, host_wall_ms); the times are also positive, and the host wall clock not shorter than the device time."""
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    source = case_dir(SAXPY, "n1x")
    judge = harness.isolated(tmp_path / "judged", warmup=warmup, iters=iters)
    rc = judge.runner_case(found.backend, command, line_of(saxpy_naive(found)), source)
    result, message = outcome(judge.check, rc)
    assert result == "passed", message
    timing = timing_of(tmp_path / "judged" / found.backend / SAXPY / "naive" / "n1x")
    assert timing["warmup"] == warmup and len(timing["iters_ms"]) == iters and min(timing["iters_ms"]) > 0
    assert timing["median_ms"] == statistics.median(timing["iters_ms"])
    assert timing["host_wall_ms"] >= timing["median_ms"] > 0


def test_a_missing_param_of_the_kernel_exits_1(listed, tmp_path):
    """op00_saxpy naive on a copy of n1x without the param a: the launch asks for it, exit 1 naming it."""
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    saxpy_naive(found)
    source = tmp_path / "n1x"
    shutil.copytree(case_dir(SAXPY, "n1x"), source)
    manifest = manifest_of(source)
    del manifest["params"]["a"]
    (source / "manifest.json").write_text(json.dumps(manifest))
    done = run(command, SAXPY, "naive", source, tmp_path / "out")
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0].startswith(f"bk_{found.backend}: error: {SAXPY} naive: ") and "params has no 'a'" in lines[0], \
        describe(done)
    assert not (tmp_path / "out" / "timing.json").exists()


# The sizes of test_saxpy_writes_the_last_partial_block, with the block of 256 threads of host/op00_saxpy_naive.cu:
# four whole blocks and 7 elements, less than one block, one element.
TAIL_SIZES = {"tail_n1031": 1031, "tail_n97": 97, "tail_n1": 1}


@pytest.mark.parametrize("name", TAIL_SIZES)
def test_saxpy_writes_the_last_partial_block(listed, harness, tmp_path, name):
    """The dumped cases of op00_saxpy (n1x, n4x: 2**20 and 2**22 elements) are whole multiples of the block, so no
    runner test reaches a last, partial block, where the kernel's bound check and the rounded-up grid matter. Cases
    written here: x and y random float32, a = 2.5, the fp32 expected y = a * x + y in float32 (NumPy, two roundings)
    and the fp64 one in float64, judged by Harness.check under the table's entry, as the runner tests judge."""
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    n = TAIL_SIZES[name]
    rng = np.random.default_rng(n)
    x, y, a = rng.standard_normal(n).astype(np.float32), rng.standard_normal(n).astype(np.float32), np.float32(2.5)
    fp64 = np.float64(a) * x.astype(np.float64) + y.astype(np.float64)
    case = write_case(tmp_path / "cases", SAXPY, name, {"x": x, "y": y}, {"y": [n]}, {"a": 2.5},
                      values={"y": (a * x + y, fp64)})
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=2)
    rc = judge.runner_case(found.backend, command, line_of(saxpy_naive(found)), case)
    result, message = outcome(judge.check, rc)
    assert result == "passed", message


# --- the check runner ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("op, case, reason", [(RELU, "relu2_b100", "nonfinite_actual"), (SAXPY, "n1x", "tolerance")],
                         ids=["not-in-place-reads-nan", "in-place-reads-the-input"])
def test_a_kernel_that_writes_nothing_fails_the_comparison(listed, harness, tmp_path, op, case, reason):
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=2)
    line = f"{op} write_nothing kernel fp32 det"
    rc = judge.runner_case(found.backend, check_command(found), line, case_dir(op, case))
    result, message = outcome(judge.check, rc)
    assert result == "failed" and f"reason {reason!r}" in message, message
    if reason == "nonfinite_actual":
        written = np.load(tmp_path / "judged" / found.backend / op / "write_nothing" / case / "out.npy")
        assert (written.view(np.uint8) == POISON).all()


@pytest.mark.parametrize("variant", ["launch_not_implemented", "prepare_not_implemented"])
def test_not_implemented_from_a_host_function_is_an_xfail(listed, harness, tmp_path, variant):
    """Exit 2 with the sentinel as the last line of stderr and no timing.json (Harness.check: an xfail of a kernel)."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=2)
    rc = judge.runner_case(found.backend, check_command(found), f"{RELU} {variant} kernel fp32 det",
                           case_dir(RELU, "relu2_b100"))
    assert outcome(judge.check, rc) == ("xfailed", SENTINEL.format(op=RELU, variant=variant))


def test_skip_op_runs_the_prepare_of_a_kernel(listed, tmp_path):
    """Under --selftest skip-op only the op body is left out: a prepare that is not implemented still ends the run."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    done = run(check_command(found), RELU, "prepare_not_implemented", case_dir(RELU, "relu2_b100"), tmp_path / "out",
               "--selftest", "skip-op")
    assert done.returncode == 2, describe(done)
    assert done.stderr.splitlines()[-1:] == [SENTINEL.format(op=RELU, variant="prepare_not_implemented")]
    assert not (tmp_path / "out").exists()


def test_skip_op_never_calls_launch(listed, tmp_path):
    """The op body that --selftest skip-op leaves out is the launch: a launch that is not implemented is never
    called, so the run exits 0 with the poison in its output and nothing timed (its prepare would still end it:
    test_skip_op_runs_the_prepare_of_a_kernel)."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "launch_not_implemented", case_dir(RELU, "relu2_b100"), out, "--selftest",
               "skip-op")
    assert done.returncode == 0 and done.stderr == "", describe(done)
    assert (np.load(out / "out.npy").view(np.uint8) == POISON).all()
    assert_untimed(out)


@pytest.mark.parametrize("warmup, iters", [(0, 3), (4, 2)])
def test_the_outputs_are_those_of_the_last_iteration(listed, tmp_path, warmup, iters):
    """count_launches writes into every element of its output how many launches its run has made. Every iteration
    starts from the poison, so the output holds the count of the launch that wrote it last: warmup + iters when the
    outputs are the last iteration's, less when they are an earlier one's."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "count_launches", case_dir(RELU, "relu2_b100"), out, "--warmup",
               str(warmup), "--iters", str(iters))
    assert done.returncode == 0, describe(done)
    written = np.load(out / "out.npy")
    assert written.size > 0 and (written == warmup + iters).all(), np.unique(written)[:5]


HOST_FUNCTION_ERRORS = {
    "too_many_threads": "cudaGetLastError) failed: cudaErrorInvalidConfiguration",
    "alloc_in_launch": "alloc 'scratch' outside prepare",
    "unknown_tensor": "the case has no input 'no_such_tensor' (its inputs: 'x')",
    "wrong_type": "tensor 'x' is float32, not int32",
}


@pytest.mark.parametrize("variant", HOST_FUNCTION_ERRORS)
def test_an_error_in_a_host_function_exits_1_with_one_line(listed, tmp_path, variant):
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    done = run(check_command(found), RELU, variant, case_dir(RELU, "relu2_b100"), tmp_path / "out")
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0].startswith(f"bk_{found.backend}: error: {RELU} {variant}: "), describe(done)
    assert HOST_FUNCTION_ERRORS[variant] in lines[0], describe(done)
    assert not (tmp_path / "out").exists()


def test_a_scratch_buffer_of_prepare_is_found_again_in_launch(listed, tmp_path):
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    done = run(check_command(found), RELU, "alloc_in_prepare", case_dir(RELU, "relu2_b100"), tmp_path / "out",
               "--warmup", "1", "--iters", "2")
    assert done.returncode == 0, describe(done)


def test_the_device_timer_encloses_the_launch(listed, tmp_path):
    """spin_2ms keeps the device busy for SPIN_MS (by the device's own nanosecond clock) in its launch: every device
    time is at least that (5 % below for the two clocks), and so is the host wall-clock time around it."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "spin_2ms", case_dir(RELU, "relu2_b100"), out, "--warmup", "1", "--iters",
               "3")
    assert done.returncode == 0, describe(done)
    timing = timing_of(out)
    assert len(timing["iters_ms"]) == 3 and min(timing["iters_ms"]) >= 0.95 * SPIN_MS, timing
    assert timing["host_wall_ms"] >= 0.95 * SPIN_MS, timing


@pytest.mark.parametrize("op, inputs, output, work", [(SAXPY, ("x", "y"), "y", "copy_once"),
                                                       (RELU, ("x",), "out", "fill_once")], ids=["restore", "poison"])
def test_the_timed_interval_holds_neither_restore_nor_poison(listed, tmp_path, op, inputs, output, work):
    """On a case of LARGE zeros per tensor (written here, without expected files: a kernel run reads none), the
    median device time of empty_launch, which launches an empty kernel, is at most EMPTY_FRACTION of the median of
    the variant that does once, inside its launch, the reset's work for that output: copy_once copies the in-place
    y (a restore), fill_once fills the output that is not in place with 0xFF bytes (a poison). A restore or a poison
    moved into the timed interval would add that work to every interval, the empty one's included."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    work_dir = tmp_path / "large"  # removed at the end: about 0.4 GB of files
    try:
        zeros = np.zeros(LARGE, np.float32)
        case = write_case(work_dir / "cases", op, "large", {name: zeros for name in inputs}, {output: [LARGE]},
                          {"a": 2.5} if op == SAXPY else {})
        median = {}
        for variant in ("empty_launch", work):
            out = work_dir / variant
            done = run(check_command(found), op, variant, case, out, "--warmup", "3", "--iters", "20")
            assert done.returncode == 0, describe(done)
            median[variant] = timing_of(out)["median_ms"]
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    assert median["empty_launch"] <= EMPTY_FRACTION * median[work], median

"""The iteration path of the C++ runners (CONTEXT §7, and tests/conftest.py's runner contract): a kernel, and every
kind but stub under --selftest skip-op, runs its prepare once and then, for each of the --warmup and --iters iterations,
a reset outside the device timer (every in-place tensor restored from a device copy of its input, every other output
filled with 0xFF bytes, a float32 NaN), the op body inside it, left out under skip-op, and the checks after the
launch, outside the timer and the host wall clock (common/include/bk/driver.h): every buffer's guard regions
(common/include/bk/guard.h), then every output, bit for bit against the first launch's for a kernel registered
deterministic, into its minimum and maximum over the launches for one registered nondeterministic (written as
<name>.min.npy and <name>.max.npy and judged with the output's tolerance). The outputs are those of the last
iteration, and a skip-op run writes timer "none" with no times.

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
  launch the device refuses, alloc outside prepare, a tensor the case lacks (in launch and in prepare) and the wrong
  element type are exit 1 with one line on stderr, "<op> <variant>: " before the reason. Under skip-op a launch that
  is not implemented is never called (exit 0). The timed interval, bounded from below: a kernel that keeps the device
  busy for SPIN_MS has device times of at least that, and one that runs two such kernels of 1 and 2 ms has at least
  their sum; and from above: on tensors of LARGE elements an empty launch's interval is at most EMPTY_FRACTION of one
  copy of the in-place tensor and of one fill of the other output, so that a restore or a poison moved into the
  interval fails, and both its interval and its host wall-clock time are at most EMPTY_FRACTION of the run's time
  per launch, which the checks after each launch (a download of the output, LARGE elements) dominate.
- Every launch: a variant that writes its launch count fails at launch 2 when registered deterministic; registered
  nondeterministic, its output is the last launch's count and its envelope spans 1 to --warmup + --iters, warm-up
  launches included. Registered deterministic, +0.0 then -0.0, or one NaN then a NaN of another payload, fail at
  launch 2 (bits, not values, are compared), and so does an op01_adam variant that changes only v, the last of its
  three outputs. A nondeterministic op00_saxpy whose launches differ within the tolerance passes, envelope files
  judged; one that is 1 off or NaN in launch 2 only, a warm-up or a timed launch, fails on them although its last
  launch passes; a nondeterministic op01_adam variant off in m, its second output, in launch 2 alone fails on
  m.max.npy alone. The runner itself deletes the envelope files an earlier run left, after a kernel run, a built-in
  run and a run that fails.
- Guards: on a case of op01_relu_fwd written here whose x has no negative element (so that out = x is its result), a
  copy passes; the same copy with one element or one block of 256 written just after the end or just before the
  start of out, one element after the end of the input x or of a scratch buffer, or the copy one element too far
  (out[n] = x[n], seen because each buffer has a marker of its own), ends the run with exit 1 and the guard's message
  (the comparison never sees the output); one element read one past the end or one before the start of x fails the
  comparison as not finite. op00_saxpy without its bound check passes on n1x (a whole number of blocks) and ends
  with exit 1 on a size that leaves a partial block, by the guard of y.
- What the runner did on the card ("measure" and power_state), op00_saxpy naive with --warmup 0 --iters 2: without
  --measure (the default, and every run of Harness.check) nothing is done before or between the launches, the
  samples do not count and the run is not comparable; with it, a lead-in no shorter than NVML's refresh window (bk_vk:
  stretches of busy work; bk_cuda: warm-up launches it adds) and every timed sample counted. Against the runner's
  work in the timed interval, in both modes: with the defaults, spin_2ms's median stays below 2.03 ms and
  empty_launch's below 0.03 ms (TIMED_BOUNDS_MS). The launches bk_cuda's measurement mode adds are checked like the
  others: a variant that changes its output, or writes out of range, from launch 40 on passes --warmup 1 --iters 2
  and fails on launch 40 with --measure added (bk_vk's mode adds no launch).
- The inputs, once after the last launch (after the last reset under skip-op): a kernel that gives the right output
  of op01_relu_fwd (|x| on cases with no negative x) and stores -|x[0]| into its input x, in every launch (also in a
  run of a single launch, where no determinism check can see it), in launch 2 alone, or in prepare alone, ends the run
  with exit 1 and one line naming x, element [0] and both bit patterns, and writes nothing; so does +0.0 made -0.0
  (bytes, not values, are compared), and 1 added to g, op01_adam's second input. The same kernel without the store
  passes, and so does one that puts the bytes back in launch 3 (the check compares the state after the last launch,
  a known limit). A store into an in-place tensor is not an input overwrite: op00_saxpy naive (y) and an op01_adam
  variant that adds 1 to p, m and v in every launch exit 0. An int32 input (op02_softmax_ce's t) is named with its
  integers; an input of no elements has nothing to compare. Under --selftest skip-op bk_cuda's prepare still stores
  and the run ends after the last reset; bk_vk's priming run is left out, so nothing stores.
- Several operations in one launch: a cudaMemsetAsync zero-fill then a kernel that accumulates into the output passes,
  and the same kernel without the zero-fill fails as not finite (the poison); op00_saxpy as two kernels through a
  scratch buffer passes.

bk_vk runs the same tests with the same variant names (backends/vulkan/checks/iteration_variants.cpp, its shaders in
checks/glsl/): a launch is a call of the host file's run, prepare is its priming run (one call before the
iterations), a "launch the device refuses" a workgroup size the device does not allow, the zero-fill a Cmd::fill and a
barrier before the dispatch. What has no Vulkan meaning is skipped for bk_vk with the reason (NOT_ON_VK): a typed
access to a tensor, a prepare that --selftest skip-op still runs, and an access before the start of a tensor, which
lies outside the shader's descriptor range (backends/vulkan/run_buffers.h). bk_vk's own rules of a run are tested in
tests/test_vk_runner.py.

bk_tt runs them too, with the same variant names (backends/tt/checks/iteration_variants.cpp, its kernel in
checks/device/: Float32 tensors, data movement on one core). A launch is the enqueue of the programs the host file's
build made, each in turn, and their completion; prepare is build, which runs nothing on the device; the device time
is the device profiler's kernel duration of those programs, summed. A buffer is tiles in DRAM pages, so the guards
are whole pages (8192 elements on each side, after the padded tiles: the message says "stored as 1024") and an
out-of-range access is a page away: a "block" is a tile (1024 elements), no_bound_check works on blocks of 4 tiles,
and the copy one too far copies a page. A variant that acts in some launches only counts them on the device. "A
launch the device refuses" is a circular buffer larger than a core's L1, which the runner finds as it compiles the
programs before the first launch; --selftest skip-op compiles nothing, so the same variant stands for a body that is
never run (test_skip_op_never_calls_launch). bk_tt's op00_saxpy naive and passthrough_bf16 take bfloat16 inputs:
a direct run of them takes the derived case (case_to_run), and Harness.check gets the variant's description
(described). What has no Tenstorrent meaning is skipped with the reason (NOT_ON_TT): a launch function (a "not
implemented" launch, alloc in a launch), a store in prepare, a typed access, measurement mode, and the harness's
judgement of a nondeterministic kernel (no TT tolerance key for one); bk_tt records no card state, so its
timing.json has neither "measure" nor power_state.
"""

import json
import math
import re
import shutil
import statistics
import subprocess
import time

import numpy as np
import pytest

from ref.bf16_case import parse_description
from ref.case_spec import BACKENDS as CPP_BACKENDS
from tests import case_files
from tests.compare import Refs, compare
from tests.test_fake_runner import manifest_of
from tests.test_runner_case import outcome
from tests.tolerances import lookup

TIMEOUT = 120  # seconds; a run here takes about one

# The tests, or the variants of a test, without a meaning for bk_vk, each with the reason; skipped for it.
NOT_ON_VK = {
    "wrong_type": "a Vulkan host file has no typed access to a tensor: its element type reaches a shader through the "
                  "descriptor alone",
    "prepare_under_skip_op": "bk_vk has no prepare apart from the op body: its one-time setup is the priming run, a "
                             "run of the op body, which --selftest skip-op leaves out",
    "write_before_start_1": "before the start of a tensor is outside its shader descriptor's range: on this driver a "
                            "store there is dropped and a load reads 0, which no guard sees, and by the Vulkan "
                            "specification it is undefined (backends/vulkan/run_buffers.h)",
}
NOT_ON_VK["write_before_start_block"] = NOT_ON_VK["read_before_start"] = NOT_ON_VK["write_before_start_1"]


# The tests, or the variants of a test, without a meaning for bk_tt, each with the reason; skipped for it.
NOT_ON_TT = {
    "wrong_type": "a TT host file has no typed access to a tensor: its kernels reach a tensor's pages through an "
                  "address generator",
    "launch_not_implemented": "a TT host file has no launch function: build makes the programs once, and every launch "
                              "enqueues them as they are, so nothing can say \"not implemented\" at a launch",
    "alloc_in_launch": "a TT host file has no launch function: build, where alloc is allowed, is the only host "
                       "function there is",
    "prepare_store": "bk_tt's prepare is build, which makes programs and runs nothing on the device, so it cannot "
                     "store into an input",
    "measure": "bk_tt has no measurement mode (--measure is a usage error) and records no card state",
    "nondet_judged": "there is no TT tolerance key for a nondeterministic kernel yet, so the harness cannot judge one "
                     "(a bk_tt variant registered nondeterministic fails for want of its key)",
}


def skip_not_on(found, key):
    """Skip for bk_vk or bk_tt when key has no meaning there (NOT_ON_VK, NOT_ON_TT)."""
    if found.backend == "vk" and key in NOT_ON_VK:
        pytest.skip(f"bk_vk: {NOT_ON_VK[key]}")
    if found.backend == "tt" and key in NOT_ON_TT:
        pytest.skip(f"bk_tt: {NOT_ON_TT[key]}")



def described(found, command, op, variant):
    """The variant's description, {key: value}, as the runner command's `describe` gives it (bk_tt), for
    Harness.runner_case; None for a runner without one."""
    if found.backend != "tt":
        return None
    done = subprocess.run([*map(str, command), "describe", op, "--variant", variant], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=TIMEOUT)
    assert done.returncode == 0, describe(done)
    return parse_description(done.stdout)


def case_to_run(found, harness, command, op, variant, case):
    """The case a direct run of variant takes: for bk_tt the derived case its description gives (ref/bf16_case.py:
    its Float16_b tensors rounded once, as Harness.check makes it; bk_tt refuses a value bfloat16 does not
    represent), else case itself; case itself for the other backends."""
    description = described(found, command, op, variant)
    if description is None:
        return case
    derived = harness.derived_cases.case_for(case, description)
    return case if derived is None else derived.path
SENTINEL = "BK_NOT_IMPLEMENTED op={op} variant={variant}"
POISON = 0xFF  # every byte of an output that is not in place, at the start of every iteration
SPIN_MS = 2.0  # the device time of the check variant spin_2ms (backends/cuda/checks/iteration_variants.cu)
SPINS_MS = 3.0  # the device time of spin_1ms_then_2ms: its two kernels' sum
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
def test_skip_op_restores_every_in_place_tensor(listed, harness, tmp_path, op, case):
    """bk_tt's variants of bfloat16 tensors (passthrough_bf16, op00_saxpy naive) run on their derived case, whose
    inputs are rounded: their outputs equal those inputs."""
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    manifest = manifest_of(case_dir(op, case))
    assert set(manifest["expected"]) <= set(manifest["inputs"])  # every output is in place
    variants = sorted(row.variant for row in found.rows if row.op == op and row.kind != "stub")
    assert {"passthrough", "zeros"} <= set(variants)
    for variant in variants:
        source = case_to_run(found, harness, command, op, variant, case_dir(op, case))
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


NVML_REFRESH_MS = 1000  # common/include/bk/power_state.h, kNvmlRefresh


@pytest.mark.parametrize("mode", ["off", "measure"])
def test_a_timed_run_records_what_the_runner_did_on_the_card(listed, harness, tmp_path, mode, conftest_module):
    """What the runner did on the card, from timing.json's "measure" and power_state, on op00_saxpy naive with
    --warmup 0 --iters 2 (a few milliseconds of launches). Measurement mode off (the default, as in every run of the
    harness): nothing before the timed launches and nothing between them (lead-in "off", no stretch, no extra
    launch), so the 3 samples, all within NVML's refresh window since the reader opened
    (common/include/bk/power_state.h, kNvmlRefresh), do not count and the run is not comparable. With --measure: a
    lead-in that reached the reference memory clock or timed out, lasting until that window has passed, so that every
    one of the 3 samples counts; bk_vk's lead-in is stretches of its own work, also one between the two launches;
    bk_cuda's is warm-up launches it adds. Neither depends on the state the driver chose. With --measure the run also
    records the processes on the card before its first timed launch and after its last (common/include/bk/
    power_state.h): on the free card exactly the baseline, Xorg and gnome-shell as graphics, so no processes_reason,
    and the run is comparable when its lead-in reached the state; without it no list. A session may run while another
    display-family process is on the card (rustdesk: the correctness rule, scripts/device_check.py); then this test
    skips, naming it, since such a measured run is rightly not comparable. bk_tt records none of it (no NVML card): its
    timing.json has neither "measure" nor power_state, and --measure is a usage error."""
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    saxpy_naive(found)
    out = tmp_path / "out"
    measure = ["--measure"] if mode == "measure" else []
    source = case_to_run(found, harness, command, SAXPY, "naive", case_dir(SAXPY, "n1x"))
    done = run(command, SAXPY, "naive", source, out, "--warmup", "0", "--iters", "2", *measure)
    if found.backend == "tt":  # no card state, no measurement mode
        if mode == "measure":
            assert done.returncode == 1 and "--measure" in done.stderr.splitlines()[-1], describe(done)
            assert not out.exists()
            return
        assert done.returncode == 0, describe(done)
        assert not {"measure", "power_state", "comparable"} & set(timing_of(out)), timing_of(out)
        return
    assert done.returncode == 0, describe(done)
    timing = timing_of(out)
    power = timing["power_state"]
    assert timing["measure"] is (mode == "measure"), timing
    if mode == "off":
        assert (power["lead_in"], power["lead_in_ms"], power["busy_stretches"], power["extra_warmup_launches"]) == (
            "off", 0, 0, 0), power
        assert (power["processes_before"], power["processes_after"], power["processes_reason"]) == (None, None, None)
        assert (power["samples"], power["counted"], timing["comparable"]) == (3, 0, False), power
        assert power["reason"].startswith("the state at the timed launches was not observed: 3 of 3 samples"), power
        return
    # the window runs from the reader's opening, a reset (milliseconds) before the lead-in starts
    assert power["lead_in"] in ("reached", "timed out") and power["lead_in_ms"] >= NVML_REFRESH_MS - 100, power
    assert power["samples"] == power["counted"] == 3 and power["before"]["counted"] and power["reason"] is None, power
    if found.backend == "vk":
        assert power["busy_stretches"] >= 2 and power["extra_warmup_launches"] == 0, power
    else:
        assert power["busy_stretches"] == 0 and power["extra_warmup_launches"] > 0, power
    others = [process for when in ("before", "after") for process in power[f"processes_{when}"] or []
              if conftest_module.outside_baseline(process)]
    if others:
        pytest.skip(f"processes besides the baseline were on the card, so the run is rightly not comparable: {others}")
    for when in ("before", "after"):
        names = sorted(process["name"] for process in power[f"processes_{when}"])
        assert names == sorted(conftest_module.PROCESS_BASELINE), power[f"processes_{when}"]
    assert power["processes_reason"] is None, power
    assert timing["comparable"] is (power["lead_in"] == "reached"), timing


@pytest.mark.parametrize("how", ["direct", "skip-op"])
def test_measure_on_a_run_that_times_nothing_does_nothing(listed, tmp_path, how):
    """--measure on a run that times nothing, a passthrough run or one under --selftest skip-op, is accepted by bk_cuda
    and bk_vk and does nothing: exit 0, timer "none" and no "measure" or power_state in timing.json. bk_tt and the fake
    runner have no measurement mode: there --measure is a usage error (exit 1, nothing written); the fake runner, which
    has no iteration path either, names --selftest first when both are given."""
    found = listed()
    out = tmp_path / "out"
    options = ["--measure", *(["--selftest", "skip-op"] if how == "skip-op" else [])]
    done = run(found.command, RELU, "passthrough", case_dir(RELU, "relu2_b100"), out, *options)
    if found.backend not in ("cuda", "vk"):
        refused = "--selftest" if found.backend not in CPP_BACKENDS and how == "skip-op" else "--measure"
        assert done.returncode == 1 and refused in done.stderr.splitlines()[-1], describe(done)
        assert not out.exists()
        return
    assert done.returncode == 0, describe(done)
    timing = timing_of(out)
    assert timing["timer"] == "none" and not {"measure", "power_state", "comparable"} & set(timing), timing


def test_the_harness_runs_without_measurement_mode(listed, harness, tmp_path):
    """Harness.check, as every correctness run of these tests, never passes --measure: a kernel run it makes records
    "measure" false, no lead-in, no stretch of busy work, no added warm-up launch and no list of the processes on the
    card."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=2)
    rc = judge.runner_case(found.backend, found.command, line_of(saxpy_naive(found)), case_dir(SAXPY, "n1x"),
                           described(found, found.command, SAXPY, "naive"))
    assert outcome(judge.check, rc) == ("passed", "")
    assert "--measure" not in judge.record.last_run.command
    timing = timing_of(judge.out_dir / found.backend / SAXPY / "naive" / "n1x")
    if found.backend == "tt":
        assert not {"measure", "power_state", "comparable"} & set(timing), timing
        return
    power = timing["power_state"]
    assert timing["measure"] is False, timing
    assert (power["lead_in"], power["busy_stretches"], power["extra_warmup_launches"]) == ("off", 0, 0), power
    assert (power["processes_before"], power["processes_after"], power["processes_reason"]) == (None, None, None)


# The timed interval from above, against the runner's own work on the card (backends/vulkan/busy.h, measurement mode)
# and in a plain run: with the runner's default --warmup 10 --iters 100, the median of a 2 ms spin and of an empty
# launch stay below these bounds. Measured with driver 580.196.11: spin_2ms 2.0040 (bk_cuda) and 2.0045-2.0047 ms
# (bk_vk), empty_launch 0.0031 and 0.0035-0.0036 ms; with bk_vk's busy work left running into the timed interval they
# were 2.145-2.184 and 0.196-0.198 ms. The margins: 0.025 ms over a spin, 8 times an empty launch.
TIMED_BOUNDS_MS = {"spin_2ms": 2.03, "empty_launch": 0.03}


@pytest.mark.parametrize("mode", ["off", "measure"])
@pytest.mark.parametrize("variant", TIMED_BOUNDS_MS)
def test_nothing_of_the_runners_own_work_is_in_the_timed_interval(listed, tmp_path, variant, mode):
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    if mode == "measure":
        skip_not_on(found, "measure")
    out = tmp_path / "out"
    measure = ["--measure"] if mode == "measure" else []
    done = run(check_command(found), RELU, variant, case_dir(RELU, "relu2_b100"), out, *measure)
    assert done.returncode == 0, describe(done)
    assert timing_of(out).get("measure", False) is (mode == "measure")
    assert timing_of(out)["median_ms"] <= TIMED_BOUNDS_MS[variant], timing_of(out)


def test_the_restore_is_needed_for_saxpy_to_pass(listed, harness, tmp_path, conftest_module):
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
    description = described(found, command, SAXPY, row.variant)
    precision = conftest_module.judged_precision(found.backend, row, None if description is None
                                                 else tuple(description.items()), "y")  # y's key, as the harness's
    tol = lookup(found.backend, precision, row.determinism, SAXPY, "y", variant=row.variant)
    assert not np.array_equal(refs.fp32, y)
    assert compare((a * x + y) + a * x, refs, tol).reason == "tolerance"
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=1)
    result, message = outcome(judge.check, judge.runner_case(found.backend, command, line_of(row), source,
                                                             description))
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
    rc = judge.runner_case(found.backend, command, line_of(saxpy_naive(found)), source,
                           described(found, command, SAXPY, "naive"))
    result, message = outcome(judge.check, rc)
    assert result == "passed", message
    timing = timing_of(tmp_path / "judged" / found.backend / SAXPY / "naive" / "n1x")
    assert timing["warmup"] == warmup and len(timing["iters_ms"]) == iters and min(timing["iters_ms"]) > 0
    assert timing["median_ms"] == statistics.median(timing["iters_ms"])
    assert timing["host_wall_ms"] >= timing["median_ms"] > 0


def test_a_missing_param_of_the_kernel_exits_1(listed, harness, tmp_path):
    """op00_saxpy naive on a copy of n1x (bk_tt: of its derived case) without the param a: the launch (bk_tt: build)
    asks for it, exit 1 naming it."""
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    saxpy_naive(found)
    source = tmp_path / "n1x"
    shutil.copytree(case_to_run(found, harness, command, SAXPY, "naive", case_dir(SAXPY, "n1x")), source)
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
# four whole blocks and 7 elements, less than one block, one element; and with bk_tt's tiles of 1024 elements (a
# tensor of rank 1 is rows of 32): less than one tile, one tile and one element, four tiles and one element.
TAIL_SIZES = {"tail_n1031": 1031, "tail_n97": 97, "tail_n1": 1, "tail_n1000": 1000, "tail_n1025": 1025,
              "tail_n4097": 4097}


def saxpy_case(root, name, n):
    """root/op00_saxpy/name: x and y random float32 of n elements, a = 2.5, the fp32 expected y = a * x + y in float32
    (NumPy, two roundings) and the fp64 one in float64. The elements after the last whole 1024 (bk_tt's tile, four of
    bk_cuda's blocks of 256) have |x| of 8 or more (still so once bk_tt's derived case rounds x to bfloat16): a kernel
    that leaves them out leaves y there off by |a * x| >= 20, far beyond every backend's limit (TT_BF16's is about
    0.024 + 0.0088 |e|), so each size decides."""
    rng = np.random.default_rng(n)
    x, y, a = rng.standard_normal(n).astype(np.float32), rng.standard_normal(n).astype(np.float32), np.float32(2.5)
    tail = x[n // 1024 * 1024:]
    tail += np.copysign(np.float32(8), tail)
    fp64 = np.float64(a) * x.astype(np.float64) + y.astype(np.float64)
    return write_case(root, SAXPY, name, {"x": x, "y": y}, {"y": [n]}, {"a": 2.5}, values={"y": (a * x + y, fp64)})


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
    case = saxpy_case(tmp_path / "cases", name, TAIL_SIZES[name])
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=2)
    rc = judge.runner_case(found.backend, command, line_of(saxpy_naive(found)), case,
                           described(found, command, SAXPY, "naive"))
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
    rc = judge.runner_case(found.backend, check_command(found), line, case_dir(op, case),
                           described(found, check_command(found), op, "write_nothing"))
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
    skip_not_on(found, variant)
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=2)
    rc = judge.runner_case(found.backend, check_command(found), f"{RELU} {variant} kernel fp32 det",
                           case_dir(RELU, "relu2_b100"), described(found, check_command(found), RELU, variant))
    assert outcome(judge.check, rc) == ("xfailed", SENTINEL.format(op=RELU, variant=variant))


def test_skip_op_runs_the_prepare_of_a_kernel(listed, tmp_path):
    """Under --selftest skip-op only the op body is left out: a prepare that is not implemented still ends the run."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    skip_not_on(found, "prepare_under_skip_op")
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
    # bk_tt has no launch function: its op body is the programs, and too_many_threads's are refused when compiled,
    # before the first launch, which --selftest skip-op never comes to
    variant = "too_many_threads" if found.backend == "tt" else "launch_not_implemented"
    done = run(check_command(found), RELU, variant, case_dir(RELU, "relu2_b100"), out, "--selftest", "skip-op")
    assert done.returncode == 0 and done.stderr == "", describe(done)
    assert (np.load(out / "out.npy").view(np.uint8) == POISON).all()
    assert_untimed(out)


@pytest.mark.parametrize("warmup, iters", [(0, 3), (4, 2)])
def test_the_outputs_are_those_of_the_last_iteration(listed, tmp_path, warmup, iters):
    """count_launches_nondet (registered nondeterministic) writes into every element of its output how many launches
    its run has made. Every iteration starts from the poison, so the output holds the count of the launch that wrote
    it last: warmup + iters when the outputs are the last iteration's, less when they are an earlier one's. Its
    envelope spans every launch, warm-up launches included: minimum 1, maximum warmup + iters."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "count_launches_nondet", case_dir(RELU, "relu2_b100"), out, "--warmup",
               str(warmup), "--iters", str(iters))
    assert done.returncode == 0, describe(done)
    written = {key: np.load(out / f"out{key}.npy") for key in ("", ".min", ".max")}
    assert written[""].size > 0 and (written[""] == warmup + iters).all(), np.unique(written[""])[:5]
    assert (written[".min"] == 1).all() and (written[".max"] == warmup + iters).all(), written
    assert all(array.dtype == np.float32 and array.shape == written[""].shape for array in written.values())


def test_a_deterministic_kernel_whose_output_changes_between_launches_fails(listed, tmp_path):
    """count_launches, registered deterministic: its second launch writes 2 where the first wrote 1, so the run ends
    after launch 2 with exit 1, one line naming the op, the variant, the output, both launches and the first element
    that differs, and writes nothing."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "count_launches", case_dir(RELU, "relu2_b100"), out, "--warmup", "3",
               "--iters", "2")
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == (f"bk_{found.backend}: error: {RELU} count_launches: launch 2: output 'out' differs from launch "
                        "1, but the variant is registered deterministic: first at element [0, 0] (flat index 0), "
                        "0x40000000 (2) after launch 2, 0x3f800000 (1) after launch 1"), describe(done)
    assert not out.exists()


# variant: the bits of out after launch 1 and after launch 2 (and their values as the message prints them)
BIT_CHANGES = {
    "negative_zero_in_launch_2": ("0x00000000 (0)", "0x80000000 (-0)"),
    "nan_payload_in_launch_2": ("0x7fc00000 (nan)", "0x7fc00001 (nan)"),
}


@pytest.mark.parametrize("variant", BIT_CHANGES)
def test_a_deterministic_kernel_is_held_to_its_bits(listed, tmp_path, variant):
    """Registered deterministic, out filled with +0.0 and then -0.0 (equal values), or with one NaN and then a NaN of
    another payload: the outputs are compared bit for bit, so the run ends after launch 2 with the determinism message
    naming both bit patterns, before any comparison with the expected output (a NaN would fail that anyway) and
    without writing a file."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    out = tmp_path / "out"
    done = run(check_command(found), RELU, variant, case_dir(RELU, "relu2_b100"), out, "--warmup", "1", "--iters", "2")
    first, later = BIT_CHANGES[variant]
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == (f"bk_{found.backend}: error: {RELU} {variant}: launch 2: output 'out' differs from launch 1, "
                        f"but the variant is registered deterministic: first at element [0, 0] (flat index 0), {later} "
                        f"after launch 2, {first} after launch 1"), describe(done)
    assert not out.exists()


ADAM_SHAPE = (3, 4)
ADAM_V = 0.25  # every element of v in adam_case: 0x3e800000, and 1.25 (0x3fa00000) after adding 1


def adam_case(root):
    """root/op01_adam/unchanged: p, g, m random float32 of ADAM_SHAPE, v all ADAM_V, the params of op01_adam, and as
    expected outputs p, m and v their inputs (fp32 and fp64): the result of a launch that changes nothing, as the
    check variants of several outputs do in every launch but the second."""
    rng = np.random.default_rng(3)
    inputs = {name: rng.standard_normal(ADAM_SHAPE).astype(np.float32) for name in ("p", "g", "m")}
    inputs["v"] = np.full(ADAM_SHAPE, ADAM_V, np.float32)
    params = {"lr_t": 0.001, "beta1": 0.9, "beta2": 0.999, "one_minus_beta1": 0.1, "one_minus_beta2": 0.001}
    return write_case(root, "op01_adam", "unchanged", inputs, {name: ADAM_SHAPE for name in ("p", "m", "v")}, params,
                      values={name: (inputs[name], inputs[name].astype(np.float64)) for name in ("p", "m", "v")})


def test_a_deterministic_kernel_is_held_to_every_output(listed, tmp_path):
    """last_output_differs_in_launch_2 (op01_adam, registered deterministic) changes only v, the last of the outputs
    p, m, v, and only in launch 2: the run ends there, naming v."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    out = tmp_path / "out"
    done = run(check_command(found), "op01_adam", "last_output_differs_in_launch_2", adam_case(tmp_path / "cases"), out,
               "--warmup", "1", "--iters", "2")
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == (f"bk_{found.backend}: error: op01_adam last_output_differs_in_launch_2: launch 2: output 'v' "
                        "differs from launch 1, but the variant is registered deterministic: first at element [0, 0] "
                        "(flat index 0), 0x3fa00000 (1.25) after launch 2, 0x3e800000 (0.25) after launch 1"), \
        describe(done)
    assert not out.exists()


def test_the_envelope_covers_every_output(listed, harness, tmp_path):
    """second_output_off_in_launch_2 (op01_adam, registered nondeterministic) leaves every output its input, which
    is the expected output here, except that launch 2, a timed launch but not the last, adds 1 to m[0, 0]. Every
    output's own file and the envelopes of p and v pass; m.max.npy alone fails, at [0, 0]."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    skip_not_on(found, "nondet_judged")
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=2)
    rc = judge.runner_case(found.backend, check_command(found),
                           "op01_adam second_output_off_in_launch_2 kernel fp32 nondet", adam_case(tmp_path / "cases"))
    result, message = outcome(judge.check, rc)
    assert result == "failed", message
    problems = message.split("\n`")[0].splitlines()
    assert [line.split(": compare() under ")[0] for line in problems] == [
        "m.max.npy (the maximum over every launch)"], message
    assert "reason 'tolerance': 1 of 12 elements over" in problems[0] and "worst at (0, 0)" in problems[0], message


@pytest.mark.parametrize("command, op, variant, case, code", [
    ("runner", SAXPY, "naive", "n1x", 0),
    ("runner", RELU, "passthrough", "relu2_b100", 0),
    ("checks", RELU, "count_launches", "relu2_b100", 1),
], ids=["deterministic-kernel", "built-in-kind", "failing-run"])
def test_a_run_deletes_the_envelope_files_an_earlier_run_left(listed, harness, tmp_path, command, op, variant, case,
                                                             code):
    """The runner itself, not the harness, which empties the output directory first: <name>.min.npy and
    <name>.max.npy of every output, left in --out by an earlier run, are gone after a run of a deterministic kernel,
    of a built-in kind, and after a run that fails (count_launches, registered deterministic, ends on launch 2); a
    file of another name stays."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    runner = found.command if command == "runner" else check_command(found)
    source, out = case_to_run(found, harness, runner, op, variant, case_dir(op, case)), tmp_path / "out"
    stale = [f"{name}.{key}.npy" for name in manifest_of(source)["expected"] for key in ("min", "max")]
    out.mkdir()
    for name in [*stale, "notes.txt"]:
        (out / name).write_bytes(b"left by an earlier run")
    done = run(runner, op, variant, source, out, "--warmup", "1", "--iters", "2")
    assert done.returncode == code, describe(done)
    left = sorted(path.name for path in out.iterdir())
    assert not set(stale) & set(left) and "notes.txt" in left, left


HOST_FUNCTION_ERRORS = {
    "too_many_threads": "cudaGetLastError) failed: cudaErrorInvalidConfiguration",
    "alloc_in_launch": "alloc 'scratch' outside prepare",
    "unknown_tensor": "the case has no input 'no_such_tensor' (its inputs: 'x')",
    "wrong_type": "tensor 'x' is float32, not int32",
    "unknown_tensor_in_prepare": "the case has no input 'no_such_tensor' (its inputs: 'x')",
}
# bk_tt's: a circular buffer larger than a core's L1 (refused when the programs are compiled, before the first launch).
TT_HOST_FUNCTION_ERRORS = {
    **HOST_FUNCTION_ERRORS,
    "too_many_threads": "Statically allocated circular buffers on core range [0-0 - 0-0] grow to 4305792 B which is "
                        "beyond max L1 size of 1572864 B",
}
# bk_vk's: a workgroup size the device does not allow (refused when the pipeline is created), a scratch buffer
# created after the priming run.
VK_HOST_FUNCTION_ERRORS = {
    **HOST_FUNCTION_ERRORS,
    "too_many_threads": "pipeline 'check_saxpy': workgroup size 2048 x 1 x 1 is not one the device allows",
    "alloc_in_launch": "alloc 'scratch' after the priming run",
}


@pytest.mark.parametrize("variant", HOST_FUNCTION_ERRORS)
def test_an_error_in_a_host_function_exits_1_with_one_line(listed, tmp_path, variant):
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    skip_not_on(found, variant)
    done = run(check_command(found), RELU, variant, case_dir(RELU, "relu2_b100"), tmp_path / "out")
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0].startswith(f"bk_{found.backend}: error: {RELU} {variant}: "), describe(done)
    errors = {"vk": VK_HOST_FUNCTION_ERRORS, "tt": TT_HOST_FUNCTION_ERRORS}.get(found.backend, HOST_FUNCTION_ERRORS)
    assert errors[variant] in lines[0], describe(done)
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
    moved into the timed interval would add that work to every interval, the empty one's included. For bk_tt, whose
    restore and poison are transfers from the host, the empty launch's host wall-clock time is held to the bound too."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    work_dir = tmp_path / "large"  # removed at the end: about 0.4 GB of files
    try:
        zeros = np.zeros(LARGE, np.float32)
        case = write_case(work_dir / "cases", op, "large", {name: zeros for name in inputs}, {output: [LARGE]},
                          {"a": 2.5} if op == SAXPY else {})
        median, wall = {}, {}
        for variant in ("empty_launch", work):
            out = work_dir / variant
            done = run(check_command(found), op, variant, case, out, "--warmup", "3", "--iters", "20")
            assert done.returncode == 0, describe(done)
            median[variant], wall[variant] = timing_of(out)["median_ms"], timing_of(out)["host_wall_ms"]
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    assert median["empty_launch"] <= EMPTY_FRACTION * median[work], median
    if found.backend == "tt":
        # bk_tt's device time is the kernels' own duration, which a transfer from the host never enters: the host wall
        # clock, which spans the enqueue and the wait for the programs, is held to the same bound (measured on the
        # p150a: an empty launch 0.04-0.09 ms, fill_once 5.0 ms, copy_once 11.7 ms of device time)
        assert wall["empty_launch"] <= EMPTY_FRACTION * median[work], (wall, median)


def test_the_device_time_covers_every_kernel_of_a_launch(listed, tmp_path):
    """spin_1ms_then_2ms launches two kernels that keep the device busy for 1 ms and then 2 ms: every device time is
    at least their sum, SPINS_MS (5 % below for the two clocks), not either kernel's alone."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "spin_1ms_then_2ms", case_dir(RELU, "relu2_b100"), out, "--warmup", "1",
               "--iters", "3")
    assert done.returncode == 0, describe(done)
    timing = timing_of(out)
    assert len(timing["iters_ms"]) == 3 and min(timing["iters_ms"]) >= 0.95 * SPINS_MS, timing


# --- every launch: determinism and envelopes -----------------------------------------------------------------------


def judged_dir(found, judge_root, op, variant, case):
    return judge_root / found.backend / op / variant / case


def test_a_nondeterministic_kernel_within_the_bound_in_every_launch_passes(listed, harness, tmp_path):
    """nondet_within_bound (op00_saxpy n1x, registered nondeterministic) alternates a fused multiply-add and two
    roundings, both within the tolerance: Harness.check passes it, with y.min.npy and y.max.npy there and judged. They
    are not one launch's output (they differ somewhere), and the last launch's output lies between them."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    skip_not_on(found, "nondet_judged")
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=2)
    rc = judge.runner_case(found.backend, check_command(found), f"{SAXPY} nondet_within_bound kernel fp32 nondet",
                           case_dir(SAXPY, "n1x"))
    result, message = outcome(judge.check, rc)
    assert result == "passed", message
    out = judged_dir(found, tmp_path / "judged", SAXPY, "nondet_within_bound", "n1x")
    y, low, high = (np.load(out / f"y{key}.npy") for key in ("", ".min", ".max"))
    assert (low <= y).all() and (y <= high).all() and (low < high).any()


@pytest.mark.parametrize("variant, files, reason", [
    ("nondet_off_in_launch_2", ("y.max.npy (the maximum over every launch)",), "tolerance"),
    ("nondet_nan_in_launch_2", ("y.min.npy (the minimum over every launch)",
                                "y.max.npy (the maximum over every launch)"), "nonfinite_actual"),
], ids=["one-off", "nan"])
@pytest.mark.parametrize("warmup, iters", [(3, 2), (0, 3)], ids=["in-a-warm-up-launch", "in-a-timed-launch"])
def test_a_nondeterministic_kernel_out_of_the_bound_in_one_launch_fails(listed, harness, tmp_path, variant, files,
                                                                         reason, warmup, iters):
    """op00_saxpy n1x, correct in every launch but launch 2, where the middle element of y is 1 off or NaN; launch 2
    is a warm-up launch or a timed one, never the last. The last launch's output passes (no problem names y.npy);
    the envelope files fail, each named: the case the judgement of the last launch alone missed."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    skip_not_on(found, "nondet_judged")
    judge = harness.isolated(tmp_path / "judged", warmup=warmup, iters=iters)
    rc = judge.runner_case(found.backend, check_command(found), f"{SAXPY} {variant} kernel fp32 nondet",
                           case_dir(SAXPY, "n1x"))
    result, message = outcome(judge.check, rc)
    assert result == "failed", message
    problems = message.split("\n`")[0].splitlines()
    assert [line.split(": compare() under ")[0] for line in problems] == list(files), message
    middle = (np.load(case_dir(SAXPY, "n1x") / "x.npy").size // 2,)
    assert all(f"reason {reason!r}: 1 of " in line and f"worst at {middle}" in line for line in problems), message


# --- guards --------------------------------------------------------------------------------------------------------

POSITIVE = 1000  # the elements of the op01_relu_fwd case of the guard tests


def positive_relu_case(root):
    """root/op01_relu_fwd/positive: x of POSITIVE float32 elements, none of them negative, so that op01_relu_fwd's
    result is x itself (out, fp32 and fp64): the result of the check variants that copy or add x into out."""
    x = (np.abs(np.random.default_rng(POSITIVE).standard_normal(POSITIVE)) + 0.5).astype(np.float32)
    return write_case(root, RELU, "positive", {"x": x}, {"out": [POSITIVE]}, {},
                      values={"out": (x, x.astype(np.float64))})


def kernel_outcome(found, harness, tmp_path, op, variant, case):
    """Harness.check of the check runner's kernel variant (registered fp32 det) on case."""
    judge = harness.isolated(tmp_path / "judged", warmup=1, iters=2)
    line = f"{op} {variant} kernel fp32 det"
    return outcome(judge.check, judge.runner_case(found.backend, check_command(found), line, case,
                                                  described(found, check_command(found), op, variant)))


def test_the_copy_of_the_guard_tests_passes(listed, harness, tmp_path):
    """copy_x, out = x, passes on the positive case: the output the out-of-range variants write in range is right."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    assert kernel_outcome(found, harness, tmp_path, RELU, "copy_x", positive_relu_case(tmp_path / "cases")) == (
        "passed", "")


# variant: (the buffer, its guard, the index named, the elements changed, the buffer's marker, the bits found there)
GUARD_WRITES = {
    "write_after_end_1": ("output 'out' (1000 elements)", "after the end of", 1000, 1, 0x7FC5A001, 0),
    "write_after_end_block": ("output 'out' (1000 elements)", "after the end of", 1000, 256, 0x7FC5A001, 0),
    "write_before_start_1": ("output 'out' (1000 elements)", "before the start of", -1, 1, 0x7FC5A001, 0),
    "write_before_start_block": ("output 'out' (1000 elements)", "before the start of", -1, 256, 0x7FC5A001, 0),
    "write_after_input": ("input 'x' (1000 elements)", "after the end of", 1000, 1, 0x7FC5A000, 0),
    "write_after_scratch": ("scratch buffer 'scratch' (16 elements)", "after the end of", 16, 1, 0x7FC5A002, 0),
    # out[n] = x[n]: x's marker copied over out's, which differs from it
    "copy_one_past_end": ("output 'out' (1000 elements)", "after the end of", 1000, 1, 0x7FC5A001, 0x7FC5A000),
}
# bk_tt's, its guards whole pages after the padded tile (1024 elements, 8192 a guard), a block one tile
# (backends/tt/buffer.h): the first element of the guard after the end, one page there, the last element of the guard
# before the start, one page there; the copy one page too far.
TT_GUARD_WRITES = {
    "write_after_end_1": ("output 'out' (1000 elements, stored as 1024)", "after the end of", 1024, 1, 0x7FC5A001, 0),
    "write_after_end_block": ("output 'out' (1000 elements, stored as 1024)", "after the end of", 1024, 1024,
                              0x7FC5A001, 0),
    "write_before_start_1": ("output 'out' (1000 elements, stored as 1024)", "before the start of", -1, 1,
                             0x7FC5A001, 0),
    "write_before_start_block": ("output 'out' (1000 elements, stored as 1024)", "before the start of", -1, 1024,
                                 0x7FC5A001, 0),
    "write_after_input": ("input 'x' (1000 elements, stored as 1024)", "after the end of", 1024, 1, 0x7FC5A000, 0),
    "write_after_scratch": ("scratch buffer 'scratch' (16 elements, stored as 1024)", "after the end of", 1024, 1,
                            0x7FC5A002, 0),
    "copy_one_past_end": ("output 'out' (1000 elements, stored as 1024)", "after the end of", 1024, 1024, 0x7FC5A001,
                          0x7FC5A000),
}
GUARD_ELEMENTS = {"tt": 8192}  # of each guard; 4096 (common/include/bk/guard.h) for the others
GUARD_WRITE = "a write out of range (of this buffer, or a far one of a neighbouring buffer)"  # the guard message's


@pytest.mark.parametrize("variant", GUARD_WRITES)
def test_a_write_out_of_range_ends_the_run_by_the_guard(listed, tmp_path, variant):
    """copy_x's output, right, and zeros written out of range, or the copy one element too far (out[n] = x[n]): the
    run ends after launch 1 with exit 1 and one line naming the op, the variant, the buffer, the side and the index of
    the changed element nearest it, and writes nothing (the comparison never sees the output). The markers count the
    buffers from 0: x, out, then scratch; that each buffer has its own is what copy_one_past_end needs to be seen."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    skip_not_on(found, variant)
    out = tmp_path / "out"
    done = run(check_command(found), RELU, variant, positive_relu_case(tmp_path / "cases"), out, "--warmup", "1",
               "--iters", "1")
    buffer, side, index, changed, marker, holds = (TT_GUARD_WRITES if found.backend == "tt" else GUARD_WRITES)[variant]
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == (f"bk_{found.backend}: error: {RELU} {variant}: launch 1: the guard {side} {buffer} changed, "
                        f"{GUARD_WRITE}: index {index} holds {holds:#010x}, not the marker {marker:#010x}; "
                        f"{changed} of its {GUARD_ELEMENTS.get(found.backend, 4096)} elements changed"), describe(done)
    assert not out.exists()


LATE_LAUNCH = 40  # the first launch of the late-fault check variants (kLateLaunch, iteration_variants.cu)


@pytest.mark.parametrize("variant", ["changes_from_launch_40", "guard_write_from_launch_40"])
def test_the_launches_measurement_mode_adds_are_checked_like_the_others(listed, tmp_path, variant):
    """The time-based warm-up of bk_cuda's measurement mode (common/include/bk/driver.h) launches the op more often
    than asked, and each of those launches has the checks of any other, numbered on after the requested warm-up. Two
    check variants give op01_relu_fwd's right output until launch 40, then 1 added to out[0] (registered
    deterministic) or 0 written just after the end of out. --warmup 1 --iters 2 never reaches launch 40: exit 0. With
    --measure added, the lead-in's launches (about a second of them) do, and the run ends with exit 1 on launch 40
    exactly, the first added launch to change (launch 1 is the requested warm-up), with the determinism or guard
    message, and writes nothing. bk_vk's measurement mode adds no launch (its lead-in is busy work of its own,
    backends/vulkan/busy.h), and its check runner has no such variant."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    if found.backend == "vk":
        pytest.skip("bk_vk: measurement mode adds no launch (its lead-in is busy work, backends/vulkan/busy.h)")
    skip_not_on(found, "measure")
    case = positive_relu_case(tmp_path / "cases")
    plain = run(check_command(found), RELU, variant, case, tmp_path / "plain", "--warmup", "1", "--iters", "2")
    assert plain.returncode == 0, describe(plain)
    out = tmp_path / "out"
    done = run(check_command(found), RELU, variant, case, out, "--warmup", "1", "--iters", "2", "--measure")
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    head = f"bk_{found.backend}: error: {RELU} {variant}: launch {LATE_LAUNCH}: "
    if variant == "guard_write_from_launch_40":
        assert lines[0] == (f"{head}the guard after the end of output 'out' ({POSITIVE} elements) changed, "
                            f"{GUARD_WRITE}: index {POSITIVE} holds 0x00000000, not the marker 0x7fc5a001; 1 of its "
                            "4096 elements changed"), describe(done)
    else:
        x = np.load(case / "x.npy")
        first, late = (int(np.float32(value).view(np.uint32)) for value in (x[0], x[0] + np.float32(1)))
        assert lines[0].startswith(f"{head}output 'out' differs from launch 1, but the variant is registered "
                                   f"deterministic: first at element [0] (flat index 0), {late:#010x} (")
        assert f") after launch {LATE_LAUNCH}, {first:#010x} (" in lines[0], describe(done)
        assert lines[0].endswith(") after launch 1"), describe(done)
    assert not out.exists()


@pytest.mark.parametrize("variant, index", [("read_after_end", POSITIVE - 1), ("read_before_start", 0)])
def test_a_read_out_of_range_fails_the_comparison_as_not_finite(listed, harness, tmp_path, variant, index):
    """copy_x's output but one element read one past the end (out[n - 1] = x[n]) or one before the start (out[0] =
    x[-1]) of x: the guard there is NaN, so exactly that element is not finite and the comparison fails it."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    skip_not_on(found, variant)
    result, message = kernel_outcome(found, harness, tmp_path, RELU, variant, positive_relu_case(tmp_path / "cases"))
    assert result == "failed" and f"reason 'nonfinite_actual': 1 of {POSITIVE} elements over" in message, message
    assert f"worst at ({index},): actual nan" in message, message


def test_saxpy_without_its_bound_check_ends_the_run_by_the_guard(listed, harness, tmp_path):
    """no_bound_check, op00_saxpy launched on whole blocks of 256 without the bound check: it passes on n1x (2**20
    elements, a whole number of blocks); on 1031 elements its last block computes 249 elements past the end of y,
    from x's and y's guards (NaN), and the guard of y ends the run."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    assert kernel_outcome(found, harness, tmp_path, SAXPY, "no_bound_check", case_dir(SAXPY, "n1x")) == ("passed", "")
    out = tmp_path / "out"
    done = run(check_command(found), SAXPY, "no_bound_check", saxpy_case(tmp_path / "cases", "tail_n1031", 1031), out,
               "--warmup", "1", "--iters", "1")
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    # bk_tt: 1031 elements are 2 tiles, its block 4: the 2 tiles after the end, 2048 elements of y's guard
    tensor, index, changed, of = (("1031 elements, stored as 2048", 2048, 2048, 8192) if found.backend == "tt" else
                                  ("1031 elements", 1031, 249, 4096))
    assert re.fullmatch(rf"bk_{found.backend}: error: {SAXPY} no_bound_check: launch 1: the guard after the end of "
                        rf"in-place tensor 'y' \({tensor}\) changed, {re.escape(GUARD_WRITE)}: index {index} holds "
                        rf"0x[0-9a-f]{{8}}, not the marker 0x7fc5a001; {changed} of its {of} elements changed",
                        lines[0]), describe(done)


# --- the inputs: the check after the last launch ------------------------------------------------------------------


def store_case(root, first):
    """root/op01_relu_fwd/first_<first>: the positive case's kind of x (no negative element) with x[0] = first, and
    out = x expected: the result of the input_store variants, which write |x| and store -|x[0]| into x."""
    x = (np.abs(np.random.default_rng(POSITIVE).standard_normal(POSITIVE)) + 0.5).astype(np.float32)
    x[0] = first
    return write_case(root, RELU, f"first_{first}".replace(".", "_"), {"x": x}, {"out": [POSITIVE]}, {},
                      values={"out": (x, x.astype(np.float64))})


def element_text(value):
    """A float32 element as the runner's messages print it: its bits and its value, "%.9g"."""
    value = np.float32(value)
    return f"{int(value.view(np.uint32)):#010x} ({float(value):.9g})"


def input_message(found, op, variant, when, name, index, now, uploaded):
    return (f"bk_{found.backend}: error: {op} {variant}: {when}: input '{name}' differs from its uploaded values, but "
            f"only an in-place tensor (one in the manifest's inputs and expected) may be written: first at element "
            f"{index} (flat index 0), {element_text(now)} now, {element_text(uploaded)} uploaded")


ONE_LAUNCH, THREE_LAUNCHES = ("--warmup", "0", "--iters", "1"), ("--warmup", "1", "--iters", "2")
# key: (variant, x[0] of the case, the run's options, its last launch)
INPUT_STORES = {
    "every-launch": ("input_store_every_launch", 1.5, THREE_LAUNCHES, 3),
    "every-launch-one-launch": ("input_store_every_launch", 1.5, ONE_LAUNCH, 1),
    "in-launch-2": ("input_store_in_launch_2", 1.5, THREE_LAUNCHES, 3),
    "in-prepare": ("input_store_in_prepare", 1.5, THREE_LAUNCHES, 3),
    "positive-zero-made-negative": ("input_store_every_launch", 0.0, THREE_LAUNCHES, 3),
}


@pytest.mark.parametrize("key", INPUT_STORES)
def test_a_store_into_an_input_ends_the_run(listed, tmp_path, key):
    """The input_store variants give the right output in every launch (|x| reads -|x[0]| back as x[0]) and store
    -|x[0]| into x: after the last launch the run ends with exit 1 and one line naming x, its element [0] and both bit
    patterns, and writes nothing. +0.0 made -0.0 is a store too: bytes, not values, are compared."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    variant, first, options, last = INPUT_STORES[key]
    if key == "in-prepare":
        skip_not_on(found, "prepare_store")
    out = tmp_path / "out"
    done = run(check_command(found), RELU, variant, store_case(tmp_path / "cases", first), out, *options)
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == input_message(found, RELU, variant, f"after launch {last}, the last", "x", "[0]",
                                     -np.float32(first), first), describe(done)
    assert not out.exists()


def test_a_store_into_a_second_input_is_named(listed, tmp_path):
    """input_store_into_g adds 1 to g[0, 0], op01_adam's second input and one that is not in place, in every launch
    (bk_vk: every run, the priming run included), and leaves p, m and v as restored: the run ends naming g."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    case = adam_case(tmp_path / "cases")
    g = np.load(case / "g.npy")
    now = g[0, 0]
    for _ in range(3 + (found.backend == "vk")):
        now = np.float32(now + np.float32(1))
    out = tmp_path / "out"
    done = run(check_command(found), "op01_adam", "input_store_into_g", case, out, *THREE_LAUNCHES)
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == input_message(found, "op01_adam", "input_store_into_g", "after launch 3, the last", "g",
                                     "[0, 0]", now, g[0, 0]), describe(done)
    assert not out.exists()


def test_a_store_into_an_int32_input_shows_its_integers(listed, tmp_path):
    """input_store_into_t stores 7 into t[0], op02_softmax_ce's int32 labels (2 there in model_b100): the run ends
    naming t, with both bit patterns and their values as integers."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    case = case_dir("op02_softmax_ce", "model_b100")
    uploaded = int(np.load(case / manifest_of(case)["inputs"]["t"]["file"]).flat[0])
    assert uploaded != 7
    out = tmp_path / "out"
    done = run(check_command(found), "op02_softmax_ce", "input_store_into_t", case, out, *THREE_LAUNCHES)
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == (f"bk_{found.backend}: error: op02_softmax_ce input_store_into_t: after launch 3, the last: "
                        "input 't' differs from its uploaded values, but only an in-place tensor (one in the "
                        "manifest's inputs and expected) may be written: first at element [0] (flat index 0), "
                        f"0x00000007 (7) now, {uploaded:#010x} ({uploaded}) uploaded"), describe(done)
    assert not out.exists()


def test_an_input_of_no_elements_has_nothing_to_compare(listed, tmp_path):
    """op01_relu_fwd on a case whose x and out have no element, with a variant that launches nothing (write_nothing):
    the check of the inputs downloads nothing and the run exits 0, writing its empty output."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    x = np.zeros(0, np.float32)
    case = write_case(tmp_path / "cases", RELU, "empty", {"x": x}, {"out": [0]}, {}, values={"out": (x, x)})
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "write_nothing", case, out, *THREE_LAUNCHES)
    assert done.returncode == 0 and done.stderr == "", describe(done)
    assert np.load(out / "out.npy").shape == (0,)


@pytest.mark.parametrize("variant", ["input_store_none", "input_store_and_back"])
def test_without_a_store_at_the_end_the_run_passes(listed, harness, tmp_path, variant):
    """input_store_none, the same kernel without the store, passes. input_store_and_back stores -|x[0]| in launch 2
    and |x[0]| back in launch 3, the last of the run: x holds its uploaded bytes again, and the run passes. That is a
    known limit, not a rule: the check compares the inputs after the last launch, not after every launch."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    assert kernel_outcome(found, harness, tmp_path, RELU, variant, store_case(tmp_path / "cases", 1.5)) == (
        "passed", "")


@pytest.mark.parametrize("op", [SAXPY, "op01_adam"])
def test_a_store_into_an_in_place_tensor_is_not_an_input_overwrite(listed, harness, tmp_path, op):
    """An in-place tensor is written on purpose and judged by the comparison of its output, not by the check of the
    inputs: op00_saxpy naive (y in place) on n1x exits 0, and so does add_one_in_place_every_launch, which adds 1 to
    p, m and v of op01_adam in every launch; its outputs are its inputs with element [0, 0] plus 1."""
    found = listed()
    command = iteration_command(found, tmp_path)
    if command is None:
        return
    if op == SAXPY:
        saxpy_naive(found)
        source = case_to_run(found, harness, command, SAXPY, "naive", case_dir(SAXPY, "n1x"))
        done = run(command, SAXPY, "naive", source, tmp_path / "saxpy", *THREE_LAUNCHES)
        assert done.returncode == 0 and done.stderr == "", describe(done)
        return
    case, out = adam_case(tmp_path / "cases"), tmp_path / "adam"
    done = run(check_command(found), op, "add_one_in_place_every_launch", case, out, *THREE_LAUNCHES)
    assert done.returncode == 0 and done.stderr == "", describe(done)
    for name in ("p", "m", "v"):
        expected = np.load(case / f"{name}.npy")
        expected[0, 0] += np.float32(1)
        assert np.load(out / f"{name}.npy").tobytes() == expected.tobytes(), name


def test_skip_op_checks_the_inputs_after_the_last_reset(listed, tmp_path):
    """Under --selftest skip-op the inputs are checked after the last reset. bk_cuda runs prepare, where
    input_store_in_prepare stores -|x[0]|: exit 1, naming the reset. bk_vk's prepare is the priming run, which skip-op
    leaves out with the op body: nothing stores, and the run exits 0."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    skip_not_on(found, "prepare_store")
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "input_store_in_prepare", store_case(tmp_path / "cases", 1.5), out,
               *THREE_LAUNCHES, "--selftest", "skip-op")
    if found.backend == "vk":
        assert done.returncode == 0 and done.stderr == "", describe(done)
        return
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == input_message(found, RELU, "input_store_in_prepare",
                                     "after the last reset (--selftest skip-op runs no launch)", "x", "[0]",
                                     np.float32(-1.5), np.float32(1.5)), describe(done)
    assert not out.exists()


# --- several operations in one launch ------------------------------------------------------------------------------


def test_a_zero_fill_then_an_accumulation_in_one_launch_passes(listed, harness, tmp_path):
    """zero_fill_then_accumulate: cudaMemsetAsync(out, 0) on the launch's stream, then out += x: passes on the
    positive case. accumulate_without_zero_fill, the same kernel alone, adds x to the poison (NaN) and fails."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    case = positive_relu_case(tmp_path / "cases")
    assert kernel_outcome(found, harness, tmp_path, RELU, "zero_fill_then_accumulate", case) == ("passed", "")
    result, message = kernel_outcome(found, harness, tmp_path, RELU, "accumulate_without_zero_fill", case)
    assert result == "failed" and f"reason 'nonfinite_actual': {POSITIVE} of {POSITIVE} elements over" in message, \
        message


def test_two_kernels_through_a_scratch_buffer_in_one_launch_pass(listed, harness, tmp_path):
    """two_pass, op00_saxpy as a first kernel writing a * x into a scratch buffer and a second adding it to y (the
    shape of a two-pass reduction): passes on n1x."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    assert kernel_outcome(found, harness, tmp_path, SAXPY, "two_pass", case_dir(SAXPY, "n1x")) == ("passed", "")


EXTRA_LAUNCHES = 20  # test_the_checks_after_each_launch_are_outside_the_timer: the launches between the two runs


@pytest.mark.parametrize("variant", ["empty_launch", "empty_launch_nondet"])
def test_the_checks_after_each_launch_are_outside_the_timer(listed, tmp_path, variant):
    """On a case of LARGE zeros (x, and out not in place), each launch of an empty kernel is followed by the checks:
    every guard, and a download of out (LARGE elements, 64 MiB) compared with the first launch's (empty_launch,
    deterministic) or folded into its envelope (empty_launch_nondet). The time per launch, from the process wall
    times of runs of 2 and 2 + EXTRA_LAUNCHES launches (the shorter of two runs each, less the lead-in that
    timing.json records), is dominated by them; the median device time and the median host wall-clock time, which
    the runner takes around the launch alone, are at most EMPTY_FRACTION of it."""
    found = listed()
    if iteration_command(found, tmp_path) is None:
        return
    work_dir = tmp_path / "large"  # removed at the end: about 0.3 GB of files
    try:
        case = write_case(work_dir / "cases", RELU, "large", {"x": np.zeros(LARGE, np.float32)}, {"out": [LARGE]}, {})
        seconds, timing = {}, None
        for iters in (2, 2 + EXTRA_LAUNCHES):
            seconds[iters] = math.inf
            for attempt in range(2):
                out = work_dir / f"{iters}-{attempt}"
                started = time.monotonic()
                done = run(check_command(found), RELU, variant, case, out, "--warmup", "0", "--iters", str(iters))
                elapsed = time.monotonic() - started
                assert done.returncode == 0, describe(done)
                timing = timing_of(out)
                # The lead-in before the first launch (bk_vk), of varying length: not a launch's (bk_tt has none)
                lead_in_ms = timing.get("power_state", {}).get("lead_in_ms", 0)
                seconds[iters] = min(seconds[iters], elapsed - lead_in_ms / 1000)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    per_launch_ms = (seconds[2 + EXTRA_LAUNCHES] - seconds[2]) / EXTRA_LAUNCHES * 1000
    assert timing["median_ms"] <= EMPTY_FRACTION * per_launch_ms, (timing, per_launch_ms)
    assert timing["host_wall_ms"] <= EMPTY_FRACTION * per_launch_ms, (timing, per_launch_ms)

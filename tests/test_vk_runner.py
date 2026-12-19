"""bk_vk's own rules of a run, beyond the iteration contract every runner shares (tests/test_runner_iterations.py):
the host file's submissions (backends/vulkan/op.h, "The rules"), the device time over several submissions
(backends/vulkan/vk/timer.h), the guard after a tensor's end at a distance, --spec (the specialization constants of
the run's pipelines, written to timing.json's "spec"), and --selftest drop-barrier with BK_VK_VALIDATION=1 (the
validation layer must report the barrier left out, and any validation message ends the run with exit 1).

The tests are bk_vk's. Each takes one requested backend through the fixture listed (tests/conftest.py: the runner and
its `list`, after the session's device check) and is skipped, with that reason, for a backend other than vk, so that a
session that does not request vk collects them without error. When vk is requested and bk_vk is missing, the first
test of this module stands for it and the others are deselected (tests/conftest.py, one_stand_in_per_module). The check
runner is <build>/checks/bk_vk_iteration_checks (backends/vulkan/checks/iteration_variants.cpp).

- A run that returns with a submission not waited for, or a command buffer begun and not submitted, exits 1; 64
  submissions in one run are allowed, a 65th exits 1 (the timestamp query pool's size).
- Two submissions in one run, 1 ms and 2 ms of device work: the device time is the sum of their intervals.
- One element written 100 past the end of out lands in out's guard: exit 1, the guard's message at index n + 100.
- --spec 0=64 and 0=256 on op00_saxpy naive: the output passes the vk key's comparison and timing.json's "spec" holds
  the value; an id the shader does not declare (7), a value not of the constant's type and a workgroup size the device
  does not allow exit 1; on passthrough (no pipeline) exit 1. A value that is not <id>=<value> with a decimal id, or
  an id given twice, is a usage error (exit 1) for every kind, a stub included; a well-formed one leaves a stub a
  stub. The four types (int, uint,
  float, bool) are applied as given, and their defaults otherwise.
- A SPIR-V module corrupted in its structure (cut at an instruction boundary or within an instruction, empty, not
  whole words, wrong magic, a word count of 0 or 0xffff, too few operands, an entry point without its function) is
  refused before any driver sees it: <build>/checks/bk_vk_module_check, which runs the runner's own checks on a file
  without a device, exits 1 with one line, within MODULE_TIMEOUT; the module the build compiled passes.
- With BK_VK_VALIDATION=1, op00_saxpy naive exits 0 with nothing on stderr; with --selftest drop-barrier added, the
  layer reports a synchronization hazard in every iteration, the run exits 1 with the count as the last line, printed
  once, and writes no output; the same for another op's output (copy_x, out not in place). drop-barrier on a kind
  without an op body exits 1. Independently of drop-barrier, a check variant without the barrier between two
  dispatches is reported (SYNC-HAZARD-READ_AFTER_WRITE) and ends the run under the switch, and runs without it.
"""

import json
import os
import re
import struct
import subprocess

import numpy as np
import pytest

from tests import case_files
from tests.compare import Refs, compare
from tests.test_runner_iterations import positive_relu_case
from tests.tolerances import lookup

TIMEOUT = 120  # seconds
SAXPY, RELU = "op00_saxpy", "op01_relu_fwd"
SPINS_MS = 3.0  # spin_in_two_submissions: 1 ms and 2 ms of device work, in two submissions
VALIDATION = "BK_VK_VALIDATION"
MESSAGE = re.compile(r"\[validation (warning|error)\] ")  # a validation message's line (backends/vulkan/vk/context.h)


def vk_found(listed, registry_backend):
    """The Discovery of bk_vk; a skip for any other backend (before listed(), so that a missing runner of another
    backend does not stand in here)."""
    if registry_backend != "vk":
        pytest.skip("bk_vk's own test: the rules of a Vulkan run, --spec and --selftest drop-barrier are bk_vk's")
    return listed()


def check_command(found):
    path = found.runner.parent.parent / "checks" / "bk_vk_iteration_checks"
    assert path.is_file(), f"{path} is missing: it is built with the runner (backends/vulkan/CMakeLists.txt)"
    return (str(path),)


def environment(validation):
    env = {key: value for key, value in os.environ.items() if key != VALIDATION}
    if validation is not None:
        env[VALIDATION] = validation
    return env


def run(command, op, variant, case, out, *options, validation=None):
    return subprocess.run([*command, "run", op, "--variant", variant, "--case", str(case), "--out", str(out),
                           *map(str, options)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=TIMEOUT, env=environment(validation))


def describe(done):
    return f"{' '.join(map(str, done.args))}: exit {done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}"


def case_dir(op, case):
    path = case_files.cases_dir() / op / case
    assert (path / "manifest.json").is_file(), f"{path} is missing ({case_files.missing_message()})"
    return path


def error_line(done):
    """Exit 1 with one line on stderr, bk_vk's error: return it."""
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1 and lines[0].startswith("bk_vk: error: "), describe(done)
    return lines[0]


# --- the rules of a run ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant, says", [
    ("submission_not_waited_for", "returned with 1 submission not waited for and 0 command buffers begun and not "
                                  "submitted"),
    ("command_buffer_not_submitted", "returned with 0 submissions not waited for and 1 command buffer begun and not "
                                     "submitted"),
], ids=["not-waited-for", "not-submitted"])
def test_a_run_waits_for_every_submission(listed, registry_backend, tmp_path, variant, says):
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    line = error_line(run(check_command(found), RELU, variant, case_dir(RELU, "relu2_b100"), out))
    assert line.startswith(f"bk_vk: error: {RELU} {variant}: ") and says in line, line
    assert not out.exists()


def test_a_run_times_at_most_64_submissions(listed, registry_backend, tmp_path):
    found = vk_found(listed, registry_backend)
    case = case_dir(RELU, "relu2_b100")
    done = run(check_command(found), RELU, "submissions_64", case, tmp_path / "64", "--warmup", "0", "--iters", "2")
    assert done.returncode == 0 and done.stderr == "", describe(done)
    line = error_line(run(check_command(found), RELU, "submissions_65", case, tmp_path / "65"))
    assert f"{RELU} submissions_65: more than 64 command buffers begun in one run" in line, line


def test_the_device_time_is_the_sum_over_submissions(listed, registry_backend, tmp_path):
    """spin_in_two_submissions: 1 ms then 2 ms of device work (by the device's own clock), in two submissions, the
    second begun once the first is waited for: every device time is at least their sum (5 % below for the two
    clocks), and the host wall-clock time, which also covers the time between them, at least that."""
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "spin_in_two_submissions", case_dir(RELU, "relu2_b100"), out, "--warmup",
               "1", "--iters", "3")
    assert done.returncode == 0, describe(done)
    timing = json.loads((out / "timing.json").read_text())
    assert len(timing["iters_ms"]) == 3 and min(timing["iters_ms"]) >= 0.95 * SPINS_MS, timing
    assert timing["host_wall_ms"] >= timing["median_ms"], timing


def test_a_write_100_past_the_end_ends_the_run_by_the_guard(listed, registry_backend, tmp_path):
    """The descriptor of out reaches the end of its guard: one element written 100 past its end changes the guard."""
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    line = error_line(run(check_command(found), RELU, "write_100_after_end", positive_relu_case(tmp_path / "cases"),
                          out, "--warmup", "1", "--iters", "1"))
    assert line == (f"bk_vk: error: {RELU} write_100_after_end: launch 1: the guard after the end of output 'out' "
                    "(1000 elements) changed, a write out of range (of this buffer, or a far one of a neighbouring "
                    "buffer): index 1100 holds 0x00000000, not the marker 0x7fc5a001; 1 of its 4096 elements "
                    "changed"), line
    assert not out.exists()


# --- --spec ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", [64, 256])
def test_spec_sets_the_workgroup_size_of_saxpy(listed, registry_backend, tmp_path, size):
    found = vk_found(listed, registry_backend)
    source, out = case_dir(SAXPY, "n1x"), tmp_path / "out"
    done = run(found.command, SAXPY, "naive", source, out, "--warmup", "1", "--iters", "2", "--spec", f"0={size}")
    assert done.returncode == 0 and done.stderr == "", describe(done)
    refs = Refs(np.load(source / "y.f32.npy"), np.load(source / "y.f64.npy"))
    result = compare(np.load(out / "y.npy"), refs, lookup("vk", "fp32", "det", SAXPY, "y"))
    assert result.ok, result
    assert json.loads((out / "timing.json").read_text())["spec"] == {"op00_saxpy_naive": {"0": size}}


@pytest.mark.parametrize("spec, says", [
    (["7=1"], "--spec 7=1: no shader of this run declares that specialization constant (op00_saxpy_naive declares 0)"),
    (["0=-1"], "pipeline 'op00_saxpy_naive': --spec 0=-1: not a uint"),
    (["0=1.5"], "pipeline 'op00_saxpy_naive': --spec 0=1.5: not a uint"),
    (["0=2048"], "pipeline 'op00_saxpy_naive': workgroup size 2048 x 1 x 1 is not one the device allows"),
], ids=["undeclared-id", "negative-uint", "float-for-uint", "workgroup-too-large"])
def test_spec_refuses_what_the_shader_does_not_declare(listed, registry_backend, tmp_path, spec, says):
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    options = [item for value in spec for item in ("--spec", value)]
    line = error_line(run(found.command, SAXPY, "naive", case_dir(SAXPY, "n1x"), out, *options))
    assert says in line, line
    assert not (out / "timing.json").exists()


# --spec values that are not <id>=<value> with a decimal id, or that repeat an id: usage errors, found when the command
# line is read, so exit 1 for every kind, a stub included.
MALFORMED_SPEC = {
    "no-equals": (["x"], "--spec 'x': not <id>=<value>"),
    "no-value": (["0="], "--spec '0=': not <id>=<value>"),
    "no-id": (["=4"], "--spec '=4': not <id>=<value>"),
    "id-not-decimal": (["x=1"], "--spec 'x=1': not <id>=<value>"),
    "id-negative": (["-1=2"], "--spec '-1=2': not <id>=<value>"),
    "id-too-large": (["4294967296=1"], "--spec '4294967296=1': not <id>=<value>"),
    "id-twice": (["0=64", "0=128"], "--spec 0 is given more than once"),
}


@pytest.mark.parametrize("spec, says", MALFORMED_SPEC.values(), ids=MALFORMED_SPEC.keys())
@pytest.mark.parametrize("variant", ["stub", "passthrough"])
def test_a_malformed_spec_is_a_usage_error(listed, registry_backend, tmp_path, variant, spec, says):
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    options = [f"--spec={value}" for value in spec]
    done = run(found.command, RELU, variant, case_dir(RELU, "relu2_b100"), out, *options)
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and lines[-1].startswith("bk_vk: error: ") and says in lines[-1], describe(done)
    assert "BK_NOT_IMPLEMENTED" not in done.stderr and done.stdout == "" and not out.exists(), describe(done)


def test_a_well_formed_spec_on_a_stub_is_still_a_stub(listed, registry_backend, tmp_path):
    """Whether a shader declares the id, and the value's type, are checked with the pipelines: a stub has none and
    exits 2 with the sentinel."""
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    done = run(found.command, RELU, "stub", case_dir(RELU, "relu2_b100"), out, "--spec", "7=x")
    assert done.returncode == 2 and done.stderr.splitlines()[-1:] == [
        f"BK_NOT_IMPLEMENTED op={RELU} variant=stub"], describe(done)
    assert not out.exists()


def test_spec_on_a_kind_without_a_pipeline_exits_1(listed, registry_backend, tmp_path):
    found = vk_found(listed, registry_backend)
    line = error_line(run(found.command, SAXPY, "passthrough", case_dir(SAXPY, "n1x"), tmp_path / "out", "--spec",
                          "0=64"))
    assert "--spec sets specialization constants of the pipelines of a kernel's shaders" in line, line


@pytest.mark.parametrize("spec, values, applied", [
    ([], [-1.0, 2.0, 0.25, 0.0], {"1": -1, "2": 2, "3": 0.25, "4": False}),
    (["1=-7", "2=9", "3=1.5", "4=true"], [-7.0, 9.0, 1.5, 1.0], {"1": -7, "2": 9, "3": 1.5, "4": True}),
], ids=["defaults", "given"])
def test_spec_applies_every_type_of_constant(listed, registry_backend, tmp_path, spec, values, applied):
    """check_spec_types.comp writes its constants 1 (int), 2 (uint), 3 (float) and 4 (bool) into out[0..3]."""
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    options = [item for value in spec for item in ("--spec", value)]
    done = run(check_command(found), RELU, "spec_types", case_dir(RELU, "relu2_b100"), out, "--warmup", "0",
               "--iters", "1", *options)
    assert done.returncode == 0 and done.stderr == "", describe(done)
    assert np.load(out / "out.npy").ravel()[:4].tolist() == values
    assert json.loads((out / "timing.json").read_text())["spec"] == {"check_spec_types": applied}


# --- the structural checks of a SPIR-V module (backends/vulkan/vk/pipeline.h, inspect_module) ------------------------

MODULE_TIMEOUT = 10  # seconds: a check that hangs fails
OP_TYPE_INT, OP_ENTRY_POINT, OP_FUNCTION_END = 21, 15, 56


def instructions(words):
    """[(index of the first word, opcode, word count)] of a module's words after the header of 5."""
    found, at = [], 5
    while at < len(words):
        count, opcode = words[at] >> 16, words[at] & 0xFFFF
        found.append((at, opcode, count))
        at += count
    return found


def cut_mid_instruction(words):
    at, opcode, count = [item for item in instructions(words) if item[2] >= 2][-1]
    return words[:at + 1]


def with_word(index_of, value):
    def corrupt(words):
        words = list(words)
        words[index_of(words)] = value(words[index_of(words)])
        return words
    return corrupt


def first(opcode):
    return lambda words: next(at for at, code, count in instructions(words) if code == opcode)


# key: (corruption of the module's words, or of its bytes for a key starting with "bytes-", what the error says)
MODULE_CORRUPTIONS = {
    "cut-at-an-instruction-boundary": (lambda words: words[:-1], "its last instruction is not OpFunctionEnd"),
    "cut-mid-instruction": (cut_mid_instruction, "runs past the module's end"),
    "bytes-empty": (lambda data: b"", "not a SPIR-V module (0 bytes"),
    "bytes-not-whole-words": (lambda data: data + b"\0", "not a whole number of 32-bit words"),
    "wrong-magic": (with_word(lambda words: 0, lambda word: word ^ 1), "no magic number"),
    "word-count-0": (with_word(lambda words: 5, lambda word: word & 0xFFFF), "has a word count of 0"),
    "word-count-0xffff": (with_word(lambda words: 5, lambda word: 0xFFFFFFFF), "runs past the module's end"),
    "OpTypeInt-too-few-operands": (with_word(first(OP_TYPE_INT), lambda word: (2 << 16) | OP_TYPE_INT),
                                   "has 1 operands, fewer than 3"),
    "entry-point-function-missing": (with_word(lambda words: first(OP_ENTRY_POINT)(words) + 2,
                                               lambda word: 0xFFFF), "the entry point's function is not in the module"),
}


def module_check(found):
    path = found.runner.parent.parent / "checks" / "bk_vk_module_check"
    assert path.is_file(), f"{path} is missing: it is built with the runner (backends/vulkan/CMakeLists.txt)"
    return str(path)


def saxpy_module(found):
    path = found.runner.parent.parent / "backends" / "vulkan" / "shaders" / "op00_saxpy_naive.spv"
    assert path.is_file(), f"{path} is missing: the build compiles shaders/op00_saxpy_naive.comp"
    return path.read_bytes()


def test_the_built_module_passes_the_structural_checks(listed, registry_backend, tmp_path):
    found = vk_found(listed, registry_backend)
    words = struct.unpack(f"<{len(saxpy_module(found)) // 4}I", saxpy_module(found))
    assert words[-1] == (1 << 16) | OP_FUNCTION_END, "the compiled module does not end with OpFunctionEnd"
    done = subprocess.run([module_check(found), str(found.runner.parent.parent / "backends" / "vulkan" / "shaders" /
                                                    "op00_saxpy_naive.spv")], capture_output=True, text=True,
                          timeout=MODULE_TIMEOUT, stdin=subprocess.DEVNULL)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", ""), describe(done)


@pytest.mark.parametrize("key", MODULE_CORRUPTIONS)
def test_a_corrupted_module_is_refused_before_the_driver(listed, registry_backend, tmp_path, key):
    found = vk_found(listed, registry_backend)
    corrupt, says = MODULE_CORRUPTIONS[key]
    data = saxpy_module(found)
    if key.startswith("bytes-"):
        corrupted = corrupt(data)
    else:
        words = corrupt(list(struct.unpack(f"<{len(data) // 4}I", data)))
        corrupted = struct.pack(f"<{len(words)}I", *words)
    assert corrupted != data
    path = tmp_path / "corrupted.spv"
    path.write_bytes(corrupted)
    done = subprocess.run([module_check(found), str(path)], capture_output=True, text=True, timeout=MODULE_TIMEOUT,
                          stdin=subprocess.DEVNULL)
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1 and lines[0].startswith("bk_vk_module_check: error: "), \
        describe(done)
    assert says in lines[0], lines[0]


# --- validation and --selftest drop-barrier --------------------------------------------------------------------------


def test_a_kernel_run_under_validation_has_no_message(listed, registry_backend, tmp_path):
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    done = run(found.command, SAXPY, "naive", case_dir(SAXPY, "n1x"), out, "--warmup", "1", "--iters", "2",
               validation="1")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", ""), describe(done)
    assert (out / "timing.json").is_file()


def test_drop_barrier_is_reported_and_ends_the_run(listed, registry_backend, tmp_path):
    """--selftest drop-barrier records the restore into the op's first command buffer without the barrier before the
    dispatch: the layer reports a synchronization hazard in each of the 3 iterations, every message is a line of
    stderr, and the count ends the run as its last line, once."""
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    done = run(found.command, SAXPY, "naive", case_dir(SAXPY, "n1x"), out, "--warmup", "1", "--iters", "2",
               "--selftest", "drop-barrier", validation="1")
    lines = done.stderr.splitlines()
    messages = [line for line in lines if MESSAGE.match(line)]
    assert done.returncode == 1 and messages and all("SYNC-HAZARD" in line for line in messages), describe(done)
    errors = [line for line in lines if line.startswith("bk_vk: error: ")]
    assert errors == [lines[-1]] == [f"bk_vk: error: {len(messages)} validation message{'s' * (len(messages) > 1)} "
                                     "above (BK_VK_VALIDATION=1): any validation message ends the run with exit 1"], \
        describe(done)
    assert len(lines) == len(messages) + 1, describe(done)
    assert not out.exists()


def assert_reported(done, hazard):
    """Exit 1: one or more validation messages naming hazard, each a line of stderr, then the count as the last line,
    once."""
    lines = done.stderr.splitlines()
    messages = [line for line in lines if MESSAGE.match(line)]
    assert done.returncode == 1 and messages and all(hazard in line for line in messages), describe(done)
    count = f"{len(messages)} validation message{'s' * (len(messages) > 1)} above"
    assert lines == messages + [f"bk_vk: error: {count} (BK_VK_VALIDATION=1): any validation message ends the run "
                                "with exit 1"], describe(done)


def test_a_missing_barrier_between_dispatches_is_reported(listed, registry_backend, tmp_path):
    """An independent check of the validation count: two_pass_without_barrier (the check runner) leaves out the
    barrier between a dispatch that writes a scratch buffer and one that reads it. Under BK_VK_VALIDATION=1 the layer
    reports the read-after-write hazard and the run ends with exit 1, writing nothing; without the switch nothing
    reports it and the run exits 0."""
    found = vk_found(listed, registry_backend)
    source = case_dir(SAXPY, "n1x")
    checked = run(check_command(found), SAXPY, "two_pass_without_barrier", source, tmp_path / "checked", "--warmup",
                  "0", "--iters", "2", validation="1")
    assert_reported(checked, "SYNC-HAZARD-READ_AFTER_WRITE")
    assert not (tmp_path / "checked").exists()
    unchecked = run(check_command(found), SAXPY, "two_pass_without_barrier", source, tmp_path / "unchecked",
                    "--warmup", "0", "--iters", "2")
    assert unchecked.returncode == 0 and unchecked.stderr == "", describe(unchecked)


def test_drop_barrier_is_reported_for_another_op(listed, registry_backend, tmp_path):
    """drop-barrier on another op and output: copy_x (the check runner) writes out, which is not in place, so the
    poison's fill of out meets the dispatch's write without a barrier."""
    found = vk_found(listed, registry_backend)
    out = tmp_path / "out"
    done = run(check_command(found), RELU, "copy_x", positive_relu_case(tmp_path / "cases"), out, "--warmup", "0",
               "--iters", "2", "--selftest", "drop-barrier", validation="1")
    assert_reported(done, "SYNC-HAZARD")
    assert not out.exists()


def test_drop_barrier_needs_a_kernel(listed, registry_backend, tmp_path):
    found = vk_found(listed, registry_backend)
    line = error_line(run(found.command, SAXPY, "passthrough", case_dir(SAXPY, "n1x"), tmp_path / "out",
                          "--selftest", "drop-barrier"))
    assert "--selftest drop-barrier records the restore into the op body's first command buffer" in line, line

"""Tests for ref/bf16_case.py: the one rounding to bfloat16, bit for bit against PyTorch; the recomputation, bit for
bit against the dumped files; the derived cases (what is rounded, what is copied byte for byte, what is
recomputed); the formats a variant's description gives; the session's set of derived cases and the command line;
and the connection of a runner that holds its float32 tensors in bfloat16 to the judgment.

The oracle of the rounding is PyTorch's float32 -> bfloat16 -> float32 conversion on CPU (torch is a dev
dependency): on every float32 input of the dumped cases, on ties (low 16 bits 0x8000 with bit 16 even and odd),
subnormals, both zeros, the largest bfloat16 and the values just above it, the infinities, and a million random
finite bit patterns. Where PyTorch gives an infinity for a finite value, round_to_bf16 must raise instead (its rule:
a finite value that rounds to an infinity is an error), and it must raise for a NaN.

The recomputation without a rounded input must give every dumped file bit for bit; that holds only in the
environment the cases were dumped in (NumPy's exp and log code, the BLAS kernel: cases/environment.json), so the
test first compares this process's environment with that record (the fields tests/fp32_candidates.py compares) and
is skipped elsewhere, the reason naming each differing field, as the exact-figure tests of tests/test_tolerances.py
and tests/test_fp32_candidates.py are (CONTEXT §8, "when the environment differs").

The connection tests run a throwaway bk_tt (an executable Python script written here: `list`, an argument-less
`describe` that gives every float32 tensor the format Float16_b, and `run`, which refuses a Float16_b input that
bfloat16 does not represent, as bk_tt does, and rounds nothing) through the harness itself: tests/conftest.py's
discovery (_discover: `list`, then `describe`), its parameters (_op_params, each carrying the variant's `describe`
entry), and Harness.check, which runs the variant on its derived case and judges a kernel's outputs against the
recomputed reference, passthrough_bf16's bit for bit against the rounded fp32 files. They also check what discovery
does with a `describe` that fails or disagrees with `list` (a failing parameter, no fallback), that no other runner
is described, and the summary section of bfloat16 inputs.
"""

import dataclasses
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ref import bf16_case
from ref.bf16_case import (BFLOAT16, FLOAT32, INT32, Bf16CaseError, DerivedCases, Plan, is_bf16, parse_described,
                           parse_description, plan, recompute, round_to_bf16, tensor_formats)
from ref.dump import ENVIRONMENT_FILE
from tests import case_files
from tests import fp32_candidates as fc

REPOSITORY = Path(__file__).resolve().parents[1]
CASES = case_files.dumped_cases()
U32 = np.uint32
BF16_MAX = 0x7F7F0000  # the largest finite bfloat16, 3.3895314e38, as float32 bits


def _case(op, name):
    """The dumped case op/name; fails the test when the cases are missing (CONTEXT §1.5)."""
    found = [case for case in CASES if (case.op, case.name) == (op, name)]
    assert found, case_files.missing_message()
    return found[0]


def _floats(bits):
    return np.asarray(bits, dtype=np.uint64).astype(U32).view(np.float32)


def _torch_bits(values):
    """PyTorch's float32 -> bfloat16 -> float32 of the float32 array values, as uint32 bits."""
    converted = torch.from_numpy(np.array(values, dtype=np.float32)).to(torch.bfloat16).to(torch.float32)
    return converted.numpy().view(U32)


def _assert_like_torch(values):
    """round_to_bf16 gives PyTorch's bits wherever PyTorch's result is finite, and raises for each value PyTorch
    takes from a finite value to an infinity; returns how many raised."""
    expected = _torch_bits(values)
    overflow = np.isfinite(values) & ~np.isfinite(expected.view(np.float32))
    assert np.array_equal(round_to_bf16(values[~overflow]).view(U32), expected[~overflow])
    for value in values[overflow]:
        with pytest.raises(ValueError, match="round to an infinity"):
            round_to_bf16(np.array([value]))
    return int(overflow.sum())


# --- the rounding --------------------------------------------------------------------------------------------


def test_rounding_matches_torch_on_every_dumped_input():
    """Every float32 input of every dumped case (the whole dump, tests/case_files.py) rounds as PyTorch rounds it;
    none overflows."""
    assert CASES, case_files.missing_message()
    problems = case_files.dump_problems()
    assert not problems, "\n".join(problems)
    count = 0
    for case in CASES:
        for name, array in case_files.inputs(case).items():
            if array.dtype == np.float32:
                assert _assert_like_torch(array) == 0, (case.path, name)
                count += array.size
    assert count > 10**7


def _special_bits():
    """Ties (low half 0x8000) and their neighbours with an even and an odd bit 16, every subnormal high half,
    zeros, normal values, the largest bfloat16 and every kind of value above it, in both signs."""
    lows = (0x0000, 0x0001, 0x7FFF, 0x8000, 0x8001, 0xFFFF)
    highs = (*range(0x0000, 0x0081), 0x0100, 0x0101, 0x3F80, 0x3F81, 0x4049, 0x7F7E, 0x7F7F)
    bits = [high << 16 | low for high in highs for low in lows]
    return np.array(bits + [bit | 0x80000000 for bit in bits], dtype=np.uint64)


def test_rounding_matches_torch_on_ties_subnormals_zeros_and_the_largest_values():
    """The special patterns round as PyTorch rounds them; the ties go to the even neighbour; a value at or above
    the halfway point beyond the largest bfloat16 raises (PyTorch gives an infinity), one below it rounds to that
    largest value; the infinities stay; a NaN raises."""
    values = _floats(_special_bits())
    assert _assert_like_torch(values) == 2 * 3  # test_the_special_patterns_that_overflow names the six
    cases = {0x3F808000: 0x3F800000, 0x3F818000: 0x3F820000, 0x3F807FFF: 0x3F800000, 0x3F808001: 0x3F810000,
             0x00008000: 0x00000000, 0x00018000: 0x00020000, 0x007FFFFF: 0x00800000, 0x007F7FFF: 0x007F0000,
             0x00000001: 0x00000000, 0x80000000: 0x80000000, 0x80008000: 0x80000000, 0x00000000: 0x00000000,
             BF16_MAX: BF16_MAX, BF16_MAX | 0x7FFF: BF16_MAX, 0x7F800000: 0x7F800000, 0xFF800000: 0xFF800000,
             0xFF7F7FFF: 0xFF7F0000}
    for given, expected in cases.items():
        assert round_to_bf16(_floats([given])).view(U32)[0] == expected, hex(given)
    for given in (0x7F7F8000, 0x7F7FFFFF, 0xFF7F8000, 0xFF7FFFFF):
        with pytest.raises(ValueError, match="round to an infinity"):
            round_to_bf16(_floats([given]))
    for nan in (0x7FC00000, 0x7F800001, 0xFFC00001):
        assert np.isnan(_torch_bits(_floats([nan])).view(np.float32)).all()
        with pytest.raises(ValueError, match="NaN"):
            round_to_bf16(_floats([1, nan]))


def test_the_special_patterns_that_overflow():
    """Of _special_bits, exactly the high half 0x7F7F with a low half of 0x8000 or more overflows, in both signs:
    0x7F7F has an odd bit 16, so its tie rounds up."""
    bits = _special_bits()
    magnitude = bits & 0x7FFFFFFF
    overflowing = (magnitude >> 16 == 0x7F7F) & ((magnitude & 0xFFFF) >= 0x8000)
    assert int(overflowing.sum()) == 2 * 3
    expected = _torch_bits(_floats(bits)).view(np.float32)
    assert np.array_equal(~np.isfinite(expected), overflowing)


def test_rounding_matches_torch_on_a_million_random_bit_patterns():
    """10**6 random finite float32 bit patterns (fixed seed) round as PyTorch rounds them; the few at or above the
    overflow point raise."""
    rng = np.random.default_rng(20261219)
    bits = rng.integers(0, 2**32, size=1_100_000, dtype=np.uint64)
    bits = bits[(bits & 0x7F800000) != 0x7F800000][:10**6]
    assert bits.size == 10**6
    values = _floats(bits)
    overflowing = _assert_like_torch(values)
    assert overflowing == int((((bits & 0x7FFFFFFF) >= 0x7F7F8000)).sum())


def test_rounding_is_idempotent_and_clears_the_low_bits():
    """Rounding a rounded value changes nothing, every rounded value has its low 16 bits 0 (is_bf16), the input is
    not changed, the shape is kept, a numpy.float32 gives a numpy.float32, and other dtypes are refused."""
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2**32, size=200_000, dtype=np.uint64)
    bits = bits[((bits & 0x7F800000) != 0x7F800000) & ((bits & 0x7FFFFFFF) < 0x7F7F8000)]
    values = _floats(bits[:100_000]).reshape(-1, 2)
    before = values.copy()
    once = round_to_bf16(values)
    assert once.shape == values.shape and once.dtype == np.float32
    assert np.array_equal(values.view(U32), before.view(U32))
    assert np.array_equal(round_to_bf16(once).view(U32), once.view(U32))
    assert not (once.view(U32) & 0xFFFF).any() and is_bf16(once) and not is_bf16(values)
    scalar = round_to_bf16(np.float32(1.00390625))
    assert type(scalar) is np.float32 and scalar == np.float32(1.0)
    for wrong in (np.array([1.0]), np.array([1], dtype=np.int32), 1.5):
        with pytest.raises(TypeError, match="float32"):
            round_to_bf16(wrong)
    with pytest.raises(TypeError, match="float32"):
        is_bf16(np.array([1.0]))


# --- the recomputation ---------------------------------------------------------------------------------------


def _cases_record():
    return json.loads((case_files.cases_dir() / ENVIRONMENT_FILE).read_text(encoding="utf-8"))


def dump_environment_problem(record):
    """None when this process runs in the environment of record (the cases' environment.json) in every field that
    tests/fp32_candidates.py compares (fc.environment_fields, all but fc.NOT_COMPARED); else a message naming each
    differing field with the dumped and the current value, one line each, and what to do."""
    dumped, current = fc.environment_fields(record), fc.environment_fields()
    lines = [f"  {name}: dumped {dumped.get(name)!r}, this process {current.get(name)!r}"
             for name in dict.fromkeys([*dumped, *current])
             if name not in fc.NOT_COMPARED and dumped.get(name) != current.get(name)]
    if not lines:
        return None
    return "\n".join([f"the cases ({ENVIRONMENT_FILE}) were dumped in another environment than this process's:",
                      *lines, "the recomputation gives the dumped files bit for bit only in their environment: run "
                              "where it holds, or dump the cases again in this one"])


def test_recomputation_without_rounding_gives_the_dumped_files_bit_for_bit():
    """recompute() with no rounded input, on every dumped case, gives each expected output's fp64 and fp32 file bit
    for bit, and the inputs as they are: the path a derived case is made by computes as the dump does. Skipped,
    with every differing field, outside the dump's environment."""
    assert CASES, case_files.missing_message()
    problem = dump_environment_problem(_cases_record())
    if problem is not None:
        pytest.skip(problem)
    for case in CASES:
        inputs, outputs = recompute(case.path)
        for name, array in case_files.inputs(case).items():
            assert inputs[name] is not array and np.array_equal(inputs[name], array), (case.path, name)
        assert list(outputs) == case.outputs
        for name, (fp64, fp32) in outputs.items():
            refs = case_files.refs(case, name)
            assert fp64.dtype == refs.fp64.dtype and np.array_equal(fp64.view(np.uint64), refs.fp64.view(np.uint64))
            assert fp32.dtype == refs.fp32.dtype and np.array_equal(fp32.view(U32), refs.fp32.view(U32)), name


def test_the_recomputation_test_is_skipped_in_another_environment(tmp_path, monkeypatch):
    """With an environment.json naming another NumPy version (a copy; the cases stay the real ones), the test above
    is skipped, not failed, and its reason names that field with both values."""
    record = _cases_record()
    record["numpy"] += "-other"
    (tmp_path / ENVIRONMENT_FILE).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setenv(case_files.CASES_DIR_VARIABLE, str(tmp_path))
    with pytest.raises(pytest.skip.Exception) as skipped:
        test_recomputation_without_rounding_gives_the_dumped_files_bit_for_bit()
    lines = skipped.value.msg.splitlines()
    assert lines[0] == f"the cases ({ENVIRONMENT_FILE}) were dumped in another environment than this process's:"
    assert f"  numpy: dumped {record['numpy']!r}, this process {fc.environment_fields()['numpy']!r}" in lines


# --- descriptions, formats and plans -------------------------------------------------------------------------

SOFTMAX = {"op": "op02_softmax_ce", "case": "tiny",
           "inputs": {"x": {"file": "x.npy", "dtype": "float32", "shape": [4, 3]},
                      "t": {"file": "t.npy", "dtype": "int32", "shape": [4]}},
           "expected": {"loss": {"fp64": "loss.f64.npy", "fp32": "loss.f32.npy", "shape": [1]},
                        "dx": {"fp64": "dx.f64.npy", "fp32": "dx.f32.npy", "shape": [4, 3]}}, "params": {}}
SAXPY = {"op": "op00_saxpy", "case": "tiny",
         "inputs": {"x": {"file": "x.npy", "dtype": "float32", "shape": [8]},
                    "y": {"file": "y.npy", "dtype": "float32", "shape": [8]}},
         "expected": {"y": {"fp64": "y.f64.npy", "fp32": "y.f32.npy", "shape": [8]}}, "params": {"a": 2.5}}


def _described(kind="kernel", default=BFLOAT16, **own):
    return {"kind": kind, "math_fidelity": "HiFi4", "format": default, "view": "last_two",
            **{f"format.{name}": value for name, value in own.items()}}


def test_parse_described_and_parse_description():
    """The argument-less describe's "<op> <variant> <key>: <value>" lines and one variant's "<key>: <value>" lines;
    a line of another form, or a key given twice, is a ValueError naming the line."""
    text = ("op00_saxpy naive kind: kernel\nop00_saxpy naive format: Float16_b\nop00_saxpy naive format.y: Float32\n"
            "op00_saxpy naive padding.x: -inf\nop01_relu_fwd stub kind: stub\n")
    assert parse_described(text) == {
        ("op00_saxpy", "naive"): {"kind": "kernel", "format": "Float16_b", "format.y": "Float32", "padding.x": "-inf"},
        ("op01_relu_fwd", "stub"): {"kind": "stub"}}
    assert parse_described("") == {}
    for bad in ("op00_saxpy naive kind kernel", "op00_saxpy kind: kernel", "op00_saxpy naive kind: ",
                "op00_saxpy naive kind: kernel\nop00_saxpy naive kind: stub", "op-00 naive kind: kernel"):
        with pytest.raises(ValueError, match="line"):
            parse_described(bad)
    assert parse_description("kind: kernel\nformat: Float16_b\nformat.x: Float32\n") == {
        "kind": "kernel", "format": "Float16_b", "format.x": "Float32"}
    for bad in ("kind kernel", "kind: kernel\nkind: stub", "op00_saxpy naive kind: kernel"):
        with pytest.raises(ValueError, match="line"):
            parse_description(bad)


def test_tensor_formats_from_a_description():
    """format gives every float32 tensor its format and format.<tensor> one tensor's; an int32 tensor is Int32;
    an output that is not an input is a tensor too."""
    assert tensor_formats(_described(), SOFTMAX) == {"x": BFLOAT16, "t": INT32, "loss": BFLOAT16, "dx": BFLOAT16}
    assert tensor_formats(_described(default=FLOAT32, x=BFLOAT16), SOFTMAX) == {
        "x": BFLOAT16, "t": INT32, "loss": FLOAT32, "dx": FLOAT32}
    assert tensor_formats(_described(t=INT32, dx=FLOAT32), SOFTMAX)["dx"] == FLOAT32
    assert tensor_formats(_described(y=FLOAT32), SAXPY) == {"x": BFLOAT16, "y": FLOAT32}


@pytest.mark.parametrize("description, says", [
    ({"kind": "kernel"}, "gives no format"),
    (_described(default="Bfp8_b"), "format 'Bfp8_b'"),
    (_described(default=INT32), "format 'Int32'"),
    (_described(w=BFLOAT16), "format.w: not a tensor of op02_softmax_ce tiny"),
    (_described(t=BFLOAT16), "format.t 'Float16_b': tensor t is int32"),
    (_described(t=FLOAT32), "format.t 'Float32': tensor t is int32"),
    (_described(x=INT32), "format.x 'Int32': tensor x is float32"),
    (_described(x="float16"), "format.x 'float16': tensor x is float32"),
], ids=["no-format", "bfp8", "int32-default", "unknown-tensor", "bf16-label", "float32-label", "int32-real",
        "unknown-format"])
def test_tensor_formats_refuses_what_does_not_fit(description, says):
    with pytest.raises(Bf16CaseError, match=says):
        tensor_formats(description, SOFTMAX)


def test_the_plan_of_each_kind():
    """A stub, and any variant without a Float16_b input, runs on the original case (None); every other kind with
    one runs on a derived case recomputed (kernel), passthrough_bf16 on one with its Float16_b fp32 files rounded;
    the key names the mode and every tensor it rounds."""
    assert plan({"kind": "stub"}, SOFTMAX) is None
    assert plan(_described(kind="stub"), SOFTMAX) is None
    for kind in ("passthrough", "zeros", "kernel"):
        assert plan(_described(kind, default=FLOAT32), SOFTMAX) is None, kind
    assert plan(_described(default=FLOAT32, loss=BFLOAT16, dx=BFLOAT16), SOFTMAX) is None  # outputs only
    assert plan(_described(), SOFTMAX) == Plan("kernel", ("x",))
    assert plan(_described("zeros"), SOFTMAX) == Plan("kernel", ("x",))
    assert plan(_described("passthrough_bf16"), SOFTMAX) == Plan("passthrough_bf16", ("x",), ("loss", "dx"))
    assert plan(_described("passthrough_bf16", dx=FLOAT32), SOFTMAX) == Plan("passthrough_bf16", ("x",), ("loss",))
    assert Plan("kernel", ("x",)).key == "kernel-x"
    assert Plan("passthrough_bf16", ("x",), ("loss", "dx")).key == "passthrough_bf16-x-loss-dx"
    assert plan(_described(), SAXPY) == Plan("kernel", ("x", "y")) and Plan("kernel", ("x", "y")).key == "kernel-x-y"
    assert plan(_described("passthrough_bf16"), SAXPY).key == "passthrough_bf16-x-y"
    with pytest.raises(Bf16CaseError, match="kind 'naive'"):
        plan(_described("naive"), SOFTMAX)
    with pytest.raises(Bf16CaseError, match="kind None"):
        plan({"format": BFLOAT16}, SOFTMAX)


def test_the_kinds_are_the_harness_kinds(conftest_module):
    assert bf16_case.KINDS == conftest_module.KINDS


# --- derived cases -------------------------------------------------------------------------------------------


def _bytes(path):
    return Path(path).read_bytes()


def _derive(tmp_path, op, name, description):
    case = _case(op, name)
    derived = DerivedCases(tmp_path / "bf16_cases").case_for(case.path, description)
    assert derived is not None
    assert derived.path == tmp_path / "bf16_cases" / op / name / derived.plan.key
    return case, derived


def test_a_derived_kernel_case_rounds_its_bf16_inputs_and_recomputes_every_output(tmp_path):
    """softmax with x in Float16_b: manifest.json byte for byte, x rounded (and changed), t byte for byte, every
    expected file the reference recomputed from the rounded x (recompute), nothing else in the directory."""
    case, derived = _derive(tmp_path, "op02_softmax_ce", "model_b100", _described(default=FLOAT32, x=BFLOAT16))
    assert derived.plan == Plan("kernel", ("x",)) and derived.original == case.path
    assert _bytes(derived.path / "manifest.json") == _bytes(case.path / "manifest.json")
    x, original = np.load(derived.path / "x.npy"), np.load(case.path / "x.npy")
    assert is_bf16(x) and not is_bf16(original) and np.array_equal(x.view(U32), round_to_bf16(original).view(U32))
    assert _bytes(derived.path / "t.npy") == _bytes(case.path / "t.npy")
    _, outputs = recompute(case.path, ("x",))
    for name, (fp64, fp32) in outputs.items():
        assert np.array_equal(np.load(derived.path / f"{name}.f64.npy").view(np.uint64), fp64.view(np.uint64))
        assert np.array_equal(np.load(derived.path / f"{name}.f32.npy").view(U32), fp32.view(U32))
        assert not np.array_equal(fp64, case_files.refs(case, name).fp64), name
    assert sorted(path.name for path in derived.path.iterdir()) == sorted(
        ["manifest.json", "x.npy", "t.npy", "loss.f64.npy", "loss.f32.npy", "dx.f64.npy", "dx.f32.npy"])


def test_rounding_softmax_x_alone_moves_the_reference_as_measured(tmp_path):
    """Rounding op02_softmax_ce model_b100's x alone moves the fp64 dx by about 0.0022 at most and the loss by about
    0.082 (to two significant digits; Derived.fp64_shift, as the test summary reports it)."""
    _, derived = _derive(tmp_path, "op02_softmax_ce", "model_b100", _described(default=FLOAT32, x=BFLOAT16))
    assert {name: f"{shift:.2g}" for name, shift in derived.fp64_shift.items()} == {"loss": "0.082", "dx": "0.0022"}


def test_labels_and_params_are_not_rounded(tmp_path):
    """With every float32 tensor in Float16_b, softmax's labels t (int32) are Int32, not among the rounded inputs,
    and copied byte for byte; the manifest (its params) is the original's; a description that puts the labels in
    Float16_b is refused."""
    description = _described()
    case = _case("op02_softmax_ce", "model_b128")
    assert tensor_formats(description, case.manifest)["t"] == INT32
    assert plan(description, case.manifest) == Plan("kernel", ("x",))
    _, derived = _derive(tmp_path, "op02_softmax_ce", "model_b128", description)
    assert _bytes(derived.path / "t.npy") == _bytes(case.path / "t.npy")
    adam = _case("op01_adam", "b2")
    _, adam_derived = _derive(tmp_path, "op01_adam", "b2", description)
    assert _bytes(adam_derived.path / "manifest.json") == _bytes(adam.path / "manifest.json")
    assert json.loads(_bytes(adam_derived.path / "manifest.json"))["params"] == adam.manifest["params"] != {}
    with pytest.raises(Bf16CaseError, match="tensor t is int32"):
        DerivedCases(tmp_path / "other").case_for(case.path, _described(t=BFLOAT16))


@pytest.mark.parametrize("op, name, rounded", [
    ("op03_bn_fwd", "benign_b100", ("x", "gamma", "beta")),
    ("op03_bn_bwd", "stress_b100", ("x", "gamma", "dout", "mean", "var")),
    ("op01_adam", "W2", ("p", "g", "m", "v")),
    ("op00_saxpy", "n1x", ("x", "y")),
])
def test_every_bf16_input_is_rounded_and_no_other(tmp_path, op, name, rounded):
    """With format Float16_b every float32 input is rounded (in-place ones too); with one of them in Float32, that
    one is copied byte for byte and the others are still rounded."""
    case = _case(op, name)
    for kept in (None, rounded[-1]):
        description = _described() if kept is None else _described(**{kept: FLOAT32})
        derived = DerivedCases(tmp_path / str(kept)).case_for(case.path, description)
        expected = tuple(input for input in rounded if input != kept)
        assert derived.plan.inputs == expected
        for input, entry in case.manifest["inputs"].items():
            got, original = np.load(derived.path / entry["file"]), np.load(case.path / entry["file"])
            if input in expected:
                assert np.array_equal(got.view(U32), round_to_bf16(original).view(U32)), input
            else:
                assert _bytes(derived.path / entry["file"]) == _bytes(case.path / entry["file"]), input
        assert any(not is_bf16(np.load(case.path / case.manifest["inputs"][input]["file"])) for input in expected)


def test_in_place_tensors_are_rounded_and_recomputed(tmp_path):
    """saxpy's y is in place: its input is rounded, and its expected output is a * x + y on the rounded x and y, in
    float64 for the fp64 file and in float32 for the fp32 file; Adam's p, m, v likewise come from the rounded p, g,
    m, v (recompute)."""
    case, derived = _derive(tmp_path, "op00_saxpy", "n1x", _described())
    x, y = (round_to_bf16(np.load(case.path / f"{name}.npy")) for name in ("x", "y"))
    assert np.array_equal(np.load(derived.path / "y.npy"), y)
    a = case.manifest["params"]["a"]
    assert np.array_equal(np.load(derived.path / "y.f64.npy"), a * x.astype(np.float64) + y.astype(np.float64))
    assert np.array_equal(np.load(derived.path / "y.f32.npy").view(U32), (a * x + y).view(U32))
    adam, adam_derived = _derive(tmp_path, "op01_adam", "W1", _described())
    _, outputs = recompute(adam.path, ("p", "g", "m", "v"))
    for name in ("p", "m", "v"):
        assert is_bf16(np.load(adam_derived.path / f"{name}.npy"))
        assert np.array_equal(np.load(adam_derived.path / f"{name}.f64.npy"), outputs[name][0])
        assert np.array_equal(np.load(adam_derived.path / f"{name}.f32.npy").view(U32), outputs[name][1].view(U32))


def test_a_derived_passthrough_bf16_case_rounds_its_fp32_files(tmp_path):
    """passthrough_bf16 (every float32 tensor Float16_b): x rounded, t byte for byte, every fp32 file rounded (the
    values the runner gives back), every fp64 file and the manifest byte for byte, nothing recomputed."""
    case, derived = _derive(tmp_path, "op02_softmax_ce", "model_b100", _described("passthrough_bf16"))
    assert derived.plan == Plan("passthrough_bf16", ("x",), ("loss", "dx")) and derived.fp64_shift == {}
    assert is_bf16(np.load(derived.path / "x.npy")) and _bytes(derived.path / "t.npy") == _bytes(case.path / "t.npy")
    for name in ("loss", "dx"):
        rounded = round_to_bf16(case_files.refs(case, name).fp32)
        assert np.array_equal(np.load(derived.path / f"{name}.f32.npy").view(U32), rounded.view(U32))
        assert _bytes(derived.path / f"{name}.f64.npy") == _bytes(case.path / f"{name}.f64.npy")
    assert _bytes(derived.path / "manifest.json") == _bytes(case.path / "manifest.json")


def test_each_derived_case_is_made_once_per_session(tmp_path, monkeypatch):
    """DerivedCases makes a (case, key) on its first request and returns the same Derived later; another key of the
    same case is another directory; a new session's DerivedCases replaces what an earlier one left."""
    made = []
    derive = bf16_case.derive
    monkeypatch.setattr(bf16_case, "derive", lambda *args: made.append(args) or derive(*args))
    case = _case("op02_softmax_ce", "model_b100")
    session = DerivedCases(tmp_path)
    first = session.case_for(case.path, _described())
    assert session.case_for(case.path, _described()) is first and len(made) == 1
    other = session.case_for(case.path, _described("passthrough_bf16"))
    assert other.path != first.path and len(made) == 2 and list(session.made.values()) == [first, other]
    (first.path / "x.npy").write_bytes(b"stale")
    again = DerivedCases(tmp_path).case_for(case.path, _described())
    assert again.path == first.path and is_bf16(np.load(again.path / "x.npy")) and len(made) == 3


def test_a_derived_case_never_replaces_what_it_did_not_write(tmp_path):
    """At the derived case's path, a directory holding another kind of file, or a file, is an error and stays; an
    output root that puts the derived case inside the original case (or around it) is an error, and nothing is
    written there."""
    case = _case("op02_softmax_ce", "model_b100")
    target = tmp_path / "op02_softmax_ce" / "model_b100" / "kernel-x"
    target.mkdir(parents=True)
    (target / "notes.txt").write_text("mine")
    with pytest.raises(Bf16CaseError, match="holds notes.txt"):
        DerivedCases(tmp_path).case_for(case.path, _described())
    assert (target / "notes.txt").read_text() == "mine"
    (target / "notes.txt").unlink()
    target.rmdir()
    target.write_text("a file")
    with pytest.raises(Bf16CaseError, match="is not a directory"):
        DerivedCases(tmp_path).case_for(case.path, _described())
    with pytest.raises(Bf16CaseError, match="overlaps the case directory"):
        DerivedCases(case.path).case_for(case.path, _described())
    assert sorted(path.name for path in case.path.iterdir()) == sorted(
        ["manifest.json", "x.npy", "t.npy", "loss.f64.npy", "loss.f32.npy", "dx.f64.npy", "dx.f32.npy"])


def test_the_command_line(tmp_path, capsys, monkeypatch):
    """--format x=Float16_b prints the derived case's path, whose x has its low 16 bits 0, whose t is the
    original's byte for byte, and whose fp64 dx is 0.0022 from the original's; a variant without a Float16_b input
    prints the original case; --describe reads a description from a file or standard input; an error is one line
    and exit 1; a usage error exit 2."""
    case = _case("op02_softmax_ce", "model_b100")
    out = tmp_path / "d"
    assert bf16_case.main([str(case.path), "--format", "x=Float16_b", "--out", str(out)]) == 0
    printed = Path(capsys.readouterr().out.strip())
    assert printed == out / "op02_softmax_ce" / "model_b100" / "kernel-x"
    assert not (np.load(printed / "x.npy").view(U32) & 0xFFFF).any()
    assert _bytes(printed / "t.npy") == _bytes(case.path / "t.npy")
    shift = np.max(np.abs(np.load(printed / "dx.f64.npy") - np.load(case.path / "dx.f64.npy")))
    assert f"{shift:.2g}" == "0.0022"
    assert bf16_case.main([str(case.path), "--format", "Float32", "--out", str(out)]) == 0
    assert capsys.readouterr().out == f"{case.path}\n"
    description = tmp_path / "describe.txt"
    description.write_text("kind: passthrough_bf16\nmath_fidelity: none\nformat: Float16_b\nview: last_two\n")
    assert bf16_case.main([str(case.path), "--describe", str(description), "--out", str(out)]) == 0
    assert capsys.readouterr().out.strip() == str(out / "op02_softmax_ce" / "model_b100" / "passthrough_bf16-x-loss-dx")
    monkeypatch.setattr(sys, "stdin", io.StringIO(description.read_text(encoding="utf-8")))
    assert bf16_case.main([str(case.path), "--describe", "-", "--out", str(out)]) == 0
    assert capsys.readouterr().out.strip().endswith("passthrough_bf16-x-loss-dx")
    assert bf16_case.main([str(case.path), "--format", "t=Float16_b", "--out", str(out)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ("ref.bf16_case: error: format.t 'Float16_b': tensor t is int32, "
                                                   "whose format is one of Int32\n")
    for usage in ([str(case.path), "--out", str(out)], [str(case.path), "--format", "Float16_b"],
                  [str(case.path), "--describe", str(description), "--kind", "kernel", "--out", str(out)],
                  [str(case.path), "--format", "Float16_b", "--format", "Float32", "--out", str(out)],
                  [str(case.path), "--format", "x y=Float16_b", "--out", str(out)]):
        with pytest.raises(SystemExit) as exited:
            bf16_case.main(usage)
        assert exited.value.code == 2, usage
    capsys.readouterr()


# --- the connection of a bfloat16 runner to the harness -------------------------------------------------------

OP = "op02_softmax_ce"
CASE_NAMES = ("model_b100", "model_b128")  # op02_softmax_ce's cases at the dump's batch sizes
VARIANTS = {"received": "kernel", "original": "kernel", "passthrough_bf16": "passthrough_bf16",
            "one_bit": "passthrough_bf16"}
DESCRIBED = "".join(f"{OP} {variant} {key}: {value}\n" for variant, kind in VARIANTS.items()
                    for key, value in (("kind", kind), ("math_fidelity", "HiFi4" if kind == "kernel" else "none"),
                                       ("format", "Float16_b"), ("view", "last_two")))
TT_RUNNER = '''\
"""A throwaway bk_tt: every float32 tensor of every variant is Float16_b."""
import json
import sys
from pathlib import Path

sys.path.insert(0, @REPOSITORY@)
import numpy as np

from ref.bf16_case import is_bf16, round_to_bf16
from tests.fp32_candidates import _softmax_ce

OP = "op02_softmax_ce"
ORIGINAL = Path(@ORIGINAL@)  # the original case: only the variant "original" reads it
VARIANTS = @VARIANTS@
DESCRIBED = @DESCRIBED@  # what `describe` prints; None: describe is a usage error
LOG = Path(__file__).with_suffix(".log")
with LOG.open("a") as log:
    log.write(sys.argv[1] + "\\n")

if sys.argv[1] == "list":
    sys.stdout.write("".join(f"{OP} {variant} {kind} bf16 det\\n" for variant, kind in VARIANTS.items()))
    sys.exit(0)
if sys.argv[1] == "describe":
    if DESCRIBED is None:
        print("bk_tt: error: unknown command 'describe'", file=sys.stderr)
        sys.exit(1)
    sys.stdout.write(DESCRIBED)
    sys.exit(0)

options = dict(zip(sys.argv[3::2], sys.argv[4::2]))
variant, case, out = options["--variant"], Path(options["--case"]), Path(options["--out"])
manifest = json.loads((case / "manifest.json").read_text())
inputs = {name: np.load(case / entry["file"]) for name, entry in manifest["inputs"].items()}
for name, array in inputs.items():  # bk_tt rounds nothing: a Float16_b input must be exact
    if array.dtype == np.float32 and not is_bf16(array):
        print(f"bk_tt: error: input {name} is not exact in bfloat16", file=sys.stderr)
        sys.exit(1)
kind = VARIANTS[variant]
if kind == "kernel":
    if variant == "original":
        inputs = {name: np.load(ORIGINAL / entry["file"]) for name, entry in manifest["inputs"].items()}
    for name, array in _softmax_ce(inputs, manifest["params"]).items():
        np.save(out / f"{name}.npy", round_to_bf16(array))  # the Float16_b output read back as float32
else:
    for name, entry in manifest["expected"].items():
        array = np.load(case / entry["fp32"])
        if not is_bf16(array):
            print(f"bk_tt: error: {entry['fp32']} is not exact in bfloat16", file=sys.stderr)
            sys.exit(1)
        if variant == "one_bit" and name == "dx":  # the middle element one bfloat16 ulp off: one bit
            array = array.copy()
            bits = array.reshape(-1).view(np.uint32)
            bits[bits.size // 2] ^= np.uint32(1 << 16)
        np.save(out / f"{name}.npy", array)
iters = int(options["--iters"])
timed = kind == "kernel"
timing = {"backend": "tt", "op": OP, "variant": variant, "case": manifest["case"],
          "timer": "tt_device_profiler" if timed else "none", "warmup": int(options["--warmup"]),
          "iters_ms": [0.5] * iters if timed else [], "median_ms": 0.5 if timed else None,
          "host_wall_ms": 1.0 if timed else None}
(out / "timing.json").write_text(json.dumps(timing))
'''


def _tt_runner(tmp_path, described=DESCRIBED):
    """The throwaway bk_tt, an executable at tmp_path/bin/bk_tt; its `describe` prints described (None: exit 1).
    Each start appends its command to bk_tt.log next to it."""
    script = tmp_path / "bin" / "bk_tt"
    script.parent.mkdir(parents=True, exist_ok=True)
    values = {"@REPOSITORY@": repr(str(REPOSITORY)), "@ORIGINAL@": repr(str(_case(OP, "model_b100").path)),
              "@VARIANTS@": repr(VARIANTS), "@DESCRIBED@": repr(described)}
    text = TT_RUNNER
    for placeholder, value in values.items():
        text = text.replace(placeholder, value)
    script.write_text(f"#!{sys.executable}\n{text}", encoding="utf-8")
    script.chmod(0o755)
    return script


def _calls(script):
    """The commands the throwaway runner was started with, in order."""
    log = script.with_suffix(".log")
    return log.read_text().split() if log.exists() else []


def _discovered(conftest_module, script, backend="tt"):
    return conftest_module._discover(backend, script, SimpleNamespace(timeout=120.0))


def _parameter(conftest_module, found, variant, case_name="model_b100"):
    """The test_runner_case parameter of variant on case_name, made as the session makes it (_op_params)."""
    (row,) = [row for row in found.rows if row.variant == variant]
    description = None if found.described is None else found.described[(row.op, row.variant)]
    params = conftest_module._op_params(found.backend, found.command, row, case_files.cases_dir(), set(CASE_NAMES),
                                        {}, description)
    (param,) = [param for param in params if param.id.endswith(f"/{case_name}")]
    return param


def _outcome(judge, rc):
    """("passed", "") or (failed, xfailed or skipped, the message) of Harness.check."""
    try:
        judge.check(rc)
    except pytest.xfail.Exception as raised:
        return "xfailed", str(raised)
    except pytest.fail.Exception as raised:
        return "failed", str(raised)
    except pytest.skip.Exception as raised:
        return "skipped", str(raised)
    return "passed", ""


def _judge(harness, tmp_path):
    return harness.isolated(tmp_path / "out", warmup=1, iters=2, timeout=120.0)


def test_a_tt_runner_is_described_after_list(conftest_module, tmp_path):
    """Discovery of a bk_tt calls `list`, then `describe`, once each, and keeps every listed pair's entry."""
    assert CASES, case_files.missing_message()
    script = _tt_runner(tmp_path)
    found = _discovered(conftest_module, script)
    assert found.problem is None and _calls(script) == ["list", "describe"]
    assert set(found.described) == {(OP, variant) for variant in VARIANTS}
    assert dict(found.described[(OP, "received")]) == {"kind": "kernel", "math_fidelity": "HiFi4",
                                                       "format": "Float16_b", "view": "last_two"}
    assert _parameter(conftest_module, found, "received").description == found.described[(OP, "received")]


@pytest.mark.parametrize("backend", ["fake", "cuda", "vk"])
def test_no_other_runner_is_described(conftest_module, tmp_path, backend):
    """The fake, cuda and vk runners are listed and never described: no `describe` call, no description on their
    parameters, and Harness.check makes no derived case for them (test_the_runner_is_given_only_values_exact_in_
    bfloat16)."""
    assert CASES, case_files.missing_message()
    script = _tt_runner(tmp_path)
    if backend == "fake":
        found = conftest_module._discover("fake", script, SimpleNamespace(timeout=120.0))
    else:
        found = _discovered(conftest_module, script, backend)
    assert found.problem is None and found.described is None and _calls(script) == ["list"]
    assert _parameter(conftest_module, found, "received").description is None


DESCRIBE_PROBLEMS = {
    # key: (what `describe` prints, None for exit 1; what the problem says)
    "no-describe": (None, "failed (bk_tt describes every listed variant"),
    "a-variant-not-described": (DESCRIBED.replace(f"{OP} one_bit kind: passthrough_bf16\n", "")
                                .replace(f"{OP} one_bit ", f"{OP} other "), "does not describe what `list` lists"),
    "nothing": ("", "not described: op02_softmax_ce received, op02_softmax_ce original"),
    "another-kind": (DESCRIBED.replace(f"{OP} original kind: kernel", f"{OP} original kind: stub"),
                     "op02_softmax_ce original has kind 'stub', `list` says 'kernel'"),
    "no-kind": (DESCRIBED.replace(f"{OP} received kind: kernel\n", ""),
                "op02_softmax_ce received has kind None, `list` says 'kernel'"),
    "a-malformed-line": (DESCRIBED + f"{OP} received format Float32\n", "not '<op> <variant> <key>: <value>'"),
    "a-blank-line": (DESCRIBED + "\n", "line 17 '': not '<op> <variant> <key>: <value>'"),
    "a-key-twice": (DESCRIBED + f"{OP} received format: Float32\n", "op02_softmax_ce received gives format twice"),
    "a-long-line": (DESCRIBED + f"{OP} received note: {'x' * 5000}\t\n", "... (5032 characters): not '<op>"),
}


@pytest.mark.parametrize("described, says", DESCRIBE_PROBLEMS.values(), ids=DESCRIBE_PROBLEMS.keys())
def test_a_describe_problem_is_a_discovery_problem(conftest_module, tmp_path, described, says):
    """A bk_tt whose `describe` fails, prints a line that is not "<op> <variant> <key>: <value>" or a key twice, or
    does not describe exactly the listed pairs with their listed kinds: a problem of the runner (stage describe, not
    missing, no rows to run), so that every test of it fails; the message is bounded (a long line is cut)."""
    found = _discovered(conftest_module, _tt_runner(tmp_path, described))
    assert found.problem is not None and says in found.problem, found.problem
    assert (found.stage, found.missing, found.rows, found.described) == ("describe", False, (), None)
    assert len(found.problem.splitlines()[0]) < 400 if described is not None else True


def test_a_describe_that_prints_too_much_is_a_discovery_problem(conftest_module, tmp_path, monkeypatch):
    monkeypatch.setattr(conftest_module, "LIST_OUTPUT_LIMIT", 300)  # list: about 200 bytes; describe: 700
    found = _discovered(conftest_module, _tt_runner(tmp_path))
    assert found.stage == "describe" and "more than 300" in found.problem


def test_a_describe_problem_fails_its_parameter_with_no_fallback(conftest_module, monkeypatch, tmp_path, harness):
    """In the session's parameters a describe problem is the one parameter tt/describe-error, which fails (not a
    skip, also with --allow-missing-backend), and no bk_tt variant runs on any case: nothing falls back to the
    original cases."""
    from tests.test_runner_case import stub_config
    script = _tt_runner(tmp_path, DESCRIBE_PROBLEMS["another-kind"][0])
    monkeypatch.setattr(conftest_module, "device_check", lambda config, backends: None)
    for allow in (False, True):
        config = stub_config(conftest_module, backends="tt", build_dir=str(tmp_path), out_dir=str(tmp_path / "o"),
                             allow_missing_backend=allow)
        config.stash[conftest_module.OPTIONS] = conftest_module._options(config)
        params = [param for param in conftest_module.runner_cases(config) if param.backend == "tt"]
        assert [param.id for param in params] == ["tt/describe-error"]
        judge = _judge(harness, tmp_path).isolated(tmp_path / "out", allow_missing=allow)
        result, message = _outcome(judge, params[0])
        assert result == "failed" and "has kind 'stub', `list` says 'kernel'" in message
    assert _calls(script) == ["list", "describe", "list", "describe"]


def test_a_kernel_on_the_inputs_it_receives_passes(conftest_module, harness, tmp_path):
    """(a) A bk_tt kernel that computes from the bfloat16 inputs it is given (a correct float32 softmax, each output
    rounded to bfloat16) passes Harness.check: it ran on the derived case, whose x is exact in bfloat16 (c: it checks
    its inputs), and every output was judged against the recomputed reference under the Tenstorrent bfloat16 table;
    the summary records how far that reference moved (loss 0.082, dx 0.0022)."""
    assert CASES, case_files.missing_message()
    found = _discovered(conftest_module, _tt_runner(tmp_path))
    rc, judge = _parameter(conftest_module, found, "received"), _judge(harness, tmp_path)
    assert _outcome(judge, rc) == ("passed", "")
    derived = tmp_path / "out" / "bf16_cases" / OP / "model_b100" / "kernel-x"
    assert judge.record.last_run.command[judge.record.last_run.command.index("--case") + 1] == str(derived)
    assert is_bf16(np.load(derived / "x.npy"))
    shifts = {name: f"{shift:.2g}" for _, name, _, shift in judge.record.bf16_inputs}
    assert [row[:3] for row in judge.record.bf16_inputs] == [(rc.id, "loss", derived), (rc.id, "dx", derived)]
    assert shifts == {"loss": "0.082", "dx": "0.0022"}


def test_a_kernel_on_the_original_inputs_fails_on_dx(conftest_module, harness, tmp_path):
    """(b) A bk_tt kernel that computes from the original inputs (as if it had been given them unrounded) fails
    softmax's dx against the recomputed reference, and the failure says what it was judged against."""
    found = _discovered(conftest_module, _tt_runner(tmp_path))
    result, message = _outcome(_judge(harness, tmp_path), _parameter(conftest_module, found, "original"))
    assert result == "failed"
    assert "dx: compare() under Tol(ref='fp32', bound=isclose(rtol=0.0075, atol=2.4e-05)) (output dx registered " \
           "Float16_b: key (tt, bf16, det)) against the reference recomputed from the inputs rounded to bfloat16" \
           in message


def test_the_runner_is_given_only_values_exact_in_bfloat16(conftest_module, harness, tmp_path):
    """(c) The same runner run as the fake backend (no `describe`, no derived case: the fake path as it was) gets the
    original case and refuses its input x, which bfloat16 does not represent: what it receives as bk_tt is exact
    because the harness rounded it."""
    script = _tt_runner(tmp_path)
    judge = _judge(harness, tmp_path)
    rc = judge.runner_case("fake", (str(script),), f"{OP} received kernel bf16 det", _case(OP, "model_b100").path)
    result, message = _outcome(judge, rc)
    assert result == "failed" and "input x is not exact in bfloat16" in message
    assert str(_case(OP, "model_b100").path) in judge.record.last_run.command
    assert judge.record.bf16_inputs == [] and not (tmp_path / "out" / "bf16_cases").exists()


def test_passthrough_bf16_is_judged_bit_for_bit(conftest_module, harness, tmp_path):
    """passthrough_bf16 gives back the derived case's (rounded) fp32 files: bit for bit, it passes, and its error
    against the original fp32 files goes to the summary; one bit off in one element of dx, it fails that output
    against the derived case's file, with that one element over."""
    found = _discovered(conftest_module, _tt_runner(tmp_path))
    judge = _judge(harness, tmp_path)
    rc = _parameter(conftest_module, found, "passthrough_bf16")
    assert _outcome(judge, rc) == ("passed", "")
    errors = {name: result for _, name, result in judge.record.bf16}
    assert errors["dx"].reason == "bitwise" and 0 < errors["dx"].max_rel <= 2.0**-8 and errors["dx"].n_over > 0
    result, message = _outcome(judge, _parameter(conftest_module, found, "one_bit"))
    assert result == "failed" and "dx: not the derived case's fp32 file (rounded to bfloat16" in message
    assert "reason 'bitwise': 1 of 1000 elements over" in message and "loss:" not in message.split("\n`")[0]


def test_a_description_that_gives_no_case_fails_the_parameter(conftest_module, harness, tmp_path):
    """A kernel whose `describe` entry gives no format (or a format a tensor cannot have) has no case to run on: its
    parameter fails, naming the case and the entry, and the runner is not started."""
    described = DESCRIBED.replace(f"{OP} received format: Float16_b\n", f"{OP} received format.t: Float16_b\n")
    script = _tt_runner(tmp_path, described)
    found = _discovered(conftest_module, script)
    result, message = _outcome(_judge(harness, tmp_path), _parameter(conftest_module, found, "received"))
    assert result == "failed" and "no case for tt op02_softmax_ce received to run on" in message
    assert "the description gives no format" in message and _calls(script) == ["list", "describe"]


def test_a_tt_parameter_without_a_description_fails_with_no_fallback(conftest_module, harness, tmp_path):
    """Discovery gives every listed bk_tt pair its `describe` entry, or no parameter at all (a describe error), so a
    tt parameter without one is made only by hand: it fails, naming the variant, and the runner is not started; it
    never runs on the original case instead."""
    script = _tt_runner(tmp_path)
    found = _discovered(conftest_module, script)
    parameter = dataclasses.replace(_parameter(conftest_module, found, "received"), description=None)
    result, message = _outcome(_judge(harness, tmp_path), parameter)
    assert result == "failed" and "op02_softmax_ce received: no `describe` entry for a tt variant" in message
    assert _calls(script) == ["list", "describe"]


def test_the_summary_section_of_bfloat16_inputs(conftest_module):
    """The summary section lists each kernel output judged against a derived case with how far the recomputed fp64
    reference moved; nothing at all when there is none."""
    reporter = SimpleNamespace(lines=[])
    reporter.write_line = reporter.lines.append
    reporter.section = lambda title: reporter.lines.append(f"== {title}")
    record = conftest_module.Record()
    conftest_module._bf16_inputs_section(reporter, None, record)
    assert reporter.lines == []
    record.bf16_inputs.append(("tt/op02_softmax_ce/naive/model_b100", "dx", Path("d"), 0.0022443))
    conftest_module._bf16_inputs_section(reporter, None, record)
    assert reporter.lines[0] == ("== bfloat16 inputs: how far rounding them moved the fp64 reference (information, "
                                 "not judged)")
    assert reporter.lines[-1].split() == ["tt/op02_softmax_ce/naive/model_b100", "dx", "0.00224"]
    assert conftest_module._bf16_inputs_section in conftest_module.SUMMARY_SECTIONS

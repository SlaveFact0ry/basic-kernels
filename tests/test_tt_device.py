"""bk_tt's own rules of a kernel's run on the device, through its check runner (<build>/checks/bk_tt_iteration_checks,
backends/tt/checks/iteration_variants.cpp): the registered view and padding value reach the device's tiles, and the
registered math fidelity is the one the built programs have.

The view and the padding. A data movement kernel (checks/device/probe.cpp, its neighbor operation) writes into each
element (row, column) of each output tile the input tile's element (row + 1, column + 1), both wrapping within the tile
(32 x 32): the last row and column of a matrix that is not 32 x 32 read the tile's padding, and with the view flat the
planes of a (B, 30, 24, 24) tensor that share a tile read each other's rows. Four variants register it with the view
last_two or flat and the padding value 0 or 7 for x. On op01_relu_fwd's relu1_b100 (x of (100, 30, 24, 24)) and on a
case of x of length 30 (one matrix row of 32, two of them padding), every variant's output equals, bit for bit, the
model of tests/test_tt_layout.py's tilize (written from TT-Metalium's description, not from the runner) with the
same neighbor rule. Non-vacuity: on the 4-D case the two views give different outputs, and so do the two padding
values (exactly where an output element reads the padding); on the rank-1 case the view changes nothing (one matrix
in both views) and every output element is the padding value.

The math fidelity. A variant whose compute kernel is built with LoFi while its registration says HiFi4 ends the run
before the first launch with exit 1, naming the program, the kernel and both values, and writes nothing.

What the compilers say. With TT_METAL_FORCE_JIT_COMPILE=1 the TT runtime builds the firmware again as the device
opens, and the kernels as the runner compiles its programs, as on a cold cache; it prints their compilers' messages
(the device profiler's builds note every zone) to std::cerr. A run of op00_saxpy naive so forced exits 0 with nothing
on stderr, and the messages are in <out>/tt_profiler/logs/compile.log, the firmware's (brisc, ncrisc, trisc) among
them.

A kernel that does not compile. The check variant kernel_does_not_build builds a compute kernel with an error of its
own (checks/device/broken_compute.cpp, a call of a function declared nowhere): the run ends before its first launch
with exit 1 and one short line, the compiler's first error with its file relative to the kernel directory and the path
of <repository>/out/bk_tt_runtime/logs/compile.log, the only path on the line; that log holds the compiler's
diagnostic; nothing is under --out and nothing under the runtime's runs/; the card is free again.

A store into an input's padding. The tiles of an input that is not in place, padding included, are compared with
the tiles uploaded after the last launch: a kernel that writes |x| (the right output on a case whose x has no negative
element) and stores 1.0 into x's padding (the last tile's bottom right element of a 1000-element x), in every launch
or in launch 2 alone, ends the run with exit 1 and the padding message, and writes nothing; the same kernel without
the store (input_store_none) passes.

The pack's rounding (an observation pinned, not a requirement). op00_saxpy naive computes a * x + y in float32
destination registers and packs it to bfloat16; on its derived cases n1x and n4x every element equals the exact value
(float64, from the case's bfloat16 x and y and its a) rounded to nearest with ties away from zero, not with ties to
even (as TT-Metalium's bfloat16.h describes the packer) nor toward zero.

The float32 path (observations pinned, not requirements). The check variants fp32_<operation>_<registers> compute, on
Float32 tiles of one Tensix core, x unpacked and packed (copy), x through the SFPU's registers (sfpu_copy), x + y,
x * y or x * a on the SFPU (checks/device/fp32_sfpu.cpp), with the registers set up one of three ways: unpack_to_dest
(fp32_dest_acc_en and UnpackToDestFp32 on x's and y's circular buffers), dest32 (fp32_dest_acc_en alone) or dest16
(every default). On written cases (tests/tt_float32_path.py: every float32 bit pattern class, exact ties, normal
operands with subnormal results, signed zeros, NaN payloads): unpack_to_dest's copy keeps every bit pattern; its
arithmetic is IEEE binary32 rounded to nearest even on every element whose operands and result are normal, exact
ties to even; at the ends it departs as observed (subnormal operands read as zero; subnormal results zero, a
product's of either sign; a product whose IEEE value is zero +0 whatever the signs; NaN results 0x7fc00000). dest32
truncates each tensor operand to a 10-bit significand (TF32) before the same arithmetic, dest16 to a 7-bit one
(bfloat16), its results cut to bfloat16 too (a sum, x * a and a copy toward zero, x * y to nearest even). And a
Float32 add judged as the harness judges a bk_tt Float32 output (op00_saxpy's ("tt", "fp32", "det") entry, a = 1)
passes with unpack_to_dest and fails with the other two.

The tests are bk_tt's: for another backend they are skipped with that reason, as tests/test_tt_layout.py's are. They
open the device: the session's device check comes first.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ref.bf16_case import parse_description, recompute, tensor_formats
from tests import case_files, tolerances
from tests import tt_float32_path as float32_path
from tests.compare import compare
from tests.test_runner_iterations import positive_relu_case  # x of 1000 positive elements, out = x expected
from tests.test_tt_layout import TILE, matrices, padded

TIMEOUT = 300
RELU = "op01_relu_fwd"
# variant: (view, padding value of x), backends/tt/checks/iteration_variants.cpp
NEIGHBORS = {"neighbor_last_two": ("last_two", 0.0), "neighbor_last_two_padded": ("last_two", 7.0),
             "neighbor_flat": ("flat", 0.0), "neighbor_flat_padded": ("flat", 7.0)}


def check_runner(listed, registry_backend):
    """The check runner of bk_tt's build; a skip for any other backend."""
    if registry_backend != "tt":
        pytest.skip("bk_tt's own test: its device tiles and its programs")
    path = listed().runner.parent.parent / "checks" / "bk_tt_iteration_checks"
    assert path.is_file(), f"{path} is missing: it is built with the runner (backends/tt/checks/)"
    return str(path)


def run(command, variant, case, out):
    return subprocess.run([command, "run", RELU, "--variant", variant, "--case", str(case), "--out", str(out),
                           "--warmup", "0", "--iters", "1"], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=TIMEOUT)


def describe(done):
    return f"{' '.join(map(str, done.args))}: exit {done.returncode}\nstderr:\n{done.stderr[-3000:]}"


def neighbor_model(x, view, padding):
    """The neighbor kernel's output for x in view with padding: x laid out as the device's padded matrices, each tile's
    element (r, c) taken from (r + 1, c + 1) within the tile, the padding left out again."""
    count, rows, columns = matrices(x.shape, view)
    device = np.full((count, padded(rows), padded(columns)), np.float32(padding), dtype=np.float32)
    if x.ndim == 1:
        device[0].reshape(-1)[:x.size] = x  # row by row through the 32 columns
    else:
        device[:, :rows, :columns] = x.reshape(count, rows, columns)
    tiles = device.reshape(count, padded(rows) // TILE, TILE, padded(columns) // TILE, TILE)
    shifted = np.roll(np.roll(tiles, -1, axis=2), -1, axis=4).reshape(device.shape)
    if x.ndim == 1:
        return shifted[0].reshape(-1)[:x.size]
    return shifted[:, :rows, :columns].reshape(x.shape)


def length_30_case(root):
    """root/op01_relu_fwd/length_30: x of 30 positive float32 values, out (30) expected (unused: no comparison)."""
    x = (np.arange(30, dtype=np.float32) + 1) / 8
    path = root / RELU / "length_30"
    path.mkdir(parents=True)
    np.save(path / "x.npy", x)
    np.save(path / "out.f32.npy", x)
    np.save(path / "out.f64.npy", x.astype(np.float64))
    manifest = {"op": RELU, "case": "length_30", "seed": 0, "ref_commit": "", "layout": "NCHW",
                "inputs": {"x": {"file": "x.npy", "dtype": "float32", "shape": [30]}},
                "expected": {"out": {"fp64": "out.f64.npy", "fp32": "out.f32.npy", "shape": [30]}}, "params": {}}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


@pytest.mark.parametrize("case", ["relu1_b100", "length_30"])
def test_the_view_and_the_padding_reach_the_device(listed, registry_backend, tmp_path, case):
    command = check_runner(listed, registry_backend)
    source = case_files.cases_dir() / RELU / case if case == "relu1_b100" else length_30_case(tmp_path / "cases")
    x = np.load(source / "x.npy")
    outputs = {}
    for variant, (view, padding) in NEIGHBORS.items():
        done = run(command, variant, source, tmp_path / variant)
        assert done.returncode == 0, describe(done)
        out = np.load(tmp_path / variant / "out.npy")
        wanted = neighbor_model(x, view, padding)
        assert out.dtype == np.float32 and out.shape == x.shape
        differing = np.flatnonzero(out.view(np.uint32).ravel() != wanted.view(np.uint32).ravel())
        assert differing.size == 0, f"{variant}: {differing.size} of {out.size} elements differ from the model"
        outputs[variant] = out
    reads_padding = neighbor_model(x, "last_two", np.nan)
    if x.ndim == 1:
        assert np.array_equal(outputs["neighbor_last_two"], outputs["neighbor_flat"])
        assert (outputs["neighbor_last_two"] == 0).all() and (outputs["neighbor_last_two_padded"] == 7).all()
        return
    assert not np.array_equal(outputs["neighbor_last_two"], outputs["neighbor_flat"])
    assert not np.array_equal(outputs["neighbor_last_two_padded"], outputs["neighbor_flat_padded"])
    changed = outputs["neighbor_last_two"] != outputs["neighbor_last_two_padded"]
    assert changed.any() and np.array_equal(changed, np.isnan(reads_padding))


def test_a_compute_kernel_at_another_math_fidelity_ends_the_run(listed, registry_backend, tmp_path):
    command = check_runner(listed, registry_backend)
    out = tmp_path / "out"
    done = run(command, "fidelity_not_registered", case_files.cases_dir() / RELU / "relu1_b100", out)
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == (f"bk_tt: error: {RELU} fidelity_not_registered: program 1's compute kernel 'no_compute.cpp' "
                        "has math fidelity LoFi, but the variant is registered HiFi4: its ComputeConfig takes "
                        "c.math_fidelity()"), describe(done)
    assert not out.exists()


SAXPY = "op00_saxpy"


def bf16_rounded(exact, rule):
    """exact (float64, normal in bfloat16's range, or 0) rounded to bfloat16's 8 significant bits by rule ("ties to
    even", "ties away from zero" or "toward zero"), as float32 bits; and where exact lies halfway (the ties)."""
    mantissa, exponent = np.frexp(np.abs(exact))  # |exact| = mantissa * 2**exponent, mantissa in [0.5, 1)
    scaled = mantissa * 256.0
    whole, fraction = np.floor(scaled), scaled - np.floor(scaled)
    ties = fraction == 0.5
    if rule == "toward zero":
        rounded = whole
    elif rule == "ties away from zero":
        rounded = np.where(fraction >= 0.5, whole + 1, whole)
    else:
        rounded = np.where((fraction > 0.5) | (ties & (whole % 2 == 1)), whole + 1, whole)
    return (np.sign(exact) * np.ldexp(rounded, exponent - 8)).astype(np.float32).view(np.uint32), ties


@pytest.mark.parametrize("case", ["n1x", "n4x"])
def test_the_pack_of_saxpy_rounds_ties_away_from_zero(listed, registry_backend, harness, tmp_path, case):
    """Pins an observation, not a requirement: what the device's pack did with op00_saxpy naive (firmware bundle
    19.11.0, KMD 2.9.0, the pinned TT-Metalium). Every element of y equals the exact a * x + y (float64; the case's x
    and y are bfloat16 values and a float32, so it is exact) rounded to nearest with ties away from zero; the case has
    ties, where rounding to even differs, so the test tells the two apart. If it fails after a firmware, driver,
    TT-Metalium or kernel setting change, the packer's rounding changed: find the rule the new data follow (ties to
    even, toward zero), record it with its versions in out/facts.md and in the comment of TT_BF16 in tests/tolerances.py
    and of the saxpy compute kernel, and change this test's model to it; TT_BF16's values need no change while every
    element stays within half a bfloat16 ulp of the exact value (round to nearest, either tie rule), but do look at
    them if it rounds toward zero (up to a whole ulp)."""
    if registry_backend != "tt":
        pytest.skip("bk_tt's own test: its device tiles and its programs")
    command = [str(part) for part in listed().command]
    described = subprocess.run([*command, "describe", SAXPY, "--variant", "naive"], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=TIMEOUT)
    assert described.returncode == 0, describe(described)
    source = harness.derived_cases.case_for(case_files.cases_dir() / SAXPY / case,
                                            parse_description(described.stdout)).path
    out = tmp_path / "out"
    done = subprocess.run([*command, "run", SAXPY, "--variant", "naive", "--case", str(source), "--out", str(out),
                           "--warmup", "0", "--iters", "1"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=TIMEOUT)
    assert done.returncode == 0, describe(done)
    x, y = np.load(source / "x.npy"), np.load(source / "y.npy")
    a = np.float32(json.loads((source / "manifest.json").read_text())["params"]["a"])
    exact = np.float64(a) * x.astype(np.float64) + y.astype(np.float64)
    got = np.load(out / "y.npy").view(np.uint32)
    away, ties = bf16_rounded(exact, "ties away from zero")
    even, _ = bf16_rounded(exact, "ties to even")
    differing = np.flatnonzero(away != got)
    assert differing.size == 0, (f"{differing.size} of {got.size} elements are not the exact value rounded with ties "
                                 f"away from zero, the first at {differing[0]}: exact {exact.flat[differing[0]]!r}, "
                                 f"device 0x{got.flat[differing[0]]:08x}, ties away 0x{away.flat[differing[0]]:08x}")
    assert ties.sum() > 0 and (even != got).sum() > 0, "the case has no tie that tells the two rules apart"
    print(f"{case}: {got.size} elements equal the ties-away rounding; {int(ties.sum())} exact ties, "
          f"{int((even != got).sum())} of them rounded away where ties to even would not")


# --- The float32 path: the check variants fp32_<operation>_<registers> ------------------------------------------

_float32_outputs = {}  # (variant, case directory): y of its run, once per session


@pytest.fixture(scope="module")
def float32_cases(tmp_path_factory):
    """{name: (path, x, y, a, {group: slice})} of tests/tt_float32_path.py's CASES, written once."""
    root = tmp_path_factory.mktemp("float32_cases")
    return {name: float32_path.written_case(root, name) for name in float32_path.CASES}


def float32_output(command, variant, case, tmp_path_factory):
    """y (float32) of the check variant's run on the case directory, run once per session: exit 0, nothing on stderr."""
    key = (variant, str(case))
    if key not in _float32_outputs:
        out = tmp_path_factory.mktemp(variant) / "out"
        done = subprocess.run([command, "run", SAXPY, "--variant", variant, "--case", str(case), "--out", str(out),
                               "--warmup", "0", "--iters", "1"], stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, timeout=TIMEOUT)
        assert done.returncode == 0 and done.stderr == "", describe(done)
        _float32_outputs[key] = np.load(out / "y.npy")
    return _float32_outputs[key]


def first_difference(where, got, wanted, x, q):
    """A failure message: how many elements of where differ, and the first one's operands and both results."""
    index = np.flatnonzero(where)
    if index.size == 0:
        return "none"
    i = index[0]
    second = q[i] if np.ndim(q) else q
    hexadecimal = [f"0x{int(float32_path.bits(value)):08x}" for value in (x[i], second, got[i], wanted[i])]
    return (f"{index.size} elements, the first at {i}: x {hexadecimal[0]}, second operand {hexadecimal[1]}, device "
            f"{hexadecimal[2]}, wanted {hexadecimal[3]}")


def second_operand(operation, y, a):
    return y if operation in ("add", "mul") else a


@pytest.mark.parametrize("case", list(float32_path.CASES))
@pytest.mark.parametrize("operation", ["copy", "sfpu_copy"])
def test_float32_tiles_unpacked_to_the_destination_registers_keep_their_bits(listed, registry_backend,
                                                                              tmp_path_factory, float32_cases, case,
                                                                              operation):
    """Pins an observation, not a requirement (the check variants fp32_copy_unpack_to_dest and
    fp32_sfpu_copy_unpack_to_dest; firmware bundle 19.11.0, KMD 2.9.0, the pinned TT-Metalium): Float32 tiles unpacked
    straight into float32 destination registers (UnpackToDestFp32 on the input's circular buffer, fp32_dest_acc_en) and
    packed again come back with every bit pattern unchanged, -0, subnormals, infinities and NaN payloads (signalling
    ones too) included. Through the SFPU's registers (copy_dest_values<DataFormat::Float32>, its load and store) every
    subnormal becomes the zero of its sign and every other bit pattern is kept: the SFPU reads subnormals as zero, the
    cause of the arithmetic's first departure. If it fails after a firmware, driver or TT-Metalium change, the path a
    Float32 tensor takes changed: record the new behaviour with its versions in out/facts.md and in backends/tt/op.h's
    paragraph on Float32 tensors, and change tests/tt_float32_path.py's model (unpack_to_dest) to it."""
    command = check_runner(listed, registry_backend)
    path, x, y, a, _ = float32_cases[case]
    got = float32_output(command, f"fp32_{operation}_unpack_to_dest", path, tmp_path_factory)
    wanted, _ = float32_path.unpack_to_dest(operation, x, a)
    differing = float32_path.bits(got) != float32_path.bits(wanted)
    assert not differing.any(), f"not as observed: {first_difference(differing, got, wanted, x, a)}"
    negative_zero = (x == 0) & np.signbit(x)
    payloads = np.isnan(x) & (float32_path.bits(x) != float32_path.CANONICAL_NAN)
    subnormal = float32_path.is_subnormal(x)
    assert negative_zero.any() and payloads.any(), "the case has no -0 or no NaN with another payload"
    if case == "fp32_path":
        assert subnormal.any()
    changed = int((float32_path.bits(got) != float32_path.bits(x)).sum())
    assert changed == (int(subnormal.sum()) if operation == "sfpu_copy" else 0)
    print(f"{case} fp32_{operation}_unpack_to_dest: {x.size} elements as observed, {changed} bit patterns changed; "
          f"-0 {int(negative_zero.sum())}, NaN payloads {int(payloads.sum())}, subnormals {int(subnormal.sum())}")


@pytest.mark.parametrize("case", list(float32_path.CASES))
@pytest.mark.parametrize("operation", ["add", "mul", "mul_scalar"])
def test_the_sfpu_arithmetic_on_float32_registers_is_ieee_binary32_on_normal_numbers(listed, registry_backend,
                                                                                    tmp_path_factory, float32_cases,
                                                                                    case, operation):
    """Pins an observation, not a requirement (fp32_{add,mul,mul_scalar}_unpack_to_dest: add_binary_tile,
    mul_binary_tile, mul_unary_tile on operands unpacked to float32 destination registers; firmware bundle 19.11.0, KMD
    2.9.0, the pinned TT-Metalium): on every element whose operands and IEEE result are normal numbers the device's
    result equals IEEE binary32 x + y, x * y or x * a rounded to nearest even, bit for bit; among them results that
    needed rounding and, on fp32_edges, exact ties where ties to even and ties away from zero differ, all to even. If it
    fails after a firmware, driver or TT-Metalium change, the SFPU's float32 arithmetic changed: find the rule the new
    data follow, record it with its versions in out/facts.md and backends/tt/op.h, and look at TT_FP32's comment in
    tests/tolerances.py (its limits assume float32 arithmetic)."""
    command = check_runner(listed, registry_backend)
    path, x, y, a, groups = float32_cases[case]
    q = second_operand(operation, y, a)
    got = float32_output(command, f"fp32_{operation}_unpack_to_dest", path, tmp_path_factory)
    ieee = float32_path.ieee(operation, x, q)
    normal = float32_path.is_normal(x) & float32_path.is_normal(np.broadcast_to(q, x.shape))
    normal &= float32_path.is_normal(ieee)
    differing = normal & (float32_path.bits(got) != float32_path.bits(ieee))
    assert not differing.any(), f"not IEEE binary32: {first_difference(differing, got, ieee, x, q)}"
    with np.errstate(all="ignore"):
        rounded = normal & (ieee.astype(np.float64) != float32_path.exact(operation, x, q))
    assert normal.sum() > 0 and rounded.sum() > 0
    message = (f"{case} fp32_{operation}_unpack_to_dest: {int(normal.sum())} normal elements equal IEEE binary32, "
               f"{int(rounded.sum())} of them rounded")
    if case == "fp32_edges":
        where = groups["add_ties" if operation == "add" else "mul_ties"]
        exact = float32_path.exact(operation, x[where], q if np.ndim(q) == 0 else q[where])
        away, tie = float32_path.ties_away(exact)
        even = exact.astype(np.float32)
        telling = tie & (float32_path.bits(away) != float32_path.bits(even))
        assert telling.sum() > 0 and (float32_path.bits(got[where])[telling] == float32_path.bits(even)[telling]).all()
        message += f"; {int(tie.sum())} exact ties, {int(telling.sum())} where ties away would differ: all to even"
    print(message)


@pytest.mark.parametrize("operation", ["add", "mul", "mul_scalar"])
def test_the_sfpu_arithmetic_on_float32_registers_departs_from_ieee_at_the_ends(listed, registry_backend,
                                                                               tmp_path_factory, float32_cases,
                                                                               operation):
    """Pins an observation, not a requirement (fp32_{add,mul,mul_scalar}_unpack_to_dest; firmware bundle 19.11.0, KMD
    2.9.0, the pinned TT-Metalium): on every element of both cases the device's result is tests/tt_float32_path.py's
    unpack_to_dest model, IEEE binary32 (round to nearest even) but for three departures, each of which the cases show:
    subnormal operands are read as the zero of their sign and a subnormal result becomes zero (a sum's with its sign; a
    product's of either sign, observed mostly +0); a product whose IEEE value is a zero (a zero operand, one read as
    zero, or an underflow past the subnormals) is +0 whatever the operands' signs (IEEE: -0 when they differ); a NaN
    result is 0x7fc00000 whatever the operands' payloads. If it fails after a firmware, driver or TT-Metalium change,
    record the new behaviour at the ends with its versions in out/facts.md and backends/tt/op.h, and change the model to
    it."""
    command = check_runner(listed, registry_backend)
    shown = {"subnormal operands": 0, "subnormal results": 0, "-0 products made +0": 0, "canonical NaN": 0}
    for case, (path, x, y, a, _) in float32_cases.items():
        q = second_operand(operation, y, a)
        got = float32_output(command, f"fp32_{operation}_unpack_to_dest", path, tmp_path_factory)
        wanted, either = float32_path.unpack_to_dest(operation, x, q)
        differing = (float32_path.bits(got) != float32_path.bits(wanted)) & ~(either & (got == 0))
        assert not differing.any(), f"{case}: not as observed: {first_difference(differing, got, wanted, x, q)}"
        ieee = float32_path.ieee(operation, x, q)
        departs = float32_path.bits(got) != float32_path.bits(ieee)
        subnormal_operand = float32_path.is_subnormal(x) | float32_path.is_subnormal(np.broadcast_to(q, x.shape))
        shown["subnormal operands"] += int((departs & subnormal_operand).sum())
        shown["subnormal results"] += int((departs & ~subnormal_operand & float32_path.is_subnormal(ieee)).sum())
        if operation != "add":
            shown["-0 products made +0"] += int((departs & (ieee == 0) & np.signbit(ieee)).sum())
        shown["canonical NaN"] += int((departs & np.isnan(ieee)).sum())
    expected = [name for name in shown if not (name == "-0 products made +0" and operation == "add")
                and not (name == "subnormal results" and operation == "mul_scalar")]  # x * a, |a| > 1: none
    assert all(shown[name] > 0 for name in expected), f"a departure the cases do not show: {shown}"
    print(f"fp32_{operation}_unpack_to_dest: every element as observed; departures from IEEE: {shown}")


# The exponents (biased) of the operands and results on which the source-register models were verified: 2^-95 to
# 2^96. Below a biased exponent of about 16 the unpacker's narrowing changes a value otherwise than by truncation
# (observed for 1 to 11, the smallest normal 2^-126 becoming 1.5 * 2^-126); -0, subnormals, infinities and NaN are
# changed too (NaN to infinity); overflow and underflow were not modelled.
SOURCE_REGISTER_EXPONENTS = (32, 223)


@pytest.mark.parametrize("case", list(float32_path.CASES))
@pytest.mark.parametrize("operation", ["copy", "add", "mul", "mul_scalar"])
@pytest.mark.parametrize("registers", ["dest32", "dest16"])
def test_float32_tiles_through_the_source_registers_lose_significand_bits(listed, registry_backend,
                                                                          tmp_path_factory, float32_cases, registers,
                                                                          operation, case):
    """Pins an observation, not a requirement (fp32_<operation>_dest32: fp32_dest_acc_en alone; _dest16: every default;
    firmware bundle 19.11.0, KMD 2.9.0, the pinned TT-Metalium): a Float32 tile unpacked without UnpackToDestFp32 goes
    through the unpacker's source registers, and on every element whose operands and IEEE result have biased exponents
    32 to 223 (SOURCE_REGISTER_EXPONENTS) the device's result is tests/tt_float32_path.py's source_registers model: each
    tensor operand truncated to a 10-bit significand (dest32, TF32) or a 7-bit one (dest16, bfloat16), a kept, then IEEE
    binary32 rounded to nearest even; with dest16 the result cut to bfloat16, toward zero (a copy, a sum, x * a) or to
    nearest even (x * y). More than half of those elements differ from plain IEEE binary32. If it fails after a
    firmware, driver or TT-Metalium change, find the new narrowing, record it with its versions in out/facts.md and
    backends/tt/op.h, and change the model."""
    command = check_runner(listed, registry_backend)
    path, x, y, a, _ = float32_cases[case]
    q = second_operand(operation, y, a)
    got = float32_output(command, f"fp32_{operation}_{registers}", path, tmp_path_factory)
    ieee = float32_path.ieee(operation, x, q)
    low, high = SOURCE_REGISTER_EXPONENTS
    verified = float32_path.in_exponents(x, low, high) & float32_path.in_exponents(ieee, low, high)
    if operation in ("add", "mul"):
        verified &= float32_path.in_exponents(y, low, high)
    wanted = float32_path.source_registers(operation, x, q, registers)
    differing = verified & (float32_path.bits(got) != float32_path.bits(wanted))
    assert not differing.any(), f"not the {registers} model: {first_difference(differing, got, wanted, x, q)}"
    unlike_ieee = int((verified & (float32_path.bits(got) != float32_path.bits(ieee))).sum())
    assert 2 * unlike_ieee > verified.sum() > 0, (unlike_ieee, int(verified.sum()))
    print(f"{case} fp32_{operation}_{registers}: {int(verified.sum())} elements equal the model, {unlike_ieee} of them "
          f"differ from IEEE binary32")



@pytest.fixture(scope="module")
def add_case(tmp_path_factory):
    """op00_saxpy's case n1x with a = 1: its x and y (1048576 normal float32 values, their sums normal too) and the
    expected y computed by the reference as ref/dump.py does (ref/bf16_case.py, recompute): a * x + y with a = 1 is x +
    y, one correctly rounded float32 addition, what the check variants fp32_add_* compute."""
    source = case_files.cases_dir() / SAXPY / "n1x"
    x, y = np.load(source / "x.npy"), np.load(source / "y.npy")
    path = float32_path.write_case(tmp_path_factory.mktemp("add_case"), "n1x_a1", x, y, 1.0)
    _, outputs = recompute(path)
    fp64, fp32 = outputs["y"]
    np.save(path / "y.f64.npy", fp64)
    np.save(path / "y.f32.npy", fp32)
    return path


@pytest.mark.parametrize("registers,passes", [("unpack_to_dest", True), ("dest32", False), ("dest16", False)])
def test_a_float32_add_meets_the_fp32_limits_only_with_the_unpack_mode(listed, registry_backend, tmp_path_factory,
                                                                       add_case, registers, passes):
    """The consequence for judging: the harness judges a bk_tt output registered Float32 under the key ("tt", "fp32",
    "det") (tests/tolerances.py, tt_precision; tests/conftest.py, Harness._judge_output). The check variant
    fp32_add_<registers> (format Float32, by its `describe` entry) run on op00_saxpy's case n1x with a = 1, its y judged
    as the harness judges it (tensor_formats, tt_precision, lookup of op00_saxpy's y, compare against the expected
    files) passes with unpack_to_dest and fails ("tolerance") with dest32 and dest16: a kernel that registers Float32
    but leaves out the unpack mode, or fp32_dest_acc_en, cannot pass by accident. op00_saxpy's entry is a fair stand-in:
    with a = 1 the op's reference is x + y, the variants' computation, and its fp32 limit is a correctly rounded float32
    result's. The case's values are ordinary (no subnormal, no sum outside the normal range)."""
    command = check_runner(listed, registry_backend)
    variant = f"fp32_add_{registers}"
    described = subprocess.run([command, "describe", SAXPY, "--variant", variant], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=TIMEOUT)
    assert described.returncode == 0, describe(described)
    case = case_files.DumpedCase(SAXPY, add_case.name, add_case)
    formats = tensor_formats(parse_description(described.stdout), case.manifest)
    assert formats == {"x": "Float32", "y": "Float32"}, formats
    tol = tolerances.lookup("tt", tolerances.tt_precision(formats["y"]), "det", SAXPY, "y", variant=variant)
    got = float32_output(command, variant, add_case, tmp_path_factory)
    result = compare(got, case_files.refs(case, "y"), tol)
    assert result.ok == passes and (passes or result.reason == "tolerance"), f"{variant} under {tol}: {result}"
    print(f"{variant} on n1x with a = 1 under {tol}: {'passes' if result.ok else 'fails'} ({result.reason}, "
          f"{result.n_over} of {result.n_total} elements over the limit)")


@pytest.mark.parametrize("variant", ["input_padding_store_every_launch", "input_padding_store_in_launch_2",
                                     "input_store_none"])
def test_a_store_into_an_inputs_padding_ends_the_run(listed, registry_backend, tmp_path, variant):
    command = check_runner(listed, registry_backend)
    out = tmp_path / "out"
    done = subprocess.run([command, "run", RELU, "--variant", variant, "--case",
                           str(positive_relu_case(tmp_path / "cases")), "--out", str(out), "--warmup", "1", "--iters",
                           "2"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)
    if variant == "input_store_none":  # the control
        assert done.returncode == 0 and done.stderr == "", describe(done)
        return
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    assert lines[0] == (f"bk_tt: error: {RELU} {variant}: after launch 3, the last: input 'x' differs from its "
                        "uploaded tiles in their padding, which holds no element of the tensor (a kernel may read it, "
                        "not write it): first in tile 0 at position 1023 of its 1024, 0x3f800000 now, 0x00000000 "
                        "uploaded"), describe(done)
    assert not out.exists()


def test_a_build_of_the_firmware_and_the_kernels_says_nothing_on_stderr(listed, registry_backend, harness, tmp_path):
    if registry_backend != "tt":
        pytest.skip("bk_tt's own test: its device tiles and its programs")
    command = [str(part) for part in listed().command]
    described = subprocess.run([*command, "describe", SAXPY, "--variant", "naive"], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=TIMEOUT)
    assert described.returncode == 0, describe(described)
    source = harness.derived_cases.case_for(case_files.cases_dir() / SAXPY / "n1x",
                                            parse_description(described.stdout)).path
    out = tmp_path / "out"
    done = subprocess.run([*command, "run", SAXPY, "--variant", "naive", "--case", str(source), "--out", str(out),
                           "--warmup", "0", "--iters", "1"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=TIMEOUT, env={**os.environ, "TT_METAL_FORCE_JIT_COMPILE": "1"})
    assert done.returncode == 0 and done.stderr == "", describe(done)
    log = (out / "tt_profiler" / "logs" / "compile.log").read_text()
    built = {line.split()[1].rstrip(",") for line in log.splitlines() if line.startswith("Building ")}
    assert {"brisc", "ncrisc", "trisc0"} <= built, sorted(built)


REPOSITORY = Path(__file__).resolve().parents[1]
RUNTIME = REPOSITORY / "out" / "bk_tt_runtime"  # BK_TT_RUNTIME_DIR (cmake/BkTTMetalium.cmake)


def test_a_kernel_that_does_not_build_ends_the_run_with_one_short_line(listed, registry_backend, tmp_path):
    command = check_runner(listed, registry_backend)
    runs = RUNTIME / "runs"
    before = sorted(runs.iterdir()) if runs.is_dir() else []
    out = tmp_path / "out"
    done = run(command, "kernel_does_not_build", case_files.cases_dir() / RELU / "relu2_b100", out)
    lines = done.stderr.splitlines()
    assert done.returncode == 1 and len(lines) == 1, describe(done)
    log = RUNTIME / "logs" / "compile.log"
    assert lines[0] == (f"bk_tt: error: {RELU} kernel_does_not_build: the kernels did not build: broken_compute.cpp:6: "
                        "error: 'this_function_is_declared_nowhere' was not declared in this scope (the compilers' "
                        f"messages: {log})"), describe(done)
    assert "/" not in lines[0].replace(str(log), ""), "a path other than the log's on the line"
    assert "broken_compute.cpp:6:22: error: 'this_function_is_declared_nowhere'" in log.read_text()
    assert not out.exists()
    assert (sorted(runs.iterdir()) if runs.is_dir() else []) == before
    device_check = subprocess.run([sys.executable, str(REPOSITORY / "scripts" / "device_check.py"), "tt"],
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)
    assert device_check.returncode == 0, device_check.stdout  # the card was released

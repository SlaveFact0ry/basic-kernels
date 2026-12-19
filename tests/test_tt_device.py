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

from ref.bf16_case import parse_description
from tests import case_files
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

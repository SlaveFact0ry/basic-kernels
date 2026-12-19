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

The tests are bk_tt's: for another backend they are skipped with that reason, as tests/test_tt_layout.py's are. They
open the device: the session's device check comes first.
"""

import json
import subprocess

import numpy as np
import pytest

from tests import case_files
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
    assert lines[0] == (f"bk_tt: error: {RELU} fidelity_not_registered: program 1's compute kernel 'no_compute.cpp' has "
                        "math fidelity LoFi, but the variant is registered HiFi4: its ComputeConfig takes "
                        "c.math_fidelity()"), describe(done)
    assert not out.exists()

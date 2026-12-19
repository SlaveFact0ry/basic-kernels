"""bk_tt's conversion of float32 values to bfloat16 device tensors and back, on the device: lossless for every value
that bfloat16 represents.

A case of op01_relu_fwd's form (input x, output out) holds every bfloat16 bit pattern that is not a NaN, as float32
(the pattern in the upper 16 bits): the 65280 finite values, -0 and the subnormals included, and both infinities,
65282 values, as x and as out's fp32 expected values. `bk_tt run op01_relu_fwd --variant passthrough_bf16` uploads x
and out's expected values as Float16_b tiles, reads out back and writes it as float32; out.npy must hold the expected
values bit for bit. The same values run as a tensor of rank 1 (one matrix of 2041 rows of 32) and of rank 2,
(4663, 14), neither dimension a multiple of 32, so that the padding is crossed. The test writes the cases under the
session's output directory (tt_bf16_round_trip/), and states the number of values compared (pytest -rP shows it).

A value that bfloat16 does not represent exactly is refused, not rounded: the original case of op01_relu_fwd (float32
values) run with passthrough_bf16 exits 1 before the device is opened, the last line of stderr naming the input x and
its first such element, and writes nothing.

The tests are bk_tt's: for another backend they are skipped with that reason, as tests/test_tt_layout.py's are. They
open the device: the session's device check comes first.
"""

import json
import shutil
import subprocess

import numpy as np
import pytest

from tests import case_files

TIMEOUT = 300  # seconds for one run of bk_tt
OP = "op01_relu_fwd"
SHAPES = {"r1-65282": (65282,), "r2-4663x14": (4663, 14)}
ORIGINAL_CASE = "relu1_b100"


def bf16_values():
    """Every bfloat16 bit pattern that is not a NaN, as float32, in the order of the patterns."""
    patterns = np.arange(1 << 16, dtype=np.uint32)
    exponent, mantissa = (patterns >> 7) & 0xFF, patterns & 0x7F
    patterns = patterns[~((exponent == 0xFF) & (mantissa != 0))]
    return (patterns << 16).view(np.float32)


def tt_runner(listed, registry_backend):
    """bk_tt's command; a skip for any other backend."""
    if registry_backend != "tt":
        pytest.skip("bk_tt's own test: its bfloat16 device tensors")
    return listed().command


def write_case(directory, name, values):
    """A case directory of op01_relu_fwd's form holding values as x and as out's expected values."""
    directory.mkdir(parents=True)
    np.save(directory / "x.npy", values)
    np.save(directory / "out.f32.npy", values)
    np.save(directory / "out.f64.npy", values.astype(np.float64))
    shape = list(values.shape)
    manifest = {"op": OP, "case": name, "seed": 0, "ref_commit": "none", "layout": "NCHW",
                "inputs": {"x": {"file": "x.npy", "dtype": "float32", "shape": shape}},
                "expected": {"out": {"fp64": "out.f64.npy", "fp32": "out.f32.npy", "shape": shape}},
                "params": {}}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def run(command, case_dir, out):
    return subprocess.run([*command, "run", OP, "--variant", "passthrough_bf16", "--case", str(case_dir), "--out",
                           str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)


def describe(done):
    return f"{' '.join(map(str, done.args))}: exit {done.returncode}\nstderr:\n{done.stderr[-3000:]}"


def test_the_values_are_every_bfloat16_but_nan():
    values = bf16_values()
    bits = values.view(np.uint32)
    assert values.size == 65282 == 65280 + 2 and np.isfinite(values).sum() == 65280
    assert np.isinf(values).sum() == 2 and not np.isnan(values).any() and np.all(bits & 0xFFFF == 0)
    assert np.unique(bits).size == values.size and {0x00000000, 0x80000000, 0x00010000} <= set(bits.tolist())


@pytest.mark.parametrize("shape", list(SHAPES), ids=list(SHAPES))
def test_passthrough_bf16_is_lossless_on_the_device(listed, registry_backend, harness, shape):
    command = tt_runner(listed, registry_backend)
    root = harness.out_dir / "tt_bf16_round_trip" / shape
    shutil.rmtree(root, ignore_errors=True)
    values = bf16_values().reshape(SHAPES[shape])
    write_case(root / "case", f"bf16_all_{shape.replace('-', '_')}", values)
    done = run(command, root / "case", root / "out")
    assert done.returncode == 0, describe(done)
    out = np.load(root / "out" / "out.npy")
    assert out.dtype == np.float32 and out.shape == values.shape
    differing = np.flatnonzero(out.view(np.uint32).ravel() != values.view(np.uint32).ravel())
    assert differing.size == 0, (f"{differing.size} of {values.size} values changed, the first at flat index "
                                 f"{differing[0]}: 0x{values.view(np.uint32).ravel()[differing[0]]:08x} came back as "
                                 f"0x{out.view(np.uint32).ravel()[differing[0]]:08x}")
    print(f"{values.size} values compared bit for bit, shape {values.shape}: all equal")


def test_a_value_bfloat16_does_not_represent_is_refused(listed, registry_backend, tmp_path):
    command = tt_runner(listed, registry_backend)
    case = case_files.DumpedCase(OP, ORIGINAL_CASE, case_files.cases_dir() / OP / ORIGINAL_CASE)
    x = np.load(case.path / "x.npy")
    first = int(np.flatnonzero(x.view(np.uint32).ravel() & 0xFFFF)[0])
    done = run(command, case.path, tmp_path / "out")
    assert done.returncode == 1, describe(done)
    last = done.stderr.splitlines()[-1]
    index = ", ".join(str(int(i)) for i in np.unravel_index(first, x.shape))
    assert last.startswith(f"bk_tt: error: x: element [{index}] (flat {first}) is 0x"), last
    assert not (tmp_path / "out").exists()

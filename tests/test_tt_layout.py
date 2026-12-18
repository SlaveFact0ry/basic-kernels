"""bk_tt's host layout of the device tensors (backends/tt/layout.h) against a numpy model of its own, without a device.

The model is written from the description of the pinned TT-Metalium's tilize (convert_layout to TILED_NFACES with
32x32 tiles of four 16x16 faces), not from layout.cpp: a tensor is a matrix or a batch of matrices (rank 1, length N:
(ceil(N / 32), 32), filled row by row; rank 2 or more: the last two dimensions with the view last_two, the leading
dimensions folded into the rows with flat), each padded with the tensor's padding value to multiples of 32 in both
dimensions; the matrices one after another, the tiles of a matrix row by row, the faces of a tile top left, top right,
bottom left, bottom right, the 16 rows of a face of 16 elements each. Float32 is the float32's bits, Float16_b the upper
16 bits of a float32 that bfloat16 represents exactly, Int32 the int32's.

The check program, <build>/checks/bk_tt_layout_check (backends/tt/checks/layout_check.cpp, started through its
launcher; it loads the TT library and opens no device), tilizes .npy files and untilizes its own tiles. For every
shape of SHAPES and format, in both views and with every padding value: its tiles equal the model's byte for byte,
its tile count and padded shape are the model's, and its untilized tensor is the input bit for bit. Non-vacuity: with
the same values, the views give different bytes exactly where they differ (rank 3 or more; equal bytes for rank 1
and 2), and another padding value gives different bytes exactly where there is padding. The sizes the layout is
known by: (100, 30, 24, 24) is 3000 tiles with last_two and 2250 with flat, a length of 2**20 is 1024 tiles. A
Float16_b value that bfloat16 does not represent exactly ends the program with an error naming the tensor and the
first such element (index, flat index, bits); so does a padding value that is not exact in the format.

The tests are bk_tt's: for another backend they are skipped with that reason (before its runner is looked up). When tt
is requested and bk_tt is missing, the first test of this module stands for it (tests/conftest.py,
one_stand_in_per_module).
"""

import math
import subprocess

import numpy as np
import pytest

from ref.bf16_case import round_to_bf16

TIMEOUT = 300  # seconds for one run of the check program
TILE, FACE = 32, 16
SHAPES = {
    "r1-30": (30,), "r1-100": (100,), "r1-2e20": (1 << 20,),
    "r2-100x10": (100, 10), "r2-57600x30": (57600, 30), "r2-25x30": (25, 30),
    "r4-100x30x24x24": (100, 30, 24, 24), "r4-100x1x28x28": (100, 1, 28, 28),
}
VIEWS = ("last_two", "flat")
FORMATS = ("Float32", "Float16_b", "Int32")
PADDINGS = {"Float32": ("0", "2.5", "-inf"), "Float16_b": ("0", "2.5", "-inf"), "Int32": ("0", "-1")}
WIDTH = {"Float32": np.uint32, "Float16_b": np.uint16, "Int32": np.uint32}  # the device element of each format
TILE_COUNTS = {("r4-100x30x24x24", "last_two"): 3000, ("r4-100x30x24x24", "flat"): 2250,
               ("r1-2e20", "last_two"): 1024, ("r1-2e20", "flat"): 1024}


def tt_check(listed, registry_backend):
    """The layout check program of bk_tt's build; a skip for any other backend."""
    if registry_backend != "tt":
        pytest.skip("bk_tt's own test: the layout of the Tenstorrent device tensors")
    found = listed()
    path = found.runner.parent.parent / "checks" / "bk_tt_layout_check"
    assert path.is_file(), f"{path} is missing: it is built with the runner (backends/tt/checks/)"
    return str(path)


def run_jobs(check, jobs, path):
    """The check program on the jobs (lines) written to path; the completed run."""
    path.write_text("".join(line + "\n" for line in jobs))
    return subprocess.run([check, "jobs", str(path)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=TIMEOUT)


def describe(done):
    return f"{' '.join(done.args)}: exit {done.returncode}\nstdout:\n{done.stdout[-2000:]}\nstderr:\n{done.stderr}"


# ---------------------------------------------------------------------------------------------------
# The model.


def matrices(shape, view):
    """(matrices, rows, columns) of a tensor of shape, before padding."""
    if len(shape) == 1:
        return 1, math.ceil(shape[0] / TILE), TILE
    leading = math.prod(shape[:-2])
    if view == "last_two":
        return leading, shape[-2], shape[-1]
    return 1, leading * shape[-2], shape[-1]


def padded(n):
    return math.ceil(n / TILE) * TILE


def model_shape(shape, view):
    """The padded shape the device holds."""
    count, rows, columns = matrices(shape, view)
    if view == "last_two" and len(shape) >= 2:
        return (*shape[:-2], padded(rows), padded(columns))
    return (padded(rows), padded(columns))


def device_bits(values, fmt):
    """The device elements of float32 or int32 values in fmt."""
    bits = values.view(np.uint32)
    return (bits >> np.uint32(16)).astype(np.uint16) if fmt == "Float16_b" else bits


def model_tiles(array, view, fmt, padding):
    """The device bytes of array (float32 or int32) in view and fmt, its padding elements padding."""
    count, rows, columns = matrices(array.shape, view)
    pad = np.array([float(padding)], dtype=np.float32) if fmt != "Int32" else np.array([int(padding)], dtype=np.int32)
    device = np.full((count, padded(rows), padded(columns)), device_bits(pad, fmt)[0], dtype=WIDTH[fmt])
    values = device_bits(np.ascontiguousarray(array), fmt)
    if array.ndim == 1:
        device[0].reshape(-1)[:array.size] = values  # row by row through the 32 columns
    else:
        device[:, :rows, :columns] = values.reshape(count, rows, columns)
    tile_rows, tile_columns = padded(rows) // TILE, padded(columns) // TILE
    tiles = device.reshape(count, tile_rows, TILE, tile_columns, TILE).transpose(0, 1, 3, 2, 4)
    faces = tiles.reshape(count, tile_rows, tile_columns, 2, FACE, 2, FACE).transpose(0, 1, 2, 3, 5, 4, 6)
    return np.ascontiguousarray(faces).tobytes()


def values_for(shape, fmt, seed):
    rng = np.random.default_rng(seed)
    if fmt == "Int32":
        return rng.integers(-2**31, 2**31, size=shape, dtype=np.int64).astype(np.int32)
    values = rng.standard_normal(size=shape, dtype=np.float32)
    return round_to_bf16(values) if fmt == "Float16_b" else values


# ---------------------------------------------------------------------------------------------------
# The tests.


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("key", SHAPES)
def test_the_tiles_are_the_models_and_come_back_bit_for_bit(listed, registry_backend, tmp_path, key, fmt):
    check = tt_check(listed, registry_backend)
    shape = SHAPES[key]
    array = values_for(shape, fmt, seed=len(key) * 7 + FORMATS.index(fmt))
    dtype = "int32" if fmt == "Int32" else "float32"
    source = tmp_path / "in.npy"
    np.save(source, array)
    combos = [(view, padding) for view in VIEWS for padding in PADDINGS[fmt]]
    jobs = []
    for i, (view, padding) in enumerate(combos):
        jobs.append(f"tilize {source} {dtype} {','.join(map(str, shape))} {view} {fmt} {padding} x {tmp_path / f't{i}'}")
        jobs.append(f"untilize {tmp_path / f't{i}'} {','.join(map(str, shape))} {view} {fmt} {tmp_path / f'b{i}'}")
    done = run_jobs(check, jobs, tmp_path / "jobs")
    try:
        assert done.returncode == 0, describe(done)
        lines = done.stdout.splitlines()
        assert len(lines) == len(combos), describe(done)
        tiles = {}
        for i, ((view, padding), line) in enumerate(zip(combos, lines)):
            what = f"{key} {fmt} {view} padding {padding}"
            wanted = model_tiles(array, view, fmt, padding)
            got = (tmp_path / f"t{i}").read_bytes()
            assert got == wanted, f"{what}: the tiles differ from the model's"
            tile_bytes = {"Float32": 4096, "Float16_b": 2048, "Int32": 4096}[fmt]
            assert line == (f"{tmp_path / f't{i}'} tiles {len(wanted) // tile_bytes} padded "
                            f"{','.join(map(str, model_shape(shape, view)))} tile_bytes {tile_bytes}"), what
            assert (tmp_path / f"b{i}").read_bytes() == array.tobytes(), f"{what}: not the input after untilize"
            tiles[(view, padding)] = got
        # Non-vacuity: what the view and the padding value change.
        first, other = PADDINGS[fmt][0], PADDINGS[fmt][1]
        views_differ = tiles[("last_two", first)] != tiles[("flat", first)]
        assert views_differ == (len(shape) >= 3), f"{key}: views {'differ' if views_differ else 'agree'}"
        has_padding = math.prod(model_shape(shape, "last_two")) > array.size
        paddings_differ = tiles[("last_two", first)] != tiles[("last_two", other)]
        assert paddings_differ == has_padding, f"{key}: paddings {'differ' if paddings_differ else 'agree'}"
    finally:
        for path in tmp_path.iterdir():
            path.unlink()


def test_the_tile_counts(listed, registry_backend, tmp_path):
    """(100, 30, 24, 24): 3000 tiles with last_two, 2250 with flat; a length of 2**20: 1024 tiles in both."""
    check = tt_check(listed, registry_backend)
    jobs = []
    for key, view in TILE_COUNTS:
        shape = SHAPES[key]
        source = tmp_path / f"{key}.npy"
        if not source.exists():
            np.save(source, np.zeros(shape, dtype=np.float32))
        jobs.append(f"tilize {source} float32 {','.join(map(str, shape))} {view} Float32 0 x {tmp_path / 'tiles'}")
    done = run_jobs(check, jobs, tmp_path / "jobs")
    assert done.returncode == 0, describe(done)
    counts = [int(line.split(" tiles ")[1].split()[0]) for line in done.stdout.splitlines()]
    assert counts == list(TILE_COUNTS.values()), done.stdout


def test_a_value_bfloat16_does_not_represent_ends_with_the_tensor_and_its_first_element(listed, registry_backend,
                                                                                         tmp_path):
    check = tt_check(listed, registry_backend)
    array = round_to_bf16(np.arange(1, 61, dtype=np.float32).reshape(3, 4, 5) / 7)
    bits = array.view(np.uint32)
    bits[1, 2, 3] |= np.uint32(1)  # flat index 33: the first inexact one
    bits[2, 0, 0] |= np.uint32(0x8000)
    np.save(tmp_path / "x.npy", array)
    done = run_jobs(check, [f"tilize {tmp_path / 'x.npy'} float32 3,4,5 last_two Float16_b 0 dx {tmp_path / 't'}"],
                    tmp_path / "jobs")
    assert done.returncode == 1 and done.stdout == "", describe(done)
    last = done.stderr.splitlines()[-1]
    assert last.startswith(f"bk_tt_layout_check: error: dx: element [1, 2, 3] (flat 33) is 0x{int(bits[1, 2, 3]):08x}, "
                           "which bfloat16 does not represent exactly"), last
    assert not (tmp_path / "t").exists()


@pytest.mark.parametrize("fmt, padding", [("Float16_b", "0.1"), ("Float32", "nan"), ("Int32", "0.5")])
def test_a_padding_value_not_exact_in_the_format_ends_with_an_error(listed, registry_backend, tmp_path, fmt,
                                                                    padding):
    check = tt_check(listed, registry_backend)
    dtype = "int32" if fmt == "Int32" else "float32"
    np.save(tmp_path / "x.npy", np.zeros((2, 3), dtype=dtype))
    done = run_jobs(check, [f"tilize {tmp_path / 'x.npy'} {dtype} 2,3 flat {fmt} {padding} x {tmp_path / 't'}"],
                    tmp_path / "jobs")
    assert done.returncode == 1, describe(done)
    assert "bk_tt_layout_check: error: x: padding value " in done.stderr and f"is not exact in {fmt}" in done.stderr, (
        describe(done))

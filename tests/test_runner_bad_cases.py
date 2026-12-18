"""Bad cases and unusable output directories, for every requested runner (CONTEXT §6, §7, and tests/conftest.py's
runner contract): each requested runner refuses them as the fake runner does.

The cases are the tables of tests/test_fake_runner.py (BAD_CASES, OVERSIZED, ESCAPES, OUT_PROBLEMS and
ZEROS_UNREAD), so that one list holds every runner to the same manifest and .npy rules; that module also checks what
is the fake runner's own (its messages, the order of its file operations, its memory limit). Each test takes one
requested backend through the fixture listed (tests/conftest.py; for a missing runner the first test of the module
stands for it and the others are deselected, one_stand_in_per_module), runs on copies of cases from the cases
directory (tests/case_files.py), and asserts what tests/test_fake_runner.py asserts of the fake runner:

- a bad case exits 1 with one line on stderr, "<runner>: error: ..." naming the file at fault
  (<case directory>/<file>:); an earlier run's timing.json is gone and so is every output the manifest names, when
  the manifest could be read; zeros reads no expected-output file;
- an oversized manifest value gives a short line, quickly;
- a file name that leads out of the case directory is refused as a manifest error, and nothing outside changes;
- an output directory that cannot be used is an error that changes nothing in it;
- a shape with a dimension of 0 has no elements, however large the others; the elements of all the tensors of a
  case are limited (CASE_ELEMENTS_LIMIT), checked at the boundary on a case directory that holds its manifest
  only, so that the check is seen to come before any file is read or anything allocated.

Every run has a timeout (TIMEOUT), so that a runner that waits on a FIFO or reads a device without end fails the
test instead of hanging the session.

Where the C++ runners are stricter than the fake runner (STRICTER), a C++ runner exits 1 naming the file and the fake
runner accepts the case (exit 0, with zeros); the docstring of STRICTER says why each one is refused.

A refused case exits before the device is opened (the driver checks every file first). The runs that pass a check
(ZEROS_UNREAD, and the read-only output directory, whose error comes when the outputs are written) use the device;
the session's device check ran before the runner was listed.
"""

import math
import struct
import subprocess
import time

import numpy as np
import pytest

from ref.case_spec import BACKENDS as CPP_BACKENDS
from tests.test_fake_runner import (BAD_CASES, ESCAPES, MAX_ERROR_LINE, OUT_PROBLEMS, OVERSIZED, OVERSIZED_SECONDS,
                                    SOFTMAX, ZEROS_UNREAD, contents, copy_case, manifest_of, names, set_expected,
                                    snapshot)

# Seconds: a refused case takes well under one, a run on the device about one. A runner that waits on a FIFO or
# reads a device without end fails here instead of hanging the session.
TIMEOUT = 30
CASE_ELEMENTS_LIMIT = 2**30  # the runners' limit on the elements of all the tensors of a case

BAD_RUNS = [pytest.param(key, variant, id=f"{key}-{variant}")
            for key, spec in BAD_CASES.items() for variant in ("passthrough", "zeros")
            if variant == "passthrough" or spec["zeros"]]


def program(found):
    return f"bk_{found.backend}" if found.backend in CPP_BACKENDS else "fake_runner"


def run_case(found, op, variant, case_dir, out):
    return subprocess.run([*found.command, "run", op, "--variant", variant, "--case", str(case_dir), "--out",
                           str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)


def describe(done):
    return f"{' '.join(done.args)[:500]}: exit {done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr[:2000]}"


def error_line(found, done):
    """Exit 1 with one line on stderr, the runner's error, no sentinel, nothing on stdout; return that line."""
    assert done.returncode == 1, describe(done)
    lines = done.stderr.splitlines()
    assert len(lines) == 1 and lines[0].startswith(f"{program(found)}: error: "), describe(done)
    assert "BK_NOT_IMPLEMENTED" not in done.stderr and done.stdout == "", describe(done)
    return lines[0]


@pytest.mark.parametrize("key, variant", BAD_RUNS)
def test_a_bad_case_exits_1_naming_the_file_and_leaves_no_output_of_an_earlier_run(listed, tmp_path, key, variant):
    found = listed()
    spec = BAD_CASES[key]
    op = spec["case"][0]
    case_dir, out = copy_case(tmp_path, *spec["case"]), tmp_path / "out"
    outputs = [f"{name}.npy" for name in manifest_of(case_dir)["expected"]]
    out.mkdir()
    for name in outputs + ["timing.json", "notes.txt"]:
        (out / name).write_text("earlier")
    spec["corrupt"](case_dir)
    line = error_line(found, run_case(found, op, variant, case_dir, out))
    assert f"{case_dir.name}/{spec['where']}: {spec['says']}" in line
    left = names(out)
    assert "timing.json" not in left and "notes.txt" in left
    if spec["where"] != "manifest.json":  # the manifest named the outputs: none of them is left
        assert left == ["notes.txt"]


@pytest.mark.parametrize("key", ZEROS_UNREAD)
def test_zeros_reads_no_expected_output_file(listed, tmp_path, key):
    found = listed()
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    ZEROS_UNREAD[key](case_dir)
    done = run_case(found, SOFTMAX[0], "zeros", case_dir, out)
    assert done.returncode == 0, describe(done)
    for name, entry in manifest_of(case_dir)["expected"].items():
        assert np.load(out / f"{name}.npy").shape == tuple(entry["shape"])


@pytest.mark.parametrize("key", OVERSIZED)
def test_an_oversized_manifest_value_is_a_short_one_line_error(listed, tmp_path, key):
    found = listed()
    corrupt, says = OVERSIZED[key]
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    corrupt(case_dir)
    start = time.perf_counter()
    done = run_case(found, SOFTMAX[0], "zeros", case_dir, out)
    seconds = time.perf_counter() - start
    line = error_line(found, done)
    assert len(line) <= MAX_ERROR_LINE and says in line, line[:200]
    assert seconds < OVERSIZED_SECONDS


@pytest.mark.parametrize("variant", ["passthrough", "zeros"])
@pytest.mark.parametrize("key", ESCAPES)
def test_a_path_out_of_the_case_directory_is_refused_and_changes_nothing(listed, tmp_path, key, variant):
    found = listed()
    case_dir, out, outside = copy_case(tmp_path, *SOFTMAX), tmp_path / "out", tmp_path / "outside"
    outside.mkdir()
    for file in ("x.npy", "dx.f32.npy", "dx.f64.npy"):
        (outside / file).write_bytes((case_dir / file).read_bytes())
    (outside / "dx.npy").write_bytes((case_dir / "dx.f32.npy").read_bytes())
    before = contents(outside)
    ESCAPES[key](outside)(case_dir)
    assert f"{case_dir.name}/manifest.json:" in error_line(found, run_case(found, SOFTMAX[0], variant, case_dir, out))
    assert contents(outside) == before


@pytest.mark.parametrize("key", OUT_PROBLEMS)
def test_an_unusable_out_directory_is_a_one_line_error_that_changes_nothing(listed, tmp_path, key):
    """The error names the file of the output directory at fault, so that an error of another cause (the read-only
    directory's comes only when the outputs are written, after the run itself) does not pass for it."""
    found = listed()
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    OUT_PROBLEMS[key](out)
    before = snapshot(out)
    try:
        line = error_line(found, run_case(found, SOFTMAX[0], "passthrough", case_dir, out))
        assert str(out) in line, line
        assert snapshot(out) == before
    finally:
        if out.is_dir():
            out.chmod(0o755)


def npy_header(file, descr="<f4", padding=0, repeat=""):
    """file rewritten with its own array under a header of descr, padded with padding more spaces than numpy's;
    repeat: text put in the header's dict before its keys."""
    def corrupt(case_dir):
        array = np.load(case_dir / file)
        text = f"{{{repeat}'descr': '{descr}', 'fortran_order': False, 'shape': {array.shape}, }}".encode("latin1")
        text += b" " * (padding + (-(10 + len(text) + 1)) % 64) + b"\n"
        (case_dir / file).write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text + array.tobytes())
    return corrupt


# Cases the fake runner accepts and the C++ runners refuse, each run with zeros:
# - rank-0-output: a scalar value is a param and a scalar output has shape [1] (CONTEXT §6); cnpy cannot write a
#   rank-0 header;
# - npy-header-over-256-bytes: cnpy reads a header of at most 256 bytes (common/src/npy_io.cpp);
# - npy-descr-native-order: numpy writes "<f4"; "=f4" means the same on this machine, but the runners read the
#   little-endian descr only;
# - npy-header-repeated-key: numpy keeps a repeated key's last value, cnpy finds its first.
STRICTER = {
    "rank-0-output": (set_expected("loss", shape=[]), "manifest.json"),
    "npy-header-over-256-bytes": (npy_header("x.npy", padding=256), "x.npy"),
    "npy-descr-native-order": (npy_header("x.npy", descr="=f4"), "x.npy"),
    "npy-header-repeated-key": (npy_header("x.npy", repeat="'descr': '<i4', "), "x.npy"),
}


@pytest.mark.parametrize("key", STRICTER)
def test_where_the_cpp_runners_are_stricter_than_the_fake_runner(listed, tmp_path, key):
    found = listed()
    corrupt, where = STRICTER[key]
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    corrupt(case_dir)
    done = run_case(found, SOFTMAX[0], "zeros", case_dir, out)
    if found.backend in CPP_BACKENDS:
        assert f"{case_dir.name}/{where}:" in error_line(found, done)
    else:
        assert done.returncode == 0, describe(done)


def test_a_shape_with_a_dimension_of_0_has_no_elements(listed, tmp_path):
    """Each dimension within the limit and one of them 0: no elements, whatever the product of the others."""
    found = listed()
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    set_expected("dx", shape=[2**30, 2**30, 0])(case_dir)
    done = run_case(found, SOFTMAX[0], "zeros", case_dir, out)
    assert done.returncode == 0, describe(done)
    assert np.load(out / "dx.npy").shape == (2**30, 2**30, 0)


def manifest_only(case_dir, dx):
    """case_dir with only its manifest left, dx of shape [dx]: no file the run could read."""
    for path in case_dir.iterdir():
        if path.name != "manifest.json":
            path.unlink()
    set_expected("dx", shape=[dx])(case_dir)


@pytest.mark.parametrize("variant", ["passthrough", "zeros"])
@pytest.mark.parametrize("over", [0, 1], ids=["at-the-limit", "one-over"])
def test_the_elements_of_all_the_tensors_of_a_case_are_limited(listed, tmp_path, variant, over):
    """At most CASE_ELEMENTS_LIMIT elements in all the tensors of a case. The case directory holds its manifest
    only: at the limit, the manifest passes and the run stops at the first input file, which is missing; one element
    over, the manifest check refuses it, before any file is read or anything allocated."""
    found = listed()
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    others = sum(math.prod(entry["shape"]) for section in ("inputs", "expected")
                 for name, entry in manifest_of(case_dir)[section].items() if name != "dx")
    manifest_only(case_dir, CASE_ELEMENTS_LIMIT - others + over)
    line = error_line(found, run_case(found, SOFTMAX[0], variant, case_dir, out))
    if over:
        assert f"{case_dir.name}/manifest.json: the tensors have {CASE_ELEMENTS_LIMIT + 1} elements in all" in line
    else:
        assert f"{case_dir.name}/{next(iter(manifest_of(case_dir)['inputs'].values()))['file']}: missing" in line
    assert not out.exists()

"""Tests of tests/fake_runner.py, run as a subprocess the way the harness runs a runner: list, info, the
three variants, timing.json, the order of deleting and writing the outputs, and every error path (CONTEXT
§6, §7, and what tests/fake_runner.py's docstring adds to them). Until the C++ runners exist, the fake
runner is the only manifest parser under test, and the dumped cases are all valid, so its rejections are
tested here, on corrupted copies.

The cases are copied from the cases directory (tests/case_files.py: cases/ unless --cases-dir or
BK_CASES_DIR names another; python -m ref.dump) into a temporary directory: the small
op02_softmax_ce/model_b100 (two outputs, one of shape [1]; int32 labels) and op01_adam/b1 (in-place
tensors, params); a missing cases/ fails the tests (CONTEXT §1.5). The runs over every dumped case are the
harness's own (tests/test_runner_case.py with --backends=fake).
"""

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from ref.case_spec import OPS
from tests import case_files

RUNNER = Path(__file__).with_name("fake_runner.py")
CASES = case_files.cases_dir()
SOFTMAX = ("op02_softmax_ce", "model_b100")
ADAM = ("op01_adam", "b1")
VARIANTS = ("stub", "passthrough", "zeros")
TIMING_KEYS = ["backend", "op", "variant", "case", "timer", "warmup", "iters_ms", "median_ms", "host_wall_ms"]
ERROR = "fake_runner: error: "
TIMEOUT = 60  # seconds; one run takes about 0.07 s

# Runs the runner (argv[3]) as __main__ with the remaining arguments, logging as a JSON line [event, file
# name] to argv[1] every file in the directory argv[2] that it opens ("read" or "write"), deletes
# ("os.remove") or renames ("os.rename").
AUDIT = r"""
import json, os, runpy, sys
log_path, watched, runner = sys.argv[1:4]
watched = os.path.abspath(watched)
log = open(log_path, "w")

def hook(event, args):
    if event == "open":
        path, _, flags = args
        event = "write" if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR) else "read"
    elif event in ("os.remove", "os.rename"):
        path = args[0]
    else:
        return
    if isinstance(path, int):
        return
    path = os.path.abspath(os.fsdecode(os.fspath(path)))
    if os.path.dirname(path) == watched:
        log.write(json.dumps([event, os.path.basename(path)]) + "\n")
        log.flush()

sys.argv = [runner, *sys.argv[4:]]
sys.addaudithook(hook)
runpy.run_path(runner, run_name="__main__")
"""


def runner(*args, **kwargs):
    return subprocess.run([sys.executable, str(RUNNER), *map(str, args)], capture_output=True, text=True,
                          timeout=TIMEOUT, **kwargs)


def run_case(op, variant, case_dir, out_dir, *extra, **kwargs):
    return runner("run", op, "--variant", variant, "--case", case_dir, "--out", out_dir, *extra, **kwargs)


def audited_run(log, watched, op, variant, case_dir, out_dir):
    """run_case under AUDIT; return the result and the logged events as (event, file name) tuples."""
    result = subprocess.run([sys.executable, "-c", AUDIT, str(log), str(watched), str(RUNNER), "run", op,
                             "--variant", variant, "--case", str(case_dir), "--out", str(out_dir)],
                            capture_output=True, text=True, timeout=TIMEOUT)
    return result, [tuple(json.loads(line)) for line in log.read_text().splitlines()]


def copy_case(directory, op, name, as_name=None):
    """A copy of cases/<op>/<name> as directory/<op>/<as_name or name>."""
    source = CASES / op / name
    if not (source / "manifest.json").is_file():
        pytest.fail(f"{source} is missing; dump the cases first: python -m ref.dump --batch 100 --batch 128")
    return Path(shutil.copytree(source, directory / op / (as_name or name)))


def manifest_of(case_dir):
    return json.loads((case_dir / "manifest.json").read_text())


def names(directory):
    return sorted(path.name for path in directory.iterdir())


def contents(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}


def assert_error(result, one_line=False):
    """Exit 1, and the error as the last line of stderr (the only line if one_line), without a traceback
    or the sentinel; return that line."""
    assert result.returncode == 1, result.stderr
    lines = result.stderr.splitlines()
    assert lines and lines[-1].startswith(ERROR), result.stderr
    assert not one_line or len(lines) == 1, result.stderr
    assert "Traceback" not in result.stderr
    assert "BK_NOT_IMPLEMENTED" not in result.stderr
    assert result.stdout == ""
    return lines[-1]


def assert_timing(out_dir, op, variant, case, warmup):
    timing = json.loads((out_dir / "timing.json").read_text())
    assert list(timing) == TIMING_KEYS
    assert timing == {"backend": "fake", "op": op, "variant": variant, "case": case, "timer": "none",
                      "warmup": warmup, "iters_ms": [], "median_ms": None, "host_wall_ms": None}
    latest = (out_dir / "timing.json").stat().st_mtime_ns
    assert all(latest >= path.stat().st_mtime_ns for path in out_dir.iterdir())


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    """Read-only copies of the two cases, in directories named "renamed" (not the manifest's "case"):
    {op: case directory}."""
    directory = tmp_path_factory.mktemp("cases")
    return {op: copy_case(directory, op, name, as_name="renamed") for op, name in (SOFTMAX, ADAM)}


# ---------------------------------------------------------------------------------------------------
# list and info.


def test_list_has_every_op_with_three_variants_sorted_in_five_columns():
    result = runner("list")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert lines == sorted(lines)
    rows = [line.split(" ") for line in lines]
    assert all(len(row) == 5 for row in rows), lines
    assert len(rows) == len(OPS) * len(VARIANTS)
    assert sorted((op, variant) for op, variant, *_ in rows) == sorted((op, v) for op in OPS for v in VARIANTS)
    for _, variant, kind, precision, determinism in rows:
        assert (kind, precision, determinism) == (variant, "fp32", "det")


def test_info_prints_key_value_lines():
    result = runner("info")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    pairs = [line.split(": ", 1) for line in result.stdout.splitlines()]
    assert pairs and all(len(pair) == 2 and pair[0] and pair[1] and " " not in pair[0] for pair in pairs)
    assert len({key for key, _ in pairs}) == len(pairs)
    assert dict(pairs)["backend"] == "fake"


# ---------------------------------------------------------------------------------------------------
# The variants.


@pytest.mark.parametrize("op", [SOFTMAX[0], ADAM[0]])
def test_stub_exits_2_with_the_sentinel_as_the_last_stderr_line(cases, tmp_path, op):
    out = tmp_path / "out"
    result = run_case(op, "stub", cases[op], out)
    assert result.returncode == 2, result.stderr
    assert result.stderr.splitlines()[-1] == f"BK_NOT_IMPLEMENTED op={op} variant=stub"
    assert result.stdout == ""
    assert not out.exists()


def test_stub_reads_no_case_and_touches_no_output(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "timing.json").write_text("earlier")
    result = run_case(SOFTMAX[0], "stub", tmp_path / "no_case", out)
    assert result.returncode == 2, result.stderr
    assert result.stderr.splitlines()[-1] == f"BK_NOT_IMPLEMENTED op={SOFTMAX[0]} variant=stub"
    assert names(out) == ["timing.json"]


@pytest.mark.parametrize("op", [SOFTMAX[0], ADAM[0]])
def test_passthrough_writes_the_fp32_expected_outputs_bit_for_bit(cases, tmp_path, op):
    case_dir, out = cases[op], tmp_path / "out"
    manifest = manifest_of(case_dir)
    result = run_case(op, "passthrough", case_dir, out)
    assert result.returncode == 0, result.stderr
    assert (result.stdout, result.stderr) == ("", "")
    assert names(out) == sorted([f"{name}.npy" for name in manifest["expected"]] + ["timing.json"])
    for name, entry in manifest["expected"].items():
        actual = np.load(out / f"{name}.npy", allow_pickle=False)
        expected = np.load(case_dir / entry["fp32"], allow_pickle=False)
        assert actual.dtype == np.dtype("<f4") and actual.shape == tuple(entry["shape"])
        assert actual.flags.c_contiguous
        assert np.array_equal(actual, expected) and actual.tobytes() == expected.tobytes()
    assert manifest["case"] != case_dir.name  # timing.json's case is the manifest's
    assert_timing(out, op, "passthrough", manifest["case"], warmup=10)


@pytest.mark.parametrize("op", [SOFTMAX[0], ADAM[0]])
def test_zeros_writes_zeros_of_the_manifest_shapes(cases, tmp_path, op):
    case_dir, out = cases[op], tmp_path / "out"
    manifest = manifest_of(case_dir)
    result = run_case(op, "zeros", case_dir, out, "--warmup", "0", "--iters", "1")
    assert result.returncode == 0, result.stderr
    assert (result.stdout, result.stderr) == ("", "")
    assert names(out) == sorted([f"{name}.npy" for name in manifest["expected"]] + ["timing.json"])
    for name, entry in manifest["expected"].items():
        actual = np.load(out / f"{name}.npy", allow_pickle=False)
        assert actual.dtype == np.dtype("<f4") and actual.shape == tuple(entry["shape"])
        assert actual.size > 0 and not actual.any()
    assert manifest["case"] != case_dir.name
    assert_timing(out, op, "zeros", manifest["case"], warmup=0)


def test_outputs_are_deleted_first_and_timing_json_is_written_last(cases, tmp_path):
    op, out = SOFTMAX[0], tmp_path / "out"
    outputs = [f"{name}.npy" for name in manifest_of(cases[op])["expected"]]
    out.mkdir()
    for name in outputs + ["timing.json"]:
        (out / name).write_text("earlier")
    result, events = audited_run(tmp_path / "audit.jsonl", out, op, "passthrough", cases[op], out)
    assert result.returncode == 0, result.stderr
    events = [(event, name) for event, name in events if event != "read"]
    writes = [name for event, name in events if event == "write"]
    assert writes[-1] == "timing.json" and sorted(writes[:-1]) == sorted(outputs), events
    first_write = [event for event, _ in events].index("write")
    assert {name for _, name in events[:first_write]} >= set(outputs + ["timing.json"]), events
    assert all(event == "os.remove" for event, _ in events[:first_write]), events
    assert all(event == "write" for event, _ in events[first_write:]), events


# ---------------------------------------------------------------------------------------------------
# Usage and registry errors.

USAGE_ERRORS = {
    "no-command": [],
    "unknown-command": ["walk"],
    "list-argument": ["list", "extra"],
    "info-argument": ["info", "extra"],
    "missing-op": ["run", "--variant", "passthrough", "--case", "{case}", "--out", "{out}"],
    "missing-variant": ["run", "{op}", "--case", "{case}", "--out", "{out}"],
    "missing-case": ["run", "{op}", "--variant", "passthrough", "--out", "{out}"],
    "missing-out": ["run", "{op}", "--variant", "passthrough", "--case", "{case}"],
    "iters-0": ["run", "{op}", "--variant", "passthrough", "--case", "{case}", "--out", "{out}", "--iters", "0"],
    "iters-0-stub": ["run", "{op}", "--variant", "stub", "--case", "{case}", "--out", "{out}", "--iters", "0"],
    "iters-not-int": ["run", "{op}", "--variant", "zeros", "--case", "{case}", "--out", "{out}", "--iters", "1.5"],
    "warmup-negative": ["run", "{op}", "--variant", "zeros", "--case", "{case}", "--out", "{out}", "--warmup", "-1"],
    "spec": ["run", "{op}", "--variant", "passthrough", "--case", "{case}", "--out", "{out}", "--spec", "0=64"],
    "spec-stub": ["run", "{op}", "--variant", "stub", "--case", "{case}", "--out", "{out}", "--spec", "0=64"],
    "measure": ["run", "{op}", "--variant", "passthrough", "--case", "{case}", "--out", "{out}", "--measure"],
    "unknown-option": ["run", "{op}", "--variant", "zeros", "--case", "{case}", "--out", "{out}",
                       "--selftest", "skip-op"],
    "abbreviated-option": ["run", "{op}", "--var", "zeros", "--case", "{case}", "--out", "{out}"],
    "unregistered-op": ["run", "op99_none", "--variant", "passthrough", "--case", "{case}", "--out", "{out}"],
    "unregistered-op-stub": ["run", "op99_none", "--variant", "stub", "--case", "{case}", "--out", "{out}"],
    "unregistered-variant": ["run", "{op}", "--variant", "naive", "--case", "{case}", "--out", "{out}"],
}


@pytest.mark.parametrize("args", USAGE_ERRORS.values(), ids=USAGE_ERRORS.keys())
def test_usage_and_registry_errors_exit_1(cases, tmp_path, args):
    out = tmp_path / "out"
    fill = {"{op}": SOFTMAX[0], "{case}": str(cases[SOFTMAX[0]]), "{out}": str(out)}
    assert_error(runner(*(fill.get(arg, arg) for arg in args)))
    assert not out.exists()


def test_out_must_not_be_the_case_directory(tmp_path):
    case_dir = copy_case(tmp_path, *SOFTMAX)
    before = contents(case_dir)
    assert_error(run_case(SOFTMAX[0], "passthrough", case_dir, case_dir), one_line=True)
    assert contents(case_dir) == before


# ---------------------------------------------------------------------------------------------------
# A bad case: the manifest check and the .npy checks.


def edit_manifest(edit):
    def corrupt(case_dir):
        path = case_dir / "manifest.json"
        manifest = json.loads(path.read_text())
        edit(manifest)
        path.write_text(json.dumps(manifest))
    return corrupt


def write_manifest(text):
    return lambda case_dir: (case_dir / "manifest.json").write_text(text)


def resave(file, change):
    def corrupt(case_dir):
        np.save(case_dir / file, change(np.load(case_dir / file)), allow_pickle=False)
    return corrupt


def delete(file):
    return lambda case_dir: (case_dir / file).unlink()


def truncate(file):
    def corrupt(case_dir):
        path = case_dir / file
        path.write_bytes(path.read_bytes()[:-4])
    return corrupt


def npy_version_2(file):
    def corrupt(case_dir):
        array = np.load(case_dir / file)
        with open(case_dir / file, "wb") as stream:
            np.lib.format.write_array(stream, array, version=(2, 0))
    return corrupt


def overwrite(file, data):
    return lambda case_dir: (case_dir / file).write_bytes(data)


def replace_with_directory(file):
    def corrupt(case_dir):
        (case_dir / file).unlink()
        (case_dir / file).mkdir()
    return corrupt


def replace_with_fifo(file):
    """file replaced by a FIFO that no process writes: opening it for reading would block."""
    def corrupt(case_dir):
        (case_dir / file).unlink()
        os.mkfifo(case_dir / file)
    return corrupt


def replace_with_link(file, target):
    def corrupt(case_dir):
        (case_dir / file).unlink()
        (case_dir / file).symlink_to(target)
    return corrupt


def rewrite_manifest(change):
    """The manifest's text replaced by change(text) as bytes."""
    def corrupt(case_dir):
        path = case_dir / "manifest.json"
        path.write_bytes(change(path.read_text()))
    return corrupt


def rename_tensor(section, old, new):
    def edit(manifest):
        manifest[section] = {new if name == old else name: entry for name, entry in manifest[section].items()}
    return edit_manifest(edit)


def file_in_subdirectory(case_dir):
    """inputs x as sub/x.npy, which exists: only the bare-file-name rule rejects it."""
    (case_dir / "sub").mkdir()
    shutil.copy(case_dir / "x.npy", case_dir / "sub" / "x.npy")
    edit_manifest(lambda m: m["inputs"]["x"].update(file="sub/x.npy"))(case_dir)


def both(*corruptions):
    def corrupt(case_dir):
        for one in corruptions:
            one(case_dir)
    return corrupt


def bad(corrupt, where="manifest.json", case=SOFTMAX, zeros=True, says=""):
    """A corruption of a copy of case; where: the file the error line names (manifest.json for a manifest
    rule, so the manifest still names its outputs otherwise); zeros: whether zeros must reject it too; says: text
    the error line must hold after the file's name, where the reason matters (a FIFO or a device must be refused
    for what it is, not for what reading it gives)."""
    return {"corrupt": corrupt, "where": where, "case": case, "zeros": zeros, "says": says}


def set_input(name, **values):
    return edit_manifest(lambda m: m["inputs"][name].update(values))


def set_expected(name, **values):
    return edit_manifest(lambda m: m["expected"][name].update(values))


def set_key(**values):
    return edit_manifest(lambda m: m.update(values))


def set_param(**values):
    return edit_manifest(lambda m: m["params"].update(values))


BAD_CASES = {
    # The manifest: CONTEXT §6's keys, values, tensor entries, shapes.
    "missing-manifest": bad(delete("manifest.json")),
    "manifest-is-a-directory": bad(replace_with_directory("manifest.json"), says="Is a directory"),
    "manifest-is-a-fifo": bad(replace_with_fifo("manifest.json"), says="not a regular file"),
    "manifest-is-a-character-device": bad(replace_with_link("manifest.json", "/dev/zero"), says="not a regular file"),
    "manifest-over-1-mib": bad(rewrite_manifest(lambda text: (text + " " * 2**20).encode())),
    "not-json": bad(write_manifest("{")),
    # UTF-8 without a byte order mark, as the dump writes it (Python's json would take the others from bytes).
    "manifest-utf-8-bom": bad(rewrite_manifest(lambda text: text.encode("utf-8-sig"))),
    "manifest-utf-16-bom": bad(rewrite_manifest(lambda text: text.encode("utf-16"))),
    "manifest-utf-16-no-bom": bad(rewrite_manifest(lambda text: text.encode("utf-16-le"))),
    # A repeated key would make the manifest mean what its last occurrence says, unseen by a reader.
    "repeated-key": bad(rewrite_manifest(lambda text: ('{"seed": 1, ' + text.lstrip()[1:]).encode())),
    "repeated-key-in-an-entry": bad(rewrite_manifest(
        lambda text: text.replace('"file": "x.npy"', '"file": "x.npy", "file": "x.npy"', 1).encode())),
    "unpaired-surrogate": bad(set_key(ref_commit="\ud800")),  # no UTF-8 form
    # Python's json refuses an integer of more than 4300 digits (written as text: json.dumps refuses it too).
    "seed-of-a-million-digits": bad(rewrite_manifest(
        lambda text: text.replace('"seed": 0', '"seed": 1' + "0" * 10**6, 1).encode())),
    "json-nested-too-deeply": bad(write_manifest("[" * 100000 + "]" * 100000)),
    "not-an-object": bad(write_manifest("[]")),
    "unknown-key": bad(set_key(extra=1)),
    "missing-key": bad(edit_manifest(lambda m: m.pop("layout"))),
    "op-mismatch": bad(set_key(op="op01_relu_fwd")),
    "case-not-string": bad(set_key(case=100)),
    "seed-negative": bad(set_key(seed=-1)),
    "seed-bool": bad(set_key(seed=True)),
    "ref-commit-not-string": bad(set_key(ref_commit=None)),
    "layout-not-nchw": bad(set_key(layout="NHWC")),
    "expected-empty": bad(set_key(expected={})),
    "unknown-entry-key": bad(set_expected("dx", scale="dx.scale.npy")),
    "missing-entry-key": bad(edit_manifest(lambda m: m["inputs"]["x"].pop("dtype"))),
    "input-name": bad(rename_tensor("inputs", "x", "x-1")),
    "output-name": bad(rename_tensor("expected", "dx", "d.x")),
    "file-in-subdirectory": bad(file_in_subdirectory),
    "file-dot-dot": bad(set_input("x", file="..")),
    "file-nul": bad(set_input("x", file="x\0.npy")),
    "dtype-float64": bad(set_input("t", dtype="float64")),
    "dtype-not-string": bad(set_input("t", dtype=["int32"])),
    "shape-not-list": bad(set_input("x", shape=1000)),
    "shape-negative": bad(set_input("x", shape=[-100, 10])),
    "shape-bool": bad(set_expected("loss", shape=[True])),        # [True] == [1]
    "shape-float": bad(set_input("x", shape=[100.0, 10])),        # [100.0, 10] == [100, 10]
    "shape-huge": bad(set_expected("dx", shape=[10**30])),
    "shape-terabytes": bad(set_expected("dx", shape=[10**6, 10**6])),
    "shape-huge-dimension": bad(set_expected("dx", shape=[0, 10**30])),
    "shape-rank": bad(set_expected("dx", shape=[1] * 33)),
    "params-not-object": bad(set_key(params=[])),
    "params-nan": bad(set_param(a=float("nan"))),
    "params-infinity": bad(set_param(a=float("inf"))),
    "params-string": bad(set_param(a="1")),
    "params-bool": bad(set_param(a=True)),
    # An in-place tensor whose input and expected entries disagree, with files that agree with each
    # entry: only the in-place rule rejects it.
    "in-place-dtype": bad(both(set_input("p", dtype="int32"), resave("p.npy", lambda a: a.astype("<i4"))),
                          case=ADAM),
    "in-place-shape": bad(both(set_expected("p", shape=[30, 1]), resave("p.f32.npy", lambda a: a.reshape(30, 1))),
                          case=ADAM),
    # The input files: every non-stub variant checks them.
    "missing-input-file": bad(delete("t.npy"), where="t.npy"),
    "input-is-a-directory": bad(replace_with_directory("t.npy"), where="t.npy"),
    "input-is-a-fifo": bad(replace_with_fifo("t.npy"), where="t.npy", says="not a regular file"),
    "input-is-a-character-device": bad(replace_with_link("t.npy", "/dev/zero"), where="t.npy",
                                       says="not a regular file"),
    "input-file-shape": bad(resave("x.npy", lambda a: a[:, :9]), where="x.npy"),
    "manifest-input-shape": bad(set_input("x", shape=[10, 100]), where="x.npy"),
    "input-file-dtype": bad(resave("t.npy", lambda a: a.astype("<i8")), where="t.npy"),
    "manifest-input-dtype": bad(set_input("t", dtype="float32"), where="t.npy"),
    "input-fortran-order": bad(resave("x.npy", np.asfortranarray), where="x.npy"),
    "input-truncated": bad(truncate("x.npy"), where="x.npy"),
    "input-npy-version-2": bad(npy_version_2("x.npy"), where="x.npy"),
    "input-not-npy": bad(overwrite("x.npy", b"not an npy file"), where="x.npy"),
    # The fp32 expected files: only passthrough reads them (test_zeros_reads_no_expected_output_file).
    "missing-fp32-file": bad(delete("dx.f32.npy"), where="dx.f32.npy", zeros=False),
    "fp32-file-is-a-fifo": bad(replace_with_fifo("dx.f32.npy"), where="dx.f32.npy", zeros=False,
                               says="not a regular file"),
    "fp32-file-shape": bad(resave("dx.f32.npy", lambda a: a[:, :9]), where="dx.f32.npy", zeros=False),
    "fp32-file-dtype": bad(resave("dx.f32.npy", lambda a: a.astype("<f8")), where="dx.f32.npy", zeros=False),
}
BAD_RUNS = [pytest.param(spec, variant, id=f"{key}-{variant}")
            for key, spec in BAD_CASES.items() for variant in ("passthrough", "zeros")
            if variant == "passthrough" or spec["zeros"]]


@pytest.mark.parametrize("spec, variant", BAD_RUNS)
def test_a_bad_case_exits_1_and_leaves_no_output_of_an_earlier_run(tmp_path, spec, variant):
    op = spec["case"][0]
    case_dir, out = copy_case(tmp_path, *spec["case"]), tmp_path / "out"
    outputs = [f"{name}.npy" for name in manifest_of(case_dir)["expected"]]
    out.mkdir()
    for name in outputs + ["timing.json", "notes.txt"]:
        (out / name).write_text("earlier")
    spec["corrupt"](case_dir)
    line = assert_error(run_case(op, variant, case_dir, out), one_line=True)
    assert f"{case_dir.name}/{spec['where']}: {spec['says']}" in line
    left = names(out)
    assert "timing.json" not in left and "notes.txt" in left
    if spec["where"] != "manifest.json":  # the manifest named the outputs: none of them is left
        assert left == ["notes.txt"]


def delete_expected_files(case_dir):
    for path in case_dir.glob("*.f??.npy"):  # <name>.f32.npy and <name>.f64.npy
        path.unlink()


ZEROS_UNREAD = {key: spec["corrupt"] for key, spec in BAD_CASES.items() if not spec["zeros"]}
ZEROS_UNREAD["no-expected-files"] = delete_expected_files


@pytest.mark.parametrize("corrupt", ZEROS_UNREAD.values(), ids=ZEROS_UNREAD.keys())
def test_zeros_reads_no_expected_output_file(tmp_path, corrupt):
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    corrupt(case_dir)
    result = run_case(SOFTMAX[0], "zeros", case_dir, out)
    assert result.returncode == 0, result.stderr
    for name, entry in manifest_of(case_dir)["expected"].items():
        assert np.load(out / f"{name}.npy").shape == tuple(entry["shape"])


MAX_ERROR_LINE = 1100  # fake_runner.MAX_MESSAGE (1000) characters, the prefix and the cut mark
OVERSIZED_SECONDS = 2  # a run takes about 0.1 s; checking a shape of 300000 dimensions must not add to it

# A value of a size no case has: each must give a short one-line error, quickly. says: in the line.
OVERSIZED = {
    "shape-rank-14400": (set_expected("dx", shape=[2] * 14400), "rank 14400"),
    "shape-rank-300000": (set_expected("dx", shape=[2] * 300000), "rank 300000"),
    "shape-dimension-of-4000-digits": (set_expected("dx", shape=[10**4000]), "more than"),
    "seed-of-4000-digits": (set_key(seed=-10**4000), '"seed"'),
    "long-unknown-key": (set_key(**{"k" * 10**6: 1}), "unknown keys"),
    "many-unknown-keys": (set_key(**{f"k{i}": i for i in range(50000)}), "unknown keys"),  # within 1 MiB
    "long-invalid-name": (rename_tensor("inputs", "x", "-" * 10**6), "not letters"),
    "long-op": (set_key(op="o" * 10**6), '"op"'),
    "long-layout": (set_key(layout="N" * 10**6), '"layout"'),
    "long-file-name": (set_input("x", file="x" * 10**6), "xxxx"),              # too long for the system
    "long-output-name": (rename_tensor("expected", "dx", "d" * 10**6), "dddd"),  # valid, too long for it
}


@pytest.mark.parametrize("corrupt, says", OVERSIZED.values(), ids=OVERSIZED.keys())
def test_an_oversized_manifest_value_is_a_short_one_line_error(tmp_path, corrupt, says):
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    corrupt(case_dir)
    start = time.perf_counter()
    result = run_case(SOFTMAX[0], "zeros", case_dir, out)
    seconds = time.perf_counter() - start
    line = assert_error(result, one_line=True)
    assert len(line) <= MAX_ERROR_LINE and says in line, line[:200]
    assert seconds < OVERSIZED_SECONDS


# A file or output name that points outside the case directory or --out, at files in tmp_path/outside that
# would satisfy the run.
ESCAPES = {
    "input-relative": lambda outside: set_input("x", file="../../outside/x.npy"),
    "input-absolute": lambda outside: set_input("x", file=str(outside / "x.npy")),
    "fp32-relative": lambda outside: set_expected("dx", fp32="../../outside/dx.f32.npy"),
    "fp32-absolute": lambda outside: set_expected("dx", fp32=str(outside / "dx.f32.npy")),
    "fp64-relative": lambda outside: set_expected("dx", fp64="../../outside/dx.f64.npy"),
    "fp64-absolute": lambda outside: set_expected("dx", fp64=str(outside / "dx.f64.npy")),
    "output-name-relative": lambda outside: rename_tensor("expected", "dx", "../outside/dx"),
}


@pytest.mark.parametrize("variant", ["passthrough", "zeros"])
@pytest.mark.parametrize("escape", ESCAPES.values(), ids=ESCAPES.keys())
def test_a_path_out_of_the_case_or_out_directory_is_rejected_and_not_used(tmp_path, escape, variant):
    case_dir, out, outside = copy_case(tmp_path, *SOFTMAX), tmp_path / "out", tmp_path / "outside"
    outside.mkdir()
    for file in ("x.npy", "dx.f32.npy", "dx.f64.npy"):
        shutil.copy(case_dir / file, outside / file)
    shutil.copy(case_dir / "dx.f32.npy", outside / "dx.npy")
    before = contents(outside)
    escape(outside)(case_dir)
    result, events = audited_run(tmp_path / "audit.jsonl", outside, SOFTMAX[0], variant, case_dir, out)
    assert f"{case_dir.name}/manifest.json:" in assert_error(result, one_line=True)
    assert events == []
    assert contents(outside) == before


# ---------------------------------------------------------------------------------------------------
# Errors from the file system and from memory.


def out_is_a_file(out):
    out.write_text("unrelated")


def output_is_a_directory(out):
    out.mkdir()
    (out / "notes.txt").write_text("unrelated")
    (out / "dx.npy").mkdir()


def timing_json_is_a_directory(out):
    out.mkdir()
    (out / "notes.txt").write_text("unrelated")
    (out / "timing.json").mkdir()


def out_is_read_only(out):
    if os.geteuid() == 0:
        pytest.skip("root can write into a read-only directory")
    out.mkdir()
    (out / "notes.txt").write_text("unrelated")
    out.chmod(0o555)


OUT_PROBLEMS = {
    "out-is-a-file": out_is_a_file,
    "output-is-a-directory": output_is_a_directory,
    "timing-json-is-a-directory": timing_json_is_a_directory,
    "out-is-read-only": out_is_read_only,
}


def snapshot(path):
    """A file's bytes, or every entry under a directory with its bytes (None for a directory)."""
    if path.is_file():
        return path.read_bytes()
    return {str(entry.relative_to(path)): entry.read_bytes() if entry.is_file() else None
            for entry in path.rglob("*")}


@pytest.mark.parametrize("problem", OUT_PROBLEMS.values(), ids=OUT_PROBLEMS.keys())
def test_an_unusable_out_directory_is_a_one_line_error_that_changes_nothing(cases, tmp_path, problem):
    out = tmp_path / "out"
    problem(out)
    before = snapshot(out)
    try:
        assert_error(run_case(SOFTMAX[0], "passthrough", cases[SOFTMAX[0]], out), one_line=True)
        assert snapshot(out) == before
    finally:
        if out.is_dir():
            out.chmod(0o755)


def test_out_of_memory_is_a_one_line_error(tmp_path):
    """zeros with 2**30 elements in all the case's tensors (within the runner's limits; dx about 4 GiB) under a
    2 GiB address-space limit: the allocation fails."""
    resource = pytest.importorskip("resource")
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    others = sum(math.prod(entry["shape"]) for section in ("inputs", "expected")
                 for name, entry in manifest_of(case_dir)[section].items() if name != "dx")
    set_expected("dx", shape=[2**30 - others])(case_dir)
    limit = 2 * 2**30

    def limit_memory():
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    result = run_case(SOFTMAX[0], "zeros", case_dir, out, preexec_fn=limit_memory, env=env)
    assert "out of memory" in assert_error(result, one_line=True)
    assert not (out / "timing.json").exists()

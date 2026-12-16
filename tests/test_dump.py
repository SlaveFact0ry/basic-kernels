"""Tests for ref/dump.py (CONTEXT §6, §9 S2): the files and manifests of a dump, its determinism (per-case
seeding, byte-equal re-dumps), the fp32 run, Adam's params through JSON, ref_commit, and the handling of
the output directory (stale, partial, foreign); and for `--check` (ref/dump_check.py, with the float32
error bounds of ref/fp32_bounds.py): a dump passes, and every corrupted copy fails with the rule, case and
file concerned. Dumps use batch sizes 2 and 3 into temporary directories; the real batch sizes are the
task's completion check."""

import ctypes
import dataclasses
import filecmp
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from ref import case_spec, dump, dump_check, fp32_bounds
from ref.case_spec import OPS, collect_cases

REPO_ROOT = Path(__file__).resolve().parent.parent

SECTION6_KEYS = ["op", "case", "seed", "ref_commit", "layout", "inputs", "expected", "params"]
MANIFEST_KEYS = SECTION6_KEYS + ["blas"]  # "blas": the owner's addition (task 015, Q19 item 17)
NPY_DTYPES = {"float32": "<f4", "int32": "<i4"}
IN_PLACE = {"op00_saxpy": ["y"], "op01_adam": ["p", "m", "v"]}  # Q12 (a)
BATCH_INDEPENDENT = {"op00_saxpy", "op01_adam"}
# Ops whose float32 reference rounds differently from the float64 one somewhere at B = 2, so their fp32
# files cannot all be the fp64 results rounded to float32. The others only move or select values
# (relu, im2col, maxpool, col2im pool1) or add two float32 values (bias_add), where both agree.
ROUNDING_OPS = {"op00_saxpy", "op01_adam", "op02_softmax_ce", "op03_bn_fwd", "op03_bn_bwd", "op03_bias_grad",
                "op04_gemm_tn", "op04_gemm_nt", "op05_col2im", "int_gemm_nn"}
# Adam's float32 scalars as bit patterns (task 016): 1 - beta in float64, rounded to float32.
ADAM_BITS = {"one_minus_beta1": 0x3DCCCCCD, "one_minus_beta2": 0x3A83126F}


def _argv(batches, out, seed=None):
    argv = [arg for batch in batches for arg in ("--batch", str(batch))] + ["--out", str(out)]
    return argv + (["--seed", str(seed)] if seed is not None else [])


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    """Three dumps through the command line: B = 2, B = 2 and 3 together, and B = 2 again."""
    root = tmp_path_factory.mktemp("dumps")
    runs = {"b2": [2], "b2_b3": [2, 3], "b2_again": [2]}
    for name, batches in runs.items():
        assert dump.main(_argv(batches, root / name)) == 0
    yield {name: root / name for name in runs}
    shutil.rmtree(root)  # about 0.4 GB


def _manifests(tree):
    """[(case directory, manifest dict)] of a dump tree, sorted by path."""
    return [(path.parent, json.loads(path.read_text(encoding="ascii")))
            for path in sorted(tree.glob("*/*/manifest.json"))]


def _relative_files(tree):
    return sorted(path.relative_to(tree) for path in tree.rglob("*") if path.is_file())


def _small(*ops, batch=2):
    """{op: its cases at batch}: a quick subset to dump."""
    return {op: OPS[op].cases(batch) for op in ops}


def _snapshot(tree):
    return {path: (tree / path).read_bytes() for path in _relative_files(tree)}


def _leftovers(out):
    return sorted(p.name for p in out.parent.iterdir() if p.name.startswith(f".{out.name}."))


# ---------------------------------------------------------------------------------------------------
# What a dump contains.


def test_one_case_directory_per_collected_case(trees):
    for name, batches in (("b2", [2]), ("b2_b3", [2, 3])):
        manifests = _manifests(trees[name])
        assert [(d.parent.name, d.name) for d, _ in manifests] == sorted(
            (op, case.name) for op, cases in collect_cases(batches).items() for case in cases)
        assert all((m["op"], m["case"]) == (d.parent.name, d.name) for d, m in manifests)
        assert sorted(p.name for p in trees[name].iterdir()) == sorted(OPS)


def test_manifest_keys_and_types(trees):
    cases = collect_cases([2])
    for _, m in _manifests(trees["b2"]):
        case = next(c for c in cases[m["op"]] if c.name == m["case"])
        assert list(m) == MANIFEST_KEYS
        assert m["seed"] == 0 and type(m["seed"]) is int
        assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", m["ref_commit"])
        assert m["layout"] == "NCHW"
        assert m["inputs"] == {name: {"file": f"{name}.npy", "dtype": spec.dtype, "shape": list(spec.shape)}
                               for name, spec in case.inputs.items()}
        assert list(m["inputs"]) == list(case.inputs)
        assert m["expected"] == {name: {"fp64": f"{name}.f64.npy", "fp32": f"{name}.f32.npy",
                                        "shape": list(shape)} for name, shape in case.expected.items()}
        assert list(m["expected"]) == list(case.expected)
        assert m["params"] == case.params
        assert all(type(value) in (int, float) for value in m["params"].values())
        assert m["blas"] and all(list(lib) == list(dump.BLAS_KEYS) for lib in m["blas"])


def test_ref_commit_is_git_head_with_dirty_suffix(trees):
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True,
                            text=True, check=True).stdout
    expected = head + ("-dirty" if status.strip() else "")
    assert {m["ref_commit"] for _, m in _manifests(trees["b2"])} == {expected}


def test_manifest_text_is_stable_ascii_without_paths(trees):
    host = socket.gethostname()
    for directory, m in _manifests(trees["b2"]):
        text = (directory / "manifest.json").read_text(encoding="ascii")
        assert text.endswith("}\n") and "\r" not in text
        assert dump.manifest_text(m) == text  # parse and write again: the same bytes
        assert str(trees["b2"]) not in text and str(REPO_ROOT) not in text
        assert not host or host not in text
        strings = re.findall(r'"((?:[^"\\]|\\.)*)"', text)
        assert not any("/" in s or "\\" in s for s in strings)


def test_files_are_little_endian_c_order_with_manifest_dtypes(trees):
    for directory, m in _manifests(trees["b2"]):
        wanted = {spec["file"]: (NPY_DTYPES[spec["dtype"]], spec["shape"]) for spec in m["inputs"].values()}
        for spec in m["expected"].values():
            wanted[spec["fp64"]] = ("<f8", spec["shape"])
            wanted[spec["fp32"]] = ("<f4", spec["shape"])
        assert sorted(p.name for p in directory.iterdir()) == sorted([*wanted, "manifest.json"])
        for file, (dtype, shape) in wanted.items():
            with open(directory / file, "rb") as f:
                assert np.lib.format.read_magic(f) == (1, 0)
                header_shape, fortran_order, header_dtype = np.lib.format.read_array_header_1_0(f)
            assert (header_dtype.str, list(header_shape), fortran_order) == (dtype, shape, False)


def test_in_place_tensors_are_named_in_inputs_and_expected(trees):
    for _, m in _manifests(trees["b2"]):
        shared = [name for name in m["expected"] if name in m["inputs"]]
        assert shared == IN_PLACE.get(m["op"], [])
        for name in shared:
            assert m["inputs"][name]["shape"] == m["expected"][name]["shape"]


def test_expected_outputs_are_the_reference_on_the_stored_inputs(trees):
    """fp64 = the reference on the stored inputs raised to float64, fp32 = on them as stored, bit for bit."""
    cases = collect_cases([2])
    with threadpool_limits(limits=1, user_api="blas"):
        for directory, m in _manifests(trees["b2"]):
            case = next(c for c in cases[m["op"]] if c.name == m["case"])
            stored = {name: np.load(directory / spec["file"], allow_pickle=False)
                      for name, spec in m["inputs"].items()}
            raised = {name: a.astype(np.float64) if a.dtype == np.float32 else a for name, a in stored.items()}
            for key, inputs, dtype in (("fp64", raised, np.float64), ("fp32", stored, np.float32)):
                outputs = OPS[m["op"]].reference(inputs, case)
                for name, spec in m["expected"].items():
                    saved = np.load(directory / spec[key], allow_pickle=False)
                    assert outputs[name].dtype == dtype == saved.dtype
                    assert np.ascontiguousarray(outputs[name]).tobytes() == saved.tobytes(), (m["op"], m["case"])


def test_fp32_files_are_not_rounded_float64_results(trees):
    """Where float32 and float64 arithmetic round differently, the fp32 file shows it: it was computed in
    float32, not in float64 and cast."""
    differs = set()
    for directory, m in _manifests(trees["b2"]):
        for spec in m["expected"].values():
            fp64 = np.load(directory / spec["fp64"])
            fp32 = np.load(directory / spec["fp32"])
            assert fp32.dtype == np.float32 and fp64.dtype == np.float64
            if (fp32 != fp64.astype(np.float32)).any():
                differs.add(m["op"])
    assert differs == ROUNDING_OPS


def test_labels_are_int32(trees):
    t = np.load(trees["b2"] / "op02_softmax_ce" / "model_b2" / "t.npy")
    assert t.dtype == np.dtype("<i4") and t.shape == (2,)


# ---------------------------------------------------------------------------------------------------
# Determinism.


def test_redump_is_byte_identical(trees):
    files = _relative_files(trees["b2"])
    assert files == _relative_files(trees["b2_again"])
    match, mismatch, errors = filecmp.cmpfiles(trees["b2"], trees["b2_again"], files, shallow=False)
    assert (mismatch, errors) == ([], []) and len(match) == len(files)


def test_a_case_does_not_depend_on_the_other_cases_dumped(trees):
    """B = 2 alone and B = 2 with B = 3: the B = 2 cases and the batch-independent ones are identical."""
    files = _relative_files(trees["b2"])
    assert any(path.parts[0] in BATCH_INDEPENDENT for path in files)
    assert set(files) < set(_relative_files(trees["b2_b3"]))
    match, mismatch, errors = filecmp.cmpfiles(trees["b2"], trees["b2_b3"], files, shallow=False)
    assert (mismatch, errors) == ([], [])


def test_case_rng_depends_on_seed_and_name_only():
    draw = lambda *key: dump.case_rng(*key).standard_normal(4)  # noqa: E731
    assert np.array_equal(draw(0, "op01_relu_fwd", "relu1_b2"), draw(0, "op01_relu_fwd", "relu1_b2"))
    assert not np.array_equal(draw(0, "op01_relu_fwd", "relu1_b2"), draw(1, "op01_relu_fwd", "relu1_b2"))
    assert not np.array_equal(draw(0, "op01_relu_fwd", "relu1_b2"), draw(0, "op01_relu_bwd", "relu1_b2"))
    assert not np.array_equal(draw(0, "op01_relu_fwd", "relu1_b2"), draw(0, "op01_relu_fwd", "relu2_b2"))


def test_seed_is_recorded_and_changes_the_inputs(tmp_path):
    for seed in (0, 7):
        dump.dump(tmp_path / f"s{seed}", _small("op02_softmax_ce"), seed)
    case = Path("op02_softmax_ce", "model_b2")
    assert json.loads((tmp_path / "s7" / case / "manifest.json").read_text())["seed"] == 7
    assert (tmp_path / "s0" / case / "x.npy").read_bytes() != (tmp_path / "s7" / case / "x.npy").read_bytes()


# ---------------------------------------------------------------------------------------------------
# Adam's params through JSON.


def test_adam_params_are_exact_after_json(trees):
    libc = ctypes.CDLL(None)
    libc.strtof.restype, libc.strtof.argtypes = ctypes.c_float, [ctypes.c_char_p, ctypes.c_void_p]
    lr_t = case_spec.ADAM_LR * np.sqrt(1 - case_spec.ADAM_BETA2**case_spec.ADAM_STEP) / (
        1 - case_spec.ADAM_BETA1**case_spec.ADAM_STEP)
    adam = [(d, m) for d, m in _manifests(trees["b2"]) if m["op"] == "op01_adam"]
    assert len(adam) == len(case_spec.PARAM_SHAPES)
    for directory, m in adam:
        params = m["params"]
        assert params == case_spec.ADAM_PARAMS
        assert (params["beta1"], params["beta2"]) == (case_spec.ADAM_BETA1, case_spec.ADAM_BETA2)
        assert np.float32(params["lr_t"]) == np.float32(lr_t)
        text = (directory / "manifest.json").read_text(encoding="ascii")
        for name in ("lr_t", "one_minus_beta1", "one_minus_beta2"):
            value = params[name]
            assert float(np.float32(value)) == value  # a float32 value, so double -> float32 is exact
            token = re.search(rf'"{name}": ([^,\n}}]+)', text).group(1)
            direct = np.float32(libc.strtof(token.encode("ascii"), None))  # parsed straight to float32
            assert direct.view(np.uint32) == np.float32(value).view(np.uint32)
            if name in ADAM_BITS:
                assert int(np.float32(value).view(np.uint32)) == ADAM_BITS[name]


# ---------------------------------------------------------------------------------------------------
# The output directory.


def _state(root):
    """Everything under root, symbolic links not followed: {relative path: bytes, "dir" or link target}."""
    state = {}
    for directory, dirs, files in os.walk(root):
        for name in dirs + files:
            path = Path(directory, name)
            key = path.relative_to(root).as_posix()
            state[key] = (f"link to {os.readlink(path)}" if path.is_symlink()
                          else "dir" if path.is_dir() else path.read_bytes())
    return state


def test_previous_dump_is_replaced_without_stale_files(tmp_path):
    """A previous dump's cases that this run does not write (another batch size, another op) are gone."""
    out = tmp_path / "cases"
    dump.dump(out, {"op01_relu_fwd": collect_cases([2, 3])["op01_relu_fwd"], **_small("op02_softmax_ce")}, 0)
    assert len(list(out.glob("*/*/manifest.json"))) == 5
    dump.dump(out, _small("op01_relu_fwd"), 0)
    assert sorted(p.relative_to(out) for p in out.glob("*/*")) == [
        Path("op01_relu_fwd", case.name) for case in OPS["op01_relu_fwd"].cases(2)]
    assert _leftovers(out) == []


def test_empty_out_directory_is_filled(tmp_path):
    out = tmp_path / "cases"
    out.mkdir()
    dump.dump(out, _small("op01_relu_fwd"), 0)
    assert len(list(out.glob("*/*/manifest.json"))) == 2


def _plant(tmp_path, out, foreign):
    """Make out something the dump must not replace; return the path its error names."""
    case = out / "op01_relu_fwd" / "relu1_b2"
    if foreign == "lookalike":  # the reviewer's tree: <dir>/<dir>/manifest.json and a file of the user's
        (out / "proj" / "ext").mkdir(parents=True)
        (out / "proj" / "ext" / "manifest.json").write_text('{"op": "proj", "case": "ext"}\n')
        (out / "proj" / "ext" / "important.txt").write_text("not the dump's\n")
        return "proj"
    if foreign == "out_is_file":
        out.write_text("not a directory")
        return str(out)
    if foreign == "out_is_symlink":
        (tmp_path / "real").mkdir()
        out.symlink_to(tmp_path / "real")
        return str(out)
    dump.dump(out, _small("op01_relu_fwd"), 0)  # a previous dump, then one thing that is not the dump's
    if foreign == "top_level_file":
        (out / "README.txt").write_text("mine\n")
        return "README.txt"
    if foreign == "unknown_op":
        shutil.copytree(case, out / "op99_mine" / "relu1_b2")
        return "op99_mine"
    if foreign == "extra_file":
        (case / "notes.txt").write_text("mine\n")
        return "op01_relu_fwd/relu1_b2/notes.txt"
    if foreign == "extra_npy":  # an .npy file the manifest does not name, e.g. a saved runner output
        shutil.copy(case / "out.f32.npy", case / "my_run.npy")
        return "op01_relu_fwd/relu1_b2/my_run.npy"
    if foreign == "nested_dir":
        (case / "sub").mkdir()
        (case / "sub" / "x.npy").write_bytes(b"mine")
        return "op01_relu_fwd/relu1_b2/sub"
    if foreign == "manifest_disagrees":
        manifest = json.loads((case / "manifest.json").read_text())
        manifest["case"] = "relu2_b2"
        (case / "manifest.json").write_text(json.dumps(manifest))
        return "op01_relu_fwd/relu1_b2"
    if foreign == "manifest_not_json":
        (case / "manifest.json").write_text("not json\n")
        return "op01_relu_fwd/relu1_b2"
    if foreign == "no_manifest":
        (case / "manifest.json").unlink()
        return "op01_relu_fwd/relu1_b2"
    if foreign == "symlink_file":
        (tmp_path / "mine.npy").write_bytes(b"mine")
        (case / "x.npy").unlink()
        (case / "x.npy").symlink_to(tmp_path / "mine.npy")
        return "op01_relu_fwd/relu1_b2/x.npy"
    if foreign == "symlink_case":
        (tmp_path / "mine").mkdir()
        (out / "op01_relu_fwd" / "relu9_b2").symlink_to(tmp_path / "mine")
        return "op01_relu_fwd/relu9_b2"
    raise AssertionError(foreign)


@pytest.mark.parametrize("foreign", [
    "lookalike", "out_is_file", "out_is_symlink", "top_level_file", "unknown_op", "extra_file", "extra_npy",
    "nested_dir", "manifest_disagrees", "manifest_not_json", "no_manifest", "symlink_file", "symlink_case"])
def test_out_that_is_not_a_previous_dump_is_refused_and_left_alone(tmp_path, foreign, capsys):
    """The dump deletes nothing it did not write: anything else in --out stops it, naming the path."""
    out = tmp_path / "o4"
    named = _plant(tmp_path, out, foreign)
    before = _state(tmp_path)
    assert dump.main(_argv([2], out)) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and err.startswith("ref.dump: error: --out") and named in err
    assert _state(tmp_path) == before


def _broken(op, make_output):
    """OPS[op] with a reference whose outputs pass through make_output(name, array, inputs)."""
    original = OPS[op].reference

    def reference(inputs, case):
        return {name: make_output(name, array, inputs) for name, array in original(inputs, case).items()}

    return dataclasses.replace(OPS[op], reference=reference)


def _nan(name, array, inputs):
    array = array.copy()
    array.flat[0] = np.nan
    return array


@pytest.mark.parametrize("existing", [False, True])
def test_failure_midway_leaves_out_as_it_was(tmp_path, monkeypatch, existing):
    out = tmp_path / "cases"
    if existing:
        dump.dump(out, _small("op01_relu_fwd", "op02_softmax_ce"), 0)
        before = _snapshot(out)
    # The second op's reference returns a NaN: the first op's cases are already written by then.
    monkeypatch.setitem(dump.OPS, "op02_softmax_ce", _broken("op02_softmax_ce", _nan))
    with pytest.raises(dump.DumpError, match="NaN or Inf"):
        dump.dump(out, _small("op01_relu_fwd", "op02_softmax_ce"), 3)
    if existing:
        assert _snapshot(out) == before
    else:
        assert not out.exists()
    assert _leftovers(out) == []


def _marked_staging(parent, name):
    """A staging directory as a killed run leaves it: with the dump's marker."""
    staging = parent / name
    staging.mkdir()
    (staging / dump.STAGING_MARKER).write_text("A staging directory of ref.dump; see Leftovers in ref/dump.py.\n")
    return staging


def test_leftover_staging_directories_are_removed_if_they_are_the_dumps(tmp_path, capsys):
    out = tmp_path / "cases"
    dump.dump(tmp_path / "earlier", _small("op01_relu_fwd"), 0)
    (tmp_path / "earlier").rename(tmp_path / ".cases.old-def456")  # killed between the two renames
    half = _marked_staging(tmp_path, ".cases.partial-abc123") / "op01_relu_fwd" / "relu1_b2"
    half.mkdir(parents=True)
    (half / "x.npy").write_bytes(b"half written")  # killed while writing the case's files
    unwritten = _marked_staging(tmp_path, ".cases.partial-abc124") / "op01_relu_bwd" / "relu2_b2"
    unwritten.mkdir(parents=True)
    for name in ("x.npy", "dout.npy", "dx.f64.npy", "dx.f32.npy"):
        (unwritten / name).write_bytes(b"\x93NUMPY")
    (unwritten / "manifest.json").touch()  # killed between creating the manifest and writing it
    empty = _marked_staging(tmp_path, ".cases.partial-abc125") / "op05_im2col" / "model_b2"
    empty.mkdir(parents=True)  # killed right after the case directory was made
    (tmp_path / ".other.partial-1").mkdir()  # another --out's: not looked at
    dump.dump(out, _small("op01_relu_fwd"), 0)
    assert sorted(p.name for p in tmp_path.iterdir()) == [".other.partial-1", "cases"]
    printed = capsys.readouterr().out
    assert all(f"removed .cases.{n}, left by an interrupted dump" in printed
               for n in ("old-def456", "partial-abc123", "partial-abc124", "partial-abc125"))


def _plant_leftover(tmp_path, kind):
    """A directory next to --out that looks like a leftover but holds something the dump cannot show it
    wrote; return (its name, the path of the file at stake relative to it)."""
    if kind == "unparsable_manifest":  # the reviewer's: someone's manifest.json in an unmarked directory
        case = tmp_path / ".cases.partial-ccc" / "op00_saxpy" / "n1x"
        case.mkdir(parents=True)
        (case / "manifest.json").write_text("precious")
        return ".cases.partial-ccc", "op00_saxpy/n1x/manifest.json"
    if kind == "unparsable_manifest_marked":  # even with the marker: not empty, so not provably the dump's
        case = _marked_staging(tmp_path, ".cases.partial-ccd") / "op00_saxpy" / "n1x"
        case.mkdir(parents=True)
        (case / "manifest.json").write_text("precious")
        return ".cases.partial-ccd", "op00_saxpy/n1x/manifest.json"
    if kind == "npy_without_manifest_in_old":  # the reviewer's: someone's .npy in a would-be old --out
        case = tmp_path / ".cases.old-ddd" / "op00_saxpy" / "n1x"
        case.mkdir(parents=True)
        (case / "user.npy").write_bytes(b"precious")
        return ".cases.old-ddd", "op00_saxpy/n1x/user.npy"
    if kind == "npy_without_manifest_unmarked":
        case = tmp_path / ".cases.partial-eee" / "op01_relu_fwd" / "relu1_b2"
        case.mkdir(parents=True)
        (case / "x.npy").write_bytes(b"precious")
        return ".cases.partial-eee", "op01_relu_fwd/relu1_b2/x.npy"
    if kind == "unnamed_npy_marked":  # marked, half-written case: but user.npy is no file of the case
        case = _marked_staging(tmp_path, ".cases.partial-fff") / "op01_relu_fwd" / "relu1_b2"
        case.mkdir(parents=True)
        (case / "x.npy").write_bytes(b"half written")
        (case / "user.npy").write_bytes(b"precious")
        return ".cases.partial-fff", "op01_relu_fwd/relu1_b2/user.npy"
    if kind == "not_a_spec_case_marked":
        case = _marked_staging(tmp_path, ".cases.partial-ggg") / "op01_relu_fwd" / "mine"
        case.mkdir(parents=True)
        (case / "x.npy").write_bytes(b"precious")
        return ".cases.partial-ggg", "op01_relu_fwd/mine/x.npy"
    if kind == "file_in_op_dir":
        op = tmp_path / ".cases.partial-zzz999" / "op01_relu_fwd"
        op.mkdir(parents=True)
        (op / "important.txt").write_text("precious")
        return ".cases.partial-zzz999", "op01_relu_fwd/important.txt"
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["unparsable_manifest", "unparsable_manifest_marked",
                                  "npy_without_manifest_in_old", "npy_without_manifest_unmarked",
                                  "unnamed_npy_marked", "not_a_spec_case_marked", "file_in_op_dir"])
def test_leftover_that_is_not_provably_the_dumps_is_left_in_place(tmp_path, capsys, kind):
    """The dump deletes nothing it cannot show it wrote, next to --out as in it."""
    name, at_stake = _plant_leftover(tmp_path, kind)
    before = _state(tmp_path / name)
    dump.dump(tmp_path / "cases", _small("op01_relu_fwd"), 0)
    assert _state(tmp_path / name) == before
    assert (tmp_path / name / at_stake).read_bytes() == b"precious"
    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith(f"left {name} in place: ")]
    assert len(printed) == 1 and at_stake.rsplit("/", 1)[0] in printed[0]


def test_a_killed_dump_leaves_a_marked_staging_directory_that_the_next_dump_removes(tmp_path, capsys):
    """A real SIGKILL while the third case is written (its .npy files saved, its manifest not)."""
    code = (
        "import os, signal, sys\n"
        "from ref import dump\n"
        "from ref.case_spec import OPS\n"
        "dump.collect_cases = lambda b: {op: OPS[op].cases(2) for op in ('op01_relu_fwd', 'op01_relu_bwd')}\n"
        "text, calls = dump.manifest_text, []\n"
        "def kill_at_the_third(content):\n"
        "    calls.append(content)\n"
        "    if len(calls) == 3:\n"
        "        os.kill(os.getpid(), signal.SIGKILL)\n"
        "    return text(content)\n"
        "dump.manifest_text = kill_at_the_third\n"
        "dump.main(['--batch', '2', '--out', sys.argv[1]])\n")
    out = tmp_path / "cases"
    result = subprocess.run([sys.executable, "-c", code, str(out)], cwd=REPO_ROOT, capture_output=True)
    assert result.returncode == -9 and not out.exists()
    [leftover] = [p for p in tmp_path.iterdir() if p.name.startswith(".cases.partial-")]
    assert (leftover / dump.STAGING_MARKER).is_file()
    half = leftover / "op01_relu_bwd" / "relu1_b2"
    assert sorted(p.name for p in half.iterdir()) == ["dout.npy", "dx.f32.npy", "dx.f64.npy", "x.npy"]
    assert len(list(leftover.glob("*/*/manifest.json"))) == 2
    dump.dump(out, _small("op01_relu_fwd"), 0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cases"]
    assert f"removed {leftover.name}, left by an interrupted dump" in capsys.readouterr().out


@pytest.mark.parametrize("which", ["staging", "old"])
def test_an_interrupted_removal_leaves_a_directory_the_next_dump_still_removes(tmp_path, monkeypatch, which):
    """_remove_tree's order: wherever it stops, what is left is still provably the dump's."""
    source = tmp_path / "source"
    dump.dump(source, _small("op01_relu_fwd", "op02_softmax_ce"), 0)
    if which == "staging":
        (source / dump.STAGING_MARKER).write_text("marker\n")
    steps = len(list(source.rglob("*"))) + 1
    unlink, rmdir = Path.unlink, Path.rmdir
    for stop in range(steps):
        tree = tmp_path / f".cases.{'partial' if which == 'staging' else 'old'}-{stop}"
        shutil.copytree(source, tree)
        done = []

        def counted(original):
            def step(path, *args, **kwargs):
                if len(done) == stop:
                    raise KeyboardInterrupt
                done.append(path)
                return original(path, *args, **kwargs)
            return step

        monkeypatch.setattr(Path, "unlink", counted(unlink))
        monkeypatch.setattr(Path, "rmdir", counted(rmdir))
        with pytest.raises(KeyboardInterrupt):
            dump._remove_tree(tree)
        monkeypatch.setattr(Path, "unlink", unlink)
        monkeypatch.setattr(Path, "rmdir", rmdir)
        assert dump._foreign_entry(tree, leftover=True) is None, stop
        dump._remove_tree(tree)
        assert not tree.exists()


def test_staging_directories_next_to_cases_are_ignored_by_git():
    """A killed run's leftover next to the default --out must not make the tree dirty (.gitignore)."""
    names = [pattern.replace("*", "abc123") for pattern in dump._staging_names(REPO_ROOT / "cases")]
    assert names == [".cases.partial-abc123", ".cases.old-abc123"]
    result = subprocess.run(["git", "-C", str(REPO_ROOT), "check-ignore", "--", *names], capture_output=True,
                            text=True)
    assert result.returncode == 0 and result.stdout.split() == names


@pytest.mark.parametrize("fault, message", [
    (_nan, "NaN or Inf"),
    (lambda name, array, inputs: array * 0, "every element is 0"),
    (lambda name, array, inputs: array.astype(np.float64), "the fp32 run must give float32"),  # promotion
    (lambda name, array, inputs: array[:1], "shape"),
])
def test_bad_reference_outputs_stop_the_dump(tmp_path, monkeypatch, fault, message):
    monkeypatch.setitem(dump.OPS, "op04_gemm_nt", _broken("op04_gemm_nt", fault))
    with pytest.raises(dump.DumpError, match=message):
        dump.dump(tmp_path / "cases", _small("op04_gemm_nt"), 0)
    assert sorted(p.name for p in tmp_path.iterdir()) == []


@pytest.mark.parametrize("layout", ["fortran", "strided"])
def test_outputs_are_written_in_c_order(tmp_path, monkeypatch, layout):
    """A reference may return any memory order (ChannelBatchNorm returns a transposed view); the files are
    the same bytes as for a C-ordered result."""
    def reorder(name, array, inputs):
        if layout == "fortran":
            view = np.asfortranarray(array)
            assert view.flags.f_contiguous
        else:
            wide = np.zeros(array.shape[:-1] + (2 * array.shape[-1],), array.dtype)
            wide[..., ::2] = array
            view = wide[..., ::2]
            assert not view.flags.f_contiguous
        assert not view.flags.c_contiguous and np.array_equal(view, array)
        return view

    dump.dump(tmp_path / "plain", _small("op04_gemm_nt"), 0)
    monkeypatch.setitem(dump.OPS, "op04_gemm_nt", _broken("op04_gemm_nt", reorder))
    dump.dump(tmp_path / "reordered", _small("op04_gemm_nt"), 0)
    files = _relative_files(tmp_path / "plain")
    assert files == _relative_files(tmp_path / "reordered")
    match, mismatch, errors = filecmp.cmpfiles(tmp_path / "plain", tmp_path / "reordered", files, shallow=False)
    assert (mismatch, errors) == ([], [])


def test_save_refuses_arrays_not_in_c_order_or_of_another_dtype(tmp_path):
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    for bad in (np.asfortranarray(a), a.T, a[:, ::2], a.astype(np.float64)):
        with pytest.raises(dump.DumpError, match="C order"):
            dump._save(tmp_path / "a.npy", bad, np.dtype("<f4"))
    assert not (tmp_path / "a.npy").exists()


def _scribbling_relu_fwd(monkeypatch):
    def scribble(inputs, case):
        inputs["x"][...] = 0  # the inputs are read-only: ValueError
        return {"out": inputs["x"]}

    monkeypatch.setitem(dump.OPS, "op01_relu_fwd", dataclasses.replace(OPS["op01_relu_fwd"], reference=scribble))
    monkeypatch.setattr(dump, "collect_cases", lambda batches: _small("op01_relu_fwd", batch=batches[0]))


def test_any_failure_of_a_case_is_one_error_line_naming_it(tmp_path, monkeypatch, capsys):
    _scribbling_relu_fwd(monkeypatch)
    out = tmp_path / "cases"
    assert dump.main(_argv([2], out)) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert err.startswith("ref.dump: error: op01_relu_fwd/relu1_b2: ValueError: ") and "read-only" in err
    assert sorted(p.name for p in tmp_path.iterdir()) == []  # neither out nor a staging directory


def test_traceback_flag_raises_with_the_cause_chained(tmp_path, monkeypatch):
    _scribbling_relu_fwd(monkeypatch)
    with pytest.raises(dump.DumpError, match="op01_relu_fwd/relu1_b2") as raised:
        dump.main(_argv([2], tmp_path / "cases") + ["--traceback"])
    assert isinstance(raised.value.__cause__, ValueError)
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_out_inside_the_repository_must_be_ignored(capsys):
    target = REPO_ROOT / "ref" / "_dump_test_out"
    assert dump.main(_argv([1], target)) == 1
    assert "not ignored by git" in capsys.readouterr().err
    assert not target.exists()
    dump.check_out_outside_work_tree(REPO_ROOT / "cases")
    dump.check_out_outside_work_tree(REPO_ROOT / "out" / "not_created_by_this_test")
    with pytest.raises(dump.DumpError, match="repository root"):
        dump.check_out_outside_work_tree(REPO_ROOT)


# ---------------------------------------------------------------------------------------------------
# ref_commit and the BLAS record.


def _new_repo(tmp_path, monkeypatch):
    """An empty git repository (no commit) standing in for REPO_ROOT, with git isolated from the
    user's configuration; returns (repo, git) where git(*args) runs git there."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")
    repo = (tmp_path / "repo").resolve()
    repo.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True).stdout.strip()

    git("init", "-q")
    monkeypatch.setattr(dump, "REPO_ROOT", repo)
    return repo, git


@pytest.fixture
def scratch_repo(tmp_path, monkeypatch):
    """A git repository with one commit and cases/ ignored, standing in for REPO_ROOT."""
    repo, git = _new_repo(tmp_path, monkeypatch)
    (repo / ".gitignore").write_text("cases/\n")
    (repo / "tracked.txt").write_text("one\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    return repo, git


def test_ref_commit_without_a_commit_says_so(tmp_path, monkeypatch, capsys):
    repo, _ = _new_repo(tmp_path, monkeypatch)
    with pytest.raises(dump.DumpError, match="no commit yet"):
        dump.ref_commit()
    monkeypatch.setattr(dump, "collect_cases", lambda batches: _small("op01_relu_fwd"))
    assert dump.main(_argv([2], tmp_path / "cases")) == 1
    assert "no commit yet" in capsys.readouterr().err
    assert not (tmp_path / "cases").exists()


def test_outside_git_the_error_names_the_work_tree_first(tmp_path, monkeypatch, capsys):
    """--out inside the (non-git) repository directory: the work-tree check comes before check-ignore."""
    plain = (tmp_path / "plain").resolve()
    plain.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.resolve()))
    monkeypatch.setattr(dump, "REPO_ROOT", plain)
    monkeypatch.setattr(dump, "collect_cases", lambda batches: _small("op01_relu_fwd"))
    assert dump.main(_argv([2], plain / "cases")) == 1
    err = capsys.readouterr().err
    assert "plain/ is not a git work tree" in err and "check-ignore" not in err
    assert not (plain / "cases").exists()


def test_ref_commit_dirty_rule(scratch_repo):
    repo, git = scratch_repo
    head = git("rev-parse", "HEAD")
    assert dump.ref_commit() == head
    (repo / "cases" / "op" / "case").mkdir(parents=True)  # ignored: not dirty
    (repo / "cases" / "op" / "case" / "x.npy").write_bytes(b"x")
    assert dump.ref_commit() == head
    (repo / "new.txt").write_text("untracked\n")  # untracked, not ignored: dirty
    assert dump.ref_commit() == head + "-dirty"
    (repo / "new.txt").unlink()
    (repo / "tracked.txt").write_text("two\n")  # modified: dirty
    assert dump.ref_commit() == head + "-dirty"
    git("add", "tracked.txt")  # staged: still dirty
    assert dump.ref_commit() == head + "-dirty"
    git("reset", "-q", "--hard")
    assert dump.ref_commit() == head


def test_out_ignore_check_in_scratch_repo(scratch_repo, tmp_path):
    repo, _ = scratch_repo
    dump.check_out_outside_work_tree(repo / "cases")  # ignored, does not exist yet
    dump.check_out_outside_work_tree(tmp_path / "elsewhere")  # outside the repository
    with pytest.raises(dump.DumpError, match="not ignored by git"):
        dump.check_out_outside_work_tree(repo / "generated")


def test_ref_commit_outside_git_is_an_error(tmp_path, monkeypatch):
    plain = (tmp_path / "plain").resolve()
    plain.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.resolve()))
    monkeypatch.setattr(dump, "REPO_ROOT", plain)
    with pytest.raises(dump.DumpError, match="not a git work tree"):
        dump.ref_commit()


def test_ref_commit_in_another_repository_is_an_error(scratch_repo, monkeypatch):
    repo, _ = scratch_repo
    (repo / "sub").mkdir()
    monkeypatch.setattr(dump, "REPO_ROOT", repo / "sub")
    with pytest.raises(dump.DumpError, match="not the repository root"):
        dump.ref_commit()


def test_ref_commit_without_git_is_an_error(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(dump.DumpError, match="git is not installed"):
        dump.ref_commit()


def test_blas_record_is_one_thread_and_run_independent(monkeypatch):
    with threadpool_limits(limits=1, user_api="blas"):
        record = dump.blas_record()
    assert record and all(list(lib) == list(dump.BLAS_KEYS) for lib in record)
    assert "num_threads" not in json.dumps(record) and "/" not in json.dumps(record)
    fake = {"user_api": "blas", "internal_api": "openblas", "prefix": "libopenblas", "version": "0",
            "num_threads": 4, "filepath": "x"}
    monkeypatch.setattr(dump, "threadpool_info", lambda: [fake])
    with pytest.raises(dump.DumpError, match="4 threads"):
        dump.blas_record()
    monkeypatch.setattr(dump, "threadpool_info", lambda: [])
    with pytest.raises(dump.DumpError, match="no BLAS library"):
        dump.blas_record()


# ---------------------------------------------------------------------------------------------------
# Command line and imports.


@pytest.mark.parametrize("argv", [[], ["--batch", "0"], ["--batch", "2", "--seed", "-1"], ["--batch", "x"],
                                  ["--check", "cases", "--batch", "2"], ["--check", "cases", "--seed", "0"],
                                  ["--check"]])
def test_usage_errors_exit_2(argv, tmp_path):
    with pytest.raises(SystemExit) as raised:
        dump.main(argv + ["--out", str(tmp_path / "cases")])
    assert raised.value.code == 2
    assert not (tmp_path / "cases").exists()


def test_only_ref_dump_needs_threadpoolctl():
    code = ("import sys; sys.modules['threadpoolctl'] = None\n"
            "import ref.case_spec, ref.model, ref.dlfs.layers, ref.dlfs.optimizer, ref.dlfs.util\n"
            "try:\n    import ref.dump\nexcept ImportError as e:\n    print(e)\n")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True,
                            check=True)
    assert "ref.dump needs threadpoolctl" in result.stdout


# ---------------------------------------------------------------------------------------------------
# --check (ref/dump_check.py) and the float32 error bounds (ref/fp32_bounds.py).

VIOLATION = re.compile(r"(?P<where>\S+) \[(?P<rule>[a-z0-9-]+)\](?: (?P<subject>\S+))?: (?P<what>.+)")
EXACT_OPS = set(OPS) - ROUNDING_OPS  # every output of these is fp32 == float32(fp64) (ref/fp32_bounds.py)


def _check(tree, capsys):
    """Run `--check tree`; return (exit status, [(where, rule, subject)], stdout)."""
    status = dump.main(["--check", str(tree)])
    out = capsys.readouterr().out
    found = [(m["where"], m["rule"], m["subject"]) for line in out.splitlines()
             if (m := VIOLATION.fullmatch(line))]
    return status, found, out


def _table_rows(out, title):
    """The data rows of the Markdown table under "## title", as lists of cells."""
    block = out.split(f"## {title}\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in block[2:]]


@pytest.fixture
def linked_b2(trees, tmp_path):
    """A copy of the B = 2 dump made of hard links (no data copied). Corrupt it only by replacing,
    removing or adding files (_replace, _resave), never by writing into one: that would change the
    original as well."""
    copy = tmp_path / "cases"
    shutil.copytree(trees["b2"], copy, copy_function=os.link)
    return copy


def _replace(path, data):
    path.unlink()
    path.write_bytes(data)


def _resave(path, array):
    path.unlink()
    with open(path, "xb") as file:
        np.save(file, array, allow_pickle=False)


def _edit_manifest(case_dir, edit):
    manifest = json.loads((case_dir / "manifest.json").read_text(encoding="ascii"))
    edit(manifest)
    _replace(case_dir / "manifest.json", dump.manifest_text(manifest).encode("ascii"))


def _differences(original, copy):
    """Relative paths that differ between original and its hard-linked copy: present in one only, a
    symbolic link in one only, or a file whose bytes differ (a file still linked is the same file)."""
    def entries(root):
        return {path.relative_to(root).as_posix(): path for path in root.rglob("*")}

    a, b = entries(original), entries(copy)
    changed = set(a) ^ set(b)
    for rel in set(a) & set(b):
        if a[rel].is_symlink() != b[rel].is_symlink():
            changed.add(rel)
        elif a[rel].is_file() and not os.path.samefile(a[rel], b[rel]):
            if a[rel].read_bytes() != b[rel].read_bytes():
                changed.add(rel)
    return changed


def _output_bound(tree, op, case, name):
    """(fp64, fp32, bound) of one expected output, the bound computed as --check computes it."""
    directory = tree / op / case
    m = json.loads((directory / "manifest.json").read_text(encoding="ascii"))
    inputs = {n: np.load(directory / s["file"]) for n, s in m["inputs"].items()}
    inputs = {n: a.astype(np.float64) if a.dtype == np.float32 else a for n, a in inputs.items()}
    fp64 = {n: np.load(directory / s["fp64"]) for n, s in m["expected"].items()}
    with threadpool_limits(limits=1, user_api="blas"):
        bound = fp32_bounds.bounds(op, inputs, m["params"], fp64)[name]
    return fp64[name], np.load(directory / m["expected"][name]["fp32"]), bound


def _move_one_element(tree, op, case, name, times):
    """Move element 0 of the fp32 file to fp64 + times * bound (rounded to float32); return the new
    distance from fp64 and the bound there."""
    fp64, fp32, bound = _output_bound(tree, op, case, name)
    moved = fp32.copy()
    moved.flat[0] = np.float32(fp64.flat[0] + times * bound.flat[0])
    assert moved.flat[0] != fp32.flat[0]
    _resave(tree / op / case / f"{name}.f32.npy", moved)
    return abs(float(moved.flat[0]) - fp64.flat[0]), bound.flat[0]


class _Unpickled:
    """Pickles to os.mkdir(path): unpickling it creates the directory path."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return os.mkdir, (self.path,)


def _set(path, index, value, dtype=None):
    """Replace the .npy file path by its array with array[index] = value (and as dtype, if given)."""
    array = np.load(path)
    array[index] = value
    _resave(path, array if dtype is None else array.astype(dtype))


def _corrupt(tree, kind):
    """Corrupt the linked copy tree; return (where, rule, subject) of the violation it must cause and the
    other (where, subject) pairs that may be reported with it (the same corruption breaking more rules)."""
    relu1, relu2 = tree / "op01_relu_fwd" / "relu1_b2", tree / "op01_relu_fwd" / "relu2_b2"
    if kind == "file_deleted":
        (tree / "op04_gemm_nt" / "affine1_b2" / "dx.f32.npy").unlink()
        return ("op04_gemm_nt/affine1_b2", "missing-file", "dx.f32.npy"), set()
    if kind == "extra_file":
        (relu1 / "notes.txt").write_text("mine\n")
        return ("op01_relu_fwd/relu1_b2", "extra-file", "notes.txt"), set()
    if kind == "npy_shape_not_manifest":
        _resave(relu1 / "out.f32.npy", np.load(relu1 / "out.f32.npy").reshape(2, 30, 576))
        return ("op01_relu_fwd/relu1_b2", "shape", "out.f32.npy"), set()
    if kind == "dtype_changed":
        path = tree / "op01_relu_bwd" / "relu1_b2" / "dx.f32.npy"
        _resave(path, np.load(path).astype(np.float64))
        return ("op01_relu_bwd/relu1_b2", "dtype", "dx.f32.npy"), set()
    if kind == "fortran_order":
        array = np.asfortranarray(np.load(relu2 / "out.f64.npy"))
        assert array.flags.f_contiguous and not array.flags.c_contiguous
        _resave(relu2 / "out.f64.npy", array)
        return ("op01_relu_fwd/relu2_b2", "fortran-order", "out.f64.npy"), set()
    if kind == "nan_in_expected":
        path = tree / "op03_bn_fwd" / "model_b2" / "out.f64.npy"
        array = np.load(path)
        array[1, 2, 3, 4] = np.nan
        _resave(path, array)
        return ("op03_bn_fwd/model_b2", "finite", "out.f64.npy"), set()
    if kind == "all_zero_expected":  # the fp32 file then also leaves its bound
        path = tree / "op04_gemm_tn" / "conv1_b2" / "dW.f32.npy"
        _resave(path, np.zeros_like(np.load(path)))
        return ("op04_gemm_tn/conv1_b2", "all-zero", "dW.f32.npy"), set()
    if kind == "in_place_equal_to_input":  # p's fp32 file is the input p: also far from fp64
        case = tree / "op01_adam" / "b1"
        _replace(case / "p.f32.npy", (case / "p.npy").read_bytes())
        return ("op01_adam/b1", "in-place-unchanged", "p.f32.npy"), set()
    if kind == "manifest_key_missing":
        _edit_manifest(tree / "op02_softmax_ce" / "model_b2", lambda m: m.pop("layout"))
        return ("op02_softmax_ce/model_b2", "manifest-keys", "manifest.json"), set()
    if kind == "manifest_disagrees_with_spec":
        _edit_manifest(tree / "op05_im2col" / "model_b2", lambda m: m["params"].update(stride=2))
        return ("op05_im2col/model_b2", "spec", "params"), set()
    if kind == "fp32_beyond_its_bound":
        distance, bound = _move_one_element(tree, "op04_gemm_nt", "affine1_b2", "dx", 3)
        assert distance > bound  # premise: beyond the bound after rounding to float32
        return ("op04_gemm_nt/affine1_b2", "fp32-bound", "dx.f32.npy"), set()
    if kind == "case_missing":
        shutil.rmtree(tree / "op03_bias_grad" / "affine2_b2")
        return ("op03_bias_grad/affine2_b2", "missing-case", None), set()
    if kind == "unknown_case_name":  # its manifest still names relu1_b2
        shutil.copytree(relu1, relu1.with_name("relu7_b2"), copy_function=os.link)
        return ("op01_relu_fwd/relu7_b2", "unknown-case", None), {("op01_relu_fwd/relu7_b2", "manifest.json")}
    if kind == "unknown_op":  # no spec and no error model; its manifest names op01_relu_fwd
        shutil.copytree(relu1, tree / "op99_mine" / "relu1_b2", copy_function=os.link)
        return ("op99_mine/relu1_b2", "unknown-case", None), {("op99_mine/relu1_b2", "manifest.json")}
    if kind == "npy_truncated":
        path = tree / "op01_relu_bwd" / "relu2_b2" / "dout.npy"
        _replace(path, path.read_bytes()[:-4])
        return ("op01_relu_bwd/relu2_b2", "npy", "dout.npy"), set()
    if kind == "symbolic_link":  # to the original file, outside the checked tree: not followed
        target = (relu1 / "x.npy").resolve()
        (relu1 / "x.npy").unlink()
        (relu1 / "x.npy").symlink_to(target)
        return ("op01_relu_fwd/relu1_b2", "tree", "x.npy"), set()
    if kind == "big_endian":  # the same values, stored big-endian
        _resave(relu2 / "out.f32.npy", np.load(relu2 / "out.f32.npy").astype(">f4"))
        return ("op01_relu_fwd/relu2_b2", "dtype", "out.f32.npy"), set()
    if kind == "pickled_object":  # loading it would run os.mkdir: the check must reject it unloaded
        array = np.empty((2, 30, 24, 24), dtype=object)
        array[0, 0, 0, 0] = _Unpickled(tree.parent / "unpickled")
        (relu1 / "out.f32.npy").unlink()
        with open(relu1 / "out.f32.npy", "xb") as file:
            np.save(file, array, allow_pickle=True)
        return ("op01_relu_fwd/relu1_b2", "npy", "out.f32.npy"), set()
    if kind == "nan_in_fp32":
        _set(tree / "op04_gemm_nt" / "affine2_b2" / "dx.f32.npy", (1, 7), np.nan)
        return ("op04_gemm_nt/affine2_b2", "finite", "dx.f32.npy"), set()
    if kind == "nan_in_input":
        _set(tree / "op04_gemm_tn" / "affine1_b2" / "x.npy", (0, 3), np.nan)
        return ("op04_gemm_tn/affine1_b2", "finite", "x.npy"), set()
    if kind == "int64_labels":
        path = tree / "op02_softmax_ce" / "model_b2" / "t.npy"
        _resave(path, np.load(path).astype(np.int64))
        return ("op02_softmax_ce/model_b2", "dtype", "t.npy"), set()
    if kind == "empty_unknown_op_dir":
        (tree / "op99_empty").mkdir()
        return ("op99_empty", "tree", None), set()
    if kind == "emptied_op_dir":  # its two cases are then missing too
        for case in ("relu1_b2", "relu2_b2"):
            shutil.rmtree(tree / "op01_relu_fwd" / case)
        missing = {("op01_relu_fwd/relu1_b2", None), ("op01_relu_fwd/relu2_b2", None)}
        return ("op01_relu_fwd", "tree", None), missing
    if kind == "in_place_shape":  # Adam's expected p made (30, 1), files and manifest alike: also not the spec
        case = tree / "op01_adam" / "b1"
        for tag in ("f64", "f32"):
            _resave(case / f"p.{tag}.npy", np.load(case / f"p.{tag}.npy").reshape(30, 1))
        _edit_manifest(case, lambda m: m["expected"]["p"].update(shape=[30, 1]))
        return ("op01_adam/b1", "in-place-shape", "p"), set()
    raise AssertionError(kind)


def _summary(found, case_directories):
    count = len(found)
    return (f"{count} violation{'s' * (count != 1)}; {case_directories} case "
            f"director{'ies' if case_directories != 1 else 'y'} checked")


def _case_directories(tree):
    return sum(1 for op in tree.iterdir() if op.is_dir() and not op.is_symlink()
               for case in op.iterdir() if case.is_dir() and not case.is_symlink())


@pytest.mark.parametrize("kind", [
    "file_deleted", "extra_file", "npy_shape_not_manifest", "dtype_changed", "fortran_order",
    "nan_in_expected", "all_zero_expected", "in_place_equal_to_input", "manifest_key_missing",
    "manifest_disagrees_with_spec", "fp32_beyond_its_bound", "case_missing", "unknown_case_name",
    "unknown_op", "npy_truncated", "symbolic_link", "big_endian", "pickled_object", "nan_in_fp32",
    "nan_in_input", "int64_labels", "empty_unknown_op_dir", "emptied_op_dir", "in_place_shape"])
def test_check_fails_on_a_corrupted_copy_with_the_rule_case_and_file(trees, linked_b2, capsys, kind):
    expected, also = _corrupt(linked_b2, kind)
    changed = _differences(trees["b2"], linked_b2)
    assert changed  # premise: the copy is not the dump any more
    for rel in changed:  # and the original is untouched (an independent dump of the same cases)
        if (trees["b2"] / rel).is_file():
            assert filecmp.cmp(trees["b2"] / rel, trees["b2_again"] / rel, shallow=False)
    status, found, out = _check(linked_b2, capsys)
    assert status == 1
    assert expected in found, out
    where, _, subject = expected
    assert {(w, s) for w, _, s in found} <= {(where, subject), (where, None)} | also, found
    assert out.rstrip().endswith(_summary(found, _case_directories(linked_b2)))
    assert not (linked_b2.parent / "unpickled").exists()  # nothing was unpickled


@pytest.mark.parametrize("state", ["empty", "missing", "a file"])
def test_check_fails_on_an_empty_or_missing_directory(tmp_path, capsys, state):
    target = tmp_path / "cases"
    if state == "empty":
        target.mkdir()
    elif state == "a file":
        target.write_text("not a dump\n")
    status, found, out = _check(target, capsys)
    assert (status, found) == (1, [(str(target), "empty", None)])
    assert out.rstrip().endswith(_summary(found, 0))
    assert _table_rows(out, "fp32 against fp64") == [] and _table_rows(out, "Inputs and outputs per op") == []


def test_check_passes_on_a_dump_and_prints_both_tables(trees, capsys):
    for name, batches in (("b2", [2]), ("b2_b3", [2, 3])):
        before = _state(trees[name])
        status, found, out = _check(trees[name], capsys)
        assert (status, found) == (0, []), out
        assert _state(trees[name]) == before  # --check writes nothing
        cases = collect_cases(batches)
        count = sum(len(op_cases) for op_cases in cases.values())
        assert out.rstrip().endswith(f"no violation; {count} case directories checked")
        rows = _table_rows(out, "fp32 against fp64")
        assert [(row[0], row[1]) for row in rows] == [
            (op, output) for op, op_cases in cases.items() for output in op_cases[0].expected]
        assert all(int(row[2].split()[0]) == len(cases[row[0]]) for row in rows)
        assert {row[0] for row in rows if row[5] == "exact"} == EXACT_OPS
        assert all(float(row[6]) <= 1 for row in rows if row[5] != "exact")
        interface = _table_rows(out, "Inputs and outputs per op")
        assert [row[0] for row in interface] == list(OPS)
        assert [row[4] for row in interface if row[4] != "-"] == ["y", "p, m, v"]  # Q12 (a)


def test_check_allows_one_element_moved_within_its_bound(linked_b2, capsys):
    """The check enforces the bound, not something stricter: an fp32 element moved to half its bound
    passes (the counterpart of fp32_beyond_its_bound)."""
    distance, bound = _move_one_element(linked_b2, "op04_gemm_nt", "affine1_b2", "dx", 0.5)
    assert 0 < distance <= bound
    status, found, _ = _check(linked_b2, capsys)
    assert (status, found) == (0, [])


def test_check_fails_on_every_output_scaled_by_1_plus_1e_minus_3(trees, linked_b2, capsys):
    """Each fp32 file multiplied by 1 + 1e-3 leaves its bound (or, for an exact output, float32(fp64)):
    the bounds are tighter than 1e-3 everywhere at B = 2 (the real sizes: the table's "detects" column)."""
    scaled = set()
    for directory, m in _manifests(linked_b2):
        for spec in m["expected"].values():
            path = directory / spec["fp32"]
            _resave(path, (np.load(path).astype(np.float64) * (1 + 1e-3)).astype(np.float32))
            scaled.add((f"{m['op']}/{m['case']}", spec["fp32"]))
    assert _differences(trees["b2"], linked_b2) == {f"{where}/{file}" for where, file in scaled}
    status, found, _ = _check(linked_b2, capsys)
    assert status == 1
    assert {(w, s) for w, _, s in found} == scaled
    for where, rule, _ in found:
        exact = where.split("/")[0] in EXACT_OPS or where.startswith("op05_col2im/pool1")
        assert rule == ("fp32-exact" if exact else "fp32-bound"), where


def test_check_cannot_tell_a_cast_fp32_file_from_a_float32_run(trees, linked_b2, capsys):
    """A limit of the check (ref/fp32_bounds.py): fp64 rounded to float32 is within every bound and is the
    exact outputs' required value, so a cast fp32 file passes. Only the table's last column shows it,
    and test_fp32_files_are_not_rounded_float64_results tells the dump's files from such a cast."""
    for directory, m in _manifests(linked_b2):
        for spec in m["expected"].values():
            if m["op"] in ROUNDING_OPS:
                _resave(directory / spec["fp32"], np.load(directory / spec["fp64"]).astype(np.float32))
    assert {rel.split("/")[0] for rel in _differences(trees["b2"], linked_b2)} == ROUNDING_OPS
    status, found, out = _check(linked_b2, capsys)
    assert (status, found) == (0, [])
    assert {row[-1] for row in _table_rows(out, "fp32 against fp64")} == {"0 %"}


def test_every_op_has_an_error_model():
    """A new op in ref/case_spec.py needs a model in ref/fp32_bounds.py, or --check fails on it."""
    assert list(fp32_bounds.MODELS) == list(OPS)


def _pairwise_rows(array):
    """Sum over axis 0 with NumPy's pairwise summation (along a contiguous axis)."""
    return np.ascontiguousarray(np.moveaxis(array, 0, -1)).sum(axis=-1)


def _reversed_rows(array):
    return array[::-1].sum(axis=0)


@pytest.mark.parametrize("order", [_pairwise_rows, _reversed_rows], ids=["pairwise", "reversed"])
def test_bounds_hold_for_other_summation_orders(trees, order):
    """The bounds do not rely on the reference's own order of additions (ref/fp32_bounds.py): float32
    evaluations that add in another order stay within them, and differ from the dumped fp32 files."""
    tree = trees["b2"]
    results = {}
    dout = np.load(tree / "op03_bias_grad" / "conv1_b2" / "dout.npy")
    results["op03_bias_grad", "conv1_b2", "db"] = order(dout)
    x, d = (np.load(tree / "op04_gemm_tn" / "conv1_b2" / f"{n}.npy") for n in ("x", "dout"))
    results["op04_gemm_tn", "conv1_b2", "dW"] = order(x[:, :, None] * d[:, None, :])
    bn = tree / "op03_bn_bwd" / "model_b2"
    x, gamma, dout = (np.load(bn / f"{n}.npy") for n in ("x", "gamma", "dout"))
    X, D = (a.transpose(0, 2, 3, 1).reshape(-1, a.shape[1]) for a in (x, dout))
    n = np.float32(X.shape[0])
    xc = X - order(X) / n
    std = np.sqrt(order(xc**2) / n + np.float32(10e-7))
    xn = xc / std
    dxc = gamma * D / std
    dvar = np.float32(0.5) * -order(gamma * D * xc / (std * std)) / std
    dxc = dxc + np.float32(2.0 / X.shape[0]) * xc * dvar
    dx = dxc - order(dxc) / n
    results["op03_bn_bwd", "model_b2", "dx"] = dx.reshape(x.shape[0], *x.shape[2:], -1).transpose(0, 3, 1, 2)
    results["op03_bn_bwd", "model_b2", "dgamma"] = order(xn * D)
    results["op03_bn_bwd", "model_b2", "dbeta"] = order(D)
    for (op, case, name), value in results.items():
        fp64, fp32, bound = _output_bound(tree, op, case, name)
        assert value.dtype == np.float32 and value.shape == fp64.shape
        assert not np.array_equal(value, fp32), (op, name)  # another order: other roundings
        assert (np.abs(value.astype(np.float64) - fp64) <= bound).all(), (op, name)


@pytest.mark.parametrize("name, low, high", [("exp", 10.0, 10.01), ("exp", 1e-3, 1.001e-3),
                                             ("log", 0.999, 1.001), ("log", 1e-7, 1.01e-7)])
def test_exp_and_log_errors_are_within_their_provisional_factors(name, low, high):
    """A slice of `python -m ref.fp32_bounds`'s measurement (every float32 of the range), the basis of
    PROVISIONAL "exp" and "log"; the full ranges take about half a minute."""
    in_u, in_ulp, count = fp32_bounds.max_error(name, low, high)
    assert count > 1000
    assert 0 < in_u <= fp32_bounds.PROVISIONAL[name] and in_ulp < in_u


def test_provisional_values_are_the_reported_ones():
    """Changing a PROVISIONAL value (CONTEXT §1.2) must be a deliberate edit here as well, and reported."""
    assert fp32_bounds.PROVISIONAL == {"lambda": 8.0, "exp": 6.0, "log": 8.0, "slack": 1.001}


# The bound, worked out again here from its definition (ref/fp32_bounds.py) for one element of each kind
# of model, with these values written out: a change of the model or of PROVISIONAL that loosens or
# tightens the bound by a factor of 1.5 or more makes test_bounds_are_as_tight_as_stated fail.
U, LAMBDA, SLACK = 2.0**-24, 8.0, 1.001


def _case_arrays(tree, op, case):
    directory = tree / op / case
    m = json.loads((directory / "manifest.json").read_text(encoding="ascii"))
    inputs = {n: np.load(directory / s["file"]) for n, s in m["inputs"].items()}
    inputs = {n: a.astype(np.float64) if a.dtype == np.float32 else a for n, a in inputs.items()}
    return inputs, {n: np.load(directory / s["fp64"]) for n, s in m["expected"].items()}, m["params"]


def _sum_bound(terms, axis=0, rounded=False):
    """A sum of K terms along axis: min(worst case, lambda * sqrt(index-order partial sums squared +
    K (or K + 1 for rounded products) * terms squared)), divided by u."""
    k = terms.shape[axis]
    worst = (k - 1 + rounded) * np.abs(terms).sum(axis)
    squares = (np.cumsum(terms, axis) ** 2).sum(axis) + (k + rounded) * (terms**2).sum(axis)
    return np.minimum(worst, LAMBDA * np.sqrt(squares))


def _independent_bound(tree, kind):
    """(op, case, output, the bound worked out here for every element) for one kind of model."""
    if kind == "elementwise, worst case (saxpy)":
        inputs, fp64, params = _case_arrays(tree, "op00_saxpy", "n1x")
        bound = np.abs(params["a"] * inputs["x"]) + np.abs(fp64["y"])  # two roundings; a = 2.5 is exact
        return "op00_saxpy", "n1x", "y", SLACK * U * bound
    if kind == "elementwise with scalars (Adam m)":
        inputs, fp64, params = _case_arrays(tree, "op01_adam", "W2")
        d = inputs["g"] - inputs["m"]
        c1, c1_64 = params["one_minus_beta1"], 1 - params["beta1"]
        bound = c1 * np.abs(d) + np.abs(c1_64 * d) + np.abs(fp64["m"])  # g - m, c1 * (.), m + (.)
        return "op01_adam", "W2", "m", SLACK * (U * bound + abs(c1 - c1_64) * np.abs(d))
    if kind == "softmax (exp, short sums)":
        inputs, fp64, _ = _case_arrays(tree, "op02_softmax_ce", "model_b2")
        x, t = inputs["x"], inputs["t"].astype(int)
        xs = x - x.max(1, keepdims=True)
        e = np.exp(xs)
        s = e.sum(1, keepdims=True)
        y = e / s
        bound_e = e * (np.abs(xs) + 6.0)  # the rounding of xs carried through exp, and exp's own error
        bound_s = _sum_bound(e, axis=1)[:, None] + bound_e.sum(1, keepdims=True)
        bound_y = y + bound_e / s + y * bound_s / s
        onehot = np.eye(10)[t]
        bound = bound_y / 2 + onehot * np.abs(y - 1) / 2 + np.abs(fp64["dx"])
        return "op02_softmax_ce", "model_b2", "dx", SLACK * U * bound
    if kind == "sum of rows (bias_grad)":
        inputs, _, _ = _case_arrays(tree, "op03_bias_grad", "conv1_b2")
        return "op03_bias_grad", "conv1_b2", "db", SLACK * U * _sum_bound(inputs["dout"])
    if kind == "GEMM (gemm_nt)":
        inputs, _, _ = _case_arrays(tree, "op04_gemm_nt", "affine1_b2")
        terms = inputs["dout"][:, None, :] * inputs["W"][None, :, :]  # (B, 4320, K = 100)
        return "op04_gemm_nt", "affine1_b2", "dx", SLACK * U * _sum_bound(terms, axis=2, rounded=True)
    if kind == "col2im with overlap (conv1)":
        inputs, fp64, _ = _case_arrays(tree, "op05_col2im", "conv1_b2")
        col = inputs["dcol"].reshape(2, 24, 24, 5, 5)  # (n, out row, out column, filter row, filter column)
        partial, squares = np.zeros((2, 28, 28)), np.zeros((2, 28, 28))
        count, total = np.zeros((2, 28, 28)), np.zeros((2, 28, 28))
        for fy in range(5):  # the book's loop order: filter row, then filter column
            for fx in range(5):
                partial[:, fy:fy + 24, fx:fx + 24] += col[:, :, :, fy, fx]
                squares[:, fy:fy + 24, fx:fx + 24] += partial[:, fy:fy + 24, fx:fx + 24] ** 2
                total[:, fy:fy + 24, fx:fx + 24] += np.abs(col[:, :, :, fy, fx])
                count[:, fy:fy + 24, fx:fx + 24] += 1
        bound = np.minimum((count - 1) * total, LAMBDA * np.sqrt(squares))[:, None]
        return "op05_col2im", "conv1_b2", "dx", SLACK * U * bound
    if kind in ("BatchNorm out (large |mean| channel)", "BatchNorm dgamma (large |mean| channel)"):
        # Only the dominant term, the error of the float32 mean in the channels with large |mean| / std:
        # out by |gamma| / std, dgamma by |dbeta| / std times it (ref/fp32_bounds.py, _BatchStats).
        op = "op03_bn_fwd" if "out" in kind else "op03_bn_bwd"
        inputs, fp64, _ = _case_arrays(tree, op, "model_b2")
        rows = inputs["x"].transpose(0, 2, 3, 1).reshape(-1, 30)
        n = rows.shape[0]
        mean_error = U * (_sum_bound(rows) / n + np.abs(rows.mean(0)))
        std = np.sqrt(rows.var(0) + 1e-6)
        large = np.abs(rows.mean(0)) / rows.std(0) > 50
        if op == "op03_bn_fwd":
            per_channel = np.where(large, np.abs(inputs["gamma"]) / std * mean_error, np.nan)
            per_element = np.broadcast_to(per_channel[None, :, None, None], fp64["out"].shape)
            return op, "model_b2", "out", SLACK * per_element
        dbeta = inputs["dout"].transpose(0, 2, 3, 1).reshape(-1, 30).sum(0)
        return op, "model_b2", "dgamma", SLACK * np.where(large, np.abs(dbeta) / std * mean_error, np.nan)
    raise AssertionError(kind)


BOUND_KINDS = ["elementwise, worst case (saxpy)", "elementwise with scalars (Adam m)", "softmax (exp, short sums)",
               "sum of rows (bias_grad)", "GEMM (gemm_nt)", "col2im with overlap (conv1)",
               "BatchNorm out (large |mean| channel)", "BatchNorm dgamma (large |mean| channel)"]


def _inject(tree, kind, times):
    """Move the element of the kind's output whose bound spans the most ULPs to fp64 + times * the
    independent bound; return ((op/case, fp32 file), the module's bound / the independent bound there)."""
    op, case, name, independent = _independent_bound(tree, kind)
    fp64, fp32, bound = _output_bound(tree, op, case, name)
    spans = np.where(np.isnan(independent), -1, independent / np.spacing(np.abs(fp64).astype(np.float32)))
    index = np.unravel_index(int(np.argmax(spans)), spans.shape)
    assert spans[index] >= 8  # rounding to float32 moves the injected value by at most 1/16 of the bound
    moved = fp32.copy()
    moved[index] = np.float32(fp64[index] + times * independent[index])
    _resave(tree / op / case / f"{name}.f32.npy", moved)
    return (f"{op}/{case}", f"{name}.f32.npy"), bound[index] / independent[index]


def test_bounds_are_as_tight_as_stated(trees, tmp_path, capsys):
    """One element of each kind of model moved to 1.5 times the bound worked out here fails --check, and
    to 0.5 times passes: a bound looser or tighter by a factor of 1.5 (a changed model, lambda or slack)
    fails this test. The module's bound must also equal the one here (the BatchNorm ones: its dominant
    term, within 5 %)."""
    copies = {}
    for times in (1.5, 0.5):
        copies[times] = tmp_path / f"times_{times}"
        shutil.copytree(trees["b2"], copies[times], copy_function=os.link)
        injected = {}
        for kind in BOUND_KINDS:
            where_file, ratio = _inject(copies[times], kind, times)
            injected[where_file] = ratio
            assert 1 <= ratio <= (1.05 if "BatchNorm" in kind else 1 + 1e-9), (kind, ratio)
        status, found, _ = _check(copies[times], capsys)
        if times > 1:
            assert status == 1 and sorted(found) == sorted((w, "fp32-bound", f) for w, f in injected)
        else:
            assert (status, found) == (0, [])


def test_bn_bound_cannot_tell_some_wrong_batchnorms_from_rounding():
    """A limit of the fp32 check, quoted in ref/fp32_bounds.py and the report's legend: at B = 128 (the
    seed-0 case of the dump), float32 BatchNorms with another variance convention or epsilon stay within
    the out bound of the reference's own float32 error, while coarser algorithm errors do not."""
    case = OPS["op03_bn_fwd"].cases(128)[0]
    inputs = dump.draw_inputs(0, "op03_bn_fwd", case)
    raised = dump._as_float64(inputs)
    with threadpool_limits(limits=1, user_api="blas"):
        fp64 = OPS["op03_bn_fwd"].reference(raised, case)["out"]
        bound = fp32_bounds.bounds("op03_bn_fwd", raised, {}, {"out": fp64})["out"]
    x, gamma, beta = inputs["x"], inputs["gamma"], inputs["beta"]
    rows = x.transpose(0, 2, 3, 1).reshape(-1, 30)
    n = rows.shape[0]

    def batchnorm(mean, var, eps=1e-6, scale=gamma):
        out = scale * ((rows - mean) / np.sqrt(var + np.float32(eps))) + beta
        return out.reshape(128, 24, 24, 30).transpose(0, 3, 1, 2)

    mean = rows.mean(0)
    var = ((rows - mean) ** 2).mean(0)
    within = {"unbiased variance": batchnorm(mean, var * np.float32(n / (n - 1))),
              "epsilon 0": batchnorm(mean, var, 0.0), "epsilon 1e-5": batchnorm(mean, var, 1e-5)}
    beyond = {"one-pass variance": batchnorm(mean, (rows * rows).mean(0) - mean * mean),
              "global statistics": batchnorm(rows.mean(), ((rows - rows.mean()) ** 2).mean()),
              "gamma left out": batchnorm(mean, var, scale=np.float32(1))}
    ratio = {name: float(np.max(np.abs(out.astype(np.float64) - fp64) / bound))
             for name, out in {**within, **beyond}.items()}
    assert all(out.dtype == np.float32 for out in {**within, **beyond}.values())
    assert all(ratio[name] < 1 for name in within) and all(ratio[name] > 1 for name in beyond), ratio

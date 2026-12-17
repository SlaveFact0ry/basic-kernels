"""Tests for tests/case_files.py's dump_problems(): every kind of difference it covers between a cases directory
and the dump of ref/case_spec.py at the dump's batch sizes is reported (its scope, the interface, is in the module
docstring). Each test mirrors the real cases directory under a temporary directory, changes one thing, and points
BK_CASES_DIR at the mirror. The mirror's op and case directories are real directories with copies of the
manifests and of environment.json, and symbolic links to the .npy files (links are refused at directory level
only); nothing is written into the cases."""

import json
import shutil

import pytest

from tests import case_files

REAL = case_files.cases_dir()
MISSING = "missing (a case of ref/case_spec.py at batch sizes [100, 128])"


def _mirror_case(source, target):
    """target: a real directory with a copy of source's manifest.json and links to its other files."""
    target.mkdir()
    for file in source.iterdir():
        if file.name == "manifest.json":
            shutil.copyfile(file, target / file.name)
        else:
            (target / file.name).symlink_to(file.resolve())


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    """The mirror of the real cases (module docstring), set as the cases directory."""
    assert not case_files.dump_problems(), "the real cases must be the whole dump to start from"
    root = tmp_path / "cases"
    root.mkdir()
    for entry in REAL.iterdir():
        if entry.is_dir():
            (root / entry.name).mkdir()
            for case_dir in entry.iterdir():
                _mirror_case(case_dir, root / entry.name / case_dir.name)
        else:
            shutil.copyfile(entry, root / entry.name)
    monkeypatch.setenv(case_files.CASES_DIR_VARIABLE, str(root))
    return root


def _rewrite(path, change):
    content = json.loads(path.read_text())
    change(content)
    path.write_text(json.dumps(content))


def test_the_mirror_has_no_problems(mirror):
    assert case_files.dump_problems() == []
    assert len(case_files.dumped_cases()) == len(case_files.spec_cases())


def test_a_missing_case_is_reported(mirror):
    shutil.rmtree(mirror / "op03_bn_bwd" / "stress_b128")
    (problem,) = case_files.dump_problems()
    assert problem.endswith(f"op03_bn_bwd/stress_b128: {MISSING}")


def test_a_missing_op_is_reported_for_each_case(mirror):
    shutil.rmtree(mirror / "op04_gemm_tn")
    problems = case_files.dump_problems()
    assert len(problems) == 4 and all("op04_gemm_tn/" in p and p.endswith(MISSING) for p in problems)


def test_extra_case_directories_and_entries_are_reported(mirror):
    """A case of another batch size, an empty directory, an unknown op, a stray file at the top and in an op."""
    _mirror_case(REAL / "op01_relu_fwd" / "relu1_b100", mirror / "op01_relu_fwd" / "relu1_b2")
    (mirror / "op01_relu_fwd" / "stray").mkdir()
    (mirror / "op99_unknown").mkdir()
    (mirror / "notes.txt").write_text("")
    (mirror / "op02_softmax_ce" / "notes.txt").write_text("")
    problems = case_files.dump_problems()
    assert len(problems) == 5, problems
    assert sum("not a case of op01_relu_fwd" in p for p in problems) == 2
    assert sum("not a case of op02_softmax_ce" in p for p in problems) == 1
    assert sum("not an op of ref/case_spec.py's OPS" in p for p in problems) == 2


def test_missing_and_extra_files_in_a_case_are_reported(mirror):
    path = mirror / "op03_bn_fwd" / "benign_b100"
    (path / "var.f64.npy").unlink()
    (path / "var.f16.npy").symlink_to((REAL / "op03_bn_fwd" / "benign_b100" / "var.f32.npy").resolve())
    problems = case_files.dump_problems()
    assert len(problems) == 2, problems
    assert any("files the manifest names are missing: ['var.f64.npy']" in p for p in problems)
    assert any("files the manifest does not name: ['var.f16.npy']" in p for p in problems)


def test_a_missing_manifest_is_reported(mirror):
    path = mirror / "op00_saxpy" / "n1x"
    (path / "manifest.json").unlink()
    assert case_files.dump_problems() == [f"{path}: no manifest.json"]


@pytest.mark.parametrize("change", ["drop an output", "other shape", "other params", "other input dtype"])
def test_a_manifest_that_differs_from_the_spec_is_reported(mirror, change):
    """An output dropped from the manifest together with its files, and the like: the files then match the
    manifest, so only the comparison with the spec's case finds it."""
    path = mirror / "op02_softmax_ce" / "model_b100"

    def edit(content):
        if change == "drop an output":
            del content["expected"]["loss"]
        elif change == "other shape":
            content["expected"]["dx"]["shape"] = [10, 100]
        elif change == "other params":
            content["params"] = {"scale": 1}
        else:
            content["inputs"]["t"]["dtype"] = "float32"

    _rewrite(path / "manifest.json", edit)
    if change == "drop an output":
        (path / "loss.f32.npy").unlink()
        (path / "loss.f64.npy").unlink()
    (problem,) = case_files.dump_problems()
    assert problem.startswith(f"{path}/manifest.json: "), problem


def test_a_manifest_naming_another_case_is_reported_and_not_listed(mirror):
    """The manifest's own op and case must be its directory's; dumped_cases() leaves such a case out."""
    path = mirror / "op03_bn_fwd" / "benign_b100"
    _rewrite(path / "manifest.json", lambda content: content.update(case="stress_b100"))
    assert case_files.dump_problems() == [f"{path}/manifest.json: names op 'op03_bn_fwd', case 'stress_b100', "
                                          "not its directory's"]
    assert ("op03_bn_fwd", "benign_b100") not in {(c.op, c.name) for c in case_files.dumped_cases()}


@pytest.mark.parametrize("content, says", [
    ("{not json", "cannot be read as JSON (JSONDecodeError"),
    ('{"op": "op03_bn_fwd", "case": "benign_b100", "inputs": {}, "params": {}}', "lacks one of the keys"),
    ("[]", "lacks one of the keys"),
    ('{"op": "op03_bn_fwd", "case": "benign_b100", "inputs": {}, "params": {}, '
     '"expected": {"out": {"fp32": "out.f32.npy", "shape": [1]}}}', "expected entry 'out' lacks one of the keys"),
], ids=["not-json", "no-expected", "not-an-object", "an-entry-without-fp64"])
def test_an_unreadable_manifest_is_a_problem_not_an_exception(mirror, content, says):
    path = mirror / "op03_bn_fwd" / "benign_b100"
    (path / "manifest.json").write_text(content)
    problems = case_files.dump_problems()
    assert len(problems) == 1 and problems[0].startswith(f"{path}/manifest.json: {says}"), problems
    assert ("op03_bn_fwd", "benign_b100") not in {(c.op, c.name) for c in case_files.dumped_cases()}


def test_a_linked_case_directory_is_reported(mirror):
    """A case directory that is a link, here to another real case of the same interface, does not stand in for
    the case."""
    path = mirror / "op03_bn_fwd" / "benign_b100"
    shutil.rmtree(path)
    path.symlink_to((REAL / "op03_bn_fwd" / "stress_b100").resolve(), target_is_directory=True)
    assert case_files.dump_problems() == [f"{path}: a symbolic link; a case must be a directory of its own"]


def test_a_linked_op_directory_is_reported(mirror):
    path = mirror / "op05_im2col"
    shutil.rmtree(path)
    path.symlink_to((REAL / "op05_im2col").resolve(), target_is_directory=True)
    assert case_files.dump_problems() == [f"{path}: a symbolic link; an op directory must be a directory of its own"]


def test_no_directory_is_a_problem(tmp_path, monkeypatch):
    monkeypatch.setenv(case_files.CASES_DIR_VARIABLE, str(tmp_path / "absent"))
    assert case_files.dump_problems() == [case_files.missing_message()]
    monkeypatch.setenv(case_files.CASES_DIR_VARIABLE, str(tmp_path))
    assert len(case_files.dump_problems()) == len(case_files.spec_cases())  # empty: every case missing

"""The dumped cases (ref/dump.py) as the tests read them: where they are, whether they are the whole dump, and
their manifests, inputs and outputs.

cases_dir() is the one place that says where the cases are: the directory named by the environment variable
BK_CASES_DIR if it is set, else cases/ at the repository root (tests/conftest.py's --cases-dir sets the
variable for the session). The cases are written by DUMP_COMMAND, the dump of ref/case_spec.py at the batch
sizes DUMP_BATCHES, and checked by `python -m ref.dump --check`.

dump_problems() lists every difference between the directory and that dump in what the tests rely on, the
interface: a case of the spec without its directory; a directory that is not a case of the spec; an op or case
directory that is a symbolic link (a linked case must not stand in for a real one; files inside a case may be
links); a manifest that cannot be read, lacks a key it needs, or names another op or case than its directory;
a manifest that names other inputs (names, dtypes, shapes), outputs (names, shapes) or params than the spec's
case; and a case directory whose files are not exactly manifest.json and the files its manifest names. Every
test module that reads cases asserts that the list is empty, so a missing or a stray case fails the run instead
of shrinking it (CONTEXT §1.5); a missing or empty directory fails the same way.

It does not look at values, nor at the manifest's seed, ref_commit, layout or other keys, environment.json, or
the .npy headers: `uv run python -m ref.dump --check <dir>` checks those (and refuses links of any kind). The
pytest session runs that check on the cases directory when it starts and stops on any violation
(tests/conftest.py, step 0); the CI workflow also runs it as a step of its own. Reading an array here checks its
dtype and shape against the manifest, nothing more.
"""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ref.case_spec import collect_cases
from ref.dump import ENVIRONMENT_FILE
from tests.compare import Refs

CASES_DIR_VARIABLE = "BK_CASES_DIR"
REPOSITORY = Path(__file__).resolve().parents[1]
DUMP_BATCHES = (100, 128)  # the batch sizes of the project's dump (CONTEXT §1.3: both)
DUMP_COMMAND = f"uv run python -m ref.dump {' '.join(f'--batch {b}' for b in DUMP_BATCHES)} --out cases"
INPUT_DTYPES = {"float32": np.dtype("<f4"), "int32": np.dtype("<i4")}


def cases_dir():
    """$BK_CASES_DIR if set, else cases/ at the repository root."""
    return Path(os.environ.get(CASES_DIR_VARIABLE) or REPOSITORY / "cases")


def missing_message():
    return f"no cases in {cases_dir()} (write them with `{DUMP_COMMAND}`, or set {CASES_DIR_VARIABLE})"


@dataclass(frozen=True)
class DumpedCase:
    """One case directory: cases/<op>/<case>/ and its manifest."""

    op: str
    name: str
    path: Path

    @property
    def manifest(self):
        return _manifest(self.path)

    @property
    def outputs(self):
        """The expected outputs' names, in the manifest's order."""
        return list(self.manifest["expected"])


# Cached per case directory for the life of the process: a manifest rewritten in place during a session is not
# read again (the tests write changed manifests into new directories).
@lru_cache(maxsize=None)
def _manifest(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


SECTION_KEYS = {"inputs": ("file", "dtype", "shape"), "expected": ("fp32", "fp64", "shape")}


def read_manifest(case_dir):
    """(manifest, None), or (None, the problem) when manifest.json cannot be read as JSON or lacks a key that
    this module reads (op, case, inputs, expected, params, and each entry's SECTION_KEYS)."""
    path = case_dir / "manifest.json"
    try:
        manifest = _manifest(case_dir)
    except (OSError, ValueError) as error:  # json.JSONDecodeError and UnicodeDecodeError are ValueErrors
        return None, f"{path}: cannot be read as JSON ({type(error).__name__}: {error})"
    types = {"op": str, "case": str, "inputs": dict, "expected": dict, "params": dict}
    if not isinstance(manifest, dict) or not all(isinstance(manifest.get(k), kind) for k, kind in types.items()):
        return None, f"{path}: lacks one of the keys {list(types)} (with those types)"
    for section, keys in SECTION_KEYS.items():
        for name, entry in manifest[section].items():
            if not (isinstance(entry, dict) and all(key in entry for key in keys) and isinstance(entry["shape"], list)
                    and all(isinstance(entry[key], str) for key in keys if key != "shape")):
                return None, f"{path}: {section} entry {name!r} lacks one of the keys {list(keys)} (with their types)"
    return manifest, None


def dumped_cases():
    """[DumpedCase] for every cases/<op>/<case>/manifest.json that can be read and names its own directory's op
    and case, sorted by op and case; [] if there are none. dump_problems() reports the others."""
    found = []
    for manifest_path in sorted(cases_dir().glob("*/*/manifest.json")):
        case_dir = manifest_path.parent
        manifest, problem = read_manifest(case_dir)
        if problem is None and (manifest["op"], manifest["case"]) == (case_dir.parent.name, case_dir.name):
            found.append(DumpedCase(manifest["op"], manifest["case"], case_dir))
    return found


def spec_cases(batches=DUMP_BATCHES):
    """{(op, case name): Case} of ref/case_spec.py at the batch sizes (collect_cases: each case once)."""
    return {(op, case.name): case for op, cases in collect_cases(list(batches)).items() for case in cases}


def _named_files(manifest):
    names = {entry["file"] for entry in manifest["inputs"].values()}
    return names | {entry[run] for entry in manifest["expected"].values() for run in ("fp32", "fp64")}


def _manifest_problem(manifest, case):
    """How the manifest's interface differs from the spec's case, or None."""
    inputs = {name: (entry["dtype"], tuple(entry["shape"])) for name, entry in manifest["inputs"].items()}
    expected = {name: tuple(entry["shape"]) for name, entry in manifest["expected"].items()}
    if list(inputs.items()) != [(name, (spec.dtype, tuple(spec.shape))) for name, spec in case.inputs.items()]:
        return f"inputs {inputs}, the spec's {[(n, s.dtype, tuple(s.shape)) for n, s in case.inputs.items()]}"
    if list(expected.items()) != [(name, tuple(shape)) for name, shape in case.expected.items()]:
        return f"outputs {expected}, the spec's {dict(case.expected)}"
    if manifest["params"] != dict(case.params):
        return f"params {manifest['params']}, the spec's {dict(case.params)}"
    return None


def dump_problems():
    """Every difference between cases_dir() and the dump of the spec at DUMP_BATCHES (module docstring), as
    messages; [] when the directory holds exactly that dump."""
    root = cases_dir()
    if not root.is_dir():
        return [missing_message()]
    spec = spec_cases()
    problems = []
    present = set()
    for entry in sorted(root.iterdir()):
        if entry.name == ENVIRONMENT_FILE and entry.is_file():
            continue
        if not entry.is_dir() or entry.name not in {op for op, _ in spec}:
            problems.append(f"{entry}: not an op of ref/case_spec.py's OPS (nor {ENVIRONMENT_FILE})")
            continue
        if entry.is_symlink():
            problems.append(f"{entry}: a symbolic link; an op directory must be a directory of its own")
            present |= {key for key in spec if key[0] == entry.name}  # reported once, not as missing cases too
            continue
        for case_dir in sorted(entry.iterdir()):
            key = (entry.name, case_dir.name)
            if not case_dir.is_dir() or key not in spec:
                problems.append(f"{case_dir}: not a case of {entry.name} at batch sizes {list(DUMP_BATCHES)}")
                continue
            present.add(key)
            if case_dir.is_symlink():
                problems.append(f"{case_dir}: a symbolic link; a case must be a directory of its own")
                continue
            if not (case_dir / "manifest.json").is_file():
                problems.append(f"{case_dir}: no manifest.json")
                continue
            manifest, problem = read_manifest(case_dir)
            if problem:
                problems.append(problem)
                continue
            if (manifest["op"], manifest["case"]) != key:
                problems.append(f"{case_dir}/manifest.json: names op {manifest['op']!r}, case {manifest['case']!r}, "
                                "not its directory's")
            difference = _manifest_problem(manifest, spec[key])
            if difference:
                problems.append(f"{case_dir}/manifest.json: {difference}")
            files = {path.name for path in case_dir.iterdir()}
            named = _named_files(manifest) | {"manifest.json"}
            if files - named:
                problems.append(f"{case_dir}: files the manifest does not name: {sorted(files - named)}")
            if named - files:
                problems.append(f"{case_dir}: files the manifest names are missing: {sorted(named - files)}")
    for op, name in sorted(set(spec) - present):
        problems.append(f"{root / op / name}: missing (a case of ref/case_spec.py at batch sizes {list(DUMP_BATCHES)})")
    return problems


def _load(path, dtype, shape):
    array = np.load(path, allow_pickle=False)
    if array.dtype != dtype or array.shape != tuple(shape):
        raise ValueError(f"{path}: {array.dtype} {array.shape}, the manifest says {dtype} {tuple(shape)}")
    array.flags.writeable = False
    return array


def inputs(case):
    """{name: read-only array} of the case's inputs, in the manifest's order."""
    return {name: _load(case.path / entry["file"], INPUT_DTYPES[entry["dtype"]], entry["shape"])
            for name, entry in case.manifest["inputs"].items()}


@lru_cache(maxsize=4)
def refs(case, output):
    """Refs (the fp32 and the fp64 file, read-only) of one expected output of the case."""
    entry = case.manifest["expected"][output]
    return Refs(fp32=_load(case.path / entry["fp32"], np.dtype("<f4"), entry["shape"]),
                fp64=_load(case.path / entry["fp64"], np.dtype("<f8"), entry["shape"]))

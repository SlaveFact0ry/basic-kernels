"""`python -m ref.dump --check <dir>`: check a dumped case tree against its manifests, ref/case_spec.py
and the float32 error bounds of ref/fp32_bounds.py, and print the two S2 report tables (CONTEXT §6,
§9 S2; blueprint "Case Manifest Contract" and "Phase 3: S2 Cases").

Every violation is one line on stdout, "<where> [<rule>] <subject>: <what>", where is <op>/<case> (or a
path for an entry that is not a case directory), subject the file or tensor concerned (left out when
there is none). The exit status is 1 if there is any violation, 0 only when there is none and at least
one case directory was checked. The tables follow the violations, then a summary line; they are printed
whether the check passed or not.

The rules, in the order a case is checked:

- empty: <dir> is missing, not a directory, or holds no case directory.
- tree: an entry that a dump does not write: a file or symbolic link at the top (other than
  environment.json) or op level, an op directory with no case directory in it, a symbolic link or
  directory inside a case directory.
- environment: <dir>/environment.json missing, not a regular file, not ASCII JSON, or not a record as
  ref/dump.py writes one (exactly its keys python, numpy, numpy_dispatch, blas, with values of their
  form; ref.dump.environment_problem). Checked once per tree, when it has a case directory. A valid
  record that differs from the environment --check runs in is not a violation: the check prints a
  "note:" line naming the differences. Nothing that --check verifies depends on where the tree was
  dumped (the files against their manifests, the spec, and the fp32 against the fp64 files within the
  bounds), so a tree dumped on another machine is still a valid tree; only a byte-for-byte comparison
  with a dump made here would differ, which the note says.
- manifest-json: manifest.json missing, not a regular file, not ASCII JSON, or not a JSON object.
- manifest-keys: the manifest's keys are not exactly CONTEXT §6's eight (op, case, seed, ref_commit,
  layout, inputs, expected, params): a missing key and any other key are violations (decided
  2026-12-17); or a tensor entry's are not {file, dtype, shape} (inputs) or {fp64, fp32, shape}
  (expected).
- manifest-value: a value of the wrong type or content: op and case not the directory names, seed not
  a non-negative int, ref_commit not a commit hash (with "-dirty"), layout not NCHW, a tensor name or
  file name not what the dump writes (<name>.npy, <name>.f64.npy, <name>.f32.npy), a dtype other than
  float32 or int32, a shape not a list of non-negative ints, a param not a finite int or float.
- unknown-case: <op>/<case> is not a case of ref/case_spec.py (the op is not in OPS, or OPS[op] does
  not generate this name for the batch size in it). Every rule that needs only the files still runs
  on it; the spec comparison does not, and the float32 bound runs if the op has a model.
- spec: the manifest disagrees with ref/case_spec.py's case of that name: input names (in order),
  dtypes and shapes, output names (in order) and shapes, params (value and int/float type). In-place
  tensors (names in both inputs and expected, Q12 (a)) follow from the names.
- missing-file: a file the manifest names is not in the case directory.
- extra-file: a file in the case directory that the manifest does not name.
- npy: not an .npy file of format 1.0 (the version the dump writes and the runners read), a header
  that does not parse, an object dtype, or a file size that disagrees with the header.
- shape, dtype, fortran-order: the header's shape, dtype ("<f4" or "<i4" as the manifest's dtype says
  for an input; "<f8" for fp64 and "<f4" for fp32 files) or C order disagree with the manifest.
- finite: NaN or Inf in a float input or in an expected output (fp64 or fp32).
- all-zero: an expected output (fp64 or fp32) with no non-zero element (so that `zeros` can fail).
- in-place-shape: an in-place tensor whose input and expected shapes differ.
- in-place-unchanged: an in-place tensor whose expected output (fp64 or fp32) equals its input (so that
  the runners' restore check is not vacuous).
- fp32-exact: an output of an EXACT op (ref/fp32_bounds.py) whose fp32 file is not float32(fp64)
  bit for bit.
- fp32-bound: an fp32 output with an element farther from fp64 than ref/fp32_bounds.py's bound.
- fp32-model: the op has no error model, or the case is outside its model.
- missing-case: a case of ref/case_spec.py with no directory: for every batch size B that a case
  directory names (_b<B>), every case collect_cases([B]) gives must be present.

The check reads arrays with np.load(allow_pickle=False), after checking each header; it follows no
symbolic link and writes nothing, so it does not modify <dir>. The value rules (finite onwards) run on
the files whose header passed; the float32 rules on the cases whose files all passed the file rules and
the finite rule and whose params are usable (all-zero and in-place-unchanged do not stop them).
"""

import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ref import fp32_bounds, provisional
from ref.case_spec import OPS, collect_cases
from ref.dump import (BATCH_SUFFIX, ENVIRONMENT_FILE, ENVIRONMENT_KEYS, INPUT_DTYPES, LAYOUT, RUNS, DumpError,
                      environment, environment_problem, spec_case)

SECTION6_KEYS = ("op", "case", "seed", "ref_commit", "layout", "inputs", "expected", "params")
MANIFEST_KEYS = SECTION6_KEYS  # nothing else (decided 2026-12-17)
INPUT_KEYS = ("file", "dtype", "shape")
EXPECTED_KEYS = tuple(key for key, _, _ in RUNS) + ("shape",)
NAME = re.compile(r"[A-Za-z0-9_]+")
COMMIT = re.compile(r"[0-9a-f]{40}(-dirty)?")


@dataclass(frozen=True)
class Violation:
    where: str      # <op>/<case>; a path under the checked directory; or the directory itself
    rule: str
    subject: str    # file or tensor; "" when there is none
    what: str

    def line(self):
        subject = f" {self.subject}" if self.subject else ""
        return f"{self.where} [{self.rule}]{subject}: {self.what}"


@dataclass
class OutputStats:
    """One expected output of one case, for the fp32-vs-fp64 table."""

    op: str
    case: str
    name: str
    size: int
    rel_diff: float                # max |fp32 - fp64| / max |fp64|
    not_cast: int                  # elements where fp32 != float32(fp64)
    exact: bool                    # an EXACT output (the rule is fp32 == float32(fp64))
    rel_bound: float = math.nan    # max bound / max |fp64|
    ratio: float = math.nan        # max over elements of |fp32 - fp64| / bound
    detect: float = math.nan       # min over elements with fp64 != 0 of bound / |fp64|
    typical: float = math.nan      # median (upper, for an even count) of the same


@dataclass
class CaseInfo:
    """What the tables need of one case directory with a usable manifest."""

    op: str
    case: str
    manifest: dict
    outputs: list = field(default_factory=list)  # OutputStats


class _Case:
    """The checking of one case directory: collects its violations.

    broken: a rule failed that leaves the float32 rules nothing sound to compare (a file that cannot be
    read as the manifest says, unusable params), so they are not run on the case.
    """

    def __init__(self, case_dir, violations):
        self.dir = case_dir
        self.op, self.case = case_dir.parent.name, case_dir.name
        self.where = f"{self.op}/{self.case}"
        self.violations = violations
        self.broken = False

    def fail(self, rule, subject, what, breaks=True):
        self.violations.append(Violation(self.where, rule, subject, what))
        self.broken = self.broken or breaks


# ---------------------------------------------------------------------------------------------------
# The manifest.


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_shape(value):
    return isinstance(value, list) and all(_is_int(n) and n >= 0 for n in value)


def _read_manifest(check):
    """The manifest as a dict, or None after reporting why it cannot be used."""
    path = check.dir / "manifest.json"
    if path.is_symlink() or not path.is_file():
        check.fail("manifest-json", "manifest.json", "missing" if not path.exists() else "not a regular file")
        return None
    try:
        content = json.loads(path.read_bytes().decode("ascii"))
    except (UnicodeDecodeError, ValueError) as error:
        check.fail("manifest-json", "manifest.json", f"not ASCII JSON ({' '.join(str(error).split())})")
        return None
    if not isinstance(content, dict):
        check.fail("manifest-json", "manifest.json", f"a JSON {type(content).__name__}, not an object")
        return None
    return content


def _check_keys(check, m):
    """manifest-keys; return whether "inputs" and "expected" are objects whose entries have the right
    keys (otherwise the case's files cannot be checked)."""
    missing = [key for key in MANIFEST_KEYS if key not in m]
    extra = [key for key in m if key not in MANIFEST_KEYS]
    if missing:
        check.fail("manifest-keys", "manifest.json", f"missing key{'s' * (len(missing) > 1)} "
                   f"{', '.join(map(repr, missing))}", breaks="params" in missing)
    if extra:
        check.fail("manifest-keys", "manifest.json", f"unexpected key{'s' * (len(extra) > 1)} "
                   f"{', '.join(map(repr, extra))}", breaks=False)
    usable = True
    for section, keys in (("inputs", INPUT_KEYS), ("expected", EXPECTED_KEYS)):
        entries = m.get(section)
        if section in m and not isinstance(entries, dict):
            check.fail("manifest-value", "manifest.json", f'"{section}" is not an object')
            usable = False
            continue
        for name, entry in (entries or {}).items():
            if not isinstance(entry, dict):
                check.fail("manifest-value", name, f'its "{section}" entry is not an object')
                usable = False
            elif sorted(entry) != sorted(keys):
                check.fail("manifest-keys", name, f'its "{section}" entry has keys {sorted(entry)}, '
                           f"expected {sorted(keys)}")
                usable = False
    return usable and "inputs" in m and "expected" in m


def _check_values(check, m):
    """manifest-value for everything but the keys (checked before); return whether the tensor entries
    (names, file names, dtypes, shapes) are usable for checking the files."""
    tensors_ok = True

    def bad(subject, what, breaks=False, tensor=False):
        nonlocal tensors_ok
        check.fail("manifest-value", subject, what, breaks or tensor)
        tensors_ok = tensors_ok and not tensor

    if "op" in m and m["op"] != check.op:
        bad("manifest.json", f'"op" is {m["op"]!r}, the directory is {check.op!r}')
    if "case" in m and m["case"] != check.case:
        bad("manifest.json", f'"case" is {m["case"]!r}, the directory is {check.case!r}')
    if "seed" in m and not (_is_int(m["seed"]) and m["seed"] >= 0):
        bad("manifest.json", f'"seed" is {m["seed"]!r}, not a non-negative int')
    if "ref_commit" in m and not (isinstance(m["ref_commit"], str) and COMMIT.fullmatch(m["ref_commit"])):
        bad("manifest.json", f'"ref_commit" is {m["ref_commit"]!r}, not a 40-digit commit hash with '
            'an optional "-dirty"')
    if "layout" in m and m["layout"] != LAYOUT:
        bad("manifest.json", f'"layout" is {m["layout"]!r}, not {LAYOUT!r}')
    for name, entry in m.get("inputs", {}).items():
        if not NAME.fullmatch(name):
            bad(name, "not a tensor name of letters, digits and _", tensor=True)
            continue
        if entry.get("file") != f"{name}.npy":
            bad(name, f'"file" is {entry.get("file")!r}, the dump writes {name + ".npy"!r}', tensor=True)
        if entry.get("dtype") not in INPUT_DTYPES:
            bad(name, f'"dtype" is {entry.get("dtype")!r}, not one of {sorted(INPUT_DTYPES)}', tensor=True)
        if not _is_shape(entry.get("shape")):
            bad(name, f'"shape" is {entry.get("shape")!r}, not a list of non-negative ints', tensor=True)
    for name, entry in m.get("expected", {}).items():
        if not NAME.fullmatch(name):
            bad(name, "not a tensor name of letters, digits and _", tensor=True)
            continue
        for key, _, tag in RUNS:
            if entry.get(key) != f"{name}.{tag}.npy":
                bad(name, f'"{key}" is {entry.get(key)!r}, the dump writes {f"{name}.{tag}.npy"!r}',
                    tensor=True)
        if not _is_shape(entry.get("shape")):
            bad(name, f'"shape" is {entry.get("shape")!r}, not a list of non-negative ints', tensor=True)
    if not m["expected"]:
        bad("manifest.json", '"expected" is empty', breaks=True)
    params = m.get("params", {})
    if not isinstance(params, dict):
        bad("params", '"params" is not an object', breaks=True)
    else:
        for name, value in params.items():
            if not (_is_int(value) or (isinstance(value, float) and math.isfinite(value))):
                bad("params", f"{name} is {value!r}, not a finite int or float", breaks=True)
    return tensors_ok


def _check_spec(check, m, spec):
    """spec: the manifest against ref/case_spec.py's case."""
    inputs, expected = m["inputs"], m["expected"]
    if list(inputs) != list(spec.inputs):
        check.fail("spec", "inputs", f"names {list(inputs)}, ref/case_spec.py has {list(spec.inputs)}")
    for name, entry in inputs.items():
        if name in spec.inputs:
            want = spec.inputs[name]
            if entry["dtype"] != want.dtype:
                check.fail("spec", name, f"dtype {entry['dtype']}, ref/case_spec.py has {want.dtype}")
            if entry["shape"] != list(want.shape):
                check.fail("spec", name, f"shape {entry['shape']}, ref/case_spec.py has {list(want.shape)}")
    if list(expected) != list(spec.expected):
        check.fail("spec", "expected", f"names {list(expected)}, ref/case_spec.py has {list(spec.expected)}")
    for name, entry in expected.items():
        if name in spec.expected and entry["shape"] != list(spec.expected[name]):
            check.fail("spec", name, f"shape {entry['shape']}, ref/case_spec.py has "
                       f"{list(spec.expected[name])}")
    params = m.get("params")
    if isinstance(params, dict) and (params != spec.params
                                     or any(type(params[k]) is not type(spec.params[k]) for k in params)):
        check.fail("spec", "params", f"{params}, ref/case_spec.py has {spec.params}")


# ---------------------------------------------------------------------------------------------------
# The files.


def _header(path):
    """(shape, fortran_order, dtype) of an .npy file of format 1.0, or a str saying why not."""
    with open(path, "rb") as file:
        try:
            version = np.lib.format.read_magic(file)
        except ValueError as error:
            return f"not an .npy file ({error})"
        if version != (1, 0):
            return f"format version {version[0]}.{version[1]}; the dump writes, and the runners read, 1.0"
        try:
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(file)
        except ValueError as error:
            return f"the header does not parse ({' '.join(str(error).split())})"
        offset = file.tell()
    if dtype.hasobject:
        return f"dtype {dtype} holds Python objects"
    size = path.stat().st_size
    data = math.prod(shape) * dtype.itemsize
    if size != offset + data:
        return (f"{size} bytes, the header says {offset} + {data}"
                + (" (truncated)" if size < offset + data else " (bytes after the array data)"))
    return shape, fortran_order, dtype


def _load(check, file, shape, dtype):
    """The array in file, checked against the manifest's shape and dtype (npy, shape, dtype,
    fortran-order); None if it cannot be used for the value rules."""
    path = check.dir / file
    header = _header(path)
    if isinstance(header, str):
        check.fail("npy", file, header)
        return None
    file_shape, fortran_order, file_dtype = header
    usable = True
    if list(file_shape) != list(shape):
        check.fail("shape", file, f"{list(file_shape)} in the file, {list(shape)} in the manifest")
        usable = False
    if file_dtype.str != dtype.str:
        check.fail("dtype", file, f"{file_dtype.str} in the file, {dtype.str} by the manifest")
        usable = False
    if fortran_order:
        check.fail("fortran-order", file, "stored in Fortran order; the runners read C order", breaks=False)
    return np.load(path, allow_pickle=False) if usable else None


def _regular(path):
    """A regular file, not a symbolic link (the check reads nothing outside the tree)."""
    return path.is_file() and not path.is_symlink()


def _divide(a, b):
    """a / b for the tables, with 0 / 0 = 0 and a / 0 = inf."""
    return a / b if b else (0.0 if a == 0 else math.inf)


def _first(mask):
    """The index of the first True element, as a tuple of ints."""
    return tuple(int(i) for i in np.unravel_index(int(np.argmax(mask)), mask.shape))


def _check_finite(check, file, array):
    bad = ~np.isfinite(array)
    if bad.any():
        check.fail("finite", file, f"{int(bad.sum())} of {array.size} elements are NaN or Inf, the first at "
                   f"{_first(bad)}")
        return False
    return True


# ---------------------------------------------------------------------------------------------------
# One case.


def _check_case(case_dir, violations):
    """Check one case directory; return its CaseInfo (None if its manifest is unusable)."""
    check = _Case(case_dir, violations)
    m = _read_manifest(check)
    if m is None or not _check_keys(check, m) or not _check_values(check, m):
        _check_entries(check, None)
        return None
    spec = spec_case(check.op, check.case)
    if spec is None:
        why = f"no op {check.op} in OPS" if check.op not in OPS else f"OPS[{check.op!r}] does not generate it"
        check.fail("unknown-case", "", f"not a case of ref/case_spec.py ({why}); the rules that need no spec "
                   "still apply", breaks=False)
    else:
        _check_spec(check, m, spec)
    named = {entry["file"] for entry in m["inputs"].values()}
    named |= {entry[key] for entry in m["expected"].values() for key, _, _ in RUNS}
    _check_entries(check, named)

    info = CaseInfo(check.op, check.case, m)
    inputs = {}
    for name, entry in m["inputs"].items():
        if not _regular(check.dir / entry["file"]):
            continue
        array = _load(check, entry["file"], entry["shape"], INPUT_DTYPES[entry["dtype"]])
        if array is None:
            check.broken = True
        elif array.dtype.kind == "f" and not _check_finite(check, entry["file"], array):
            pass
        else:
            inputs[name] = array
    runs = {key: {} for key, _, _ in RUNS}
    for name, entry in m["expected"].items():
        for key, dtype, _ in RUNS:
            if not _regular(check.dir / entry[key]):
                continue
            array = _load(check, entry[key], entry["shape"], dtype)
            if array is None:
                check.broken = True
                continue
            finite = _check_finite(check, entry[key], array)
            if not array.any():
                check.fail("all-zero", entry[key], "every element is 0", breaks=False)
            if finite:
                runs[key][name] = array

    for name in (n for n in m["expected"] if n in m["inputs"]):
        if m["inputs"][name]["shape"] != m["expected"][name]["shape"]:
            check.fail("in-place-shape", name, f"input shape {m['inputs'][name]['shape']}, expected shape "
                       f"{m['expected'][name]['shape']}")
            continue
        for key, _, _ in RUNS:
            if name in inputs and name in runs[key] and np.array_equal(runs[key][name], inputs[name]):
                check.fail("in-place-unchanged", m["expected"][name][key],
                           f"equals the input {m['inputs'][name]['file']}, so a runner that does not restore "
                           "the input between iterations would not be caught", breaks=False)

    complete = len(inputs) == len(m["inputs"]) and all(len(run) == len(m["expected"])
                                                       for run in runs.values())
    if complete and not check.broken:
        _check_fp32(check, info, inputs, runs)
    return info


def _check_entries(check, named):
    """tree / extra-file / missing-file for the entries of a case directory (named None: the manifest
    is unusable, so only symbolic links and directories are reported)."""
    present = set()
    for entry in sorted(check.dir.iterdir()):
        if entry.is_symlink() or entry.is_dir():
            what = "a symbolic link" if entry.is_symlink() else "a directory inside a case directory"
            check.fail("tree", entry.name, what, breaks=False)
        elif entry.name != "manifest.json":
            present.add(entry.name)
    if named is None:
        return
    for name in sorted(present - named):
        check.fail("extra-file", name, "in the case directory, not named by its manifest", breaks=False)
    for name in sorted(named - present):
        if not (check.dir / name).is_symlink():
            check.fail("missing-file", name, "named by the manifest, not in the case directory")


def _check_fp32(check, info, inputs, runs):
    """fp32-exact, fp32-bound and fp32-model, and the statistics for the table."""
    raised = {name: a.astype(np.float64) if a.dtype == np.float32 else a for name, a in inputs.items()}
    fp64, fp32 = runs["fp64"], runs["fp32"]
    try:
        bounds = fp32_bounds.bounds(check.op, raised, info.manifest["params"], fp64)
    except fp32_bounds.ModelError as error:
        check.fail("fp32-model", "", str(error))
        return
    for name, bound in bounds.items():
        file = info.manifest["expected"][name]["fp32"]
        low, high = fp32[name], fp64[name]
        delta = np.abs(low - high)  # in float64
        scale = float(np.max(np.abs(high)))
        cast = high.astype(np.float32)
        not_cast = int(np.count_nonzero(low.view(np.uint32) != cast.view(np.uint32)))
        stats = OutputStats(check.op, check.case, name, low.size, _divide(float(np.max(delta)), scale),
                            not_cast, exact=isinstance(bound, str))
        info.outputs.append(stats)
        if stats.exact:
            if not_cast:
                differs = low.view(np.uint32) != cast.view(np.uint32)
                index = _first(differs)
                check.fail("fp32-exact", file, f"{not_cast} of {low.size} elements are not float32(fp64), "
                           f"the first at {index}: {low[index]!r} in the file, float32(fp64) {cast[index]!r}")
            continue
        with np.errstate(divide="ignore"):  # delta > 0 where bound = 0: infinitely far
            ratio = np.divide(delta, bound, out=np.zeros_like(delta), where=delta > 0)
        nonzero = high != 0
        relative = bound[nonzero] / np.abs(high[nonzero])
        stats.rel_bound = _divide(float(np.max(bound)), scale)
        stats.ratio = float(np.max(ratio))
        if relative.size:
            stats.detect = float(np.min(relative))
            relative.partition(relative.size // 2)  # in place: the (upper) median at the middle
            stats.typical = float(relative[relative.size // 2])
        else:
            stats.detect = stats.typical = math.inf
        over = ratio > 1
        if over.any():
            index = tuple(int(i) for i in np.unravel_index(int(np.argmax(ratio)), ratio.shape))
            check.fail("fp32-bound", file, f"{int(over.sum())} of {low.size} elements are farther from fp64 "
                       f"than the bound; the farthest at {index}: |fp32 - fp64| = {delta[index]:.3g}, bound "
                       f"{bound[index]:.3g} ({ratio[index]:.3g} times)")


# ---------------------------------------------------------------------------------------------------
# The tree.


def _check_environment(tree):
    """([Violation] of the environment rule, [note line]) for tree's ENVIRONMENT_FILE. Call it inside the
    one-thread BLAS limit (ref.dump.environment)."""
    path = tree / ENVIRONMENT_FILE

    def violation(what):
        return [Violation(ENVIRONMENT_FILE, "environment", "", what)], []

    if not _regular(path):
        return violation("missing" if not (path.exists() or path.is_symlink()) else "not a regular file")
    try:
        content = json.loads(path.read_bytes().decode("ascii"))
    except (UnicodeDecodeError, ValueError) as error:
        return violation(f"not ASCII JSON ({' '.join(str(error).split())})")
    problem = environment_problem(content)
    if problem:
        return violation(f"not an environment record as ref.dump writes it: {problem}")
    try:
        here = environment()
    except DumpError as error:
        return [], [f"note: {ENVIRONMENT_FILE} is not compared with this environment, which cannot be "
                    f"recorded ({error})"]
    differ = [key for key in ENVIRONMENT_KEYS if content[key] != here[key]]
    if not differ:
        return [], []
    details = "; ".join(f"{key}: {json.dumps(content[key])} in the tree, {json.dumps(here[key])} here"
                        for key in differ)
    return [], [f"note: {ENVIRONMENT_FILE} records another environment than this one ({details}); not a "
                "violation, the tree is checked in full, but a dump made here need not have the same bytes"]


def check_tree(tree):
    """Check the case tree at tree; return (violations, [CaseInfo], number of case directories, [note
    line]). Notes are information, not violations (the environment rule)."""
    tree = Path(tree)
    violations, infos, count, notes = [], [], 0, []
    if tree.is_symlink() or not tree.is_dir():
        what = "a symbolic link" if tree.is_symlink() else "not a directory" if tree.exists() else "missing"
        return [Violation(str(tree), "empty", "", f"{what}; no case directory to check")], [], 0, []
    present = set()
    with threadpool_limits(limits=1, user_api="blas"):  # the GEMM bounds: same printout on any machine
        for op_dir in sorted(tree.iterdir()):
            if op_dir.name == ENVIRONMENT_FILE:
                continue  # the environment rule, below
            if op_dir.is_symlink() or not op_dir.is_dir():
                violations.append(Violation(op_dir.name, "tree", "", "a symbolic link" if op_dir.is_symlink()
                                            else "a file outside <op>/<case>/"))
                continue
            cases_here = 0
            for case_dir in sorted(op_dir.iterdir()):
                where = f"{op_dir.name}/{case_dir.name}"
                if case_dir.is_symlink() or not case_dir.is_dir():
                    violations.append(Violation(where, "tree", "", "a symbolic link" if case_dir.is_symlink()
                                                else "a file outside <op>/<case>/"))
                    continue
                cases_here += 1
                count += 1
                present.add((op_dir.name, case_dir.name))
                info = _check_case(case_dir, violations)
                if info is not None:
                    infos.append(info)
            if not cases_here:
                violations.append(Violation(op_dir.name, "tree", "", "an op directory with no case directory"))
        if count == 0:
            violations.append(Violation(str(tree), "empty", "", "no case directory (<op>/<case>/) to check"))
            return violations, infos, count, notes
        found, notes = _check_environment(tree)
    violations += found + _missing_cases(tree, present)
    return violations, infos, count, notes


def _missing_cases(tree, present):
    """missing-case: the spec's cases for every batch size the tree's case names show."""
    batches = sorted({int(match.group(1)) for op, case in present
                      if spec_case(op, case) is not None and (match := BATCH_SUFFIX.fullmatch(case))})
    if not batches:
        return [Violation(str(tree), "missing-case", "", "no case of ref/case_spec.py names a batch size "
                          "(_b<B>), so every case that depends on B is missing")]
    sizes = ", ".join(map(str, batches))
    return [Violation(f"{op}/{case.name}", "missing-case", "", f"a case of ref/case_spec.py for batch size "
                      f"{sizes}, with no directory")
            for op, cases in collect_cases(batches).items() for case in cases
            if (op, case.name) not in present]


# ---------------------------------------------------------------------------------------------------
# The two report tables.


def _op_order(op):
    return (0, list(OPS).index(op), op) if op in OPS else (1, 0, op)


def _case_order(op, case):
    """(batch size, 0 for a case without _b<B>; position in ref/case_spec.py's order; name)."""
    match = BATCH_SUFFIX.fullmatch(case)
    batch = int(match.group(1)) if match else 0
    try:
        names = [c.name for c in OPS[op].cases(batch or 1)] if op in OPS else []
    except ValueError:
        names = []
    return (batch, names.index(case) if case in names else len(names), case)


def _g(value):
    """A number for the tables: scientific with 3 digits below 0.01, else 4 significant digits."""
    if value is None or math.isnan(value):
        return "-"
    if value == math.inf:
        return "inf"
    return "0" if value == 0 else f"{value:.2e}" if value < 0.01 else f"{value:.4g}"


def fp32_table(infos):
    """Markdown table: per op and output, fp32 against fp64 and the bound (one row per (op, output))."""
    rows = {}
    for info in infos:
        for stats in info.outputs:
            rows.setdefault((info.op, stats.name), []).append(stats)
    order = {info.op: [name for name in info.manifest["expected"]] for info in infos}
    lines = [
        "| op | output | cases | max rel. diff | in case | its bound | max diff/bound | margin | "
        "min bound/fp64 | median bound/fp64 | != float32(fp64) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for op in sorted({op for op, _ in rows}, key=_op_order):
        for name in order[op]:
            group = rows.get((op, name))
            if not group:
                continue
            worst = max(group, key=lambda s: (s.rel_diff, s.case))
            elements = sum(s.size for s in group)
            not_cast = sum(s.not_cast for s in group)
            cast = f"{100 * not_cast / elements:.3g} %" if elements else "-"
            bounded = [s for s in group if not s.exact]
            exact = [s for s in group if s.exact]
            count = f"{len(group)}" + (f" ({len(exact)} exact)" if exact and bounded else "")
            if not bounded:
                differs = any(s.not_cast for s in exact)
                cells = [_g(worst.rel_diff), worst.case, "exact", "differs" if differs else "0", "-", "-", "-",
                         cast]
            else:  # the bound's columns from the cases with a bound; an exact case detects any change
                ratio = max(s.ratio for s in bounded)
                margin = "inf" if ratio == 0 else _g(1 / ratio)
                cells = [_g(worst.rel_diff), worst.case, "exact" if worst.exact else _g(worst.rel_bound),
                         _g(ratio), margin, _g(max(s.detect for s in bounded)),
                         _g(max(s.typical for s in bounded)), cast]
            lines.append(f"| {op} | {name} | {count} | " + " | ".join(cells) + " |")
    p = provisional.FP32_BOUND
    lines += ["", *FP32_LEGEND, f"Bound parameters, provisional (ref/provisional.py, FP32_BOUND): lambda "
              f"{p['lambda']:g}, exp {p['exp']:g} u, log {p['log']:g} u, slack {p['slack']:g} (u = 2**-24)."]
    return "\n".join(lines)


FP32_LEGEND = (
    "- cases: the op's cases checked; (n exact): cases whose fp32 file must be float32(fp64) bit for bit "
    "(EXACT in ref/fp32_bounds.py), and no bound applies.",
    "- max rel. diff: max |fp32 - fp64| / max |fp64| of an output, the largest over the op's cases, in the "
    "case named.",
    "- its bound: max bound / max |fp64| in that case. The bound is per element; this is the largest "
    "change, relative to the output's largest value, that passes at the elements with the loosest bound.",
    "- max diff/bound: the largest |fp32 - fp64| / bound over every element of every case of the op that "
    "has a bound; the check requires at most 1. margin: 1 / that.",
    "- min bound/fp64, median bound/fp64: bound / |fp64| over the elements (fp64 != 0) of a case, its "
    "minimum and its median (the upper median for an even number of elements), each the largest over the "
    "op's cases. An fp32 file multiplied by 1 + d fails "
    "for d above the min; a relative change d at a typical element passes for d below the median, and a "
    "change confined to the elements with the loosest bound (for BatchNorm, the channels with large |mean| "
    "/ std) passes up to its bound. -: an exact output, where any change fails.",
    "- != float32(fp64): elements where the fp32 file is not the fp64 file rounded to float32 (an exact "
    "output must have none).",
    "What this establishes: every fp32 file is within the float32 rounding error that the reference's own "
    "computation can have against its fp64 file. It does not check that the computation is right: both "
    "files come from the same reference, whose correctness rests on S1 (gradient check, PyTorch "
    "cross-check, upstream bit comparison). It cannot see a different algorithm whose effect is within the "
    "bound. For BatchNorm's forward pass (`python -m tests.fp32_candidates`, its ÷ bound column per output; "
    "tests/test_fp32_candidates.py, test_bn_bound_cannot_tell_some_wrong_batchnorms_from_rounding): out's "
    "bound catches epsilon 1e-5, epsilon 0 (benign only), a one-pass variance E[x^2] - E[x]^2 with "
    "sequential sums (stress only: in the benign case it is exact), statistics over all channels or per "
    "feature, a missing gamma or mean subtraction; var's bound catches a one-pass variance with sequential "
    "sums (stress), with pairwise sums only marginally (÷ bound 1.1 to 2.2 over seeds 0 to 4, `python -m tests.fp32_candidates --op op03_bn_fwd --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`), "
    "var + epsilon (benign only) and wrong statistics; mean's bound only statistics over all channels. None "
    "catches the unbiased variance, nor in the stress case epsilon 0 or var + epsilon. "
    "A file that is float32(fp64) passes every bound; test_fp32_files_are_not_rounded_float64_results is "
    "what tells the dump's files from one.",
)


def _tensor(name, entry, dtype=None):
    shape = "x".join(map(str, entry["shape"])) if entry["shape"] else "scalar"
    return f"{name} ({shape}{', ' + dtype if dtype else ''})"


def interface_table(infos):
    """Markdown table: per op, the representative case's tensors, params and in-place tensors, and the
    op's cases in the tree."""
    by_op = {}
    for info in infos:
        by_op.setdefault(info.op, []).append(info)
    lines = [
        "| op | representative case | inputs (shape, dtype) | expected outputs (shape; fp64 and fp32 "
        "files) | in place | params | cases in the tree |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for op in sorted(by_op, key=_op_order):
        cases = sorted(by_op[op], key=lambda info: _case_order(op, info.case))
        largest = max(_case_order(op, info.case)[0] for info in cases)
        rep = next(info for info in cases if _case_order(op, info.case)[0] == largest)
        m = rep.manifest
        inputs = "; ".join(_tensor(name, entry, entry["dtype"]) for name, entry in m["inputs"].items())
        outputs = "; ".join(_tensor(name, entry) for name, entry in m["expected"].items())
        in_place = ", ".join(name for name in m["expected"] if name in m["inputs"]) or "-"
        given = m.get("params") if isinstance(m.get("params"), dict) else {}
        params = ", ".join(f"{name}={value!r}" for name, value in given.items()) or "-"
        listed = ", ".join(info.case for info in cases)
        lines.append(f"| {op} | {rep.case} | {inputs} | {outputs} | {in_place} | {params} | {listed} |")
    lines += [
        "",
        "Inputs are stored as given (float32, or int32 labels); every expected output as <name>.f64.npy "
        "and <name>.f32.npy of the shape given. In place: names in both inputs and expected (Q12 (a)). "
        "Shapes are those of the representative case (the largest batch size in the tree); the op's other "
        "cases have the same tensor names and dtypes.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------
# Command line (called by ref.dump.main).


def run(directory):
    """Check directory, print the violations, the summary and the two tables; return the exit status."""
    violations, infos, count, notes = check_tree(directory)
    for violation in violations:
        print(violation.line())
    for note in notes:
        print(note)
    found = f"{len(violations)} violation{'s' * (len(violations) != 1)}" if violations else "no violation"
    summary = f"{found}; {count} case director{'ies' if count != 1 else 'y'} checked"
    print(f"\n## fp32 against fp64\n\n{fp32_table(infos)}\n")
    print(f"## Inputs and outputs per op\n\n{interface_table(infos)}\n")
    print(f"ref.dump --check {directory}: {summary}")
    sys.stdout.flush()
    return 1 if violations or count == 0 else 0

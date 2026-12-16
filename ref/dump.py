"""Deterministic case dump (CONTEXT §6, §9 S2): fixed seed -> <out>/<op>/<case>/.

    python -m ref.dump --batch 100 --batch 128 [--seed 0] [--out cases]
    python -m ref.dump --check cases

--check checks a dump without writing anything (ref/dump_check.py: every manifest rule, the files
against the manifests and ref/case_spec.py, and the fp32 expected outputs against the fp64 ones within
ref/fp32_bounds.py's float32 error bounds) and prints the two S2 report tables.

Every case of ref/case_spec.py (collect_cases over the --batch sizes; --batch is required because the
training batch size is not decided, CONTEXT §1.3) is written to <out>/<op>/<case>/:

- <name>.npy for each input: float inputs as float32 ("<f4"), labels as int32 ("<i4"), drawn by
  Input.draw from the case's own generator (below);
- <name>.f64.npy and <name>.f32.npy for each expected output: the reference (Op.reference) run on the
  stored inputs raised to float64, and run on them as stored (float32; labels stay int32 in both
  runs, params are the case's plain Python numbers, so nothing in the float32 run promotes to
  float64). The dump checks that each run returns its own float dtype (it never casts an output),
  the declared shapes, and outputs that are finite and not all zero; the inputs are read-only
  while the references run, so a reference cannot change what is saved;
- manifest.json (CONTEXT §6, blueprint "Case Manifest Contract"), written after the case's .npy files.

A name in both "inputs" and "expected" of a manifest is an in-place tensor (Q12 (a)): the runner starts
the output buffer from that input. Scalar outputs have shape [1], scalar values are "params".

Determinism: everything written is a function of the seed, ref/case_spec.py, the reference code, NumPy
and its BLAS (the library, its version and the CPU kernel it selects), and nothing else, so dumping
twice gives files with identical hashes (CONTEXT §6):

- Seeding: each case has its own generator, np.random.default_rng(SeedSequence(seed, spawn_key=the
  UTF-8 bytes of "<op>/<case>")), so a case's values depend on the seed and its own name only, not on
  which other cases or batch sizes the same run dumps.
- BLAS: NumPy's BLAS runs with one thread while the references run (threadpoolctl, a dev dependency;
  the GEMM results change in the last bit with the thread count). threadpoolctl sets the limit at run
  time, so it holds also when NumPy was imported earlier (unlike an environment variable set before
  import), and the dump checks that every BLAS library reports one thread.
- Files: np.save(..., allow_pickle=False) of C-contiguous little-endian arrays (.npy format 1.0; the
  header is a fixed function of dtype and shape for a given NumPy). manifest.json has a fixed key
  order and fixed layout, ends with a newline, and holds no time, host or path. JSON numbers are
  Python's shortest round-trip repr: a float param that is a float32 value (Adam's lr_t,
  one_minus_beta1, one_minus_beta2) is written as the shortest decimal that parses back to exactly
  that double, which is exactly the float32 value; parsing it as a double and casting, or parsing it
  directly as a float32 (strtof, from_chars), both give the float32 value bit for bit.

Manifest keys beyond CONTEXT §6's example (contract extensions, for the owner to see):

- "blas": NumPy's BLAS libraries as threadpoolctl reports them, without anything that differs from
  run to run (thread count, file path): internal_api, prefix, version, threading_layer, architecture
  (the CPU kernel OpenBLAS selects, which decides the last bits of the GEMM results).

"params" (what a kernel reads besides the tensors; numbers only, read as float32 or int64):

- op01_adam: a kernel uses lr_t, one_minus_beta1 and one_minus_beta2, read as float32 scalars exactly
  as given, and must not derive them from beta1 and beta2. Each is a float32 value (lr_t: the book's
  bias-corrected step size at t = 1 computed in float64, then rounded; one_minus_beta1,
  one_minus_beta2: 1 - beta computed in float64, then rounded), and they are the scalars the fp32
  expected outputs were computed with. 1 - beta computed in float32 is not the same scalar:
  1 - float32(0.9) is 3 ulp away from one_minus_beta1, 1 - float32(0.999) 111 ulp away from
  one_minus_beta2. beta1 and beta2 are the plain hyper-parameters (0.9, 0.999, as doubles), kept for
  reference only. The fp64 expected outputs are the book's Adam.update in float64, with its own
  float64 lr_t and 1 - beta; the float32 lr_t differs from that lr_t by 2.8e-8 relative at t = 1,
  part of a float32 kernel's error against fp64.
- saxpy a, and the integer window geometry of im2col, col2im and pooling, are used as given.

ref_commit is `git rev-parse HEAD` of the repository holding this file, with "-dirty" appended when
`git status --porcelain` lists anything (Q10 (c)): a tracked file changed relative to HEAD, staged or
not, or an untracked file that .gitignore does not exclude. Ignored paths (cases/, out/, build/,
.venv/, design/, and the staging directories next to cases/) do not count. The dump stops with an
error outside a git work tree, in a repository without a commit, and when --out lies inside the
repository without being ignored by git (the dump would make the next run's ref_commit dirty).

The --out directory belongs to the dump: a run writes a complete new tree into a staging directory
next to it (.<out>.partial-*) and only after every case has been written replaces --out with it, so
--out never holds files of an earlier run, nor a partial tree. The dump deletes nothing it did not
write: an existing --out is replaced only if it is empty or a previous dump, which means that every
entry under it is one of these, with no symbolic link and nothing else anywhere:
<op>/ for an op of ref/case_spec.py; <op>/<case>/; <op>/<case>/manifest.json, valid JSON whose "op"
and "case" are those directory names; and .npy files in <op>/<case>/ that this manifest names.
Anything else stops the dump with an error naming the first such path, and nothing is deleted. On an
error the staging directory is removed and --out is left as it was. Two dumps must not run into the
same --out at once.

Leftovers. A run that is killed (SIGKILL, power loss) can leave its staging directory
(.<out>.partial-*) or the previous --out it was replacing (.<out>.old-*) next to --out. The next run
into the same --out removes such a directory when its name and its shape are the dump's: its name is
.<out>.partial-* or .<out>.old-*, it is a real directory (not a symbolic link), and every entry in it
passes the rule for --out above, with two additions (below). This is a check of name and shape, not of
origin: apart from manifest.json, the dump does not read the contents of any file (a .npy file counts
as the dump's by its name alone), so a directory that has the dump's name and layout is removed
whoever made it. "Dump-shaped" is what is checked, not "proven to have been written by the dump".
- A staging directory holds a marker file, .ref-dump-staging (STAGING_MARKER), from its creation until
  just before it becomes --out, so --out never holds it. In a directory with the marker, a case
  directory without manifest.json, or with an empty one (created, not yet written), is the case the
  killed run was writing: it counts as the dump's if <op>/<case> is a case of ref/case_spec.py and
  every other file in it has a name the dump writes for that case (<input>.npy, <output>.f64.npy,
  <output>.f32.npy), whatever the contents (a file may be cut short).
- An empty op or case directory holds nothing and counts as the dump's.
Anything else leaves the whole directory in place, and the run prints its name and the first entry it
cannot account for (not an error): a non-empty manifest.json that does not parse or names another case
(even in a marked directory, where the killed run may have been writing it: the dump cannot tell its own
cut-short manifest from someone else's file; it computes the text before creating the file, so only a
kill during the write itself leaves one), a file that neither the case's manifest nor (marked, without
manifest) ref/case_spec.py names, a case directory without manifest.json in an unmarked directory, a
symbolic link. The dump removes its own trees (an old --out, a staging directory after an error, an
accepted leftover) in an order that keeps this rule true at every step: in each case directory the .npy
files, then manifest.json, then the directory; the marker last.

Exit status: 0 on success; 1 on any error, reported as one line "ref.dump: error: ..." on stderr
(naming the op and case when a case failed), or with Python's traceback under --traceback; 2 on a
usage error. With --check: 0 when no rule is violated and at least one case was checked, 1 otherwise.
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError as error:
    raise ImportError(
        "ref.dump needs threadpoolctl, a dev dependency of this project (pyproject.toml, dependency "
        "group 'dev'); install it with `uv sync` (the dev group is synced by default)"
    ) from error

from ref.case_spec import OPS, collect_cases

REPO_ROOT = Path(__file__).resolve().parent.parent

LAYOUT = "NCHW"  # CONTEXT §6, §7
# Stored dtypes: inputs as the case declares them, expected outputs per run (CONTEXT §6).
INPUT_DTYPES = {"float32": np.dtype("<f4"), "int32": np.dtype("<i4")}
RUNS = (("fp64", np.dtype("<f8"), "f64"), ("fp32", np.dtype("<f4"), "f32"))  # (manifest key, dtype, file tag)
# What the manifest records of each BLAS library threadpoolctl finds; num_threads and filepath are
# left out because they differ between runs and machines without changing the results.
BLAS_KEYS = ("internal_api", "prefix", "version", "threading_layer", "architecture")
# In a staging directory from its creation until just before it becomes --out (module docstring,
# Leftovers): what lets a later run tell a killed run's half-written case from someone else's files.
STAGING_MARKER = ".ref-dump-staging"
BATCH_SUFFIX = re.compile(r".*_b([1-9][0-9]*)")  # a case name of ref/case_spec.py that depends on B


class DumpError(Exception):
    """A condition that stops the dump; main() prints it and exits 1."""


# ---------------------------------------------------------------------------------------------------
# Provenance: ref_commit and the BLAS record.


def _git(*args):
    """Run git in REPO_ROOT; return the CompletedProcess (text). DumpError if git cannot be run."""
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "--no-optional-locks", *args],
                              capture_output=True, text=True, check=False)
    except FileNotFoundError as error:
        raise DumpError("git is not installed or not on PATH; ref_commit (CONTEXT §6) needs it") from error


def _git_output(*args):
    result = _git(*args)
    if result.returncode != 0:
        raise DumpError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def check_work_tree():
    """DumpError unless this repository's root is the top of a git work tree.

    The dump runs this before any other git command, so outside a git work tree the message says so.
    """
    inside = _git("rev-parse", "--show-toplevel")
    if inside.returncode != 0:
        raise DumpError(f"{REPO_ROOT.name}/ is not a git work tree, so ref_commit (CONTEXT §6) cannot be "
                        f"determined; dump from a git checkout of this repository "
                        f"(git: {inside.stderr.strip()})")
    toplevel = Path(inside.stdout.strip()).resolve()
    if toplevel != REPO_ROOT:
        raise DumpError(f"the git work tree containing ref/ is {toplevel}, not the repository root "
                        f"{REPO_ROOT}; ref_commit would name another repository's commit")


def ref_commit():
    """`git rev-parse HEAD` of this repository, with "-dirty" if `git status --porcelain` lists anything.

    DumpError outside a git work tree, when the work tree is not this repository's (ref/ copied into
    another repository), and when the repository has no commit yet.
    """
    check_work_tree()
    head = _git("rev-parse", "--verify", "--quiet", "HEAD")
    if head.returncode != 0:
        detail = f" (git: {head.stderr.strip()})" if head.stderr.strip() else ""
        raise DumpError(f"the repository has no commit yet, so there is no HEAD to record as ref_commit "
                        f"(CONTEXT §6); commit first{detail}")
    status = _git_output("status", "--porcelain=v1", "--untracked-files=normal")
    return head.stdout.strip() + ("-dirty" if status else "")


def check_out_outside_work_tree(out):
    """DumpError if out lies inside the repository and git does not ignore it.

    Files written there would show in `git status` and make the next dump's ref_commit "-dirty".
    """
    resolved = out.resolve()
    if resolved == REPO_ROOT or resolved in REPO_ROOT.parents:
        raise DumpError(f"--out {out} is the repository root or contains it")
    if not resolved.is_relative_to(REPO_ROOT):
        return
    relative = resolved.relative_to(REPO_ROOT).as_posix()
    # The trailing slash asks about a directory, so a directory pattern (cases/) matches also when
    # the directory does not exist yet.
    result = _git("check-ignore", "--quiet", "--", relative + "/")
    if result.returncode == 1:
        raise DumpError(f"--out {out} is inside the repository and not ignored by git, so the dump would "
                        "make the working tree dirty; use an ignored path (cases/, out/...) or one "
                        "outside the repository")
    if result.returncode != 0:
        raise DumpError(f"git check-ignore {relative}/ failed: {result.stderr.strip()}")


def blas_record():
    """The BLAS libraries threadpoolctl finds in this process, BLAS_KEYS of each, sorted.

    Call it inside the one-thread limit: DumpError if no BLAS library is found (the limit could not
    be checked) or one reports more than one thread. ref.dump imports nothing besides NumPy that
    loads a BLAS, so these are NumPy's.
    """
    libraries = [info for info in threadpool_info() if info["user_api"] == "blas"]
    if not libraries:
        raise DumpError("threadpoolctl finds no BLAS library, so NumPy's BLAS cannot be limited to one "
                        "thread or recorded")
    for info in libraries:
        if info["num_threads"] != 1:
            raise DumpError(f"BLAS library {info['prefix']} runs {info['num_threads']} threads inside "
                            "the one-thread limit")
    records = [{key: info.get(key) for key in BLAS_KEYS} for info in libraries]
    return sorted(records, key=lambda record: json.dumps(record))


def spec_case(op_name, case_name):
    """The Case of ref/case_spec.py named case_name of op op_name, or None if the spec has none.

    A name ending in _b<B> is looked up among OPS[op_name].cases(B); any other name (a case that does
    not depend on B, ref/case_spec.py) among OPS[op_name].cases(1).
    """
    if op_name not in OPS:
        return None
    match = BATCH_SUFFIX.fullmatch(case_name)
    try:
        cases = OPS[op_name].cases(int(match.group(1)) if match else 1)
    except ValueError:
        return None
    return next((case for case in cases if case.name == case_name), None)


def case_files(case):
    """The names of the .npy files the dump writes for case."""
    names = {f"{name}.npy" for name in case.inputs}
    return names | {f"{name}.{tag}.npy" for name in case.expected for _, _, tag in RUNS}


# ---------------------------------------------------------------------------------------------------
# One case: draw, run the reference twice, check, write. Error messages here leave out the op and
# case; dump() puts "<op>/<case>: " in front of every error raised while a case is written.


def case_rng(seed, op_name, case_name):
    """The generator of one case: PCG64 seeded from the base seed and the case's own "<op>/<case>"."""
    key = tuple(f"{op_name}/{case_name}".encode("utf-8"))
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def draw_inputs(seed, op_name, case):
    """The case's input arrays, in case.inputs order, read-only, checked against their Input."""
    rng = case_rng(seed, op_name, case.name)
    inputs = {}
    for name, spec in case.inputs.items():
        array = spec.draw(rng)
        where = f"input {name}"
        if spec.dtype not in INPUT_DTYPES or array.dtype != INPUT_DTYPES[spec.dtype]:
            raise DumpError(f"{where}: dtype {array.dtype}, declared {spec.dtype}")
        if array.shape != tuple(spec.shape):
            raise DumpError(f"{where}: shape {array.shape}, declared {tuple(spec.shape)}")
        if not np.isfinite(array).all():
            raise DumpError(f"{where}: NaN or Inf")
        array.flags.writeable = False  # the reference must not change what is saved
        inputs[name] = array
    return inputs


def _as_float64(inputs):
    """The inputs with every float32 array raised to float64 (labels unchanged), read-only."""
    raised = {}
    for name, array in inputs.items():
        if array.dtype == np.float32:
            array = array.astype(np.float64)
            array.flags.writeable = False
        raised[name] = array
    return raised


def run_reference(op_name, case, inputs, dtype, run):
    """Op.reference on inputs; the outputs in case.expected order, checked, C-contiguous, uncast.

    Each output must have the run's dtype and the declared shape, be finite and not be all zero.
    """
    outputs = OPS[op_name].reference(inputs, case)
    where = f"{run} run"
    if set(outputs) != set(case.expected):
        raise DumpError(f"{where}: the reference returned {sorted(outputs)}, expected {sorted(case.expected)}")
    checked = {}
    for name, shape in case.expected.items():
        array = outputs[name]
        if not isinstance(array, np.ndarray) or array.dtype != dtype:
            raise DumpError(f"{where} output {name}: dtype {getattr(array, 'dtype', type(array))}, "
                            f"the {run} run must give {dtype}")
        if array.shape != tuple(shape):
            raise DumpError(f"{where} output {name}: shape {array.shape}, declared {tuple(shape)}")
        if not np.isfinite(array).all():
            raise DumpError(f"{where} output {name}: NaN or Inf")
        if not array.any():
            raise DumpError(f"{where} output {name}: every element is 0")
        # Some references return views: ChannelBatchNorm's transposed output, col2im's and Pooling's
        # slices. np.save would write those in C order too, but a Fortran-ordered array it would
        # write with fortran_order True, which the runners do not read; so every output is copied to
        # C order here, and _save refuses anything else.
        checked[name] = np.ascontiguousarray(array)
    return checked


def _check_params(case):
    for name, value in case.params.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DumpError(f"param {name}: {value!r} is not an int or a float")
        if isinstance(value, float) and not math.isfinite(value):
            raise DumpError(f"param {name}: {value!r} is not finite")


def manifest(op_name, case, seed, commit, blas):
    """The manifest of one case as a dict, in the key order it is written."""
    return {
        "op": op_name,
        "case": case.name,
        "seed": seed,
        "ref_commit": commit,
        "layout": LAYOUT,
        "inputs": {name: {"file": f"{name}.npy", "dtype": spec.dtype, "shape": list(spec.shape)}
                   for name, spec in case.inputs.items()},
        "expected": {name: {**{key: f"{name}.{tag}.npy" for key, _, tag in RUNS}, "shape": list(shape)}
                     for name, shape in case.expected.items()},
        "params": dict(case.params),
        "blas": blas,
    }


def _json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(", ", ": "))


def manifest_text(content):
    """content as JSON text: one line per top-level key, and per entry of a non-empty dict or list
    value; everything below that on one line. Ends with a newline."""
    lines = []
    for key, value in content.items():
        if isinstance(value, dict) and value:
            items = [f"    {_json(name)}: {_json(item)}" for name, item in value.items()]
        elif isinstance(value, list) and value:
            items = [f"    {_json(item)}" for item in value]
        else:
            lines.append(f"  {_json(key)}: {_json(value)}")
            continue
        brackets = "{}" if isinstance(value, dict) else "[]"
        lines.append(f"  {_json(key)}: {brackets[0]}\n" + ",\n".join(items) + f"\n  {brackets[1]}")
    return "{\n" + ",\n".join(lines) + "\n}\n"


def _save(path, array, dtype):
    """np.save to a new file; array must already have dtype (little-endian) and be C-contiguous."""
    if array.dtype != dtype or not array.flags.c_contiguous:
        raise DumpError(f"{path.name}: {array.dtype}, C-contiguous {array.flags.c_contiguous}; "
                        f"expected {dtype.str}, C order")
    with open(path, "xb") as file:
        np.save(file, array, allow_pickle=False)


def write_case(case_dir, op_name, case, seed, commit, blas):
    """Draw, run both references, check, and write one case to the new directory case_dir.

    Returns the bytes written.
    """
    _check_params(case)
    inputs = draw_inputs(seed, op_name, case)
    runs = {key: run_reference(op_name, case, inputs if key == "fp32" else _as_float64(inputs), dtype, key)
            for key, dtype, _ in RUNS}

    case_dir.mkdir(parents=True)
    for name, spec in case.inputs.items():
        _save(case_dir / f"{name}.npy", inputs[name], INPUT_DTYPES[spec.dtype])
    for name in case.expected:
        for key, dtype, tag in RUNS:
            _save(case_dir / f"{name}.{tag}.npy", runs[key][name], dtype)
    text = manifest_text(manifest(op_name, case, seed, commit, blas))  # before the file exists
    with open(case_dir / "manifest.json", "x", encoding="ascii", newline="\n") as file:
        file.write(text)
    return sum(path.stat().st_size for path in case_dir.iterdir())


# ---------------------------------------------------------------------------------------------------
# The output tree.


def _staging_names(out):
    """Glob patterns of the staging directories of dumps into out (this run's and leftovers)."""
    prefix = glob.escape(f".{out.name}.")
    return (prefix + "partial-*", prefix + "old-*")


def _remove_leftovers(out):
    """Remove the staging directories that killed runs into out left next to it, if everything in them
    has the dump's name and shape (module docstring, Leftovers: not a proof of origin); leave any other
    one in place and say so."""
    for pattern in _staging_names(out):
        for leftover in sorted(out.parent.glob(pattern)):
            if leftover.is_symlink() or not leftover.is_dir():
                print(f"left {leftover.name} in place: not a directory")
                continue
            foreign = _foreign_entry(leftover, leftover=True)
            if foreign:
                print(f"left {leftover.name} in place: {foreign[0]}: {foreign[1]}")
                continue
            _remove_tree(leftover)
            print(f"removed {leftover.name}, left by an interrupted dump")


def _remove_tree(tree):
    """Delete tree (a dump tree, a staging directory) in an order that keeps what is left acceptable to
    _foreign_entry(leftover=True) if the deletion is interrupted: in each case directory the .npy files
    (and anything else), then manifest.json, then the directory; then the op directory; the staging
    marker last; then tree itself."""
    marker = tree / STAGING_MARKER
    for op_dir in sorted(tree.iterdir()):
        if op_dir.name == STAGING_MARKER:
            continue
        if op_dir.is_symlink() or not op_dir.is_dir():
            op_dir.unlink()
            continue
        for case_dir in sorted(op_dir.iterdir()):
            if case_dir.is_symlink() or not case_dir.is_dir():
                case_dir.unlink()
                continue
            for entry in sorted(case_dir.iterdir(), key=lambda entry: entry.name == "manifest.json"):
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            case_dir.rmdir()
        op_dir.rmdir()
    if marker.exists() or marker.is_symlink():
        marker.unlink()
    tree.rmdir()


def _manifest_files(case_dir, op_name):
    """(the .npy file names the manifest of case_dir names, None), or (None, why it is not the
    manifest a dump writes there)."""
    path = case_dir / "manifest.json"
    if path.is_symlink() or not path.is_file():
        return None, "a case directory without manifest.json"
    try:
        content = json.loads(path.read_bytes())
        if (content["op"], content["case"]) != (op_name, case_dir.name):
            return None, f"its manifest.json names {content['op']}/{content['case']}"
        files = [spec["file"] for spec in content["inputs"].values()]
        files += [spec[key] for spec in content["expected"].values() for key, _, _ in RUNS]
    except (ValueError, KeyError, TypeError, AttributeError):  # ValueError: not JSON, not UTF-8
        return None, "its manifest.json is not a dump manifest"
    if not all(isinstance(file, str) and file.endswith(".npy") for file in files):
        return None, "its manifest.json is not a dump manifest"
    return set(files), None


def _is_empty_file(path):
    return path.is_file() and not path.is_symlink() and path.stat().st_size == 0


def _foreign_entry(tree, leftover=False):
    """(path relative to tree, reason) of the first entry a dump does not write; None if there is none.

    A dump writes <op>/ for ops of OPS, <op>/<case>/, <op>/<case>/manifest.json naming that op and
    case, and the .npy files in <op>/<case>/ that this manifest names; nothing else, and no symbolic
    link. leftover: tree is a staging directory left next to --out (module docstring, Leftovers), which
    may also hold empty op and case directories and, if it holds STAGING_MARKER, the marker and case
    directories without manifest.json (or with an empty one) that hold only files ref/case_spec.py's
    case of that name makes the dump write.
    """
    marker = tree / STAGING_MARKER
    marked = leftover and marker.is_file() and not marker.is_symlink()
    for op_dir in sorted(tree.iterdir()):
        if marked and op_dir.name == STAGING_MARKER:
            continue
        if op_dir.is_symlink() or not op_dir.is_dir():
            return op_dir.name, "a symbolic link" if op_dir.is_symlink() else "a file outside <op>/<case>/"
        if op_dir.name not in OPS:
            return op_dir.name, "not an op of ref/case_spec.py"
        for case_dir in sorted(op_dir.iterdir()):
            where = f"{op_dir.name}/{case_dir.name}"
            if case_dir.is_symlink() or not case_dir.is_dir():
                return where, "a symbolic link" if case_dir.is_symlink() else "a file outside <op>/<case>/"
            entries = sorted(case_dir.iterdir())
            if leftover and not entries:
                continue  # an empty case directory holds nothing
            owned, reason = _manifest_files(case_dir, op_dir.name)
            if owned is None:
                manifest = case_dir / "manifest.json"
                present = manifest.exists() or manifest.is_symlink()
                created_unwritten = present and _is_empty_file(manifest)
                if not marked or (present and not created_unwritten):
                    return where, reason
                case = spec_case(op_dir.name, case_dir.name)
                if case is None:
                    return where, "a case directory without manifest.json, not a case of ref/case_spec.py"
                owned = case_files(case)
            for entry in entries:
                if entry.is_symlink():
                    return f"{where}/{entry.name}", "a symbolic link"
                if not entry.is_file():
                    return f"{where}/{entry.name}", "a directory inside a case directory"
                if entry.name != "manifest.json" and entry.name not in owned:
                    return f"{where}/{entry.name}", ("a file that the case's manifest.json (or, in a marked "
                                                     "staging directory without one, ref/case_spec.py) does "
                                                     "not name")
    return None


def _check_replaceable(out):
    """DumpError unless out is missing, empty, or a previous dump (which this run then replaces)."""
    if out.is_symlink():
        raise DumpError(f"--out {out} is a symbolic link; give the directory itself")
    if not out.exists():
        return
    if not out.is_dir():
        raise DumpError(f"--out {out} exists and is not a directory")
    foreign = _foreign_entry(out)
    if foreign is not None:
        raise DumpError(f"--out {out} is not empty and is not a previous dump ({foreign[0]}: {foreign[1]}); "
                        "the dump replaces --out as a whole and deletes nothing it did not write, so "
                        "remove it yourself or choose another directory")


def _new_staging(out):
    """An empty staging directory next to out, with the permissions a plain mkdir would give."""
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.partial-", dir=out.parent))
    umask = os.umask(0)
    os.umask(umask)
    staging.chmod(0o777 & ~umask)
    with open(staging / STAGING_MARKER, "x", encoding="ascii", newline="\n") as file:
        file.write("A staging directory of ref.dump; see Leftovers in ref/dump.py.\n")
    return staging


def dump(out, cases, seed=0):
    """Write cases ({op: (Case, ...)}, as collect_cases returns them) to out; return the bytes written.

    See the module docstring for the files, the determinism and the handling of out.
    """
    out = Path(out).absolute()
    check_work_tree()  # first, so that outside a git work tree the error says so
    check_out_outside_work_tree(out)
    _check_replaceable(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _remove_leftovers(out)  # before ref_commit: a leftover not ignored by git would count as dirty
    commit = ref_commit()

    staging = _new_staging(out)
    try:
        total = 0
        with threadpool_limits(limits=1, user_api="blas"):
            blas = blas_record()
            for op_name, op_cases in cases.items():
                for case in op_cases:
                    try:
                        size = write_case(staging / op_name / case.name, op_name, case, seed, commit, blas)
                    except Exception as error:  # any failure of a case: name it (the cause stays chained)
                        raise DumpError(f"{op_name}/{case.name}: {_describe(error)}") from error
                    total += size
                    print(f"{op_name}/{case.name}: {size / 1e6:.1f} MB", flush=True)
        (staging / STAGING_MARKER).unlink()  # --out never holds the marker
        _replace(out, staging)
    finally:
        if staging.exists():
            _remove_tree(staging)
    return total


def _replace(out, staging):
    """Put the complete tree staging in place of out (two renames; out never holds a partial tree)."""
    if not out.exists():
        staging.rename(out)
        return
    old = staging.with_name(staging.name.replace(".partial-", ".old-", 1))
    out.rename(old)
    try:
        staging.rename(out)
    except OSError:
        old.rename(out)
        raise
    _remove_tree(old)


# ---------------------------------------------------------------------------------------------------
# Command line.


def _describe(error):
    """error as one line: a DumpError's message, or any other exception's type and message."""
    text = str(error) if isinstance(error, DumpError) else f"{type(error).__name__}: {error}"
    return " ".join(text.split())


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _non_negative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be a non-negative integer, got {text}")
    return value


def main(argv=None):
    """Parse the command line and dump, or check a dump (--check); return the exit status."""
    parser = argparse.ArgumentParser(prog="python -m ref.dump", description=__doc__.split("\n")[0])
    parser.add_argument("--batch", type=_positive_int, action="append", metavar="B",
                        help="batch size to generate cases for; repeat for several (CONTEXT §1.3); "
                             "required unless --check")
    parser.add_argument("--seed", type=_non_negative_int, help="base seed (default 0)")
    parser.add_argument("--out", type=Path, help="output directory, replaced as a whole (default: cases)")
    parser.add_argument("--check", type=Path, metavar="DIR",
                        help="check the dump in DIR instead of dumping (ref/dump_check.py): print every "
                             "violation and the two S2 report tables; exit 1 on any violation")
    parser.add_argument("--traceback", action="store_true",
                        help="on an error, let the exception propagate with Python's traceback (exit 1) "
                             "instead of printing one line")
    args = parser.parse_args(argv)
    if args.check is not None:
        if args.batch or args.seed is not None or args.out is not None:
            parser.error("--check takes no --batch, --seed or --out")
        return _check(args.check, args.traceback)
    if not args.batch:
        parser.error("the following arguments are required: --batch")
    args.seed = 0 if args.seed is None else args.seed
    args.out = Path("cases") if args.out is None else args.out

    start = time.perf_counter()
    try:
        cases = collect_cases(args.batch)
        total = dump(args.out, cases, args.seed)
    except Exception as error:
        if args.traceback:
            raise
        print(f"ref.dump: error: {_describe(error)}", file=sys.stderr)
        return 1
    count = sum(len(op_cases) for op_cases in cases.values())
    print(f"{count} cases, {total / 1e6:.1f} MB written to {args.out} (seed {args.seed}, batch "
          f"{', '.join(map(str, args.batch))}) in {time.perf_counter() - start:.1f} s")
    return 0


def _check(directory, traceback):
    """--check: ref/dump_check.py's exit status; an unexpected exception is one error line and exit 1."""
    from ref import dump_check  # imported here: it imports this module

    try:
        return dump_check.run(directory)
    except Exception as error:
        if traceback:
            raise
        print(f"ref.dump: error: --check {directory}: {_describe(error)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""Deterministic case dump (CONTEXT §6, §9 S2): fixed seed -> <out>/<op>/<case>/.

    python -m ref.dump --batch 100 --batch 128 [--seed 0] [--out cases]
    python -m ref.dump --check cases

--check checks a dump without writing anything (ref/dump_check.py: every manifest rule, the files
against the manifests and ref/case_spec.py, environment.json, and the fp32 expected outputs against the
fp64 ones within ref/fp32_bounds.py's float32 error bounds) and prints the two S2 report tables.

Every case of ref/case_spec.py (collect_cases over the --batch sizes; --batch is required because the
training batch size is not decided, CONTEXT §1.3) is written to <out>/<op>/<case>/:

- <name>.npy for each input: float inputs as float32 ("<f4"), labels as int32 ("<i4"), drawn by
  Input.draw from the case's own generator (below), or computed from the case's other inputs;
- <name>.f64.npy and <name>.f32.npy for each expected output: the reference (Op.reference) run on the
  stored inputs raised to float64, and run on them as stored (float32; labels stay int32 in both
  runs, params are the case's plain Python numbers, so nothing in the float32 run promotes to
  float64). The dump checks that each run returns its own float dtype (it never casts an output),
  the declared shapes, and outputs that are finite and not all zero; the inputs are read-only
  while the references run, so a reference cannot change what is saved;
- manifest.json (CONTEXT §6), written after the case's .npy files,
  with exactly CONTEXT §6's eight keys: op, case, seed, ref_commit, layout, inputs, expected, params;

and, once for the tree and before the cases, <out>/environment.json: what the files depend on besides
the seed, ref/case_spec.py and the reference code (below).

A name in both "inputs" and "expected" of a manifest is an in-place tensor (CONTEXT §6): the runner starts
the output buffer from that input. Scalar outputs have shape [1], scalar values are "params".

Determinism: everything written is a function of the seed, ref/case_spec.py, the reference code and the
environment that environment.json records, and nothing else, so dumping twice in one environment gives
files with identical hashes (CONTEXT §6):

- Seeding: each case has its own generator, np.random.default_rng(SeedSequence(seed, spawn_key=the
  UTF-8 bytes of "<op>/<case>")), so a case's values depend on the seed and its own name only, not on
  which other cases or batch sizes the same run dumps. Within a case, the inputs are drawn in order;
  an input computed from others (ref/case_spec.py's BatchStatistic) takes no random numbers.
- BLAS: NumPy's BLAS runs with one thread while the references run (threadpoolctl, a dev dependency;
  the GEMM results change in the last bit with the thread count). threadpoolctl sets the limit at run
  time, so it holds also when NumPy was imported earlier (unlike an environment variable set before
  import), and the dump checks that every BLAS library reports one thread.
- Files: np.save(..., allow_pickle=False) of C-contiguous little-endian arrays (.npy format 1.0; the
  header is a fixed function of dtype and shape for a given NumPy). manifest.json and environment.json
  have a fixed key order and fixed layout, end with a newline, and hold no time, host, user or path.
  JSON numbers are Python's shortest round-trip repr: a float param that is a float32 value (Adam's
  lr_t, one_minus_beta1, one_minus_beta2) is written as the shortest decimal that parses back to
  exactly that double, which is exactly the float32 value; parsing it as a double and casting, or
  parsing it directly as a float32 (strtof, from_chars), both give the float32 value bit for bit.

environment.json holds ENVIRONMENT_KEYS in this order (CONTEXT §6: not in the manifests; --check
validates it and compares it with the environment it runs in, as information only):

- "python": {"implementation": "CPython", "version": "3.12.12"}: platform.python_implementation() and
  platform.python_version() (major.minor.micro, and a pre-release tag if any). Another interpreter or
  version shows; build details (compiler, build date), which do not change a computed value, are left
  out, so that one environment writes one file.
- "numpy": numpy.__version__, the full version string.
- "numpy_dispatch": for exp and log (DISPATCHED: the only functions the references call whose results
  are not correctly rounded, in the softmax), the SIMD target NumPy runs for float32 and for float64
  arrays, as numpy.lib.introspect.opt_func_info reports it ("current"), e.g. X86_V3 (AVX2) or X86_V4
  (AVX-512): each target has its own code, with its own last bits. If a target is the baseline, NumPy
  may call the C library's exp and log, whose version is not recorded.
- "blas": NumPy's BLAS libraries as threadpoolctl reports them, without anything that differs from
  run to run (thread count, file path): internal_api, prefix, version, threading_layer, architecture
  (the CPU kernel OpenBLAS selects, which decides the last bits of the GEMM results).
Not recorded: the byte order (the files are little-endian on any machine) and anything naming the
machine.

Contract notes: what a kernel must do that the manifests do not say (ref/case_spec.py has the details).

- Every op: float inputs float32, labels int32; every output float32; 4-D tensors NCHW, 2-D tensors
  row-major as the book's np.dot sees them ((B*576, 30) tensors are NHWC flattened to rows); a name in
  both "inputs" and "expected" is in place. "params" are numbers only, read as float32 or int64; saxpy's
  a and the integer window geometry are used as given. Constants of the book's formulas are not params:
  BatchNorm's epsilon 1e-6, Adam's eps 1e-7, cross-entropy's log(y + 1e-7) (its gradient,
  (y - onehot(t)) / B, leaves the 1e-7 out).
- op01_relu_bwd: the gradient is 0 at x = 0 (the book's mask is x <= 0).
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
- op03_bn_fwd: outputs out and, per channel, the batch statistics out was normalized with: mean, and
  var, the biased variance (the mean of the squared deviations over the channel's N*H*W elements)
  before epsilon is added.
- op03_bn_bwd: uses the inputs mean and var as the statistics and does not recompute them from x:
  xc = x - mean, std = sqrt(var + 1e-6), in float32 sqrt(var + float32(1e-6)), xn = xc / std. They hold
  op03_bn_fwd's fp64 mean and var of this x rounded to float32, and the expected outputs are the book's
  backward pass driven by exactly these values (dx is still the training-mode gradient through the
  mean and the variance). On these cases statistics recomputed from x come out the same (the grid,
  below), so the cases cannot catch a kernel that recomputes them. With ordinary inputs dbeta (the sum
  of dout) does not use the statistics and cannot change; dx of a kernel that recomputes them with
  sequential float32 sums would stand out; dgamma would not be reliably separated from a correct
  kernel's.
- op03_bn_fwd, op03_bn_bwd cases (benign_b<B>, stress_b<B>): judged against the fp64 files (CONTEXT §6).
  Their x lies on an exact grid (ref/case_spec.py, ChannelGrid): every float32 sum of a
  channel's values or squared deviations is exact in any order, so a two-pass mean and variance, with
  sequential or pairwise sums, are exact up to the rounding of one division, and a wrong variance
  convention or epsilon stands out. A correct kernel that does not sum the values as they are
  (Welford's update divides at every step) is off by its own rounding and may fail these cases. The
  exactness bounds the batch size: stress up to B = 148, benign up to about 450 (where the sum of
  k**2 reaches 2**24); a larger B raises.
- op04_gemm_tn, op04_gemm_nt, int_gemm_nn: c = a.T @ b, a @ b.T, a @ b; each operand is stored as the
  model stores the tensor it stands for (an operand the product uses transposed is not stored
  transposed).
- op05_im2col, op05_col2im: rows are output positions (n, out row, out column), columns (channel,
  filter row, filter column).
- int_maxpool_bwd: a window's whole gradient goes to its first maximum in row-major window order
  (np.argmax), also where the maximum is tied (every 5th window holds a tie).

ref_commit is `git rev-parse HEAD` of the repository holding this file, with "-dirty" appended when
`git status --porcelain` lists anything: a tracked file changed relative to HEAD, staged or not, or an
untracked file that .gitignore does not exclude, either of which can make the files differ from what
that commit dumps. Ignored paths (cases/, out/, build/, .venv/, and the staging directories next to
cases/) do not count. The dump stops with an error outside a git work tree, in a repository without a
commit, and when --out lies inside the repository without being ignored by git (the dump would make
the next run's ref_commit dirty).

The --out directory belongs to the dump: a run writes a complete new tree into a staging directory
next to it and only after every case has been written puts it in place of --out, so --out never holds
files of an earlier run, nor a partial tree. The dump deletes nothing it did not write: an existing
--out is replaced only if it is empty or a previous dump, which means that every entry under it is one
of these, with no symbolic link and nothing else anywhere: environment.json at the top, a regular file
holding a record of ENVIRONMENT_KEYS (environment_problem); <op>/ for an op of ref/case_spec.py;
<op>/<case>/; <op>/<case>/manifest.json, valid JSON whose "op" and "case" are those directory names;
and .npy files in <op>/<case>/ that this manifest names. Anything else stops the dump with an error
naming the first such path, and nothing is deleted. On an error --out is left as it was. Two dumps
must not run into the same --out at once.

Staging. The staging directory is .<out>.partial-<random> (made by tempfile.mkdtemp), and the first
thing written into it is the marker file .ref-dump-staging (STAGING_MARKER) holding exactly
STAGING_MARKER_TEXT, written as .ref-dump-staging.tmp and renamed (os.replace), so that it is either
missing or complete; the new tree is its subdirectory new/. When every case is written, the run moves
--out (if it exists) to <staging>/old, then <staging>/new to --out, and then removes the staging
directory with old/ in it. So at every moment --out is the previous tree, missing (between the two
renames), or the complete new tree; every directory the run made or moved aside is inside its marked
staging directory; and no tree the dump writes holds the marker. (Earlier versions of ref.dump moved
the previous --out to .<out>.old-<random> during the swap, a directory without a marker; this version
makes none.)

Leftovers. A run that is killed (SIGKILL, power loss) leaves its staging directory behind. The next run
into the same --out looks at every directory next to it named .<out>.partial-* or .<out>.old-*
(_staging_names), and removes one only if all of these hold (_staging_problem):
1. It carries the marker: <dir>/.ref-dump-staging is a regular file (not a symbolic link) holding
   exactly STAGING_MARKER_TEXT. A directory without it is never removed, whatever its name, its shape
   or its contents; the marker is what says that ref.dump made the directory.
2. Its other entries are new/ and old/ (either or both, or none), real directories.
3. Every entry under new/ and old/ passes the rule for --out above, with these additions for a tree
   that a killed run was writing or removing: empty op and case directories; and in new/ also an
   empty environment.json (created, not yet written) and case directories without manifest.json, or
   with an empty one, that hold only files that ref/case_spec.py's case of that <op>/<case> makes the
   dump write (<input>.npy, <output>.f64.npy, <output>.f32.npy), whatever their contents (a file may
   be cut short). This keeps the removal from deleting anything put into the directory by someone
   else after the run was killed.
Anything else leaves the whole directory in place, and the run prints its name and the first thing it
cannot account for (not an error): no marker or another marker text, another entry next to the marker,
a non-empty manifest.json or environment.json that does not parse or is not the dump's (even in new/,
where the killed run may have been writing it: the dump cannot tell its own cut-short file from someone
else's; it computes the text before creating the file, so only a kill during the write itself leaves
one), a file that neither the case's manifest nor (in new/, without one) ref/case_spec.py names, a
symbolic link. Apart from the marker, manifest.json and environment.json, the dump reads no file's
contents (an .npy file counts as the dump's by its name alone). Left in place, for whoever made them to
remove: an .old-* directory of an earlier version (it has no marker), and a staging directory whose
run was killed in the moment between creating it and renaming the finished marker into place (empty,
or holding only .ref-dump-staging.tmp, complete or cut short); the run names such a directory as one
whose marker was never completed. A directory without the complete marker is not removed even then.

The dump removes a staging directory (its own after the swap or after an error, or an accepted leftover)
only after checking it with the same rule (so even something put into --out while the run was writing
is not deleted; the run then leaves its staging directory in place and names it), and in an order that
keeps the rule true at every step: in each tree, every case directory's .npy files, then its
manifest.json, then the case directory, then the op directory, environment.json in name order with the
op directories; new/ and old/ before the marker; the marker last, then the directory.

Exit status: 0 on success; 1 on any error, reported as one line "ref.dump: error: ..." on stderr
(naming the op and case when a case failed), or with Python's traceback under --traceback; 2 on a
usage error. With --check: 0 when no rule is violated and at least one case was checked, 1 otherwise.
"""

import argparse
import glob
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from numpy.lib import introspect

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
# The top-level file of a dump tree and its keys (module docstring).
ENVIRONMENT_FILE = "environment.json"
ENVIRONMENT_KEYS = ("python", "numpy", "numpy_dispatch", "blas")
PYTHON_KEYS = ("implementation", "version")
# NumPy functions the references call whose float results depend on the SIMD code NumPy dispatches to,
# and the array types recorded for them (label, opt_func_info's signature).
DISPATCHED = ("exp", "log")
DISPATCH_TYPES = (("float32", "ff"), ("float64", "dd"))
# What environment.json records of each BLAS library threadpoolctl finds; num_threads and filepath are
# left out because they differ between runs and machines without changing the results.
BLAS_KEYS = ("internal_api", "prefix", "version", "threading_layer", "architecture")
# The marker of a staging directory and its exact text (module docstring, Staging and Leftovers): what
# lets a later run tell a killed run's staging directory from someone else's directory.
STAGING_MARKER = ".ref-dump-staging"
STAGING_MARKER_TEXT = "A staging directory of ref.dump; see Leftovers in ref/dump.py.\n"
STAGING_MARKER_TEMPORARY = STAGING_MARKER + ".tmp"  # written first, then renamed to STAGING_MARKER
STAGING_NEW, STAGING_OLD = "new", "old"  # the new tree; the previous --out during the swap
BATCH_SUFFIX = re.compile(r".*_b([1-9][0-9]*)")  # a case name of ref/case_spec.py that depends on B


class DumpError(Exception):
    """A condition that stops the dump; main() prints it and exits 1."""


# ---------------------------------------------------------------------------------------------------
# Provenance: ref_commit and the environment record.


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


def numpy_dispatch():
    """{function: {"float32": target, "float64": target}} for DISPATCHED: the SIMD target NumPy runs."""
    record = {}
    for name in DISPATCHED:
        info = introspect.opt_func_info(func_name=f"^{name}$").get(name, {})
        try:
            record[name] = {label: info[signature]["current"] for label, signature in DISPATCH_TYPES}
        except KeyError as error:
            raise DumpError(f"numpy.lib.introspect.opt_func_info reports no dispatch target for {name} "
                            f"{error}") from error
    return record


def environment():
    """The record environment.json holds (module docstring), keys in ENVIRONMENT_KEYS order.

    Call it inside the one-thread BLAS limit (blas_record).
    """
    return {
        "python": {"implementation": platform.python_implementation(), "version": platform.python_version()},
        "numpy": np.__version__,
        "numpy_dispatch": numpy_dispatch(),
        "blas": blas_record(),
    }


def _is_string_record(value, keys):
    """A JSON object with exactly the given keys, each a string."""
    return isinstance(value, dict) and sorted(value) == sorted(keys) and all(
        isinstance(item, str) for item in value.values())


def _is_blas(value):
    """A non-empty list of objects with exactly BLAS_KEYS, each a string or null."""
    return isinstance(value, list) and bool(value) and all(
        isinstance(lib, dict) and sorted(lib) == sorted(BLAS_KEYS)
        and all(item is None or isinstance(item, str) for item in lib.values()) for lib in value)


def environment_problem(content):
    """Why content (parsed JSON) is not a record that environment() makes, or None if it is one."""
    if not isinstance(content, dict):
        return f"a JSON {type(content).__name__}, not an object"
    missing = [key for key in ENVIRONMENT_KEYS if key not in content]
    extra = [key for key in content if key not in ENVIRONMENT_KEYS]
    if missing or extra:
        return "; ".join(part for part in (missing and f"missing {', '.join(map(repr, missing))}",
                                           extra and f"unexpected {', '.join(map(repr, extra))}") if part)
    if not _is_string_record(content["python"], PYTHON_KEYS):
        return f'"python" is not an object of strings with keys {list(PYTHON_KEYS)}'
    if not isinstance(content["numpy"], str):
        return '"numpy" is not a string'
    dispatch, labels = content["numpy_dispatch"], [label for label, _ in DISPATCH_TYPES]
    if not (isinstance(dispatch, dict) and sorted(dispatch) == sorted(DISPATCHED)
            and all(_is_string_record(targets, labels) for targets in dispatch.values())):
        return f'"numpy_dispatch" is not {{function: {{type: target}}}} for {list(DISPATCHED)} and {labels}'
    if not _is_blas(content["blas"]):
        return f'"blas" is not a non-empty list of records with keys {list(BLAS_KEYS)}'
    return None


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
        array = spec.draw(rng, inputs)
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


def manifest(op_name, case, seed, commit):
    """The manifest of one case as a dict, in the key order it is written: CONTEXT §6's eight keys."""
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
    }


def _json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(", ", ": "))


def manifest_text(content):
    """content (a manifest, or the environment record) as JSON text: one line per top-level key, and
    per entry of a non-empty dict or list value; everything below that on one line. Ends with a
    newline."""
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


def _write_text(path, text):
    """Write text (computed before the file is created) to the new file path, ASCII, LF."""
    with open(path, "x", encoding="ascii", newline="\n") as file:
        file.write(text)


def _save(path, array, dtype):
    """np.save to a new file; array must already have dtype (little-endian) and be C-contiguous."""
    if array.dtype != dtype or not array.flags.c_contiguous:
        raise DumpError(f"{path.name}: {array.dtype}, C-contiguous {array.flags.c_contiguous}; "
                        f"expected {dtype.str}, C order")
    with open(path, "xb") as file:
        np.save(file, array, allow_pickle=False)


def write_case(case_dir, op_name, case, seed, commit):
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
    _write_text(case_dir / "manifest.json", manifest_text(manifest(op_name, case, seed, commit)))
    return sum(path.stat().st_size for path in case_dir.iterdir())


# ---------------------------------------------------------------------------------------------------
# The output tree, staging and leftovers.


def _staging_names(out):
    """Glob patterns of the directories next to out that may be a dump's staging directory: this
    version's .<out>.partial-*, and .<out>.old-*, which earlier versions used during the swap."""
    prefix = glob.escape(f".{out.name}.")
    return (prefix + "partial-*", prefix + "old-*")


def _regular(path):
    """A regular file, not a symbolic link."""
    return path.is_file() and not path.is_symlink()


def _is_empty_file(path):
    return _regular(path) and path.stat().st_size == 0


def _is_marker(path):
    """path is a regular file holding exactly STAGING_MARKER_TEXT."""
    text = STAGING_MARKER_TEXT.encode("ascii")
    return _regular(path) and path.stat().st_size == len(text) and path.read_bytes() == text


def _manifest_files(case_dir, op_name):
    """(the .npy file names the manifest of case_dir names, None), or (None, why it is not the
    manifest a dump writes there)."""
    path = case_dir / "manifest.json"
    if not _regular(path):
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


def _environment_file_problem(path, writing):
    """Why the top-level entry path (named ENVIRONMENT_FILE) is not the dump's, or None."""
    if not _regular(path):
        return "a symbolic link" if path.is_symlink() else "not a regular file"
    if writing and _is_empty_file(path):
        return None  # created, not yet written, by a killed run
    try:
        problem = environment_problem(json.loads(path.read_bytes()))
    except ValueError:  # not JSON, not UTF-8
        problem = "not JSON"
    return f"not the dump's environment record ({problem})" if problem else None


def _foreign_entry(tree, partial=False, writing=False):
    """(path relative to tree, reason) of the first entry a dump does not write; None if there is none.

    A dump writes ENVIRONMENT_FILE at the top (a record that environment() makes), <op>/ for ops of OPS,
    <op>/<case>/, <op>/<case>/manifest.json naming that op and case, and the .npy files in <op>/<case>/
    that this manifest names; nothing else, and no symbolic link (the rule for --out). partial: tree is
    new/ or old/ of a marked staging directory (module docstring, Leftovers), where a killed run may
    have left empty op and case directories. writing: tree is new/, which may also hold an empty
    ENVIRONMENT_FILE and case directories without manifest.json (or with an empty one) that hold only
    files ref/case_spec.py's case of that name makes the dump write.
    """
    for op_dir in sorted(tree.iterdir()):
        if op_dir.name == ENVIRONMENT_FILE:
            problem = _environment_file_problem(op_dir, writing)
            if problem:
                return op_dir.name, problem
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
            if partial and not entries:
                continue  # an empty case directory holds nothing
            owned, reason = _manifest_files(case_dir, op_dir.name)
            if owned is None:
                manifest_path = case_dir / "manifest.json"
                present = manifest_path.exists() or manifest_path.is_symlink()
                if not writing or (present and not _is_empty_file(manifest_path)):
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
                    return f"{where}/{entry.name}", ("a file that the case's manifest.json (or, in new/ of a "
                                                     "staging directory without one, ref/case_spec.py) does "
                                                     "not name")
    return None


def _staging_problem(staging):
    """(path relative to staging, reason) of the first thing that keeps staging from being removed as a
    staging directory of the dump (module docstring, Leftovers: marker, entries, ownership); None if
    nothing does."""
    if staging.is_symlink() or not staging.is_dir():
        return "", "not a directory"
    if not _is_marker(staging / STAGING_MARKER):
        entries = sorted(entry.name for entry in staging.iterdir())
        if entries in ([], [STAGING_MARKER_TEMPORARY]):
            return STAGING_MARKER, ("missing: a run was killed before its marker was complete (the directory "
                                    f"holds {'nothing' if not entries else 'only ' + STAGING_MARKER_TEMPORARY}); "
                                    "a directory without the complete marker is never removed: remove it yourself")
        return STAGING_MARKER, ("missing, or not a regular file holding ref.dump's marker text; a directory "
                                "the dump did not mark is never removed")
    for entry in sorted(staging.iterdir()):
        if entry.name == STAGING_MARKER:
            continue
        if entry.name not in (STAGING_NEW, STAGING_OLD) or entry.is_symlink() or not entry.is_dir():
            return entry.name, f"not a {STAGING_NEW}/ or {STAGING_OLD}/ directory, the only other entries of " \
                               "a staging directory"
        foreign = _foreign_entry(entry, partial=True, writing=entry.name == STAGING_NEW)
        if foreign:
            return f"{entry.name}/{foreign[0]}", foreign[1]
    return None


def _describe_problem(staging, problem):
    where, reason = problem
    return f"left {staging.name} in place: " + (f"{where}: " if where else "") + reason


def _remove_leftovers(out):
    """Remove the staging directories that killed runs into out left next to it, if they pass
    _staging_problem (module docstring, Leftovers); leave any other one in place and say so."""
    for pattern in _staging_names(out):
        for leftover in sorted(out.parent.glob(pattern)):
            problem = _staging_problem(leftover)
            if problem:
                print(_describe_problem(leftover, problem))
                continue
            _remove_staging(leftover)
            print(f"removed {leftover.name}, left by an interrupted dump")


def _remove_tree(tree):
    """Delete a dump tree in an order that keeps what is left acceptable to _foreign_entry(partial=True)
    if the deletion is interrupted: in each case directory the .npy files (and anything else), then
    manifest.json, then the directory; then the op directory; the top-level files (ENVIRONMENT_FILE)
    in name order with the op directories; then tree itself."""
    for op_dir in sorted(tree.iterdir()):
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
    tree.rmdir()


def _remove_staging(staging):
    """Delete a staging directory that passed _staging_problem: new/ and old/, then the marker, then
    the directory, so that an interrupted deletion leaves a directory that still passes."""
    for name in (STAGING_NEW, STAGING_OLD):
        if (staging / name).is_dir():
            _remove_tree(staging / name)
    (staging / STAGING_MARKER).unlink()
    staging.rmdir()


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
    """A new staging directory next to out (module docstring, Staging): the marker, then an empty new/,
    with the permissions a plain mkdir would give."""
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.partial-", dir=out.parent))
    umask = os.umask(0)
    os.umask(umask)
    staging.chmod(0o777 & ~umask)
    temporary = staging / STAGING_MARKER_TEMPORARY
    with open(temporary, "x", encoding="ascii", newline="\n") as file:
        file.write(STAGING_MARKER_TEXT)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, staging / STAGING_MARKER)  # atomic: no marker, or the complete one
    (staging / STAGING_NEW).mkdir()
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
    new = staging / STAGING_NEW
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            _write_text(new / ENVIRONMENT_FILE, manifest_text(environment()))
            total = (new / ENVIRONMENT_FILE).stat().st_size
            for op_name, op_cases in cases.items():
                for case in op_cases:
                    try:
                        size = write_case(new / op_name / case.name, op_name, case, seed, commit)
                    except Exception as error:  # any failure of a case: name it (the cause stays chained)
                        raise DumpError(f"{op_name}/{case.name}: {_describe(error)}") from error
                    total += size
                    print(f"{op_name}/{case.name}: {size / 1e6:.1f} MB", flush=True)
        _replace(out, staging)
    finally:
        if staging.exists():
            problem = _staging_problem(staging)
            if problem:
                print(_describe_problem(staging, problem))
            else:
                _remove_staging(staging)
    return total


def _replace(out, staging):
    """Put staging/new in place of out: out (if it exists) to staging/old, then staging/new to out, so
    that out is never a partial tree and nothing the run moves is ever outside the marked staging
    directory. If the second rename fails, old goes back to out."""
    new, old = staging / STAGING_NEW, staging / STAGING_OLD
    if out.exists():
        out.rename(old)
    try:
        new.rename(out)
    except OSError:
        if old.exists():
            old.rename(out)
        raise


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

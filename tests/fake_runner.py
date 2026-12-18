"""Fake runner: the runner command line of CONTEXT §7 implemented with numpy, so that the test harness
can be checked without any GPU (the numpy fake runner of CONTEXT §9 S3). It is the runner of
`--backends=fake`.

    python tests/fake_runner.py run <op> --variant <v> --case <case_dir> --out <out_dir> \\
        [--warmup 10] [--iters 100]
    python tests/fake_runner.py list
    python tests/fake_runner.py info

Registry: every op of ref.case_spec.OPS with the variants stub, passthrough and zeros, each of the kind of
the same name (stub: CONTEXT §1.1; passthrough, zeros: CONTEXT §5), precision fp32, determinism det.

- list: one line per registered pair, "op variant kind precision determinism", sorted: CONTEXT §7's
  (op, variant) pairs with the columns the tests read, the kind (which result to expect) and the
  precision and determinism (the tolerance key of CONTEXT §8).
- info: "key: value" lines; there is no device.
- run, by kind:
  - stub: the not-implemented path. It prints BK_NOT_IMPLEMENTED op=<op> variant=<v> as the last line of
    stderr and exits 2, before it reads the case or touches --out: a stub run writes nothing, so it
    deletes nothing. The line (SENTINEL) tells not implemented from any other exit 2 (a common code for
    usage errors): the tests take an exit 2 for an xfail only with that line last on stderr
    (tests/conftest.py).
  - passthrough: writes each output's fp32 expected values (<name>.f32.npy of the manifest), bit for bit.
  - zeros: writes zeros of each output's manifest shape.
  Only passthrough reads expected-output files; zeros takes the shapes from the manifest. Both check
  the inputs' .npy headers against the manifest (a real runner uploads the inputs) without using
  their values. Neither has an iteration loop, so --warmup and --iters only have to be valid.

A run that is not a stub, in this order:

1. delete <out>/timing.json, the mark of a complete run, so that a run that fails leaves none behind;
2. read and check manifest.json (below);
3. delete <out>/<name>.npy for every output the manifest names (the files this run will write),
   so that none from an earlier run survives a failure in the steps that follow;
4. check the .npy files the run reads against the manifest, and read the fp32 expected values
   (passthrough);
5. create <out> if needed, write <name>.npy for every output (float32, manifest shape, C order), in the
   manifest's order. zeros allocates its outputs from the manifest shapes only after every check: an
   in-place output's shape is its input's (step 2), which matches the input file (step 4); the shape of
   any other output has nothing to be checked against in a zeros run and is held to SHAPE_LIMITS
   (step 2), so that a wrong manifest cannot make the runner allocate and write terabytes;
6. write timing.json last (it marks a complete run, step 1), with CONTEXT §7's keys in its order: backend
   "fake", op, variant, case (the manifest's), timer "none", warmup (the --warmup given), iters_ms [],
   median_ms null, host_wall_ms null (a kind without an iteration loop measures no time). No "power_state" or
   "comparable": like bk_cuda and bk_vk in a run that times nothing, it has no times for them to qualify, and it has
   no device.

The manifest check rejects: a manifest.json that is missing, not a regular file (a FIFO or a device, which
would make reading block or never end), larger than MANIFEST_BYTES_LIMIT, not UTF-8 (UTF-16 and a byte order mark
included, which json.loads would take from bytes), not JSON or not a JSON object (also JSON nested too deeply to
parse, a key repeated in an object, a string with an unpaired surrogate, an integer of more than 4300 digits:
Python's own limit); keys other than exactly CONTEXT §6's eight (a missing key and an unknown key are both
errors); "op" other than the op run; "case" not a non-empty string, "seed" not a non-negative int,
"ref_commit" not a string, "layout" not NCHW; "inputs" or "expected" not an object, an entry whose keys
are not exactly {file, dtype, shape} or {fp64, fp32, shape}, a tensor name not of letters, digits and _,
a file (file, fp64, fp32) not a bare file name (no directory part, not "." or "..", no NUL), a dtype
other than float32 or int32, a shape not a list of non-negative ints (a bool or a float is not an int),
a shape beyond SHAPE_LIMITS; an empty "expected"; an in-place tensor (a name in both inputs and
expected, CONTEXT §6) whose input is not float32 or whose two shapes differ; tensors of more than
CASE_ELEMENTS_LIMIT elements in all; "params" not an object of finite numbers (a bool is not a number). An .npy
file is rejected if it is missing, not a regular file, not .npy format 1.0 (what the dump writes and the runners
read), stored in Fortran order, of another shape or dtype than the manifest says ("<f4" for float32 and the fp32
files, "<i4" for int32), or of another size than its header implies. These are the C++ runners' rules as well
(tests/test_runner_bad_cases.py holds both to them); where those are stricter, that module's STRICTER says so.

Exit codes (CONTEXT §7): 0 success, every output written; 2 not implemented, with the sentinel as
the last line of stderr; 1 everything else: a usage error (also --iters < 1, --warmup < 0, an empty op, --variant,
--case or --out (an empty --out would name the current directory), --spec, which only bk_vk accepts, --measure,
which only bk_cuda and bk_vk accept (the fake runner times nothing, so it has no measurement mode), and
--selftest, planned for the C++ runners only), a pair that is not
registered, --out naming the case directory, a manifest or .npy check that fails, an error reading the
case or writing the outputs, running out of memory. Every error is one line "fake_runner: error:
<reason>" as the last line of stderr (a usage error prints the usage before it), of bounded length
whatever the manifest holds: quoted values are shortened and the line is cut after MAX_MESSAGE
characters. run prints nothing on stdout.

Dependencies: the standard library, numpy, and ref.case_spec for OPS, which imports repository code
(ref.dlfs, ref.model) that itself needs numpy only. Deterministic: the outputs and timing.json depend on
the arguments and the case files only.
"""

import argparse
import json
import math
import os
import re
import reprlib
import stat
import sys
from pathlib import Path

# The runner does no linear algebra. Without this, NumPy's OpenBLAS starts one spinning thread per core
# when it is loaded: about 1 s of CPU time per run on a 24-core machine, and the harness starts the
# runner once per (op, variant, case). Set before NumPy is imported; an explicit setting is kept.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

# Run as a script (python tests/fake_runner.py), sys.path[0] is tests/; ref/ is a package of the repository
# root and is not installed (pyproject.toml).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ref.case_spec import OPS  # noqa: E402  (after the sys.path entry it needs)

PROG = "fake_runner"
BACKEND = "fake"
VARIANTS = ("stub", "passthrough", "zeros")  # each the kind of the same name
PRECISION = "fp32"
DETERMINISM = "det"
REGISTRY = {(op, variant): variant for op in OPS for variant in VARIANTS}  # (op, variant) -> kind
INFO = {"backend": BACKEND, "device_name": "none"}

SENTINEL = "BK_NOT_IMPLEMENTED op={op} variant={variant}"  # a stub's last stderr line (module docstring)
TIMING_FILE = "timing.json"

MANIFEST_FILE = "manifest.json"
MANIFEST_KEYS = ("op", "case", "seed", "ref_commit", "layout", "inputs", "expected", "params")  # CONTEXT §6
INPUT_KEYS = ("file", "dtype", "shape")
EXPECTED_KEYS = ("fp64", "fp32", "shape")
LAYOUT = "NCHW"
INPUT_DTYPES = {"float32": np.dtype("<f4"), "int32": np.dtype("<i4")}
OUTPUT_DTYPE = np.dtype("<f4")  # every output, and the fp32 expected files
NAME = re.compile(r"[A-Za-z0-9_]+")

# Limits on every manifest shape (a check of this runner, not of the contract): at most 32 dimensions
# (NumPy 1's limit; the cases have at most 4) and at most 2**30 elements in a dimension and in the
# tensor, 4 GiB as float32: about 10 times the larger case ref/case_spec.py suggests for performance
# measurements (512 x 64 x 56 x 56), and 256 times the largest dumped tensor (saxpy n4x, 2**22).
SHAPE_LIMITS = {"rank": 32, "elements": 2**30}
# At most 2**30 elements in all the tensors of a case (inputs and expected outputs), 4 GiB as float32: about ten
# tensors of the performance case ref/case_spec.py gives as an example, (512, 64, 56, 56); the C++ runners' limit,
# which bounds their device buffers, host memory and output files.
CASE_ELEMENTS_LIMIT = 2**30
# The manifests are a few hundred bytes; a larger file is refused before it is read and parsed.
MANIFEST_BYTES_LIMIT = 2**20

# An error message is one line, however large the values a manifest or the command line holds: every value
# it quotes is shortened (_show), and the line is cut after MAX_MESSAGE characters (_one_line), which also
# bounds the paths it names.
MAX_MESSAGE = 1000
_SHORT_REPR = reprlib.Repr(maxlevel=3, maxdict=6, maxlist=6, maxstring=60, maxlong=40, maxother=60)


def _show(value):
    """repr(value), shortened."""
    try:
        return _SHORT_REPR.repr(value)
    except ValueError:  # an int beyond Python's int-to-str digit limit
        return f"<{type(value).__name__}>"


def _one_line(text):
    text = " ".join(str(text).splitlines())
    if len(text) > MAX_MESSAGE:
        text = f"{text[:MAX_MESSAGE]}... ({len(text) - MAX_MESSAGE} more characters)"
    return text


class RunnerError(Exception):
    """An error that ends the run with exit 1 and its message as one line on stderr."""


class _Parser(argparse.ArgumentParser):
    """argparse with exit 1 for usage errors (argparse exits 2, the not-implemented code here)."""

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{PROG}: error: {_one_line(message)}\n")


def _parsers():
    parser = _Parser(prog=PROG, allow_abbrev=False,
                     description="Fake runner: the runner command line implemented with numpy.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="{run,list,info}")
    run = commands.add_parser("run", allow_abbrev=False, help="run one variant of an op on one case")
    run.add_argument("op")
    run.add_argument("--variant", required=True)
    run.add_argument("--case", required=True, metavar="CASE_DIR")
    run.add_argument("--out", required=True, metavar="OUT_DIR")
    run.add_argument("--warmup", type=int, default=10)
    run.add_argument("--iters", type=int, default=100)
    run.add_argument("--spec", action="append", metavar="ID=VALUE", help="rejected: only bk_vk accepts it")
    run.add_argument("--measure", action="store_true", help="rejected: only bk_cuda and bk_vk accept it")
    commands.add_parser("list", allow_abbrev=False, help="print the registered (op, variant) pairs")
    commands.add_parser("info", allow_abbrev=False, help="print key: value facts")
    return parser, run


# ---------------------------------------------------------------------------------------------------
# The case.


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _check_shape(where, shape):
    """A list of non-negative ints within SHAPE_LIMITS. The rank goes first and the product last, over at
    most SHAPE_LIMITS["rank"] dimensions of at most SHAPE_LIMITS["elements"] each, so that the check takes
    no time on a shape of a million dimensions and never formats an unbounded int."""
    if not isinstance(shape, list):
        raise RunnerError(f"{where} shape {_show(shape)} is not a list")
    if len(shape) > SHAPE_LIMITS["rank"]:
        raise RunnerError(f"{where} shape has rank {len(shape)}, beyond the fake runner's limit of rank "
                          f"{SHAPE_LIMITS['rank']}")
    if not all(_is_int(n) and n >= 0 for n in shape):
        raise RunnerError(f"{where} shape {_show(shape)} is not a list of non-negative ints")
    if any(n > SHAPE_LIMITS["elements"] for n in shape) or math.prod(shape) > SHAPE_LIMITS["elements"]:
        raise RunnerError(f"{where} shape {_show(shape)} has more than {SHAPE_LIMITS['elements']} elements "
                          "(in a dimension or in all), beyond the fake runner's limit")


def _is_file_name(value):
    """A file name in the case directory: no directory part (so not absolute), not "." or "..", no NUL."""
    return (isinstance(value, str) and value not in ("", ".", "..") and "\0" not in value
            and Path(value).name == value)


def _tensors(where, manifest, section, keys):
    """The entries of manifest[section], each checked to have exactly keys, a tensor name and a shape."""
    entries = manifest[section]
    if not isinstance(entries, dict):
        raise RunnerError(f'{where}: "{section}" is not an object')
    for name, entry in entries.items():
        if not NAME.fullmatch(name):
            raise RunnerError(f"{where}: {section} name {_show(name)} is not letters, digits and _")
        if not isinstance(entry, dict) or sorted(entry) != sorted(keys):
            found = sorted(entry) if isinstance(entry, dict) else type(entry).__name__
            raise RunnerError(f"{where}: {section} {_show(name)} has keys {_show(found)}, "
                              f"expected {sorted(keys)}")
        _check_shape(f"{where}: {section} {_show(name)}", entry["shape"])
    return entries


def regular_file(path):
    """os.stat(path), which must be a regular file (a symbolic link is followed); RunnerError otherwise. Opening a
    FIFO without a writer would block, and reading a device need not end. The check comes before the file is
    opened, so a file replaced in between is not caught; that race does not matter for a test double, and the C++
    runners open without blocking and check what they opened."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        raise RunnerError(f"{path}: missing") from None
    except OSError as error:
        raise RunnerError(f"{path}: {error.strerror or error}") from None
    if stat.S_ISDIR(info.st_mode):
        raise RunnerError(f"{path}: Is a directory")
    if not stat.S_ISREG(info.st_mode):
        raise RunnerError(f"{path}: not a regular file")
    return info


def _no_repeated_key(pairs):
    """object_pairs_hook of json.loads: a key repeated in an object is an error (json keeps the last)."""
    keys = set()
    for key, _ in pairs:
        if key in keys:
            raise ValueError(f"key {_show(key)} repeated in an object")
        keys.add(key)
    return dict(pairs)


def _check_strings(value):
    """ValueError for a string with an unpaired surrogate (a \\u escape of half a pair), which has no UTF-8 form;
    without recursion, so that any depth json.loads read is walked."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            item.encode("utf-8")  # UnicodeEncodeError, a ValueError
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item)
            stack.extend(item.values())


def read_manifest(case_dir, op):
    """The case's manifest as a dict, checked as the module docstring says."""
    where = case_dir / MANIFEST_FILE
    size = regular_file(where).st_size
    if size > MANIFEST_BYTES_LIMIT:
        raise RunnerError(f"{where}: {size} bytes, more than the limit of {MANIFEST_BYTES_LIMIT}")
    try:
        data = where.read_bytes()
    except OSError as error:
        raise RunnerError(f"{where}: {error.strerror or error}") from None
    try:
        # UTF-8, as the dump writes it: json.loads(bytes) would also take UTF-16 and UTF-32 and a byte order mark,
        # and json.loads(str) refuses a leading byte order mark.
        manifest = json.loads(data.decode("utf-8"), object_pairs_hook=_no_repeated_key)
        _check_strings(manifest)
    except ValueError as error:  # UnicodeDecodeError and UnicodeEncodeError included
        raise RunnerError(f"{where}: not JSON ({error})") from None
    except RecursionError:
        raise RunnerError(f"{where}: JSON nested too deeply to parse") from None
    if not isinstance(manifest, dict):
        raise RunnerError(f"{where}: a JSON {type(manifest).__name__}, not an object")

    missing = [key for key in MANIFEST_KEYS if key not in manifest]
    unknown = [key for key in manifest if key not in MANIFEST_KEYS]
    if missing or unknown:
        problems = ([f"missing keys {_show(missing)}"] if missing else []) + (
            [f"unknown keys {_show(unknown)}"] if unknown else [])
        raise RunnerError(f"{where}: {', '.join(problems)}")
    if manifest["op"] != op:
        raise RunnerError(f'{where}: "op" is {_show(manifest["op"])}, the run is for {_show(op)}')
    if not (isinstance(manifest["case"], str) and manifest["case"]):
        raise RunnerError(f'{where}: "case" is {_show(manifest["case"])}, not a non-empty string')
    if not (_is_int(manifest["seed"]) and manifest["seed"] >= 0):
        raise RunnerError(f'{where}: "seed" is {_show(manifest["seed"])}, not a non-negative int')
    if not isinstance(manifest["ref_commit"], str):
        raise RunnerError(f'{where}: "ref_commit" is {_show(manifest["ref_commit"])}, not a string')
    if manifest["layout"] != LAYOUT:
        raise RunnerError(f'{where}: "layout" is {_show(manifest["layout"])}, not {LAYOUT!r}')

    inputs = _tensors(where, manifest, "inputs", INPUT_KEYS)
    for name, entry in inputs.items():
        if not _is_file_name(entry["file"]):
            raise RunnerError(f"{where}: inputs {_show(name)} file {_show(entry['file'])} is not a file name")
        if not (isinstance(entry["dtype"], str) and entry["dtype"] in INPUT_DTYPES):
            raise RunnerError(f"{where}: inputs {_show(name)} dtype {_show(entry['dtype'])} is not one of "
                              f"{sorted(INPUT_DTYPES)}")
    expected = _tensors(where, manifest, "expected", EXPECTED_KEYS)
    if not expected:
        raise RunnerError(f'{where}: "expected" is empty')
    for name, entry in expected.items():
        for key in ("fp64", "fp32"):
            if not _is_file_name(entry[key]):
                raise RunnerError(f"{where}: expected {_show(name)} {key} {_show(entry[key])} is not a file name")
        if name in inputs and (inputs[name]["dtype"] != "float32" or inputs[name]["shape"] != entry["shape"]):
            raise RunnerError(f"{where}: in-place tensor {_show(name)} is input {inputs[name]['dtype']} "
                              f"{_show(inputs[name]['shape'])} and output float32 {_show(entry['shape'])}")

    elements = sum(math.prod(entry["shape"]) for entry in [*inputs.values(), *expected.values()])
    if elements > CASE_ELEMENTS_LIMIT:
        raise RunnerError(f"{where}: the tensors have {elements} elements in all, more than the runner's limit of "
                          f"{CASE_ELEMENTS_LIMIT}")

    params = manifest["params"]
    if not isinstance(params, dict):
        raise RunnerError(f'{where}: "params" is not an object')
    for name, value in params.items():
        if not (_is_int(value) or (isinstance(value, float) and math.isfinite(value))):
            raise RunnerError(f"{where}: params {_show(name)} is {_show(value)}, not a finite number")
    return manifest


def check_npy(path, shape, dtype):
    """Check that path is an .npy file of format 1.0, in C order, holding an array of shape and dtype, of
    the size its header implies; path must be a regular file."""
    regular_file(path)
    try:
        with open(path, "rb") as file:
            version = np.lib.format.read_magic(file)
            if version != (1, 0):
                raise RunnerError(f"{path}: .npy format {version[0]}.{version[1]}; the runners read 1.0")
            file_shape, fortran_order, file_dtype = np.lib.format.read_array_header_1_0(file)
            size = os.fstat(file.fileno()).st_size
            data_offset = file.tell()
    except FileNotFoundError:
        raise RunnerError(f"{path}: missing") from None
    except OSError as error:
        raise RunnerError(f"{path}: {error.strerror or error}") from None
    except ValueError as error:
        raise RunnerError(f"{path}: not an .npy file ({error})") from None
    if list(file_shape) != list(shape):
        raise RunnerError(f"{path}: shape {_show(list(file_shape))} in the file, {_show(list(shape))} in the manifest")
    if file_dtype.str != dtype.str:
        raise RunnerError(f"{path}: dtype {file_dtype.str} in the file, {dtype.str} by the manifest")
    if fortran_order:
        raise RunnerError(f"{path}: stored in Fortran order; the runners read C order")
    want = data_offset + math.prod(shape) * dtype.itemsize
    if size != want:
        raise RunnerError(f"{path}: {size} bytes, the header implies {want}")


# ---------------------------------------------------------------------------------------------------
# The commands.


def _remove(path):
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def run(op, variant, case_dir, out_dir, warmup):
    """The run command after the arguments were checked; return the exit code."""
    kind = REGISTRY.get((op, variant))
    if kind is None:
        raise RunnerError(f"op {_show(op)} variant {_show(variant)} is not registered (see the list command)")
    if kind == "stub":
        print(SENTINEL.format(op=op, variant=variant), file=sys.stderr)
        return 2
    if out_dir.resolve() == case_dir.resolve():
        raise RunnerError("--out is the case directory; the run would delete files of the case")

    _remove(out_dir / TIMING_FILE)
    manifest = read_manifest(case_dir, op)
    for name in manifest["expected"]:
        _remove(out_dir / f"{name}.npy")

    for name, entry in manifest["inputs"].items():
        check_npy(case_dir / entry["file"], entry["shape"], INPUT_DTYPES[entry["dtype"]])
    outputs = {}
    for name, entry in manifest["expected"].items():
        if kind == "passthrough":
            path = case_dir / entry["fp32"]
            check_npy(path, entry["shape"], OUTPUT_DTYPE)
            outputs[name] = np.load(path, allow_pickle=False)
        else:  # zeros
            outputs[name] = np.zeros(entry["shape"], dtype=OUTPUT_DTYPE)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, array in outputs.items():
        np.save(out_dir / f"{name}.npy", np.ascontiguousarray(array, dtype=OUTPUT_DTYPE), allow_pickle=False)
    timing = {"backend": BACKEND, "op": op, "variant": variant, "case": manifest["case"], "timer": "none",
              "warmup": warmup, "iters_ms": [], "median_ms": None, "host_wall_ms": None}
    (out_dir / TIMING_FILE).write_text(json.dumps(timing, indent=2) + "\n")
    return 0


def main(argv=None):
    parser, run_parser = _parsers()
    args = parser.parse_args(argv)
    if args.command == "list":
        for op, variant in sorted(REGISTRY):
            print(op, variant, REGISTRY[op, variant], PRECISION, DETERMINISM)
        return 0
    if args.command == "info":
        for key, value in INFO.items():
            print(f"{key}: {value}")
        return 0

    for name, value in (("<op>", args.op), ("--variant", args.variant), ("--case", args.case), ("--out", args.out)):
        if value == "":  # an empty --out or --case would name the current directory
            run_parser.error(f"{name} is empty")
    if args.spec is not None:
        run_parser.error("--spec is accepted only by bk_vk")
    if args.measure:
        run_parser.error("--measure is accepted only by bk_cuda and bk_vk")
    if args.iters < 1:
        run_parser.error(f"--iters must be at least 1, got {args.iters}")
    if args.warmup < 0:
        run_parser.error(f"--warmup must be at least 0, got {args.warmup}")
    try:
        return run(args.op, args.variant, Path(args.case), Path(args.out), args.warmup)
    except (RunnerError, OSError, MemoryError) as error:
        reason = _one_line(error)
        if isinstance(error, MemoryError):
            reason = f"out of memory ({reason})" if reason else "out of memory"
        print(f"{PROG}: error: {reason}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

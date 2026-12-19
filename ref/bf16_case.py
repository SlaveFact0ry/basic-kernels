"""Bfloat16 inputs of a Tenstorrent kernel: the rounding to bfloat16, and the derived case that a variant with
bfloat16 input tensors runs on and is judged against.

    python -m ref.bf16_case <case_dir> --out <dir> --format [<tensor>=]<format> ... [--kind <kind>]
    python -m ref.bf16_case <case_dir> --out <dir> --describe <file>

A bk_tt variant registers a device format per tensor (`bk_tt describe` prints them): Float32, Float16_b (bfloat16:
8 bits of significand, float32's exponent range) or, for an int32 tensor, Int32. A case's inputs are float32
(CONTEXT §6), and a float32 value that bfloat16 does not represent changes when it is put into a Float16_b tensor,
so a perfect kernel would start from other inputs than the reference did. By the repository owner's decision the
harness rounds those inputs, here and nowhere else, gives the runner the rounded values, and judges the kernel's
outputs against the reference recomputed from them. The manifest, the dump and the case files do not change.

Rounding. round_to_bf16 is the one rounding to bfloat16 in this repository's Python: each float32 to the nearest
bfloat16, ties to even, returned as a float32 that bfloat16 represents exactly (its low 16 bits are 0). On the bit
pattern b of a float32 it is (b + 0x7FFF + bit 16 of b) with the low 16 bits cleared, which is round to nearest,
ties to even, for every finite value, the subnormals included (bfloat16 has float32's exponents, so a float32
subnormal rounds to a bfloat16 subnormal, and the largest ones carry into the smallest normal), and keeps the sign
of a zero. The infinities are exact and stay as they are. A finite value that rounds to an infinity (from
0x7F7F8000, halfway above the largest bfloat16 3.3895314e38, up to float32's largest) is an error, and so is a
NaN: neither is a value the harness gives a runner. tests/test_bf16_case.py checks it bit for bit against
PyTorch's float32 -> bfloat16 -> float32 conversion on CPU.

Formats (tensor_formats): from one variant's description, the `key: value` lines of `bk_tt describe <op> --variant
<v>` ({key: value}): "format", the format of its float32 tensors (Float32 or Float16_b; required), and
"format.<tensor>", a tensor's own format, which takes precedence; an int32 tensor is Int32. A name that is not a
tensor of the case, a format other than these, and a format that does not fit the tensor's dtype (float32: Float32
or Float16_b; int32: Int32) are errors. The description's other keys (kind aside) are not read here.

The derived case (plan, derive). A variant whose description gives no input tensor (an in-place tensor included)
the format Float16_b runs on the original case. So does a stub (not implemented: its run exits 2 and is not judged
on values; its description may give no format). Any other variant runs on a derived case, the directory
<out>/<op>/<case>/<key>/, where key is the mode and the rounded tensors (Plan.key):

- manifest.json: the original's, byte for byte (CONTEXT §6's eight keys; the same file names);
- every Float16_b input: round_to_bf16 of the original; every other input (Float32, Int32): the original file,
  byte for byte. The params are the manifest's, so they do not change;
- mode "kernel" (every kind but passthrough_bf16): every expected output recomputed from these inputs by
  ref/case_spec.py's reference as ref/dump.py computes the dumped files (run_reference, BLAS on one thread): the
  fp64 file from the inputs raised to float64, the fp32 file from the inputs as they are (float32). The kernel is
  judged against these files;
- mode "passthrough_bf16": the fp32 file of every Float16_b output rounded (round_to_bf16): the values that the
  runner puts through a Float16_b device buffer and must give back bit for bit; every fp64 file, and the fp32 file
  of any other output, the original's byte for byte. Nothing is recomputed: passthrough_bf16 is not judged against
  the reference, and its error against the original fp32 file is reported, not judged.

recompute() is the recomputation alone, without writing anything; with no rounded input it gives the dumped files
bit for bit in the environment the cases were dumped in (tests/test_bf16_case.py checks all of them).
reference_outputs() is its computation on given arrays, which the Tenstorrent bfloat16 model of
tests/fp32_candidates.py (--tt-bf16) calls on the inputs it draws and rounds (round_inputs) at every seed.

DerivedCases is a session's set of derived cases under one root (the harness's <out-dir>/bf16_cases): each (case
directory, key) is made once, on its first request, replacing what an earlier session left at its path (a
directory of manifest.json and .npy files only; anything else there is an error and is left in place), and later
requests return it. A derived case records, for mode kernel, the largest |recomputed fp64 - original fp64| of each
output (Derived.fp64_shift): how far the input rounding alone moves the reference, for the test summary.

The command line makes the derived case of one variant and prints the path of the case to run: the derived
case's, or the original's when the variant runs on it. --describe reads the variant's description from a file
(`-`: standard input), as `bk_tt describe <op> --variant <v>` prints it. --format gives it directly instead: a
bare format is the description's "format" (default Float32), <tensor>=<format> its "format.<tensor>", and --kind
its kind (default kernel). Exit status: 0; 1 on an error, one line "ref.bf16_case: error: ..." on stderr; 2 on a
usage error.
"""

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ref.case_spec import OPS, Case, Input
from ref.dump import INPUT_DTYPES, DumpError, _as_float64, run_reference

FLOAT32, BFLOAT16, INT32 = "Float32", "Float16_b", "Int32"  # tt::DataFormat names, as `bk_tt describe` prints them
FORMATS_OF_DTYPE = {"float32": (FLOAT32, BFLOAT16), "int32": (INT32,)}  # the formats a tensor of a dtype may have
KINDS = ("stub", "passthrough", "passthrough_bf16", "zeros", "kernel")  # tests/conftest.py, KINDS
MODES = ("kernel", "passthrough_bf16")  # how a derived case is made (module docstring)
FORMAT_KEY = "format.{}"  # a tensor's own format in a description
NAME = re.compile(r"[A-Za-z0-9_]+")  # op, variant and tensor names (tests/conftest.py, NAME)
# A line of the argument-less `bk_tt describe` (parse_described) and of `bk_tt describe <op> --variant <v>`
# (parse_description); the value runs to the end of the line, neither starts nor ends with a space, and no line
# holds a tab, a carriage return or another line break.
_VALUE = r"([^\s](?:[^\t\r\n\v\f]*[^\s])?)"  # neither starts nor ends with a space; no tab or line break inside
DESCRIBED_LINE = re.compile(r"([A-Za-z0-9_]+) ([A-Za-z0-9_]+) ([A-Za-z0-9_.]+): " + _VALUE)
DESCRIPTION_LINE = re.compile(r"([A-Za-z0-9_.]+): " + _VALUE)
SHOWN_LINE_LIMIT = 80  # the characters of a line an error message quotes
MANIFEST_FILE = "manifest.json"

_LOW_BITS = np.uint32(0xFFFF)
_HALF_MINUS_ONE = np.uint32(0x7FFF)
_HIGH_BITS = np.uint32(0xFFFF0000)


class Bf16CaseError(Exception):
    """A description, a case or an output path that a derived case cannot be made from; the message says why."""


def round_to_bf16(values):
    """values (a float32 numpy array or numpy.float32) rounded to the nearest bfloat16, ties to even, as float32
    values that bfloat16 represents exactly: a new array of the same shape (a numpy.float32 for a numpy.float32).
    TypeError for any other dtype (a float64 would be rounded twice); ValueError for a NaN and for a finite value
    that rounds to an infinity (module docstring, "Rounding")."""
    array = np.asarray(values)
    if array.dtype != np.float32:
        raise TypeError(f"round_to_bf16 takes float32 values, got {array.dtype}")
    if np.isnan(array).any():
        where = tuple(int(i) for i in np.argwhere(np.isnan(array))[0])
        raise ValueError(f"round_to_bf16: NaN at {where}: only numbers and infinities are rounded")
    bits = array.view(np.uint32)
    rounded = ((bits + (_HALF_MINUS_ONE + ((bits >> np.uint32(16)) & np.uint32(1)))) & _HIGH_BITS).view(np.float32)
    overflow = np.isfinite(array) & ~np.isfinite(rounded)
    if overflow.any():
        where = tuple(int(i) for i in np.argwhere(overflow)[0])
        raise ValueError(f"round_to_bf16: {int(overflow.sum())} finite values round to an infinity, the first "
                         f"{float(array[where])!r} at {where} (bfloat16's largest finite value is 3.3895314e+38)")
    return rounded if isinstance(values, np.ndarray) else rounded[()]


def is_bf16(values):
    """Whether every element of values (float32) is exact in bfloat16: its low 16 bits are 0."""
    array = np.asarray(values)
    if array.dtype != np.float32:
        raise TypeError(f"is_bf16 takes float32 values, got {array.dtype}")
    return not (array.view(np.uint32) & _LOW_BITS).any()


# ---------------------------------------------------------------------------------------------------
# Descriptions and formats.


def _lines(text):
    """text's lines, split at "\\n" only (no line before an empty text; a final newline ends the last line)."""
    return [] if text == "" else (text[:-1] if text.endswith("\n") else text).split("\n")


def _shown(line, limit=SHOWN_LINE_LIMIT):
    """A line as an error message quotes it: its repr, cut after limit characters (a line can be arbitrarily long)."""
    return repr(line) if len(line) <= limit else f"{line[:limit]!r}... ({len(line)} characters)"


def parse_described(text):
    """{(op, variant): {key: value}} from the output of the argument-less `bk_tt describe`.

    The contract the runner meets, which this function checks: every line is "<op> <variant> <key>: <value>"
    (DESCRIBED_LINE): op and variant of letters, digits and _ (as `list` prints them); one space after each; key of
    letters, digits, _ and . (kind, math_fidelity, format, format.<tensor>, view, padding.<tensor>); ": "; and a
    value of at least one character that neither starts nor ends with a space, running to the end of the line (it
    may hold spaces inside). No other line: no blank line, header or comment, no leading or trailing space, no tab
    or carriage return; the last line may end with a newline. An empty output describes nothing ({}). A pair gives
    each key once, its lines in any order. Which pairs are described, and that they are the listed ones with the
    listed kinds, is the caller's to check (tests/conftest.py). ValueError naming the first line that breaks the
    contract, one line, quoting at most SHOWN_LINE_LIMIT characters of it."""
    described = {}
    for number, line in enumerate(_lines(text), 1):
        match = DESCRIBED_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"line {number} {_shown(line)}: not '<op> <variant> <key>: <value>'")
        op, variant, key, value = match.groups()
        entry = described.setdefault((op, variant), {})
        if key in entry:
            raise ValueError(f"line {number} {_shown(line)}: {op} {variant} gives {key} twice")
        entry[key] = value
    return described


def parse_description(text):
    """{key: value} from the output of `bk_tt describe <op> --variant <v>`, one "<key>: <value>" line per key;
    ValueError naming the first line that is not one, or that repeats a key."""
    description = {}
    for number, line in enumerate(_lines(text), 1):
        match = DESCRIPTION_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"line {number} {_shown(line)}: not '<key>: <value>'")
        key, value = match.groups()
        if key in description:
            raise ValueError(f"line {number} {_shown(line)}: gives {key} twice")
        description[key] = value
    return description


def tensor_dtypes(manifest):
    """{tensor: dtype} of every tensor of a manifest: its inputs as they are stored, then each expected output that
    is not also an input (float32, CONTEXT §7)."""
    dtypes = {name: entry["dtype"] for name, entry in manifest["inputs"].items()}
    dtypes.update({name: "float32" for name in manifest["expected"] if name not in dtypes})
    return dtypes


def op_interface(op):
    """The interface of op's cases as a manifest gives it, {op, case, inputs: {name: {dtype}}, expected: {name: {}}},
    from ref/case_spec.py (every case of an op has the same tensors, CONTEXT §6): what tensor_formats needs of a case
    when there is no case directory at hand."""
    case = OPS[op].cases(1)[0]
    return {"op": op, "case": case.name, "inputs": {name: {"dtype": spec.dtype} for name, spec in case.inputs.items()},
            "expected": {name: {} for name in case.expected}}


def tensor_formats(description, manifest):
    """{tensor: format} for every tensor of the manifest (tensor_dtypes), from a variant's description (module
    docstring, "Formats"); Bf16CaseError naming what does not fit."""
    default = description.get("format")
    if default not in FORMATS_OF_DTYPE["float32"]:
        raise Bf16CaseError(f"format {default!r}: the format of the float32 tensors must be one of "
                            f"{', '.join(FORMATS_OF_DTYPE['float32'])}" if default is not None
                            else "the description gives no format (the format of the float32 tensors)")
    dtypes = tensor_dtypes(manifest)
    prefix = FORMAT_KEY.format("")
    named = {key[len(prefix):]: value for key, value in description.items() if key.startswith(prefix)}
    unknown = [name for name in named if name not in dtypes]
    if unknown:
        raise Bf16CaseError(f"{', '.join(FORMAT_KEY.format(name) for name in unknown)}: not a tensor of "
                            f"{manifest['op']} {manifest['case']} (its tensors: {', '.join(dtypes)})")
    formats = {}
    for name, dtype in dtypes.items():
        if dtype not in FORMATS_OF_DTYPE:
            raise Bf16CaseError(f"tensor {name}: dtype {dtype!r} is not one of {', '.join(FORMATS_OF_DTYPE)}")
        chosen = named.get(name, default if dtype == "float32" else INT32)
        if chosen not in FORMATS_OF_DTYPE[dtype]:
            raise Bf16CaseError(f"{FORMAT_KEY.format(name)} {chosen!r}: tensor {name} is {dtype}, whose format is "
                                f"one of {', '.join(FORMATS_OF_DTYPE[dtype])}")
        formats[name] = chosen
    return formats


@dataclass(frozen=True)
class Plan:
    """How a variant's derived case is made: mode (MODES), the inputs rounded to bfloat16 and, in mode
    passthrough_bf16, the outputs whose fp32 file is rounded, each in the manifest's order."""

    mode: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...] = ()

    @property
    def key(self):
        """The derived case's directory name: the mode, then every tensor it rounds, "-" between them (a name is
        letters, digits and _): e.g. kernel-x, passthrough_bf16-x-loss-dx."""
        return "-".join((self.mode, *self.inputs, *(name for name in self.outputs if name not in self.inputs)))


def plan(description, manifest):
    """The Plan of the derived case a variant (its description: kind and formats) runs on for a case (its
    manifest), or None when it runs on the original case: a stub, or no input with the format Float16_b."""
    kind = description.get("kind")
    if kind not in KINDS:
        raise Bf16CaseError(f"kind {kind!r}: not one of {', '.join(KINDS)}")
    if kind == "stub":
        return None
    formats = tensor_formats(description, manifest)
    inputs = tuple(name for name in manifest["inputs"] if formats[name] == BFLOAT16)
    if not inputs:
        return None
    if kind != "passthrough_bf16":
        return Plan("kernel", inputs)
    return Plan("passthrough_bf16", inputs, tuple(name for name in manifest["expected"] if formats[name] == BFLOAT16))


# ---------------------------------------------------------------------------------------------------
# Cases: read, recomputed, derived.


def read_manifest(case_dir):
    """The manifest of case_dir, checked for what this module reads: op (of ref/case_spec.py's OPS), case, inputs
    ({file, dtype, shape}), expected ({fp64, fp32, shape}), params; Bf16CaseError otherwise."""
    path = Path(case_dir) / MANIFEST_FILE
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise Bf16CaseError(f"{path}: cannot be read as JSON ({error})") from error
    sections = {"inputs": ("file", "dtype", "shape"), "expected": ("fp64", "fp32", "shape")}
    if not (isinstance(manifest, dict) and isinstance(manifest.get("case"), str) and manifest.get("op") in OPS
            and isinstance(manifest.get("params"), dict)
            and all(isinstance(manifest.get(section), dict) and all(
                isinstance(entry, dict) and all(key in entry for key in keys)
                for entry in manifest[section].values()) for section, keys in sections.items())):
        raise Bf16CaseError(f"{path}: not a case manifest of an op of ref/case_spec.py (op, case, inputs "
                            "{file, dtype, shape}, expected {fp64, fp32, shape}, params)")
    return manifest


def _load(path, dtype, shape):
    """The .npy file at path, read-only, checked to have dtype and shape."""
    try:
        array = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as error:
        raise Bf16CaseError(f"{path}: cannot be read ({error})") from error
    if array.dtype != dtype or array.shape != tuple(shape):
        raise Bf16CaseError(f"{path}: {array.dtype} {array.shape}, the manifest says {dtype} {tuple(shape)}")
    array.flags.writeable = False
    return array


def read_inputs(case_dir, manifest):
    """{name: read-only array} of the case's inputs, in the manifest's order, checked against the manifest."""
    inputs = {}
    for name, entry in manifest["inputs"].items():
        if entry["dtype"] not in INPUT_DTYPES:
            raise Bf16CaseError(f"input {name}: dtype {entry['dtype']!r} is not one of {', '.join(INPUT_DTYPES)}")
        inputs[name] = _load(Path(case_dir) / entry["file"], INPUT_DTYPES[entry["dtype"]], entry["shape"])
    return inputs


def _reference_case(manifest):
    """The ref/case_spec.py Case the reference is called with: the manifest's name, interface and params (the
    values come from the files, so the inputs carry no distribution)."""
    inputs = {name: Input(tuple(entry["shape"]), entry["dtype"], None) for name, entry in manifest["inputs"].items()}
    expected = {name: tuple(entry["shape"]) for name, entry in manifest["expected"].items()}
    return Case(manifest["case"], inputs, expected, dict(manifest["params"]))


def round_inputs(inputs, names):
    """inputs ({name: array}) with those named in names replaced by round_to_bf16 of them, read-only."""
    rounded = dict(inputs)
    for name in names:
        array = round_to_bf16(inputs[name])
        array.flags.writeable = False
        rounded[name] = array
    return rounded


def reference_outputs(op, case, inputs):
    """{output: (fp64, fp32)} of op's reference (ref/case_spec.py) on inputs, computed as ref/dump.py computes the
    dumped files: run_reference, fp64 on the inputs raised to float64, fp32 on them as they are, BLAS on one thread.
    case: the ref/case_spec.py Case (its params and expected outputs). Bf16CaseError if the reference fails."""
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            fp64 = run_reference(op, case, _as_float64(inputs), np.dtype("<f8"), "fp64")
            fp32 = run_reference(op, case, inputs, np.dtype("<f4"), "fp32")
    except DumpError as error:  # an output not finite, all zero, of another dtype or shape
        raise Bf16CaseError(f"{op} {case.name}: the reference: {error}") from error
    return {name: (fp64[name], fp32[name]) for name in case.expected}


def recompute(case_dir, rounded=()):
    """({input: array}, {output: (fp64, fp32)}): the case's inputs with those named in rounded rounded to bfloat16
    (round_inputs), and every expected output computed from them (reference_outputs)."""
    manifest = read_manifest(case_dir)
    inputs = round_inputs(read_inputs(case_dir, manifest), rounded)
    return inputs, reference_outputs(manifest["op"], _reference_case(manifest), inputs)


@dataclass(frozen=True)
class Derived:
    """A derived case: its directory, the original case directory, its Plan, and for mode kernel the largest
    |recomputed fp64 - original fp64| of each output ({} in mode passthrough_bf16)."""

    path: Path
    original: Path
    plan: Plan
    fp64_shift: dict = field(default_factory=dict)


def _save(path, array):
    with open(path, "xb") as file:
        np.save(file, np.ascontiguousarray(array), allow_pickle=False)


def _clear(target):
    """Remove an earlier derived case at target: a directory (not a symbolic link) of regular files named
    manifest.json or *.npy only; Bf16CaseError, leaving it in place, for anything else there."""
    if not (target.exists() or target.is_symlink()):
        return
    if target.is_symlink() or not target.is_dir():
        raise Bf16CaseError(f"{target} exists and is not a directory a derived case was written to; remove it")
    for entry in target.iterdir():
        if entry.is_symlink() or not entry.is_file() or not (entry.name == MANIFEST_FILE or entry.suffix == ".npy"):
            raise Bf16CaseError(f"{target} holds {entry.name}, which a derived case does not: remove it yourself")
    shutil.rmtree(target)


def _check_apart(target, case_dir):
    """Bf16CaseError if the derived case's directory and the original case directory overlap."""
    resolved, original = target.resolve(), Path(case_dir).resolve()
    if resolved == original or original in resolved.parents or resolved in original.parents:
        raise Bf16CaseError(f"the derived case {target} overlaps the case directory {case_dir}: give another --out")


def derive(case_dir, plan, root):
    """Write the derived case of case_dir by plan to <root>/<op>/<case>/<plan.key>/ (module docstring), replacing
    an earlier derived case there; manifest.json is written last. Returns its Derived."""
    case_dir = Path(case_dir)
    manifest = read_manifest(case_dir)
    target = Path(root) / manifest["op"] / manifest["case"] / plan.key
    _check_apart(target, case_dir)
    if plan.mode not in MODES:
        raise Bf16CaseError(f"mode {plan.mode!r}: not one of {', '.join(MODES)}")
    if plan.mode == "kernel":
        inputs, outputs = recompute(case_dir, plan.inputs)
    else:
        inputs, outputs = round_inputs(read_inputs(case_dir, manifest), plan.inputs), None
    _clear(target)
    target.mkdir(parents=True)
    for name, entry in manifest["inputs"].items():
        if name in plan.inputs:
            _save(target / entry["file"], inputs[name])
        else:
            shutil.copyfile(case_dir / entry["file"], target / entry["file"])
    shift = {}
    for name, entry in manifest["expected"].items():
        if outputs is not None:
            fp64, fp32 = outputs[name]
            original = _load(case_dir / entry["fp64"], np.dtype("<f8"), entry["shape"])
            shift[name] = float(np.max(np.abs(fp64 - original)))
            _save(target / entry["fp64"], fp64)
            _save(target / entry["fp32"], fp32)
            continue
        shutil.copyfile(case_dir / entry["fp64"], target / entry["fp64"])
        if name in plan.outputs:
            _save(target / entry["fp32"], round_to_bf16(_load(case_dir / entry["fp32"], np.dtype("<f4"),
                                                               entry["shape"])))
        else:
            shutil.copyfile(case_dir / entry["fp32"], target / entry["fp32"])
    shutil.copyfile(case_dir / MANIFEST_FILE, target / MANIFEST_FILE)
    return Derived(target, case_dir, plan, shift)


class DerivedCases:
    """The derived cases of one session under root (module docstring): case_for makes each (case directory, key)
    once and returns it on every later request."""

    def __init__(self, root):
        self.root = Path(root)
        self.made = {}  # (resolved case directory, key) -> Derived, in the order they were made

    def case_for(self, case_dir, description):
        """The Derived the variant (its description) runs on for case_dir, made on the first request; None when
        it runs on the original case (plan)."""
        found = plan(description, read_manifest(case_dir))
        if found is None:
            return None
        key = (Path(case_dir).resolve(), found.key)
        if key not in self.made:
            self.made[key] = derive(case_dir, found, self.root)
        return self.made[key]


# ---------------------------------------------------------------------------------------------------
# Command line.


def _description(args, parser):
    """The variant's description from --describe or from --format and --kind."""
    if args.describe is not None:
        if args.kind is not None:
            parser.error("--kind goes with --format (the description gives the kind)")
        try:
            text = sys.stdin.read() if args.describe == "-" else Path(args.describe).read_text(encoding="utf-8")
            return parse_description(text)
        except (OSError, ValueError) as error:
            raise Bf16CaseError(f"--describe {args.describe}: {error}") from error
    description = {"kind": args.kind or "kernel", "format": FLOAT32}
    defaults = [spec for spec in args.format if "=" not in spec]
    if len(defaults) > 1:
        parser.error(f"--format: one bare format (the default of the float32 tensors), got {', '.join(defaults)}")
    for spec in args.format:
        name, separator, value = spec.rpartition("=")
        if separator and not NAME.fullmatch(name):
            parser.error(f"--format {spec}: {name!r} is not a tensor name (letters, digits and _)")
        description[FORMAT_KEY.format(name) if separator else "format"] = value
    return description


def main(argv=None):
    """Make the derived case of one variant and one case, and print the path of the case the variant runs on."""
    parser = argparse.ArgumentParser(prog="python -m ref.bf16_case", description=main.__doc__)
    parser.add_argument("case", type=Path, help="the case directory, <cases>/<op>/<case>")
    parser.add_argument("--out", type=Path, required=True, help="the derived case is <out>/<op>/<case>/<key>/")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--describe", metavar="FILE",
                        help="the variant's description, as `bk_tt describe <op> --variant <v>` prints it (- for "
                             "standard input)")
    source.add_argument("--format", action="append", metavar="[TENSOR=]FORMAT",
                        help=f"a format: bare, of the float32 tensors (default {FLOAT32}); TENSOR=FORMAT, of one "
                             f"tensor ({', '.join(sorted({f for fs in FORMATS_OF_DTYPE.values() for f in fs}))})")
    parser.add_argument("--kind", choices=KINDS, help="with --format: the variant's kind (default kernel)")
    args = parser.parse_args(argv)
    try:
        derived = DerivedCases(args.out).case_for(args.case, _description(args, parser))
    except Bf16CaseError as error:
        print(f"ref.bf16_case: error: {error}", file=sys.stderr)
        return 1
    print(derived.path if derived is not None else args.case)
    return 0


if __name__ == "__main__":
    sys.exit(main())

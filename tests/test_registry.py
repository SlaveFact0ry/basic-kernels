"""Each requested runner's `list` against the op table and the registry rules (CONTEXT §5, §7, §8; the `list`
line, "op variant kind precision determinism", is tests/conftest.py's runner contract).

`list` is called once per backend per session (tests/conftest.py, fixture runner_lists); each test gets one
backend's result by calling the function the fixture listed gives. A missing runner fails the first test here (a skip
with --allow-missing-backend), which stands for it, and the others are deselected (tests/conftest.py,
one_stand_in_per_module); a `list` that failed or printed a line that is not "op variant kind precision
determinism" fails them all.

For every backend: the list is sorted, names each (op, variant) once, and gives each skeleton variant its own kind;
every op it lists is in ref/case_spec.py's OPS and has passthrough and zeros (bk_tt also passthrough_bf16) and a
stub or a kernel, every kernel with a tolerance entry for each output of its op. For the C++ runners, the ops
listed are exactly the ops OPS gives the backend. The fake runner builds its list from OPS, so that comparison is
left out for it (it would compare OPS with itself); the other assertions apply to it as to every runner.

The C++ runners take their ops from common/include/bk/ops.def. test_ops_def_is_the_op_table reads that file and
compares it with OPS in every session, so that an op or a backend missing from it is found also for a backend whose
runner is not built (and in the CPU-only sessions).

bk_tt also describes its variants (`describe`; tests/conftest.py's runner contract and backends/tt/op.h): the
session's discovery reads its argument-less `describe` once and checks that it describes exactly the listed pairs
with their kinds; the tests here check the values. The runner's own kinds have fixed descriptions
(RUNNER_KIND_DESCRIPTIONS); every kernel states one of the four math fidelities and a format of its float32 tensors
that the harness prepares, and `describe <op> --variant <v>` gives the same lines as the argument-less `describe`, which
has one line per key of every variant. A copy of bk_tt with registrations made for the purpose
(<build>/checks/bk_tt_good_registrations, backends/tt/checks/good_registrations.cpp) shows that a registration that
does not fit a case ends the run before the device, naming the problem. These tests are bk_tt's: for another backend
they are skipped with that reason (there `describe` is an unknown command, tests/test_runner_cli.py).
"""

import math
import re
import subprocess
from pathlib import Path

import pytest

from ref.bf16_case import Bf16CaseError, op_interface, parse_description, parse_described, tensor_formats
from ref.case_spec import BACKENDS as CPP_BACKENDS
from ref.case_spec import OPS
from tests import case_files
from tests.test_fake_runner import SOFTMAX, copy_case
from tests.tolerances import lookup, tt_listed_precision

SKELETON = {"passthrough", "zeros"}  # every op of every runner
SKELETON_TT = SKELETON | {"passthrough_bf16"}
RESERVED = {"stub", "passthrough", "passthrough_bf16", "zeros"}  # variant names of the kinds of the same name

DESCRIBED = ("tt",)  # the runners with `describe` (tests/conftest.py, DESCRIBED_BACKENDS)
MATH_FIDELITIES = ("LoFi", "HiFi2", "HiFi3", "HiFi4")  # tt::tt_metal::MathFidelity without Invalid
FLOAT_FORMATS = ("Float32", "Float16_b")  # the formats of float32 tensors whose inputs the harness prepares
TENSOR_FORMATS = (*FLOAT_FORMATS, "Int32")  # a tensor's own format: Int32 for an int32 tensor
VIEWS = ("last_two", "flat")
# The descriptions of bk_tt's own kinds (backends/tt/runner.cpp): no compute kernel, so no math fidelity; the float32
# tensors Float32, or Float16_b for passthrough_bf16; the default view. A stub has no device tensors.
RUNNER_KIND_DESCRIPTIONS = {
    "stub": {"kind": "stub"},
    "passthrough": {"kind": "passthrough", "math_fidelity": "none", "format": "Float32", "view": "last_two"},
    "passthrough_bf16": {"kind": "passthrough_bf16", "math_fidelity": "none", "format": "Float16_b",
                         "view": "last_two"},
    "zeros": {"kind": "zeros", "math_fidelity": "none", "format": "Float32", "view": "last_two"},
}
TIMEOUT = 60  # seconds for one `describe` or refused run; each takes well under one

OPS_DEF = Path(__file__).resolve().parents[1] / "common" / "include" / "bk" / "ops.def"
OPS_DEF_BITS = {"kCuda": "cuda", "kVk": "vk", "kTt": "tt"}  # the backend bits of ops.def (common/include/bk/registry.h)
OPS_DEF_LINE = re.compile(r"BK_OP\((\w+), (\w+(?: \| \w+)*)\)")


def read_ops_def(text):
    """[(op, backends)] of ops.def's text, in its order; ValueError naming the first line that is neither a comment,
    blank, nor "BK_OP(<op>, <bit> | ...)" with known bits, each at most once."""
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("//"):
            continue
        match = OPS_DEF_LINE.fullmatch(line)
        bits = match.group(2).split(" | ") if match else []
        if not match or not set(bits) <= set(OPS_DEF_BITS) or len(set(bits)) != len(bits):
            raise ValueError(f"ops.def line {number} {line!r} is not 'BK_OP(<op>, <bits>)' with <bits> some of "
                             f"{', '.join(OPS_DEF_BITS)} joined by ' | ', or a // comment")
        found.append((match.group(1), frozenset(OPS_DEF_BITS[bit] for bit in bits)))
    return found


def test_ops_def_is_the_op_table():
    """common/include/bk/ops.def names every op of OPS once, each with the backends OPS gives it, and nothing else."""
    rows = read_ops_def(OPS_DEF.read_text())
    names = [op for op, _ in rows]
    repeated = sorted({op for op in names if names.count(op) > 1})
    assert not repeated, f"ops.def lists more than once: {repeated}"
    found = dict(rows)
    wanted = {op: frozenset(spec.backends) for op, spec in OPS.items()}
    assert found.keys() == wanted.keys(), (f"not in ops.def: {sorted(wanted.keys() - found.keys())}, "
                                           f"not in OPS: {sorted(found.keys() - wanted.keys())}")
    differ = {op: (sorted(found[op]), sorted(wanted[op])) for op in wanted if found[op] != wanted[op]}
    assert not differ, f"backends in ops.def and in OPS differ: {differ}"


def test_read_ops_def_takes_the_lines_of_its_format():
    text = "// a comment\n\nBK_OP(op_a, kCuda | kVk | kTt)\nBK_OP(op_b, kVk)\n"
    assert read_ops_def(text) == [("op_a", frozenset({"cuda", "vk", "tt"})), ("op_b", frozenset({"vk"}))]


@pytest.mark.parametrize("line", ["BK_OP(op_a, kCuda|kVk)", "BK_OP(op_a, kCuda | kMetal)", "BK_OP(op_a, kCuda | kCuda)",
                                  "BK_OP(op_a)", " BK_OP(op_a, kCuda)", "BK_OP(op_a, kCuda) // tail",
                                  "/* BK_OP(op_a, kCuda) */", "#define X"])
def test_read_ops_def_refuses_any_other_line(line):
    """Any other line is an error, so that an op cannot drop out of test_ops_def_is_the_op_table by a line the reader
    skips."""
    with pytest.raises(ValueError, match="ops.def line 2 "):
        read_ops_def(f"BK_OP(op_b, kVk)\n{line}\n")


def _variants(rows):
    """{op: {variant: kind}}."""
    found = {}
    for row in rows:
        found.setdefault(row.op, {})[row.variant] = row.kind
    return found


def _outputs(op):
    """The output names of op, from its cases in OPS."""
    return sorted({name for case in OPS[op].cases(2) for name in case.expected})


def test_list_is_well_formed(listed):
    """At least one line, sorted, each (op, variant) once; a skeleton or stub variant has the kind of its name, a
    kernel variant has none of those names."""
    found = listed()
    lines = found.list_run.stdout.splitlines()
    assert found.rows, f"{found.runner} list printed no (op, variant)"
    assert lines == sorted(lines), "list is not sorted"
    pairs = [(row.op, row.variant) for row in found.rows]
    repeated = sorted({pair for pair in pairs if pairs.count(pair) > 1})
    assert not repeated, f"listed more than once: {repeated}"
    wrong = [row for row in found.rows
             if (row.variant != row.kind if row.kind != "kernel" else row.variant in RESERVED)]
    assert not wrong, f"variant name and kind disagree: {wrong}"


def test_listed_ops_are_the_backends_ops(listed):
    """Every listed op is in OPS; a C++ runner lists exactly the ops OPS gives its backend (not checked for the
    fake runner, which builds its list from OPS)."""
    found = listed()
    ops = {row.op for row in found.rows}
    assert ops <= set(OPS), f"not in ref/case_spec.py OPS: {sorted(ops - set(OPS))}"
    if found.backend in CPP_BACKENDS:
        wanted = {op for op, spec in OPS.items() if found.backend in spec.backends}
        assert ops == wanted, f"missing: {sorted(wanted - ops)}, not for {found.backend}: {sorted(ops - wanted)}"


def test_every_op_has_the_skeleton_variants(listed):
    """passthrough and zeros for every op; bk_tt also passthrough_bf16."""
    found = listed()
    required = SKELETON_TT if found.backend == "tt" else SKELETON
    lacking = {op: sorted(required - set(variants)) for op, variants in _variants(found.rows).items()
               if not required <= set(variants)}
    assert not lacking, f"skeleton variants missing: {lacking}"


def test_every_op_has_a_stub_or_kernels_with_tolerances(listed, conftest_module):
    """Every op has a stub or at least one kernel; for every kernel, lookup(backend, precision, determinism, op,
    output) has an entry for each output of the op, precision the one the output is judged under
    (tests/conftest.py, judged_precision: the list's, or for bk_tt the output's registered format's); and a bk_tt
    kernel lists the precision its formats give (bf16 when any tensor is Float16_b, fp32 otherwise)."""
    found = listed()
    problems = []
    for op, variants in _variants(found.rows).items():
        kernels = [row for row in found.rows if row.op == op and row.kind == "kernel"]
        if "stub" not in variants.values() and not kernels:
            problems.append(f"{op}: neither a stub nor a kernel")
        for row in kernels:
            if op not in OPS:
                problems.append(f"{op} {row.variant}: the op is not in OPS, so it has no outputs to look up")
                continue
            description = None if found.described is None else found.described[(op, row.variant)]
            if description is not None:
                formats = tensor_formats(dict(description), op_interface(op))
                if row.precision != tt_listed_precision(formats):
                    problems.append(f"{op} {row.variant}: lists {row.precision}, its formats give "
                                    f"{tt_listed_precision(formats)}")
            for output in _outputs(op):
                try:
                    precision = conftest_module.judged_precision(found.backend, row, description, output)
                    lookup(found.backend, precision, row.determinism, op, output)
                except (KeyError, Bf16CaseError) as error:
                    problems.append(f"{op} {row.variant}: {error.args[0]}")
    assert not problems, "\n".join(problems)


# ---------------------------------------------------------------------------------------------------
# bk_tt's `describe`.


def _described(listed):
    """The Discovery of a runner with `describe`; a skip with the reason for any other."""
    found = listed()
    if found.backend not in DESCRIBED:
        pytest.skip(f"only bk_tt describes its variants; for {found.runner.name} `describe` is an unknown command")
    return found


def _describe(found, *args):
    """found's runner's `describe` with args: exit 0 and nothing on stderr; its stdout."""
    done = subprocess.run([*found.command, "describe", *args], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=TIMEOUT)
    assert done.returncode == 0 and done.stderr == "", (
        f"{' '.join(done.args)}: exit {done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}")
    return done.stdout


def test_only_the_described_runners_were_described(listed):
    """The session's discovery called `describe` for bk_tt alone and kept an entry for every listed pair."""
    found = listed()
    if found.backend in DESCRIBED:
        assert found.described is not None
        assert set(found.described) == {(row.op, row.variant) for row in found.rows}
    else:
        assert found.described is None


def int32_tensors(op):
    """The int32 tensors of op, as its dumped cases have them (the labels), in the manifest's order."""
    names = sorted(name for spec_op, name in case_files.spec_cases() if spec_op == op)
    assert names, f"no case of {op} ({case_files.missing_message()})"
    manifest = case_files.DumpedCase(op, names[0], case_files.cases_dir() / op / names[0]).manifest
    return [name for name, entry in manifest["inputs"].items() if entry["dtype"] == "int32"]


def runner_kind_description(row):
    """The description of a runner's own kind for row's op, in its order: RUNNER_KIND_DESCRIPTIONS[kind], with
    format.<t>: Int32 after format for each int32 tensor of the op (none for a stub, which has no device tensors)."""
    entry = {}
    for key, value in RUNNER_KIND_DESCRIPTIONS[row.kind].items():
        entry[key] = value
        if key == "format":
            entry.update({f"format.{name}": "Int32" for name in int32_tensors(row.op)})
    return entry


def test_the_runners_own_kinds_are_described(listed):
    """Each stub, passthrough, passthrough_bf16 and zeros of bk_tt has exactly its kind's description, with, for every
    kind but stub, format.<t>: Int32 for each int32 tensor of its op (the labels), so that every tensor's format is
    stated."""
    found = _described(listed)
    entries = {(row.op, row.variant): dict(found.described[(row.op, row.variant)]) for row in found.rows}
    wrong = {(row.op, row.variant): entries[(row.op, row.variant)] for row in found.rows
             if row.kind != "kernel" and list(found.described[(row.op, row.variant)])
             != list(runner_kind_description(row).items())}
    assert not wrong, f"not as RUNNER_KIND_DESCRIPTIONS: {wrong}"
    assert {row.kind for row in found.rows if row.kind != "kernel"} == set(RUNNER_KIND_DESCRIPTIONS)


def test_every_tt_kernel_states_its_math_fidelity_and_formats(listed):
    """`describe <op> --variant <v>` of every kernel exits 0 with the lines of the argument-less `describe`: one of the
    four math fidelities, a format of the float32 tensors that the harness prepares, a view, and for each tensor
    registered a format of TENSOR_FORMATS or a padding value that is a number or an infinity."""
    found = _described(listed)
    kernels = [row for row in found.rows if row.kind == "kernel"]
    if not kernels:
        pytest.skip("bk_tt lists no kernel: no kernel's description to check (its own kinds are checked by "
                    "test_the_runners_own_kinds_are_described)")
    problems = []
    for row in kernels:
        entry = dict(found.described[(row.op, row.variant)])
        one = parse_description(_describe(found, row.op, "--variant", row.variant))
        if list(one.items()) != list(found.described[(row.op, row.variant)]):
            problems.append(f"{row.op} {row.variant}: alone {one}, in the whole description {entry}")
        if entry.get("math_fidelity") not in MATH_FIDELITIES:
            problems.append(f"{row.op} {row.variant}: math_fidelity {entry.get('math_fidelity')!r}")
        if entry.get("format") not in FLOAT_FORMATS:
            problems.append(f"{row.op} {row.variant}: format {entry.get('format')!r}")
        if entry.get("view") not in VIEWS:
            problems.append(f"{row.op} {row.variant}: view {entry.get('view')!r}")
        for key, value in entry.items():
            if key.startswith("format.") and value not in TENSOR_FORMATS:
                problems.append(f"{row.op} {row.variant}: {key} {value!r}")
            if key.startswith("padding.") and (not re.fullmatch(r"-?(inf|[0-9][0-9.e+-]*)", value)
                                               or math.isnan(float(value))):
                problems.append(f"{row.op} {row.variant}: {key} {value!r}")
    assert not problems, "\n".join(problems)


def test_describe_without_arguments_has_one_line_per_key_of_every_variant(listed):
    """The argument-less `describe` prints, in the order of `list`, "<op> <variant> <key>: <value>" for each key of
    each variant's own description: as many lines as the descriptions have keys, the runner's own kinds by
    RUNNER_KIND_DESCRIPTIONS (with their op's labels: runner_kind_description), every kernel's and every variant of
    op01_relu_fwd's and op02_softmax_ce's (which has labels) as `describe <op> --variant <v>` prints it alone."""
    found = _described(listed)
    text = _describe(found)
    assert parse_described(text) == {pair: dict(items) for pair, items in found.described.items()}
    wanted = []
    for row in found.rows:
        if row.kind == "kernel" or row.op in ("op01_relu_fwd", "op02_softmax_ce"):
            entry = parse_description(_describe(found, row.op, "--variant", row.variant))
        else:
            entry = runner_kind_description(row)
        if row.kind != "kernel":
            assert list(entry.items()) == list(runner_kind_description(row).items()), (row, entry)
        wanted += [f"{row.op} {row.variant} {key}: {value}" for key, value in entry.items()]
    assert text.splitlines() == wanted
    assert len(text.splitlines()) == sum(len(dict(items)) for items in found.described.values())


# Registrations that fit the start-up checks but not op02_softmax_ce's case
# (backends/tt/checks/good_registrations.cpp), and what the run's error says about each.
CASE_MISFITS = {
    "not_a_tensor": ".formats names q, not a tensor in case model_b100",
    "labels_as_float": ".formats gives t the format Float32, but it is int32 in case model_b100",
    "dx_as_int32": ".formats gives dx the format Int32, but it is float32 in case model_b100",
    "pads_an_output": ".padding names dx, not an input in case model_b100",
    "x_padding_not_bf16": ".padding of x, 257, is not exact in Float16_b, its format in case model_b100",
    "label_padding_not_int32": ".padding of t, 0.5, is not exact in Int32, its format in case model_b100",
    "precision_bf16_none_bf16": '.precision is "bf16", not "fp32": no tensor is Float16_b in case model_b100 (.formats '
                                'gives every float32 tensor Float32)',
    "precision_fp32_dx_bf16": '.precision is "fp32", not "bf16": tensor dx is Float16_b in case model_b100',
}


@pytest.mark.parametrize("variant", CASE_MISFITS)
def test_a_tt_registration_that_does_not_fit_the_case_ends_the_run_before_the_device(listed, tmp_path, variant):
    """What only a case can show (backends/tt/op.h, VariantInfo) is checked when the run has read the case, before the
    device is opened: exit 1, the variant and the problem as the last line of stderr, nothing on stdout, no --out."""
    found = _described(listed)
    checks = found.runner.parent.parent / "checks" / "bk_tt_good_registrations"
    assert checks.is_file(), f"{checks} is missing: it is built with the runner (backends/tt/checks/)"
    case_dir, out = copy_case(tmp_path, *SOFTMAX), tmp_path / "out"
    done = subprocess.run([str(checks), "run", SOFTMAX[0], "--variant", variant, "--case", str(case_dir), "--out",
                           str(out)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=TIMEOUT)
    described = f"{' '.join(done.args)}: exit {done.returncode}\nstdout:\n{done.stdout}\nstderr:\n{done.stderr}"
    assert done.returncode == 1 and done.stdout == "", described
    assert done.stderr.splitlines()[-1:] and done.stderr.splitlines()[-1].startswith(
        f"bk_tt: error: {SOFTMAX[0]} {variant}: {CASE_MISFITS[variant]}"), described
    assert not out.exists()

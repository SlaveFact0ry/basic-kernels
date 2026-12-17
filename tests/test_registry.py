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
"""

import re
from pathlib import Path

import pytest

from ref.case_spec import BACKENDS as CPP_BACKENDS
from ref.case_spec import OPS
from tests.tolerances import lookup

SKELETON = {"passthrough", "zeros"}  # every op of every runner
SKELETON_TT = SKELETON | {"passthrough_bf16"}
RESERVED = {"stub", "passthrough", "passthrough_bf16", "zeros"}  # variant names of the kinds of the same name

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


def test_every_op_has_a_stub_or_kernels_with_tolerances(listed):
    """Every op has a stub or at least one kernel; for every kernel, lookup(backend, precision, determinism, op,
    output) has an entry for each output of the op."""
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
            for output in _outputs(op):
                try:
                    lookup(found.backend, row.precision, row.determinism, op, output)
                except KeyError as error:
                    problems.append(f"{op} {row.variant}: {error.args[0]}")
    assert not problems, "\n".join(problems)

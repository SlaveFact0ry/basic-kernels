"""Each requested runner's `list` against the op table and the registry rules (CONTEXT §5, §7, §8; the `list`
line, "op variant kind precision determinism", is tests/conftest.py's runner contract).

`list` is called once per backend per session (tests/conftest.py, fixture runner_lists); each test gets one
backend's result by calling the function the fixture listed gives. A missing runner fails every test here (a skip
with --allow-missing-backend); a `list` that failed or printed a line that is not "op variant kind precision
determinism" fails them.

For every backend: the list is sorted, names each (op, variant) once, and gives each skeleton variant its own kind;
every op it lists is in ref/case_spec.py's OPS and has passthrough and zeros (bk_tt also passthrough_bf16) and a
stub or a kernel, every kernel with a tolerance entry for each output of its op. For the C++ runners, the ops
listed are exactly the ops OPS gives the backend. The fake runner builds its list from OPS, so that comparison is
left out for it (it would compare OPS with itself); the other assertions apply to it as to every runner.
"""

from ref.case_spec import BACKENDS as CPP_BACKENDS
from ref.case_spec import OPS
from tests.tolerances import lookup

SKELETON = {"passthrough", "zeros"}  # every op of every runner
SKELETON_TT = SKELETON | {"passthrough_bf16"}
RESERVED = {"stub", "passthrough", "passthrough_bf16", "zeros"}  # variant names of the kinds of the same name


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

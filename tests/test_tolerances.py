"""Tests for tests/tolerances.py: the form, lookup() without defaults, every table covering every output of OPS,
condition B on the dumped cases, and the values being the rule's for the pinned must-pass measurements.

Condition B (task 020a): at every fp32 key's values, on every case in cases/ (seed 0), every must-pass
computation of tests/fp32_candidates.py passes compare() on every output, and every computation tagged must
fail in the case's label fails it on some output. The tags were set by distances to the fp64 file; these tests
judge each op against its prescribed file (the entry's Tol.ref: fp64 for BatchNorm, fp32 otherwise). A
must-fail computation that the values do not catch is not fixed by changing a value: it is pinned in UNCAUGHT
with its ratio and reason, and its test is a strict xfail (an XFAIL line in the summary; if it starts to be
caught, XPASS fails the run, so the list stays exact). Computations "not detectable" or "correct, other" are
not parametrised; `python -m tests.fp32_candidates --tolerances` reports their ratios.

The values follow one rule from the must-pass measurements over seeds 0 to 4 (tests/fp32_candidates.py,
"Tolerances"). Measuring five seeds takes minutes, so the measurements are pinned in VALUES_FILE, the output
of the command its first line names, exactly as printed:

    uv run python -m tests.fp32_candidates --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4 \\
        > tests/fp32_candidates_tolerances.md

The tests check that every table value is the rule's for the file's measurements (s, r0, a0), that the file
was written against the values now in tests/tolerances.py, that its list of uncaught must-fail computations is
UNCAUGHT, that each entry's comment quotes the file's measurements, and that no seed-0 measurement (taken here
anyway) lies above the file's. They cannot detect a measurement edited by hand together with the value it
gives, as long as it stays at or above its seed-0 value, nor a file left stale by a change that moves only
seeds 1 to 4; the remedy is to run the command again and compare, which belongs in the CI step that runs the
sweeps.

Machine dependence: the pinned figures and the dumped cases are float32 results of NumPy's exp and log code and
of the BLAS kernel, so they belong to the environment VALUES_FILE's header names (ref/dump.py's record; the
cases' own is cases/environment.json). The one test here that compares exact pinned figures with figures
computed now, test_pinned_measurements_agree_with_seed_0, first requires that environment of this process and
of the cases (fc.require_pinned_environment): elsewhere it fails, naming the differing fields and what to do (a
NumPy version that differs fails it by design: NumPy's exp and log code can change between releases). Condition
B is not gated: it asks whether the values accept this machine's correct computations and reject its wrong ones,
which is the question on any machine; a failure in another environment carries the environment note
(fc.environment_note), as the values were derived elsewhere. Every other test checks code, the pinned file
against the rule, and formats, and runs anywhere.

Cost: the computations run once per case (cached), BLAS on one thread; the condition B and seed-0 tests share
them.
"""

import ast
import dataclasses
import functools
import io
import json
import math
import re
import tokenize
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from ref.case_spec import OPS
from ref.dump import ENVIRONMENT_FILE, spec_case
from tests import case_files
from tests import fp32_candidates as fc
from tests import tolerances
from tests.compare import Refs, Tol, compare
from tests.tolerances import EQUAL, EXACT, PROVISIONAL, isclose, lookup

VALUES_FILE = Path(__file__).with_name("fp32_candidates_tolerances.md")
COMMAND = "uv run python -m tests.fp32_candidates --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4"
FP32_KEYS = [key for key in PROVISIONAL if key[1] == "fp32"]
CASES = case_files.dumped_cases()

# Must-fail computations the values do not catch: {(key, op, case label, computation): (ratio, reason)}. Empty:
# at seeds 0 to 4 every must-fail computation fails (VALUES_FILE, "Must-fail computations not caught").
UNCAUGHT = {}


def _op_outputs():
    return {(op, name) for op in OPS for case in OPS[op].cases(2) for name in case.expected}


# --- form and lookup -----------------------------------------------------------------------------------------


def test_isclose_form():
    """isclose(rtol, atol) bounds |a - e| by atol + rtol |e| per element, from e (the selected file in float64),
    and shows its values in its repr; rtol and atol must be finite floats >= 0."""
    e = np.array([0.0, -2.0, 4.0])
    refs = Refs(e.astype(np.float32), e)
    assert isclose(0.25, 0.5)(e, refs).tolist() == [0.5, 1.0, 1.5]
    assert repr(isclose(3.6e-7, 9.5e-7)) == "isclose(rtol=3.6e-07, atol=9.5e-07)"
    assert isclose(1, 0) == isclose(1.0, 0.0)
    for bad in ((-1e-9, 0.0), (0.0, math.inf), (math.nan, 0.0)):
        with pytest.raises(ValueError):
            isclose(*bad)
    assert EXACT == Tol(ref="fp32", bound=None)
    assert EQUAL == Tol(ref="fp32", bound=isclose(0.0, 0.0))


def test_lookup_has_no_default():
    """A key or an (op, output) that is not in PROVISIONAL is a KeyError naming it; the tables are plain dicts."""
    assert list(PROVISIONAL) == [("fake", "fp32", "det")]
    for key, table in PROVISIONAL.items():
        assert type(table) is dict, key
    with pytest.raises(KeyError, match="cuda"):
        lookup("cuda", "fp32", "det", "op00_saxpy", "y")
    with pytest.raises(KeyError, match="nondet"):
        lookup("fake", "fp32", "nondet", "op00_saxpy", "y")
    with pytest.raises(KeyError, match="'x' of op00_saxpy"):
        lookup("fake", "fp32", "det", "op00_saxpy", "x")
    with pytest.raises(KeyError, match="op99"):
        lookup("fake", "fp32", "det", "op99", "y")
    for changed in (("FAKE", "fp32", "det", "op00_saxpy", "y"), ("fake", "FP32", "det", "op00_saxpy", "y"),
                    ("fake", "fp32", "DET", "op00_saxpy", "y"), ("fake", "fp32", "det", "OP00_SAXPY", "y"),
                    ("fake", "fp32", "det", "op00_saxpy", "Y"), ("fake ", "fp32", "det", "op00_saxpy", "y")):
        with pytest.raises(KeyError):  # names match exactly: no case folding, no stripping
            lookup(*changed)
    assert lookup("fake", "fp32", "det", "op00_saxpy", "y") is PROVISIONAL[("fake", "fp32", "det")][("op00_saxpy", "y")]


@pytest.mark.parametrize("key", list(PROVISIONAL), ids="/".join)
def test_table_covers_every_op_output(key):
    """Every (op, output) of OPS has an entry, and no entry names an op or output that OPS does not have.
    Entries are isclose bounds (EXACT, bitwise, is for passthrough only) against the file the rule judges
    the op by: fp64 for BatchNorm, fp32 otherwise."""
    table = PROVISIONAL[key]
    assert set(table) == _op_outputs()
    for (op, output), tol in table.items():
        assert isinstance(tol, Tol) and isinstance(tol.bound, type(isclose(0.0, 0.0))), (op, output, tol)
        assert tol.ref == fc.judged_against(op), (op, output, tol)


def test_the_module_holds_comparison_values_only():
    """No reference-side limit here (those are ref/provisional.py's): the module's dicts are the PROVISIONAL
    tables, and every Tol in them is a kernel-vs-expected-output entry."""
    dicts = {name for name, value in vars(tolerances).items() if isinstance(value, dict) and not name.startswith("_")}
    assert dicts == {"FP32", "PROVISIONAL"}
    assert all(table is tolerances.FP32 for table in PROVISIONAL.values())
    for name in ("GRADCHECK", "CROSSCHECK", "FP32_BOUND"):
        assert not hasattr(tolerances, name)


# --- condition B on the dumped cases -------------------------------------------------------------------------


def _computations(op, label):
    """The computations condition B checks in a case label: must pass, and tagged must fail there."""
    return [c for c in fc.CANDIDATES[op] if c.role == "must pass" or c.must_fail(label)]


@functools.cache
def _results(case):
    """{computation: {output: ({key: CompareResult}, (s, points) for a must-pass computation)}} on the case's
    files (seed 0), each computation run once, BLAS on one thread; s and points against the file the rule
    judges the op by."""
    spec = spec_case(case.op, case.name)
    assert spec is not None, f"{case.path}: not a case of ref/case_spec.py"
    spec = dataclasses.replace(spec, params=case.manifest["params"])
    inputs = case_files.inputs(case)
    refs = {name: case_files.refs(case, name) for name in case.outputs}
    ref = fc.judged_against(case.op)
    results = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for candidate in _computations(case.op, fc.label_of(case.name)):
            with np.errstate(all="ignore"):
                outputs = fc.run(case.op, candidate, spec, inputs)
            per_output = {}
            for name, actual in outputs.items():
                verdicts = {key: compare(actual, refs[name], lookup(*key, case.op, name)) for key in FP32_KEYS}
                measured = None
                if candidate.role == "must pass":
                    e = getattr(refs[name], ref).astype(np.float64)
                    measured = (fc.elementwise(actual, e), fc.dominant_points(actual, e))
                per_output[name] = (verdicts, measured)
            results[candidate.name] = per_output
    return results


def _condition_b_params():
    params = []
    for key in FP32_KEYS:
        for case in CASES:
            label = fc.label_of(case.name)
            for candidate in _computations(case.op, label):
                marks = []
                if (key, case.op, label, candidate.name) in UNCAUGHT:
                    ratio, reason = UNCAUGHT[(key, case.op, label, candidate.name)]
                    marks = [pytest.mark.xfail(strict=True, reason=f"ratio {ratio}: {reason}")]
                params.append(pytest.param(key, case, candidate.name, marks=marks,
                                           id=f"{'/'.join(key)}/{case.op}/{case.name}/{candidate.name}"))
    return params or [pytest.param(None, None, None, id="no-cases")]


@pytest.mark.parametrize("key, case, computation", _condition_b_params())
@fc.environment_note(VALUES_FILE, cases_record=lambda: _cases_record())
def test_condition_b(key, case, computation):
    """A must-pass computation passes on every output; a must-fail one fails on some output, as "tolerance"
    (as "nonfinite_actual" where its output has a NaN or an Inf)."""
    if case is None:
        pytest.fail(case_files.missing_message())
    role = next(c.role for c in fc.CANDIDATES[case.op] if c.name == computation)
    verdicts = {name: verdict[key] for name, (verdict, _) in _results(case)[computation].items()}
    if role == "must pass":
        assert all(result.ok for result in verdicts.values()), verdicts
        return
    failed = {name: result for name, result in verdicts.items() if not result.ok}
    assert failed, verdicts
    for name, result in failed.items():
        assert result.reason == ("nonfinite_actual" if result.max_abs == math.inf else "tolerance"), (name, result)


def test_condition_b_cases_are_the_whole_dump():
    """The cases directory holds exactly the dump of ref/case_spec.py at the dump's batch sizes (tests/case_files.py,
    dump_problems): a missing or extra case would change the condition B tests above without failing them."""
    assert CASES, case_files.missing_message()
    problems = case_files.dump_problems()
    assert not problems, "\n".join(problems)


# --- the values: the rule's, from the pinned measurements ----------------------------------------------------


def test_rule_constants_are_pinned():
    """M, the floor u, the ops judged against fp64 and the default key, as the module docstring states them."""
    assert fc.TOLERANCE_MARGIN == 3 and fc.U32 == 2.0**-24
    assert fc.FP64_JUDGED == ("op03_bn_fwd", "op03_bn_bwd") and fc.TOLERANCE_KEY == ("fake", "fp32", "det")


def test_rule_arithmetic():
    """ceil2 rounds up to two significant digits, its factor applied exactly; dominant_points keeps exactly what
    max(d - r |e|) and max d / (atol + rtol |e|) need; the rule gives EQUAL only for s = 0 against fp32."""
    assert [fc.ceil2(x) for x in (0.0, 3.51e-7, 9.95, 1.0, 0.0101, 3 * fc.U32)] == [
        0.0, 3.6e-7, 10.0, 1.0, 0.011, 1.8e-7]
    assert fc.ceil2(0.5, 3) == 1.5 and fc.ceil2(fc.U32, 3) == 1.8e-7 and fc.ceil2(1.17e-7, 3) == 3.6e-7
    rng = np.random.default_rng(0)
    e = rng.standard_normal(5000)
    result = (e + rng.standard_normal(5000) * 1e-3 * (1 + np.abs(e))).astype(np.float32)
    d = np.abs(result.astype(np.float64) - e)
    points = fc.dominant_points(result, e)
    assert points[0].size < 100
    for r in (0.0, 1e-6, 1e-3, 1.0):
        assert fc.atol_needed([points], r) == max(0.0, float(np.max(d - r * np.abs(e))))
        assert fc.points_ratio([points], r, 1e-3) == float(np.max(d / (1e-3 + r * np.abs(e))))
    assert fc.points_ratio([(np.array([0.0, 1.0]), np.array([0.0, 2.0]))], 0.0, 0.0) == math.inf
    assert fc.points_ratio([(np.array([0.0]), np.array([0.0]))], 0.0, 0.0) == 0.0
    assert fc.tolerance_rule("fp32", 0.0, 0.0) is EQUAL
    assert fc.tolerance_rule("fp64", 0.0, 0.0) == Tol(ref="fp64", bound=isclose(1.8e-7, 0.0))
    assert fc.tolerance_rule("fp32", 1.17e-7, 3.15e-7) == Tol(ref="fp32", bound=isclose(3.6e-7, 9.5e-7))
    assert fc.tolerance_rule("fp64", 1e-8, 1.01e-3) == Tol(ref="fp64", bound=isclose(1.8e-7, 3.1e-3))


def _number(text):
    return None if text == "-" else float(text)


def _pinned():
    """(first line, {(op, output): row}, {(op, case label, computation)} not caught) from VALUES_FILE."""
    lines = VALUES_FILE.read_text(encoding="utf-8").splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("| op | output | ref |"))
    rows = {}
    for line in lines[header + 2:]:
        if not line.startswith("| "):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        op, output, ref, _, s, source, r0, a0, rule, current = cells[:10]
        rows[(op, output)] = {"ref": ref, "s": float(s), "source": source, "r0": _number(r0), "a0": _number(a0),
                              "rule": rule, "current": current}
    section = lines.index("## Must-fail computations not caught")
    uncaught = set()
    for line in lines[section + 1:]:
        if line.startswith("## "):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("| ") and cells[0] in OPS:
            uncaught.add(tuple(cells[:3]))
    return lines[0], rows, uncaught


def test_values_are_the_rule_for_the_pinned_measurements():
    """VALUES_FILE is the output of COMMAND (its first line); it has a row for every (op, output); in each,
    r0 = max(s, u), the rule's value from (ref, s, a0) is the one printed and the table's entry of every fp32
    key, and the entry printed as current is the table's (the file was written against these values)."""
    first, rows, _ = _pinned()
    assert first == f"`{COMMAND}`"
    assert set(rows) == _op_outputs()
    for (op, output), row in rows.items():
        assert row["ref"] == fc.judged_against(op)
        if row["r0"] is None:
            assert row["s"] == 0 and row["a0"] is None and row["ref"] == "fp32", (op, output, row)
        else:
            assert row["r0"] == max(row["s"], fc.U32), (op, output, row)
        rule = fc.tolerance_rule(row["ref"], row["s"], row["a0"] or 0.0)
        assert row["rule"] == fc.describe(rule), (op, output, row)
        for key in FP32_KEYS:
            assert lookup(*key, op, output) == rule, (key, op, output, row)
        assert row["current"] == fc.describe(lookup(*fc.TOLERANCE_KEY, op, output)), (op, output, row)


def test_uncaught_is_the_pinned_measurement():
    """UNCAUGHT names exactly the must-fail computations that VALUES_FILE reports as not caught."""
    _, _, uncaught = _pinned()
    assert uncaught == {(op, label, name) for key, op, label, name in UNCAUGHT if key == fc.TOLERANCE_KEY}


def _cases_record():
    """The dumped cases' environment record (environment.json), as ref/dump.py wrote it."""
    return json.loads((case_files.cases_dir() / ENVIRONMENT_FILE).read_text(encoding="utf-8"))


def test_the_seed_0_test_requires_the_cases_environment(tmp_path, monkeypatch):
    """test_pinned_measurements_agree_with_seed_0 itself fails with the environment message, naming the cases'
    field, when the cases' environment.json names another environment, whatever this process runs (here a copy
    with another NumPy version; the test's cases stay the real ones): removing its precondition, or the cases
    from it, fails here."""
    record = _cases_record()
    record["numpy"] += "-other"
    (tmp_path / ENVIRONMENT_FILE).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setenv(case_files.CASES_DIR_VARIABLE, str(tmp_path))
    expected = r"numpy: pinned '[^']*', the cases \(environment.json\) '[^']*-other'"
    with pytest.raises(pytest.fail.Exception, match=expected):
        test_pinned_measurements_agree_with_seed_0()


def test_pinned_measurements_agree_with_seed_0():
    """The file's s and a0 are over seeds 0 to 4, so the seed-0 measurements (here, from the dumped files) may
    not exceed them: s at seed 0 <= s, and F at seed 0 of the file's r0 <= a0 (relative slack 1e-9: both run
    the same float32 computations on bit-identical inputs and expected outputs: hence the precondition)."""
    assert CASES, case_files.missing_message()
    fc.require_pinned_environment(VALUES_FILE, _cases_record())  # exact pinned figures: see the module docstring
    _, rows, _ = _pinned()
    measured = {}
    for case in CASES:
        for computation, per_output in _results(case).items():
            for name, (_, values) in per_output.items():
                if values is not None:
                    measured.setdefault((case.op, name), []).append(values)
    assert set(measured) == set(rows)
    for (op, output), values in measured.items():
        row = rows[(op, output)]
        s0 = max(s for s, _ in values)
        assert s0 <= row["s"] * (1 + 1e-9), (op, output, s0, row)
        if row["r0"] is not None:
            a0 = fc.atol_needed([points for _, points in values], row["r0"])
            assert a0 <= row["a0"] * (1 + 1e-9), (op, output, a0, row)


def _entry_comments():
    """{(op, output): the comment lines between the previous entry of FP32 (or its opening line) and the key}."""
    source = Path(tolerances.__file__).read_text(encoding="utf-8")
    comments = {token.start[0]: token.string.lstrip("#").strip()
                for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type == tokenize.COMMENT}
    node = next(node for node in ast.parse(source).body
                if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "FP32")
    blocks, previous = {}, node.lineno
    for key, value in zip(node.value.keys, node.value.values):
        blocks[ast.literal_eval(key)] = " ".join(comments[n] for n in range(previous + 1, key.lineno) if n in comments)
        previous = value.end_lineno
    return blocks, source


ENTRY_BASIS = re.compile(r"s (\S+) \(([^,]+), seed (\d+), (.+?)\), a0 (\S+)\.")


def test_every_entry_quotes_its_measurements():
    """Each FP32 entry's comment names the row of the block's command that reproduces its basis ("Reproduce: the
    block's command, table "Per output", row `<op> <output>`", a row of VALUES_FILE) and quotes that row: s (2
    digits), the case, seed and computation it was measured on, and a0 (2 digits); an EQUAL entry says s = 0 and
    why the output is exact ("Exact: ..."). The PROVISIONAL block names COMMAND as the block's command."""
    _, rows, _ = _pinned()
    blocks, source = _entry_comments()
    assert set(blocks) == set(rows)
    header = source[source.index("--- PROVISIONAL (CONTEXT §1.2)"):source.index("FP32: dict[")]
    assert f"# Reproduce: `{COMMAND}`" in header and '"Reproduce: the block\'s command, table' in header
    assert "--- end PROVISIONAL" in source
    for (op, output), text in blocks.items():
        assert f'Reproduce: the block\'s command, table "Per output", row `{op} {output}`.' in text, (op, output, text)
        row = rows[(op, output)]
        case, seed, computation = (part.strip() for part in re.fullmatch(r"(.+), seed (\d+), (.+)",
                                                                           row["source"]).groups())
        if row["r0"] is None:
            assert "s 0: every must-pass result equals the fp32 file. Exact: " in text, (op, output, text)
            assert len(text.split("Exact: ", 1)[1].split("Reproduce:", 1)[0].strip()) > 20, (op, output, text)
            continue
        match = ENTRY_BASIS.search(text)
        assert match, (op, output, text)
        s, where, at, name, a0 = match.groups()
        assert (float(s), float(a0)) == (float(f"{row['s']:.1e}"), float(f"{row['a0']:.1e}")), (op, output, text)
        assert (where, at, name) == (case, seed, computation), (op, output, text)


def test_tolerances_output_starts_with_its_own_command(capsys):
    """--tolerances prints the command line it was run with (from its arguments) and a blank line first, so that
    VALUES_FILE is the command's output exactly, then the environment it measures in, and the per-output table."""
    assert fc.main(["--tolerances", "--op", "op02_softmax_ce", "--batch", "2", "--seed", "0"]) == 0
    lines = capsys.readouterr().out.splitlines()
    command = "uv run python -m tests.fp32_candidates --tolerances --batch 2 --seed 0 --op op02_softmax_ce"
    environment = fc.environment_lines(fc.environment_fields())
    assert lines[:2 + len(environment) + 1] == [f"`{command}`", "", *environment, ""]
    assert "## Per output (key fake/fp32/det)" in lines
    for output in ("loss", "dx"):
        row = next(line for line in lines if line.startswith(f"| op02_softmax_ce | {output} | fp32 |"))
        assert f" | {fc.describe(lookup('fake', 'fp32', 'det', 'op02_softmax_ce', output))} | " in row


def test_pinned_files_name_one_environment():
    """VALUES_FILE's header names, after its command line, the environment it was measured in, with exactly the
    fields fc.environment_fields reads, and it is the environment of MINIMA_FILE: both files are regenerated
    together (any machine runs this; the values may be another machine's)."""
    lines = VALUES_FILE.read_text(encoding="utf-8").splitlines()
    pinned = fc.pinned_environment(VALUES_FILE)
    assert list(pinned) == list(fc.environment_fields())
    assert lines[1:4 + len(pinned)] == ["", *fc.environment_lines(pinned), ""]
    assert pinned == fc.pinned_environment(VALUES_FILE.with_name("fp32_candidates_minima.md"))


def test_only_condition_b_carries_the_environment_note():
    """Condition B runs on any machine and carries the environment note (VALUES_FILE's, with the cases'); the
    exact-figure seed-0 test has the precondition instead; no other test here depends on the machine."""
    noted = {name: value.environment_note for name, value in globals().items()
             if name.startswith("test_") and getattr(value, "environment_note", None) is not None}
    assert noted == {"test_condition_b": VALUES_FILE}

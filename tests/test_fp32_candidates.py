"""Tests for tests/fp32_candidates.py: the candidates' interface and tags, the correct ones within the
reference's float32 error model, the wrong ones separated from every correct one as tagged, and the BatchNorm
separations at the values `python -m tests.fp32_candidates` prints (seed 0, B = 100 and 128, the dumped cases),
so that a change of inputs that erodes them fails here.

Float32 figures depend on the machine: NumPy's exp and log code and the BLAS kernel (the environment that
MINIMA_FILE's header names, as ref/dump.py records it). One test compares exact pinned figures with figures
computed now, test_pinned_minima_agree_with_seed_0 (no seed-0 minimum below the pinned one, to the 3 printed
digits: another kernel moves the GEMM minima by more than that, either way): it first requires that environment
(fc.require_pinned_environment), runs as strictly as ever there, and elsewhere is skipped, the reason naming
each differing field with its pinned and current value and what to do. The tests of
MACHINE_MEASURED have expectations measured in that environment but hold within margins (separations by 10,
ratios within 0.9 of the recorded ones, which candidates the reference's bound tells apart): they run on any
machine, and a failure in another environment carries the environment note (fc.environment_note). The other
tests hold on any machine: they check the code's constants, the pinned file against the rule, relations by
construction, analytic bounds, and formats."""

import math
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from ref.case_spec import OPS
from ref.dump import draw_inputs, environment
from tests import fp32_candidates as fc

REAL_BATCHES = (100, 128)
FACTOR = fc.SEPARATION  # the tagging rule's factor (tests/fp32_candidates.py: 10)
MARGIN = 0.9            # the recorded BatchNorm ratios may drop by this factor before a test fails
MINIMA_FILE = Path(__file__).with_name("fp32_candidates_minima.md")  # the rule's data, printed by the command

# The BatchNorm summary ratios (normwise, elementwise) at seed 0, as `python -m tests.fp32_candidates --op
# op03_bn_fwd --op op03_bn_bwd` prints them: per case, and for the owner's BatchNorm requirement (OWNER_PAIRS: the
# wrong computations the BatchNorm cases must reject, tests/fp32_candidates.py).
BN_SUMMARY = {
    ("op03_bn_fwd", "benign_b100"): (155, 94.2), ("op03_bn_fwd", "stress_b100"): (65.6, 58.4),
    ("op03_bn_fwd", "benign_b128"): (152, 50.5), ("op03_bn_fwd", "stress_b128"): (76.6, 38.6),
    ("op03_bn_bwd", "benign_b100"): (180, 3160), ("op03_bn_bwd", "stress_b100"): (144, 1580),
    ("op03_bn_bwd", "benign_b128"): (170, 1650), ("op03_bn_bwd", "stress_b128"): (138, 1850),
}
OWNER_PAIRS = {  # (case, wrong candidate): its × pass in (normwise, elementwise)
    ("benign_b100", "unbiased variance"): (155, 94.2), ("benign_b128", "unbiased variance"): (152, 50.5),
    ("benign_b100", "epsilon 1e-5"): (2.8e6, 2.87e6), ("benign_b128", "epsilon 1e-5"): (3.68e6, 2.93e6),
    ("stress_b100", "one-pass variance, pairwise sums"): (423, 457),
    ("stress_b128", "one-pass variance, pairwise sums"): (537, 284),
    ("stress_b100", "one-pass variance, sequential sums"): (6.79e5, 6.1e5),
    ("stress_b128", "one-pass variance, sequential sums"): (7.2e5, 6.55e5),
}


@pytest.fixture(scope="module")
def measured():
    """{(op, case): Measured} for every op at B = 100 and 128, seed 0 (about 15 s)."""
    return {(m.op, m.case): m for m in fc.measure(list(fc.CANDIDATES), REAL_BATCHES, [0])}


def _labels(op):
    return {fc.label_of(case.name) for batch in (2, *REAL_BATCHES) for case in OPS[op].cases(batch)}


# Every wrong candidate's tag, pinned: the case labels where it must fail (("*",): all), or () where it is not
# detectable. A tag changes only together with this table (and with the measurement that justifies it).
EXPECTED_TAGS = {
    "op00_saxpy": {
        "sign flipped": ("*",),
        "x and y swapped": ("*",),
        "a read as an integer": ("*",),
        "a rounded to bfloat16": (),
        "y not written": ("*",),
    },
    "op01_relu_fwd": {
        "mask x < 0": (),
    },
    "op01_relu_bwd": {
        "mask x < 0": ("*",),
        "mask from dout": ("*",),
    },
    "op01_adam": {
        "eps 0": ("*",),
        "eps 1e-8": ("*",),
        "eps inside the square root": ("*",),
        "1 - beta in float32": (),
        "lr_t computed in float32": (),
        "lr_t rounded the other way": (),
        "no bias correction": ("*",),
        "textbook bias correction": ("*",),
        "p updated with the old m": ("*",),
        "p updated with the old v": ("W2",),
    },
    "op02_softmax_ce": {
        "no row-max subtraction": ("*",),
        "one global maximum": ("*",),
        "loss without +1e-7": (),
        "loss summed, not averaged": ("*",),
        "dx not divided by the batch size": ("*",),
    },
    "op03_bn_fwd": {
        "unbiased variance": ("*",),
        "epsilon 1e-5": ("*",),
        "epsilon 0": ("*",),
        "var output after epsilon": (),
        "one-pass variance, sequential sums": ("stress",),
        "one-pass variance, pairwise sums": ("stress",),
        "statistics over all channels": ("*",),
        "per-feature statistics over N": ("*",),
        "gamma left out": ("*",),
        "mean not subtracted": ("*",),
    },
    "op03_bn_bwd": {
        "epsilon 1e-5": ("benign",),
        "statistics recomputed, sequential sums": (),
        "statistics recomputed, pairwise sums": (),
        "mean term dropped": ("*",),
        "variance term dropped": ("*",),
        "statistics treated as constants": ("*",),
        "dgamma from xc": ("*",),
        "dgamma and dbeta averaged": ("*",),
    },
    "op03_bias_grad": {
        "mean instead of sum": ("*",),
        "other layout": ("*",),
    },
    "op04_gemm_tn": {
        "transpose flag missed": ("*",),
        "c written transposed": ("*",),
        "last k skipped": ("*",),
    },
    "op04_gemm_nt": {
        "transpose flag missed": ("*",),
        "c written transposed": ("*",),
        "last k skipped": ("*",),
    },
    "op05_im2col": {
        "column order (filter row, filter column, channel)": (),
        "window transposed": ("*",),
        "positions transposed": ("*",),
    },
    "op05_col2im": {
        "overwrite instead of add": ("conv1",),
        "window transposed": ("*",),
    },
    "int_gemm_nn": {
        "transpose flag missed": ("*",),
        "c written transposed": ("*",),
        "last k skipped": ("*",),
    },
    "int_maxpool_fwd": {
        "output rows and columns swapped": ("*",),
    },
    "int_maxpool_bwd": {
        "split among tied maxima": ("*",),
        "to the last maximum": ("*",),
        "first maximum in column-major order": ("*",),
    },
    "int_bias_add": {
        "other layout": ("*",),
    },
}


def test_constants_and_tags_are_pinned():
    """The tagging rule's factor, seeds and batch sizes, the margin of the recorded ratios, and every wrong
    candidate's tag, are what the report states: lowering the factor, or turning a not-detectable
    candidate into a must-fail one (or back), fails here directly."""
    assert (fc.SEPARATION, fc.RULE_SEEDS, fc.RULE_BATCHES, MARGIN) == (10, (0, 1, 2, 3, 4), (100, 128), 0.9)
    tags = {op: {c.name: c.fails for c in candidates if c.role == "wrong"} for op, candidates in fc.CANDIDATES.items()}
    assert tags == EXPECTED_TAGS


def test_every_op_has_tagged_candidates():
    """Every op has a must-pass candidate; names are unique; a wrong one states its mistake and, in each
    case label, either must fail there or says why it is not detectable."""
    assert list(fc.CANDIDATES) == list(OPS)
    for op, candidates in fc.CANDIDATES.items():
        names = [c.name for c in candidates]
        assert len(set(names)) == len(names), op
        assert any(c.role == "must pass" for c in candidates), op
        labels = _labels(op)
        for c in candidates:
            assert c.role in ("must pass", "correct, other", "wrong") and c.note, (op, c.name)
            if c.role != "wrong":
                assert not c.fails and not c.undetectable, (op, c.name)
                continue
            assert set(c.fails) <= labels | {"*"}, (op, c.name, c.fails)
            if not all(c.must_fail(label) for label in labels):
                assert c.undetectable, (op, c.name)


def test_owner_lists_are_tagged_as_decided():
    """The owner's BatchNorm requirement: benign must reject the unbiased variance and epsilon 1e-5, stress the one-pass
    variance; the two-pass computations with sequential and pairwise sums must pass in both."""
    bn = {c.name: c for c in fc.CANDIDATES["op03_bn_fwd"]}
    assert [c.name for c in fc.CANDIDATES["op03_bn_fwd"] if c.role == "must pass"] == [
        "two-pass, sequential sums", "two-pass, pairwise sums"]
    assert bn["unbiased variance"].must_fail("benign") and bn["epsilon 1e-5"].must_fail("benign")
    assert bn["one-pass variance, pairwise sums"].must_fail("stress")
    assert bn["one-pass variance, sequential sums"].must_fail("stress")


@pytest.mark.parametrize("op", list(OPS))
def test_candidates_return_float32_outputs_of_the_expected_shapes(op):
    """At B = 2: every candidate gives exactly the expected names, float32, the declared shapes, from
    read-only inputs (fc.run checks; a write into an input raises)."""
    for case in OPS[op].cases(2):
        inputs = draw_inputs(0, op, case)
        for candidate in fc.CANDIDATES[op]:
            with np.errstate(all="ignore"):
                outputs = fc.run(op, candidate, case, inputs)
            assert all(a.dtype == np.float32 for a in outputs.values()), (op, candidate.name)


# Wrong candidates that give a correct candidate's outputs on every case, by construction (their reasons
# say why); every other wrong one must differ somewhere, or it tests nothing.
SAME_AS_CORRECT = {
    ("op00_saxpy", "a rounded to bfloat16"),            # a = 2.5 is exact in bfloat16
    ("op01_relu_fwd", "mask x < 0"),                     # x = 0 gives 0 either way
    ("op05_im2col", "column order (filter row, filter column, channel)"),  # one input channel
    ("op03_bn_bwd", "statistics recomputed, sequential sums"),  # exact sums: the given statistics
    ("op03_bn_bwd", "statistics recomputed, pairwise sums"),
}


@pytest.mark.parametrize("op", list(OPS))
def test_wrong_candidates_compute_something_else(op):
    """At B = 2, every wrong candidate differs bit for bit from every must-pass one in some case, except
    SAME_AS_CORRECT, which equal one in every case."""
    outputs = {}
    for case in OPS[op].cases(2):
        inputs = draw_inputs(0, op, case)
        for candidate in fc.CANDIDATES[op]:
            with np.errstate(all="ignore"):
                result = fc.run(op, candidate, case, inputs)
            outputs.setdefault(candidate.name, []).append(np.concatenate([a.ravel() for a in result.values()]))
    passing = [c.name for c in fc.CANDIDATES[op] if c.role == "must pass"]
    for candidate in (c for c in fc.CANDIDATES[op] if c.role == "wrong"):
        same = [all(np.array_equal(a, b, equal_nan=True) for a, b in zip(outputs[candidate.name], outputs[name]))
                for name in passing]
        assert any(same) == ((op, candidate.name) in SAME_AS_CORRECT), (op, candidate.name)


def test_summation_orders():
    """seq_sum adds in index order, pw_sum as a tree: they agree with exact sums on integers and differ
    from each other on generic float32 values; _matmul's three orders agree within float32 rounding."""
    rng = np.random.default_rng(0)
    integers = rng.integers(-100, 100, (1001, 3)).astype(np.float32)
    assert np.array_equal(fc.seq_sum(integers), integers.astype(np.int64).sum(axis=0).astype(np.float32))
    assert np.array_equal(fc.pw_sum(integers), fc.seq_sum(integers))
    values = (1 + rng.random(100_001)).astype(np.float32)
    order = np.float32(0)
    for v in values:
        order = np.float32(order + v)
    assert fc.seq_sum(values) == order and fc.pw_sum(values) != order
    a, b = rng.standard_normal((7, 300)).astype(np.float32), rng.standard_normal((300, 5)).astype(np.float32)
    exact = a.astype(np.float64) @ b
    for kind in ("blas", "sequential", "pairwise"):
        c = fc._matmul(a, b, kind)
        assert c.dtype == np.float32 and np.abs(c - exact).max() <= 300 * 2**-24 * (np.abs(a) @ np.abs(b)).max()


@fc.environment_note(MINIMA_FILE)
def test_correct_candidates_are_within_the_reference_error_model(measured):
    """The correct candidates the model covers are within ref/fp32_bounds.py's bound of fp64 (÷ bound <= 1):
    the level the error model predicts for any order of additions."""
    checked = 0
    for m in measured.values():
        for row in m.rows:
            if row.candidate.role == "must pass" and row.candidate.bounded:
                assert row.over_bound <= 1, (m.op, m.case, row.candidate.name, row.over_bound)
                checked += 1
    assert checked > 100


@fc.environment_note(MINIMA_FILE)
def test_must_fail_candidates_are_separated_at_seed_0(measured):
    """At seed 0 (the dumped cases), every must-fail candidate is at least FACTOR times the worst must-pass
    one, in both measures (or, where every must-pass candidate is exact, simply differs): the rule's
    condition, checked live at the one seed the suite measures."""
    for (op, case), m in measured.items():
        worst = {name: m.summary(name)[0] for name in ("normwise", "elementwise")}
        for row in m.rows:
            for name in ("normwise", "elementwise"):
                low, value = getattr(worst[name], name), getattr(row, name)
                if row.expected == "must fail":
                    assert value > 0 and value >= FACTOR * low, (op, case, row.candidate.name, name, value, low)


def _number(text):
    return math.inf if text == "inf" else float(text)


def _pinned_minima():
    """(command line, {(op, label, candidate): (normwise, elementwise, rule's tag)}) from MINIMA_FILE."""
    lines = MINIMA_FILE.read_text(encoding="utf-8").splitlines()
    table = {}
    for line in lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if line.startswith("| ") and len(cells) == 7 and cells[0] not in ("op", "---"):
            op, label, name, normwise, elementwise, rule, _ = cells
            table[(op, label, name)] = (_number(normwise), _number(elementwise), rule)
    return lines[0], table


def test_tags_follow_the_rule_over_seeds_0_to_4():
    """The rule (tests/fp32_candidates.py): must fail in a case label exactly when the smallest × pass over
    seeds 0 to 4 and both batch sizes is at least FACTOR in both measures. Measuring five seeds takes over a
    minute, so the minima are pinned in MINIMA_FILE, the command's output as it prints it (its first line
    names the command); the table covers every wrong candidate in every case label, and every tag is the
    rule's."""
    command, table = _pinned_minima()
    assert command == "`uv run python -m tests.fp32_candidates --minima --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`"
    expected_keys = {(op, fc.label_of(case.name), c.name) for op, candidates in fc.CANDIDATES.items()
                     for batch in fc.RULE_BATCHES for case in OPS[op].cases(batch)
                     for c in candidates if c.role == "wrong"}
    assert set(table) == expected_keys
    candidates = {(op, c.name): c for op, cs in fc.CANDIDATES.items() for c in cs}
    for (op, label, name), (normwise, elementwise, rule) in table.items():
        assert rule == fc.rule_tag((normwise, elementwise)), (op, label, name)
        tagged = "must fail" if candidates[(op, name)].must_fail(label) else "not detectable"
        assert tagged == rule, (op, label, name, normwise, elementwise)


def test_minima_output_starts_with_its_own_command(capsys):
    """--minima prints the command line it was run with (from its arguments) and a blank line before the
    table, so that MINIMA_FILE is the command's output exactly (tests/fp32_candidates.py)."""
    assert fc.main(["--minima", "--op", "op00_saxpy", "--batch", "2", "--seed", "0"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["`uv run python -m tests.fp32_candidates --minima --batch 2 --seed 0 --op op00_saxpy`", ""]
    environment = fc.environment_lines(fc.environment_fields())
    assert lines[2:2 + len(environment)] == environment and lines[2 + len(environment)] == ""
    rest = lines[3 + len(environment):]
    assert rest[0].startswith("Smallest × pass over batch sizes [2] and seeds [0]")
    assert rest[2] == "| op | case | computation | min × pass normwise | min × pass elementwise | rule | tagged |"


def test_minima_file_names_its_environment():
    """MINIMA_FILE's header names, after its command line, the environment it was measured in: exactly the
    fields fc.environment_fields reads (the values are this machine's or another's; any machine runs this)."""
    lines = MINIMA_FILE.read_text(encoding="utf-8").splitlines()
    pinned = fc.pinned_environment(MINIMA_FILE)
    assert list(pinned) == list(fc.environment_fields())
    assert lines[1:4 + len(pinned)] == ["", *fc.environment_lines(pinned), ""]


def test_environment_problem_names_the_differing_fields(tmp_path):
    """The precondition's message: every differing field with the pinned and the current value, against this
    process and against a cases record, and what to do; no message when nothing differs."""
    current = fc.environment_fields()
    assert fc.environment_problem(_pinned_copy(tmp_path, current)) is None
    changed = dict(current, blas=current["blas"] + "-other")  # differs from whatever this machine runs
    changed["numpy exp float32"] = current["numpy exp float32"] + "-other"
    path = _pinned_copy(tmp_path, changed)
    message = fc.environment_problem(path)
    assert message.startswith(f"{fc.shown(path)} was measured in another environment:")
    assert f"  blas: pinned {changed['blas']!r}, this process {current['blas']!r}" in message
    assert (f"  numpy exp float32: pinned {changed['numpy exp float32']!r}, this process "
            f"{current['numpy exp float32']!r}") in message
    assert message.count("\n  ") == 2
    assert "OPENBLAS_CORETYPE" in message and "NPY_DISABLE_CPU_FEATURES" in message and "regenerate both" in message
    assert fc.NOT_COMPARED == ("python",)  # a record: a Python patch release cannot change these figures
    assert fc.environment_problem(_pinned_copy(tmp_path, dict(current, python="CPython 0.0.0"))) is None
    with threadpool_limits(limits=1, user_api="blas"):
        record = environment()  # as ref/dump.py writes it to environment.json
    record["numpy"] = "0.0"
    message = fc.environment_problem(_pinned_copy(tmp_path, current), record)
    assert f"  numpy: pinned {current['numpy']!r}, the cases (environment.json) '0.0'" in message
    assert "names no environment" in fc.environment_problem(_without_environment(tmp_path))


# The tests whose expectations were measured in MINIMA_FILE's environment but hold within margins: they run on any
# machine and carry the environment note on a failure (module docstring).
MACHINE_MEASURED = ("test_correct_candidates_are_within_the_reference_error_model",
                    "test_must_fail_candidates_are_separated_at_seed_0", "test_bn_summary_ratios_are_as_reported",
                    "test_bn_owner_pairs_are_separated_as_reported", "test_welford_is_reported_not_required",
                    "test_bn_bound_cannot_tell_some_wrong_batchnorms_from_rounding")


def test_machine_measured_tests_carry_the_environment_note():
    """Exactly the tests of MACHINE_MEASURED carry fc.environment_note for MINIMA_FILE: removing it from one, or
    adding it elsewhere, fails here."""
    noted = {name for name, value in globals().items()
             if name.startswith("test_") and getattr(value, "environment_note", None) is not None}
    assert noted == set(MACHINE_MEASURED)
    assert all(globals()[name].environment_note == MINIMA_FILE for name in MACHINE_MEASURED)


def test_the_environment_note_is_added_to_a_failure_in_another_environment(tmp_path):
    """fc.environment_note: a failing test's message keeps its own text and, when the pinned environment differs
    (here this process's NumPy version, or the cases' blas), ends with the note naming the fields and what to do;
    in the pinned environment, and for a passing test, nothing changes."""
    current = fc.environment_fields()
    other = _pinned_copy(tmp_path, dict(current, numpy=current["numpy"] + "-other"))
    same = _pinned_copy(tmp_path, current)

    def failing(value):
        assert value == 2, "the measured figure"

    with pytest.raises(AssertionError) as info:
        fc.environment_note(other)(failing)(1)
    text = str(info.value)
    assert "the measured figure" in text and fc.ENVIRONMENT_NOTE.format(path=fc.shown(other)) in text
    assert f"  numpy: pinned {current['numpy'] + '-other'!r}, this process {current['numpy']!r}" in text
    assert "OPENBLAS_CORETYPE" in text and "regenerate both" in text
    with pytest.raises(AssertionError) as info:
        fc.environment_note(same)(failing)(1)
    assert "the measured figure" in str(info.value) and "environment" not in str(info.value)
    assert fc.environment_note(other)(failing)(2) is None
    with threadpool_limits(limits=1, user_api="blas"):
        record = environment()
    record["blas"] = [dict(library, architecture="Other") for library in record["blas"]]
    with pytest.raises(AssertionError) as info:
        fc.environment_note(same, cases_record=lambda: record)(failing)(1)
    assert "the cases (environment.json)" in str(info.value) and "Other" in str(info.value)


def test_the_seed_0_minima_test_requires_the_pinned_environment(tmp_path, monkeypatch):
    """test_pinned_minima_agree_with_seed_0 itself is skipped, not failed, when MINIMA_FILE names another
    environment (here a copy whose NumPy version differs), the reason naming the file and the differing field with
    its pinned and current value: removing its precondition, or a pass or a failure in place of the skip, fails
    here."""
    lines = MINIMA_FILE.read_text(encoding="utf-8").splitlines()
    numpy = lines.index(f"- numpy: {fc.pinned_environment(MINIMA_FILE)['numpy']}")
    lines[numpy] += "-other"
    altered = tmp_path / MINIMA_FILE.name
    altered.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setitem(globals(), "MINIMA_FILE", altered)
    with pytest.raises(pytest.skip.Exception) as skipped:
        test_pinned_minima_agree_with_seed_0(measured=None)
    reason = skipped.value.msg.splitlines()
    current = fc.environment_fields()["numpy"]
    assert reason[0] == f"{fc.shown(altered)} was measured in another environment:"
    assert f"  numpy: pinned {lines[numpy][len('- numpy: '):]!r}, this process {current!r}" in reason


def test_require_pinned_environment_skips_only_on_a_difference(tmp_path):
    """The precondition returns in the pinned environment (the test then asserts as strictly as ever); skips with
    environment_problem's message, one line per differing field, where this process or the cases differ; and
    fails, not skips, for a file that names no environment (a defect of the file, not another environment)."""
    current = fc.environment_fields()
    assert fc.require_pinned_environment(_pinned_copy(tmp_path, current)) is None
    with threadpool_limits(limits=1, user_api="blas"):
        record = environment()
    assert fc.require_pinned_environment(_pinned_copy(tmp_path, current), record) is None
    changed = dict(current, blas=current["blas"] + "-other")
    path = _pinned_copy(tmp_path, changed)
    with pytest.raises(pytest.skip.Exception) as skipped:
        fc.require_pinned_environment(path, record)
    assert skipped.value.msg == fc.environment_problem(path, record)
    reason = skipped.value.msg.splitlines()
    assert reason[0] == f"{fc.shown(path)} was measured in another environment:"
    assert reason[1:3] == [f"  blas: pinned {changed['blas']!r}, this process {current['blas']!r}",
                           f"  blas: pinned {changed['blas']!r}, the cases (environment.json) {current['blas']!r}"]
    with pytest.raises(pytest.fail.Exception, match="names no environment"):
        fc.require_pinned_environment(_without_environment(tmp_path))


def _pinned_copy(tmp_path, fields):
    path = tmp_path / f"pinned-{len(list(tmp_path.iterdir()))}.md"
    path.write_text("\n".join(["`command`", "", *fc.environment_lines(fields), "", "| table |"]) + "\n")
    return path


def _without_environment(tmp_path):
    path = tmp_path / "bare.md"
    path.write_text("`command`\n\n| table |\n")
    return path


def test_pinned_minima_agree_with_seed_0(measured):
    """The pinned minima are over seeds 0 to 4, so no seed-0 value may lie below them (beyond the 3 digits
    printed): a change of the candidates or the cases that the file was not regenerated for fails here."""
    fc.require_pinned_environment(MINIMA_FILE)  # exact pinned figures: see the module docstring
    _, table = _pinned_minima()
    seed_0 = fc.minima(measured.values())
    for key, low in seed_0.items():
        pinned = table[key][:2]
        for value, floor in zip(low, pinned):
            assert value >= floor * (1 - 5e-3), (key, low, pinned)


def test_owner_pairs_satisfy_the_rule():
    """The owner's BatchNorm must-fail pairs are separated by at least FACTOR at every seed 0 to 4."""
    _, table = _pinned_minima()
    for label, name in (("benign", "unbiased variance"), ("benign", "epsilon 1e-5"),
                        ("stress", "one-pass variance, pairwise sums"),
                        ("stress", "one-pass variance, sequential sums")):
        normwise, elementwise, rule = table[("op03_bn_fwd", label, name)]
        assert min(normwise, elementwise) >= FACTOR and rule == "must fail", (label, name)


@pytest.mark.parametrize("key", sorted(BN_SUMMARY))
@fc.environment_note(MINIMA_FILE)
def test_bn_summary_ratios_are_as_reported(measured, key):
    """The owner's BatchNorm requirement: the case's best must-fail over its worst must-pass, at the recorded
    values."""
    for name, recorded in zip(("normwise", "elementwise"), BN_SUMMARY[key]):
        ratio = measured[key].summary(name)[2]
        assert ratio >= MARGIN * recorded and ratio >= FACTOR, (key, name, ratio, recorded)


@pytest.mark.parametrize("key", sorted(OWNER_PAIRS))
@fc.environment_note(MINIMA_FILE)
def test_bn_owner_pairs_are_separated_as_reported(measured, key):
    """Each of the owner's must-fail computations against the worst must-pass one of its case."""
    case, candidate = key
    m = measured[("op03_bn_fwd", case)]
    row = next(row for row in m.rows if row.candidate.name == candidate)
    assert row.expected == "must fail"
    for name, recorded in zip(("normwise", "elementwise"), OWNER_PAIRS[key]):
        ratio = getattr(row, name) / getattr(m.summary(name)[0], name)
        assert ratio >= MARGIN * recorded and ratio >= FACTOR, (key, name, ratio, recorded)


@fc.environment_note(MINIMA_FILE)
def test_welford_is_reported_not_required(measured):
    """Welford's update is correct but outside the owner's must-pass list: it is not in the summaries, and on
    these cases it is not separated from the unbiased variance by 10 (benign) nor from the one-pass
    variance (stress) — the separation rests on exact sums (ref/case_spec.py, BatchNorm)."""
    for case in ("benign_b100", "benign_b128", "stress_b100", "stress_b128"):
        m = measured[("op03_bn_fwd", case)]
        rows = {row.candidate.name: row for row in m.rows}
        assert rows["Welford, sequential"].expected == "correct, other"
        wrong = rows["unbiased variance" if case.startswith("benign") else "one-pass variance, pairwise sums"]
        assert wrong.elementwise < FACTOR * rows["Welford, sequential"].elementwise, case


# The limit of `python -m ref.dump --check` (ref/fp32_bounds.py, the report's legend): which wrong float32
# BatchNorms stay within the reference's own float32 error bound (÷ bound <= 1) at B = 128, seed 0.
_ALL_WRONG_BN_FWD = {c.name for c in fc.CANDIDATES["op03_bn_fwd"] if c.role == "wrong"}
_UNCHANGED_STATISTICS = _ALL_WRONG_BN_FWD - {"statistics over all channels"}  # mean stays exact
# Per output, the wrong computations that its bound does not catch (÷ bound <= 1), the same at B = 100 and
# 128, seed 0; every other wrong one exceeds that output's bound. Quoted in ref/fp32_bounds.py and the
# --check legend.
WITHIN_THE_BOUND = {
    ("benign", "out"): {"unbiased variance", "var output after epsilon", "one-pass variance, sequential sums",
                        "one-pass variance, pairwise sums"},
    ("benign", "mean"): _UNCHANGED_STATISTICS,
    ("benign", "var"): {"unbiased variance", "epsilon 1e-5", "epsilon 0", "one-pass variance, sequential sums",
                        "one-pass variance, pairwise sums", "gamma left out", "mean not subtracted"},
    ("stress", "out"): {"unbiased variance", "epsilon 0", "var output after epsilon",
                        "one-pass variance, pairwise sums"},
    ("stress", "mean"): _UNCHANGED_STATISTICS,
    ("stress", "var"): {"unbiased variance", "epsilon 1e-5", "epsilon 0", "var output after epsilon",
                        "gamma left out", "mean not subtracted"},
}


@pytest.mark.parametrize("key", sorted(WITHIN_THE_BOUND))
@pytest.mark.parametrize("batch", REAL_BATCHES)
@fc.environment_note(MINIMA_FILE)
def test_bn_bound_cannot_tell_some_wrong_batchnorms_from_rounding(measured, batch, key):
    """What --check's fp32 bound of each forward output (out, mean, var) tells apart from rounding: the
    listed wrong computations stay within it, every other wrong one exceeds it. No bound catches the
    unbiased variance; in the stress case none catches epsilon 0 or var + epsilon either, and only the
    var bound catches the one-pass variance with pairwise sums (in the benign case a one-pass variance
    is exact, the grid's sums being exact)."""
    label, output = key
    rows = [row for row in measured[("op03_bn_fwd", f"{label}_b{batch}")].rows if row.candidate.role == "wrong"]
    within = {row.candidate.name for row in rows if row.over_bound_by_output[output] <= 1}
    assert within == WITHIN_THE_BOUND[key], {row.candidate.name: row.over_bound_by_output[output] for row in rows}


def test_measure_prints_every_candidate_and_the_summary(measured, capsys):
    """The command's report: a row per candidate and the two summary lines, numbers as measured."""
    m = measured[("op03_bn_fwd", "benign_b128")]
    text = fc.report(m)
    for row in m.rows:
        assert f"| {row.candidate.name} | {row.expected} | {fc._g(row.normwise)} |" in text
    assert text.count("must pass, worst") == 2 and f"ratio {fc._g(m.summary('normwise')[2])}" in text
    assert fc.main(["--op", "op00_saxpy", "--batch", "2"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(fc.LEGEND) and "### op00_saxpy n1x (seed 0)" in out and "### op00_saxpy n4x" in out


def test_measures():
    """normwise: max |r - e| / max |e|; elementwise: the smallest s with |r - e| <= s (rms(e) + |e|);
    inf for a non-finite result."""
    e = np.array([0.0, 3.0, -4.0])  # rms 5 / sqrt(3)
    r = np.array([0.5, 3.0, -4.0], dtype=np.float32)
    assert fc.normwise(r, e) == 0.5 / 4
    assert math.isclose(fc.elementwise(r, e), 0.5 / (5 / math.sqrt(3)))
    assert fc.normwise(np.array([np.nan, 3, -4], np.float32), e) == math.inf
    assert fc.elementwise(np.array([0, np.inf, -4], np.float32), e) == math.inf

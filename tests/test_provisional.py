"""Tests for ref/provisional.py, the one file that holds the provisional limits of the reference-side checks
(CONTEXT §1.2; task 020a, group 3): every value is the reported one; each states its basis and how to
reproduce it; the file holds literals only; and ref/gradcheck.py, ref/crosscheck_torch.py and
ref/fp32_bounds.py (with ref/dump_check.py's legend) take every limit from it and keep none of their own.

"Takes every limit from it" is tested by what the checks do, not by reading their source: each test
replaces the file's values for its duration (monkeypatch) and requires every verdict and every printed
limit to follow. A number written back into a check, or a copy of the file's dict, does not follow."""

import argparse
import ast
import importlib
import importlib.util
import io
import re
import shlex
import tokenize
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from ref import crosscheck_torch as cc
from ref import dump_check, fp32_bounds, gradcheck, provisional
from ref.case_spec import OPS
from ref.dump import _as_float64, draw_inputs, run_reference

SOURCE = Path(provisional.__file__)
GROUPS = {"GRADCHECK": provisional.GRADCHECK, "CROSSCHECK": provisional.CROSSCHECK,
          "FP32_BOUND": provisional.FP32_BOUND}
CHECK_MODULES = (gradcheck, cc, fp32_bounds, dump_check)


def test_values_are_the_reported_ones():
    """Changing a provisional value is a deliberate edit in two places, ref/provisional.py and here, and is
    reported (CONTEXT §1.2). The order is pinned as well: the checks print the values in it."""
    assert list(provisional.GRADCHECK.items()) == [("round_off", 1e-9), ("truncation", 1e-7)]
    assert list(provisional.CROSSCHECK.items()) == [
        ("exact", 0.0), ("conv", 1e-12), ("pool_overlap", 2e-14), ("batch_norm", 1e-12), ("softmax_ce_dx", 1e-13),
        ("ce_loss", 1e-14), ("adam_p", 1e-11), ("adam_state", 1e-13), ("model", 1e-12)]
    assert list(provisional.FP32_BOUND.items()) == [
        ("lambda", 8.0), ("exp", 6.0), ("log", 8.0), ("slack", 1.001)]


def _module_tree():
    return ast.parse(SOURCE.read_text(encoding="utf-8"))


def test_the_file_holds_literal_values_only():
    """A docstring and the three groups, each a dict of string keys to float literals: no import, no
    computation, so importing the file needs only the standard library and does nothing else. The
    docstring says the values are provisional and where the kernel comparison values live instead."""
    tree = _module_tree()
    docstring, *groups = tree.body
    assert isinstance(docstring, ast.Expr) and isinstance(docstring.value, ast.Constant)
    names = []
    for node in groups:
        assert isinstance(node, ast.Assign) and len(node.targets) == 1, ast.dump(node)
        assert isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Dict), ast.dump(node)
        for key, value in zip(node.value.keys, node.value.values):
            assert isinstance(key, ast.Constant) and isinstance(key.value, str), ast.dump(node)
            assert isinstance(value, ast.Constant) and type(value.value) is float, (key.value, ast.dump(node))
        names.append(node.targets[0].id)
    assert names == list(GROUPS)
    text = ast.get_docstring(tree)
    assert "provisional (CONTEXT §1.2)" in text and "tests/tolerances.py" in text


def _value_comments():
    """{(group, key): the text of the comment lines between the previous entry of the group (or the line
    that opens it) and the key}."""
    source = SOURCE.read_text(encoding="utf-8")
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    comments = {token.start[0]: token.string.lstrip("#").strip()
                for token in tokens if token.type == tokenize.COMMENT}
    blocks = {}
    for node in ast.parse(source).body[1:]:
        previous = node.lineno
        for key, value in zip(node.value.keys, node.value.values):
            lines = [comments[number] for number in range(previous + 1, key.lineno) if number in comments]
            blocks[node.targets[0].id, key.value] = " ".join(lines)
            previous = value.end_lineno
    return blocks


COMMAND = re.compile(r"`(uv run python -m ([\w.]+)[^`]*)`")


@pytest.mark.parametrize("group, key", [(group, key) for group, values in GROUPS.items() for key in values])
def test_every_value_states_its_basis_and_how_to_reproduce_it(group, key):
    """The comment above each value gives its basis and either "Reproduce:" with the command that prints the
    measured figures it quotes (`uv run python -m <module> ...`, a module of this repository) or
    "Arithmetic:" with the formula; a comment that quotes measured figures has "Reproduce:"."""
    text = _value_comments()[group, key]
    assert "Reproduce:" in text or "Arithmetic:" in text, (group, key, text)
    if "Measured" in text:
        assert "Reproduce:" in text, (group, key, text)
    if "Reproduce:" in text:
        commands = COMMAND.findall(text.split("Reproduce:", 1)[1])
        assert commands, (group, key, text)
        for command, module in commands:
            assert importlib.util.find_spec(module) is not None, command


class _Parsed(Exception):
    """Raised instead of running a module's main once its argument parser has accepted the arguments."""


def _cited_commands():
    return sorted({command for text in _value_comments().values() for command, _ in COMMAND.findall(text)})


@pytest.mark.parametrize("command", _cited_commands())
def test_every_cited_command_is_accepted_by_its_module(monkeypatch, command):
    """Each cited command's arguments pass its module's own argument parser: main() is stopped right after
    parsing, so nothing runs, and a misspelled flag or a bad value fails here (argparse exits with 2)."""
    parse_args = argparse.ArgumentParser.parse_args

    def parse_only(self, args=None, namespace=None):
        raise _Parsed(parse_args(self, args, namespace))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_only)
    words = shlex.split(command)
    assert words[:4] == ["uv", "run", "python", "-m"], command
    module, arguments = importlib.import_module(words[4]), words[5:]
    try:
        module.main(arguments)
    except _Parsed:
        return
    except SystemExit as error:
        pytest.fail(f"{command}: its parser rejects the arguments (exit {error.code})")
    pytest.fail(f"{command}: main() returned without parsing its arguments")


def test_the_checks_keep_no_limits_of_their_own():
    """No check module has a PROVISIONAL dict (where the values were before), the limit tables of the two
    reference checks are the file's own dicts, and no module-level dict of a check maps a key of a group to
    that group's value (a copy)."""
    assert gradcheck.LIMITS is provisional.GRADCHECK
    assert cc.LIMITS is provisional.CROSSCHECK
    groups = list(GROUPS.values())
    for module in CHECK_MODULES:
        assert not hasattr(module, "PROVISIONAL"), module.__name__
        for name, table in vars(module).items():
            if not isinstance(table, dict) or any(table is group for group in groups):
                continue
            copied = [key for group in groups for key, value in group.items()
                      if isinstance(table.get(key), float) and table[key] == value]
            assert not copied, (module.__name__, name, copied)


def _replace(monkeypatch, group, values):
    for key, value in zip(list(group), values):
        monkeypatch.setitem(group, key, value)


def _limits_line(group, label):
    return f"Provisional limits (ref/provisional.py, {label}): " + ", ".join(
        f"{name} {value:.0e}" for name, value in group.items())


def test_gradcheck_takes_every_limit_from_the_file(monkeypatch, capsys):
    """With the file's limits below 0 every row of ref.gradcheck fails, in the single-seed run and the sweep,
    and the printed limits are the file's; with limits of 1 every row passes and no §4 row is left above
    its limit (their raw errors are far below 1)."""
    _replace(monkeypatch, provisional.GRADCHECK, (-1.0, -2.0))
    rows = [row for check in gradcheck.CHECKS for row in check()]
    assert all(row.limit == provisional.GRADCHECK[row.limit_name] and not row.passed for row in rows)
    assert gradcheck.main() == 1
    out = capsys.readouterr().out
    assert _limits_line(provisional.GRADCHECK, "GRADCHECK") in out.splitlines()
    for name, value in provisional.GRADCHECK.items():
        count = sum(row.limit_name == name for row in rows)
        assert out.count(f" {name} {value:.0e} ") == count and count > 0, name
    assert f"{len(rows)} rows, {len(rows)} failed" in out
    assert gradcheck.main(["--seeds", "1"]) == 1
    out = capsys.readouterr().out
    for name, value in provisional.GRADCHECK.items():
        assert any(line.startswith(f"{name:<11} {value:<7.0e} ") for line in out.splitlines()), name
    assert out.count("above the limit -2e+00") == 2

    _replace(monkeypatch, provisional.GRADCHECK, (1.0, 1.0))
    assert gradcheck.main() == 0
    out = capsys.readouterr().out
    assert f"{len(rows)} rows, 0 failed" in out and "§4 exception" not in out
    assert gradcheck.main(["--seeds", "1"]) == 0
    assert capsys.readouterr().out.count("below the limit 1e+00") == 2


def test_crosscheck_takes_every_limit_from_the_file(monkeypatch, capsys):
    """With the file's limits below 0 (a different one for each limit) every comparison of
    ref.crosscheck_torch fails, in the single-seed run and the sweep, and every printed limit is the
    file's; with limits of 1 every comparison passes."""
    _replace(monkeypatch, provisional.CROSSCHECK, [-1.0 - index for index in range(len(provisional.CROSSCHECK))])
    rows = [row for check in cc.CHECKS for row in check()]
    assert all(row.limit == provisional.CROSSCHECK[row.limit_name] and not row.passed for row in rows)
    assert cc.main() == 1
    out = capsys.readouterr().out
    assert _limits_line(provisional.CROSSCHECK, "CROSSCHECK") in out.splitlines()
    for name, value in provisional.CROSSCHECK.items():
        count = sum(row.limit_name == name for row in rows)
        assert f"({name} {value:.0e})" in out, name  # the summary line of its targets
        assert out.count(f" {name + ' ' + format(value, '.0e'):<19} FAIL") == count and count > 0, name
    assert f"{len(cc.CHECKS)} targets, {len(rows)} comparisons, {len(rows)} failed" in out
    assert cc.main(["--seeds", "1"]) == 1
    out = capsys.readouterr().out
    for name, value in provisional.CROSSCHECK.items():
        assert any(line.startswith(f"{name:<13} {value:<7.0e} ") for line in out.splitlines()), name
    assert f"1 seeds, {len(cc.CHECKS)} targets, {len(rows)} comparisons, {len(rows)} failed" in out

    _replace(monkeypatch, provisional.CROSSCHECK, [1.0] * len(provisional.CROSSCHECK))
    assert cc.main() == 0
    assert f"{len(rows)} comparisons, 0 failed" in capsys.readouterr().out
    assert cc.main(["--seeds", "1"]) == 0


# The outputs whose bound each FP32_BOUND parameter enters (ref/fp32_bounds.py), as (op, output): slack scales
# every bound; lambda enters every accumulation (sums, GEMMs, col2im with overlapping windows, BatchNorm's
# statistics and sums, the softmax's row sum and batch mean); exp and log only the softmax.
_BOUNDED = {("op00_saxpy", "y"), ("op01_adam", "p"), ("op01_adam", "m"), ("op01_adam", "v")}
_ACCUMULATING = {("op02_softmax_ce", "loss"), ("op02_softmax_ce", "dx"),
                 ("op03_bn_fwd", "out"), ("op03_bn_fwd", "mean"), ("op03_bn_fwd", "var"),
                 ("op03_bn_bwd", "dx"), ("op03_bn_bwd", "dgamma"), ("op03_bn_bwd", "dbeta"),
                 ("op03_bias_grad", "db"), ("op04_gemm_tn", "c"), ("op04_gemm_nt", "c"), ("int_gemm_nn", "c"),
                 ("op05_col2im", "dx")}
USERS = {
    "lambda": _ACCUMULATING,
    "exp": {("op02_softmax_ce", "loss"), ("op02_softmax_ce", "dx")},
    "log": {("op02_softmax_ce", "loss")},
    "slack": _BOUNDED | _ACCUMULATING,
}


@pytest.fixture(scope="module")
def small_cases():
    """[(op, case, inputs as float64, fp64 expected outputs)] for every case at B = 2, seed 0."""
    cases = []
    with threadpool_limits(limits=1, user_api="blas"):
        for op in OPS:
            for case in OPS[op].cases(2):
                raised = _as_float64(draw_inputs(0, op, case))
                cases.append((op, case, raised, run_reference(op, case, raised, np.dtype("<f8"), "fp64")))
    return cases


def _bounds(small_cases):
    with threadpool_limits(limits=1, user_api="blas"):
        return {(op, case.name, name): bound for op, case, raised, fp64 in small_cases
                for name, bound in fp32_bounds.bounds(op, raised, case.params, fp64).items()}


@pytest.mark.parametrize("parameter, value", [("lambda", 0.0), ("exp", 60.0), ("log", 80.0), ("slack", 2.0)])
def test_fp32_bounds_take_every_parameter_from_the_file(small_cases, monkeypatch, parameter, value):
    """With one of the file's FP32_BOUND parameters changed, the bounds of exactly the outputs it enters
    change (in some case at B = 2), and those of no other output."""
    before = _bounds(small_cases)
    monkeypatch.setitem(provisional.FP32_BOUND, parameter, value)
    after = _bounds(small_cases)
    changed = {(op, name) for (op, case, name), bound in before.items()
               if not isinstance(bound, str) and not np.array_equal(bound, after[op, case, name])}
    assert changed == USERS[parameter]


def test_fp32_bounds_main_and_the_check_legend_print_the_file(monkeypatch, capsys):
    """`python -m ref.fp32_bounds` judges the measured exp and log errors against the file's values and
    prints them (the measurement replaced by a stub here), and --check's legend prints all four."""
    _replace(monkeypatch, provisional.FP32_BOUND, (3.0, 0.5, 50.0, 1.5))
    monkeypatch.setattr(fp32_bounds, "max_error", lambda name: (1.0, 0.9, 10))
    assert fp32_bounds.main([]) == 1
    out = capsys.readouterr().out
    assert "ref/provisional.py FP32_BOUND['exp'] = 0.5 u: ABOVE" in out
    assert "ref/provisional.py FP32_BOUND['log'] = 50 u: within" in out
    assert ("Bound parameters, provisional (ref/provisional.py, FP32_BOUND): lambda 3, exp 0.5 u, log 50 u, "
            "slack 1.5 (u = 2**-24).") in dump_check.fp32_table([]).splitlines()

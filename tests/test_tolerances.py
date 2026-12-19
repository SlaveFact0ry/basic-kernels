"""Tests for tests/tolerances.py: the form, lookup() without defaults and with per-variant overrides, every
table covering every output of OPS, the candidate test on the dumped cases, the values being the rule's for the
pinned must-pass measurements or widened under the revision rule, and the overrides being valid and tested.

The candidate test (test_candidates_under_the_table): at the values of every distinct table with a derivation
(once per table object, under its first key, the ids naming every key that shares it: tests/tolerances.py,
tables(); the fp32 tables and TT_BF16, below), on every case in cases/ (seed 0), every must-pass computation of
tests/fp32_candidates.py (a correct float32 computation) passes compare() on every output, and every computation
tagged must fail in the case's label (a plausible wrong one) fails it on some output. The tags were set by
distances to the fp64 file; these tests judge each op against its prescribed file (the entry's Tol.ref: fp64 for
BatchNorm, fp32 otherwise). A must-fail computation that the values do not catch is not fixed by changing a value:
it is pinned in UNCAUGHT with its ratio and reason, and its test is a strict xfail in each case where seed 0 does
not catch it (an XFAIL line in the summary; if it starts to be caught, XPASS fails the run, so the list stays
exact). Computations "not detectable" or "correct, other" are not parametrised; `python -m tests.fp32_candidates
--tolerances` reports their ratios.

Overrides (tests/tolerances.py, OVERRIDES, and its rule there): an override is the owner's instrument for a
correct but less accurate algorithm, so it may admit computations that are wrong under the table, and what it
admits is made visible, not failed. Under every override of a key of a modelled precision (fp32, and bf16 in the
Tenstorrent bfloat16 model) (the op's outputs judged by
lookup(..., variant=v): the override where there is one, the table's entry elsewhere), the candidate test
requires every must-pass computation to pass; test_what_an_override_admits reports every other computation
(must fail; for information, not detectable or correct, other) whose output the table's entry rejects and the
override accepts, through the session fixture override_report, which the terminal summary prints under the
override. The wrong-answer tests of tests/test_harness_negative.py (corrupted expected outputs must fail) run
here under every override's limit, on every case of its op, and must pass. With no override, the admission and
wrong-answer tests have one parameter each, no-overrides, which asserts that there is none. override_problems()
must find nothing in OVERRIDES.

The values follow one rule from the must-pass measurements over seeds 0 to 4 (tests/fp32_candidates.py,
"Tolerances"). Measuring five seeds takes minutes, so the measurements are pinned in VALUES_FILE, the output
of the command its first line names, exactly as printed:

    uv run python -m tests.fp32_candidates --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4 \\
        > tests/fp32_candidates_tolerances.md

The tests check that every table value is the rule's for the file's measurements (s, r0, a0), or tighter, or
wider with a reference to an existing notes/ entry (the revision rule's part (a), tests/tolerances.py), that the
file was written against the values now in tests/tolerances.py, that its list of uncaught must-fail computations
is UNCAUGHT, that each entry's comment quotes the file's measurements, and that no seed-0 measurement (taken
here anyway) lies above the file's. They cannot detect a measurement edited by hand together with the value it
gives, as long as it stays at or above its seed-0 value, nor a file left stale by a change that moves only
seeds 1 to 4; the remedy is to run the command again and compare, which belongs in the CI step that runs the
sweeps.

Machine dependence: the pinned figures and the dumped cases are float32 results of NumPy's exp and log code and
of the BLAS kernel, so they belong to the environment VALUES_FILE's header names (ref/dump.py's record; the
cases' own is cases/environment.json). The one test here that compares exact pinned figures with figures
computed now, test_pinned_measurements_agree_with_seed_0, first requires that environment of this process and
of the cases (fc.require_pinned_environment): there it asserts as strictly as ever; elsewhere it is skipped,
the reason naming each differing field with its pinned and current value and what to do (a NumPy version that
differs skips it by design: NumPy's exp and log code can change between releases). The candidate test is not
gated: it asks whether the values accept this machine's correct computations and reject its wrong ones, which is
the question on any machine; a failure in another environment carries the environment note (fc.environment_note),
as the values were derived elsewhere. Every other test checks code, the pinned file against the rule, and
formats, and runs anywhere.

Cost: the computations run once per case (cached), BLAS on one thread; the candidate and seed-0 tests share
them.

The Tenstorrent tables (tests/tolerances.py). TT_FP32 holds FP32's values in a dict of its own; FP32's derivation
covers it while the two are equal (derivation()): the candidate and wrong-answer tests run under it as a table of
its own, and the revision test checks it against VALUES_FILE with FP32's entry comments. TT_BF16 has a derivation of
its own (TT_BF16_DERIVATION): the same rule applied to the Tenstorrent bfloat16 model (tests/fp32_candidates.py,
--tt-bf16), pinned in TT_BF16_FILE, the output of its command (first line). Every test above that reads a pinned
file runs once per derivation (FP32's, TT_BF16's), and the candidate test runs under TT_BF16 with that model on the
dumped cases (seed 0): every float32 input rounded to bfloat16 and the reference recomputed from those inputs, as
ref/bf16_case.py makes the derived case a bk_tt kernel with bfloat16 inputs is judged against (recompute), and every
output of a computation rounded to bfloat16 once. TT_BF16_FILE was written in VALUES_FILE's environment, which a
test asserts, so the environment note and the precondition above name VALUES_FILE for both.
"""

import ast
import dataclasses
import functools
import io
import json
import math
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from ref.bf16_case import recompute
from ref.case_spec import OPS
from ref.dump import ENVIRONMENT_FILE, spec_case
from tests import case_files
from tests import fp32_candidates as fc
from tests import test_harness_negative as negative
from tests import tolerances
from tests.compare import Refs, Tol, compare
from tests.tolerances import (EQUAL, EXACT, PROVISIONAL, Override, OverrideInForce, isclose, lookup, override_problems,
                              table_id, tables)

VALUES_FILE = Path(__file__).with_name("fp32_candidates_tolerances.md")
TT_BF16_FILE = Path(__file__).with_name("tt_bf16_candidates_tolerances.md")
REPOSITORY = Path(__file__).resolve().parents[1]  # notes/ references are relative to it
COMMAND = "uv run python -m tests.fp32_candidates --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4"
TT_BF16_COMMAND = ("uv run python -m tests.fp32_candidates --tt-bf16 --tolerances --seed 0 --seed 1 --seed 2 --seed 3 "
                   "--seed 4")
TT_BF16_NOTE = "uncalibrated: numpy model omits math fidelity and SFPU approximations"  # the owner's words, verbatim
MODELS = ("fp32", "bf16")  # the precisions whose computations tests/fp32_candidates.py models (bf16: --tt-bf16)
KEY = ("fake", "fp32", "det")  # the key of the unit tests' fabricated overrides
CASES = case_files.dumped_cases()


@dataclass(frozen=True)
class Derivation:
    """Where a table's values come from: the literal of tests/tolerances.py whose entry comments quote the
    measurements, the pinned measurements (path) and the command its first line names, the PROVISIONAL key it was
    written against (its column "tests/tolerances.py"), the name its entries' "Reproduce:" lines give the command,
    and the model of its computations (bf16: the Tenstorrent bfloat16 model, tests/fp32_candidates.py --tt-bf16)."""

    literal: str
    path: Path
    command: str
    key: tuple
    command_name: str
    bf16: bool


FP32_DERIVATION = Derivation("FP32", VALUES_FILE, COMMAND, fc.TOLERANCE_KEY, "the block's command", False)
TT_BF16_DERIVATION = Derivation("TT_BF16", TT_BF16_FILE, TT_BF16_COMMAND, fc.TT_BF16_KEY, "TT_BF16's command", True)
DERIVATIONS = (FP32_DERIVATION, TT_BF16_DERIVATION)


def derivation(key, table):
    """The Derivation whose rule, pinned measurements and candidate computations cover key's table, or None: an
    fp32 key naming FP32, or naming TT_FP32 while it equals FP32 (FP32's); a bf16 key naming TT_BF16 (its own)."""
    if key[1] == "fp32" and (table is tolerances.FP32 or (table is tolerances.TT_FP32 and table == tolerances.FP32)):
        return FP32_DERIVATION
    if key[1] == "bf16" and table is tolerances.TT_BF16:
        return TT_BF16_DERIVATION
    return None


def _bf16_model(key):
    """Whether key's computations are the Tenstorrent bfloat16 model's (precision bf16)."""
    return key[1] == "bf16"


# The distinct tables with a derivation (tolerances.tables()), each as the keys that name it: the candidate test runs
# once per table, under its first key, its ids naming every key of the table.
CANDIDATE_TABLES = [keys for keys, table in tables() if derivation(keys[0], table) is not None]

# Must-fail computations the values do not catch: {(key, op, case label, computation): (ratio, reason, seed-0
# cases)}, key the first key of its table (CANDIDATE_TABLES); ratio the largest |a - e| / bound over the outputs and
# the instances not caught at seeds 0 to 4 (the pinned file of the table's derivation, "Must-fail computations not
# caught": test_uncaught_is_the_pinned_measurement); seed-0 cases the label's dumped cases where it is not caught
# at seed 0, each a strict xfail of the candidate test (an XFAIL line in the summary; an XPASS fails the run), while
# its other cases must fail as tagged (a computation caught at seed 0 but not at another seed has none). FP32 and
# TT_FP32: none, every must-fail computation fails (VALUES_FILE). TT_BF16 (TT_BF16_FILE): the entries below, one
# bfloat16 rounding of an output being as large as what each wrong computation changes. Each reason states the
# mechanism, how many instances (cases and seeds) are not caught, and the largest ratio of each output the
# computation changes; where that is below the entry's ratio, the entry's ratio is an output it leaves as the
# correct computation computes it, whose ratio is its own bfloat16 rounding.
# These entries are TT_BF16's derivation model, every tensor Float16_b: the worst case, which the candidate test runs
# for every op. A bk_tt variant is judged per output by its registered formats (tests/conftest.py), and the summary
# lists what its own formats' limits do not catch. The op01_adam entries are not a configuration the owner uses: the
# TT Adam keeps p, m and v in Float32 (judged with TT_FP32), where every must-fail Adam computation is caught, with g
# in Float16_b or in Float32 (`uv run python -m tests.fp32_candidates --formats Float32 --formats g=Float16_b --op
# op01_adam --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`, and the same with g=Float32: "Not caught: none"); they stay
# because the strict candidate test of the worst case needs them.
TT = ("tt", "bf16", "det")
_ADAM_EPS_INSIDE = ("only p changes: sqrt(v + eps) differs from sqrt(v) + eps only where v is 0 or below 1e-14 (two "
                    "elements in five), where the correct update is about lr_t = 3.2e-4 and this one far smaller, a "
                    "change below p's atol 0.0035")
_ADAM_EPS_1E8 = ("only p changes: where v is 0 (one element in five) the update lr_t m / eps (m about 1e-7, so about "
                 "3e-4) grows tenfold, a change of a few 1e-3, which p's bound atol 0.0035 + 0.0035 |p| admits unless "
                 "that element's m is large; caught in the larger tensors and at some seeds")
_ADAM_NO_BIAS_CORRECTION = ("only p changes: lr = 1e-3 in place of lr_t = 3.2e-4 changes the update by 6.8e-4 times "
                            "m / (sqrt(v) + eps), mostly below 3, within p's bound atol 0.0035 + 0.0035 |p|")
_ADAM_TEXTBOOK = ("only p changes: the textbook form is lr_t m / (sqrt(v) + eps sqrt(1 - beta2)), so the update "
                  "grows about 30 times only where v is 0 (one element in five, two of b3's ten), by up to about "
                  "1e-2 where that element's m is large; caught at four seeds of five")
_ADAM_OLD_M = ("only p changes: the old m differs from the updated one by c1 (g - m) = 0.1 (g - m), so the update "
               "changes by 0.1 lr_t |g - m| / (sqrt(v) + eps), below 3e-4")
_ADAM_OLD_V = ("only p changes: the denominator moves by c2 |g g - v| / (2 v) relative (c2 = 1e-3), so the update "
               "(about lr_t = 3.2e-4) moves by about 1e-5")
_BN_UNBIASED = ("dividing by n - 1 instead of n (n = B * 576) changes var by 1.7e-5 (B = 100) or 1.4e-5 (B = 128) "
                "relative and out by half that, far below one bfloat16 rounding (2**-8 relative)")
_BN_EPS_1E5 = ("the stress cases' smallest variance is 0.06, where epsilon 1e-5 for 1e-6 changes std by 7e-5 "
               "relative, far below one bfloat16 rounding of out; var is the output before epsilon")
_BN_EPS_0 = ("the stress cases' smallest variance is 0.06, where leaving out epsilon 1e-6 changes std by 8e-6 "
             "relative, far below one bfloat16 rounding of out; var is the output before epsilon")
_BN_ONE_PASS = ("mean(x**2) - mean**2 with pairwise float32 sums is off by about 4e-5 relative in the stress cases "
                "(tests/fp32_candidates.py), far below one bfloat16 rounding of var and out")
_BN_MEAN_TERM = ("only dx changes: it loses gamma / std mean(dout), and with dout independent of x mean(dout) over a "
                 "channel's B * 576 values is about 1 / sqrt(B * 576) = 4e-3, about one bfloat16 rounding of dx's "
                 "typical size; caught in most benign instances, never in stress")
_BN_VARIANCE_TERM = ("only dx changes: it loses gamma / std xn mean(dout xn), and with dout independent of x "
                     "mean(dout xn) is about 1 / sqrt(B * 576) = 4e-3, about one bfloat16 rounding of dx's typical "
                     "size")
_BN_CONSTANTS = ("only dx changes: dx = gamma / std dout loses the mean and the variance terms, each about 4e-3 of "
                 "dx's typical size (1 / sqrt(B * 576)), together still within dx's bound atol 2.2 + 0.011 |dx|")


def _uncaught(ratio, mechanism, missed, changed, seed_0):
    """An UNCAUGHT entry: the ratio, the reason (the mechanism, the instances not caught at seeds 0 to 4, and the
    largest ratio of each output the computation changes), and the seed-0 cases where it is not caught."""
    return ratio, f"{mechanism}; not caught in {missed} instances (seeds 0 to 4); ratios of what it changes: " \
                  f"{changed}", tuple(seed_0)


UNCAUGHT = {
    (TT, "op01_adam", "W1", "eps inside the square root"):
        _uncaught(0.319, _ADAM_EPS_INSIDE, "5 of 5", "p 0.21", ("W1",)),
    (TT, "op01_adam", "W1", "no bias correction"):
        _uncaught(0.636, _ADAM_NO_BIAS_CORRECTION, "5 of 5", "p 0.64", ("W1",)),
    (TT, "op01_adam", "W1", "p updated with the old m"):
        _uncaught(0.319, _ADAM_OLD_M, "5 of 5", "p 0.22", ("W1",)),
    (TT, "op01_adam", "b1", "eps 1e-8"):
        _uncaught(0.695, _ADAM_EPS_1E8, "3 of 5", "p 0.69", ()),
    (TT, "op01_adam", "b1", "eps inside the square root"):
        _uncaught(0.316, _ADAM_EPS_INSIDE, "5 of 5", "p 0.14", ("b1",)),
    (TT, "op01_adam", "b1", "no bias correction"):
        _uncaught(0.677, _ADAM_NO_BIAS_CORRECTION, "5 of 5", "p 0.68", ("b1",)),
    (TT, "op01_adam", "b1", "p updated with the old m"):
        _uncaught(0.316, _ADAM_OLD_M, "5 of 5", "p 0.14", ("b1",)),
    (TT, "op01_adam", "gamma1", "eps 1e-8"):
        _uncaught(0.751, _ADAM_EPS_1E8, "3 of 5", "p 0.75", ("gamma1",)),
    (TT, "op01_adam", "gamma1", "eps inside the square root"):
        _uncaught(0.287, _ADAM_EPS_INSIDE, "5 of 5", "p 0.27", ("gamma1",)),
    (TT, "op01_adam", "gamma1", "no bias correction"):
        _uncaught(0.508, _ADAM_NO_BIAS_CORRECTION, "5 of 5", "p 0.51", ("gamma1",)),
    (TT, "op01_adam", "gamma1", "p updated with the old m"):
        _uncaught(0.287, _ADAM_OLD_M, "5 of 5", "p 0.27", ("gamma1",)),
    (TT, "op01_adam", "beta1", "eps 1e-8"):
        _uncaught(0.636, _ADAM_EPS_1E8, "3 of 5", "p 0.64", ("beta1",)),
    (TT, "op01_adam", "beta1", "eps inside the square root"):
        _uncaught(0.287, _ADAM_EPS_INSIDE, "5 of 5", "p 0.14", ("beta1",)),
    (TT, "op01_adam", "beta1", "no bias correction"):
        _uncaught(0.558, _ADAM_NO_BIAS_CORRECTION, "5 of 5", "p 0.56", ("beta1",)),
    (TT, "op01_adam", "beta1", "p updated with the old m"):
        _uncaught(0.287, _ADAM_OLD_M, "5 of 5", "p 0.14", ("beta1",)),
    (TT, "op01_adam", "W2", "eps inside the square root"):
        _uncaught(0.332, _ADAM_EPS_INSIDE, "5 of 5", "p 0.33", ("W2",)),
    (TT, "op01_adam", "W2", "no bias correction"):
        _uncaught(0.926, _ADAM_NO_BIAS_CORRECTION, "5 of 5", "p 0.93", ("W2",)),
    (TT, "op01_adam", "W2", "p updated with the old m"):
        _uncaught(0.332, _ADAM_OLD_M, "5 of 5", "p 0.33", ("W2",)),
    (TT, "op01_adam", "W2", "p updated with the old v"):
        _uncaught(0.332, _ADAM_OLD_V, "5 of 5", "p 0.33", ("W2",)),
    (TT, "op01_adam", "b2", "eps 1e-8"):
        _uncaught(0.969, _ADAM_EPS_1E8, "2 of 5", "p 0.97", ()),
    (TT, "op01_adam", "b2", "eps inside the square root"):
        _uncaught(0.284, _ADAM_EPS_INSIDE, "5 of 5", "p 0.16", ("b2",)),
    (TT, "op01_adam", "b2", "no bias correction"):
        _uncaught(0.84, _ADAM_NO_BIAS_CORRECTION, "5 of 5", "p 0.84", ("b2",)),
    (TT, "op01_adam", "b2", "p updated with the old m"):
        _uncaught(0.284, _ADAM_OLD_M, "5 of 5", "p 0.16", ("b2",)),
    (TT, "op01_adam", "W3", "eps inside the square root"):
        _uncaught(0.321, _ADAM_EPS_INSIDE, "5 of 5", "p 0.19", ("W3",)),
    (TT, "op01_adam", "W3", "no bias correction"):
        _uncaught(0.61, _ADAM_NO_BIAS_CORRECTION, "5 of 5", "p 0.61", ("W3",)),
    (TT, "op01_adam", "W3", "p updated with the old m"):
        _uncaught(0.321, _ADAM_OLD_M, "5 of 5", "p 0.22", ("W3",)),
    (TT, "op01_adam", "b3", "eps 1e-8"):
        _uncaught(0.781, _ADAM_EPS_1E8, "4 of 5", "p 0.78", ("b3",)),
    (TT, "op01_adam", "b3", "eps inside the square root"):
        _uncaught(0.23, _ADAM_EPS_INSIDE, "5 of 5", "p 0.19", ("b3",)),
    (TT, "op01_adam", "b3", "no bias correction"):
        _uncaught(0.478, _ADAM_NO_BIAS_CORRECTION, "5 of 5", "p 0.48", ("b3",)),
    (TT, "op01_adam", "b3", "textbook bias correction"):
        _uncaught(0.927, _ADAM_TEXTBOOK, "1 of 5", "p 0.93", ()),
    (TT, "op01_adam", "b3", "p updated with the old m"):
        _uncaught(0.23, _ADAM_OLD_M, "5 of 5", "p 0.14", ("b3",)),
    (TT, "op03_bn_fwd", "benign", "unbiased variance"):
        _uncaught(0.332, _BN_UNBIASED, "10 of 10", "out 0.33, var 0.33", ("benign_b100", "benign_b128")),
    (TT, "op03_bn_fwd", "stress", "unbiased variance"):
        _uncaught(0.333, _BN_UNBIASED, "10 of 10", "out 0.33, var 0.17", ("stress_b100", "stress_b128")),
    (TT, "op03_bn_fwd", "stress", "epsilon 1e-5"):
        _uncaught(0.333, _BN_EPS_1E5, "10 of 10", "out 0.33", ("stress_b100", "stress_b128")),
    (TT, "op03_bn_fwd", "stress", "epsilon 0"):
        _uncaught(0.333, _BN_EPS_0, "10 of 10", "out 0.33", ("stress_b100", "stress_b128")),
    (TT, "op03_bn_fwd", "stress", "one-pass variance, pairwise sums"):
        _uncaught(0.333, _BN_ONE_PASS, "10 of 10", "out 0.33, var 0.17", ("stress_b100", "stress_b128")),
    (TT, "op03_bn_bwd", "benign", "mean term dropped"):
        _uncaught(0.777, _BN_MEAN_TERM, "3 of 10", "dx 0.78", ()),
    (TT, "op03_bn_bwd", "stress", "mean term dropped"):
        _uncaught(0.329, _BN_MEAN_TERM, "10 of 10", "dx 0.048", ("stress_b100", "stress_b128")),
    (TT, "op03_bn_bwd", "stress", "variance term dropped"):
        _uncaught(0.329, _BN_VARIANCE_TERM, "10 of 10", "dx 0.076", ("stress_b100", "stress_b128")),
    (TT, "op03_bn_bwd", "stress", "statistics treated as constants"):
        _uncaught(0.329, _BN_CONSTANTS, "10 of 10", "dx 0.094", ("stress_b100", "stress_b128")),
}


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
    assert list(PROVISIONAL) == [("fake", "fp32", "det"), ("cuda", "fp32", "det"), ("cuda", "fp32", "nondet"),
                                 ("vk", "fp32", "det"), ("vk", "fp32", "nondet"), ("tt", "fp32", "det"),
                                 ("tt", "bf16", "det")]
    with pytest.raises(KeyError, match="nondet"):
        lookup("tt", "fp32", "nondet", "op00_saxpy", "y")  # no TT nondet key: the owner has not decided one
    for key, table in PROVISIONAL.items():
        assert type(table) is dict, key
    with pytest.raises(KeyError, match="fp64"):
        lookup("cuda", "fp64", "det", "op00_saxpy", "y")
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
    assert lookup("cuda", "fp32", "det", "op00_saxpy", "y") is lookup("fake", "fp32", "det", "op00_saxpy", "y")


@pytest.mark.parametrize("keys", [keys for keys, _ in tables()], ids=table_id)
def test_table_covers_every_op_output(keys):
    """In every distinct table (tolerances.tables(), with all the keys that name it): every (op, output) of OPS has an
    entry, and no entry names an op or output that OPS does not have. Entries are isclose bounds (EXACT, bitwise,
    is for passthrough only) against the file the rule judges the op by: fp64 for BatchNorm, fp32 otherwise."""
    table = PROVISIONAL[keys[0]]
    assert set(table) == _op_outputs()
    for (op, output), tol in table.items():
        assert isinstance(tol, Tol) and isinstance(tol.bound, type(isclose(0.0, 0.0))), (op, output, tol)
        assert tol.ref == fc.judged_against(op), (op, output, tol)


def test_the_module_holds_comparison_values_only():
    """No reference-side limit here (those are ref/provisional.py's): the module's dicts are the PROVISIONAL
    tables and the overrides, and every Tol in them is a kernel-vs-expected-output entry."""
    dicts = {name for name, value in vars(tolerances).items() if isinstance(value, dict) and not name.startswith("_")}
    assert dicts == {"FP32", "TT_FP32", "TT_BF16", "PROVISIONAL", "OVERRIDES"}
    assert all(any(table is known for known in (tolerances.FP32, tolerances.TT_FP32, tolerances.TT_BF16))
               for table in PROVISIONAL.values())
    assert all(isinstance(override.tol, Tol) for table in tolerances.OVERRIDES.values() for override in table.values())
    for name in ("GRADCHECK", "CROSSCHECK", "FP32_BOUND"):
        assert not hasattr(tolerances, name)


def test_the_tenstorrent_keys_have_tables_of_their_own():
    """("tt", "fp32", "det") names TT_FP32, FP32's values in another object; ("tt", "bf16", "det") names TT_BF16;
    no TT key names FP32 (the owner: the Tenstorrent backend has tables of its own); TT_BF16's comment holds the
    owner's sentence verbatim, on a line of its own; OVERRIDES has no entry."""
    tt_fp32, tt_bf16 = PROVISIONAL[("tt", "fp32", "det")], PROVISIONAL[("tt", "bf16", "det")]
    assert tt_fp32 is tolerances.TT_FP32 and tt_fp32 is not tolerances.FP32 and tt_fp32 == tolerances.FP32
    assert tt_bf16 is tolerances.TT_BF16 and tt_bf16 is not tolerances.FP32 and tt_bf16 is not tt_fp32
    assert [key for key in PROVISIONAL if key[0] == "tt"] == [("tt", "fp32", "det"), ("tt", "bf16", "det")]
    assert not any(table is tolerances.FP32 for key, table in PROVISIONAL.items() if key[0] == "tt")
    source = Path(tolerances.__file__).read_text(encoding="utf-8")
    block = source[source.index("# TT_BF16 is the table"):source.index("TT_BF16: dict[")]
    assert f"# {TT_BF16_NOTE}\n" in block
    assert tolerances.OVERRIDES == {}


# --- per-variant overrides -----------------------------------------------------------------------------------


def _wider(tol, factor=2):
    """tol's isclose bound with rtol and atol multiplied by factor."""
    return Tol(ref=tol.ref, bound=isclose(factor * tol.bound.rtol, factor * tol.bound.atol))


def _fabricate(monkeypatch, tol, op="op00_saxpy", variant="fabricated", output="y", reason="a fabricated override"):
    """OVERRIDES replaced, for this test only, by one override of the fake key."""
    override = Override(tol, reason)
    monkeypatch.setattr(tolerances, "OVERRIDES", {KEY: {(op, variant, output): override}})
    return override


def test_overrides_are_valid():
    """override_problems() finds nothing in OVERRIDES (tests/tolerances.py states what it checks)."""
    problems = override_problems()
    assert not problems, "\n".join(problems)


def test_lookup_returns_an_override_for_its_variant_only(monkeypatch):
    """lookup(..., variant=v) gives v's override for that (op, output) of that key, and the table's entry for no
    variant (the five-argument call), another variant, another output, or another op; variant is keyword-only."""
    default = lookup(*KEY, "op00_saxpy", "y")
    override = _fabricate(monkeypatch, _wider(default), variant="welford")
    assert lookup(*KEY, "op00_saxpy", "y", variant="welford") is override.tol
    assert lookup(*KEY, "op00_saxpy", "y") is default and lookup(*KEY, "op00_saxpy", "y", variant=None) is default
    for variant in ("other", "WELFORD", "welford ", "passthrough"):
        assert lookup(*KEY, "op00_saxpy", "y", variant=variant) is default, variant
    assert lookup(*KEY, "op01_adam", "p", variant="welford") is PROVISIONAL[KEY][("op01_adam", "p")]
    with pytest.raises(TypeError):
        lookup(*KEY, "op00_saxpy", "y", "welford")


def test_an_override_never_stands_in_for_a_missing_table_entry(monkeypatch):
    """A key or an (op, output) that PROVISIONAL lacks is a KeyError also for a variant that has an override
    there: the table's entry must exist either way (no default, CONTEXT §1.5)."""
    tol = _wider(lookup(*KEY, "op00_saxpy", "y"))
    monkeypatch.setattr(tolerances, "OVERRIDES", {KEY: {("op00_saxpy", "welford", "x"): Override(tol, "why")},
                                                  ("cuda", "fp64", "det"): {("op00_saxpy", "welford", "y"):
                                                                            Override(tol, "why")}})
    with pytest.raises(KeyError, match="'x' of op00_saxpy"):
        lookup(*KEY, "op00_saxpy", "x", variant="welford")
    with pytest.raises(KeyError, match="fp64"):
        lookup("cuda", "fp64", "det", "op00_saxpy", "y", variant="welford")


def test_overrides_lists_every_override_with_the_table_entry(monkeypatch):
    """overrides(): one OverrideInForce per override, in OVERRIDES' order: key, op, variant, output, the table's
    entry it replaces (None where there is none), its limit and its reason; [] for an empty OVERRIDES."""
    assert len(tolerances.overrides()) == sum(len(table) for table in tolerances.OVERRIDES.values())
    default = lookup(*KEY, "op03_bn_fwd", "var")
    wider = _wider(default)
    monkeypatch.setattr(tolerances, "OVERRIDES", {KEY: {
        ("op03_bn_fwd", "welford", "var"): Override(wider, "fabricated: a less accurate algorithm"),
        ("op03_bn_fwd", "welford", "nope"): Override(wider, "no table entry")}})
    assert tolerances.overrides() == [
        OverrideInForce("fake", "fp32", "det", "op03_bn_fwd", "welford", "var", default, wider,
                        "fabricated: a less accurate algorithm"),
        OverrideInForce("fake", "fp32", "det", "op03_bn_fwd", "welford", "nope", None, wider, "no table entry")]
    assert tolerances.overrides()[0].key == KEY
    monkeypatch.setattr(tolerances, "OVERRIDES", {})
    assert tolerances.overrides() == []


def test_override_problems_names_every_invalid_override():
    """An override is invalid without a reason (empty, blank or not a string), for a reserved variant name or one
    a runner cannot list, for an (op, output) without a table entry, under a key PROVISIONAL lacks, when it is not
    an Override, when its tol is not an isclose bound, is judged against another file than the table's entry, or
    equals that entry; each is named, and a valid one gives nothing."""
    default = lookup(*KEY, "op03_bn_fwd", "var")
    wider = _wider(default)

    def problems(override, key=KEY, op="op03_bn_fwd", variant="welford", output="var"):
        return override_problems({key: {(op, variant, output): override}})

    assert problems(Override(wider, "fabricated: a less accurate algorithm")) == []
    assert override_problems({}) == []
    for reason in ("", "   ", "\n\t", None, 3):
        [problem] = problems(Override(wider, reason))
        assert "no reason" in problem, reason
    for variant in tolerances.RESERVED_VARIANTS:
        [problem] = problems(Override(wider, "why"), variant=variant)
        assert "reserved variant name" in problem, variant
    for variant in ("my variant", "", "welford-2", 7):
        [problem] = problems(Override(wider, "why"), variant=variant)
        assert "not a name a runner can list" in problem, variant
    for op, output in (("op03_bn_fwd", "x"), ("op99", "var")):
        [problem] = problems(Override(wider, "why"), op=op, output=output)
        assert f"no entry for output {output!r} of {op}" in problem, (op, output)
    for key in (("cuda", "fp64", "det"), ("fake", "fp32", "nondet"), ("FAKE", "fp32", "det")):
        [problem] = problems(Override(wider, "why"), key=key)
        assert f"OVERRIDES key {key}: not a PROVISIONAL key" in problem, key
    [problem] = problems(wider)
    assert "not an Override but Tol" in problem
    for tol in (EXACT, Tol(ref="fp64", bound=lambda e, refs: np.ones_like(e)), 1e-6):
        [problem] = problems(Override(tol, "why"))
        assert "not a Tol with an isclose bound" in problem, tol
    [problem] = problems(Override(Tol(ref="fp32", bound=wider.bound), "why"))
    assert "judged against fp32, the table's entry against fp64" in problem
    [problem] = problems(Override(default, "why"))
    assert "equals the table's entry" in problem
    assert len(override_problems({KEY: {("op03_bn_fwd", "zeros", "x"): Override(default, "")}})) == 3


def test_reserved_variants_are_the_skeleton_kinds(conftest_module):
    """The reserved variant names are those of the harness's kinds other than kernel (tests/conftest.py)."""
    assert set(tolerances.RESERVED_VARIANTS) == set(conftest_module.KINDS) - {"kernel"}


# --- the candidate test on the dumped cases -------------------------------------------------------------------


def _computations(op, label):
    """The computations the candidate test checks in a case label: must pass, and tagged must fail there."""
    return [c for c in fc.CANDIDATES[op] if c.role == "must pass" or c.must_fail(label)]


def _spec(case):
    """The case of ref/case_spec.py that the dumped case is, with the dumped params."""
    spec = spec_case(case.op, case.name)
    assert spec is not None, f"{case.path}: not a case of ref/case_spec.py"
    return dataclasses.replace(spec, params=case.manifest["params"])


@functools.lru_cache(maxsize=2)
def _model_case(case, bf16):
    """(inputs, {output: Refs}) of the case for the computations of a model: the case's files (bf16 False), or the
    Tenstorrent bfloat16 model's (bf16 True): every float32 input rounded to bfloat16 and both expected outputs
    recomputed from those inputs, by ref/bf16_case.py's recompute, as a derived case's files are made."""
    if not bf16:
        return case_files.inputs(case), {name: case_files.refs(case, name) for name in case.outputs}
    rounded = [name for name, entry in case.manifest["inputs"].items() if entry["dtype"] == "float32"]
    inputs, outputs = recompute(case.path, rounded)
    return inputs, {name: Refs(fp32, fp64) for name, (fp64, fp32) in outputs.items()}


def _run(case, candidate, inputs, bf16):
    """candidate's outputs on inputs, BLAS on one thread; in the bfloat16 model each rounded to bfloat16 once."""
    with threadpool_limits(limits=1, user_api="blas"), np.errstate(all="ignore"):
        outputs = fc.run(case.op, candidate, _spec(case), inputs)
    return fc.bf16_outputs(outputs) if bf16 else outputs


@functools.cache
def _results(case, bf16=False):
    """{computation: {output: ({key: CompareResult}, (s, points) for a must-pass computation)}} on the case (seed
    0) in the model (_model_case), each computation run once, under the first key of every candidate table of that
    model; s and points against the file the rule judges the op by."""
    inputs, refs = _model_case(case, bf16)
    ref = fc.judged_against(case.op)
    keys = [keys[0] for keys in CANDIDATE_TABLES if _bf16_model(keys[0]) == bf16]
    results = {}
    for candidate in _computations(case.op, fc.label_of(case.name)):
        per_output = {}
        for name, actual in _run(case, candidate, inputs, bf16).items():
            verdicts = {key: compare(actual, refs[name], lookup(*key, case.op, name)) for key in keys}
            measured = None
            if candidate.role == "must pass":
                e = getattr(refs[name], ref).astype(np.float64)
                measured = (fc.elementwise(actual, e), fc.dominant_points(actual, e))
            per_output[name] = (verdicts, measured)
        results[candidate.name] = per_output
    return results


def _outputs(case, computation, bf16=False):
    """The computation's outputs on the case (seed 0) in the model (_model_case), computed afresh."""
    candidate = next(c for c in fc.CANDIDATES[case.op] if c.name == computation)
    return _run(case, candidate, _model_case(case, bf16)[0], bf16)


def _verdicts(case, computation, key, variant):
    """{output: CompareResult} of the computation on the case in key's model under lookup(*key, op, output,
    variant=variant), computed afresh: _results holds the table entries' verdicts only."""
    bf16 = _bf16_model(key)
    _, refs = _model_case(case, bf16)
    return {name: compare(actual, refs[name], lookup(*key, case.op, name, variant=variant))
            for name, actual in _outputs(case, computation, bf16).items()}


def _entry_id(key, variant):
    """A parameter id's first part: the key's table, named by all its keys (variant None), or variant's overrides
    under the key."""
    if variant is None:
        return table_id(next(keys for keys, _ in tables() if key in keys))
    return f"{'/'.join(key)}/override-{variant}"


def _override_entries():
    """(key, op, variant) of every override under a key of a modelled precision (MODELS: the candidates are float32
    computations, or the Tenstorrent bfloat16 model's), once each."""
    return list(dict.fromkeys((item.key, item.op, item.variant) for item in tolerances.overrides()
                              if item.key in PROVISIONAL and item.key[1] in MODELS))


def _candidate_params():
    """Under every distinct table with a derivation (variant None), under its first key, one parameter per
    computation the candidate test checks in a case: must pass, and tagged must fail there; a must-fail computation
    of UNCAUGHT a strict xfail. Under every (key, op, variant) with an override, one per must-pass computation on
    every case of the op (what the override admits: test_what_an_override_admits)."""
    params = []
    for key in (keys[0] for keys in CANDIDATE_TABLES):
        for case in CASES:
            label = fc.label_of(case.name)
            for candidate in _computations(case.op, label):
                marks = []
                ratio, reason, seed_0 = UNCAUGHT.get((key, case.op, label, candidate.name), (None, None, ()))
                if case.name in seed_0:
                    marks = [pytest.mark.xfail(strict=True, reason=f"ratio {ratio}: {reason}")]
                params.append(pytest.param(key, None, case, candidate.name, marks=marks,
                                           id=f"{_entry_id(key, None)}/{case.op}/{case.name}/{candidate.name}"))
    for key, op, variant in _override_entries():
        for case in (case for case in CASES if case.op == op):
            for candidate in (c for c in fc.CANDIDATES[op] if c.role == "must pass"):
                params.append(pytest.param(key, variant, case, candidate.name,
                                           id=f"{_entry_id(key, variant)}/{op}/{case.name}/{candidate.name}"))
    return params or [pytest.param(None, None, None, None, id="no-cases")]


@pytest.mark.parametrize("key, variant, case, computation", _candidate_params())
@fc.environment_note(VALUES_FILE, cases_record=lambda: _cases_record())
def test_candidates_under_the_table(key, variant, case, computation):
    """Under the key's table (variant None), in the key's model (the case's files; for a bf16 key the Tenstorrent
    bfloat16 model): a must-pass computation passes on every output; a must-fail one fails on some output, as
    "tolerance" (as "nonfinite_actual" where its output has a NaN or an Inf). Under a variant's overrides
    (lookup(..., variant=variant)): a must-pass computation passes on every output; the wrong computations an
    override admits are reported, not failed (test_what_an_override_admits)."""
    if case is None:
        pytest.fail(case_files.missing_message())
    role = next(c.role for c in fc.CANDIDATES[case.op] if c.name == computation)
    if variant is None:
        verdicts = {name: verdict[key] for name, (verdict, _) in _results(case, _bf16_model(key))[computation].items()}
    else:
        assert role == "must pass", (variant, computation, role)
        verdicts = _verdicts(case, computation, key, variant)
    if role == "must pass":
        assert all(result.ok for result in verdicts.values()), verdicts
        return
    failed = {name: result for name, result in verdicts.items() if not result.ok}
    assert failed, verdicts
    for name, result in failed.items():
        assert result.reason == ("nonfinite_actual" if result.max_abs == math.inf else "tolerance"), (name, result)


def _admitted(key, op, variant, case):
    """[(output, computation, ratio)]: on the case, in key's model, every computation of op other than the
    must-pass ones (must fail, not detectable, correct other) whose output the table's entry rejects and the
    variant's override for that output accepts, with compare()'s worst ratio |a - e| / bound at the override
    (<= 1)."""
    overridden = {item.output: item for item in tolerances.overrides() if (item.key, item.op, item.variant) == (
        key, op, variant)}
    assert all(item.default is not None for item in overridden.values()), override_problems()
    bf16 = _bf16_model(key)
    _, refs = _model_case(case, bf16)
    admitted = []
    for candidate in fc.CANDIDATES[op]:
        if candidate.role == "must pass":
            continue
        outputs = _outputs(case, candidate.name, bf16)
        for output, item in overridden.items():
            ratio, accepted = fc.ratio_at(outputs[output], refs[output], item.override)
            if accepted and not compare(outputs[output], refs[output], item.default).ok:
                admitted.append((output, candidate.name, ratio))
    return admitted


def _report_admissions(key, op, variant, case, report):
    """report.admits(key, op, variant, output, computation, case, ratio) for every admission of _admitted, in its
    order; case is the case's name (its label and batch size: tests/fp32_candidates.py, label_of)."""
    for output, computation, ratio in _admitted(key, op, variant, case):
        report.admits(key, op, variant, output, computation, case.name, ratio)


def _admission_params():
    params = [pytest.param(key, op, variant, case, id=f"{_entry_id(key, variant)}/{op}/{case.name}")
              for key, op, variant in _override_entries() for case in CASES if case.op == op]
    return params or [pytest.param(None, None, None, None, id="no-overrides")]


@pytest.mark.parametrize("key, op, variant, case", _admission_params())
def test_what_an_override_admits(key, op, variant, case, override_report):
    """What a variant's overrides admit on a case, made visible: every computation of the op other than the
    must-pass ones whose output the table's entry rejects and the override accepts (a must-fail computation the
    override lets through; for information, a not-detectable or correct-other one) goes to the session fixture
    override_report (tests/conftest.py, which lists them under each override in the terminal summary) as
    override_report.admits(key, op, variant, output, computation, case, ratio), once per (computation, case,
    output). An override is the owner's instrument for a correct but less accurate algorithm, and what it admits
    is the owner's responsibility (tests/tolerances.py, "Revision rule"), so an admission is reported, not failed.
    no-overrides: there is no override of a key of a modelled precision (with overrides but no cases, it fails).
    The fixture is set up either way, so the summary can tell that this test ran."""
    if key is None:
        assert not _override_entries(), case_files.missing_message()
        return
    _report_admissions(key, op, variant, case, override_report)


def test_candidate_test_cases_are_the_whole_dump():
    """The cases directory holds exactly the dump of ref/case_spec.py at the dump's batch sizes (tests/case_files.py,
    dump_problems): a missing or extra case would change the candidate tests above without failing them."""
    assert CASES, case_files.missing_message()
    problems = case_files.dump_problems()
    assert not problems, "\n".join(problems)


# --- the wrong-answer tests under every override -------------------------------------------------------------


def _override_negative_params():
    """tests/test_harness_negative.py's corruptions of every override's output, on every case of its op (the
    combinations it cannot build left out as there); one parameter no-overrides when there is none."""
    params = []
    for item in tolerances.overrides():
        for case in CASES:
            if case.op != item.op or item.output not in case.outputs:
                continue
            for corruption in negative.CORRUPTIONS:
                if (item.op, item.output, corruption) not in negative.NOT_APPLICABLE:
                    params.append(pytest.param(item, case, corruption, id=f"{_entry_id(item.key, item.variant)}/"
                                               f"{case.op}/{case.name}/{item.output}/{corruption}"))
    return params or [pytest.param(None, None, None, id="no-overrides")]


@pytest.mark.parametrize("item, case, corruption", _override_negative_params())
def test_corrupted_output_fails_under_every_override(item, case, corruption):
    """As tests/test_harness_negative.py's test_corrupted_output_fails, under the override's limit (which lookup
    returns for its variant): the uncorrupted fp32 output passes, the corruption changes some value, and compare()
    fails it as "tolerance" ("nonfinite_actual" for nan), the corrupted element the only one over the bound and
    the worst for element and nan. no-overrides: there is no override (with overrides but no cases, it fails)."""
    if item is None:
        assert not tolerances.overrides(), case_files.missing_message()
        return
    tol = lookup(*item.key, item.op, item.output, variant=item.variant)
    assert tol is item.override
    refs = case_files.refs(case, item.output)
    original = refs.fp32
    before = compare(original, refs, tol)
    assert before.ok, f"premise: the uncorrupted fp32 output passes {tol}: {before}"
    corrupted, index = negative.corrupt(original, corruption, refs, tol)
    assert corrupted.dtype == np.float32 and corrupted.shape == original.shape
    assert not np.array_equal(corrupted, original), "premise: the corruption changes some value"
    result = compare(corrupted, refs, tol)
    reason = "nonfinite_actual" if corruption == "nan" else "tolerance"
    assert (result.ok, result.reason) == (False, reason), result
    if corruption in ("element", "nan"):
        assert (result.n_over, result.worst_index) == (1, index), result


class _Report:
    """A stand-in for the session fixture override_report: its admits() calls, in order."""

    def __init__(self):
        self.calls = []

    def admits(self, key, op, variant, output, computation, case, ratio):
        self.calls.append((key, op, variant, output, computation, case, ratio))


def _run_under_the_override(variant):
    """Runs every parameter of the candidate test, of the admission test and of the wrong-answer tests for the
    fabricated override's variant directly: (the Report of its admissions, {failed wrong-answer corruptions})."""
    for values in [param.values for param in _candidate_params() if param.values[1] == variant]:
        test_candidates_under_the_table(*values)
    report = _Report()
    for key, op, variant_, case in [param.values for param in _admission_params()]:
        _report_admissions(key, op, variant_, case, report)
    failed = set()
    for values in [param.values for param in _override_negative_params()]:
        try:
            test_corrupted_output_fails_under_every_override(*values)
        except AssertionError:
            failed.add(values[2])
    return report, failed


def test_the_candidate_and_wrong_answer_tests_run_under_an_override(monkeypatch):
    """With an override (fabricated here on the fake key: OVERRIDES is empty), the candidate test (its must-pass
    computations), the admission test and the wrong-answer tests get parameters for it on every case of its op
    and judge with its limit:
    - a modest one (op00_saxpy y, twice the table's entry): every test passes and nothing is admitted;
    - one wide enough for the one-pass variance with pairwise sums in the stress cases (op03_bn_fwd var, the
      table's rtol with atol 4.5e-05, where that computation fails the table's entry): every test passes, and of
      the must-fail computations exactly that one is reported, in both stress cases (no other output is
      overridden: out keeps the table's entry, which that computation fails as well);
    - one so wide that every wrong saxpy passes (isclose(1, 1000)): the candidate test still passes and reports
      every must-fail computation, while the wrong-answer tests fail its transpose, roll and zeros corruptions."""
    assert CASES, case_files.missing_message()
    saxpy = [case for case in CASES if case.op == "op00_saxpy"]
    _fabricate(monkeypatch, _wider(lookup(*KEY, "op00_saxpy", "y")))
    candidates = [param.values for param in _candidate_params() if param.values[1] == "fabricated"]
    assert {values[2] for values in candidates} == set(saxpy)
    assert len(candidates) == len(saxpy) * sum(c.role == "must pass" for c in fc.CANDIDATES["op00_saxpy"])
    assert [param.values[3] for param in _admission_params()] == saxpy
    assert len(_override_negative_params()) == len(saxpy) * len(negative.CORRUPTIONS)
    report, failed = _run_under_the_override("fabricated")
    assert report.calls == [] and failed == set()

    bn_var = lookup(*KEY, "op03_bn_fwd", "var")
    _fabricate(monkeypatch, Tol(ref="fp64", bound=isclose(bn_var.bound.rtol, 4.5e-05)), op="op03_bn_fwd",
               variant="one_pass", output="var")
    report, failed = _run_under_the_override("one_pass")
    assert failed == set() and report.calls
    roles = {c.name: c for c in fc.CANDIDATES["op03_bn_fwd"]}
    for key, op, variant, output, computation, case, ratio in report.calls:
        assert (key, op, variant, output) == (KEY, "op03_bn_fwd", "one_pass", "var") and ratio <= 1
        assert roles[computation].role != "must pass"
    must_fail = {(computation, case) for _, _, _, _, computation, case, _ in report.calls
                 if roles[computation].must_fail(fc.label_of(case))}
    assert must_fail == {("one-pass variance, pairwise sums", "stress_b100"),
                         ("one-pass variance, pairwise sums", "stress_b128")}

    _fabricate(monkeypatch, Tol(ref="fp32", bound=isclose(1.0, 1e3)))
    report, failed = _run_under_the_override("fabricated")
    assert {(computation, case) for *_, computation, case, _ in report.calls} == {
        (c.name, case.name) for case in saxpy for c in _computations("op00_saxpy", fc.label_of(case.name))
        if c.role == "wrong"}
    assert failed == {"transpose", "roll", "zeros"}  # element (10 times its bound) and nan fail it still


def test_an_override_under_the_tt_bf16_key_is_tested_in_the_bfloat16_model(monkeypatch):
    """The override rule applies to the TT keys as it is: an override under ("tt", "bf16", "det") (fabricated here)
    gets the candidate test's must-pass parameters and the admission test on every case of its op, judged in the
    Tenstorrent bfloat16 model, and the wrong-answer tests under its limit. One so wide that every wrong saxpy passes
    (isclose(1, 1000)): every must-pass computation passes, every must-fail one is reported as admitted, and the
    wrong-answer tests fail its transpose, roll and zeros corruptions."""
    assert CASES, case_files.missing_message()
    saxpy = [case for case in CASES if case.op == "op00_saxpy"]
    monkeypatch.setattr(tolerances, "OVERRIDES", {TT: {("op00_saxpy", "fabricated", "y"): Override(
        Tol(ref="fp32", bound=isclose(1.0, 1e3)), "a fabricated override")}})
    candidates = [param.values for param in _candidate_params() if param.values[1] == "fabricated"]
    assert {values[0] for values in candidates} == {TT} and {values[2] for values in candidates} == set(saxpy)
    report, failed = _run_under_the_override("fabricated")
    assert {(computation, case) for *_, computation, case, _ in report.calls} == {
        (c.name, case.name) for case in saxpy for c in _computations("op00_saxpy", fc.label_of(case.name))
        if c.role == "wrong"}
    assert {key for key, *_ in report.calls} == {TT}
    assert failed == {"transpose", "roll", "zeros"}


# --- the values: the rule's, from the pinned measurements ----------------------------------------------------


def test_rule_constants_are_pinned():
    """M, the floor u, the ops judged against fp64 and the default key, as the module docstring states them."""
    assert fc.TOLERANCE_MARGIN == 3 and fc.U32 == 2.0**-24
    assert fc.FP64_JUDGED == ("op03_bn_fwd", "op03_bn_bwd") and fc.TOLERANCE_KEY == ("fake", "fp32", "det")
    assert fc.TT_BF16_KEY == ("tt", "bf16", "det")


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


def _pinned(path=VALUES_FILE):
    """(first line, {(op, output): row}, {(op, case label, computation): (instances not caught, the largest ratio
    among them)}) from a pinned file written by --tolerances (VALUES_FILE, TT_BF16_FILE)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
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
    uncaught = {}
    for line in lines[section + 1:]:
        if line.startswith("## "):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("| ") and cells[0] in OPS:
            uncaught[tuple(cells[:3])] = (cells[3], float(cells[4].split(" ")[0]))
    return lines[0], rows, uncaught


def _rules(rows):
    """{(op, output): the rule's Tol} from the pinned rows (ref, s, a0)."""
    return {(op, output): fc.tolerance_rule(row["ref"], row["s"], row["a0"] or 0.0)
            for (op, output), row in rows.items()}


@pytest.mark.parametrize("found", DERIVATIONS, ids=lambda found: found.literal)
def test_values_are_the_rule_for_the_pinned_measurements(found):
    """Each derivation's pinned file (VALUES_FILE, TT_BF16_FILE) is the output of its command (its first line); it
    has a row for every (op, output); in each, r0 = max(s, u), the rule's value from (ref, s, a0) is the one printed,
    and the entry printed as current is the table's under the key the file reports on (the file was written against
    these values). How a table entry may differ from the rule's value:
    test_every_entry_is_the_rule_or_names_the_cause_of_its_widening."""
    first, rows, _ = _pinned(found.path)
    assert first == f"`{found.command}`"
    assert set(rows) == _op_outputs()
    rules = _rules(rows)
    for (op, output), row in rows.items():
        assert row["ref"] == fc.judged_against(op)
        if row["r0"] is None:
            assert row["s"] == 0 and row["a0"] is None and row["ref"] == "fp32", (op, output, row)
        else:
            assert row["r0"] == max(row["s"], fc.U32), (op, output, row)
        assert row["rule"] == fc.describe(rules[(op, output)]), (op, output, row)
        assert row["current"] == fc.describe(lookup(*found.key, op, output)), (op, output, row)


# The revision rule's reference to the notes/ entry that states why an entry is wider than the rule's value: a line
# "Widened: `notes/<file>`" in the entry's comment (tests/tolerances.py, "Revision rule").
WIDENED = re.compile(r"Widened: `([^`]*)`")


def _is_wider(tol, rule):
    """Whether tol accepts a result that rule rejects: an rtol or an atol above rule's (EXACT accepts none)."""
    return tol.bound is not None and (tol.bound.rtol > rule.bound.rtol or tol.bound.atol > rule.bound.atol)


def reference_problem(reference, root):
    """None if reference (the path of a Widened line) has the form part (a) asks: notes/<file>, a regular file
    inside root/notes, no path part starting with a dot (not notes/.gitkeep, no ..), and not empty or blank;
    else what is wrong. The file's content, the stated cause, is the owner's to judge, not this test's."""
    notes = (root / "notes").resolve()
    path = (root / reference).resolve()
    if not reference.startswith("notes/") or not path.is_relative_to(notes) or not path.is_file():
        return f"{reference!r} is not a file under notes/"
    if any(part.startswith(".") for part in reference.split("/")):
        return f"{reference!r} has a path part starting with a dot: a hidden or placeholder file states no cause"
    if not path.read_bytes().strip():
        return f"{reference!r} is empty or blank: it states no cause"
    return None


def revision_problems(table, rules, comments, root):
    """Part (a) of the revision rule for one table, one line per problem ([] when it holds): an entry wider than
    the rule's value names, in its comment, a notes/ entry of the form reference_problem accepts under root; an
    entry that is not wider names none (an equal entry needs none; a tighter one is allowed without one). rules:
    {(op, output): the rule's Tol}; comments: {(op, output): the entry's comment text}."""
    problems = []
    for (op, output), tol in table.items():
        rule = rules[(op, output)]
        where = f"{op} {output}: {fc.describe(tol)}"
        references = WIDENED.findall(comments.get((op, output), ""))
        if tol.ref != rule.ref:
            problems.append(f"{where} is judged against {tol.ref}, the rule's value against {rule.ref}")
        elif _is_wider(tol, rule) and not references:
            problems.append(f"{where} is wider than the rule's {fc.describe(rule)} and names no notes/ entry that "
                            "states the cause (a comment line \"Widened: `notes/<file>`\")")
        elif references and not _is_wider(tol, rule):
            problems.append(f"{where} names {', '.join(references)} but is not wider than the rule's "
                            f"{fc.describe(rule)}")
        for reference in references:
            problem = reference_problem(reference, root)
            if problem is not None:
                problems.append(f"{where}: {problem}")
    return problems


def _uncovered(provisional):
    """The keys of provisional whose table the revision test and the candidate test do not cover (derivation() is
    None). They cover a float32 key naming FP32, or TT_FP32 while it equals FP32: its values are the rule's
    (tests/fp32_candidates.py, "Tolerances") from VALUES_FILE's measurements of float32 computations, which the
    candidate test runs; and a bf16 key naming TT_BF16: its values are the rule's from TT_BF16_FILE's measurements
    of the Tenstorrent bfloat16 model, which the candidate test runs under it."""
    return [key for key, table in provisional.items() if derivation(key, table) is None]


def test_every_key_has_a_derivation_the_tests_cover():
    """Every key of PROVISIONAL is one whose values the revision test checks against a derivation and the
    candidate test checks against computations: the fp32 keys naming FP32 or TT_FP32 (equal to FP32), and the bf16
    key naming TT_BF16. A key outside that set (another precision, a table of its own without a derivation, TT_FP32
    once it differs from FP32) would pass only the structural tests, so it fails here until its stage adds what
    covers it. The candidate test runs once per distinct table with a derivation (CANDIDATE_TABLES), so every key
    must be among the keys of one of them."""
    uncovered = _uncovered(PROVISIONAL)
    assert not uncovered, (
        f"PROVISIONAL keys {uncovered} have no derivation that tests/test_tolerances.py covers (it covers the fp32 "
        "keys naming FP32 or TT_FP32 equal to it, and the bf16 key naming TT_BF16): the stage that adds such a key "
        "must add its derivation (the rule that gives its values), the pinned measurements the rule is applied to, "
        "and a candidate test of its correct and wrong computations, and extend derivation() to it")
    assert sorted(key for keys in CANDIDATE_TABLES for key in keys) == sorted(PROVISIONAL), "a key without its table"


def test_uncovered_names_every_key_outside_the_covered_set(monkeypatch):
    """_uncovered on fabricated tables: an fp32 key naming FP32 or TT_FP32, and a bf16 key naming TT_BF16, are
    covered; a key of another precision, a bf16 key naming FP32 or TT_FP32, an fp32 key naming TT_BF16, and an fp32
    key with a table of its own (even FP32's values copied) are not; nor is TT_FP32 once an entry differs from
    FP32's."""
    fp32, tt_fp32, tt_bf16 = tolerances.FP32, tolerances.TT_FP32, tolerances.TT_BF16
    assert _uncovered({KEY: fp32, ("cuda", "fp32", "nondet"): fp32}) == []
    assert _uncovered({("tt", "fp32", "det"): tt_fp32, ("tt", "bf16", "det"): tt_bf16, KEY: fp32}) == []
    assert _uncovered({KEY: fp32, ("tt", "bf16", "det"): fp32, ("tt", "fp32", "det"): dict(fp32)}) == [
        ("tt", "bf16", "det"), ("tt", "fp32", "det")]
    assert _uncovered({("tt", "bf16", "det"): tt_fp32, ("tt", "fp32", "det"): tt_bf16, ("tt", "fp16", "det"): tt_bf16,
                       ("tt", "tf32", "det"): fp32}) == [("tt", "bf16", "det"), ("tt", "fp32", "det"),
                                                         ("tt", "fp16", "det"), ("tt", "tf32", "det")]
    monkeypatch.setitem(tt_fp32, ("op00_saxpy", "y"), EQUAL)
    assert _uncovered({("tt", "fp32", "det"): tt_fp32}) == [("tt", "fp32", "det")]


@pytest.mark.parametrize("keys", [keys for keys, _ in tables()], ids=table_id)
def test_every_entry_is_the_rule_or_names_the_cause_of_its_widening(keys):
    """The revision rule's part (a) at every distinct table, against the rule's values for its derivation's pinned
    measurements (VALUES_FILE for FP32 and TT_FP32, TT_BF16_FILE for TT_BF16) and with its derivation's entry
    comments (TT_FP32, a copy of FP32 while equal to it, has FP32's): an entry wider than the rule's value (an rtol
    or an atol above it) names an existing notes/ entry; an entry equal to it names none, and one tighter than it is
    allowed without one (the candidate test decides whether it still accepts every must-pass computation). Part (b),
    every wrong-answer test and the candidate test passing after the change, is what tests/test_harness_negative.py
    and the candidate tests here check."""
    table = PROVISIONAL[keys[0]]
    found = derivation(keys[0], table)
    assert found is not None, keys
    _, rows, _ = _pinned(found.path)
    comments, _ = _entry_comments(found.literal)
    problems = revision_problems(table, _rules(rows), comments, REPOSITORY)
    assert not problems, "\n".join(problems)


def test_revision_rule_requires_an_existing_notes_entry_for_a_wider_entry(tmp_path):
    """revision_problems on fabricated entries and a temporary notes/ tree (the repository's notes/ is the
    human's): equal or tighter without a reference passes; wider in rtol, in atol, or in one of them while tighter
    in the other, without a reference fails; with a reference it passes only if the reference is a regular,
    non-blank file inside notes/ with no path part starting with a dot; a reference on an entry that is not wider
    fails."""
    rule = Tol(ref="fp32", bound=isclose(1e-6, 1e-5))
    (tmp_path / "notes" / "sub").mkdir(parents=True)
    (tmp_path / "notes" / ".hidden").mkdir()
    (tmp_path / "notes" / "sub" / "cause.md").write_text("why\n", encoding="utf-8")
    (tmp_path / "notes" / ".hidden" / "cause.md").write_text("why\n", encoding="utf-8")
    (tmp_path / "notes" / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / "notes" / ".cause.md").write_text("why\n", encoding="utf-8")
    (tmp_path / "notes" / "empty.md").write_text("", encoding="utf-8")
    (tmp_path / "notes" / "blank.md").write_text(" \n\t\n", encoding="utf-8")
    (tmp_path / "outside.md").write_text("why\n", encoding="utf-8")

    def problems(tol, comment=""):
        return revision_problems({("op", "out"): tol}, {("op", "out"): rule}, {("op", "out"): comment}, tmp_path)

    wider = _wider(rule)
    for tol in (rule, Tol(ref="fp32", bound=isclose(1e-6, 0.0)), EQUAL, EXACT):
        assert problems(tol) == [], tol
    for tol in (wider, Tol(ref="fp32", bound=isclose(1e-6, 2e-5)), Tol(ref="fp32", bound=isclose(2e-6, 0.0))):
        [problem] = problems(tol, "s 1.0e-06 (case, seed 0, computation), a0 1.0e-05.")
        assert "is wider than the rule's fp32 isclose(rtol=1e-06, atol=1e-05) and names no notes/ entry" in problem
    assert problems(wider, "s 1.0e-06. Widened: `notes/sub/cause.md` (the cause). Reproduce: ...") == []
    for reference in ("notes/missing.md", "notes/sub", "notes/", "notes/../outside.md", "outside.md", ""):
        [problem] = problems(wider, f"Widened: `{reference}`")
        assert f"{reference!r} is not a file under notes/" in problem, reference
    for reference in ("notes/.gitkeep", "notes/.cause.md", "notes/.hidden/cause.md", "notes/sub/../sub/cause.md"):
        [problem] = problems(wider, f"Widened: `{reference}`")
        assert f"{reference!r} has a path part starting with a dot" in problem, reference
    for reference in ("notes/empty.md", "notes/blank.md"):
        [problem] = problems(wider, f"Widened: `{reference}`")
        assert f"{reference!r} is empty or blank" in problem, reference
    [problem] = problems(wider, "Widened: notes/sub/cause.md")  # without the backticks: not a reference
    assert "names no notes/ entry" in problem
    [problem] = problems(rule, "Widened: `notes/sub/cause.md`")
    assert "names notes/sub/cause.md but is not wider" in problem
    [problem] = problems(Tol(ref="fp64", bound=rule.bound))
    assert "judged against fp64, the rule's value against fp32" in problem


@pytest.mark.parametrize("keys", CANDIDATE_TABLES, ids=table_id)
def test_uncaught_is_the_pinned_measurement(keys):
    """Under every candidate table's first key, UNCAUGHT names exactly the must-fail computations that the pinned
    file of the table's derivation reports as not caught (TT_FP32 has FP32's values, so FP32's file speaks for it),
    each with the file's largest ratio among the instances not caught and its count in the reason, and seed-0 cases
    of its label only; no entry of UNCAUGHT is under another key. That the seed-0 cases are exactly those not caught
    at seed 0 is the candidate test's: a listed case caught there is an XPASS, an unlisted one not caught a failure."""
    _, _, uncaught = _pinned(derivation(keys[0], PROVISIONAL[keys[0]]).path)
    entries = {(op, label, name): value for (key, op, label, name), value in UNCAUGHT.items() if key == keys[0]}
    assert set(entries) == set(uncaught)
    for (op, label, name), (ratio, reason, seed_0) in entries.items():
        count, pinned_ratio = uncaught[(op, label, name)]
        assert ratio == pinned_ratio and f"; not caught in {count} instances (seeds 0 to 4); " in reason, (op, name)
        assert set(seed_0) <= {case.name for case in CASES if case.op == op and fc.label_of(case.name) == label}
    assert {key for key, *_ in UNCAUGHT} <= {keys[0] for keys in CANDIDATE_TABLES}


def _cases_record():
    """The dumped cases' environment record (environment.json), as ref/dump.py wrote it."""
    return json.loads((case_files.cases_dir() / ENVIRONMENT_FILE).read_text(encoding="utf-8"))


def test_the_seed_0_test_requires_the_cases_environment(tmp_path, monkeypatch):
    """test_pinned_measurements_agree_with_seed_0 itself is skipped, not failed, when the cases' environment.json
    names another environment, whatever this process runs (here a copy with another NumPy version; the test's
    cases stay the real ones): the skip's reason names VALUES_FILE and, one line per field, each differing field
    with its pinned and its current value (here the cases' NumPy version). Removing the precondition, the cases
    from it, or the skip (a pass or a failure in its place) fails here."""
    record = _cases_record()
    record["numpy"] += "-other"
    (tmp_path / ENVIRONMENT_FILE).write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setenv(case_files.CASES_DIR_VARIABLE, str(tmp_path))
    with pytest.raises(pytest.skip.Exception) as skipped:
        test_pinned_measurements_agree_with_seed_0(FP32_DERIVATION)
    lines = skipped.value.msg.splitlines()
    assert lines[0] == f"{fc.shown(VALUES_FILE)} was measured in another environment:"
    pinned = fc.pinned_environment(VALUES_FILE)["numpy"]
    assert f"  numpy: pinned {pinned!r}, the cases (environment.json) {record['numpy']!r}" in lines
    assert lines[-1] == fc.WHAT_TO_DO


@pytest.mark.parametrize("found", DERIVATIONS, ids=lambda found: found.literal)
def test_pinned_measurements_agree_with_seed_0(found):
    """Each derivation's pinned s and a0 are over seeds 0 to 4, so the seed-0 measurements (here, from the dumped
    files, in the derivation's model) may not exceed them: s at seed 0 <= s, and F at seed 0 of the file's r0 <= a0
    (relative slack 1e-9: both run the same float32 computations on bit-identical inputs and expected outputs:
    hence the precondition, which skips this test in another environment)."""
    assert CASES, case_files.missing_message()
    fc.require_pinned_environment(found.path, _cases_record())  # exact pinned figures: see the module docstring
    _, rows, _ = _pinned(found.path)
    measured = {}
    for case in CASES:
        for computation, per_output in _results(case, found.bf16).items():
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


def _entry_comments(literal="FP32"):
    """{(op, output): the comment lines between the previous entry of the dict literal named literal in
    tests/tolerances.py (FP32, TT_BF16), or its opening line, and the key}, and the module's source."""
    source = Path(tolerances.__file__).read_text(encoding="utf-8")
    comments = {token.start[0]: token.string.lstrip("#").strip()
                for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type == tokenize.COMMENT}
    node = next(node for node in ast.parse(source).body
                if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == literal)
    blocks, previous = {}, node.lineno
    for key, value in zip(node.value.keys, node.value.values):
        blocks[ast.literal_eval(key)] = " ".join(comments[n] for n in range(previous + 1, key.lineno) if n in comments)
        previous = value.end_lineno
    return blocks, source


ENTRY_BASIS = re.compile(r"s (\S+) \(([^,]+), seed (\d+), (.+?)\), a0 (\S+)\.")


@pytest.mark.parametrize("found", DERIVATIONS, ids=lambda found: found.literal)
def test_every_entry_quotes_its_measurements(found):
    """Each entry of FP32 and of TT_BF16 names in its comment the row of its derivation's command that reproduces
    its basis ("Reproduce: the block's command, table "Per output", row `<op> <output>`" for FP32, "Reproduce:
    TT_BF16's command, ..." for TT_BF16: a row of the pinned file) and quotes that row: s (2 digits), the case, seed
    and computation it was measured on, and a0 (2 digits); an EQUAL entry says s = 0 and why the output is exact
    ("Exact: ..."). The PROVISIONAL block names COMMAND as the block's command, TT_BF16's comment TT_BF16_COMMAND;
    both lie inside the PROVISIONAL block."""
    _, rows, _ = _pinned(found.path)
    blocks, source = _entry_comments(found.literal)
    assert set(blocks) == set(rows)
    header = source[source.index("--- PROVISIONAL (CONTEXT §1.2)"):source.index("FP32: dict[")]
    assert f"# Reproduce: `{COMMAND}`" in header and '"Reproduce: the block\'s command, table' in header
    tt_header = source[source.index("# TT_BF16 is the table"):source.index("TT_BF16: dict[")]
    assert f"`{TT_BF16_COMMAND}`" in tt_header and '"Reproduce: TT_BF16\'s command, table' in tt_header
    assert source.index("--- PROVISIONAL (CONTEXT §1.2)") < source.index("TT_BF16: dict[") < source.index(
        "--- end PROVISIONAL")
    for (op, output), text in blocks.items():
        assert f'Reproduce: {found.command_name}, table "Per output", row `{op} {output}`.' in text, (op, output, text)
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


def test_tt_bf16_tolerances_output_starts_with_its_own_command(capsys):
    """--tt-bf16 --tolerances prints its command line (with --tt-bf16) first, the environment, the batch sizes and
    seeds, the model's statement (fc.TT_BF16_MODEL), and the per-output table at TT_BF16's key, whose current
    entries are TT_BF16's; --tt-bf16 without --tolerances is a usage error."""
    assert fc.main(["--tt-bf16", "--tolerances", "--op", "op02_softmax_ce", "--batch", "2", "--seed", "0"]) == 0
    lines = capsys.readouterr().out.splitlines()
    command = "uv run python -m tests.fp32_candidates --tt-bf16 --tolerances --batch 2 --seed 0 --op op02_softmax_ce"
    environment = fc.environment_lines(fc.environment_fields())
    assert lines[:2 + len(environment) + 5] == [f"`{command}`", "", *environment, "", "Batch sizes [2], seeds [0].",
                                                "", fc.TT_BF16_MODEL, ""]
    assert "## Per output (key tt/bf16/det)" in lines
    for output in ("loss", "dx"):
        row = next(line for line in lines if line.startswith(f"| op02_softmax_ce | {output} | fp32 |"))
        assert f" | {fc.describe(tolerances.TT_BF16[('op02_softmax_ce', output)])} | " in row
    with pytest.raises(SystemExit):
        fc.main(["--tt-bf16", "--op", "op02_softmax_ce"])
    capsys.readouterr()


def test_the_bf16_model_rounds_inputs_and_outputs_once():
    """The model's inputs: every float32 input rounded to bfloat16 (ref/bf16_case.py), the labels unchanged; its
    outputs: each finite element rounded once, a NaN and an infinity kept as they are."""
    from ref.bf16_case import is_bf16, round_to_bf16
    x = np.array([[1.00390625, -3.3, 0.1]], dtype=np.float32)
    t = np.array([2], dtype=np.int32)
    inputs = fc.bf16_inputs({"x": x, "t": t})
    assert inputs["t"] is t and is_bf16(inputs["x"]) and np.array_equal(inputs["x"], round_to_bf16(x))
    outputs = fc.bf16_outputs({"y": np.array([np.nan, np.inf, -np.inf, 1.00390625, 0.1], dtype=np.float32)})
    y = outputs["y"]
    assert np.isnan(y[0]) and y[1] == np.inf and y[2] == -np.inf and is_bf16(y[1:]) and y[3] == np.float32(1.0)


def test_pinned_files_name_one_environment():
    """VALUES_FILE's header names, after its command line, the environment it was measured in, with exactly the
    fields fc.environment_fields reads, and it is the environment of MINIMA_FILE and of TT_BF16_FILE (which names
    it the same way): the files are regenerated together (any machine runs this; the values may be another
    machine's)."""
    pinned = fc.pinned_environment(VALUES_FILE)
    assert list(pinned) == list(fc.environment_fields())
    for path in (VALUES_FILE, TT_BF16_FILE):
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[1:4 + len(pinned)] == ["", *fc.environment_lines(pinned), ""], path
    assert pinned == fc.pinned_environment(VALUES_FILE.with_name("fp32_candidates_minima.md"))
    assert pinned == fc.pinned_environment(TT_BF16_FILE)


def test_only_the_candidate_test_carries_the_environment_note():
    """The candidate test runs on any machine and carries the environment note (VALUES_FILE's, with the cases'); the
    exact-figure seed-0 test has the precondition (a skip elsewhere) instead; no other test here depends on the
    machine."""
    noted = {name: value.environment_note for name, value in globals().items()
             if name.startswith("test_") and getattr(value, "environment_note", None) is not None}
    assert noted == {"test_candidates_under_the_table": VALUES_FILE}

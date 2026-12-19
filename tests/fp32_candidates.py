"""Float32 candidate computations of every op, correct and plausibly wrong, and how far each is from the
expected outputs: the basis of the must-fail tags and of tests/tolerances.py's values.

    python -m tests.fp32_candidates [--batch 100 --batch 128] [--seed 0 ...] [--op OP ...] [--minima | --tolerances]
                                    [--tt-bf16] [--key KEY]

This is test support, not a reference: nothing here defines an expected output. The expected outputs
are ref/'s (the fp64 run of ref/case_spec.py's references on the stored inputs, as ref/dump.py writes
them); these functions stand in for kernels. Each takes a case's stored inputs (float32, labels int32,
read-only) and its params and returns every expected output as a float32 array, computed in float32
throughout (no float64 intermediates, except where a candidate says so).

- Correct candidates are written from the op's definition (CONTEXT §4, §5), not by calling the book's
  code; where an op sums many terms there is a version with sequential sums (in index order) and one
  with pairwise sums (a balanced tree), since a kernel may add in any order. "must pass" marks the
  correct candidates a tolerance has to accept; for BatchNorm these are the repository owner's two
  (two-pass statistics with sequential and with pairwise sums); other correct algorithms there are
  listed as "correct, other" and reported, not required.
- Wrong candidates are plausible mistakes, each with the mistake in one line, and either "must fail"
  in the cases named (a tolerance must reject them there) or "not detectable" with the reason. One rule,
  the repository owner's, sets every tag: a wrong candidate must fail in a case (a case label, both batch
  sizes) only if it is at least SEPARATION = 10 times the worst must-pass candidate of the case, in both
  measures, at every seed of RULE_SEEDS (0 to 4) and both batch sizes; otherwise it is not detectable
  there, and the reason says why (identical by construction, or not reliably separated, with the range).
  `python -m tests.fp32_candidates --minima --seed 0 --seed 1 --seed 2 --seed 3 --seed 4` prints the
  smallest "× pass" of every wrong candidate per case label and the tag the rule gives. The owner's
  BatchNorm requirement, the wrong computations the BatchNorm cases must reject (benign: the unbiased
  variance and epsilon 1e-5; stress: the one-pass variance), satisfies the rule.

tests/fp32_candidates_minima.md is that output exactly, written by

    uv run python -m tests.fp32_candidates --minima --seed 0 --seed 1 --seed 2 --seed 3 --seed 4 \\
        > tests/fp32_candidates_minima.md

(1 to 2 minutes; --minima prints its own command line first, from its arguments). Measuring five seeds is too
slow for every test run, so tests/test_fp32_candidates.py reads the file instead: it checks that the file
names that command, has a row for every wrong candidate in every case label, that every tag is the
rule's for the file's minima, and that no minimum lies above the value measured at seed 0 (where the
tests measure anyway). It cannot detect a minimum edited by hand that stays on the same side of 10 and
does not exceed its seed-0 value, nor a file left stale by a change that moves only seeds 1 to 4; the
remedy is to run the command again and compare, which belongs in the CI step that runs the sweeps.

Environment. Float32 figures depend on the machine: NumPy's exp and log code and the BLAS kernel (OpenBLAS
picks it by CPU) change the candidates' results and the fp32 expected outputs, and the BLAS kernel can change
float64 GEMM outputs as well. So --minima and --tolerances print, right after their command line, the fields of
ref/dump.py's environment record that can change their figures (environment_fields: the NumPy version, the exp
and log dispatch targets, the BLAS library, version and kernel; and the Python version, printed as a record and
not compared, NOT_COMPARED). The tests use the record two ways. The tests that compare exact figures pinned in
the files with figures computed now (the two seed-0 agreement tests) first require that environment, of this
process and of the dumped cases (require_pinned_environment). In it they run and assert as strictly as ever.
Elsewhere they are skipped, by the owner's decision: a figure that cannot be checked on this machine is neither
a pass nor a fault. The skip's reason names each differing field with its pinned and its current value, and
what to do; pytest's short summary (-ra, on by default here) prints it whole. A NumPy version that differs
skips them by design, as NumPy's exp and log code can change between releases; a pinned file that names no
environment fails them. CI pins the code paths (.github/workflows/ref.yml: OPENBLAS_CORETYPE and
NPY_DISABLE_CPU_FEATURES), and its environment step fails on any difference (environment_problem), so there
the two tests always run. The tests whose expectations were measured here but hold within margins
(separations, recorded ratios, the candidate test) run on any machine, and when one fails in another environment its
message ends with that note (environment_note), so the failure is read as possibly environmental.

Every distance in the tags' measures is to the fp64 expected output, for every op (for the exact ops the
fp32 file is float32(fp64), so a candidate that matches it is within u |e| of fp64). A kernel is judged
against the file its tolerance entry names (Tol.ref, tests/tolerances.py): fp64 for BatchNorm (the owner's
decision), fp32 for the other ops. The tags stay fp64-based; tests/test_tolerances.py (the candidate test) shows
that they hold when each op is judged against its prescribed file: at the values of tests/tolerances.py every
must-pass computation passes and every must-fail one fails. Two measures, each the largest over the
computation's outputs:

- normwise: max |r - e| / max |e| per output;
- elementwise: the smallest s with |r - e| <= s (A + |e|) at every element, A = sqrt(mean(e**2)), the
  output's root mean square. A comparison |r - e| <= atol + rtol |e| with rtol = s and atol = s A passes
  exactly when s is at least this value; A makes atol proportional to the output's typical magnitude,
  so elements far below it are judged absolutely (a relative test fails on zeros) without one extreme
  element setting the scale (as max |e| would, which makes the measure about the normwise one).
  Non-finite results measure inf.

and, for information, "÷ bound": the largest |r - e| / bound over the outputs, with ref/fp32_bounds.py's
bound on the reference's own float32 rounding error (what `python -m ref.dump --check` allows the fp32
file); an exact output gives 0 if r is float32(e) and inf otherwise.

For each case the summary gives the worst must-pass candidate, the best must-fail candidate and their
ratio, in both measures: the factor by which a tolerance can separate them.

Tolerances. `python -m tests.fp32_candidates --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4` derives
the values of tests/tolerances.py by one rule, from the must-pass computations alone (no must-fail
computation enters a value; one that the values do not catch is reported, not fixed by a value):

1. per (op, output), the targets: every must-pass computation on every case at B = 100 and 128 and seeds 0
   to 4, against the file the op is judged by (judged_against: fp64 for FP64_JUDGED, fp32 otherwise);
2. if every target equals the fp32 file (d = |a - e| = 0 everywhere), the value is EQUAL;
3. otherwise s = the targets' largest elementwise measure, r0 = max(s, u) (u = 2**-24: a correct float32
   result is off by its last rounding at least) and a0 = F(r0), the smallest atol with which
   isclose(r0, atol) passes every target (atol_needed, over dominant_points);
4. rtol = ceil2(M r0) and atol = ceil2(M a0), rounded up to two significant digits, M = TOLERANCE_MARGIN = 3.

The command's table "Margin" is M's only basis, taken from the must-pass computations like the rest of the
rule: values fitted the same way with M = 1 to four of the seeds fall short on the held-out fifth by up to
2.23 times (fitted to seed 0 alone, by up to 5.28 times), and M = 3 leaves 3 / 2.23 = 1.35 times headroom over
that largest held-out shortfall. It also prints, at the values in tests/tolerances.py (--key, default
fake/fp32/det), every computation's largest |a - e| / bound (compare()'s, ratio_at): per output and per op the
largest must-pass and the smallest must-fail ratio, the must-fail computations not caught, the ratios of the
not-detectable and correct-other ones, and why one isclose for every output cannot do (the table "One
isclose"). tests/fp32_candidates_tolerances.md is that output exactly: the command above, about 3 minutes,
redirected to the file (its first line names the command); tests/test_tolerances.py checks the values against
it and says what it cannot detect.

The Tenstorrent bfloat16 model (--tt-bf16, with --tolerances): the same computations and the same rule, as a
bk_tt kernel computes that holds every float32 tensor in bfloat16 (Float16_b) and computes in float32: every
float32 input rounded to bfloat16 by ref/bf16_case.py's round_to_bf16 (bf16_inputs; the labels as they are), both
expected outputs recomputed from those inputs by ref/bf16_case.py's reference_outputs (as the harness's derived
case holds them), every computation in float32 on the rounded inputs, and each of its outputs rounded to bfloat16
once (bf16_outputs). The tags are FP32's; a must-fail computation that the bfloat16 values do not catch is listed
(tests/test_tolerances.py, UNCAUGHT), not tagged anew. `python -m tests.fp32_candidates --tt-bf16 --tolerances
--seed 0 --seed 1 --seed 2 --seed 3 --seed 4` (3 to 4 minutes) derives tests/tolerances.py's TT_BF16 at its key
(TT_BF16_KEY), and its output is tests/tt_bf16_candidates_tolerances.md exactly. The model leaves out the math
fidelity, the SFPU's approximations, 16-bit accumulation and TF32 operands (tests/tolerances.py, TT_BF16).

Registered formats (--formats; judge_case's formats, registered_uncaught). bk_tt judges each output of a variant with
the table of the output's own registered format (tests/tolerances.py, tt_precision: Float32 under tt/fp32/det,
Float16_b under tt/bf16/det), so what a variant's limits do not catch depends on its formats: in this model only its
Float16_b inputs are rounded to bfloat16 (the reference recomputed from them, as the harness's derived case does),
only its Float16_b outputs are rounded once, and each output is judged under its format's limit (format_tables, the
variant's overrides included). With every tensor Float16_b it is the model above, and gives its list of uncaught
must-fail computations exactly. `python -m tests.fp32_candidates --formats <format> [--formats <tensor>=<format> ...]
--op <op> --seed 0 ... --seed 4` prints, per op, every must-fail computation's instances caught and ratios per output,
and the ones not caught (verdicts_only: the must-fail computations alone, without the rule's measures); the test
summary prints the same list for every bk_tt kernel a session judged (tests/conftest.py, _tt_uncaught_section).
"""

import argparse
import math
import sys
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, Decimal
from functools import partial, wraps
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ref import fp32_bounds
from ref.bf16_case import (BFLOAT16, Bf16CaseError, op_interface, reference_outputs, round_inputs, round_to_bf16,
                           tensor_formats)
from ref.case_spec import OPS
from ref.dump import BATCH_SUFFIX, DISPATCHED, _as_float64, draw_inputs, run_reference
from ref.dump import environment as dump_environment
from tests import tolerances
from tests.compare import Refs, Tol, compare

F32 = np.float32
EPS_BN = F32(1e-6)      # ChannelBatchNorm's epsilon (10e-7), as a float32 kernel holds it
EPS_ADAM = F32(1e-7)    # Adam's eps
DELTA_CE = F32(1e-7)    # cross_entropy_error's log(y + 1e-7)
# The tagging rule (module docstring): must fail only if at least SEPARATION times the worst must-pass
# computation in both measures, at every seed of RULE_SEEDS and both batch sizes of RULE_BATCHES.
SEPARATION = 10
RULE_SEEDS = (0, 1, 2, 3, 4)
RULE_BATCHES = (100, 128)
# The tolerance rule (module docstring, "Tolerances"): M, the floor u of rtol, and the ops judged against fp64.
TOLERANCE_MARGIN = 3
U32 = 2.0**-24
FP64_JUDGED = ("op03_bn_fwd", "op03_bn_bwd")  # BatchNorm, benign and stress cases (the repository owner's)
TOLERANCE_KEY = ("fake", "fp32", "det")       # the PROVISIONAL key --tolerances reports on by default
TT_BF16_KEY = ("tt", "bf16", "det")           # the PROVISIONAL key --tt-bf16 --tolerances reports on by default


# ---------------------------------------------------------------------------------------------------
# Summation orders, in float32.


def seq_sum(terms, axis=0, chunk=4096):
    """Sum along axis in index order: ((t0 + t1) + t2) + ... (np.add.accumulate, chunk by chunk)."""
    t = np.moveaxis(terms, axis, 0)
    total = np.zeros(t.shape[1:], dtype=t.dtype)
    for start in range(0, t.shape[0], chunk):
        total = np.add.accumulate(np.concatenate([total[None], t[start:start + chunk]]), axis=0)[-1]
    return total


def pw_sum(terms, axis=0):
    """Sum along axis as a balanced binary tree: neighbours added level by level (an odd last term is
    carried to the next level)."""
    t = np.moveaxis(terms, axis, 0)
    while t.shape[0] > 1:
        if t.shape[0] % 2:
            t = np.concatenate([t[0:-1:2] + t[1::2], t[-1:]])
        else:
            t = t[0::2] + t[1::2]
    return t[0]


def _matmul(a, b, order):
    """a (M, K) @ b (K, N) in float32: BLAS, or each product rounded and summed over k sequentially or
    pairwise (no BLAS)."""
    if order == "blas":
        return np.dot(a, b)
    m, k = a.shape
    n = b.shape[1]
    if order == "sequential":
        chunk = max(1, (1 << 22) // (m * n))
        total = np.zeros((m, n), dtype=F32)
        for start in range(0, k, chunk):
            products = a[:, start:start + chunk, None] * b[None, start:start + chunk, :]
            total = np.add.accumulate(np.concatenate([total[:, None, :], products], axis=1), axis=1)[:, -1, :]
        return total
    out = np.empty((m, n), dtype=F32)
    for j in range(n):
        out[:, j] = pw_sum(a * b[:, j], axis=1)
    return out


def _rows(a):
    """(N, C, H, W) -> (N*H*W, C), C order: one column per channel."""
    return np.ascontiguousarray(a.transpose(0, 2, 3, 1).reshape(-1, a.shape[1]))


def _nchw(rows, shape):
    n, c, h, w = shape
    return np.ascontiguousarray(rows.reshape(n, h, w, c).transpose(0, 3, 1, 2))


# ---------------------------------------------------------------------------------------------------
# Candidates.


@dataclass(frozen=True)
class Candidate:
    """One float32 computation of an op.

    role: "must pass", "correct, other" (correct, not required), or "wrong". For a wrong one, fails: the
    case labels (case name without _b<B>; "*" for all) where a tolerance must reject it, and
    undetectable: why it is not expected to be rejected in the other cases. bounded: a correct one whose
    error ref/fp32_bounds.py's model covers (tested against that bound).
    """

    name: str
    compute: object
    role: str
    note: str
    fails: tuple = ()
    undetectable: str = ""
    bounded: bool = False

    def must_fail(self, label):
        return self.role == "wrong" and ("*" in self.fails or label in self.fails)


def _pass(name, compute, note, bounded=True):
    return Candidate(name, compute, "must pass", note, bounded=bounded)


def _other(name, compute, note):
    return Candidate(name, compute, "correct, other", note)


def _wrong(name, compute, note, fails=("*",), undetectable=""):
    return Candidate(name, compute, "wrong", note, tuple(fails), undetectable)


# op00_saxpy -----------------------------------------------------------------------------------------


def _saxpy(inp, params, a=None, sign=1, swap=False, fused=False, unwritten=False):
    x, y = inp["x"], inp["y"]
    if swap:
        x, y = y, x
    a = F32(params["a"]) if a is None else a
    if unwritten:
        return {"y": y.copy()}
    if fused:
        return {"y": (np.float64(a) * x.astype(np.float64) + y.astype(np.float64)).astype(F32)}
    return {"y": y + F32(sign) * (a * x)}


SAXPY = (
    _pass("a*x + y", _saxpy, "two roundings: the product, then the sum"),
    _pass("fused multiply-add", partial(_saxpy, fused=True),
          "a*x + y rounded once (computed exactly in float64, then rounded), as CUDA contracts it"),
    _wrong("sign flipped", partial(_saxpy, sign=-1), "y - a*x"),
    _wrong("x and y swapped", partial(_saxpy, swap=True), "a*y + x"),
    _wrong("a read as an integer", partial(_saxpy, a=F32(2)), "a = 2 instead of 2.5"),
    _wrong("a rounded to bfloat16", lambda inp, p: _saxpy(inp, p, a=round_to_bf16(F32(p["a"]))), "a in bfloat16",
           fails=(), undetectable="a = 2.5 is exact in bfloat16 (and float16), so rounding it changes nothing"),
    _wrong("y not written", partial(_saxpy, unwritten=True), "the in-place output keeps the input y"),
)


# op01_relu_fwd, op01_relu_bwd -------------------------------------------------------------------------


RELU_FWD = (
    _pass("x where x > 0, else 0", lambda inp, p: {"out": np.where(inp["x"] > 0, inp["x"], F32(0))}, "a select"),
    _wrong("mask x < 0", lambda inp, p: {"out": np.where(inp["x"] < 0, F32(0), inp["x"])},
           "keeps x where x >= 0", fails=(),
           undetectable="the same output: x = 0 gives 0 either way (the difference shows only in the backward pass)"),
)

RELU_BWD = (
    _pass("dout where x > 0, else 0", lambda inp, p: {"dx": np.where(inp["x"] > 0, inp["dout"], F32(0))},
          "the mask x <= 0 of the book, as a select"),
    _pass("mask from the forward output", lambda inp, p: {"dx": np.where(np.maximum(inp["x"], F32(0)) > 0,
                                                                         inp["dout"], F32(0))},
          "dout where relu(x) > 0: the same mask"),
    _wrong("mask x < 0", lambda inp, p: {"dx": np.where(inp["x"] < 0, F32(0), inp["dout"])},
           "passes the gradient at x = 0"),
    _wrong("mask from dout", lambda inp, p: {"dx": np.where(inp["dout"] > 0, inp["dout"], F32(0))},
           "dout where dout > 0, as if ReLU were applied to the gradient"),
)


# op01_adam ------------------------------------------------------------------------------------------


def _adam(inp, params, eps=EPS_ADAM, eps_inside=False, c1=None, c2=None, lr_t=None, textbook=False,
          old_m=False, old_v=False, form="book"):
    p, g, m, v = (inp[name] for name in ("p", "g", "m", "v"))
    c1 = F32(params["one_minus_beta1"]) if c1 is None else c1
    c2 = F32(params["one_minus_beta2"]) if c2 is None else c2
    lr_t = F32(params["lr_t"]) if lr_t is None else lr_t
    if form == "textbook-moments":  # beta * m + (1 - beta) * g with float32 beta
        b1, b2 = F32(params["beta1"]), F32(params["beta2"])
        m_new = b1 * m + c1 * g
        v_new = b2 * v + c2 * (g * g)
    else:
        m_new = m + c1 * (g - m)
        v_new = v + c2 * (g * g - v)
    with np.errstate(divide="ignore", invalid="ignore"):
        if textbook:  # m_hat / (sqrt(v_hat) + eps), bias correction on m and v, eps not rescaled
            m_hat = m_new / (F32(1) - F32(params["beta1"]))
            v_hat = v_new / (F32(1) - F32(params["beta2"]))
            p_new = p - F32(0.001) * m_hat / (np.sqrt(v_hat) + eps)
        else:
            v_used = v if old_v else v_new
            denominator = np.sqrt(v_used + eps) if eps_inside else np.sqrt(v_used) + eps
            p_new = p - lr_t * (m if old_m else m_new) / denominator
    return {"p": p_new, "m": m_new, "v": v_new}


def _lr_t_float32(params):
    """lr_t from lr = 0.001, beta1, beta2 at t = 1, every step in float32."""
    one = F32(1)
    return F32(0.001) * np.sqrt(one - F32(params["beta2"])) / (one - F32(params["beta1"]))


def _lr_t_other_way(params):
    """The float64 lr_t rounded to the float32 on its other side: 1 ulp from the manifest's (nearest)."""
    lr_t64 = 0.001 * math.sqrt(1 - params["beta2"]) / (1 - params["beta1"])
    nearest = F32(lr_t64)
    return np.nextafter(nearest, F32(np.inf) if float(nearest) <= lr_t64 else F32(0))


ADAM = (
    _pass("CONTEXT §4 with the manifest's scalars", _adam,
          "m += c1 (g - m); v += c2 (g g - v); p -= lr_t m / (sqrt(v) + eps), c1, c2, lr_t as given"),
    _pass("textbook moment updates", partial(_adam, form="textbook-moments"),
          "m = beta1 m + c1 g, v = beta2 v + c2 g g with float32 beta: other roundings, same update",
          bounded=False),
    _wrong("eps 0", partial(_adam, eps=F32(0)), "no eps: divides by 0 where v is 0"),
    _wrong("eps 1e-8", partial(_adam, eps=F32(1e-8)), "another eps"),
    _wrong("eps inside the square root", partial(_adam, eps_inside=True), "sqrt(v + eps)"),
    _wrong("1 - beta in float32", lambda inp, p: _adam(inp, p, c1=F32(1) - F32(p["beta1"]),
                                                       c2=F32(1) - F32(p["beta2"])),
           "c1, c2 computed as 1 - float32(beta) instead of the manifest's (3 and 111 ulp away)", fails=(),
           undetectable="c1, c2 differ by 2.2e-7 and 1.3e-5 relative, so m and v move by c (g - m) times that: "
                        "invisible to the scaled measures (0.85 to 2.1 times a correct kernel's error), but "
                        "visible element-wise against the reference's rounding bound (÷ bound of m 1.3 to 2.5 "
                        "in every case, of v up to 45)"),
    _wrong("lr_t computed in float32", lambda inp, p: _adam(inp, p, lr_t=_lr_t_float32(p)),
           "lr_t from lr, beta1, beta2 in float32 instead of the manifest's", fails=(),
           undetectable="lr_t moves by a few float32 ulp, so p moves by about 1e-7 of lr_t |m / sqrt(v)|: "
                        "invisible to the scaled measures (at most a correct kernel's error), but visible "
                        "element-wise against the reference's rounding bound in some cases (÷ bound of p up to "
                        "20)"),
    _wrong("lr_t rounded the other way", lambda inp, p: _adam(inp, p, lr_t=_lr_t_other_way(p)),
           "the float64 lr_t rounded to the float32 on its other side", fails=(),
           undetectable="at most 1 ulp of lr_t: p moves by about 6e-8 lr_t |m / sqrt(v)|, within p's rounding "
                        "even element-wise (÷ bound at most 1)"),
    _wrong("no bias correction", lambda inp, p: _adam(inp, p, lr_t=F32(0.001)), "lr instead of lr_t"),
    _wrong("textbook bias correction", partial(_adam, textbook=True),
           "lr m_hat / (sqrt(v_hat) + eps): eps not scaled as in the book's folded lr_t"),
    _wrong("p updated with the old m", partial(_adam, old_m=True), "uses m before its update"),
    _wrong("p updated with the old v", partial(_adam, old_v=True), "the denominator uses v before its update",
           fails=("W2",),
           undetectable="not reliably separated outside W2: the denominator moves by the step's change of "
                        "sqrt(v), c2 |g g - v| / (2 v) relative, and over seeds 0 to 4 the smallest × pass in "
                        "the other cases is 1.8 to 6.8 normwise and 3.2 to 17 elementwise"),
)


# op02_softmax_ce ------------------------------------------------------------------------------------


def _softmax_ce(inp, params, sums=seq_sum, shift="row", delta=DELTA_CE, loss_mean=True, dx_mean=True):
    x, t = inp["x"], inp["t"].astype(np.int64)
    batch = x.shape[0]
    rows = np.arange(batch)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if shift == "row":
            xs = x - x.max(axis=1, keepdims=True)
        elif shift == "global":
            xs = x - x.max()
        else:
            xs = x
        e = np.exp(xs)
        y = e / sums(e, axis=1)[:, None]
        logs = np.log(y[rows, t] + delta) if delta else np.log(y[rows, t])
        total = sums(logs)
        loss = -(total / F32(batch) if loss_mean else total)
    dx = y.copy()
    dx[rows, t] -= F32(1)
    return {"loss": np.reshape(loss, (1,)).astype(F32), "dx": dx / F32(batch) if dx_mean else dx}


SOFTMAX_CE = (
    _pass("row max, sequential sums", _softmax_ce, "exp(x - row max), row sums and the batch sum in order"),
    _pass("row max, pairwise sums", partial(_softmax_ce, sums=pw_sum), "the same with pairwise sums"),
    _wrong("no row-max subtraction", partial(_softmax_ce, shift="none"), "exp(x): overflows or underflows"),
    _wrong("one global maximum", partial(_softmax_ce, shift="global"), "exp(x - max of the whole batch)"),
    _wrong("loss without +1e-7", partial(_softmax_ce, delta=None), "log(y_t) instead of log(y_t + 1e-7)",
           fails=(), undetectable="it moves the loss by mean(1e-7 / y_t), about 1e-6 relative with these "
                                  "logits (y_t about 0.1), a few times a correct float32 loss's rounding (smallest "
                                  "× pass over seeds 0 to 4: 2.9 normwise, 2.8 elementwise); labels on improbable "
                                  "classes (small y_t) would expose it"),
    _wrong("loss summed, not averaged", partial(_softmax_ce, loss_mean=False), "no division by the batch size"),
    _wrong("dx not divided by the batch size", partial(_softmax_ce, dx_mean=False), "y - onehot(t)"),
)


# op03_bn_fwd ----------------------------------------------------------------------------------------


def _bn_forward(inp, params, sums=pw_sum, eps=EPS_BN, variance="two-pass", scope="channel", scale=True,
                center=True, var_plus_eps=False):
    """Channel BatchNorm forward in float32; the keyword arguments select the variants."""
    x, gamma, beta = inp["x"], inp["gamma"], inp["beta"]
    X = _rows(x)
    n = X.shape[0]
    if scope == "global":
        flat = X.reshape(-1)
        mean = np.full(X.shape[1], sums(flat) / flat.size, dtype=F32)
        var = np.full(X.shape[1], sums(np.square(flat - mean[0])) / flat.size, dtype=F32)
    else:
        mean = sums(X) / n
        if variance == "one-pass":
            var = sums(X * X) / n - mean * mean
        else:
            var = sums(np.square(X - mean)) / (n - 1 if variance == "unbiased" else n)
    if scope == "feature":  # per (c, h, w) over N, as the book's BatchNormalization flattens (N, C*H*W)
        features = x.reshape(x.shape[0], -1)
        f_mean = sums(features) / x.shape[0]
        f_var = sums(np.square(features - f_mean)) / x.shape[0]
        out = (features - f_mean) / np.sqrt(f_var + eps)
        out = gamma[:, None, None] * out.reshape(x.shape) + beta[:, None, None]
        mean = f_mean.reshape(x.shape[1:]).mean(axis=(1, 2), dtype=F32)
        var = f_var.reshape(x.shape[1:]).mean(axis=(1, 2), dtype=F32)
        return {"out": out, "mean": mean, "var": var}
    with np.errstate(invalid="ignore"):
        std = np.sqrt(var + eps)
    xn = ((X - mean) if center else X) / std
    out = (gamma * xn if scale else xn) + beta
    return {"out": _nchw(out, x.shape), "mean": mean, "var": var + eps if var_plus_eps else var}


def _bn_welford(inp, params):
    """Welford's update over the rows in order, in float32: mean += d / k, m2 += d (x - mean)."""
    x, gamma, beta = inp["x"], inp["gamma"], inp["beta"]
    X = _rows(x)
    mean = np.zeros(X.shape[1], dtype=F32)
    m2 = np.zeros(X.shape[1], dtype=F32)
    for k in range(X.shape[0]):
        delta = X[k] - mean
        mean = mean + delta / F32(k + 1)
        m2 = m2 + delta * (X[k] - mean)
    var = m2 / X.shape[0]
    out = gamma * ((X - mean) / np.sqrt(var + EPS_BN)) + beta
    return {"out": _nchw(out, x.shape), "mean": mean, "var": var}


_NOT_BENIGN = ("benign: the grid makes the sums exact and the means are small, so mean(x**2) - mean**2 loses "
               "nothing and is exact up to a few roundings")
_EXACT_STATISTICS = ("on these cases the grid (ref/case_spec.py, ChannelGrid) makes the statistics' sums exact in "
                     "any order, so statistics recomputed from x in float32 are the given ones exactly and the "
                     "cases cannot catch recomputation; with ordinary inputs dbeta (the sum of dout) does not use "
                     "the statistics and cannot change, ")
_RECOMPUTED_SEQUENTIAL = (_EXACT_STATISTICS + "dx of a kernel that recomputes them with sequential float32 sums "
                          "would stand out, and dgamma would not be reliably separated from a correct kernel's, but "
                          "no case has such inputs")
_RECOMPUTED_PAIRWISE = (_EXACT_STATISTICS + "and a recomputation with pairwise float32 sums is close enough to the "
                        "given statistics that neither dx nor dgamma would stand out from a correct kernel's either: "
                        "it would not be detectable even on ordinary inputs")

BN_FWD = (
    _pass("two-pass, sequential sums", partial(_bn_forward, sums=seq_sum),
          "mean, then mean((x - mean)**2), each a sum over the rows in order"),
    _pass("two-pass, pairwise sums", _bn_forward, "the same with pairwise sums"),
    _other("Welford, sequential", _bn_welford,
           "running mean and sum of squares, updated row by row (divides by k at every step)"),
    _wrong("unbiased variance", partial(_bn_forward, variance="unbiased"), "sum of squares / (n - 1)"),
    _wrong("epsilon 1e-5", partial(_bn_forward, eps=F32(1e-5)), "sqrt(var + 1e-5)"),
    _wrong("epsilon 0", partial(_bn_forward, eps=F32(0)), "sqrt(var)"),
    _wrong("var output after epsilon", partial(_bn_forward, var_plus_eps=True), "outputs var + 1e-6", fails=(),
           undetectable="var spans 4e-6 to 16 over the channels (benign; 0.06 to 4 in stress): adding 1e-6 is "
                        "below any tolerance scaled to the output (normwise and elementwise measures alike), "
                        "although it is 25 % of the smallest variances; out is right"),
    _wrong("one-pass variance, sequential sums", partial(_bn_forward, sums=seq_sum, variance="one-pass"),
           "mean(x**2) - mean**2, sums in order", fails=("stress",), undetectable=_NOT_BENIGN),
    _wrong("one-pass variance, pairwise sums", partial(_bn_forward, variance="one-pass"),
           "mean(x**2) - mean**2, pairwise sums", fails=("stress",), undetectable=_NOT_BENIGN),
    _wrong("statistics over all channels", partial(_bn_forward, scope="global"), "one mean and variance"),
    _wrong("per-feature statistics over N", partial(_bn_forward, scope="feature"),
           "the book's BatchNormalization: each (c, h, w) normalized over the batch alone"),
    _wrong("gamma left out", partial(_bn_forward, scale=False), "xn + beta"),
    _wrong("mean not subtracted", partial(_bn_forward, center=False), "x / std instead of (x - mean) / std"),
)


# op03_bn_bwd ----------------------------------------------------------------------------------------


def _bn_backward(inp, params, sums=pw_sum, eps=EPS_BN, stats="given", terms="all", dgamma_from="xn",
                 averaged=False):
    """Channel BatchNorm backward in float32 with the given statistics (or recomputed ones):
    dx = gamma / std (dout - mean(dout) - (xc - mean(xc)) mean(dout xc) / std**2), the book's gradient
    written in closed form (with given statistics mean(xc) need not be 0)."""
    x, gamma, dout = inp["x"], inp["gamma"], inp["dout"]
    X, D = _rows(x), _rows(dout)
    n = X.shape[0]
    if stats == "given":
        mean, var = inp["mean"], inp["var"]
    else:
        mean = sums(X) / n
        var = sums(np.square(X - mean)) / n
    xc = X - mean
    std = np.sqrt(var + eps)
    xn = xc / std
    dbeta = sums(D)
    dgamma = sums((xn if dgamma_from == "xn" else xc) * D)
    mean_d = dbeta / n
    mean_xc = sums(xc) / n
    mean_dxc = sums(D * xc) / n
    if terms == "all":
        inner = D - mean_d - (xc - mean_xc) * (mean_dxc / (std * std))
    elif terms == "no mean":
        inner = D - xc * (mean_dxc / (std * std))
    elif terms == "no variance":
        inner = D - mean_d
    else:  # statistics treated as constants
        inner = D
    dx = (gamma / std) * inner
    if averaged:
        dbeta, dgamma = dbeta / n, dgamma / n
    return {"dx": _nchw(dx, x.shape), "dgamma": dgamma, "dbeta": dbeta}


BN_BWD = (
    _pass("given statistics, sequential sums", partial(_bn_backward, sums=seq_sum),
          "the closed form with the inputs mean and var, sums over the rows in order"),
    _pass("given statistics, pairwise sums", _bn_backward, "the same with pairwise sums"),
    _wrong("epsilon 1e-5", partial(_bn_backward, eps=F32(1e-5)), "std = sqrt(var + 1e-5)",
           fails=("benign",), undetectable="stress: not reliably separated: its smallest variance is 0.06, "
                                          "where epsilon 1e-5 changes std by 7e-5 relative, close to a correct "
                                          "kernel's rounding of dbeta and dgamma (sequential sums); over seeds "
                                          "0 to 4 the smallest × pass is 9.2 normwise and 5.1 elementwise"),
    _wrong("statistics recomputed, sequential sums", partial(_bn_backward, sums=seq_sum, stats="recomputed"),
           "ignores the inputs mean and var and computes them from x (two-pass, sums in order)", fails=(),
           undetectable=_RECOMPUTED_SEQUENTIAL),
    _wrong("statistics recomputed, pairwise sums", partial(_bn_backward, stats="recomputed"),
           "the same with pairwise sums", fails=(),
           undetectable=_RECOMPUTED_PAIRWISE),
    _wrong("mean term dropped", partial(_bn_backward, terms="no mean"), "dx without the mean(dout) path"),
    _wrong("variance term dropped", partial(_bn_backward, terms="no variance"), "dx without the variance path"),
    _wrong("statistics treated as constants", partial(_bn_backward, terms="none"),
           "dx = gamma / std dout, the inference-mode gradient"),
    _wrong("dgamma from xc", partial(_bn_backward, dgamma_from="xc"), "sum(dout (x - mean)), not divided by std"),
    _wrong("dgamma and dbeta averaged", partial(_bn_backward, averaged=True), "means over the rows, not sums"),
)


# op03_bias_grad -------------------------------------------------------------------------------------


BIAS_GRAD = (
    _pass("sequential sum over the rows", lambda inp, p: {"db": seq_sum(inp["dout"])}, "in row order"),
    _pass("pairwise sum over the rows", lambda inp, p: {"db": pw_sum(inp["dout"])}, "a balanced tree"),
    _wrong("mean instead of sum", lambda inp, p: {"db": pw_sum(inp["dout"]) / F32(inp["dout"].shape[0])},
           "divides by the number of rows"),
    _wrong("other layout", lambda inp, p: {"db": pw_sum(inp["dout"].reshape(inp["dout"].shape[1], -1), axis=1)},
           "reads the (rows, F) buffer as (F, rows) and sums its rows"),
)


# op04_gemm_tn, op04_gemm_nt, int_gemm_nn ------------------------------------------------------------


def _gemm(op, order="blas", fault=None):
    """c of the op (tn: a.T @ b, nt: a @ b.T, nn: a @ b) in float32; fault selects a mistake."""

    def compute(inp, params):
        a, b = inp["a"], inp["b"]
        if op == "tn":
            left, right = a.T, b
            if fault == "flag":  # a's (K, M) buffer read as (M, K)
                left = a.reshape(a.shape[1], a.shape[0])
        elif op == "nt":
            left, right = a, b.T
            if fault == "flag":  # b's (N, K) buffer read as (K, N)
                right = b.reshape(b.shape[1], b.shape[0])
        else:
            left, right = a, b
            if fault == "flag":  # b's (K, N) buffer read as (N, K), transposed
                right = b.reshape(b.shape[1], b.shape[0]).T
        if fault == "last k":
            left, right = left[:, :-1], right[:-1]
        c = _matmul(np.ascontiguousarray(left), np.ascontiguousarray(right), order)
        if fault == "transposed c":  # the (M, N) result written as (N, M)
            c = np.ascontiguousarray(c.T).reshape(c.shape)
        return {"c": c}

    return compute


def _gemm_candidates(op, flag_note):
    return (
        _pass("BLAS", _gemm(op), "np.dot in float32 (blocked, maybe fused multiply-add)"),
        _pass("sequential over k", _gemm(op, "sequential"), "each product rounded, summed in k order"),
        _pass("pairwise over k", _gemm(op, "pairwise"), "each product rounded, summed as a tree"),
        _wrong("transpose flag missed", _gemm(op, fault="flag"), flag_note),
        _wrong("c written transposed", _gemm(op, fault="transposed c"), "the (M, N) result stored as (N, M)"),
        _wrong("last k skipped", _gemm(op, fault="last k"), "the sum stops at K - 1 (a boundary off by one)"),
    )


GEMM_TN = _gemm_candidates("tn", "a's (K, M) buffer read as (M, K), not transposed")
GEMM_NT = _gemm_candidates("nt", "b's (N, K) buffer read as (K, N), not transposed")
GEMM_NN = _gemm_candidates("nn", "b's (K, N) buffer read as (N, K) and transposed")


# op05_im2col, op05_col2im ---------------------------------------------------------------------------


def _windows(x, p):
    """x (N, C, H, W) -> (N, C, oh, ow, fh, fw): every window, from a padded view."""
    fh, fw, stride, pad = p["filter_h"], p["filter_w"], p["stride"], p["pad"]
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    view = np.lib.stride_tricks.sliding_window_view(padded, (fh, fw), axis=(2, 3))
    return view[:, :, ::stride, ::stride]


def _im2col(order):
    def compute(inp, p):
        w = _windows(inp["x"], p)  # (N, C, oh, ow, fh, fw)
        axes = {"right": (0, 2, 3, 1, 4, 5), "channel last": (0, 2, 3, 4, 5, 1),
                "window transposed": (0, 2, 3, 1, 5, 4), "positions transposed": (0, 3, 2, 1, 4, 5)}[order]
        cols = w.transpose(axes)
        return {"col": np.ascontiguousarray(cols).reshape(cols.shape[0] * cols.shape[1] * cols.shape[2], -1)}
    return compute


IM2COL = (
    _pass("gather from a window view", _im2col("right"), "rows (n, oh, ow), columns (c, filter row, filter column)"),
    _wrong("column order (filter row, filter column, channel)", _im2col("channel last"), "channel last",
           fails=(), undetectable="Conv1's input has one channel, so both column orders are the same"),
    _wrong("window transposed", _im2col("window transposed"), "columns (c, filter column, filter row)"),
    _wrong("positions transposed", _im2col("positions transposed"), "rows (n, ow, oh)"),
)


def _col2im(order="book", overwrite=False, transposed=False):
    def compute(inp, p):
        fh, fw, stride, pad = p["filter_h"], p["filter_w"], p["stride"], p["pad"]
        n, c, h, w = p["_dx_shape"]
        oh, ow = (h + 2 * pad - fh) // stride + 1, (w + 2 * pad - fw) // stride + 1
        cols = inp["dcol"].reshape(n, oh, ow, c, fh, fw)
        if transposed:  # columns read as (c, filter column, filter row)
            cols = cols.reshape(n, oh, ow, c, fw, fh).transpose(0, 1, 2, 3, 5, 4)
        img = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=F32)
        offsets = [(i, j) for i in range(fh) for j in range(fw)]
        for i, j in (offsets if order == "book" else offsets[::-1]):
            target = (slice(None), slice(None), slice(i, i + stride * oh, stride), slice(j, j + stride * ow, stride))
            values = cols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
            if overwrite:
                img[target] = values
            else:
                img[target] += values
        return {"dx": np.ascontiguousarray(img[:, :, pad:pad + h, pad:pad + w])}
    return compute


COL2IM = (
    _pass("scatter-add, offsets in order", _col2im(), "adds each window back, filter offsets row by row"),
    _pass("scatter-add, offsets reversed", _col2im("reversed"), "the same, last offset first"),
    _wrong("overwrite instead of add", _col2im(overwrite=True), "img[window] = values, so overlaps keep the last",
           fails=("conv1",), undetectable="pool1: 2 x 2 windows at stride 2 do not overlap, so every pixel gets "
                                          "one value either way"),
    _wrong("window transposed", _col2im(transposed=True), "columns read as (c, filter column, filter row)"),
)


# int_maxpool_fwd, int_maxpool_bwd, int_bias_add -----------------------------------------------------


def _pool_windows(x, p):
    """x (N, C, H, W) -> (N, C, oh, ow, ph * pw) for non-overlapping windows that tile H and W."""
    ph, pw = p["pool_h"], p["pool_w"]
    n, c, h, w = x.shape
    return x.reshape(n, c, h // ph, ph, w // pw, pw).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // ph, w // pw,
                                                                                         ph * pw)


def _maxpool_fwd(swapped=False):
    def compute(inp, p):
        out = _pool_windows(inp["x"], p).max(axis=-1)
        return {"out": np.ascontiguousarray(out.transpose(0, 1, 3, 2)) if swapped else out}
    return compute


def _maxpool_bwd(rule):
    def compute(inp, p):
        x, dout = inp["x"], inp["dout"]
        ph, pw = p["pool_h"], p["pool_w"]
        windows = _pool_windows(x, p)
        at_max = windows == windows.max(axis=-1, keepdims=True)
        size = ph * pw
        if rule == "split":
            share = at_max / at_max.sum(axis=-1, keepdims=True).astype(F32)
        elif rule == "last":
            share = np.eye(size, dtype=F32)[size - 1 - np.argmax(at_max[..., ::-1], axis=-1)]
        elif rule == "column-major":
            order = np.arange(size).reshape(ph, pw).T.ravel()
            share = np.eye(size, dtype=F32)[order[np.argmax(at_max[..., order], axis=-1)]]
        else:
            share = np.eye(size, dtype=F32)[np.argmax(at_max, axis=-1)]
        grads = (share * dout[..., None]).astype(F32)  # (N, C, oh, ow, ph * pw)
        n, c, oh, ow, _ = grads.shape
        return {"dx": grads.reshape(n, c, oh, ow, ph, pw).transpose(0, 1, 2, 4, 3, 5).reshape(x.shape)}
    return compute


MAXPOOL_FWD = (
    _pass("max over each window", _maxpool_fwd(), "windows in row-major order"),
    _wrong("output rows and columns swapped", _maxpool_fwd(swapped=True), "out[i, j] = max of window (j, i)"),
)

MAXPOOL_BWD = (
    _pass("to the first maximum", _maxpool_bwd("first"), "row-major window order, as np.argmax"),
    _wrong("split among tied maxima", _maxpool_bwd("split"), "dout / (number of maxima) to each"),
    _wrong("to the last maximum", _maxpool_bwd("last"), "the last of the tied maxima"),
    _wrong("first maximum in column-major order", _maxpool_bwd("column-major"), "windows scanned by columns"),
)

BIAS_ADD = (
    _pass("x + b per row", lambda inp, p: {"out": inp["x"] + inp["b"]}, "one rounding"),
    _wrong("other layout", lambda inp, p: {"out": (inp["x"].reshape(inp["b"].size, -1) + inp["b"][:, None])
                                           .reshape(inp["x"].shape)},
           "reads the (rows, F) buffer as (F, rows) and adds b along it"),
)


CANDIDATES = {
    "op00_saxpy": SAXPY,
    "op01_relu_fwd": RELU_FWD,
    "op01_relu_bwd": RELU_BWD,
    "op01_adam": ADAM,
    "op02_softmax_ce": SOFTMAX_CE,
    "op03_bn_fwd": BN_FWD,
    "op03_bn_bwd": BN_BWD,
    "op03_bias_grad": BIAS_GRAD,
    "op04_gemm_tn": GEMM_TN,
    "op04_gemm_nt": GEMM_NT,
    "op05_im2col": IM2COL,
    "op05_col2im": COL2IM,
    "int_gemm_nn": GEMM_NN,
    "int_maxpool_fwd": MAXPOOL_FWD,
    "int_maxpool_bwd": MAXPOOL_BWD,
    "int_bias_add": BIAS_ADD,
}


def run(op, candidate, case, inputs):
    """candidate's outputs on the case's stored inputs (read-only), checked: names, float32, shapes."""
    params = dict(case.params)
    if op == "op05_col2im":
        params["_dx_shape"] = case.expected["dx"]  # the image shape, which the op's output has
    outputs = candidate.compute(inputs, params)
    if list(outputs) != list(case.expected):
        raise ValueError(f"{op} {candidate.name}: outputs {list(outputs)}, expected {list(case.expected)}")
    for name, shape in case.expected.items():
        array = outputs[name]
        if array.dtype != F32 or array.shape != tuple(shape):
            raise ValueError(f"{op} {candidate.name} {name}: {array.dtype} {array.shape}, expected float32 {shape}")
    return outputs


# ---------------------------------------------------------------------------------------------------
# Measures.


def normwise(result, expected):
    if not np.isfinite(result).all():
        return math.inf
    return float(np.max(np.abs(result.astype(np.float64) - expected)) / np.max(np.abs(expected)))


def elementwise(result, expected):
    if not np.isfinite(result).all():
        return math.inf
    scale = math.sqrt(float(np.mean(np.square(expected))))
    return float(np.max(np.abs(result.astype(np.float64) - expected) / (scale + np.abs(expected))))


def over_bound(result, expected, bound):
    if not np.isfinite(result).all():
        return math.inf
    if isinstance(bound, str):  # EXACT
        return 0.0 if np.array_equal(result, expected.astype(F32)) else math.inf
    delta = np.abs(result.astype(np.float64) - expected)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(delta == 0, 0.0, delta / bound)
    return float(np.max(ratio))


@dataclass
class Row:
    candidate: Candidate
    expected: str               # "must pass", "correct, other", "must fail", "not detectable"
    normwise: float
    elementwise: float
    output: str                 # the output with the largest elementwise measure
    over_bound: float
    over_bound_by_output: dict = field(default_factory=dict)  # {output: its ÷ bound}


@dataclass
class Measured:
    op: str
    case: str
    seed: int
    rows: list = field(default_factory=list)

    @property
    def label(self):
        return label_of(self.case)

    def group(self, expected):
        return [row for row in self.rows if row.expected == expected]

    def summary(self, measure):
        """(worst must-pass row, best must-fail row, ratio) in measure ("normwise" or "elementwise")."""
        passing, failing = self.group("must pass"), self.group("must fail")
        worst = max(passing, key=lambda row: getattr(row, measure)) if passing else None
        best = min(failing, key=lambda row: getattr(row, measure)) if failing else None
        if worst is None or best is None:
            return worst, best, math.nan
        low, high = getattr(worst, measure), getattr(best, measure)
        return worst, best, (high / low if low else math.inf)


def label_of(case_name):
    match = BATCH_SUFFIX.fullmatch(case_name)
    return case_name[:case_name.rindex("_b")] if match else case_name


def measure_case(op, case, seed):
    """Measured for every candidate of op on case at seed: the inputs as ref/dump.py draws them, the fp64
    expected outputs as it computes them (the dumped files at this seed), BLAS on one thread."""
    with threadpool_limits(limits=1, user_api="blas"):
        inputs = draw_inputs(seed, op, case)
        raised = _as_float64(inputs)
        expected = run_reference(op, case, raised, np.dtype("<f8"), "fp64")
        bounds = fp32_bounds.bounds(op, raised, case.params, expected)
        measured = Measured(op, case.name, seed)
        label = label_of(case.name)
        for candidate in CANDIDATES[op]:
            with np.errstate(all="ignore"):
                outputs = run(op, candidate, case, inputs)
            per_output = {name: (normwise(outputs[name], expected[name]), elementwise(outputs[name], expected[name]),
                                 over_bound(outputs[name], expected[name], bounds[name])) for name in outputs}
            output = max(per_output, key=lambda name: per_output[name][1])
            if candidate.role != "wrong":
                expectation = candidate.role
            else:
                expectation = "must fail" if candidate.must_fail(label) else "not detectable"
            measured.rows.append(Row(candidate, expectation, max(v[0] for v in per_output.values()),
                                     max(v[1] for v in per_output.values()), output,
                                     max(v[2] for v in per_output.values()),
                                     {name: v[2] for name, v in per_output.items()}))
    return measured


def measure(ops, batches, seeds):
    """[Measured] for every case of ops at the batch sizes and seeds (cases without _b<B> once per seed)."""
    results = []
    for seed in seeds:
        for op in ops:
            seen = set()
            for batch in batches:
                for case in OPS[op].cases(batch):
                    if case.name not in seen:
                        seen.add(case.name)
                        results.append(measure_case(op, case, seed))
    return results


# ---------------------------------------------------------------------------------------------------
# Command line.


def _g(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if value == math.inf:
        return "inf"
    return "0" if value == 0 else f"{value:.3g}" if value >= 0.01 else f"{value:.2e}"


def separation(measured, row, measure):
    """row's value over the case's worst must-pass value in measure ("× pass"); inf when every must-pass
    computation is exact and row is not, 0 when both are exact, nan without a must-pass computation."""
    worst = measured.summary(measure)[0]
    low = getattr(worst, measure) if worst else math.nan
    value = getattr(row, measure)
    return math.nan if math.isnan(low) else (value / low if low else (0.0 if value == 0 else math.inf))


def minima(measured_cases):
    """{(op, case label, wrong candidate): (smallest × pass normwise, smallest × pass elementwise)} over the
    measured cases (all batch sizes and seeds given): what the tagging rule looks at."""
    result = {}
    for measured in measured_cases:
        for row in measured.rows:
            if row.candidate.role != "wrong":
                continue
            key = (measured.op, measured.label, row.candidate.name)
            low = tuple(separation(measured, row, name) for name in ("normwise", "elementwise"))
            result[key] = tuple(min(a, b) for a, b in zip(result.get(key, low), low))
    return result


# ---------------------------------------------------------------------------------------------------
# The environment of the figures: --minima and --tolerances print it; the tests that compare exact pinned figures
# with this machine's require it, and the tests whose expectations were measured here note it when they fail.

ENVIRONMENT_LINE = "Measured in (the fields of ref/dump.py's environment record that can change these figures):"
BLAS_FIELDS = ("internal_api", "prefix", "version", "architecture")  # not threading_layer: one thread
# Printed as a record, not compared: a Python patch release cannot change these float32 figures. Every other field
# is compared, the NumPy version included: NumPy's exp and log code can change between releases, so a NumPy
# version that differs from the pinned one skips the exact-figure tests by design.
NOT_COMPARED = ("python",)


def environment_fields(record=None):
    """{field: text} of an environment record (ref/dump.py's environment(), as cases/environment.json holds it):
    the Python version (a record, NOT_COMPARED) and the fields that can change the float32 figures: the NumPy
    version; NumPy's exp and log dispatch targets, float32 (the candidates' and the fp32 file's exp and log) and
    float64 (the fp64 file's); and each BLAS library's name, version and kernel (architecture: OpenBLAS picks
    its kernel by CPU). record None: this process's, read inside the one-thread BLAS limit."""
    if record is None:
        with threadpool_limits(limits=1, user_api="blas"):
            record = dump_environment()
    python = record["python"]
    fields = {"python": f"{python['implementation']} {python['version']}", "numpy": record["numpy"]}
    for name in DISPATCHED:
        for label in ("float32", "float64"):
            fields[f"numpy {name} {label}"] = record["numpy_dispatch"][name][label]
    fields["blas"] = "; ".join(" ".join(str(library[key]) for key in BLAS_FIELDS) for library in record["blas"])
    return fields


def environment_lines(fields):
    """The header block --minima and --tolerances print after their command line."""
    return [ENVIRONMENT_LINE] + [f"- {name}: {value}" for name, value in fields.items()]


def pinned_environment(path):
    """{field: text} that a file written by --minima or --tolerances names under ENVIRONMENT_LINE ({} if none)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if ENVIRONMENT_LINE not in lines:
        return {}
    fields = {}
    for line in lines[lines.index(ENVIRONMENT_LINE) + 1:]:
        if not line.startswith("- "):
            break
        name, value = line[2:].split(": ", 1)
        fields[name] = value
    return fields


WHAT_TO_DO = (
    "Its figures belong to that environment. To check them, either run where the pinned fields hold, with cases "
    "dumped there: on a CPU that has the pinned code paths, OPENBLAS_CORETYPE=<the pinned blas architecture> "
    "selects OpenBLAS's kernel and NPY_DISABLE_CPU_FEATURES=<the dispatch groups above the pinned target> lowers "
    "NumPy's exp and log target (both verified with OpenBLAS 0.3.34 and NumPy 2.5.5: "
    "OPENBLAS_CORETYPE=Sandybridge or Nehalem replaces Haswell, NPY_DISABLE_CPU_FEATURES=X86_V3 gives "
    "baseline(X86_V2); neither can raise a target the CPU lacks, and a forced kernel the CPU lacks ends the "
    "process with SIGILL). Or regenerate both tests/fp32_candidates_minima.md and "
    "tests/fp32_candidates_tolerances.md with their commands (first lines) and review every changed value "
    "(tags, tolerances) before committing.")


REPOSITORY = Path(__file__).resolve().parents[1]


def shown(path):
    """path as the messages below name it: relative to the repository when it lies inside it (as the CI step
    passes it), else as given."""
    try:
        return Path(path).resolve().relative_to(REPOSITORY).as_posix()
    except ValueError:
        return str(path)


def environment_problem(path, cases_record=None):
    """None if the environment the file at path names is this process's and, given cases_record (the dumped
    cases' environment.json), the cases' as well, in every field of environment_fields but NOT_COMPARED; else a
    message naming each differing field with the pinned and the current value, one line each, and what to do."""
    pinned = pinned_environment(path)
    if not pinned:
        return f"{shown(path)} names no environment (no line {ENVIRONMENT_LINE!r}); regenerate it with its command"
    current = {"this process": environment_fields()}
    if cases_record is not None:
        current["the cases (environment.json)"] = environment_fields(cases_record)
    differences = [f"  {name}: pinned {pinned.get(name)!r}, {where} {fields.get(name)!r}"
                   for where, fields in current.items() for name in dict.fromkeys([*pinned, *fields])
                   if name not in NOT_COMPARED and pinned.get(name) != fields.get(name)]
    if not differences:
        return None
    return "\n".join([f"{shown(path)} was measured in another environment:", *differences, WHAT_TO_DO])


def require_pinned_environment(path, cases_record=None):
    """The precondition of the tests that compare exact figures pinned in path with figures computed now (module
    docstring, "Environment"). Returns when this process and, given cases_record, the dumped cases run in the
    environment path names: the test then asserts as strictly as ever. Where they differ, skips the calling test
    with environment_problem's message as the reason (each differing field with its pinned and current value);
    the short summary (-ra) prints it whole. A file that names no environment fails the test: there is nothing to
    compare with, a defect of the file rather than another environment."""
    problem = environment_problem(path, cases_record)
    if problem is None:
        return
    import pytest  # only tests call this
    if not pinned_environment(path):
        pytest.fail(problem, pytrace=False)
    pytest.skip(problem)


ENVIRONMENT_NOTE = ("The expectations of this test were measured in the environment {path} names, and this "
                    "environment differs, so the failure above may be environmental rather than a fault:")


def environment_note(path, cases_record=None):
    """Decorator of a test whose expectations were measured in the environment the file at path names, but which
    runs on any machine: when the test fails (AssertionError) and environment_problem finds a difference, the
    failure message ends with ENVIRONMENT_NOTE and that problem, so the reader is told the failure may be
    environmental; otherwise the test is unchanged. cases_record: None, or a callable giving the dumped cases'
    environment record, called only on a failure. The decorated test has .environment_note = path."""
    def decorate(test):
        @wraps(test)
        def run(*args, **kwargs):
            try:
                return test(*args, **kwargs)
            except AssertionError as error:
                problem = environment_problem(path, cases_record() if cases_record is not None else None)
                if not problem:
                    raise
                note = ENVIRONMENT_NOTE.format(path=shown(path))
                raise AssertionError(f"{error}\n\n{note}\n{problem}") from error

        run.environment_note = path
        return run
    return decorate


# ---------------------------------------------------------------------------------------------------
# Tolerances: the rule that derives tests/tolerances.py's values from the must-pass computations.


def judged_against(op):
    """The expected file a kernel of op is judged against: fp64 for BatchNorm (FP64_JUDGED), else fp32."""
    return "fp64" if op in FP64_JUDGED else "fp32"


def ceil2(value, factor=1):
    """factor * value (>= 0), computed exactly, rounded up to two significant digits, as the float nearest that
    decimal; 0 stays 0."""
    if value == 0:
        return 0.0
    exact = Decimal(value) * factor
    return float(exact.quantize(Decimal(1).scaleb(exact.adjusted() - 1), rounding=ROUND_CEILING))


def dominant_points(result, expected):
    """(|e|, d), d = |result - e| in float64, at the elements that no other element dominates (one with |e| no
    larger and d no smaller), sorted by |e|: for every r >= 0, max (d - r |e|) and, for atol, rtol >= 0,
    max d / (atol + rtol |e|) over them equal those over all elements. result must be finite."""
    e = np.abs(np.asarray(expected, dtype=np.float64)).ravel()
    d = np.abs(result.astype(np.float64).ravel() - np.asarray(expected, dtype=np.float64).ravel())
    order = np.argsort(e, kind="stable")
    e, d = e[order], d[order]
    running = np.maximum.accumulate(d)
    keep = np.concatenate([[True], running[1:] > running[:-1]])
    return e[keep], d[keep]


def atol_needed(points, rtol):
    """F(rtol): the smallest atol >= 0 with d <= atol + rtol |e| at every point of every (|e|, d) in points."""
    return max(0.0, *(float(np.max(d - rtol * e)) for e, d in points))


def points_ratio(points, rtol, atol):
    """max d / (atol + rtol |e|) over the points (x / 0 = inf, 0 / 0 = 0), as compare()'s worst ratio."""
    worst = 0.0
    for e, d in points:
        bound = atol + rtol * e
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(d == 0, 0.0, d / bound)
        worst = max(worst, float(np.max(ratio)))
    return worst


def tolerance_rule(ref, s, a0):
    """The rule's Tol (module docstring, "Tolerances"): EQUAL when every must-pass result equals the fp32 file
    (s = 0), else isclose(ceil2(M max(s, u)), ceil2(M a0)) against ref, with a0 = F(max(s, u))."""
    if s == 0 and ref == "fp32":
        return tolerances.EQUAL
    return Tol(ref=ref, bound=tolerances.isclose(ceil2(max(s, U32), TOLERANCE_MARGIN), ceil2(a0, TOLERANCE_MARGIN)))


def describe(tol):
    """A Tol as the --tolerances report prints it: EQUAL, EXACT, '<ref> isclose(...)', or 'missing'."""
    if tol is None:
        return "missing"
    if tol == tolerances.EQUAL:
        return "EQUAL"
    if tol == tolerances.EXACT:
        return "EXACT"
    return f"{tol.ref} {tol.bound!r}"


def ratio_at(actual, refs, tol):
    """(ratio, ok): compare()'s verdict on actual at tol, and the worst |a - e| / bound (x / 0 = inf,
    0 / 0 = 0; inf if actual is not finite; bitwise: 0 if equal, inf otherwise), taken at compare()'s own
    worst element, so that the report and the tests judge alike."""
    result = compare(actual, refs, tol)
    if result.reason == "nonfinite_actual":
        return math.inf, result.ok
    if result.reason not in ("ok", "tolerance", "bitwise"):
        raise ValueError(f"compare() could not judge: {result}")
    if tol.bound is None:
        return (0.0 if result.ok else math.inf), result.ok
    bound = float(tol.bound(getattr(refs, tol.ref).astype(np.float64), refs)[result.worst_index])
    d = abs(result.worst_actual - result.worst_expected)
    return (0.0 if d == 0 else d / bound if bound else math.inf), result.ok


@dataclass
class OutputJudged:
    """One output of one computation, against the file the rule judges the op by, and at the table's entry."""

    s: float                   # elementwise measure (inf if the result is not finite)
    max_d: tuple               # (max |a - fp32|, max |a - fp64|), inf if not finite
    abs_e: tuple               # (smallest nonzero |e|, largest |e|) of the judged file
    points: tuple | None       # dominant_points (finite must-pass and must-fail results only)
    ratio: float               # ratio_at the table's entry; nan without an entry
    ok: bool | None            # compare()'s verdict at the entry; None without an entry


@dataclass
class Judged:
    """One computation of an op on one case at one seed: {output: OutputJudged}."""

    op: str
    case: str
    seed: int
    candidate: Candidate
    expected: str              # "must pass", "must fail", "not detectable", "correct, other"
    outputs: dict = field(default_factory=dict)

    @property
    def label(self):
        return label_of(self.case)

    @property
    def ratio(self):
        """The largest ratio over the outputs (nan if an entry is missing)."""
        ratios = [o.ratio for o in self.outputs.values()]
        return math.nan if any(math.isnan(r) for r in ratios) else max(ratios)

    @property
    def caught(self):
        """Some output fails compare() at its entry (None if an entry is missing)."""
        verdicts = [o.ok for o in self.outputs.values()]
        return None if None in verdicts else not all(verdicts)

    @property
    def worst_output(self):
        return max(self.outputs, key=lambda name: self.outputs[name].ratio)


def bf16_inputs(inputs):
    """The inputs of the Tenstorrent bfloat16 model (module docstring): every float32 input rounded to bfloat16
    by ref/bf16_case.py's round_to_bf16, the labels (int32) as they are; read-only."""
    return round_inputs(inputs, [name for name, array in inputs.items() if array.dtype == F32])


def bf16_outputs(outputs, names=None):
    """The outputs of the Tenstorrent bfloat16 model: each finite element rounded to bfloat16 once (round_to_bf16);
    a NaN or an infinity stays as it is (compare() fails a result that has one, whatever its value). names: the
    outputs rounded (default every one); the others as they are."""
    rounded = {}
    for name, array in outputs.items():
        if names is None or name in names:
            finite = np.isfinite(array)
            array = array.copy()
            array[finite] = round_to_bf16(array[finite])
        rounded[name] = array
    return rounded


def judge(op, case, seed, inputs, refs, table, bf16=False, verdicts_only=False):
    """[Judged] for every candidate of op on case, from its inputs and {output: Refs}; table: {(op, output): Tol}.
    bf16: the Tenstorrent bfloat16 model, each output rounded to bfloat16 once (True; bf16_outputs; inputs and refs
    are the model's: bf16_inputs, and the reference recomputed from them), or a collection of the output names rounded
    once (a format model: judge_case's formats); False: none. verdicts_only: only the computations tagged must fail
    in the case's label, each output's ratio and verdict alone (s, max_d, abs_e and points not computed: NaN, None)."""
    ref = judged_against(op)
    label = label_of(case.name)
    judged = []
    for candidate in CANDIDATES[op]:
        if candidate.role != "wrong":
            expectation = candidate.role
        else:
            expectation = "must fail" if candidate.must_fail(label) else "not detectable"
        if verdicts_only and expectation != "must fail":
            continue
        with np.errstate(all="ignore"):
            outputs = run(op, candidate, case, inputs)
        if bf16 is True:
            outputs = bf16_outputs(outputs)
        elif bf16:
            outputs = bf16_outputs(outputs, set(bf16))
        one = Judged(op, case.name, seed, candidate, expectation)
        for name, result in outputs.items():
            tol = table.get((op, name))
            if verdicts_only:
                ratio, ok = ratio_at(result, refs[name], tol) if tol is not None else (math.nan, None)
                one.outputs[name] = OutputJudged(math.nan, (math.nan, math.nan), (math.nan, math.nan), None, ratio, ok)
                continue
            e = getattr(refs[name], ref).astype(np.float64)
            finite = bool(np.isfinite(result).all())
            nonzero = np.abs(e[e != 0])
            ratio, ok = ratio_at(result, refs[name], tol) if tol is not None else (math.nan, None)
            one.outputs[name] = OutputJudged(
                s=elementwise(result, e),
                max_d=tuple(float(np.max(np.abs(result.astype(np.float64) - getattr(refs[name], r))))
                            if finite else math.inf for r in ("fp32", "fp64")),
                abs_e=(float(nonzero.min()) if nonzero.size else math.nan, float(np.abs(e).max())),
                points=dominant_points(result, e) if finite and expectation in ("must pass", "must fail") else None,
                ratio=ratio, ok=ok)
        judged.append(one)
    return judged


def judge_case(op, case, seed, table, bf16=False, formats=None, verdicts_only=False):
    """judge() on the case's inputs as ref/dump.py draws them at seed and both runs of the reference (the dumped
    files at this seed), BLAS on one thread. bf16: the Tenstorrent bfloat16 model instead (module docstring): the
    drawn inputs rounded (bf16_inputs) and both runs of the reference recomputed from them by ref/bf16_case.py's
    reference_outputs, the function of the harness's derived cases. formats ({tensor: device format}, every tensor
    of the op): the model of a bk_tt variant with those registered formats (module docstring, "Registered
    formats"): only the Float16_b inputs rounded, the reference recomputed from them, only the Float16_b outputs
    rounded once; table then gives each output the Tol of its own format (format_tables)."""
    with threadpool_limits(limits=1, user_api="blas"):
        inputs = draw_inputs(seed, op, case)
        if formats is not None:
            inputs = round_inputs(inputs, [name for name in case.inputs if formats[name] == BFLOAT16])
            refs = {name: Refs(fp32, fp64) for name, (fp64, fp32) in reference_outputs(op, case, inputs).items()}
            rounded = tuple(name for name in case.expected if formats[name] == BFLOAT16)
            return judge(op, case, seed, inputs, refs, table, bf16=rounded or False, verdicts_only=verdicts_only)
        if bf16:
            inputs = bf16_inputs(inputs)
            refs = {name: Refs(fp32, fp64) for name, (fp64, fp32) in reference_outputs(op, case, inputs).items()}
            return judge(op, case, seed, inputs, refs, table, bf16=True)
        fp64 = run_reference(op, case, _as_float64(inputs), np.dtype("<f8"), "fp64")
        fp32 = run_reference(op, case, inputs, np.dtype("<f4"), "fp32")
        return judge(op, case, seed, inputs, {name: Refs(fp32[name], fp64[name]) for name in case.expected}, table)


def judge_all(ops, batches, seeds, table, bf16=False, formats=None, verdicts_only=False):
    """[Judged] for every case of ops at the batch sizes and seeds (cases without _b<B> once per seed); bf16: the
    Tenstorrent bfloat16 model, formats: a registered-format model, verdicts_only: must-fail verdicts alone
    (judge_case, judge)."""
    results = []
    for seed in seeds:
        for op in ops:
            seen = set()
            for batch in batches:
                for case in OPS[op].cases(batch):
                    if case.name not in seen:
                        seen.add(case.name)
                        results.extend(judge_case(op, case, seed, table, bf16, formats, verdicts_only))
    return results


# ---------------------------------------------------------------------------------------------------
# Registered formats: what a bk_tt variant's limits do not catch.


def op_formats(op, description):
    """{tensor: device format} of every tensor of op for a bk_tt variant's `describe` entry ({key: value}): its
    format and format.<tensor> keys, an int32 tensor Int32 (ref/bf16_case.py, tensor_formats)."""
    return tensor_formats(dict(description), op_interface(op))


def format_tables(op, formats, variant=None, determinism="det"):
    """{(op, output): Tol}: each output's limit for a bk_tt variant with those formats, from the table of the output's
    own format (tests/tolerances.py, tt_precision; the variant's override where it has one: lookup); KeyError where
    a key or entry is missing."""
    return {(op, name): tolerances.lookup("tt", tolerances.tt_precision(formats[name]), determinism, op, name,
                                          variant=variant)
            for name in op_interface(op)["expected"]}


@dataclass(frozen=True)
class Uncaught:
    """A must-fail computation that a variant's limits do not catch in a case label: at the instance not caught with
    the largest ratio, the output of that ratio (closest to its limit), its format and key, and the ratio; and how many
    of its instances (cases of the label, seeds) are not caught."""

    op: str
    label: str
    computation: str
    output: str
    device_format: str
    key: tuple
    ratio: float
    missed: int
    instances: int


def uncaught(judged, formats, determinism="det"):
    """[Uncaught] among judged (judge_all with formats), in the order the computations were judged."""
    found = []
    for (op, label, name), group in _combinations(judged, ("must fail",)).items():
        missed = [j for j in group if j.caught is False]
        if missed:
            worst = max(missed, key=lambda j: j.ratio)
            output = worst.worst_output
            key = ("tt", tolerances.tt_precision(formats[output]), determinism)
            found.append(Uncaught(op, label, name, output, formats[output], key, worst.ratio, len(missed), len(group)))
    return found


FORMATS_MODEL = (
    "Model: a bk_tt variant's registered formats (--formats; tests/fp32_candidates.py, \"Registered formats\"). Only "
    "the Float16_b inputs rounded to bfloat16 (ref/bf16_case.py, round_to_bf16), both expected outputs recomputed from "
    "the inputs (reference_outputs), every must-fail computation in float32, only its Float16_b outputs rounded to "
    "bfloat16 once; each output judged with the table of its own format (Float32: tt/fp32/det, Float16_b: "
    "tt/bf16/det), against the file the op is judged by. A computation is caught in an instance (case, seed) when some "
    "output fails. ratio: |a - e| / limit at compare()'s worst element."
)


def report_registered(op, formats, judged):
    """Markdown: per case label and must-fail computation of op, the instances caught and each output's smallest and
    largest ratio over them; then the computations not caught (uncaught)."""
    outputs = list(op_interface(op)["expected"])
    heads = [f"{name} ({formats[name]}, tt/{tolerances.tt_precision(formats[name])}/det) ratio min .. max"
             for name in outputs]
    shown = ", ".join(f"{name} {value}" for name, value in formats.items())
    lines = [f"## {op}: {shown}", "", "| case label | computation | instances caught | " + " | ".join(heads) + " |",
             "| --- | --- | --- | " + " | ".join("---" for _ in heads) + " |"]
    for (_, label, name), group in _combinations(judged, ("must fail",)).items():
        ratios = [f"{_g(min(j.outputs[o].ratio for j in group))} .. {_g(max(j.outputs[o].ratio for j in group))}"
                  for o in outputs]
        caught = sum(1 for j in group if j.caught)
        lines.append(f"| {label} | {name} | {caught} of {len(group)} | " + " | ".join(ratios) + " |")
    missed = uncaught(judged, formats)
    lines += ["", "Not caught: " + ("none" if not missed else "")]
    for row in missed:
        lines.append(f"- {row.computation} on {row.label}: {row.missed} of {row.instances} instances not caught; "
                     f"largest ratio {_g(row.ratio)} ({row.output}, {row.device_format}, {'/'.join(row.key)})")
    return "\n".join(lines)


def registered_uncaught(op, formats, variant=None, determinism="det", seeds=RULE_SEEDS, batches=RULE_BATCHES):
    """[Uncaught] of a bk_tt variant of op with those registered formats, at its limits (format_tables: the variant's
    overrides included), over the seeds and batch sizes of the pinned measurements (RULE_SEEDS, RULE_BATCHES)."""
    table = format_tables(op, formats, variant, determinism)
    judged = judge_all([op], list(batches), list(seeds), table, formats=formats, verdicts_only=True)
    return uncaught(judged, formats, determinism)


@dataclass
class Derived:
    """The rule applied to one (op, output): its must-pass measurements and the value they give."""

    op: str
    output: str
    ref: str
    s: float
    source: tuple              # (case, seed, computation) of s
    r0: float | None           # None for EQUAL
    a0: float | None
    tol: Tol


def derive(judged, op, output):
    """Derived for (op, output) from the must-pass computations among judged."""
    passing = [j for j in judged if j.op == op and j.expected == "must pass"]
    top = max(passing, key=lambda j: j.outputs[output].s)
    s, ref = top.outputs[output].s, judged_against(op)
    if s == 0 and ref == "fp32":
        return Derived(op, output, ref, s, (top.case, top.seed, top.candidate.name), None, None, tolerances.EQUAL)
    r0 = max(s, U32)
    a0 = atol_needed([j.outputs[output].points for j in passing], r0)
    return Derived(op, output, ref, s, (top.case, top.seed, top.candidate.name), r0, a0, tolerance_rule(ref, s, a0))


def rule_tag(low):
    """The tag the rule gives a wrong candidate in a case label from its minima (normwise, elementwise)."""
    return "must fail" if all(value >= SEPARATION for value in low) else "not detectable"


def report_minima(measured_cases):
    """Markdown: per op, case label and wrong candidate, the minima, the rule's tag and the module's tag."""
    lines = ["| op | case | computation | min × pass normwise | min × pass elementwise | rule | tagged |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    candidates = {(op, c.name): c for op, cs in CANDIDATES.items() for c in cs}
    for (op, label, name), low in minima(measured_cases).items():
        tagged = "must fail" if candidates[(op, name)].must_fail(label) else "not detectable"
        lines.append(f"| {op} | {label} | {name} | {_g(low[0])} | {_g(low[1])} | {rule_tag(low)} | {tagged} |")
    return "\n".join(lines)


def report(measured):
    """Markdown for one case: the table and the summary."""
    lines = [f"### {measured.op} {measured.case} (seed {measured.seed})", "",
             "| computation | expected | normwise | × pass | elementwise | × pass | worst output | ÷ bound |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    def times(row, name):
        return separation(measured, row, name)

    for row in measured.rows:
        if len(row.over_bound_by_output) > 1:
            bound = "; ".join(f"{name} {_g(value)}" for name, value in row.over_bound_by_output.items())
        else:
            bound = _g(row.over_bound)
        lines.append(f"| {row.candidate.name} | {row.expected} | {_g(row.normwise)} | {_g(times(row, 'normwise'))} | "
                     f"{_g(row.elementwise)} | {_g(times(row, 'elementwise'))} | {row.output} | {bound} |")
    lines.append("")
    for measure_name in ("normwise", "elementwise"):
        worst, best, ratio = measured.summary(measure_name)
        worst_text = f"{_g(getattr(worst, measure_name))} ({worst.candidate.name})" if worst else "-"
        best_text = f"{_g(getattr(best, measure_name))} ({best.candidate.name})" if best else "none"
        lines.append(f"- {measure_name}: must pass, worst {worst_text}; must fail, best {best_text}; "
                     f"ratio {_g(ratio)}")
    return "\n".join(lines)


def _exact(value):
    """A measured number as the rule uses it: repr of the float (it reads back exactly), "-" for None."""
    return "-" if value is None else repr(float(value))


def _where(judged):
    return f"{judged.candidate.name}, {judged.case}, seed {judged.seed}"


def _output_rows(judged, table):
    """The "Per output" table: per (op, output) the rule's measurements and value, and the ratios at the table."""
    lines = ["| op | output | ref | abs(e), nonzero min .. max | s | s from (case, seed, computation) | r0 | a0 | "
             "rule | tests/tolerances.py | must-pass max d (fp32 / fp64) | must-pass max ratio | "
             "must-fail caught here | smallest must-fail ratio there (computation, case, seed) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for op, output in _op_outputs(judged):
        rule = derive(judged, op, output)
        passing = [j for j in judged if j.op == op and j.expected == "must pass"]
        failing = [j for j in judged if j.op == op and j.expected == "must fail" and j.worst_output == output
                   and not math.isnan(j.ratio)]
        lows = [j.outputs[output].abs_e[0] for j in passing]
        low = min((value for value in lows if not math.isnan(value)), default=None)
        high = max(j.outputs[output].abs_e[1] for j in passing)
        max_d = [max(j.outputs[output].max_d[i] for j in passing) for i in (0, 1)]
        ratio = max(j.outputs[output].ratio for j in passing) if (op, output) in table else None
        weakest = min(failing, key=lambda j: j.ratio, default=None)
        combos = len({(j.label, j.candidate.name) for j in failing})
        lines.append(f"| {op} | {output} | {rule.ref} | {_g(low)} .. {_g(high)} | {_exact(rule.s)} | "
                     f"{rule.source[0]}, seed {rule.source[1]}, {rule.source[2]} | {_exact(rule.r0)} | "
                     f"{_exact(rule.a0)} | {describe(rule.tol)} | {describe(table.get((op, output)))} | "
                     f"{_g(max_d[0])} / {_g(max_d[1])} | {_g(ratio)} | {combos} | "
                     + (f"{_g(weakest.ratio)} ({_where(weakest)})" if weakest else "-") + " |")
    return lines


def _op_outputs(judged):
    """[(op, output)] in OPS order, outputs in the case's order, for the ops in judged."""
    pairs = {}
    for j in judged:
        for output in j.outputs:
            pairs.setdefault((j.op, output), None)
    return sorted(pairs, key=lambda pair: (list(OPS).index(pair[0]), list(pairs).index(pair)))


def _op_rows(judged):
    lines = ["| op | must-pass max ratio (computation, case, seed) | must-fail min ratio (computation, case, seed) | "
             "must-fail combinations | not caught |", "| --- | --- | --- | --- | --- |"]
    for op in dict.fromkeys(op for op, _ in _op_outputs(judged)):
        passing = [j for j in judged if j.op == op and j.expected == "must pass"]
        failing = [j for j in judged if j.op == op and j.expected == "must fail"]
        worst = max(passing, key=lambda j: j.ratio)
        weakest = min(failing, key=lambda j: j.ratio, default=None)
        missed = {(j.label, j.candidate.name) for j in failing if j.caught is False}
        lines.append(f"| {op} | {_g(worst.ratio)} ({_where(worst)}) | "
                     + (f"{_g(weakest.ratio)} ({_where(weakest)})" if weakest else "none") + " | "
                     f"{len({(j.label, j.candidate.name) for j in failing})} | {len(missed)} |")
    return lines


def _combinations(judged, expected):
    """{(op, case label, computation): [Judged]} of the given expectation, in measured order."""
    groups = {}
    for j in judged:
        if j.expected in expected:
            groups.setdefault((j.op, j.label, j.candidate.name), []).append(j)
    return groups


def _uncaught_rows(judged):
    rows = []
    for (op, label, name), group in _combinations(judged, ("must fail",)).items():
        missed = [j for j in group if j.caught is False]
        if missed:
            worst = max(missed, key=lambda j: j.ratio)
            rows.append(f"| {op} | {label} | {name} | {len(missed)} of {len(group)} | {_g(worst.ratio)} "
                        f"({worst.case}, seed {worst.seed}) |")
    if not rows:
        return ["none"]
    return ["| op | case label | computation | instances not caught | largest ratio among them |",
            "| --- | --- | --- | --- | --- |"] + rows


def _other_rows(judged):
    lines = ["| op | case label | computation | expected | smallest ratio | largest ratio |",
             "| --- | --- | --- | --- | --- | --- |"]
    for (op, label, name), group in _combinations(judged, ("not detectable", "correct, other")).items():
        ratios = [j.ratio for j in group]
        lines.append(f"| {op} | {label} | {name} | {group[0].expected} | {_g(min(ratios))} | {_g(max(ratios))} |")
    return lines


def _fitted(passing, output, ref):
    """(rtol, atol) the rule gives with M = 1 and no rounding up, from passing: (0, 0) for EQUAL."""
    s = max(j.outputs[output].s for j in passing)
    if s == 0 and ref == "fp32":
        return 0.0, 0.0
    r0 = max(s, U32)
    return r0, atol_needed([j.outputs[output].points for j in passing], r0)


def _margin_rows(judged):
    """Largest must-pass ratio on held-out seeds at the values (M = 1) fitted to the other seeds."""
    seeds = sorted({j.seed for j in judged})
    if len(seeds) < 2:
        return ["needs two seeds or more"]
    lines = ["| fitted to seeds | held out | largest must-pass ratio on the held-out seeds (op, output, computation, "
             "case, seed) |", "| --- | --- | --- |"]
    splits = [([s for s in seeds if s != k], [k]) for k in seeds] + [([seeds[0]], seeds[1:])]
    for train, test in splits:
        worst, where = 0.0, "-"
        for op, output in _op_outputs(judged):
            passing = [j for j in judged if j.op == op and j.expected == "must pass"]
            rtol, atol = _fitted([j for j in passing if j.seed in train], output, judged_against(op))
            for j in passing:
                if j.seed in test:
                    ratio = points_ratio([j.outputs[output].points], rtol, atol)
                    if ratio > worst:
                        worst, where = ratio, f"{op}, {output}, {_where(j)}"
        lines.append(f"| {', '.join(map(str, train))} | {', '.join(map(str, test))} | {_g(worst)} ({where}) |")
    return lines


ONE_PAIR_GRID = (0.0,) + tuple(10.0 ** (k / 20) for k in range(-180, 1))  # 0 and 20 points per decade, 1e-9 .. 1


def _one_pair_rows(judged):
    """One isclose(r, atol) for every op and output (each against its own judged file): per r, the smallest atol
    that passes every must-pass result, and the must-fail combinations with an instance it passes."""
    grid = np.array(ONE_PAIR_GRID)
    must_pass = [j.outputs[o].points for j in judged if j.expected == "must pass" for o in j.outputs]
    atol = np.array([atol_needed(must_pass, r) for r in ONE_PAIR_GRID])
    passed = {}  # combination -> boolean over the grid: some instance passes
    for key, group in _combinations(judged, ("must fail",)).items():
        hit = np.zeros(grid.size, dtype=bool)
        for j in group:
            if any(o.points is None for o in j.outputs.values()):
                continue  # a non-finite output always fails
            need = np.max([np.max(o.points[1][:, None] - o.points[0][:, None] * grid[None, :], axis=0)
                           for o in j.outputs.values()], axis=0)
            hit |= need <= atol
        passed[key] = hit
    counts = np.sum([hit for hit in passed.values()], axis=0) if passed else np.zeros(grid.size, dtype=int)
    best = int(np.argmin(counts))
    rows = sorted({0, best} | {i for i, r in enumerate(ONE_PAIR_GRID) if r > 0 and round(math.log10(r), 9) % 1 == 0})
    lines = [f"Of {len(passed)} must-fail combinations (op, case label, computation); best rtol marked *.", "",
             "| rtol | smallest atol passing every must-pass result | must-fail combinations passed | by op |",
             "| --- | --- | --- | --- |"]
    for i in rows:
        by_op = {}
        for (op, _, _), hit in passed.items():
            if hit[i]:
                by_op[op] = by_op.get(op, 0) + 1
        mark = " *" if i == best else ""
        lines.append(f"| {_g(ONE_PAIR_GRID[i])}{mark} | {_g(float(atol[i]))} | {int(counts[i])} | "
                     + (", ".join(f"{op} {n}" for op, n in by_op.items()) or "-") + " |")
    return lines


TOLERANCE_LEGEND = (
    "The tolerance rule (tests/fp32_candidates.py, \"Tolerances\"), from the must-pass computations only. Per op "
    "and output, against the file the op is judged by (ref; fp64 for BatchNorm): s, the largest elementwise "
    "measure of a must-pass result, and where; r0 = max(s, u), u = 2**-24; a0, the smallest atol with which "
    "isclose(r0, atol) passes every must-pass result; rule: EQUAL if s = 0 against fp32, else "
    f"isclose(ceil2({TOLERANCE_MARGIN} r0), ceil2({TOLERANCE_MARGIN} a0)), rounded up to two significant digits. "
    "s, r0 and a0 are exact (repr). tests/tolerances.py: the key's entry now. ratio: max |a - e| / bound at "
    "that entry (x / 0 = inf, 0 / 0 = 0; inf for a non-finite result), the largest over a computation's outputs; "
    "a ratio above 1 fails. d: max |a - e| against the fp32 and the fp64 file. A must-fail instance counts at the "
    "output of its largest ratio (\"caught here\")."
)


TT_BF16_MODEL = (
    "Model: the Tenstorrent bfloat16 model (--tt-bf16). Every float32 input rounded to bfloat16 (ref/bf16_case.py, "
    "round_to_bf16; the labels as they are), both expected outputs recomputed from those inputs (ref/bf16_case.py, "
    "reference_outputs), every computation in float32 on them, and each of its outputs rounded to bfloat16 once. "
    "Every d, s and ratio below is against the recomputed expected outputs."
)


def report_tolerances(judged, key, table):
    """Markdown: the rule's values and the ratios at the key's table (TOLERANCE_LEGEND), and the margin's basis."""
    sections = [
        TOLERANCE_LEGEND, "", f"## Per output (key {'/'.join(key)})", "", *_output_rows(judged, table), "",
        "## Per op", "", *_op_rows(judged), "",
        "## Must-fail computations not caught", "", *_uncaught_rows(judged), "",
        "## Not detectable, and correct other", "",
        "Ratios at the table's values; not required either way.", "", *_other_rows(judged), "",
        "## Margin: values fitted to some seeds (M = 1, not rounded), applied to the others", "",
        *_margin_rows(judged), "",
        "## One isclose for every op and output (why the tables are per output)", "", *_one_pair_rows(judged),
    ]
    return "\n".join(sections)


LEGEND = (
    "Distances to the fp64 expected output, each the largest over the computation's outputs. normwise: "
    "max |r - e| / max |e|. elementwise: the smallest s with |r - e| <= s (A + |e|) at every element, A the "
    "output's root mean square (an isclose test with rtol = s, atol = s A passes exactly when s is at least "
    "this). × pass: the value over the worst must-pass value of the case in the same measure. worst output: "
    "the output with the largest elementwise measure. ÷ bound: max |r - e| / ref/fp32_bounds.py's bound on "
    "the reference's own float32 error, per output when there are several (exact outputs: 0 if r is "
    "float32(e), inf otherwise). expected: must "
    "pass, correct (other: correct, not required), must fail, or not detectable (tests/fp32_candidates.py "
    "gives the reason). ratio: the best must-fail value over the worst must-pass value."
)


def main(argv=None):
    """Print the distance of every candidate from the expected outputs, per op and case."""
    parser = argparse.ArgumentParser(prog="python -m tests.fp32_candidates", description=main.__doc__)
    parser.add_argument("--batch", type=int, action="append", help="batch size (default: 100 and 128)")
    parser.add_argument("--seed", type=int, action="append", help="base seed of the dump (default: 0)")
    parser.add_argument("--op", action="append", choices=list(CANDIDATES), help="op (default: every op)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--minima", action="store_true",
                      help="print only, per op, case label and wrong computation, the smallest × pass over "
                           "the batch sizes and seeds, with the tag the rule gives (use the seeds of RULE_SEEDS)")
    mode.add_argument("--tolerances", action="store_true",
                      help="print the tolerance rule's values from the must-pass computations over the batch sizes "
                           "and seeds, and every computation's ratio at the key's table in tests/tolerances.py")
    parser.add_argument("--key", help="with --tolerances: the PROVISIONAL key backend/precision/determinism "
                                      f"(default: {'/'.join(TOLERANCE_KEY)}; with --tt-bf16 {'/'.join(TT_BF16_KEY)})")
    parser.add_argument("--tt-bf16", action="store_true",
                        help="with --tolerances: the Tenstorrent bfloat16 model (bfloat16 inputs, the reference "
                             "recomputed from them, float32 arithmetic, every output rounded to bfloat16 once)")
    mode.add_argument("--formats", action="append", metavar="[TENSOR=]FORMAT",
                      help="the formats of a bk_tt variant, as its describe entry gives them (bare: the float32 "
                           "tensors' format; TENSOR=FORMAT: one tensor's): print, per op, every must-fail "
                           "computation's verdict and ratios under the limits those formats select, and the ones not "
                           "caught")
    args = parser.parse_args(argv)
    batches, seeds = args.batch or [100, 128], args.seed or [0]
    ops = args.op or list(CANDIDATES)
    if args.formats:
        description = {"kind": "kernel"}
        for spec in args.formats:
            name, separator, value = spec.rpartition("=")
            description[f"format.{name}" if separator else "format"] = value
        try:
            formats = {op: op_formats(op, description) for op in ops}
        except Bf16CaseError as error:
            parser.error(f"--formats: {error}")
        command = " ".join(["uv run python -m tests.fp32_candidates"] + [f"--formats {spec}" for spec in args.formats]
                           + [f"--batch {batch}" for batch in args.batch or []]
                           + [f"--seed {seed}" for seed in args.seed or []]
                           + [f"--op {op}" for op in args.op or []])
        print(f"`{command}`\n")
        print("\n".join(environment_lines(environment_fields())) + "\n")
        print(f"Batch sizes {batches}, seeds {seeds}.\n")
        print(f"{FORMATS_MODEL}\n")
        for op in ops:
            table = format_tables(op, formats[op])
            judged = judge_all([op], batches, seeds, table, formats=formats[op], verdicts_only=True)
            print(report_registered(op, formats[op], judged) + "\n")
        return 0
    if args.key is not None and not args.tolerances:
        parser.error("--key goes with --tolerances")
    if args.tt_bf16 and not args.tolerances:
        parser.error("--tt-bf16 goes with --tolerances")
    if args.tolerances:
        key = tuple(args.key.split("/")) if args.key else TT_BF16_KEY if args.tt_bf16 else TOLERANCE_KEY
        if key not in tolerances.PROVISIONAL:
            parser.error(f"--key {'/'.join(key)}: not a key of tests/tolerances.py's PROVISIONAL")
        command = " ".join(["uv run python -m tests.fp32_candidates"] + (["--tt-bf16"] if args.tt_bf16 else [])
                           + ["--tolerances"]
                           + [f"--batch {batch}" for batch in args.batch or []]
                           + [f"--seed {seed}" for seed in args.seed or []]
                           + [f"--op {op}" for op in args.op or []]
                           + ([f"--key {args.key}"] if args.key else []))
        print(f"`{command}`\n")  # the first line names the command, as with --minima
        print("\n".join(environment_lines(environment_fields())) + "\n")  # what the figures depend on
        print(f"Batch sizes {batches}, seeds {seeds}.\n")
        if args.tt_bf16:
            print(f"{TT_BF16_MODEL}\n")
        table = tolerances.PROVISIONAL[key]
        print(report_tolerances(judge_all(ops, batches, seeds, table, bf16=args.tt_bf16), key, table))
        return 0
    if args.minima:
        command = " ".join(["uv run python -m tests.fp32_candidates --minima"]
                           + [f"--batch {batch}" for batch in args.batch or []]
                           + [f"--seed {seed}" for seed in args.seed or []]
                           + [f"--op {op}" for op in args.op or []])
        print(f"`{command}`\n")  # the file's first line names the command that wrote it
        print("\n".join(environment_lines(environment_fields())) + "\n")  # what the figures depend on
        print(f"Smallest × pass over batch sizes {batches} and seeds {seeds}; rule: must fail if both are at "
              f"least {SEPARATION} (with seeds {list(RULE_SEEDS)}).\n")
        print(report_minima(measure(ops, batches, seeds)))
        return 0
    print(LEGEND)
    for measured in measure(ops, batches, seeds):
        print("\n" + report(measured), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

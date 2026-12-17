"""The tolerances of the comparison of a kernel's output with the expected outputs: their form and every value.

This module holds only the values that compare a kernel's output with an expected output (CONTEXT §1.2); the
limits of the reference-side checks live in ref/provisional.py.

Form (Q9, decided 2026-12-17): isclose(rtol, atol) allows |a - e| <= atol + rtol |e| at every element, e the
expected file the entry's Tol.ref selects (tests/compare.py does the comparison). EXACT is bitwise equality
with the fp32 file: passthrough, and the negative tests' extra entry. EQUAL is isclose(0, 0), value equality
with the fp32 file (-0.0 equals +0.0): the outputs that every correct float32 kernel computes exactly.

PROVISIONAL maps a runner's key (backend, precision, determinism) to a table {(op, output): Tol} with an
entry for every output of every op of ref/case_spec.py's OPS; lookup() reads it and has no default and no
wildcard, so a missing key or entry is a KeyError and the test that asked fails (CONTEXT §1.5).
"""

import math
from dataclasses import dataclass

import numpy as np

from tests.compare import Bound, Refs, Tol


@dataclass(frozen=True, repr=False)
class _IsClose:
    rtol: float
    atol: float

    def __post_init__(self):
        for name in ("rtol", "atol"):
            value = getattr(self, name)
            if type(value) is not float or not math.isfinite(value) or value < 0:
                raise ValueError(f"isclose: {name} must be a finite float >= 0, got {value!r}")

    def __call__(self, expected: np.ndarray, refs: Refs) -> np.ndarray:
        return np.asarray(self.atol + self.rtol * np.abs(expected))  # an ndarray also for a 0-d e (not a scalar)

    def __repr__(self):
        return f"isclose(rtol={self.rtol!r}, atol={self.atol!r})"


def isclose(rtol: float, atol: float) -> Bound:
    """The bound atol + rtol |e| per element (Q9); its repr is "isclose(rtol=..., atol=...)"."""
    return _IsClose(float(rtol), float(atol))


EXACT = Tol(ref="fp32", bound=None)
EQUAL = Tol(ref="fp32", bound=isclose(0.0, 0.0))


# --- PROVISIONAL (CONTEXT §1.2): every value from here to "end PROVISIONAL" is provisional -----------------
# FP32 is the table of float32 kernels, whatever their order of summation. Every value is the rule's
# (tests/fp32_candidates.py, "Tolerances") from the must-pass computations of tests/fp32_candidates.py alone; no
# must-fail computation entered a value. Per (op, output), against the file the op is judged by (fp64 for
# BatchNorm, fp32 otherwise), over every case at B = 100 and 128 and seeds 0 to 4: s is the largest elementwise
# measure of a result (the smallest s with |a - e| <= s (rms(e) + |e|) everywhere), r0 = max(s, u) with
# u = 2**-24, a0 the smallest atol with which isclose(r0, atol) passes every result; then rtol = ceil2(3 r0) and
# atol = ceil2(3 a0), rounded up to two significant digits; EQUAL where every result equals the fp32 file. The
# factor 3 (TOLERANCE_MARGIN) rests on the must-pass table "Margin" alone: values fitted the same way (factor 1)
# to four of the seeds fall short on the held-out fifth by up to 2.23 times (fitted to seed 0 alone, by up to
# 5.28 times), so 3 leaves 1.35 times headroom over the largest held-out shortfall.
# What this evidence does not cover: every measurement is of the numpy computations of tests/fp32_candidates.py
# on seeds 0 to 4, so a kernel with another summation structure is not measured; and the must-pass ratios near
# 1/3 that the tests see at seed 0 follow from the fit (the same data divided by 3), not independent evidence.
# Environment: the values were derived in the environment that tests/fp32_candidates_tolerances.md names after its
# command line (NumPy's exp and log dispatch targets, the BLAS library and kernel, ...), and the fp32 expected
# outputs depend on it as well (a dump with another BLAS kernel writes other GEMM files). With another BLAS
# kernel the rule gives slightly different values: `OPENBLAS_CORETYPE=Sandybridge uv run python -m
# tests.fp32_candidates --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4` prints for op04_gemm_tn c
# isclose(rtol=5e-05, atol=0.014), against 4.8e-05 and 0.013 here.
# Reproduce: `uv run python -m tests.fp32_candidates --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`
# (about 3 minutes; its output is tests/fp32_candidates_tolerances.md). Each entry's comment quotes s, where it
# was measured (case, seed, computation), and a0, and names its row: "Reproduce: the block's command, table
# "Per output", row `<op> <output>`" (columns s, s from, r0, a0, rule); the factor's basis: table "Margin".
FP32: dict[tuple[str, str], Tol] = {
    # s 1.2e-07 (n4x, seed 4, fused multiply-add), a0 3.2e-07.
    # Reproduce: the block's command, table "Per output", row `op00_saxpy y`.
    ("op00_saxpy", "y"): Tol(ref="fp32", bound=isclose(rtol=3.6e-07, atol=9.5e-07)),
    # s 0: every must-pass result equals the fp32 file. Exact: a select (x or 0), no arithmetic.
    # Reproduce: the block's command, table "Per output", row `op01_relu_fwd out`.
    ("op01_relu_fwd", "out"): EQUAL,
    # s 0: every must-pass result equals the fp32 file. Exact: a select (dout or 0), no arithmetic.
    # Reproduce: the block's command, table "Per output", row `op01_relu_bwd dx`.
    ("op01_relu_bwd", "dx"): EQUAL,
    # s 5.9e-08 (W2, seed 0, textbook moment updates), a0 5.9e-08. s < u, so r0 = u.
    # Reproduce: the block's command, table "Per output", row `op01_adam p`.
    ("op01_adam", "p"): Tol(ref="fp32", bound=isclose(rtol=1.8e-07, atol=1.8e-07)),
    # s 1.3e-07 (W2, seed 2, textbook moment updates), a0 9.2e-08.
    # Reproduce: the block's command, table "Per output", row `op01_adam m`.
    ("op01_adam", "m"): Tol(ref="fp32", bound=isclose(rtol=4e-07, atol=2.8e-07)),
    # s 6.8e-08 (gamma1, seed 1, textbook moment updates), a0 5.1e-08.
    # Reproduce: the block's command, table "Per output", row `op01_adam v`.
    ("op01_adam", "v"): Tol(ref="fp32", bound=isclose(rtol=2.1e-07, atol=1.6e-07)),
    # s 1.7e-07 (model_b100, seed 3, row max, sequential sums), a0 4.8e-07.
    # Reproduce: the block's command, table "Per output", row `op02_softmax_ce loss`.
    ("op02_softmax_ce", "loss"): Tol(ref="fp32", bound=isclose(rtol=5.2e-07, atol=1.5e-06)),
    # s 1.7e-07 (model_b100, seed 3, row max, sequential sums), a0 5.3e-10.
    # Reproduce: the block's command, table "Per output", row `op02_softmax_ce dx`.
    ("op02_softmax_ce", "dx"): Tol(ref="fp32", bound=isclose(rtol=5e-07, atol=1.6e-09)),
    # s 2.2e-07 (benign_b128, seed 1, two-pass, sequential sums), a0 3.2e-07.
    # Reproduce: the block's command, table "Per output", row `op03_bn_fwd out`.
    ("op03_bn_fwd", "out"): Tol(ref="fp64", bound=isclose(rtol=6.7e-07, atol=9.6e-07)),
    # s 0.0e+00 (benign_b100, seed 0, two-pass, sequential sums), a0 0.0e+00. Every must-pass mean equals the fp64
    # file (the grid makes the sums exact), so r0 = u and atol 0: a channel whose mean is 0 must give exactly 0.
    # Reproduce: the block's command, table "Per output", row `op03_bn_fwd mean`.
    ("op03_bn_fwd", "mean"): Tol(ref="fp64", bound=isclose(rtol=1.8e-07, atol=0.0)),
    # s 4.0e-08 (stress_b100, seed 4, two-pass, sequential sums), a0 0.0e+00. s < u, so r0 = u.
    # Reproduce: the block's command, table "Per output", row `op03_bn_fwd var`.
    ("op03_bn_fwd", "var"): Tol(ref="fp64", bound=isclose(rtol=1.8e-07, atol=0.0)),
    # s 8.5e-07 (benign_b128, seed 2, given statistics, sequential sums), a0 1.6e-04.
    # Reproduce: the block's command, table "Per output", row `op03_bn_bwd dx`.
    ("op03_bn_bwd", "dx"): Tol(ref="fp64", bound=isclose(rtol=2.6e-06, atol=0.00048)),
    # s 1.0e-05 (benign_b128, seed 3, given statistics, sequential sums), a0 3.4e-03.
    # Reproduce: the block's command, table "Per output", row `op03_bn_bwd dgamma`.
    ("op03_bn_bwd", "dgamma"): Tol(ref="fp64", bound=isclose(rtol=3.2e-05, atol=0.011)),
    # s 1.3e-05 (stress_b128, seed 3, given statistics, sequential sums), a0 3.7e-03.
    # Reproduce: the block's command, table "Per output", row `op03_bn_bwd dbeta`.
    ("op03_bn_bwd", "dbeta"): Tol(ref="fp64", bound=isclose(rtol=3.9e-05, atol=0.012)),
    # s 8.8e-06 (conv1_b128, seed 1, pairwise sum over the rows), a0 2.8e-03.
    # Reproduce: the block's command, table "Per output", row `op03_bias_grad db`.
    ("op03_bias_grad", "db"): Tol(ref="fp32", bound=isclose(rtol=2.7e-05, atol=0.0086)),
    # s 1.6e-05 (conv1_b128, seed 0, sequential over k), a0 4.2e-03.
    # Reproduce: the block's command, table "Per output", row `op04_gemm_tn c`.
    ("op04_gemm_tn", "c"): Tol(ref="fp32", bound=isclose(rtol=4.8e-05, atol=0.013)),
    # s 1.1e-06 (affine1_b128, seed 4, pairwise over k), a0 1.1e-05.
    # Reproduce: the block's command, table "Per output", row `op04_gemm_nt c`.
    ("op04_gemm_nt", "c"): Tol(ref="fp32", bound=isclose(rtol=3.4e-06, atol=3.4e-05)),
    # s 0: every must-pass result equals the fp32 file. Exact: a gather, every element a copy of an input element.
    # Reproduce: the block's command, table "Per output", row `op05_im2col col`.
    ("op05_im2col", "col"): EQUAL,
    # s 5.2e-07 (conv1_b100, seed 2, scatter-add, offsets reversed), a0 2.2e-06. Also pool1's col2im, which is
    # exact (its windows do not overlap): these values apply to both case labels.
    # Reproduce: the block's command, table "Per output", row `op05_col2im dx`.
    ("op05_col2im", "dx"): Tol(ref="fp32", bound=isclose(rtol=1.6e-06, atol=6.8e-06)),
    # s 5.5e-06 (affine1_b100, seed 4, sequential over k), a0 3.6e-04.
    # Reproduce: the block's command, table "Per output", row `int_gemm_nn c`.
    ("int_gemm_nn", "c"): Tol(ref="fp32", bound=isclose(rtol=1.7e-05, atol=0.0011)),
    # s 0: every must-pass result equals the fp32 file. Exact: each window's maximum, a copy of one input element.
    # Reproduce: the block's command, table "Per output", row `int_maxpool_fwd out`.
    ("int_maxpool_fwd", "out"): EQUAL,
    # s 0: every must-pass result equals the fp32 file. Exact: each window's dout copied to one position, 0
    # elsewhere (the windows do not overlap), no arithmetic. In value: "to the first maximum" writes
    # 0 * dout = -0.0 where the file has +0.0, so EXACT (bitwise) would reject this correct computation.
    # Reproduce: the block's command, table "Per output", row `int_maxpool_bwd dx`.
    ("int_maxpool_bwd", "dx"): EQUAL,
    # s 0: every must-pass result equals the fp32 file. Exact: x + b, one correctly rounded float32 addition, as
    # in the fp32 file.
    # Reproduce: the block's command, table "Per output", row `int_bias_add out`.
    ("int_bias_add", "out"): EQUAL,
}

PROVISIONAL: dict[tuple[str, str, str], dict[tuple[str, str], Tol]] = {
    # The fake runner (tests/fake_runner.py) has no kernel kind. Its key exists because the zeros check and the
    # negative tests look up the runner's own key; it names FP32, the float32 table the fp32 backend keys will
    # name as well, so no value here is the fake runner's own.
    ("fake", "fp32", "det"): FP32,
}
# --- end PROVISIONAL ---------------------------------------------------------------------------------------


def lookup(backend: str, precision: str, determinism: str, op: str, output: str) -> Tol:
    """PROVISIONAL[(backend, precision, determinism)][(op, output)]. A missing key or entry raises KeyError
    naming it, so the calling test fails (CONTEXT §1.5): there is no default and no wildcard."""
    key = (backend, precision, determinism)
    if key not in PROVISIONAL:
        raise KeyError(f"tests/tolerances.py: no PROVISIONAL key {key} (keys: {sorted(PROVISIONAL)})")
    table = PROVISIONAL[key]
    if (op, output) not in table:
        raise KeyError(f"tests/tolerances.py: PROVISIONAL[{key}] has no entry for output {output!r} of {op}")
    return table[(op, output)]

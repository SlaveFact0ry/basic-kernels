"""The tolerances of the comparison of a kernel's output with the expected outputs: their form, every value, and
the per-variant overrides.

This module holds only the values that compare a kernel's output with an expected output (CONTEXT §1.2); the
limits of the reference-side checks live in ref/provisional.py.

Form (the repository owner's decision): isclose(rtol, atol) allows |a - e| <= atol + rtol |e| at every element, e the
expected file the entry's Tol.ref selects (tests/compare.py does the comparison). EXACT is bitwise equality
with the fp32 file: passthrough, and the negative tests' extra entry. EQUAL is isclose(0, 0), value equality
with the fp32 file (-0.0 equals +0.0): the outputs that every correct float32 kernel computes exactly.

PROVISIONAL maps a runner's key (backend, precision, determinism) to a table {(op, output): Tol} with an
entry for every output of every op of ref/case_spec.py's OPS; lookup() reads it and has no default and no
wildcard, so a missing key or entry is a KeyError and the test that asked fails (CONTEXT §1.5).

OVERRIDES maps a runner's key to {(op, variant, output): Override}: a limit for one registered variant in place
of the table's entry, for a correct algorithm that the human registers as a variant and that is less accurate
than the table's entry allows (Welford's update, a one-pass variance, ...). Each carries its reason, and
overrides() lists them all, with the table's entry next to each, for the test summary, where the computations
each admits are listed as well (tests/test_tolerances.py). lookup(..., variant=v) returns v's override where
there is one and the table's entry otherwise; the table's entry must exist either way. override_problems()
states what makes an override invalid; tests/test_tolerances.py runs it on OVERRIDES. The rules for changing a
table entry and for an override: the PROVISIONAL block's comment, "Revision rule".
"""

import math
import re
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
    """The bound atol + rtol |e| per element (the module's form); its repr is "isclose(rtol=..., atol=...)"."""
    return _IsClose(float(rtol), float(atol))


EXACT = Tol(ref="fp32", bound=None)
EQUAL = Tol(ref="fp32", bound=isclose(0.0, 0.0))


@dataclass(frozen=True)
class Override:
    """A variant's limit in place of the table's entry (OVERRIDES): tol, and why the variant needs it."""

    tol: Tol
    reason: str


# The variant names of the skeleton kinds (stub, passthrough, passthrough_bf16, zeros: tests/conftest.py, KINDS).
# Their checks are fixed (stub: exit 2; passthrough: bitwise; zeros: must fail the table's entry), so no override
# may name them.
RESERVED_VARIANTS = ("stub", "passthrough", "passthrough_bf16", "zeros")
VARIANT_NAME = re.compile(r"[A-Za-z0-9_]+")  # a name a runner's `list` can print (tests/conftest.py, NAME)

# bk_tt judges each output of a variant with the table of the output's own registered device format (decided by the
# repository owner): the precision of the tolerance key ("tt", precision, determinism) of an output in each format. A
# bk_tt variant's precision column in `list` is a display value (bf16 when any of its tensors is Float16_b, fp32
# otherwise: tt_listed_precision), not the key of its outputs (tests/conftest.py, judged_precisions).
TT_PRECISION_OF_FORMAT = (("Float32", "fp32"), ("Float16_b", "bf16"))


def tt_precision(device_format: str) -> str:
    """The precision of the tolerance key of a bk_tt output registered in device_format (TT_PRECISION_OF_FORMAT);
    KeyError naming it for any other format (no output is an int32 tensor)."""
    found = dict(TT_PRECISION_OF_FORMAT).get(device_format)
    if found is None:
        raise KeyError(f"tests/tolerances.py: no bk_tt tolerance key for an output in device format "
                       f"{device_format!r} (formats with one: {', '.join(name for name, _ in TT_PRECISION_OF_FORMAT)})")
    return found


def tt_listed_precision(formats) -> str:
    """The precision a bk_tt variant lists (a display value): bf16 when any of its tensors' device formats (formats,
    {tensor: format}) is Float16_b, fp32 otherwise."""
    return "bf16" if "Float16_b" in dict(formats).values() else "fp32"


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
#
# Known weaknesses. The owner accepted these values as provisional with the two weaknesses below; both are
# decided again when the first results of real kernels exist.
# 1. The margin 3 rests on thin evidence: five held-out folds of the numpy computations above, none of them a
#    kernel. The largest held-out shortfall is 2.23 (table "Margin"), so the headroom is 3 / 2.23 = 1.35; fitted
#    to seed 0 alone, the values fall short by up to 5.28, more than the margin.
# 2. One isclose per (op, output) serves every case label of the op, so the label with the largest errors sets it
#    and the others get a loose limit: a wrong kernel whose error lies between the two levels passes there.
#    op03_bias_grad db is the named example: its value comes from conv1, whose db sums B * 24 * 24 rows of dout
#    per channel, while affine1 and affine2 sum B rows, so their correct results stay far below the limit
#    (`uv run python -m tests.fp32_candidates --op op03_bias_grad` prints the must-pass distances per case, to
#    the fp64 file at seed 0).
# Tenstorrent: the TT keys have tables of their own, TT_FP32 and TT_BF16 (after FP32).
#
# Revision rule (the owner's), for a table entry. A change that widens a limit (an entry with an rtol or an atol
# above the rule's value for the pinned measurements, tests/fp32_candidates_tolerances.md, column "rule") must
# (a) point to a notes/ entry that states the cause of the difference: a line "Widened: `notes/<file>`" in the
#     entry's comment. tests/test_tolerances.py fails a wider entry without one, and a reference on an entry that
#     is not wider; an entry equal to the rule's value needs none, and one tighter than it is allowed without one.
#     Of the reference it checks the form only: a path notes/<file> that is a regular file inside notes/, with no
#     path part starting with a dot (not notes/.gitkeep), and not empty or blank. The content, the stated cause, is
#     the owner's to judge;
# (b) leave every wrong-answer test and the candidate test passing after the change: the wrong-answer tests
#     (tests/test_harness_negative.py: corrupted expected outputs must fail) and the candidate test
#     (tests/test_tolerances.py: every correct float32 computation of tests/fp32_candidates.py passes, every
#     wrong one tagged must fail fails) already check this at every entry, so (b) holds exactly when they pass.
# A variant override (OVERRIDES, at the end of this block) follows its own rule. It is the owner's instrument for a
# correct but less accurate algorithm registered as a variant (Welford's update, a one-pass variance, ...), so it
# may admit computations that are wrong under the table, and what it admits is the owner's responsibility, made
# visible: an override needs its reason (no notes/ entry), is listed in every test summary together with the
# computations it admits (each whose output the table's entry rejects and the override accepts, with its ratio:
# tests/test_tolerances.py, test_what_an_override_admits), and must leave the wrong-answer tests passing under it;
# the candidate test requires only that every must-pass computation passes under it. Part (b)'s candidate
# requirement (every must-fail computation fails) is not applied to overrides; what an override admits is listed
# in the test summary instead.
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

# TT_FP32 is the table of bk_tt's Float32 outputs: every output a bk_tt variant registers Float32 is judged with it
# (key ("tt", "fp32", "det"); tt_precision: per output, whatever the variant's other tensors and the precision it
# lists), against the reference recomputed from its inputs as registered (its Float16_b inputs rounded). FP32's
# values, copied into a dict of its own (decided by the repository owner: the Tenstorrent backend has tables of its own,
# so no TT key names the FP32 object; tables() keeps it apart, and the negative and candidate tests run under it by
# itself).
# Its basis is FP32's: the same rule and the same measurements (the block's command above), and FP32's known
# weaknesses above apply to it as they are. It fits an output that a TT kernel computes in Float32 throughout, and
# only that: on the SFPU from operands unpacked to the destination registers in float32 (UnpackToDestFp32),
# accumulating in float32 (fp32_dest_acc_en). At the pinned
# tt-metal commit the FPU reads its operands at about 19 bits (TF32, 10 bits of significand:
# tt_metal/api/tt-metalium/experimental/metal2_host_api/compute_hardware_config.hpp), and a compute kernel's default
# configuration is HiFi4 with fp32_dest_acc_en false, accumulation in 16-bit destination registers
# (tt_metal/api/tt-metalium/kernel_types.hpp, ComputeConfig). Coarser arithmetic than this table's (the default 16-bit
# accumulation, LoFi, Float32 operands through the FPU) is registered under another precision string (e.g. tf32) or
# with a variant override (with its reason), and its values are decided when the first such kernel exists; until then
# such a key has no table, and its lookup fails the test that asks. An entry that a TT kernel shows to need another
# value is changed under the revision rule above, with a basis of its own; then TT_FP32 needs a derivation of its own
# that tests/test_tolerances.py covers (it covers TT_FP32 through FP32's while the two are equal).
# Reproduce: FP32's (the block's command above); tests/test_tolerances.py asserts TT_FP32 == FP32.
TT_FP32: dict[tuple[str, str], Tol] = dict(FP32)

# TT_BF16 is the table of bk_tt's Float16_b (bfloat16) outputs: every output a bk_tt variant registers Float16_b is
# judged with it (key ("tt", "bf16", "det"); tt_precision: per output).
# uncalibrated: numpy model omits math fidelity and SFPU approximations
# Every value is FP32's rule (tests/fp32_candidates.py, "Tolerances": the must-pass computations alone; s, r0, a0;
# rtol = ceil2(3 r0), atol = ceil2(3 a0); EQUAL where every result equals the fp32 file) applied to the Tenstorrent
# bfloat16 model (tests/fp32_candidates.py, --tt-bf16): every float32 input rounded to bfloat16 by ref/bf16_case.py's
# round_to_bf16 (the labels as they are), the computations of tests/fp32_candidates.py in float32 on those inputs,
# each output rounded to bfloat16 once, against the reference recomputed from the rounded inputs (ref/bf16_case.py,
# reference_outputs: the files of the derived case that a bk_tt kernel with bfloat16 inputs is judged against). Per
# (op, output), against the file FP32's rule judges the op by (fp64 for BatchNorm, fp32 otherwise), over every case at
# B = 100 and 128 and seeds 0 to 4. The factor 3 is FP32's; on this model the largest held-out shortfall of values
# fitted to four seeds is 1.22, fitted to seed 0 alone 1.35 (table "Margin"), so 3 leaves 3 / 1.35 = 2.2 times
# headroom. The environment is FP32's (the file below names it after its command line). Reproduce with TT_BF16's
# command (about 3 minutes; its output is tests/tt_bf16_candidates_tolerances.md, whose first line names it):
#   `uv run python -m tests.fp32_candidates --tt-bf16 --tolerances --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`
# Each entry's comment quotes s, where it was measured (case, seed, computation), and a0, and names its row:
# "Reproduce: TT_BF16's command, table "Per output", row `<op> <output>`" (columns s, s from, r0, a0, rule).
#
# Known weaknesses, besides FP32's, which apply here as well. The owner accepted these values as provisional.
# 1. The model is numpy's, not the device's: it leaves out the math fidelity (LoFi to HiFi4: how many passes the
#    FPU's multiplier makes), the SFPU's approximations (exp, log, reciprocal, square root), accumulation in 16-bit
#    destination registers (the default, fp32_dest_acc_en false) and the FPU's TF32 operands. A correct kernel that
#    uses any of them can fail these values; a kernel with the default bfloat16 accumulation of a long sum (a GEMM
#    with K = B * 576, the bias gradient over B * 576 rows) can fail them by far.
# 2. Wrong computations exist that stay within these limits: a change below one bfloat16 rounding of the output
#    passes. Adam's p in Float16_b is the named example: its update (about 3e-4) is smaller than the bfloat16 spacing
#    of a p near 1 (2**-7), so near there "no update" cannot be told from the update. The owner keeps the TT Adam's
#    p, m and v in Float32 (judged with TT_FP32, which catches every must-fail Adam computation, with g in Float16_b
#    or Float32), so this example is the all-Float16_b worst case, not the registered one. The candidate tests list
#    every must-fail computation these values do not catch in that worst case, each with its ratio
#    (tests/test_tolerances.py, UNCAUGHT: strict xfail); the test summary lists, for every bk_tt kernel a session
#    judged, what the limits of its own registered formats do not catch (tests/conftest.py).
# 3. The model rounds each output to bfloat16 to nearest with ties to even (ref/bf16_case.py's round_to_bf16); the
#    device's packer was observed to round to nearest with ties away from zero (op00_saxpy naive, float32 destination
#    registers, firmware bundle 19.11.0, KMD 2.9.0; tests/test_tt_device.py pins it). The two differ at exact ties
#    only, and against the unrounded reference both stay within half a bfloat16 ulp, so the rule's values are
#    unaffected.
# The revision rule and the override rule above apply to the TT keys as they are.
TT_BF16: dict[tuple[str, str], Tol] = {
    # s 2.9e-03 (n1x, seed 4, a*x + y), a0 7.8e-03.
    # Reproduce: TT_BF16's command, table "Per output", row `op00_saxpy y`.
    ("op00_saxpy", "y"): Tol(ref="fp32", bound=isclose(rtol=0.0088, atol=0.024)),
    # s 0: every must-pass result equals the fp32 file. Exact: a select (x or 0) of bfloat16 inputs, which the output's
    # rounding keeps.
    # Reproduce: TT_BF16's command, table "Per output", row `op01_relu_fwd out`.
    ("op01_relu_fwd", "out"): EQUAL,
    # s 0: every must-pass result equals the fp32 file. Exact: a select (dout or 0) of bfloat16 inputs, which the
    # output's rounding keeps.
    # Reproduce: TT_BF16's command, table "Per output", row `op01_relu_bwd dx`.
    ("op01_relu_bwd", "dx"): EQUAL,
    # s 1.1e-03 (W2, seed 4, CONTEXT §4 with the manifest's scalars), a0 1.1e-03.
    # Reproduce: TT_BF16's command, table "Per output", row `op01_adam p`.
    ("op01_adam", "p"): Tol(ref="fp32", bound=isclose(rtol=0.0035, atol=0.0035)),
    # s 3.1e-03 (W2, seed 2, CONTEXT §4 with the manifest's scalars), a0 2.2e-03.
    # Reproduce: TT_BF16's command, table "Per output", row `op01_adam m`.
    ("op01_adam", "m"): Tol(ref="fp32", bound=isclose(rtol=0.0094, atol=0.0066)),
    # s 2.1e-03 (W2, seed 3, CONTEXT §4 with the manifest's scalars), a0 1.7e-03.
    # Reproduce: TT_BF16's command, table "Per output", row `op01_adam v`.
    ("op01_adam", "v"): Tol(ref="fp32", bound=isclose(rtol=0.0065, atol=0.0052)),
    # s 1.3e-03 (model_b100, seed 3, row max, sequential sums), a0 3.6e-03.
    # Reproduce: TT_BF16's command, table "Per output", row `op02_softmax_ce loss`.
    ("op02_softmax_ce", "loss"): Tol(ref="fp32", bound=isclose(rtol=0.0039, atol=0.011)),
    # s 2.5e-03 (model_b100, seed 1, row max, sequential sums), a0 7.9e-06.
    # Reproduce: TT_BF16's command, table "Per output", row `op02_softmax_ce dx`.
    ("op02_softmax_ce", "dx"): Tol(ref="fp32", bound=isclose(rtol=0.0075, atol=2.4e-05)),
    # s 2.9e-03 (benign_b128, seed 4, two-pass, sequential sums), a0 4.0e-03.
    # Reproduce: TT_BF16's command, table "Per output", row `op03_bn_fwd out`.
    ("op03_bn_fwd", "out"): Tol(ref="fp64", bound=isclose(rtol=0.0086, atol=0.012)),
    # s 0.0e+00 (benign_b100, seed 0, two-pass, sequential sums), a0 0.0e+00. Every must-pass mean equals the fp64 file:
    # the grid makes the sums exact, and each mean is a small integer times a power of 2, which bfloat16 holds, so r0 =
    # u and atol 0.
    # Reproduce: TT_BF16's command, table "Per output", row `op03_bn_fwd mean`.
    ("op03_bn_fwd", "mean"): Tol(ref="fp64", bound=isclose(rtol=1.8e-07, atol=0.0)),
    # s 2.7e-03 (benign_b128, seed 4, two-pass, sequential sums), a0 1.8e-02.
    # Reproduce: TT_BF16's command, table "Per output", row `op03_bn_fwd var`.
    ("op03_bn_fwd", "var"): Tol(ref="fp64", bound=isclose(rtol=0.0081, atol=0.054)),
    # s 3.5e-03 (benign_b128, seed 0, given statistics, sequential sums), a0 7.3e-01.
    # Reproduce: TT_BF16's command, table "Per output", row `op03_bn_bwd dx`.
    ("op03_bn_bwd", "dx"): Tol(ref="fp64", bound=isclose(rtol=0.011, atol=2.2)),
    # s 2.3e-03 (benign_b100, seed 2, given statistics, sequential sums), a0 7.1e-01.
    # Reproduce: TT_BF16's command, table "Per output", row `op03_bn_bwd dgamma`.
    ("op03_bn_bwd", "dgamma"): Tol(ref="fp64", bound=isclose(rtol=0.0069, atol=2.2)),
    # s 2.4e-03 (benign_b128, seed 0, given statistics, sequential sums), a0 6.6e-01.
    # Reproduce: TT_BF16's command, table "Per output", row `op03_bn_bwd dbeta`.
    ("op03_bn_bwd", "dbeta"): Tol(ref="fp64", bound=isclose(rtol=0.0073, atol=2.0)),
    # s 2.8e-03 (affine1_b100, seed 1, sequential sum over the rows), a0 4.9e-01.
    # Reproduce: TT_BF16's command, table "Per output", row `op03_bias_grad db`.
    ("op03_bias_grad", "db"): Tol(ref="fp32", bound=isclose(rtol=0.0083, atol=1.5)),
    # s 3.0e-03 (affine1_b100, seed 3, BLAS), a0 4.4e-01.
    # Reproduce: TT_BF16's command, table "Per output", row `op04_gemm_tn c`.
    ("op04_gemm_tn", "c"): Tol(ref="fp32", bound=isclose(rtol=0.0089, atol=1.4)),
    # s 3.0e-03 (affine1_b100, seed 2, BLAS), a0 2.9e-02.
    # Reproduce: TT_BF16's command, table "Per output", row `op04_gemm_nt c`.
    ("op04_gemm_nt", "c"): Tol(ref="fp32", bound=isclose(rtol=0.0089, atol=0.089)),
    # s 0: every must-pass result equals the fp32 file. Exact: a gather, every element a copy of a bfloat16 input
    # element.
    # Reproduce: TT_BF16's command, table "Per output", row `op05_im2col col`.
    ("op05_im2col", "col"): EQUAL,
    # s 3.0e-03 (conv1_b100, seed 4, scatter-add, offsets in order), a0 1.3e-02.
    # Reproduce: TT_BF16's command, table "Per output", row `op05_col2im dx`.
    ("op05_col2im", "dx"): Tol(ref="fp32", bound=isclose(rtol=0.0092, atol=0.04)),
    # s 3.0e-03 (conv1_b128, seed 3, BLAS), a0 1.2e-01.
    # Reproduce: TT_BF16's command, table "Per output", row `int_gemm_nn c`.
    ("int_gemm_nn", "c"): Tol(ref="fp32", bound=isclose(rtol=0.009, atol=0.35)),
    # s 0: every must-pass result equals the fp32 file. Exact: each window's maximum, a copy of one bfloat16 input
    # element.
    # Reproduce: TT_BF16's command, table "Per output", row `int_maxpool_fwd out`.
    ("int_maxpool_fwd", "out"): EQUAL,
    # s 0: every must-pass result equals the fp32 file. Exact: each window's dout (bfloat16) copied to one position, 0
    # elsewhere. In value: "to the first maximum" writes 0 * dout = -0.0 where the file has +0.0, so EXACT (bitwise)
    # would reject this correct computation.
    # Reproduce: TT_BF16's command, table "Per output", row `int_maxpool_bwd dx`.
    ("int_maxpool_bwd", "dx"): EQUAL,
    # s 3.0e-03 (conv1_b100, seed 1, x + b per row), a0 3.7e-03.
    # Reproduce: TT_BF16's command, table "Per output", row `int_bias_add out`.
    ("int_bias_add", "out"): Tol(ref="fp32", bound=isclose(rtol=0.0089, atol=0.012)),
}

PROVISIONAL: dict[tuple[str, str, str], dict[tuple[str, str], Tol]] = {
    # The fake runner (tests/fake_runner.py) has no kernel kind. Its key exists because the zeros check and the
    # negative tests look up the runner's own key; it names FP32, the float32 table the fp32 backend keys will
    # name as well, so no value here is the fake runner's own.
    ("fake", "fp32", "det"): FP32,
    # bk_cuda's deterministic float32 kernels. The owner accepted FP32, the fake key's table above, as the provisional
    # table of float32 kernels whatever their order of summation, so this key names the same table object and none
    # of its values is CUDA's own. An entry that a CUDA kernel shows to need another value is changed under the
    # revision rule above, with its own basis; a key whose values differ from FP32 needs a derivation of its own that
    # tests/test_tolerances.py covers.
    ("cuda", "fp32", "det"): FP32,
    # bk_cuda's nondeterministic float32 kernels (registered .deterministic = false: atomics, whose order of
    # additions can change between runs). The owner accepted FP32 for them as well, so this key names the same table
    # object and none of its values is a nondeterministic kernel's own. Basis: FP32's must-pass computations already
    # include several summation orders (tests/fp32_candidates.py: sequential and pairwise sums, scatter-add with the
    # offsets in order and reversed); the orders an atomic kernel actually takes have not been measured, so the
    # first such kernel revisits this under the revision rule above. Every launch of such a kernel is judged by this
    # table, through the minimum and maximum over its launches that the runner writes (tests/conftest.py).
    ("cuda", "fp32", "nondet"): FP32,
    # bk_vk's deterministic float32 kernels. As for bk_cuda's key: the owner accepted FP32 as the provisional table
    # of float32 kernels whatever their order of summation, so this key names the same table object and none of its
    # values is Vulkan's own. An entry that a Vulkan kernel shows to need another value is changed under the revision
    # rule above, with its own basis; a key whose values differ from FP32 needs a derivation of its own that
    # tests/test_tolerances.py covers.
    ("vk", "fp32", "det"): FP32,
    # bk_vk's nondeterministic float32 kernels (registered .deterministic = false: atomics, whose order of additions
    # can change between runs). The same table object and the same basis as bk_cuda's nondet key: FP32's must-pass
    # computations include several summation orders, the orders an atomic kernel actually takes have not been
    # measured, so the first such kernel revisits this under the revision rule above. Every launch of such a kernel is
    # judged by this table, through the minimum and maximum over its launches that the runner writes
    # (tests/conftest.py).
    ("vk", "fp32", "nondet"): FP32,
    # The Float32 outputs of bk_tt's deterministic variants (also the zeros check of its skeleton kinds, whose tensors
    # are Float32): TT_FP32, a table of its own with FP32's values (its comment above).
    ("tt", "fp32", "det"): TT_FP32,
    # The Float16_b outputs of bk_tt's deterministic variants: TT_BF16 (its comment above), judged against the derived
    # case's recomputed reference (ref/bf16_case.py). bk_tt has no nondet key: the owner
    # has not decided one, so a TT kernel registered .deterministic = false has no table and its test fails until
    # it is decided.
    ("tt", "bf16", "det"): TT_BF16,
}

# Per-variant overrides: {runner key: {(op, variant, output): Override(tol, reason)}}, a limit in place of the
# table's entry for a correct algorithm that the human registers as a variant and that is less accurate than the
# entry allows (Welford's update, a one-pass variance, ...); the rule above ("A variant override ...") applies.
# Each needs a reason (a non-blank string), and every test summary lists it next to the table's entry
# (overrides()) with the computations it admits; no notes/ entry is required. An override for an (op, output)
# without a table entry, for a reserved variant name, or under a key PROVISIONAL lacks is invalid
# (override_problems(), run on this table by tests/test_tolerances.py). Empty: no variant has one.
OVERRIDES: dict[tuple[str, str, str], dict[tuple[str, str, str], Override]] = {}
# --- end PROVISIONAL ---------------------------------------------------------------------------------------


def tables(provisional=None) -> list[tuple[tuple[tuple[str, str, str], ...], dict]]:
    """The distinct tables of provisional (default PROVISIONAL), each once, with every key that names it: [(keys,
    table)], the tables in the order of their first key, the keys in provisional's order. Tables are told apart by
    identity: several keys name one table object (FP32 today), and the tests that judge a table's values
    (tests/test_harness_negative.py, the candidate tests of tests/test_tolerances.py) run once per table, under its
    first key, so that a key with a table of its own is tested on its own and no key is left out."""
    provisional = PROVISIONAL if provisional is None else provisional
    groups: list[tuple[list, dict]] = []
    for key, table in provisional.items():
        group = next((keys for keys, known in groups if known is table), None)
        if group is None:
            groups.append(([key], table))
        else:
            group.append(key)
    return [(tuple(keys), table) for keys, table in groups]


def table_id(keys) -> str:
    """A parameter id naming every key of one table: "fake/fp32/det+cuda/fp32/det+..."."""
    return "+".join("/".join(key) for key in keys)


def lookup(backend: str, precision: str, determinism: str, op: str, output: str, *, variant: str | None = None
           ) -> Tol:
    """The limit of op's output for a runner's key: OVERRIDES[key][(op, variant, output)].tol when variant has an
    override for that output, else PROVISIONAL[key][(op, output)], key = (backend, precision, determinism).
    variant None (the five-argument call) gives the table's entry. The table's entry must exist even where an
    override does: a missing key or entry raises KeyError naming it, so the calling test fails (CONTEXT §1.5);
    there is no default and no wildcard, and names match exactly."""
    key = (backend, precision, determinism)
    if key not in PROVISIONAL:
        raise KeyError(f"tests/tolerances.py: no PROVISIONAL key {key} (keys: {sorted(PROVISIONAL)})")
    table = PROVISIONAL[key]
    if (op, output) not in table:
        raise KeyError(f"tests/tolerances.py: PROVISIONAL[{key}] has no entry for output {output!r} of {op}")
    if variant is not None:
        override = OVERRIDES.get(key, {}).get((op, variant, output))
        if override is not None:
            return override.tol
    return table[(op, output)]


@dataclass(frozen=True)
class OverrideInForce:
    """One override of OVERRIDES as the test summary lists it: where it applies, the table's entry it replaces
    (default; None if the table has none, an invalid override), its limit (override) and its reason."""

    backend: str
    precision: str
    determinism: str
    op: str
    variant: str
    output: str
    default: Tol | None
    override: Tol
    reason: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.backend, self.precision, self.determinism)


def overrides() -> list[OverrideInForce]:
    """Every override in OVERRIDES, in its order, with the table's entry it replaces: for the test summary."""
    return [OverrideInForce(*key, op, variant, output, PROVISIONAL.get(key, {}).get((op, output)), override.tol,
                            override.reason)
            for key, table in OVERRIDES.items() for (op, variant, output), override in table.items()]


def override_problems(entries=None, provisional=None) -> list[str]:
    """What makes an override invalid, one line per problem, for entries (default OVERRIDES) against provisional
    (default PROVISIONAL); [] when every override is valid. An override must sit under a key of provisional, name
    a variant a runner can list that is not a reserved one (RESERVED_VARIANTS), and an (op, output) with a table
    entry; it must be an Override whose reason is a non-blank string and whose tol is an isclose bound against
    the file of the table's entry (an op is judged against one file whatever the variant) that differs from it."""
    entries = OVERRIDES if entries is None else entries
    provisional = PROVISIONAL if provisional is None else provisional
    problems = []
    for key, table in entries.items():
        if key not in provisional:
            problems.append(f"OVERRIDES key {key}: not a PROVISIONAL key (keys: {sorted(provisional)})")
            continue
        if type(table) is not dict:
            problems.append(f"OVERRIDES[{key}]: not a dict but {type(table).__name__}")
            continue
        for (op, variant, output), override in table.items():
            where = f"OVERRIDES[{key}][{(op, variant, output)}]"
            if not (isinstance(variant, str) and VARIANT_NAME.fullmatch(variant)):
                problems.append(f"{where}: variant {variant!r} is not a name a runner can list ([A-Za-z0-9_]+)")
            elif variant in RESERVED_VARIANTS:
                problems.append(f"{where}: {variant!r} is a reserved variant name ({', '.join(RESERVED_VARIANTS)})")
            default = provisional[key].get((op, output))
            if default is None:
                problems.append(f"{where}: PROVISIONAL[{key}] has no entry for output {output!r} of {op}")
            if type(override) is not Override:
                problems.append(f"{where}: not an Override but {type(override).__name__}")
                continue
            if not (isinstance(override.reason, str) and override.reason.strip()):
                problems.append(f"{where}: no reason (a non-blank string), got {override.reason!r}")
            tol = override.tol
            if not (isinstance(tol, Tol) and isinstance(tol.bound, _IsClose)):
                problems.append(f"{where}: tol {tol!r} is not a Tol with an isclose bound")
            elif default is not None and tol.ref != default.ref:
                problems.append(f"{where}: judged against {tol.ref}, the table's entry against {default.ref}")
            elif tol == default:
                problems.append(f"{where}: equals the table's entry {tol!r}, so it changes nothing")
    return problems

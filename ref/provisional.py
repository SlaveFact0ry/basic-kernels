"""The limits of the reference-side checks, in one file. Every value here is provisional (CONTEXT §1.2).

Provisional: not final, reported with the stage that uses it, and changed only by a deliberate edit here
and in tests/test_provisional.py, which pins every value. These are the limits of the checks of the
reference itself, grouped by the check that uses them:

    GRADCHECK   ref/gradcheck.py         numerical vs analytic backward, float64
    CROSSCHECK  ref/crosscheck_torch.py  reference vs PyTorch, float64
    FP32_BOUND  ref/fp32_bounds.py       fp32 vs fp64 expected outputs (`python -m ref.dump --check`)

The values that compare a kernel's output with the expected outputs are not here: they live in
tests/tolerances.py.

Each value's comment gives its basis. "Reproduce:" names the command (run from the repository root) that
prints the measured figures the comment quotes, and where in its output to read them; "Arithmetic:" gives
the formula of a basis that is arithmetic. "Seed 0" figures come from the single-seed run, "seeds 0-199"
figures from the 200-seed sweep. eps = 2**-52 = 2.2e-16 (float64), u = 2**-24 (float32).

This module holds literals only: importing it needs nothing beyond the standard library and does nothing
else.
"""

# ref/gradcheck.py: pass/fail limits on the scaled error max|analytic - numerical| / scale; for the
# CONTEXT §4 rows (softmax + CE in the loss), on the residual of the corrected analytic gradient. The
# numerical gradient is a central difference with h = 1e-4 in float64: truncation error h**2 / 6 * f'''
# (h**2 = 1e-8), round-off about eps * sum|terms of f| / h (eps / h = 2.2e-12). Rows whose evaluations crossed
# a ReLU or pooling kink fail, and the sweep leaves them out of its largest values (ref/gradcheck.py,
# check_model).
GRADCHECK = {
    # Scalars linear in the checked array on the input's piece (Relu, Pooling, Affine, Convolution):
    # f''' = 0, only round-off remains. Arithmetic: 1e-9 = 450 * eps / h, room for the round-off of the
    # terms summed into f. Measured: 1.2e-11 at seed 0 (Convolution dx, dW); 9.9e-11 over seeds 0-199
    # (Convolution db, seed 141), margin 10x.
    # Reproduce: `uv run python -m ref.gradcheck`, column "error" of the round_off rows;
    # `uv run python -m ref.gradcheck --seeds 200`, table "Per limit", row round_off.
    "round_off": 1e-9,
    # Smooth nonlinear scalars (ChannelBatchNorm; SoftmaxWithLoss and the model after the §4 correction):
    # truncation h**2 / 6 * f''' relative to f'. Arithmetic: 1e-7 = 10 * h**2 allows |f'''| / |f'| up to 60
    # for inputs and parameters of order 1. Measured: 1.8e-9 at seed 0 (model dW3); 1.3e-8 over seeds 0-199
    # (model dgamma1, seed 156), margin 8x.
    # The §4 rows get no extra room: their residual meets this limit (SoftmaxWithLoss 1.6e-10 at seed 0,
    # 2.3e-10 over seeds 0-199; model db1, divided by dW1's scale, 3.4e-17 and 5.4e-11), while the raw error
    # of the standalone SoftmaxWithLoss rows stays above it (2.4e-6 at seed 0, at least 3.4e-7 over seeds
    # 0-199), so the floor shows and is not absorbed. A model row's raw error sums its examples' floors with
    # their signs and can cancel (1.3e-5 to 1.9e-5 at seed 0; down to 9.8e-10 over seeds 0-199, model db2,
    # seed 68); the limit applies to the residual, which does not depend on the floor. A backward wrong by a
    # factor 1 + d shows in a residual as about |d| (tests/test_ref_gradcheck.py), so |d| below about 1e-7
    # minus the clean residual is not seen.
    # Reproduce: `uv run python -m ref.gradcheck`, column "residual" of the §4 rows, "error" of the
    # ChannelBatchNorm rows, and "error" of the §4 rows for the raw errors;
    # `uv run python -m ref.gradcheck --seeds 200`, table "Per limit", row truncation, the per-row columns
    # "largest" and "smallest raw", and the lines "§4 rows with a nonzero true gradient".
    "truncation": 1e-7,
}

# ref/crosscheck_torch.py: pass/fail limits on the scaled error max|reference - torch| / scale (the loss rows
# and Adam's p divide by another scale, given in that module). Both sides compute the same formula in
# float64, so they differ by rounding only: a few eps times the quantity's conditioning. For a sum of K terms
# in another order the difference is about sqrt(K) * eps * R relative to the result (the worst case
# K * eps * R needs every rounding to have the same sign), with R = max_i sum|terms|_i / max|result|. R
# depends on the data and is not measured; each basis states up to which R, or like factor, the limit holds.
CROSSCHECK = {
    # No rounding: every output element is a copy of one input element or 0 (ReLU out and dx, max pooling
    # out, and its dx for windows that do not overlap, where 0 + d = d); the two sides agree bit for bit.
    # Measured: 0 at seed 0 and over seeds 0-199.
    # Reproduce: `uv run python -m ref.crosscheck_torch`, column "error" of the exact rows;
    # `uv run python -m ref.crosscheck_torch --seeds 200`, table "Per limit", row exact.
    "exact": 0.0,
    # Sums of up to K = 1728 products (Conv1's dW and db at B = 3 sum over B * 24 * 24 positions; out sums at
    # most 75 products and the bias, dx at most 750: 30 filters x 25 offsets). Arithmetic:
    # sqrt(1728) * eps = 9.2e-15, so the limit holds for R up to 108 (up to 2.6 under the worst case).
    # Measured: 2.2e-15 at seed 0 (dW); 4.9e-15 over seeds 0-199 (db, seed 149), margin 206x.
    # Reproduce: `uv run python -m ref.crosscheck_torch`, column "error" of the conv rows;
    # `uv run python -m ref.crosscheck_torch --seeds 200`, table "Per limit", row conv.
    "conv": 1e-12,
    # Overlapping windows (3x2, stride 1): a dx element sums at most 6 dout values. Arithmetic: two summation
    # orders differ by at most 2 * 5 * eps * sum|terms| <= 60 * eps * max|dout| = 1.3e-14 (taking
    # max|dx| ~ max|dout|). Measured: 1.5e-16 at seed 0; 3.5e-16 over seeds 0-199 (seed 42), margin 57x.
    # Reproduce: `uv run python -m ref.crosscheck_torch`, column "error" of the pool_overlap rows;
    # `uv run python -m ref.crosscheck_torch --seeds 200`, table "Per limit", row pool_overlap.
    "pool_overlap": 2e-14,
    # Each channel reduces over M = N * H * W <= 1728 elements (B = 3, 24x24): the mean and the variance
    # forward, two sums backward, dgamma and dbeta. Arithmetic: as conv, sqrt(1728) * eps = 9.2e-15, so the
    # limit holds for R up to 108. Measured: 2.8e-15 at seed 0 (dbeta); 5.8e-15 over seeds 0-199 (dbeta,
    # seed 180), margin 173x.
    # Reproduce: `uv run python -m ref.crosscheck_torch`, column "error" of the batch_norm rows;
    # `uv run python -m ref.crosscheck_torch --seeds 200`, table "Per limit", row batch_norm.
    "batch_norm": 1e-12,
    # dx = (y - onehot(t)) / B, y = softmax: each y rounds to about 11 eps relative (exp, a 10-term sum, a
    # division) on either side, so the two differ by about 2 * 11 * eps * max(y) / B; the error divides by
    # max|dx|, smaller than max(y) / B by F = max(y) / (B * max|dx|) when y is close to one-hot.
    # Arithmetic: 2 * 11 * eps * F = 4.9e-15 * F, so the limit holds for F up to 20. Measured: 3.3e-16 at
    # seed 0; 1.9e-15 over seeds 0-199 (seed 140), margin 54x.
    # Reproduce: `uv run python -m ref.crosscheck_torch`, column "error" of the softmax_ce_dx rows;
    # `uv run python -m ref.crosscheck_torch --seeds 200`, table "Per limit", row softmax_ce_dx.
    "softmax_ce_dx": 1e-13,
    # The loss row: |(L_torch - L_ref) - prediction| / (1 + |L_torch|). Each per-example loss rounds to about
    # 15 eps * (1 + |log y_t|) on either side (the softmax's relative rounding becomes absolute under the
    # log; log and log_softmax round relative to |log y_t|), so does their mean, and the two losses differ by
    # up to 30 eps * (1 + |L|); the prediction's own rounding (eps * prediction) is negligible. Arithmetic:
    # 30 * eps = 6.7e-15. Measured: 1.3e-16 at seed 0; 3.3e-16 over seeds 0-199 (seed 11), margin 30x;
    # |measured - predicted| / predicted at most 3.7e-10 at seed 0 and 2.1e-9 over seeds 0-199.
    # Reproduce: `uv run python -m ref.crosscheck_torch`, column "error" of the ce_loss rows and column
    # "relative" of the softmax+CE loss rows; `uv run python -m ref.crosscheck_torch --seeds 200`, table
    # "Per limit", row ce_loss, and the softmax+CE line under "Loss rows: largest |measured - predicted|".
    "ce_loss": 1e-14,
    # p - p_0, divided by its own scale max|p_t - p_0|. The two sides round the update differently, so each
    # step can leave their p on neighbouring doubles: at most ulp(|p|) <= 2**-50 = 8.9e-16 per step while
    # |p| < 8 (p_0 ~ N(0, 1): |p_0| >= 8 has probability 1.2e-15 per element; 10 steps move p by about
    # 10 * lr = 0.01). The scale is at least lr = 1e-3 (in exact arithmetic step 1 moves every element by
    # lr * sign(g)). Arithmetic: 10 steps * 8.9e-16 / 1e-3 = 8.9e-12. Measured: 2.2e-13 at seed 0;
    # 3.0e-13 over seeds 0-199 (seed 154), margin 34x.
    # Reproduce: `uv run python -m ref.crosscheck_torch`, column "error" of the Adam "p - p_0" row;
    # `uv run python -m ref.crosscheck_torch --seeds 200`, table "Per limit", row adam_p.
    "adam_p": 1e-11,
    # m and v: elementwise recurrences, about 2 roundings per step of size eps * max|g|, so 20 eps * max|g|
    # over 10 steps; with random signs of g, max|m| of a tensor can fall below max|g| by a factor F (v has no
    # cancellation). Arithmetic: 20 * eps * F = 4.4e-15 * F, so the limit holds for F up to 22. Measured:
    # 5.4e-16 at seed 0 (v); 6.8e-16 over seeds 0-199 (m, seed 171), margin 147x.
    # Reproduce: `uv run python -m ref.crosscheck_torch`, column "error" of the Adam m and v rows;
    # `uv run python -m ref.crosscheck_torch --seeds 200`, table "Per limit", row adam_state.
    "adam_state": 1e-13,
    # SimpleConvNetBN at its default sizes, B <= 3: the loss row (as ce_loss) and every parameter gradient
    # (db1 divided by dW1's scale). Each value ends a chain of reductions that each side computes in its own
    # order; dW1 and db1 end the longest, 11 reductions, each counted once: forward 6, Conv1 (K = 25),
    # BatchNorm1's mean and its variance (M = B * 24 * 24 <= 1728 each), Affine1 (K = 4320), Affine2
    # (K = 100), the softmax sum (10); backward 5, Affine2 dx (10), Affine1 dx (100), BatchNorm1's two sums
    # (M each), Conv1's dW1 or db1 (M). A difference made early is carried along and adds to the later ones.
    # Arithmetic: sqrt(K) * eps * R <= 1.5e-14 * R per reduction for K <= 4320, 11 * 1.5e-14 * R =
    # 1.6e-13 * R, so the limit holds for R up to 6 on average per reduction. The loss row adds the logits'
    # difference to ce_loss's 30 eps * (1 + |L|): the loss moves by at most sum_j |y_j - onehot(t)_j| <= 2
    # times the largest logit difference. Measured: 6.7e-15 at seed 0 (db1); 4.5e-14 over seeds 0-199 (db1,
    # seed 153), margin 22x; the loss rows alone 2.5e-16 at seed 0 and 1.2e-15 over seeds 0-199 (margin
    # 837x), with |measured - predicted| / predicted at most 7.3e-10 at seed 0 and 4.1e-9 over seeds 0-199.
    # Reproduce: `uv run python -m ref.crosscheck_torch`, column "error" of the SimpleConvNetBN rows and
    # column "relative" of its loss rows; `uv run python -m ref.crosscheck_torch --seeds 200`, table
    # "Per limit", row model, the per-quantity row "SimpleConvNetBN loss", and the SimpleConvNetBN line under
    # "Loss rows: largest |measured - predicted|".
    "model": 1e-12,
}

# ref/fp32_bounds.py: the parameters of the bound on |fp32 - fp64| that `python -m ref.dump --check`
# applies to every expected output with a bound (the model is in that module's docstring).
FP32_BOUND = {
    # Multiplier of the probabilistic bound lambda * u * sqrt(sum (c_r v_r)**2): if the roundings are
    # independent with mean zero, an element exceeds it with probability at most 2 exp(-lambda**2 / 2)
    # (Hoeffding). Arithmetic: 2 exp(-8**2 / 2) = 2.5e-14 per element, so over the N elements that --check
    # holds to a bound the chance that any exceeds it is at most N * 2.5e-14. The dump at B = 100 and 128
    # has N = 28,324,064 (7.2e-7): the sum over its 64 case manifests (cases/<op>/<case>/manifest.json) of
    # the product of each "expected" output's "shape", leaving out the EXACT outputs (ReLU, im2col, max
    # pooling, int_bias_add, and col2im without overlapping windows); 52,362,104 with them. A larger lambda
    # only makes the check blind to larger errors; a smaller one makes a correct float32 run fail now and
    # then.
    "lambda": 8.0,
    # Error of NumPy's float32 exp in units of u |result|: a vectorised approximation, not correctly rounded.
    # Measured over every float32 input of the softmax's range [-87.3, 0] (where the result is a normal
    # float32; EXP_LOG_RANGES in ref/fp32_bounds.py) against float64 exp: at most 3.568 u (2.541 ULP), with
    # NumPy 2.5.5 running X86_V3 (AVX2) code; 6 allows 1.68 times that. Another NumPy or CPU may run other
    # code, which the same command measures.
    # Reproduce: `uv run python -m ref.fp32_bounds`, line "exp on [-87.3, 0] (...): at most ... u |exp|";
    # the NumPy version and its exp code: cases/environment.json, keys "numpy" and "numpy_dispatch", written
    # by `uv run python -m ref.dump --batch 100 --batch 128 --out cases`.
    "exp": 6.0,
    # The same for NumPy's float32 log. Measured over every float32 input of log(y + 1e-7)'s range [1e-7, 2]
    # against float64 log: at most 4.577 u (3.832 ULP); 8 allows 1.75 times that.
    # Reproduce: `uv run python -m ref.fp32_bounds`, line "log on [1e-07, 2] (...): at most ... u |log|".
    "log": 8.0,
    # The bounds are first order; the slack covers what that leaves out, within 1e-3 of the bound.
    # Arithmetic: for a chain of n roundings (a sum of K terms has n = K - 1), the worst-case bound's
    # second-order term is about n u / 2 of it ((1 + u)**n - 1 = n u (1 + (n - 1) u / 2 + ...)), at most 1e-3
    # for n up to 2e-3 / u = 3.4e4 and 2.2e-3 at n = 73,728 (B = 128 * 576); with independent roundings the
    # second-order term is about sqrt(n / 2) u of the first-order one, 1.1e-5 at n = 73,728; the float64
    # run's own error is 2**-53 / 2**-24 = 2**-29 = 1.9e-9 of the bound. ref/fp32_bounds.py bounds every sum
    # by min(worst case, probabilistic). For the sums of the ops (_accumulation, _gemm) the probabilistic
    # one takes the squared partial sums in index order plus K (K + 1 for rounded products) times the squared
    # terms; with K >= 133 terms it is the smaller whatever the terms (it is at most lambda sqrt(2K + 5)
    # sum|t|, the worst case at least (K - 1) sum|t|), except BatchNorm backward's dmu, whose extra roundings
    # are of b and e2, not of its terms. col2im with overlapping windows (_col2im) sums at most 25 values per
    # element in the fixed order of the book's loop over filter offsets: its worst case is (count - 1) sum|t|
    # and its probabilistic one takes the squared partial sums in that order alone, with no term for other
    # orders. So the long sums of the cases (K = 4320 and B * 576) are bounded probabilistically, and the
    # worst case can be the smaller only for sums of fewer than 133 terms (on the dump: 10, 25, 100 and B
    # terms, col2im's at most 25 values) and for the few fixed roundings per element.
    # Covered: the float64 run's error, the probabilistic bound's second-order terms, and the worst case's
    # for chains of up to 3.4e4 roundings. Not covered: the worst case's second-order term of a longer chain
    # (dmu, if its extra roundings outweighed its terms so that the worst case applied); a rounding the model
    # misses; biased or correlated roundings (the probabilistic bound assumes independent ones); the lambda
    # tail (2.5e-14 per element, see lambda); underflow (a subnormal intermediate).
    "slack": 1.001,
}

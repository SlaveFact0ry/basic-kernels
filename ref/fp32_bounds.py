"""How far each fp32 expected output may be from the fp64 one: a bound on the float32 rounding error of
the reference, element by element, for `python -m ref.dump --check` (a check the repository owner
required: the fp32 expected outputs must agree with the fp64 ones within float32 precision).

Both files come from the same stored inputs (CONTEXT §6): fp64 is the reference run on them raised to
float64, fp32 the same reference run on them as stored. So fp32 - fp64 is the rounding error of the
float32 run (the float64 run's own error is about 2**-29 of it). bounds(op, ...) returns, for each
expected output, either EXACT or an array b of the output's shape with |fp32 - fp64| <= b required
element by element.

The model. Every float32 +, -, *, / and sqrt is correctly rounded: it returns v (1 + d) with |d| <= u =
2**-24, v the exact result of the operation on its (computed) operands. NumPy's float32 exp and log are
vectorised approximations, not correctly rounded; their error is taken as at most FP32_BOUND "exp" and
"log" (ref/provisional.py) times u |v|. To first order, an output's error is the sum over the run's
roundings r of c_r d_r v_r, with c_r the output's sensitivity to the r-th computed value; this module
evaluates the v_r and c_r in float64 from the stored inputs (and the fp64 outputs), following the
reference's lines (named at each op), and bounds the sum in one of two ways:

- worst case: u * sum |c_r v_r|. Used for the roundings that are few and fixed per element (an
  elementwise formula; the divisions and square roots that turn a channel's sums into statistics).
- probabilistic: lambda * u * sqrt(sum (c_r v_r)**2). If the roundings' d_r are independent with mean
  zero (the model of Higham and Mary, "A new approach to probabilistic rounding error analysis", SIAM
  J. Sci. Comput. 41 (2019)), Hoeffding's inequality says that the error exceeds this with probability
  at most 2 exp(-lambda**2 / 2). Used for accumulations (sums of many terms), where the worst case
  grows like K times the probabilistic one and would allow errors far above what float32 gives.

A sum of K terms t_k (_accumulation, _gemm) takes the smaller of the worst case (K - 1) sum |t| (+ sum |t|
if the terms are rounded products), which holds in any summation order, and the probabilistic bound with
sum s**2 + K sum t**2 (+ sum t**2 for rounded products) under the square root, s the partial sums in
index order. The partial sums that are actually rounded depend on the order of the additions, which is
NumPy's (row by row along axis 0, pairwise along a contiguous axis) or BLAS's (blocked; not known here),
and the bound must not depend on it. If the terms had independent random signs, a partial sum over a set
of terms would have E[s**2] = the sum of t**2 over the set; in any order of pairwise additions a term is
in at most K - 1 of the K - 1 partial sums, so E[sum s**2] <= (K - 1) sum t**2 for every order, which the
K sum t**2 term covers. The index-order sum s**2 covers terms without random signs (a common sign or mean
makes the partial sums grow like k times the mean in any order). The index-order partial sums alone are
not enough: at single elements of a BLAS product they can stay small by chance where the partial sums
of the library's order do not. A GEMM is modelled without fused multiply-add (each product rounded);
FMA only removes roundings.

Scalars that the float32 run rounds (saxpy's a, Adam's lr_t, one_minus_beta1 and one_minus_beta2 against
the float64 run's 1 - beta, the constants 1e-7 and 1e-6, BatchNorm's 2.0 / batch_size) differ from the
float64 run's by an amount the model adds exactly (|a32 - a| |x|, ...), or bounds by u times the value
where the float64 value is not in the manifest (Adam's float64 lr_t, whose float32 rounding lr_t is).

The bounds are first order: they leave out terms of order u**2 times the number of roundings, which
FP32_BOUND "slack" (ref/provisional.py) covers, and they assume that no float32 value underflows or
overflows (true for the cases of ref/case_spec.py; a subnormal intermediate would make the bound too
small, so the check would fail rather than pass).

Exact outputs (EXACT): the output is the input values moved, selected or zeroed (ReLU, im2col, max
pooling, and col2im or max-pooling backward when the windows do not overlap, so that every output
element is 0 + one value), or one correctly rounded operation on float32 operands (int_bias_add's
x + b). Tied maxima in a pooling window (ref/case_spec.py's POOL_X) do not change this: both runs see
the same float32 values, so np.argmax picks the same first maximum in both, and the gradient is moved,
not divided. In both cases the float32 run gives exactly float32(fp64): for one operation because float64
has at least 2 * 24 + 2 significand bits, so rounding to float64 first and then to float32 gives the
correctly rounded float32 result (Figueroa, "When is double rounding innocuous?", SIGNUM Newsl. 30
(1995)). The check then requires fp32 == float32(fp64) bit for bit.

What the check establishes, and what it does not. It establishes that every fp32 file is within the
float32 rounding error that the reference's own computation can have against its fp64 file. It does
not check that the computation is right: both files come from the same reference, whose correctness
rests on S1 (the gradient check, the PyTorch cross-check, the upstream bit comparison). And it cannot
see what is smaller than the bound:
- a change of algorithm whose effect stays within the float32 error of the reference. The bound of
  BatchNorm's forward outputs in the channels with large |mean| / std is dominated by the error of
  the float32 mean (see _batch_statistics): about lambda u (|m| / sd) sqrt(n / 3) times |gamma| in
  out, which for |m| / sd = 45 (the stress case's largest, ref/case_spec.py) and n = 128 * 576 is
  3.4e-3 |gamma|, so a change of out in those channels below about that is not visible there. (The
  backward pass takes mean and var as inputs, so its bounds carry no error of the statistics.) For the
  wrong float32 BatchNorm forward passes that `python -m tests.fp32_candidates` measures, its "÷ bound"
  column (per output) shows, at B = 100 and 128, which bound catches which (tests/test_fp32_candidates.py,
  test_bn_bound_cannot_tell_some_wrong_batchnorms_from_rounding):
  - out's bound catches epsilon 1e-5, epsilon 0 (benign case only), the one-pass variance with
    sequential sums (stress), statistics over all channels or per feature, a missing gamma and a missing
    mean subtraction; it lets through the unbiased variance, a var output with epsilon added, and in the
    stress case epsilon 0 and the one-pass variance with pairwise sums;
  - var's bound catches the one-pass variance with sequential sums (stress), with pairwise sums only
    marginally (÷ bound 1.1 to 2.2 at B = 100 and 128 over seeds 0 to 4, `python -m tests.fp32_candidates --op op03_bn_fwd --seed 0 --seed 1 --seed 2 --seed 3 --seed 4`), a var
    output with epsilon added (benign only) and statistics over all channels or per feature; it lets
    through the unbiased variance;
  - mean's bound catches only statistics over all channels: every other one leaves mean exact.
  So no bound tells the unbiased variance from rounding, nor, in the stress case, epsilon 0 or a var
  output with epsilon added. (In the benign case a one-pass variance is exact, the sums being exact.)
  The report's table shows, per
  output, "its bound" (the loosest elements' bound relative to the output's largest value) and the
  minimum and median of bound / |fp64| over the elements: a relative change below the minimum is
  visible at no element, one below the median is not visible at a typical element;
- whether an fp32 file was computed in float32 at all: the fp64 result rounded to float32 differs
  from fp64 by at most u |fp64|, which every bound allows (and, for EXACT outputs, is the required
  value), so a file cast from fp64 passes. test_fp32_files_are_not_rounded_float64_results in
  tests/test_dump.py tells the dump's files from such a cast.
"""

import argparse
import sys

import numpy as np

from ref import provisional
from ref.dlfs.optimizer import Adam

U = 2.0**-24  # unit roundoff of float32 (round to nearest)

# The bound's tolerance-like parameters (lambda, exp, log, slack) are provisional (CONTEXT §1.2) and kept
# with their basis in ref/provisional.py (FP32_BOUND), not here.

# Constants of the book's formulas that the float32 run rounds to float32 (not params; ref/case_spec.py).
ADAM_EPS = Adam().eps  # 1e-7, Adam.__init__'s default, which the reference uses
CE_DELTA = 1e-7        # cross_entropy_error: log(y + 1e-7)
BN_EPS = 10e-7         # ChannelBatchNorm: sqrt(var + 10e-7)

EXACT = "exact"


class ModelError(Exception):
    """The case is outside what the op's model covers (the check reports it; it does not pass)."""


def _f32(value):
    """value as the float32 run sees a Python float scalar (NumPy 2 casts it to the array's float32)."""
    return float(np.float32(value))


def _accumulation(terms, axis=0, rounded=False, local=None):
    """Bound / u on the rounding error of summing terms along axis (see the module docstring).

    rounded: the terms are rounded products (one more rounding each). local: (worst, squares), extra
    per-element roundings that feed the sum (summed along axis, worst case linearly, squares under the
    square root), e.g. the roundings that made each term.
    """
    k = terms.shape[axis]
    worst = (k - 1 + rounded) * np.sum(np.abs(terms), axis=axis)
    squares = (np.sum(np.square(np.cumsum(terms, axis=axis)), axis=axis)
               + (k + rounded) * np.sum(np.square(terms), axis=axis))
    if local is not None:
        worst = worst + np.sum(local[0], axis=axis)
        squares = squares + np.sum(local[1], axis=axis)
    return np.minimum(worst, provisional.FP32_BOUND["lambda"] * np.sqrt(squares))


def _gemm(a, b):
    """Bound / u on the rounding error of the float32 product a @ b (a (M, K), b (K, N), float64): an
    accumulation of rounded products for each element. Worst case K (|a| @ |b|); the squares of the
    terms are (a**2) @ (b**2); the index-order partial sums are accumulated in blocks of k, so that no
    more than about 4M of them are held at once.
    """
    k = a.shape[1]
    worst = k * (np.abs(a) @ np.abs(b))
    squares = (k + 1) * (np.square(a) @ np.square(b))
    carry = np.zeros((a.shape[0], b.shape[1]))
    block = max(1, (1 << 22) // max(1, a.shape[0] * b.shape[1]))
    for start in range(0, k, block):
        stop = min(k, start + block)
        partial = np.cumsum(a.T[start:stop, :, None] * b[start:stop, None, :], axis=0) + carry
        squares += np.sum(np.square(partial), axis=0)
        carry = partial[-1]
    return np.minimum(worst, provisional.FP32_BOUND["lambda"] * np.sqrt(squares))


# ---------------------------------------------------------------------------------------------------
# The ops (ref/case_spec.py). Each takes (inputs, params, fp64): float inputs as float64, labels as
# stored; the manifest's params; the fp64 expected outputs. It returns {output: bound / u or EXACT}.


def _exact(*names):
    return lambda inputs, params, fp64: dict.fromkeys(names, EXACT)


def _non_overlapping(height, width, stride):
    """True when windows of height x width at this stride do not overlap."""
    return stride >= height and stride >= width


def _saxpy(inputs, params, fp64):
    """y = a * x + y: two roundings (a * x, then + y); the float32 run multiplies by float32(a)."""
    a, x, y_new = params["a"], inputs["x"], fp64["y"]
    return {"y": np.abs(a * x) + np.abs(y_new) + abs(_f32(a) - a) * np.abs(x) / U}


def _adam(inputs, params, fp64):
    """Adam.update (CONTEXT §4) on one tensor, line by line:
        m += c1 * (g - m)            roundings: g - m, c1 * (.), m + (.)
        v += c2 * (g * g - v)        roundings: g * g, (.) - v, c2 * (.), v + (.)
        p -= lr_t * m / (sqrt(v) + eps)   roundings: lr_t * m, sqrt, + eps, /, p - (.)
    The float32 run uses one_minus_beta1, one_minus_beta2 and lr_t of the manifest and float32(eps);
    the float64 run 1 - beta1, 1 - beta2 (exact differences added), its own lr_t (of which lr_t is the
    float32 rounding, so at most u |lr_t| away) and eps. Errors of m and v carry into p.
    """
    p, g, m, v = (inputs[name] for name in ("p", "g", "m", "v"))
    c1, c2, lr = params["one_minus_beta1"], params["one_minus_beta2"], params["lr_t"]
    c1_64, c2_64 = 1.0 - params["beta1"], 1.0 - params["beta2"]

    d = g - m
    t1 = c1_64 * d
    m_new = fp64["m"]
    bound_m = c1 * np.abs(d) + np.abs(t1) + np.abs(m_new) + abs(c1 - c1_64) * np.abs(d) / U

    e = g * g
    f = e - v
    t2 = c2_64 * f
    v_new = fp64["v"]
    bound_v = c2 * e + c2 * np.abs(f) + np.abs(t2) + np.abs(v_new) + abs(c2 - c2_64) * np.abs(f) / U

    r = np.sqrt(v_new)
    den = r + ADAM_EPS
    num = lr * m_new
    q = num / den
    with np.errstate(divide="ignore", invalid="ignore"):  # r = 0 only where bound_v = 0
        root = np.sqrt(bound_v / U)  # |sqrt(v + e) - sqrt(v)| <= sqrt(|e|), also at v = 0
        sqrt_carry = np.where(r > 0, np.minimum(bound_v / (2 * r), root), root)
    bound_den = r + sqrt_carry + den + abs(_f32(ADAM_EPS) - ADAM_EPS) / U
    bound_q = (2 * np.abs(num) + lr * bound_m) / den + np.abs(q) * bound_den / den + np.abs(q)
    bound_p = np.abs(fp64["p"]) + bound_q
    return {"p": bound_p, "m": bound_m, "v": bound_v}


def _softmax_ce(inputs, params, fp64):
    """SoftmaxWithLoss forward and backward (ref/dlfs/functions.py softmax, cross_entropy_error):
        xs = x - max(x)   e = exp(xs)   S = sum_j e   y = e / S
        loss = -sum_b log(y[b, t_b] + 1e-7) / B        dx = (y - onehot(t)) / B
    max is exact; the row sum of 10 nonnegative terms is bounded in any order; the batch sum of the logs
    as an accumulation.
    """
    x, t = inputs["x"], inputs["t"].astype(np.int64)
    batch, classes = x.shape
    xs = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(xs)
    s = np.sum(e, axis=1, keepdims=True)
    y = e / s
    rows = np.arange(batch)

    bound_e = e * (np.abs(xs) + provisional.FP32_BOUND["exp"])
    bound_s = _accumulation(e, axis=1)[:, None] + np.sum(bound_e, axis=1, keepdims=True)
    bound_y = y + bound_e / s + y * bound_s / s

    z = y[rows, t] + CE_DELTA
    logs = np.log(z)
    bound_z = bound_y[rows, t] + z + abs(_f32(CE_DELTA) - CE_DELTA) / U
    bound_logs = bound_z / z + provisional.FP32_BOUND["log"] * np.abs(logs)
    loss = fp64["loss"]
    bound_loss = (_accumulation(logs) + np.sum(bound_logs)) / batch + np.abs(loss)

    onehot = np.zeros_like(y)
    onehot[rows, t] = 1.0
    bound_dx = bound_y / batch + onehot * np.abs(y - 1.0) / batch + np.abs(fp64["dx"])
    return {"loss": np.broadcast_to(bound_loss, loss.shape).copy(), "dx": bound_dx}


def _bn_rows(array):
    """(N, C, H, W) -> (N*H*W, C), as ChannelBatchNorm transposes its input and dout."""
    return array.transpose(0, 2, 3, 1).reshape(-1, array.shape[1])


def _bn_nchw(rows, shape):
    n, c, h, w = shape
    return rows.reshape(n, h, w, c).transpose(0, 3, 1, 2)


class _Statistics:
    """ChannelBatchNorm's per-channel statistics for x (N, C, H, W), in float64, and bounds on the float32
    run's errors in them (absolute, not divided by u), per channel: mu, var and std = sqrt(var + 1e-6),
    with xc = X - mu and xn = xc / std over the channel's n = N*H*W rows X.

    std's error: the + 1e-6 rounding (and float32(1e-6) for 1e-6) and var's error, both through
    d std / d var = 1 / (2 std), and the sqrt rounding.
    """

    def __init__(self, x, mu, var, mu_err, var_err):
        self.shape = x.shape
        rows = _bn_rows(x)
        self.n = rows.shape[0]
        self.mu, self.var = mu, var
        self.xc = rows - mu
        self.std = np.sqrt(var + BN_EPS)
        self.xn = self.xc / self.std
        self.mu_err, self.var_err = mu_err, var_err
        eps_err = abs(_f32(BN_EPS) - BN_EPS)
        self.std_err = U * self.std + (var_err + U * (var + BN_EPS) + eps_err) / (2 * self.std)


def _batch_statistics(x):
    """_Statistics of the batch x itself, as ChannelBatchNorm.__forward (train_flg=True) computes them.

    The float32 run computes, per channel over its n = N*H*W values X_k:
        mu = sum_k X_k / n          (x.mean: a sum in index order, then one division)
        xc = X - mu                 var = sum_k xc_k**2 / n          std = sqrt(var + 1e-6)

    Error of mu: the sum's roundings are an accumulation of the X_k. For a channel with mean m and
    standard deviation sd, |m| >> sd, the partial sums grow like k m, so sum_k s_k**2 = m**2 n**3 / 3 and
    the probabilistic term is lambda u |m| sqrt(n / 3) (the worst case u sum|X| = u n |m| is larger). The
    rounding errors are independent, with mean zero, as long as the X_k vary by more than the partial
    sums' ULP, at most 2 u n |m|. That holds for sure while |m| / sd is below 1 / (2 u n) (114 at
    n = 128 * 576), a conservative limit: the roundings become biased, and the error grows like n rather
    than sqrt(n), only somewhat higher (several times this limit, as observed), but the model does not
    know where, so beyond the limit it gives no bound: such a case raises ModelError. Within it the
    float32 mean is off by about u |m| sqrt(n) / 3 (one standard deviation, d
    uniform on [-u, u]), and every xc_k of the channel by the same amount: relative to sd,
    u (|m| / sd) sqrt(n) / 3, which is 2.4e-4 for |m| / sd = 45 (the stress case's largest,
    ref/case_spec.py) and n = 128 * 576, and grows with both. (On the stress case's grid the sums are
    exact, so the actual error is 0 there; the bound does not assume that.) out moves by gamma / sd
    times that (d out / d mu = -gamma / std). The bound allows lambda sqrt(3) = 13.9 times that
    standard deviation. The forward
    pass's output mean is this mu (ChannelBatchNorm with momentum 0 returns it unchanged,
    ref/case_spec.py), so mu's bound is also mean's.

    Error of var: xc enters squared, so mu's error changes var only in second order (sum_k xc_k = 0):
    by mu_err**2, added here; the roundings of xc_k (2 q_k in q_k = xc_k**2), of q_k itself, the sum of
    the q_k (an accumulation) and the division make the rest. This is also the bound of the output var.
    Where |m| / sd is large, the mu_err**2 term can be a large part of the var bound, while the square
    of mu's actual error is typically 13.9**2 = 190 times smaller than that term (the probabilistic
    bound on mu's error allows 13.9 standard deviations); so the var bound is looser in those channels
    than in the others.
    """
    rows = _bn_rows(x)
    n = rows.shape[0]
    mu = np.mean(rows, axis=0)
    q = np.square(rows - mu)
    var = np.mean(q, axis=0)
    biased = 2 * U * n * np.abs(mu) >= np.sqrt(var)
    if biased.any():
        raise ModelError(f"BatchNorm channel {int(np.argmax(biased))}: |mean| / std is beyond 1 / (2 u n), where "
                         "a float32 sum's roundings are biased and the model has no bound")
    mu_err = U * (_accumulation(rows) / n + np.abs(mu))
    var_sum = _accumulation(q, local=(3 * q, 5 * np.square(q)))
    var_err = U * (var_sum / n + var) + np.square(mu_err)
    return _Statistics(x, mu, var, mu_err, var_err)


def _supplied_statistics(x, mean, var):
    """_Statistics with mean and var given as inputs (op03_bn_bwd): both runs use the same float32
    values (raised exactly to float64 in the fp64 run), so mu and var have no error; only std's
    + 1e-6 and sqrt roundings remain. The float32 run's xc = x - mean is rounded per element, which
    _bn_bwd counts with the other per-element roundings."""
    zero = np.zeros_like(mean)
    return _Statistics(x, mean, var, zero, zero)


def _bn_fwd(inputs, params, fp64):
    """out = gamma * xn + beta, xn = xc / std (ChannelBatchNorm.__forward). Per element: xc_k, xn_k,
    gamma * xn_k and + beta are rounded; mu's and std's errors are common to the channel:
    d out / d mu = -gamma / std, d out / d std = -gamma xn / std. mean and var: mu's and var's bounds
    (_batch_statistics)."""
    stats = _batch_statistics(inputs["x"])
    gamma = inputs["gamma"]
    g_xn = np.abs(gamma * stats.xn)
    out = _bn_rows(fp64["out"])
    bound = (np.abs(gamma) / stats.std * stats.mu_err + g_xn / stats.std * stats.std_err) / U \
        + 3 * g_xn + np.abs(out)
    return {"out": _bn_nchw(bound, stats.shape), "mean": stats.mu_err / U, "var": stats.var_err / U}


def _bn_bwd(inputs, params, fp64):
    """ChannelBatchNorm.__backward with the given mean and var (ref/case_spec.py sets up xc = x - mean,
    std = sqrt(var + 1e-6), xn = xc / std from them), per channel over its n rows (D = dout's rows):
        dbeta = sum D                     dgamma = sum xn * D
        a = gamma * D   b = a / std   G = sum (a * xc) / (std * std)   dvar = -G / (2 std)
        dxc = b + (2.0 / n) * xc * dvar   dmu = sum dxc   dx = dxc - dmu / n

    The statistics are inputs (_supplied_statistics), so mu has no error and std only its own two
    roundings; the general sensitivities to both are kept below (an error of mu enters with 0).
    Channel-common errors enter each output with the sensitivity derived by hand from these lines
    (first order, xc_k -> xc_k - e for an error e of mu, std -> std + e for an error of std):
    - mu: dgamma by -dbeta / std; dx_k by xc_k A / (n std**3), A = sum a (the shifts of xc cancel
      in dx = dxc - dmu / n except through G);
    - std: dgamma by -dgamma / std; dx_k by -(b_k - A / (n std) + 3 (2/n) xc_k dvar) / std;
    - G (its own roundings): dx_k by -xn_k / n;  dmu (its own roundings): dx_k by -1 / n.
    Per-element roundings: in dgamma xc_k, xn_k and xn_k * D_k (3 |xn_k D_k|, summed with the sum's
    roundings); in G a_k, xc_k, a_k * xc_k and / (std std) (4 each); in dmu a_k, b_k (2 |b_k|), xc_k,
    (2/n) xc_k, (.) dvar (3 |e2_k|, e2 = (2/n) xc dvar) and b + e2; on dx_k itself also dvar's
    division (|e2_k|), dmu / n and the final subtraction. The float32 run's 2.0 / n is float32(2/n).
    """
    stats = _supplied_statistics(inputs["x"], inputs["mean"], inputs["var"])
    gamma = inputs["gamma"]
    rows, std, xc, xn = stats.n, stats.std, stats.xc, stats.xn
    D = _bn_rows(inputs["dout"])
    dbeta, dgamma = fp64["dbeta"], fp64["dgamma"]

    bound_dbeta = _accumulation(D)
    p = xn * D
    bound_dgamma = (np.abs(dbeta) / std * stats.mu_err + np.abs(dgamma) / std * stats.std_err) / U \
        + _accumulation(p, rounded=True, local=(2 * np.abs(p), 2 * np.square(p)))

    a = gamma * D
    b = a / std
    total_a = gamma * dbeta
    g = a * xc / np.square(std)
    big_g = np.sum(g, axis=0)
    dvar = -big_g / (2 * std)
    cst = 2.0 / rows
    e2 = cst * xc * dvar
    dxc = b + e2
    dmu = np.sum(dxc, axis=0)
    dx = _bn_rows(fp64["dx"])

    big_g_err = _accumulation(g, rounded=True, local=(3 * np.abs(g), 3 * np.square(g))) + np.abs(big_g)
    dmu_local = 2 * np.abs(b) + 3 * np.abs(e2), 2 * np.square(b) + 3 * np.square(e2)
    dmu_err = _accumulation(dxc, rounded=True, local=dmu_local)
    coef_mu = np.abs(xc * total_a) / (rows * std**3)
    coef_std = np.abs(b - total_a / (rows * std) + 3 * e2) / std
    bound_dx = (coef_mu * stats.mu_err + coef_std * stats.std_err) / U \
        + np.abs(xn) / rows * big_g_err + dmu_err / rows \
        + abs(_f32(cst) - cst) * np.abs(xc * dvar) / U \
        + 2 * np.abs(b) + 4 * np.abs(e2) + np.abs(dxc) + np.abs(dmu) / rows + np.abs(dx)
    return {"dx": _bn_nchw(bound_dx, stats.shape), "dgamma": bound_dgamma, "dbeta": bound_dbeta}


def _bias_grad(inputs, params, fp64):
    """db = np.sum(dout, axis=0): an accumulation of the rows."""
    return {"db": _accumulation(inputs["dout"])}


def _gemm_tn(inputs, params, fp64):
    """c = a.T @ b (BLAS)."""
    return {"c": _gemm(inputs["a"].T, inputs["b"])}


def _gemm_nt(inputs, params, fp64):
    """c = a @ b.T (BLAS)."""
    return {"c": _gemm(inputs["a"], inputs["b"].T)}


def _gemm_nn(inputs, params, fp64):
    """c = a @ b (BLAS)."""
    return {"c": _gemm(inputs["a"], inputs["b"])}


def _col2im(inputs, params, fp64):
    """col2im (ref/dlfs/util.py): img[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x] for the
    filter offsets (y, x) in order. Without overlap every element is 0 + one value: EXACT. With
    overlap an element sums up to filter_h * filter_w values in that order: an accumulation, with its
    partial sums taken in that order."""
    fh, fw, stride, pad = (params[name] for name in ("filter_h", "filter_w", "stride", "pad"))
    if _non_overlapping(fh, fw, stride):
        return {"dx": EXACT}
    n, c, h, w = fp64["dx"].shape
    out_h = (h + 2 * pad - fh) // stride + 1
    out_w = (w + 2 * pad - fw) // stride + 1
    col = inputs["dcol"].reshape(n, out_h, out_w, c, fh, fw).transpose(0, 3, 4, 5, 1, 2)
    size = (n, c, h + 2 * pad + stride - 1, w + 2 * pad + stride - 1)
    img, abs_sum, squares, count = np.zeros(size), np.zeros(size), np.zeros(size), np.zeros(size)
    for y in range(fh):
        for x in range(fw):
            window = (slice(None), slice(None), slice(y, y + stride * out_h, stride),
                      slice(x, x + stride * out_w, stride))
            img[window] += col[:, :, y, x]
            abs_sum[window] += np.abs(col[:, :, y, x])
            squares[window] += np.square(img[window])
            count[window] += 1
    crop = (slice(None), slice(None), slice(pad, h + pad), slice(pad, w + pad))
    worst = np.maximum(count[crop] - 1, 0) * abs_sum[crop]
    return {"dx": np.minimum(worst, provisional.FP32_BOUND["lambda"] * np.sqrt(squares[crop]))}


def _maxpool_bwd(inputs, params, fp64):
    """Pooling.backward: dout scattered to the argmax positions (the first maximum of each window, also
    where maxima are tied), then col2im. Without overlap every element is 0 + one value (dout or 0):
    EXACT; the model has nothing for overlapping windows."""
    if not _non_overlapping(params["pool_h"], params["pool_w"], params["stride"]):
        raise ModelError("overlapping pooling windows (stride < pool_h or pool_w): no error model")
    return {"dx": EXACT}


MODELS = {
    "op00_saxpy": _saxpy,
    "op01_relu_fwd": _exact("out"),    # out = x, then 0 where x <= 0
    "op01_relu_bwd": _exact("dx"),     # dx = dout, then 0 where x <= 0
    "op01_adam": _adam,
    "op02_softmax_ce": _softmax_ce,
    "op03_bn_fwd": _bn_fwd,
    "op03_bn_bwd": _bn_bwd,
    "op03_bias_grad": _bias_grad,
    "op04_gemm_tn": _gemm_tn,
    "op04_gemm_nt": _gemm_nt,
    "op05_im2col": _exact("col"),      # a copy of x's values
    "op05_col2im": _col2im,
    "int_gemm_nn": _gemm_nn,
    "int_maxpool_fwd": _exact("out"),  # a maximum of x's values
    "int_maxpool_bwd": _maxpool_bwd,
    "int_bias_add": _exact("out"),     # x + b: one correctly rounded addition
}


def bounds(op, inputs, params, fp64):
    """{expected output: EXACT, or the bound on |fp32 - fp64| as a float64 array of its shape}.

    inputs: the case's inputs, float ones as float64 (the stored float32 values); params: the
    manifest's; fp64: the fp64 expected outputs. ModelError for an op without a model, or a case its
    model does not cover.
    """
    if op not in MODELS:
        raise ModelError(f"no error model for op {op}")
    try:
        per_u = MODELS[op](inputs, params, fp64)
    except KeyError as error:
        raise ModelError(f"the model of {op} needs {error} (an input, param or output the case "
                         "lacks)") from error
    result = {}
    for name, value in per_u.items():
        if isinstance(value, str):
            result[name] = value
        else:
            result[name] = provisional.FP32_BOUND["slack"] * U * np.asarray(value, dtype=np.float64)
    if set(result) != set(fp64):
        raise ModelError(f"the model of {op} bounds {sorted(result)}, the case expects {sorted(fp64)}")
    return result


# ---------------------------------------------------------------------------------------------------
# The basis of FP32_BOUND "exp" and "log" (ref/provisional.py): `python -m ref.fp32_bounds` measures
# NumPy's float32 exp and log over every float32 input of these ranges (sign, smallest and largest
# magnitude): the arguments the softmax gives them, exp(x - max) <= 1 with a normal float32 result
# (exp(-87.3) = 1.2e-38 is just above the smallest normal; the bounds assume no underflow), and
# log(y + 1e-7) of a probability.
EXP_LOG_RANGES = {"exp": (np.exp, -1, 0.0, 87.3), "log": (np.log, 1, 1e-7, 2.0)}


def _floats(sign, low, high, block):
    """Every float32 with magnitude in [low, high] and the given sign, in blocks of at most block."""
    first, last = (int(np.float32(value).view(np.uint32)) for value in (low, high))
    for start in range(first, last + 1, block):
        values = np.arange(start, min(start + block, last + 1), dtype=np.uint32).view(np.float32)
        yield -values if sign < 0 else values


def max_error(name, low=None, high=None, block=1 << 24):
    """(largest error in u |exact|, largest error in ULP of the rounded exact result, inputs checked)
    of NumPy's float32 function name ("exp" or "log") against the same function in float64, over
    every float32 of EXP_LOG_RANGES[name] (or of the magnitudes [low, high] with its sign)."""
    function, sign, range_low, range_high = EXP_LOG_RANGES[name]
    in_u = in_ulp = 0.0
    count = 0
    for values in _floats(sign, range_low if low is None else low, range_high if high is None else high,
                          block):
        exact = function(values.astype(np.float64))
        error = np.abs(function(values).astype(np.float64) - exact)
        keep = exact != 0  # log(1) = 0, which both give exactly
        ulp = np.spacing(np.abs(exact[keep]).astype(np.float32)).astype(np.float64)
        in_u = max(in_u, float(np.max(error[keep] / (U * np.abs(exact[keep])), initial=0.0)))
        in_ulp = max(in_ulp, float(np.max(error[keep] / ulp, initial=0.0)))
        count += values.size
    return in_u, in_ulp, count


def main(argv=None):
    """Measure NumPy's float32 exp and log (EXP_LOG_RANGES) against ref/provisional.py's FP32_BOUND; exit 1
    if above it."""
    parser = argparse.ArgumentParser(prog="python -m ref.fp32_bounds", description=main.__doc__)
    parser.parse_args(argv)
    status = 0
    for name, (_, sign, low, high) in EXP_LOG_RANGES.items():
        in_u, in_ulp, count = max_error(name)
        allowed = provisional.FP32_BOUND[name]
        verdict = "within" if in_u <= allowed else "ABOVE"
        status = status or int(in_u > allowed)
        first, last = (-high, -low) if sign < 0 else (low, high)
        print(f"{name} on [{first:g}, {last + 0.0:g}] ({count} float32 inputs): at most "
              f"{in_u:.3f} u |{name}| ({in_ulp:.3f} ULP); "
              f"ref/provisional.py FP32_BOUND[{name!r}] = {allowed:g} u: {verdict}")
    return status


if __name__ == "__main__":
    sys.exit(main())

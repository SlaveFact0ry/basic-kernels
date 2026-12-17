"""Tests for the values of ref/case_spec.py's cases (CONTEXT §4, §5, §6).

1. Reference values: each op's reference, run in float64 at small batch sizes, agrees with an
   independent formula written here from the op's definition (CONTEXT §4, §5), in NumPy or plain
   Python loops and never through the book's functions, within a bound from rounding-error analysis
   (stated at each formula; 0 where both sides do the same correctly rounded operations or none).
2. Input quality: the inputs actually drawn, at the real batch sizes, have the properties a check
   needs (input_problems() lists the rules), and the expected outputs are finite, not all zero,
   and change the in-place inputs.
3. Discriminating power: for softmax+CE, Adam, ReLU and max-pooling backward, a deliberately wrong
   kernel, computed here in float32, differs from the expected output by far more than float32
   rounding. (BatchNorm's: tests/test_fp32_candidates.py, with every op's wrong computations.)

u is the unit roundoff, 2**-53 in float64 and 2**-24 in float32; gamma(k) = k u / (1 - k u) bounds the
relative error of k roundings (Higham). A sum of k terms computed in any order is within
gamma(k - 1) * sum|terms| of the exact sum, so two such sums are within 2 gamma(k - 1) * sum|terms|.
"""

import itertools
import math

import numpy as np
import pytest

from ref import case_spec
from ref.case_spec import OPS
from ref.dlfs import util

U64 = 2.0**-53
U32 = 2.0**-24
SMALL_BATCHES = (2, 3)
REAL_BATCHES = (100, 128)
SEEDS = (0, 1)


def _gamma(k):
    return k * U64 / (1 - k * U64)


def _draw(case, seed=0):
    return case.draw_inputs(np.random.default_rng(seed))


def _as_float64(inputs):
    return {name: a.astype(np.float64) if a.dtype == np.float32 else a for name, a in inputs.items()}


def _channel(v):
    """A per-channel vector shaped to broadcast over NCHW."""
    return np.asarray(v)[None, :, None, None]


# --- 1. Independent formulas: inputs (float64, labels int32) -> (values, elementwise bounds) -----------


def _saxpy(inp, case):
    """y = a*x + y (CONTEXT §5). Bound 0: the same two correctly rounded operations."""
    return {"y": np.add(np.multiply(case.params["a"], inp["x"]), inp["y"])}, {"y": 0.0}


def _relu_fwd(inp, case):
    """out = x where x > 0, else 0. Bound 0: no arithmetic."""
    x = inp["x"]
    return {"out": np.where(x > 0, x, 0.0)}, {"out": 0.0}


def _relu_bwd(inp, case):
    """dx = dout where x > 0, else 0 (gradient 0 at x = 0, as the book's mask x <= 0). Bound 0."""
    return {"dx": np.where(inp["x"] > 0, inp["dout"], 0.0)}, {"dx": 0.0}


def _softmax_ce(inp, case):
    """Row by row in Python floats: y = exp(x - max) / sum, loss = -mean(log(y_t + 1e-7)),
    dx = (y - onehot(t)) / rows (CONTEXT §4).

    Bound: per row, y is within k_y u relatively on each side, k_y = classes + 4 + max(top - x): the
    subtraction x - top (u |x - top|), exp (at most 2 u), the sum of `classes` terms and the
    division. dx: 2 k_y u y + 4 u |y - onehot|, over rows. log(y_t + 1e-7): 2 (k_y + 1) u plus
    4 u |log|; loss: their sum, plus 2 rows u sum|log| for the sums, over rows, plus 2 u |loss|.
    """
    x, t = inp["x"], inp["t"]
    rows, classes = x.shape
    dx, dx_bound = np.empty_like(x), np.empty_like(x)
    logs, log_bounds = [], []
    for r in range(rows):
        row = [float(v) for v in x[r]]
        top = max(row)
        e = [math.exp(v - top) for v in row]
        total = math.fsum(e)
        y = [v / total for v in e]
        k_y = classes + 4 + max(top - v for v in row)
        target = int(t[r])
        log = math.log(y[target] + 1e-7)
        logs.append(log)
        log_bounds.append(2 * (k_y + 1) * U64 + 4 * U64 * abs(log))
        for j in range(classes):
            d = y[j] - (1.0 if j == target else 0.0)
            dx[r, j] = d / rows
            dx_bound[r, j] = (2 * k_y * U64 * y[j] + 4 * U64 * abs(d)) / rows
    loss = -math.fsum(logs) / rows
    loss_bound = ((math.fsum(log_bounds) + 2 * rows * U64 * math.fsum(abs(v) for v in logs)) / rows
                  + 2 * U64 * abs(loss))
    return {"loss": np.array([loss]), "dx": dx}, {"loss": loss_bound, "dx": dx_bound}


def _bn_statistics(x, supplied=None):
    """Per channel: mean, biased variance var, std = sqrt(var + 1e-6), xn = (x - mean) / std,
    n = N*H*W; and the bounds dmean (on |mean - the reference's mean|), dvar (likewise), dxn (on
    |xn - the reference's xn|) and dstd (relative, on std).

    Of x itself (supplied None): mean an exact sum (math.fsum) divided by n, var two-pass. The
    reference's mean is a sequential sum of n terms: within (n - 1) u sum|x| / n <= (n - 1) u max|x|,
    plus the division; this side's is within 2 u |mean|. So dmean <= (n + 2) u max|x|. Its variance is
    a sum of n squares of deviations from its own mean, so relatively within (n + 3) u of the mean
    square of those deviations, which is var + (its mean error)**2 (the deviations from the exact mean
    sum to 0); this side's is within 5 u var + dmean**2 likewise: dvar = (n + 8) u var + 2 dmean**2.
    std within half of the relative error plus the epsilon add and sqrt.

    Given (supplied = (mean, var), op03_bn_bwd's inputs): both sides use these values, so dmean = dvar
    = 0, and std differs only by the epsilon add and sqrt on each side.

    dxn <= dmean / std + |xn| dstd + 2 u |xn| (subtraction and division).
    """
    n_, c_, h_, w_ = x.shape
    n = n_ * h_ * w_
    if supplied is None:
        mean, var = np.empty(c_), np.empty(c_)
        for c in range(c_):
            v = x[:, c].ravel()
            mean[c] = math.fsum(v) / n
            var[c] = math.fsum((v - mean[c]) ** 2) / n
        dmean = (n + 2) * U64 * np.abs(x).max(axis=(0, 2, 3))
        dvar = (n + 8) * U64 * var + 2 * dmean**2
        dstd = (n + 10) * U64  # relative; (n + 3) u / 2 + 2 u, doubled for the two sides
    else:
        mean, var = supplied
        dmean, dvar = np.zeros(c_), np.zeros(c_)
        dstd = 6 * U64  # relative: the epsilon add (u / 2) and sqrt (u) on each side, doubled
    std = np.sqrt(var + 1e-6)
    xn = (x - _channel(mean)) / _channel(std)
    dxn = _channel(dmean / std) + np.abs(xn) * dstd + 2 * U64 * np.abs(xn)
    return n, mean, var, std, xn, dmean, dvar, dxn, dstd


def _bn_fwd(inp, case):
    """Channel BN, training mode (CONTEXT §4): out = gamma * (x - mean) / sqrt(var + 1e-6) + beta per
    channel over N*H*W, biased variance; and mean and var themselves (before epsilon). Bound on out:
    |gamma| dxn + 4 u (|gamma xn| + |beta|); on mean and var: dmean, dvar."""
    gamma, beta = _channel(inp["gamma"]), _channel(inp["beta"])
    _, mean, var, _, xn, dmean, dvar, dxn, _ = _bn_statistics(inp["x"])
    out = gamma * xn + beta
    bounds = {"out": np.abs(gamma) * dxn + 4 * U64 * (np.abs(gamma * xn) + np.abs(beta)), "mean": dmean,
              "var": dvar}
    return {"out": out, "mean": mean, "var": var}, bounds


def _bn_bwd(inp, case):
    """Closed form of the BN gradient with the given statistics (not the book's step-by-step
    derivation), xn = (x - mean) / std from the inputs mean and var: dbeta = sum(dout),
    dgamma = sum(dout xn), dx = gamma / std (dout - mean(dout) - (xn - mean(xn)) mean(dout xn)), sums
    per channel over N*H*W with math.fsum. (The book's derivation, written out with arbitrary mean and
    var, gives this; with x's exact statistics mean(xn) = 0 and it is the usual training-mode
    gradient. The given statistics are x's rounded to float32, so mean(xn) is small but not 0.)

    Bounds, with S = |gamma| / std, m1 = mean(dout), m0 = mean(xn), m2 = mean(dout xn): dbeta (n + 1) u
    sum|dout|; dgamma sum(|dout| dxn) + (n + 2) u sum|dout xn|; dx S times [ (|dout| + |m1|
    + |(xn - m0) m2|)(dstd + 4 u) + dm1 + |xn - m0| dm2 + |m2| (dxn + dm0) + (n + 2) u (mean|dout|
    + mean|xn - m0| |m2| + |m0 m2|) ], where dm1 = (n + 2) u mean|dout|, dm0 = mean(dxn) + (n + 2) u
    mean|xn| and dm2 = mean(|dout| dxn) + (n + 2) u mean|dout xn| are the errors of the three means,
    and the last term is the reference's own sum of its n intermediate terms (dmu).
    """
    x, gamma, dout = inp["x"], inp["gamma"], inp["dout"]
    n, _, _, std, xn, _, _, dxn, dstd = _bn_statistics(x, (inp["mean"], inp["var"]))
    channels = x.shape[1]
    per_channel_fsum = lambda a: np.array([math.fsum(a[:, c].ravel()) for c in range(channels)])  # noqa: E731
    dbeta = per_channel_fsum(dout)
    dgamma = per_channel_fsum(dout * xn)
    m0, m1, m2 = _channel(per_channel_fsum(xn) / n), _channel(dbeta / n), _channel(dgamma / n)
    s = _channel(np.abs(gamma) / std)
    centred = xn - m0
    dx = _channel(gamma / std) * (dout - m1 - centred * m2)
    channel_mean = lambda a: a.mean(axis=(0, 2, 3), keepdims=True)  # noqa: E731
    abs_dout = np.abs(dout)
    dm1 = (n + 2) * U64 * channel_mean(abs_dout)
    dm0 = channel_mean(dxn) + (n + 2) * U64 * channel_mean(np.abs(xn))
    dm2 = channel_mean(abs_dout * dxn) + (n + 2) * U64 * channel_mean(np.abs(dout * xn))
    own_sum = (n + 2) * U64 * (channel_mean(abs_dout) + channel_mean(np.abs(centred)) * np.abs(m2)
                               + np.abs(m0 * m2))
    dx_bound = s * ((abs_dout + np.abs(m1) + np.abs(centred * m2)) * (dstd + 4 * U64) + dm1
                    + np.abs(centred) * dm2 + np.abs(m2) * (dxn + dm0) + own_sum)
    per_channel_sum = lambda a: a.sum(axis=(0, 2, 3))  # noqa: E731
    bounds = {"dx": dx_bound,
              "dgamma": per_channel_sum(abs_dout * dxn) + (n + 2) * U64 * per_channel_sum(np.abs(dout * xn)),
              "dbeta": (n + 1) * U64 * per_channel_sum(abs_dout)}
    return {"dx": dx, "dgamma": dgamma, "dbeta": dbeta}, bounds


def _bias_grad(inp, case):
    """db[j] = sum over rows of dout[:, j], math.fsum. Bound (n + 1) u sum|dout[:, j]| (a sequential
    sum of n terms on the reference's side, an exact sum rounded once here)."""
    dout = inp["dout"]
    n = dout.shape[0]
    db = np.array([math.fsum(dout[:, j]) for j in range(dout.shape[1])])
    return {"db": db}, {"db": (n + 1) * U64 * np.abs(dout).sum(axis=0)}


def _product_sum(a, b, axis):
    """sum over axis of the broadcast products a * b, and of |a * b|: a matrix product without BLAS."""
    products = a * b
    return products.sum(axis=axis), np.abs(products).sum(axis=axis), products.shape[axis]


def _gemm_tn(inp, case):
    """c[i, j] = sum_k a[k, i] b[k, j]. Bound 2 gamma(K) sum_k |a[k, i] b[k, j]| (K products and K - 1
    additions on each side, in different orders)."""
    value, scale, k = _product_sum(inp["a"][:, :, None], inp["b"][:, None, :], axis=0)
    return {"c": value}, {"c": 2 * _gamma(k) * scale}


def _gemm_nt(inp, case):
    """c[r, i] = sum_j a[r, j] b[i, j]. Bound 2 gamma(K) sum_j |a[r, j] b[i, j]|."""
    value, scale, k = _product_sum(inp["a"][:, None, :], inp["b"][None, :, :], axis=2)
    return {"c": value}, {"c": 2 * _gamma(k) * scale}


def _gemm_nn(inp, case):
    """c[r, j] = sum_i a[r, i] b[i, j]. Bound 2 gamma(K) sum_i |a[r, i] b[i, j]|."""
    value, scale, k = _product_sum(inp["a"][:, :, None], inp["b"][None, :, :], axis=1)
    return {"c": value}, {"c": 2 * _gamma(k) * scale}


def _bias_add(inp, case):
    """out = x + b, b added to every row. Bound 0: one correctly rounded addition."""
    x, b = inp["x"], inp["b"]
    out = np.empty_like(x)
    for r in range(x.shape[0]):
        out[r] = x[r] + b
    return {"out": out}, {"out": 0.0}


def _windows(x_shape, p):
    """(n, c, row, column, h, w) for every element of im2col's matrix with window params p: row is the
    output position (n, i, j), column is (c, ki, kj) (CONTEXT §4), (h, w) = (i*stride + ki - pad,
    j*stride + kj - pad) is the input pixel, which may lie in the pad."""
    n_, c_, h_, w_ = x_shape
    kh, kw, stride, pad = p["filter_h"], p["filter_w"], p["stride"], p["pad"]
    oh, ow = (h_ + 2 * pad - kh) // stride + 1, (w_ + 2 * pad - kw) // stride + 1
    for n, i, j in itertools.product(range(n_), range(oh), range(ow)):
        row = (n * oh + i) * ow + j
        for c, ki, kj in itertools.product(range(c_), range(kh), range(kw)):
            yield n, c, row, (c * kh + ki) * kw + kj, i * stride + ki - pad, j * stride + kj - pad


def _im2col(inp, case):
    """col[(n, i, j), (c, ki, kj)] = x[n, c, i*stride + ki - pad, j*stride + kj - pad], 0 in the pad.
    Bound 0: copies."""
    x = inp["x"]
    col = np.zeros(case.expected["col"])
    for n, c, row, column, h, w in _windows(x.shape, case.params):
        if 0 <= h < x.shape[2] and 0 <= w < x.shape[3]:
            col[row, column] = x[n, c, h, w]
    return {"col": col}, {"col": 0.0}


def _col2im(inp, case):
    """dx[n, c, h, w] = sum of dcol[(n, i, j), (c, ki, kj)] over the windows covering (h, w), accumulated
    element by element in a loop. Bound 2 gamma(k - 1) sum|terms| per pixel, k its number of terms
    (0 where windows do not overlap)."""
    dcol, shape = inp["dcol"], case.expected["dx"]
    dx, magnitude, count = np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=int)
    for n, c, row, column, h, w in _windows(shape, case.params):
        if 0 <= h < shape[2] and 0 <= w < shape[3]:
            dx[n, c, h, w] += dcol[row, column]
            magnitude[n, c, h, w] += abs(dcol[row, column])
            count[n, c, h, w] += 1
    return {"dx": dx}, {"dx": 2 * np.vectorize(_gamma)(np.maximum(count - 1, 0)) * magnitude}


def _pool_windows(x, p):
    """For every output position: (n, c, i, j) and the window's pixels [(h, w)] in (ki, kj) order."""
    n_, c_, h_, w_ = x.shape
    oh = (h_ + 2 * p["pad"] - p["pool_h"]) // p["stride"] + 1
    ow = (w_ + 2 * p["pad"] - p["pool_w"]) // p["stride"] + 1
    for n, c, i, j in itertools.product(range(n_), range(c_), range(oh), range(ow)):
        pixels = [(i * p["stride"] + ki - p["pad"], j * p["stride"] + kj - p["pad"])
                  for ki, kj in itertools.product(range(p["pool_h"]), range(p["pool_w"]))]
        yield n, c, i, j, pixels


def _maxpool_fwd(inp, case):
    """out[n, c, i, j] = max of the window. Bound 0: no arithmetic."""
    x = inp["x"]
    out = np.empty(case.expected["out"])
    for n, c, i, j, pixels in _pool_windows(x, case.params):
        out[n, c, i, j] = max(x[n, c, h, w] for h, w in pixels)
    return {"out": out}, {"out": 0.0}


def _maxpool_bwd(inp, case):
    """dx: each dout[n, c, i, j] routed to its window's argmax (the first maximum in (ki, kj) order),
    accumulated. Bound 2 gamma(k - 1) sum|terms| per pixel (0 where windows do not overlap)."""
    x, dout = inp["x"], inp["dout"]
    dx, magnitude, count = np.zeros(x.shape), np.zeros(x.shape), np.zeros(x.shape, dtype=int)
    for n, c, i, j, pixels in _pool_windows(x, case.params):
        values = [x[n, c, h, w] for h, w in pixels]
        h, w = pixels[values.index(max(values))]
        dx[n, c, h, w] += dout[n, c, i, j]
        magnitude[n, c, h, w] += abs(dout[n, c, i, j])
        count[n, c, h, w] += 1
    return {"dx": dx}, {"dx": 2 * np.vectorize(_gamma)(np.maximum(count - 1, 0)) * magnitude}


def _adam(inp, case):
    """CONTEXT §4 with float64 scalars: lr_t = lr sqrt(1 - beta2**t) / (1 - beta1**t);
    m += (1 - beta1)(g - m); v += (1 - beta2)(g*g - v); p -= lr_t m / (sqrt(v) + 1e-7).
    Bound 0: the same correctly rounded operations in the same order."""
    b1, b2, t = case.params["beta1"], case.params["beta2"], case_spec.ADAM_STEP
    lr_t = case_spec.ADAM_LR * math.sqrt(1.0 - b2**t) / (1.0 - b1**t)
    p, g, m, v = (inp[name] for name in ("p", "g", "m", "v"))
    m = m + (1 - b1) * (g - m)
    v = v + (1 - b2) * (g * g - v)
    p = p - lr_t * m / (np.sqrt(v) + 1e-7)
    return {"p": p, "m": m, "v": v}, {"p": 0.0, "m": 0.0, "v": 0.0}


INDEPENDENT = {
    "op00_saxpy": _saxpy, "op01_relu_fwd": _relu_fwd, "op01_relu_bwd": _relu_bwd, "op01_adam": _adam,
    "op02_softmax_ce": _softmax_ce, "op03_bn_fwd": _bn_fwd, "op03_bn_bwd": _bn_bwd,
    "op03_bias_grad": _bias_grad, "op04_gemm_tn": _gemm_tn, "op04_gemm_nt": _gemm_nt,
    "op05_im2col": _im2col, "op05_col2im": _col2im, "int_gemm_nn": _gemm_nn,
    "int_maxpool_fwd": _maxpool_fwd, "int_maxpool_bwd": _maxpool_bwd, "int_bias_add": _bias_add,
}


def agreement(op, case, inputs):
    """{output: (max|reference - independent|, max of that over the bound)} in float64; the ratio is
    inf where the bound is 0 and they differ, 0 where both are 0."""
    reference = OPS[op].reference(inputs, case)
    independent, bounds = INDEPENDENT[op](inputs, case)
    result = {}
    for name in case.expected:
        assert reference[name].dtype == np.float64 and independent[name].shape == reference[name].shape
        diff = np.abs(reference[name] - independent[name])
        bound = np.broadcast_to(bounds[name], diff.shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(diff == 0, 0.0, diff / bound)
        result[name] = (float(diff.max()), float(ratio.max()))
    return result


def test_independent_formulas_cover_every_op():
    assert INDEPENDENT.keys() == OPS.keys()


@pytest.mark.parametrize("batch", SMALL_BATCHES)
@pytest.mark.parametrize("op", list(OPS))
def test_reference_matches_independent_formula(op, batch):
    for case in OPS[op].cases(batch):
        for name, (diff, ratio) in agreement(op, case, _as_float64(_draw(case, seed=batch))).items():
            assert ratio <= 1, f"{op} {case.name} {name}: max diff {diff:.3e} is {ratio:.3g} x the bound"


# --- 2. Input quality ---------------------------------------------------------------------------------

GEMM_LIKE = {"op03_bias_grad", "op04_gemm_tn", "op04_gemm_nt", "int_gemm_nn", "int_bias_add"}
EXP_OVERFLOW = 89.0     # exp(x) overflows float32 above about 88.72
EXP_UNDERFLOW = -104.0  # exp(x) is 0 in float32 below about -103.97


def _pool_windows_in_output_order(x, p):
    """x's pooling windows (non-overlapping, tiling H and W) as rows in the C order of the pooling
    output (n, c, i, j), each in row-major window order."""
    n_, c_, h_, w_ = x.shape
    ph, pw = p["pool_h"], p["pool_w"]
    assert p["stride"] == ph == pw and p["pad"] == 0 and h_ % ph == 0 and w_ % pw == 0
    return x.reshape(n_, c_, h_ // ph, ph, w_ // pw, pw).transpose(0, 1, 2, 4, 3, 5).reshape(-1, ph * pw)


def _tie_problems(x, p):
    """The pooling tie rule of input_problems (POOL_X in ref/case_spec.py)."""
    windows = _pool_windows_in_output_order(x, p)
    at_max = windows == windows.max(axis=1, keepdims=True)
    period, ties = case_spec.POOL_TIE_PERIOD, case_spec.POOL_TIES
    problems = []
    for w in range(len(windows)):
        positions = tuple(int(i) for i in np.flatnonzero(at_max[w]))
        wanted = ties[(w // period) % len(ties)] if w % period == 0 else positions[:1]
        if positions != wanted or (len(wanted) == windows.shape[1] and windows[w].any()):
            problems.append(f"x: window {w} has its maximum at {positions}, the rule says {wanted}")
            break
    if len(windows) < period * len(ties):
        problems.append(f"x: {len(windows)} windows, too few for every tie pattern")
    return problems


def input_problems(op, case, inputs):
    """The rules the drawn inputs of a case break, as strings (empty when it is fine).

    Every float input: finite, not all zero, not constant. Labels t: int32, in [0, classes), every
    class present when there are at least as many labels. ReLU x: negative, positive and exactly
    zero elements. Pooling x (in float32, as stored; windows in the C order of the pooling output):
    window w has a tied maximum exactly when w % POOL_TIE_PERIOD == 0, at the positions of
    POOL_TIES[(w // POOL_TIE_PERIOD) % 8] (a window of zeros for the first), every pattern occurs,
    and every other window has one maximum. BN: gamma not all 1, beta not all 0, channels of
    different scales (std ratio >= 4); benign: every |mean| / std <= 0.3 and some variance <= 1e-5
    (epsilon matters); stress: some |mean| / std >= 20 and some <= 1; the backward case's mean and
    var within float32 rounding of x's own statistics, var > 0. 2-D operands of
    bias-gradient, GEMM and bias-add cases: no constant row or column. Softmax x: rows that overflow
    exp in float32 without the row-max subtraction, rows that underflow, and unshifted rows. Adam:
    v >= 0, and elements where the updated v is 0 or its square root is at most eps = 1e-7, with m
    nonzero there.
    """
    problems = []
    for name, a in inputs.items():
        if a.dtype == np.float32:
            if not np.isfinite(a).all():
                problems.append(f"{name}: not finite")
            elif not a.any():
                problems.append(f"{name}: all zero")
            elif a.min() == a.max():
                problems.append(f"{name}: constant")
    if "t" in inputs:
        t, classes = inputs["t"], case.expected["dx"][1]
        if t.dtype != np.int32:
            problems.append(f"t: dtype {t.dtype}")
        if t.min() < 0 or t.max() >= classes:
            problems.append(f"t: outside [0, {classes})")
        elif t.size >= classes and np.unique(t).size != classes:
            problems.append("t: a class is missing")
    if op in ("op01_relu_fwd", "op01_relu_bwd"):
        x = inputs["x"]
        for label, present in (("negative", x < 0), ("positive", x > 0), ("zero", x == 0)):
            if not present.any():
                problems.append(f"x: no {label} element")
    if op in ("int_maxpool_fwd", "int_maxpool_bwd"):
        problems += _tie_problems(inputs["x"], case.params)
    if op in ("op03_bn_fwd", "op03_bn_bwd"):
        if np.all(inputs["gamma"] == 1):
            problems.append("gamma: all 1")
        if "beta" in inputs and np.all(inputs["beta"] == 0):
            problems.append("beta: all 0")
        x = inputs["x"].astype(np.float64)
        mean, std = x.mean(axis=(0, 2, 3)), x.std(axis=(0, 2, 3))
        ratio = np.abs(mean) / std
        if std.max() / std.min() < 4:
            problems.append("x: channel scales differ by less than 4x")
        if case.name.startswith("benign"):
            if ratio.max() > 0.3:
                problems.append("x: a channel mean farther than 0.3 standard deviations from 0")
            if np.min(std**2) > 1e-5:
                problems.append("x: no channel variance at or below 1e-5, where epsilon matters")
        elif ratio.max() < 20 or ratio.min() > 1:
            problems.append("x: no channel with |mean| / std >= 20, or none with <= 1")
        if "mean" in inputs:  # the given statistics: x's, rounded to float32 (u |value|), give or take
            n = x.size // x.shape[1]  # the float64 sums' error on either side, 2 n u times their terms
            terms = {"mean": np.abs(x).mean(axis=(0, 2, 3)), "var": std**2}
            for name, value in (("mean", mean), ("var", std**2)):
                stored = inputs[name].astype(np.float64)
                if np.any(np.abs(stored - value) > U32 * np.abs(value) + 2 * n * U64 * terms[name]):
                    problems.append(f"{name}: not x's per-channel statistic rounded to float32")
            if not np.all(inputs["var"] > 0):
                problems.append("var: not positive")
    if op in GEMM_LIKE:
        for name, a in inputs.items():
            if a.ndim == 2 and any(np.any(a.min(axis=axis) == a.max(axis=axis)) for axis in (0, 1)):
                problems.append(f"{name}: a constant row or column")
    if op == "op02_softmax_ce":
        x = inputs["x"]
        rows_min, rows_max = x.min(axis=1), x.max(axis=1)
        if not (rows_min > EXP_OVERFLOW).any():
            problems.append("x: no row overflows exp in float32 without the max subtraction")
        if not (rows_max < EXP_UNDERFLOW).any():
            problems.append("x: no row underflows exp in float32 without the max subtraction")
        if not (np.abs(x).max(axis=1) < 10).any():
            problems.append("x: no unshifted row")
    if op == "op01_adam":
        g, m, v = (inputs[name].astype(np.float64) for name in ("g", "m", "v"))
        if (v < 0).any():
            problems.append("v: negative")
        v_new = v + (1 - case.params["beta2"]) * (g * g - v)
        eps_regime = np.sqrt(v_new) <= 1e-7
        if not (v_new == 0).any() or not eps_regime.any():
            problems.append("v: no element where eps decides the denominator")
        elif not np.all(m[eps_regime] != 0):
            problems.append("m: zero where eps decides the denominator")
    return problems


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("batch", REAL_BATCHES)
@pytest.mark.parametrize("op", list(OPS))
def test_drawn_inputs_are_fit_for_checking(op, batch, seed):
    for case in OPS[op].cases(batch):
        assert input_problems(op, case, _draw(case, seed)) == [], case.name


@pytest.mark.parametrize("batch", REAL_BATCHES)
@pytest.mark.parametrize("op", list(OPS))
def test_expected_outputs_at_real_batch_sizes(op, batch):
    """Both precisions: finite, not all zero, in-place outputs differ from their inputs."""
    for case in OPS[op].cases(batch):
        inputs = _draw(case)
        for run in (inputs, _as_float64(inputs)):
            outputs = OPS[op].reference(run, case)
            for name, out in outputs.items():
                assert np.isfinite(out).all() and out.any(), (case.name, name, out.dtype)
            for name in case.in_place:
                assert not np.array_equal(outputs[name], run[name]), (case.name, name)


# --- 3. Discriminating power: wrong kernels, in float32 -------------------------------------------------


def _relative(actual, expected):
    """max|actual - expected| / max|expected|; inf if actual has a NaN or Inf."""
    if not np.isfinite(actual).all():
        return math.inf
    return float(np.abs(actual.astype(np.float64) - expected).max() / np.abs(expected).max())


def _cases(op):
    return [case for batch in REAL_BATCHES for case in OPS[op].cases(batch)]


@pytest.mark.parametrize("case", _cases("op02_softmax_ce"), ids=lambda case: case.name)
def test_softmax_needs_the_row_max_subtraction(case):
    """Without the row-max subtraction, or with one maximum for the whole batch, a float32 softmax
    over- or underflows on the shifted rows; the float32 reference stays finite and within
    32 u of float64 (measured: about 1e-7)."""
    inputs = _draw(case)
    x, t = inputs["x"], inputs["t"]
    rows = np.arange(x.shape[0])
    expected = OPS["op02_softmax_ce"].reference(_as_float64(inputs), case)
    reference32 = OPS["op02_softmax_ce"].reference(inputs, case)
    for name in ("loss", "dx"):
        assert _relative(reference32[name], expected[name]) <= 32 * U32, name

    def softmax_ce(shift):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            e = np.exp(x - shift)
            y = e / e.sum(axis=1, keepdims=True)
            loss = -np.log(y[rows, t] + np.float32(1e-7)).sum() / np.float32(x.shape[0])
        dx = y.copy()
        dx[rows, t] -= 1
        return np.reshape(loss, (1,)), dx / np.float32(x.shape[0])

    for label, shift in (("no subtraction", np.float32(0)), ("batch maximum", x.max())):
        loss, dx = softmax_ce(shift)
        assert _relative(loss, expected["loss"]) == math.inf, label
        assert _relative(dx, expected["dx"]) == math.inf, label
    loss, dx = softmax_ce(x.max(axis=1, keepdims=True))  # the right subtraction, as a control
    assert _relative(dx, expected["dx"]) <= 32 * U32


@pytest.mark.parametrize("case", OPS["op01_adam"].cases(1), ids=lambda case: case.name)
def test_adam_eps_and_its_position_matter(case):
    """With the manifest's float32 scalars, CONTEXT §4's update reproduces the float32 reference bit
    for bit; the same update with eps = 0 is not finite, and with eps = 1e-8 or eps inside the square
    root it is off by at least 1e-5 relative to max|p| (measured: 1e-4 or more), about 170 x float32
    rounding."""
    inputs = _draw(case)
    p, g, m, v = (inputs[name] for name in ("p", "g", "m", "v"))
    params = case.params
    c1, c2, lr_t = (np.float32(params[k]) for k in ("one_minus_beta1", "one_minus_beta2", "lr_t"))
    expected = OPS["op01_adam"].reference(_as_float64(inputs), case)["p"]
    m_new = m + c1 * (g - m)
    v_new = v + c2 * (g * g - v)

    def update(denominator):
        with np.errstate(divide="ignore", invalid="ignore"):
            return p - lr_t * m_new / denominator

    right = update(np.sqrt(v_new) + np.float32(1e-7))
    assert np.array_equal(right, OPS["op01_adam"].reference(inputs, case)["p"])
    assert _relative(update(np.sqrt(v_new)), expected) == math.inf
    for label, denominator in (("eps 1e-8", np.sqrt(v_new) + np.float32(1e-8)),
                               ("eps in sqrt", np.sqrt(v_new + np.float32(1e-7)))):
        assert _relative(update(denominator), expected) >= 1e-5, label


@pytest.mark.parametrize("case", _cases("int_maxpool_bwd"), ids=lambda case: case.name)
def test_maxpool_gradient_goes_to_the_first_tied_maximum(case):
    """The expected dx gives each window's whole dout to its first maximum in row-major window order,
    as the book's np.argmax does, also where the maximum is tied. Kernels that split dout equally among
    the tied maxima, give it to the last of them, or take the first in column-major order differ from
    it at the tied windows only (and at all those of the patterns concerned), by |dout| there: at least
    0.1 relative to max|dx|. The right rule, written here, gives the expected dx bit for bit."""
    inputs = _draw(case)
    x, dout, p = inputs["x"], inputs["dout"], case.params
    expected = OPS["int_maxpool_bwd"].reference(_as_float64(inputs), case)["dx"]
    windows = _pool_windows_in_output_order(x, p)
    at_max = windows == windows.max(axis=1, keepdims=True)
    count = at_max.sum(axis=1, keepdims=True)
    k, size = p["pool_h"], windows.shape[1]
    column_major = np.arange(size).reshape(k, k).T.ravel()  # window positions in column-major order
    first = np.argmax(at_max, axis=1)
    rules = {
        "first": np.eye(size, dtype=bool)[first],
        "split": at_max / count,
        "last": np.eye(size, dtype=bool)[size - 1 - np.argmax(at_max[:, ::-1], axis=1)],
        "column-major first": np.eye(size, dtype=bool)[column_major[np.argmax(at_max[:, column_major], axis=1)]],
    }
    flat_dout = dout.reshape(-1, 1)  # the pooling output in C order, one row per window
    n_, c_, h_, w_ = x.shape

    def dx_of(share):
        per_window = (share * flat_dout).astype(np.float32)
        return per_window.reshape(n_, c_, h_ // k, w_ // k, k, k).transpose(0, 1, 2, 4, 3, 5).reshape(x.shape)

    assert np.array_equal(dx_of(rules["first"]), expected)
    tied_windows = np.flatnonzero(count[:, 0] > 1)
    assert len(tied_windows) == -(-len(windows) // case_spec.POOL_TIE_PERIOD)  # every 5th window
    for name in ("split", "last", "column-major first"):
        wrong = dx_of(rules[name])
        differs = _pool_windows_in_output_order(wrong != expected, p).any(axis=1)
        assert set(np.flatnonzero(differs)) <= set(tied_windows), name
        assert differs.sum() >= 0.9 * len(tied_windows) * (0.25 if name == "column-major first" else 1), name
        assert _relative(wrong, expected) >= 0.1, name


@pytest.mark.parametrize("case", _cases("op01_relu_bwd"), ids=lambda case: case.name)
def test_relu_gradient_is_zero_at_zero(case):
    """A backward pass that lets the gradient through at x = 0 (mask x < 0 instead of x <= 0) differs
    from the expected dx at exactly the zeros of x, by |dout| there (order 1)."""
    inputs = _draw(case)
    x, dout = inputs["x"], inputs["dout"]
    expected = OPS["op01_relu_bwd"].reference(_as_float64(inputs), case)["dx"]
    wrong = np.where(x < 0, np.float32(0), dout)
    differs = wrong != expected
    assert np.array_equal(differs, (x == 0) & (dout != 0))
    assert _relative(wrong, expected) >= 0.1

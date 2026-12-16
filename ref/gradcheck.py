"""Numerical vs analytic backward of the reference, in float64 (CONTEXT §9 S1).

Each check_*() runs one layer of ref/dlfs/layers.py, or the whole model of ref/model.py, on small
float64 inputs, takes the analytic gradient from backward() and the numerical gradient from the book's
numerical_gradient (ref/dlfs/gradient.py: central difference with h = 1e-4, which perturbs the array
in place and restores it), and returns one Row per compared gradient. main() prints the rows and
exits 1 if any row fails; tests/test_ref_gradcheck.py asserts the same rows. With --seeds N, main()
runs every check at seeds 0 to N-1 instead and prints, per row and per limit, the largest value
over them (the measurements PROVISIONAL quotes). Each check runs with numpy's BLAS limited to one
thread through threadpoolctl (a dev dependency, pyproject.toml group "dev"; restored afterwards), so
the printed values do not depend on the machine's core count.

What is differentiated: a layer check differentiates f = sum(forward() * dout) for a fixed random
dout, so backward(dout) is the analytic gradient of f. SoftmaxWithLoss and the model are
differentiated through their loss (backward(1), gradient()).

Error measure (scaled error): max_i |analytic_i - numerical_i| / S with S = max(max_i |analytic_i|,
max_i |numerical_i|): the largest elementwise difference relative to the gradient's own size. A
comparison that checks nothing (empty, all zero on both sides, a NaN or Inf, not float64) gets an
infinite error, so it fails.

Kinks: ReLU and max pooling are only piecewise linear. check_relu and check_pooling build inputs
with no element within h of a kink; inside the model the ReLU and pooling inputs come out of the
forward pass and cannot be placed that way. So every numerical-gradient evaluation is compared with
the unperturbed point: if a ReLU mask or a pooling argmax changes, the evaluation crossed a kink and
the row fails.

The CONTEXT §4 exception (softmax + CE): cross_entropy_error computes -mean(log(y_t + 1e-7)), while
SoftmaxWithLoss.backward returns (y - onehot(t)) / B, which leaves out the 1e-7. The gradient of the
loss as computed is

    dL/dx[b, j] = y_t[b] / (y_t[b] + 1e-7) * (y[b, j] - onehot(t)[b, j]) / B,

so backward() exceeds it by exactly r[b] = 1e-7 / (y_t[b] + 1e-7) times its own value, row by row:
about 1e-6 for y_t near 0.1. The checks whose loss contains softmax + CE (check_softmax_ce and
check_model) also compute a corrected analytic gradient: SoftmaxWithLoss.backward()'s rows times
y_t / (y_t + 1e-7), which is the gradient of the loss as computed, carried through the rest of the
backward pass unchanged (for the model, by running gradient() with that last layer). Each such row
reports the raw error (backward() as it is vs numerical), the floor (how much the correction changed
the analytic gradient, scaled like the error) and the residual (corrected vs numerical); the limit
applies to the residual. The residual compares two independent results directly, so an error in any
backward, additive or not, stays in it.
"""

import argparse
import functools
import math
import sys
from dataclasses import dataclass

import numpy as np

try:
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError as error:
    raise ImportError(
        "ref.gradcheck needs threadpoolctl, a dev dependency of this project (pyproject.toml, "
        "dependency group 'dev'); install it with `uv sync` (the dev group is synced by default)"
    ) from error

from ref.dlfs.gradient import numerical_gradient
from ref.dlfs.layers import Affine, ChannelBatchNorm, Convolution, Pooling, Relu, SoftmaxWithLoss
from ref.model import FILTER_PAD, FILTER_SIZE, FILTER_STRIDE, POOL_SIZE, POOL_STRIDE, SimpleConvNetBN

# Pass/fail limits on the scaled error (on the residual for the §4 rows). PROVISIONAL (CONTEXT §1.2;
# the answer recorded in task 008): reported with S1, not final, and separate from the kernel
# tolerances in tests/tolerances.py.
# Basis: central difference with h = 1e-4 in float64 has truncation error h**2 / 6 * f''' (h**2 = 1e-8)
# and round-off error about eps * sum|terms of f| / h (eps / h = 2.2e-12). "Measured" below quotes
# this module's output: at SEED from `python -m ref.gradcheck`, over seeds 0-199 from
# `python -m ref.gradcheck --seeds 200` (the largest value among the rows a limit applies to, and the
# limit divided by it; rows whose evaluations crossed a kink are listed there and left out, see
# check_model).
PROVISIONAL = {
    # Scalar linear in the checked array on the piece the input lies on (Relu, Pooling, Affine,
    # Convolution): f''' = 0, so only round-off remains. 1e-9 = 450 * eps / h leaves room for the
    # round-off accumulated over the terms summed into f. Measured: 1.2e-11 at SEED (Convolution dx,
    # dW); 9.9e-11 over seeds 0-199 (Convolution db, seed 141), margin 10x.
    "round_off": 1e-9,
    # Smooth nonlinear scalar (ChannelBatchNorm; SoftmaxWithLoss and the model after subtracting the
    # §4 floor): truncation h**2 / 6 * f''' relative to f'; 1e-7 = 10 * h**2 allows |f'''| / |f'| up
    # to about 60 for inputs and parameters of order 1. Measured: 1.8e-9 at SEED (model dW3); 1.3e-8
    # over seeds 0-199 (model dgamma1, seed 156), margin 8x. The §4 rows get no extra slack: the
    # residual of the corrected analytic gradient meets this same limit (SoftmaxWithLoss 1.6e-10 at
    # SEED, 2.3e-10 over seeds 0-199; model db1, scaled by dW1's scale, 3.4e-17 at SEED, 5.4e-11 over
    # seeds 0-199). The raw error of the standalone SoftmaxWithLoss rows stays above it (2.4e-6 at
    # SEED, at least 3.4e-7 over seeds 0-199), so the floor shows there and is not absorbed into this
    # limit. A model row's floor is the examples' floors summed with their signs and can cancel: its
    # raw error is 1.3e-5 to 1.9e-5 at SEED but as small as 9.8e-10 over seeds 0-199 (model db2,
    # seed 68). The limit applies to the residual, which does not depend on the floor's size. A
    # backward that is wrong by a factor 1 + d shows in a residual as about |d|
    # (tests/test_ref_gradcheck.py), so this limit does not see |d| below about 1e-7 minus the clean
    # residual.
    "truncation": 1e-7,
}

# The constant cross_entropy_error adds inside the log (ref/dlfs/functions.py); source of the §4 floor.
CE_DELTA = 1e-7

SEED = 0
BATCH = 2
RELU_SHAPE = (BATCH, 3, 6, 6)
POOL_SHAPE = (BATCH, 3, 6, 6)            # Pool1's settings: 2x2 windows, stride 2
AFFINE_X_SHAPE = (BATCH, 3, 3, 3)        # 4-D like Affine1's input; forward flattens it to (B, 27)
AFFINE_OUT = 5
CONV_X_SHAPE = (BATCH, 3, 8, 8)          # 8x8 so that Conv1's 5x5 filter leaves a 4x4 output
CONV_W_SHAPE = (4, 3, FILTER_SIZE, FILTER_SIZE)
BN_SHAPE = (BATCH, 3, 6, 6)
SOFTMAX_SHAPE = (BATCH, 10)
# The model's structure at small sizes: conv 3 filters (5x5) -> 4x4 -> pool -> 2x2 -> 12 -> 5 -> 10.
MODEL_INPUT_DIM = (1, 8, 8)
MODEL_FILTER_NUM = 3
MODEL_HIDDEN_SIZE = 5

# Model parameters whose true gradient is identically zero: param -> (param whose gradient scale the
# row borrows, reason). Their own scale is round-off; the borrowed one is a gradient the same layer
# computes from the same dout, so the row sees an error in it down to limit * that scale.
ZERO_GRADIENT_PARAMS = {
    "b1": ("W1", "true gradient 0: train-mode BatchNorm1 subtracts each channel's mean, "
                 "cancelling Conv1's bias"),
}


@dataclass(frozen=True)
class Row:
    """One compared gradient."""

    target: str                    # layer class, or the model
    grad: str                      # the compared gradient, e.g. "dW"
    covers: str                    # CONTEXT §5 ops whose reference this gradient is
    shape: tuple
    error: float                   # scaled error; inf if the comparison checks nothing
    limit_name: str                # key in PROVISIONAL
    scale: float = math.nan        # S, the divisor of error: the row sees an error above limit * S
    floor: float | None = None     # §4 rows: max|analytic - corrected analytic| / S
    residual: float | None = None  # §4 rows: scaled error of the corrected analytic gradient
    crossings: int = 0             # numerical-gradient evaluations that crossed a ReLU or pooling kink
    note: str = ""

    @property
    def limit(self) -> float:
        return PROVISIONAL[self.limit_name]

    @property
    def checked(self) -> float:
        """The value the limit applies to: the residual for §4 rows, the scaled error otherwise."""
        return self.error if self.residual is None else self.residual

    @property
    def passed(self) -> bool:
        return self.crossings == 0 and self.checked <= self.limit


def _one_blas_thread(check):
    """Run check with numpy's BLAS limited to one thread; threadpool_limits restores it on leaving."""

    @functools.wraps(check)
    def run(*args, **kwargs):
        with threadpool_limits(limits=1, user_api="blas"):
            return check(*args, **kwargs)

    return run


def blas_libraries():
    """The BLAS libraries threadpoolctl finds in this process (numpy's among them), one string each."""
    return [f"{info['internal_api']} {info['version']} ({info['prefix']}, "
            f"threading layer {info.get('threading_layer', 'unknown')})"
            for info in threadpool_info() if info["user_api"] == "blas"]


def scaled_error(analytic, numerical, scale=None):
    """Return (error, reason): max|analytic - numerical| / scale, and why the comparison is invalid.

    scale defaults to max(max|analytic|, max|numerical|). An invalid comparison (different shapes,
    not float64, empty, a NaN or Inf, or scale 0 as when both sides are all zero) returns an
    infinite error and a non-empty reason, so it can never pass.
    """
    if analytic.shape != numerical.shape:
        return math.inf, f"shapes differ: {analytic.shape} vs {numerical.shape}"
    if analytic.dtype != np.float64 or numerical.dtype != np.float64:
        return math.inf, f"not float64: {analytic.dtype} vs {numerical.dtype}"
    if analytic.size == 0:
        return math.inf, "empty gradient: nothing compared"
    if not (np.isfinite(analytic).all() and np.isfinite(numerical).all()):
        return math.inf, "NaN or Inf in a gradient"
    if scale is None:
        scale = _own_scale(analytic, numerical)
    if scale == 0:
        return math.inf, "both gradients are all zero: nothing compared"
    return float(np.abs(analytic - numerical).max() / scale), ""


def _own_scale(analytic, numerical):
    """max(max|analytic|, max|numerical|), the default divisor of the scaled error."""
    return float(max(np.abs(analytic).max(), np.abs(numerical).max()))


def _numerical(loss, array, pieces=lambda: ()):
    """Return numerical_gradient(loss, array) and the number of its evaluations that crossed a kink.

    pieces() returns the arrays that pick the linear piece of the last forward pass (ReLU masks,
    pooling argmax); an evaluation crosses a kink when they differ from the unperturbed point's.
    """
    loss(array)
    base = [piece.copy() for piece in pieces()]
    before = array.copy()
    crossings = 0

    def counted(perturbed):
        nonlocal crossings
        value = loss(perturbed)
        if any(not np.array_equal(piece, b) for piece, b in zip(pieces(), base)):
            crossings += 1
        return value

    grad = numerical_gradient(counted, array)
    if not np.array_equal(array, before):
        raise RuntimeError("numerical_gradient did not restore the array it perturbs")
    return grad, crossings


def _layer_rows(target, rng, forward, backward, arrays, limit_name, pieces=lambda: ()):
    """Rows for one layer, differentiated through f = sum(forward() * dout).

    forward() runs the layer on the current arrays; backward(dout) runs its backward and returns
    {grad name: analytic gradient}; arrays maps the same names to (checked array, ops covered).
    """
    dout = rng.standard_normal(forward().shape)
    # dout.copy(): Relu.backward writes into the dout it is given, and loss() below reuses dout.
    analytic = {name: grad.copy() for name, grad in backward(dout.copy()).items()}

    def loss(_):
        return np.sum(forward() * dout)

    rows = []
    for name, (array, covers) in arrays.items():
        numerical, crossings = _numerical(loss, array, pieces)
        error, reason = scaled_error(analytic[name], numerical)
        scale = math.nan if reason else _own_scale(analytic[name], numerical)
        rows.append(Row(target, name, covers, array.shape, error, limit_name, scale=scale,
                        crossings=crossings, note=reason))
    return rows


def _ce_factor(y, t):
    """y_t[b] / (y_t[b] + 1e-7): backward()'s row b times this is the gradient of the loss as computed."""
    labels = t.argmax(axis=1) if t.size == y.size else t  # one-hot as in cross_entropy_error
    y_t = y[np.arange(y.shape[0]), labels]
    return y_t / (y_t + CE_DELTA)


def _floor_row(target, grad, covers, analytic, corrected, numerical, scale=None, crossings=0, note=""):
    """Row of a check whose loss contains softmax + CE (§4): raw error, floor, residual.

    analytic is the gradient from backward() as it is; corrected is the one from the corrected
    SoftmaxWithLoss gradient. The residual compares corrected with numerical directly.
    """
    error, reason = scaled_error(analytic, numerical, scale)
    residual, residual_reason = scaled_error(corrected, numerical, scale)
    if reason or residual_reason:
        return Row(target, grad, covers, analytic.shape, math.inf, "truncation",
                   residual=math.inf, crossings=crossings, note=reason or residual_reason)
    if scale is None:
        scale = _own_scale(analytic, numerical)
    return Row(target, grad, covers, analytic.shape, error, "truncation", scale=scale,
               floor=float(np.abs(analytic - corrected).max() / scale), residual=residual,
               crossings=crossings, note=note)


@_one_blas_thread
def check_relu(seed=SEED):
    """Relu dx on RELU_SHAPE."""
    rng = np.random.default_rng(seed)
    # Every |x| is at least 0.1 = 1000 h, so x +- h never reaches the kink at 0.
    x = rng.uniform(0.1, 1.0, RELU_SHAPE) * rng.choice([-1.0, 1.0], RELU_SHAPE)
    layer = Relu()
    return _layer_rows("Relu", rng, lambda: layer.forward(x),
                       lambda dout: {"dx": layer.backward(dout)},
                       {"dx": (x, "op01_relu_bwd")}, "round_off",
                       pieces=lambda: (layer.mask,))


@_one_blas_thread
def check_pooling(seed=SEED):
    """Max pooling dx on POOL_SHAPE with Pool1's window and stride."""
    rng = np.random.default_rng(seed)
    # A permutation of evenly spaced values: no ties, and any two values are at least
    # 2 / (size - 1) = 9.3e-3 apart, far more than h, so x +- h never changes a window's argmax.
    x = rng.permutation(np.linspace(-1.0, 1.0, math.prod(POOL_SHAPE))).reshape(POOL_SHAPE)
    layer = Pooling(POOL_SIZE, POOL_SIZE, POOL_STRIDE)
    return _layer_rows("Pooling", rng, lambda: layer.forward(x),
                       lambda dout: {"dx": layer.backward(dout)},
                       {"dx": (x, "int_maxpool_bwd")}, "round_off",
                       pieces=lambda: (layer.arg_max,))


@_one_blas_thread
def check_affine(seed=SEED):
    """Affine dx, dW, db: the two GEMM forms and the bias gradient."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(AFFINE_X_SHAPE)
    W = rng.standard_normal((math.prod(AFFINE_X_SHAPE[1:]), AFFINE_OUT))
    b = rng.standard_normal(AFFINE_OUT)
    layer = Affine(W, b)

    def backward(dout):
        dx = layer.backward(dout)
        return {"dx": dx, "dW": layer.dW, "db": layer.db}

    return _layer_rows("Affine", rng, lambda: layer.forward(x), backward,
                       {"dx": (x, "op04_gemm_nt"), "dW": (W, "op04_gemm_tn"),
                        "db": (b, "op03_bias_grad")}, "round_off")


@_one_blas_thread
def check_convolution(seed=SEED):
    """Convolution dx, dW, db with Conv1's filter size, stride and pad (im2col and col2im inside)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(CONV_X_SHAPE)
    W = rng.standard_normal(CONV_W_SHAPE)
    b = rng.standard_normal(CONV_W_SHAPE[0])
    layer = Convolution(W, b, FILTER_STRIDE, FILTER_PAD)

    def backward(dout):
        dx = layer.backward(dout)
        return {"dx": dx, "dW": layer.dW, "db": layer.db}

    return _layer_rows("Convolution", rng, lambda: layer.forward(x), backward,
                       {"dx": (x, "op04_gemm_nt, op05_col2im"), "dW": (W, "op05_im2col, op04_gemm_tn"),
                        "db": (b, "op03_bias_grad")}, "round_off")


@_one_blas_thread
def check_channel_batch_norm(seed=SEED):
    """ChannelBatchNorm in training mode: dx, dgamma, dbeta."""
    rng = np.random.default_rng(seed)
    x = 2.0 * rng.standard_normal(BN_SHAPE) + 0.5  # channel mean and variance away from 0 and 1
    gamma = rng.uniform(0.5, 1.5, BN_SHAPE[1])     # not 1, so a backward that left out gamma would fail
    beta = rng.standard_normal(BN_SHAPE[1])
    layer = ChannelBatchNorm(gamma, beta)

    def backward(dout):
        dx = layer.backward(dout)
        return {"dx": dx, "dgamma": layer.dgamma, "dbeta": layer.dbeta}

    return _layer_rows("ChannelBatchNorm", rng, lambda: layer.forward(x, train_flg=True), backward,
                       {"dx": (x, "op03_bn_bwd"), "dgamma": (gamma, "op03_bn_bwd"),
                        "dbeta": (beta, "op03_bn_bwd")}, "truncation")


@_one_blas_thread
def check_softmax_ce(seed=SEED):
    """SoftmaxWithLoss dx with integer and one-hot labels; the §4 exception (module docstring)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(SOFTMAX_SHAPE)
    labels = rng.integers(0, SOFTMAX_SHAPE[1], SOFTMAX_SHAPE[0])
    rows = []
    for label_form, t in (("integer labels", labels), ("one-hot labels", np.eye(SOFTMAX_SHAPE[1])[labels])):
        layer = SoftmaxWithLoss()
        layer.forward(x, t)
        analytic = layer.backward(1)
        corrected = analytic * _ce_factor(layer.y, t)[:, None]
        numerical, _ = _numerical(lambda _: layer.forward(x, t), x)
        rows.append(_floor_row("SoftmaxWithLoss", f"dx ({label_form})", "op02_softmax_ce",
                               analytic, corrected, numerical))
    return rows


class _CorrectedSoftmaxWithLoss(SoftmaxWithLoss):
    """SoftmaxWithLoss whose backward returns the gradient of its loss as computed, +1e-7 included."""

    def backward(self, dout=1):
        return super().backward(dout) * _ce_factor(self.y, self.t)[:, None]


@_one_blas_thread
def check_model(seed=SEED):
    """Every parameter gradient of SimpleConvNetBN at the small sizes, at a generic parameter point.

    The parameters are redrawn in place (the layers hold these arrays) instead of kept at the
    initialisation, where gamma1 = 1 would hide a backward that left out gamma, and where W1's std of
    0.01 makes h a 1 % step of a W1 element. W1 ~ N(0, 1): BatchNorm1 makes the loss invariant to the
    scale of each W1 filter (apart from the 1e-6 under its square root), so W1's size only sets how
    small a step h is relative to it; the truncation error goes as (h / |W1|)**2, which is 1e-4 at
    the initialisation's |W1| ~ 0.01 and 1e-8 at |W1| ~ 1. W2, W3 ~ N(0, 1/fan_in), so the hidden
    values and the logits are of order 1. gamma1 in [0.5, 1.5]; biases and beta1 ~ N(0, 0.1**2),
    small and nonzero.
    Kink crossings: none at SEED; over seeds 0-199, 7 rows at seeds 54, 84, 172 and 184 (dW1 at
    three of them, dbeta1 at all four) have evaluations that cross a kink, and fail
    (`python -m ref.gradcheck --seeds 200` lists them).
    """
    rng = np.random.default_rng(seed)
    model = SimpleConvNetBN(input_dim=MODEL_INPUT_DIM, filter_num=MODEL_FILTER_NUM,
                            hidden_size=MODEL_HIDDEN_SIZE)
    for key, param in model.params.items():
        if key == "W1":
            param[...] = rng.standard_normal(param.shape)
        elif key.startswith("W"):
            param[...] = rng.standard_normal(param.shape) / math.sqrt(param.shape[0])
        elif key.startswith("gamma"):
            param[...] = rng.uniform(0.5, 1.5, param.shape)
        else:
            param[...] = 0.1 * rng.standard_normal(param.shape)
    x = rng.standard_normal((BATCH,) + MODEL_INPUT_DIM)
    t = rng.integers(0, model.params["b3"].size, BATCH)

    # gradient() as it is, and again with the corrected last layer: the rest of the backward pass is the
    # same code in both runs, so any error in it is in the corrected gradient as well.
    analytic = {key: grad.copy() for key, grad in model.gradient(x, t).items()}
    softmax_ce, model.last_layer = model.last_layer, _CorrectedSoftmaxWithLoss()
    corrected = {key: grad.copy() for key, grad in model.gradient(x, t).items()}
    model.last_layer = softmax_ce

    def pieces():
        return (model.layers["Relu1"].mask, model.layers["Relu2"].mask, model.layers["Pool1"].arg_max)

    numerical, crossings = {}, {}
    for key, param in model.params.items():
        numerical[key], crossings[key] = _numerical(lambda _: model.loss(x, t, train_flg=True), param, pieces)

    rows = []
    for key in model.params:
        scale, note = None, ""
        if key in ZERO_GRADIENT_PARAMS:
            borrowed, reason = ZERO_GRADIENT_PARAMS[key]
            scale = _own_scale(corrected[borrowed], numerical[borrowed])
            note = (f"{reason}; max|analytic| {np.abs(analytic[key]).max():.1e}, "
                    f"max|numerical| {np.abs(numerical[key]).max():.1e}; scaled by d{borrowed}'s scale")
        rows.append(_floor_row("SimpleConvNetBN", f"d{key}", "whole model", analytic[key], corrected[key],
                               numerical[key], scale=scale, crossings=crossings[key], note=note))
    return rows


CHECKS = (check_relu, check_pooling, check_affine, check_convolution, check_channel_batch_norm,
          check_softmax_ce, check_model)


def _format(row):
    floor = "-" if row.floor is None else f"{row.floor:.1e}"
    residual = "-" if row.residual is None else f"{row.residual:.1e}"
    if not row.passed:
        result = "FAIL"
    elif row.floor is not None and row.error > row.limit:
        result = "pass, §4 exception (+1e-7 floor)"
    else:
        result = "pass"
    extra = [row.note] if row.note else []
    if row.crossings:
        extra.append(f"{row.crossings} evaluations crossed a kink")
    return (f"{row.target:<17} {row.grad:<22} {str(row.shape):<14} {row.scale:<9.1e} {row.error:<9.1e} "
            f"{floor:<9} {residual:<9} {row.limit_name + ' ' + format(row.limit, '.0e'):<17} {result:<33} "
            f"{row.covers}" + (f"  [{'; '.join(extra)}]" if extra else ""))


def _header(seeds):
    blas = blas_libraries()
    print("Gradient check: analytic backward vs numerical_gradient (central difference, h = 1e-4), "
          f"float64, {seeds}")
    print("numpy BLAS: " + ("; ".join(blas) + ", limited to one thread while each check runs" if blas
                            else "none found by threadpoolctl, thread count not limited"))
    print("error = max|analytic - numerical| / scale, scale = max(max|analytic|, max|numerical|); "
          "§4 rows: floor = max|analytic - corrected| / scale, the limit applies to the residual "
          "= max|corrected - numerical| / scale")
    print("PROVISIONAL limits: " + ", ".join(f"{name} {value:.0e}" for name, value in PROVISIONAL.items()))
    print()


def _margin(limit, largest):
    """The limit divided by the largest value, as printed."""
    if largest == 0:
        return "inf"
    ratio = limit / largest
    return f"{ratio:.0f}x" if ratio < 1e4 else f"{ratio:.1e}x"


def _run_once():
    _header(f"seed {SEED}")
    print(f"{'target':<17} {'gradient':<22} {'shape':<14} {'scale':<9} {'error':<9} {'§4 floor':<9} "
          f"{'residual':<9} {'limit':<17} {'result':<33} covers")
    rows, failures = 0, 0
    for check in CHECKS:
        check_rows = check()
        if not check_rows:
            print(f"{check.__name__}: FAIL, no rows (nothing compared)")
            failures += 1
        for row in check_rows:
            print(_format(row))
            rows += 1
            failures += not row.passed
    print()
    print(f"{rows} rows, {failures} failed")
    return 1 if failures else 0


def sweep(seeds):
    """Run every check at seeds 0 to seeds - 1: a list of (seed, check, rows), in that order."""
    return [(seed, check, check(seed)) for seed in range(seeds) for check in CHECKS]


def _run_sweep(seeds):
    """Print, per row and per limit, the largest checked value over seeds 0 to seeds - 1.

    A row whose evaluations crossed a kink is listed as a crossing and left out of the largest
    values (its numerical gradient is not a derivative there); every other row must pass.
    """
    _header(f"seeds 0-{seeds - 1}")
    results = sweep(seeds)

    largest = {}  # (target, grad) -> (checked value, seed, row), in the order first met
    smallest_raw = {}  # §4 rows: (target, grad) -> (raw error, seed)
    by_limit = {name: None for name in PROVISIONAL}  # limit name -> (checked value, seed, row)
    crossed, failed, empty, row_count = [], [], [], 0
    for seed, check, rows in results:
        if not rows:
            empty.append((seed, check.__name__))
        for row in rows:
            row_count += 1
            key = (row.target, row.grad)
            if row.crossings:
                crossed.append((seed, row))
                continue
            if not row.passed:
                failed.append((seed, row))
            if key not in largest or row.checked > largest[key][0]:
                largest[key] = (row.checked, seed, row)
            if by_limit[row.limit_name] is None or row.checked > by_limit[row.limit_name][0]:
                by_limit[row.limit_name] = (row.checked, seed, row)
            if row.floor is not None and (key not in smallest_raw or row.error < smallest_raw[key][0]):
                smallest_raw[key] = (row.error, seed)

    print(f"Largest checked value over seeds 0-{seeds - 1}, per row (the residual for §4 rows); "
          "for §4 rows also the smallest raw error")
    print(f"{'target':<17} {'gradient':<22} {'limit':<17} {'largest':<9} {'margin':<9} {'seed':>4}  "
          f"{'smallest raw':<12} {'seed':>4}")
    for (target, grad), (value, seed, row) in largest.items():
        raw = smallest_raw.get((target, grad))
        raw_text = f"{raw[0]:<12.1e} {raw[1]:>4}" if raw else f"{'-':<12} {'-':>4}"
        print(f"{target:<17} {grad:<22} {row.limit_name + ' ' + format(row.limit, '.0e'):<17} "
              f"{value:<9.1e} {_margin(row.limit, value):<9} {seed:>4}  {raw_text}")
    print()
    print(f"Per limit: largest checked value over seeds 0-{seeds - 1}, margin = limit / largest")
    print(f"{'limit':<11} {'value':<7} {'largest':<9} {'margin':<9} where")
    for name, worst in by_limit.items():
        if worst is None:
            print(f"{name:<11} {PROVISIONAL[name]:<7.0e} no rows")
            continue
        value, seed, row = worst
        print(f"{name:<11} {PROVISIONAL[name]:<7.0e} {value:<9.1e} {_margin(PROVISIONAL[name], value):<9} "
              f"{row.target} {row.grad}, seed {seed}")
    zero_rows = {("SimpleConvNetBN", "d" + key) for key in ZERO_GRADIENT_PARAMS}
    raw = {}  # target -> (smallest raw error, seed, grad), §4 rows with a nonzero true gradient
    for (target, grad), (error, seed) in smallest_raw.items():
        if (target, grad) not in zero_rows and (target not in raw or error < raw[target][0]):
            raw[target] = (error, seed, grad)
    if raw:
        print()
        print(f"§4 rows with a nonzero true gradient: smallest raw error over seeds 0-{seeds - 1}, "
              "against the truncation limit")
        for target, (error, seed, grad) in raw.items():
            print(f"{target:<17} {error:.1e} ({grad}, seed {seed}), "
                  f"{'above' if error > PROVISIONAL['truncation'] else 'below'} the limit "
                  f"{PROVISIONAL['truncation']:.0e}")
    print()
    crossing_seeds = ", ".join(str(seed) for seed in sorted({seed for seed, _ in crossed}))
    print(f"Kink crossings (rows left out of the largest values): {len(crossed)} rows"
          + (f", at seeds {crossing_seeds}" if crossed else ""))
    for seed, row in crossed:
        print(f"  seed {seed}: {row.target} {row.grad}, {row.crossings} evaluations crossed a kink")
    for seed, row in failed:
        print(f"FAIL seed {seed}: " + _format(row))
    for seed, name in empty:
        print(f"FAIL seed {seed}: {name}, no rows (nothing compared)")
    print()
    print(f"{seeds} seeds, {row_count} rows, {len(crossed)} crossed a kink, "
          f"{len(failed) + len(empty)} failed")
    return 1 if failed or empty else 0


def main(argv=()):
    """Run every check at SEED and print the rows; with --seeds N, the sweep over seeds 0 to N-1."""
    parser = argparse.ArgumentParser(prog="python -m ref.gradcheck", description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, metavar="N",
                        help="run every check at seeds 0 to N-1 and print, per row and per limit, the "
                             "largest value over them and the limit divided by it (rows that cross a "
                             "kink are listed and left out; exit 1 if any other row fails)")
    args = parser.parse_args(argv)
    if args.seeds is None:
        return _run_once()
    if args.seeds < 1:
        parser.error("--seeds needs N >= 1")
    return _run_sweep(args.seeds)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

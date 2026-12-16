"""Cross-check of the reference against PyTorch, in float64 on CPU (CONTEXT §9: S1 and its PyTorch details).

PyTorch is the independent oracle: each check_*() runs the reference (a layer of ref/dlfs/layers.py,
Adam of ref/dlfs/optimizer.py, or the whole model of ref/model.py) and the same computation through
torch's own functional ops and autograd, or torch.optim.Adam (never the book's formula rewritten in
torch), and returns one Row per compared quantity and case. main() prints the table, one line per
target, and exits 1 if any row fails; tests/test_ref_crosscheck.py asserts the same rows. With
--seeds N, main() runs every check at seeds 0 to N-1 instead and prints, per limit, the largest error
over them (the measurements PROVISIONAL quotes). torch and threadpoolctl are dev dependencies
(pyproject.toml group "dev"): this module refuses to import without them, and ref/dlfs and
ref/model.py import neither.

Targets, torch oracle, compared quantities (semantics confirmed against the installed torch's
docstrings and Python source, torch 2.15.0+cpu):

    ReLU              F.relu + autograd             out, dx
    softmax+CE        F.cross_entropy + autograd    dx; loss difference against its prediction
    conv (im2col)     F.conv2d + autograd           out, dx, dW, db
    maxpool           F.max_pool2d + autograd       out, dx
    ChannelBatchNorm  F.batch_norm(training=True)   out, dx, dgamma, dbeta (running statistics left out)
    Adam              torch.optim.Adam, eps = 0     p, m, v after every step
    SimpleConvNetBN   the model from F.conv2d,      loss difference against its prediction; the
                      F.batch_norm, F.relu,         gradient of every parameter (W1 b1 gamma1 beta1
                      F.max_pool2d, F.linear,       W2 b2 W3 b3)
                      F.cross_entropy + autograd

Every array is float64, every tensor is created on the CPU with dtype torch.float64, and a comparison
of anything else fails. Each check runs with one torch intra-op thread and with numpy's BLAS limited to
one thread through threadpoolctl (both restored afterwards): with more threads, a library may split a
long reduction across threads and change a result in its last bit, so the printed errors would depend
on the machine's core count. main() prints the BLAS library that threadpoolctl found and limited.

Error measure (scaled error): max_i |reference_i - torch_i| / S with S = max(max_i |reference_i|,
max_i |torch_i|), the largest elementwise difference relative to the quantity's own size. The
softmax+CE loss rows and the Adam p row use another S, given where they are computed. A comparison
that checks nothing (empty, all zero on both sides, a NaN or Inf, different shapes, not float64) gets
an infinite error, so it fails.

softmax+CE (CONTEXT §4): cross_entropy_error computes L_ref = -mean(log(y_t + 1e-7)), while
F.cross_entropy (class-index targets, reduction "mean", no weights) computes L_torch = -mean(log y_t)
through log_softmax. So L_torch - L_ref = mean(log(1 + 1e-7 / y_t)) exactly, up to rounding: about
1e-6 for y_t near 0.1. The loss row checks the measured L_torch - L_ref against that prediction, not
against a loose limit. The backward pass leaves the 1e-7 out: SoftmaxWithLoss.backward returns
(y - onehot(t)) / B, which is exactly the gradient of L_torch with respect to the logits, i.e. the
x.grad that autograd gives for F.cross_entropy(x, t); dx is compared with that directly.

ChannelBatchNorm: F.batch_norm(x, None, None, gamma, beta, training=True, eps=1e-6) normalizes each
channel over N, H, W with the batch mean and the biased batch variance, as
(x - mean) / sqrt(var + eps) * gamma + beta, the book's formula with its 10e-7 (= 1e-6). With no
running statistics passed, torch keeps none; the reference's running_mean and running_var are not
compared, since torch's momentum means the reverse (book 0.9 = torch 0.1) and torch's running
variance is the unbiased one.

Adam: torch.optim.Adam on the CPU (its single-tensor implementation, the CPU default, pinned with
foreach=False, fused=False) does m.lerp_(g, 1 - beta1); v.mul_(beta2).addcmul_(g, g, 1 - beta2);
p -= lr / (1 - beta1**t) * m / (sqrt(v) / sqrt(1 - beta2**t) + eps). Rewritten in the book's form
p -= lr_t * m / (sqrt(v) + eps') with lr_t = lr * sqrt(1 - beta2**t) / (1 - beta1**t), torch's eps
becomes eps' = eps * sqrt(1 - beta2**t), which changes with t; the book adds eps itself. With eps = 0
on both sides (the reference's eps argument, Q5) the two formulas are the same. Every gradient
element is at least 0.01 in magnitude: with eps = 0 a zero gradient at step 1 gives 0 / 0. So this
does not check the reference's default eps = 1e-7, which the two libraries place differently.

SimpleConvNetBN: the model at its default sizes (input (B, 1, 28, 28), Conv1 30 filters 5x5,
BatchNorm1 in training mode, Pool1 2x2 stride 2, Affine 4320 -> 100 -> 10), built in torch from the
functional ops above and F.linear, with the reference's own parameter arrays. Layouts: the
reference's conv weight (FN, C, FH, FW) is F.conv2d's (out_channels, in_channels, kH, kW) as it is;
the reference's Affine weight is (in, out) and computes x @ W, while F.linear takes (out, in), so W2
and W3 go in transposed (_torch_layout); Affine1 flattens the NCHW pooling output to (N, C*H*W) on
both sides (_flatten). The torch leaves are the parameters in the reference's layout, so autograd
returns each gradient in that layout. Two parameter points: the model's own initialisation (the
book's weights after np.random.seed(seed): W ~ 0.01 N(0, 1), biases 0, gamma1 = 1, beta1 = 0) and a
generic point drawn as in ref/gradcheck.py's check_model (gamma1 != 1, beta1 and biases != 0; each
gradient's size is the scale column of main()'s output). The loss row is the softmax+CE loss row
above for the whole model: L_torch - L_ref against mean(log(1 + 1e-7 / y_t)), y_t from the
reference's softmax. The gradients are compared directly: the reference's gradient() leaves the 1e-7
out (SoftmaxWithLoss.backward), so it is the gradient of L_torch. The Conv1 bias gradient is
identically zero in exact arithmetic
(train-mode BatchNorm1 subtracts each channel's mean, cancelling the bias), so both sides hold
rounding only; its row is divided by the scale of dW1, which Conv1's backward computes from the same
dout, as ref/gradcheck.py does for its db1 row: an error in db1 above limit * that scale fails it.
Batch sizes 2 and 3 (MODEL_BATCHES).

Not covered here: ChannelBatchNorm with train_flg=False and its running statistics, Adam with
eps != 0, float32 inputs, pooling with pad > 0, ties in a pooling window (tie-breaking: both take the
first maximum in row-major window order, checked by hand, not here), the model at the training batch
sizes (100, 128), and NaN or Inf inputs. Affine is covered only inside the model (F.linear) and by
ref/gradcheck.py, not as a layer of its own.
"""

import argparse
import functools
import math
import sys
from dataclasses import dataclass

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError as error:
    raise ImportError(
        "ref.crosscheck_torch needs PyTorch and threadpoolctl, dev dependencies of this project "
        "(pyproject.toml, dependency group 'dev'); install them with `uv sync` (the dev group is "
        "synced by default)"
    ) from error

from ref.dlfs.layers import ChannelBatchNorm, Convolution, Pooling, Relu, SoftmaxWithLoss
from ref.dlfs.optimizer import Adam
from ref.model import FILTER_PAD, FILTER_STRIDE, POOL_SIZE, POOL_STRIDE, SimpleConvNetBN

# Pass/fail limits on the scaled error. PROVISIONAL (CONTEXT §1.2; the answer recorded in task 008):
# reported with S1, not final, and separate from the kernel tolerances in tests/tolerances.py.
# Basis: both sides compute the same formula in float64, so they differ by rounding only: a few
# eps = 2.2e-16 times the conditioning of the quantity. For a sum of K terms computed in another
# order the difference is about sqrt(K) * eps * R relative to the result (the worst-case bound
# K * eps * R needs every rounding to have the same sign), with R = max_i sum|terms|_i / max|result|
# the conditioning (the comparison divides by max|result|). R depends on the data and is not
# measured here; each basis states the R, or the like factor, up to which the limit holds.
# "Measured" quotes this module's output: at SEED from `python -m ref.crosscheck_torch`, over
# seeds 0-199 from `python -m ref.crosscheck_torch --seeds 200` (the largest error among the rows
# a limit applies to, and the limit divided by it).
PROVISIONAL = {
    # No rounding at all: every output element is a copy of one input element or 0 (ReLU out and
    # dx, max pooling out, max pooling dx for windows that do not overlap, where each x element
    # receives at most one dout and 0 + d = d). The two sides must agree bit for bit. Measured: 0
    # at SEED and over seeds 0-199.
    "exact": 0.0,
    # Sums of up to K = 1728 products (dW and db of Conv1 at B = 3 sum over B * 24 * 24 positions;
    # out sums at most 75 products and the bias, dx at most 750: 30 filters x 25 offsets).
    # sqrt(K) * eps = 9.2e-15, so the limit holds for R up to 108 (up to 2.6 under the worst-case
    # bound). Measured: 2.2e-15 at SEED (dW); 4.9e-15 over seeds 0-199 (db, seed 149), margin 206x.
    "conv": 1e-12,
    # Overlapping windows (3x2, stride 1): a dx element sums at most 6 dout values. Two summation
    # orders differ by at most 2 * 5 * eps * sum|terms| <= 60 * eps * max|dout| = 1.3e-14 (taking
    # max|dx| ~ max|dout|). Measured: 1.5e-16 at SEED; 3.5e-16 over seeds 0-199 (seed 42), margin 57x.
    "pool_overlap": 2e-14,
    # Each channel reduces over M = N * H * W <= 1728 elements (B = 3, 24x24): mean and variance in
    # forward, two sums in backward, dgamma and dbeta. The same sqrt(M) * eps * R estimate as conv:
    # the limit holds for R up to 108. Measured: 2.8e-15 at SEED (dbeta); 5.8e-15 over seeds 0-199
    # (dbeta, seed 180), margin 173x.
    "batch_norm": 1e-12,
    # dx = (y - onehot(t)) / B with y = softmax: each y rounds to about 11 eps relative (exp, a
    # 10-term sum, a division) on either side, so the two differ by about 2 * 11 * eps * max(y) / B.
    # The error divides by max|dx|, which is smaller than max(y) / B by the factor
    # F = max(y) / (B * max|dx|) when y is close to one-hot: the bound is 2 * 11 * eps * F = 4.9e-15 * F,
    # and the limit holds for F up to 20. Measured: 3.3e-16 at SEED; 1.9e-15 over seeds 0-199
    # (seed 140), margin 54x.
    "softmax_ce_dx": 1e-13,
    # The loss row: |(L_torch - L_ref) - prediction| / (1 + |L_torch|). Each per-example loss rounds
    # to about 15 eps * (1 + |log y_t|) on either side (the softmax's relative rounding becomes an
    # absolute error under the log; log and log_softmax round relative to |log y_t|), so the mean
    # does too, and the difference of the two losses to 30 eps * (1 + |L|) = 6.7e-15 * (1 + |L|);
    # the prediction's own rounding (eps * prediction) is negligible. Measured: 1.3e-16 at SEED;
    # 3.3e-16 over seeds 0-199 (seed 11), margin 30x. Relative to the prediction,
    # |measured - predicted| / predicted is at most 3.7e-10 at SEED and 2.1e-9 over seeds 0-199.
    "ce_loss": 1e-14,
    # p - p_0, divided by its own scale max|p_t - p_0|. The two sides compute the update with
    # different roundings, so each step can leave their p on neighbouring doubles: at most
    # ulp(|p|) <= 2**-50 = 8.9e-16 per step while |p| < 8 (p_0 ~ N(0, 1): |p_0| >= 8 has probability
    # 1.2e-15 per element; 10 steps move p by about 10 * lr = 0.01), 8.9e-15 over ADAM_STEPS = 10.
    # The scale is at least lr = 1e-3 (in exact arithmetic step 1 moves every element by
    # lr * sign(g)), so the bound is 8.9e-12. Measured: 2.2e-13 at SEED; 3.0e-13 over seeds 0-199
    # (seed 154), margin 34x.
    "adam_p": 1e-11,
    # m and v: elementwise recurrences, about 2 roundings per step of size eps * max|g|, so
    # 20 eps * max|g| over 10 steps. The signs of g are random, so max|m| of a tensor can fall below
    # max|g| by a factor F (v has no cancellation): the bound is 20 * eps * F = 4.4e-15 * F, and the
    # limit holds for F up to 22. Measured: 5.4e-16 at SEED (v); 6.8e-16 over seeds 0-199
    # (m, seed 171), margin 147x.
    "adam_state": 1e-13,
    # SimpleConvNetBN at its default sizes, B <= 3: the loss row (as ce_loss) and every parameter
    # gradient (db1 divided by dW1's scale). Each compared value ends a chain of reductions that each
    # side computes in its own order. dW1 and db1 end the longest, 11 reductions: forward Conv1
    # (K = 25), BatchNorm1's mean and variance (M = B * 24 * 24 <= 1728), Affine1 (K = 4320),
    # Affine2 (K = 100), the softmax sum (10); backward Affine2 dx (10), Affine1 dx (100),
    # BatchNorm1's two sums (M), Conv1's dW1 or db1 (M). Each is about sqrt(K) * eps * R
    # = 1.5e-14 * R relative for K <= 4320, and a difference made early is carried along and adds to
    # the later ones: 11 * 1.5e-14 * R = 1.6e-13 * R, so the limit holds for R up to 6 on average
    # per reduction. The loss row adds the logits' difference to ce_loss's 30 eps * (1 + |L|): the
    # loss moves by at most sum_j |y_j - onehot(t)_j| <= 2 times the largest logit difference, the
    # forward part of the same chain. Measured: 6.7e-15 at SEED (db1); 4.5e-14 over seeds 0-199
    # (db1, seed 153), margin 22x. The loss rows alone: 2.5e-16 at SEED and 1.2e-15 over seeds 0-199
    # (margin 837x), and |measured - predicted| / predicted is at most 7.3e-10 at SEED and 4.1e-9
    # over seeds 0-199.
    "model": 1e-12,
}

# The constant cross_entropy_error adds inside the log (ref/dlfs/functions.py).
CE_DELTA = 1e-7
# The reference's epsilon under ChannelBatchNorm's square root, 10e-7 in ref/dlfs/layers.py.
BN_EPS = 1e-6

SEED = 0
# ReLU: the model's two ReLU input shapes (CONTEXT §6), at B = 1 and B = 3.
RELU_SHAPES = ((1, 30, 24, 24), (3, 30, 24, 24), (1, 100), (3, 100))
# softmax+CE: logits (B, 10) as in the model.
SOFTMAX_BATCHES = (1, 3, 128)
SOFTMAX_CLASSES = 10
# conv: (x shape, W shape, stride, pad).
CONV_CASES = (
    ((1, 1, 28, 28), (30, 1, 5, 5), 1, 0),  # Conv1, B = 1
    ((3, 1, 28, 28), (30, 1, 5, 5), 1, 0),  # Conv1, B = 3
    ((2, 3, 8, 10), (4, 3, 5, 5), 1, 0),    # several input channels, non-square input
    ((2, 3, 9, 7), (4, 3, 3, 2), 2, 1),     # non-square filter, stride 2, pad 1, odd sizes
)
# maxpool: (x shape, pool_h, pool_w, stride). pad stays 0, as in the model: the book's
# Pooling.forward leaves pad out of its output size (the model never pads).
POOL_CASES = (
    ((1, 30, 24, 24), 2, 2, 2),  # Pool1, B = 1
    ((3, 30, 24, 24), 2, 2, 2),  # Pool1, B = 3
    ((2, 3, 7, 9), 2, 2, 2),     # odd non-square input: the last row and column are dropped
    ((2, 3, 7, 8), 3, 2, 1),     # overlapping non-square windows: dx sums over windows
)
# ChannelBatchNorm: BatchNorm1's input shape at B = 1 and B = 3, and a small non-square one.
BN_SHAPES = ((1, 30, 24, 24), (3, 30, 24, 24), (2, 4, 5, 7))
# Adam: the book's hyperparameters, on every parameter tensor of the model at its default sizes.
ADAM_STEPS = 10
ADAM_LR = 0.001
ADAM_BETAS = (0.9, 0.999)
ADAM_MIN_GRADIENT = 0.01
# SimpleConvNetBN at its default sizes. Batch sizes: small, so that every reduction stays within
# the lengths the limit "model" is based on (BatchNorm1 and Conv1's dW1, db1 sum over B * 576 <= 1728
# elements, as the layer cases at B = 3 do); at least 2, so that every batch reduction (Affine dW and
# db, BatchNorm1's statistics, Conv1's dW1 and db1, the mean loss) sums over more than one example;
# two sizes, so that a quantity scaled by the wrong batch count cannot match at both.
MODEL_BATCHES = (2, 3)
MODEL_INPUT_DIM = (1, 28, 28)
MODEL_CLASSES = 10
MODEL_POINTS = ("initialisation", "generic point")
# The Affine weights, stored (in, out) by the reference and (out, in) by F.linear.
AFFINE_WEIGHTS = ("W2", "W3")
# Model parameters whose true gradient is identically zero: param -> (param whose gradient scale the
# row borrows, reason); as in ref/gradcheck.py. The borrowed gradient is computed by the same layer
# from the same dout, so the row sees an error in the zero gradient down to limit * that scale.
ZERO_GRADIENT_PARAMS = {
    "b1": ("W1", "true gradient 0: train-mode BatchNorm1 subtracts each channel's mean, "
                 "cancelling Conv1's bias"),
}

# Target name -> the torch side it is compared with, in the order main() prints.
ORACLES = {
    "ReLU": "F.relu, autograd",
    "softmax+CE": "F.cross_entropy, autograd",
    "conv (im2col)": "F.conv2d, autograd",
    "maxpool": "F.max_pool2d, autograd",
    "ChannelBatchNorm": "F.batch_norm(training=True, eps=1e-6)",
    "Adam": "torch.optim.Adam, eps=0",
    "SimpleConvNetBN": "torch functional ops, autograd",
}


@dataclass(frozen=True)
class Row:
    """One compared quantity of one case."""

    target: str                      # key of ORACLES
    case: str                        # shapes and settings of the case
    quantity: str                    # e.g. "dW"
    error: float                     # scaled error; inf if the comparison checks nothing
    limit_name: str                  # key in PROVISIONAL
    scale: float = math.nan          # S, the divisor of error
    note: str = ""
    predicted: float | None = None   # loss rows: mean(log(1 + 1e-7 / y_t))
    measured: float | None = None    # loss rows: L_torch - L_ref

    @property
    def limit(self) -> float:
        return PROVISIONAL[self.limit_name]

    @property
    def passed(self) -> bool:
        return self.error <= self.limit


def scaled_error(reference, oracle, scale=None):
    """Return (error, reason): max|reference - oracle| / scale, and why the comparison is invalid.

    scale defaults to max(max|reference|, max|oracle|). An invalid comparison (oracle missing,
    different shapes, not float64, empty, a NaN or Inf, or scale 0 as when both sides are all zero)
    returns an infinite error and a non-empty reason, so it can never pass.
    """
    if oracle is None:
        return math.inf, "no torch value"
    if reference.shape != oracle.shape:
        return math.inf, f"shapes differ: {reference.shape} vs {oracle.shape}"
    if reference.dtype != np.float64 or oracle.dtype != np.float64:
        return math.inf, f"not float64: {reference.dtype} vs {oracle.dtype}"
    if reference.size == 0:
        return math.inf, "empty: nothing compared"
    if not (np.isfinite(reference).all() and np.isfinite(oracle).all()):
        return math.inf, "NaN or Inf"
    if scale is None:
        scale = _own_scale(reference, oracle)
    if not scale > 0:
        return math.inf, "both sides are all zero: nothing compared"
    return float(np.abs(reference - oracle).max() / scale), ""


def _own_scale(reference, oracle):
    return float(max(np.abs(reference).max(), np.abs(oracle).max()))


def _tensor(array, requires_grad=False):
    """A float64 CPU tensor holding a copy of a float64 array (anything else is refused, not cast)."""
    if not isinstance(array, np.ndarray) or array.dtype != np.float64:
        raise TypeError(f"expected a float64 ndarray, got {type(array).__name__} "
                        f"{getattr(array, 'dtype', '')}")
    return torch.tensor(array, dtype=torch.float64, device="cpu", requires_grad=requires_grad)


def _array(tensor):
    """The values of a torch result as an ndarray (dtype kept, so a non-float64 result fails), or None."""
    return None if tensor is None else tensor.detach().cpu().numpy()


def _single_threaded(check):
    """Run check with one torch intra-op thread and numpy's BLAS limited to one thread.

    Both are restored afterwards: torch's count by torch.set_num_threads, the BLAS limit by
    threadpool_limits on leaving its with block.
    """

    @functools.wraps(check)
    def run(*args, **kwargs):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with threadpool_limits(limits=1, user_api="blas"):
                return check(*args, **kwargs)
        finally:
            torch.set_num_threads(threads)

    return run


def blas_libraries():
    """The BLAS libraries threadpoolctl finds in this process (numpy's among them), one string each."""
    return [f"{info['internal_api']} {info['version']} ({info['prefix']}, "
            f"threading layer {info.get('threading_layer', 'unknown')})"
            for info in threadpool_info() if info["user_api"] == "blas"]


def _compare(target, case, reference, oracle, limit_names):
    """Rows for one case: reference and oracle map the same quantity names to arrays (oracle: tensors)."""
    rows = []
    for quantity, limit_name in limit_names.items():
        ref_value, torch_value = reference[quantity], _array(oracle[quantity])
        error, reason = scaled_error(ref_value, torch_value)
        scale = math.nan if reason else _own_scale(ref_value, torch_value)
        rows.append(Row(target, case, quantity, error, limit_name, scale=scale, note=reason))
    return rows


def _shape(shape):
    return "(" + ",".join(str(n) for n in shape) + ")"


def _loss_row(target, case, ref_loss, torch_loss, y_t, limit_name):
    """The §4 loss row: measured L_torch - L_ref against the predicted mean(log(1 + 1e-7 / y_t))."""
    # log1p: log(1 + 1e-7 / y_t) through 1 + 1e-7 / y_t would lose about 1e-10 of it.
    predicted = float(np.mean(np.log1p(CE_DELTA / y_t)))
    measured = torch_loss - ref_loss
    # Each per-example loss rounds to a few eps times (1 + |log y_t|): the softmax's relative
    # rounding becomes an absolute error under the log, which itself rounds relative to |log y_t|.
    scale = 1.0 + abs(torch_loss)
    error = abs(measured - predicted) / scale
    note = "" if math.isfinite(error) else "NaN or Inf in a loss or the prediction"
    return Row(target, case, "loss", math.inf if note else error, limit_name, scale=scale, note=note,
               predicted=predicted, measured=measured)


@_single_threaded
def check_relu(seed=SEED):
    """Relu out and dx on the model's ReLU input shapes."""
    rng = np.random.default_rng(seed)
    rows = []
    for shape in RELU_SHAPES:
        # Every |x| is at least 0.1: no element sits on the kink at 0.
        x = rng.uniform(0.1, 1.0, shape) * rng.choice([-1.0, 1.0], shape)
        dout = rng.standard_normal(shape)
        layer = Relu()
        out = layer.forward(x)
        dx = layer.backward(dout.copy())  # Relu.backward writes into the dout it is given

        x_t = _tensor(x, requires_grad=True)
        out_t = F.relu(x_t)
        out_t.backward(_tensor(dout))
        rows += _compare("ReLU", f"x {_shape(shape)}", {"out": out, "dx": dx},
                         {"out": out_t, "dx": x_t.grad}, {"out": "exact", "dx": "exact"})
    return rows


@_single_threaded
def check_softmax_ce(seed=SEED):
    """SoftmaxWithLoss dx and loss, integer and one-hot labels; the loss row is the §4 prediction."""
    rng = np.random.default_rng(seed)
    rows = []
    for batch in SOFTMAX_BATCHES:
        # Logits of standard deviation 3: y_t spreads over several decades, so the predicted
        # shift mean(log(1 + 1e-7 / y_t)) is not one constant.
        x = 3.0 * rng.standard_normal((batch, SOFTMAX_CLASSES))
        labels = rng.integers(0, SOFTMAX_CLASSES, batch)

        x_t = _tensor(x, requires_grad=True)
        loss_t = F.cross_entropy(x_t, torch.tensor(labels, dtype=torch.int64), reduction="mean")
        loss_t.backward()
        torch_loss = loss_t.item()

        for label_form, t in (("integer labels", labels),
                              ("one-hot labels", np.eye(SOFTMAX_CLASSES)[labels])):
            case = f"x {_shape(x.shape)}, {label_form}"
            layer = SoftmaxWithLoss()
            ref_loss = float(layer.forward(x, t))
            dx = layer.backward(1)
            rows += _compare("softmax+CE", case, {"dx": dx}, {"dx": x_t.grad}, {"dx": "softmax_ce_dx"})
            y_t = layer.y[np.arange(batch), labels]
            rows.append(_loss_row("softmax+CE", case, ref_loss, torch_loss, y_t, "ce_loss"))
    return rows


@_single_threaded
def check_convolution(seed=SEED):
    """Convolution (im2col, GEMM, col2im) out, dx, dW, db."""
    rng = np.random.default_rng(seed)
    rows = []
    for x_shape, w_shape, stride, pad in CONV_CASES:
        x = rng.standard_normal(x_shape)
        W = rng.standard_normal(w_shape)
        b = rng.standard_normal(w_shape[0])
        layer = Convolution(W, b, stride, pad)
        out = layer.forward(x)
        dout = rng.standard_normal(out.shape)
        dx = layer.backward(dout.copy())

        x_t, W_t, b_t = (_tensor(a, requires_grad=True) for a in (x, W, b))
        out_t = F.conv2d(x_t, W_t, b_t, stride=stride, padding=pad)
        out_t.backward(_tensor(dout))
        case = f"x {_shape(x_shape)}, W {_shape(w_shape)}, stride {stride}, pad {pad}"
        rows += _compare("conv (im2col)", case,
                         {"out": out, "dx": dx, "dW": layer.dW, "db": layer.db},
                         {"out": out_t, "dx": x_t.grad, "dW": W_t.grad, "db": b_t.grad},
                         {"out": "conv", "dx": "conv", "dW": "conv", "db": "conv"})
    return rows


@_single_threaded
def check_pooling(seed=SEED):
    """Pooling (max) out and dx."""
    rng = np.random.default_rng(seed)
    rows = []
    for shape, pool_h, pool_w, stride in POOL_CASES:
        # A permutation of evenly spaced values: no two elements are equal, so no window has a tie
        # and the argmax does not depend on tie-breaking.
        x = rng.permutation(np.linspace(-1.0, 1.0, math.prod(shape))).reshape(shape)
        layer = Pooling(pool_h, pool_w, stride)
        out = layer.forward(x)
        dout = rng.standard_normal(out.shape)
        dx = layer.backward(dout.copy())

        x_t = _tensor(x, requires_grad=True)
        out_t = F.max_pool2d(x_t, kernel_size=(pool_h, pool_w), stride=stride, padding=0,
                             ceil_mode=False)
        out_t.backward(_tensor(dout))
        # Windows that do not overlap pass each dout element to one x element: no arithmetic.
        overlap = stride < pool_h or stride < pool_w
        case = f"x {_shape(shape)}, window {pool_h}x{pool_w}, stride {stride}"
        rows += _compare("maxpool", case, {"out": out, "dx": dx}, {"out": out_t, "dx": x_t.grad},
                         {"out": "exact", "dx": "pool_overlap" if overlap else "exact"})
    return rows


@_single_threaded
def check_channel_batch_norm(seed=SEED):
    """ChannelBatchNorm in training mode: out, dx, dgamma, dbeta (running statistics left out)."""
    rng = np.random.default_rng(seed)
    rows = []
    for shape in BN_SHAPES:
        channels = shape[1]
        # Each channel with its own mean and spread, away from 0 and 1; gamma not 1, beta not 0.
        spread = rng.uniform(0.5, 2.0, channels)[None, :, None, None]
        offset = rng.standard_normal(channels)[None, :, None, None]
        x = spread * rng.standard_normal(shape) + offset
        gamma = rng.uniform(0.5, 1.5, channels)
        beta = rng.standard_normal(channels)
        layer = ChannelBatchNorm(gamma, beta)
        out = layer.forward(x, train_flg=True)
        dout = rng.standard_normal(shape)
        dx = layer.backward(dout.copy())

        x_t, gamma_t, beta_t = (_tensor(a, requires_grad=True) for a in (x, gamma, beta))
        out_t = F.batch_norm(x_t, None, None, weight=gamma_t, bias=beta_t, training=True,
                             eps=BN_EPS)
        out_t.backward(_tensor(dout))
        rows += _compare("ChannelBatchNorm", f"x {_shape(shape)}",
                         {"out": out, "dx": dx, "dgamma": layer.dgamma, "dbeta": layer.dbeta},
                         {"out": out_t, "dx": x_t.grad, "dgamma": gamma_t.grad, "dbeta": beta_t.grad},
                         {"out": "batch_norm", "dx": "batch_norm", "dgamma": "batch_norm",
                          "dbeta": "batch_norm"})
    return rows


@_single_threaded
def check_adam(seed=SEED):
    """Adam with eps = 0 against torch.optim.Adam: p, m and v of every tensor after every step.

    p is compared through its displacement p_t - p_0 (both sides start from the same p_0): Adam
    computes the displacement, and p_0's own size would hide an error in it. The row's error is the
    largest over the tensors and steps; its scale and note are those of that tensor and step.
    """
    rng = np.random.default_rng(seed)
    shapes = {key: param.shape for key, param in SimpleConvNetBN().params.items()}
    params = {key: rng.standard_normal(shape) for key, shape in shapes.items()}
    start = {key: param.copy() for key, param in params.items()}
    tensors = {key: _tensor(param, requires_grad=True) for key, param in params.items()}

    reference = Adam(lr=ADAM_LR, beta1=ADAM_BETAS[0], beta2=ADAM_BETAS[1], eps=0.0)
    oracle = torch.optim.Adam(list(tensors.values()), lr=ADAM_LR, betas=ADAM_BETAS, eps=0.0,
                              foreach=False, fused=False)

    worst = {}  # quantity -> (error, scale, note)
    for step in range(1, ADAM_STEPS + 1):
        grads = {key: rng.uniform(ADAM_MIN_GRADIENT, 1.0, shape) * rng.choice([-1.0, 1.0], shape)
                 for key, shape in shapes.items()}
        reference.update(params, grads)
        for key, tensor in tensors.items():
            tensor.grad = _tensor(grads[key])
        oracle.step()

        for key, tensor in tensors.items():
            state = oracle.state[tensor]
            compared = {
                "p": (params[key] - start[key], _array(tensor) - start[key]),
                "m": (reference.m[key], _array(state.get("exp_avg"))),
                "v": (reference.v[key], _array(state.get("exp_avg_sq"))),
            }
            for quantity, (ref_value, torch_value) in compared.items():
                error, reason = scaled_error(ref_value, torch_value)
                scale = math.nan if reason else _own_scale(ref_value, torch_value)
                note = f"largest at {key}, step {step}" + (f": {reason}" if reason else "")
                if quantity not in worst or error > worst[quantity][0]:
                    worst[quantity] = (error, scale, note)

    case = (f"{len(shapes)} tensors of the model ({sum(math.prod(s) for s in shapes.values())} "
            f"elements), {ADAM_STEPS} steps")
    limit_names = {"p": "adam_p", "m": "adam_state", "v": "adam_state"}
    return [Row("Adam", case, quantity + (" - p_0" if quantity == "p" else ""), error,
                limit_names[quantity], scale=scale, note=note)
            for quantity, (error, scale, note) in worst.items()]


def _initialised_model(seed):
    """SimpleConvNetBN at its default sizes with its own initialisation, after np.random.seed(seed).

    The model draws its weights from NumPy's global random state, as the book does; the previous
    state is restored afterwards, so the check leaves no trace in it.
    """
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        return SimpleConvNetBN()
    finally:
        np.random.set_state(state)


def _redraw_generic(params, rng):
    """Redraw the parameters in place at a generic point, as ref/gradcheck.py's check_model does.

    W1 ~ N(0, 1), W2 and W3 ~ N(0, 1/fan_in) (hidden values and logits of order 1), gamma1 in
    [0.5, 1.5], biases and beta1 ~ N(0, 0.1**2): gamma1 != 1 and beta1 != 0, unlike the initialisation.
    """
    for key, param in params.items():
        if key == "W1":
            param[...] = rng.standard_normal(param.shape)
        elif key.startswith("W"):
            param[...] = rng.standard_normal(param.shape) / math.sqrt(param.shape[0])
        elif key.startswith("gamma"):
            param[...] = rng.uniform(0.5, 1.5, param.shape)
        else:
            param[...] = 0.1 * rng.standard_normal(param.shape)


def _torch_layout(key, tensor):
    """The reference's parameter `key` in the layout torch's functional op takes.

    The reference's Affine weight is (in, out) and computes x @ W; F.linear takes (out, in) and
    computes x @ weight.T, so W2 and W3 are transposed. The conv weight (FN, C, FH, FW) is F.conv2d's
    (out_channels, in_channels, kH, kW) as it is, and the vectors are as they are. The result is a
    view of the leaf tensor, so autograd returns the gradient in the reference's layout.
    """
    return tensor.T if key in AFFINE_WEIGHTS else tensor


def _flatten(h):
    """Affine1's input: the reference's Affine reshapes the NCHW pooling output to (N, C*H*W)."""
    return h.reshape(h.shape[0], -1)


def _torch_model_loss(tensors, x, labels):
    """The model's loss in torch's functional ops: tensors holds the parameters in the reference's layout."""
    p = {key: _torch_layout(key, tensor) for key, tensor in tensors.items()}
    h = F.conv2d(x, p["W1"], p["b1"], stride=FILTER_STRIDE, padding=FILTER_PAD)
    h = F.batch_norm(h, None, None, weight=p["gamma1"], bias=p["beta1"], training=True, eps=BN_EPS)
    h = F.relu(h)
    h = F.max_pool2d(h, kernel_size=POOL_SIZE, stride=POOL_STRIDE, padding=0, ceil_mode=False)
    h = F.relu(F.linear(_flatten(h), p["W2"], p["b2"]))
    scores = F.linear(h, p["W3"], p["b3"])
    return F.cross_entropy(scores, labels, reduction="mean")


@_single_threaded
def check_model(seed=SEED):
    """SimpleConvNetBN at its default sizes against the same model in torch: loss and every gradient.

    Two parameter points (MODEL_POINTS: the model's own initialisation, then a generic point), each
    with the batch sizes MODEL_BATCHES; x is uniform in [0, 1) like pixel values, labels are integers.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for point in MODEL_POINTS:
        model = _initialised_model(seed)
        if point == "generic point":
            _redraw_generic(model.params, rng)  # the layers hold these arrays
        for batch in MODEL_BATCHES:
            x = rng.uniform(0.0, 1.0, (batch,) + MODEL_INPUT_DIM)
            t = rng.integers(0, MODEL_CLASSES, batch)
            case = f"x {_shape(x.shape)}, {point}"

            ref_loss = float(model.loss(x, t, train_flg=True))
            y_t = model.last_layer.y[np.arange(batch), t]
            grads = {key: grad.copy() for key, grad in model.gradient(x, t).items()}

            tensors = {key: _tensor(param, requires_grad=True) for key, param in model.params.items()}
            loss_t = _torch_model_loss(tensors, _tensor(x), torch.tensor(t, dtype=torch.int64))
            loss_t.backward()
            rows.append(_loss_row("SimpleConvNetBN", case, ref_loss, loss_t.item(), y_t, "model"))

            torch_grads = {key: _array(tensor.grad) for key, tensor in tensors.items()}
            for key in model.params:
                if key in ZERO_GRADIENT_PARAMS:
                    rows.append(_zero_gradient_row(case, key, grads, torch_grads))
                else:
                    error, reason = scaled_error(grads[key], torch_grads[key])
                    scale = math.nan if reason else _own_scale(grads[key], torch_grads[key])
                    rows.append(Row("SimpleConvNetBN", case, "d" + key, error, "model", scale=scale,
                                    note=reason))
    return rows


def _zero_gradient_row(case, key, grads, torch_grads):
    """Row of a model parameter whose true gradient is 0: divided by the borrowed gradient's scale."""
    borrowed, why = ZERO_GRADIENT_PARAMS[key]
    _, invalid = scaled_error(grads[borrowed], torch_grads[borrowed])
    if invalid:
        return Row("SimpleConvNetBN", case, "d" + key, math.inf, "model",
                   note=f"d{borrowed}, whose scale this row borrows: {invalid}")
    scale = _own_scale(grads[borrowed], torch_grads[borrowed])
    error, reason = scaled_error(grads[key], torch_grads[key], scale)
    if reason:
        return Row("SimpleConvNetBN", case, "d" + key, error, "model", note=reason)
    note = (f"{why}; max|reference| {np.abs(grads[key]).max():.1e}, "
            f"max|torch| {np.abs(torch_grads[key]).max():.1e}; scaled by d{borrowed}'s scale")
    return Row("SimpleConvNetBN", case, "d" + key, error, "model", scale=scale, note=note)


CHECKS = (check_relu, check_softmax_ce, check_convolution, check_pooling, check_channel_batch_norm,
          check_adam, check_model)


def _summary(target, rows):
    """One line of the target table: the largest error of each compared quantity, with its limit."""
    groups = {}
    for row in rows:
        key = (row.quantity, row.limit_name)
        groups[key] = max(groups.get(key, -math.inf), row.error)
    quantities = ", ".join(f"{quantity} {error:.1e} ({name} {PROVISIONAL[name]:.0e})"
                           for (quantity, name), error in groups.items())
    cases = len({row.case for row in rows})
    result = "pass" if rows and all(row.passed for row in rows) else "FAIL"
    return f"{target:<17} {ORACLES[target]:<38} {cases:>5}  {result:<5} {quantities}"


def _detail(row):
    result = "pass" if row.passed else "FAIL"
    note = f"  [{row.note}]" if row.note else ""
    return (f"{row.target:<17} {row.case:<52} {row.quantity:<7} {row.scale:<9.1e} {row.error:<9.1e} "
            f"{row.limit_name + ' ' + format(row.limit, '.0e'):<19} {result}{note}")


def _header(seeds):
    blas = blas_libraries()
    print(f"PyTorch cross-check of the reference: float64, CPU, torch {torch.__version__}, "
          f"one intra-op thread, {seeds}")
    print("numpy BLAS: " + ("; ".join(blas) + ", limited to one thread while each check runs" if blas
                            else "none found by threadpoolctl, thread count not limited"))
    print("error = max|reference - torch| / scale, scale = max(max|reference|, max|torch|); "
          "loss rows: |(L_torch - L_ref) - mean(log(1 + 1e-7 / y_t))| / (1 + |L_torch|); "
          "Adam p: compared as p - p_0; model db1: scale of dW1")
    print("PROVISIONAL limits: " + ", ".join(f"{name} {value:.0e}" for name, value in PROVISIONAL.items()))
    print()


def _relative_gap(row):
    """Loss rows: |measured - predicted| / predicted."""
    return abs(row.measured - row.predicted) / row.predicted


def _margin(limit, largest):
    """The limit divided by the largest error, as printed: '-' for an exact limit met exactly."""
    if largest == 0:
        return "-" if limit == 0 else "inf"
    ratio = limit / largest
    return f"{ratio:.0f}x" if ratio < 1e4 else f"{ratio:.1e}x"


def _run_once():
    _header(f"seed {SEED}")
    results = {}
    for check in CHECKS:
        results[check] = check()

    print(f"{'target':<17} {'torch oracle':<38} {'cases':>5}  {'result':<5} "
          f"largest error of each compared quantity (limit)")
    failures = 0
    for check, rows in results.items():
        if not rows:
            print(f"{check.__name__}: FAIL, no rows (nothing compared)")
            failures += 1
            continue
        print(_summary(rows[0].target, rows))
        failures += sum(not row.passed for row in rows)

    loss_rows = [row for rows in results.values() for row in rows if row.predicted is not None]
    if loss_rows:
        print()
        print("Loss rows: measured L_torch - L_ref against predicted mean(log(1 + 1e-7 / y_t))")
        print(f"{'target':<17} {'case':<40} {'predicted':<10} {'measured':<10} {'|meas - pred|':<14} "
              f"{'relative':<9} {'error':<9} result")
        for row in loss_rows:
            gap = abs(row.measured - row.predicted)
            print(f"{row.target:<17} {row.case:<40} {row.predicted:<10.3e} {row.measured:<10.3e} "
                  f"{gap:<14.1e} {_relative_gap(row):<9.1e} {row.error:<9.1e} "
                  f"{'pass' if row.passed else 'FAIL'}")

    print()
    print("Every comparison:")
    print(f"{'target':<17} {'case':<52} {'compare':<7} {'scale':<9} {'error':<9} {'limit':<19} result")
    row_count = 0
    for rows in results.values():
        for row in rows:
            print(_detail(row))
            row_count += 1
    print()
    print(f"{len(results)} targets, {row_count} comparisons, {failures} failed")
    return 1 if failures else 0


def sweep(seeds):
    """Run every check at seeds 0 to seeds - 1: a list of (seed, check, rows), in that order."""
    return [(seed, check, check(seed)) for seed in range(seeds) for check in CHECKS]


def _run_sweep(seeds):
    """Print, per compared quantity and per limit, the largest error over seeds 0 to seeds - 1."""
    _header(f"seeds 0-{seeds - 1}")
    results = sweep(seeds)

    largest = {}  # (target, quantity, limit name) -> (error, seed, row); in the order first met
    by_limit = {name: None for name in PROVISIONAL}  # limit name -> (error, seed, row)
    gaps = {}  # loss rows: target -> (relative gap, seed, row)
    failed, empty, row_count = [], [], 0
    for seed, check, rows in results:
        if not rows:
            empty.append((seed, check.__name__))
        for row in rows:
            row_count += 1
            if not row.passed:
                failed.append((seed, row))
            key = (row.target, row.quantity, row.limit_name)
            if key not in largest or row.error > largest[key][0]:
                largest[key] = (row.error, seed, row)
            if by_limit[row.limit_name] is None or row.error > by_limit[row.limit_name][0]:
                by_limit[row.limit_name] = (row.error, seed, row)
            if row.predicted is not None and (row.target not in gaps
                                              or _relative_gap(row) > gaps[row.target][0]):
                gaps[row.target] = (_relative_gap(row), seed, row)

    print(f"Largest error over seeds 0-{seeds - 1}, per compared quantity:")
    print(f"{'target':<17} {'compare':<7} {'limit':<19} {'largest':<9} {'margin':<9} {'seed':>4}  case")
    for (target, quantity, name), (error, seed, row) in largest.items():
        print(f"{target:<17} {quantity:<7} {name + ' ' + format(PROVISIONAL[name], '.0e'):<19} "
              f"{error:<9.1e} {_margin(PROVISIONAL[name], error):<9} {seed:>4}  {row.case}")
    print()
    print(f"Per limit: largest error over seeds 0-{seeds - 1}, margin = limit / largest")
    print(f"{'limit':<13} {'value':<7} {'largest':<9} {'margin':<9} where")
    for name, worst in by_limit.items():
        if worst is None:
            print(f"{name:<13} {PROVISIONAL[name]:<7.0e} no rows")
            continue
        error, seed, row = worst
        print(f"{name:<13} {PROVISIONAL[name]:<7.0e} {error:<9.1e} {_margin(PROVISIONAL[name], error):<9} "
              f"{row.target} {row.quantity}, seed {seed}, {row.case}")
    if gaps:
        print()
        print(f"Loss rows: largest |measured - predicted| / predicted over seeds 0-{seeds - 1}")
        for target, (value, seed, row) in gaps.items():
            print(f"{target:<17} {value:.1e}  seed {seed}, {row.case}")
    for seed, row in failed:
        print(f"FAIL seed {seed}: " + _detail(row))
    for seed, name in empty:
        print(f"FAIL seed {seed}: {name}, no rows (nothing compared)")
    print()
    print(f"{seeds} seeds, {len(CHECKS)} targets, {row_count} comparisons, {len(failed) + len(empty)} failed")
    return 1 if failed or empty else 0


def main(argv=()):
    """Run every check at SEED and print the table; with --seeds N, the sweep over seeds 0 to N-1."""
    parser = argparse.ArgumentParser(prog="python -m ref.crosscheck_torch",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, metavar="N",
                        help="run every check at seeds 0 to N-1 and print, per limit, the largest error "
                             "over them and the limit divided by it (exit 1 if any comparison fails)")
    args = parser.parse_args(argv)
    if args.seeds is None:
        return _run_once()
    if args.seeds < 1:
        parser.error("--seeds needs N >= 1")
    return _run_sweep(args.seeds)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

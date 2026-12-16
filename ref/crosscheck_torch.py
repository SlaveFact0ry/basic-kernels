"""Cross-check of the reference against PyTorch, in float64 on CPU (CONTEXT §9: S1 and its PyTorch details).

PyTorch is the independent oracle: each check_*() runs the reference (a layer of ref/dlfs/layers.py,
or Adam of ref/dlfs/optimizer.py) and the same computation through torch's own functional op and
autograd, or torch.optim.Adam (never the book's formula rewritten in torch), and returns one Row per
compared quantity and case. main() prints the table, one line per target, and exits 1 if any row
fails; tests/test_ref_crosscheck.py asserts the same rows. torch is a dev dependency (pyproject.toml
group "dev"): this module refuses to import without it, and only this module imports it (ref/dlfs
and ref/model.py do not).

Targets, torch oracle, compared quantities (semantics confirmed against the installed torch's
docstrings and Python source, torch 2.15.0+cpu):

    ReLU              F.relu + autograd             out, dx
    softmax+CE        F.cross_entropy + autograd    dx; loss difference against its prediction
    conv (im2col)     F.conv2d + autograd           out, dx, dW, db
    maxpool           F.max_pool2d + autograd       out, dx
    ChannelBatchNorm  F.batch_norm(training=True)   out, dx, dgamma, dbeta (running statistics left out)
    Adam              torch.optim.Adam, eps = 0     p, m, v after every step

Every array is float64, every tensor is created on the CPU with dtype torch.float64, and a comparison
of anything else fails. The torch side runs with one intra-op thread (restored afterwards): with more,
MKL may split a long GEMM reduction across threads and change a result in its last bit. numpy's BLAS
thread count is not set here (there is no threadpoolctl in the environment); OpenBLAS changes the
reference's conv dW at B = 3 in the last bit between 1 and 12 threads, which moves a measured error in
its fourth digit or beyond and never changes pass or fail.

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

Not covered here: Affine (its GEMMs and bias gradient are checked only by ref/gradcheck.py), the whole
model, ChannelBatchNorm with train_flg=False and its running statistics, Adam with eps != 0, float32
inputs, pooling with pad > 0, ties in a pooling window (tie-breaking: both take the first maximum in
row-major window order, checked by hand, not here), and NaN or Inf inputs.
"""

import functools
import math
import sys
from dataclasses import dataclass

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError as error:
    raise ImportError(
        "ref.crosscheck_torch needs PyTorch, a dev dependency of this project (pyproject.toml, "
        "dependency group 'dev'); install it with `uv sync` (the dev group is synced by default)"
    ) from error

from ref.dlfs.layers import ChannelBatchNorm, Convolution, Pooling, Relu, SoftmaxWithLoss
from ref.dlfs.optimizer import Adam
from ref.model import SimpleConvNetBN

# Pass/fail limits on the scaled error. PROVISIONAL (CONTEXT §1.2; the answer recorded in task 008):
# reported with S1, not final, and separate from the kernel tolerances in tests/tolerances.py.
# Basis: both sides compute the same formula in float64, so they differ by rounding only: a few
# eps = 2.2e-16 times the conditioning of the quantity. For a sum of K terms the conditioning is set
# by K and by R = max_i sum|terms|_i / max|result| (the comparison divides by max|result|).
# "Measured" is the largest error among the rows a limit applies to, at SEED and over seeds 0-199.
PROVISIONAL = {
    # No rounding at all: every output element is a copy of one input element or 0 (ReLU out and
    # dx, max pooling out, max pooling dx for windows that do not overlap, where each x element
    # receives at most one dout and 0 + d = d). The two sides must agree bit for bit. Measured: 0.
    "exact": 0.0,
    # Sums of up to K = 1728 products (dW and db of Conv1 at B = 3 sum over B * 24 * 24 positions;
    # out sums at most 75 products and the bias, dx at most 750: 30 filters x 25 offsets). R <= 30
    # for these inputs over seeds
    # 0-199. Rounding of a K-term sum in another order is about sqrt(K) * eps * R = 2.8e-13 (the
    # worst-case bound K * eps * R = 1.1e-11 needs every rounding to have the same sign); the limit
    # is 3.5x that. Measured: 2.2e-15 at SEED (dW, 450x below), 4.9e-15 over seeds 0-199 (db, 200x below).
    "conv": 1e-12,
    # Overlapping windows (3x2, stride 1): a dx element sums at most 6 dout values. Two summation
    # orders differ by at most 2 * 5 * eps * sum|terms| <= 60 * eps * max|dout| = 1.3e-14 (taking
    # max|dx| ~ max|dout|). Measured: 1.5e-16 at SEED (130x below), 3.5e-16 over seeds 0-199 (57x below).
    "pool_overlap": 2e-14,
    # Each channel reduces over M = N * H * W <= 1728 elements (B = 3, 24x24): mean and variance in
    # forward, two sums in backward, dgamma and dbeta; R <= 30 (dbeta) over seeds 0-199. Same
    # sqrt(M) * eps * R = 2.8e-13 estimate as conv. Measured: 2.8e-15 at SEED (dbeta, 350x below),
    # 5.8e-15 over seeds 0-199 (dbeta, 170x below).
    "batch_norm": 1e-12,
    # dx = (y - onehot(t)) / B with y = softmax: each y rounds to about 11 eps relative (exp, a
    # 10-term sum, a division) on either side. When y is close to one-hot, max|dx| is up to
    # max(y) / (B * max|dx|) = 17 times smaller than max(y) / B (largest over seeds 0-199), so the
    # bound is 2 * 11 * eps * 17 = 8.3e-14. Measured: 3.3e-16 at SEED (300x below), 1.9e-15 over
    # seeds 0-199 (54x below).
    "softmax_ce_dx": 1e-13,
    # The loss row: |(L_torch - L_ref) - prediction| / (1 + |L_torch|). Each per-example loss rounds
    # to about 15 eps * (1 + |log y_t|) on either side (the softmax's relative rounding becomes an
    # absolute error under the log; log and log_softmax round relative to |log y_t|), so the mean
    # does too, and the difference of the two losses to 30 eps * (1 + |L|) = 6.7e-15 * (1 + |L|);
    # the prediction's own rounding (eps * prediction) is negligible. Measured: 1.3e-16 at SEED
    # (75x below), 3.3e-16 over seeds 0-199 (30x below); relative to the prediction,
    # |measured - predicted| / predicted is at most 3.7e-10 at SEED and 2.1e-9 over seeds 0-199.
    "ce_loss": 1e-14,
    # p - p_0, divided by its own scale max|p_t - p_0|. The two sides compute the update with
    # different roundings, so each step can leave their p on neighbouring doubles: at most
    # ulp(max|p|) = 8.9e-16 per step for max|p| ~ 4.9 (p_0 ~ N(0, 1) over 432000 elements),
    # 8.9e-15 over ADAM_STEPS = 10. The scale is at least lr = 1e-3 (in exact arithmetic step 1
    # moves every element by lr * sign(g)), so the bound is 8.9e-12. Measured: 2.2e-13 at SEED
    # (45x below), 3.0e-13 over seeds 0-199 (33x below).
    "adam_p": 1e-11,
    # m and v: elementwise recurrences, about 2 roundings per step of size eps * max|g|, so 20 eps *
    # max|g| over 10 steps. The signs of g are random, so max|m| of a tensor falls below max|g|
    # (by up to 18.8x over the tensors, steps and seeds 0-199; v has no cancellation):
    # 20 eps * 20 = 8.9e-14. Measured: 2.9e-16 (m) and 5.4e-16 (v) at SEED (185x below), 6.8e-16
    # over seeds 0-199 (150x below).
    "adam_state": 1e-13,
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

# Target name -> the torch side it is compared with, in the order main() prints.
ORACLES = {
    "ReLU": "F.relu, autograd",
    "softmax+CE": "F.cross_entropy, autograd",
    "conv (im2col)": "F.conv2d, autograd",
    "maxpool": "F.max_pool2d, autograd",
    "ChannelBatchNorm": "F.batch_norm(training=True, eps=1e-6)",
    "Adam": "torch.optim.Adam, eps=0",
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


def _one_torch_thread(check):
    """Run check with one torch intra-op thread and restore the previous count afterwards."""

    @functools.wraps(check)
    def run(*args, **kwargs):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return check(*args, **kwargs)
        finally:
            torch.set_num_threads(threads)

    return run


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


@_one_torch_thread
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


@_one_torch_thread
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

            # log1p: log(1 + 1e-7 / y_t) through 1 + 1e-7 / y_t would lose about 1e-10 of it.
            y_t = layer.y[np.arange(batch), labels]
            predicted = float(np.mean(np.log1p(CE_DELTA / y_t)))
            measured = torch_loss - ref_loss
            # Each per-example loss rounds to a few eps times (1 + |log y_t|): the softmax's relative
            # rounding becomes an absolute error under the log, which itself rounds relative to |log y_t|.
            scale = 1.0 + abs(torch_loss)
            error = abs(measured - predicted) / scale
            note = "" if math.isfinite(error) else "NaN or Inf in a loss or the prediction"
            rows.append(Row("softmax+CE", case, "loss", math.inf if note else error, "ce_loss",
                            scale=scale, note=note, predicted=predicted, measured=measured))
    return rows


@_one_torch_thread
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


@_one_torch_thread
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


@_one_torch_thread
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


@_one_torch_thread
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


CHECKS = (check_relu, check_softmax_ce, check_convolution, check_pooling, check_channel_batch_norm,
          check_adam)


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


def main():
    print(f"PyTorch cross-check of the reference: float64, CPU, torch {torch.__version__}, "
          f"one intra-op thread, seed {SEED}")
    print("error = max|reference - torch| / scale, scale = max(max|reference|, max|torch|); "
          "loss rows: |(L_torch - L_ref) - mean(log(1 + 1e-7 / y_t))| / (1 + |L_torch|); "
          "Adam p: compared as p - p_0")
    print("PROVISIONAL limits: " + ", ".join(f"{name} {value:.0e}" for name, value in PROVISIONAL.items()))
    print()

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
        print("softmax+CE loss: measured L_torch - L_ref against predicted mean(log(1 + 1e-7 / y_t))")
        print(f"{'case':<40} {'predicted':<10} {'measured':<10} {'|meas - pred|':<14} "
              f"{'relative':<9} {'error':<9} result")
        for row in loss_rows:
            gap = abs(row.measured - row.predicted)
            print(f"{row.case:<40} {row.predicted:<10.3e} {row.measured:<10.3e} {gap:<14.1e} "
                  f"{gap / row.predicted:<9.1e} {row.error:<9.1e} {'pass' if row.passed else 'FAIL'}")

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


if __name__ == "__main__":
    sys.exit(main())

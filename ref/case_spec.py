"""Case specification: the ops of CONTEXT §5, the backends each runs on, and the cases each is checked
on (CONTEXT §6), with the batch size B as an argument (CONTEXT §1.3).

OPS is the single Python-side list of ops. ref/dump.py writes each case to cases/<op>/<case>/, the tests
parametrise over OPS, and the C++ op list (common/include/bk/ops.def) must name the same ops.

What this module defines, and what it leaves to ref/dump.py:

- An op (Op): its backends, a generator from B to its cases, and its reference: the book-code call that
  computes the expected outputs from the inputs (ref/dlfs, as copied and modified in S1).
- A case (Case): the interface a kernel faces, as the manifest carries it: input tensors (name, shape,
  dtype, and the distribution their values are drawn from, or the inputs they are computed from),
  expected outputs (name, shape), and numeric params. A name in both inputs and expected is an
  in-place tensor (Q12 (a)): the kernel reads it and overwrites it in the same buffer.
- ref/dump.py owns the rest: the random generator and its seeding, saving the inputs, running the
  reference twice (float inputs raised to float64 for the fp64 file, and as stored, float32, for
  the fp32 file), the files and the manifest.

Nothing here draws random numbers or touches files at import time; importing needs only numpy (not torch
or threadpoolctl).

Conventions; the same concept has the same name in every op, and an op's tensor names are the same in
all its cases (decided 2026-12-17):

- Tensor names are the book's names at the reference call: x (forward input), out (forward output),
  dout (gradient of the loss with respect to out, from upstream), dx, dW, db, dgamma, dbeta (gradients),
  W, b, gamma, beta (parameters), mean and var (BatchNorm's per-channel batch statistics), t (integer
  labels), col and dcol (im2col matrices), loss; Adam's p, g, m, v (parameter, gradient, first and
  second moment, CONTEXT §5); saxpy's x and y. The exceptions are the three GEMM ops below.
- dtypes: inputs are float32, except labels (int32). A kernel writes every output as float32
  (CONTEXT §7); the dump stores each expected output twice, fp64 and fp32 (CONTEXT §6). The scalar
  loss has shape (1,).
- Layout: 4-D tensors are NCHW. 2-D tensors are row-major matrices exactly as the book's np.dot calls
  see them. The model's three matrix products (GEMM_LAYERS) are x (rows, fan_in) @ W (fan_in,
  fan_out): for affine1 and affine2, x is the layer input with rows = B (Affine1 flattens its
  (B, 30, 12, 12) input in C order to (B, 4320)) and W is W2 or W3 as the model stores it; for conv1,
  x is im2col's col (rows = B*24*24 output positions in (n, h, w) order, columns in (c, filter row,
  filter column) order, CONTEXT §4) and W is col_W = W1.reshape(30, 25).T. Tensors of shape
  (B*24*24, 30) (conv1's out, dout and the like) are therefore NHWC flattened to rows: Convolution
  transposes to and from NCHW around them.
- The GEMM ops name their tensors generically, the same in every case: two row-major operands a and b
  and the product c, each stored as the model stores the tensor it stands for (an operand the product
  uses transposed is not stored transposed):
  - op04_gemm_tn: c = a.T @ b; a (K, M), b (K, N), c (M, N); the sum runs over the rows of a and b.
  - op04_gemm_nt: c = a @ b.T; a (M, K), b (N, K), c (M, N); the sum runs over the columns.
  - int_gemm_nn:  c = a @ b;   a (M, K), b (K, N), c (M, N).
  What a, b and c are in the model, per case (B the batch size; GEMM_LAYERS):
  - op04_gemm_tn conv1_b<B>: a = col (B*576, 25), b = Conv1's dout (B*576, 30), NHWC-flattened;
    c = the gradient of col_W (25, 30), which Convolution.backward transposes and reshapes to dW1
    (30, 1, 5, 5). affine1_b<B>: a = Affine1's x (B, 4320), b = its dout (B, 100), c = dW2 (4320, 100).
  - op04_gemm_nt affine1_b<B>: a = Affine1's dout (B, 100), b = W2 (4320, 100), c = its dx (B, 4320),
    before Affine.backward reshapes it to (B, 30, 12, 12). affine2_b<B>: a = Affine2's dout (B, 10),
    b = W3 (100, 10), c = its dx (B, 100).
  - int_gemm_nn conv1_b<B>: a = col (B*576, 25), b = col_W (25, 30), c = (B*576, 30), Convolution.forward's
    np.dot(col, col_W) before the bias add and the NHWC -> NCHW transpose. affine1_b<B>: a = Affine1's
    x (B, 4320), b = W2, c = (B, 100); affine2_b<B>: a = Affine2's x (B, 100), b = W3, c = (B, 10);
    both before the bias add.
- params: the numbers a kernel needs besides the tensors, as plain int or float. The non-tensor
  arguments of the reference call that change the outputs (saxpy a; im2col and col2im filter_h,
  filter_w, stride, pad; Pooling pool_h, pool_w, stride, pad) and Adam's scalars (see ADAM_PARAMS).
  Constants of the book's formulas are not params: ChannelBatchNorm's epsilon 10e-7 (= 1e-6), Adam's
  eps 1e-7 and cross_entropy_error's 1e-7.
- Case names, as implemented:
  - model_b<B> when an op has one model shape;
  - <layer>_b<B> when it has several, after the model layer whose shape it is (conv1, relu1, pool1,
    affine1, relu2, affine2; ref/model.py names them Conv1, Relu1, ...);
  - <kind>_b<B> when an op has several input distributions at one model shape: BatchNorm's
    benign_b<B> and stress_b<B> (decided 2026-12-17);
  - no _b<B> when a case does not depend on B: saxpy's n1x and n4x (Q10 (h)), and Adam's one case
    per model parameter, named after it (W1, b1, gamma1, beta1, W2, b2, W3, b3).
  The blueprint's rule (Case Manifest Contract) has the first two forms and saxpy's names; Adam's
  names without _b<B> are this module's addition, open for the owner to confirm. A case without
  _b<B> comes out of every B's generator unchanged; collect_cases() keeps it once.
- Input values: each input's distribution is chosen so that a plausible wrong kernel fails; the
  comments at RELU_X, ADAM_G, SOFTMAX_X, BN_X and POOL_X say which. Labels are balanced, pooling
  inputs have tied maxima in a fixed share of the windows and none elsewhere, and a value that
  matters exactly (0, the pooling grid) is exact in float32. An input that is not drawn but computed
  from the case's other inputs (BatchStatistic: op03_bn_bwd's mean and var) takes no random numbers.

Adding a case, e.g. a larger one for performance measurements (CONTEXT §6), is one more line in the op's
generator below; for op01_relu_fwd, in _relu_fwd_cases:

    _relu_fwd_case("perf_512x64x56x56", (512, 64, 56, 56)),    # a fixed size: no _b<B>
    _relu_fwd_case(f"wide_b{b}", (b, 256, 24, 24)),             # or scaled with B

The builders (_<op>_case) fix the interface; the generators only choose names and sizes.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from ref.dlfs.layers import ChannelBatchNorm, Pooling, Relu, SoftmaxWithLoss
from ref.dlfs.optimizer import Adam
from ref.dlfs.util import col2im, im2col
from ref.model import FILTER_PAD, FILTER_SIZE, FILTER_STRIDE, POOL_SIZE, POOL_STRIDE

# The runners of CONTEXT §7: bk_cuda, bk_vk, bk_tt.
BACKENDS = ("cuda", "vk", "tt")

# ---------------------------------------------------------------------------------------------------
# The model's sizes: SimpleConvNetBN's defaults (ref/model.py) and the shapes that follow from them.

INPUT_DIM = (1, 28, 28)  # (C, H, W) of one input image
FILTER_NUM = 30
HIDDEN_SIZE = 100
OUTPUT_SIZE = 10         # classes
POOL_PAD = 0             # Pooling's default; ref/model.py does not pass pad


def _out_size(size, filter_size, stride, pad):
    """Output height or width of a sliding window: im2col's out_h, out_w."""
    return (size + 2 * pad - filter_size) // stride + 1


CONV_H = _out_size(INPUT_DIM[1], FILTER_SIZE, FILTER_STRIDE, FILTER_PAD)  # 24
CONV_W = _out_size(INPUT_DIM[2], FILTER_SIZE, FILTER_STRIDE, FILTER_PAD)  # 24
POOL_H = _out_size(CONV_H, POOL_SIZE, POOL_STRIDE, POOL_PAD)              # 12
POOL_W = _out_size(CONV_W, POOL_SIZE, POOL_STRIDE, POOL_PAD)              # 12
POOL_OUTPUT_SIZE = FILTER_NUM * POOL_H * POOL_W                           # 4320, Affine1's fan_in

# Sliding windows as (height, width, stride, pad): Conv1's 5x5 filter and Pool1's 2x2 window.
CONV1_WINDOW = (FILTER_SIZE, FILTER_SIZE, FILTER_STRIDE, FILTER_PAD)
POOL1_WINDOW = (POOL_SIZE, POOL_SIZE, POOL_STRIDE, POOL_PAD)

# The model's parameters, in the order of SimpleConvNetBN.params (Adam's cases).
PARAM_SHAPES = {
    "W1": (FILTER_NUM, INPUT_DIM[0], FILTER_SIZE, FILTER_SIZE),
    "b1": (FILTER_NUM,),
    "gamma1": (FILTER_NUM,),
    "beta1": (FILTER_NUM,),
    "W2": (POOL_OUTPUT_SIZE, HIDDEN_SIZE),
    "b2": (HIDDEN_SIZE,),
    "W3": (HIDDEN_SIZE, OUTPUT_SIZE),
    "b3": (OUTPUT_SIZE,),
}

# The model's three matrix products as B -> (rows, fan_in, fan_out): x (rows, fan_in) @ W (fan_in,
# fan_out) + b (fan_out,). conv1: Convolution.forward's np.dot(col, col_W); affine1, affine2:
# Affine.forward's np.dot(x, W) of Affine1 (W2) and Affine2 (W3).
GEMM_LAYERS = {
    "conv1": lambda b: (b * CONV_H * CONV_W, INPUT_DIM[0] * FILTER_SIZE * FILTER_SIZE, FILTER_NUM),
    "affine1": lambda b: (b, POOL_OUTPUT_SIZE, HIDDEN_SIZE),
    "affine2": lambda b: (b, HIDDEN_SIZE, OUTPUT_SIZE),
}

# ---------------------------------------------------------------------------------------------------
# Distributions of input values. draw() returns float64 (Labels: int64); Input.draw casts to the
# stored dtype. Every draw takes its random numbers from rng alone, in a fixed order.


@dataclass(frozen=True)
class Normal:
    """mean + std * standard normal."""

    mean: float = 0.0
    std: float = 1.0

    def draw(self, rng, shape):
        return self.mean + self.std * rng.standard_normal(shape)


@dataclass(frozen=True)
class Uniform:
    """Uniform on [low, high)."""

    low: float
    high: float

    def draw(self, rng, shape):
        return rng.uniform(self.low, self.high, shape)


@dataclass(frozen=True)
class Constant:
    """Every element equal to value (exact in float32 where used here: 0.0)."""

    value: float

    def draw(self, rng, shape):
        return np.full(shape, self.value, dtype=np.float64)


@dataclass(frozen=True)
class Cyclic:
    """Element i (flat C-order index) drawn from parts[i % len(parts)].

    Places values at fixed positions, the same in every tensor of the same size, so that several
    inputs of one case can be special at the same elements (Adam's g, m, v). Each part is drawn
    once, for all its positions, in the order of parts. A period that is not a power of 2 spreads
    the special positions over every lane of a vector or warp.
    """

    parts: tuple

    def draw(self, rng, shape):
        values = np.empty(math.prod(shape))
        period = len(self.parts)
        for start, part in enumerate(self.parts):
            values[start::period] = part.draw(rng, (len(range(start, values.size, period)),))
        return values.reshape(shape)


@dataclass(frozen=True)
class SliceNormal:
    """mean[i] + std[i] * standard normal, with i the index along axis.

    The vectors mean and std (one value per index along axis) are drawn from the given
    distributions first, then the standard normal values for the whole tensor. Gives each channel
    (axis 1) or each row (axis 0) its own location and scale.
    """

    axis: int
    mean: Normal | Uniform | Constant | Cyclic
    std: Normal | Uniform | Constant | Cyclic

    def draw(self, rng, shape):
        along = [1] * len(shape)
        along[self.axis] = shape[self.axis]
        mean = self.mean.draw(rng, (shape[self.axis],)).reshape(along)
        std = self.std.draw(rng, (shape[self.axis],)).reshape(along)
        return mean + std * rng.standard_normal(shape)


@dataclass(frozen=True)
class ChannelGrid:
    """x[n, c, h, w] = scale[c] * (shift[c] + k): per channel (axis 1 of N, C, H, W) an integer shift
    and integers k with a sum of exactly 0, on a grid that is a power of 2.

    scale[c] = scales[c % len(scales)] (powers of 2); shift[c] uniform on the integers of
    shifts[c % len(shifts)] = (low, high); k: N*H*W / 2 values round(spread * standard normal),
    clipped to [-clip, clip], and their negatives, in a random order (the number of values per
    channel must be even). So the channel mean is exactly scale * shift and the variance
    scale**2 * mean(k**2), about (scale * spread)**2.

    Every value is exact in float32, and so is every sum of the kind ChannelBatchNorm takes, in any
    order of additions: a partial sum of the x of a channel is scale times an integer of magnitude at
    most N*H*W * (|shift| + clip), of the squared deviations k**2 scale**2 times an integer of at most
    sum(k**2); draw() raises ValueError unless both are below 2**24 (which bounds the batch size). A
    two-pass float32 mean and variance are then the exact ones up to the one rounding of the
    division. A one-pass variance is not: sum(x**2) is not exact once N*H*W * shift**2 passes 2**24.
    Drawn in this order: the shifts, then the k of all channels, then the order within each channel.
    """

    scales: tuple[float, ...]
    shifts: tuple[tuple[int, int], ...]
    spread: float
    clip: int

    def draw(self, rng, shape):
        n, c, h, w = shape
        count = n * h * w
        if count % 2:
            raise ValueError(f"ChannelGrid: {count} values per channel; an even number is needed")
        low, high = (np.array([self.shifts[i % len(self.shifts)][j] for i in range(c)]) for j in (0, 1))
        shift = rng.integers(low, high + 1)
        half = np.clip(np.rint(self.spread * rng.standard_normal((c, count // 2))), -self.clip, self.clip)
        k = rng.permuted(np.concatenate([half, -half], axis=1), axis=1)
        largest = max(max(abs(a), abs(b)) for a, b in self.shifts)
        if count * (largest + self.clip) >= 2**24 or np.square(k).sum(axis=1).max() >= 2**24:
            raise ValueError(f"ChannelGrid: {count} values per channel are too many for exact float32 sums "
                             f"(batch size too large for this distribution)")
        scale = np.array([self.scales[i % len(self.scales)] for i in range(c)])
        values = scale[:, None] * (shift[:, None] + k)  # (C, N*H*W), exact in float64 and float32
        return values.reshape(c, n, h, w).transpose(1, 0, 2, 3)


@dataclass(frozen=True)
class Labels:
    """Integer class labels in [0, classes), balanced: a random permutation of i % classes.

    Every class appears floor(n / classes) or ceil(n / classes) times, so with at least `classes`
    labels each class is present.
    """

    classes: int

    def draw(self, rng, shape):
        return rng.permutation(np.arange(math.prod(shape)) % self.classes).reshape(shape)


@dataclass(frozen=True)
class Distinct:
    """A random permutation of distinct values in [-1, 1], each exact in float32.

    The basis of TiedWindows: where no tie is planted, a pooling window has one maximum. With
    2**k >= the element count, the values are i * 2**-(k-1) for
    distinct integers |i| <= 2**(k-1) <= 2**23, so the float32 cast keeps them exact and distinct;
    more than 2**24 elements raise ValueError.
    """

    def draw(self, rng, shape):
        size = math.prod(shape)
        if size > 2**24:
            raise ValueError(f"Distinct: {size} elements; at most 2**24 get distinct float32 values")
        k = max(1, (size - 1).bit_length())  # the smallest k >= 1 with 2**k >= size
        return ((rng.permutation(size) - size // 2) * 2.0 ** -(k - 1)).reshape(shape)


# Tied maxima planted in a pooling window (TiedWindows), as sets of positions in row-major window order
# (for 2 x 2: 0 1 / 2 3). The book's Pooling takes np.argmax over the window in that order, so the
# whole gradient goes to the smallest position of the set. The first set is a window of zeros.
POOL_TIES = (
    (0, 1, 2, 3),  # every element 0: a window of zeros (as a ReLU leaves them)
    (0, 3),        # the first and the last element
    (0, 1),        # in one row
    (0, 2),        # in one column
    (1, 2),        # first in row-major order is not first in column-major order
    (1, 3),
    (2, 3),
    (1, 2, 3),     # three, the first of them not the window's first element
)


@dataclass(frozen=True)
class TiedWindows:
    """Distinct values with tied maxima in every period-th window of max pooling (N, C, H, W) inputs.

    For windows that do not overlap and tile H and W: stride = pool_h = pool_w, as Pool1. The values
    are Distinct's (the same random numbers, so an input drawn after this one is the same as after
    Distinct); then the windows, numbered in the C order of the pooling output (n, c, i, j), are
    changed: window w with w % period == 0 gets the tie POOL_TIES[(w // period) % len(POOL_TIES)], and
    every other window keeps its distinct values, so it has one maximum. A tie of (0, 1, 2, 3) sets
    the window to 0; any other tie puts the window's largest value at the tie's positions and its next
    largest values, in position order, at the others, so the tied maximum is the window's only
    maximum value. Every value stays exact in float32.
    """

    pool: int     # pool_h = pool_w = stride
    period: int

    def draw(self, rng, shape):
        values = Distinct().draw(rng, shape)
        n, c, h, w = shape
        k = self.pool * self.pool
        if h % self.pool or w % self.pool or max(map(max, POOL_TIES)) >= k:
            raise ValueError(f"TiedWindows: {self.pool} x {self.pool} windows do not tile {shape} or "
                             "hold POOL_TIES")
        tiled = (n, c, h // self.pool, self.pool, w // self.pool, self.pool)
        windows = values.reshape(tiled).transpose(0, 1, 2, 4, 3, 5).reshape(-1, k)  # a copy
        tied = np.arange(0, len(windows), self.period)
        kind = (tied // self.period) % len(POOL_TIES)
        for positions, rows in ((POOL_TIES[i], tied[kind == i]) for i in range(len(POOL_TIES))):
            if len(positions) == k:
                windows[rows] = 0.0
                continue
            ranked = -np.sort(-windows[rows], axis=1)  # each window's values, largest first
            others = [p for p in range(k) if p not in positions]
            windows[np.ix_(rows, positions)] = ranked[:, :1]
            windows[np.ix_(rows, others)] = ranked[:, 1:1 + len(others)]
        return windows.reshape(n, c, h // self.pool, w // self.pool, self.pool, self.pool) \
            .transpose(0, 1, 2, 4, 3, 5).reshape(shape)


Dist = Normal | Uniform | Constant | Cyclic | SliceNormal | ChannelGrid | Labels | Distinct | TiedWindows


@dataclass(frozen=True)
class BatchStatistic:
    """Not drawn: a per-channel batch statistic of the case's input x (N, C, H, W), "mean" or "var".

    The value op03_bn_fwd's reference outputs for x as its fp64 expected output, that is
    ChannelBatchNorm's own batch mean and biased variance (before epsilon) of the stored x raised to
    float64 (_bn_forward); Input.draw rounds it to the stored float32. It takes no random numbers,
    so the inputs drawn after it are the same as if it were not there.
    """

    name: str  # "mean" or "var"

    def compute(self, drawn):
        x = drawn["x"].astype(np.float64)
        channels = x.shape[1]
        _, mean, var = _bn_forward(x, np.ones(channels), np.zeros(channels))
        return {"mean": mean, "var": var}[self.name]

NORMAL = Normal()
ZERO = Constant(0.0)

# ---------------------------------------------------------------------------------------------------
# Cases and ops.


@dataclass(frozen=True)
class Input:
    """One input tensor: shape, stored dtype ("float32" or "int32", as the manifest names it), values."""

    shape: tuple[int, ...]
    dtype: str
    init: Dist | BatchStatistic

    def draw(self, rng, drawn):
        """The values in the stored dtype, C order: drawn from rng, or, for a BatchStatistic, computed
        from drawn (the case's inputs before this one, as stored) without taking random numbers."""
        if isinstance(self.init, BatchStatistic):
            values = self.init.compute(drawn)
        else:
            values = self.init.draw(rng, self.shape)
        return np.ascontiguousarray(values, dtype=self.dtype)


def _f32(shape, init=NORMAL):
    return Input(tuple(shape), "float32", init)


@dataclass(frozen=True)
class Case:
    """One case: the tensors and numbers a kernel is given, and the outputs it must produce.

    inputs and expected keep their order: inputs are drawn in that order, and the reference returns
    the outputs in expected's order.
    """

    name: str
    inputs: dict[str, Input]
    expected: dict[str, tuple[int, ...]]
    params: dict[str, int | float] = field(default_factory=dict)

    @property
    def in_place(self):
        """Names in both inputs and expected: the kernel overwrites these inputs (Q12 (a))."""
        return tuple(name for name in self.expected if name in self.inputs)

    def draw_inputs(self, rng):
        """{name: array} for every input, in inputs order, each from Input.draw(rng, the ones before)."""
        drawn = {}
        for name, spec in self.inputs.items():
            drawn[name] = spec.draw(rng, drawn)
        return drawn


Reference = Callable[[Mapping[str, np.ndarray], Case], dict[str, np.ndarray]]


@dataclass(frozen=True)
class Op:
    """One op of CONTEXT §5.

    generate(B) returns the op's cases for batch size B. reference(inputs, case) returns the expected
    outputs, keyed and ordered as case.expected, from the case's input arrays: float inputs all
    float32 or all float64 (the precision of the run; the outputs have the same float dtype), labels
    int32. It does not modify the inputs. An output may be a view in any memory order (ChannelBatchNorm
    returns a transposed one); whoever saves it writes C order. Its docstring names the book code it
    runs.
    """

    backends: frozenset[str]
    generate: Callable[[int], tuple[Case, ...]]
    reference: Reference

    def cases(self, batch):
        """The op's cases for batch size batch (a positive int)."""
        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
            raise ValueError(f"batch size must be a positive int, got {batch!r}")
        return self.generate(batch)


# ---------------------------------------------------------------------------------------------------
# op00_saxpy: y = a * x + y, the harness's own check op (CONTEXT §5); y is in place.

SAXPY_N = 2**20  # PROVISIONAL (Q10 (h)): n1x has N elements, n4x 4N, for the timer check (CONTEXT §9)
SAXPY_A = 2.5    # exact in float32, so the param and both references use the same a


def _saxpy_case(name, n):
    return Case(name, {"x": _f32((n,)), "y": _f32((n,))}, {"y": (n,)}, {"a": SAXPY_A})


def _saxpy_cases(b):
    return (
        _saxpy_case("n1x", SAXPY_N),
        _saxpy_case("n4x", 4 * SAXPY_N),
    )


def _saxpy(inputs, case):
    """y = a * x + y (CONTEXT §5; not book code)."""
    return {"y": case.params["a"] * inputs["x"] + inputs["y"]}


# ---------------------------------------------------------------------------------------------------
# op01_relu_fwd, op01_relu_bwd: the model's two ReLU layers. The backward pass gets the forward input
# x and recomputes the mask (x <= 0) from it, as Relu.forward does.

# Every 7th element of x (1/7, about 14 %) is exactly 0, the rest N(0, 1): at 0 the book's mask
# (x <= 0) gives out 0 and gradient 0, so a kernel that passes the gradient at 0 (x >= 0, or a mask
# x < 0) fails the backward case.
RELU_X = Cyclic((ZERO,) + (NORMAL,) * 6)


def _relu_fwd_case(name, shape):
    return Case(name, {"x": _f32(shape, RELU_X)}, {"out": shape})


def _relu_bwd_case(name, shape):
    return Case(name, {"x": _f32(shape, RELU_X), "dout": _f32(shape)}, {"dx": shape})


def _relu_fwd_cases(b):
    return (
        _relu_fwd_case(f"relu1_b{b}", (b, FILTER_NUM, CONV_H, CONV_W)),
        _relu_fwd_case(f"relu2_b{b}", (b, HIDDEN_SIZE)),
    )


def _relu_bwd_cases(b):
    return (
        _relu_bwd_case(f"relu1_b{b}", (b, FILTER_NUM, CONV_H, CONV_W)),
        _relu_bwd_case(f"relu2_b{b}", (b, HIDDEN_SIZE)),
    )


def _relu_fwd(inputs, case):
    """out = Relu().forward(x)."""
    return {"out": Relu().forward(inputs["x"])}


def _relu_bwd(inputs, case):
    """relu = Relu(); relu.forward(x); dx = relu.backward(copy of dout) (backward writes into dout)."""
    relu = Relu()
    relu.forward(inputs["x"])
    return {"dx": relu.backward(inputs["dout"].copy())}


# ---------------------------------------------------------------------------------------------------
# op01_adam: the fused Adam update of CONTEXT §4 on one parameter tensor; p, m, v are in place.

ADAM_LR, ADAM_BETA1, ADAM_BETA2 = 0.001, 0.9, 0.999  # the book's Adam defaults
ADAM_STEP = 1  # the step t of lr_t: the first update; m and v are a random state, not zeros

# The values of g, m, v, by flat index i % 5 (the same positions in all three):
#   0 (20 %): g = 0, v = 0, m ~ N(0, 1e-7**2) nonzero. The updated v is exactly 0, so the denominator
#             sqrt(v) + eps is eps itself: a kernel without eps divides by 0, one with another eps
#             or eps inside the square root is off by a large factor.
#   2 (20 %): g, m ~ N(0, 1e-7**2), v ~ U(0, 1e-14): sqrt of the updated v lies in [0, 1e-7], at and
#             below eps = 1e-7, so eps changes the update by a factor of 1 to 2.
#   1, 3, 4 (60 %): g, m ~ N(0, 1), v ~ U(0.5, 1.5), where eps does not matter.
# In the first two groups m / (sqrt(v) + eps) is of order 1, so p moves by about lr_t there too
# (a parameter whose gradient is tiny or zero, like the model's b1).
_ADAM_TINY = Normal(0.0, 1e-7)
_ADAM_V_BULK = Uniform(0.5, 1.5)
ADAM_G = Cyclic((ZERO, NORMAL, _ADAM_TINY, NORMAL, NORMAL))
ADAM_M = Cyclic((_ADAM_TINY, NORMAL, _ADAM_TINY, NORMAL, NORMAL))
ADAM_V = Cyclic((ZERO, _ADAM_V_BULK, Uniform(0.0, 1e-14), _ADAM_V_BULK, _ADAM_V_BULK))


def _adam_params():
    """The scalars a kernel uses, equal to the ones the float32 reference uses (decided 2026-12-16).

    lr_t is Adam.update's expression for step ADAM_STEP, computed in float64 and rounded to float32,
    as Adam.update casts it to the parameter's dtype. one_minus_beta1, one_minus_beta2 are
    1 - beta computed in float64 and rounded to float32, the value the float32 reference multiplies
    by. beta1 and beta2 are the hyperparameters themselves (CONTEXT §5); a kernel needs only lr_t and
    the two one_minus_beta values. The fp64 expected outputs use Adam.update's own float64 lr_t and
    1 - beta; this lr_t is 2.8e-8 away from that one, relatively, at t = 1 (at most 2**-24, the
    float32 rounding), which is part of a float32 kernel's error against fp64.
    """
    lr_t = ADAM_LR * np.sqrt(1.0 - ADAM_BETA2**ADAM_STEP) / (1.0 - ADAM_BETA1**ADAM_STEP)
    return {
        "lr_t": float(np.float32(lr_t)),
        "beta1": ADAM_BETA1,
        "beta2": ADAM_BETA2,
        "one_minus_beta1": float(np.float32(1 - ADAM_BETA1)),
        "one_minus_beta2": float(np.float32(1 - ADAM_BETA2)),
    }


ADAM_PARAMS = _adam_params()


def _adam_case(name, shape):
    inputs = {"p": _f32(shape), "g": _f32(shape, ADAM_G), "m": _f32(shape, ADAM_M), "v": _f32(shape, ADAM_V)}
    return Case(name, inputs, {"p": shape, "m": shape, "v": shape}, dict(ADAM_PARAMS))


def _adam_cases(b):
    return tuple(_adam_case(name, shape) for name, shape in PARAM_SHAPES.items())


def _adam(inputs, case):
    """Adam(lr, beta1, beta2).update({"p": p}, {"p": g}) at step ADAM_STEP, with state m, v.

    Copies of p, m, v become the optimizer's parameter and state, and iter = ADAM_STEP - 1; update()
    then computes its own lr_t (float64; cast to float32 for float32 arrays) and updates the copies in
    place.
    """
    p, m, v = (inputs[name].copy() for name in ("p", "m", "v"))
    adam = Adam(lr=ADAM_LR, beta1=case.params["beta1"], beta2=case.params["beta2"])
    adam.m, adam.v, adam.iter = {"p": m}, {"p": v}, ADAM_STEP - 1
    adam.update({"p": p}, {"p": inputs["g"]})
    return {"p": p, "m": adam.m["p"], "v": adam.v["p"]}


# ---------------------------------------------------------------------------------------------------
# op02_softmax_ce: SoftmaxWithLoss forward (loss) and backward (dx) on the model's logits.

# Logits: each row is N(0, 1) around a row offset chosen by row index r % 4: 0 for r % 4 in {0, 2}
# (half the rows, ordinary logits), U(150, 300) for r % 4 == 1 and U(-300, -150) for r % 4 == 3 (a
# quarter each). Softmax does not change under a per-row offset, so the expected y is as well
# conditioned as for unshifted rows, but without the row-max subtraction (CONTEXT §4) exp overflows
# float32 (above about 88.7) in every element of a +offset row and underflows to 0 (below about
# -103.9) in every element of a -offset row. Labels are balanced (Labels).
SOFTMAX_X = SliceNormal(0, Cyclic((ZERO, Uniform(150.0, 300.0), ZERO, Uniform(-300.0, -150.0))),
                        Constant(1.0))


def _softmax_ce_case(name, rows, classes):
    inputs = {"x": _f32((rows, classes), SOFTMAX_X), "t": Input((rows,), "int32", Labels(classes))}
    return Case(name, inputs, {"loss": (1,), "dx": (rows, classes)})


def _softmax_ce_cases(b):
    return (
        _softmax_ce_case(f"model_b{b}", b, OUTPUT_SIZE),
    )


def _softmax_ce(inputs, case):
    """layer = SoftmaxWithLoss(); loss = layer.forward(x, t) (as shape (1,)); dx = layer.backward(1)."""
    layer = SoftmaxWithLoss()
    loss = layer.forward(inputs["x"], inputs["t"])
    return {"loss": np.reshape(loss, (1,)), "dx": layer.backward(1)}


# ---------------------------------------------------------------------------------------------------
# op03_bn_fwd, op03_bn_bwd: ChannelBatchNorm in training mode on the model's Conv1 output (decided
# 2026-12-17). The forward pass outputs out and the per-channel batch statistics it normalized with,
# mean and var (the biased variance, before epsilon is added). The backward pass gets x, gamma, dout
# and those statistics, and uses them instead of recomputing them from x: std = sqrt(var + 1e-6),
# xc = x - mean, xn = xc / std, as the forward pass computes them. Its dx is still the full
# training-mode gradient (the book's backward includes the paths through the mean and the variance).
# The running statistics are left out: they do not change either pass's outputs in training mode.

# ChannelBatchNorm's epsilon (written 10e-7 in ref/dlfs/layers.py): the backward reference sets up
# std = sqrt(var + BN_EPS) as the layer's forward pass does (tests check it against the layer).
BN_EPS = 10e-7

# Two cases per batch size (decided 2026-12-17, condition A): benign_b<B> and stress_b<B>, both judged
# against the fp64 expected outputs. tests/fp32_candidates.py holds the float32 computations they are
# chosen against; `python -m tests.fp32_candidates --op op03_bn_fwd --op op03_bn_bwd` prints how far
# each is from the expected outputs, and the summary of each case.
#
# Why both are on an exact grid (ChannelGrid): a float32 two-pass mean and variance (the computation
# that must pass) are off for generic values by the rounding of their sums over the n = B*576 elements
# of a channel, which no choice of values reduces: with sequential sums about u sqrt(n) / 3 relative
# in the variance (u = 2**-24; one standard deviation 5e-6 at B = 128, more in the worst of 30), as the
# unbiased variance changes it (1 / (n - 1): 1.7e-5 at B = 100, 1.4e-5 at B = 128); and with a mean of
# r standard deviations, u r sqrt(n) / 3 standard deviations in the mean, which a one-pass variance
# (off by about u r**2 relative, with pairwise sums) exceeds by a factor of order r / sqrt(n) only.
# For r large enough to give a factor 10, the partial sums' ulp (2 u n r standard deviations) comes near
# or above the standard deviation and the rounding becomes biased, so a sequential float32 mean is off
# by far more; ref/fp32_bounds.py gives no bound beyond the conservative limit 2 u n r = 1 (ModelError).
# On the grid every sum
# of the values and of their squared deviations is exact in any order, so both correct computations
# give the exact statistics up to the rounding of a division, and only the elementwise roundings of out
# remain (about 1e-7). This is what the separation rests on: a correct float32 kernel that does not sum
# the values as they are (Welford's update divides by k at every step) is off as much as with generic
# values, and tests/fp32_candidates.py measures one.
#
# benign: means near 0 and channel scales from 2e-3 to 4. By channel index c % 6 the grid is 2**-12,
# 2**-10, 2**-6, 2**-4, 2**-3, 2**-1 and k has spread 8, so the standard deviations are about 8 times
# that (2e-3, 8e-3, 0.125, 0.5, 1, 4) and the smallest variances (4e-6, 6e-5) are near epsilon = 1e-6;
# the mean is shift * grid with shift in [-2, 2], within 0.25 standard deviations of 0. A wrong
# variance convention or epsilon must fail here.
BN_BENIGN_X = ChannelGrid(scales=(2.0**-12, 2.0**-10, 2.0**-6, 2.0**-4, 2.0**-3, 2.0**-1), shifts=((-2, 2),),
                          spread=8.0, clip=32)
# stress: channels with a large mean among ordinary ones. k has spread 4; by channel index c % 6:
#   c % 6 in {0, 1, 3, 4} (20 of 30 channels): grid 2**-4, 2**-2, 2**-1, 2**-3 (standard deviations
#             about 0.25, 1, 2, 0.5), shift in [-2, 2] (within 0.5 standard deviations of 0);
#   c % 6 == 2 (5 channels): grid 2**-3, shift in [100, 180], so mean 12.5 to 22.5 and |mean| / std
#             25 to 45; c % 6 == 5 (5 channels): the same with the opposite sign.
# A one-pass variance must fail here. The largest shift keeps the sums exact up to B = 148.
BN_STRESS_X = ChannelGrid(scales=(2.0**-4, 2.0**-2, 2.0**-3, 2.0**-1, 2.0**-3, 2.0**-3),
                          shifts=((-2, 2), (-2, 2), (100, 180), (-2, 2), (-2, 2), (-180, -100)), spread=4.0, clip=16)
# Measured by that command at seed 0, B = 100 and 128 (normwise, max |r - e| / max |e| over the outputs;
# it prints an elementwise measure too): the two-pass computations 8.4e-8 to 1.1e-7 in both cases;
# benign: the unbiased variance 1.4e-5 to 1.7e-5, epsilon 1e-5 0.31 to 0.33; stress: the one-pass
# variance 3.8e-5 to 4.5e-5 (pairwise sums) and 0.06 (sequential sums); Welford's update 3.6e-6 to
# 5.1e-6 (benign) and 4.7e-5 to 1.1e-4 (stress).
BN_X = {"benign": BN_BENIGN_X, "stress": BN_STRESS_X}
BN_GAMMA = Uniform(0.5, 1.5)  # not 1, so a kernel that leaves out gamma fails


def _bn_fwd_case(name, shape, x_init):
    channels = (shape[1],)
    inputs = {"x": _f32(shape, x_init), "gamma": _f32(channels, BN_GAMMA), "beta": _f32(channels)}
    return Case(name, inputs, {"out": shape, "mean": channels, "var": channels})


def _bn_bwd_case(name, shape, x_init):
    """mean and var come last: they take no random numbers, so x, gamma and dout are drawn first."""
    channels = (shape[1],)
    inputs = {"x": _f32(shape, x_init), "gamma": _f32(channels, BN_GAMMA), "dout": _f32(shape),
              "mean": _f32(channels, BatchStatistic("mean")), "var": _f32(channels, BatchStatistic("var"))}
    return Case(name, inputs, {"dx": shape, "dgamma": channels, "dbeta": channels})


def _bn_fwd_cases(b):
    return tuple(_bn_fwd_case(f"{label}_b{b}", (b, FILTER_NUM, CONV_H, CONV_W), init)
                 for label, init in BN_X.items())


def _bn_bwd_cases(b):
    return tuple(_bn_bwd_case(f"{label}_b{b}", (b, FILTER_NUM, CONV_H, CONV_W), init)
                 for label, init in BN_X.items())


def _bn_forward(x, gamma, beta):
    """(out, mean, var) of ChannelBatchNorm(gamma, beta, momentum=0).forward(x, train_flg=True).

    The layer does not keep its batch mean and variance, but in training mode it updates
    running_mean = momentum * running_mean + (1 - momentum) * mu (likewise running_var with var),
    starting from zeros. With momentum 0 that is 0.0 * 0 + 1.0 * mu, which is mu exactly, so after one
    call running_mean and running_var are the very mu and var that out was computed with (tests
    rebuild out from them bit for bit). momentum does not change out.
    """
    bn = ChannelBatchNorm(gamma, beta, momentum=0.0)
    out = bn.forward(x, train_flg=True)
    return out, bn.running_mean, bn.running_var


def _bn_fwd(inputs, case):
    """out, mean, var = _bn_forward(x, gamma, beta): ChannelBatchNorm.forward(x, train_flg=True) and the
    batch statistics it used."""
    out, mean, var = _bn_forward(inputs["x"], inputs["gamma"], inputs["beta"])
    return {"out": out, "mean": mean, "var": var}


def _bn_bwd(inputs, case):
    """ChannelBatchNorm(gamma, beta = 0).backward(dout) with the given mean and var as its statistics.

    Instead of a forward pass, which would compute the statistics from x, the layer's intermediates for
    its backward pass are set up from the inputs with __forward's own lines, mu and var replaced by mean
    and var: xc = x - mean, std = np.sqrt(var + 10e-7), xn = xc / std (x as (N*H*W, C) rows), and
    batch_size and input_shape as __forward sets them. Then dx = bn.backward(dout), the book's
    __backward unchanged; dgamma, dbeta = bn.dgamma, bn.dbeta. beta does not enter the backward pass.
    With mean and var equal to x's own statistics this is bit for bit forward + backward (tests).
    """
    x, gamma = inputs["x"], inputs["gamma"]
    bn = ChannelBatchNorm(gamma, np.zeros_like(gamma))
    rows = x.transpose(0, 2, 3, 1).reshape(-1, x.shape[1])
    bn.input_shape, bn.batch_size = x.shape, rows.shape[0]
    bn.xc = rows - inputs["mean"]
    bn.std = np.sqrt(inputs["var"] + BN_EPS)
    bn.xn = bn.xc / bn.std
    dx = bn.backward(inputs["dout"])
    return {"dx": dx, "dgamma": bn.dgamma, "dbeta": bn.dbeta}


# ---------------------------------------------------------------------------------------------------
# op03_bias_grad: db, the sum of dout over its rows, for the model's three biases (Q8): b1 (conv1,
# dout NHWC-flattened), b2 (affine1), b3 (affine2). dout is random: the model's own dout for b1 comes
# out of train-mode BatchNorm1, which makes db1 identically zero.


def _bias_grad_case(name, rows, fan_in, fan_out):
    return Case(name, {"dout": _f32((rows, fan_out))}, {"db": (fan_out,)})


def _bias_grad_cases(b):
    return (
        _bias_grad_case(f"conv1_b{b}", *GEMM_LAYERS["conv1"](b)),
        _bias_grad_case(f"affine1_b{b}", *GEMM_LAYERS["affine1"](b)),
        _bias_grad_case(f"affine2_b{b}", *GEMM_LAYERS["affine2"](b)),
    )


def _bias_grad(inputs, case):
    """db = np.sum(dout, axis=0): the db line of Affine.backward and of Convolution.backward (whose dout
    is already NHWC-flattened to rows there)."""
    return {"db": np.sum(inputs["dout"], axis=0)}


# ---------------------------------------------------------------------------------------------------
# op04_gemm_tn: c = a.T @ b, the weight gradient dW = X.T @ dY (CONTEXT §5, §6: conv1 and affine1).
# op04_gemm_nt: c = a @ b.T, the input gradient dX = dY @ W.T (CONTEXT §5, §6: affine1 and affine2).
# a, b, c per case: the module docstring.


def _gemm_tn_case(name, rows, fan_in, fan_out):
    """a = X (rows, fan_in), b = dY (rows, fan_out), c = dW (fan_in, fan_out)."""
    inputs = {"a": _f32((rows, fan_in)), "b": _f32((rows, fan_out))}
    return Case(name, inputs, {"c": (fan_in, fan_out)})


def _gemm_nt_case(name, rows, fan_in, fan_out):
    """a = dY (rows, fan_out), b = W (fan_in, fan_out), c = dX (rows, fan_in)."""
    inputs = {"a": _f32((rows, fan_out)), "b": _f32((fan_in, fan_out))}
    return Case(name, inputs, {"c": (rows, fan_in)})


def _gemm_tn_cases(b):
    return (
        _gemm_tn_case(f"conv1_b{b}", *GEMM_LAYERS["conv1"](b)),
        _gemm_tn_case(f"affine1_b{b}", *GEMM_LAYERS["affine1"](b)),
    )


def _gemm_nt_cases(b):
    return (
        _gemm_nt_case(f"affine1_b{b}", *GEMM_LAYERS["affine1"](b)),
        _gemm_nt_case(f"affine2_b{b}", *GEMM_LAYERS["affine2"](b)),
    )


def _gemm_tn(inputs, case):
    """c = np.dot(a.T, b): Affine.backward's dW = np.dot(self.x.T, dout) (Convolution.backward:
    np.dot(self.col.T, dout), before it transposes and reshapes dW to W1's shape)."""
    return {"c": np.dot(inputs["a"].T, inputs["b"])}


def _gemm_nt(inputs, case):
    """c = np.dot(a, b.T): Affine.backward's dx = np.dot(dout, self.W.T) (before it reshapes dx to the
    input's shape)."""
    return {"c": np.dot(inputs["a"], inputs["b"].T)}


# ---------------------------------------------------------------------------------------------------
# op05_im2col: Conv1's im2col (CONTEXT §6). op05_col2im: Conv1's dx (CONTEXT §6) and Pool1's dx (Q7).
# Column order: channel, filter row, filter column (CONTEXT §4).


def _window_params(filter_h, filter_w, stride, pad):
    return {"filter_h": filter_h, "filter_w": filter_w, "stride": stride, "pad": pad}


def _col_shape(x_shape, filter_h, filter_w, stride, pad):
    n, c, h, w = x_shape
    positions = _out_size(h, filter_h, stride, pad) * _out_size(w, filter_w, stride, pad)
    return (n * positions, c * filter_h * filter_w)


def _im2col_case(name, x_shape, filter_h, filter_w, stride, pad):
    col = _col_shape(x_shape, filter_h, filter_w, stride, pad)
    return Case(name, {"x": _f32(x_shape)}, {"col": col}, _window_params(filter_h, filter_w, stride, pad))


def _col2im_case(name, x_shape, filter_h, filter_w, stride, pad):
    col = _col_shape(x_shape, filter_h, filter_w, stride, pad)
    return Case(name, {"dcol": _f32(col)}, {"dx": x_shape}, _window_params(filter_h, filter_w, stride, pad))



def _im2col_cases(b):
    return (
        _im2col_case(f"model_b{b}", (b, *INPUT_DIM), *CONV1_WINDOW),
    )


def _col2im_cases(b):
    return (
        _col2im_case(f"conv1_b{b}", (b, *INPUT_DIM), *CONV1_WINDOW),
        _col2im_case(f"pool1_b{b}", (b, FILTER_NUM, CONV_H, CONV_W), *POOL1_WINDOW),
    )


def _im2col(inputs, case):
    """col = im2col(x, filter_h, filter_w, stride, pad), as in Convolution.forward."""
    p = case.params
    return {"col": im2col(inputs["x"], p["filter_h"], p["filter_w"], p["stride"], p["pad"])}


def _col2im(inputs, case):
    """dx = col2im(dcol, dx's shape, filter_h, filter_w, stride, pad), as in Convolution.backward and
    Pooling.backward."""
    p = case.params
    dx = col2im(inputs["dcol"], case.expected["dx"], p["filter_h"], p["filter_w"], p["stride"], p["pad"])
    return {"dx": dx}


# ---------------------------------------------------------------------------------------------------
# int_* (integrated training only, CONTEXT §5; cases from the book's layers at the model's shapes, Q8).
# int_gemm_nn: c = a @ b, the product of Convolution.forward (conv1, decided 2026-12-17) and of
# Affine.forward (affine1, affine2). int_bias_add: the bias add of Affine.forward and
# Convolution.forward. int_maxpool_fwd, int_maxpool_bwd: Pool1; the backward pass gets the forward input
# x and recomputes the argmax from it (the first maximum of each window, POOL_X).

# Pooling input: TiedWindows over Pool1's 2 x 2 windows. Every 5th window (20 %) has a tied maximum,
# the patterns of POOL_TIES in turn (each in 2.5 % of the windows), the rest one maximum. The book gives
# a window's whole gradient to its first maximum in row-major order, so a backward pass that splits it
# among the tied elements, gives it to the last of them, or scans the window in column-major order
# fails at those windows. A period that is not a power of 2 puts the tied windows at every position of
# a row of windows in turn.
POOL_TIE_PERIOD = 5
POOL_X = TiedWindows(POOL_SIZE, POOL_TIE_PERIOD)


def _gemm_nn_case(name, rows, fan_in, fan_out):
    """a = X (rows, fan_in), b = W (fan_in, fan_out), c = X @ W (rows, fan_out)."""
    inputs = {"a": _f32((rows, fan_in)), "b": _f32((fan_in, fan_out))}
    return Case(name, inputs, {"c": (rows, fan_out)})


def _bias_add_case(name, rows, fan_in, fan_out):
    return Case(name, {"x": _f32((rows, fan_out)), "b": _f32((fan_out,))}, {"out": (rows, fan_out)})


def _pool_params(pool_h, pool_w, stride, pad):
    return {"pool_h": pool_h, "pool_w": pool_w, "stride": stride, "pad": pad}


def _pool_out_shape(x_shape, pool_h, pool_w, stride, pad):
    n, c, h, w = x_shape
    return (n, c, _out_size(h, pool_h, stride, pad), _out_size(w, pool_w, stride, pad))


def _maxpool_fwd_case(name, x_shape, pool_h, pool_w, stride, pad):
    return Case(name, {"x": _f32(x_shape, POOL_X)},
                {"out": _pool_out_shape(x_shape, pool_h, pool_w, stride, pad)},
                _pool_params(pool_h, pool_w, stride, pad))


def _maxpool_bwd_case(name, x_shape, pool_h, pool_w, stride, pad):
    return Case(name, {"x": _f32(x_shape, POOL_X),
                       "dout": _f32(_pool_out_shape(x_shape, pool_h, pool_w, stride, pad))},
                {"dx": x_shape}, _pool_params(pool_h, pool_w, stride, pad))


def _gemm_nn_cases(b):
    return (
        _gemm_nn_case(f"conv1_b{b}", *GEMM_LAYERS["conv1"](b)),
        _gemm_nn_case(f"affine1_b{b}", *GEMM_LAYERS["affine1"](b)),
        _gemm_nn_case(f"affine2_b{b}", *GEMM_LAYERS["affine2"](b)),
    )


def _bias_add_cases(b):
    return (
        _bias_add_case(f"conv1_b{b}", *GEMM_LAYERS["conv1"](b)),
        _bias_add_case(f"affine1_b{b}", *GEMM_LAYERS["affine1"](b)),
        _bias_add_case(f"affine2_b{b}", *GEMM_LAYERS["affine2"](b)),
    )


def _maxpool_fwd_cases(b):
    return (
        _maxpool_fwd_case(f"model_b{b}", (b, FILTER_NUM, CONV_H, CONV_W), *POOL1_WINDOW),
    )


def _maxpool_bwd_cases(b):
    return (
        _maxpool_bwd_case(f"model_b{b}", (b, FILTER_NUM, CONV_H, CONV_W), *POOL1_WINDOW),
    )


def _gemm_nn(inputs, case):
    """c = np.dot(a, b): the product in Convolution.forward (np.dot(col, col_W) + self.b) and in
    Affine.forward (np.dot(self.x, self.W) + self.b)."""
    return {"c": np.dot(inputs["a"], inputs["b"])}


def _bias_add(inputs, case):
    """out = x + b: the bias add of Affine.forward (np.dot(self.x, self.W) + self.b) and of
    Convolution.forward (np.dot(col, col_W) + self.b)."""
    return {"out": inputs["x"] + inputs["b"]}


def _maxpool_fwd(inputs, case):
    """out = Pooling(pool_h, pool_w, stride, pad).forward(x)."""
    p = case.params
    return {"out": Pooling(p["pool_h"], p["pool_w"], p["stride"], p["pad"]).forward(inputs["x"])}


def _maxpool_bwd(inputs, case):
    """pool = Pooling(pool_h, pool_w, stride, pad); pool.forward(x); dx = pool.backward(dout)."""
    p = case.params
    pool = Pooling(p["pool_h"], p["pool_w"], p["stride"], p["pad"])
    pool.forward(inputs["x"])
    return {"dx": pool.backward(inputs["dout"])}


# ---------------------------------------------------------------------------------------------------
# The op table, in the order of CONTEXT §5.

_ALL = frozenset(BACKENDS)

OPS = {
    "op00_saxpy": Op(_ALL, _saxpy_cases, _saxpy),
    "op01_relu_fwd": Op(_ALL, _relu_fwd_cases, _relu_fwd),
    "op01_relu_bwd": Op(_ALL, _relu_bwd_cases, _relu_bwd),
    "op01_adam": Op(_ALL, _adam_cases, _adam),
    "op02_softmax_ce": Op(_ALL, _softmax_ce_cases, _softmax_ce),
    "op03_bn_fwd": Op(_ALL, _bn_fwd_cases, _bn_fwd),
    "op03_bn_bwd": Op(_ALL, _bn_bwd_cases, _bn_bwd),
    "op03_bias_grad": Op(_ALL, _bias_grad_cases, _bias_grad),
    "op04_gemm_tn": Op(_ALL, _gemm_tn_cases, _gemm_tn),
    "op04_gemm_nt": Op(_ALL, _gemm_nt_cases, _gemm_nt),
    "op05_im2col": Op(_ALL, _im2col_cases, _im2col),
    "op05_col2im": Op(frozenset({"cuda", "vk"}), _col2im_cases, _col2im),
    "int_gemm_nn": Op(_ALL, _gemm_nn_cases, _gemm_nn),
    "int_maxpool_fwd": Op(_ALL, _maxpool_fwd_cases, _maxpool_fwd),
    "int_maxpool_bwd": Op(_ALL, _maxpool_bwd_cases, _maxpool_bwd),
    "int_bias_add": Op(_ALL, _bias_add_cases, _bias_add),
}


def collect_cases(batches):
    """{op: its cases over the batch sizes in batches}, in OPS order, each case once.

    A case that does not depend on B (saxpy, Adam) comes out of every batch size's generator under
    the same name and is kept once. Two different cases under one name raise ValueError: a case name
    must identify the case.
    """
    collected = {}
    for op_name, op in OPS.items():
        kept = {}
        for batch in batches:
            for case in op.cases(batch):
                if case.name in kept and kept[case.name] != case:
                    raise ValueError(f"{op_name}: two different cases are named {case.name}")
                kept.setdefault(case.name, case)
        collected[op_name] = tuple(kept.values())
    return collected

"""Case specification: the ops of CONTEXT §5, the backends each runs on, and the cases each is checked
on (CONTEXT §6), with the batch size B as an argument (CONTEXT §1.3).

OPS is the single Python-side list of ops. ref/dump.py writes each case to cases/<op>/<case>/, the tests
parametrise over OPS, and the C++ op list (common/include/bk/ops.def) must name the same ops.

What this module defines, and what it leaves to ref/dump.py:

- An op (Op): its backends, a generator from B to its cases, and its reference: the book-code call that
  computes the expected outputs from the inputs (ref/dlfs, as copied and modified in S1).
- A case (Case): the interface a kernel faces, as the manifest carries it: input tensors (name, shape,
  dtype, and the distribution their values are drawn from), expected outputs (name, shape), and
  numeric params. A name in both inputs and expected is an in-place tensor (Q12 (a)): the kernel
  reads it and overwrites it in the same buffer.
- ref/dump.py owns the rest: the random generator and its seeding, saving the inputs, running the
  reference twice (float inputs raised to float64 for the fp64 file, and as stored, float32, for
  the fp32 file), the files and the manifest.

Nothing here draws random numbers or touches files at import time; importing needs only numpy (not torch
or threadpoolctl).

Conventions; the same concept has the same name in every op:

- Tensor names are the book's names at the reference call: x (forward input), out (forward output),
  dout (gradient of the loss with respect to out, from upstream), dx, dW, db, dgamma, dbeta (gradients),
  W, b, gamma, beta (parameters), t (integer labels), col and dcol (im2col matrices), loss; Adam's p, g,
  m, v (parameter, gradient, first and second moment, CONTEXT §5); saxpy's x and y.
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
- A GEMM operand that the product uses transposed is stored as the model stores it, not transposed:
  op04_gemm_tn reads x (rows, fan_in) as x.T, op04_gemm_nt reads W (fan_in, fan_out) as W.T.
- params: the numbers a kernel needs besides the tensors, as plain int or float. The non-tensor
  arguments of the reference call that change the outputs (saxpy a; im2col and col2im filter_h,
  filter_w, stride, pad; Pooling pool_h, pool_w, stride, pad) and Adam's scalars (see ADAM_PARAMS).
  Constants of the book's formulas are not params: ChannelBatchNorm's epsilon 10e-7 (= 1e-6), Adam's
  eps 1e-7 and cross_entropy_error's 1e-7.
- Case names, as implemented:
  - model_b<B> when an op has one model shape;
  - <layer>_b<B> when it has several, after the model layer whose shape it is (conv1, relu1, pool1,
    affine1, relu2, affine2; ref/model.py names them Conv1, Relu1, ...);
  - no _b<B> when a case does not depend on B: saxpy's n1x and n4x (Q10 (h)), and Adam's one case
    per model parameter, named after it (W1, b1, gamma1, beta1, W2, b2, W3, b3).
  The blueprint's rule (Case Manifest Contract) has the first two forms and saxpy's names; Adam's
  names without _b<B> are this module's addition, open for the owner to confirm. A case without
  _b<B> comes out of every B's generator unchanged; collect_cases() keeps it once.
- Input values: each input's distribution is chosen so that a plausible wrong kernel fails; the
  comments at RELU_X, ADAM_G, SOFTMAX_X and BN_X say which. Labels are balanced, pooling inputs
  have no ties, and a value that matters exactly (0, the pooling grid) is exact in float32.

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

    For max pooling: with no ties, every window has one argmax, so the expected outputs do not depend
    on how a kernel breaks ties. With 2**k >= the element count, the values are i * 2**-(k-1) for
    distinct integers |i| <= 2**(k-1) <= 2**23, so the float32 cast keeps them exact and distinct;
    more than 2**24 elements raise ValueError.
    """

    def draw(self, rng, shape):
        size = math.prod(shape)
        if size > 2**24:
            raise ValueError(f"Distinct: {size} elements; at most 2**24 get distinct float32 values")
        k = max(1, (size - 1).bit_length())  # the smallest k >= 1 with 2**k >= size
        return ((rng.permutation(size) - size // 2) * 2.0 ** -(k - 1)).reshape(shape)


Dist = Normal | Uniform | Constant | Cyclic | SliceNormal | Labels | Distinct

NORMAL = Normal()
ZERO = Constant(0.0)

# ---------------------------------------------------------------------------------------------------
# Cases and ops.


@dataclass(frozen=True)
class Input:
    """One input tensor: shape, stored dtype ("float32" or "int32", as the manifest names it), values."""

    shape: tuple[int, ...]
    dtype: str
    init: Dist

    def draw(self, rng):
        """Draw the values from rng; return them in the stored dtype, C order."""
        return np.ascontiguousarray(self.init.draw(rng, self.shape), dtype=self.dtype)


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
# op03_bn_fwd, op03_bn_bwd: ChannelBatchNorm in training mode on the model's Conv1 output. The backward
# pass gets the forward input x (with gamma and dout) and recomputes the batch statistics from it,
# as the reference's forward pass does; the forward pass outputs only out. The running statistics are
# left out: they do not change either pass's outputs in training mode.

# x: every channel has its own mean and standard deviation, by channel index c % 6:
#   c % 6 in {0, 1, 3, 4} (20 of 30 channels): mean U(-2, 2), std U(0.25, 4), so channel scales
#             differ by up to 16x and statistics over all channels are far from any channel's;
#   c % 6 == 2 (5 channels): mean U(50, 100), std U(0.5, 1); c % 6 == 5 (5 channels): mean
#             U(-100, -50), std U(0.5, 1). There |mean| / std is 50 to 200. Measured at B = 100
#             and 128 (seed 0, out relative to max|out|): a float32 variance computed as
#             E[x^2] - E[x]^2 is off by 3e-4 to 6e-4, a two-pass float32 variance with the same
#             pairwise sums by about 1e-6, and the reference's own float32 run (sequential sums)
#             by 6e-5 to 8e-5. Larger means would raise the reference's own error about as fast.
BN_X = SliceNormal(1, Cyclic((Uniform(-2.0, 2.0),) * 2 + (Uniform(50.0, 100.0),)
                             + (Uniform(-2.0, 2.0),) * 2 + (Uniform(-100.0, -50.0),)),
                   Cyclic((Uniform(0.25, 4.0),) * 2 + (Uniform(0.5, 1.0),)
                          + (Uniform(0.25, 4.0),) * 2 + (Uniform(0.5, 1.0),)))
BN_GAMMA = Uniform(0.5, 1.5)  # not 1, so a kernel that leaves out gamma fails


def _bn_fwd_case(name, shape):
    channels = (shape[1],)
    inputs = {"x": _f32(shape, BN_X), "gamma": _f32(channels, BN_GAMMA), "beta": _f32(channels)}
    return Case(name, inputs, {"out": shape})


def _bn_bwd_case(name, shape):
    channels = (shape[1],)
    inputs = {"x": _f32(shape, BN_X), "gamma": _f32(channels, BN_GAMMA), "dout": _f32(shape)}
    return Case(name, inputs, {"dx": shape, "dgamma": channels, "dbeta": channels})


def _bn_fwd_cases(b):
    return (
        _bn_fwd_case(f"model_b{b}", (b, FILTER_NUM, CONV_H, CONV_W)),
    )


def _bn_bwd_cases(b):
    return (
        _bn_bwd_case(f"model_b{b}", (b, FILTER_NUM, CONV_H, CONV_W)),
    )


def _bn_fwd(inputs, case):
    """out = ChannelBatchNorm(gamma, beta).forward(x, train_flg=True)."""
    bn = ChannelBatchNorm(inputs["gamma"], inputs["beta"])
    return {"out": bn.forward(inputs["x"], train_flg=True)}


def _bn_bwd(inputs, case):
    """bn = ChannelBatchNorm(gamma, beta = 0); bn.forward(x, train_flg=True); dx = bn.backward(dout);
    dgamma, dbeta = bn.dgamma, bn.dbeta. beta does not enter the backward pass."""
    gamma = inputs["gamma"]
    bn = ChannelBatchNorm(gamma, np.zeros_like(gamma))
    bn.forward(inputs["x"], train_flg=True)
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
# op04_gemm_tn: dW = x.T @ dout (CONTEXT §5, §6: conv1 and affine1).
# op04_gemm_nt: dx = dout @ W.T (CONTEXT §5, §6: affine1 and affine2).


def _gemm_tn_case(name, rows, fan_in, fan_out):
    inputs = {"x": _f32((rows, fan_in)), "dout": _f32((rows, fan_out))}
    return Case(name, inputs, {"dW": (fan_in, fan_out)})


def _gemm_nt_case(name, rows, fan_in, fan_out):
    inputs = {"dout": _f32((rows, fan_out)), "W": _f32((fan_in, fan_out))}
    return Case(name, inputs, {"dx": (rows, fan_in)})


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
    """dW = np.dot(x.T, dout): Affine.backward's dW line (Convolution.backward: np.dot(self.col.T, dout),
    before it transposes and reshapes dW to W1's shape)."""
    return {"dW": np.dot(inputs["x"].T, inputs["dout"])}


def _gemm_nt(inputs, case):
    """dx = np.dot(dout, W.T): Affine.backward's dx line (before it reshapes dx to the input's shape)."""
    return {"dx": np.dot(inputs["dout"], inputs["W"].T)}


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
# int_gemm_nn: Affine.forward's product. int_bias_add: the bias add of Affine.forward and
# Convolution.forward. int_maxpool_fwd, int_maxpool_bwd: Pool1; the backward pass gets the forward input
# x and recomputes the argmax from it.


def _gemm_nn_case(name, rows, fan_in, fan_out):
    inputs = {"x": _f32((rows, fan_in)), "W": _f32((fan_in, fan_out))}
    return Case(name, inputs, {"out": (rows, fan_out)})


def _bias_add_case(name, rows, fan_in, fan_out):
    return Case(name, {"x": _f32((rows, fan_out)), "b": _f32((fan_out,))}, {"out": (rows, fan_out)})


def _pool_params(pool_h, pool_w, stride, pad):
    return {"pool_h": pool_h, "pool_w": pool_w, "stride": stride, "pad": pad}


def _pool_out_shape(x_shape, pool_h, pool_w, stride, pad):
    n, c, h, w = x_shape
    return (n, c, _out_size(h, pool_h, stride, pad), _out_size(w, pool_w, stride, pad))


def _maxpool_fwd_case(name, x_shape, pool_h, pool_w, stride, pad):
    return Case(name, {"x": _f32(x_shape, Distinct())},
                {"out": _pool_out_shape(x_shape, pool_h, pool_w, stride, pad)},
                _pool_params(pool_h, pool_w, stride, pad))


def _maxpool_bwd_case(name, x_shape, pool_h, pool_w, stride, pad):
    return Case(name, {"x": _f32(x_shape, Distinct()),
                       "dout": _f32(_pool_out_shape(x_shape, pool_h, pool_w, stride, pad))},
                {"dx": x_shape}, _pool_params(pool_h, pool_w, stride, pad))


def _gemm_nn_cases(b):
    return (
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
    """out = np.dot(x, W): the product in Affine.forward (np.dot(self.x, self.W) + self.b)."""
    return {"out": np.dot(inputs["x"], inputs["W"])}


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

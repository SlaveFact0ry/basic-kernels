"""Tests for ref/case_spec.py (CONTEXT §5, §6, §1.3): the op table is §5's, every op has cases at any
batch size and their shapes follow it (no batch size is built in), names are unique and safe as file
names, the declared interface is what the reference computes and the model's shapes, and Adam's params
are the scalars the float32 reference uses (decided 2026-12-16)."""

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ref import case_spec
from ref.case_spec import OPS, Op, collect_cases
from ref.dlfs import layers, util
from ref.dlfs.optimizer import Adam
from ref.model import SimpleConvNetBN

REPO_ROOT = Path(__file__).resolve().parent.parent

# CONTEXT §5, in its order.
SECTION5_OPS = (
    "op00_saxpy", "op01_relu_fwd", "op01_relu_bwd", "op01_adam", "op02_softmax_ce", "op03_bn_fwd",
    "op03_bn_bwd", "op03_bias_grad", "op04_gemm_tn", "op04_gemm_nt", "op05_im2col", "op05_col2im",
    "int_gemm_nn", "int_maxpool_fwd", "int_maxpool_bwd", "int_bias_add",
)
# CONTEXT §5: op05_col2im runs on CUDA and Vulkan, every other op on all three backends.
SECTION5_BACKENDS = {op: {"cuda", "vk"} if op == "op05_col2im" else {"cuda", "vk", "tt"}
                     for op in SECTION5_OPS}
# Q12 (a): the in-place tensors; every other op has none.
IN_PLACE = {"op00_saxpy": ("y",), "op01_adam": ("p", "m", "v")}
# Ops whose cases do not depend on the batch size: saxpy (Q10 (h)) and Adam (the model's parameters).
BATCH_INDEPENDENT = {"op00_saxpy", "op01_adam"}
# Batch sizes to generate at: the two of CONTEXT §1.3 and two that neither is a multiple of.
BATCHES = (1, 7, 100, 128)

CASE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_]*\Z")
TENSOR_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")


def _tensors(case):
    """(kind, name, shape) for every input and expected output of case."""
    return ([("input", name, spec.shape) for name, spec in case.inputs.items()]
            + [("expected", name, shape) for name, shape in case.expected.items()])


def _draw(case, seed=0):
    rng = np.random.default_rng(seed)
    return {name: spec.draw(rng) for name, spec in case.inputs.items()}


def _as_float64(inputs):
    return {name: a.astype(np.float64) if a.dtype == np.float32 else a for name, a in inputs.items()}


def test_op_table_is_section5():
    assert tuple(OPS) == SECTION5_OPS
    assert {op: set(spec.backends) for op, spec in OPS.items()} == SECTION5_BACKENDS
    assert set(case_spec.BACKENDS) == {"cuda", "vk", "tt"}


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("op", SECTION5_OPS)
def test_every_op_has_cases_at_every_batch(op, batch):
    cases = OPS[op].cases(batch)
    assert isinstance(cases, tuple) and cases
    assert all(isinstance(case, case_spec.Case) for case in cases)


@pytest.mark.parametrize("bad", [0, -1, 2.0, True, "100", None])
def test_batch_must_be_a_positive_int(bad):
    with pytest.raises(ValueError):
        OPS["op01_relu_fwd"].cases(bad)


@pytest.mark.parametrize("op", SECTION5_OPS)
def test_case_names(op):
    """Unique (also ignoring case), safe as directory names, and _b<B> exactly when the case depends on B."""
    for batch in BATCHES:
        names = [case.name for case in OPS[op].cases(batch)]
        assert len({name.lower() for name in names}) == len(names), names
        for name in names:
            assert CASE_NAME.match(name), name
            if op in BATCH_INDEPENDENT:
                assert not re.search(r"_b\d+\Z", name), name
            else:
                assert name.endswith(f"_b{batch}"), name
    names = [case.name for case in collect_cases(BATCHES)[op]]
    assert len({name.lower() for name in names}) == len(names), names


def test_case_names_per_section6_and_q7_q8():
    labels = {op: [case.name.removesuffix("_b100") for case in OPS[op].cases(100)] for op in SECTION5_OPS}
    assert labels == {
        "op00_saxpy": ["n1x", "n4x"],
        "op01_relu_fwd": ["relu1", "relu2"],
        "op01_relu_bwd": ["relu1", "relu2"],
        "op01_adam": ["W1", "b1", "gamma1", "beta1", "W2", "b2", "W3", "b3"],
        "op02_softmax_ce": ["model"],
        "op03_bn_fwd": ["model"],
        "op03_bn_bwd": ["model"],
        "op03_bias_grad": ["conv1", "affine1", "affine2"],  # Q8
        "op04_gemm_tn": ["conv1", "affine1"],
        "op04_gemm_nt": ["affine1", "affine2"],
        "op05_im2col": ["model"],
        "op05_col2im": ["conv1", "pool1"],  # Q7: pool1 added
        "int_gemm_nn": ["affine1", "affine2"],  # Q8
        "int_maxpool_fwd": ["model"],
        "int_maxpool_bwd": ["model"],
        "int_bias_add": ["conv1", "affine1", "affine2"],
    }


@pytest.mark.parametrize("op", sorted(set(SECTION5_OPS) - BATCH_INDEPENDENT))
def test_shapes_follow_the_batch(op):
    """Against the cases at B = 1, every dimension at B is either unchanged or B times larger, every
    case has a dimension that scales, and nothing else changes: a batch size built into a shape fails."""
    base = {case.name.removesuffix("_b1"): case for case in OPS[op].cases(1)}
    for batch in BATCHES[1:]:
        cases = {case.name.removesuffix(f"_b{batch}"): case for case in OPS[op].cases(batch)}
        assert cases.keys() == base.keys()
        for label, case in cases.items():
            one = base[label]
            assert case.params == one.params
            assert [(kind, name) for kind, name, _ in _tensors(case)] == \
                [(kind, name) for kind, name, _ in _tensors(one)]
            scaled = False
            for (_, name, shape), (_, _, shape1) in zip(_tensors(case), _tensors(one)):
                assert len(shape) == len(shape1), (label, name)
                for d, d1 in zip(shape, shape1):
                    assert d in (d1, d1 * batch), (label, name, shape, shape1)
                    scaled |= d == d1 * batch != d1
            assert scaled, f"{op} {label}: no dimension follows the batch size"


@pytest.mark.parametrize("op", sorted(BATCH_INDEPENDENT))
def test_batch_independent_cases(op):
    cases = OPS[op].cases(1)
    for batch in BATCHES[1:]:
        assert OPS[op].cases(batch) == cases
    assert collect_cases([100, 128])[op] == cases


def test_saxpy_sizes():
    n1x, n4x = OPS["op00_saxpy"].cases(100)
    assert case_spec.SAXPY_N == 2**20  # Q10 (h), provisional
    assert (n1x.name, n1x.inputs["x"].shape, n4x.name, n4x.inputs["x"].shape) == \
        ("n1x", (2**20,), "n4x", (4 * 2**20,))
    assert float(np.float32(case_spec.SAXPY_A)) == case_spec.SAXPY_A


@pytest.mark.parametrize("op", SECTION5_OPS)
def test_in_place_tensors(op):
    for case in OPS[op].cases(100):
        assert case.in_place == IN_PLACE.get(op, ()), case.name
        for name in case.in_place:
            assert case.inputs[name].shape == case.expected[name]


@pytest.mark.parametrize("op", SECTION5_OPS)
def test_interface_types(op):
    """Tensor names are identifiers, shapes positive ints, dtypes float32 (int32 only for labels t),
    params plain finite numbers that survive JSON."""
    for case in OPS[op].cases(7):
        for kind, name, shape in _tensors(case):
            assert TENSOR_NAME.match(name), name
            assert isinstance(shape, tuple) and shape
            assert all(type(d) is int and d > 0 for d in shape), (name, shape)
        names = [name.lower() for name in {**case.inputs, **case.expected}]
        assert len(set(names)) == len(names), names
        for name, spec in case.inputs.items():
            assert spec.dtype == ("int32" if name == "t" else "float32"), name
        for name, value in case.params.items():
            assert type(value) in (int, float) and math.isfinite(value), (name, value)
        assert json.loads(json.dumps(case.params)) == case.params


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("op", SECTION5_OPS)
def test_reference_computes_the_declared_outputs(op, batch):
    """At both precisions the reference returns the expected names in order, with the declared shapes,
    the run's float dtype, finite and not all zero; it leaves its inputs alone; an in-place output
    differs from its input (CONTEXT §6, Case Manifest Contract)."""
    for case in OPS[op].cases(batch):
        inputs = _draw(case)
        for name, spec in case.inputs.items():
            assert inputs[name].dtype == np.dtype(spec.dtype) and inputs[name].shape == spec.shape
            assert inputs[name].flags.c_contiguous
        for run, dtype in ((inputs, np.float32), (_as_float64(inputs), np.float64)):
            before = {name: a.copy() for name, a in run.items()}
            outputs = OPS[op].reference(run, case)
            assert list(outputs) == list(case.expected), case.name
            for name, shape in case.expected.items():
                out = outputs[name]
                assert out.shape == shape and out.dtype == dtype, (case.name, name, out.shape, out.dtype)
                assert np.isfinite(out).all() and np.any(out != 0), (case.name, name)
            for name, a in run.items():
                assert np.array_equal(a, before[name]), f"{case.name}: the reference changed input {name}"
            for name in case.in_place:
                assert not np.array_equal(outputs[name], run[name]), (case.name, name)


def test_distinct_values():
    values = case_spec.Distinct().draw(np.random.default_rng(0), (3, 5, 7))
    stored = values.astype(np.float32)
    assert values.shape == (3, 5, 7) and np.array_equal(stored, values)
    assert np.unique(stored).size == stored.size and np.abs(values).max() <= 1
    size = 2**21 + 3  # more than the model's (128, 30, 24, 24), not a power of 2
    big = case_spec.Distinct().draw(np.random.default_rng(0), (size,))
    assert np.array_equal(big.astype(np.float32), big) and np.unique(big).size == size
    with pytest.raises(ValueError):
        case_spec.Distinct().draw(np.random.default_rng(0), (2**24 + 1,))


def test_cyclic_places_parts_by_flat_index():
    one, two = case_spec.Constant(1.0), case_spec.Constant(2.0)
    values = case_spec.Cyclic((case_spec.ZERO, one, two)).draw(np.random.default_rng(0), (2, 4))
    assert values.tolist() == [[0, 1, 2, 0], [1, 2, 0, 1]]
    tiny = case_spec.Cyclic((case_spec.ZERO, case_spec.NORMAL)).draw(np.random.default_rng(0), (1,))
    assert tiny.tolist() == [0.0]  # fewer elements than parts


def test_slice_normal_gives_each_slice_its_own_mean_and_scale():
    dist = case_spec.SliceNormal(1, case_spec.Cyclic((case_spec.Constant(10.0), case_spec.Constant(-10.0))),
                                 case_spec.Cyclic((case_spec.ZERO, case_spec.Constant(1.0))))
    values = dist.draw(np.random.default_rng(0), (3, 4, 5, 5))
    assert np.all(values[:, 0] == 10) and np.all(values[:, 2] == 10)
    assert np.all(np.abs(values[:, 1] + 10) < 10) and values[:, 1].std() > 0.5
    rows = case_spec.SliceNormal(0, case_spec.Cyclic((case_spec.ZERO, case_spec.Constant(200.0))),
                                 case_spec.Constant(1.0)).draw(np.random.default_rng(0), (4, 10))
    assert np.all(np.abs(rows[0::2]) < 10) and np.all(rows[1::2] > 190)


@pytest.mark.parametrize("size", [1, 7, 100, 128])
def test_labels_are_balanced(size):
    labels = case_spec.Labels(10).draw(np.random.default_rng(0), (size,))
    counts = np.bincount(labels, minlength=10)
    assert labels.min() >= 0 and labels.max() < 10 and counts.sum() == size
    assert counts.max() - counts.min() <= 1


def test_collect_cases_keeps_each_case_once(monkeypatch):
    collected = collect_cases([100, 128])
    for op in SECTION5_OPS:
        per_batch = len(OPS[op].cases(100))
        assert len(collected[op]) == (per_batch if op in BATCH_INDEPENDENT else 2 * per_batch)
    # Two different cases under one name: here a saxpy case whose length follows B.
    saxpy = OPS["op00_saxpy"]
    monkeypatch.setitem(OPS, "op00_saxpy", Op(saxpy.backends, lambda b: (case_spec._saxpy_case("n1x", b),),
                                              saxpy.reference))
    with pytest.raises(ValueError):
        collect_cases([100, 128])


def test_import_needs_only_numpy():
    code = ("import sys, ref.case_spec; "
            "print(sorted(m for m in ('torch', 'threadpoolctl') if m in sys.modules))")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True,
                            check=True)
    assert result.stdout.strip() == "[]"


# --- The model's shapes ------------------------------------------------------------------------------

MODEL_BATCH = 2


@pytest.fixture(scope="module")
def model_run():
    """SimpleConvNetBN at its default sizes after gradient() at MODEL_BATCH, and the im2col and col2im
    calls its layers made: (input shape, filter_h, filter_w, stride, pad, output shape) each."""
    state = np.random.get_state()
    np.random.seed(0)
    try:
        model = SimpleConvNetBN()
    finally:
        np.random.set_state(state)
    calls = {"im2col": [], "col2im": []}

    def im2col(x, filter_h, filter_w, stride=1, pad=0):
        col = util.im2col(x, filter_h, filter_w, stride, pad)
        calls["im2col"].append((x.shape, filter_h, filter_w, stride, pad, col.shape))
        return col

    def col2im(col, input_shape, filter_h, filter_w, stride=1, pad=0):
        img = util.col2im(col, input_shape, filter_h, filter_w, stride, pad)
        calls["col2im"].append((col.shape, filter_h, filter_w, stride, pad, img.shape))
        return img

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(layers, "im2col", im2col)
        patch.setattr(layers, "col2im", col2im)
        rng = np.random.default_rng(0)
        x = rng.standard_normal((MODEL_BATCH, *case_spec.INPUT_DIM))
        model.gradient(x, rng.integers(0, case_spec.OUTPUT_SIZE, MODEL_BATCH))
    return model, calls


def _case(op, label):
    cases = {case.name: case for case in OPS[op].cases(MODEL_BATCH)}
    return cases.get(f"{label}_b{MODEL_BATCH}") or cases[label]


def test_adam_cases_are_the_model_parameters(model_run):
    model, _ = model_run
    assert case_spec.PARAM_SHAPES == {name: param.shape for name, param in model.params.items()}
    assert list(case_spec.PARAM_SHAPES) == list(model.params)  # same order
    for name, shape in case_spec.PARAM_SHAPES.items():
        assert _case("op01_adam", name).inputs["p"].shape == shape


def test_gemm_layers_are_the_model_products(model_run):
    model, _ = model_run
    conv, affine1, affine2 = (model.layers[name] for name in ("Conv1", "Affine1", "Affine2"))
    products = {"conv1": (conv.col, conv.col_W), "affine1": (affine1.x, affine1.W),
                "affine2": (affine2.x, affine2.W)}
    for label, (x, W) in products.items():
        assert case_spec.GEMM_LAYERS[label](MODEL_BATCH) == (x.shape[0], *W.shape), label
        assert x.shape[1] == W.shape[0]
    assert model.params["b1"].shape == (conv.col_W.shape[1],)


def test_layer_cases_have_the_model_shapes(model_run):
    model, calls = model_run
    L = model.layers
    conv_out = L["BatchNorm1"].input_shape
    expected = [
        ("op01_relu_fwd", "relu1", "x", L["Relu1"].mask.shape),
        ("op01_relu_bwd", "relu1", "dout", L["Relu1"].mask.shape),
        ("op01_relu_fwd", "relu2", "x", L["Relu2"].mask.shape),
        ("op01_relu_bwd", "relu2", "dout", L["Relu2"].mask.shape),
        ("op02_softmax_ce", "model", "x", model.last_layer.y.shape),
        ("op02_softmax_ce", "model", "t", model.last_layer.t.shape),
        ("op03_bn_fwd", "model", "x", conv_out),
        ("op03_bn_fwd", "model", "gamma", model.params["gamma1"].shape),
        ("op03_bn_fwd", "model", "beta", model.params["beta1"].shape),
        ("op03_bn_bwd", "model", "dout", conv_out),
        ("int_maxpool_fwd", "model", "x", L["Pool1"].x.shape),
        ("int_maxpool_bwd", "model", "dout", L["Affine1"].original_x_shape),
    ]
    for op, label, name, shape in expected:
        case = _case(op, label)
        assert ({**{n: s.shape for n, s in case.inputs.items()}, **case.expected})[name] == shape, \
            (op, label, name)

    # Window ops: the calls the model's layers made, in the cases' terms.
    conv1_im2col, pool1_im2col = calls["im2col"]
    pool1_col2im, conv1_col2im = calls["col2im"]  # backward runs Pool1 before Conv1

    def window(case, x_name, col_name):
        p = case.params
        shapes = {**{n: s.shape for n, s in case.inputs.items()}, **case.expected}
        return shapes[x_name], p["filter_h"], p["filter_w"], p["stride"], p["pad"], shapes[col_name]

    assert window(_case("op05_im2col", "model"), "x", "col") == conv1_im2col
    im2col_x, *geometry, col = window(_case("op05_col2im", "conv1"), "dx", "dcol")
    assert (col, *geometry, im2col_x) == conv1_col2im
    im2col_x, *geometry, col = window(_case("op05_col2im", "pool1"), "dx", "dcol")
    assert (col, *geometry, im2col_x) == pool1_col2im
    pool = _case("int_maxpool_fwd", "model").params
    assert (pool["pool_h"], pool["pool_w"], pool["stride"], pool["pad"]) == pool1_im2col[1:5]


# --- Adam's scalars ----------------------------------------------------------------------------------


def test_adam_hyperparameters_are_the_book_defaults():
    adam = Adam()
    ours = (case_spec.ADAM_LR, case_spec.ADAM_BETA1, case_spec.ADAM_BETA2)
    assert ours == (adam.lr, adam.beta1, adam.beta2)


def test_adam_params_are_the_float32_reference_scalars():
    """A kernel that uses the manifest's lr_t, one_minus_beta1, one_minus_beta2 (and eps 1e-7) in the
    order of CONTEXT §4 reproduces the float32 reference bit for bit; the fp64 reference uses the
    book's float64 lr_t and 1 - beta; at t = 1 the manifest's lr_t is 2.8e-8 away from it, relatively."""
    case = _case("op01_adam", "W2")
    params = case.params
    assert set(params) == {"lr_t", "beta1", "beta2", "one_minus_beta1", "one_minus_beta2"}
    assert (params["beta1"], params["beta2"]) == (0.9, 0.999)
    # 1 - beta computed in float64 and rounded to float32 (out/s2_notes.md: 0x3dcccccd, 0x3a83126f).
    bits = [int(np.float32(params[k]).view(np.uint32)) for k in ("one_minus_beta1", "one_minus_beta2")]
    assert bits == [0x3DCCCCCD, 0x3A83126F]

    inputs = _draw(case)
    c1, c2, lr_t, eps = (np.float32(params["one_minus_beta1"]), np.float32(params["one_minus_beta2"]),
                         np.float32(params["lr_t"]), np.float32(1e-7))
    p, g, m, v = (inputs[name] for name in ("p", "g", "m", "v"))
    m32 = m + c1 * (g - m)
    v32 = v + c2 * (g * g - v)
    p32 = p - lr_t * m32 / (np.sqrt(v32) + eps)
    assert m32.dtype == v32.dtype == p32.dtype == np.float32
    reference = OPS["op01_adam"].reference(inputs, case)
    for name, mine in (("p", p32), ("m", m32), ("v", v32)):
        assert np.array_equal(reference[name], mine), name

    t, b1, b2 = case_spec.ADAM_STEP, params["beta1"], params["beta2"]
    lr_t64 = case_spec.ADAM_LR * np.sqrt(1.0 - b2**t) / (1.0 - b1**t)
    p, g, m, v = (inputs[name].astype(np.float64) for name in ("p", "g", "m", "v"))
    m64 = m + (1 - b1) * (g - m)
    v64 = v + (1 - b2) * (g * g - v)
    p64 = p - lr_t64 * m64 / (np.sqrt(v64) + 1e-7)
    reference = OPS["op01_adam"].reference(_as_float64(inputs), case)
    for name, mine in (("p", p64), ("m", m64), ("v", v64)):
        assert np.array_equal(reference[name], mine), name
    assert params["lr_t"] == float(np.float32(lr_t64))
    relative = abs(params["lr_t"] - lr_t64) / lr_t64
    assert relative <= 2**-24 and f"{relative:.1e}" == "2.8e-08"  # rounding to float32; the figure quoted

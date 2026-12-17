"""Tests for ref/gradcheck.py (CONTEXT §9 S1): every check passes, and the checker cannot pass a
wrong backward or a comparison that checks nothing (CONTEXT §1.5).

The planted-error tests put each of four kinds of error into a backward computation (a factor
1.001, one omitted term, a wrong summation axis, an added constant), each in more than one place, and
assert that the rows the error reaches fail, among them the rows judged after the §4 floor
correction (the standalone softmax+CE rows and the whole-model rows). The errors are planted by
monkeypatching; ref/dlfs is not edited."""

import importlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_info

from ref import gradcheck, provisional
from ref.dlfs import layers, util

REPO_ROOT = Path(__file__).resolve().parent.parent

# The check that covers each layer's backward.
LAYER_CHECKS = {
    layers.Relu: gradcheck.check_relu,
    layers.Pooling: gradcheck.check_pooling,
    layers.Affine: gradcheck.check_affine,
    layers.Convolution: gradcheck.check_convolution,
    layers.ChannelBatchNorm: gradcheck.check_channel_batch_norm,
    layers.SoftmaxWithLoss: gradcheck.check_softmax_ce,
}
# Layers whose dx feeds a parameter gradient of the model. Conv1 is the first layer: its dx leaves
# the model, so only check_convolution can see a wrong Convolution dx.
MODEL_DX_LAYERS = [layers.Relu, layers.Pooling, layers.Affine, layers.ChannelBatchNorm,
                   layers.SoftmaxWithLoss]
# Model rows whose true gradient is zero (an all-zero numerical side is right there).
ZERO_GRADIENT_ROWS = {("SimpleConvNetBN", "d" + key) for key in gradcheck.ZERO_GRADIENT_PARAMS}


def _name(obj):
    return obj.__name__


def _flip_dx(monkeypatch, cls):
    """Replace cls.backward by one that returns -dx; parameter gradients stay as they are."""
    backward = cls.backward

    def flipped(self, dout=1):
        return -backward(self, dout)

    monkeypatch.setattr(cls, "backward", flipped)


def _add_to_db(monkeypatch, cls, error):
    """Replace cls.backward by one that adds a constant error to every element of db."""
    backward = cls.backward

    def shifted(self, dout):
        dx = backward(self, dout)
        self.db = self.db + error
        return dx

    monkeypatch.setattr(cls, "backward", shifted)


def _rows_by_grad(rows):
    return {row.grad: row for row in rows}


@pytest.mark.parametrize("check", gradcheck.CHECKS, ids=_name)
def test_check_passes(check):
    rows = check()
    assert rows, "the check compared nothing"
    for row in rows:
        assert row.crossings == 0, row
        assert row.passed, row


def test_softmax_ce_keeps_the_section_4_floor():
    """The +1e-7 floor shows above the limit the other rows meet; the corrected gradient meets it."""
    for row in gradcheck.check_softmax_ce():
        assert row.error > row.limit, row
        assert row.floor > row.limit, row
        assert row.residual <= row.limit, row


@pytest.mark.parametrize("cls, model_rows", [
    pytest.param(layers.Affine, ["db2", "db3"], id="Affine"),
    pytest.param(layers.Convolution, ["db1"], id="Convolution"),
])
def test_additive_bias_error_fails_model_rows(monkeypatch, cls, model_rows):
    """A constant added to db is not a multiple of the gradient; the corrected comparison keeps it."""
    _add_to_db(monkeypatch, cls, 1e-3)
    assert not _rows_by_grad(LAYER_CHECKS[cls]())["db"].passed
    rows = _rows_by_grad(gradcheck.check_model())
    for grad in model_rows:
        assert not rows[grad].passed, rows[grad]


def test_model_db1_row_sees_ten_times_its_threshold(monkeypatch):
    """db1's true gradient is 0; the row sees an error above limit * scale (the borrowed dW1 scale)."""
    row = _rows_by_grad(gradcheck.check_model())["db1"]
    threshold = row.limit * row.scale
    assert 0 < threshold < 1e-6
    _add_to_db(monkeypatch, layers.Convolution, 10 * threshold)
    shifted = _rows_by_grad(gradcheck.check_model())["db1"]
    assert not shifted.passed, shifted
    assert shifted.residual == pytest.approx(10 * shifted.limit, rel=1e-3)


def test_additive_dx_error_fails_softmax_ce_rows(monkeypatch):
    """The standalone rows correct backward()'s own output, so a constant added to it stays."""
    backward = layers.SoftmaxWithLoss.backward
    monkeypatch.setattr(layers.SoftmaxWithLoss, "backward",
                        lambda self, dout=1: backward(self, dout) + 1e-3)
    for row in gradcheck.check_softmax_ce():
        assert not row.passed, row
    assert not all(row.passed for row in gradcheck.check_model())


@pytest.mark.parametrize("cls", LAYER_CHECKS, ids=_name)
def test_flipped_dx_fails_its_layer_check(monkeypatch, cls):
    _flip_dx(monkeypatch, cls)
    dx_rows = [row for row in LAYER_CHECKS[cls]() if row.grad.startswith("dx")]
    assert dx_rows
    for row in dx_rows:
        assert not row.passed, row
        assert row.checked >= 1.0, row  # -dx against dx: a difference as large as the gradient


@pytest.mark.parametrize("cls", MODEL_DX_LAYERS, ids=_name)
def test_flipped_dx_fails_model_check(monkeypatch, cls):
    _flip_dx(monkeypatch, cls)
    assert not all(row.passed for row in gradcheck.check_model())


@pytest.mark.parametrize("analytic, numerical", [
    pytest.param(np.zeros(0), np.zeros(0), id="empty"),
    pytest.param(np.zeros(4), np.zeros(4), id="all-zero"),
    pytest.param(np.array([1.0, np.nan]), np.ones(2), id="nan"),
    pytest.param(np.ones(2), np.array([1.0, np.inf]), id="inf"),
    pytest.param(np.ones(4), np.ones(5), id="shape"),
    pytest.param(np.ones(4, dtype=np.float32), np.ones(4), id="float32"),
])
def test_comparison_that_checks_nothing_fails(analytic, numerical):
    error, reason = gradcheck.scaled_error(analytic, numerical)
    assert error == math.inf and reason


def test_all_zero_numerical_gradient_fails(monkeypatch):
    """A numerical side that never sees the perturbation must not pass a nonzero gradient."""
    monkeypatch.setattr(gradcheck, "numerical_gradient", lambda f, x: np.zeros_like(x))
    for check in gradcheck.CHECKS:
        rows = [row for row in check() if (row.target, row.grad) not in ZERO_GRADIENT_ROWS]
        assert rows
        for row in rows:
            assert not row.passed, row


def test_kink_crossing_fails_the_row():
    layer = layers.Relu()
    x = np.array([0.5, 5e-5, -0.5])  # the middle element is within h = 1e-4 of the kink at 0
    _, crossings = gradcheck._numerical(lambda _: np.sum(layer.forward(x)), x,
                                        pieces=lambda: (layer.mask,))
    assert crossings == 1  # x - h crosses 0, x + h does not
    row = gradcheck.Row("Relu", "dx", "", x.shape, 0.0, "round_off", crossings=crossings)
    assert not row.passed


def test_main_prints_every_row_and_exits_0(capsys):
    row_count = sum(len(check()) for check in gradcheck.CHECKS)
    assert gradcheck.main() == 0
    assert f"{row_count} rows, 0 failed" in capsys.readouterr().out


def test_main_exits_1_on_a_failing_row(monkeypatch):
    _flip_dx(monkeypatch, layers.Relu)
    assert gradcheck.main() == 1


def test_main_exits_1_on_a_check_without_rows(monkeypatch):
    monkeypatch.setattr(gradcheck, "CHECKS", (lambda: [],))
    assert gradcheck.main() == 1


# --- The seed sweep (main --seeds N) ------------------------------------------------------------

def test_sweep_prints_every_row_and_limit_and_exits_0(capsys):
    assert gradcheck.main(["--seeds", "2"]) == 0
    out = capsys.readouterr().out
    rows = [(row.target, row.grad) for check in gradcheck.CHECKS for row in check()]
    lines = out.splitlines()
    for target, grad in rows:
        assert any(line.startswith(f"{target:<17} {grad:<22} ") for line in lines), (target, grad)
    for name in provisional.GRADCHECK:
        assert any(line.startswith(f"{name:<11} ") and "x " in line for line in lines), name
    assert "§4 rows with a nonzero true gradient: smallest raw error" in out
    assert f"2 seeds, {2 * len(rows)} rows, 0 crossed a kink, 0 failed" in out


def test_sweep_exits_1_on_a_failing_row(monkeypatch, capsys):
    _flip_dx(monkeypatch, layers.Relu)
    assert gradcheck.main(["--seeds", "1"]) == 1
    assert "FAIL seed 0: Relu" in capsys.readouterr().out


def _crossing_check(seed=gradcheck.SEED):
    return [gradcheck.Row("SimpleConvNetBN", "dW1", "", (1,), 1.0, "truncation", scale=1.0,
                          crossings=2)]


def test_sweep_lists_a_kink_crossing_and_leaves_it_out(monkeypatch, capsys):
    """A row that crossed a kink fails the single-seed run; the sweep lists it and passes."""
    monkeypatch.setattr(gradcheck, "CHECKS", (gradcheck.check_relu, _crossing_check))
    assert gradcheck.main() == 1
    capsys.readouterr()
    assert gradcheck.main(["--seeds", "2"]) == 0
    out = capsys.readouterr().out
    assert "seed 1: SimpleConvNetBN dW1, 2 evaluations crossed a kink" in out
    assert "2 seeds, 4 rows, 2 crossed a kink, 0 failed" in out
    assert not any(line.startswith("SimpleConvNetBN") for line in out.splitlines())


def test_sweep_exits_1_on_a_check_without_rows(monkeypatch):
    monkeypatch.setattr(gradcheck, "CHECKS", (lambda seed=0: [],))
    assert gradcheck.main(["--seeds", "1"]) == 1


def test_sweep_needs_at_least_one_seed():
    with pytest.raises(SystemExit):
        gradcheck.main(["--seeds", "0"])


# --- numpy's BLAS on one thread, threadpoolctl as a dev dependency ------------------------------

def _blas_threads():
    return [info["num_threads"] for info in threadpool_info() if info["user_api"] == "blas"]


def test_blas_runs_on_one_thread_inside_a_check_and_the_limit_is_restored(monkeypatch):
    before = _blas_threads()
    assert before, "threadpoolctl finds no BLAS library: nothing would be limited"
    seen = []
    numerical_gradient = gradcheck.numerical_gradient

    def recording(f, x):
        seen.append(_blas_threads())
        return numerical_gradient(f, x)

    monkeypatch.setattr(gradcheck, "numerical_gradient", recording)
    gradcheck.check_affine()
    assert seen and all(threads == [1] * len(before) for threads in seen)
    assert _blas_threads() == before


def test_import_fails_clearly_without_threadpoolctl(monkeypatch):
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)  # makes the import raise ImportError
    monkeypatch.delitem(sys.modules, "ref.gradcheck")
    with pytest.raises(ImportError, match="dev dependency"):
        importlib.import_module("ref.gradcheck")


def test_reference_does_not_import_threadpoolctl():
    code = ("import sys, ref.model, ref.dlfs.functions, ref.dlfs.gradient, ref.dlfs.layers, "
            "ref.dlfs.optimizer, ref.dlfs.util; "
            "print([name for name in sys.modules if name.split('.')[0] == 'threadpoolctl'])")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True,
                            check=True)
    assert result.stdout.strip() == "[]"


# --- Planted errors: a factor 1.001, an omitted term, a wrong axis, an added constant -----------
#
# Each entry plants one error into a backward computation and names the rows that must fail: the
# plain layer rows of that computation and the floor-corrected rows it reaches. A row "reaches" when
# the planted computation lies on its backward path: SoftmaxWithLoss.backward feeds every model
# gradient; Affine, ChannelBatchNorm and Pooling (through col2im) feed the model gradients of their
# own parameters and of every layer before them; Conv1 is the first layer, so its dx leaves the
# model. db1's true gradient is 0 and BatchNorm1's backward keeps every channel's sum of dx at 0, so
# only an error that breaks that sum, or one in Conv1's db itself, reaches the db1 row; a factor on a
# zero gradient leaves it zero.

FACTOR = 1.001
CONSTANT = 1e-3

SOFTMAX_ROWS = {("SoftmaxWithLoss", "dx (integer labels)"), ("SoftmaxWithLoss", "dx (one-hot labels)")}
FLOOR_CORRECTED_TARGETS = {"SoftmaxWithLoss", "SimpleConvNetBN"}


def _model(*keys):
    return {("SimpleConvNetBN", "d" + key) for key in keys}


def _layer(target, *grads):
    return {(target, grad) for grad in grads}


MODEL_NONZERO = _model("W1", "gamma1", "beta1", "W2", "b2", "W3", "b3")


def _after_backward(monkeypatch, cls, edit):
    """Patch cls.backward so that edit(self, dout, dx) runs after it; edit returns the dx handed back."""
    backward = cls.backward

    def patched(self, dout=1):
        return edit(self, dout, backward(self, dout))

    monkeypatch.setattr(cls, "backward", patched)


def _scale_dx(factor):
    return lambda self, dout, dx: factor * dx


def _shift_dx(constant):
    return lambda self, dout, dx: dx + constant


def _scale_attribute(name, factor):
    def edit(self, dout, dx):
        setattr(self, name, factor * getattr(self, name))
        return dx
    return edit


def _shift_attribute(name, constant):
    def edit(self, dout, dx):
        setattr(self, name, getattr(self, name) + constant)
        return dx
    return edit


def _set_db(db_of_dout):
    def edit(self, dout, dx):
        self.db = db_of_dout(self, dout)
        return dx
    return edit


def _bn_backward(change=None):
    """ChannelBatchNorm.__backward of ref/dlfs/layers.py line for line, with one planted change."""

    def backward(self, dout):
        dbeta = dout.sum(axis=0)
        dgamma = np.sum(self.xn * dout, axis=0)
        dxn = self.gamma * dout
        dxc = dxn / self.std
        dstd = -np.sum((dxn * self.xc) / (self.std * self.std), axis=0)
        dvar = 0.5 * dstd / self.std
        if change != "omit the variance path":
            dxc += (2.0 / self.batch_size) * self.xc * dvar
        if change == "mean over the wrong axis":
            dmu = np.sum(dxc, axis=1, keepdims=True)  # per row of (N*H*W, C), not per channel
        else:
            dmu = np.sum(dxc, axis=0)
        dx = dxc if change == "omit the mean path" else dxc - dmu / self.batch_size

        self.dgamma = dgamma
        self.dbeta = dbeta

        return dx

    return backward


def _bn_backward_without_channels_last(self, dout):
    """ChannelBatchNorm.backward with dout reshaped to (N*H*W, C) without moving C last first."""
    N, C, H, W = self.input_shape
    dx = self._ChannelBatchNorm__backward(dout.reshape(-1, C))
    return dx.reshape(N, H, W, C).transpose(0, 3, 1, 2)


def _col2im(skip=None):
    """util.col2im of ref/dlfs/util.py line for line; skip = (y, x) leaves that filter offset out."""

    def col2im(col, input_shape, filter_h, filter_w, stride=1, pad=0):
        N, C, H, W = input_shape
        out_h = (H + 2*pad - filter_h)//stride + 1
        out_w = (W + 2*pad - filter_w)//stride + 1
        col = col.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(0, 3, 4, 5, 1, 2)

        img = np.zeros((N, C, H + 2*pad + stride - 1, W + 2*pad + stride - 1), dtype=col.dtype)
        for y in range(filter_h):
            y_max = y + stride*out_h
            for x in range(filter_w):
                x_max = x + stride*out_w
                if (y, x) == skip:
                    continue
                img[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]

        return img[:, :, pad:H + pad, pad:W + pad]

    return col2im


def _softmax_backward_without_t(self, dout=1):
    """SoftmaxWithLoss.backward with the - onehot(t) term left out: y / B."""
    return self.y / self.t.shape[0]


def _plant_bn(change):
    return lambda mp: mp.setattr(layers.ChannelBatchNorm, "_ChannelBatchNorm__backward", _bn_backward(change))


# (kind, where, plant(monkeypatch), rows that must fail)
PLANTED = [
    pytest.param("factor 1.001", "SoftmaxWithLoss.backward dx",
                 lambda mp: _after_backward(mp, layers.SoftmaxWithLoss, _scale_dx(FACTOR)),
                 SOFTMAX_ROWS | MODEL_NONZERO, id="factor-softmax-dx"),
    pytest.param("factor 1.001", "Affine dW",
                 lambda mp: _after_backward(mp, layers.Affine, _scale_attribute("dW", FACTOR)),
                 _layer("Affine", "dW") | _model("W2", "W3"), id="factor-affine-dW"),
    pytest.param("factor 1.001", "ChannelBatchNorm dgamma",
                 lambda mp: _after_backward(mp, layers.ChannelBatchNorm, _scale_attribute("dgamma", FACTOR)),
                 _layer("ChannelBatchNorm", "dgamma") | _model("gamma1"), id="factor-bn-dgamma"),
    pytest.param("factor 1.001", "ChannelBatchNorm dx",
                 lambda mp: _after_backward(mp, layers.ChannelBatchNorm, _scale_dx(FACTOR)),
                 _layer("ChannelBatchNorm", "dx") | _model("W1"), id="factor-bn-dx"),
    pytest.param("factor 1.001", "Convolution dW",
                 lambda mp: _after_backward(mp, layers.Convolution, _scale_attribute("dW", FACTOR)),
                 _layer("Convolution", "dW") | _model("W1"), id="factor-conv-dW"),
    pytest.param("omitted term", "SoftmaxWithLoss.backward: the - onehot(t) term",
                 lambda mp: mp.setattr(layers.SoftmaxWithLoss, "backward", _softmax_backward_without_t),
                 SOFTMAX_ROWS | MODEL_NONZERO, id="omit-softmax-t"),
    pytest.param("omitted term", "ChannelBatchNorm backward: the variance path",
                 _plant_bn("omit the variance path"),
                 _layer("ChannelBatchNorm", "dx") | _model("W1"), id="omit-bn-variance-path"),
    pytest.param("omitted term", "ChannelBatchNorm backward: the mean path",
                 _plant_bn("omit the mean path"),
                 _layer("ChannelBatchNorm", "dx") | _model("W1", "b1"), id="omit-bn-mean-path"),
    pytest.param("omitted term", "Affine db: the first example of the batch",
                 lambda mp: _after_backward(mp, layers.Affine,
                                            _set_db(lambda self, dout: np.sum(dout[1:], axis=0))),
                 _layer("Affine", "db") | _model("b2", "b3"), id="omit-affine-db-term"),
    pytest.param("omitted term", "col2im: the filter offset (0, 0) not accumulated",
                 lambda mp: mp.setattr(layers, "col2im", _col2im(skip=(0, 0))),
                 _layer("Convolution", "dx") | _layer("Pooling", "dx") | _model("W1", "gamma1", "beta1"),
                 id="omit-col2im-offset"),
    pytest.param("wrong axis", "Convolution db: NCHW dout reshaped to (-1, FN) without moving C last",
                 lambda mp: _after_backward(mp, layers.Convolution, _set_db(
                     lambda self, dout: dout.reshape(-1, self.W.shape[0]).sum(axis=0))),
                 _layer("Convolution", "db") | _model("b1"), id="axis-conv-db"),
    pytest.param("wrong axis", "ChannelBatchNorm backward: dmu summed per row, not per channel",
                 _plant_bn("mean over the wrong axis"),
                 _layer("ChannelBatchNorm", "dx") | _model("W1", "b1"), id="axis-bn-dmu"),
    # db1 is not reached: dx goes back through (N, H, W, C) -> NCHW, so column j of the (N*H*W, C)
    # array, which sums to 0, lands in channel j, and every channel's sum of dx stays 0.
    pytest.param("wrong axis", "ChannelBatchNorm backward: dout grouped without moving C last",
                 lambda mp: mp.setattr(layers.ChannelBatchNorm, "backward",
                                       _bn_backward_without_channels_last),
                 _layer("ChannelBatchNorm", "dx", "dgamma", "dbeta") | _model("W1", "gamma1", "beta1"),
                 id="axis-bn-channels"),
    pytest.param("wrong axis", "Affine db: summed over axis 1 (features), not 0 (batch)",
                 lambda mp: _after_backward(mp, layers.Affine,
                                            _set_db(lambda self, dout: np.sum(dout, axis=1))),
                 _layer("Affine", "db") | _model("b2", "b3"), id="axis-affine-db"),
    pytest.param("added constant", "SoftmaxWithLoss.backward dx",
                 lambda mp: _after_backward(mp, layers.SoftmaxWithLoss, _shift_dx(CONSTANT)),
                 SOFTMAX_ROWS | MODEL_NONZERO, id="constant-softmax-dx"),
    pytest.param("added constant", "ChannelBatchNorm dx",
                 lambda mp: _after_backward(mp, layers.ChannelBatchNorm, _shift_dx(CONSTANT)),
                 _layer("ChannelBatchNorm", "dx") | _model("W1", "b1"), id="constant-bn-dx"),
    pytest.param("added constant", "Affine db",
                 lambda mp: _after_backward(mp, layers.Affine, _shift_attribute("db", CONSTANT)),
                 _layer("Affine", "db") | _model("b2", "b3"), id="constant-affine-db"),
    pytest.param("added constant", "Convolution db",
                 lambda mp: _after_backward(mp, layers.Convolution, _shift_attribute("db", CONSTANT)),
                 _layer("Convolution", "db") | _model("b1"), id="constant-conv-db"),
]
ERROR_KINDS = ("factor 1.001", "omitted term", "wrong axis", "added constant")


def all_rows():
    return [row for check in gradcheck.CHECKS for row in check()]


def test_every_error_kind_is_planted_in_more_than_one_place():
    kinds = [param.values[0] for param in PLANTED]
    assert sorted(set(kinds)) == sorted(ERROR_KINDS)
    for kind in ERROR_KINDS:
        assert kinds.count(kind) >= 2, kind
    for param in PLANTED:  # each reaches a floor-corrected row, not only plain layer rows
        assert {target for target, _ in param.values[3]} & FLOOR_CORRECTED_TARGETS, param.id


@pytest.mark.parametrize("kind, where, plant, must_fail", PLANTED)
def test_planted_error_fails_the_rows_it_reaches(monkeypatch, kind, where, plant, must_fail):
    plant(monkeypatch)
    rows = all_rows()
    failed = {(row.target, row.grad) for row in rows if not row.passed}
    assert must_fail <= failed, f"{kind} in {where}: not failed {sorted(must_fail - failed)}"
    for row in rows:
        if (row.target, row.grad) in must_fail:
            assert row.crossings == 0, row  # failed by its value, not by a kink


def test_planted_copies_equal_the_reference_when_nothing_is_planted():
    """The copies the planted errors are made in give the reference's results bit for bit."""
    rng = np.random.default_rng(1)
    x = 2.0 * rng.standard_normal((2, 3, 6, 6)) + 0.5
    dout = rng.standard_normal(x.shape)
    gamma, beta = rng.uniform(0.5, 1.5, 3), rng.standard_normal(3)
    results = []
    for backward in (layers.ChannelBatchNorm._ChannelBatchNorm__backward, _bn_backward()):
        layer = layers.ChannelBatchNorm(gamma, beta)
        layer._ChannelBatchNorm__backward = backward.__get__(layer)
        layer.forward(x, train_flg=True)
        results.append((layer.backward(dout), layer.dgamma, layer.dbeta))
    for reference, copy in zip(*results):
        assert np.array_equal(reference, copy)

    for shape, filter_h, filter_w, stride, pad in [((2, 3, 8, 8), 5, 5, 1, 0), ((2, 3, 6, 6), 2, 2, 2, 0),
                                                   ((2, 3, 9, 7), 3, 2, 2, 1)]:
        out_h = (shape[2] + 2 * pad - filter_h) // stride + 1
        out_w = (shape[3] + 2 * pad - filter_w) // stride + 1
        col = rng.standard_normal((shape[0] * out_h * out_w, shape[1] * filter_h * filter_w))
        assert np.array_equal(util.col2im(col, shape, filter_h, filter_w, stride, pad),
                              _col2im()(col, shape, filter_h, filter_w, stride, pad))


@pytest.mark.parametrize("delta", [1e-3, 1e-5, 1e-6])
def test_factor_error_shows_in_the_residual_as_its_size(monkeypatch, delta):
    """A backward wrong by a factor 1 + delta leaves a residual of about delta in every row it reaches."""
    _after_backward(monkeypatch, layers.SoftmaxWithLoss, _scale_dx(1 + delta))
    rows = gradcheck.check_softmax_ce() + gradcheck.check_model()
    for row in rows:
        if (row.target, row.grad) in ZERO_GRADIENT_ROWS:
            continue
        assert not row.passed, row
        assert row.residual == pytest.approx(delta, rel=0.01), row


def test_factor_error_below_the_limit_is_not_seen(monkeypatch):
    """The resolution of the floor-corrected rows: a factor 1 + delta with delta below the limit
    (1e-7) minus the clean residual passes. The planted FACTOR 1.001, chosen by the repository owner, is 1e4
    times the limit."""
    delta = 1e-8
    _after_backward(monkeypatch, layers.SoftmaxWithLoss, _scale_dx(1 + delta))
    for row in gradcheck.check_softmax_ce() + gradcheck.check_model():
        if (row.target, row.grad) in ZERO_GRADIENT_ROWS:
            continue
        assert row.passed, row
        assert row.residual == pytest.approx(delta, abs=5e-9), row

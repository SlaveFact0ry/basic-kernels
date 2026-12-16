"""Tests for ref/gradcheck.py (CONTEXT §9 S1): every check passes, and the checker cannot pass a
wrong backward or a comparison that checks nothing (CONTEXT §1.5)."""

import math

import numpy as np
import pytest

from ref import gradcheck
from ref.dlfs import layers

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

"""Tests for ref/crosscheck_torch.py (CONTEXT §9 S1): every check passes, a reference output with one
element changed fails its check, and a comparison that checks nothing fails (CONTEXT §1.5).

torch is a dev dependency: without it the import of ref.crosscheck_torch below raises ImportError,
which pytest reports as a collection error (a failure, not a skip)."""

import importlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ref import crosscheck_torch as cc
from ref.dlfs import layers, optimizer

REPO_ROOT = Path(__file__).resolve().parent.parent

# The quantities each check must compare (a check that silently dropped one would still pass).
QUANTITIES = {
    cc.check_relu: ["out", "dx"],
    cc.check_softmax_ce: ["dx", "loss"],
    cc.check_convolution: ["out", "dx", "dW", "db"],
    cc.check_pooling: ["out", "dx"],
    cc.check_channel_batch_norm: ["out", "dx", "dgamma", "dbeta"],
    cc.check_adam: ["p - p_0", "m", "v"],
}

RETURNED = None  # in LAYER_OUTPUTS: the changed output is the method's return value

# Reference outputs of the layers: (check, quantity, class, method, attribute holding it or RETURNED,
# case). The method runs once per case, in the order of the check's rows; the output of call number
# `case` is changed. Every case is 0 (the first) except the overlapping max pooling windows, the
# only rows with the limit pool_overlap.
LAYER_OUTPUTS = [
    pytest.param(cc.check_relu, "out", layers.Relu, "forward", RETURNED, 0, id="ReLU-out"),
    pytest.param(cc.check_relu, "dx", layers.Relu, "backward", RETURNED, 0, id="ReLU-dx"),
    pytest.param(cc.check_softmax_ce, "dx", layers.SoftmaxWithLoss, "backward", RETURNED, 0,
                 id="softmax+CE-dx"),
    pytest.param(cc.check_convolution, "out", layers.Convolution, "forward", RETURNED, 0, id="conv-out"),
    pytest.param(cc.check_convolution, "dx", layers.Convolution, "backward", RETURNED, 0, id="conv-dx"),
    pytest.param(cc.check_convolution, "dW", layers.Convolution, "backward", "dW", 0, id="conv-dW"),
    pytest.param(cc.check_convolution, "db", layers.Convolution, "backward", "db", 0, id="conv-db"),
    pytest.param(cc.check_pooling, "out", layers.Pooling, "forward", RETURNED, 0, id="maxpool-out"),
    pytest.param(cc.check_pooling, "dx", layers.Pooling, "backward", RETURNED, 0, id="maxpool-dx"),
    pytest.param(cc.check_pooling, "dx", layers.Pooling, "backward", RETURNED,
                 len(cc.POOL_CASES) - 1, id="maxpool-dx-overlapping-windows"),
    pytest.param(cc.check_channel_batch_norm, "out", layers.ChannelBatchNorm, "forward", RETURNED, 0,
                 id="BN-out"),
    pytest.param(cc.check_channel_batch_norm, "dx", layers.ChannelBatchNorm, "backward", RETURNED, 0,
                 id="BN-dx"),
    pytest.param(cc.check_channel_batch_norm, "dgamma", layers.ChannelBatchNorm, "backward", "dgamma", 0,
                 id="BN-dgamma"),
    pytest.param(cc.check_channel_batch_norm, "dbeta", layers.ChannelBatchNorm, "backward", "dbeta", 0,
                 id="BN-dbeta"),
]


def _name(obj):
    return obj.__name__


def _rows(check, quantity):
    return [row for row in check() if row.quantity == quantity]


def _change(array, limit, scale, index=None):
    """Change one element of array in place: by one ulp if limit is 0, else by 10 * limit * scale.

    index defaults to the element of largest magnitude.
    """
    if index is None:
        index = np.unravel_index(np.argmax(np.abs(array)), array.shape)
    if limit == 0:
        array[index] = np.nextafter(array[index], np.inf)
    else:
        array[index] += 10 * limit * scale


def _on_call(monkeypatch, cls, method, edit, call=0):
    """Patch cls.method so that edit(self, result, args, before) runs after call number `call` only.

    before is a copy of the first argument's arrays when it is a dict (Adam.update's params).
    edit returns the result to hand back. Returns the list of calls made so far (one entry each).
    """
    original = getattr(cls, method)
    calls = []

    def patched(self, *args, **kwargs):
        before = None
        if args and isinstance(args[0], dict):
            before = {key: value.copy() for key, value in args[0].items()}
        result = original(self, *args, **kwargs)
        if len(calls) == call:
            result = edit(self, result, args, before)
        calls.append(method)
        return result

    monkeypatch.setattr(cls, method, patched)
    return calls


@pytest.mark.parametrize("check", cc.CHECKS, ids=_name)
def test_check_passes(check):
    rows = check()
    assert rows, "the check compared nothing"
    assert list(dict.fromkeys(row.quantity for row in rows)) == QUANTITIES[check]
    for row in rows:
        assert row.target in cc.ORACLES, row
        assert row.passed, row


def test_the_checks_cover_the_six_targets():
    assert [check().pop().target for check in cc.CHECKS] == list(cc.ORACLES)
    assert len(cc.ORACLES) == 6


def test_book_epsilon_is_the_one_given_to_batch_norm():
    assert 10e-7 == cc.BN_EPS  # ChannelBatchNorm writes 1e-6 as 10e-7 (ref/dlfs/layers.py)


@pytest.mark.parametrize("check, quantity, cls, method, attribute, case", LAYER_OUTPUTS)
def test_one_changed_element_fails_its_check(monkeypatch, check, quantity, cls, method, attribute, case):
    """Change one element of one case's reference output: that row fails, the others pass.

    Exact rows get a one-ulp change; the others a change of 10 times the limit (relative to the
    output's size), which must show as an error of 10 times the limit.
    """
    clean = _rows(check, quantity)
    limit = clean[case].limit

    def edit(self, result, args, before):
        array = result if attribute is RETURNED else getattr(self, attribute)
        _change(array, limit, np.abs(array).max())
        return result

    calls = _on_call(monkeypatch, cls, method, edit, case)
    rows = _rows(check, quantity)
    assert len(calls) == len(rows) == len(clean) > 1  # one call per case, in row order
    assert not rows[case].passed, rows[case]
    if limit == 0:
        assert rows[case].error > 0
    else:
        assert rows[case].error == pytest.approx(10 * limit, rel=0.01)
    for row in rows[:case] + rows[case + 1:]:
        assert row.passed, row


def test_one_changed_loss_fails_the_loss_row(monkeypatch):
    """Shift the first reference loss by 10 times the limit (times the row's scale, 1 + |L_torch|)."""
    clean = _rows(cc.check_softmax_ce, "loss")
    limit, scale = clean[0].limit, clean[0].scale

    def edit(self, result, args, before):
        return result + 10 * limit * scale

    _on_call(monkeypatch, layers.SoftmaxWithLoss, "forward", edit)
    rows = _rows(cc.check_softmax_ce, "loss")
    assert not rows[0].passed, rows[0]
    assert rows[0].error == pytest.approx(10 * limit, rel=0.01)
    for row in rows[1:]:
        assert row.passed, row


def test_loss_difference_is_the_predicted_shift():
    for row in _rows(cc.check_softmax_ce, "loss"):
        assert row.predicted >= 1e-7, row  # mean(log(1 + 1e-7 / y_t)) with y_t <= 1
        assert row.measured == pytest.approx(row.predicted, rel=1e-6), row
        assert row.passed, row


def test_loss_without_the_section_4_shift_fails(monkeypatch):
    """A reference loss without the +1e-7 matches torch's, so it misses the predicted shift."""

    def cross_entropy_without_shift(y, t):
        labels = t.argmax(axis=1) if t.size == y.size else t
        return -np.sum(np.log(y[np.arange(y.shape[0]), labels])) / y.shape[0]

    monkeypatch.setattr(layers, "cross_entropy_error", cross_entropy_without_shift)
    for row in _rows(cc.check_softmax_ce, "loss"):
        assert abs(row.measured) < 1e-12, row
        assert not row.passed, row
        assert row.error == pytest.approx(row.predicted / row.scale, rel=1e-6)
    assert all(row.passed for row in _rows(cc.check_softmax_ce, "dx"))


@pytest.mark.parametrize("quantity", ["p - p_0", "m", "v"])
def test_one_changed_adam_element_fails_its_row(monkeypatch, quantity):
    """After the first update, change one element of W1's p, m or v by 10 times the limit.

    p is compared as p - p_0, so its change is scaled by the step's displacement max|p - p_before|.
    """
    clean = _rows(cc.check_adam, quantity)[0]

    def edit(self, result, args, before):
        params = args[0]
        key = next(iter(params))
        if quantity == "p - p_0":
            displacement = params[key] - before[key]
            index = np.unravel_index(np.argmax(np.abs(displacement)), displacement.shape)
            _change(params[key], clean.limit, np.abs(displacement).max(), index)
        else:
            state = getattr(self, quantity)[key]
            _change(state, clean.limit, np.abs(state).max())
        return result

    _on_call(monkeypatch, optimizer.Adam, "update", edit)
    row = _rows(cc.check_adam, quantity)[0]
    assert not row.passed, row
    assert row.error == pytest.approx(10 * clean.limit, rel=0.01), row
    assert "step 1" in row.note, row


@pytest.mark.parametrize("reference, oracle", [
    pytest.param(np.zeros(0), np.zeros(0), id="empty"),
    pytest.param(np.zeros(4), np.zeros(4), id="all-zero"),
    pytest.param(np.array([1.0, np.nan]), np.ones(2), id="nan"),
    pytest.param(np.ones(2), np.array([1.0, np.inf]), id="inf"),
    pytest.param(np.ones(4), np.ones(5), id="shape"),
    pytest.param(np.ones(4), np.ones(4, dtype=np.float32), id="float32"),
    pytest.param(np.ones(4), None, id="no-torch-value"),
])
def test_comparison_that_checks_nothing_fails(reference, oracle):
    error, reason = cc.scaled_error(reference, oracle)
    assert error == math.inf and reason


def test_torch_result_that_is_not_float64_fails():
    rows = cc._compare("ReLU", "case", {"out": np.ones(3)}, {"out": torch.ones(3, dtype=torch.float32)},
                       {"out": "exact"})
    assert rows[0].error == math.inf and not rows[0].passed


def test_missing_torch_gradient_fails():
    rows = cc._compare("ReLU", "case", {"dx": np.ones(3)}, {"dx": None}, {"dx": "exact"})
    assert rows[0].error == math.inf and not rows[0].passed


@pytest.mark.parametrize("value", [np.ones(3, dtype=np.float32), np.ones(3, dtype=np.int64), [1.0, 2.0]],
                         ids=["float32", "int64", "list"])
def test_tensors_are_made_only_from_float64_arrays(value):
    with pytest.raises(TypeError):
        cc._tensor(value)


def test_tensors_are_float64_on_cpu():
    tensor = cc._tensor(np.ones(3))
    assert tensor.dtype == torch.float64 and tensor.device.type == "cpu"


def test_torch_runs_on_one_thread_inside_a_check_and_the_count_is_restored(monkeypatch):
    threads = torch.get_num_threads()
    seen = []
    relu = cc.F.relu

    def recording_relu(x):
        seen.append(torch.get_num_threads())
        return relu(x)

    monkeypatch.setattr(cc.F, "relu", recording_relu)
    cc.check_relu()
    assert seen and set(seen) == {1}
    assert torch.get_num_threads() == threads


def test_import_fails_clearly_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` raise ImportError
    monkeypatch.delitem(sys.modules, "ref.crosscheck_torch")
    with pytest.raises(ImportError, match="dev dependency"):
        importlib.import_module("ref.crosscheck_torch")


def test_reference_does_not_import_torch():
    code = ("import sys, ref.model, ref.dlfs.functions, ref.dlfs.gradient, ref.dlfs.layers, "
            "ref.dlfs.optimizer, ref.dlfs.util; "
            "print([name for name in sys.modules if name.split('.')[0] == 'torch'])")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True,
                            check=True)
    assert result.stdout.strip() == "[]"


def test_main_prints_the_six_target_table_and_exits_0(capsys):
    row_count = sum(len(check()) for check in cc.CHECKS)
    assert cc.main() == 0
    out = capsys.readouterr().out
    for target, oracle in cc.ORACLES.items():
        assert any(line.startswith(target) and oracle in line and "pass" in line
                   for line in out.splitlines()), target
    assert f"6 targets, {row_count} comparisons, 0 failed" in out


def test_main_exits_1_on_a_failing_row(monkeypatch):
    backward = layers.Relu.backward
    monkeypatch.setattr(layers.Relu, "backward", lambda self, dout: -backward(self, dout))
    assert cc.main() == 1


def test_main_exits_1_on_a_check_without_rows(monkeypatch):
    monkeypatch.setattr(cc, "CHECKS", (lambda: [],))
    assert cc.main() == 1

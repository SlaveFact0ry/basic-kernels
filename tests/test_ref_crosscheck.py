"""Tests for ref/crosscheck_torch.py (CONTEXT §9 S1): every check passes, a reference output with one
element changed fails its check, a model loaded into torch with a wrong layout fails, and a
comparison that checks nothing fails (CONTEXT §1.5).

torch and threadpoolctl are dev dependencies: without them the import of ref.crosscheck_torch below
raises ImportError, which pytest reports as a collection error (a failure, not a skip)."""

import importlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_info

from ref import crosscheck_torch as cc
from ref import provisional
from ref.dlfs import layers, optimizer
from ref.model import SimpleConvNetBN

REPO_ROOT = Path(__file__).resolve().parent.parent

MODEL_GRADIENTS = ["dW1", "db1", "dgamma1", "dbeta1", "dW2", "db2", "dW3", "db3"]

# The quantities each check must compare (a check that silently dropped one would still pass).
QUANTITIES = {
    cc.check_relu: ["out", "dx"],
    cc.check_softmax_ce: ["dx", "loss"],
    cc.check_convolution: ["out", "dx", "dW", "db"],
    cc.check_pooling: ["out", "dx"],
    cc.check_channel_batch_norm: ["out", "dx", "dgamma", "dbeta"],
    cc.check_adam: ["p - p_0", "m", "v"],
    cc.check_model: ["loss"] + MODEL_GRADIENTS,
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


def test_the_checks_cover_the_seven_targets():
    assert [check().pop().target for check in cc.CHECKS] == list(cc.ORACLES)
    assert len(cc.ORACLES) == 7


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


def _blas_threads():
    return [info["num_threads"] for info in threadpool_info() if info["user_api"] == "blas"]


def test_blas_runs_on_one_thread_inside_a_check_and_the_limit_is_restored(monkeypatch):
    before = _blas_threads()
    assert before, "threadpoolctl finds no BLAS library: nothing would be limited"
    seen = []
    conv2d = cc.F.conv2d

    def recording_conv2d(*args, **kwargs):
        seen.append(_blas_threads())
        return conv2d(*args, **kwargs)

    monkeypatch.setattr(cc.F, "conv2d", recording_conv2d)
    cc.check_convolution()
    assert seen and all(threads == [1] * len(before) for threads in seen)
    assert _blas_threads() == before


def test_main_names_the_blas_library_it_limits(capsys):
    cc.main()
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("numpy BLAS: "))
    assert cc.blas_libraries() and all(library in line for library in cc.blas_libraries())
    assert "limited to one thread" in line


@pytest.mark.parametrize("module", ["torch", "threadpoolctl"])
def test_import_fails_clearly_without_a_dev_dependency(monkeypatch, module):
    monkeypatch.setitem(sys.modules, module, None)  # makes `import <module>` raise ImportError
    monkeypatch.delitem(sys.modules, "ref.crosscheck_torch")
    with pytest.raises(ImportError, match="dev dependencies"):
        importlib.import_module("ref.crosscheck_torch")


def test_reference_does_not_import_torch():
    code = ("import sys, ref.model, ref.dlfs.functions, ref.dlfs.gradient, ref.dlfs.layers, "
            "ref.dlfs.optimizer, ref.dlfs.util; "
            "print([name for name in sys.modules if name.split('.')[0] == 'torch'])")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True,
                            check=True)
    assert result.stdout.strip() == "[]"


def test_main_prints_the_target_table_and_exits_0(capsys):
    row_count = sum(len(check()) for check in cc.CHECKS)
    assert cc.main() == 0
    out = capsys.readouterr().out
    for target, oracle in cc.ORACLES.items():
        assert any(line.startswith(target) and oracle in line and "pass" in line
                   for line in out.splitlines()), target
    assert f"{len(cc.ORACLES)} targets, {row_count} comparisons, 0 failed" in out


def test_main_exits_1_on_a_failing_row(monkeypatch):
    backward = layers.Relu.backward
    monkeypatch.setattr(layers.Relu, "backward", lambda self, dout: -backward(self, dout))
    assert cc.main() == 1


def test_main_exits_1_on_a_check_without_rows(monkeypatch):
    monkeypatch.setattr(cc, "CHECKS", (lambda: [],))
    assert cc.main() == 1


# --- The seed sweep (main --seeds N) ------------------------------------------------------------

def test_sweep_prints_every_quantity_and_limit_and_exits_0(capsys):
    assert cc.main(["--seeds", "2"]) == 0
    lines = capsys.readouterr().out.splitlines()
    for check, quantities in QUANTITIES.items():
        target = check().pop().target
        for quantity in quantities:
            assert any(line.startswith(f"{target:<17} {quantity:<7} ") for line in lines), (target, quantity)
    for name in provisional.CROSSCHECK:
        assert any(line.startswith(f"{name:<13} ") for line in lines), name
    gaps = lines[next(i for i, line in enumerate(lines) if line.startswith("Loss rows")):]
    for target in ("softmax+CE", "SimpleConvNetBN"):  # the loss rows' |measured - predicted| / predicted
        assert any(line.startswith(f"{target:<17} ") and "seed" in line for line in gaps), target
    row_count = sum(len(check()) for check in cc.CHECKS)
    assert f"2 seeds, {len(cc.CHECKS)} targets, {2 * row_count} comparisons, 0 failed" in lines


def test_sweep_exits_1_on_a_failing_row(monkeypatch, capsys):
    backward = layers.Relu.backward
    monkeypatch.setattr(layers.Relu, "backward", lambda self, dout: -backward(self, dout))
    assert cc.main(["--seeds", "1"]) == 1
    assert "FAIL seed 0: ReLU" in capsys.readouterr().out


def test_sweep_exits_1_on_a_check_without_rows(monkeypatch):
    monkeypatch.setattr(cc, "CHECKS", (lambda seed=0: [],))
    assert cc.main(["--seeds", "1"]) == 1


def test_sweep_needs_at_least_one_seed():
    with pytest.raises(SystemExit):
        cc.main(["--seeds", "0"])


# --- The model at its default sizes ------------------------------------------------------------

def _model_rows(quantity):
    return _rows(cc.check_model, quantity)


def test_model_check_covers_both_points_and_batches_at_the_default_sizes():
    cases = list(dict.fromkeys(row.case for row in cc.check_model()))
    assert cases == [f"x ({batch},1,28,28), {point}"
                     for point in cc.MODEL_POINTS for batch in cc.MODEL_BATCHES]
    shapes = {key: param.shape for key, param in cc._initialised_model(0).params.items()}
    assert shapes == {"W1": (30, 1, 5, 5), "b1": (30,), "gamma1": (30,), "beta1": (30,),
                      "W2": (4320, 100), "b2": (100,), "W3": (100, 10), "b3": (10,)}


def test_model_points_are_the_initialisation_and_a_generic_point():
    """The first point is the book's initialisation for the seed; the second has gamma1 != 1, beta1 != 0."""
    state = np.random.get_state()
    np.random.seed(5)
    book = SimpleConvNetBN()
    np.random.set_state(state)
    initial = cc._initialised_model(5)
    for key in book.params:
        assert np.array_equal(initial.params[key], book.params[key]), key
    generic = cc._initialised_model(5)
    cc._redraw_generic(generic.params, np.random.default_rng(5))
    assert np.all(generic.params["gamma1"] != 1) and np.all(generic.params["beta1"] != 0)
    assert np.all(generic.params["b2"] != 0) and np.std(generic.params["W1"]) > 0.5


def test_model_check_leaves_numpy_global_random_state_unchanged():
    before = np.random.get_state()
    cc.check_model()
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_model_db1_row_is_judged_against_dw1s_scale():
    """db1's true gradient is 0: the row borrows dW1's scale instead of failing as all-zero."""
    for db1, dW1 in zip(_model_rows("db1"), _model_rows("dW1")):
        assert db1.scale == dW1.scale and db1.passed, db1
        assert "true gradient 0" in db1.note


@pytest.mark.parametrize("quantity", MODEL_GRADIENTS)
def test_one_changed_model_gradient_fails_its_row(monkeypatch, quantity):
    """Change one element of one reference gradient of the first case by 10 times the limit times
    the row's scale (for db1, dW1's scale): that row fails at 10 times the limit, the others pass."""
    key = quantity[1:]
    clean = _model_rows(quantity)[0]

    def edit(self, result, args, before):
        _change(result[key], clean.limit, clean.scale)
        return result

    _on_call(monkeypatch, SimpleConvNetBN, "gradient", edit)
    rows = cc.check_model()
    changed = [row for row in rows if row.quantity == quantity and row.case == clean.case]
    assert len(changed) == 1 and not changed[0].passed, changed
    assert changed[0].error == pytest.approx(10 * clean.limit, rel=0.01), changed[0]
    for row in rows:
        if row is not changed[0]:
            assert row.passed, row


def test_one_changed_model_loss_fails_the_loss_row(monkeypatch):
    clean = _model_rows("loss")[0]

    def edit(self, result, args, before):
        return result + 10 * clean.limit * clean.scale

    _on_call(monkeypatch, SimpleConvNetBN, "loss", edit)  # call 0: the check's own loss() of case 0
    rows = _model_rows("loss")
    assert not rows[0].passed and rows[0].error == pytest.approx(10 * clean.limit, rel=0.01), rows[0]
    for row in rows[1:]:
        assert row.passed, row


def test_model_loss_without_the_section_4_shift_fails(monkeypatch):
    def cross_entropy_without_shift(y, t):
        labels = t.argmax(axis=1) if t.size == y.size else t
        return -np.sum(np.log(y[np.arange(y.shape[0]), labels])) / y.shape[0]

    monkeypatch.setattr(layers, "cross_entropy_error", cross_entropy_without_shift)
    rows = cc.check_model()
    for row in rows:
        if row.quantity == "loss":
            assert not row.passed and abs(row.measured) < 1e-12, row
        else:
            assert row.passed, row  # the gradients never used the 1e-7


TORCH_LAYOUT = cc._torch_layout  # the module's own, before any test patches it


def _untransposed(name):
    """_torch_layout that loads the Affine weight `name` without transposing it: its (in, out)
    memory read as (out, in), the shape F.linear expects."""

    def wrong(key, tensor):
        return tensor.reshape(tensor.shape[::-1]) if key == name else TORCH_LAYOUT(key, tensor)

    return wrong


def _filters_transposed(key, tensor):
    """_torch_layout with W1's filter rows and columns swapped (5x5, so the shape still fits)."""
    return tensor.transpose(2, 3) if key == "W1" else TORCH_LAYOUT(key, tensor)


def _flatten_nhwc(h):
    """Affine1's input flattened in NHWC order instead of the reference's NCHW."""
    return h.permute(0, 2, 3, 1).reshape(h.shape[0], -1)


@pytest.mark.parametrize("name, value", [
    pytest.param("_torch_layout", _untransposed("W2"), id="W2-untransposed"),
    pytest.param("_torch_layout", _untransposed("W3"), id="W3-untransposed"),
    pytest.param("_torch_layout", _filters_transposed, id="W1-filters-transposed"),
    pytest.param("_flatten", _flatten_nhwc, id="flatten-NHWC"),
])
def test_wrong_layout_in_torch_fails_the_model_rows(monkeypatch, name, value):
    """The same weights in a wrong layout make another model: the loss and every gradient row fail
    in every case, except db1, whose true gradient is 0 in either model."""
    monkeypatch.setattr(cc, name, value)
    rows = cc.check_model()
    assert rows
    for row in rows:
        if row.quantity == "db1":
            assert row.passed, row
        else:
            assert not row.passed and math.isfinite(row.error), row

"""Direct tests of tests/compare.py: every reason in the order of the checks, the statistics (max_abs, max_rel
with the float32-tiny floor, worst_index with x / 0 = inf, 0 / 0 = 0 and ties to the first element in C order,
n_over, n_total), the bound's contract, -0.0 against +0.0 under EXACT and EQUAL, and the validation of Refs
and Tol. The values are small arrays written out here, so each expected number can be read off directly."""

import math

import numpy as np
import pytest

from tests.compare import FLOAT32_TINY, CompareResult, Refs, Tol, compare
from tests.tolerances import EQUAL, EXACT, isclose

F32 = np.float32


def _refs(fp32, fp64=None):
    fp32 = np.asarray(fp32, dtype=F32)
    return Refs(fp32=fp32, fp64=fp32.astype(np.float64) if fp64 is None else np.asarray(fp64, dtype=np.float64))


def _a(values):
    return np.asarray(values, dtype=F32)


ABS = Tol(ref="fp32", bound=isclose(0.0, 0.5))  # |a - e| <= 0.5


def test_ok_and_every_statistic():
    """A passing comparison reports its statistics: worst_index is the element closest to its bound; max_abs and
    max_rel are maxima of their own (here max_rel is 0.25 / 1 at another element)."""
    refs = _refs([1.0, -2.0, 4.0])
    result = compare(_a([1.25, -2.0, 4.375]), refs, ABS)
    assert result == CompareResult(ok=True, reason="ok", max_abs=0.375, max_rel=0.25, worst_index=(2,),
                                   worst_actual=4.375, worst_expected=4.0, n_over=0, n_total=3)


def test_tolerance_statistics():
    """Over the bound: n_over counts the elements with |a - e| > bound; equal to the bound passes."""
    refs = _refs([[1.0, 2.0], [3.0, 4.0]])
    result = compare(_a([[1.5, 2.75], [3.0, 1.0]]), refs, ABS)
    assert (result.ok, result.reason, result.n_over, result.n_total) == (False, "tolerance", 2, 4)
    assert (result.max_abs, result.worst_index, result.worst_actual, result.worst_expected) == (3.0, (1, 1), 1.0, 4.0)
    assert result.max_rel == 0.75
    assert compare(_a([[1.5, 2.5], [2.5, 3.5]]), refs, ABS).ok  # every |a - e| is exactly 0.5


def test_max_rel_divides_by_float32_tiny_at_zero():
    """max_rel = max |a - e| / max(|e|, float32 tiny): an error at e = 0 divides by tiny, not by 0."""
    result = compare(_a([1e-3, 2.0]), _refs([0.0, 2.0]), ABS)
    assert result.max_rel == float(F32(1e-3)) / FLOAT32_TINY and FLOAT32_TINY == float(np.finfo(F32).tiny)
    assert compare(_a([0.0, 3.0]), _refs([0.0, 2.0]), ABS).max_rel == 0.5


def test_worst_index_x_over_zero_is_infinite():
    """An element with bound 0 and |a - e| > 0 is the worst, however large the errors elsewhere."""
    refs = _refs([0.0, 100.0])
    result = compare(_a([1e-30, 150.0]), refs, Tol(ref="fp32", bound=isclose(0.1, 0.0)))  # bounds 0 and 10
    assert (result.worst_index, result.n_over, result.max_abs) == ((0,), 2, 50.0)


def test_worst_index_zero_over_zero_is_zero():
    """0 / 0 counts as 0, not NaN: with bound 0 and |a - e| = 0 at the first element, the worst is the element
    with the largest finite ratio (np.argmax would stop at a NaN)."""
    refs = _refs([0.0, 1.0, 1.0])
    result = compare(_a([0.0, 1.25, 1.5]), refs, Tol(ref="fp32", bound=isclose(1.0, 0.0)))  # bounds 0, 1, 1
    assert (result.ok, result.worst_index, result.worst_actual) == (True, (2,), 1.5)


def test_worst_index_ties_go_to_the_first_element_in_c_order():
    """Equal ratios: the first in C order, also when the arrays are stored in Fortran order."""
    expected = np.asfortranarray(np.array([[1.0, 1.0], [1.0, 1.0]], dtype=F32))
    actual = np.asfortranarray(np.array([[1.0, 2.0], [2.0, 1.0]], dtype=F32))
    result = compare(actual, Refs(expected, expected.astype(np.float64)), ABS)
    assert (result.worst_index, result.n_over) == ((0, 1), 2)


def test_bound_gets_the_selected_file_in_float64_and_both_refs():
    """bound(e, refs): e is the file tol.ref selects, raised to float64; refs holds both files' values. Both are
    read-only, and e is compare()'s own copy."""
    refs = _refs([1.0, 2.0], [1.5, 2.5])
    seen = {}

    def bound(e, given):
        seen.update(e=e, refs=given)
        return np.zeros_like(e)

    for ref, values in (("fp32", [1.0, 2.0]), ("fp64", [1.5, 2.5])):
        compare(_a([1.0, 2.0]), refs, Tol(ref=ref, bound=bound))
        assert seen["e"].dtype == np.float64 and seen["e"].tolist() == values
        assert seen["refs"].fp32.tolist() == [1.0, 2.0] and seen["refs"].fp64.tolist() == [1.5, 2.5]
        assert not any(array.flags.writeable for array in (seen["e"], seen["refs"].fp32, seen["refs"].fp64))


def test_differences_are_float64_against_the_fp64_file():
    """|a - e| is computed in float64 from the fp64 file's value, not from that value rounded to float32: with
    e = 1 + 2**-30 (float32(e) = 1) and a = 1, |a - e| = 2**-30 exactly; a bound of exactly 2**-30 passes and
    one of a float64 ulp less fails."""
    refs = Refs(np.array([1.0], dtype=F32), np.array([1 + 2.0**-30]))
    result = compare(_a([1.0]), refs, Tol(ref="fp64", bound=isclose(0.0, 2.0**-30)))
    assert (result.ok, result.max_abs, result.worst_expected) == (True, 2.0**-30, 1 + 2.0**-30)
    result = compare(_a([1.0]), refs, Tol(ref="fp64", bound=isclose(0.0, float(np.nextafter(2.0**-30, 0)))))
    assert (result.reason, result.n_over, result.max_abs) == ("tolerance", 1, 2.0**-30)


def test_the_bound_is_used_in_float64():
    """A bound that float32 would round is used as given: with a = 1 + 2**-23 (one float32 ulp above e = 1),
    a bound of 2**-23 - 2**-60 fails (float32 would round it to 2**-23, which passes); a float32 bound array is
    accepted and raised to float64 exactly."""
    refs = _refs([1.0])
    above = _a([np.nextafter(F32(1), F32(2))])
    assert compare(above, refs, Tol(ref="fp32", bound=isclose(0.0, 2.0**-23 - 2.0**-60))).reason == "tolerance"
    assert compare(above, refs, Tol(ref="fp32", bound=isclose(0.0, 2.0**-23))).ok
    assert compare(above, refs, Tol(ref="fp32", bound=lambda e, given: np.full(e.shape, 2.0**-23, dtype=F32))).ok


def test_the_file_is_selected_by_tol_ref():
    refs = _refs([1.0], [1.000001])
    tight = isclose(0.0, 1e-9)
    assert compare(_a([1.0]), refs, Tol(ref="fp32", bound=tight)).ok
    result = compare(_a([1.0]), refs, Tol(ref="fp64", bound=tight))
    assert (result.reason, result.worst_expected) == ("tolerance", 1.000001)


@pytest.mark.parametrize("returned", [np.zeros(3), np.zeros((2, 1)), np.zeros(1), 0.5, [0.5, 0.5]],
                         ids=["longer", "2-D", "broadcastable", "scalar", "list"])
def test_a_bound_of_the_wrong_shape_is_a_harness_error(returned):
    """bound must return an array of e's shape: anything else raises, it is never broadcast."""
    with pytest.raises(ValueError, match="expected shape"):
        compare(_a([1.0, 2.0]), _refs([1.0, 2.0]), Tol(ref="fp32", bound=lambda e, refs: returned))


@pytest.mark.parametrize("dtype", [bool, np.int64, np.complex128, object])
def test_a_bound_that_is_not_real_floating_is_a_harness_error(dtype):
    """A bound of dtype bool, int, complex or object raises (a complex bound would compare by its real part)."""
    with pytest.raises(ValueError, match="real floating"):
        compare(_a([1.0, 2.0]), _refs([1.0, 2.0]), Tol(ref="fp32", bound=lambda e, refs: np.ones(e.shape, dtype=dtype)))


def test_a_bound_cannot_change_what_compare_judges_by():
    """bound gets a read-only copy of e and read-only views of the refs: writing to them raises; a bound that
    forces its copy writable and zeroes it changes neither the verdict nor the statistics, nor the refs."""
    refs = _refs([1.0, 2.0, 4.0])
    actual = _a([1.25, 2.0, 5.0])

    def writes(e, given):
        e *= 0
        return np.full(e.shape, 0.5)

    def writes_refs(e, given):
        given.fp32[0] = 99
        return np.full(e.shape, 0.5)

    def forced(e, given):
        e.flags.writeable = True  # possible: the copy owns its memory
        e[:] = 0
        return np.full(e.shape, 0.5)

    for bound in (writes, writes_refs):
        with pytest.raises(ValueError, match="read-only"):
            compare(actual, refs, Tol(ref="fp32", bound=bound))
    assert compare(actual, refs, Tol(ref="fp32", bound=forced)) == compare(actual, refs, ABS)
    assert refs.fp32.tolist() == [1.0, 2.0, 4.0] and refs.fp64.tolist() == [1.0, 2.0, 4.0]


@pytest.mark.parametrize("value", [np.nan, np.inf, -1e-30])
def test_a_bound_that_is_not_finite_and_nonnegative_is_a_harness_error(value):
    """An infinite bound would pass anything, a NaN or a negative one fail everything: both raise."""
    with pytest.raises(ValueError, match="not finite and >= 0"):
        compare(_a([1.0, 2.0]), _refs([1.0, 2.0]), Tol(ref="fp32", bound=lambda e, refs: np.array([0.5, value])))


def test_negative_zero_against_positive_zero():
    """-0.0 against +0.0: a different bit pattern (EXACT fails, "bitwise"), the same value (EQUAL passes)."""
    refs = _refs([1.0, 0.0, 2.0])
    actual = _a([1.0, -0.0, 2.0])
    exact = compare(actual, refs, EXACT)
    assert (exact.ok, exact.reason, exact.n_over, exact.worst_index, exact.max_abs) == (False, "bitwise", 1, (1,), 0.0)
    equal = compare(actual, refs, EQUAL)
    assert (equal.ok, equal.reason, equal.n_over) == (True, "ok", 0)
    assert compare(_a([1.0, 0.0, 2.0]), _refs([1.0, -0.0, 2.0]), EXACT).reason == "bitwise"


def test_bitwise_statistics():
    """EXACT: n_over counts the elements whose bits differ, worst_index is the first of them (the first element
    when none differs)."""
    refs = _refs([1.0, 2.0, 3.0, 4.0])
    one_ulp = np.nextafter(F32(2.0), F32(np.inf))
    result = compare(_a([1.0, one_ulp, 3.0, 5.0]), refs, EXACT)
    assert (result.reason, result.n_over, result.worst_index, result.worst_actual) == ("bitwise", 2, (1,), one_ulp)
    assert result.max_abs == 1.0
    same = compare(refs.fp32.copy(), refs, EXACT)
    assert (same.ok, same.n_over, same.worst_index, same.max_abs) == (True, 0, (0,), 0.0)


def test_a_float64_actual_is_rejected_as_dtype():
    """Even when it equals the expected values exactly; so is any other dtype."""
    refs = _refs([1.0, 2.0])
    for dtype in (np.float64, np.float16, np.int32):
        result = compare(np.array([1.0, 2.0], dtype=dtype), refs, ABS)
        assert (result.ok, result.reason) == (False, "dtype"), dtype
    with pytest.raises(TypeError):
        compare([1.0, 2.0], refs, ABS)


@pytest.mark.parametrize("shape", [(3,), (1,), (2, 1), (1, 2), (2, 2), ()])
def test_shape_must_match_exactly(shape):
    """Against an expected output of shape (2,): no broadcasting, no reshaping."""
    result = compare(np.ones(shape, dtype=F32), _refs([1.0, 1.0]), ABS)
    assert (result.ok, result.reason) == (False, "shape")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_nonfinite_actual_fails_with_its_statistics(value):
    """NaN or Inf in actual: "nonfinite_actual" under any Tol; it counts as |a - e| = inf, so it is the worst
    element (the first such in C order) and is over the bound."""
    refs = _refs([1.0, 2.0, 3.0])
    for tol in (ABS, EQUAL, EXACT, Tol(ref="fp32", bound=isclose(1e6, 1e6))):
        result = compare(_a([1.0, value, value]), refs, tol)
        assert (result.ok, result.reason, result.worst_index, result.n_over) == (False, "nonfinite_actual", (1,), 2)
        assert result.max_abs == math.inf and result.max_rel == math.inf
        assert result.worst_expected == 2.0 and (math.isnan(result.worst_actual) or result.worst_actual == value)


def _uncomputed(result, reason, n_total):
    assert (result.ok, result.reason, result.worst_index, result.n_over, result.n_total) == (False, reason, (), 0,
                                                                                             n_total)
    assert all(math.isnan(v) for v in (result.max_abs, result.max_rel, result.worst_actual, result.worst_expected))


def test_the_checks_come_in_the_stated_order():
    """shape, then dtype, then a non-finite expected output, then a non-finite actual, then bitwise or tolerance:
    each case below fails every later check as well, and reports only the first."""
    good = _refs([1.0, 2.0])
    bad = _refs([1.0, np.nan], [1.0, np.inf])
    _uncomputed(compare(np.array([np.nan, 5.0, 7.0]), bad, ABS), "shape", 2)          # also float64, NaN
    _uncomputed(compare(np.array([np.nan, 5.0]), bad, ABS), "dtype", 2)               # also NaN, non-finite e
    for tol in (ABS, EXACT, Tol(ref="fp64", bound=isclose(0.0, 1.0))):
        _uncomputed(compare(_a([np.nan, 5.0]), bad, tol), "nonfinite_expected", 2)    # also NaN in actual
    assert compare(_a([np.inf, 5.0]), good, ABS).reason == "nonfinite_actual"         # also over tolerance
    assert compare(_a([np.inf, 5.0]), good, EXACT).reason == "nonfinite_actual"       # also different bits
    assert compare(_a([1.0, 5.0]), good, EXACT).reason == "bitwise"
    assert compare(_a([1.0, 5.0]), good, ABS).reason == "tolerance"


def test_only_the_selected_file_must_be_finite():
    """A NaN in the file tol.ref does not select is not this comparison's concern."""
    refs = _refs([1.0, 2.0], [1.0, np.nan])
    assert compare(_a([1.0, 2.0]), refs, ABS).ok
    assert compare(_a([1.0, 2.0]), refs, Tol(ref="fp64", bound=isclose(0.0, 0.5))).reason == "nonfinite_expected"


def test_zero_dimensional_outputs():
    """A 0-d output is compared like any other (one element, worst_index ()); isclose returns an ndarray for a
    0-d e, not a NumPy scalar, which compare() would refuse as a bound."""
    refs = Refs(np.array(2.0, dtype=F32), np.array(2.0))
    bound = isclose(0.25, 0.5)(refs.fp64, refs)
    assert type(bound) is np.ndarray and bound.shape == () and float(bound) == 1.0
    result = compare(np.array(2.75, dtype=F32), refs, Tol(ref="fp32", bound=isclose(0.25, 0.5)))
    assert (result.ok, result.worst_index, result.max_abs, result.n_total) == (True, (), 0.75, 1)
    result = compare(np.array(3.5, dtype=F32), refs, Tol(ref="fp64", bound=isclose(0.25, 0.5)))
    assert (result.reason, result.worst_index, result.worst_actual, result.n_over) == ("tolerance", (), 3.5, 1)
    assert compare(np.array(2.0, dtype=F32), refs, EXACT).ok and compare(np.array(2.0, dtype=F32), refs, EQUAL).ok
    assert compare(np.array([2.0], dtype=F32), refs, EXACT).reason == "shape"


def test_empty_arrays_are_a_harness_error():
    """An expected output without elements has nothing to compare: Refs raises (contract: a harness error, not a
    reason), so no comparison of empty arrays can pass; an empty actual against a non-empty output is "shape"."""
    with pytest.raises(ValueError, match="no elements"):
        Refs(np.zeros(0, dtype=F32), np.zeros(0))
    with pytest.raises(ValueError, match="no elements"):
        Refs(np.zeros((3, 0), dtype=F32), np.zeros((3, 0)))
    assert compare(np.zeros(0, dtype=F32), _refs([1.0]), EXACT).reason == "shape"


@pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning")
def test_array_subclasses_are_refused():
    """actual and both refs must be numpy.ndarray exactly: a masked array could hide a wrong element (here one
    that EXACT would reject), a matrix changes the shape and the arithmetic."""
    refs = _refs([1.0, 2.0, 3.0])
    masked = np.ma.masked_array(_a([1.0, 99.0, 3.0]), mask=[False, True, False])
    for actual in (masked, np.asmatrix(_a([1.0, 2.0, 3.0]))):
        with pytest.raises(TypeError, match="numpy.ndarray exactly"):
            compare(actual, refs, EXACT)
    ones = np.ones(3, dtype=F32)
    for fp32, fp64 in ((np.ma.masked_array(ones), ones.astype(np.float64)),
                       (ones, np.ma.masked_array(ones.astype(np.float64))),
                       (np.asmatrix(ones), np.asmatrix(ones.astype(np.float64)))):
        with pytest.raises(TypeError, match="numpy.ndarray exactly"):
            Refs(fp32, fp64)


def test_refs_and_tol_are_validated():
    """Refs: a float32 and a float64 array of one shape; Tol: ref fp32 or fp64, and bitwise only on fp32."""
    ones = np.ones(2, dtype=F32)
    with pytest.raises(ValueError, match="fp32"):
        Refs(ones.astype(np.float64), ones.astype(np.float64))
    with pytest.raises(ValueError, match="fp64"):
        Refs(ones, ones)
    with pytest.raises(ValueError, match="shape"):
        Refs(ones, np.ones(3))
    with pytest.raises(ValueError, match="ref"):
        Tol(ref="fp16", bound=isclose(0.0, 0.0))
    with pytest.raises(ValueError, match="bitwise"):
        Tol(ref="fp64", bound=None)

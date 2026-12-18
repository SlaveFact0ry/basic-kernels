"""Wrong answers that compare() must reject (CONTEXT §8).

For every output of every case in cases/ (tests/case_files.py), five corruptions of its fp32 expected output,
each judged with the entry for that output of every distinct table of PROVISIONAL (tests/tolerances.py: tables()
gives each table object once, with the keys that name it; the entry is looked up under its first key and the
parameter id names them all) and with EXACT:

- element: one element moved up by 10 times its bound; by 1 ulp (np.nextafter) under EXACT or where the
  bound is 0 (EQUAL, or an atol of 0 at e = 0);
- transpose: the flat output viewed as p x q (p != q, p, q > 1), transposed and given back its shape; the
  view is (n0, size / n0) with n0 the first dimension when both sides exceed 1 and differ, else (p, size / p)
  with p the smallest divisor above 1 that differs from size / p (transpose_view);
- roll: shifted by one element in C order (np.roll);
- nan: one element NaN;
- zeros: every element 0.

The corrupted element (element, nan) is the middle one in C order, flat index size // 2.

Each test first asserts the premises that make it non-vacuous: the uncorrupted fp32 output passes the entry
(also the BatchNorm entries, judged against the fp64 file) and the corruption changes some value. Then compare()
must fail with the corruption's reason: "nonfinite_actual" for nan; otherwise "bitwise" under EXACT and
"tolerance" under a table entry (so zeros fails as "tolerance" under every table entry and as "bitwise" under
EXACT). For element and nan the corrupted element must also be the only one over the bound and the worst.

A corruption that cannot be built is not parametrised (decided by the repository owner): NOT_APPLICABLE names
each such (op, output, corruption) with the reason (one-element outputs, outputs without a non-square view),
and a test asserts that it lists exactly those. The tests collected are therefore (case outputs x 5 - not
applicable) x (distinct PROVISIONAL tables + 1), with the case outputs of the spec at the dump's batch sizes.
test_every_key_is_judged_through_its_table holds that every key of PROVISIONAL is among the keys of the table it
names, so that a key with a table of its own (Tenstorrent's) gets these tests by itself. Without
cases, or with any case missing or extra (tests/case_files.py, dump_problems), a test here fails (CONTEXT §1.5).
"""

import math

import numpy as np
import pytest

from tests import case_files
from tests.compare import Refs, Tol, compare
from tests.tolerances import EXACT, PROVISIONAL, isclose, lookup, table_id, tables

F32 = np.float32
CORRUPTIONS = ("element", "transpose", "roll", "nan", "zeros")
ENTRIES = [(table_id(keys), keys[0]) for keys, _ in tables()] + [("EXACT", None)]  # one per table, and EXACT

# Corruptions that cannot be built, per (op, output, corruption), with the reason (module docstring). The
# combinations listed are not parametrised; test_not_applicable_lists_exactly_what_cannot_be_built pins the list.
NOT_APPLICABLE = {
    ("op02_softmax_ce", "loss", "transpose"): "shape (1,): one element has no p x q view with p, q > 1",
    ("op02_softmax_ce", "loss", "roll"): "shape (1,): rolling one element by one gives the same array",
}

CASES = case_files.dumped_cases()


def transpose_view(shape):
    """(p, q) with p * q = size, p != q and p, q > 1 (module docstring), or None if there is none."""
    size = math.prod(shape)
    if len(shape) > 1 and shape[0] > 1 and size // shape[0] > 1 and shape[0] != size // shape[0]:
        return shape[0], size // shape[0]
    return next(((p, size // p) for p in range(2, size) if size % p == 0 and p != size // p), None)


def buildable(shape, corruption):
    if corruption == "transpose":
        return transpose_view(shape) is not None
    if corruption == "roll":
        return math.prod(shape) > 1
    return True


def corrupt(original, corruption, refs, tol):
    """The corrupted copy of original (the fp32 expected output) for tol, and the corrupted element's index."""
    flat = original.ravel().copy()
    middle = flat.size // 2
    if corruption == "element":
        bound = 0.0
        if tol.bound is not None:
            bound = float(tol.bound(getattr(refs, tol.ref).astype(np.float64), refs).ravel()[middle])
        if bound == 0:
            flat[middle] = np.nextafter(flat[middle], F32(np.inf))
        else:
            flat[middle] = F32(float(flat[middle]) + 10 * bound)
    elif corruption == "transpose":
        p, q = transpose_view(original.shape)
        flat = flat.reshape(p, q).T.ravel()
    elif corruption == "roll":
        flat = np.roll(flat, 1)
    elif corruption == "nan":
        flat[middle] = np.nan
    elif corruption == "zeros":
        flat = np.zeros_like(flat)
    else:
        raise ValueError(corruption)
    return flat.reshape(original.shape), tuple(int(i) for i in np.unravel_index(middle, original.shape))


def _params():
    params = []
    for case in CASES:
        for output in case.outputs:
            for corruption in CORRUPTIONS:
                if (case.op, output, corruption) in NOT_APPLICABLE:
                    continue
                for entry, key in ENTRIES:
                    params.append(pytest.param(case, output, corruption, key,
                                               id=f"{case.op}/{case.name}/{output}/{corruption}/{entry}"))
    return params or [pytest.param(None, None, None, None, id="no-cases")]


PARAMS = _params()


@pytest.mark.parametrize("case, output, corruption, key", PARAMS)
def test_corrupted_output_fails(case, output, corruption, key):
    if case is None:
        pytest.fail(case_files.missing_message())
    tol = EXACT if key is None else lookup(*key, case.op, output)
    refs = case_files.refs(case, output)
    original = refs.fp32
    before = compare(original, refs, tol)
    assert before.ok, f"premise: the uncorrupted fp32 output passes {tol}: {before}"
    corrupted, index = corrupt(original, corruption, refs, tol)
    assert corrupted.dtype == np.float32 and corrupted.shape == original.shape
    assert not np.array_equal(corrupted, original), "premise: the corruption changes some value"
    result = compare(corrupted, refs, tol)
    reason = "nonfinite_actual" if corruption == "nan" else "bitwise" if tol.bound is None else "tolerance"
    assert (result.ok, result.reason) == (False, reason), result
    if corruption in ("element", "nan"):
        assert (result.n_over, result.worst_index) == (1, index), result


def test_the_cases_are_the_whole_dump():
    """The cases directory holds exactly the dump of ref/case_spec.py at the dump's batch sizes: no case missing,
    none extra, every manifest naming the spec's interface and exactly the files present
    (tests/case_files.py, dump_problems). Without it, the tests above would shrink silently."""
    assert CASES, case_files.missing_message()
    problems = case_files.dump_problems()
    assert not problems, "\n".join(problems)


def test_the_corruptions_are_the_five_of_context_8():
    """CONTEXT §8's five, in this order: losing one would also lower the count formula below with it."""
    assert CORRUPTIONS == ("element", "transpose", "roll", "nan", "zeros")


def test_not_applicable_lists_exactly_what_cannot_be_built():
    """Every (op, output, corruption) of NOT_APPLICABLE cannot be built for any case of the op, and every
    combination that cannot be built is listed: nothing else is left out."""
    assert CASES, case_files.missing_message()
    impossible = {(case.op, output, corruption) for case in CASES for output in case.outputs
                  for corruption in CORRUPTIONS
                  if not buildable(case.manifest["expected"][output]["shape"], corruption)}
    assert impossible == set(NOT_APPLICABLE)
    for case in CASES:
        for output in case.outputs:
            for corruption in CORRUPTIONS:
                if (case.op, output, corruption) in NOT_APPLICABLE:
                    assert not buildable(case.manifest["expected"][output]["shape"], corruption)


def test_every_key_is_judged_through_its_table():
    """Every key of PROVISIONAL is among the keys of exactly one entry above, and that entry's table is the one the
    key names: no key escapes the tests, whichever table it names. tables() keeps a table of its own (even one
    with FP32's values copied) apart from FP32."""
    for key, table in PROVISIONAL.items():
        holding = [keys for keys, known in tables() if key in keys]
        assert len(holding) == 1 and PROVISIONAL[holding[0][0]] is table, key
    assert {table_id(keys) for keys, _ in tables()} == {entry for entry, key in ENTRIES if key is not None}
    fp32 = PROVISIONAL[("fake", "fp32", "det")]
    fabricated = {("fake", "fp32", "det"): fp32, ("tt", "bf16", "det"): dict(fp32), ("vk", "fp32", "det"): fp32}
    assert [(keys, table is fp32) for keys, table in tables(fabricated)] == [
        ((("fake", "fp32", "det"), ("vk", "fp32", "det")), True), ((("tt", "bf16", "det"),), False)]


def test_the_tenstorrent_tables_are_judged_by_themselves():
    """The Tenstorrent keys' tables, TT_FP32 (FP32's values in a table of its own) and TT_BF16, are entries of their
    own: every corruption of every case output is judged under each, with the parameter id naming its key alone."""
    assert ("tt/fp32/det", ("tt", "fp32", "det")) in ENTRIES and ("tt/bf16/det", ("tt", "bf16", "det")) in ENTRIES
    for entry in ("tt/fp32/det", "tt/bf16/det"):
        assert sum(param.id.endswith(f"/{entry}") for param in PARAMS) == len(PARAMS) // len(ENTRIES), entry


def test_parameter_count_follows_the_formula():
    """(case outputs x 5 - not applicable combinations) x (distinct PROVISIONAL tables + 1), the outputs counted
    from the spec's cases at the dump's batch sizes, so that a case missing from the directory lowers the count of
    parameters and not the formula."""
    assert CASES, case_files.missing_message()
    outputs = [(op, output) for (op, _), case in case_files.spec_cases().items() for output in case.expected]
    left_out = sum((op, output, corruption) in NOT_APPLICABLE for op, output in outputs for corruption in CORRUPTIONS)
    assert len(PARAMS) == (len(outputs) * len(CORRUPTIONS) - left_out) * (len(tables()) + 1)


def test_transpose_view():
    assert transpose_view((4320, 100)) == (4320, 100)
    assert transpose_view((25, 30)) == (25, 30)
    assert transpose_view((100, 30, 24, 24)) == (100, 17280)
    assert transpose_view((100, 100)) == (2, 5000)  # square: the smallest non-square view
    assert transpose_view((30,)) == (2, 15)
    assert transpose_view((1, 6)) == (2, 3)
    for shape in ((1,), (4,), (7,), (1, 1), (9,)):
        assert transpose_view(shape) is None, shape


def test_corruptions_on_a_small_array():
    """Each corruption, written out on a 2 x 3 array (element: 10 x the bound, 1 ulp under EXACT or a bound 0)."""
    original = np.arange(1, 7, dtype=F32).reshape(2, 3)
    refs = Refs(original, original.astype(np.float64))
    corrupted, index = corrupt(original, "element", refs, Tol(ref="fp32", bound=isclose(0.25, 0.5)))
    assert index == (1, 0) and corrupted[1, 0] == 4 + 10 * (0.5 + 0.25 * 4)
    corrupted, _ = corrupt(original, "element", refs, Tol(ref="fp32", bound=isclose(0.0, 0.0)))
    assert corrupted[1, 0] == np.nextafter(F32(4), F32(np.inf))
    expected = {
        "transpose": [[1, 4, 2], [5, 3, 6]],
        "roll": [[6, 1, 2], [3, 4, 5]],
        "zeros": [[0, 0, 0], [0, 0, 0]],
    }
    for corruption, values in expected.items():
        corrupted, _ = corrupt(original, corruption, refs, EXACT)
        assert corrupted.tolist() == values, corruption
    corrupted, index = corrupt(original, "element", refs, EXACT)
    assert index == (1, 0) and corrupted[1, 0] == np.nextafter(F32(4), F32(np.inf))
    corrupted, index = corrupt(original, "nan", refs, EXACT)
    assert index == (1, 0) and np.isnan(corrupted[1, 0]) and np.isnan(corrupted).sum() == 1

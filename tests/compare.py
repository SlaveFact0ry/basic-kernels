"""Comparison of one output of a kernel with its expected output (CONTEXT §8).

compare(actual, refs, tol) holds no tolerance values and no form of tolerance: tol.ref selects the expected
file (the fp32 or the fp64 run of the reference) and tol.bound gives the allowed |a - e| of every element.
tests/tolerances.py builds every Tol, so the form and the values change there alone (CONTEXT §1.2 for the
values; the repository owner decided to keep the form with them, since it can decide a verdict as much as they do).

The checks, in this order; the first that fails is the reason:

1. "shape": actual.shape is the expected output's shape exactly (no broadcasting);
2. "dtype": actual is float32;
3. "nonfinite_expected": the expected output has a NaN or an Inf (a harness bug, not the kernel's);
4. "nonfinite_actual": actual has a NaN or an Inf;
5. bound None: "bitwise" unless every element has the expected's bit pattern (so -0.0 differs from +0.0);
   otherwise "tolerance" unless |a - e| <= bound at every element.

Arithmetic: a and e are raised to float64 (exactly), |a - e| is computed in float64, and the bound is the
float64 array bound(e, refs) returns; nothing is rounded to float32 first. bound gets a read-only copy of e
(float64) and read-only views of both references: an accidental write raises. That is a guard against mistakes,
not a seal (a bound can re-enable writing, e.g. through .base, and so change the caller's reference arrays); the
verdict and the statistics come from compare()'s own float64 copies, which no bound receives.

Harness errors raise instead of giving a reason, so that none can be read as a pass: actual, Refs.fp32 or
Refs.fp64 not exactly a numpy.ndarray (a subclass such as a masked array or a matrix could hide or reshape
elements; TypeError); Refs with the wrong dtypes, different shapes, or no elements (nothing to compare);
a bitwise Tol on the fp64 file; a bound that is not a numpy.ndarray of e's shape with a real floating dtype
and finite values >= 0 (ValueError).

The statistics, once the first three checks pass (in float64; an element of a that is NaN or Inf counts as
|a - e| = inf):

- max_abs = max |a - e|; max_rel = max |a - e| / max(|e|, float32 tiny);
- worst_index: the argmax of |a - e| / bound, with x / 0 = inf and 0 / 0 = 0, ties to the first element in
  C order (bitwise: the first element whose bits differ, else the first element); worst_actual and
  worst_expected are a and e there;
- n_over: the elements over the bound (bitwise: whose bits differ); n_total: all elements.

When one of the first three checks fails they are not computed: max_abs, max_rel, worst_actual and
worst_expected are NaN, worst_index is (), n_over is 0 and n_total is the expected output's size.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

FLOAT32_TINY = float(np.finfo(np.float32).tiny)  # the smallest normal float32, max_rel's floor


def _exact_ndarray(value, what):
    if type(value) is not np.ndarray:
        raise TypeError(f"{what} must be a numpy.ndarray exactly (not a subclass such as a masked array or a "
                        f"matrix, nor a list), got {type(value).__name__}")


def _read_only(array):
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class Refs:
    """The two expected outputs of one output name: the reference run in float32 and in float64."""

    fp32: np.ndarray
    fp64: np.ndarray

    def __post_init__(self):
        for name, dtype in (("fp32", np.float32), ("fp64", np.float64)):
            value = getattr(self, name)
            _exact_ndarray(value, f"Refs.{name}")
            if value.dtype != dtype:
                raise ValueError(f"Refs.{name} must be a {np.dtype(dtype)} array, got {value.dtype}")
        if self.fp32.shape != self.fp64.shape:
            raise ValueError(f"Refs: fp32 shape {self.fp32.shape} differs from fp64 shape {self.fp64.shape}")
        if self.fp32.size == 0:
            raise ValueError(f"Refs: the expected output has no elements (shape {self.fp32.shape}): nothing to "
                             "compare, a harness error")


Bound = Callable[[np.ndarray, Refs], np.ndarray]  # (selected expected, both refs) -> allowed |a - e| per element


@dataclass(frozen=True)
class Tol:
    """Which expected file to compare against, and the allowed |a - e| (None: bitwise equality)."""

    ref: Literal["fp32", "fp64"]
    bound: Bound | None

    def __post_init__(self):
        if self.ref not in ("fp32", "fp64"):
            raise ValueError(f"Tol.ref must be 'fp32' or 'fp64', got {self.ref!r}")
        if self.bound is None and self.ref != "fp32":
            raise ValueError("a bitwise Tol (bound None) compares with the fp32 file: ref must be 'fp32'")


Reason = Literal["ok", "shape", "dtype", "nonfinite_expected", "nonfinite_actual", "bitwise", "tolerance"]


@dataclass(frozen=True)
class CompareResult:
    ok: bool
    reason: Reason
    max_abs: float
    max_rel: float                # |a - e| / max(|e|, float32 tiny)
    worst_index: tuple[int, ...]  # argmax of |a - e| / bound (x/0 = inf, 0/0 = 0, ties -> first in C order)
    worst_actual: float
    worst_expected: float
    n_over: int
    n_total: int


def _not_compared(reason, n_total):
    nan = float("nan")
    return CompareResult(False, reason, nan, nan, (), nan, nan, 0, n_total)


def _bound(tol, e, refs):
    """tol.bound's array for e (float64), checked, in float64; the bound sees read-only copies and views only."""
    bound = tol.bound(_read_only(e.copy()), Refs(_read_only(refs.fp32.view()), _read_only(refs.fp64.view())))
    if type(bound) is not np.ndarray or bound.shape != e.shape:
        raise ValueError(f"{tol.bound!r} returned {type(bound).__name__} {getattr(bound, 'shape', '')}, expected "
                         f"shape {e.shape} (a numpy.ndarray)")
    if not np.issubdtype(bound.dtype, np.floating):
        raise ValueError(f"{tol.bound!r} returned dtype {bound.dtype}: a bound must be a real floating array")
    bound = bound.astype(np.float64)
    if not (np.isfinite(bound).all() and (bound >= 0).all()):
        raise ValueError(f"{tol.bound!r} returned a bound that is not finite and >= 0 everywhere")
    return bound


def compare(actual: np.ndarray, refs: Refs, tol: Tol) -> CompareResult:
    """Judge actual against the expected output tol.ref selects, by tol.bound (module docstring)."""
    _exact_ndarray(actual, "actual")
    expected = refs.fp32 if tol.ref == "fp32" else refs.fp64
    if actual.shape != expected.shape:
        return _not_compared("shape", expected.size)
    if actual.dtype != np.float32:
        return _not_compared("dtype", expected.size)
    if not np.isfinite(expected).all():
        return _not_compared("nonfinite_expected", expected.size)

    a = actual.astype(np.float64)
    e = expected.astype(np.float64)
    finite = np.isfinite(a)
    diff = np.where(finite, np.abs(a - e), np.inf)
    if tol.bound is None:
        over = actual.view(np.uint32) != expected.view(np.uint32)
        ratio = np.where(over, np.inf, 0.0)
    else:
        bound = _bound(tol, e, refs)
        over = diff > bound
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(diff == 0, 0.0, diff / bound)
    worst = tuple(int(i) for i in np.unravel_index(int(np.argmax(ratio)), ratio.shape))
    if not finite.all():
        reason = "nonfinite_actual"
    elif over.any():
        reason = "tolerance" if tol.bound is not None else "bitwise"
    else:
        reason = "ok"
    return CompareResult(
        ok=reason == "ok",
        reason=reason,
        max_abs=float(diff.max()),
        max_rel=float((diff / np.maximum(np.abs(e), FLOAT32_TINY)).max()),
        worst_index=worst,
        worst_actual=float(a[worst]),
        worst_expected=float(e[worst]),
        n_over=int(over.sum()),
        n_total=int(expected.size),
    )

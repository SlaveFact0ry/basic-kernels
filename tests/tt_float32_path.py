"""The written cases and the arithmetic models of the float32 path tests (tests/test_tt_device.py): bk_tt's check
variants fp32_<operation>_<registers> (backends/tt/checks/iteration_variants.cpp, fp32_path; their compute kernel
checks/device/fp32_sfpu.cpp) compute y = x, x + y, x * y or x * a on Float32 tiles through the SFPU, registered on
op00_saxpy (inputs x and y, y in place, the float32 param a).

The cases (op00_saxpy's form, fixed seeds, in groups of 1024 elements, a tile each):
- PATH (seed 2027, a = 1.2345678 as float32, 12 tiles): significands that use all 24 bits (the low 8 and the low 16
  bits not zero) over exponents -40..40 of both signs; pairs of close exponents; pairs whose sum or product is exact
  (x + x, x - x, x * 2^k); values next to powers of two; subnormals with subnormals or the smallest normals; values
  next to the largest finite one; 4096 random bit patterns (no NaN, no infinity); bfloat16 values (the low 16 bits
  zero) as a control; the 8 x 8 pairs of 0, -0, +-inf, two NaNs, +-1.
- EDGES (seed 2028, a = 1.5, 5 tiles): sums that are exact ties (x + 2^(e - 24)), products that are exact ties (an odd
  significand below 4/3 times +-1.5 * 2^k; x * a ties too), normal operands whose sum or product is subnormal, the
  8 x 8 pairs of 0, -0, +-1, +-2^-126, +-the largest finite value, and eight NaN bit patterns (copied).

The models work on float32 arrays; numpy's float32 arithmetic is IEEE binary32 with round to nearest, ties to even,
and keeps subnormals."""

import json
from pathlib import Path

import numpy as np

OP = "op00_saxpy"
TILE_ELEMENTS = 1024
SMALLEST_NORMAL = np.float32(2.0**-126)
CANONICAL_NAN = 0x7FC00000


def as_float32(bits):
    return np.asarray(bits, dtype=np.uint32).view(np.float32)


def path_groups(seed=2027):
    """{group: (x, y)} of PATH, each of 1024 elements (random bit patterns: 4096)."""
    rng = np.random.default_rng(seed)
    n = TILE_ELEMENTS
    groups = {}

    def full(count, low, high):  # 24 significant bits in use, exponents low..high, both signs
        significand = rng.integers(0, 1 << 23, count, dtype=np.uint32) | 0x101
        exponent = rng.integers(127 + low, 127 + high + 1, count).astype(np.uint32)
        sign = rng.integers(0, 2, count).astype(np.uint32) << 31
        return as_float32(sign | (exponent << 23) | significand)

    groups["full"] = (full(n, -40, 40), full(n, -40, 40))
    x = full(n, -3, 3)
    groups["close"] = (x, full(n, -3, 3))
    x = full(n, -20, 20)
    k = rng.integers(-8, 9, n)
    third = np.arange(n) % 3
    powers_of_k = np.ldexp(np.float32(1), k).astype(np.float32)
    groups["exact"] = (x, np.where(third == 0, x, np.where(third == 1, -x, powers_of_k)))
    e = rng.integers(-60, 61, n)
    powers = np.ldexp(np.float32(1), e).astype(np.float32)
    step = rng.integers(-3, 4, n)
    near = (powers.view(np.uint32).astype(np.int64) + step).astype(np.uint32).view(np.float32)
    groups["powers_of_two"] = (near, full(n, -60, 60))
    subnormal = as_float32(rng.integers(1, 1 << 23, n, dtype=np.uint32)
                           | (rng.integers(0, 2, n).astype(np.uint32) << 31))
    smallest = as_float32((rng.integers(1, 4, n).astype(np.uint32) << 23)
                          | rng.integers(0, 1 << 23, n, dtype=np.uint32))
    groups["subnormal"] = (subnormal, np.where(np.arange(n) % 2 == 0, subnormal[::-1], smallest))
    largest = as_float32((np.uint32(0x7F7FFFFF) - rng.integers(0, 1 << 12, n, dtype=np.uint32))
                         | (rng.integers(0, 2, n).astype(np.uint32) << 31))
    groups["largest"] = (largest, np.where(np.arange(n) % 2 == 0, largest[::-1], full(n, -2, 2)))

    def random_bits(count):  # an exponent of all ones (NaN, infinity) loses its top bit
        u = rng.integers(0, 1 << 32, count, dtype=np.uint64).astype(np.uint32)
        return as_float32(np.where((u & 0x7F800000) == 0x7F800000, u & 0xBFFFFFFF, u))

    groups["random"] = (random_bits(4 * n), random_bits(4 * n))
    groups["bf16_control"] = (as_float32(full(n, -20, 20).view(np.uint32) & 0xFFFF0000),
                              as_float32(full(n, -20, 20).view(np.uint32) & 0xFFFF0000))
    specials = as_float32([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FC00001, 0x3F800000,
                           0xBF800000])
    ones = np.ones(n - specials.size**2, np.float32)
    groups["specials"] = (np.concatenate([np.tile(specials, specials.size), ones]),
                          np.concatenate([np.repeat(specials, specials.size), ones]))
    return groups


def edge_groups(seed=2028):
    """{group: (x, y)} of EDGES, each of 1024 elements."""
    rng = np.random.default_rng(seed)
    n = TILE_ELEMENTS
    groups = {}

    def sign(count):
        return rng.integers(0, 2, count).astype(np.uint32) << 31

    # x = s (1 + m 2^-23) 2^e, y = +-2^(e - 24): x + y halfway between x and a neighbour (m != 0)
    m = rng.integers(1, 1 << 23, n, dtype=np.uint32)
    e = rng.integers(-30, 31, n)
    s = sign(n)
    x = as_float32(s | ((127 + e).astype(np.uint32) << 23) | m)
    y = np.ldexp(np.float32(1), e - 24).astype(np.float32) * np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.float32)
    groups["add_ties"] = (x, np.where(s != 0, -y, y).astype(np.float32))
    # an odd 24-bit significand below 4/3 times +-1.5 2^k: the exact product has 25 significant bits, the last 1
    m = rng.integers(0, (1 << 23) // 3 // 2, n, dtype=np.uint32) * 2 + 1
    e = rng.integers(-30, 31, n)
    x = as_float32(sign(n) | ((127 + e).astype(np.uint32) << 23) | m)
    k = rng.integers(-10, 11, n)
    y = (np.float32(1.5) * np.ldexp(np.float32(1), k).astype(np.float32)
         * np.where(rng.integers(0, 2, n) == 0, 1, -1)).astype(np.float32)
    groups["mul_ties"] = (x, y)
    m1 = rng.integers(0, 1 << 23, n, dtype=np.uint32)
    m2 = rng.integers(0, 1 << 23, n, dtype=np.uint32)
    exponent = rng.integers(1, 3, n).astype(np.uint32)
    groups["add_to_subnormal"] = (as_float32((exponent << 23) | m1),
                                  as_float32(np.uint32(0x80000000) | (exponent << 23) | m2))
    x = as_float32(sign(n) | ((127 - rng.integers(60, 75, n)).astype(np.uint32) << 23) | m1)
    y = as_float32(sign(n) | ((127 - rng.integers(55, 80, n)).astype(np.uint32) << 23) | m2)
    groups["mul_to_subnormal"] = (x, y)
    zeros = as_float32([0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x00800000, 0x80800000, 0x7F7FFFFF,
                        0xFF7FFFFF])
    nans = as_float32([0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001, 0x7FBFFFFF, 0x7FFFFFFF, 0xFFFFFFFF, 0x7FC12345])
    x = np.concatenate([np.tile(zeros, zeros.size), nans, np.ones(n - zeros.size**2 - nans.size, np.float32)])
    y = np.concatenate([np.repeat(zeros, zeros.size), np.ones(n - zeros.size**2, np.float32)])
    groups["zeros_and_nans"] = (x.astype(np.float32), y.astype(np.float32))
    return groups


CASES = {"fp32_path": (path_groups, float(np.float32(1.2345678))), "fp32_edges": (edge_groups, 1.5)}


def write_case(root, name, x, y, a):
    """root/op00_saxpy/name: x, y (float32) and a as op00_saxpy's case; its expected files hold y (the runs of the
    check variants judge nothing; the tests judge their outputs)."""
    path = Path(root) / OP / name
    path.mkdir(parents=True)
    np.save(path / "x.npy", x)
    np.save(path / "y.npy", y)
    np.save(path / "y.f32.npy", y)
    np.save(path / "y.f64.npy", y.astype(np.float64))
    shape = [int(x.size)]
    manifest = {"op": OP, "case": name, "seed": 0, "ref_commit": "", "layout": "NCHW",
                "inputs": {k: {"file": f"{k}.npy", "dtype": "float32", "shape": shape} for k in ("x", "y")},
                "expected": {"y": {"fp64": "y.f64.npy", "fp32": "y.f32.npy", "shape": shape}}, "params": {"a": a}}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def written_case(root, name):
    """(path, x, y, a, {group: slice}) of case name of CASES, written under root."""
    groups, a = CASES[name]
    made = groups()
    x = np.concatenate([pair[0] for pair in made.values()]).astype(np.float32)
    y = np.concatenate([pair[1] for pair in made.values()]).astype(np.float32)
    slices, start = {}, 0
    for group, pair in made.items():
        slices[group] = slice(start, start + pair[0].size)
        start += pair[0].size
    return write_case(root, name, x, y, a), x, y, np.float32(a), slices


# --- The models --------------------------------------------------------------------------------------------------


def bits(values):
    return np.asarray(values, dtype=np.float32).view(np.uint32)


def biased_exponent(values):
    return (bits(values) >> 23) & 0xFF


def is_subnormal(values):
    return (biased_exponent(values) == 0) & ((bits(values) & 0x7FFFFF) != 0)


def is_normal(values):
    exponent = biased_exponent(values)
    return (exponent >= 1) & (exponent <= 254)


def in_exponents(values, low, high):
    exponent = biased_exponent(values)
    return (exponent >= low) & (exponent <= high)


def ieee(operation, x, q):
    """x + q, x * q (q: y, or a for mul_scalar) or x (copy) in IEEE binary32, round to nearest even."""
    with np.errstate(all="ignore"):
        if operation in ("copy", "sfpu_copy"):
            return x.copy()
        return (x + q if operation == "add" else x * q).astype(np.float32)


def exact(operation, x, q):
    """The exact x + q or x * q in float64, where it is exact: a product of two float32 always; a sum when the
    exponents are at most 29 apart (the tie groups' are)."""
    x64, q64 = x.astype(np.float64), np.asarray(q, dtype=np.float32).astype(np.float64)
    return x64 + q64 if operation == "add" else x64 * q64


def ties_away(exact64):
    """float32 of exact64 (exactly representable in float64) rounded to nearest with ties away from zero, and where
    exact64 is halfway between two float32 values."""
    with np.errstate(all="ignore"):
        even = exact64.astype(np.float32)
        low = np.where(np.abs(even.astype(np.float64)) > np.abs(exact64), np.nextafter(even, np.float32(0)), even)
        high = np.nextafter(low, np.copysign(np.float32(np.inf), low))
        tie = (np.abs(exact64 - low.astype(np.float64)) == np.abs(high.astype(np.float64) - exact64)) & (
            low.astype(np.float64) != exact64)
    return np.where(tie, high, even).astype(np.float32), tie


def truncated(values, kept):
    """values (float32) with their significand cut to its first kept bits after the point (toward zero)."""
    return (bits(values) & np.uint32((0xFFFFFFFF << (23 - kept)) & 0xFFFFFFFF)).view(np.float32)


def rounded_even(values, kept):
    """values (finite float32) with their significand rounded to its first kept bits after the point, ties to even."""
    u = bits(values).astype(np.uint64)
    drop = np.uint64(23 - kept)
    low, high = u & ((np.uint64(1) << drop) - np.uint64(1)), u >> drop
    half = np.uint64(1) << (drop - np.uint64(1))
    up = (low > half) | ((low == half) & ((high & np.uint64(1)) == 1))
    return ((high + up.astype(np.uint64)) << drop).astype(np.uint32).view(np.float32)


def read_as_zero(values):
    """values with every subnormal replaced by the zero of its sign."""
    return np.where(is_subnormal(values), np.copysign(np.float32(0), values), values).astype(np.float32)


def unpack_to_dest(operation, x, q):
    """The device's result in the unpack_to_dest registers (fp32_dest_acc_en, UnpackToDestFp32 on x's and y's
    circular buffers) as observed, float32, and where it may be a zero of either sign: IEEE binary32 (round to nearest
    even) on the operands with every subnormal read as the zero of its sign; a subnormal result becomes the zero of
    its sign (a product's: either sign); a product whose IEEE value is a zero (a zero operand, one read as zero, or an
    underflow past the subnormals) is +0 whatever the signs; a NaN result is 0x7fc00000. A copy keeps every bit
    pattern; a copy through the SFPU's registers reads subnormals as zero."""
    either = np.zeros(x.shape, bool)
    if operation in ("copy", "sfpu_copy"):
        return (x.copy() if operation == "copy" else read_as_zero(x)), either
    q = read_as_zero(q) if operation in ("add", "mul") else q
    result = ieee(operation, read_as_zero(x), q)
    if operation in ("mul", "mul_scalar"):
        either = is_subnormal(result)
        result = np.where((result == 0) | either, np.float32(0), result).astype(np.float32)
    result = np.where(is_subnormal(result), np.copysign(np.float32(0), result), result).astype(np.float32)
    return np.where(np.isnan(result), as_float32(CANONICAL_NAN), result).astype(np.float32), either


def source_registers(operation, x, q, registers):
    """The device's result through the unpacker's source registers, as observed on ordinary values (dest32:
    fp32_dest_acc_en alone; dest16: every default): each tensor operand truncated to 10 (TF32) or 7 (bfloat16)
    significand bits, a (mul_scalar) kept; then IEEE binary32 round to nearest even; with dest16 the result cut to
    bfloat16 in the 16-bit destination registers, toward zero (a copy, a sum, x * a) or to nearest even (x * y,
    rounded by the SFPU's code before it is stored)."""
    kept = 10 if registers == "dest32" else 7
    p = truncated(x, kept)
    r = truncated(q, kept) if operation in ("add", "mul") else q
    result = ieee(operation, p, r)
    if registers == "dest16" and operation != "copy":
        result = rounded_even(result, 7) if operation == "mul" else truncated(result, 7)
    return result

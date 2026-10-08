"""Number formats for the precision study.

Every low-precision format is described by its complete table of representable
values plus the exact rounding boundaries between neighbours. Quantizing is a
table lookup against those boundaries, so it is bit-exact with respect to the
format definition (no float tricks that are "nearly" right).

Formats
-------
- IntFormat:   symmetric signed integers, n bits, values -(2^(n-1)-1) .. 2^(n-1)-1,
               round-half-to-even. Used with an external scale (per-channel / per-tensor).
- posit(n, es): Posit Standard (2022). Saturates to +-maxpos, never underflows to 0
               (nonzero values below minpos round to +-minpos). Ties go to the even
               encoding, with the midpoint defined by the (n+1)-bit posit, as in the standard.
- minifloat:   OCP 8-bit FP (E4M3FN, E5M2) and the OCP MX 6/4-bit element formats
               (E3M2, E2M3, E2M1). Round-to-nearest-even, saturating (out-of-range
               values clamp to +-max instead of becoming inf/NaN, as in the OCP
               "saturating" conversion mode).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

import numpy as np

NAN = float("nan")


# ----------------------------------------------------------------------------
# Decoders: code (int) -> exact value (Fraction) or NaN / +-inf (float)
# ----------------------------------------------------------------------------

def posit_decode(code: int, n: int, es: int):
    """Decode an n-bit posit (es exponent bits) to an exact Fraction. NaR -> NaN."""
    mask = (1 << n) - 1
    code &= mask
    if code == 0:
        return Fraction(0)
    if code == 1 << (n - 1):
        return NAN
    sign = code >> (n - 1)
    mag = ((-code) & mask) if sign else code          # two's complement negate
    bits = [(mag >> i) & 1 for i in range(n - 2, -1, -1)]  # after the sign bit
    r0 = bits[0]
    m = 1
    while m < len(bits) and bits[m] == r0:
        m += 1
    k = (m - 1) if r0 == 1 else -m
    rest = bits[m + 1:]                                # skip the terminating bit
    e_bits = rest[:es] + [0] * max(0, es - len(rest))  # truncated exponent bits are 0
    e = 0
    for b in e_bits:
        e = (e << 1) | b
    f_bits = rest[es:]
    frac = Fraction(0)
    for i, b in enumerate(f_bits):
        frac += Fraction(b, 1 << (i + 1))
    value = (1 + frac) * Fraction(2) ** ((1 << es) * k + e)
    return -value if sign else value


def minifloat_decode(code: int, e_bits: int, m_bits: int, bias: int, kind: str):
    """Decode a sign/exponent/mantissa minifloat.

    kind: 'ieee' -> all-ones exponent is inf (m=0) / NaN (m!=0)  (E5M2)
          'fn'   -> no inf; only all-ones exponent AND all-ones mantissa is NaN (E4M3FN)
          'none' -> no inf, no NaN (OCP MX FP6/FP4 element formats)
    """
    sign = (code >> (e_bits + m_bits)) & 1
    e = (code >> m_bits) & ((1 << e_bits) - 1)
    m = code & ((1 << m_bits) - 1)
    e_max = (1 << e_bits) - 1
    if kind == "ieee" and e == e_max:
        return NAN if m else (float("-inf") if sign else float("inf"))
    if kind == "fn" and e == e_max and m == (1 << m_bits) - 1:
        return NAN
    if e == 0:
        value = Fraction(m, 1 << m_bits) * Fraction(2) ** (1 - bias)
    else:
        value = (1 + Fraction(m, 1 << m_bits)) * Fraction(2) ** (e - bias)
    return -value if sign else value


def _is_finite(v) -> bool:
    return isinstance(v, Fraction)


# ----------------------------------------------------------------------------
# Table format
# ----------------------------------------------------------------------------

@dataclass
class TableFormat:
    """A finite set of values with exact rounding boundaries.

    values[i] < values[i+1]; bounds[i] lies between them. A real x with
    bounds[i-1] < x < bounds[i] rounds to values[i]. x == bounds[i] rounds to
    values[i+1] if tie_up[i] else values[i]. Outside the table: saturate.
    """
    name: str
    bits: int
    values: list            # Fractions, ascending
    codes: list             # encoding of each value
    bounds: list            # Fractions, len(values) - 1
    tie_up: list            # bools
    decode_table: dict = field(repr=False)  # code -> Fraction / NaN / inf

    # numpy / torch caches
    def __post_init__(self):
        self._v64 = np.array([float(v) for v in self.values], dtype=np.float64)
        self._b64 = np.array([float(b) for b in self.bounds], dtype=np.float64)
        self._tie = np.array(self.tie_up, dtype=bool)
        self._codes = np.array(self.codes, dtype=np.int64)
        # Every value and boundary must be exact in float32, otherwise the
        # float32 torch path would not be bit-exact.
        assert all(Fraction(float(np.float32(v))) == v for v in self.values), self.name
        assert all(Fraction(float(np.float32(b))) == b for b in self.bounds), self.name

    @property
    def max(self) -> float:
        return float(self.values[-1])

    @property
    def min_pos(self) -> float:
        return float(min(v for v in self.values if v > 0))

    # ---- numpy -------------------------------------------------------------
    def _index(self, x: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self._b64, x, side="right")
        tie = idx > 0
        tie[tie] = self._b64[idx[tie] - 1] == x[tie]
        down = tie & ~self._tie[np.maximum(idx - 1, 0)]
        return idx - down.astype(idx.dtype)

    def quantize_np(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return self._v64[self._index(x.ravel())].reshape(x.shape)

    def encode_np(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return self._codes[self._index(x.ravel())].reshape(x.shape)

    # ---- torch -------------------------------------------------------------
    def quantize_torch(self, x):
        import torch
        key = (x.device, x.dtype)
        cache = self.__dict__.setdefault("_torch_cache", {})
        if key not in cache:
            cache[key] = (
                torch.tensor(self._v64, dtype=x.dtype, device=x.device),
                torch.tensor(self._b64, dtype=x.dtype, device=x.device),
                torch.tensor(self._tie, device=x.device),
            )
        v, b, tie_up = cache[key]
        flat = x.reshape(-1).contiguous()
        idx = torch.searchsorted(b, flat, right=True)
        prev = (idx - 1).clamp(min=0)
        is_tie = (idx > 0) & (b[prev] == flat)
        idx = idx - (is_tie & ~tie_up[prev]).to(idx.dtype)
        return v[idx].reshape(x.shape)


def _build(name, bits, decoded: dict, tie_rule, midpoint_fn) -> TableFormat:
    finite = {}
    for code, v in decoded.items():
        if _is_finite(v) and v not in finite.values():
            finite[code] = v
    order = sorted(finite, key=lambda c: finite[c])
    values = [finite[c] for c in order]
    bounds, tie_up = [], []
    for lo, hi in zip(order[:-1], order[1:]):
        bounds.append(midpoint_fn(lo, hi, finite[lo], finite[hi]))
        tie_up.append(tie_rule(lo, hi))
    return TableFormat(name, bits, values, order, bounds, tie_up, decoded)


@lru_cache(maxsize=None)
def posit(n: int, es: int = 2) -> TableFormat:
    decoded = {c: posit_decode(c, n, es) for c in range(1 << n)}
    mask = (1 << n) - 1

    def signed(c):
        return c - (1 << n) if c >> (n - 1) else c

    def midpoint(lo, hi, vlo, vhi):
        if vlo == 0 or vhi == 0:
            return Fraction(0)           # nonzero never rounds to zero
        # The midpoint is the (n+1)-bit posit sitting between the two encodings.
        mid_code = (2 * signed(lo) + 1) & ((1 << (n + 1)) - 1)
        mid = posit_decode(mid_code, n + 1, es)
        assert vlo < mid < vhi
        return mid

    def tie_rule(lo, hi):
        if decoded[lo] == 0:   # bound at 0 between 0 and +minpos: 0 itself stays 0
            return False
        if decoded[hi] == 0:   # bound at 0 between -minpos and 0: 0 itself stays 0
            return True
        return (hi & 1) == 0   # ties to the even encoding

    fmt = _build(f"posit{n}_es{es}", n, decoded, tie_rule, midpoint)
    assert all(((c & mask) == c) for c in fmt.codes)
    return fmt


_MINIFLOATS = {
    # name: (e_bits, m_bits, bias, kind)
    "fp8_e4m3": (4, 3, 7, "fn"),
    "fp8_e5m2": (5, 2, 15, "ieee"),
    "fp6_e3m2": (3, 2, 3, "none"),
    "fp6_e2m3": (2, 3, 1, "none"),
    "fp4_e2m1": (2, 1, 1, "none"),
}


@lru_cache(maxsize=None)
def minifloat(name: str) -> TableFormat:
    e_bits, m_bits, bias, kind = _MINIFLOATS[name]
    n = 1 + e_bits + m_bits
    decoded = {c: minifloat_decode(c, e_bits, m_bits, bias, kind) for c in range(1 << n)}

    def midpoint(lo, hi, vlo, vhi):
        return (vlo + vhi) / 2

    def tie_rule(lo, hi):
        # Round half to even: the neighbour whose mantissa LSB is 0.
        # Adjacent values always have one even and one odd code, except across
        # zero where the even one is the zero itself (+0 code 0).
        if decoded[lo] == 0:
            return False
        if decoded[hi] == 0:
            return True
        return (hi & 1) == 0

    return _build(name, n, decoded, tie_rule, midpoint)


@dataclass(frozen=True)
class IntFormat:
    bits: int

    @property
    def name(self) -> str:
        return f"int{self.bits}"

    @property
    def qmax(self) -> int:
        return (1 << (self.bits - 1)) - 1

    def quantize_np(self, x):
        return np.clip(np.round(np.asarray(x, dtype=np.float64)), -self.qmax, self.qmax)

    def quantize_torch(self, x):
        import torch
        return torch.clamp(torch.round(x), -self.qmax, self.qmax)  # round-half-even


def get_format(name: str):
    """'int8', 'int6', 'int4', 'posit8', 'posit6_es1', 'fp8_e4m3', ..."""
    if name.startswith("int"):
        return IntFormat(int(name[3:]))
    if name.startswith("posit"):
        body = name[5:]
        if "_es" in body:
            n, es = body.split("_es")
            return posit(int(n), int(es))
        return posit(int(body), 2)
    return minifloat(name)

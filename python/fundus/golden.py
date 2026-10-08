"""Bit-exact golden models of what the FPGA computes.

The golden values here are derived from the *decoded numerical values* of the
inputs (exact Fractions), not by copying the Verilog's bit manipulations. So a
match between RTL and golden is an independent check, not the same code twice.

Product word (24 bits, what each multiplier outputs and what the CRC folds in)
--------------------------------------------------------------------------
int8:            bits[15:0]  = a*b as 16-bit two's complement, upper bits 0.
posit8 / fp8:    bits[18:17] = class   0 normal, 1 zero, 2 NaN/NaR, 3 inf
                 bits[16]    = sign    (only for normal / inf)
                 bits[15:8]  = scale   signed 8-bit
                 bits[7:0]   = sig     8-bit, MSB set
                 |a*b| = sig * 2**scale exactly (sig in [128, 255]).
                 For zero / NaN the other fields are 0; for inf, scale = sig = 0.

Accumulators (layer self-test)
------------------------------
int8:            32-bit two's complement sum of products.
posit8 / fp8:    exact fixed-point sum (Kulisch accumulator / posit quire),
                 W bits two's complement, LSB weight 2**-OFFSET.
"""
from __future__ import annotations

from fractions import Fraction

from .formats import get_format

WORD_BITS = 24
CLASS_NORMAL, CLASS_ZERO, CLASS_NAN, CLASS_INF = 0, 1, 2, 3

# name -> (accumulator width W, LSB exponent OFFSET). Products of two inputs span
# 2**-OFFSET .. < 2**(OFFSET-ish); the rest of W is sign + carry-guard bits.
ACCUM = {
    "int8": (32, 0),
    "posit8": (128, 48),   # Posit Standard 2022 quire for n=8: 16n = 128 bits, LSB = minpos^2
    "fp8_e4m3": (48, 18),  # min product 2**-18 (subnormal^2), max 448^2 < 2**18
    "fp8_e5m2": (80, 32),  # min product 2**-32, max 57344^2 < 2**32
}

HW_FORMATS = tuple(ACCUM)


def decode(fmt_name: str, code: int):
    """Exact value of an 8-bit code. int8 codes are two's complement."""
    if fmt_name == "int8":
        return Fraction(code - 256 if code & 0x80 else code)
    return get_format(fmt_name).decode_table[code]


def _value_class(v):
    if isinstance(v, Fraction):
        return CLASS_ZERO if v == 0 else CLASS_NORMAL
    if v != v:
        return CLASS_NAN
    return CLASS_INF


def product_word(fmt_name: str, a: int, b: int) -> int:
    va, vb = decode(fmt_name, a), decode(fmt_name, b)
    if fmt_name == "int8":
        return int(va * vb) & 0xFFFF

    ca, cb = _value_class(va), _value_class(vb)
    if CLASS_NAN in (ca, cb):
        return CLASS_NAN << 17
    if CLASS_INF in (ca, cb):
        if CLASS_ZERO in (ca, cb):
            return CLASS_NAN << 17          # inf * 0
        sign = int((va < 0) != (vb < 0))
        return (CLASS_INF << 17) | (sign << 16)
    if CLASS_ZERO in (ca, cb):
        return CLASS_ZERO << 17

    p = va * vb
    sign = int(p < 0)
    p = abs(p)
    # find scale with sig = p / 2**scale an integer in [128, 256)
    scale = p.numerator.bit_length() - p.denominator.bit_length()
    while p / Fraction(2) ** scale >= 2:
        scale += 1
    while p / Fraction(2) ** scale < 1:
        scale -= 1
    scale -= 7
    sig = p / Fraction(2) ** scale
    assert sig.denominator == 1 and 128 <= sig < 256, (fmt_name, a, b, p)
    assert -128 <= scale < 128
    return (sign << 16) | ((scale & 0xFF) << 8) | int(sig)


def exhaustive_words(fmt_name: str) -> list[int]:
    """Product words for the sweep order used by the hardware: i = 0..65535, a = i>>8, b = i&255."""
    return [product_word(fmt_name, i >> 8, i & 0xFF) for i in range(1 << 16)]


# ----------------------------------------------------------------------------
# CRC-32 (poly 0x04C11DB7, init 0xFFFFFFFF, MSB-first, no reflection, no final xor)
# Kept deliberately simple so the Verilog is a line-by-line twin.
# ----------------------------------------------------------------------------
CRC_POLY = 0x04C11DB7
CRC_INIT = 0xFFFFFFFF


def crc32_update(crc: int, word: int, width: int = WORD_BITS) -> int:
    for i in range(width - 1, -1, -1):
        fb = ((crc >> 31) ^ (word >> i)) & 1
        crc = (crc << 1) & 0xFFFFFFFF
        if fb:
            crc ^= CRC_POLY
    return crc


def crc32_words(words, width: int = WORD_BITS) -> int:
    crc = CRC_INIT
    for w in words:
        crc = crc32_update(crc, w, width)
    return crc


# ----------------------------------------------------------------------------
# Exact dot product, as the accumulator holds it
# ----------------------------------------------------------------------------

def accumulate(fmt_name: str, pairs) -> int:
    """Exact sum of products of (a_code, b_code) pairs, as the W-bit accumulator register."""
    width, offset = ACCUM[fmt_name]
    total = Fraction(0)
    for a, b in pairs:
        va, vb = decode(fmt_name, a), decode(fmt_name, b)
        if not (isinstance(va, Fraction) and isinstance(vb, Fraction)):
            raise ValueError("layer test data must not contain NaN/inf")
        total += va * vb
    scaled = total * (1 << offset)
    assert scaled.denominator == 1, "product below accumulator LSB"
    acc = int(scaled)
    assert -(1 << (width - 1)) <= acc < (1 << (width - 1)), "accumulator overflow"
    return acc & ((1 << width) - 1)

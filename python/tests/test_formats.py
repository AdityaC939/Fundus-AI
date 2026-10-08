"""Unit tests for the number formats and golden models.

Run:  cd python && python -m pytest -q tests
Optional SoftPosit cross-check: set SOFTPOSIT_DIR to a SoftPosit source tree
containing a built libsoftposit.a (see softposit_harness.c).
"""
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from fundus import golden
from fundus.formats import IntFormat, get_format, minifloat, posit

HERE = Path(__file__).parent


# ---------------------------------------------------------------- posit -----

def test_posit8_known_values():
    p = posit(8, 2)
    t = p.decode_table
    assert t[0x00] == 0
    assert t[0x80] != t[0x80]                 # NaR
    assert t[0x40] == 1
    assert t[0x7F] == Fraction(2) ** 24       # maxpos = useed^(n-2) = 16^6
    assert t[0x01] == Fraction(2) ** -24      # minpos
    assert t[0xC0] == -1
    assert t[0x48] == Fraction(2)             # 0 10 01 000 -> 2^1
    assert t[0x44] == Fraction(3, 2)          # 0 10 00 100 -> 1.5
    assert len(p.values) == 255               # every code except NaR is a distinct value


def test_posit_rounding_rules():
    p = posit(8, 2)
    q = p.quantize_np
    assert q(1e30) == 2.0 ** 24               # saturate, no overflow to NaR
    assert q(-1e30) == -(2.0 ** 24)
    assert q(1e-30) == 2.0 ** -24             # never underflow to zero
    assert q(-1e-30) == -(2.0 ** -24)
    assert q(0.0) == 0.0
    # Between 1 (0x40) and 1.125 (0x41) the midpoint is 1.0625; tie goes to the even code 0x40.
    assert q(1.0625) == 1.0
    # Between 1.125 (0x41) and 1.25 (0x42): tie goes to 0x42.
    assert q(1.1875) == 1.25
    # Between 2^20 (0x7E) and 2^24 (0x7F) the midpoint is the 9-bit posit 2^22 (geometric).
    assert q(2.0 ** 22 * 0.999) == 2.0 ** 20
    assert q(2.0 ** 22 * 1.001) == 2.0 ** 24


@pytest.mark.parametrize("n", [4, 6, 8])
def test_posit_quantize_is_idempotent_and_monotone(n):
    p = posit(n, 2)
    v = np.array([float(x) for x in p.values])
    assert np.array_equal(p.quantize_np(v), v)
    xs = np.sort(np.random.default_rng(0).standard_normal(20000) * 10.0 ** np.random.default_rng(1).uniform(-8, 8, 20000))
    assert np.all(np.diff(p.quantize_np(xs)) >= 0)


def _softposit_harness(tmp_path):
    sp = os.environ.get("SOFTPOSIT_DIR")
    if not sp:
        pytest.skip("SOFTPOSIT_DIR not set")
    exe = tmp_path / "harness"
    subprocess.run(
        ["gcc", "-O2", str(HERE / "softposit_harness.c"), f"-I{sp}/source/include",
         f"-I{sp}/build/Linux-x86_64-GCC", f"{sp}/libsoftposit.a", "-lm", "-o", str(exe)],
        check=True)
    return exe


@pytest.mark.parametrize("n", [6, 8])
def test_posit_matches_softposit(tmp_path, n):
    exe = _softposit_harness(tmp_path)
    p = posit(n, 2)
    dec = subprocess.run([exe, "dec", str(n)], capture_output=True, text=True, check=True).stdout.split()
    for code, s in enumerate(dec):
        v = p.decode_table[code]
        if v != v:                         # NaR; SoftPosit reports it as inf
            assert math.isnan(float(s)) or math.isinf(float(s))
        else:
            assert float(s) == float(v), (code, s, v)
    # Rounding: random values over the whole range plus every boundary and its neighbours.
    rng = np.random.default_rng(42)
    xs = list(rng.standard_normal(50000) * 2.0 ** rng.uniform(-30, 30, 50000))
    for b in p._b64:
        xs += [b, np.nextafter(b, -np.inf), np.nextafter(b, np.inf)]
    xs = np.array([x for x in xs if x != 0.0])
    out = subprocess.run([exe, "enc", str(n)], input="\n".join(repr(float(x)) for x in xs),
                         capture_output=True, text=True, check=True).stdout.split()
    ref = np.array([int(s) for s in out])
    ours = p.encode_np(xs) & ((1 << n) - 1)
    bad = np.nonzero(ref != ours)[0]
    assert bad.size == 0, [(xs[i], ref[i], ours[i]) for i in bad[:10]]


# ------------------------------------------------------------ minifloat -----

def test_fp8_ranges():
    assert minifloat("fp8_e4m3").max == 448.0
    assert minifloat("fp8_e4m3").min_pos == 2.0 ** -9
    assert minifloat("fp8_e5m2").max == 57344.0
    assert minifloat("fp8_e5m2").min_pos == 2.0 ** -16
    assert minifloat("fp6_e3m2").max == 28.0
    assert minifloat("fp6_e2m3").max == 7.5
    assert minifloat("fp4_e2m1").max == 6.0
    assert len(minifloat("fp8_e4m3").values) == 253   # 256 - 2 NaN - duplicate zero
    assert len(minifloat("fp8_e5m2").values) == 247   # 256 - 6 NaN - 2 inf - duplicate zero


@pytest.mark.parametrize("name,dtype", [("fp8_e4m3", "float8_e4m3fn"), ("fp8_e5m2", "float8_e5m2")])
def test_fp8_matches_torch(name, dtype):
    torch = pytest.importorskip("torch")
    fmt = minifloat(name)
    rng = np.random.default_rng(7)
    xs = rng.standard_normal(200000) * 2.0 ** rng.uniform(-20, 18, 200000)
    xs = np.concatenate([xs, fmt._b64, np.nextafter(fmt._b64, 0), np.nextafter(fmt._b64, np.inf)])
    xs = np.clip(xs, -fmt.max, fmt.max).astype(np.float32)   # torch does not saturate
    t = torch.from_numpy(xs).to(getattr(torch, dtype)).to(torch.float32).numpy()
    ours = fmt.quantize_np(xs.astype(np.float64)).astype(np.float32)
    assert np.array_equal(np.where(t == 0, 0, t), ours)
    # torch path of our quantizer is identical to the numpy path
    assert np.array_equal(fmt.quantize_torch(torch.from_numpy(xs)).numpy(), ours)


def test_int_format():
    f = IntFormat(4)
    assert f.qmax == 7
    assert list(f.quantize_np([0.5, 1.5, 2.5, -9.0, 9.0])) == [0, 2, 2, -7, 7]


def test_get_format():
    assert get_format("posit8") is posit(8, 2)
    assert get_format("fp8_e4m3") is minifloat("fp8_e4m3")
    assert get_format("int6").qmax == 31


# --------------------------------------------------------------- golden -----

def test_crc32_known_vector():
    # CRC-32/MPEG-2 of ASCII "123456789" is 0x0376E6E7 (same poly/init, MSB-first, no xorout).
    crc = golden.CRC_INIT
    for ch in b"123456789":
        crc = golden.crc32_update(crc, ch, 8)
    assert crc == 0x0376E6E7


def test_product_word_examples():
    assert golden.product_word("int8", 0x80, 0x80) == 0x4000          # -128 * -128
    assert golden.product_word("int8", 0xFF, 0x02) == 0xFFFE          # -1 * 2
    w = golden.product_word("posit8", 0x40, 0x40)                     # 1 * 1
    assert w == (0 << 16) | ((-7 & 0xFF) << 8) | 128
    assert golden.product_word("posit8", 0x80, 0x00) >> 17 == golden.CLASS_NAN
    assert golden.product_word("posit8", 0x00, 0x40) >> 17 == golden.CLASS_ZERO
    assert golden.product_word("fp8_e5m2", 0x7C, 0x00) >> 17 == golden.CLASS_NAN   # inf * 0
    assert golden.product_word("fp8_e5m2", 0x7C, 0xBC) == (golden.CLASS_INF << 17) | (1 << 16)
    assert golden.product_word("fp8_e4m3", 0x7F, 0x38) >> 17 == golden.CLASS_NAN   # NaN * 1


def test_accumulate_quire_exact():
    # maxpos^2 + minpos^2 - maxpos^2 must leave exactly minpos^2 = 1 LSB of the quire.
    pairs = [(0x7F, 0x7F), (0x01, 0x01), (0x81, 0x7F)]   # 0x81 = -maxpos
    assert golden.accumulate("posit8", pairs) == 1

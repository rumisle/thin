"""An independent reference model of thin's gfx950 (CDNA 4) ALU instructions.

The instructions are the ones the emulator gained for compiled kernels; the module
records their golden cases.

    uv run python -m tools.emu_cdna_reference          # rewrite the golden file
    uv run python -m tools.emu_cdna_reference --check  # compare, exit 1 on a difference

Each expected value is computed here from the instruction's pseudocode in the AMD
Instinct CDNA4 ISA reference guide (section 12), with exact rational arithmetic for
the float roundings; nothing here calls thin. The cases run in
`crates/thin-emu/tests/emu.rs` (`cdna.json`) through thin's gfx950 reader and
machine, one wave of 64 lanes; lane l holds lane (l mod 16)'s values. Where the guide
leaves a result open the same reading as the emulator's is taken (see ext.rs), so
those cases pin the reading, not the hardware.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "crates/thin-emu/tests/data/emu/cdna.json"
M32 = 0xFFFF_FFFF
M64 = (1 << 64) - 1

# ------------------------------------------------------------------ numbers


def _f32(u):
    return struct.unpack("<f", struct.pack("<I", u & M32))[0]


def _bits32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f64(u):
    return struct.unpack("<d", struct.pack("<Q", u & M64))[0]


def _bits64(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _nan32(u):
    return (u >> 23) & 0xFF == 0xFF and u & 0x7FFFFF != 0


def _nan64(u):
    return (u >> 52) & 0x7FF == 0x7FF and u & ((1 << 52) - 1) != 0


def _round_bin(q: Fraction, mant: int, emin: int, emax: int, ebits: int) -> int:
    """The bits of q rounded to nearest even in a binary format of `mant` fraction bits."""
    sign = 1 if q < 0 else 0
    q = abs(q)
    bias = (1 << (ebits - 1)) - 1
    if q == 0:
        return sign << (ebits + mant)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    while Fraction(2) ** e > q:
        e -= 1
    while Fraction(2) ** (e + 1) <= q:
        e += 1
    e = max(e, emin)
    scaled = q / Fraction(2) ** (e - mant)
    n, rem = divmod(scaled.numerator, scaled.denominator)
    r = Fraction(rem, scaled.denominator)
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n & 1):
        n += 1
    if n == 1 << (mant + 1):
        n >>= 1
        e += 1
    if e > emax:
        return sign << (ebits + mant) | ((1 << ebits) - 1) << mant
    if n < 1 << mant:  # subnormal
        return sign << (ebits + mant) | n
    return sign << (ebits + mant) | (e + bias) << mant | (n - (1 << mant))


def _r32(q: Fraction) -> int:
    return _round_bin(q, 23, -126, 127, 8)


def _r64(q: Fraction) -> int:
    return _round_bin(q, 52, -1022, 1023, 11)


def _exact32(u):
    return Fraction(_f32(u))


def _exact64(u):
    return Fraction(_f64(u))


def _fma32(a, b, c):
    """v_fma_f32, rounded once.

    A NaN: the product's first NaN (a, b) quieted, an invalid 0·∞ the default NaN,
    then c's; an infinite sum as IEEE.
    """
    xs = (a, b, c)
    for k in (0, 1):
        if _nan32(xs[k]):
            return xs[k] | 1 << 22
    fa, fb, fc = _f32(a), _f32(b), _f32(c)
    if (math.isinf(fa) and fb == 0) or (math.isinf(fb) and fa == 0):
        return 0xFFC00000
    if _nan32(c):
        return c | 1 << 22
    p_inf = math.isinf(fa) or math.isinf(fb)
    if p_inf or math.isinf(fc):
        r = fa * fb + fc if not p_inf else math.copysign(math.inf, fa * fb) + fc
        return 0xFFC00000 if math.isnan(r) else _bits32(r)
    q = _exact32(a) * _exact32(b) + _exact32(c)
    if q == 0:
        # An exact zero sum: +0 unless both terms are -0 (RNE).
        prod_sign = (a ^ b) >> 31
        neg = prod_sign == 1 and c >> 31 == 1 and fa * fb == 0 and fc == 0
        return 0x80000000 if neg else 0
    return _r32(q)


# ------------------------------------------------------------------ division


def _exp32(u):
    return (u >> 23) & 0xFF


def _denorm32(u):
    return _exp32(u) == 0 and u & 0x7FFFFF != 0


def _denorm64(u):
    return (u >> 52) & 0x7FF == 0 and u & ((1 << 52) - 1) != 0


def _ldexp32(u, n):
    if _nan32(u):
        return u | 1 << 22
    x = _f32(u)
    if math.isinf(x) or x == 0:
        return u
    return _r32(_exact32(u) * Fraction(2) ** n)


def _div32(n, d):
    """The bits of the IEEE f32 quotient n / d for nonzero d, non-NaN operands."""
    fn, fd = _f32(n), _f32(d)
    if math.isinf(fn) or math.isinf(fd):
        sign = (n ^ d) & 0x80000000
        return sign | (
            0x7F800000
            if math.isinf(fn) and not math.isinf(fd)
            else 0
            if not math.isinf(fn)
            else 0x7FC00000
        )
    return _r32(_exact32(n) / _exact32(d))


def _div_scale(s0, s1, s2):
    """V_DIV_SCALE_F32: (D, VCC); D defaults to S0.

    `1.0 / S1 == DENORM` read as the reciprocal below f32's normal range; that
    branch together with a denormal quotient scales the denominator by 2^-64 (the
    guide's 2^64 overflows it).
    """
    d, n = _f32(s1), _f32(s2)
    if n == 0.0 or d == 0.0:
        return 0x7FC00000, 0
    if _exp32(s2) - _exp32(s1) >= 96:
        return (_ldexp32(s0, 64) if s0 == s1 else s0), 1
    if _denorm32(s1):
        return _ldexp32(s0, 64), 0
    rcp_den = not math.isnan(d) and (
        math.isinf(d) or abs(Fraction(1) / _exact32(s1)) < Fraction(2) ** -126
    )
    quot_den = _denorm32(_div32(s2, s1)) if not (math.isnan(d) or math.isnan(n)) else False
    if rcp_den and quot_den:
        return (_ldexp32(s0, -64) if s0 == s1 else s0), 1
    if rcp_den:
        return _ldexp32(s0, -64), 0
    if quot_den:
        return (_ldexp32(s0, 64) if s0 == s2 else s0), 1
    if _exp32(s2) <= 23:
        return _ldexp32(s0, 64), 0
    return s0, 0


def _div_fmas(a, b, c, vcc):
    """V_DIV_FMAS_F32 with the scale the division macro needs.

    The guide's fixed 2^32 cannot undo div_scale's 2^64): 2^64 where c's biased exponent is
    above 127, else 2^-64, applied to the exact fma before its one rounding.
    """
    r = _fma32(a, b, c)
    if not vcc or _nan32(r) or math.isinf(_f32(r)) or _f32(r) == 0:
        return r
    k = 64 if _exp32(c) > 127 else -64
    return _r32((_exact32(a) * _exact32(b) + _exact32(c)) * Fraction(2) ** k)


def _div_fixup(s0, s1, s2):
    sign = (s1 ^ s2) & 0x80000000
    d, n = _f32(s1), _f32(s2)
    if math.isnan(n):
        return s2 | 1 << 22
    if math.isnan(d):
        return s1 | 1 << 22
    if d == 0 and n == 0:
        return 0xFFC00000
    if math.isinf(d) and math.isinf(n):
        return 0xFFC00000
    if d == 0 or math.isinf(n):
        return sign | 0x7F800000
    if math.isinf(d) or n == 0:
        return sign
    if _exp32(s2) - _exp32(s1) < -150:
        return sign
    if _nan32(s0):
        return sign | 0x7F800000
    return sign | (s0 & 0x7FFFFFFF)


# ------------------------------------------------------------------ cases

LANES = 16
X, Y, Z = 8, 10, 12  # the source VGPRs of the vector cases
INF, NINF, QN, SN = 0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001
MAXF, MIND, MINN = 0x7F7FFFFF, 0x00000001, 0x00800000
CASES = []


def _hexs(vals, width=32):
    return [f"{v & ((1 << width) - 1):#010x}" for v in vals]


def _case(name, text, v=None, s=None, out=None, vcc=None, exec_=None, scc=None, error=None):
    c = {"name": name, "target": "gfx950", "text": text if isinstance(text, list) else [text]}
    if v:
        c["v"] = {
            str(k): (_hexs(x) if isinstance(x, list) else f"{x & M32:#010x}") for k, x in v.items()
        }
    if s:
        c["s"] = {str(k): f"{x & M32:#010x}" for k, x in s.items()}
    if vcc is not None:
        c["vcc"] = f"{vcc & M64:#018x}"
    if exec_ is not None:
        c["exec"] = f"{exec_ & M64:#018x}"
    if scc is not None:
        c["scc"] = scc
    if error is not None:
        c["error"] = error
    if out is not None:
        o = {}
        for k, x in out.items():
            if k in ("vcc", "exec"):
                o[k] = f"{x & M64:#018x}"
            elif k == "scc":
                o[k] = x
            elif isinstance(x, list):
                o[k] = _hexs(x)
            else:
                o[k] = f"{x & M32:#010x}"
        c["out"] = o
    CASES.append(c)


def _mask16(bits):
    """A 64-lane mask from 16 lane bits repeated."""
    m = bits & 0xFFFF
    return m | m << 16 | m << 32 | m << 48


def _lanes(vals):
    vals = list(vals)
    assert len(vals) == LANES, len(vals)
    return vals


U = [
    0,
    1,
    2,
    0x7FFFFFFF,
    0x80000000,
    0xFFFFFFFF,
    0xFFFF,
    0x10000,
    0xFF,
    0x100,
    0xFFFFFF,
    0x1000000,
    0x1F,
    0x20,
    0xDEADBEEF,
    0x12345678,
]
U2 = [
    0x12345678,
    0xDEADBEEF,
    0x20,
    0x1F,
    0x1000000,
    0xFFFFFF,
    0x100,
    0xFF,
    0x10000,
    0xFFFF,
    0xFFFFFFFF,
    0x80000000,
    0x7FFFFFFF,
    2,
    1,
    0,
]
U3 = [
    5,
    0xFFFFFFFE,
    0x80000001,
    3,
    0x7FFFFFFE,
    0x55555555,
    0xAAAAAAAA,
    4,
    0xF0F0F0F0,
    7,
    0x0F0F0F0F,
    8,
    0x13,
    0x24,
    0xCAFEBABE,
    0x01010101,
]


def _i32(x):
    return x - (1 << 32) if x & 0x80000000 else x


def _scalar_cases():
    pairs = [
        (0x7FFFFFFF, 1),
        (0x80000000, 0xFFFFFFFF),
        (5, 7),
        (0xFFFFFFFF, 1),
        (0x80000000, 1),
        (0x7FFFFFFF, 0xFFFFFFFF),
        (0, 0x80000000),
        (0x40000000, 0x40000000),
    ]
    for k, (x, y) in enumerate(pairs):
        a = (x + y) & M32
        _case(
            f"s_add_i32 {k}",
            "s_add_i32 s4, s20, s21",
            s={20: x, 21: y},
            scc=0,
            out={"s4": a, "scc": int((x >> 31 == y >> 31) and (x >> 31 != a >> 31))},
        )
        d = (x - y) & M32
        _case(
            f"s_sub_i32 {k}",
            "s_sub_i32 s4, s20, s21",
            s={20: x, 21: y},
            scc=1,
            out={"s4": d, "scc": int((x >> 31 != y >> 31) and (x >> 31 != d >> 31))},
        )
    # S_PACK_{LL,LH,HH}_B32_B16: D = {S1 half, S0 half}; SCC unchanged.
    for name, f in (
        ("ll", lambda x, y: (x & 0xFFFF) | (y & 0xFFFF) << 16),
        ("lh", lambda x, y: (x & 0xFFFF) | (y & 0xFFFF0000)),
        ("hh", lambda x, y: (x >> 16) | (y & 0xFFFF0000)),
    ):
        for x, y in ((0x12345678, 0x9ABCDEF0), (0xFFFF0001, 0x0002FFFF)):
            _case(
                f"s_pack_{name}_b32_b16 {x:#x} {y:#x}",
                f"s_pack_{name}_b32_b16 s4, s20, s21",
                s={20: x, 21: y},
                scc=1,
                out={"s4": f(x, y), "scc": 1},
            )

    # S_SEXT_I32_I8: D = sign-extend S0[7:0]; SCC unchanged.
    for x in (0x7F, 0x80, 0x1234_56FF, 0xFFFF_FF01, 0):
        _case(
            f"s_sext_i32_i8 {x:#x}",
            "s_sext_i32_i8 s4, s20",
            s={20: x},
            scc=1,
            out={"s4": (x & 0xFF) - (0x100 if x & 0x80 else 0), "scc": 1},
        )

    for d0, k in [
        (0x7FFFFFFF, 1),
        (0x7FFFFFFF, 0xFFFF),
        (0x80000000, 0xFFFF),
        (5, 0x8000),
        (0x10, 0x7FFF),
    ]:
        sk = k - 0x10000 if k & 0x8000 else k
        v = (d0 + sk) & M32
        sc = int((d0 >> 31 == (k >> 15) & 1) and (d0 >> 31 != v >> 31))
        _case(
            f"s_addk_i32 {d0:#x} {k:#x}",
            f"s_addk_i32 s4, {k:#x}",
            s={4: d0},
            scc=0,
            out={"s4": v, "scc": sc},
        )
        _case(
            f"s_mulk_i32 {d0:#x} {k:#x}",
            f"s_mulk_i32 s4, {k:#x}",
            s={4: d0},
            scc=1,
            out={"s4": (d0 * sk) & M32, "scc": 1},
        )
    for kind, op in [
        ("eq", "__eq__"),
        ("lg", "__ne__"),
        ("gt", "__gt__"),
        ("ge", "__ge__"),
        ("lt", "__lt__"),
        ("le", "__le__"),
    ]:
        for s0, k in [(0xFFFFFF01, 0xFF01), (0xFF01, 0xFF01), (0x180, 0x17F), (3, 0x8000)]:
            ki = k - 0x10000 if k & 0x8000 else k
            ri = getattr(_i32(s0), op)(ki)
            ru = getattr(s0, op)(k)
            _case(
                f"s_cmpk_{kind}_i32 {s0:#x} {k:#x}",
                f"s_cmpk_{kind}_i32 s20, {k:#x}",
                s={20: s0},
                scc=int(not ri),
                out={"scc": int(ri)},
            )
            _case(
                f"s_cmpk_{kind}_u32 {s0:#x} {k:#x}",
                f"s_cmpk_{kind}_u32 s20, {k:#x}",
                s={20: s0},
                scc=int(not ru),
                out={"scc": int(ru)},
            )

    def bfe_i32(x, y):
        off, w = y & 31, (y >> 16) & 0x7F
        t = (_i32(x) >> off) & (((1 << w) - 1) if w < 32 else M32) & M32
        if w == 0:
            return 0
        if w >= 32:
            return t
        t &= (1 << w) - 1
        return (t - (1 << w)) & M32 if t >> (w - 1) & 1 else t

    for x, y in [
        (0x12345678, 0x80004),
        (0xFFFF0000, 0x100010),
        (0x8000, 0x10000),
        (0x12345678, 0x10006),
        (0x80000000, 0x20001F),
        (0xDEADBEEF, 0x200000),
        (5, 0),
    ]:
        v = bfe_i32(x, y)
        _case(
            f"s_bfe_i32 {x:#x} {y:#x}",
            "s_bfe_i32 s4, s20, s21",
            s={20: x, 21: y},
            out={"s4": v, "scc": int(v != 0)},
        )

    def s64(lo, hi):
        return lo | hi << 32

    for x, y in [
        (0x8000_0000_1234_5678, 0x200000),
        (0x0000_0000_8000_0000, 0x200000),
        (0x1234_5678_9ABC_DEF0, 0x10_0020),
        (0xFFFF_0000_0000_0000, 0x10_0030),
        (0, 0x200000),
    ]:
        off, w = y & 63, (y >> 16) & 0x7F
        t = (x >> off) & ((1 << w) - 1) if w < 64 else x >> off
        u = t
        sx = x - (1 << 64) if x >> 63 else x
        t2 = (sx >> off) & ((1 << w) - 1) if w < 64 else (sx >> off) & M64
        if w == 0:
            i = 0
        elif w >= 64:
            i = t2 & M64
        else:
            i = (t2 - (1 << w)) & M64 if t2 >> (w - 1) & 1 else t2
        _case(
            f"s_bfe_u64 {x:#x} {y:#x}",
            "s_bfe_u64 s[4:5], s[20:21], s22",
            s={20: x & M32, 21: x >> 32, 22: y},
            out={"s4": u & M32, "s5": u >> 32, "scc": int(u != 0)},
        )
        _case(
            f"s_bfe_i64 {x:#x} {y:#x}",
            "s_bfe_i64 s[4:5], s[20:21], s22",
            s={20: x & M32, 21: x >> 32, 22: y},
            out={"s4": i & M32, "s5": i >> 32, "scc": int(i != 0)},
        )
    for x, n in [
        (0x8000_0000_0000_0000, 63),
        (0x8000_0000_0000_0000, 30),
        (0x7FFF_FFFF_FFFF_FFFF, 1),
        (1, 1),
        (0xF0, 68),
    ]:
        sx = x - (1 << 64) if x >> 63 else x
        v = (sx >> (n & 63)) & M64
        _case(
            f"s_ashr_i64 {x:#x} {n}",
            "s_ashr_i64 s[4:5], s[20:21], s22",
            s={20: x & M32, 21: x >> 32, 22: n},
            out={"s4": v & M32, "s5": v >> 32, "scc": int(v != 0)},
        )
    for x, b in [(1 << 40, 40), (1 << 40, 104), (1 << 40, 39), (0, 0)]:
        bit = x >> (b & 63) & 1
        _case(
            f"s_bitcmp1_b64 {b}",
            "s_bitcmp1_b64 s[20:21], s22",
            s={20: x & M32, 21: x >> 32, 22: b},
            out={"scc": bit},
        )
        _case(
            f"s_bitcmp0_b64 {b}",
            "s_bitcmp0_b64 s[20:21], s22",
            s={20: x & M32, 21: x >> 32, 22: b},
            out={"scc": 1 - bit},
        )
    for x in (1, 0x80000000, 0x12345678, 60):
        r = int(f"{x:032b}"[::-1], 2)
        _case(f"s_brev_b32 {x:#x}", "s_brev_b32 s4, s20", s={20: x}, scc=1, out={"s4": r, "scc": 1})
    x = 0x0123_4567_89AB_CDEF
    r = int(f"{x:064b}"[::-1], 2)
    _case(
        "s_brev_b64",
        "s_brev_b64 s[4:5], s[20:21]",
        s={20: x & M32, 21: x >> 32},
        out={"s4": r & M32, "s5": r >> 32},
    )
    _case("s_brev_b32 inline", "s_brev_b32 s4, -2", out={"s4": 0x7FFFFFFF})
    for name, fn in [
        ("nand", lambda a, b: ~(a & b)),
        ("nor", lambda a, b: ~(a | b)),
        ("xnor", lambda a, b: ~(a ^ b)),
    ]:
        for a, b in [(0xFFFF_FFFF_0000_0000, 0x0000_0000_FFFF_FFFF), (M64, M64), (0, 0)]:
            v = fn(a, b) & M64
            _case(
                f"s_{name}_b64 {a:#x} {b:#x}",
                f"s_{name}_b64 s[4:5], s[20:21], s[22:23]",
                s={20: a & M32, 21: a >> 32, 22: b & M32, 23: b >> 32},
                out={"s4": v & M32, "s5": v >> 32, "scc": int(v != 0)},
            )
    ops = {
        "andn1": lambda s, e: ~s & e,
        "andn2": lambda s, e: s & ~e,
        "orn1": lambda s, e: ~s | e,
        "orn2": lambda s, e: s | ~e,
        "nand": lambda s, e: ~(s & e),
        "nor": lambda s, e: ~(s | e),
        "xnor": lambda s, e: ~(s ^ e),
        "xor": lambda s, e: s ^ e,
    }
    for name, fn in ops.items():
        for sv, ev in [(0x0F0F_0F0F_FFFF_0000, 0x00FF_00FF_F0F0_F0F0), (M64, M64), (0, M64)]:
            new = fn(sv, ev) & M64
            _case(
                f"s_{name}_saveexec_b64 {sv:#x}",
                f"s_{name}_saveexec_b64 s[4:5], s[20:21]",
                s={20: sv & M32, 21: sv >> 32},
                exec_=ev,
                out={"s4": ev & M32, "s5": ev >> 32, "exec": new, "scc": int(new != 0)},
            )
            if name in ("andn1", "andn2"):
                _case(
                    f"s_{name}_wrexec_b64 {sv:#x}",
                    f"s_{name}_wrexec_b64 s[4:5], s[20:21]",
                    s={20: sv & M32, 21: sv >> 32},
                    exec_=ev,
                    out={"s4": new & M32, "s5": new >> 32, "exec": new, "scc": int(new != 0)},
                )
    _case(
        "s_andn2_saveexec_b64 into its source",
        "s_andn2_saveexec_b64 s[20:21], s[20:21]",
        s={20: 0xFFFF0000, 21: 0x0000FFFF},
        exec_=0x00FF00FF_00FF00FF,
        out={
            "s20": 0x00FF00FF,
            "s21": 0x00FF00FF,
            "exec": (0x0000FFFF_FFFF0000 & ~0x00FF00FF_00FF00FF) & M64,
            "scc": 1,
        },
    )
    _case(
        "s_setreg MODE FP_DENORM",
        [
            "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 3",
            "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0",
        ],
        out={},
    )
    _case(
        "s_setreg MODE DX10_CLAMP refused",
        "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 8, 1), 1",
        error="only the MODE register's FP_ROUND, FP_DENORM, FP16_OVFL and SCALAR_PREFETCH_EN "
        "fields are modelled",
    )
    _case(
        "src_shared_base and limit",
        ["s_mov_b64 s[4:5], src_shared_base", "s_mov_b64 s[6:7], src_private_limit"],
        out={"s4": 0, "s5": 0x10000, "s6": M32, "s7": 0x20000},
    )


def _vector_cases():

    def tri(name, fn, xs=U, ys=U2, zs=U3, text=None):
        _case(
            name,
            text or f"{name} v1, v8, v10, v12",
            v={X: _lanes(xs), Y: _lanes(ys), Z: _lanes(zs)},
            out={"v1": [fn(a, b, c) & M32 for a, b, c in zip(xs, ys, zs, strict=False)]},
        )

    def duo(name, fn, xs=U, ys=U2, text=None):
        _case(
            name,
            text or f"{name} v1, v8, v10",
            v={X: _lanes(xs), Y: _lanes(ys)},
            out={"v1": [fn(a, b) & M32 for a, b in zip(xs, ys, strict=False)]},
        )

    tri("v_or3_b32", lambda a, b, c: a | b | c)
    tri("v_xad_u32", lambda a, b, c: (a ^ b) + c)
    tri("v_bfi_b32", lambda a, b, c: (a & b) | (~a & c))
    tri("v_alignbit_b32", lambda a, b, c: (a << 32 | b) >> (c & 31))
    tri("v_alignbyte_b32", lambda a, b, c: (a << 32 | b) >> (8 * (c & 3)))
    tri("v_max3_u32", lambda a, b, c: max(a, b, c))
    tri("v_min3_u32", lambda a, b, c: min(a, b, c))
    tri("v_med3_u32", lambda a, b, c: sorted([a, b, c])[1])

    def i24(v):
        v &= 0xFFFFFF
        return v - (1 << 24) if v & 0x800000 else v

    tri("v_mad_i32_i24", lambda a, b, c: i24(a) * i24(b) + _i32(c))
    duo("v_mul_hi_i32", lambda a, b: (_i32(a) * _i32(b)) >> 32)
    duo(
        "v_mul_hi_i32_i24",
        lambda a, b: (i24(a) * i24(b)) >> 32,
        text="v_mul_hi_i32_i24_e32 v1, v8, v10",
    )
    duo(
        "v_mul_hi_u32_u24",
        lambda a, b: ((a & 0xFFFFFF) * (b & 0xFFFFFF)) >> 32,
        text="v_mul_hi_u32_u24_e32 v1, v8, v10",
    )
    _case(
        "v_bfrev_b32",
        "v_bfrev_b32_e32 v1, v8",
        v={X: _lanes(U)},
        out={"v1": [int(f"{a:032b}"[::-1], 2) for a in U]},
    )
    _case("v_bfrev_b32 inline", "v_bfrev_b32_e32 v1, 1", out={"v1": [0x80000000] * LANES})
    # 16-bit VOP2 ops: the high half is zeroed (GFX9, see zeroes_high16).
    sh = [0, 1, 15, 16, 17, 31, 3, 8, 0x8F, 4, 12, 2, 7, 9, 14, 5]
    duo("v_add_u16", lambda a, b: (a + b) & 0xFFFF, text="v_add_u16_e32 v1, v8, v10")
    duo("v_sub_u16", lambda a, b: (a - b) & 0xFFFF, text="v_sub_u16_e32 v1, v8, v10")
    duo("v_subrev_u16", lambda a, b: (b - a) & 0xFFFF, text="v_subrev_u16_e32 v1, v8, v10")

    def ashr16(a, b):
        y = b & 0xFFFF
        y = y - 0x10000 if y & 0x8000 else y
        return (y >> (a & 15)) & 0xFFFF

    duo("v_ashrrev_i16", ashr16, xs=sh, text="v_ashrrev_i16_e32 v1, v8, v10")
    duo(
        "v_lshrrev_b16",
        lambda a, b: (b & 0xFFFF) >> (a & 15),
        xs=sh,
        text="v_lshrrev_b16_e32 v1, v8, v10",
    )
    duo(
        "v_lshlrev_b16",
        lambda a, b: (b << (a & 15)) & 0xFFFF,
        xs=sh,
        text="v_lshlrev_b16_e32 v1, v8, v10",
    )
    for n in range(4):
        _case(
            f"v_cvt_f32_ubyte{n}",
            f"v_cvt_f32_ubyte{n}_e32 v1, v8",
            v={X: _lanes(U)},
            out={"v1": [_bits32(float((a >> (8 * n)) & 0xFF)) for a in U]},
        )
    i4 = list(range(16))
    _case(
        "v_cvt_off_f32_i4",
        "v_cvt_off_f32_i4 v1, v8",
        v={X: [k | 0xFFFFFFF0 * (k & 1) for k in i4]},
        out={"v1": [_bits32((k - 16 if k & 8 else k) / 16.0) for k in i4]},
    )

    # 64-bit integer ops.
    a64 = [
        0,
        1,
        0xFFFF_FFFF,
        0x1_0000_0000,
        M64,
        0x8000_0000_0000_0000,
        0x1234_5678_9ABC_DEF0,
        7,
        0xDEAD_BEEF_0000_0001,
        2,
        0x7FFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_0000_0000,
        3,
        0x10,
        0x100,
        0xAAAA,
    ]
    b64 = [
        5,
        M64,
        1,
        0xFFFF_FFFF,
        1,
        0x8000_0000_0000_0000,
        0x10,
        0x20,
        0x30,
        0x40,
        1,
        0x1_0000_0000,
        0xFFFF_FFFF_FFFF_FFF0,
        0,
        9,
        0x5555,
    ]
    shs = [0, 1, 2, 3, 4, 5, 7, 8, 12, 0xFFFFFFF9, 4, 1, 2, 3, 0, 6]
    _case(
        "v_lshl_add_u64",
        "v_lshl_add_u64 v[2:3], v[8:9], v12, v[10:11]",
        v={
            8: [x & M32 for x in a64],
            9: [x >> 32 for x in a64],
            10: [x & M32 for x in b64],
            11: [x >> 32 for x in b64],
            12: shs,
        },
        out={
            "v2": [
                ((x << (0 if (s & 7) > 4 else s & 7)) + y) & M32
                for x, y, s in zip(a64, b64, shs, strict=False)
            ],
            "v3": [
                (((x << (0 if (s & 7) > 4 else s & 7)) + y) & M64) >> 32
                for x, y, s in zip(a64, b64, shs, strict=False)
            ],
        },
    )
    _case(
        "v_lshl_add_u64 sgpr and inline",
        "v_lshl_add_u64 v[2:3], s[20:21], 2, 4",
        s={20: 0xFFFFFFFF, 21: 7},
        out={
            "v2": [((0x7FFFFFFFF << 2) + 4) & M32] * LANES,
            "v3": [((0x7FFFFFFFF << 2) + 4) >> 32] * LANES,
        },
    )
    _case(
        "v_mov_b64 vgpr",
        "v_mov_b64_e32 v[2:3], v[8:9]",
        v={8: _lanes(U), 9: _lanes(U2)},
        out={"v2": U, "v3": U2},
    )
    _case(
        "v_mov_b64 sgpr",
        "v_mov_b64_e32 v[2:3], s[20:21]",
        s={20: 0x11223344, 21: 0x55667788},
        out={"v2": [0x11223344] * LANES, "v3": [0x55667788] * LANES},
    )
    _case(
        "v_mov_b64 inline -1",
        "v_mov_b64_e32 v[2:3], -1",
        out={"v2": [M32] * LANES, "v3": [M32] * LANES},
    )
    _case(
        "v_mov_b64 literal",
        "v_mov_b64_e32 v[2:3], 0x80000000",
        out={"v2": [0x80000000] * LANES, "v3": [0] * LANES},
    )
    for signed in (False, True):
        name = "v_mad_i64_i32" if signed else "v_mad_u64_u32"
        xs, ys = U, U2
        c64 = b64
        res, carry = [], 0
        for k, (x, y, z) in enumerate(zip(xs, ys, c64, strict=False)):
            full = _i32(x) * _i32(y) + (z - (1 << 64) if z >> 63 else z) if signed else x * y + z
            res.append(full & M64)
            if (full >> 64) & 1:
                carry |= 1 << k
        _case(
            name,
            f"{name} v[2:3], s[4:5], v8, v10, v[12:13]",
            v={
                8: _lanes(xs),
                10: _lanes(ys),
                12: [z & M32 for z in c64],
                13: [z >> 32 for z in c64],
            },
            out={
                "v2": [r & M32 for r in res],
                "v3": [r >> 32 for r in res],
                "s4": _mask16(carry) & M32,
                "s5": _mask16(carry) >> 32,
            },
        )
    _case(
        "v_mad_u64_u32 inline -16 addend",
        "v_mad_u64_u32 v[2:3], s[4:5], v8, v8, -16",
        v={8: [3] * LANES},
        out={"v2": [(9 - 16) & M32] * LANES, "v3": [M32] * LANES, "s4": 0, "s5": 0},
    )
    _case(
        "v_mad_u64_u32 exec",
        "v_mad_u64_u32 v[2:3], vcc, v8, v10, 0",
        v={8: [M32] * LANES, 10: [M32] * LANES, 2: [0] * LANES, 3: [0] * LANES},
        exec_=_mask16(0x00FF),
        out={"v2": [1] * 8 + [0] * 8, "v3": [0xFFFFFFFE] * 8 + [0] * 8, "vcc": 0},
    )

    # fmaak / fmamk
    fa = [
        _bits32(x)
        for x in (
            1.5,
            -2.0,
            0.1,
            3e38,
            1e-40,
            -0.0,
            0.0,
            1.0,
            7.0,
            -1e-30,
            2.5,
            1e30,
            -3.0,
            0.5,
            1e-38,
            9.0,
        )
    ]
    fb = [
        _bits32(x)
        for x in (
            2.0,
            0.25,
            0.1,
            2.0,
            1e-5,
            0.0,
            -0.0,
            1.0,
            -7.0,
            1e-10,
            4.0,
            1e10,
            3.0,
            0.5,
            0.5,
            1.0 / 3,
        )
    ]
    k = 0x43BD0000
    _case(
        "v_fmaak_f32",
        "v_fmaak_f32 v1, v8, v10, 0x43bd0000",
        v={X: fa, Y: fb},
        out={"v1": [_fma32(a, b, k) for a, b in zip(fa, fb, strict=False)]},
    )
    _case(
        "v_fmamk_f32",
        "v_fmamk_f32 v1, v8, 0x4f800000, v10",
        v={X: fa, Y: fb},
        out={"v1": [_fma32(a, 0x4F800000, b) for a, b in zip(fa, fb, strict=False)]},
    )

    # Division: div_scale over special and boundary pairs.
    nd = [  # (numerator S2, denominator S1)
        (_bits32(1.0), _bits32(3.0)),
        (_bits32(0.0), _bits32(3.0)),
        (_bits32(5.0), _bits32(0.0)),
        (MAXF, _bits32(0.5)),
        (_bits32(1.0), MIND),
        (_bits32(1e-38), _bits32(3e38)),
        (_bits32(1.0), _bits32(1e38)),
        (MIND, _bits32(4.0)),
        (_bits32(2e-38), _bits32(1.0)),
        (_bits32(-7.0), _bits32(2.0)),
        (INF, _bits32(2.0)),
        (_bits32(2.0), INF),
        (QN, _bits32(1.0)),
        (_bits32(1.0), SN),
        (MAXF, MIND),
        (MINN, _bits32(3.0)),
    ]
    for which, s0 in (("denominator", 1), ("numerator", 2)):
        ds, m = [], 0
        for k2, (n, d) in enumerate(nd):
            r, vc = _div_scale(d if s0 == 1 else n, d, n)
            ds.append(r)
            m |= vc << k2
        src0 = "v10" if s0 == 1 else "v8"
        _case(
            f"v_div_scale_f32 {which}",
            f"v_div_scale_f32 v1, vcc, {src0}, v10, v8",
            v={X: [n for n, _ in nd], Y: [d for _, d in nd]},
            out={"v1": ds, "vcc": _mask16(m)},
        )
    fx = [
        _bits32(x)
        for x in (
            1.0,
            2.0,
            -3.0,
            1e-20,
            1e20,
            0.5,
            6.0,
            -0.25,
            1e-45,
            3e38,
            7.0,
            1.0,
            2.0,
            -2.0,
            5.0,
            0.1,
        )
    ]
    fy = [
        _bits32(x)
        for x in (
            3.0,
            0.5,
            2.0,
            1e-20,
            1e20,
            -4.0,
            0.0,
            8.0,
            1e-45,
            2.0,
            1.0,
            -0.0,
            2.0,
            3.0,
            1e-30,
            0.1,
        )
    ]
    fz = [
        _bits32(x)
        for x in (
            -1.0,
            1.0,
            0.0,
            1e-30,
            -1e20,
            2.0,
            1.0,
            0.0,
            1e-45,
            3e38,
            -7.0,
            -0.0,
            -4.0,
            6.0,
            1e-38,
            -0.01,
        )
    ]
    vm = 0b1010_0110_1100_0101
    _case(
        "v_div_fmas_f32",
        "v_div_fmas_f32 v1, v8, v10, v12",
        v={X: fx, Y: fy, Z: fz},
        vcc=_mask16(vm),
        out={
            "v1": [
                _div_fmas(a, b, c, vm >> k3 & 1)
                for k3, (a, b, c) in enumerate(zip(fx, fy, fz, strict=False))
            ]
        },
    )
    q = [
        _bits32(x)
        for x in (
            0.333,
            1.0,
            2.0,
            -5.0,
            7.0,
            1e-3,
            3.0,
            4.0,
            0.5,
            1.5,
            9.0,
            -2.0,
            2.5,
            6.0,
            1.0,
            8.0,
        )
    ]
    fixups = [  # (S1 denominator, S2 numerator)
        (_bits32(3.0), _bits32(1.0)),
        (QN, _bits32(1.0)),
        (_bits32(1.0), SN | 0x80000000),
        (0, 0x80000000),
        (INF, NINF),
        (0x80000000, _bits32(2.0)),
        (_bits32(2.0), INF),
        (INF, _bits32(2.0)),
        (_bits32(-2.0), 0),
        (MAXF, MIND),
        (_bits32(1.0), _bits32(9.0)),
        (_bits32(-1.0), _bits32(2.0)),
        (MIND, MAXF),
        (_bits32(1e30), _bits32(1e-30)),
        (_bits32(4.0), _bits32(-16.0)),
        (_bits32(0.125), _bits32(1.0)),
    ]
    _case(
        "v_div_fixup_f32",
        "v_div_fixup_f32 v1, v12, v10, v8",
        v={Z: q, Y: [d for d, _ in fixups], X: [n for _, n in fixups]},
        out={"v1": [_div_fixup(a, d, n) for a, (d, n) in zip(q, fixups, strict=False)]},
    )

    # f64: conversions, add, min/max, compares, class, rsq/rcp/sqrt.
    d64 = [
        _bits64(x)
        for x in (
            1.0,
            -2.5,
            1e-310,
            3.4e38,
            3.5e38,
            -0.0,
            0.1,
            2.0**-149,
            2.0**-150,
            1e300,
            7.0,
            0.5,
            -1e-320,
            123.456,
            2.0**31,
            -(2.0**31) - 1.0,
        )
    ]
    d64[14] = _bits64(2.0**31)
    qnan64, snan64 = 0x7FF8_0000_0000_0001, 0x7FF0_0000_0000_1234
    d64b = [
        _bits64(x)
        for x in (
            3.0,
            2.5,
            1e-310,
            -1.0,
            0.0,
            0.0,
            0.2,
            1.0,
            -0.0,
            -1e300,
            7.0,
            0.25,
            1e-320,
            -123.456,
            0.5,
            2.0,
        )
    ]
    d64b[10], d64b[11] = qnan64, snan64

    def lohi(vs):
        return [v & M32 for v in vs], [v >> 32 for v in vs]

    xl, xh = lohi(d64)
    yl, yh = lohi(d64b)

    def cvt_f32_f64(u):
        if _nan64(u):
            return (u >> 63) << 31 | 0x7FC00000 | ((u >> 29) & 0x3FFFFF)
        x = _f64(u)
        if math.isinf(x) or x == 0:
            return _bits32(x)
        return _r32(Fraction(x))

    _case(
        "v_cvt_f32_f64",
        "v_cvt_f32_f64_e32 v1, v[8:9]",
        v={8: xl, 9: xh},
        out={"v1": [cvt_f32_f64(u) for u in d64]},
    )
    _case(
        "v_cvt_f32_f64 neg",
        "v_cvt_f32_f64_e64 v1, -v[8:9]",
        v={8: xl, 9: xh},
        out={"v1": [cvt_f32_f64(u ^ 1 << 63) for u in d64]},
    )
    _case(
        "v_cvt_f32_f64 nan",
        "v_cvt_f32_f64_e32 v1, v[8:9]",
        v={8: [1] * LANES, 9: [0xFFF00000] * LANES},
        out={"v1": [0xFFC00000] * LANES},
    )

    def i32_of(u, signed):
        x = _f64(u)
        if math.isnan(x):
            return 0
        t = math.trunc(x) if not math.isinf(x) else x
        lo, hi = (-(2**31), 2**31 - 1) if signed else (0, 2**32 - 1)
        return int(min(max(t, lo), hi)) & M32

    _case(
        "v_cvt_i32_f64",
        "v_cvt_i32_f64_e32 v1, v[8:9]",
        v={8: xl, 9: xh},
        out={"v1": [i32_of(u, True) for u in d64]},
    )
    _case(
        "v_cvt_u32_f64",
        "v_cvt_u32_f64_e32 v1, v[8:9]",
        v={8: xl, 9: xh},
        out={"v1": [i32_of(u, False) for u in d64]},
    )
    f32s = [_bits32(x) for x in (1.0, -2.5, 1e-40, 3e38, 0.1, -0.0)] + [
        0x7F800000,
        0xFF800000,
        0x7FC00000,
        0x7F800001,
        0xFFC12345,
        1,
        0x80000001,
        0x7F7FFFFF,
        0x00800000,
        0x3EAAAAAB,
    ]

    def cvt_f64_f32(u):
        if _nan32(u):
            return (u >> 31) << 63 | 0x7FF8_0000_0000_0000 | (u & 0x3FFFFF) << 29
        return _bits64(_f32(u))

    r = [cvt_f64_f32(u) for u in f32s]
    _case(
        "v_cvt_f64_f32",
        "v_cvt_f64_f32_e32 v[2:3], v8",
        v={X: f32s},
        out={"v2": [x & M32 for x in r], "v3": [x >> 32 for x in r]},
    )
    r = [_bits64(float(_i32(u))) for u in U]
    _case(
        "v_cvt_f64_i32",
        "v_cvt_f64_i32_e32 v[2:3], v8",
        v={X: U},
        out={"v2": [x & M32 for x in r], "v3": [x >> 32 for x in r]},
    )
    r = [_bits64(float(u)) for u in U]
    _case(
        "v_cvt_f64_u32",
        "v_cvt_f64_u32_e32 v[2:3], v8",
        v={X: U},
        out={"v2": [x & M32 for x in r], "v3": [x >> 32 for x in r]},
    )

    def add64(a, b):
        for u in (a, b):
            if _nan64(u):
                return u | 1 << 51
        r = _f64(a) + _f64(b)
        return 0xFFF8_0000_0000_0000 if math.isnan(r) else _bits64(r)

    r = [add64(a, b) for a, b in zip(d64, d64b, strict=False)]
    _case(
        "v_add_f64",
        "v_add_f64 v[2:3], v[8:9], v[10:11]",
        v={8: xl, 9: xh, 10: yl, 11: yh},
        out={"v2": [x & M32 for x in r], "v3": [x >> 32 for x in r]},
    )

    def mul64(a, b):
        for u in (a, b):
            if _nan64(u):
                return u | 1 << 51
        r = _f64(a) * _f64(b)
        return 0xFFF8_0000_0000_0000 if math.isnan(r) else _bits64(r)

    r = [mul64(a, _bits64(2.0)) for a in d64]
    _case(
        "v_mul_f64 inline 2.0",
        "v_mul_f64 v[2:3], v[8:9], 2.0",
        v={8: xl, 9: xh},
        out={"v2": [x & M32 for x in r], "v3": [x >> 32 for x in r]},
    )
    r = [mul64(a, 0x3FC4_5F30_6DC9_C882) for a in d64]
    _case(
        "v_mul_f64 inline 1/(2pi)",
        "v_mul_f64 v[2:3], v[8:9], 0.15915494",
        v={8: xl, 9: xh},
        out={"v2": [x & M32 for x in r], "v3": [x >> 32 for x in r]},
    )
    r = [mul64(a, 0x3FF8_0000_0000_0000) for a in d64]
    _case(
        "v_mul_f64 literal",
        "v_mul_f64 v[2:3], v[8:9], 0x3ff80000",
        v={8: xl, 9: xh},
        out={"v2": [x & M32 for x in r], "v3": [x >> 32 for x in r]},
    )

    def minmax(a, b, mx):
        def snan(u):
            return _nan64(u) and not u >> 51 & 1

        if snan(a):
            return a | 1 << 51
        if snan(b):
            return b | 1 << 51
        if _nan64(a):
            return b
        if _nan64(b):
            return a
        z = {0, 1 << 63}
        if a in z and b in z and a != b:
            pos = a if a == 0 else b
            return pos if mx else (a if a != 0 else b)
        return (a if _f64(a) >= _f64(b) else b) if mx else (a if _f64(a) < _f64(b) else b)

    for mx in (True, False):
        nm = "v_max_f64" if mx else "v_min_f64"
        for flip in (False, True):
            p, q2 = (d64b, d64) if flip else (d64, d64b)
            r = [minmax(a, b, mx) for a, b in zip(p, q2, strict=False)]
            pl, ph = lohi(p)
            ql, qh = lohi(q2)
            _case(
                f"{nm}{' swapped' if flip else ''}",
                f"{nm} v[2:3], v[8:9], v[10:11]",
                v={8: pl, 9: ph, 10: ql, 11: qh},
                out={"v2": [x & M32 for x in r], "v3": [x >> 32 for x in r]},
            )

    def cmp64(kind, a, b):
        fa, fb = _f64(a), _f64(b)
        o = {
            "eq": fa == fb,
            "lg": fa < fb or fa > fb,
            "lt": fa < fb,
            "le": fa <= fb,
            "gt": fa > fb,
            "ge": fa >= fb,
        }
        if kind == "o":
            return not (math.isnan(fa) or math.isnan(fb))
        if kind == "u":
            return math.isnan(fa) or math.isnan(fb)
        if kind == "neq":
            return not o["eq"]
        if kind.startswith("n"):
            return not o[kind[1:]]
        return o[kind]

    for kind in (
        "eq",
        "lt",
        "le",
        "gt",
        "ge",
        "lg",
        "neq",
        "nge",
        "ngt",
        "nle",
        "nlt",
        "nlg",
        "o",
        "u",
    ):
        m = 0
        for k4, (a, b) in enumerate(zip(d64, d64b, strict=False)):
            m |= int(cmp64(kind, a, b)) << k4
        _case(
            f"v_cmp_{kind}_f64",
            f"v_cmp_{kind}_f64_e64 s[4:5], v[8:9], v[10:11]",
            v={8: xl, 9: xh, 10: yl, 11: yh},
            out={"s4": _mask16(m) & M32, "s5": _mask16(m) >> 32},
        )
    m = 0
    for k4, (a, b) in enumerate(zip(d64, d64b, strict=False)):
        m |= int(cmp64("lt", a, b)) << k4
    _case(
        "v_cmpx_lt_f64",
        "v_cmpx_lt_f64_e32 vcc, v[8:9], v[10:11]",
        v={8: xl, 9: xh, 10: yl, 11: yh},
        out={"exec": _mask16(m)},
    )

    def class64(u):
        neg, e, m2 = u >> 63, (u >> 52) & 0x7FF, u & ((1 << 52) - 1)
        if e == 0x7FF and m2:
            return 1 if m2 >> 51 else 0
        k = 0 if e == 0x7FF else 1 if e else 2 if m2 else 3
        return 2 + k if neg else 9 - k

    cl = [
        qnan64,
        snan64,
        0xFFF0 << 48,
        _bits64(-1.0),
        _bits64(-1e-310),
        1 << 63,
        0,
        _bits64(1e-310),
        _bits64(1.0),
        0x7FF0 << 48,
        _bits64(2.0),
        _bits64(-2.0),
        0,
        1 << 63,
        _bits64(3.0),
        qnan64 | 1 << 63,
    ]
    masks = [1 << class64(u) for u in cl]
    masks[10], masks[11], masks[12], masks[13] = 0x3FF, 0, 0x40, 0x40
    m = 0
    for k4, (u, mk) in enumerate(zip(cl, masks, strict=False)):
        m |= int(mk >> class64(u) & 1) << k4
    cll, clh = lohi(cl)
    _case(
        "v_cmp_class_f64",
        "v_cmp_class_f64_e64 s[4:5], v[8:9], v10",
        v={8: cll, 9: clh, 10: masks},
        out={"s4": _mask16(m) & M32, "s5": _mask16(m) >> 32},
    )

    # rcp / sqrt f64: correctly rounded; rsq: 1/sqrt (provisional, see ext.rs).
    pos = [
        _bits64(x)
        for x in (
            1.0,
            2.0,
            3.0,
            0.1,
            1e-310,
            1e300,
            4.0,
            7.0,
            0.5,
            1e-5,
            2.0**1000,
            9.0,
            1e-300,
            16.0,
            1.5,
            100.0,
        )
    ]
    pl, ph = lohi(pos)

    rcp = [_r64(Fraction(1) / Fraction(_f64(u))) for u in pos]
    sq = []
    for u in pos:
        # sqrt correctly rounded: Python's math.sqrt is correctly rounded (IEEE).
        sq.append(_bits64(math.sqrt(_f64(u))))
    # rsq as 1 / sqrt(x), two RNE roundings (the model's reading, provisional).
    rsq = [_bits64(1.0 / math.sqrt(_f64(u))) for u in pos]
    _case(
        "v_rcp_f64",
        "v_rcp_f64_e32 v[2:3], v[8:9]",
        v={8: pl, 9: ph},
        out={"v2": [x & M32 for x in rcp], "v3": [x >> 32 for x in rcp]},
    )
    _case(
        "v_sqrt_f64",
        "v_sqrt_f64_e32 v[2:3], v[8:9]",
        v={8: pl, 9: ph},
        out={"v2": [x & M32 for x in sq], "v3": [x >> 32 for x in sq]},
    )
    _case(
        "v_rsq_f64",
        "v_rsq_f64_e32 v[2:3], v[8:9]",
        v={8: pl, 9: ph},
        out={"v2": [x & M32 for x in rsq], "v3": [x >> 32 for x in rsq]},
    )
    spec = [_bits64(x) for x in (0.0, -0.0, math.inf, -math.inf, -1.0)] + [qnan64] * 11
    sl, sh2 = lohi(spec)
    rr = [_bits64(math.inf), _bits64(-math.inf), 0, 1 << 63, _bits64(-1.0)] + [qnan64] * 11
    _case(
        "v_rcp_f64 specials",
        "v_rcp_f64_e32 v[2:3], v[8:9]",
        v={8: sl, 9: sh2},
        out={"v2": [x & M32 for x in rr], "v3": [x >> 32 for x in rr]},
    )
    rr = [0, 1 << 63, _bits64(math.inf), 0xFFF8_0000_0000_0000, 0xFFF8_0000_0000_0000] + [
        qnan64
    ] * 11
    _case(
        "v_sqrt_f64 specials",
        "v_sqrt_f64_e32 v[2:3], v[8:9]",
        v={8: sl, 9: sh2},
        out={"v2": [x & M32 for x in rr], "v3": [x >> 32 for x in rr]},
    )

    # SDWA.
    w0 = [
        0x1234_8765,
        0xFFFF_0001,
        0x0000_FFFF,
        0x8000_7FFF,
        0x00FF_FF00,
        0xDEAD_BEEF,
        0,
        0xFFFF_FFFF,
        0x0001_0002,
        0x7F80_80FF,
        0x1111_2222,
        0x8001_8001,
        0x00AB_CD00,
        0x55AA_AA55,
        0x4000_C000,
        0x0F0F_F0F0,
    ]
    w1 = U2

    def sel(v, s, sext=False):
        off, bits = {
            0: (0, 8),
            1: (8, 8),
            2: (16, 8),
            3: (24, 8),
            4: (0, 16),
            5: (16, 16),
            6: (0, 32),
        }[s]
        x = (v >> off) & ((1 << bits) - 1)
        if sext and bits < 32 and x >> (bits - 1) & 1:
            x -= 1 << bits
        return x & M32

    names = {
        0: "BYTE_0",
        1: "BYTE_1",
        2: "BYTE_2",
        3: "BYTE_3",
        4: "WORD_0",
        5: "WORD_1",
        6: "DWORD",
    }
    for op, fn in [
        ("and", lambda a, b: a & b),
        ("or", lambda a, b: a | b),
        ("xor", lambda a, b: a ^ b),
    ]:
        for s0 in (4, 5, 1):
            _case(
                f"v_{op}_b32_sdwa src0 {names[s0]}",
                f"v_{op}_b32_sdwa v1, v8, v10"
                f" dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:{names[s0]} src1_sel:DWORD",
                v={X: w0, Y: w1},
                out={"v1": [fn(sel(a, s0), b) for a, b in zip(w0, w1, strict=False)]},
            )
    _case(
        "v_xor_b32_sdwa sext src1",
        "v_xor_b32_sdwa v1, v8, sext(v10)"
        " dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_0",
        v={X: w1, Y: w0},
        out={"v1": [a ^ sel(b, 4, True) for a, b in zip(w1, w0, strict=False)]},
    )
    _case(
        "v_lshlrev_b32_sdwa",
        "v_lshlrev_b32_sdwa v1, 16, v10"
        " dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:WORD_1",
        v={Y: w0},
        out={"v1": [(sel(b, 5) << 16) & M32 for b in w0]},
    )
    _case(
        "v_and_b32_sdwa sgpr src1",
        "v_and_b32_sdwa v1, v8, s20"
        " dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:DWORD",
        v={X: w0},
        s={20: 0xFF00FF},
        out={"v1": [sel(a, 5) & 0xFF00FF for a in w0]},
    )
    vm2 = 0b0110_1001_1100_0011
    _case(
        "v_cndmask_b32_sdwa",
        "v_cndmask_b32_sdwa v1, v8, v10, vcc"
        " dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:DWORD",
        v={X: w0, Y: w1},
        vcc=_mask16(vm2),
        out={
            "v1": [
                b if vm2 >> k5 & 1 else sel(a, 5)
                for k5, (a, b) in enumerate(zip(w0, w1, strict=False))
            ]
        },
    )
    m = 0
    for k5, (a, b) in enumerate(zip(w0, [sel(x, 5) for x in w0], strict=False)):
        m |= int(sel(a, 5) == b) << k5
    eqv = [sel(x, 5) if k5 % 3 else 7 for k5, x in enumerate(w0)]
    m = 0
    for k5, (a, b) in enumerate(zip(w0, eqv, strict=False)):
        m |= int(sel(a, 5) == b) << k5
    _case(
        "v_cmp_eq_u32_sdwa",
        "v_cmp_eq_u32_sdwa s[4:5], v8, v10 src0_sel:WORD_1 src1_sel:DWORD",
        v={X: w0, Y: eqv},
        out={"s4": _mask16(m) & M32, "s5": _mask16(m) >> 32},
    )

    def f16_to_f32(h):
        import numpy as np

        return (
            _bits32(float(np.frombuffer(struct.pack("<H", h), dtype=np.float16)[0]))
            if (h >> 10) & 0x1F != 0x1F or not h & 0x3FF
            else (h >> 15) << 31 | 0x7FC00000 | (h & 0x3FF) << 13
        )

    _case(
        "v_cvt_f32_f16_sdwa WORD_1",
        "v_cvt_f32_f16_sdwa v1, v8 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1",
        v={
            X: [
                0x3C00_0000,
                0xC000_1234,
                0x7C00_0000,
                0x0001_FFFF,
                0x7BFF_0000,
                0x8000_0000,
                0x3555_0000,
                0x0400_0000,
                0x5640_0000,
                0xBC00_0000,
                0x3800_0000,
                0x4900_0000,
                0x0000_0000,
                0x3C01_0000,
                0xFC00_0000,
                0x4248_0000,
            ]
        },
        out={
            "v1": [
                f16_to_f32(h)
                for h in (
                    0x3C00,
                    0xC000,
                    0x7C00,
                    0x0001,
                    0x7BFF,
                    0x8000,
                    0x3555,
                    0x0400,
                    0x5640,
                    0xBC00,
                    0x3800,
                    0x4900,
                    0,
                    0x3C01,
                    0xFC00,
                    0x4248,
                )
            ]
        },
    )
    old = [0xAAAA_AAAA] * LANES
    _case(
        "v_and_b32_sdwa dst WORD_1 preserve",
        "v_and_b32_sdwa v1, v8, v10"
        " dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:DWORD src1_sel:DWORD",
        v={X: w0, Y: w1, 1: old},
        out={
            "v1": [
                (0xAAAA_AAAA & 0xFFFF) | ((a & b) & 0xFFFF) << 16
                for a, b in zip(w0, w1, strict=False)
            ]
        },
    )
    _case(
        "v_and_b32_sdwa dst BYTE_1 sext",
        "v_and_b32_sdwa v1, v8, v10"
        " dst_sel:BYTE_1 dst_unused:UNUSED_SEXT src0_sel:DWORD src1_sel:DWORD",
        v={X: w0, Y: w1, 1: old},
        out={
            "v1": [
                (((a & b) & 0xFF) << 8) | (0xFFFF0000 if (a & b) & 0x80 else 0)
                for a, b in zip(w0, w1, strict=False)
            ]
        },
    )
    _case(
        "v_or_b32_sdwa dst WORD_0 pad",
        "v_or_b32_sdwa v1, v8, v10"
        " dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD",
        v={X: w0, Y: w1, 1: old},
        out={"v1": [(a | b) & 0xFFFF for a, b in zip(w0, w1, strict=False)]},
    )

    # ds_swizzle (no LDS memory: data from other lanes).
    lane_vals = list(range(100, 116))

    def swz(off, i):
        if off >= 0xE000:
            mask = off & 0x1F
            j = int(f"{i & 0x1F:05b}"[::-1], 2) >> bin(mask).count("1")
            return j | (i & mask) | (i & 0x20)
        if off >= 0xC000:
            mask, rot = off & 0x1F, (off >> 5) & 0x1F
            if off >> 10 & 1:
                rot = -rot
            j = (i & mask) | ((i + rot) & ~mask)
            return (j & 0x1F) | (i & 0x20)
        if off >> 15 & 1:
            return (i & ~3) + (off >> (2 * (i & 3)) & 3)
        a, o, x = off & 0x1F, (off >> 5) & 0x1F, (off >> 10) & 0x1F
        return ((((i & 0x1F) & a) | o) ^ x) | (i & 0x20)

    for text, off in [
        ("swizzle(SWAP,1)", 0x1F | 1 << 10),
        ("swizzle(SWAP,8)", 0x1F | 8 << 10),
        ("swizzle(REVERSE,4)", 0x1F | 3 << 10),
        ("swizzle(BROADCAST,4,2)", 0x1C | 2 << 5),
        ("swizzle(QUAD_PERM,3,2,1,0)", 0x8000 | 3 | 2 << 2 | 1 << 4),
        ("0x801b", 0x801B),
        ('swizzle(BITMASK_PERM,"01pip")', 0b00111 | 0b01000 << 5 | 0b00010 << 10),
        ("swizzle(ROTATE,0,1)", 0xC000 | 1 << 5),
        ("swizzle(FFT,0)", 0xE000),
    ]:
        # 16 lanes of values repeat over 64 lanes: lane i holds 100 + (i mod 16).
        res = [100 + swz(off, i) % 16 for i in range(64)]
        _case(
            f"ds_swizzle_b32 {text}",
            [f"ds_swizzle_b32 v1, v8 offset:{text}", "s_waitcnt lgkmcnt(0)"],
            v={X: lane_vals},
            out={"v1": res},
        )
    _case(
        "ds_swizzle_b32 inactive source lane",
        ["ds_swizzle_b32 v1, v8 offset:swizzle(SWAP,4)", "s_waitcnt lgkmcnt(0)"],
        v={X: lane_vals, 1: [0xEEEE] * LANES},
        exec_=_mask16(0x0F0F),
        out={"v1": [0 if i % 8 < 4 else 0xEEEE for i in range(16)]},
    )

    # V_ADD_I32 / V_SUB_I32: wrapping, or with clamp saturated to the i32 range.
    def i32(x):
        x &= M32
        return x - (1 << 32) if x >> 31 else x

    xa = [0x7FFF_FFF0, 0x8000_0005, 5, 0xFFFF_FFFF, 0, 0x4000_0000, 7, 0x8000_0000] * 2
    ya = [0x20, 0x10, 9, 1, 0x8000_0000, 0x4000_0000, 0xFFFF_FFF9, 1] * 2
    for op, f in (("add", lambda a, b: a + b), ("sub", lambda a, b: a - b)):
        _case(
            f"v_{op}_i32",
            f"v_{op}_i32 v1, v8, v10",
            v={X: xa, Y: ya},
            out={"v1": [f(i32(a), i32(b)) & M32 for a, b in zip(xa, ya, strict=True)]},
        )
        _case(
            f"v_{op}_i32 clamp",
            f"v_{op}_i32 v1, v8, v10 clamp",
            v={X: xa, Y: ya},
            out={
                "v1": [
                    max(-(1 << 31), min((1 << 31) - 1, f(i32(a), i32(b)))) & M32
                    for a, b in zip(xa, ya, strict=True)
                ]
            },
        )

    # V_FFBL_B32 / V_FFBH_U32: lowest set bit / zeros above the highest; -1 for 0.
    xs = [0, 1, 0x80000000, 0x00F0_0000, 0xFFFFFFFF, 0x12345678, 0x100, 0x7FFF_FFFF]
    _case(
        "v_ffbl_b32",
        "v_ffbl_b32_e32 v1, v8",
        v={X: xs * 2},
        out={"v1": [((x & -x).bit_length() - 1) if x else M32 for x in xs] * 2},
    )
    _case(
        "v_ffbh_u32",
        "v_ffbh_u32_e32 v1, v8",
        v={X: xs * 2},
        out={"v1": [(32 - x.bit_length()) if x else M32 for x in xs] * 2},
    )

    # V_CMP_LT_I16 under SDWA: the selected halves compared as signed 16-bit.
    a = [0x7FFF_0001, 0x8000_0000, 0x0001_0000, 0xFFFF_0005] * 4
    b = [0x0000_0002, 0x0000_7FFF, 0x0000_0001, 0x0000_0004] * 4
    want = [
        (((x >> 16) ^ 0x8000) - 0x8000) < (((y & 0xFFFF) ^ 0x8000) - 0x8000)
        for x, y in zip(a, b, strict=True)
    ]
    _case(
        "v_cmp_lt_i16_sdwa WORD_1 vs DWORD",
        "v_cmp_lt_i16_sdwa vcc, v8, v10 src0_sel:WORD_1 src1_sel:DWORD",
        v={X: a, Y: b},
        out={"vcc": _mask16(sum(1 << i for i, t in enumerate(want) if t))},
    )

    # V_CVT_F16_F32 under SDWA: the f16 (RNE) placed by dst_sel, the rest kept.
    f32s = [0x3F800000, 0x40490FDB, 0xC0000000, 0x33800000, 0x7F800000, 0x477FE000, 0x3EAAAAAB, 0]
    _case(
        "v_cvt_f16_f32_sdwa WORD_1 preserve",
        "v_cvt_f16_f32_sdwa v1, v8 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:DWORD",
        v={X: f32s * 2, 1: [0xAAAA_AAAA] * LANES},
        out={
            "v1": [
                (0xAAAA) | (h << 16)
                for h in [0x3C00, 0x4248, 0xC000, 0x0001, 0x7C00, 0x7BFF, 0x3555, 0]
            ]
            * 2
        },
    )

    # S_SETVSKIP: VSKIP = S0[S1[4:0]]; while set, vector instructions do not issue.
    _case(
        "s_setvskip skips vector instructions",
        [
            "s_mov_b32 s2, 4",
            "s_setvskip s2, 2",
            "v_mov_b32 v1, 5",
            "s_mov_b32 s3, 9",
            "s_setvskip 0, 0",
            "v_mov_b32 v2, 7",
        ],
        v={1: 0x11, 2: 0x22},
        out={"v1": [0x11] * 16, "v2": [7] * 16, "s3": 9},
    )

    # ds_permute_b32 (forward permute, no LDS memory): each active lane sends its
    # data to lane (address + offset) / 4 mod 64, the highest-numbered sender
    # winning; a lane nothing was sent to gets 0. The data is the lane id + 0x100.
    addr = [0, 0, 12, 4, 60, 124, 252, 8, 16, 20, 24, 28, 32, 36, 40, 44]
    tmp = [0] * 64
    for i in range(64):
        tmp[(addr[i % 16] + 4) // 4 % 64] = 0x100 + i
    _case(
        "ds_permute_b32 highest sender wins, unsent lanes get 0",
        [
            "v_mbcnt_lo_u32_b32 v7, -1, 0",
            "v_mbcnt_hi_u32_b32 v7, -1, v7",
            "v_add_u32 v8, 0x100, v7",
            "ds_permute_b32 v1, v9, v8 offset:4",
            "s_waitcnt lgkmcnt(0)",
        ],
        v={9: addr},
        out={"v1": tmp},
    )


def main():
    """Writes (or with --check compares) the golden file."""
    _scalar_cases()
    _vector_cases()
    doc = {
        "notation": (
            "Generated by tools/emu_cdna_reference.py (an independent model of the "
            "CDNA4 ISA guide's pseudocode). Each case runs `text` through its target's "
            "reader on one wave of 64 lanes at the target's facts. v: VGPR -> 16 or 64 "
            "lane values (lane l holds value l mod n) or one value for all; s: SGPR -> "
            "value; vcc / exec: 64-bit masks; scc. out: the same keys after the run (v "
            "checked on all 64 lanes); error: a substring of the run's error."
        ),
        "cases": CASES,
    }
    text = json.dumps(doc, indent=1) + "\n"
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT} differs from the reference model's cases")
            return 1
        return 0
    OUT.write_text(text)
    print(f"wrote {len(CASES)} cases to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

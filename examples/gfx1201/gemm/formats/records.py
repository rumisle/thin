"""The scale records of the GGUF types (and compressed-tensors NVFP4), decoded in the kernel.

A converted GGUF tensor keeps each block's scale bytes as they are, one record a block in the plane
H (gguf.py), so it reads exactly the file's bytes. The kernel loads a lane's record bytes and makes
each group's (a, b) pair, W = a q + b (b = -offset a for a fixed offset):

    q2_k  record 20 B: scales[16] (sc | m << 4), d, dmin      a = d sc,        b = -dmin m
    q3_k  record 14 B: scales[12] (6-bit, biased 32), d       a = d (sc - 32), b = -4 a
    q4_k  record 16 B: d, dmin, scales[12] (6-bit sc and m)   a = d sc,        b = -dmin m
    q5_k  as q4_k
    q6_k  record 18 B: scales[16] (int8), d                   a = d sc,        b = -32 a
    iq4_xs  record 8 B: d, scales_h, scales_l[4]              a = d (ls - 32)
    q4_0 .. q8_0, iq4_nl, tq2_0: d (and m) a block            a = d (b = m)
    mxfp4  e8m0                                               a = 2^(e - 128)
    nvfp4  ue4m3 a 16                                         a = e4m3(byte) / 2
    nvfp4ct  (compressed-tensors) e4m3 a 16                   a = e4m3(byte) GS (an argument)
    the I-quants: d and their side bytes (formats/grid.py makes their scales)

a and b are computed in f32 (exact: an f16 times an integer of at most 8 bits) and rounded once to
the activation's 16-bit type. Each format is one Record object in RECORDS: its registers, its loads
and its (a, b).

The GGUF types. Each type's block (`bytes` for `k` weights) splits into the codes, which the
converter puts in the code planes (B, and B2 for the split forms), and the scale bytes, which are
kept as they are: a type's record is the concatenation of its block's `record` byte ranges, one
record a block, in the plane H (formats.records decodes it). So a converted GGUF tensor reads
exactly the file's bytes. `form` is the code planes' form, `group` the k of one (a, b) pair the
record makes, and `offset` the codes' offset folded into b (b = -offset a; None: the record has a
min).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from examples.gfx1201.gemm.epilogue import to_half
from thin.dsl import O, cvt_f32, i32, select, unpack

# ================================================================================================
# The GGUF types as the family stores them
# ================================================================================================


@dataclass(frozen=True)
class GgufType:
    """One GGUF type's block geometry and its record (see the module's docstring)."""

    name: str
    bytes: int
    k: int
    record: tuple
    form: str
    group: int
    offset: int | None

    @property
    def record_bytes(self) -> int:
        """A record's bytes."""
        return sum(b - a for a, b in self.record)

    def blocks(self, raw: np.ndarray) -> np.ndarray:
        """[rows][blocks][bytes] of [rows][blocks * bytes] uint8."""
        return raw.reshape(raw.shape[0], -1, self.bytes)

    def records(self, raw: np.ndarray) -> np.ndarray:
        """The records of [rows][blocks * bytes] uint8 blocks, flat: the H plane."""
        blk = self.blocks(raw)
        h = np.concatenate([blk[..., a:b] for a, b in self.record], axis=-1)
        return np.ascontiguousarray(h).reshape(-1)


def _t(name, size, k, record, form, group, offset):
    return name, GgufType(name, size, k, record, form, group, offset)


TYPES = dict(
    [
        # the k-quants: two-level scales (sub-scales and mins of 6 / 8 / 4 bits)
        _t("q2_k", 84, 256, ((0, 16), (80, 84)), "w2", 16, None),  # scales[16], d, dmin
        _t("q3_k", 110, 256, ((96, 110),), "w3", 16, 4),  # scales[12], d
        _t("q4_k", 144, 256, ((0, 16),), "w4", 32, None),  # d, dmin, scales[12]
        _t("q5_k", 176, 256, ((0, 16),), "w5", 32, None),
        _t("q6_k", 210, 256, ((192, 210),), "w6", 16, 32),  # scales int8[16], d
        # the block types: a record a block of 32
        _t("q4_0", 18, 32, ((0, 2),), "w4", 32, 8),  # d
        _t("q4_1", 20, 32, ((0, 4),), "w4", 32, None),  # d, m: b = m
        _t("q5_0", 22, 32, ((0, 2),), "w5", 32, 16),
        _t("q5_1", 24, 32, ((0, 4),), "w5", 32, None),
        _t("q8_0", 34, 32, ((0, 2),), "w8g", 32, 128),  # d (codes stored q + 128)
        _t("iq4_nl", 18, 32, ((0, 2),), "w4", 32, 0),  # d (codes into the table)
        _t("mxfp4", 17, 32, ((0, 1),), "w4", 32, 0),  # e8m0: a = 2^(e - 128) (the table)
        _t("iq4_xs", 136, 256, ((0, 8),), "w4", 32, 0),  # d, scales_h, scales_l[4]
        _t("nvfp4", 36, 64, ((0, 4),), "w4", 16, 0),  # ue4m3 a 16: a = e4m3(byte) / 2
        _t("tq2_0", 66, 256, ((64, 66),), "w2", 256, 1),  # d: codes q - 1
        # the I-quants: d and side bytes a 32-block (their sub-scales are in the codes: iqgrid)
        _t("iq2_xxs", 66, 256, ((0, 2),), "w2", 32, 0),  # d
        _t("iq3_xxs", 98, 256, ((0, 2),), "w3", 32, 0),
        _t("iq2_xs", 74, 256, ((0, 2), (66, 74)), "w2", 32, 0),  # d, scales[8]
        _t("iq2_s", 82, 256, ((0, 2), (66, 74), (74, 82)), "w2", 32, 0),  # d, qh[8], scales[8]
        _t("iq3_s", 110, 256, ((0, 2), (66, 74), (106, 110)), "w3", 32, 0),  # d, qh, scales[4]
        _t("iq1_s", 50, 256, ((0, 2), (34, 50)), "w1", 32, 0),  # d, qh u16[8]
        _t("iq1_m", 56, 256, ((48, 56), (32, 48)), "w1", 32, 0),  # scales u16[4] (d), qh u16[8]
    ]
)
# converted to another type's records: TQ1_0 (54 B) to TQ2_0's
TQ1_0_BYTES = 54


# ================================================================================================
# The records' decode
# ================================================================================================

# record bytes, group, the codes' offset folded into b (None: a min), form, span (k a record)
SPEC = {n: (t.record_bytes, t.group, t.offset, t.form, t.k) for n, t in TYPES.items()}
SPEC["nvfp4ct"] = (2, 16, 0, "w4", 32)  # compressed-tensors NVFP4: e4m3 bytes a 16


def _load(b, x, rec, base, **kw):

    b.emit(O.global_load(x, rec, base, **kw))


def _jadr(b, rec, j):
    return b.v.u32(rec + j, name="kadr")


def _f16(b, x, at, name):

    return b.v.f32(unpack(x, "f16", at=at), name=name)


def _byte(b, x, t, signed=False):
    """Byte t of x (u32, or i32 sign-extended)."""
    v = b.v
    y = v.i32(name="ksc") if signed else v.u32(name="kbyte")
    b.emit(O.op("v_bfe_i32" if signed else "v_bfe_u32", y, x, 8 * t, 8))
    return y


def _jt(b, j, t):
    return b.v.u32(j + t, name="kj") if t else j


def _magic2(ks, two):
    """The f16 pair (1024 + byte 0, 1024 + byte 1) of a dword's two low bytes."""
    w = ks.b.v.u32(name="km2")
    ks.b.emit(O.op("v_perm_b32", w, ks.magic, two, 0x04010400))
    return w


def _ab_pairs(b, a2, b2):
    """The (a, b) dwords of groups 0 and 1 from the f16 pairs (a0, a1) and (b0, b1)."""
    v = b.v
    out = []
    for sel in (0x05040100, 0x07060302):
        w = v.u32(name="kab")
        b.emit(O.op("v_perm_b32", w, b2, a2, sel))
        out.append(w)
    return out


def _dd(b, x, hi):
    """The f16 pair (h, h) of half hi of x."""
    w = b.v.u32(name="kdd")
    b.emit(O.op("v_perm_b32", w, x, x, 0x03020302 if hi else 0x01000100))
    return w


F16 = {"m1056": 0xE420E420, "m1024": 0xE400E400, "m4": 0xC400C400}  # (f16 pairs: -1056, -1024, -4)


class Record:
    """One format's record: `regs` dwords a lane block, whether it keeps the group index j."""

    regs = 1
    keeps_j = False  # (j kept in its own register from fetch to ab)
    uses_j = False  # (fetch or ab reads j)

    def fetch(self, ks, x, base, rec, j, two) -> None:
        """Load the record at byte rec for groups j .. (two: 1 or 2 bytes of the groups')."""
        raise NotImplementedError

    def ab(self, ks, x, j, t) -> tuple:
        """Group j + t's f32 a, and b (None: the offset's)."""
        raise NotImplementedError

    def d16(self, ks, x):
        """The record's d: f16, in the low half of the register returned."""
        return x[0]

    def d32(self, ks, x):
        """The record's d in f32."""
        return _f16(ks.b, self.d16(ks, x), 0, "kd")

    consts = ()  # (pairs16's f16 pair constants: SGPRs, set up once)

    def pairs16(self, ks, x, j):
        """Groups j and j + 1's f16 (a, b) dwords at once (packed f16 ops), or None: per group."""
        return None


class Own(Record):
    """A record a group: d (f16, and m with a min), or MXFP4's e8m0 byte."""

    def fetch(self, ks, x, base, rec, j, two):
        """Its loads (see the class)."""
        _load(ks.b, x[0], rec, base, **({} if ks.size == 4 else {"bytes": ks.size}))

    def ab(self, ks, x, j, t):
        """Group j + t's (a, b) (see the class)."""
        b = ks.b
        if ks.fmt == "mxfp4":  # 2^(e - 128) as an f32's bits: (e - 1) << 23 (e >= 2)
            av = b.v.f32(name="ka")
            b.emit(O.op("v_lshlrev_b32", av, 23, b.v.u32(x[0] - 1, name="ke")))
        else:
            av = _f16(b, x[0], 0, "ka")
        return av, (_f16(b, x[0], 1, "kb") if ks.offset is None else None)


class IQ4XS(Record):
    """IQ4_XS: ls of group j = scales_l nibble j | scales_h bits 2 j << 4; a = d (ls - 32)."""

    regs, keeps_j, uses_j = 2, True, True

    def fetch(self, ks, x, base, rec, j, two):
        """Its loads (see the class)."""
        for e in range(2):  # the whole record: 8 B, 8-aligned
            _load(ks.b, x[e], rec, base, offset=4 * e)

    def ab(self, ks, x, j, t):
        """Group j + t's (a, b) (see the class)."""
        b, v = ks.b, ks.b.v
        jt = _jt(b, j, t)
        lo = v.u32(name="klo")
        b.emit(O.op("v_bfe_u32", lo, x[1], v.u32(jt << 2, name="kat"), 4))
        hi2 = v.u32(name="khi")
        b.emit(O.op("v_bfe_u32", hi2, x[0], v.u32(16 + (jt << 1), name="kat"), 2))
        d = _f16(b, x[0], 0, "kd")
        return v.f32(d * cvt_f32(i32(lo | (hi2 << 4)) - 32), name="ka"), None


class Q45K(Record):
    """Q4_K / Q5_K: 6-bit sc and m of group j (ggml's get_scale_min_k4); a = d sc, b = -dmin m."""

    regs, keeps_j, uses_j = 4, True, True

    def fetch(self, ks, x, base, rec, j, two):
        """Its loads (see the class)."""
        for e in range(4):  # the whole record: 16 B, 16-aligned
            _load(ks.b, x[e], rec, base, offset=4 * e)

    def ab(self, ks, x, j, t):
        """Group j + t's (a, b) (see the class)."""
        b, v = ks.b, ks.b.v
        d, dm = _f16(b, x[0], 0, "kd"), _f16(b, x[0], 1, "kdm")
        jt = _jt(b, j, t)
        i8 = v.u32((jt & 3) * 8, name="ki8")
        bytes_ = []
        for e in (1, 2, 3):
            y = v.u32(name="kbyte")
            b.emit(O.op("v_bfe_u32", y, x[e], i8, 8))
            bytes_.append(y)
        qa, qb, qc = bytes_  # bytes i of q[0..3], q[4..7], q[8..11]
        hi = jt >= 4
        sc = v.u32(select(hi, (qc & 15) | ((qa >> 6) << 4), qa & 63), name="ksc")
        mn = v.u32(select(hi, (qc >> 4) | ((qb >> 6) << 4), qb & 63), name="kmn")
        return v.f32(d * cvt_f32(sc), name="ka"), v.f32(0.0 - dm * cvt_f32(mn), name="kb")


class Q2K(Record):
    """Q2_K: byte j = sc | m << 4, (d, dmin) at 16; a = d sc, b = -dmin m."""

    regs, uses_j = 2, True

    def fetch(self, ks, x, base, rec, j, two):
        """Its loads (see the class)."""
        _load(ks.b, x[0], _jadr(ks.b, rec, j), base, bytes=two)
        _load(ks.b, x[1], rec, base, offset=16)

    def ab(self, ks, x, j, t):
        """Group j + t's (a, b) (see the class)."""
        b, v = ks.b, ks.b.v
        byte = _byte(b, x[0], t)
        d, dm = _f16(b, x[1], 0, "kd"), _f16(b, x[1], 1, "kdm")
        av = v.f32(d * cvt_f32(byte & 15), name="ka")
        return av, v.f32(0.0 - dm * cvt_f32(byte >> 4), name="kb")

    consts = ("m1024",)

    def pairs16(self, ks, x, j):
        """Both groups (bytes 0, 1): a = d sc, b = -dmin m, each one rounding (as ab's)."""
        b, v = ks.b, ks.b.v
        sc = _magic2(ks, v.u32(x[0] & 0x0F0F, name="ksc2"))
        mn = _magic2(ks, v.u32((x[0] >> 4) & 0x0F0F, name="kmn2"))
        a2, b2 = v.u32(name="ka2"), v.u32(name="kb2")
        b.emit(O.op("v_pk_add_f16", sc, sc, ks.k["m1024"]))
        b.emit(O.op("v_pk_add_f16", mn, mn, ks.k["m1024"]))
        b.emit(O.op("v_pk_mul_f16", a2, sc, _dd(b, x[1], 0)))
        b.emit(O.op("v_pk_mul_f16", b2, mn, _dd(b, x[1], 1), neg_lo=[0, 1], neg_hi=[0, 1]))
        return _ab_pairs(b, a2, b2)


class NVFP4(Record):
    """NVFP4's scale bytes a 16: ue4m3 / 2 (GGUF; 0x7F is 0) or e4m3 GS (compressed-tensors)."""

    uses_j = True

    def fetch(self, ks, x, base, rec, j, two):
        """Its loads (see the class)."""
        _load(ks.b, x[0], _jadr(ks.b, rec, j), base, bytes=two)

    def ab(self, ks, x, j, t):
        """Group j + t's (a, b) (see the class)."""
        b, v = ks.b, ks.b.v
        byte = _byte(b, x[0], t)
        if ks.fmt == "nvfp4ct":
            return v.f32(unpack(byte, "e4m3fn", at=0) * ks.gscale, name="ka"), None
        e4 = v.f32(unpack(byte, "e4m3fn", at=0), name="ke4")
        return v.f32(select(byte == 0x7F, 0.0, e4 * 0.5), name="ka"), None


class Q6K(Record):
    """Q6_K: int8 sub-scale j, d at 16; a = d sc."""

    regs, uses_j = 2, True

    def fetch(self, ks, x, base, rec, j, two):
        """Its loads (see the class)."""
        _load(ks.b, x[0], _jadr(ks.b, rec, j), base, bytes=two)
        _load(ks.b, x[1], rec, base, offset=16, bytes=2)

    def ab(self, ks, x, j, t):
        """Group j + t's (a, b) (see the class)."""
        b = ks.b
        sc = _byte(b, x[0], t, signed=True)
        d = _f16(b, x[1], 0, "kd")
        return b.v.f32(d * cvt_f32(sc), name="ka"), None


class Q3K(Record):
    """Q3_K: a = d (sc - 32), d at 12.

    Group j's low nibble is in byte j % 8 (>> 4 (j / 8)), its high 2 bits in byte 8 + j % 4
    (>> 2 (j / 4)).
    """

    regs, keeps_j, uses_j = 3, True, True

    def fetch(self, ks, x, base, rec, j, two):
        """Its loads (see the class)."""
        b = ks.b
        _load(b, x[0], b.v.u32(rec + (j & 7), name="kadr"), base, bytes=two)
        _load(b, x[1], b.v.u32(rec + (j & 3), name="kadr"), base, offset=8, bytes=two)
        _load(b, x[2], rec, base, offset=12, bytes=2)

    def ab(self, ks, x, j, t):
        """Group j + t's (a, b) (see the class)."""
        b, v = ks.b, ks.b.v
        jt = _jt(b, j, t)
        lo = v.u32(name="klo")
        b.emit(O.op("v_bfe_u32", lo, x[0], v.u32(8 * t + ((jt >> 3) << 2), name="kat"), 4))
        hi2 = v.u32(name="khi")
        b.emit(O.op("v_bfe_u32", hi2, x[1], v.u32(8 * t + ((jt >> 2) << 1), name="kat"), 2))
        sc = v.i32(i32(lo | (hi2 << 4)) - 32, name="ksc")
        d = _f16(b, x[2], 0, "kd")
        return v.f32(d * cvt_f32(sc), name="ka"), None

    consts = ("m1056", "m4")

    def pairs16(self, ks, x, j):
        """Both groups (j even: the same shifts): a = d (sc - 32) one rounding, b = -4 a exact."""
        b, v = ks.b, ks.b.v
        lo = v.u32((x[0] >> ((j >> 3) << 2)) & 0x0F0F, name="klo2")
        hi = v.u32((x[1] >> ((j >> 2) << 1)) & 0x0303, name="khi2")
        sc = _magic2(ks, v.u32(lo | (hi << 4), name="ksc2"))
        a2, b2 = v.u32(name="ka2"), v.u32(name="kb2")
        b.emit(O.op("v_pk_add_f16", sc, sc, ks.k["m1056"]))
        b.emit(O.op("v_pk_mul_f16", a2, sc, _dd(b, x[2], 0)))
        b.emit(O.op("v_pk_mul_f16", b2, a2, ks.k["m4"]))
        return _ab_pairs(b, a2, b2)


class Grid(Record):
    """An I-quant's record: d and its 32-block's side bytes, as `side` loads.

    side: (offset, j shift, j stride, bytes) a load at offset + (j >> shift) stride (stride 0:
    the same for every j). x[0] holds d (IQ1_M: the scales' first dword); iqgrid.GridDecode reads
    the others by these positions.
    """

    def __init__(self, side, keeps_j=False):
        self.side, self.regs, self.keeps_j = side, len(side), keeps_j
        self.uses_j = any(e[2] for e in side)

    def fetch(self, ks, x, base, rec, j, two):
        """Its loads (see the class)."""
        v = ks.b.v
        for e, (off, sh, stride, nb) in enumerate(self.side):
            adr = rec
            if stride:
                jb = j if sh == 0 else v.u32(j >> sh, name="kjh")
                adr = v.u32(rec + (jb * stride if stride > 1 else jb), name="kadr")
            _load(ks.b, x[e], adr, base, offset=off, **({} if nb == 4 else {"bytes": nb}))


class IQ1M(Grid):
    """IQ1_M: d's nibbles are the top of its 4 scale u16s."""

    def d16(self, ks, x):
        """Its d (see the class)."""
        return ks.b.v.u32(
            ((x[0] >> 12) & 0xF)
            | ((x[0] >> 24) & 0xF0)
            | ((x[1] >> 4) & 0xF00)
            | ((x[1] >> 16) & 0xF000),
            name="kd16",
        )


_D = (0, 0, 0, 2)  # d
RECORDS = {
    **{f: Own() for f in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl", "mxfp4", "tq2_0")},
    "iq4_xs": IQ4XS(),
    "q4_k": Q45K(),
    "q5_k": Q45K(),
    "q2_k": Q2K(),
    "nvfp4": NVFP4(),
    "nvfp4ct": NVFP4(),
    "q6_k": Q6K(),
    "q3_k": Q3K(),
    "iq2_xxs": Grid((_D,)),
    "iq3_xxs": Grid((_D,)),
    "iq2_xs": Grid((_D, (2, 0, 1, 1))),  # d, scales[j]
    "iq2_s": Grid((_D, (2, 0, 1, 1), (10, 0, 1, 1))),  # d, qh[j], scales[j]
    "iq3_s": Grid((_D, (2, 0, 1, 1), (10, 1, 1, 1)), keeps_j=True),  # d, qh[j], scales[j / 2]
    "iq1_s": Grid((_D, (2, 0, 2, 2))),  # d, qh u16[j]
    "iq1_m": IQ1M(((0, 0, 0, 4), (4, 0, 0, 4), (8, 0, 2, 2)), keeps_j=True),  # scales, qh u16[j]
}
assert set(RECORDS) == set(SPEC)


class KScale:
    """A kernel's decode of one format's records: loads (fetch) and pairs (pairs, ab32)."""

    def __init__(self, b, fmt: str, half: str, groups: int, gscale=None):
        """groups: a lane block's consecutive groups (1 or 2), the first of them even if 2.

        gscale: nvfp4ct's GS (an f32 register).
        """
        assert fmt in SPEC and groups in (1, 2) and (gscale is not None) == (fmt == "nvfp4ct")
        self.b, self.fmt, self.half, self.groups, self.gscale = b, fmt, half, groups, gscale
        self.size, self.group, self.offset, self.form, self.span = SPEC[fmt]
        assert groups == 1 or self.span > self.group  # (two groups: in one record)
        self.rec = RECORDS[fmt]
        self.uses_j = self.rec.uses_j
        self.both = half == "f16" and groups == 2 and type(self.rec).pairs16 is not Record.pairs16
        if self.both:  # (pairs16's constants: an instruction takes one literal, a packed op none)
            self.magic = b.s.u32(0x64646464, name="kmag")
            self.k = {c: b.s.u32(F16[c], name=f"k{c}") for c in self.rec.consts}

    def alloc(self, name: str) -> dict:
        """The registers of a lane block's record bytes and its first group's index."""
        v = self.b.v
        j = v.u32(name=f"{name}j") if self.rec.keeps_j else None
        return {"x": [v.u32(name=f"{name}x{e}") for e in range(self.rec.regs)], "j": j}

    def regs(self, r: dict) -> list:
        """The registers a wait covers."""
        return r["x"]

    def fetch(self, r: dict, base, rec, j) -> None:
        """Load the record at byte rec (a vector u32, from base) for groups j .. of it.

        j is the first group's index in its super-block (a vector u32).
        """
        if self.rec.keeps_j:
            r["j"][...] = j
        self.rec.fetch(self, r["x"], base, rec, j, 2 if self.groups == 2 else 1)

    def d32(self, r: dict):
        """The record's d (an I-quant's: f32)."""
        return self.rec.d32(self, r["x"])

    def d16(self, r: dict):
        """The record's d in f16 (the low half of the register returned)."""
        return self.rec.d16(self, r["x"])

    def pairs(self, r: dict) -> list:
        """Each group's (a, b) dword, of `half`."""
        if self.both:  # (both groups by packed f16 ops)
            return self.rec.pairs16(self, r["x"], r["j"])
        return [to_half(self.b, [av, bv], self.half)[0] for av, bv in self.ab32(r)]

    def ab32(self, r: dict) -> list:
        """Each group's (a, b) in f32 (exact: d times a small integer)."""
        out = []
        for t in range(self.groups):
            av, bv = self.rec.ab(self, r["x"], r["j"], t)
            if bv is None:
                bv = self.b.v.f32(0.0 if self.offset == 0 else av * float(-self.offset), name="kb")
            out.append((av, bv))
        return out

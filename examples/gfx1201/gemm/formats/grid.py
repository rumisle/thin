"""The I-quants' codebook decode in the kernel.

A lane's step (8 weights, one WMMA step) l of a 32-block holds grid indices, 8 signs and a
scale. Each I-quant puts its codes in a w2 / w3 form's planes (B; B2 the 32-block's 4 more bytes)
and the rest in its scale record (formats/records.py: d, and per 32-block side bytes):
    IQ2_XXS  B: 4 index bytes, a dword (4 7-bit sign indices, s at 28..31); a = d (2 s + 1) / 8
    IQ3_XXS  B: 8 index bytes (2 a step, grids of 4); B2: the same dword; a = d (2 s + 1) / 4
    IQ2_XS   B: a u16 a step: 9-bit index, 7-bit sign index; scales[j] nibble l / 2: as IQ2_XXS
    IQ2_S    B: (qs_l, signs_l) a step; record qh[j] bits 2 l, 2 l + 1: index bits 8, 9;
             scales[j] nibble l / 2: as IQ2_XXS
    IQ3_S    B: 8 index bytes; B2: signs[4] (byte l: step l's); record qh[j] bit i: index i's
             bit 8; scales[j / 2] nibble j % 2: a = d (2 s + 1)
    IQ1_S    B: a byte a step (the w1 plane); record d, qh u16[j]: index bits 8 .. 10 at 3 l, s at
             12 .. 14, the delta's sign at 15: w = d (2 s + 1) (g + e / 8)
    IQ1_M    B: as IQ1_S; record scales u16[4] (d in their top nibbles; s a 16 weights: 3 bits at
             3 (g16 % 4) of u16 g16 / 4), qh u16[j]: index bits 8 .. 10 at 4 l, e's sign at 4 l + 3
IQ1's delta is in the integer code 8 g + e: its GRID is iq_tables.iq1_table (rows
0 .. 2047 for e = +1, 2048 .. for -1; f16 / bf16: bytes c + 16, magic 1040; i8: c), a = d (2 s + 1)
/ 8, no signs.
A 7-bit sign index's eighth sign is its parity (llama.cpp's KSIGNS_IQ2XS). The grid rows come
from the table argument GRID (iq_tables.grid as bytes) by a load each. f16: (1024 + g) - 1024
exactly times a, as one fma (1024 + g) a + (-1024 a) (-1024 a exact): two roundings (a, then
the product), the sign by an xor after (IQ1: (c + 16) - 16, then times a).
bf16: g a in f32 (exact) rounded once.
"""

from __future__ import annotations

from examples.gfx1201.gemm.epilogue import to_half
from thin.dsl import O, cvt_f32, popcount, select

# plumbing form, grid values a row, the scale's factor of d (2 s + 1), grid name
FORMS = {
    "iq2_xxs": ("w2", 8, 0.125, "iq2xxs"),
    "iq3_xxs": ("w3", 4, 0.25, "iq3xxs"),
    "iq2_xs": ("w2", 8, 0.125, "iq2xs"),
    "iq2_s": ("w2", 8, 0.125, "iq2s"),
    "iq3_s": ("w3", 4, 1.0, "iq3s"),
    "iq1_s": ("w1", 8, 0.125, "iq1s"),
    "iq1_m": ("w1", 8, 0.125, "iq1s"),
}
IQ1 = ("iq1_s", "iq1_m")
SIGN7 = ("iq2_xxs", "iq3_xxs", "iq2_xs")  # 7-bit sign indices (the eighth: their parity)
GRID_ROWS = {"iq2xxs": 256, "iq3xxs": 256, "iq2xs": 512, "iq2s": 1024, "iq3s": 512}
BYTE_STEPS = ("iq2_xxs", *IQ1)  # a step's code is a byte (else a u16)


class GridDecode:
    """The decode of one I-quant's steps (see the module's docstring)."""

    def __init__(self, b, fmt: str, half: str, grid_ptr, lds=None, sign8=False):
        """Make the constants (on the scalar unit).

        lds (a layout; f16, not IQ1): the signs and the grid in the LDS, filled by fill() (the
        skeleton's barrier after). A sign entry (a sign byte or 7-bit sign index): its 4 xor masks
        (16 B), or with sign8 8 B, byte j 0x80 where sign j is set, a v_perm_b32 making a pair's
        mask (half the LDS reads for 4 more VALU ops a step: skinny at M <= 16 0.87 - 0.98, where
        the lookups' LDS reads bound the decode; at M 64, its WMMAs' VALU contending, 1.00 - 1.05)
        """
        assert fmt in FORMS and half in ("f16", "bf16")
        self.b, self.fmt, self.half, self.grid, self.sign8 = b, fmt, half, grid_ptr, sign8
        _, self.row, self.scale, gname = FORMS[fmt]
        s = b.s
        self.tabs = lds is not None and half == "f16" and fmt not in IQ1
        if self.tabs:
            self.nsign = 128 if fmt in SIGN7 else 256
            self.gbytes = GRID_ROWS[gname] * self.row
            self.lsign = lds.region("gsign", (self.nsign, 2 if sign8 else 4), "u32", align=16)
            self.lgrid = lds.region("ggrid", (self.gbytes // 4,), "u32", align=16)
        self.magic = s.u32(0x64646464, name="gmagic")  # (a v_perm_b32 picks its bytes)
        # (the scale's factor, a power of 2, in f16: 0.125 0x3000, 0.25 0x3400)
        self.sc16 = s.u32({0.125: 0x3000, 0.25: 0x3400, 1.0: 0x3C00}[self.scale], name="gsc16")
        # (1024 + byte) - 1024; IQ1: - 1040 (its bytes are c + 16)
        self.m1024 = s.u32(0xE410E410 if fmt in IQ1 else 0xE400E400, name="gm1024")

    def fill(self, lane, waves: int):
        """Fill the LDS tables (lane of `waves` waves: 32 entries a wave in turn).

        A barrier must follow before steps().
        """
        if not self.tabs:
            return
        b, v = self.b, self.b.v
        for c in range(self.nsign // 32):  # entry e: its signs (+ parity)
            with b.waves([c % waves]):
                e = v.u32(lane + 32 * c, name="ge")
                sg = e | ((popcount(e) & 1) << 7) if self.nsign == 128 else e
                sg = v.u32(sg, name="gsgn")
                if self.sign8:  # sign j (+ parity) at bit 7 of byte j
                    m = v.u32(n=2, name="gm")
                    for h in range(2):
                        bits = [self._bfe(sg, 4 * h + j, 1, "g1") for j in range(4)]
                        m[h] = (bits[0] << 7) | (bits[1] << 15) | (bits[2] << 23) | (bits[3] << 31)
                else:  # masks of bits 2 i, 2 i + 1
                    m = v.u32(n=4, name="gm")
                    for i in range(4):
                        two = self._bfe(sg, 2 * i, 2, "g2")
                        m[i] = ((two << 15) | (two << 30)) & 0x80008000
                b.emit(O.ds_write(self.lsign.at(e, 0), m))
        for c in range(self.gbytes // 16 // 32):  # the grid, 16 B a lane
            with b.waves([(self.nsign // 32 + c) % waves]):
                q = v.u32(lane + 32 * c, name="gq")
                x = v.u32(n=4, name="gx")
                b.emit(O.global_load(x, v.u32(q * 16, name="gadr"), self.grid))
                b.wait(x)
                b.emit(O.ds_write(self.lgrid.at(q * 4), x))

    def index(self, qs: list, ls: list, u16) -> list:
        """Each step's (dword, bit offset) of its first code byte, for steps ls of the 32-block.

        A byte a step (BYTE_STEPS): byte l of the lane's first dword; else u16(), the skeleton's
        places of the steps' 16-bit codes in its lane's dwords.
        """
        if self.fmt not in BYTE_STEPS:
            return u16()
        return [
            (qs[0], 8 * st if isinstance(st, int) else self.b.v.u32(st * 8, name="gat"))
            for st in ls
        ]

    def _bfe(self, src, off, width: int, name: str):
        """Bits off .. off + width of src (off: an int or a vector u32)."""
        v = self.b.v
        x = v.u32(name=name)
        self.b.emit(O.op("v_bfe_u32", x, src, off, width))
        return x

    def _a(self, ks, rec, d32, s4):
        """A scale a = d (2 s + 1) scale: f32 a (bf16, IQ1), or f16 its pair (f16).

        f16: (2 s + 1) scale exact in f16, its product with d rounded once (v_fma_mixlo_f16), as
        the f32 product (exact) rounded once to f16.
        """
        b, v = self.b, self.b.v
        if self.half == "f16" and self.fmt not in IQ1:
            c = v.u32(name="gc")
            b.emit(O.op("v_cvt_f16_u16", c, v.u32(s4 * 2 + 1, name="gs21")))
            if self.scale != 1.0:
                b.emit(O.op("v_mul_f16", c, self.sc16, c))  # (a power of 2: exact)
            # (into c's low half: mixlo keeps its high half, so its destination is read)
            b.emit(
                O.op("v_fma_mixlo_f16", c, ks.d16(rec), c, 0, op_sel=(0, 0, 0), op_sel_hi=(1, 1, 0))
            )
            a2 = v.u32(name="ga2")
            b.emit(O.op("v_pack_b32_f16", a2, c, c))
            return None, a2
        a32 = v.f32(d32() * cvt_f32(s4 * 2 + 1) * self.scale, name="ga")
        if self.half == "f16":
            (a2,) = to_half(b, [a32, a32], "f16")
            return a32, a2
        return a32, None

    def steps(self, qs: list, h, ks, rec: dict, ls: list, idx: list) -> list:
        """Return each step's 4 dwords of 16-bit W.

        qs: the codes' dwords; h: the B2 dword (w3 forms) or None; ks, rec: the KScale and the
        group's record; ls: each step's index l in its 32-block (ints, or vector u32s);
        idx: each step's (dword, bit offset) of its first code byte. (IQ2_XS / IQ2_S: a scale each
        half of the 32-block, l / 2 of an int l; vector ls are within one half.)
        """
        b, v, fmt = self.b, self.b.v, self.fmt
        x = rec["x"]
        d32s = []

        def d32():  # (the record's d in f32: made once, where a path needs it)
            if not d32s:
                d32s.append(ks.d32(rec))
            return d32s[0]

        def off(at, c):
            return at + c if isinstance(at, int) else v.u32(at + c, name="gat")

        def shl(st, c):
            return st * c if isinstance(st, int) else v.u32(st * c, name="gsh")

        per32 = None  # the 32-block's (a32, a2), when one scale covers it
        if fmt in ("iq2_xxs", "iq3_xxs"):
            sas = qs[1] if fmt == "iq2_xxs" else h
            per32 = self._a(ks, rec, d32, v.u32(sas >> 28, name="gs4"))
        elif fmt == "iq3_s":
            j = rec["j"]
            per32 = self._a(
                ks, rec, d32, self._bfe(x[2], v.u32((j & 1) << 2, name="gsh"), 4, "gs4")
            )
        elif fmt == "iq1_s":
            per32 = self._a(ks, rec, d32, self._bfe(x[1], 12, 3, "gs4"))
        halves = {}  # IQ2_XS / IQ2_S: a scale each 16 (steps l / 2)
        cs = {}  # each scale pair's -1024 a
        issued = []  # each step's loads in flight, its signs and scale: every step's lookups are
        #              issued before the first is waited for (one round trip for all, not one each)
        hkeys = [st // 2 if isinstance(st, int) else "lane" for st in ls]
        for st, (dw, at), key in zip(ls, idx, hkeys, strict=True):
            # the grid indices
            if fmt in ("iq2_xxs", "iq3_xxs"):
                ix = [self._bfe(dw, off(at, 8 * e), 8, "gix") for e in range(8 // self.row)]
            elif fmt == "iq2_xs":
                ix = [self._bfe(dw, at, 9, "gix")]
            elif fmt == "iq2_s":
                hi = self._bfe(x[1], shl(st, 2), 2, "gqh")
                ix = [v.u32(self._bfe(dw, at, 8, "gix") | (hi << 8), name="gix")]
            elif fmt in IQ1:  # 8 index bits, 3 more and e's from qh: row idx + 2048 ebit
                q16, per = (x[1], 3) if fmt == "iq1_s" else (x[2], 4)
                hi = self._bfe(q16, shl(st, per), 3, "gqh")
                sb = self._bfe(q16, 15 if fmt == "iq1_s" else off(shl(st, 4), 3), 1, "gsb")
                lo = self._bfe(dw, at, 8, "gix")
                ix = [v.u32(lo | (hi << 8) | (sb << 11), name="gix")]
            else:  # iq3_s
                ix = []
                for e in range(2):
                    hi = self._bfe(x[1], off(shl(st, 2), e), 1, "gqh")
                    ix.append(
                        v.u32(self._bfe(dw, off(at, 8 * e), 8, "gix") | (hi << 8), name="gix")
                    )
            rows = v.u32(n=2, name="grow")
            for e, i in enumerate(ix):
                dst = rows[0:2] if len(ix) == 1 else rows[e : e + 1]
                if self.tabs:  # (the grid in the LDS: row i at i row bytes)
                    b.emit(O.ds_read(dst, self.lgrid + v.u32(i * self.row, name="gadr")))
                else:
                    b.emit(O.global_load(dst, v.u32(i * self.row, name="gadr"), self.grid))
            # the 8 signs
            if fmt in IQ1:
                sgn = None
            elif fmt in ("iq2_xxs", "iq3_xxs", "iq2_xs"):
                if fmt == "iq2_xs":
                    si = self._bfe(dw, off(at, 9), 7, "gsi")
                else:
                    si = self._bfe(qs[1] if fmt == "iq2_xxs" else h, shl(st, 7), 7, "gsi")
                # (with the tables: their entry si, the parity in it)
                sgn = si if self.tabs else v.u32(si | ((popcount(si) & 1) << 7), name="gsgn")
            elif fmt == "iq2_s":
                sgn = self._bfe(dw, off(at, 8), 8, "gsgn")
            else:
                sgn = self._bfe(h, shl(st, 8), 8, "gsgn")
            # the scale
            if per32 is not None:
                a32, a2 = per32
            else:
                if key not in halves and fmt == "iq1_m":  # u16 g16 / 4 of scales, g16 = 2 j + l / 2
                    j = rec["j"]
                    t = st // 2 if isinstance(st, int) else v.u32(st >> 1, name="gt2")
                    sh = v.u32(((j >> 1) & 1) * 16 + (j & 1) * 6 + t * 3, name="gsh")
                    dw4 = v.u32(select(j < 4, x[0], x[1]), name="gsc")
                    halves[key] = self._a(ks, rec, d32, self._bfe(dw4, sh, 3, "gs4"))
                elif key not in halves:
                    sh = 4 * (st // 2) if isinstance(st, int) else v.u32((st >> 1) << 2, name="gsh")
                    halves[key] = self._a(ks, rec, d32, self._bfe(x[-1], sh, 4, "gs4"))
                a32, a2 = halves[key]
            masks = None
            if self.tabs and sgn is not None:  # the 8 signs' entry
                masks = v.u32(n=2 if self.sign8 else 4, name="gm")
                at = v.u32(sgn << (3 if self.sign8 else 4), name="gsa")
                b.emit(O.ds_read(masks, self.lsign + at))
            issued.append((rows, masks, sgn, a32, a2))
        out = []
        for rows, masks, sgn, a32, a2 in issued:
            b.wait(rows)
            if self.half == "f16":
                w = v.u32(n=4, name="gw")
                for i in range(4):
                    sel = 0x04030402 if i & 1 else 0x04010400
                    b.emit(O.op("v_perm_b32", w[i], self.magic, rows[i >> 1], sel))
                fused = fmt not in IQ1  # (1024 + g) a - 1024 a by one fma: g a, rounded once
                if fused:
                    if id(a2) not in cs:  # (-1024 a, exact: a power of 2 times a)
                        cs[id(a2)] = v.u32(name="gc2")
                        b.emit(O.op("v_pk_mul_f16", cs[id(a2)], a2, self.m1024))
                    for i in range(4):
                        b.emit(O.op("v_pk_fma_f16", w[i], w[i], a2, cs[id(a2)]))
                for i in range(4 if not fused else 0):
                    b.emit(O.op("v_pk_add_f16", w[i], w[i], self.m1024))
                if self.tabs and sgn is not None:
                    b.wait(masks)
                for i in range(
                    4 if sgn is not None else 0
                ):  # the signs: bit 2 i to 15, 2 i + 1 to 31
                    if self.tabs and self.sign8:  # (bytes 2 i, 2 i + 1 to bytes 1, 3; zeros)
                        m = v.u32(name="gm")
                        sel = 0x030C020C if i & 1 else 0x010C000C
                        b.emit(O.op("v_perm_b32", m, 0, masks[i >> 1], sel))
                    elif self.tabs:
                        m = masks[i]
                    else:
                        two = self._bfe(sgn, 2 * i, 2, "g2")
                        m = v.u32(((two << 15) | (two << 30)) & 0x80008000, name="gm")
                    b.emit(O.op("v_xor_b32", w[i], w[i], m))
                for i in range(4 if not fused else 0):
                    b.emit(O.op("v_pk_mul_f16", w[i], w[i], a2))
            else:
                vals = []
                for j in range(8):
                    g = v.f32(name="gv")
                    b.emit(O.op(f"v_cvt_f32_ubyte{j % 4}", g, rows[j // 4]))
                    if sgn is None:  # IQ1: (c + 16) - 16, exact
                        g[...] = (g - 16.0) * a32
                        vals.append(g)
                        continue
                    sb = self._bfe(sgn, j, 1, "gsb")
                    g[...] = g * a32
                    b.emit(O.op("v_xor_b32", g, v.u32(sb << 31, name="gsm"), g))
                    vals.append(g)
                w = to_half(b, vals, "bf16")
            out.append(w)
        return out

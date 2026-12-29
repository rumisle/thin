"""The pair forms' decoder: integer codes with a 16-bit (s, z) or (a, b) pair a group or a row.

w1 / w2 / w4 packed, w3 / w5 / w6 split (a packed plane and a plane of high bits), w8 bytes, and
w4 code tables (an int8 codebook: IQ4_NL / IQ4_XS; 16-bit values: NF4 / FP4). The codes' layout:
formats.layout.
"""

import numpy as np

from examples.gfx1201.gemm.epilogue import to_half
from examples.gfx1201.gemm.formats.layout import BITS, SPLIT, ZEROS
from thin.dsl import O, unpack


class PairDecoder:
    """A kernel's decode of a pair form's codes (w1 / w2 / w4, split w3 / w5 / w6, w8, w4 tables).

    Its constants, made once, and the ops of a lane's q.

    It makes (q - z) s in f16 pairs: 1024 + q by the exponent trick (a packed form's value pair an
    and_or of a shifted dword, w8 a v_perm_b32 of its bytes beside 0x64), minus 1024 + z (exact for
    an integer z), then a multiply by (s, s): one rounding. The (a, b) form: minus 1024, then an
    fma by (a, a) and (b, b): one rounding. The ops go op by op across the pairs, so that each is
    independent of the few before it: 5 % faster than pair by pair, whose dependences the
    s_delay_alu hints tell.
    """

    def __init__(self, b, dtype: str, half: str = "f16", zero: str = "sz", table=None):
        assert dtype in ("w8", *SPLIT, *BITS) and half in ("f16", "bf16") and zero in ZEROS
        # table ("f16", 16 f16 bit patterns): codes index 16-bit values (bitsandbytes NF4 / FP4),
        # each half's value its table bytes looked up apart (low, high), no magic
        self.table16 = tuple(table[1]) if table is not None and table[0] == "f16" else None
        if self.table16:
            assert dtype == "w4" and len(self.table16) == 16 and zero == "ab"
            table = None
        assert table is None or (dtype == "w4" and len(table) == 16)
        s = b.s
        # table: w4's codes index 16 int8 values (IQ4_NL / IQ4_XS's kvalues): the value of code q
        # is table[q], looked up by v_perm_b32 from 4 dwords of table[q] + 128 as bytes
        self.table = tuple(table) if table is not None else None
        # w3 / w5 / w6: a w2 / w4 plane of the low bits and a plane of 1 / 2 high bits
        base, self.hib = SPLIT.get(dtype, (dtype, 0))
        self.six = self.hib > 0  # (any high plane)
        self.b, self.bits, self.bf16 = b, BITS.get(base, 8), half == "bf16"
        self.ab = zero == "ab"
        packed = self.bits < 8
        self.w3 = dtype == "w3"  # (layout.pack3: a step's 3 bits made w4's nibbles by one v_bfi)
        if self.w3:
            self.mask = s.u32(0x00070007, name="mask7")
            self.m33 = s.u32(0x33333333, name="m33")
        elif packed:  # a pair's value bits in each half
            m = (1 << self.bits) - 1
            self.mask = s.u32(
                m | m << 16 if not self.bf16 or self.bits < 4 else 0x0F0F0F0F, name="mask"
            )
        if self.six and not self.w3:  # the high bits' places in each half: bits `bits` ..
            hm = ((1 << self.hib) - 1) << self.bits
            self.mask_hi = s.u32(hm | hm << 16, name="mask_hi")
        if self.table16:
            t = self.table16
            self.tab = [
                s.u32(sum((t[4 * w + e] & 255) << (8 * e) for e in range(4)), name=f"tl{w}")
                for w in range(4)
            ]
            self.tabh = [
                s.u32(sum((t[4 * w + e] >> 8) << (8 * e) for e in range(4)), name=f"th{w}")
                for w in range(4)
            ]
            self.lo3x4 = s.u32(0x07070707, name="lo3x4")
            self.bit0x4 = s.u32(0x01010101, name="bit0x4")
            self.offset = 0
            return
        if self.bf16 and not (self.six or self.table):
            return
        if self.bf16 and not self.w3:  # (split forms and tables in bf16: the f16 magic's mask)
            m = (1 << self.bits) - 1
            self.mask = s.u32(m | m << 16, name="mask")
        self.magic = s.u32(0x64006400 if packed else 0x64646464, name="magic")
        # the magic's offset: 1024, and 128 more for a table's biased bytes
        self.offset = 1024 + (128 if self.table else 0)
        self.m1024 = s.u32(_f16_pair(-self.offset), name="m1024")  # (-offset, -offset)
        self.magic16 = s.u32(_f16_pair(self.offset), name="magic16")  # (offset, offset)
        if self.table:
            u = [x + 128 for x in self.table]
            assert all(0 <= x < 256 for x in u)
            self.tab = [
                s.u32(sum(u[4 * w + e] << (8 * e) for e in range(4)), name=f"tab{w}")
                for w in range(4)
            ]
            self.lo3x4 = s.u32(0x07070707, name="lo3x4")  # (an instruction takes one literal)
            self.bit0x4 = s.u32(0x01010101, name="bit0x4")

    def __call__(self, qs: list, sz, steps: int | None = None, hs: list | None = None) -> list:
        """Return the 16-bit W of the q dwords qs in steps of 8 k, 4 dwords each, with the row's sz.

        All of the dwords' steps, or the first `steps`. sz is one pair register, or a list of them
        dividing the steps evenly (groups smaller than the lane's k: step s takes sz[s * len // n]).
        hs: w6's high-bit dwords, one a two q dwords (16 k).

        A packed form's pair i of a dword is its values i in each half, k 2 i and 2 i + 1, a step
        4 pairs. w8: dwords 2 s and 2 s + 1 are step s, a pair 2 adjacent bytes. w6: q's dwords are
        the low 4 bits (w4's places); the high 2 bits of step s's pair i are bits 2 p and 16 + 2 p
        of hs[s / 2], p = 4 (s % 2) + i (pack6 makes them).
        """
        per = 16 // self.bits if self.bits < 8 else 2  # a dword's pairs
        steps = steps or len(qs) * per // 4
        szs = sz if isinstance(sz, (list, tuple)) else [sz]
        assert steps % len(szs) == 0
        if self.bf16:
            return self.bf16_steps(qs, szs, steps, hs)
        b, v = self.b, self.b.v
        s2s, zzs = [], []
        for x in szs:
            s2 = v.u32(name="s2")
            b.emit(O.op("v_perm_b32", s2, x, x, 0x01000100))  # (s, s)
            zz = v.u32(name="zz")
            b.emit(O.op("v_perm_b32", zz, x, x, 0x03020302))  # (z, z), or (b, b)
            if not self.ab:  # (1024 + z, 1024 + z): 1024 + q minus it is q - z (an integer z)
                b.emit(O.op("v_pk_add_f16", zz, zz, self.magic16))
            s2s.append(s2)
            zzs.append(zz)
        ws = self.magic_steps(qs, steps, hs)
        pairs = [(s, i) for s in range(steps) for i in range(4)]
        group = [s * len(szs) // steps for s in range(steps)]
        if self.ab:  # a q + b: q exactly, then one fma (one rounding)
            for s, i in pairs if not self.table16 else ():  # (a 16-bit table: its value as is)
                b.emit(O.op("v_pk_add_f16", ws[s][i], ws[s][i], self.m1024))
            for s, i in pairs:
                t = group[s]
                b.emit(O.op("v_pk_fma_f16", ws[s][i], ws[s][i], s2s[t], zzs[t]))
        else:  # (q - z) s: q - z exactly (an integer z), then one multiply (one rounding)
            for s, i in pairs:
                w = ws[s][i]
                b.emit(O.op("v_pk_add_f16", w, w, zzs[group[s]], neg_lo=[0, 1], neg_hi=[0, 1]))
            for s, i in pairs:
                b.emit(O.op("v_pk_mul_f16", ws[s][i], ws[s][i], s2s[group[s]]))
        return ws

    def _lookup4(self, q, shift, tabs):
        """Each table's bytes tab[c] of the 4 codes c in nibbles shift / 4 + 2 j of q (byte j).

        Two v_perm_b32 look up entries 0..7 and 8..15 by each code's low 3 bits (a selector byte a
        code), a third makes the byte mask of bit 3 (selector 12 or 13: 0x00 or 0xFF), v_bfi_b32
        picks: 4 codes a lookup, the selector and mask shared by the tables (a 16-bit table's low
        and high bytes).
        """
        b, v = self.b, self.b.v
        x = q if shift == 0 else v.u32(q >> shift, name="qn")
        sel = v.u32(x & self.lo3x4, name="sel4")
        b3 = v.u32(x >> 3, name="b3")
        b.emit(O.op("v_and_or_b32", b3, b3, self.bit0x4, 0x0C0C0C0C))
        msk = v.u32(name="tmsk")
        b.emit(O.op("v_perm_b32", msk, 0, 0, b3))
        out = []
        for tab in tabs:
            t_lo, t_hi, t = v.u32(name="tlo"), v.u32(name="thi"), v.u32(name="t4")
            b.emit(O.op("v_perm_b32", t_lo, tab[1], tab[0], sel))
            b.emit(O.op("v_perm_b32", t_hi, tab[3], tab[2], sel))
            b.emit(O.op("v_bfi_b32", t, msk, t_hi, t_lo))
            out.append(t)
        return out

    def magic_steps(self, qs: list, steps: int, hs: list | None = None) -> list:
        """Return each step's 4 f16 pairs 1024 + q (exact: q below 1024)."""
        b, v = self.b, self.b.v
        per = 16 // self.bits if self.bits < 8 else 2
        ws = [v.u32(n=4, name=f"w{s}") for s in range(steps)]
        pairs = [(s, i) for s in range(steps) for i in range(4)]
        if self.w3:  # low dword d: steps 2 d, 2 d + 1; high dword d / 2's bits 4 j + 2 (d % 2) + t
            for s_ in range(steps):
                d, t = divmod(s_, 2)
                lo = qs[d] if t == 0 else v.u32(qs[d] >> 2, name="lo3")
                sh = 2 - t - 2 * (d % 2)  # (step t's high bits to bit 2 of each nibble)
                h = hs[d // 2]
                h = h if sh == 0 else v.u32(h << sh if sh > 0 else h >> -sh, name="h3")
                nib = v.u32(name="nib3")
                b.emit(O.op("v_bfi_b32", nib, self.m33, lo, h))
                for i in range(4):
                    x = nib if i == 0 else v.u32(nib >> (4 * i), name="sh")
                    b.emit(O.op("v_and_or_b32", ws[s_][i], x, self.mask, self.magic))
        elif self.bits < 8:
            shs = {}
            tables = self.table or self.table16  # (tables: 4 codes a lookup)
            for s, i in pairs if not tables else ():
                d, p = divmod(4 * s + i, per)  # dword d's pair p
                shs[s, i] = qs[d] if p == 0 else v.u32(qs[d] >> (self.bits * p), name="sh")
            if self.table16 or self.table:  # step s: dword s; pair p: nibbles p and p + 4
                # an int8 table: each code's byte table[c] + 128 beside 0x64 (the magic); a 16-bit
                # table: its low and high bytes
                tabs = (self.tab, self.tabh) if self.table16 else (self.tab,)
                sels = (0x06020400, 0x07030501) if self.table16 else (0x05020500, 0x05030501)
                for s_ in range(steps):
                    even = self._lookup4(qs[s_], 0, tabs)  # nibbles 0, 2, 4, 6 -> bytes 0 .. 3
                    odd = self._lookup4(qs[s_], 4, tabs)  # nibbles 1, 3, 5, 7
                    for i in range(4):
                        t = even if i % 2 == 0 else odd
                        hi = t[1] if self.table16 else self.magic
                        b.emit(O.op("v_perm_b32", ws[s_][i], hi, t[0], sels[i // 2]))
            else:
                for s, i in pairs:
                    b.emit(O.op("v_and_or_b32", ws[s][i], shs[s, i], self.mask, self.magic))
        else:  # pair i of step s: bytes 2 (i & 1), 2 (i & 1) + 1 of dword 2 s + (i >> 1)
            for s, i in pairs:
                sel = 0x04030402 if i & 1 else 0x04010400
                b.emit(O.op("v_perm_b32", ws[s][i], self.magic, qs[2 * s + (i >> 1)], sel))
        if self.six and not self.w3:  # the high bits into mantissa bits `bits` ..: + 2^bits q_hi
            per_h = 4 // self.hib  # a high dword's steps: 2-bit planes 2 (16 k), 1-bit 4 (32 k)
            for s, i in pairs:
                hd, p = hs[s // per_h], 4 * (s % per_h) + i
                at, to = self.hib * p, self.bits  # the pair's first bit in its half, its place
                sh = hd if at == to else v.u32(hd << (to - at) if at < to else hd >> (at - to))
                b.emit(O.op("v_and_or_b32", ws[s][i], sh, self.mask_hi, ws[s][i]))
        return ws

    def bf16_steps(self, qs: list, szs: list, steps: int, hs: list | None = None) -> list:
        """Dequant's bf16 form: each q in f32, (q - z) s by an fma, rounded to bf16, op by op."""
        b, v = self.b, self.b.v
        pairs32 = []
        for x in szs:
            s32, z32 = v.f32(name="s32"), v.f32(name="z32")
            b.emit(O.op("v_lshlrev_b32", s32, 16, x))
            b.emit(O.op("v_and_b32", z32, 0xFFFF0000, x))
            # a q + b by an fma; (q - z) s as q - z (exact: a small integer q and z) times s, whose
            # 8-bit product is exact in f32: one rounding, to bf16 at the end, either way
            nz = None if self.ab else v.f32(0.0 - z32, name="nz")
            pairs32.append((s32, z32, nz))
        # each dword's k in order, as (register, byte): w4's nibbles masked into the bytes of two
        # registers (lo: nibbles 0, 2, 4, 6 = k 0, 4, 1, 5; hi: nibbles 1, 3, 5, 7 = k 2, 6, 3, 7)
        srcs = []
        if self.six or self.table or self.table16:  # the f16 magic: each half to f32, - offset
            vals = []
            for w in self.magic_steps(qs, steps, hs):
                for e in range(4):
                    for at in (0, 1):
                        vals.append(
                            v.f32(unpack(w[e], "f16", at=at) - float(self.offset), name="wv")
                        )
            return self._bf16_scale(vals, pairs32, steps)
        if self.bits == 4:
            his = [v.u32(q >> 4, name="hi") for q in qs]
            los = [v.u32(name="lo") for _ in qs]
            for lo, q in zip(los, qs, strict=False):
                b.emit(O.op("v_and_b32", lo, self.mask, q))
            for hi in his:
                b.emit(O.op("v_and_b32", hi, self.mask, hi))
            for lo, hi in zip(los, his, strict=False):
                srcs += [(lo, 0), (lo, 2), (hi, 0), (hi, 2), (lo, 1), (lo, 3), (hi, 1), (hi, 3)]
        elif self.bits < 4:  # pair p: the dword shifted by bits p and masked, bytes 0 and 2
            per = 16 // self.bits
            xs = []
            for t in range(4 * steps):
                d, p = divmod(t, per)
                x = v.u32(name="x")
                sh = qs[d] if p == 0 else v.u32(qs[d] >> (self.bits * p), name="sh")
                b.emit(O.op("v_and_b32", x, self.mask, sh))
                xs.append(x)
            for x in xs:
                srcs += [(x, 0), (x, 2)]
        else:
            for q in qs:
                srcs += [(q, i) for i in range(4)]
        vals = [v.f32(name="wv") for _ in srcs]
        for x, (r, i) in zip(vals, srcs, strict=False):
            b.emit(O.op(f"v_cvt_f32_ubyte{i}", x, r))
        return self._bf16_scale(vals, pairs32, steps)

    def _bf16_scale(self, vals: list, pairs32: list, steps: int) -> list:
        """Scale the f32 q values (8 a step, k in order) and round them to bf16 pairs."""
        b = self.b
        for t, x in enumerate(vals):
            s32, z32, nz = pairs32[(t // 8) * len(pairs32) // steps]
            if self.ab:
                b.emit(O.op("v_fma_f32", x, x, s32, z32))
            else:
                b.emit(O.op("v_add_f32", x, x, nz))
                b.emit(O.op("v_mul_f32", x, x, s32))
        words = to_half(b, vals, "bf16")
        return [words[4 * s : 4 * s + 4] for s in range(len(vals) // 8)]


def _f16_pair(x: float) -> int:
    """The dword of the f16 pair (x, x)."""
    h = int(np.array(x, np.float16).view(np.uint16))
    return h | h << 16

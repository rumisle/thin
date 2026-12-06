"""The weight formats as a part: a declaration and the body it begins (thin.lib's shape).

What W's bytes mean, apart from how a skeleton moves them.

A WeightFormat (the declaration, made from a kernel's plain build parameters) knows its planes,
their arguments and bytes, its decode's needs and its part of a kernel's name:

    W planes   B the codes (w1 / w2 / w4 packed, w3 / w5 / w6 split with the high bits in B2, w8 /
               w8g / f8 bytes, f16 / bf16 as they are, i8 / fp8 / bf8 for the 8-bit GEMMs)
    side       SZ (a 16-bit pair a group, or a row: (s, z) or (a, b); f8's f32 scale a row) or H
               (a GGUF type's records, formats/records.py), GS (compressed-tensors NVFP4's factor),
               GRID (an I-quant's codebook, formats/grid.py). side16: SZ's pairs / H's records in
               blocks of 16 rows, [N / 16][the row's groups][16 rows] (block_side), so that a
               load of 16 lanes' rows reads one run of bytes (the rows' as they are: 16 places)

A skeleton owns the loads (which lane brings which bytes, when) and asks the body, at the points
it chooses, for the format's pointers, its scale records' decoder (KScale) and its code decoder,
and has it decode a lane's registers into the WMMA's 16-bit operands (`decode`).
"""

from __future__ import annotations

from examples.gfx1201.gemm.formats.f8 import F8Decoder
from examples.gfx1201.gemm.formats.grid import FORMS as GRID_FORMS
from examples.gfx1201.gemm.formats.grid import GridDecode
from examples.gfx1201.gemm.formats.layout import BITS, EIGHT, SPLIT, plumbing
from examples.gfx1201.gemm.formats.pairs import PairDecoder
from examples.gfx1201.gemm.formats.records import SPEC as KSPEC
from examples.gfx1201.gemm.formats.records import KScale
from thin.dsl import O, ptr

__all__ = [
    "BITS",
    "EIGHT",
    "SPLIT",
    "WeightFormat",
    "block_side",
    "canonical",
    "plumbing",
    "row_side",
    "table_name",
]


class WeightFormat:
    """One weight format, from a kernel's build parameters (see the module's docstring).

    dtype: the format's name (a plane form, an I-quant, f8, f16 or an 8-bit type); g: the group of
    a grouped pair or record; zero: "sz" ((q - z) s) or "ab" (a q + b); kscale: the GGUF type
    whose records are H; table: w4's code table; half: the 16-bit type W is decoded to.
    """

    def __init__(self, dtype, half="f16", g=128, zero="sz", kscale=None, table=None, side16=False):
        assert half in ("f16", "bf16")
        self.name, self.half, self.g, self.zero, self.kscale = dtype, half, g, zero, kscale
        self.table, self.side16 = table, side16
        self.igrid = dtype in GRID_FORMS  # an I-quant: its codes in a w2 / w3 form's planes
        self.form = GRID_FORMS[dtype][0] if self.igrid else dtype  # (the planes' own form)
        self.hib = SPLIT.get(self.form, (self.form, 0))[1]  # the high plane B2's bits
        self.six = self.hib > 0
        self.plumb = plumbing(dtype)
        self.bits = BITS.get(self.plumb, 8)  # a packed form's bits a code
        self.packed = self.plumb in BITS
        self.native8 = self.plumb in EIGHT  # (no decode: the 8-bit WMMA, SA SB)
        self.plain = self.plumb == "f16"  # (no decode: W of `half`)
        self.decoded = self.packed or self.plumb == "w8"  # (made 16-bit in the kernel)
        self.grouped = self.packed or dtype == "w8g"  # a pair a group of g (else a row's)
        assert self.plumb in ("w8", "f16", *BITS, *EIGHT), dtype
        assert not self.grouped or (g >= 16 and g & (g - 1) == 0)  # (a lane's unit: 16 k)
        # (IQ2_XXS: a 32-block's 8 bytes, codes and signs, are one unit: not split by k)
        self.whole_block = dtype == "iq2_xxs"
        self.record = None
        if kscale:  # the records (formats/records.py) in H, decoded to (a, b) pairs in the kernel
            self.record = KSPEC[kscale]  # (bytes, group, offset, form, span)
            assert self.form == self.record[3] and g == self.record[1] and zero == "ab"

    def args(self) -> dict:
        """The format's pointer arguments beside B, by name, in the order skeletons give them."""
        out = {"H" if self.kscale else "SZ": ptr} if self.decoded else {}
        out |= {"GS": ptr} if self.kscale == "nvfp4ct" else {}
        out |= {"B2": ptr} if self.six else {}
        return out | ({"GRID": ptr} if self.igrid else {})

    def tag(self) -> str:
        """The format's part of a kernel's name (after its dtype)."""
        return (
            (f"_g{self.g}" if self.grouped else "")
            + ("_ab" if self.zero == "ab" else "")
            + table_name(self.table)
            + (f"_{self.kscale}" if self.kscale else "")
            + ("_s16" if self.side16 else "")
        )

    def begin(self, b, kern) -> WeightBody:
        """The body's format: nothing emitted until its members are asked for."""
        return WeightBody(self, b, kern)


class WeightBody:
    """A kernel body's weight format: pointers, decoders and the decode of a lane's registers."""

    def __init__(self, fmt: WeightFormat, b, kern):
        self.fmt, self.b, self.kern = fmt, b, kern
        self.ks = self.gd = self.dequant = None

    def side_ptr(self):
        """Load the side plane's pointer (H or SZ)."""
        (p,) = self.kern.load("H" if self.fmt.kscale else "SZ")
        return p

    def high_ptr(self):
        """Load the high plane's pointer (B2)."""
        (p,) = self.kern.load("B2")
        return p

    def records(self, groups: int):
        """The KScale of a lane block of `groups` groups (nvfp4ct: its GS loaded first)."""
        b, gsc = self.b, None
        if self.fmt.kscale == "nvfp4ct":  # (its global factor GS: one f32)
            (gs_ptr,) = self.kern.load("GS")
            gsc = b.v.f32(name="gsc")
            b.emit(O.global_load(gsc, b.v.u32(0, name="z0"), gs_ptr))
            b.wait(gsc)
        self.ks = KScale(b, self.fmt.kscale, self.fmt.half, groups, gsc)
        return self.ks

    def decoder(self, lds=None, sign8=False):
        """Make the code decoder: an I-quant's GridDecode (GRID loaded), f8's, else the pairs'.

        lds: an I-quant's tables in this LDS layout (GridDecode, sign8 its sign entries' size;
        its fill() then a barrier).
        """
        f = self.fmt
        if f.igrid:
            (grid_ptr,) = self.kern.load("GRID")
            self.gd = GridDecode(self.b, f.name, f.half, grid_ptr, lds, sign8)
            return self.gd
        if f.name == "f8":
            self.dequant = F8Decoder(self.b, f.half)
        else:
            dq = f.form if f.six else f.plumb
            self.dequant = PairDecoder(self.b, dq, f.half, f.zero, f.table)

    def side_row(self, k):
        """A W row's bytes of side plane (k: K, an int or a scalar value)."""
        f = self.fmt
        if f.kscale:
            size, _, _, _, span = f.record
            return (k >> (span.bit_length() - 1)) * size
        return (k >> (f.g.bit_length() - 1)) * 4 if f.grouped else 4

    def side_esize(self) -> int:
        """A side element's bytes: a record's, or a pair's dword."""
        return self.fmt.record[0] if self.fmt.kscale else 4

    def side_lane(self, row, row_bytes, name: str):
        """A lane's offset of its W row in the side plane.

        row: a vector value, from a 16-row-aligned base; row_bytes: side_row's. The row's bytes, or
        side16's place of its block and row.
        """
        v = self.b.v
        if not self.fmt.side16 or not (self.fmt.grouped or self.fmt.kscale):
            return v.u32(row * row_bytes, name=name)
        es = self.side_esize()
        return v.u32((row >> 4) * (row_bytes * 16) + (row & 15) * es, name=name)

    def fetch_side(self, regs: list, rows: list, base, gi) -> None:
        """Load lane blocks' side bytes: regs[i] from rows[i] (its W row's first one, from base).

        gi: the lane blocks' first group's index in the row (a vector index or expression; a row's
        pair takes none): a grouped pair's dword, or the record of its group and the group's
        index there.
        """
        f, b, v = self.fmt, self.b, self.b.v
        if f.kscale:
            size, group, _, _, span = f.record
            per = span // group
            unit = size * 16 if f.side16 else size  # (side16: a group's 16 rows' records)
            rec = v.u32((gi >> (per.bit_length() - 1)) * unit, name="rec")
            jj = v.u32(gi & (per - 1), name="jj") if self.ks.uses_j else None
            for x, r in zip(regs, rows, strict=True):
                self.ks.fetch(x, base, v.u32(r + rec, name="adr"), jj)
            return
        off = gi * (64 if f.side16 else 4) if f.grouped else None  # (a scalar gi: on the SALU)
        for x, r in zip(regs, rows, strict=True):
            adr = v.u32(r + off, name="adr") if f.grouped else r
            n = len(x) if f.side16 and f.grouped and hasattr(x, "__len__") else 1
            for e in range(n):  # (side16: a lane's next group 16 rows' pairs on, 64 B)
                b.emit(O.global_load(x[e] if n > 1 else x, adr, base, offset=64 * e))

    def alloc_side(self, name: str, n: int = 1):
        """The registers of a lane block's side bytes: a record's, or n pairs."""
        if self.fmt.kscale:
            return self.ks.alloc(name)
        return self.b.v.u32(n=n, name=name)

    def side_regs(self, r) -> list:
        """The registers a wait on the side bytes covers."""
        return self.ks.regs(r) if self.fmt.kscale else [r]

    def pairs(self, side, n: int = 1):
        """The side registers as Dequant's pairs: a record's decoded (a, b), or n pair dwords."""
        if self.fmt.kscale:
            p = self.ks.pairs(side)
            return p if n > 1 else p[0]
        return [side[e] for e in range(n)] if n > 1 else side

    def decode(self, q, side, high, ls=None, u16=None, steps=None) -> list:
        """The 16-bit W of a lane's code dwords q, by steps of 8 k: each step's 4 dwords.

        side: the lane block's pairs (`pairs`), an I-quant's record registers as they are; high:
        its B2 dwords (a list) or None. An I-quant's steps are ls (their indices in the 32-block),
        u16() giving each step's (dword, bit) for 16-bit codes (GridDecode.index). steps: the
        first `steps` steps only.
        """
        if self.fmt.igrid:
            idx = self.gd.index(q, ls, u16)
            return self.gd.steps(q, high[0] if high else None, self.ks, side, ls, idx)
        return self.dequant(q, side, steps=steps, hs=high)


def block_side(plane, n: int, esize: int):
    """A side plane (SZ's pairs, H's records: [N][row bytes], numpy) in side16's order.

    Blocks of 16 rows: [N / 16][the row's elements][16 rows][esize bytes]. N a multiple of 16.
    """
    import numpy as np

    raw = np.ascontiguousarray(plane).view(np.uint8).reshape(n, -1)
    assert n % 16 == 0 and raw.shape[1] % esize == 0
    per = raw.shape[1] // esize
    out = raw.reshape(n // 16, 16, per, esize).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(out).reshape(-1).view(np.asarray(plane).dtype)


def row_side(plane, n: int, esize: int):
    """block_side's inverse: a side plane in side16's order back in [N][row bytes]."""
    import numpy as np

    raw = np.ascontiguousarray(plane).view(np.uint8).reshape(n // 16, -1, 16, esize)
    out = raw.transpose(0, 2, 1, 3)
    return np.ascontiguousarray(out).reshape(-1).view(np.asarray(plane).dtype)


def canonical(c: dict, n: int) -> dict:
    """A converter's planes c in their one device layout.

    The codes plane B in 16-row stripes for the STRIPED forms (layout.stripe), the
    side plane in side16 (and c["side16"]) where the kernels take it (grouped pairs, records) and
    N is a multiple of 16. side16 against [N][row bytes] (same plans): M 1 - 16 0.91 - 1.00, M 256
    0.71 - 0.99 over w4 / w2 / w1, Q2_K - Q6_K, Q4_0, Q8_0, IQ4_XS, MXFP4, NF4, IQ2_XXS, IQ3_S.
    Stripes, w4 forms: B/A median 0.97 (0.71 - 1.02) over M 1 - 1024.
    """
    from examples.gfx1201.gemm.formats.layout import HIGH_UNIT, STRIPED, stripe

    if plumbing(c["dtype"]) in STRIPED and "B" in c:
        if n % 16:
            raise ValueError(f"{c['dtype']}: N {n} not a multiple of 16 (16-row stripes)")
        c = {**c, "B": stripe(c["B"], n, STRIPED[plumbing(c["dtype"])]).reshape(-1)}
    wf = WeightFormat(
        c["dtype"], g=c.get("g", 128), zero=c.get("zero", "sz"), kscale=c.get("kscale")
    )
    if wf.hib and "B2" in c:  # (the high plane, an I-quant's signs: units of a lane's 4 hib B)
        c = {**c, "B2": stripe(c["B2"], n, HIGH_UNIT[wf.hib]).reshape(-1)}
    side = "H" if wf.kscale else "SZ"
    if n % 16 or not (wf.grouped or wf.kscale) or side not in c or c.get("side16"):
        return c
    es = wf.record[0] if wf.kscale else 4
    return {**c, side: block_side(c[side], n, es), "side16": True}


def table_name(table) -> str:
    """A kernel name's part for a code table ("" for none): _t and 8 hex digits of its hash."""
    if table is None:
        return ""
    import hashlib

    if table[0] == "f16":  # (a 16-bit table: its bit patterns)
        return "_t16" + hashlib.sha256(repr(tuple(table[1])).encode()).hexdigest()[:8]
    return "_t" + hashlib.sha256(bytes((x + 128) & 255 for x in table)).hexdigest()[:8]

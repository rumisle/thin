"""The tiled GEMM for M past the skinny kernel's range on gfx1201: D = A W^T.

A [M][K] and D [M][N] row-major, W [N][K] in one of the
family's weight forms. The algorithm:

    each workgroup computes a bm x bn tile of D (the grid: groups of g rows of tiles)
    K is walked in blocks of 64 bytes of a row (32 16-bit or 64 8-bit elements):
        the global loads run `depth` blocks ahead in registers
        a loaded block is stored into one of two XOR-swizzled LDS slots (a quantized W decoded
        to 16 bits on the way) while the WMMAs read the other slot
        each wave multiplies its wm x wn part of the tile from the LDS fragments
    the accumulators (scaled for 8-bit forms) go through the finish into D
    tiles past whole rounds of the 32 WGPs are shared out along K (stream-K): the workgroups
    sharing a tile write partial sums, and the last to arrive adds them up in k order

The WMMAs compute D^T's 16 x 16 blocks (W's rows as the instruction's A operand), so a lane holds
8 adjacent columns of a row of D and stores 16 B vectors. Any M: a tile past M exits, rows past M
read row M - 1 and are not stored; N a multiple of 8 (16 for striped W: every plane form's but
w1's; rows of W past N read row N - 1, their columns not stored).

The forms: f16 / bf16 (W as A's 16-bit type); fp8, bf8, i8 (A8W8: SA a row, SB a column; fp8
128 x 128 block scales); the quantized W of A16 (formats: pairs, records, I-quant grids).
Optional parts: what becomes of the sums (finish), output quantization, block scales
(_flush_b128), the paired fetch (_loop_paired: a property of the tile and its grid), stream-K
(_StreamK), the rows of A divided by their root mean square (norm).

Measured rates (the 256 x 256 tile: 147 TFLOPS f16, 262 / 259 TOP/s fp8 / int8 at M = N = K = 4096
on an RX 9070 XT; RATE below is that tile's).
"""

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

from examples.gfx1201.gemm import grid_of, host_of, model
from examples.gfx1201.gemm.epilogue import (
    QMAX,
    Output,
    Scales,
    encode,
    fold,
    interval_add,
    meet_halves,
    scale_inv,
    to_half,
)
from examples.gfx1201.gemm.finish import SUMS, Finish, Part, Row, ended, started
from examples.gfx1201.gemm.formats import BITS, WeightFormat
from examples.gfx1201.gemm.formats.layout import STRIPED
from thin import KernelDef
from thin.dsl import (
    Args,
    O,
    Xor,
    across,
    cvt_f32,
    cvt_u32,
    first_lane,
    fma,
    mul_wide,
    ptr,
    rcp,
    rsq,
    scratch,
    select,
    shuffle,
    u32,
)
from thin.dsl import min as vmin
from thin.lib import xwg

BN = 256  # a workgroup's columns of D
BLOCK = 64  # the bytes of a row a block of K holds: 32 f16 or 64 8-bit elements
WM, WN = 64, 64  # a wave's tile of D: 4 x 4 blocks of 16 x 16

# Each element type's WMMA, its bytes, its operands' modifiers. A lane's 16 B fragment holds one
# f16 WMMA's 8 k, or two 8-bit WMMAs' 8 k each. The 16-bit forms take bf16's WMMA for bf16.
F16_WMMA = ("v_wmma_f32_16x16x16_f16", 2, {})
FORMS = {
    "f16": F16_WMMA,
    "fp8": ("v_wmma_f32_16x16x16_fp8_fp8", 1, {}),
    "bf8": ("v_wmma_f32_16x16x16_bf8_bf8", 1, {}),
    "i8": ("v_wmma_i32_16x16x16_iu8", 1, {"neg_lo": (1, 1, 0)}),  # A and B signed
    # f16 A and a quantized B, made f16 on its way into the LDS
    "w4": F16_WMMA,
    "w2": F16_WMMA,
    "w1": F16_WMMA,
    "w8": F16_WMMA,
}


def bk(dtype: str) -> int:
    """The K of a block: the elements of a row's BLOCK bytes."""
    return BLOCK // FORMS[dtype][1]


@dataclass(frozen=True)
class Tile:
    """A workgroup's tile and its schedule.

    bm rows (64, 128 or 256) by bn columns (64, 128 or 256), waves of wm x wn; the grid's groups of
    g rows of tiles (a group's workgroups share A and B in the caches); split 1 (stream-K replaced
    split K; the field stays in the table's tuples); depth: the blocks the global loads run ahead
    (2, or 1 where a quantized B block's registers would not fit twice).
    """

    bm: int = 256
    g: int = 4
    split: int = 1
    depth: int = 2
    bn: int = BN
    wm: int = WM
    wn: int = WN

    @property
    def waves(self) -> int:
        """The waves of a workgroup."""
        return self.bm // self.wm * (self.bn // self.wn)

    @property
    def threads(self) -> int:
        """The lanes of a workgroup."""
        return 32 * self.waves

    @property
    def rows(self) -> int:
        """The rows of a block one global load of every lane brings."""
        return self.threads // 4

    @property
    def tail(self) -> int:
        """The blocks after the loop: those that fetch none, rounded up to a pair."""
        return 2 * ((self.depth + 2) // 2)

    def name(self) -> str:
        """The tile's part of a kernel's name."""
        bn = f"_n{self.bn}" if self.bn != BN else ""
        w = f"_w{self.wm}x{self.wn}" if (self.wm, self.wn) != (WM, WN) else ""
        return f"bm{self.bm}{bn}{w}_g{self.g}_s{self.split}_d{self.depth}"


TILE = Tile()


SK_COUNTS = xwg.Counts("sk_counts")
"""Stream-K's arrival counts."""


# ================================================================================================
# The kernel's definition: build parameters -> sizes, arguments, launch contract, body
# ================================================================================================


SUM = 32  # the columns of a sum of squares (Part.store_squares)


def build_gemm(
    m: tuple = (1, 1 << 14),
    n: tuple | None = None,
    k: tuple | None = None,
    dtype: str = "f16",
    g: int = 128,
    tile: tuple = (TILE.bm, TILE.g, TILE.split, TILE.depth),
    half: str = "f16",
    finish: Finish | tuple = SUMS,
    zero: str = "sz",
    table: tuple | None = None,
    kscale: str | None = None,
    side16: bool = False,
    out: str | None = None,
    scales: str | None = None,
    oquant: tuple | None = None,
    ldb: int | None = None,
    stream: bool = False,
    slots: int | None = None,
    norm: float | None = None,
    sums: bool = False,
):
    """Define the tiled GEMM for M, N and K within the ranges m, n and k.

    N a multiple of 8; K a multiple of 2 bk(dtype), at least tile.tail bk(dtype) (with K fixed:
    an odd multiple of bk(dtype) too). dtype, g, zero, table, kscale, side16: W's form
    (formats.WeightFormat); half: the 16-bit type of D, A and the 16-bit forms' W and pairs.
    tile: a Tile's fields (split 1). finish: what becomes of the sums (finish.py), or several
    for D's columns from left to right: ((end column, Finish), ..), a tile's all in one.
    out "f32": D in f32. scales (fp8): "b128" DeepSeek-style 128 x 128 block scales (SA [M]
    [K / 128], SB [N / 128][K / 128]); each block's sums are added in with its scales. oquant
    (qtype, G): D quantized in the store by groups of G columns (DS f32 [M][N / G] the scales).
    ldb (ldb_max): W's rows ldb k apart (padded rows, model.ldb_of). stream: stream-K over `slots`
    workgroups (one a WGP by default; the plan decides it). Paired fetches follow from the tile,
    the form, K and the grid (_layout). norm (eps; 16-bit W): D = (A / rms(A)) W^T, rms(A) =
    sqrt(mean(row^2) + eps) of each row of A, from the blocks the tile loads anyway; or with sums
    from SQA f32 [M][K / 32], the sums of squares of each 32 columns that the GEMM which made A
    stored (Part.store_squares).
    """
    wf = WeightFormat(dtype, half, g, zero, kscale, table, side16)
    spans = finish if isinstance(finish, tuple) else ((None, finish),)
    output = Output(half, out, oquant)
    lay = _layout(wf, m, n, k, tile, half, spans, output, scales, oquant, ldb, stream, slots)
    lay.stripes = lay.dtype in STRIPED  # W's codes in 16-row stripes (layout.stripe)
    if lay.stripes:  # (a block of a row, 32 k, whole units: its k at 16 x its byte)
        assert 32 * BITS.get(lay.dtype, 8) // 8 % STRIPED[lay.dtype] == 0
    scales_ = Scales(wf.native8)  # (SA, SB: b128's block scales too, read in the loop)
    args, host, contract = _arguments(lay, wf, scales_, output, spans, side16, ldb, sums)
    parts = SimpleNamespace(
        wf=wf, lay=lay, spans=spans, output=output, scales=scales_, oquant=oquant, ldb=ldb,
        half=half, norm=norm, sums=sums,
    )  # fmt: skip
    if norm is not None:
        assert lay.size == 2 and not (stream or wf.decoded), "norm: 16-bit A and W, no stream-K"
    if sums:
        assert norm is not None and lay.k[0] == lay.k[1] and lay.k[0] % SUM == 0, "sums: K fixed"
        assert 128 * (lay.tl.bm + lay.tl.bn) + 4 * lay.tl.bm <= 64 * 1024, (
            "sums: LDS for the scales"
        )

    def body(b, kern):
        _Dense(b, kern, parts).emit()

    tl = lay.tl
    name = ("wmma_gemm" if wf.name == "f16" else f"wmma_gemm_{wf.name}") + (
        "_bf16" if half == "bf16" else ""
    )
    name += wf.tag() + "".join(f.name for _, f in spans) + ("_b128" if lay.b128 else "")
    name += output.name() + ("_ldb" if ldb else "")
    name += ("_pair" if lay.pair else "") + ("_sk" if lay.stream else "")
    name += "" if norm is None else "_rmsq" if sums else "_rms"
    return KernelDef(
        name if tl == TILE else f"{name}_{tl.name()}",
        args,
        body,
        wgsize=tl.threads,
        max_grid=_max_grid(lay),
        wg=1 if lay.stream else 2,
        host=host,
        meta={"grid": contract},
    )


def _max_grid(lay) -> tuple:
    """The largest grid the contract gives: the 2-D tile grid, or stream-K's 1-D one.

    Stream-K's: the tiles past whole rounds of the WGPs (`shared` of them) replaced by min(slots,
    their units) workgroups: at most max(tiles, slots), or tiles + slots for slots past the WGPs.
    """
    grid = grid_of(lay.contract, {"m": lay.m[1], "n": lay.n[1], "k": lay.k[1]})
    if not lay.stream:
        return grid
    tiles = grid[0] * grid[1]
    return (max(tiles, lay.slots) if lay.slots <= model.WGPS else tiles + lay.slots,)


def _unit_bytes(wf, size) -> int:
    """Stream-K's unit: 4 blocks of a row of A, or a record form's span if longer.

    (A piece starts on a record.)
    """
    return max(4 * BLOCK, (wf.record[4] if wf.kscale else 0) * size)


def stream_fits(wf, size, k, output, oquant) -> bool:
    """Whether stream-K can run.

    K known, a whole unit at least, in pairs of blocks; no f32 D or output quantization. (A
    tile of half a unit: its snapped pieces ran past A; found by the fuzzer at K 64.)
    """
    unit_bytes = _unit_bytes(wf, size)
    return (
        k is not None
        and k[0] == k[1]
        and k[0] * size >= unit_bytes
        and k[0] * size % (2 * BLOCK) == 0
        and (not wf.kscale or k[0] * size % unit_bytes == 0)
        and unit_bytes == 1 << (unit_bytes.bit_length() - 1)
    ) and not (output.type == "f32" or oquant)


def _layout(wf, m, n, k, tile, half, spans, output, scales, oquant, ldb, stream, slots):
    """The kernel's sizes and its schedule's choices (pair, stream-K, odd K), checked."""
    dtype = wf.plumb
    mnemonic, size, mods = FORMS[dtype]
    if size == 2 and half == "bf16":
        mnemonic = "v_wmma_f32_16x16x16_bf16"
    tl = Tile(*tile)
    pairs = any(f.pairs for _, f in spans)
    if len(spans) > 1 or spans[0][1].transposed:
        assert size == 2 and not (stream or oquant or scales or pairs), "a plain 16-bit GEMM"
        assert all(end % tl.bn == 0 for end, _ in spans[:-1]), "a tile's columns in one finish"
    if oquant:
        assert tl.split == 1 and not pairs and tl.wn % oquant[1] == 0
    assert not pairs or tl.wn % 32 == 0, "pairs: both blocks in one wave"
    assert half in ("f16", "bf16")
    kb = bk(dtype)
    unit_bytes = _unit_bytes(wf, size)
    stream_ok = stream_fits(wf, size, k, output, oquant)
    if tl.split > 1:  # (a table tile's split: stream-K, the plan's decision)
        raise ValueError("dense: split K is stream-K (stream=True; plan.plan converts a table's)")
    k = k or (tl.tail * kb, 1 << 14)
    assert k[0] >= tl.tail * kb, f"dense: K >= {tl.tail * kb} (its tail blocks)"
    # a K known at build time of an odd number of blocks (gpt-oss's 2880 of 8-bit elements: 45):
    # the blocks after the loop are odd too
    odd = k[0] == k[1] and k[0] % kb == 0 and (k[0] // kb) % 2 == 1
    tail = tl.tail
    if odd:
        tail = tl.depth + 1 if tl.depth == 2 else 3
        assert k[0] >= tail * kb and scales != "b128", "odd blocks: K >= tail blocks"
    # Each tile's operands are addressed from 64-bit bases (in scalar registers), a lane's offsets
    # from them 32-bit: a tile's rows of A, B and D must stay below 2^32 bytes. By default N ranges
    # as far as that allows, to 2^22. (A finish's own tensors have whole offsets, M N 2 bytes: a
    # larger N is refused where it loads them.)
    row_k = ldb or k[1]
    assert not ldb or ldb >= k[1], "ldb: ldb_max >= K"
    b_row = row_k * size if dtype not in BITS else row_k // (8 // BITS[dtype])  # a row of B's bytes
    d_col = tl.bm * output.bytes  # a tile's D bytes a column
    top = ((1 << 32) - 1) // max(d_col, m[1] * 2 if any(f.args for _, f in spans) else 0)
    n = n or (8, min(1 << 22, top) // 8 * 8)
    tile_bytes = (tl.bm * k[1] * size, tl.bn * b_row, n[1] * d_col)
    if max(tile_bytes) >= 1 << 32:
        raise ValueError(f"dense: a tile's (A, B, D) bytes {tile_bytes} pass 2^32")
    b128 = scales == "b128"
    if stream:
        assert stream_ok, "stream: K known, whole units; no f32 D, oquant"
        slots = slots or model.WGPS  # (one workgroup a WGP: the unit of balance)
    # Paired fetches: a row's 128 B line (two blocks) at once, into four register sets. A block is
    # 32 k, so a line's halves come a block apart, and the second is fetched again when the line
    # was evicted in between: when more workgroups than WGPs share the L0s (model.coresident, at
    # M's top). Where the four sets fit (a wave tile of 64 x 32 at most), W is 16-bit (not decoded),
    # and K is known, in 4n >= 8 blocks. Measured at the cap: 0.92 - 1.006 where workgroups share
    # a WGP, 0.996 - 1.024 at one a WGP. (2-block LDS slots, one barrier a 64-k stage, lost 1.04 -
    # 1.38 at M 128 - 256: their LDS halves small tiles' residency.)
    tiles = -(-m[1] // tl.bm) * -(-n[1] // tl.bn)
    pair = (size == 2 and not wf.decoded and scales is None and tl.depth == 2) and (
        tl.wm * tl.wn <= 64 * 32 and k[0] == k[1] and k[0] % (4 * kb) == 0 and k[0] >= 8 * kb
    )
    pair = pair and model.coresident(tiles)
    assert scales in (None, "b128") and (not b128 or dtype == "fp8")
    assert tl.bm in (64, 128, 256) and tl.g & (tl.g - 1) == 0 and tl.depth in (1, 2)
    assert (
        tl.bn in (64, 128, 256)
        and tl.wm in (32, 64)
        and tl.wn in (32, 64)
        and tl.rows <= min(tl.bm, tl.bn)
    )
    assert not (dtype in BITS or dtype == "w8") or tl.threads <= 2 * tl.bn  # a lane's B rows: 1+
    return SimpleNamespace(
        dtype=dtype, mnemonic=mnemonic, size=size, mods=mods, tl=tl, kb=kb, m=m, n=n, k=k,
        odd=odd, tail=tail, b128=b128, pair=pair, stream=stream, slots=slots,
        unit_bytes=unit_bytes,
        contract=(("n", tl.bn, tl.g, 0), ("m", tl.bm * tl.g, 1, 0)),  # gemm.grid_of
    )  # fmt: skip


def _arguments(lay, wf, scales, output, spans, side16, ldb, sums):
    """The kernel's arguments (in their layout's order), its host function and grid contract."""
    tl, size, kb = lay.tl, lay.size, lay.kb
    span = wf.record[4] if wf.kscale else 0
    fields = {"A": ptr, "B": ptr, "D": ptr}
    fields |= scales.args() | output.args() | wf.args()
    for _, f in spans:
        fields |= f.args
    fields |= {"SQA": ptr} if sums else {}
    fields["m"] = u32.within(*lay.m)
    fields["n"] = u32.within(*lay.n).multiple_of(16 if side16 and wf.decoded else 8)
    fields["k"] = u32.within(*lay.k).multiple_of(max((1 if lay.odd else 2) * kb, span))
    if ldb:
        fields["ldb"] = u32.within(1, ldb).multiple_of(64 if wf.decoded else 16 // size)
    if lay.stream:
        fields["sk_tn"] = u32.within(1, 1 << 22).divisor()  # the tiles along N
        fields["sk_i"] = u32.within(1, 1 << 16).divisor()  # a tile's units of 4 blocks
        fields["skp"] = scratch  # the cut tiles' partial sums: 2 slots a workgroup
        fields |= SK_COUNTS.args()
    args = Args(**fields)

    def check(a):
        if ldb and a["ldb"] < a["k"]:
            raise ValueError(f"dense: ldb {a['ldb']} < K {a['k']}")

    if not lay.stream:
        return args, host_of(lay.contract, args.names(), check), lay.contract
    unit = lay.unit_bytes // size  # (k a unit; a tile's last may be half: K whole pairs of blocks)

    def shared_of(a):
        """The tiles, and those past whole rounds of the WGPs (shared out by units of K)."""
        tiles = -(-a["m"] // tl.bm) * -(-a["n"] // tl.bn)
        rest = tiles % model.WGPS  # (the WGPs' work is even but for the last tiles)
        return tiles, 0 if rest == 0 else rest + model.WGPS if tiles > model.WGPS else tiles

    def contract(a):
        """The grid: the data-parallel tiles, then the stream-K workgroups."""
        tiles, shared = shared_of(a)
        units = shared * -(-a["k"] // unit)
        return (tiles - shared + min(lay.slots, units),)

    def derived(a):
        # (a count a shared tile and wave: a cut piece arrives at its tile's, by its index among
        # the shared tiles -- not by its slot, so 2 slots' worth would not do for few slots)
        return {
            "sk_tn": -(-a["n"] // tl.bn),
            "sk_i": -(-a["k"] // unit),
            "skp": 2 * lay.slots * tl.bm * tl.bn * 4,
            **SK_COUNTS.sizes(max(1, shared_of(a)[1]) * tl.waves),
        }

    own = ("sk_tn", "sk_i", "skp", *SK_COUNTS.args())
    return (
        args,
        host_of(contract, [x for x in args.names() if x not in own], check, derived),
        contract,
    )


# ================================================================================================
# The device body
# ================================================================================================


class _Dense:
    """One kernel's body, phase by phase. v / s: the per-lane and scalar register factories."""

    def __init__(self, b, kern, parts):
        self.b, self.kern, self.p, self.lay = b, kern, parts, parts.lay
        self.made = parts.spans[0][1]
        self.shared = {}  # what both of stream-K's paths share: the LDS layout, fr / fh

    def emit(self):
        b, kern, tl = self.b, self.kern, self.lay.tl
        v, s = b.v, b.s
        self.a_base, self.b_base, self.d_base, self.m_rows, self.n_cols, self.k_cols = kern.load(
            "A", "B", "D", "m", "n", "k"
        )
        self.tid = kern.tid
        self.wave = s.u32(first_lane(self.tid >> 5), name="wave")
        self.lane = v.u32(self.tid & 31, name="lane")
        # wave w computes rows wm (w / (bn / wn)) and columns wn (w % (bn / wn)) of the tile
        per_row = tl.bn // tl.wn
        self.wm, self.wn = (
            s.u32(self.wave // per_row, name="wm"),
            s.u32(self.wave % per_row, name="wn"),
        )
        if self.lay.stream:
            self.shared["frfh"] = (
                v.u32(self.lane & 15, name="fr"),
                v.u32(self.lane >> 4, name="fh"),
            )
            _StreamK(self).emit()
        else:
            # workgroup x of row y of the grid is tile (g y + x % g, x / g): the workgroups at
            # work together cover g rows of tiles and share A and B in the caches
            x = kern.wgid
            tile = s.u32(kern.wgid_y * tl.g + (x & (tl.g - 1)), name="tile")
            b.exit_when(tile * tl.bm >= self.m_rows, comment="a tile past M")
            row0 = s.u32(tile * tl.bm, name="row0")
            col0 = s.u32((x >> (tl.g.bit_length() - 1)) * tl.bn, name="col0")
            # (the launch refuses another grid than ceil(N / bn) columns; a tile past N exits too)
            b.exit_when(col0 >= self.n_cols, comment="a tile past N")
            self._span(self.p.spans, row0, col0)
        b.put_label("L_end", from_branches=True)

    def _span(self, spans, row0, col0):
        """The tile, with the finish of its columns."""
        (end, self.made), *rest = spans
        if not rest:
            self.tile(row0, col0, None)
            return
        with self.b.when(col0 < end, name="span"):
            self.tile(row0, col0, None)
        with self.b.otherwise():
            self._span(rest, row0, col0)

    # ---- one tile ------------------------------------------------------------------------------

    def tile(self, row0, col0, piece):
        """The tile at (row0, col0): all of K, or a stream-K piece's k range; then D."""
        self.row0, self.col0, self.piece = row0, col0, piece
        self._lds()
        self._setup_a()
        if self.p.wf.decoded:
            self._setup_b_decoded()
        else:
            self._setup_b()
        self._allocate()
        self._setup_walk()
        self._setup_fragments()
        if self.lay.b128:
            self._setup_intervals()
        if self.lay.pair:
            self._loop_paired()
        else:
            self._loop()
        if self.p.norm is not None and not self.p.sums:
            self._norms()
        fin = self.stream.finish(piece, self.acc, self.fr, self.fh) if piece is not None else None
        with self.b.when(fin == 1) if fin is not None else nullcontext():
            self._store()

    def _lds(self):
        """The LDS: two slots of A's and B's tile rows.

        Two slots of A's bm and B's bn rows, 4 chunks of 16 B (8 k) a row; a row's chunk c is stored
        at c ^ ((row >> 1) & 3), so the 8 lanes a ds_load_b128 serves a clock read 8 places. One
        layout a kernel (stream-K's two paths share it).
        """
        tl = self.lay.tl
        if "rings" not in self.shared:
            lds = self.b.lds(budget=64 * 1024)
            swz = Xor(by=1, into=2, mask=3, shift=1)
            rings = (
                lds.region("A", (2, tl.bm, 4), "b128", swizzle=swz),
                lds.region("B", (2, tl.bn, 4), "b128", swizzle=swz),
            )
            self.shared["rings"] = rings
            # (the rows' scales: beside the slots, or where the first held its rows' first chunks)
            own = self.p.norm is not None and 128 * (tl.bm + tl.bn) + 4 * tl.bm <= 64 * 1024
            self.shared["rms"] = lds.region("rms", (tl.bm,), "b32") if own else None
            self.shared["slots"] = (rings[0].parts("A0", "A1"), rings[1].parts("B0", "B1"))
        self.a_ring, self.b_ring = self.shared["rings"]
        self.a_slot, self.b_slot = self.shared["slots"]

    def _inside(self, rel, base, extent, name):
        """A tile row's offset, or 0 past the extent.

        A tile row's offset rel, or 0 where base + rel is past the extent (the tile's first row is
        inside, so loads stay in the tensor; such rows' results are not stored).
        """
        return self.b.v.u32(select(base + rel < extent, rel, 0), name=name)

    def _setup_a(self):
        """A's loads: lane t brings rows (t >> 2) + rows i, chunk t & 3, at the slice's first k."""
        b, lay = self.b, self.lay
        v, s, tl, size = b.v, b.s, lay.tl, lay.size
        self.lr, self.lc = v.u32(self.tid >> 2, name="lr"), v.u32(self.tid & 3, name="lc")
        self.row_bytes = s.u32(self.k_cols * size, name="rb")  # a row's bytes (of B; and A's)
        if self.piece is not None:  # a stream-K piece: its k range of the tile
            self.slice_bytes, self.k0 = self.piece.sb, self.piece.k0
        else:
            self.slice_bytes, self.k0 = self.row_bytes, 0
        a_row = self.row_bytes
        self.a_tile = s.ptr(self.a_base + mul_wide(self.row0, a_row), name="abase")
        self.ga = []  # (a row past M reads the tile's first; its D is not stored)
        for i in range(tl.bm // tl.rows):
            row = self._inside(self.lr + tl.rows * i, self.row0, self.m_rows, "ar")
            self.ga.append(v.u32(row * a_row + self.lc * 16 + self.k0, name=f"ga{i}"))
        if self.p.sums:  # (lane t: the sums of the tile's row t)
            row = v.u32(self._inside(self.tid & (tl.bm - 1), self.row0, self.m_rows, "nr"))
            parts = lay.k[0] // SUM
            base = s.ptr(self.kern.load("SQA")[0] + mul_wide(self.row0, 4 * parts), name="sqa")
            self.row_sums = v.f32(n=parts, name="sums")
            for at in range(0, parts, 4):
                x = self.row_sums[at : min(at + 4, parts)]
                b.emit(O.global_load(x, v.u32(row * (4 * parts)), base, offset=4 * at))
        elif self.p.norm is not None:  # (a lane's part of its rows' sums of squares)
            self.squares = [v.f32(0.0, name=f"sq{i}") for i in range(tl.bm // tl.rows)]

    def _setup_b(self):
        """16-bit and 8-bit B: as A's (a row past N reads row N - 1; its column is not stored)."""
        b, kern, lay, tl = self.b, self.kern, self.lay, self.lay.tl
        v, s = b.v, b.s
        if self.p.ldb:
            (ldb,) = kern.load("ldb")
            b_row = s.u32(ldb * lay.size, name="rbb")
        else:
            b_row = self.row_bytes
        self.b_tile = s.ptr(self.b_base + mul_wide(self.col0, b_row), name="bbase")
        self.gb = []
        for i in range(tl.bn // tl.rows):
            row = self._inside(self.lr + tl.rows * i, self.col0, self.n_cols, "br")
            if lay.stripes:  # (8-bit: row r's 16 B columns 256 B apart, lc's the next ones)
                at = (row >> 4) * (16 * b_row) + (row & 15) * 16 + self.lc * 256 + (self.k0 << 4)
                self.gb.append(v.u32(at, name=f"gb{i}"))
            else:
                self.gb.append(v.u32(row * b_row + self.lc * 16 + self.k0, name=f"gb{i}"))

    def _setup_b_decoded(self):
        """A quantized B's loads: units of rows, their scale pairs and high bits.

        A quantized B: lane t takes units (row, half of a block: 16 k) of rows (t >> 1) + threads /
        2 i, half t & 1, with each row's scale pair (a packed form's: its group's) and a split
        form's high bits. w1's half is 2 B: both lanes load the block's dword, each takes its half
        by a shift of 8 h.
        """
        b, kern, lay, wf = self.b, self.kern, self.lay, self.p.wf
        v, s, tl = b.v, b.s, lay.tl
        self.b_units = 2 * tl.bn // tl.threads  # a lane's units of a block
        self.bits = BITS.get(lay.dtype, 8)
        self.q_dwords = 2 if wf.whole_block else max(1, self.bits // 2)  # (IQ2_XXS: 8 bytes whole)
        self.q_shift = (16 // self.bits).bit_length() - 1  # A's bytes of a k over q's: 2^q_shift
        self.qh = v.u32(self.tid & 1, name="qh")
        self.w = wf.begin(b, kern)  # the format's reader and decoder
        rows = [
            self._inside((self.tid >> 1) + tl.threads // 2 * i, self.col0, self.n_cols, f"qr{i}")
            for i in range(self.b_units)
        ]
        if self.p.ldb:
            (ldb,) = kern.load("ldb")
        q_row = ldb if self.p.ldb else self.k_cols
        q_row = q_row if self.bits == 8 else q_row // (8 // self.bits)  # a row's bytes of codes
        self.b_tile = s.ptr(self.b_base + mul_wide(self.col0, q_row), name="bbase")
        half_off = 0 if wf.whole_block else self.qh * (2 * self.bits)
        if lay.stripes:  # (row r's columns of u B, 16 u apart, its group's 16 rows between)
            u = STRIPED[lay.dtype]
            if not wf.whole_block and 2 * self.bits >= u:  # (w8: the half a column on)
                half_off = self.qh * (16 * u)
            self.gb = [
                v.u32(
                    (r >> 4) * (16 * q_row)
                    + (r & 15) * u
                    + half_off
                    + ((self.k0 >> self.q_shift) << 4),
                    name=f"gq{i}",
                )
                for i, r in enumerate(rows)
            ]
        else:
            self.gb = [
                v.u32(r * q_row + half_off + (self.k0 >> self.q_shift), name=f"gq{i}")
                if self.bits > 1
                else v.u32(r * q_row + (self.k0 >> self.q_shift), name=f"gq{i}")
                for i, r in enumerate(rows)
            ]
        side_row = self.w.side_row(self.k_cols)  # (the lane's group offset comes in fetch)
        if wf.kscale:
            self.w.records(1)
        self.g_side = [self.w.side_lane(r, side_row, f"gsz{i}") for i, r in enumerate(rows)]
        self.side_tile = s.ptr(self.w.side_ptr() + mul_wide(self.col0, side_row), name="szbase")
        if wf.six:  # the high plane: K hib / 8 bytes a row; w6: a unit's 16 k in a dword, w5: a
            # block's 32 k in a dword (both lanes load it, each takes its half by a shift)
            high_row = (self.k_cols >> 2) if wf.hib == 2 else (self.k_cols >> 3)
            self.high_tile = s.ptr(self.w.high_ptr() + mul_wide(self.col0, high_row), name="hbase")
            # (B2 in 16-row stripes of 4 hib B units: row r's 16 units apart; w6's lane its half)
            uh = 4 * wf.hib
            self.g_high = [
                v.u32(
                    (r >> 4) * (16 * high_row)
                    + (r & 15) * uh
                    + self.qh * 4
                    + ((self.k0 >> 3) << 4),
                    name=f"gh{i}",
                )
                if wf.hib == 2
                else v.u32(
                    (r >> 4) * (16 * high_row) + (r & 15) * uh + ((self.k0 >> 4) << 4),
                    name=f"gh{i}",
                )
                for i, r in enumerate(rows)
            ]

    def _allocate(self):
        """The loads' register sets (depth, or 4 when paired): block i's in set i % depth."""
        v, lay, wf, tl = self.b.v, self.lay, self.p.wf, self.lay.tl

        def b_regs(d):
            if not wf.decoded:
                return [v.u32(n=4, name=f"xb{d}{i}") for i in range(tl.bn // tl.rows)]
            return [
                (v.u32(n=self.q_dwords, name=f"xq{d}{i}"), self.w.alloc_side(f"xsz{d}{i}"))
                + ((v.u32(name=f"xh{d}{i}"),) if wf.six else ())
                for i in range(self.b_units)
            ]

        self.sets = [
            ([v.u32(n=4, name=f"xa{d}{i}") for i in range(tl.bm // tl.rows)], b_regs(d))
            for d in range(4 if lay.pair else tl.depth)
        ]

    def _setup_walk(self):
        """The walk over the slice (kf) and the LDS store places.

        The next block's byte kf. Workgroups x = 0 .. 7 (mod 8) start 256 B apart: a block's
        window of a row is 64 B (128 B in flight), so rows a multiple of 1 KB apart read in
        lockstep reach 8 of the 32 DRAM slots (model.dram_slots) unless their k differ in address
        bits 8 - 9. (Odd workgroups starting halfway round the slice as well cost 1 % at large M
        and kept a column's two tiles of a group of 2 apart; they paid only on rows 64 KB apart,
        K 32768: up to 1.06 there.)
        """
        sb, x = self.slice_bytes, self.kern.wgid
        # (1792 B at most, where the slice >= 2048 B: inside it)
        rot = select(sb >= 2048, (x & 7) << 8, 0)
        if self.piece is not None:  # (a cut piece starts at its first k)
            rot = select(self.piece.full == 1, rot, 0)
        self.kf = self.b.s.u32(rot, name="kf")
        # a lane's store places, a pointer an operand: rows on keep the swizzle
        b, v = self.b, self.b.v
        self.wa = self.a_ring.pointer(0, self.lr, self.lc, name="wa")
        if self.p.wf.decoded:  # a unit is chunks 2 h and 2 h + 1 of its row: 8 k each
            r0 = v.u32(self.tid >> 1, name="qrow")
            self.wbs = [
                self.b_ring.pointer(0, r0, self.qh * 2 + c, name=f"wb{c}") for c in range(2)
            ]
            self.w.decoder()
        else:
            self.wb = self.b_ring.pointer(0, self.lr, self.lc, name="wb")
        del b

    def _setup_fragments(self):
        """The LDS reads' fragments and places; the accumulators cleared.

        Lane r + 16 h reads row r of a 16-row block, chunk h of the k-step (the WMMA's K is 16, two
        chunks); clear the accumulators.
        """
        v, tl = self.b.v, self.lay.tl
        if "frfh" in self.shared:  # (stream-K: made once, so lane is not live across both paths)
            self.fr, self.fh = self.shared["frfh"]
        else:
            self.fr, self.fh = v.u32(self.lane & 15, name="fr"), v.u32(self.lane >> 4, name="fh")
        self.acc = [
            [v.f32(n=8, name=f"acc{i}{j}") for j in range(tl.wn // 16)] for i in range(tl.wm // 16)
        ]
        _clear(self.acc)
        steps = 2  # a block's two fragments a lane: chunks fh and fh + 2
        self.fa = [[v.u32(n=4, name=f"fa{s}{i}") for i in range(tl.wm // 16)] for s in range(steps)]
        self.fb = [[v.u32(n=4, name=f"fb{s}{j}") for j in range(tl.wn // 16)] for s in range(steps)]
        self.arow = v.u32(self.wm * tl.wm + self.fr, name="arow")
        brow = v.u32(self.wn * tl.wn + self.fr, name="brow")
        # read places, a pointer an operand and k-step: 16 rows on keep the swizzle
        self.ra = [
            self.a_ring.pointer(0, self.arow, self.fh + 2 * s, name=f"ra{s}") for s in range(steps)
        ]
        self.rb = [
            self.b_ring.pointer(0, brow, self.fh + 2 * s, name=f"rb{s}") for s in range(steps)
        ]

    # ---- the steps of a block ------------------------------------------------------------------

    def _fetch(self, d):
        """Load the block at byte kf of the slice into set d; step kf, round the slice."""
        b, wf = self.b, self.p.wf
        v, kf = b.v, self.kf
        xa, xb = self.sets[d]
        for g, x in zip(self.ga, xa, strict=False):
            b.emit(O.global_load(x, v.u32(g + kf, name="adr"), self.a_tile))
        if wf.decoded:  # codes' bytes are A's over 2^q_shift; the unit's group: the block's, +
            # the lane's half for groups of 16 (its 16 k)
            group = self.p.wf.g
            gi = ((self.k0 + kf) >> group.bit_length()) + (self.qh if group == 16 else 0)
            kq = (kf >> self.q_shift) << 4 if self.lay.stripes else kf >> self.q_shift
            for i, (xq, _, *xh) in enumerate(xb):
                b.emit(O.global_load(xq, v.u32(self.gb[i] + kq, name="adr"), self.b_tile))
                if wf.six:
                    hk = ((kf >> 3) if wf.hib == 2 else (kf >> 4)) << 4  # (stripes: x16)
                    b.emit(
                        O.global_load(xh[0], v.u32(self.g_high[i] + hk, name="adr"), self.high_tile)
                    )
            self.w.fetch_side([u[1] for u in xb], self.g_side, self.side_tile, gi)
        else:
            kb_ = kf << 4 if self.lay.stripes else kf
            for g, x in zip(self.gb, xb, strict=False):
                b.emit(O.global_load(x, v.u32(g + kb_, name="adr"), self.b_tile))
        kf[...] = kf + 64
        with b.when(kf == self.slice_bytes):
            kf[...] = 0

    def _put(self, slot, d):
        """Store set d into the slot (a quantized B decoded to 16 bits first)."""
        b, tl, wf = self.b, self.lay.tl, self.p.wf
        v = b.v
        xa, xb = self.sets[d]
        for i, x in enumerate(xa):
            b.wait(x)
            b.emit(O.ds_write(self.wa.at(slot, tl.rows * i, 0), x))
            if self.p.norm is not None and not self.p.sums:
                dot = "v_dot2_f32_bf16" if self.p.half == "bf16" else "v_dot2_f32_f16"
                for e in range(4):
                    b.emit(O.op(dot, self.squares[i], x[e], x[e], self.squares[i]))
        if not wf.decoded:
            for i, x in enumerate(xb):
                b.wait(x)
                b.emit(O.ds_write(self.wb.at(slot, tl.rows * i, 0), x))
            return
        for i, (xq, side, *xh) in enumerate(xb):
            b.wait(xq, *self.w.side_regs(side), *xh)
            q = [xq[e] for e in range(self.q_dwords)]
            if wf.igrid:  # the unit's steps: 2 h, 2 h + 1 of the 32-block
                ls = [v.u32(self.qh * 2 + s, name="gl") for s in range(2)]
                u16 = lambda q=q: [(q[0], 16 * s) for s in range(2)]  # noqa: E731
                ws = self.w.decode(q, side, xh, ls, u16)
            else:
                side = self.w.pairs(side)
                if self.bits == 1:  # the lane's half: bits 8 h .. 8 h + 7 of a dword's halves
                    q = [v.u32(q[0] >> (self.qh * 8), name="qhalf")]
                if wf.hib == 1:  # the lane's 16 k: the dword's pairs 8 h .. (w3: bits 4 j + 2 h)
                    at = self.qh * (2 if wf.form == "w3" else 8)
                    xh = [v.u32(xh[0] >> at, name="hhalf")]
                ws = self.w.decode(q, side, xh or None, steps=2)
            for c, w in enumerate(ws):
                b.emit(O.ds_write(self.wbs[c].at(slot, tl.threads // 2 * i, 0), w))

    def _reads(self, slot, s):
        """Read k-step s's fragments of the block in the slot."""
        b = self.b
        for i, f in enumerate(self.fa[s]):
            b.emit(O.ds_read(f, self.ra[s].at(slot, 16 * i, 0)))
        for j, f in enumerate(self.fb[s]):
            b.emit(O.ds_read(f, self.rb[s].at(slot, 16 * j, 0)))

    def _mults(self, s):
        """Multiply fragment s into the accumulators.

        Multiply fragment s into the accumulators: an f16 WMMA a fragment, or two 8-bit ones (its
        low and high 8 bytes). A lane of half h holds the same k of A as of B.
        """
        b, lay = self.b, self.lay
        parts = [slice(0, 4)] if lay.size == 2 else [slice(0, 2), slice(2, 4)]
        target = self.iacc if lay.b128 else self.acc
        for part in parts:
            for i, f in enumerate(self.fa[s]):
                for j, g in enumerate(self.fb[s]):
                    b.wait(f, g)
                    c = target[i][j]
                    x, y = (f, g) if self.made.transposed else (g, f)
                    b.emit(O.op(lay.mnemonic, c, x[part], y[part], c, **lay.mods))

    def _next_stored(self, slot):
        b = self.b
        b.wait(self.a_slot[1 - slot], self.b_slot[1 - slot], comment="the next block stored")
        b.barrier("the next block stored")
        self._reads(1 - slot, 0)

    def _block(self, i, left):
        """Compute block i (`left` blocks follow) in slot i % 2.

        First it stores block i + 1 into the other slot, which the last barrier freed, and fetches
        block i + 1 + depth into the registers that freed (the stores land under the first k-step's
        WMMAs); then the barrier, and the next block's first reads overlap this one's last WMMAs.
        """
        lay, slot = self.lay, i % 2
        self._reads(slot, 1)
        if left:
            d = (i + 1) % lay.tl.depth
            self._put(1 - slot, d)
            if left > lay.tl.depth:
                self._fetch(d)
        self._mults(0)
        if left:
            self._next_stored(slot)
        self._mults(1)

    def _first_block(self):
        b = self.b
        self._put(0, 0)
        if self.p.sums:  # (the rows' scales, by the same barrier)
            x, place, tl = self.row_sums, self.shared["rms"], self.lay.tl
            b.wait(x)
            total = b.v.f32(x[0], name="total")
            for e in range(1, x.n):
                total[...] = total + x[e]
            one = b.v.f32(rsq(total * (1.0 / self.lay.k[0]) + self.p.norm), name="rms")
            with b.lanes(self.tid < tl.bm):
                b.emit(O.ds_write(place.at(self.tid & (tl.bm - 1)), one))
            b.wait(place)
            self.rms_at = place.at
        b.wait(self.a_slot[0], self.b_slot[0], comment="the first block stored")
        b.barrier("the first block stored")

    def _loop(self):
        """The main loop: blocks two at a time, one slot each.

        The first depth blocks fetched ahead, then blocks in pairs (a slot each); the last tail
        blocks, which fetch none, after the loop.
        """
        b, lay = self.b, self.lay
        s, tail, sb = b.s, lay.tail, self.slice_bytes
        if lay.odd:  # (pairs of blocks before the odd tail)
            trips = s.u32(((sb >> 6) - tail) >> 1, name="trips")
        else:
            trips = s.u32((sb >> 7) - tail // 2, name="trips")
        depth = lay.tl.depth
        for d in range(depth):
            self._fetch(d)
        self._first_block()
        self._fetch(depth % 2 if depth == 2 else 0)  # block depth, into the set block 0 freed
        self._reads(0, 0)
        for _ in b.loop(trips, name="blk", **({"conservative": True} if lay.b128 else {})):
            self._block(0, tail + 1)
            self._block(1, tail + 1)
            if lay.b128:
                self._flush_b128(True)
        self._ahead(last=False)
        for t in range(tail):
            self._block(t, tail - 1 - t)
            if lay.b128 and t % 2:
                self._flush_b128(t < tail - 1)

    def _loop_paired(self):
        """The main loop with paired fetches (a row's 128 B line at once).

        Four register sets, block i's in set i % 4: an odd block fetches blocks i + 3 and i + 4 (a
        128 B line of each row) into the sets of blocks i - 1 and i, both stored by then.
        """
        b = self.b

        def pblock(i, more, fetch_two):
            slot = i % 2
            self._reads(slot, 1)
            if more:
                self._put(1 - slot, (i + 1) % 4)
                if fetch_two:
                    self._fetch((i + 3) % 4)
                    self._fetch(i % 4)
            self._mults(0)
            if more:
                self._next_stored(slot)
            self._mults(1)

        for d in range(4):
            self._fetch(d)
        self._first_block()
        self._reads(0, 0)
        for _ in b.loop(b.s.u32((self.slice_bytes >> 8) - 1, name="trips"), name="blk"):
            for i in range(4):
                pblock(i, True, i % 2 == 1)
        self._ahead(last=False)
        for i in range(4):
            pblock(i, i < 3, False)

    # ---- block scales (fp8 b128): a block's sums apart, added in with its scales -------------

    def _setup_intervals(self):
        """The interval sums and the scales' offsets.

        The interval sums, the interval's index (from kf's start: an odd workgroup's rotation, round
        the slice; in the row: + the slice's first) and the scales' offsets.
        """
        b, kern, tl = self.b, self.kern, self.lay.tl
        v, s = b.v, b.s
        self.iacc = [
            [v.f32(n=8, name=f"iacc{i}{j}") for j in range(tl.wn // 16)] for i in range(tl.wm // 16)
        ]
        _clear(self.iacc)
        lg = 7  # an interval's k: 128
        self.grel = s.u32(self.kf >> lg, name="grel")
        self.gslice = s.u32(self.slice_bytes >> lg, name="gslice")
        self.g0 = self.k0 >> lg if self.piece is not None else 0
        self.sa_base, self.sb_base = kern.load("SA", "SB")
        per_row = s.u32(self.k_cols >> lg, name="gw")  # a row's scales
        self.srow = [
            v.u32(vmin(self.row0 + self.arow + 16 * i, self.m_rows - 1) * per_row, name=f"bsr{i}")
            for i in range(tl.wm // 16)
        ]
        cols = [
            vmin(self.col0 + self.wn * tl.wn + self.fh * 8 + 16 * j, self.n_cols - 1)
            for j in range(tl.wn // 16)
        ]
        # the column's block row of SB
        self.scol = [v.u32((cols[j] >> 7) * per_row, name=f"bsc{j}") for j in range(tl.wn // 16)]

    def _interval_index(self):
        return self.b.s.u32(self.grel + self.g0, name="gi") if self.piece is not None else self.grel

    def _next_interval(self, reset):
        if reset:
            self.grel[...] = self.grel + 1
            with self.b.when(self.grel == self.gslice):
                self.grel[...] = 0

    def _flush_b128(self, reset):
        """b128: add the interval's sums in with SA SB; start the next interval."""
        b, v = self.b, self.b.v
        sas = [v.f32(name="bsa") for _ in self.srow]
        sbs = [v.f32(name="bsb") for _ in self.scol]
        gi = self._interval_index()
        for x, o in zip(sas, self.srow, strict=True):
            b.emit(O.global_load(x, v.u32((o + gi) * 4, name="adr"), self.sa_base))
        for x, o in zip(sbs, self.scol, strict=True):
            b.emit(O.global_load(x, v.u32((o + gi) * 4, name="adr"), self.sb_base))
        b.wait(*sas, *sbs)
        for i, x in enumerate(sas):
            for j, y in enumerate(sbs):
                alpha = v.f32(x * y, name="al")
                for e in range(8):
                    interval_add(self.acc[i][j], e, self.iacc[i][j], alpha)
                    if reset:
                        self.iacc[i][j][e] = 0.0
        self._next_interval(reset)

    # ---- A's rows by their root mean square ----------------------------------------------------

    def _norms(self):
        """1 / rms(row) of the tile's rows, from each row's four lanes, by the LDS to all waves."""
        b, v, tl, (k, most) = self.b, self.b.v, self.lay.tl, self.lay.k
        mean = 1.0 / k if k == most else v.f32(rcp(cvt_f32(v.u32(self.k_cols))), name="mean")
        place = self.shared["rms"]
        if place is None:
            b.wait(self.a_ring, self.b_ring)
            b.barrier("the last block read")
        at = (lambda r: self.a_ring.at(0, r, 0)) if place is None else place.at
        for i, sq in enumerate(self.squares):
            one = v.f32(rsq(across(sq, "add", 4) * mean + self.p.norm), name="rms")
            with b.lanes(self.lc == 0):
                b.emit(O.ds_write(at(self.lr + tl.rows * i), one))
        b.wait(place if place is not None else self.a_ring)
        b.barrier("the rows' scales stored")
        self.rms_at = at

    def _row_scales(self):
        """Start the loads of 1 / rms of the lane's rows: one a row block, or 8 if transposed."""
        out = []
        for i in range(self.lay.tl.wm // 16):
            x = self.b.v.f32(n=8 if self.made.transposed else 1, name="rs")
            for e in range(x.n):
                self.b.emit(O.ds_read(x[e], self.rms_at(self.drel + 16 * i + e)))
            out.append(x)
        return out

    # ---- D -------------------------------------------------------------------------------------

    def _corner(self):
        """Where the lane's sums are: of the tile, and of D."""
        v, tl = self.b.v, self.lay.tl
        r, c = self.fr, self.fh * 8
        if self.made.transposed:
            r, c = c, r
        self.drel = v.u32(self.wm * tl.wm + r, name="drel")  # (from the tile's corner)
        self.dcrel = v.u32(self.wn * tl.wn + c, name="dcrel")
        self.drow = v.u32(self.row0 + self.drel, name="drow")
        self.dcol = v.u32(self.col0 + self.dcrel, name="dcol")

    def _ahead(self, last: bool):
        """Start the finish of each block: before the last blocks, which then hide its loads' wait.

        As many as there are registers for; `_store` starts the others as these end. A wave tile of
        64 x 64 has none before the blocks are done (last).
        """
        tl = self.lay.tl
        early = tl.wm * tl.wn <= 2048 and not self.lay.stream
        if last == early:
            return
        self._corner()
        step = 1 + self.made.pairs
        self.todo = [(i, j) for i in range(tl.wm // 16) for j in range(0, tl.wn // 16, step)]
        self.parts, self.columns, self.held, self.need = {}, {}, 0, 0
        self._start_some(self._room(early))

    def _room(self, early=False):
        """The registers for the finishes' loads: while the last blocks run (early), or after them.

        With 16 waves in a workgroup fewer, as a SIMD has room for 8 waves of 192 registers, and
        for 2 such workgroups on its WGP. Measured: more there cost 2 to 4 %.
        """
        tl = self.lay.tl
        if early:
            return 32 if tl.waves > 8 else 64
        return 192 - tl.wm * tl.wn // 32

    def _start_some(self, room):
        while self.todo and self.held + self.need <= room:
            self._start(self.todo[0])

    def _start(self, place):
        """Start the finish of a block: run it up to its `yield`."""
        self.todo.remove(place)
        i, j = place
        col = self.dcol + 16 * j
        dcol = self._pair_col(j) if self.made.pairs else col
        part = Part(self, 8, self.drow + 16 * i, dcol, col, place, self.columns)
        self.parts[place] = part, started(self.made, part)
        self.need = sum(part.held)  # (the next one's, as far as one can tell)
        self.held += self.need

    def _pair_col(self, j):
        """D's column of the pair of W's blocks j and j + 1."""
        return lambda: self.b.v.u32(
            (self.col0 >> 1) + self.wn * (self.lay.tl.wn // 2) + 8 * j + self.fh * 8, name="ocol"
        )

    def _store(self):
        """Scale the sums, and run the finish on each block's.

        Block (i, j) of D^T gives lane r + 16 h row 16 i + r of the wave's tile, columns 16 j + 8 h
        .. + 7 (16 B of f16). 8-bit forms are scaled by the row's SA and the columns' SB (an int8
        form's i32 made f32 first).
        """
        b, kern, lay, p = self.b, self.kern, self.lay, self.p
        v, s, tl, pairs = b.v, b.s, lay.tl, self.made.pairs
        mm, nn, ob = self.m_rows, self.n_cols, p.output.bytes
        self._ahead(last=True)
        self._start_some(self._room())
        # D's row stride: N (N / 2 with pairs), in elements
        self.d_row = nn >> 1 if pairs else nn
        self.dcol0 = self.col0 >> 1 if pairs else self.col0
        self.d_tile = s.ptr(
            self.d_base + mul_wide(self.row0, self.d_row * ob) + self.dcol0 * ob, name="dbase"
        )
        post = p.wf.native8 and not lay.b128  # (b128: the scales are in the sums)
        if post:
            sa_base, sb_base = kern.load("SA", "SB")
            sbs = [v.f32(n=8, name=f"sb{j}") for j in range(tl.wn // 16)]
            for j, x in enumerate(sbs):
                p.scales.load_cols(b, sb_base, x, vmin(self.dcol + 16 * j, nn - 8))
        if p.oquant:
            group = p.oquant[1]
            (ds_base,) = kern.load("DS")
            self.groups_per_row = s.u32((nn + (group - 1)) >> (group.bit_length() - 1), name="ngr")
            self.ds_tile = s.ptr(
                ds_base + mul_wide(self.row0, self.groups_per_row * 4), name="dsbase"
            )
            self.values = {}  # (stored by group, once its blocks are all in)
        scales = self._row_scales() if p.norm is not None else None
        self.row_squares, self.tiles = {}, {"D": self.d_tile}
        for i in range(tl.wm // 16):
            row = self.drow + 16 * i
            if post:
                sa = p.scales.load_row(b, sa_base, row, mm)
                b.wait(sa, *sbs)
            for j in range(tl.wn // 16):
                c = self.acc[i][j]
                if post:
                    for e in range(8):
                        if lay.dtype == "i8":
                            b.emit(O.op("v_cvt_f32_i32", c[e], c[e]))
                        b.emit(O.op("v_mul_f32", c[e], c[e], sbs[j][e]))
                        b.emit(O.op("v_mul_f32", c[e], c[e], sa))
                if scales:
                    b.wait(scales[i])
                    for e in range(8):
                        c[e] = c[e] * scales[i][e if self.made.transposed else 0]
                if pairs and j % 2 == 0:
                    continue  # (the first of a pair waits for the second)
                if (i, j - pairs) in self.todo:
                    self._start((i, j - pairs))
                part, steps = self.parts.pop((i, j - pairs))
                _ = part.col  # (a pair's: computed here)
                ended(steps, (Row(v, self.acc[i][j - 1]), Row(v, c)) if pairs else Row(v, c))
                if p.oquant and (j + 1) % (group // 16) == 0:
                    self._store_quantized(i, j + 1 - group // 16)
                self.held -= part.held[0]
                self._start_some(self._room())
            self._end_squares(row)

    def store_part(self, part, name, y):
        """Store a part of D: 16 bits, or f32, or kept for its group's quantization.

        Or of another tensor shaped as D, of its type: by the same offsets.
        """
        b, tl, out, (i, j) = self.b, self.lay.tl, self.p.output, part.place
        assert not self.made.transposed, f"{name}: a transposed finish stores at a place it gives"
        if self.p.oquant and name == "D":
            self.values[i, j] = y
            return
        if name not in self.tiles:
            first = mul_wide(self.row0, self.d_row * out.bytes) + self.dcol0 * out.bytes
            self.tiles[name] = b.s.ptr(self.kern.load(name)[0] + first, name=f"{name.lower()}base")

        def offset():
            col = (
                self.wn * (tl.wn // 2) + 8 * j + self.fh * 8
                if self.made.pairs
                else self.dcrel + 16 * j
            )
            return b.v.u32(((self.drel + 16 * i) * self.d_row + col) * out.bytes, name="doff")

        off = part.once(("doff", part.place), offset)
        h = None if out.type == "f32" else to_half(b, list(y.values), self.p.half, self.lay.stream)
        with b.lanes(part.row < self.m_rows, part.col < part.n):
            if out.type == "f32":
                b.emit(O.global_store(off, y.values[0:4], self.tiles[name]))
                b.emit(O.global_store(off, y.values[4:8], self.tiles[name], offset=16))
            else:
                b.emit(O.global_store(off, h, self.tiles[name]))

    def store_squares(self, part, name, y):
        """Add y's squares to its row's sums of 32 columns; `_end_squares` stores them."""
        (n, most), tl = self.lay.n, self.lay.tl
        assert n == most and n % SUM == 0, f"{name}: N fixed, a multiple of {SUM}"
        assert not (self.made.pairs or self.made.transposed), f"{name}: of a part shaped as D"
        if name not in self.row_squares:
            self.row_squares[name] = self.b.v.f32(0.0, n=tl.wn // SUM, name="squares")
        x = self.row_squares[name]
        at = 16 * part.place[1] // SUM
        for e in range(8):
            x[at] = fma(y[e], y[e], x[at])

    def _end_squares(self, row):
        """Store the sums of squares of a row block (a row's 16 columns: lanes l and l + 16)."""
        b, v, s, nn = self.b, self.b.v, self.b.s, self.n_cols
        for name, x in self.row_squares.items():
            for e in range(x.n):
                x[e] = x[e] + shuffle(x[e], self.lane ^ 16)
            if name not in self.tiles:
                first = (self.col0 + self.wn * self.lay.tl.wn) // SUM * 4
                self.tiles[name] = s.ptr(self.kern.load(name)[0] + first, name="sqbase")
            off = v.u32(row * (nn // SUM * 4), name="sqoff")
            with b.lanes(row < self.m_rows, self.dcol < nn, self.fh == 0):
                b.emit(O.global_store(off, x, self.tiles[name]))
        self.row_squares = {}

    def _store_quantized(self, i, j0):
        """Output quantization of row block i's fragments j0 ..: amax, S, codes, stores."""
        b, p, tl = self.b, self.p, self.lay.tl
        v, s, nn = b.v, b.s, self.n_cols
        qtype, group = p.oquant
        js = range(j0, j0 + group // 16)
        amax, bad = v.f32(0.0, name="oamax"), v.f32(0.0, name="obad")
        for j in js:  # (the columns past N: 0, taking no part)
            c = self.values[i, j]
            inn = self.dcol + 16 * j < nn
            for e in range(8):
                c[e] = select(inn, c[e], 0.0)
                fold(amax, bad, c[e])
        meet_halves(amax, bad, self.lane)
        scale, inv = scale_inv(v, amax, bad, QMAX[qtype], ("oscale", "oinv"))
        row = v.u32(self.drow + 16 * i, name="orow")
        gcol = s.u32(self.col0 + self.wn * tl.wn + j0 * 16, name="ogcol")
        with b.lanes(row < self.m_rows, self.fh == 0), b.when(gcol < nn):
            col_group = gcol >> (group.bit_length() - 1)
            soff = v.u32(((self.drel + 16 * i) * self.groups_per_row + col_group) * 4, name="osoff")
            b.emit(O.global_store(soff, scale, self.ds_tile))
        for j in js:
            q = encode(v, list(self.values[i, j].values), inv, qtype)
            off = v.u32((self.drel + 16 * i) * self.d_row + self.dcrel + 16 * j, name="doff")
            with b.lanes(row < self.m_rows, self.dcol + 16 * j < nn):
                b.emit(O.global_store(off, q, self.d_tile))


def _clear(acc):
    for row in acc:
        for c in row:
            for e in range(8):
                c[e] = 0.0  # (0 as an i32 too)


class _StreamK:
    """Stream-K: whole rounds of tiles data-parallel, the rest's units of K shared out.

    Workgroup s of the shared part takes units [s U / S, (s + 1) U / S) (S slots, U units; one
    each where U < S), a piece of each tile it touches. A piece that is a whole tile stores D; a
    cut piece writes its partial sums to its slot and arrives on its tile's counts (a count a tile
    and wave); the last wave to arrive at a part adds the part's partials up in k order, then
    stores. Nobody waits.
    """

    def __init__(self, dense):
        self.d = dense
        dense.stream = self

    def udiv(self, x, d, name):
        """X // d of scalars below 2^24: an f32 quotient, then one step each way."""
        b = self.d.b
        v, s = b.v, b.s
        q = s.u32(
            first_lane(v.u32(cvt_u32(cvt_f32(x) * rcp(cvt_f32(d))), name=name + "f")), name=name
        )
        q[...] = select(q * d > x, q - 1, q)
        q[...] = select(x - q * d >= d, q + 1, q)
        return q

    def tile_of(self, t, tm, tn, sktn):
        """(row0, col0) of tile t in the launch's order.

        (row0, col0) of tile t in the launch's order: groups of g rows of tiles, a group's tiles
        column by column (the 2-D grid's order); the last group g rows or fewer.
        """
        s, tl = self.d.b.s, self.d.lay.tl
        gp = tl.g
        lg = gp.bit_length() - 1
        if gp == 1:
            ty = s.u32(t // sktn, name="ty")
            tx = s.u32(t - ty * tn, name="tx")
        else:
            whole = s.u32((tm >> lg) * (tn << lg), name="whole")
            grp = s.u32((t // sktn) >> lg, name="grp")
            r = s.u32(t - grp * (tn << lg), name="r")
            rl = s.u32(tm - ((tm >> lg) << lg), name="rl")
            r2 = s.u32(select(t < whole, 0, t - whole), name="r2")
            q2 = self.udiv(r2, select(rl == 0, 1, rl), "q2")
            ty = s.u32(
                select(t < whole, grp * gp + (r & (gp - 1)), ((tm >> lg) << lg) + r2 - q2 * rl),
                name="ty",
            )
            tx = s.u32(select(t < whole, r >> lg, q2), name="tx")
        return s.u32(ty * tl.bm, name="row0"), s.u32(tx * tl.bn, name="col0")

    def emit(self):
        d = self.d
        b, kern, lay, tl = d.b, d.kern, d.lay, d.lay.tl
        s, slots = b.s, lay.slots
        sktn, ski = kern.load("sk_tn", "sk_i")
        self.parts_base = kern.load("skp")[0]
        tn = s.u32((d.n_cols + (tl.bn - 1)) >> (tl.bn.bit_length() - 1), name="tn")
        tm = s.u32((d.m_rows + (tl.bm - 1)) >> (tl.bm.bit_length() - 1), name="tm")
        tiles = s.u32(tm * tn, name="tiles")
        # the tiles past whole multiples of the WGPs are shared out (the WGPs' work is then even)
        rest = s.u32(tiles % model.WGPS, name="rest")
        shared = s.u32(
            select(rest == 0, 0, select(tiles > model.WGPS, rest + model.WGPS, tiles)),
            name="shared",
        )
        self.dp = s.u32(tiles - shared, name="dp")
        self.rbk = s.u32(d.k_cols * lay.size, name="rbk")
        lgub = lay.unit_bytes.bit_length() - 1
        self.units = s.u32((self.rbk + (lay.unit_bytes - 1)) >> lgub, name="iu")  # a tile's units
        # a tile whose K is not whole units ends in a half unit: no workgroup starts there, so no
        # piece is a half unit alone (snapped boundaries)
        half = s.u32(select((self.rbk & (lay.unit_bytes - 1)) != 0, 1, 0), name="half")
        self.wsk = s.u32(shared * self.units, name="wsk")
        wg = kern.wgid
        self.sks = s.u32(select(wg < self.dp, 0, wg - self.dp), name="sks")
        self.ski = ski

        def a_of(x):
            a = s.u32(select(self.wsk >= slots, (x * self.wsk) // slots, x), name="ua_r")
            snap = select(half == 1, select(a % ski == self.units - 1, 1, 0), 0)
            return s.u32(a + snap, name="ua_s")

        self.a_of = a_of
        dp, units = self.dp, self.units
        ua = s.u32(select(wg < dp, wg * units, dp * units + a_of(self.sks)), name="ua")
        ub = s.u32(select(wg < dp, wg * units + units, dp * units + a_of(self.sks + 1)), name="ub")
        # a data-parallel workgroup: the plain kernel's code for one tile, outside any loop (inside
        # the piece loop the same code ran 2 - 12 % slower)
        with b.when(wg < dp):
            row0, col0 = self.tile_of(wg, tm, tn, sktn)
            d.tile(row0, col0, None)
        with b.when(wg >= dp):
            self.pieces(ua, ub, tm, tn, sktn, lgub)

    def pieces(self, ua, ub, tm, tn, sktn, lgub):
        """A stream-K workgroup's pieces: a tile it touches each."""
        b, s, units, ski = self.d.b, self.d.b.s, self.units, self.ski
        u = s.u32(ua, name="sku")
        npieces = s.u32(select(ub > ua, (ub - 1) // ski - ua // ski + 1, 0), name="npieces")
        for _ in b.loop(npieces, name="piece"):
            t = s.u32(u // ski, name="skt")
            ts = s.u32(t * units, name="skts")
            e = s.u32(select(ub < ts + units, ub, ts + units), name="ske")
            full = s.u32(select(u == ts, select(e == ts + units, 1, 0), 0), name="full")
            first = s.u32(select(u == ua, 1, 0), name="first")
            row0, col0 = self.tile_of(t, tm, tn, sktn)
            piece = SimpleNamespace(
                full=full,
                first=first,
                t=t,
                k0=s.u32((u - ts) << lgub, name="k0"),
                sb=s.u32(
                    select(e == ts + units, self.rbk, (e - ts) << lgub) - ((u - ts) << lgub),
                    name="sb",
                ),
            )
            self.d.tile(row0, col0, piece)
            u[...] = e
            b.barrier("the piece done: the LDS free")

    def finish(self, piece, acc, fr, fh):
        """A cut piece: its sums to its slot, an arrival on its count; 1 where the wave stores D."""
        d = self.d
        b, kern, tl, slots = d.b, d.kern, d.lay.tl, d.lay.slots
        v, s, wave, threads = b.v, b.s, d.wave, tl.threads
        last = s.u32(0, name="last")
        chunks = [(i, j, h) for i in range(len(acc)) for j in range(len(acc[0])) for h in range(2)]
        tbytes = tl.bm * tl.bn * 4
        with b.when(piece.full == 0):
            slot = s.u32(self.sks * 2 + 1 - piece.first, name="slot")
            pb = s.ptr(self.parts_base + mul_wide(slot, tbytes), name="pslot")
            for c, (i, j, h) in enumerate(chunks):
                off = v.u32((wave * 32 + fr + 16 * fh + c * threads) * 16, name="poff")
                b.emit(O.global_store(off, acc[i][j][4 * h : 4 * h + 4], pb, scope="SCOPE_DEV"))
            trel = s.u32(piece.t - self.dp, name="trel")
            lo = s.u32(trel * self.units, name="ulo")

            def owner(x, name):  # the workgroup whose units hold unit x
                o = s.u32(
                    select(
                        self.wsk >= slots, self.udiv((x + 1) * slots - 1, self.wsk, name + "q"), x
                    ),
                    name=name,
                )
                o[...] = select(self.a_of(o) > x, o - 1, o)  # (a boundary snapped up by one)
                return o

            slo = owner(lo, "slo")
            shi = owner(lo + self.units - 1, "shi")
            # a count a tile and wave: each wave's sums are its own part of the tile, so the last
            # wave to arrive at a part adds that part up
            cw = s.u32(trel * (threads // 32) + wave, name="cw")
            # (the lane from fr, fh, live anyway: kern.lane would keep tid live through the loop)
            lane_ = v.u32(fr + 16 * fh, name="sklane")
            counts = SK_COUNTS.begin(b, SimpleNamespace(lane=lane_, load=kern.load))
            last[...] = counts.arrive(cw, s.u32(shi - slo + 1, name="ncontrib"))
            with b.when(last == 1):
                _clear(acc)
                s2 = s.u32(slo, name="s2")
                for _ in b.loop(s.u32(shi - slo + 1, name="nsum"), name="fix"):
                    f2 = s.u32((self.dp * self.units + self.a_of(s2)) // self.ski, name="f2")
                    slot2 = s.u32(s2 * 2 + select(f2 == piece.t, 0, 1), name="slot2")
                    pb2 = s.ptr(self.parts_base + mul_wide(slot2, tbytes), name="pslot2")
                    for c0 in range(0, len(chunks), 16):  # (batches of 16 loads, a wait each)
                        batch = list(enumerate(chunks))[c0 : c0 + 16]
                        xs = [v.f32(n=4, name="px") for _ in batch]
                        for x, (c, _) in zip(xs, batch, strict=True):
                            off = v.u32((wave * 32 + fr + 16 * fh + c * threads) * 16, name="poff2")
                            b.emit(O.global_load(x, off, pb2, scope="SCOPE_DEV"))
                        for x, (_, (i, j, h)) in zip(xs, batch, strict=True):
                            b.wait(x)
                            for e in range(4):
                                a = acc[i][j][4 * h + e]
                                if d.lay.dtype == "i8":  # (i32 sums)
                                    b.emit(O.op("v_add_nc_u32", a, a, x[e]))
                                else:
                                    acc[i][j][4 * h + e] = a + x[e]
                    s2[...] = s2 + 1
        return s.u32(select(piece.full == 1, 1, last), name="fin")

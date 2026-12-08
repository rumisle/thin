"""The skinny GEMM for decode-sized M (1 - 64) on gfx1201: D = A W^T.

At small M every byte of W feeds only a few products, so the kernel is a W stream: no tiling
through the LDS, every byte of W read once, straight into registers and into the WMMAs.

The algorithm:

    workgroups persist; workgroup x takes row groups x, x + X, x + 2X, ... of W
    (a row group: 16 or 32 rows of W, i.e. as many columns of D)
    for each of its row groups:
        clear the accumulators
        K is cut into units of a few 16 x 32 B blocks; the workgroup's waves take turns
        (unit u belongs to wave u % waves), so together they read neighbouring k of the same
        rows and whole cache lines.  Each wave, for each of its units:
            multiply the unit it loaded into its accumulators, and load its next unit
            (past the row group's end: the first unit of the next row group, so the loads
            never stop while the sums below are added up)
        the waves' partial sums meet in the LDS; each wave adds up a share of them
        (in wave order: the same bits every run) and stores those columns of D
        (scales, epilogue and output quantization applied on the way)

Operands. A lane holds 8 k of one row of W a block, made the WMMA's 16-bit operand in place
(the weight format's decoder: formats.WeightFormat; 16-bit W is used undecoded, 8-bit W meets
8-bit A in the 8-bit WMMA). The other operand is blocks of 16 rows of A at the same k, from
the caches, reused by all of a wave's W blocks. The WMMAs compute blocks of D^T, so a lane
ends up with 8 adjacent columns of a row of D.

The build parameters, in words (their short names are the plans' and the table's keys):

    mt   a_blocks     16-row blocks of A (rows of D) a workgroup; more M takes more workgroups (y)
    wr   w_blocks     16-row blocks of W a wave; a row group is 16 wr rows of W
    sl   waves        waves a workgroup; they split K between them
    lb   unit_blocks  blocks in a unit (what a wave loads at once)
    stagger           each row group starts its K walk at a different unit (DRAM: see plan)

Optional features enter as small parts: the weight format's decoder (formats), the epilogue and
output (epilogue), the output quantization (_store_quantized).
Measured rates: 16-bit, 8-bit and w8 W at 550 - 620 GB/s, M 1 - 16.
"""

from types import SimpleNamespace

from examples.gfx1201.gemm.epilogue import (
    QMAX,
    Epilogue,
    Output,
    Scales,
    encode,
    fold,
    meet_halves,
    merge_part,
    scale_inv,
    to_half,
)
from examples.gfx1201.gemm.formats import BITS, EIGHT, WeightFormat
from examples.gfx1201.gemm.formats.grid import IQ1
from examples.gfx1201.gemm.formats.layout import STRIPED
from examples.gfx1201.gemm.launch import WGP_LDS, host_of
from thin import KernelDef
from thin.dsl import Args, O, first_lane, mul_wide, ptr, u32
from thin.dsl import min as vmin
from thin.dsl._maker import Counter
from thin.lib import _hooks

PLAIN = ("f16",)  # W already 16-bit (f16 or bf16, as `half`): no decode
WGS = 128  # the most workgroups along x: 4 a WGP

WMMA = {
    "i8": "v_wmma_i32_16x16x16_iu8",
    "fp8": "v_wmma_f32_16x16x16_fp8_fp8",
    "bf8": "v_wmma_f32_16x16x16_bf8_bf8",
    "f16": "v_wmma_f32_16x16x16_f16",
    "bf16": "v_wmma_f32_16x16x16_bf16",
}


def lane(dtype: str) -> int:
    """The bytes of a row of W one lane reads a block: 32 k of a packed form, else 16 B."""
    return 4 * BITS[dtype] if dtype in BITS else 16


def kb(dtype: str) -> int:
    """The k of a block (the two lanes of a row together hold 32 B of it)."""
    return 64 if dtype in BITS else 16 if dtype in PLAIN else 32


def a_bytes(dtype: str) -> int:
    """The bytes of an element of A."""
    return 1 if dtype in EIGHT else 2


# ================================================================================================
# The kernel's definition: build parameters -> sizes, arguments, launch contract, body
# ================================================================================================


def build_skinny(
    dtype: str = "w4",
    k: int = 4096,
    g: int = 128,
    mt: int = 1,
    wr: int = 2,
    sl: int = 8,
    lb: int = 4,
    half: str = "f16",
    m: tuple = (1, 1 << 11),
    n: tuple | None = None,
    epilogue: tuple = (),
    zero: str = "sz",
    table: tuple | None = None,
    kscale: str | None = None,
    side16: bool = False,
    out: str | None = None,
    oquant: tuple | None = None,
    stagger: bool = False,
    ldb: int | None = None,
):
    """Define the skinny kernel (the parameters in words: the module's docstring).

    dtype: W's form ("f16": 16-bit W of type `half`, undecoded); g, zero, kscale, table,
    side16: its quantization (formats.WeightFormat). K a multiple of a unit round (kb(dtype) x
    waves x unit_blocks); M and N within the ranges m and n, N a multiple of the row group (n None:
    the largest range whose byte offsets fit 32 bits).
    epilogue: Epilogue's tuple (bias, activation, residual, glu). out "f32": D in f32.
    oquant (qtype, G): D quantized in the store, groups of G (32 or 64) columns of a row group
    (D the codes, DS f32 [M][N / G] the scales). An I-quant's tables (f16, not IQ1) are in the
    LDS (formats.grid; every plan chose them: 750 of 750 model-shape plans at M 1 - 64). ldb: W's
    rows ldb k apart (>= K, padded).
    """
    wf = WeightFormat(dtype, half, g, zero, kscale, table, side16)
    tables = wf.igrid and half == "f16" and wf.name not in IQ1
    lay = _layout(wf, k, g, mt, wr, sl, lb, ldb, tables)
    lay.stripes = lay.dtype in STRIPED  # W's codes in 16-row stripes (layout.stripe)
    assert not (lay.ragged and stagger), "a ragged K walks unstaggered (rotations: whole rounds)"
    assert not lay.stripes or STRIPED[lay.dtype] == lay.w_lane
    epilogue = Epilogue(*epilogue)  # (a build parameter is plain data; this its working form)
    output = Output(half, out, oquant)
    if oquant:
        assert oquant[1] <= lay.rows and not epilogue.glu
    assert not epilogue.glu or wr % 2 == 0, "glu: gate and up blocks in one wave"

    # Byte offsets are 32-bit. W is addressed from each row group's 64-bit base, A and D (and R)
    # from their buffers': M K and M N bytes must stay below 2^32. By default N ranges as far as
    # that allows, to 2^22.
    ob = output.bytes
    top = min(1 << 22, ((1 << 32) - 1) // (m[1] * ob))
    n = n or (lay.rows, top // lay.rows * lay.rows)
    d_bytes, a_bytes_ = m[1] * n[1] * ob, m[1] * k * lay.ab
    if d_bytes >= 1 << 32 or a_bytes_ >= 1 << 32 or lay.rows * lay.w_row >= 1 << 32:
        raise ValueError(f"skinny: M <= {m[1]}, N <= {n[1]}, K = {k}: an offset passes 2^32")

    scales = Scales(wf.native8)  # 8-bit W: SA a row, SB a column
    args, host = _arguments(lay, wf, scales, output, epilogue, m, n)
    parts = SimpleNamespace(
        wf=wf, lay=lay, epilogue=epilogue, output=output, scales=scales, oquant=oquant,
        stagger=stagger, tables=tables, half=half,
    )  # fmt: skip

    def body(b, kern):
        Body(b, kern, parts).emit()

    body.parts = parts  # (body_parts: another kernel's stage)
    parts.names = [x for x in args.names() if x not in ("m", "n")]

    name = wf.tag() + output.name() + ("_st" if stagger else "")
    name += f"_ldb{ldb}" if ldb else ""
    return KernelDef(
        f"skinny_{wf.name}_k{k}{name}_mt{mt}_r{wr}_s{sl}_l{lb}"
        + ("_bf16" if half == "bf16" else "")
        + epilogue.name(),
        args,
        body,
        wgsize=32 * sl,
        max_grid=(lay.wgs, -(-m[1] // (16 * mt))),
        wg=2,
        host=host,
        meta={"grid": lay.contract},
    )


def body_parts(**params) -> SimpleNamespace:
    """The parts a Body takes for build_skinny(**params).

    Layout, format, epilogue, output; names: its arguments but m and n (another kernel's stage
    renames them).
    """
    return build_skinny(**params).body.parts


def grid_x(name: str, mt: int, wr: int, sl: int, tables: bool) -> int:
    """The persistent grid's workgroups: 4 a WGP (WGS), fewer where the LDS holds fewer at once.

    A workgroup's LDS: its waves' partial sums (a 16 B part a lane, wr mt 2 parts a wave) and an
    I-quant's tables. Workgroups past those resident would start only as others end, their whole
    walk after (8 waves at M 33 - 64: 64 KB, 2 a WGP, half the grid a second round).
    """
    from examples.gfx1201.gemm import model
    from examples.gfx1201.gemm.formats import grid

    lds = sl * wr * mt * 2 * 32 * 16
    if tables:
        _, row, _, gname = grid.FORMS[name]
        sign = 8 if mt == 1 else 16  # (GridDecode's sign entries: sign8 at mt 1)
        lds += (128 if name in grid.SIGN7 else 256) * sign + grid.GRID_ROWS[gname] * row
    return model.WGPS * max(1, min(WGS // model.WGPS, WGP_LDS // lds))


def _layout(wf, k, g, mt, wr, sl, lb, ldb, tables=False) -> SimpleNamespace:
    """The kernel's sizes, derived once from the build parameters (names as in the body)."""
    dtype = wf.plumb
    block_k = kb(dtype)
    # K's units (block_k lb a unit) go round the waves; a ragged K (not whole rounds) leaves the
    # last round's later waves one unit short (K 2880, 8 waves: 45 units, waves 0 - 4 take 6, 5 - 7
    # take 5)
    assert k % (block_k * lb) == 0 and k // (block_k * lb) >= sl
    ragged = k % (block_k * sl * lb) != 0
    assert not ragged or sl & (sl - 1) == 0, "a ragged K: 2^p waves (the trips' shift)"
    assert not wf.grouped or k % g == 0
    if wf.record:  # a record form: K in whole records
        assert k % wf.record[4] == 0
    row_k = ldb or k  # bytes of a row of W (its codes plane):
    w_row = row_k // (8 // BITS[dtype]) if wf.packed else row_k * (2 if wf.plain else 1)
    if ldb:
        assert ldb >= k and ldb % 64 == 0
    return SimpleNamespace(
        dtype=dtype,
        k=k,
        g=g,
        a_blocks=mt,
        w_blocks=wr,
        waves=sl,
        unit_blocks=lb,
        block_k=block_k,
        units_per_wave=-(-k // (block_k * sl * lb)),  # a wave's units of a row group (most)
        units_row=k // (block_k * lb),  # a row group's units
        ragged=ragged,
        unit_step=block_k * lb * sl,  # k from one of a wave's units to its next
        rows=16 * wr,  # a row group's rows of W
        ab=a_bytes(dtype),
        a_lane=block_k // 2 * a_bytes(dtype),  # bytes of A a lane loads a block
        w_lane=lane(dtype),  # bytes of W a lane loads a block
        w_row=w_row,
        # A's k over W's bytes as a shift (a packed form: 2^qshift k a byte)
        qshift=(8 // BITS[dtype]).bit_length() - 1 if wf.packed else 0,
        pairs_per_block=max(1, block_k // 2 // g) if wf.grouped else 1,  # (s, z) pairs a lane block
        high_row=k * wf.hib // 8,  # a 6-bit form's high plane: bytes a row
        wgs=(wgs := grid_x(wf.name, mt, wr, sl, tables)),  # the grid's x at most
        contract=(("n", 16 * wr, 1, wgs), ("m", 16 * mt, 1, 0)),  # launch.grid_of
    )


def _arguments(lay, wf, scales, output, epilogue, m, n):
    """The kernel's arguments and its host side (grid, checks)."""
    # (the order is the kernel arguments' layout)
    fields = {"A": ptr, "B": ptr, "D": ptr}
    fields |= scales.args() | wf.args() | output.args() | epilogue.args()
    fields["m"] = u32.within(*m)
    fields["n"] = u32.within(*n).multiple_of(lay.rows)
    args = Args(**fields)
    return args, host_of(lay.contract, args.names())


# ================================================================================================
# The device body
# ================================================================================================


class Body:
    """The kernel's body, phase by phase. Register-factory shorthands: v (per lane), s (scalar).

    Lane geometry: lane r + 16 h serves row r of every 16-row block (of A and of W) and the h-th
    half of each block's k.

    emit() is the whole kernel. Another kernel takes the body as a stage of its own (a megakernel:
    body_parts gives the parts): setup(), prefetch() and run() in phases, a subclass's map_unit
    and store as the hooks.
    """

    def __init__(self, b, kern, parts):
        self.b, self.kern, self.p = b, kern, parts
        self.lay = parts.lay

    # ---- the whole kernel --------------------------------------------------------------------

    def emit(self):
        """The kernel: setup, the first unit's loads, the walk (what prefetch and run do apart)."""
        self.setup()
        self._fetch()  # the first unit, before the loop
        self._walk()

    # ---- the body in phases: another kernel's stage (a megakernel) ------------------------------
    #
    # setup()     registers, offsets and the LDS's regions; no loads
    # prefetch()  the first unit's W (its codes, scales, high bits): loads that wait on no data
    # run()       the first unit's A, the walk over the row groups, each one's store()
    #
    # Hooks (a subclass's): map_unit(u) - the row group of W that unit u reads (a virtual matrix:
    # an MoE's chosen experts); store(n0) - row group n0's output (fragments() gives its parts);
    # claims() - a counter to claim units from (a claimed walk), or None (the static walk).

    def setup(self, grid=None):
        """Registers, offsets, the LDS's regions; no loads.

        grid: the workgroups walking (default: the plan's), row groups x, x + grid, ... for
        workgroup x.
        """
        b, lay = self.b, self.lay
        self._setup()
        if grid is not None:
            self.stride[...] = vmin(self.units, grid)
        self._allocate()
        self._setup_walk()
        self.claimed = self.claims()
        self.acc = [
            [b.v.f32(n=8, name=f"acc{j}{i}") for i in range(lay.a_blocks)]
            for j in range(lay.w_blocks)
        ]
        lds = b.lds()
        if self.p.wf.decoded:
            self.w.decoder(lds=lds if self.p.tables else None, sign8=lay.a_blocks == 1)
        self._setup_finish(lds)
        if self.claimed is not None:
            self._claim_setup(lds)

    def prefetch(self):
        """The first unit's W: its loads wait on nothing a stage before writes.

        The walk's fetches then load A after W's scales too (a loop's entry has its loads in
        flight in the steady state's order).
        """
        self.a_last = True
        self._fetch_parts(w=True, a=False)

    def run(self):
        """The first unit's A, then the walk."""
        self._fetch_parts(w=False, a=True)
        self._step()
        self._walk()

    def map_unit(self, u):
        """The row group of W unit u reads (a hook: the identity)."""
        return u

    def claims(self):
        """The claimed walk's counter (a hook: None, the static walk).

        A subclass's (pointer, byte offset) of a u32 that is 0 before any workgroup's setup: a
        workgroup's first unit is still its id, the rest are claimed - stride + the count's old
        value, wave 0 adding 1 two row groups ahead - so faster workgroups take more units (the
        co-resident workgroups of a WGP do not run at one rate). setup then waits on two claims.
        """
        return None

    def _claim_issue(self, into=None):
        """Wave 0 lane 0: the next claim into self.pending (or into) (not waited for).

        A device-scope atomic waits for the wave's stores first (thin's rule): issued before a row
        group's store, only the last one's (long done) are in flight.
        """
        b, v = self.b, self.b.v
        base, off = self.claimed
        b.wait(Counter("store"), comment="the stores before a device-scope atomic")
        with b.lanes(self.lane == 0):
            b.emit(
                O.op(
                    _hooks.hook("returning_atomic_add"),
                    self.pending if into is None else into,
                    v.u32(off, name="clo"),
                    v.u32(1, name="cl1"),
                    base,
                    **_hooks.returning(),
                    **_hooks.coherent(),
                    comment="the walk's unit claimed",
                )
            )

    def _claim_put(self, j, got=None):
        """Wave 0: the landed claim (self.pending, or got): a unit, into ring entry j (mod 4)."""
        b, v = self.b, self.b.v
        got = self.pending if got is None else got
        b.wait(got, comment="the claim's return")
        with b.lanes(self.lane == 0):
            at = v.u32(j & 3, name="clr")
            b.emit(O.ds_write(self.ring.at(at), v.u32(got + self.stride, name="clu")))

    def _claim_get(self, j):
        """Ring entry j's unit (mod 4), an SGPR (every lane read one LDS word)."""
        b, v, s = self.b, self.b.v, self.b.s
        x = v.u32(name="clx")
        b.emit(O.ds_read(x, self.ring.at(v.u32(j & 3, name="clg"))))
        b.wait(x)
        u = s.u32(first_lane(x), name="clu")
        b.uniform(u, why="every lane read one LDS word after its write's barrier")
        return s.u32(vmin(u, self.units), name="clun")  # (past the units: the walk's end)

    def _claim_setup(self, lds):
        """The ring of claimed units (row group g's in entry g mod 4), its first two claims in."""
        b, s = self.b, self.b.s
        self.ring = lds.region("claims", (4,), "b32")
        self.fetch_group = s.u32(0, name="fg")  # (the wave's fetch's row group: its count)
        self.group = s.u32(0, name="cg")  # (the computed row group's count)
        self.pending = b.v.u32(0, name="claim")
        first = b.v.u32(0, name="claim1")
        with b.waves([0]):  # (both in flight at once, then row group 3's)
            self._claim_issue(into=first)
            self._claim_issue()
            self._claim_put(s.u32(1, name="clj1"), got=first)
            self._claim_put(s.u32(2, name="clj2"))
            self._claim_issue()  # (row group 3's: put at row group 0's end)
        b.wait(self.ring)
        b.barrier("the walk's first claims in the LDS")

    def a_row0(self, u):
        """A's first row for unit u (a hook: None, A's rows the same for every unit).

        A subclass's expression: unit u multiplies A's rows a_row0(u) .. + m - 1 (a grouped GEMV:
        each unit's own rows of A, an MoE's routed tokens), from a base set with the W bases.
        """
        return None

    def store(self, n0):
        """Row group n0's output (a hook: D, through the epilogue, or quantized)."""
        if self.p.oquant:
            self._store_quantized(n0)
        else:
            self._store(n0)

    def _walk(self):
        """The row groups: multiply each unit while the next loads, then the store."""
        b, lay = self.b, self.lay
        if self.p.tables:  # (the tables are filled while the first unit loads)
            self.w.gd.fill(self.lane, lay.waves)
            b.wait(self.w.gd.lsign, self.w.gd.lgrid)
            b.barrier("the I-quant's tables stored")
        s = b.s
        for _ in b.loop(until=self.compute_unit >= self.units, name="group"):
            self._clear_accumulators()
            for _ in b.loop(self._trips(), name="blk"):
                for unit in self.unit_regs:
                    self._multiply(*unit)
                self._fetch()
            self._write_partials()
            if self.claimed is not None:  # (row group g + 3's claim in; g + 4's issued)
                with b.waves([0]):
                    self._claim_put(s.u32(self.group + 3, name="clp"))
                    self._claim_issue()
                b.wait(self.ring)
            self.store(s.u32(self.compute_unit * lay.rows, name="n0"))
            b.barrier("the partial sums read")
            if self.claimed is not None:
                self.group[...] = self.group + 1
                self.compute_unit[...] = self._claim_get(self.group)
            else:
                self.compute_unit[...] = self.compute_unit + self.stride

    # ---- setup: indices and a lane's addresses -----------------------------------------------

    def _setup(self):
        """Indices, the work's extent, and each lane's offsets into A and W at k 0."""
        b, kern, lay, p = self.b, self.kern, self.lay, self.p
        v, s = b.v, b.s
        self.a_base, self.w_base, self.d_base, self.m_rows, self.n_cols = kern.load(
            "A", "B", "D", "m", "n"
        )
        tid = kern.tid
        self.wave = s.u32(first_lane(tid >> 5), name="wave")
        if p.tables:  # (the tables' fill: each wave its own entries)
            b.wave_index(self.wave, lay.waves)
        self.lane = v.u32(tid & 31, name="lane")
        self.r, self.h = v.u32(self.lane & 15, name="r"), v.u32(self.lane >> 4, name="h")
        self.m_first = s.u32(kern.wgid_y * (16 * lay.a_blocks), name="m0")
        self.units = s.u32(self.n_cols >> (lay.rows.bit_length() - 1), name="groups")  # row groups
        self.stride = s.u32(vmin(self.units, lay.wgs), name="X")  # the grid's x: the walk's step

        # a lane's rows: row 16 i + r of A (row M - 1 past M) at k h * block_k / 2, and row
        # 16 j + r of the row group of W at the same k (its 16 B)
        a_row, r, h = lay.k * lay.ab, self.r, self.h
        a_row_of = [vmin(self.m_first + 16 * i + r, self.m_rows - 1) for i in range(lay.a_blocks)]
        self.a_offset = [
            v.u32(a_row_of[i] * a_row + h * lay.a_lane, name=f"aoff{i}")
            for i in range(lay.a_blocks)
        ]
        if lay.stripes:  # (row r's w_lane B columns 16 w_lane apart: h's the next)
            u = lay.w_lane
            self.w_offset = [
                v.u32(16 * j * lay.w_row + r * u + h * (16 * u), name=f"qoff{j}")
                for j in range(lay.w_blocks)
            ]
        else:
            self.w_offset = [
                v.u32((16 * j + r) * lay.w_row + h * lay.w_lane, name=f"qoff{j}")
                for j in range(lay.w_blocks)
            ]
        # the format's other planes: its scale pairs (or records) a row, a 6-bit form's high bits
        wf = p.wf
        self.w = wf.begin(b, kern)  # the weight format's reader and decoder
        if wf.decoded:
            self.side_base = self.w.side_ptr()
            self.side_row = self.w.side_row(lay.k)
            if wf.kscale:
                self.w.records(lay.pairs_per_block)
            self.side_offset = [
                self.w.side_lane(16 * j + r, self.side_row, f"szoff{j}")
                for j in range(lay.w_blocks)
            ]
        if wf.grouped:
            self.h_k = v.u32(h * (lay.block_k // 2), name="hk")
        if wf.six:
            self.high_base = self.w.high_ptr()
            uh = 4 * wf.hib  # (B2 in 16-row stripes of a lane's 4 hib bytes)
            self.high_offset = [
                v.u32(16 * j * lay.high_row + r * uh + h * (16 * uh), name=f"hoff{j}")
                for j in range(lay.w_blocks)
            ]

    def _allocate(self):
        """A unit's registers: each block's A (a_blocks), W (w_blocks), W's scales and high bits.

        Blocks of a group share its pairs: with g >= block_k and unit_blocks a power of 2, a unit
        starts on a multiple of its blocks' k, so block u's group is the unit's first + u // (g /
        block_k) (one load a group, not a block: w4 g 128 halves the scale loads).
        """
        v, lay, wf = self.b.v, self.lay, self.p.wf
        lb = lay.unit_blocks
        self.side_share = 1
        if wf.grouped and not wf.kscale and lay.g >= lay.block_k and lb & (lb - 1) == 0:
            self.side_share = min(lb, lay.g // lay.block_k)
        sides = [
            [self.w.alloc_side(f"xsz{u}{j}", lay.pairs_per_block) for j in range(lay.w_blocks)]
            if wf.decoded
            else []
            for u in range(0, lb, self.side_share)
        ]
        self.unit_regs = [
            (
                [v.u32(n=lay.a_lane // 4, name=f"xa{u}{i}") for i in range(lay.a_blocks)],
                [v.u32(n=lay.w_lane // 4, name=f"xq{u}{j}") for j in range(lay.w_blocks)],
                sides[u // self.side_share],
                [v.u32(n=wf.hib, name=f"xh{u}{j}") for j in range(lay.w_blocks)] if wf.six else [],
            )
            for u in range(lay.unit_blocks)
        ]

    # ---- the walk over K: which unit a wave loads next ---------------------------------------

    def _setup_walk(self):
        """The fetch position: row group, k, and the row group's bases."""
        b, kern, lay, p = self.b, self.kern, self.lay, self.p
        s = b.s
        self.fetch_unit = s.u32(kern.wgid, name="gf")
        # stagger: row group g starts (g mod 2^p) rounds of units on, 2^p <= a wave's units
        upw = lay.units_per_wave
        self.rot_mask = (1 << (upw.bit_length() - 1)) - 1 if p.stagger else 0
        self.fetch_k = s.u32(self._first_k(self.fetch_unit), name="kn")
        # with a rotation, a row group's walk ends after its count of units, not at K
        self.counted = bool(self.rot_mask)
        if self.counted:
            self.units_left = s.u32(upw, name="left")
        # each row group's 64-bit bases (lane offsets from them stay below a row group's bytes)
        self.group_base = {}

        def declare(name, expression):
            self.group_base[name] = s.ptr(expression, name=name)

        self._group_bases(self.fetch_unit, declare)

    def _trips(self):
        """The wave's units of a row group: its share of the rounds.

        A ragged K: one fewer past the last round's end.
        """
        lay, s = self.lay, self.b.s
        if not lay.ragged:
            return s.u32(lay.units_per_wave, name="trips")
        shift = lay.waves.bit_length() - 1
        return s.u32((lay.units_row + lay.waves - 1 - self.wave) >> shift, name="trips")

    def _first_k(self, u):
        """The wave's first k in row group u's walk: the stagger's rotation, the wave's place."""
        lay = self.lay
        mine = self.wave * (lay.block_k * lay.unit_blocks)
        return (u & self.rot_mask) * lay.unit_step + mine if self.rot_mask else mine

    def _group_bases(self, u, set_base):
        """Point the row group bases at row group u: W, its scale plane, its high plane.

        set_base(name, expression) declares or assigns each, in that order.
        """
        lay, wf, grp = self.lay, self.p.wf, self.map_unit(u)
        set_base("qb", self.w_base + mul_wide(grp, lay.rows * lay.w_row))
        a0 = self.a_row0(u)
        if a0 is not None:  # (A's rows of the unit: their base with the W bases)
            set_base("ab", self.a_base + mul_wide(a0, lay.k * lay.ab))
        if not (wf.native8 or wf.plain):
            set_base("szb", self.side_base + mul_wide(grp, lay.rows * self.side_row))
        if wf.six:
            set_base("hb", self.high_base + mul_wide(grp, lay.rows * lay.high_row))

    def _fetch(self):
        """Load the unit at k fetch_k of the fetch row group, and step to the wave's next unit.

        Past its row group's end the next unit is the first of the next row group (past the last
        row group, the last's again, unused).
        """
        self._fetch_parts(w=True, a=True)
        self._step()

    def _fetch_parts(self, w, a):
        """_fetch's loads without its step: W's (codes, high bits, scales) and/or A's."""
        b, lay, wf = self.b, self.lay, self.p.wf
        v, kn = b.v, self.fetch_k
        for j in range(lay.w_blocks if w else 0):  # a row's unit_blocks blocks back to back
            kbyte = kn >> lay.qshift if lay.qshift else kn * 2 if wf.plain else kn
            st = 16 if lay.stripes else 1  # (stripes: a row's byte c at 16 c, its 16 rows between)
            adr = v.u32(self.w_offset[j] + (kbyte << 4 if lay.stripes else kbyte), name="adr")
            for u in range(lay.unit_blocks):
                regs = self.unit_regs[u][1][j]
                o = 2 * lay.w_lane * u * st
                b.emit(O.global_load(regs, adr, self.group_base["qb"], offset=o))
            if wf.six:
                adr = v.u32(self.high_offset[j] + ((kn * wf.hib >> 3) << 4), name="adr")
                for u in range(lay.unit_blocks):
                    regs = self.unit_regs[u][3][j]
                    o = 8 * wf.hib * u * 16
                    b.emit(O.global_load(regs, adr, self.group_base["hb"], offset=o))
        a_last = getattr(self, "a_last", False)  # (prefetch's order: A after W's scales)
        for u in range(lay.unit_blocks * (1 + a_last)):
            u, a_now = (u % lay.unit_blocks, u >= lay.unit_blocks) if a_last else (u, True)
            a_regs, _, side_regs, _ = self.unit_regs[u]
            for i, x in enumerate(a_regs if a and a_now else []):
                adr = v.u32(self.a_offset[i] + kn * lay.ab, name="adr")
                for c in range(lay.a_lane // 16):
                    o = lay.block_k * lay.ab * u + 16 * c
                    a_base = self.group_base.get("ab", self.a_base)
                    b.emit(O.global_load(x[4 * c : 4 * c + 4], adr, a_base, offset=o))
            if a_last and a_now:
                continue
            if w and wf.decoded and u % self.side_share == 0:  # its group (one pair a row: none)
                gi = None
                if wf.grouped:
                    gi = v.u32(
                        (self.h_k + kn + lay.block_k * u) >> (lay.g.bit_length() - 1), name="gi"
                    )
                self.w.fetch_side(side_regs, self.side_offset, self.group_base.get("szb"), gi)

    def _step(self):
        """Advance the fetch position to the wave's next unit."""
        b, lay = self.b, self.lay
        kn, gf = self.fetch_k, self.fetch_unit
        if self.counted:  # round the row; after the wave's units, the next row group
            self.units_left[...] = self.units_left - 1
            kn[...] = kn + lay.unit_step
            with b.when(kn >= lay.k):
                kn[...] = kn - lay.k
            next_group = self.units_left == 0
        else:
            kn[...] = kn + lay.unit_step
            next_group = kn >= lay.k
        with b.when(next_group):
            if self.counted:
                self.units_left[...] = lay.units_per_wave
                gf[...] = self._next_group(gf)
                kn[...] = self._first_k(gf)
            else:  # (a ragged K: the wave's place again, not what is past K)
                kn[...] = self._first_k(0) if lay.ragged else kn - lay.k
                gf[...] = self._next_group(gf)

            def assign(name, expression):
                self.group_base[name][...] = expression

            self._group_bases(gf, assign)

    def _next_group(self, gf):
        """The fetch's next row group (past the last: the last's again, unused)."""
        if self.claimed is None:
            return vmin(gf + self.stride, self.units - 1)
        self.fetch_group[...] = self.fetch_group + 1
        return vmin(self._claim_get(self.fetch_group), self.units - 1)

    # ---- compute -------------------------------------------------------------------------------

    def _clear_accumulators(self):
        for row in self.acc:
            for c in row:
                for e in range(8):
                    c[e] = 0.0  # (0 as an i32 too)

    def _multiply(self, a_regs, w_regs, side_regs, high_regs):
        """Multiply one block into the accumulators.

        Per 16-k step, W's operand (decoded in place) against each of the a_blocks blocks of A.
        """
        b, lay, wf = self.b, self.lay, self.p.wf
        mnemonic = WMMA[lay.dtype if wf.native8 else self.p.half]
        for j in range(lay.w_blocks):
            kregs = self.w.side_regs(side_regs[j]) if wf.decoded else []
            b.wait(w_regs[j], *kregs, *high_regs[j : j + 1])
            for w, part in self._w_operands(w_regs[j], side_regs, high_regs, j):
                for i in range(lay.a_blocks):
                    a = a_regs[i][part]
                    b.wait(a)
                    c = self.acc[j][i]
                    mods = {"neg_lo": (1, 1, 0)} if lay.dtype == "i8" else {}  # A and W signed
                    b.emit(O.op(mnemonic, c, w, a, c, **mods))

    def _w_operands(self, w, side_regs, high_regs, j):
        """W's 16-bit (or 8-bit) operand of each step of the block, with A's matching dwords."""
        lay, wf = self.lay, self.p.wf
        if wf.native8:  # step s: dwords 2 s and 2 s + 1, of W and of A alike
            return [(w[2 * s : 2 * s + 2], slice(2 * s, 2 * s + 2)) for s in range(2)]
        if wf.plain:  # one step: the lane's 8 k of W as they are
            return [(w, slice(0, 4))]
        q = [w[e] for e in range(lay.w_lane // 4)]
        pairs = side_regs[j] if wf.igrid else self.w.pairs(side_regs[j], lay.pairs_per_block)
        highs = [high_regs[j][e] for e in range(wf.hib)] if wf.six else None
        u16 = lambda q=q: [(q[s // 2], 16 * (s % 2)) for s in range(4)]  # noqa: E731 (I-quants)
        ws = self.w.decode(q, pairs, highs, list(range(4)), u16)
        return [(x, slice(4 * s, 4 * s + 4)) for s, x in enumerate(ws)]

    # ---- reduce: the waves' partial sums meet in the LDS ---------------------------------------

    def _setup_finish(self, lds):
        """The LDS region of the waves' partial sums, and the finish's own bases.

        A part is 4 of a lane's sums of a 16 x 16 block; wave w finishes the parts p with
        p % waves == w, adding all waves' copies in wave order.
        """
        b, kern, lay, p = self.b, self.kern, self.lay, self.p
        self.parts = lay.w_blocks * lay.a_blocks * 2
        self.partials = lds.region("part", (lay.waves, self.parts, 32), "b128")
        if p.wf.native8:
            self.sa_base, self.sb_base = kern.load("SA", "SB")
        if p.oquant:
            (self.ds_base,) = kern.load("DS")
        self.compute_unit = b.s.u32(kern.wgid, name="gc")  # the row group being computed

    def _write_partials(self):
        """Each wave's accumulators to the LDS (an int8 sum made f32 first), then a barrier."""
        b, lay = self.b, self.lay
        for j in range(lay.w_blocks):
            for i in range(lay.a_blocks):
                acc = self.acc[j][i]
                if lay.dtype == "i8":
                    for e in range(8):
                        b.emit(O.op("v_cvt_f32_i32", acc[e], acc[e]))
                for c in range(2):
                    slot = self.partials.at(self.wave, (j * lay.a_blocks + i) * 2 + c, self.lane)
                    b.emit(O.ds_write(slot, acc[4 * c : 4 * c + 4]))
        b.wait(self.partials)
        b.barrier("the partial sums stored")

    def _part_place(self, p, n0):
        """Part p's block and this lane's place in D.

        (j of W, i of A, c its half), and the lane's row m0 + 16 i + r and first column
        n0 + 16 j + 8 h + 4 c of D (it holds 4 columns).
        """
        b, lay = self.b, self.lay
        j, rest = divmod(p, lay.a_blocks * 2)
        i, c = divmod(rest, 2)
        row = b.v.u32(self.m_first + 16 * i + self.r, name="drow")
        col = b.v.u32(n0 + 16 * j + self.h * 8 + 4 * c, name="dcol")
        return j, i, c, row, col

    # ---- finish a row group: scales, epilogue, store --------------------------------------------

    def _load_scales(self, row, col):
        """8-bit W: the row's SA and the 4 columns' SB (loads in flight)."""
        v, sc = self.b.v, self.p.scales
        sa, sb = v.f32(name="sa"), v.f32(n=4, name="sb")
        sc.load_row(self.b, self.sa_base, row, self.m_rows, sa)
        sc.load_cols(self.b, self.sb_base, sb, col)
        return sa, sb

    def _store_value(self, tot):
        """D's value: f32 as it is, else rounded to the half type."""
        if self.p.output.type == "f32":
            return tot
        return to_half(self.b, [tot[e] for e in range(4)], self.p.half)

    def fragments(self, n0, glu=None):
        """Row group n0's output, part by part, inside the region of the wave that finishes it.

        Each part's sums are added up over the waves (8-bit W: scaled).

        Yields (j, c, row, col, tot, up): W block j, half c; the lane's row of D and its first of
        4 columns (W's, the row group's 16 j + 8 h + 4 c on from n0); tot 4 f32 sums; up the glu
        up block's (16 columns on), None without glu (default: the epilogue's).
        """
        b, lay, p = self.b, self.lay, self.p
        v = b.v
        glu = p.epilogue.glu if glu is None else glu
        outs = [q for q in range(self.parts) if not glu or (q // (lay.a_blocks * 2)) % 2 == 0]
        for q, part in enumerate(outs):
            with b.when(self.wave == q % lay.waves):
                j, _, c, row, col = self._part_place(part, n0)
                if p.wf.native8:
                    sa, sb = self._load_scales(row, col)
                    if glu:  # (the up block's columns: 16 on)
                        sbu = v.f32(n=4, name="sbu")
                        b.emit(
                            O.global_load(sbu, v.u32((col + 16) * 4, name="sboff"), self.sb_base)
                        )
                tot = merge_part(b, self.partials, part, self.lane, lay.waves)
                up = None
                if glu:
                    up = merge_part(
                        b, self.partials, part + lay.a_blocks * 2, self.lane, lay.waves, "up"
                    )
                if p.wf.native8:
                    b.wait(sa, sb, *([sbu] if glu else []))
                    p.scales.scale(sa, [(tot, sb), *([(up, sbu)] if glu else [])])
                yield j, c, row, col, tot, up

    def _store(self, n0):
        """The plain finish: add up a part, scale, epilogue (glu: gate and up), store D."""
        b, kern, p = self.b, self.kern, self.p
        v, ob, glu = b.v, p.output.bytes, p.epilogue.glu
        for j, c, row, col, tot, up in self.fragments(n0):
            if glu:  # D's columns: n0 / 2 + 16 (j / 2) + 8 h + 4 c ..
                ocol = v.u32((n0 >> 1) + 16 * (j // 2) + self.h * 8 + 4 * c, name="ocol")
                if not (p.epilogue.bias or p.wf.native8):
                    b.discard(col, "glu without a bias: W's column unread")
                p.epilogue.apply_glu(
                    b, kern, tot, up, 4, row, col, ocol, self.m_rows, self.n_cols, p.half
                )
                off = v.u32((row * (self.n_cols >> 1) + ocol) * ob, name="doff")
            else:
                p.epilogue.apply(b, kern, tot, 4, row, col, self.m_rows, self.n_cols, p.half)
                off = v.u32((row * self.n_cols + col) * ob, name="doff")
            value = self._store_value(tot)
            with b.lanes(row < self.m_rows):
                b.emit(O.global_store(off, value, self.d_base))

    def _store_quantized(self, n0):
        """Output quantization: each row block's parts to one wave, quantized by groups.

        Row block i's parts all go to wave i % waves, which adds them up, scales, runs the
        epilogue, then quantizes each group of G columns: the group's amax over the lane's parts
        and its partner lane's (lane ^ 16), its scale, the codes.
        """
        b, kern, lay, p = self.b, self.kern, self.lay, self.p
        v, s = b.v, b.s
        qtype, group = p.oquant
        for i in range(lay.a_blocks):
            with b.when(self.wave == i % lay.waves):
                row = v.u32(self.m_first + 16 * i + self.r, name="drow")
                vals = {}
                for j in range(lay.w_blocks):
                    for c in range(2):
                        part = (j * lay.a_blocks + i) * 2 + c
                        col = v.u32(n0 + 16 * j + self.h * 8 + 4 * c, name="dcol")
                        tot = merge_part(b, self.partials, part, self.lane, lay.waves)
                        if p.wf.native8:
                            sa, sb = self._load_scales(row, col)
                            b.wait(sa, sb)
                            p.scales.scale(sa, [(tot, sb)])
                        p.epilogue.apply(
                            b, kern, tot, 4, row, col, self.m_rows, self.n_cols, p.half
                        )
                        vals[j, c] = (tot, col)
                per = group // 16  # W blocks a group
                for g0 in range(0, lay.w_blocks, per):
                    keys = [(j, c) for j in range(g0, g0 + per) for c in range(2)]
                    amax, bad = v.f32(0.0, name="oamax"), v.f32(0.0, name="obad")
                    for key in keys:
                        tot = vals[key][0]
                        for e in range(4):
                            fold(amax, bad, tot[e])
                    meet_halves(amax, bad, self.lane)
                    scale, inv = scale_inv(v, amax, bad, QMAX[qtype], ("osc", "oinv"))
                    with b.lanes(row < self.m_rows, self.h == 0):
                        sg = s.u32((n0 + 16 * g0) >> (group.bit_length() - 1), name="osg")
                        ngr = s.u32(self.n_cols >> (group.bit_length() - 1), name="ongr")
                        soff = v.u32((row * ngr + sg) * 4, name="osoff")
                        b.emit(O.global_store(soff, scale, self.ds_base))
                    for key in keys:
                        tot, col = vals[key]
                        q = encode(v, [tot[e] for e in range(4)], inv, qtype)
                        off = v.u32(row * self.n_cols + col, name="doff")
                        with b.lanes(row < self.m_rows):
                            b.emit(O.global_store(off, q, self.d_base))

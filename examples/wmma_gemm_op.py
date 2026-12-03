"""An example operation: example.wmma_gemm, D = A·Bᵀ on gfx1201's WMMA.

f16 or bf16 in and out, the products summed in f32. A port of nacre's
``examples/gfx1201/wmma_gemm.py`` (its 16-bit path): A is [M][K], B is [N][K] and D is [M][N],
all row-major. A workgroup computes a ``bm`` x 256 tile of D (``Tile``), a wave a 64 x 64 tile of
it, 4 x 4 WMMA blocks of 16 x 16. K goes in blocks of 32 (64 bytes of a row): the global loads of
a block run ``depth`` blocks ahead in registers, and the blocks alternate between two LDS slots,
so that a block's stores into one slot and its global loads overlap the WMMAs of the block in the
other. A row's four 16-byte chunks are stored XOR-swizzled by the row
(``Xor(by=1, into=2, mask=3, shift=1)``), so that the eight rows a ``ds_load_b128`` serves at a
time read eight places.

The kernel takes any M within the range it is built for: a tile past M stops at once, and a row
past M reads row M - 1 and stores nothing. N is a multiple of 256 and K a multiple of 64, at least
``tile.tail`` blocks (128 for the default tile). The registered implementation serves
1 <= M <= ``M_MAX``, N <= ``N_MAX`` and K <= ``K_MAX``: the byte offsets into A, B and D are 32-bit
(``2 M K``, ``2 N K`` and ``2 M N`` at most), and these bounds keep all three below 2^32.

nacre measured the default tile on an RX 9070 XT at 147 TFLOPS for M = N = K = 4096 (HIP events,
the best of 5 runs of 20 launches).
"""

from __future__ import annotations

from dataclasses import dataclass

from thin import KernelDef
from thin.dsl import Args, O, Xor, first_lane, ptr, u32
from thin.dsl import min as vmin

BN = 256
"""A workgroup's columns of D."""
BLOCK = 64
"""The bytes of a row a block of K holds: 32 16-bit elements."""
BK = BLOCK // 2
"""The K of a block."""
WM, WN = 64, 64
"""A wave's tile of D: 4 x 4 blocks of 16 x 16."""
WMMA = {"f16": "v_wmma_f32_16x16x16_f16", "bf16": "v_wmma_f32_16x16x16_bf16"}


@dataclass(frozen=True)
class Tile:
    """A workgroup's tile and its schedule.

    ``bm`` rows (64, 128 or 256) by BN columns; the grid's groups of ``g`` rows of tiles (a power
    of 2); the blocks the global loads run ahead (``depth``: 2, or 1).
    """

    bm: int = 256
    g: int = 4
    depth: int = 2

    @property
    def waves(self) -> int:
        """The waves of a workgroup."""
        return self.bm // WM * (BN // WN)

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
        """The blocks after the loop (those that fetch none), rounded up to a pair."""
        return 2 * ((self.depth + 2) // 2)


TILE = Tile()
M_MAX = 1 << 14
"""The largest M the implementation serves."""
N_MAX = 1 << 14
"""The largest N the implementation serves."""
K_MAX = 1 << 14
"""The largest K the implementation serves."""
OFFSET_LIMIT = 1 << 32
"""The 32-bit byte offsets: 2 M K (A), 2 N K (B) and 2 M N (D) must stay at or below this."""


def offsets_fit(m_hi: int, n_hi: int, k_hi: int) -> bool:
    """Whether the largest byte offsets into A, B, D (2 M K, 2 N K, 2 M N) fit in 32 bits.

    A row's last byte is at ``2 K`` past its start (A, B) and D's last active row ends at ``2 M N``;
    a row past M reads row M - 1 and stores nothing, so inactive lanes do not raise the bound.
    """
    return max(2 * m_hi * k_hi, 2 * n_hi * k_hi, 2 * m_hi * n_hi) <= OFFSET_LIMIT


def to_half(b, xs, half: str = "f16"):
    """The ``half`` pairs of the f32 values xs (an even count): len(xs) / 2 dwords.

    bf16 is each value's top half, rounded to nearest (half away from 0) by adding 0x8000 first.
    """
    v = b.v
    h = v.u32(n=len(xs) // 2, name="h")
    if half == "bf16":
        r = [v.u32(name="r") for _ in xs]
        for t, x in zip(r, xs, strict=True):
            b.emit(O.op("v_add_nc_u32", t, 0x8000, x))
        for e in range(len(xs) // 2):
            b.emit(O.op("v_perm_b32", h[e], r[2 * e + 1], r[2 * e], 0x07060302))
        return h
    for e in range(len(xs) // 2):
        lo, hi = v.u32(name="lo"), v.u32(name="hi")
        b.emit(O.op("v_cvt_f16_f32", lo, xs[2 * e]))
        b.emit(O.op("v_cvt_f16_f32", hi, xs[2 * e + 1]))
        b.emit(O.op("v_pack_b32_f16", h[e], lo, hi))
    return h


def build_wmma_gemm(
    m: tuple = (1, 1 << 14),
    n: tuple = (BN, 1 << 14),
    k: tuple | None = None,
    tile: tuple = (TILE.bm, TILE.g, TILE.depth),
    half: str = "f16",
) -> KernelDef:
    """The GEMM kernel for M, N and K within the ranges m, n and k.

    M is any, N a multiple of BN, K a multiple of 2 BK and at least tile.tail BK. half is the
    16-bit type (f16 or bf16) of A, B and D.
    """
    mnemonic = WMMA[half]
    t = Tile(*tile)
    bm, g, depth, rows, tail, threads = t.bm, t.g, t.depth, t.rows, t.tail, t.threads
    assert bm in (64, 128, 256) and g & (g - 1) == 0 and depth in (1, 2)
    k = k or (tail * BK, 1 << 14)
    # the address arithmetic is 32-bit: refuse ranges whose byte offsets could wrap
    if not offsets_fit(m[1], n[1], k[1]):
        raise ValueError(
            f"wmma_gemm: m <= {m[1]}, n <= {n[1]}, k <= {k[1]} let a 32-bit byte offset exceed 2^32"
            " (2 M K, 2 N K or 2 M N)"
        )
    args = Args(
        A=ptr,
        B=ptr,
        D=ptr,
        m=u32.within(*m),
        n=u32.within(*n).multiple_of(BN),
        k=u32.within(*k).multiple_of(2 * BK),
    )

    def host(bind, A, B, D, m, n, k):  # noqa: N803 - the matrices' names
        return bind(
            grid=(n // BN * g, -(-m // (bm * g))),
            args={"A": A, "B": B, "D": D, "m": m, "n": n, "k": k},
        )

    def body(b, kern):
        v, s = b.v, b.s
        a_ptr, b_ptr, d_ptr, mm, nn, kk = kern.load("A", "B", "D", "m", "n", "k")
        # A size whose range is one value (an op's N and K: the implementation compiles a kernel for
        # them) is a constant of the code: its loop count and the addresses' strides are then too.
        if n[0] == n[1]:
            nn = n[0]
        if k[0] == k[1]:
            kk = k[0]
        tid = kern.tid
        wave = s.u32(first_lane(tid >> 5), name="wave")
        lane = v.u32(tid & 31, name="lane")
        # The waves are (bm / 64) x 4: wave w computes rows 64 (w >> 2) and columns 64 (w & 3).
        wm, wn = s.u32(wave // (BN // WN), name="wm"), s.u32(wave % (BN // WN), name="wn")

        # Workgroup x of row y of the grid is tile (g y + x % g, x / g) of D: the workgroups at work
        # together cover g rows of tiles and a few columns, and share A and B in the caches. A tile
        # past M (the last group's, of an M not a multiple of bm g) has nothing to do.
        wx = kern.wgid
        tl = s.u32(kern.wgid_y * g + (wx & (g - 1)), name="tile")
        b.exit_when(tl * bm >= mm, comment="a tile past M")
        row0 = s.u32(tl * bm, name="row0")
        col0 = s.u32((wx >> (g.bit_length() - 1)) * BN, name="col0")

        # ---- the LDS: two slots of A's bm and B's 256 rows, 4 chunks of 16 B (8 k) a row. A row's
        #      chunk c is stored at c ^ ((row >> 1) & 3): lanes r .. r + 7 of a ds_load_b128 read 8
        #      rows' chunk c, which this puts in 8 places of the 32 banks.
        lds = b.lds(budget=64 * 1024)
        a_ring = lds.region("A", (2, bm, 4), "b128", swizzle=Xor(by=1, into=2, mask=3, shift=1))
        b_ring = lds.region("B", (2, BN, 4), "b128", swizzle=Xor(by=1, into=2, mask=3, shift=1))
        a_slot, b_slot = a_ring.parts("A0", "A1"), b_ring.parts("B0", "B1")

        # ---- the global loads: lane t brings A's and B's rows (t >> 2) + rows i, chunk t & 3, at
        #      offset kf, the next block's byte in a row.
        lr, lc = v.u32(tid >> 2, name="lr"), v.u32(tid & 3, name="lc")
        rb = s.u32(kk * 2, name="rb") if not isinstance(kk, int) else 2 * kk  # a row's bytes
        ga = [  # (a row past M reads row M - 1, and its D is not stored)
            v.u32(vmin(row0 + lr + rows * i, mm - 1) * rb + lc * 16, name=f"ga{i}")
            for i in range(bm // rows)
        ]
        gb = [
            v.u32((col0 + lr + rows * i) * rb + lc * 16, name=f"gb{i}") for i in range(BN // rows)
        ]
        # depth sets of the loads' registers, block i's in set i % depth
        xs = [
            (
                [v.u32(n=4, name=f"xa{d}{i}") for i in range(bm // rows)],
                [v.u32(n=4, name=f"xb{d}{i}") for i in range(BN // rows)],
            )
            for d in range(depth)
        ]
        # An odd workgroup starts halfway along K and goes round: rows 2^n bytes apart meet in the
        # memory channels, and this puts the two halves of each pair of workgroups apart.
        kf = s.u32((kern.wgid & 1) * ((rb >> 1) & ~63), name="kf")

        def fetch(d):
            """Load the block at byte kf of a row into set d, and step kf, round the row."""
            xa, xb = xs[d]
            for gofs, x in zip(ga, xa, strict=True):
                b.emit(O.global_load(x, v.u32(gofs + kf, name="adr"), a_ptr))
            for gofs, x in zip(gb, xb, strict=True):
                b.emit(O.global_load(x, v.u32(gofs + kf, name="adr"), b_ptr))
            kf[...] = kf + 64
            with b.when(kf == rb):
                kf[...] = 0

        # a lane's store places: rows rows on keep the swizzle
        wa = a_ring.pointer(0, lr, lc, name="wa")
        wb = b_ring.pointer(0, lr, lc, name="wb")

        def put(slot, d):
            """Store set d into the slot."""
            xa, xb = xs[d]
            for i, x in enumerate(xa):
                b.wait(x)
                b.emit(O.ds_write(wa.at(slot, rows * i, 0), x))
            for i, x in enumerate(xb):
                b.wait(x)
                b.emit(O.ds_write(wb.at(slot, rows * i, 0), x))

        # ---- the fragments: lane r + 16 h reads row r of a 16-row block, chunk h of the k-step
        #      (the WMMA's K is 16, two chunks). B's rows are D's columns: the WMMA computes D^T's
        #      blocks, so that a lane holds 8 adjacent columns of a row of D.
        fr, fh = v.u32(lane & 15, name="fr"), v.u32(lane >> 4, name="fh")
        acc = [
            [v.f32(0.0, n=8, name=f"acc{i}{j}") for j in range(WN // 16)] for i in range(WM // 16)
        ]
        steps = 2  # a block's two fragments a lane, chunks fh and fh + 2
        fa = [[v.u32(n=4, name=f"fa{st}{i}") for i in range(WM // 16)] for st in range(steps)]
        fb = [[v.u32(n=4, name=f"fb{st}{j}") for j in range(WN // 16)] for st in range(steps)]
        arow = v.u32(wm * WM + fr, name="arow")
        brow = v.u32(wn * WN + fr, name="brow")
        # the read places: 16 rows on keep the swizzle, a k-step's 2 chunks on do not
        ra = [a_ring.pointer(0, arow, fh + 2 * st, name=f"ra{st}") for st in range(steps)]
        rp = [b_ring.pointer(0, brow, fh + 2 * st, name=f"rb{st}") for st in range(steps)]

        def reads(slot, st):
            """Read k-step st's fragments of the block in the slot."""
            for i, f in enumerate(fa[st]):
                b.emit(O.ds_read(f, ra[st].at(slot, 16 * i, 0)))
            for j, f in enumerate(fb[st]):
                b.emit(O.ds_read(f, rp[st].at(slot, 16 * j, 0)))

        def mults(st):
            """Multiply fragment st into the accumulators.

            A lane of half h holds the same k of A as of B, so each pairs.
            """
            for i, f in enumerate(fa[st]):
                for j, gfr in enumerate(fb[st]):
                    b.wait(f, gfr)
                    c = acc[i][j]
                    b.emit(O.op(mnemonic, c, gfr, f, c))

        def block(i, left):
            """Compute block i, of which `left` blocks follow, in slot i % 2.

            First it stores block i + 1 into the other slot, which the last barrier freed, and
            fetches block i + 1 + depth into the registers that freed, under the first k-step's
            WMMAs; then it meets the others at the barrier, and the next block's first reads
            overlap this one's last WMMAs.
            """
            slot = i % 2
            reads(slot, 1)
            if left:
                d = (i + 1) % depth
                put(1 - slot, d)
                if left > depth:
                    fetch(d)
            mults(0)
            if left:
                b.wait(a_slot[1 - slot], b_slot[1 - slot], comment="the next block stored")
                b.barrier("the next block stored")
                reads(1 - slot, 0)
            mults(1)

        # The first depth blocks are fetched ahead, then the blocks go in pairs (a slot each); the
        # last tail blocks, which fetch none, follow the loop. (K >> 6 is a row's bytes >> 7, the
        # pairs of blocks.)
        trips = (
            (kk >> 6) - tail // 2
            if isinstance(kk, int)
            else s.u32((kk >> 6) - tail // 2, name="trips")
        )
        for d in range(depth):
            fetch(d)
        put(0, 0)
        b.wait(a_slot[0], b_slot[0], comment="the first block stored")
        b.barrier("the first block stored")
        fetch(depth % 2 if depth == 2 else 0)  # block depth, into the set block 0 freed
        reads(0, 0)
        if not (isinstance(trips, int) and trips == 0):  # (a constant K of the tail alone: no loop)
            for _ in b.loop(trips, name="blk"):
                block(0, tail + 1)
                block(1, tail + 1)
        for i in range(tail):
            block(i, tail - 1 - i)

        # ---- D: block (i, j) of D^T gives lane r + 16 h row 16 i + r of the wave's tile, columns
        #      16 j + 8 h .. 16 j + 8 h + 7: 8 16-bit values, 16 B.
        drow = v.u32(row0 + wm * WM + fr, name="drow")
        dcol = v.u32(col0 + wn * WN + fh * 8, name="dcol")
        for i in range(WM // 16):
            for j in range(WN // 16):
                c = acc[i][j]
                h = to_half(b, [c[e] for e in range(8)], half)
                off = v.u32(((drow + 16 * i) * nn + dcol + 16 * j) * 2, name="doff")
                with b.lanes(drow + 16 * i < mm):
                    b.emit(O.global_store(off, h, d_ptr))
        b.put_label("L_end", from_branches=True)

    name = "wmma_gemm" + ("_bf16" if half == "bf16" else "")
    if t != TILE:
        name += f"_bm{bm}_g{g}_d{depth}"
    return KernelDef(
        name,
        args,
        body,
        wgsize=threads,
        max_grid=(n[1] // BN * g, -(-m[1] // (bm * g))),
        wg=2,
        host=host,
    )


def _spec():
    from thin.opspec import Choice, In, Int, Out, Spec

    class Gemm(Spec, name="example.wmma_gemm", distinct=(("A", "B", "D"),)):
        """D = A·Bᵀ of 16-bit A (m x k) and B (n x k).

        D (m x n) is of the same type (f16 or bf16, ``half``); the products are summed in f32.
        The three row-major tensor byte ranges must be disjoint.
        """

        m = Int(lo=1)
        n = Int(lo=1)
        k = Int(lo=1)
        half = Choice("f16", "bf16", default="f16")

        def signature(op):  # noqa: N805 - the spelling
            return {
                "A": In(str(op.half), op.m, op.k),
                "B": In(str(op.half), op.n, op.k),
                "D": Out(str(op.half), op.m, op.n),
            }

        def inputs(op, seed):  # noqa: N805
            import numpy as np

            rng = np.random.default_rng(seed)
            return {
                "A": codes(rng.standard_normal((int(op.m), int(op.k))), str(op.half)),
                "B": codes(rng.standard_normal((int(op.n), int(op.k))), str(op.half)),
            }

        def check(op, inputs, outputs):  # noqa: N805
            import numpy as np

            hf = str(op.half)
            want = values(inputs["A"], hf) @ values(inputs["B"], hf).T
            got = values(outputs["D"], hf)
            err = np.abs(got - want) / (np.abs(want) + 1)
            if err.max() < 2e-2:
                return None
            i, j = (int(x) for x in np.unravel_index(err.argmax(), err.shape))
            return (
                f"D[{i}, {j}] = {got[i, j]:.4g}, want {want[i, j]:.4g}"
                f" (max relative error {err.max():.3g})"
            )

    return Gemm


def codes(x, half: str):
    """The 16-bit codes (uint16) of the values x: f16, or bf16 rounded to nearest even."""
    import numpy as np

    if half == "f16":
        return np.asarray(x, np.float16).view(np.uint16)
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def values(c, half: str):
    """The f64 values of 16-bit codes."""
    import numpy as np

    c = np.asarray(c, np.uint16)
    if half == "f16":
        return c.view(np.float16).astype(np.float64)
    return (c.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


Gemm = _spec()


def tiles_fit(op, tile: Tile = TILE) -> bool:
    """Whether the tiled kernel takes op's sizes (its 32-bit offsets cover them, M up to M_MAX)."""
    return (
        op.n % BN == 0
        and op.k % (2 * BK) == 0
        and op.k >= tile.tail * BK
        and op.n <= N_MAX
        and op.k <= K_MAX
    )


def _register():
    from thin import compile
    from thin.opspec import implements

    # One kernel serves every M up to M_MAX for a given N and K (at most N_MAX, K_MAX), its
    # constants; offsets_fit(M_MAX, N_MAX, K_MAX) holds, so no served launch wraps an offset.
    assert offsets_fit(M_MAX, N_MAX, K_MAX)

    @implements(
        Gemm, covers=lambda op, **_: tiles_fit(op), serves=lambda op, **_: {"m": (1, M_MAX)}
    )
    def tiled(op):
        n, k = int(op.n), int(op.k)
        kern = compile(build_wmma_gemm, m=op.m.range, n=(n, n), k=(k, k), half=str(op.half))
        return kern(A=op.A, B=op.B, D=op.D, m=op.m, n=op.n, k=op.k)

    return tiled


tiled = _register()

"""An example operation: example.matmul (C = A·B, f16 in, f32 out) and its implementation lds.

The kernel is tutorial 6's ``matmul_lds``: each workgroup stages 64 x 32 tiles of A and
Bᵀ through the LDS and computes a 64 x 64 tile of C with WMMA. Its sizes are build
parameters, so the implementation serves no field: every op of new sizes compiles its
own kernel, and the op's tensor sizes are constants of it (``Bound.extents``).
"""

from __future__ import annotations

from typing import ClassVar

from thin import KernelDef
from thin.dsl import Args, O, ptr

WMMA = "v_wmma_f32_16x16x16_f16"
BM = BN = 64
"""A workgroup's tile of C."""
BK = 32
"""The K a step stages."""


def _lane_rh(b, k):
    """(r, h) of the lane: it holds row (A) or column (B, C) r, half h of K."""
    v = b.v
    return v.u32(k.lane & 15, name="r"), v.u32(k.lane >> 4, name="h")


def _store_tile(b, c, d, row, col, r, h, n):
    """Stores the 16 x 16 tile d at C[row:, col:] (C has n columns)."""
    at = b.v.u32(((row + 8 * h) * n + col + r) * 4, name="c_at")
    for e in range(8):
        b.emit(O.global_store(at, d[e], c, offset=e * n * 4))


class _Tiles:
    """The LDS stage of A and Bᵀ, and the lane's places in it."""

    def __init__(self, b, k, K):  # noqa: N803 - the matrix's name
        v = b.v
        lds = b.lds()
        self.As = lds.region("As", (1, BM, BK), "f16")
        self.Bs = lds.region("Bs", (1, BN, BK), "f16")
        t = k.tid
        # 64 rows of 64 bytes are 256 pieces of 16 bytes, two a lane: rows t // 4
        # and t // 4 + 32, piece t % 4.
        self.put_a = self.As.pointer(0, t >> 2, (t & 3) * 8, name="put_a")
        self.put_b = self.Bs.pointer(0, t >> 2, (t & 3) * 8, name="put_b")
        row, col = k.wgid_y * BM, k.wgid * BN
        self.a_at = v.u32(((row + (t >> 2)) * K + (t & 3) * 8) * 2, name="a_at")
        self.b_at = v.u32(((col + (t >> 2)) * K + (t & 3) * 8) * 2, name="b_at")
        self.ga, self.gb = v.u32(n=8, name="ga"), v.u32(n=8, name="gb")
        self.K = K
        # Wave w computes quarter (w // 2, w % 2) of the tile.
        self.r, self.h = _lane_rh(b, k)
        self.wr, self.wc = k.wave >> 1, k.wave & 1
        self.get_a = self.As.pointer(0, self.wr * 32 + self.r, 8 * self.h, name="get_a")
        self.get_b = self.Bs.pointer(0, self.wc * 32 + self.r, 8 * self.h, name="get_b")

    def fetch(self, b, a, bt):
        """Issues the loads of the next step's pieces."""
        for j in range(2):
            o = j * 32 * self.K * 2
            b.emit(O.global_load(self.ga[4 * j : 4 * j + 4], self.a_at, a, offset=o))
            b.emit(O.global_load(self.gb[4 * j : 4 * j + 4], self.b_at, bt, offset=o))
        self.a_at += BK * 2
        self.b_at += BK * 2

    def put(self, b):
        """Stores the fetched pieces into the LDS."""
        b.wait(self.ga, self.gb)
        for j in range(2):
            b.emit(O.ds_write(self.put_a.at(0, 32 * j, 0), self.ga[4 * j : 4 * j + 4]))
            b.emit(O.ds_write(self.put_b.at(0, 32 * j, 0), self.gb[4 * j : 4 * j + 4]))

    def compute(self, b, acc, fa, fb):
        """The step's WMMAs: two 16s of K, 2 x 2 tiles each."""
        for kk in range(BK // 16):
            for i in range(2):
                b.emit(O.ds_read(fa[i], self.get_a.at(0, 16 * i, 16 * kk)))
                b.emit(O.ds_read(fb[i], self.get_b.at(0, 16 * i, 16 * kk)))
            b.wait(fa, fb)
            for i in range(2):
                for j in range(2):
                    b.emit(O.op(WMMA, acc[i][j], fa[i], fb[j], acc[i][j]))

    def store(self, b, k, c, acc, N):  # noqa: N803 - the matrix's name
        """Stores the workgroup's 64 x 64 tile of C."""
        row, col = k.wgid_y * BM + self.wr * 32, k.wgid * BN + self.wc * 32
        for i in range(2):
            for j in range(2):
                _store_tile(b, c, acc[i][j], row + 16 * i, col + 16 * j, self.r, self.h, N)


def build_matmul_lds(M: int = 64, N: int = 64, K: int = 128) -> KernelDef:  # noqa: N803
    """C (M x N, f32) = A (M x K, f16) · B, given Bᵀ (N x K); M, N multiples of 64, K of 32."""

    def body(b, k):
        v = b.v
        a, bt, c = k.load()
        t = _Tiles(b, k, K)
        acc = [[v.f32(0.0, n=8, name=f"acc{i}{j}") for j in range(2)] for i in range(2)]
        fa = [v.u32(n=4, name=f"fa{i}") for i in range(2)]
        fb = [v.u32(n=4, name=f"fb{j}") for j in range(2)]
        for _ in b.loop(K // BK):
            t.fetch(b, a, bt)
            t.put(b)
            b.wait(t.As, t.Bs)
            b.barrier()  # the tiles are in the LDS: compute
            t.compute(b, acc, fa, fb)
            b.barrier()  # every wave is done with them: the next step may overwrite
        t.store(b, k, c, acc, N)

    grid = (N // BN, M // BM)

    def host(bind, *, a, bt, c):
        return bind(grid=grid, args={"a": a, "bt": bt, "c": c})

    return KernelDef(
        "matmul_lds",
        Args(a=ptr, bt=ptr, c=ptr),
        body,
        wgsize=128,
        wg=2,
        max_grid=grid,
        host=host,
    )


def _spec():
    from thin.opspec import In, Int, Out, Spec

    class Matmul(Spec, name="example.matmul"):
        """C = A·B over f16 A (m x k) and Bᵀ (n x k), f32 C (m x n)."""

        m = Int(lo=64)
        n = Int(lo=64)
        k = Int(lo=32)
        dists: ClassVar[dict] = {"span": [3]}

        def signature(op):  # noqa: N805 - the spelling
            return {
                "a": In("f16", op.m, op.k),
                "bt": In("f16", op.n, op.k),
                "c": Out("f32", op.m, op.n),
            }

        def inputs(op, seed, *, span=3):  # noqa: N805
            import numpy as np

            rng = np.random.default_rng(seed)
            a = rng.integers(-span, span + 1, (op.m, op.k)).astype(np.float16)
            bt = rng.integers(-span, span + 1, (op.n, op.k)).astype(np.float16)
            return {"a": a.view(np.uint16), "bt": bt.view(np.uint16)}  # f16: their bits

        def check(op, inputs, outputs):  # noqa: N805
            import numpy as np

            # Small integers: every product and sum is exact in f32.
            a, bt = (inputs[n].view(np.float16).astype(np.float32) for n in ("a", "bt"))
            want = a @ bt.T
            wrong = np.argwhere(outputs["c"] != want)
            if not len(wrong):
                return None
            i, j = (int(x) for x in wrong[0])
            return f"c[{i}, {j}] = {outputs['c'][i, j]}, want {want[i, j]} ({len(wrong)} wrong)"

    return Matmul


Matmul = _spec()


def _register():
    from thin import compile
    from thin.opspec import implements

    def covers(op):
        return op.m % BM == 0 and op.n % BN == 0 and op.k % BK == 0

    @implements(Matmul, covers=covers)
    def lds(op):
        kern = compile(build_matmul_lds, M=op.m, N=op.n, K=op.k)
        return kern(a=op.a, bt=op.bt, c=op.c)

    return lds


lds = _register()

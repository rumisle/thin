"""Launch contracts for the thin tutorials, written as a caller would write them.

Each Spec states the tensors the kernel is given (dtype and shape), which of those
tensors are distinct allocations, and the argument ranges and ``max_grid`` the
tutorial already declares. It does not add a bound just because a proof asked for
one. A size the kernel indexes with the launch grid stays in the kernel's own
hints (``4*cols*grid.x``); an op field cannot name the grid.

``distinct`` is the race contract: an output tensor is a different allocation from
each input it is stored beside. Two read-only inputs may alias; the tutorials do
not promise they are distinct.
"""

from __future__ import annotations

from typing import ClassVar

from thin.opspec import In, Int, Out, Spec

# Tutorial 1's index is a 32-bit ``i * 4`` (``i = wgid * 256 + tid``). That is a real
# requirement of the kernel, not a prover residual: n * 4 must fit in 32 bits, and the
# workgroup id that forms i must too. ex_vadd_b256 states a tighter served range; here
# the contract states exactly the bound the 32-bit index needs.
N_TUTORIAL = Int(lo=0, hi=1 << 30)
# gx ≤ 2^24. With 256 lanes, i = gx*256 + tid still fits the same 32-bit byte offset.
VADD_MAX_GRID = (1 << 24,)
# examples/vadd.py: the kernel is compiled for this range, max_grid 2^22.
N_SERVED = Int(lo=1, hi=(1 << 30) - 1)
# Tutorial 3: cols is a multiple of the wave (or of 32*depth), at most 2^17.
COLS = Int(lo=32, hi=1 << 17)
COLS_AHEAD2 = Int(lo=64, hi=1 << 17)
COLS_AHEAD4 = Int(lo=128, hi=1 << 17)


def _vadd():
    class VAdd(Spec, name="tutorial.vadd", distinct=(("x", "z"), ("y", "z"))):
        """z[i] = x[i] + y[i] for i < n, three f32 buffers. z is not x and not y.

        n ≤ 2^30 and at most 2^24 workgroups: the index is a 32-bit ``i * 4``.
        """

        n = N_TUTORIAL

        def signature(op):  # noqa: N805
            return {"x": In("f32", op.n), "y": In("f32", op.n), "z": Out("f32", op.n)}

        def inputs(op, seed):  # noqa: N805
            import numpy as np

            n = int(op.n) if int(op.n) else 1
            rng = np.random.default_rng(seed)
            return {"x": rng.standard_normal(n).astype(np.float32),
                    "y": rng.standard_normal(n).astype(np.float32)}

        def check(op, inputs, outputs):  # noqa: N805
            return None

    return VAdd


def _vadd_served():
    class VAddServed(Spec, name="tutorial.vadd_served", distinct=(("x", "z"), ("y", "z"))):
        """The example vadd kernel: n in 1 .. 2^30-1, one f32 buffer each, z distinct from x and y."""

        n = N_SERVED

        def signature(op):  # noqa: N805
            return {"x": In("f32", op.n), "y": In("f32", op.n), "z": Out("f32", op.n)}

        def inputs(op, seed):  # noqa: N805
            import numpy as np

            rng = np.random.default_rng(seed)
            return {"x": rng.standard_normal(int(op.n)).astype(np.float32),
                    "y": rng.standard_normal(int(op.n)).astype(np.float32)}

        def check(op, inputs, outputs):  # noqa: N805
            return None

    return VAddServed


def _rowsum(cls_name, spec_name, cols_field):
    class Rowsum(Spec, name=spec_name, distinct=(("x", "out"),)):
        """out[row] is the sum of x[row, :cols]. x and out are different allocations.

        One workgroup a row, at most 4096 (the tutorial's max_grid). x holds that
        many rows; the kernel hints state the size as ``4*cols*grid.x``.
        """

        cols = cols_field

        def signature(op):  # noqa: N805
            # 4096 is the tutorial's max_grid: the caller allocates a row per legal workgroup.
            # The kernel's hints size the launch as 4*cols*grid.x, which that allocation covers.
            return {"x": In("f32", 4096, op.cols), "out": Out("f32", 4096)}

        def inputs(op, seed):  # noqa: N805
            import numpy as np

            rng = np.random.default_rng(seed)
            return {"x": rng.standard_normal(int(op.cols)).astype(np.float32)}

        def check(op, inputs, outputs):  # noqa: N805
            return None

    Rowsum.__name__ = cls_name
    Rowsum.__qualname__ = cls_name
    return Rowsum


def _columns():
    class Columns(Spec, name="tutorial.columns"):
        """One f32 per lane (256) per workgroup, at most 4096 workgroups. No second tensor."""

        def signature(op):  # noqa: N805
            # 256 lanes, at most 4096 workgroups (the tutorial's max_grid).
            return {"out": Out("f32", 4096 * 256)}

        def inputs(op, seed):  # noqa: N805
            return {}

        def check(op, inputs, outputs):  # noqa: N805
            return None

    return Columns


def _transpose(n: int):
    class Transpose(Spec, name=f"tutorial.transpose_{n}", distinct=(("src", "dst"),)):
        """src and dst are distinct n x n f32 matrices. The grid is (n/32, n/32)."""

        def signature(op):  # noqa: N805
            return {"src": In("f32", n, n), "dst": Out("f32", n, n)}

        def inputs(op, seed):  # noqa: N805
            import numpy as np

            return {"src": np.zeros((n, n), np.float32)}

        def check(op, inputs, outputs):  # noqa: N805
            return None

    Transpose.__name__ = f"Transpose{n}"
    Transpose.__qualname__ = f"Transpose{n}"
    return Transpose


def _matmul(kind: str, M: int, N: int, K: int):  # noqa: N803 - matrix names
    class Matmul(Spec, name=f"tutorial.matmul_{kind}_{M}x{N}x{K}", distinct=(("a", "c"), ("bt", "c"))):
        """C (M x N, f32) = A (M x K, f16) · B, given Bᵀ (N x K). C is not A and not Bᵀ.

        A and Bᵀ are both only read, so the interface does not require them distinct.
        Sizes are the kernel's build parameters; the grid is (N/16 or N/64, M/16 or M/64)
        as that kernel declares.
        """

        def signature(op):  # noqa: N805
            return {
                "a": In("f16", M, K),
                "bt": In("f16", N, K),
                "c": Out("f32", M, N),
            }

        def inputs(op, seed):  # noqa: N805
            import numpy as np

            return {
                "a": np.zeros((M, K), np.float16).view(np.uint16),
                "bt": np.zeros((N, K), np.float16).view(np.uint16),
            }

        def check(op, inputs, outputs):  # noqa: N805
            return None

    Matmul.__name__ = f"Matmul_{kind}_{M}x{N}x{K}"
    Matmul.__qualname__ = Matmul.__name__
    return Matmul


VAdd = _vadd()
VAddServed = _vadd_served()
Rowsum = _rowsum("Rowsum", "tutorial.rowsum", COLS)
RowsumAhead2 = _rowsum("RowsumAhead2", "tutorial.rowsum_ahead2", COLS_AHEAD2)
RowsumAhead4 = _rowsum("RowsumAhead4", "tutorial.rowsum_ahead4", COLS_AHEAD4)
Columns = _columns()
Transpose64 = _transpose(64)
Transpose4096 = _transpose(4096)
MATMULS = {
    (kind, M, N, K): _matmul(kind, M, N, K)
    for kind in ("global", "lds", "double")
    for M, N, K in ((64, 64, 128), (4096, 4096, 4096))
}


# The fourteen certified tutorials, in the thin-exp tag order, and the Spec a caller writes.
CASES: ClassVar[list] = [
    ("ex_vadd_b256", VAddServed),
    ("t01_vadd", VAdd),
    ("t03_rowsum", Rowsum),
    ("t03_rowsum_ahead2", RowsumAhead2),
    ("t03_rowsum_ahead4", RowsumAhead4),
    ("t04_columns_pad1", Columns),
    ("t04_transpose64", Transpose64),
    ("t04_transpose4096", Transpose4096),
    ("t06_global_64x64x128", MATMULS[("global", 64, 64, 128)]),
    ("t06_global_4096x4096x4096", MATMULS[("global", 4096, 4096, 4096)]),
    ("t06_lds_64x64x128", MATMULS[("lds", 64, 64, 128)]),
    ("t06_lds_4096x4096x4096", MATMULS[("lds", 4096, 4096, 4096)]),
    ("t06_double_64x64x128_pad16", MATMULS[("double", 64, 64, 128)]),
    ("t06_double_4096x4096x4096_pad16", MATMULS[("double", 4096, 4096, 4096)]),
]

"""examples/wmma_gemm_op.py on the emulator: D = A·Bᵀ against numpy across shapes and tiles.

The shapes reach the kernel's edges: M of 1, M within a tile and past a tile (its rows past M read
row M - 1 and store nothing; a tile past M stops at once), several tiles of columns, groups of
tile rows (``g``), odd workgroups that start halfway along K, the smallest K a tile takes, and
depth 1's schedule.
"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def no_store():
    import thin

    before = thin.use_store(None)
    yield
    thin.use_store(before)


def _run(m, n, k, tile=None, half="f16", seed=0, fixed=False):
    import thin
    from examples.wmma_gemm_op import TILE, build_wmma_gemm, codes, values

    t = tile or (TILE.bm, TILE.g, TILE.depth)
    sizes = {"n": (n, n), "k": (k, k)} if fixed else {}
    kern = thin.compile(build_wmma_gemm, tile=t, half=half, **sizes)
    rng = np.random.default_rng(seed)
    a = codes(rng.standard_normal((m, k)), half)
    bt = codes(rng.standard_normal((n, k)), half)
    d = np.full((m, n), 0x7E00, np.uint16)  # NaN: an element left unstored shows
    out = kern(A=a, B=bt, D=d, m=m, n=n, k=k).emulate()
    want = values(a, half) @ values(bt, half).T
    got = values(out["D"], half)
    return np.abs(got - want) / (np.abs(want) + 1)


@pytest.mark.parametrize(
    ("m", "n", "k", "tile"),
    [
        (1, 256, 128, None),  # one row: the rest of the tile reads row 0
        (100, 256, 128, None),  # within one tile; the other workgroups of the group stop at once
        (1100, 256, 128, None),  # g = 4: the fifth tile row is partial, three are past M
        (257, 512, 192, (128, 1, 2)),  # two column tiles, a partial tile, 6 blocks of K
        (300, 256, 256, (64, 2, 1)),  # depth 1, groups of 2 rows of 64
        (64, 256, 64, (64, 1, 1)),  # depth 1's smallest K: 2 blocks, the tail alone
        (128, 256, 128, (128, 4, 2)),  # depth 2's smallest K
    ],
)
def test_f16_matches_numpy(m, n, k, tile):
    err = _run(m, n, k, tile)
    assert err.max() < 2e-2, err.max()


@pytest.mark.parametrize(("m", "n", "k"), [(70, 256, 256), (130, 512, 128)])
def test_constant_n_and_k_match_numpy(m, n, k):
    """N and K fixed at compile time (the op's kernels): constant strides and trip count."""
    err = _run(m, n, k, (128, 2, 2), fixed=True)
    assert err.max() < 2e-2, err.max()


def test_bf16_matches_numpy():
    err = _run(200, 256, 128, (128, 2, 2), half="bf16")
    assert err.max() < 3e-2, err.max()


def test_the_op_checks_under_every_schedule():
    """thin.check: the op's inputs, every schedule, the spec's check."""
    import thin
    from examples.wmma_gemm_op import Gemm

    assert thin.check(Gemm(m=40, n=256, k=128), impl="tiled", seeds=(0,)) == []


def test_the_op_refuses_sizes_the_tiles_do_not_take():
    from examples.wmma_gemm_op import Gemm, tiles_fit

    assert tiles_fit(Gemm(m=5, n=256, k=128))
    assert not tiles_fit(Gemm(m=5, n=200, k=128))  # N not a multiple of 256
    assert not tiles_fit(Gemm(m=5, n=256, k=96))  # K not a multiple of 64
    assert not tiles_fit(Gemm(m=5, n=256, k=64))  # under the default tile's 4 blocks

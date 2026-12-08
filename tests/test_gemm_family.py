"""examples/gfx1201/gemm (the gfx1201 GEMM family) on the emulator, against f64 references.

Covers the family: the tiled kernel for f16 / bf16 / fp8 / int8 / w4 / w2 /
w1 / w8 and its stream-K, and the skinny kernel for every quantized form, at partial M, several
tiles and both halves.
"""

from __future__ import annotations

import numpy as np
import pytest

from examples.gfx1201.gemm import plan as _plan
from examples.gfx1201.gemm.formats import layout


@pytest.fixture(autouse=True)
def no_store():
    """Each test's kernels compiled afresh (no store), and released after it: this process's
    records of them (the Kernel, its definition, the emulator's loaded program: ~2 MB a kernel)
    would otherwise outlive the test, over the hundreds of distinct kernels here."""
    import thin
    from thin.runtime import emulated, kernel, params

    before = thin.use_store(None)
    yield
    thin.use_store(before)
    kernel.forget()
    params._DEFS.clear()
    emulated._SPECS.clear()


def _err(got, want):
    return float(np.abs(got - want).max() / np.sqrt((want**2).mean()))


SCHEDS = (None, {"order": "reverse"}, {"resident": 1}, {"wave_jitter": 1})


def _safe(make, scheds=SCHEDS):
    """Run make() (a fresh Bound each time) on the emulator under several schedules.

    The emulator faults on out-of-bounds accesses, LDS races, missing waits and hazards; the
    outputs must also agree bit for bit across the schedules (no order dependence).
    """
    outs = [make().emulate(sc) for sc in scheds]
    for o in outs[1:]:
        for name, x in outs[0].items():
            assert np.array_equal(np.asarray(x).view(np.uint8), np.asarray(o[name]).view(np.uint8))
    return outs[0]


def _run(kern, scheds=SCHEDS[:2], **args):
    """_safe for kern(**args): every array argument copied afresh for each schedule (by default
    two: the format tests run all of SCHEDS through _safe)."""
    return _safe(
        lambda: kern(**{n: v.copy() if isinstance(v, np.ndarray) else v for n, v in args.items()}),
        scheds,
    )


_DKW = {}  # (more of dense.build_gemm's parameters for _wrun's dense builds: the stream-K test)


def _side_rows(c, n):
    """A converter's side plane (SZ / H) in [N][row bytes], whatever its layout (side16)."""
    from examples.gfx1201.gemm import formats

    side = "H" if "H" in c.planes else "SZ"
    if not c.side16:
        return c.planes[side]
    return formats.row_side(c.planes[side], n, formats.KSPEC[c.kscale][0] if c.kscale else 4)


def _skp(dtype, n, k, m, half="f16", ldb=None, **opts):
    """skinny's build parameters as plan.skinny_plan plans them (M up to m's bucket's top) for the
    weight's facts and the options opts (Options' fields), less side16 and the options."""
    from examples.gfx1201.gemm import weight

    w = weight.facts(dtype, n, k, half if dtype == "f16" else None, ldb=ldb)
    p = _plan.skinny_plan(w, m, half, _plan.Options(**opts)).build_params()
    drop = ("side16", "epilogue", "out", "oquant")
    return {x: v for x, v in p.items() if x not in drop}


def _wrun(skeleton, c, a, m, n, k, half="f16", skw=None, pad=0, side16=False, **extra):
    """A canonical weight c (a converter's planes and build parameters) times A through a skeleton,
    under every schedule (the dense kernel with a small tile): D's values, [M][N] f64. skw: more
    of skinny's build parameters. pad: B's rows padded by pad k (ldb = K + pad; the pad's bytes
    0xFF, never read). side16: the side plane in 16-row blocks (formats.block_side)."""
    import thin
    from examples.gfx1201.gemm import dense, formats, skinny

    fmt = {x: v for x, v in c.fmt.items() if x != "g"}
    blocked = side16 and not c.side16  # (the converters' planes are side16 already)
    fmt |= {"side16": True} if side16 else {}
    if skeleton == "skinny":
        g = {"g": c.g} if c.g else {}
        p = {**_skp(c.dtype, n, k, m, half), **(skw or {})}
        p |= {"ldb": k + pad} if pad else {}
        kern = thin.compile(skinny.build_skinny, **p, **g, **fmt)
        size = {}
    else:
        tile = (64, 1, 1, 2, 64, 32, 32 if c.dtype in ("w8g", "f8") else 64)
        g = {"g": c.g} if c.g else {}
        g |= {"ldb": 1 << 15} if pad else {}
        dkw = {"k": (k, k), **_DKW} if _DKW else {}
        kern = thin.compile(
            dense.build_gemm, dtype=c.dtype, tile=tile, half=half, **g, **fmt, **dkw
        )
        size = {"k": k, **({"ldb": k + pad} if pad else {})}
    planes = {x: c.planes[x] for x in ("B", "B2", "SZ", "H", "GS") if x in c.planes}
    if blocked:
        from examples.gfx1201.gemm import formats

        side = "H" if "H" in planes else "SZ"
        es = formats.KSPEC[c.kscale][0] if c.kscale else 4
        planes[side] = formats.block_side(planes[side], n, es)
    if pad:  # (B's rows ldb = K + pad apart, the pad's bytes 0xFF: a striped form's 16-row groups)
        form = formats.plumbing(c.dtype)
        planes["B"] = layout.pad_ldb(planes["B"], n, k, k + pad, form, 0xFF)
    d = np.zeros((m, n), np.uint16)
    out = _run(kern, SCHEDS, A=a, D=d, **planes, **extra, m=m, n=n, **size)
    return layout.values(out["D"], half).reshape(m, n)


def _check(got, want, tol):
    """Elementwise against the f64 reference (normalized max error), and a bias test: the mean
    signed error within 4 standard errors of 0."""
    assert _err(got, want) < tol
    e = (np.asarray(got, np.float64) - want).ravel()
    assert abs(e.mean()) <= 4 * e.std() / np.sqrt(e.size) + 1e-9 * np.abs(want).max()


def _scaled_inputs(rng, dtype, m, n, k):
    if dtype == "i8":
        a = rng.integers(-128, 128, (m, k)).astype(np.int8).view(np.uint8)
        b = rng.integers(-128, 128, (n, k)).astype(np.int8).view(np.uint8)
        av, bv = a.view(np.int8).astype(np.float64), b.view(np.int8).astype(np.float64)
    else:
        import ml_dtypes

        f8 = ml_dtypes.float8_e4m3fn if dtype == "fp8" else ml_dtypes.float8_e5m2
        a = rng.integers(0, 256, (m, k)).astype(np.uint8) & 0xBF
        b = rng.integers(0, 256, (n, k)).astype(np.uint8) & 0xBF
        av, bv = a.view(f8).astype(np.float64), b.view(f8).astype(np.float64)
    sa = (rng.random(m) * 1e-2).astype(np.float32)
    sb = (rng.random(n) * 1e-2).astype(np.float32)
    b = layout.stripe(b, n).reshape(n, k)  # (8-bit W's device layout: 16-row stripes)
    return a, b, sa, sb, (av @ bv.T) * sa[:, None] * sb[None, :]


@pytest.mark.parametrize(
    ("dtype", "half", "m", "n", "k", "tile"),
    [
        ("f16", "f16", 70, 256, 256, (128, 1, 1, 2)),
        ("f16", "bf16", 130, 512, 256, (128, 2, 1, 2)),
        ("f16", "f16", 260, 256, 256, (256, 1, 1, 2)),
    ],
)
def test_tiled_16bit(dtype, half, m, n, k, tile):
    import thin
    from examples.gfx1201.gemm import dense

    kern = thin.compile(dense.build_gemm, dtype=dtype, tile=tile, half=half)
    rng = np.random.default_rng(0)
    a = layout.codes(rng.standard_normal((m, k)), half)
    b = layout.codes(rng.standard_normal((n, k)), half)
    d = np.full((m, n), 0x7E00, np.uint16)
    scheds = SCHEDS[:1] if m * n > 50000 else SCHEDS[:2]  # (the 1 s budget: two tile rows)
    out = _run(kern, scheds, A=a, B=layout.stripe(b, n), D=d, m=m, n=n, k=k)
    want = layout.values(a, half) @ layout.values(b, half).T
    _check(layout.values(out["D"], half).reshape(m, n), want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(
    ("dtype", "tile", "m", "n"),
    [
        ("f16", (128, 1, 1, 2, 64, 32, 32), 70, 144),
        ("f16", (64, 1, 1, 2, 128, 64, 32), 33, 256),
        ("fp8", (64, 1, 1, 2, 64, 32, 64), 20, 80),
        ("w4", (64, 1, 1, 2, 64, 32, 64), 65, 128),
    ],
)
def test_tiled_small_tiles(dtype, tile, m, n):
    """Tiles narrower than 256 columns and waves smaller than 64 x 64, with M and N tails."""
    import thin
    from examples.gfx1201.gemm import dense

    k, group = 256, 64
    rng = np.random.default_rng(9)
    kw = {"g": group} if dtype == "w4" else {}
    kern = thin.compile(dense.build_gemm, dtype=dtype, tile=tile, **kw)
    if dtype == "fp8":
        a, b, sa, sb, want = _scaled_inputs(rng, dtype, m, n, k)
        args = {"A": a, "B": b, "SA": sa, "SB": sb}
    elif dtype == "w4":
        ins = layout.wn_inputs(rng, n, k, group, "f16", 4)
        a = layout.codes(rng.standard_normal((m, k)) / 4, "f16")
        args = {"A": a.reshape(-1), "B": ins["B"], "SZ": ins["SZ"]}
        want = layout.values(a, "f16") @ layout.dequantize(ins["B"], ins["SZ"], n, k, group).T
    else:
        a = layout.codes(rng.standard_normal((m, k)), "f16")
        b = layout.codes(rng.standard_normal((n, k)), "f16")
        args = {"A": a, "B": layout.stripe(b, n)}
        want = layout.values(a, "f16") @ layout.values(b, "f16").T
    d = np.full(m * n + 64, 0x7E00, np.uint16)
    got = _run(kern, **args, D=d, m=m, n=n, k=k)["D"]
    assert (got[m * n :] == 0x7E00).all()
    _check(layout.values(got[: m * n], "f16").reshape(m, n), want, 1e-2)


def _split1(tile):
    """A tile with split 1 (its split: the plan's stream-K)."""
    return (tile[0], tile[1], 1, *tile[3:])


def test_split_tile_without_stream_k_is_data_parallel():
    """A table tile's split where stream-K is not built (f32 D) runs data-parallel: the plan
    builds (the build refuses a split)."""
    from examples.gfx1201.gemm import plan, weight

    w = weight.facts("i8", 128, 2048)
    o = plan.Options(out="f32")
    tile, stream, _ = plan.schedule(w, "f16", (65, 128), (128, 1, 2, 2, 128, 32, 64), o)
    assert tile[2] == 1 and not stream
    plan.DensePlan(w, "f16", (65, 128), tile, stream, options=o).build()


def test_tiled_split_tile_is_stream_k():
    """A table tile's split 2 runs as stream-K (K known; plan.schedule), its cut tiles summed in
    the kernel; the build refuses a split (split K's slices and sum kernel are gone)."""
    import thin
    from examples.gfx1201.gemm import dense, plan, weight

    m, n, k = 40, 256, 256
    w = weight.facts("f16", n, k, "f16")
    split2 = (64, 1, 2, 2, 64, 32, 32)  # (4 tiles; the tile's size is not the subject)
    tile, stream, slots = plan.schedule(w, "f16", (33, 64), split2, plan.Options())
    assert tile[2] == 1 and stream
    kern = plan.DensePlan(w, "f16", (33, 64), tile, stream, slots).build()
    assert "_sk" in kern.name
    rng = np.random.default_rng(3)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    b = layout.codes(rng.standard_normal((n, k)), "f16")
    d = _run(kern, A=a, B=layout.stripe(b, n), D=np.full((m, n), 0x7E00, np.uint16), m=m, n=n, k=k)[
        "D"
    ]
    want = layout.values(a, "f16") @ layout.values(b, "f16").T
    _check(layout.values(d, "f16").reshape(m, n), want, 1e-2)
    with pytest.raises(ValueError, match="stream-K"):
        thin.compile(dense.build_gemm, dtype="f16", tile=(128, 1, 2, 2), k=(k, k))


@pytest.mark.parametrize("dtype", ["i8", "fp8", "bf8"])
def test_tiled_8bit(dtype):
    import thin
    from examples.gfx1201.gemm import dense

    m, n, k = 70, 256, 256
    a, b, sa, sb, want = _scaled_inputs(np.random.default_rng(1), dtype, m, n, k)
    kern = thin.compile(dense.build_gemm, dtype=dtype, tile=(128, 1, 1, 2))
    d = np.full((m, n), 0x7E00, np.uint16)
    out = _run(kern, A=a, B=b, SA=sa, SB=sb, D=d, m=m, n=n, k=k)
    _check(layout.values(out["D"], "f16").reshape(m, n), want, 1e-2)


@pytest.mark.parametrize(
    ("dtype", "group", "half"),
    [("w4", 128, "f16"), ("w2", 64, "f16"), ("w1", 64, "f16"), ("w4", 64, "bf16")],
)
def test_tiled_wn(dtype, group, half):
    import thin
    from examples.gfx1201.gemm import dense

    m, n, k = 70, 256, 256
    rng = np.random.default_rng(4)
    bits = layout.BITS[dtype]
    ins = layout.wn_inputs(rng, n, k, group, half, bits)
    a = layout.codes(rng.standard_normal((m, k)) / 4, half)
    kern = thin.compile(dense.build_gemm, dtype=dtype, tile=(128, 1, 1, 2), half=half, g=group)
    d = np.full((m, n), 0x7E00, np.uint16)
    out = _run(kern, A=a.reshape(-1), B=ins["B"], SZ=ins["SZ"], D=d, m=m, n=n, k=k)
    w = layout.dequantize(ins["B"], ins["SZ"], n, k, group, half, bits)
    want = layout.values(a, half).reshape(m, k) @ w.T
    _check(layout.values(out["D"], half).reshape(m, n), want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(
    ("dtype", "n", "split"), [("f16", 272, 1), ("f16", 208, 2), ("i8", 144, 1), ("w4", 80, 1)]
)
def test_tiled_n_tail(dtype, n, split):
    """N not a multiple of the tile's 256: B's rows past N clamp, D's columns past N stay."""
    import thin
    from examples.gfx1201.gemm import dense

    m, k, group = 20, 256, 64
    rng = np.random.default_rng(6)
    kw = {"g": group} if dtype == "w4" else {}
    # (split: stream-K, K known; 2 slots: the tile's 2 units cut, one each)
    kw |= {"k": (k, k), "slots": 2} if split > 1 else {}
    kern = thin.compile(dense.build_gemm, dtype=dtype, tile=(128, 1, 1, 2), stream=split > 1, **kw)
    if dtype == "i8":
        a, b, sa, sb, want = _scaled_inputs(rng, dtype, m, n, k)
        args = {"A": a, "B": b, "SA": sa, "SB": sb}
    elif dtype == "w4":
        ins = layout.wn_inputs(rng, n, k, group, "f16", 4)
        a = layout.codes(rng.standard_normal((m, k)) / 4, "f16")
        args = {"A": a.reshape(-1), "B": ins["B"], "SZ": ins["SZ"]}
        want = layout.values(a, "f16") @ layout.dequantize(ins["B"], ins["SZ"], n, k, group).T
    else:
        a = layout.codes(rng.standard_normal((m, k)), "f16")
        b = layout.codes(rng.standard_normal((n, k)), "f16")
        args = {"A": a, "B": layout.stripe(b, n)}
        want = layout.values(a, "f16") @ layout.values(b, "f16").T
    d = np.full(m * n + 64, 0x7E00, np.uint16)
    got = _run(kern, **args, D=d, m=m, n=n, k=k)["D"]
    assert (got[m * n :] == 0x7E00).all()  # nothing stored past D
    got = got[: m * n]
    _check(layout.values(got, "f16").reshape(m, n), want, 1e-2)


@pytest.mark.parametrize(("dtype", "m"), [("i8", 5), ("fp8", 16), ("i8", 40), ("fp8", 128)])
def test_skinny_8bit(dtype, m):
    import thin
    from examples.gfx1201.gemm import skinny

    n, k = 64, 512
    a, b, sa, sb, want = _scaled_inputs(np.random.default_rng(5), dtype, m, n, k)
    kern = thin.compile(skinny.build_skinny, **_skp(dtype, n, k, m))
    d = np.full((m, n), 0x7E00, np.uint16)
    out = _run(kern, A=a, B=b, SA=sa, SB=sb, D=d, m=m, n=n)
    _check(layout.values(out["D"], "f16").reshape(m, n), want, 1e-2)


@pytest.mark.parametrize(
    ("dtype", "m", "group"),
    [
        ("w4", 1, 128),
        ("w4", 3, 32),
        ("w2", 9, 64),
        ("w1", 16, 64),
        ("w8", 17, None),
        ("w4", 100, 64),
    ],
)
def test_skinny_quantized(dtype, m, group):
    import thin
    from examples.gfx1201.gemm import skinny

    n, k = 64, 512
    rng = np.random.default_rng(6)
    if dtype == "w8":
        q = rng.integers(0, 256, (n, k)).astype(np.uint8)
        sz = layout.sz_pairs(
            rng.random(n) * 1e-2, rng.integers(126, 131, n).astype(np.float64), "f16"
        )
        ins = {"B": layout.stripe(q, n).reshape(-1), "SZ": sz}
        s, z = layout.halves(sz, "f16")
        w = (q.astype(np.float64) - z[:, None]) * s[:, None]
        kern = thin.compile(skinny.build_skinny, **_skp("w8", n, k, m))
    else:
        bits = layout.BITS[dtype]
        ins = layout.wn_inputs(rng, n, k, group, "f16", bits)
        w = layout.dequantize(ins["B"], ins["SZ"], n, k, group, "f16", bits)
        kern = thin.compile(skinny.build_skinny, **_skp(dtype, n, k, m), g=group)
    a = layout.codes(rng.standard_normal((m, k)) / 4, "f16")
    d = np.full((m, n), 0x7E00, np.uint16)
    out = _run(kern, A=a.reshape(-1), D=d, m=m, n=n, **ins)
    want = layout.values(a, "f16").reshape(m, k) @ w.T
    _check(layout.values(out["D"], "f16").reshape(m, n), want, 1e-2)


@pytest.mark.parametrize(("half", "m"), [("f16", 1), ("f16", 13), ("bf16", 33), ("f16", 100)])
def test_skinny_16bit(half, m):
    """A 16-bit W streamed as it is (no dequantization): the f16 / bf16 decode path."""
    import thin
    from examples.gfx1201.gemm import skinny

    n, k = 64, 512
    rng = np.random.default_rng(7)
    a = layout.codes(rng.standard_normal((m, k)), half)
    w = layout.codes(rng.standard_normal((n, k)) * 0.1, half)
    kern = thin.compile(skinny.build_skinny, **_skp("f16", n, k, m, half))
    d = np.full((m, n), 0x7E00, np.uint16)
    out = _run(kern, A=a, B=layout.stripe(w, n), D=d, m=m, n=n)
    want = layout.values(a, half) @ layout.values(w, half).T
    _check(layout.values(out["D"], half).reshape(m, n), want, 1e-2 if half == "f16" else 3e-2)


def _gen_to_half(half):
    """D[i] (a 16-bit pair) = to_half(P[2 i], P[2 i + 1]): the kernels' output rounding alone."""
    from examples.gfx1201.gemm.epilogue import to_half
    from thin import KernelDef
    from thin.dsl import Args, O, ptr

    def body(b, k):
        p, d = k.load("P", "D")
        i = b.v.u32(k.tid, name="i")
        x = b.v.f32(n=2, name="x")
        b.emit(O.global_load(x, b.v.u32(i * 8, name="po"), p))
        b.wait(x)
        h = to_half(b, [x[0], x[1]], half)
        b.emit(O.global_store(b.v.u32(i * 4, name="do"), h, d))

    return KernelDef(f"to_half_{half}", Args(P=ptr, D=ptr), body, wgsize=128, max_grid=(1,))


def test_bf16_store_rounds_to_nearest_even():
    """The kernels' bf16 output rounding (epilogue.to_half) is round-to-nearest-even, as `codes`."""
    import thin

    rng = np.random.default_rng(8)
    top = rng.integers(0, 1 << 16, 256).astype(np.uint32) & 0x807F | 0x3F00  # normal, finite
    low = np.array([0x8000, 0x7FFF, 0x8001, 0, 0xFFFF] * 52)[:256].astype(np.uint32)  # ties
    p0 = ((top << 16) | low).view(np.float32)
    kern = thin.compile(_gen_to_half, half="bf16")
    out = _safe(lambda: kern.bind(grid=1, args={"P": p0.copy(), "D": np.zeros(256, np.uint16)}))
    assert (out["D"] == layout.codes(p0, "bf16")).all()


def _epilogue_ref(x, bias, act, res):
    if bias is not None:
        x = x + bias
    if act == "silu":
        x = x / (1 + np.exp(-x))
    elif act == "gelu_tanh":
        # (0.5 (1 + tanh u) as sigmoid(2 u): 1 + tanh u cancels to 0 in f64 below u -19)
        with np.errstate(over="ignore"):  # (e^-2u past f64: x / inf, -0 as it should)
            x = x / (1 + np.exp(-2 * np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
    if res is not None:
        x = x + res
    return x


@pytest.mark.parametrize(
    ("half", "m", "bias", "act", "res"),
    [
        ("f16", 5, True, "silu", False),
        ("f16", 20, False, "gelu_tanh", True),
        ("bf16", 3, True, None, True),
    ],
)
def test_skinny_epilogue(half, m, bias, act, res):
    """Bias, activation and residual after the skinny kernel's sums, against the f64 chain."""
    import thin
    from examples.gfx1201.gemm import skinny
    from examples.gfx1201.gemm.epilogue import Epilogue

    n, k = 64, 512
    rng = np.random.default_rng(10)
    a = layout.codes(rng.standard_normal((m, k)), half)
    w = layout.codes(rng.standard_normal((n, k)) * 0.1, half)
    bv = layout.codes(rng.standard_normal(n), half)
    rv = layout.codes(rng.standard_normal((m, n)), half)
    epi = Epilogue(bias=bias, act=act, residual=res)
    kern = thin.compile(skinny.build_skinny, **_skp("f16", n, k, m, half), epilogue=epi.key)
    extra = {**({"BIAS": bv} if bias else {}), **({"R": rv} if res else {})}
    out = _run(kern, A=a, B=layout.stripe(w, n), D=np.zeros((m, n), np.uint16), m=m, n=n, **extra)
    x = layout.values(a, half) @ layout.values(w, half).T
    want = _epilogue_ref(
        x,
        layout.values(bv, half) if bias else None,
        act,
        layout.values(rv, half) if res else None,
    )
    _check(layout.values(out["D"], half).reshape(m, n), want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize("act", ["silu", "gelu_tanh"])
def test_epilogue_special_values(act):
    """f(-inf) = -0, f(+inf) = +inf, NaN stays NaN."""
    import thin
    from examples.gfx1201.gemm import skinny

    m, n, k = 3, 32, 512
    a = np.zeros((m, k))
    a[0, 0], a[1, 0], a[2, 0] = np.inf, np.inf, np.nan
    w = np.full((n, k), 0.5)
    w[:, 0] = -1.0
    w[n // 2 :, 0] = 1.0  # row 0: -inf in the first half of the columns, +inf in the second
    kern = thin.compile(skinny.build_skinny, **_skp("f16", n, k, m), epilogue=(False, act, False))
    out = kern(
        A=layout.codes(a, "f16"),
        B=layout.stripe(layout.codes(w, "f16"), n),
        D=np.zeros((m, n), np.uint16),
        m=m,
        n=n,
    )
    d = out.emulate()["D"].reshape(m, n)
    assert (d[0, : n // 2] == 0x8000).all() and (d[0, n // 2 :] == 0x7C00).all()
    assert np.isnan(layout.values(d[2], "f16")).all()


@pytest.mark.parametrize(
    ("dtype", "split", "epi", "m", "n"),
    [
        ("f16", 1, (True, "silu", True), 70, 272),
        ("fp8", 1, (True, "gelu_tanh", False), 33, 128),
        ("f16", 2, (True, "silu", True), 20, 208),
    ],
)
def test_tiled_epilogue(dtype, split, epi, m, n):
    """The tiled kernel's epilogue in its store (split 2: stream-K's, in the last wave's)."""
    import thin
    from examples.gfx1201.gemm import dense

    k = 256
    rng = np.random.default_rng(11)
    if dtype == "fp8":
        a, b, sa, sb, x = _scaled_inputs(rng, dtype, m, n, k)
        args = {"A": a, "B": b, "SA": sa, "SB": sb}
    else:
        a = layout.codes(rng.standard_normal((m, k)), "f16")
        b = layout.codes(rng.standard_normal((n, k)) * 0.1, "f16")
        args = {"A": a, "B": layout.stripe(b, n)}
        x = layout.values(a, "f16") @ layout.values(b, "f16").T
    bias, act, res = epi
    bv = layout.codes(rng.standard_normal(n), "f16")
    rv = layout.codes(rng.standard_normal((m, n)), "f16")
    extra = {**({"BIAS": bv} if bias else {}), **({"R": rv} if res else {})}
    tile = (128, 1, 1, 2, 64, 32, 32)
    kw = {"k": (k, k), "stream": True} if split > 1 else {}  # (stream-K: its epilogue, last wave)
    kern = thin.compile(dense.build_gemm, dtype=dtype, tile=tile, epilogue=epi, **kw)
    got = _run(kern, **args, **extra, D=np.zeros(m * n, np.uint16), m=m, n=n, k=k)["D"]
    want = _epilogue_ref(
        x,
        layout.values(bv, "f16") if bias else None,
        act,
        layout.values(rv, "f16") if res else None,
    )
    _check(layout.values(got, "f16").reshape(m, n), want, 1e-2)


def _glu_interleave(gate, up):
    """W's rows for a glu epilogue: gate and up blocks of 16 rows interleaved."""
    n2, k = gate.shape
    return np.stack([gate.reshape(-1, 16, k), up.reshape(-1, 16, k)], 1).reshape(2 * n2, k)


@pytest.mark.parametrize(("dtype", "m"), [("f16", 7), ("w4", 3), ("fp8", 18)])
def test_skinny_glu(dtype, m):
    """SwiGLU in the skinny kernel: D = silu(A Wg^T + bg) (A Wu^T + bu) + R, from 16-row blocks."""
    import thin
    from examples.gfx1201.gemm import skinny

    n2, k, group = 64, 512, 64
    rng = np.random.default_rng(12)
    epi = (True, "silu", True, True)
    if dtype == "fp8":
        a, w, sa, sb, x = _scaled_inputs(rng, dtype, m, 2 * n2, k)
        args = {"A": a, "B": w, "SA": sa, "SB": sb}
        # (the rows of W already are in the interleaved order: x's columns follow them)
        g, u = x.reshape(m, -1, 2, 16)[:, :, 0].reshape(m, n2), x.reshape(m, -1, 2, 16)[:, :, 1]
        u = u.reshape(m, n2)
    else:
        a = layout.codes(rng.standard_normal((m, k)), "f16")
        if dtype == "w4":
            ins = layout.wn_inputs(rng, 2 * n2, k, group, "f16", 4)
            wv = layout.dequantize(ins["B"], ins["SZ"], 2 * n2, k, group)
            args = {"A": a, "B": ins["B"], "SZ": ins["SZ"]}
        else:
            wcodes = layout.codes(_glu_interleave(*(rng.standard_normal((2, n2, k)) * 0.1)), "f16")
            wv = layout.values(wcodes, "f16")
            args = {"A": a, "B": layout.stripe(wcodes, 2 * n2)}
        x = layout.values(a, "f16") @ wv.T
        g = x.reshape(m, -1, 2, 16)[:, :, 0].reshape(m, n2)
        u = x.reshape(m, -1, 2, 16)[:, :, 1].reshape(m, n2)
    bias = layout.codes(rng.standard_normal(2 * n2), "f16")
    res = layout.codes(rng.standard_normal((m, n2)), "f16")
    bv = layout.values(bias, "f16").reshape(-1, 2, 16)
    g = g + bv[:, 0].reshape(-1)
    u = u + bv[:, 1].reshape(-1)
    want = g / (1 + np.exp(-g)) * u + layout.values(res, "f16")
    kw = {"g": group} if dtype == "w4" else {}
    kern = thin.compile(
        skinny.build_skinny, **_skp(dtype, 2 * n2, k, m, epilogue=epi), **kw, epilogue=epi
    )
    d = np.full(m * n2 + 64, 0x7E00, np.uint16)
    got = _run(kern, **args, BIAS=bias, R=res, D=d, m=m, n=2 * n2)["D"]
    assert (got[m * n2 :] == 0x7E00).all()
    _check(layout.values(got[: m * n2], "f16").reshape(m, n2), want, 1e-2)


@pytest.mark.parametrize(("dtype", "m", "n2"), [("f16", 70, 64), ("w4", 20, 96), ("i8", 33, 64)])
def test_tiled_glu(dtype, m, n2):
    """SwiGLU in the tiled kernel's store (N / 2 columns of D, with tails)."""
    import thin
    from examples.gfx1201.gemm import dense

    k, group = 256, 64
    rng = np.random.default_rng(13)
    if dtype == "i8":
        a, w, sa, sb, x = _scaled_inputs(rng, dtype, m, 2 * n2, k)
        args = {"A": a, "B": w, "SA": sa, "SB": sb}
    else:
        a = layout.codes(rng.standard_normal((m, k)) / 4, "f16")
        if dtype == "w4":
            ins = layout.wn_inputs(rng, 2 * n2, k, group, "f16", 4)
            wv = layout.dequantize(ins["B"], ins["SZ"], 2 * n2, k, group)
            args = {"A": a.reshape(-1), "B": ins["B"], "SZ": ins["SZ"]}
        else:
            wc = layout.codes(rng.standard_normal((2 * n2, k)) * 0.1, "f16")
            wv = layout.values(wc, "f16")
            args = {"A": a, "B": layout.stripe(wc, 2 * n2)}
        x = layout.values(a, "f16") @ wv.T
    g = x.reshape(m, -1, 2, 16)[:, :, 0].reshape(m, n2)
    u = x.reshape(m, -1, 2, 16)[:, :, 1].reshape(m, n2)
    want = g / (1 + np.exp(-g)) * u
    kw = {"g": group} if dtype == "w4" else {}
    tile = (64, 1, 1, 2, 64, 32, 32)
    kern = thin.compile(
        dense.build_gemm, dtype=dtype, tile=tile, epilogue=(False, "silu", False, True), **kw
    )
    d = np.full(m * n2 + 64, 0x7E00, np.uint16)
    got = _run(kern, **args, D=d, m=m, n=2 * n2, k=k)["D"]
    assert (got[m * n2 :] == 0x7E00).all()
    _check(layout.values(got[: m * n2], "f16").reshape(m, n2), want, 1e-2)


def _pair_form(fmt, raw, half="f16"):
    """A GGUF type's blocks in the generic pair form (convert.pairs): codes in the form's planes
    and a 16-bit (a, b) pair a group, (s, z) for Q4_0 / Q5_0; a code table where the type has one.
    The type's own form reads the file's records (to_kquant / to_records); this one exercises the
    kernels' SZ-pair path of the same plane forms."""
    from examples.gfx1201.gemm import convert

    rows = raw.shape[0]

    def rnd(x):
        return layout.values(layout.codes(x, half), half)

    if fmt in ("q4_k", "q5_k"):
        fields = convert._q4_k_fields if fmt == "q4_k" else convert._q5_k_fields
        d, dmin, sc, mn, q = fields(raw)
        a, b = d[..., None] * sc, -dmin[..., None] * mn
        return convert.pairs(
            "w4" if fmt == "q4_k" else "w5",
            q.reshape(rows, -1),
            a.reshape(rows, -1),
            b.reshape(rows, -1),
            32,
            half,
        )
    if fmt in ("q6_k", "q3_k"):
        q, sc, d = (convert._q6_k_fields if fmt == "q6_k" else convert._q3_k_fields)(raw)
        a = rnd((d[..., None] * sc).reshape(rows, -1))
        off = 32 if fmt == "q6_k" else 4
        form = "w6" if fmt == "q6_k" else "w3"
        return convert.pairs(form, q.reshape(rows, -1), a, -off * a, 16, half)
    if fmt == "q8_0":
        blk = raw.reshape(rows, -1, 34)
        d = convert._f16(blk[..., 0:2])
        assert np.isfinite(d).all() and (np.abs(d) < 512).all()
        q = blk[..., 2:].copy().view(np.int8).astype(np.int64).reshape(rows, -1) + 128
        return convert.pairs("w8g", q, d, -128 * d, 32, half)
    if fmt in convert.LEGACY:
        q, d, m = convert._legacy_fields(fmt, raw)
        form = "w5" if fmt.startswith("q5") else "w4"
        if m is None:  # (s, z) = (d, 8 / 16)
            z = np.full(d.shape, 8.0 if fmt == "q4_0" else 16.0)
            return convert.pairs(form, q.reshape(rows, -1), d, z, 32, half, "sz")
        return convert.pairs(form, q.reshape(rows, -1), d, m, 32, half)
    if fmt == "mxfp4":
        q, e = convert._mxfp4_fields(raw)
        lo, hi = (-24, 15) if half == "f16" else (-133, 127)
        assert ((e - 128 >= lo) & (e - 128 <= hi)).all()
        a = np.ldexp(1.0, e - 128)
        return convert.pairs("w4", q, a, 0 * a, 32, half, table=convert.KVALUES_MXFP4)
    q, scale = convert._iq4_fields(fmt, raw)
    return convert.pairs("w4", q, scale, 0 * scale, 32, half, table=convert.KVALUES_IQ4NL)


def test_table_defaults_and_buckets():
    """The dispatch table: buckets cover 1 .. 16384; a shape it lacks gets the defaults."""
    from examples.gfx1201.gemm import plan, weight

    assert plan.bucket(1) == (1, 1) and plan.bucket(100) == (65, 128)
    assert plan.bucket(16384) == (4097, 16384)
    with pytest.raises(ValueError):
        plan.bucket(16385)
    p = plan.plan(weight.facts("w4", 4096, 4096, g=128), 16)
    assert p.skeleton == "skinny" and p.mt == 1
    for f in ("w4", "f16"):  # (a striped W's N in 16s)
        with pytest.raises(plan.PlanError):
            plan.plan(weight.facts(f, 4104, 4096, "f16" if f == "f16" else None, g=128), 16)
    assert plan.plan(weight.facts("f16", 4112, 4096, "f16"), 3000).skeleton == "dense"


def test_q4_k_converter():
    """Q4_K → w4 (a, b) form: the canonical buffers decode to the exact weights within a and b's
    one f16 rounding each."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(14)
    n, k = 16, 512  # (16 rows: w4's codes in 16-row stripes)
    raw = convert.random_gguf(rng, "q4_k", n, k)
    exact = convert.decode_q4_k(raw)
    c = _pair_form("q4_k", raw)
    got = layout.dequantize(c.planes["B"], _side_rows(c, n), n, k, 32, zero="ab")
    a16, b16 = layout.halves(_side_rows(c, n).reshape(n, -1))
    bound = 15 * np.abs(a16) * 2**-11 + np.abs(b16) * 2**-11  # |q da| + |db|, half an ulp each
    assert (np.abs(got - exact) <= np.repeat(bound, 32, axis=1) * 1.0001 + 1e-30).all()
    # a field-level check of ggml's 6-bit scale packing: scales 4..7 take their high bits from
    # bytes 0..3
    raw2 = raw.copy().reshape(n, -1, 144)
    raw2[:, :, 4:16] = 0
    raw2[:, :, 4] = 0xC0  # scale 0's high bits: scale 4 = 3 << 4
    raw2[:, :, 12] = 0x05  # scale 4's low bits 5, min 4's low bits 0
    _, _, sc, mn, _ = convert._q4_k_fields(raw2.reshape(n, -1))
    assert (sc[..., 4] == 0x35).all() and (sc[..., 0] == 0).all() and (mn[..., 4] == 0).all()


@pytest.mark.parametrize(
    ("skeleton", "m", "half"), [("skinny", 5, "f16"), ("dense", 70, "f16"), ("skinny", 9, "bf16")]
)
def test_q4_k_kernels(skeleton, m, half):
    """A Q4_K weight through the converter and both skeletons, against the exact weights in f64."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(15)
    n, k = 128, 512
    raw = convert.random_gguf(rng, "q4_k", n, k)
    c = _pair_form("q4_k", raw, half)
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ convert.decode_q4_k(raw).T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, (1e-2 if half == "f16" else 3e-2))


@pytest.mark.parametrize(
    ("skeleton", "m", "half"), [("skinny", 4, "f16"), ("dense", 40, "f16"), ("skinny", 20, "bf16")]
)
def test_q8_0(skeleton, m, half):
    """GGUF Q8_0 → w8g (a, b): converter exactness, then both skeletons against the f64 reference,
    under several schedules, with a bias test."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(16)
    n, k = 96, 512
    raw = convert.random_gguf(rng, "q8_0", n, k)
    exact = convert.decode_q8_0(raw)
    c = _pair_form("q8_0", raw, half)
    a16, b16 = layout.halves(_side_rows(c, n).reshape(n, -1), half)
    q = layout.host_plane(c.planes["B"], n, 8).reshape(n, k).astype(np.float64)
    if half == "f16":  # a = d and b = -128 d exactly: the decode is the exact weight
        assert np.array_equal(np.repeat(a16, 32, 1) * q + np.repeat(b16, 32, 1), exact)
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


def _pack8(x, axis, order=tuple(range(8))):
    """int32 words of 4-bit values along `axis`: nibble i of word c holds index 8 c + order[i]."""
    x = np.moveaxis(np.asarray(x, np.int64), axis, -1)
    out = np.zeros((*x.shape[:-1], x.shape[-1] // 8), np.int64)
    for i, j in enumerate(order):
        out |= (x[..., j::8] & 0xF) << (4 * i)
    return np.moveaxis(out.astype(np.uint32).view(np.int32), -1, axis)


def _source_layer(fmt, rng, n, k, g):
    """A synthetic 4-bit checkpoint layer of `fmt` (gptq, gptq_v2, awq, ct) and its exact W."""
    from examples.gfx1201.gemm import convert

    gg = k if g == -1 else g
    s = (rng.random((n, k // gg)) * 2e-2 + 1e-3).astype(np.float16).astype(np.float64)
    if fmt == "ct":
        q = rng.integers(-8, 8, (n, k))
        w = q * np.repeat(s, gg, 1)
        return {"weight_packed": _pack8(q + 8, 1), "weight_scale": s, "g": g}, w
    q = rng.integers(0, 16, (n, k))
    z = rng.integers(1, 16, (n, k // gg)) if fmt != "gptq_sym" else np.full((n, k // gg), 8)
    w = (q - np.repeat(z, gg, 1)) * np.repeat(s, gg, 1)
    if fmt == "awq":
        o = convert.AWQ_ORDER
        return {"qweight": _pack8(q.T, 1, o), "qzeros": _pack8(z.T, 1, o), "scales": s.T, "g": g}, w
    stored = z - (0 if fmt == "gptq_v2" else 1)
    layer = {"qweight": _pack8(q.T, 0), "qzeros": _pack8(stored.T, 1), "scales": s.T, "g": g}
    return layer, w


@pytest.mark.parametrize(
    ("fmt", "g", "skeleton", "m"),
    [
        ("gptq_sym", 128, "skinny", 3),
        ("gptq_sym", -1, "dense", 40),
        ("gptq_v2", 64, "skinny", 9),
        ("awq", 128, "dense", 33),
        ("awq", 64, "skinny", 1),
        ("ct", 32, "skinny", 16),
        ("ct", 128, "dense", 20),
    ],
)
def test_w4_checkpoint_formats(fmt, g, skeleton, m):
    """GPTQ (v1 sym, v2), AWQ and compressed-tensors W4A16: the exact decoder against the source
    values, the w4 form against it (exact: f16 scales, integer zeros), and both skeletons against
    the f64 reference under several schedules with a bias test."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(17)
    n, k = 64, 512
    layer, w = _source_layer(fmt, rng, n, k, g)
    if fmt == "awq":
        exact = convert.decode_awq(**layer)
        c = convert.awq_to_w4(**layer)
    elif fmt == "ct":
        exact = convert.decode_ct_w4a16(**layer)
        c = convert.ct_w4a16_to_w4(**layer)
    else:
        v2 = fmt == "gptq_v2"
        exact = convert.decode_gptq(**layer, v2=v2)
        c = convert.gptq_to_w4(**layer, v2=v2)
    assert np.array_equal(exact, w)
    assert c.exact and np.array_equal(
        layout.dequantize(c.planes["B"], _side_rows(c, n), n, k, c.g), w
    )
    a = layout.codes(rng.standard_normal((m, k)) / 4, "f16")
    want = layout.values(a, "f16") @ w.T
    got = _wrun(skeleton, c, a, m, n, k, "f16")
    _check(got, want, 1e-2)


def test_act_order_permutation_checks():
    """act_order: identity → None; groups of unequal size are refused."""
    from examples.gfx1201.gemm import convert

    assert convert.act_order(np.arange(256) // 128, 128) is None
    bad = np.repeat([0, 1], [100, 156])
    with pytest.raises(ValueError):
        convert.act_order(bad, 128)


@pytest.mark.parametrize(
    ("skeleton", "m", "half"),
    [("skinny", 3, "f16"), ("skinny", 17, "bf16"), ("dense", 40, "f16"), ("dense", 70, "bf16")],
)
def test_q6_k(skeleton, m, half):
    """GGUF Q6_K → w6 (two planes, groups of 16, (a, b)): the canonical buffers against the exact
    weights, then the kernel against the f64 reference under several schedules, with a bias test."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(19)
    n, k = 64, 512
    raw = convert.random_gguf(rng, "q6_k", n, k)
    exact = convert.decode_q6_k(raw)
    c = _pair_form("q6_k", raw, half)
    q = layout.unpack6(c.planes["B"], c.planes["B2"], n, k)
    a16, b16 = layout.halves(_side_rows(c, n).reshape(n, -1), half)
    canon = q * np.repeat(a16, 16, 1) + np.repeat(b16, 16, 1)
    ulp = 2.0**-10 if half == "f16" else 2.0**-7
    assert np.all(np.abs(canon - exact) <= np.abs(exact) * ulp + 1e-12)  # a's one rounding
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(("dtype", "split"), [("f16", 1), ("f16", 2), ("w4", 1), ("w6", 1)])
def test_tiled_large_extents_compile(dtype, split):
    """64-bit tile bases: ranges whose whole-buffer offsets pass 2^32 (LM heads at large M:
    262208 x 16384, and stream-K's) compile, thin's range check proving every lane
    offset from its tile's base below 2^32."""
    import thin
    from examples.gfx1201.gemm import dense

    kw = {"g": 16, "zero": "ab"} if dtype == "w6" else {"g": 128} if dtype == "w4" else {}
    kern = thin.compile(
        dense.build_gemm,
        m=(1, 1 << 14),
        n=(8, 1 << 19),
        k=(256, 1 << 14) if split == 1 else (1 << 14, 1 << 14),  # (split: stream-K, K known)
        dtype=dtype,
        tile=(256, 1, 1, 2),
        stream=split > 1,
        **kw,
    )
    assert kern is not None


def test_skinny_large_w_compile():
    """Row-group bases: an f16 LM head of 262208 x 8192 (4.3 GB of W, past 2^32) compiles, thin's
    range check proving the lane offsets from each row group's base."""
    import thin
    from examples.gfx1201.gemm import skinny

    kern = thin.compile(skinny.build_skinny, **_skp("f16", 4096, 8192, 16), n=(32, 262208))
    assert kern is not None


def _pack4(x, axis):
    """int32 words of bytes along `axis`: byte i of word c holds index 4 c + i."""
    x = np.moveaxis(np.asarray(x, np.int64), axis, -1)
    out = np.zeros((*x.shape[:-1], x.shape[-1] // 4), np.int64)
    for i in range(4):
        out |= (x[..., i::4] & 0xFF) << (8 * i)
    return np.moveaxis(out.astype(np.uint32).view(np.int32), -1, axis)


@pytest.mark.parametrize(
    ("fmt", "g", "skeleton", "m"),
    [("gptq8", 128, "skinny", 5), ("gptq8", 32, "dense", 30), ("ct8", -1, "skinny", 12)],
)
def test_w8_checkpoint_formats(fmt, g, skeleton, m):
    """8-bit GPTQ and compressed-tensors W8A16 → w8g (s, z), exact, through both skeletons."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(20)
    n, k = 64, 512
    gg = k if g == -1 else g
    s = (rng.random((n, k // gg)) * 1e-3 + 1e-4).astype(np.float16).astype(np.float64)
    if fmt == "ct8":
        q = rng.integers(-128, 128, (n, k))
        w = q * np.repeat(s, gg, 1)
        c = convert.ct_w8a16_to_w8g(_pack4(q + 128, 1), s, g)
        assert np.array_equal(convert.decode_ct_w8a16(_pack4(q + 128, 1), s, g), w)
    else:
        q = rng.integers(0, 256, (n, k))
        z = rng.integers(1, 256, (n, k // gg))
        w = (q - np.repeat(z, gg, 1)) * np.repeat(s, gg, 1)
        layer = {"qweight": _pack4(q.T, 0), "qzeros": _pack4((z - 1).T, 1), "scales": s.T, "g": g}
        assert np.array_equal(convert.decode_gptq8(**layer), w)
        c = convert.gptq8_to_w8g(**layer)
    assert c.exact
    a = layout.codes(rng.standard_normal((m, k)) / 4, "f16")
    want = layout.values(a, "f16") @ w.T
    got = _wrun(skeleton, c, a, m, n, k, "f16")
    _check(got, want, 1e-2)


@pytest.mark.parametrize(
    ("fmt", "skeleton", "m", "half"),
    [
        ("q4_0", "skinny", 2, "f16"),
        ("q4_1", "dense", 33, "f16"),
        ("q5_0", "skinny", 7, "f16"),
        ("q5_1", "dense", 40, "bf16"),
        ("q5_k", "skinny", 16, "f16"),
        ("q5_k", "dense", 65, "f16"),
        ("q5_k", "skinny", 4, "bf16"),
    ],
)
def test_gguf_block_types(fmt, skeleton, m, half):
    """Q4_0, Q4_1, Q5_0, Q5_1 (→ w4 / w5, groups of 32) and Q5_K (→ w5 (a, b)): canonical
    buffers against the exact weights, kernels against the f64 reference (schedules, bias)."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(21)
    n, k = 64, 512
    raw = convert.random_gguf(rng, fmt, n, k)
    if fmt == "q5_k":
        exact, c = convert.decode_q5_k(raw), _pair_form("q5_k", raw, half)
    else:
        exact, c = convert.decode_legacy(fmt, raw), _pair_form(fmt, raw, half)
    q = (
        layout.unpack5(c.planes["B"], c.planes["B2"], n, k)
        if "B2" in c.planes
        else layout.dequantize(c.planes["B"], np.ones(n * k // 32, np.uint32) * 0x3C00, n, k, 32)
    )
    s16, z16 = layout.halves(_side_rows(c, n).reshape(n, -1), half)
    s16, z16 = np.repeat(s16, 32, 1), np.repeat(z16, 32, 1)
    canon = q * s16 + z16 if c.zero == "ab" else (q - z16) * s16
    if half == "f16" and fmt != "q5_k":  # f16 d (and m): exact
        assert np.array_equal(canon, exact)
    else:
        ulp = 2.0**-10 if half == "f16" else 2.0**-7
        assert np.all(np.abs(canon - exact) <= (np.abs(q * s16) + np.abs(z16)) * ulp + 1e-12)
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


def test_gather_kernel():
    """A'[m][j] = A[m][perm[j]] bit for bit, K a multiple of 8, partial last workgroup."""
    import thin
    from examples.gfx1201.gemm import activations

    rng = np.random.default_rng(22)
    m, k = 3, 2056
    a = rng.integers(0, 1 << 16, (m, k)).astype(np.uint16)
    perm = rng.permutation(k).astype(np.uint32)
    kern = thin.compile(activations.build_gather)
    out = _run(kern, SCHEDS, A=a, PERM=perm, D=np.zeros((m, k), np.uint16), m=m, k=k)
    assert np.array_equal(out["D"], a[:, perm])


@pytest.mark.parametrize(("skeleton", "m"), [("skinny", 6), ("dense", 40)])
def test_act_order_end_to_end(skeleton, m):
    """GPTQ act-order (a permuted g_idx): converter permutes W's columns, the gather kernel permutes
    A's the same way, the GEMM then matches A W^T in f64 (schedules, bias test)."""
    import thin
    from examples.gfx1201.gemm import activations, convert

    rng = np.random.default_rng(23)
    n, k, g = 64, 512, 128
    layer, _ = _source_layer("gptq_sym", rng, n, k, g)
    g_idx = np.repeat(np.arange(k // g), g)[rng.permutation(k)]  # each group g columns, scattered
    exact = convert.decode_gptq(**layer, g_idx=g_idx)
    c = convert.gptq_to_w4(**layer, g_idx=g_idx)
    assert c.perm is not None
    a = layout.codes(rng.standard_normal((m, k)) / 4, "f16")
    want = layout.values(a, "f16") @ exact.T
    gk = thin.compile(activations.build_gather)
    perm = c.perm.astype(np.uint32)
    ag = _run(gk, A=a, PERM=perm, D=np.zeros((m, k), np.uint16), m=m, k=k)["D"]
    assert np.array_equal(ag, a[:, c.perm])
    got = _wrun(skeleton, c, ag, m, n, k, "f16")
    _check(got, want, 1e-2)


@pytest.mark.parametrize(
    ("fmt", "skeleton", "m", "half"),
    [
        ("iq4_nl", "skinny", 3, "f16"),
        ("iq4_nl", "dense", 40, "f16"),
        ("iq4_xs", "skinny", 16, "f16"),
        ("iq4_xs", "dense", 33, "bf16"),
        ("iq4_xs", "skinny", 5, "bf16"),
        ("mxfp4", "skinny", 8, "f16"),
        ("mxfp4", "dense", 40, "bf16"),
    ],
)
def test_iq4(fmt, skeleton, m, half):
    """IQ4_NL / IQ4_XS / MXFP4: codes through a 16-entry table (v_perm_b32 lookups), groups of
    32, against the exact weights (schedules, bias test)."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(24)
    n, k = 64, 512
    if fmt == "mxfp4":
        raw = convert.random_gguf(rng, "mxfp4", n, k)
        exact, c = convert.decode_mxfp4(raw), _pair_form("mxfp4", raw, half)
    else:
        raw = convert.random_gguf(rng, fmt, n, k)
        exact, c = convert.decode_iq4(fmt, raw), _pair_form(fmt, raw, half)
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(
    ("skeleton", "m", "half"),
    [("skinny", 2, "f16"), ("skinny", 20, "bf16"), ("dense", 40, "f16"), ("dense", 66, "bf16")],
)
def test_q3_k(skeleton, m, half):
    """GGUF Q3_K → w3 (a w2 plane and a 1-bit plane, groups of 16, (a, b)): canonical buffers,
    then both skeletons against the exact weights (schedules, bias test)."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(25)
    n, k = 64, 512
    raw = convert.random_gguf(rng, "q3_k", n, k)
    exact = convert.decode_q3_k(raw)
    c = _pair_form("q3_k", raw, half)
    q = layout.unpack_split(c.planes["B"], c.planes["B2"], n, k, "w3")
    a16, b16 = layout.halves(_side_rows(c, n).reshape(n, -1), half)
    canon = q * np.repeat(a16, 16, 1) + np.repeat(b16, 16, 1)
    ulp = 2.0**-10 if half == "f16" else 2.0**-7
    assert np.all(np.abs(canon - exact) <= np.abs(exact) * ulp + 1e-12)
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


def _kquant_case(fmt, rng, n, k):
    from examples.gfx1201.gemm import convert

    raw = convert.random_gguf(rng, fmt, n, k)
    dec = {
        "q2_k": convert.decode_q2_k,
        "q3_k": convert.decode_q3_k,
        "q4_k": convert.decode_q4_k,
        "q5_k": convert.decode_q5_k,
        "q6_k": convert.decode_q6_k,
    }
    return raw, dec[fmt](raw)


@pytest.mark.parametrize(
    ("fmt", "skeleton", "m", "half"),
    [
        ("q2_k", "skinny", 3, "f16"),
        ("q3_k", "skinny", 9, "f16"),
        ("q4_k", "skinny", 16, "bf16"),
        ("q5_k", "skinny", 2, "f16"),
        ("q6_k", "skinny", 20, "bf16"),
        ("q2_k", "dense", 40, "bf16"),
        ("q3_k", "dense", 33, "f16"),
        ("q4_k", "dense", 65, "f16"),
        ("q5_k", "dense", 40, "bf16"),
        ("q6_k", "dense", 40, "f16"),
    ],
)
def test_kquant_two_level(fmt, skeleton, m, half, pad=0, side16=False):
    """k-quants with their own scale bytes (records H, decoded in the kernel): the planes hold
    exactly the GGUF file's bytes, and the kernels match the exact weights (schedules, bias)."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(26)
    n, k = 64, 512
    raw, exact = _kquant_case(fmt, rng, n, k)
    c = convert.to_kquant(fmt, raw)
    assert sum(c.planes[x].nbytes for x in ("B", "B2", "H") if x in c.planes) == raw.nbytes
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half, pad=pad, side16=side16)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(
    ("fmt", "skeleton", "m"), [("q4_k", "skinny", 3), ("q4_k", "dense", 40), ("q6_k", "skinny", 20)]
)
def test_kquant_side16(fmt, skeleton, m):
    """A k-quant's records in 16-row blocks (side16)."""
    test_kquant_two_level(fmt, skeleton, m, "f16", side16=True)


@pytest.mark.parametrize(("fmt", "skeleton", "m"), [("q4_k", "skinny", 3), ("q6_k", "dense", 40)])
def test_kquant_ldb(fmt, skeleton, m):
    """A k-quant's codes plane with padded rows (ldb = K + 64)."""
    test_kquant_two_level(fmt, skeleton, m, "f16", pad=64)


@pytest.mark.parametrize(
    ("fmt", "skeleton", "m", "half"),
    [
        ("q4_0", "skinny", 3, "f16"),
        ("q4_1", "dense", 40, "f16"),
        ("q5_0", "skinny", 9, "bf16"),
        ("q5_1", "skinny", 16, "f16"),
        ("q8_0", "skinny", 5, "f16"),
        ("q8_0", "dense", 33, "bf16"),
        ("iq4_nl", "dense", 40, "f16"),
        ("iq4_xs", "skinny", 7, "f16"),
        ("iq4_xs", "dense", 65, "bf16"),
        ("mxfp4", "skinny", 4, "f16"),
    ],
)
def test_block_records(fmt, skeleton, m, half):
    """The block types (and IQ4_XS, MXFP4) with their own scale bytes: the planes hold exactly
    the GGUF file's bytes, and the kernels match the exact weights (schedules, bias test)."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(27)
    n, k = 64, 512
    if fmt in convert.LEGACY:
        raw = convert.random_gguf(rng, fmt, n, k)
        exact = convert.decode_legacy(fmt, raw)
    elif fmt == "q8_0":
        raw = convert.random_gguf(rng, "q8_0", n, k)
        exact = convert.decode_q8_0(raw)
    elif fmt == "mxfp4":
        raw = convert.random_gguf(rng, "mxfp4", n, k)
        exact = convert.decode_mxfp4(raw)
    else:
        raw = convert.random_gguf(rng, fmt, n, k)
        exact = convert.decode_iq4(fmt, raw)
    c = convert.to_records(fmt, raw)
    assert sum(c.planes[x].nbytes for x in ("B", "B2", "H") if x in c.planes) == raw.nbytes
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(
    ("fmt", "skeleton", "m", "half"),
    [
        ("iq2_xxs", "skinny", 3, "f16"),
        ("iq2_xxs", "skinny", 18, "bf16"),
        ("iq3_xxs", "skinny", 6, "f16"),
        ("iq3_xxs", "skinny", 16, "bf16"),
        ("iq2_xxs", "dense", 40, "f16"),
        ("iq2_xxs", "dense", 33, "bf16"),
        ("iq3_xxs", "dense", 65, "f16"),
        ("iq2_xs", "skinny", 5, "f16"),
        ("iq2_xs", "dense", 40, "bf16"),
        ("iq2_s", "skinny", 12, "bf16"),
        ("iq2_s", "dense", 33, "f16"),
        ("iq3_s", "skinny", 7, "f16"),
        ("iq3_s", "dense", 40, "bf16"),
        ("iq1_s", "skinny", 5, "f16"),
        ("iq1_s", "dense", 40, "bf16"),
        ("iq1_m", "skinny", 16, "bf16"),
        ("iq1_m", "dense", 33, "f16"),
    ],
)
def test_iq_grids(fmt, skeleton, m, half, skw=None, side16=False):
    """The I-quants: the file's bytes (codes, signs; d and side bytes as records).

    Grid rows come from the GRID table, signs from 7-bit indices or bytes; against the exact
    weights (schedules, bias test).
    """
    from examples.gfx1201.gemm import convert
    from examples.gfx1201.gemm.formats import iq_tables

    rng = np.random.default_rng(28)
    n, k = 64, 512
    if fmt.startswith("iq1"):
        raw = convert.random_gguf(rng, fmt, n, k)
        exact = convert.decode_iq1(fmt, raw)
        c = convert.to_iq1(fmt, raw)
    elif fmt.endswith("_xxs"):
        raw = convert.random_gguf(rng, fmt, n, k)
        exact = convert.decode_iq_xxs(fmt, raw)
        c = convert.to_iq_xxs(fmt, raw)
    else:
        raw = convert.random_gguf(rng, fmt, n, k)
        exact = convert.decode_iq_s(fmt, raw)
        c = convert.to_iq_s(fmt, raw)
    assert sum(c.planes[x].nbytes for x in ("B", "B2", "H") if x in c.planes) == raw.nbytes
    if fmt.startswith("iq1"):
        grid = iq_tables.iq1_table("f16")
    else:
        grid = np.ascontiguousarray(iq_tables.grid(fmt.replace("_", "")))
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half, skw, side16=side16, GRID=grid)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


def test_iq_side16():
    """An I-quant's records in 16-row blocks (side16)."""
    test_iq_grids("iq2_xxs", "skinny", 5, "f16", side16=True)


@pytest.mark.parametrize(("fmt", "m"), [("iq2_xs", 40), ("iq3_s", 33)])
def test_iq_global(fmt, m):
    """The I-quant decode with its sign masks computed and its grid rows loaded from GRID (dense's,
    f16; skinny's tables are in the LDS: test_iq_grids)."""
    test_iq_grids(fmt, "dense", m, "f16")


@pytest.mark.parametrize(
    ("half", "qtype", "group", "k", "fixed"),
    [
        ("f16", "i8", 0, 512, False),
        ("bf16", "i8", 0, 520, False),
        ("f32", "fp8", 0, 512, False),
        ("f16", "fp8", 128, 512, False),
        ("f32", "i8", 128, 384, False),
        ("f16", "i8", 0, 4096, True),
        ("bf16", "fp8", 0, 520, True),
        ("f32", "i8", 128, 384, True),
    ],
)
def test_quant_a(half, qtype, group, k, fixed):
    """Activation quantization: S = amax / QMAX (to an ulp) per token or per 1 x 128, codes within
    half a code of X / S (fp8: within its rounding), an all-zero group S 1 and codes 0, a group
    with an infinity S NaN, K tails (a partial last chunk); the fixed-K kernel (waves meeting in
    the LDS) alike (schedules)."""
    import ml_dtypes

    import thin
    from examples.gfx1201.gemm import activations

    rng = np.random.default_rng(29)
    m = 6
    x = rng.standard_normal((m, k)) * np.array([1, 10, 1e-3, 0, 3, 1])[:, None]
    x[5, 7] = np.inf
    if half == "f32":
        a, av = x.astype(np.float32), x.astype(np.float32).astype(np.float64)
    else:
        a = layout.codes(x, half)
        av = layout.values(a, half)
    kern = thin.compile(
        activations.build_quant_a, half=half, qtype=qtype, group=group, fixed=k if fixed else 0
    )
    ns = m * (k // group) if group else m
    out = _run(kern, A=a, AQ=np.zeros((m, k), np.uint8), SA=np.zeros(ns, np.float32), m=m, k=k)
    if qtype == "fp8":
        aq = out["AQ"].view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    else:
        aq = out["AQ"].view(np.int8).astype(np.float64)
    g = group or k
    sa = out["SA"].astype(np.float64).reshape(m, k // g)
    qmax = activations.QMAX[qtype]
    xs, qs = av.reshape(m, k // g, g), aq.reshape(m, k // g, g)
    amax = np.abs(xs).max(-1)
    fine = np.isfinite(amax) & (amax > 0)
    assert np.allclose(sa[fine], amax[fine] / qmax, rtol=2e-7, atol=0)
    assert (sa[amax == 0] == 1).all() and not qs[amax == 0].any()
    assert np.isnan(sa[~np.isfinite(amax)]).all()
    y = xs[fine] / sa[fine][:, None]
    q = qs[fine]
    if qtype == "fp8":  # e4m3: 3 mantissa bits, so half an ulp is 2^-4 relative (normal values)
        assert (np.abs(y - q) <= np.maximum(np.abs(q) * 2.0**-4, 2.0**-10) * (1 + 1e-5)).all()
    else:
        assert np.abs(y - q).max() <= 0.5 + 1e-5
    assert np.abs(q).max() <= qmax


def test_grid_contract():
    """Each kernel's grid contract (KernelDef.meta["grid"]) is the grid its host launches;
    check_grid refuses another. A larger grid than the contract's is still safe: the tiles past N
    and M exit (no fault, D the same), which the range check now proves without an assumption."""
    import thin
    from examples.gfx1201.gemm import dense, plan, skinny, skinny8

    rng = np.random.default_rng(32)
    m, n, k = 20, 80, 256
    kern = thin.compile(dense.build_gemm, tile=(128, 1, 1, 2))
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    w = layout.codes(rng.standard_normal((n, k)), "f16")
    d = np.full(m * n + 64, 0x7E00, np.uint16)
    w = layout.stripe(w, n)
    bound = kern(A=a, B=w, D=d, m=m, n=n, k=k)
    vals = {"m": m, "n": n, "k": k}
    plan.check_grid(kern, bound.grid, vals)
    gx, gy = bound.grid[:2]
    with pytest.raises(ValueError, match="contract"):
        plan.check_grid(kern, (gx - 1, gy), vals)
    big = (gx + 1, gy + 1)
    with pytest.raises(ValueError, match="contract"):
        plan.check_grid(kern, big, vals)
    args = {"A": a, "B": w, "m": m, "n": n, "k": k}
    want = _run(kern, SCHEDS[:1], **args, D=d.copy())["D"]
    got = _safe(lambda: kern.bind(grid=big, args={**args, "D": d.copy()}), SCHEDS[1:2])["D"]
    assert np.array_equal(got, want)
    for kd in (
        thin.compile(skinny.build_skinny, **_skp("w4", n, 512, 5), g=128),
        thin.compile(skinny8.build_skinny8, k=512, sl=2),
    ):
        assert kd.definition.meta["grid"]


@pytest.mark.parametrize(
    ("skeleton", "out"), [("skinny", "f32"), ("skinny", None), ("dense", "f32"), ("dense", None)]
)
def test_f32_out(skeleton, out):
    """D in f32 (unrounded: a postpass's input) or f16."""
    import thin
    from examples.gfx1201.gemm import dense, skinny

    rng = np.random.default_rng(33)
    m, n, k = (5, 64, 512) if skeleton == "skinny" else (70, 80, 256)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    w = layout.codes(rng.standard_normal((n, k)), "f16")
    want = layout.values(a, "f16") @ layout.values(w, "f16").T
    if skeleton == "skinny":
        kern = thin.compile(skinny.build_skinny, **_skp("f16", n, k, m), out=out)
        args = {"m": m, "n": n}
    else:
        kern = thin.compile(dense.build_gemm, tile=(64, 1, 1, 2, 64, 32, 32), out=out)
        args = {"m": m, "n": n, "k": k}
    d = np.zeros((m, n), np.float32 if out == "f32" else np.uint16)
    got = _run(kern, A=a, B=layout.stripe(w, n), D=d, **args)["D"].reshape(m, n)
    if out == "f32":  # (the WMMA's own f32 summation, slightly biased: no bias test at 1e-6)
        assert _err(got.astype(np.float64), want) < 1e-5
    else:
        _check(layout.values(got, "f16"), want, 1e-2)


def _q8_values(q, qtype):
    import ml_dtypes

    if qtype == "fp8":
        return np.asarray(q).view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    return np.asarray(q).view(np.int8).astype(np.float64)


def _a_err(av, aq, sa, qtype):
    """|A - S Q| a element: half a code (int8) or half an e4m3 ulp, (1 + 1e-5)."""
    if qtype == "fp8":
        return np.maximum(np.abs(aq) * 2.0**-4, 2.0**-10) * sa * (1 + 1e-5)
    return np.full_like(av, 0.5 + 1e-5) * sa


@pytest.mark.parametrize(("skeleton", "qtype"), [("skinny", "i8"), ("dense", "fp8")])
def test_w8a8_dynamic_and_output_quant(skeleton, qtype):
    """W8A8 with dynamic per-token A (quant_a, then the 8-bit GEMM with SA, SB) against A W^T in
    f64 within its rigorous bound; then the output quantization's postpass: the GEMM's f32 D
    quantized per token (quant_a on f32), its codes S Q within half a code of D."""
    import ml_dtypes

    import thin
    from examples.gfx1201.gemm import activations, dense, skinny

    rng = np.random.default_rng(34)
    m, n, k = (5, 64, 512) if skeleton == "skinny" else (70, 80, 256)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    av = layout.values(a, "f16")
    if qtype == "fp8":
        wq = rng.standard_normal((n, k)).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    else:
        wq = rng.integers(-127, 128, (n, k)).astype(np.int8).view(np.uint8)
    sb = (rng.random(n) * 0.01 + 0.005).astype(np.float32)
    w = _q8_values(wq, qtype) * sb.astype(np.float64)[:, None]
    want = av @ w.T
    qk = thin.compile(activations.build_quant_a, half="f16", qtype=qtype)
    q = _run(qk, A=a, AQ=np.zeros((m, k), np.uint8), SA=np.zeros(m, np.float32), m=m, k=k)
    sa = q["SA"].astype(np.float64)[:, None]
    for out in (None, "f32"):
        if skeleton == "skinny":
            kern = thin.compile(skinny.build_skinny, **_skp(qtype, n, k, m), out=out)
            args = {"m": m, "n": n}
        else:
            kern = thin.compile(
                dense.build_gemm, dtype=qtype, tile=(64, 1, 1, 2, 64, 32, 32), out=out
            )
            args = {"m": m, "n": n, "k": k}
        d = np.zeros((m, n), np.float32 if out else np.uint16)
        got = _run(kern, A=q["AQ"], B=layout.stripe(wq, n), SA=q["SA"], SB=sb, D=d, **args)[
            "D"
        ].reshape(m, n)
        got = got.astype(np.float64) if out else layout.values(got, "f16")
        aerr = _a_err(av, _q8_values(q["AQ"], qtype), sa, qtype)
        bound = aerr @ np.abs(w).T + 1e-5 * (np.abs(av) @ np.abs(w).T)
        bound += (np.abs(want) + bound) * (0.0 if out else 2.0**-11)
        assert (np.abs(got - want) <= bound).all()
    # the output's per-token quantization: from the f32 D (the last run's), N columns (a tail)
    ok = thin.compile(activations.build_quant_a, half="f32", qtype=qtype)
    out = {"AQ": np.zeros((m, n), np.uint8), "SA": np.zeros(m, np.float32)}
    o = _run(ok, A=got.astype(np.float32), **out, m=m, k=n)
    codes, so = _q8_values(o["AQ"], qtype), o["SA"].astype(np.float64)[:, None]
    assert np.allclose(so[:, 0], np.abs(got).max(1) / activations.QMAX[qtype], rtol=2e-7)
    assert (np.abs(got - so * codes) <= _a_err(got, codes, so, qtype)).all()


@pytest.mark.parametrize(
    ("skeleton", "m"), [("skinny", 3), ("skinny", 16), ("dense", 70), ("stream", 40)]
)
def test_fp8_block128(skeleton, m):
    """fp8 128 x 128 block scales (DeepSeek-style): A from quant_a (e4m3, 1 x 128 groups), W e4m3
    with SW per 128 x 128 block; against the quantized-operand reference Σ_g SA SW Σ AQ WQ in f64
    (fp8 products exact, the WMMA's f32 summation and the output's rounding), and end to end
    against A W^T within A's rounding bound."""
    import ml_dtypes

    import thin
    from examples.gfx1201.gemm import activations, dense, skinny8

    rng = np.random.default_rng(35)
    n, k = 192, 512  # (N not a multiple of 128: the last block row is partial)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    av = layout.values(a, "f16")
    wq = (rng.standard_normal((n, k)) * 2).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    sw = (rng.random((-(-n // 128), k // 128)) * 0.01 + 0.002).astype(np.float32)
    w = _q8_values(wq, "fp8") * np.repeat(np.repeat(sw.astype(np.float64), 128, 0)[:n], 128, 1)
    qk = thin.compile(activations.build_quant_a, half="f16", qtype="fp8", group=128)
    q = _run(
        qk, A=a, AQ=np.zeros((m, k), np.uint8), SA=np.zeros(m * k // 128, np.float32), m=m, k=k
    )
    aq, sa = _q8_values(q["AQ"], "fp8"), q["SA"].astype(np.float64).reshape(m, k // 128)
    a_deq = aq * np.repeat(sa, 128, 1)
    d = np.zeros((m, n), np.uint16)
    if skeleton == "skinny":
        kern = thin.compile(skinny8.build_skinny8, k=k, sl=1, wr=2)
        out = _run(kern, A=q["AQ"], SA=q["SA"], B=layout.stripe(wq, n), SB=sw, D=d, m=m, n=n)["D"]
    elif skeleton == "dense":
        tile = (64, 1, 1, 2, 64, 32, 32)
        kern = thin.compile(dense.build_gemm, dtype="fp8", tile=tile, scales="b128")
        out = _run(kern, A=q["AQ"], B=layout.stripe(wq, n), SA=q["SA"], SB=sw, D=d, m=m, n=n, k=k)[
            "D"
        ]
    else:  # stream-K: each piece's partial carries its intervals' scales
        tile = (64, 1, 1, 1, 64, 32, 32)
        kern = thin.compile(
            dense.build_gemm, dtype="fp8", tile=tile, scales="b128", k=(k, k), stream=True, slots=4
        )
        out = _run(kern, A=q["AQ"], B=layout.stripe(wq, n), SA=q["SA"], SB=sw, D=d, m=m, n=n, k=k)[
            "D"
        ]
    got = layout.values(out, "f16").reshape(m, n)
    _check(got, a_deq @ w.T, 4e-3)
    bound = (_a_err(av, aq, np.repeat(sa, 128, 1), "fp8") @ np.abs(w).T) + 1e-5 * (
        np.abs(av) @ np.abs(w).T
    )
    bound += (np.abs(av @ w.T) + bound) * 2.0**-11
    assert (np.abs(got - av @ w.T) <= bound).all()


@pytest.mark.parametrize(
    ("fmt", "skeleton", "m", "half"),
    [
        ("tq2_0", "skinny", 3, "f16"),
        ("tq2_0", "dense", 40, "bf16"),
        ("tq1_0", "skinny", 16, "bf16"),
        ("tq1_0", "dense", 33, "f16"),
    ],
)
def test_ternary(fmt, skeleton, m, half):
    """TQ2_0 (the file's bytes) and TQ1_0 (lossless to the same layout: 66 B a 256 against 54)
    through the w2 form with d records, against the exact weights (schedules, bias test)."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(36)
    n, k = 64, 512
    raw = convert.random_gguf(rng, fmt, n, k)
    exact = convert.decode_tq(fmt, raw)
    c = convert.to_tq(fmt, raw)
    nbytes = c.planes["B"].nbytes + c.planes["H"].nbytes
    assert nbytes == (raw.nbytes if fmt == "tq2_0" else raw.nbytes * 66 // 54)
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(
    ("skeleton", "m", "half"), [("skinny", 3, "f16"), ("skinny", 16, "bf16"), ("dense", 40, "f16")]
)
def test_nvfp4(skeleton, m, half):
    """GGUF NVFP4: the 16-entry e2m1 table, ue4m3 scales a 16 decoded in the kernel (0x7F as 0, a
    subnormal), the file's bytes; against the exact weights (schedules, bias test)."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(38)
    n, k = 64, 512
    raw = convert.random_gguf(rng, "nvfp4", n, k)
    raw[0, 0], raw[1, 1], raw[2, 2] = 0x7F, 0x05, 0x00
    exact = convert.decode_nvfp4(raw)
    c = convert.to_nvfp4(raw)
    assert c.planes["B"].nbytes + c.planes["H"].nbytes == raw.nbytes
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


def test_gptoss_mxfp4():
    """gpt-oss's MXFP4 (interleaved nibbles, e8m0 scales) through the GGUF MXFP4 records: the
    weights equal gpt-oss's reference decode, the bytes its tensors' (skinny, schedules)."""
    import thin
    from examples.gfx1201.gemm import convert, skinny

    rng = np.random.default_rng(39)
    m, n, k = 5, 64, 512
    blocks = rng.integers(0, 256, (n, k // 32, 16)).astype(np.uint8)
    scales = rng.integers(120, 134, (n, k // 32)).astype(np.uint8)
    exact = convert.decode_gptoss_mxfp4(blocks, scales)
    c = convert.gptoss_mxfp4_to_records(blocks, scales)
    assert c.planes["B"].nbytes + c.planes["H"].nbytes == blocks.nbytes + scales.nbytes
    a = layout.codes(rng.standard_normal((m, k)), "bf16")
    want = layout.values(a, "bf16") @ exact.T
    kw = {"zero": "ab", "kscale": "mxfp4", "table": c.table, "side16": c.side16}
    kern = thin.compile(skinny.build_skinny, **_skp("w4", n, k, m, "bf16"), g=32, **kw)
    out = _run(
        kern, SCHEDS, A=a, B=c.planes["B"], H=c.planes["H"], D=np.zeros((m, n), np.uint16), m=m, n=n
    )
    _check(layout.values(out["D"], "bf16").reshape(m, n), want, 3e-2)


@pytest.mark.parametrize(
    ("skeleton", "m", "half"),
    [("skinny", 5, "f16"), ("skinny", 16, "bf16"), ("dense", 70, "f16"), ("dense", 40, "bf16")],
)
def test_f8_weights(skeleton, m, half):
    """W8A16 fp8 (e4m3 W, f32 scale a row, 16-bit A): the f8 form's decode (subnormals included)
    against the exact weights (schedules, bias test)."""
    import ml_dtypes

    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(40)
    n, k = 64, 512
    w = (rng.standard_normal((n, k)) * 4).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    w[0, :16] = np.arange(1, 17, dtype=np.uint8)  # subnormals and the smallest normals
    w[1, :8] = 0x80 | np.arange(1, 9, dtype=np.uint8)
    sc = (rng.random(n) * 0.02 + 0.001).astype(np.float32)
    exact = convert.decode_fp8_rows(w, sc)
    c = convert.fp8_rows_to_f8(w, sc)
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(
    ("nbits", "g", "skeleton", "m"),
    [(4, 64, "skinny", 3), (2, 32, "skinny", 16), (4, 64, "dense", 40)],
)
def test_hqq(nbits, g, skeleton, m):
    """HQQ (axis 1, packed as HQQ's 4bit_u8 / 2bit_u8: by rows of groups along dim 0) with float
    zeros: the (a, b) form against the exact (q - z) s (schedules, bias test)."""
    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(41)
    n, k = 64, 512
    rows = n * k // g
    q = rng.integers(0, 1 << nbits, (rows, g)).astype(np.uint8)
    per = 8 // nbits
    step = rows // per
    w_q = np.zeros((step, g), np.uint8)
    for i in range(per):  # HQQ's packing: part i of the rows into bits (per - 1 - i) nbits
        w_q |= q[i * step : (i + 1) * step] << (nbits * (per - 1 - i))
    scale = (rng.random(rows) * 0.02 + 0.002).astype(np.float32)
    zero = (rng.random(rows) * (1 << nbits)).astype(np.float32)
    exact = convert.decode_hqq(w_q, scale, zero, nbits, (n, k))
    assert np.allclose(
        exact, ((q.astype(np.float64) - zero[:, None]) * scale[:, None]).reshape(n, k)
    )
    c = convert.hqq_to_ab(w_q, scale, zero, nbits, (n, k))
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    want = layout.values(a, "f16") @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, "f16")
    _check(got, want, 1e-2)


@pytest.mark.parametrize(
    ("skeleton", "m", "half"), [("skinny", 3, "f16"), ("skinny", 16, "bf16"), ("dense", 40, "f16")]
)
def test_bnb_nf4(skeleton, m, half):
    """bitsandbytes NF4 (blocks of 64 along K, high nibble first) through the 16-bit table: against
    the exact code[q] absmax within the table's and the scale's f16 roundings (schedules, bias)."""
    from examples.gfx1201.gemm import convert

    nf4 = (
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    )
    rng = np.random.default_rng(42)
    n, k = 64, 512
    packed = rng.integers(0, 256, n * k // 2).astype(np.uint8)
    absmax = (rng.random(n * k // 64) * 0.1 + 0.01).astype(np.float32)
    exact = convert.decode_bnb4(packed, absmax, nf4, (n, k))
    c = convert.bnb4_to_w4(packed, absmax, nf4, (n, k), half=half)
    assert c.planes["B"].nbytes + c.planes["SZ"].nbytes == packed.nbytes + absmax.nbytes
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(
    ("skeleton", "glu"), [("skinny", False), ("skinny", True), ("dense", False)]
)  # fmt: skip
def test_w8a8_static(skeleton, glu):
    """compressed-tensors W8A8 int8 with a static input scale: codes within half a code of x / S
    and clamped to -128 .. 127, SA = S a row; the GEMM against the quantized-operand
    reference S sb Σ aq wq (schedules); glu on skinny."""
    import thin
    from examples.gfx1201.gemm import activations, dense, skinny

    rng = np.random.default_rng(43)
    m, n, k = (5, 64, 512) if skeleton == "skinny" else (70, 80, 256)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    av = layout.values(a, "f16")
    s_in = np.array([0.02], np.float32)  # (some codes clamp: |x| / S up to ~ 200)
    qk = thin.compile(activations.build_quant_a, half="f16", static="sym")
    q = _run(qk, A=a, AQ=np.zeros((m, k), np.uint8), SA=np.zeros(m, np.float32), S=s_in, m=m, k=k)
    aq = q["AQ"].view(np.int8).astype(np.float64)
    assert (q["SA"] == s_in[0]).all()
    y = av / float(s_in[0])
    inside = (y > -128.5) & (y < 127.5)
    assert np.abs(y - aq)[inside].max() <= 0.5 + 1e-4
    assert (aq[~inside] == np.clip(np.round(y[~inside]), -128, 127)).all()
    wq = rng.integers(-127, 128, (n, k)).astype(np.int8)
    sb = (rng.random(n) * 0.01 + 0.005).astype(np.float32)
    want = float(s_in[0]) * sb.astype(np.float64)[None, :] * (aq @ wq.astype(np.float64).T)
    if glu:  # (gate and up blocks of 16 rows; SiLU)
        blocks = want.reshape(m, n // 32, 2, 16)
        gate, up = blocks[:, :, 0].reshape(m, -1), blocks[:, :, 1].reshape(m, -1)
        want = _epilogue_ref(gate, None, "silu", None) * up
    if skeleton == "skinny":
        epi = {"epilogue": (False, "silu", False, True)} if glu else {}
        kern = thin.compile(skinny.build_skinny, **_skp("i8", n, k, m, **epi), **epi)
        args = {"m": m, "n": n}
    else:
        tile = (64, 1, 1, 2, 64, 32, 32)
        kern = thin.compile(dense.build_gemm, dtype="i8", tile=tile)
        args = {"m": m, "n": n, "k": k}
    d = np.zeros((m, want.shape[1]), np.uint16)
    out = _run(
        kern, A=q["AQ"], B=layout.stripe(wq.view(np.uint8), n), SA=q["SA"], SB=sb, D=d, **args
    )
    _check(layout.values(out["D"], "f16").reshape(m, -1), want, 4e-3)


@pytest.mark.parametrize(("skeleton", "m", "half"), [("skinny", 4, "f16"), ("dense", 40, "bf16")])
def test_ct_nvfp4(skeleton, m, half):
    """compressed-tensors NVFP4 W4A16: e4m3 scales a 16 (the file's bytes) decoded in the kernel,
    the global divisor as GS; against the exact weights (schedules, bias test)."""
    import ml_dtypes

    from examples.gfx1201.gemm import convert

    rng = np.random.default_rng(44)
    n, k = 64, 512
    packed = rng.integers(0, 256, (n, k // 2)).astype(np.uint8)
    scale = (rng.random((n, k // 16)) * 400 + 1).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    glob = np.float32(448 * 6 / 0.7)
    exact = convert.decode_ct_nvfp4(packed, scale, glob)
    c = convert.ct_nvfp4_to_w4(packed, scale, glob)
    assert c.planes["B"].nbytes + c.planes["H"].nbytes == packed.nbytes + scale.nbytes
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    got = _wrun(skeleton, c, a, m, n, k, half)
    _check(got, want, 1e-2 if half == "f16" else 3e-2)


@pytest.mark.parametrize(
    ("skeleton", "qtype", "g", "half", "n"),
    [
        ("dense", "fp8", 64, "f16", 80),
        ("dense", "i8", 32, "bf16", 128),
        ("skinny", "i8", 32, "f16", 96),
        ("skinny", "fp8", 64, "bf16", 128),
    ],
)
def test_fused_output_quant(skeleton, qtype, g, half, n):
    """The output quantized in the dense store (groups of G columns, one wave's): S per (row, group)
    = amax / QMAX of the f32 values after the epilogue (bias, SiLU), codes within half a code
    (int8) / an e4m3 rounding of x / S; a tail group (N not a multiple of G) uses its columns only;
    rows past M and columns past N untouched (schedules)."""
    import thin
    from examples.gfx1201.gemm import activations, dense, skinny

    rng = np.random.default_rng(46)
    m, k = (70, 256) if skeleton == "dense" else (13, 512)
    a = layout.codes(rng.standard_normal((m, k)), half)
    w = layout.codes(rng.standard_normal((n, k)) * 0.2, half)
    bias = layout.codes(rng.standard_normal(n), half)
    x = layout.values(a, half) @ layout.values(w, half).T + layout.values(bias, half)
    want = x / (1 + np.exp(-x))
    epi = (True, "silu")
    if skeleton == "dense":
        tile = (64, 1, 1, 2, 64, 32, 64 if g == 64 else 32)
        kern = thin.compile(dense.build_gemm, tile=tile, half=half, epilogue=epi, oquant=(qtype, g))
        sizes = {"m": m, "n": n, "k": k}
    else:  # (G 64: WR 4, a row group of 64 rows)
        p = _skp("f16", n, k, m, half, oquant=(qtype, g))
        kern = thin.compile(skinny.build_skinny, **p, epilogue=epi, oquant=(qtype, g))
        sizes = {"m": m, "n": n}
    ng = -(-n // g)
    d = np.full(m * n + 64, 0xAB, np.uint8)
    ds = np.zeros(m * ng, np.float32)
    out = _run(kern, A=a, B=layout.stripe(w, n), BIAS=bias, D=d, DS=ds, **sizes)
    assert (out["D"][m * n :] == 0xAB).all()
    codes, sc = (
        _q8_values(out["D"][: m * n].reshape(m, n), qtype),
        out["DS"].reshape(m, ng).astype(np.float64),
    )
    pad = np.zeros((m, ng * g))
    pad[:, :n] = want
    amax = np.abs(pad).reshape(m, ng, g).max(-1)
    tol = 2.0**-7 if half == "bf16" else 2.0**-9  # (the output's own error, before quantization)
    assert np.allclose(sc, amax / activations.QMAX[qtype], rtol=tol * 2, atol=0)
    s_full = np.repeat(sc, g, axis=1)[:, :n]
    err = _a_err(want, codes, s_full, qtype)
    assert (np.abs(want - s_full * codes) <= err + np.abs(want) * tol * 2).all()


def test_fused_output_quant_w8a8():
    """The skinny int8 kernel (SA, SB scales) with its output quantized to fp8 in the store: the
    scales applied before the quantization (schedules)."""
    import thin
    from examples.gfx1201.gemm import activations, skinny

    rng = np.random.default_rng(47)
    m, n, k = 5, 64, 512
    aq = rng.integers(-127, 128, (m, k)).astype(np.int8)
    wq = rng.integers(-127, 128, (n, k)).astype(np.int8)
    sa = (rng.random(m) + 0.5).astype(np.float32) * 1e-3
    sb = (rng.random(n) + 0.5).astype(np.float32) * 1e-3
    want = (
        sa.astype(np.float64)[:, None]
        * sb.astype(np.float64)[None, :]
        * (aq.astype(np.float64) @ wq.T.astype(np.float64))
    )
    kern = thin.compile(
        skinny.build_skinny, **_skp("i8", n, k, m, oquant=("fp8", 32)), oquant=("fp8", 32)
    )
    d, ds = np.zeros(m * n, np.uint8), np.zeros(m * n // 32, np.float32)
    out = _run(
        kern,
        A=aq.view(np.uint8),
        B=layout.stripe(wq.view(np.uint8), n),
        SA=sa,
        SB=sb,
        D=d,
        DS=ds,
        m=m,
        n=n,
    )
    codes = _q8_values(out["D"].reshape(m, n), "fp8")
    sc = out["DS"].reshape(m, n // 32).astype(np.float64)
    amax = np.abs(want).reshape(m, -1, 32).max(-1)
    assert np.allclose(sc, amax / activations.QMAX["fp8"], rtol=1e-5)
    s_full = np.repeat(sc, 32, axis=1)
    assert (
        np.abs(want - s_full * codes) <= _a_err(want, codes, s_full, "fp8") + np.abs(want) * 1e-5
    ).all()


@pytest.mark.parametrize(
    ("dtype", "k", "tile"),
    [
        ("fp8", 576, (64, 1, 1, 2, 64, 32, 32)),  # 9 blocks of 64
        ("i8", 320, (64, 1, 1, 1, 64, 32, 32)),  # 5 blocks, depth 1
        ("fp8", 1152, (64, 1, 2, 2, 64, 32, 32)),  # split 2: stream-K, 4.5 units a tile
        ("f16", 288, (64, 1, 1, 2, 64, 32, 32)),  # 9 blocks of 32
    ],
)
def test_tiled_odd_blocks(dtype, k, tile):
    """A K fixed at build time that is an odd number of blocks (gpt-oss's K 2880 of 8-bit elements
    is 45): an odd tail after the loop of block pairs; and a split tile's stream-K over a K of
    half units; schedules, bias test."""
    import thin
    from examples.gfx1201.gemm import dense

    m, n = 40, 128
    rng = np.random.default_rng(47)
    if dtype == "f16":
        a = layout.codes(rng.standard_normal((m, k)), "f16")
        b = layout.codes(rng.standard_normal((n, k)) * 0.1, "f16")
        want = layout.values(a, "f16") @ layout.values(b, "f16").T
        planes = {"A": a, "B": layout.stripe(b, n)}
    else:
        a, b, sa, sb, want = _scaled_inputs(rng, dtype, m, n, k)
        planes = {"A": a, "B": b, "SA": sa, "SB": sb}
    st = tile[2] > 1  # (a table tile's split: stream-K, as the plan runs it)
    kern = thin.compile(dense.build_gemm, k=(k, k), dtype=dtype, tile=_split1(tile), stream=st)
    out = _run(kern, SCHEDS, D=np.zeros((m, n), np.uint16), **planes, m=m, n=n, k=k)["D"]
    _check(layout.values(out, "f16").reshape(m, n), want, 1e-2)


@pytest.mark.parametrize(
    ("skeleton", "dtype", "fmt", "m", "n", "k", "half"),
    [
        ("skinny", "w2", {"g": 16, "zero": "ab", "kscale": "q2_k"}, 32, 4096, 4096, "f16"),
        ("skinny", "iq2_xxs", {"g": 32, "zero": "ab", "kscale": "iq2_xxs"}, 32, 4096, 14336, "f16"),
        ("skinny", "w4", {"g": 128}, 32, 4096, 4096, "f16"),
        ("dense", "w4", {"g": 32, "zero": "ab", "kscale": "q4_k"}, 256, 4096, 4096, "f16"),
        ("dense", "w6", {"g": 16, "zero": "ab", "kscale": "q6_k"}, 128, 4096, 4096, "bf16"),
        ("dense", "fp8", {}, 256, 2880, 2880, "f16"),
        ("dense", "w4", {"g": 128}, 128, 5120, 16896, "f16"),  # (the model's best: 128 x 64 tile,
        # 256 threads, which decoded W refuses: tile_plan skips it)
    ],
)
def test_plans_fit(skeleton, dtype, fmt, m, n, k, half):
    """The default plans (plan.plan) of shapes the benchmarks found without a binary (FOR-REFACTOR
    items 2-4) compile: the planners check the registers fit."""
    from examples.gfx1201.gemm import plan, weight

    w = weight.facts(dtype, n, k, half if dtype == "f16" else None, **fmt)
    p = plan.plan(w, m, half)
    assert p.skeleton == skeleton
    p.build()


def test_skinny_lm_head_n():
    """Gemma 3's LM head (N 262208, K 3840) binds on the skinny kernel's default N range."""
    import thin
    from examples.gfx1201.gemm import skinny

    kern = thin.compile(skinny.build_skinny, **_skp("f16", 262208, 3840, 1))
    n = next(r for r in kern.args.values() if r["name"] == "n")
    assert n["lo"] <= 262208 <= n["hi"] and 262208 % n["multiple"] == 0


@pytest.mark.parametrize(
    ("dtype", "n", "k", "sl", "lb"), [("w2", 4160, 256, 1, 2), ("f16", 256, 2048, 4, 2)]
)
def test_skinny_stagger(dtype, n, k, sl, lb):
    """skinny's staggered K walk (each row group's own rotation of its row; 130 row groups for 128
    workgroups: two of them take a second group): equal to the reference, bitwise across
    schedules."""
    import thin
    from examples.gfx1201.gemm import skinny

    rng = np.random.default_rng(48)
    m, g = 3, 64
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    if dtype == "f16":
        w = layout.codes(rng.standard_normal((n, k)) * 0.05, "f16")
        planes, wv = {"B": layout.stripe(w, n)}, layout.values(w, "f16")
        kw = {}
    else:
        planes = layout.wn_inputs(rng, n, k, g, bits=2)
        wv = layout.dequantize(planes["B"], planes["SZ"], n, k, g, bits=2)
        kw = {"g": g}
    p = {"dtype": dtype, "k": k, "mt": 1, "wr": 2, "sl": sl, "lb": lb, "stagger": True}
    kern = thin.compile(skinny.build_skinny, **p, **kw)
    out = _run(kern, A=a, D=np.zeros((m, n), np.uint16), **planes, m=m, n=n)["D"]
    _check(layout.values(out, "f16").reshape(m, n), layout.values(a, "f16") @ wv.T, 1e-2)


@pytest.mark.parametrize(("dtype", "split"), [("f16", 1), ("fp8", 2)])
def test_tiled_ldb(dtype, split):
    """B a view with a padded row stride ldb (the rows past K: NaN, never read)."""
    import thin
    from examples.gfx1201.gemm import dense

    m, n, k, pad = 40, 128, 512, 64
    rng = np.random.default_rng(51)
    tile = (64, 1, split, 2, 64, 32, 32)
    kr = (512, 1024) if split == 1 else (512, 512)  # (split: stream-K, K known)
    kern = thin.compile(
        dense.build_gemm, dtype=dtype, tile=_split1(tile), stream=split > 1, k=kr, ldb=1024
    )
    if dtype == "f16":
        a = layout.codes(rng.standard_normal((m, k)), "f16")
        b = layout.codes(rng.standard_normal((n, k)), "f16")
        want, side, nan = layout.values(a, "f16") @ layout.values(b, "f16").T, {}, 0x7E00
    else:
        a, b, sa, sb, want = _scaled_inputs(rng, dtype, m, n, k)
        side, nan = {"SA": sa, "SB": sb}, 0x7F
    b = layout.stripe(b, n).view(np.uint16).reshape(n, -1) if dtype == "f16" else b  # (stripes)
    bp = layout.pad_ldb(b, n, k, k + pad, dtype, nan & 0xFF)  # (pad: 0x7E7E, a NaN, or 0x7F)
    d = _run(kern, A=a, B=bp, D=np.zeros((m, n), np.uint16), **side, m=m, n=n, k=k, ldb=k + pad)
    d = d["D"]
    _check(layout.values(d, "f16").reshape(m, n), want, 1e-2)


@pytest.mark.parametrize("dtype", ["f16", "fp8"])
def test_skinny_ldb(dtype):
    """skinny with W's rows ldb elements apart (padded; the pad NaN, never read)."""
    import thin
    from examples.gfx1201.gemm import skinny

    m, n, k, pad = 5, 64, 1024, 64
    rng = np.random.default_rng(52)
    if dtype == "f16":
        a = layout.codes(rng.standard_normal((m, k)), "f16")
        w = layout.codes(rng.standard_normal((n, k)) * 0.05, "f16")
        want, side, nan = layout.values(a, "f16") @ layout.values(w, "f16").T, {}, 0x7E00
    else:
        a, w, sa, sb, want = _scaled_inputs(rng, dtype, m, n, k)
        side, nan = {"SA": sa, "SB": sb}, 0x7F
    w = layout.stripe(w, n).view(np.uint16).reshape(n, -1) if dtype == "f16" else w  # (stripes)
    wp = layout.pad_ldb(w, n, k, k + pad, dtype, nan & 0xFF)  # (pad: 0x7E7E, a NaN, or 0x7F)
    p = _skp(dtype, n, k, m, ldb=k + pad)
    kern = thin.compile(skinny.build_skinny, **p)
    out = _run(kern, A=a, B=wp, D=np.zeros((m, n), np.uint16), **side, m=m, n=n)["D"]
    _check(layout.values(out, "f16").reshape(m, n), want, 1e-2)


def test_ldb_of():
    """The padded W rows where a row's bytes are a multiple of 16 KB."""
    from examples.gfx1201.gemm import plan

    assert plan.ldb_of(32768, 16) is None and plan.ldb_of(8192, 16) is None  # (stripes)
    assert plan.ldb_of(32768, 4) is None and plan.ldb_of(16384, 8) is None
    assert plan.ldb_of(131072, 1) == 131072 + 64  # (w1: row-major, 16 KB rows)
    assert plan.ldb_of(8192, 4) is None and plan.ldb_of(32768, 2) is None


@pytest.mark.parametrize("skeleton", ["skinny", "dense"])
def test_w4_side16(skeleton):
    """w4's (s, z) pairs in 16-row blocks (side16)."""
    from examples.gfx1201.gemm import weight

    rng = np.random.default_rng(54)
    m, n, k, g = (5 if skeleton == "skinny" else 40), 64, 512, 128
    planes = layout.wn_inputs(rng, n, k, g)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    want = layout.values(a, "f16") @ layout.dequantize(planes["B"], planes["SZ"], n, k, g).T
    c = weight.PackedWeight("w4", n, k, planes, g=g)  # (its side plane row-major: _wrun blocks it)
    _check(_wrun(skeleton, c, a, m, n, k, side16=True), want, 1e-2)


@pytest.mark.parametrize(
    ("m", "n", "k", "tile"),
    [
        (260, 80, 256, (256, 1, 1, 2, 128, 64, 32)),
        (70, 144, 384, (64, 1, 1, 2, 128, 32, 32)),
        (70, 144, 352, (64, 1, 1, 2, 128, 32, 32)),  # (11 blocks: not paired)
    ],
)
def test_dense_pair(m, n, k, tile):
    """dense's paired fetches, a property of the tile and its grid: a row's 128 B line at once
    (four sets, loops of four) where K is 4n >= 8 blocks and the grid shares the WGPs."""
    import thin
    from examples.gfx1201.gemm import dense

    rng = np.random.default_rng(57)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    w = layout.codes(rng.standard_normal((n, k)), "f16")
    kern = thin.compile(dense.build_gemm, k=(k, k), tile=tile)  # (N up to 2^22: shared WGPs)
    assert ("_pair" in kern.name) == (k // 32 % 4 == 0)
    one = thin.compile(dense.build_gemm, k=(k, k), n=(n, n), m=(1, 64), tile=tile)
    assert "_pair" not in one.name  # (a WGP each: lines stay)
    d = _run(kern, A=a, B=layout.stripe(w, n), D=np.zeros((m, n), np.uint16), m=m, n=n, k=k)["D"]
    want = layout.values(a, "f16") @ layout.values(w, "f16").T
    _check(layout.values(d, "f16").reshape(m, n), want, 1e-2)


@pytest.mark.parametrize(
    ("m", "n", "k", "tile", "slots"),
    [
        (64, 128, 512, (64, 1, 1, 2, 128, 32, 32), 4),  # (2 tiles, 4 workgroups: all cut)
        # (9 tiles over 2 slots: whole and cut pieces, M partial; the cut tile 4's counts past
        # what 2 slots' worth held)
        (190, 192, 256, (64, 1, 1, 2, 64, 32, 32), 2),
        (64, 192, 320, (64, 1, 1, 2, 64, 32, 32), 5),  # (2.5 units a tile: a half unit at its end)
    ],
)
def test_dense_stream(m, n, k, tile, slots):
    """Stream-K: the cut tiles' partials summed by the last wave to arrive, the same bits under
    every schedule (the order of arrival differs, the sum's order does not)."""
    import thin
    from examples.gfx1201.gemm import dense

    rng = np.random.default_rng(58)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    w = layout.codes(rng.standard_normal((n, k)), "f16")
    kern = thin.compile(dense.build_gemm, k=(k, k), tile=tile, stream=True, slots=slots)
    scheds = SCHEDS if m == 64 else SCHEDS[:2]
    d = _run(
        kern,
        scheds=scheds,
        A=a,
        B=layout.stripe(w, n),
        D=np.zeros((m, n), np.uint16),
        m=m,
        n=n,
        k=k,
    )
    d = d["D"]
    want = layout.values(a, "f16") @ layout.values(w, "f16").T
    _check(layout.values(d, "f16").reshape(m, n), want, 1e-2)


def test_dense_stream_whole_rounds(monkeypatch):
    """Stream-K past a whole round of the WGPs: the first round's tiles data-parallel, the rest's
    units shared out (cut pieces) by default slots (one a WGP). With the WGPs taken as 4 (the
    build's and the host's model.WGPS; this module compiles afresh and forgets its kernels): 9
    tiles, 4 whole, 5 shared by 4 workgroups (2.5 units each) -- the 32 WGPs' smallest such grid
    is 65 tiles. The fuzzer's wide grids draw these at the real count."""
    import thin
    from examples.gfx1201.gemm import dense, model

    monkeypatch.setattr(model, "WGPS", 4)
    m, n, k = 192, 192, 256
    rng = np.random.default_rng(60)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    w = layout.codes(rng.standard_normal((n, k)), "f16")
    kern = thin.compile(dense.build_gemm, k=(k, k), tile=(64, 1, 1, 2, 64, 32, 32), stream=True)
    d = _run(kern, A=a, B=layout.stripe(w, n), D=np.zeros((m, n), np.uint16), m=m, n=n, k=k)["D"]
    want = layout.values(a, "f16") @ layout.values(w, "f16").T
    _check(layout.values(d, "f16").reshape(m, n), want, 1e-2)


def test_dense_stream_grid_bound():
    """Stream-K's 1-D grid (66 tiles at M 192: 34 shared by 32 workgroups, 64 in all) within
    max_grid at a fixed N (22 columns of tiles: the 2-D contract's bound refused it): the host
    binds at the bucket's ends (host-side; the stream-K tests run such kernels)."""
    import thin
    from examples.gfx1201.gemm import dense

    hi, n, k = 192, 1408, 256
    tile = (64, 1, 1, 2, 64, 32, 32)
    kern = thin.compile(dense.build_gemm, m=(1, hi), n=(n, n), k=(k, k), tile=tile, stream=True)
    assert kern.manifest.max_grid == [66]
    for m in (1, 64, 65, hi):
        assert _binds(kern.definition, {"m": m, "n": n, "k": k}) is None


# Model shapes ((N, K) of a representative model per family, LM heads and routers)
MODEL_SHAPES = (
    (6144, 4096), (4096, 4096), (28672, 4096), (4096, 14336),  # Llama-3.1-8B
    (4608, 3584), (3584, 3584), (37888, 3584), (3584, 18944),  # Qwen2.5-7B
    (7168, 5120), (5120, 5120), (34816, 5120), (5120, 17408),  # Qwen3-14B
    (8192, 3840), (3840, 4096), (30720, 3840), (3840, 15360),  # Gemma-3-12B
    (5120, 4096), (65536, 5120), (5120, 32768),  # Mistral-Small-24B
    (3072, 2048), (16384, 2048), (2048, 8192),  # Llama-3.2-1B
    (5120, 2880), (2880, 4096),  # gpt-oss-20b
    (32, 2880), (128, 2048),  # routers
    (128256, 4096), (262208, 3840), (151936, 3584), (152064, 5120),  # LM heads
)  # fmt: skip
# form: (dtype, W's code bits, build parameters)
BIND_FORMS = {
    "f16": ("f16", {}),
    "bf16": ("f16", {}),
    "fp8": ("fp8", {}),
    "i8": ("i8", {}),
    "w8": ("w8", {}),
    "w4": ("w4", {"g": 128}),
    "w2": ("w2", {"g": 64}),
    "w1": ("w1", {"g": 64}),
    "q4_k": ("w4", {"g": 32, "zero": "ab", "kscale": "q4_k"}),
}


def _bind_form(form):
    """(dtype, format) of a form: BIND_FORMS', or a GGUF type's (a table key) as its converter
    makes it."""
    if form in BIND_FORMS:
        return BIND_FORMS[form]
    from examples.gfx1201.gemm import convert
    from examples.gfx1201.gemm.formats.records import TYPES

    t = TYPES[form]
    fmt = {"g": t.group, "zero": "ab", "kscale": form}
    tables = {"iq4_nl": convert.KVALUES_IQ4NL, "iq4_xs": convert.KVALUES_IQ4NL}
    if form in (*tables, "mxfp4", "nvfp4"):
        fmt["table"] = tables.get(form, convert.KVALUES_MXFP4)
    return (form if form in convert.IQ_FORMS else t.form), fmt


def _planned(form, n, k, m):
    """The kernel definition the family plans for form at N x K x M (plan.plan of the weight's
    facts: padded rows where model.ldb_of says, side16 for the quantized forms) and the launch
    values a caller gives its host; None where the plan refuses the shape."""
    from examples.gfx1201.gemm import dense, plan, skinny, weight

    dtype, fmt = _bind_form(form)
    if k % (256 if "kscale" in fmt else fmt.get("g", 1)):  # (K in whole groups or records)
        return None
    half = "bf16" if form == "bf16" else "f16"
    try:
        p = plan.plan(weight.facts(dtype, n, k, half if dtype == "f16" else None, **fmt), m, half)
        build = skinny.build_skinny if p.skeleton == "skinny" else dense.build_gemm
        return build(**p.build_params()), p.sizes(m)
    except ValueError:  # (PlanError; offsets past 2^32: shapes the skeletons do not take)
        return None


def _binds(d, given):
    """None if the host binds `given` (thin's accepts: the arguments' checks and max_grid) with the
    grid its contract (meta["grid"], plan.check_grid's) gives; else why not."""
    from examples.gfx1201.gemm import plan

    why = d.accepts(**given)
    if why:
        return why
    seen = {}
    d.host(lambda grid=None, args=None, **_: seen.update(grid=grid, args=args), **given)
    want = plan.grid_of(d.meta["grid"], seen["args"])
    if tuple(seen["grid"])[: len(want)] != want:
        return f"grid {seen['grid']}: the contract's is {want}"
    return None


def test_plans_bind(monkeypatch):
    """Every table entry, and every model shape of the A/B set in every form (at one bucket per
    pair, the buckets taken in turn, so each form meets every bucket), at its bucket's ends, plans
    a kernel whose host binds (host-side: thin's checks of the launch values and
    max_grid, and the grid contract the launch path checks). The register fit and occupancy (a
    compile a candidate: plan.fits, plan.occupancy) are assumed, so nothing is compiled: the host
    contracts are the subject."""
    from examples.gfx1201.gemm import plan

    monkeypatch.setattr(plan, "fits", lambda *a, **kw: True)
    monkeypatch.setattr(plan, "thin_compile", lambda *a, **kw: None)
    monkeypatch.setattr(plan, "occupancy", lambda kern: plan.WGS)
    points = {(form, n, k, hi) for (form, n, k, hi) in plan.entries()}
    buckets = [hi for _, hi in plan.BUCKETS[:-1]]
    points |= {
        (f, n, k, buckets[(i + j) % len(buckets)])
        for i, f in enumerate(BIND_FORMS)
        for j, (n, k) in enumerate(MODEL_SHAPES)
    }
    bad, n_bound = [], 0
    for form, n, k, hi in sorted(points):
        lo = plan.bucket(hi)[0]
        try:
            got = _planned(form, n, k, hi)
        except ValueError as e:  # (a refusal of the shape by a skeleton's own checks)
            if "refuse" not in str(e) and "no tile" not in str(e) and "no SL" not in str(e):
                bad.append(f"{form} {n}x{k} M{hi}: plan: {e}")
            continue
        if got is None:
            continue
        d, given = got
        for m in sorted({lo, hi}):
            why = _binds(d, given | {"m": m})
            n_bound += 1
            if why:
                bad.append(f"{form} {n}x{k} M{m}: {why}")
    assert not bad, f"{len(bad)} of {n_bound} binds refused:\n" + "\n".join(bad[:20])
    assert n_bound > 1000, n_bound


def test_fuzz_smoke(monkeypatch):
    """A fixed-seed smoke of tests/fuzz_gemm_family.py (random forms, shapes, epilogues, layouts and
    forced plan knobs through the production path, four schedules, the frame and the f64
    reference): its loop runs, and its first cases pass. Small cases only (N K to 2^13, no wide
    grids): the breadth is the fuzzer's budget runs'."""
    import os
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    import fuzz_gemm_family as fuzz

    monkeypatch.setattr(fuzz, "WIDE", 0)
    monkeypatch.setattr(fuzz, "BUDGET", 1 << 13)
    fails = fuzz.fuzz(seed=17, cases=4, shrink_s=0, log=lambda *_: None)
    assert not fails, [(why, fuzz.repro(c)) for c, why in fails]


@pytest.mark.parametrize(("dtype", "mt", "sl"), [("f16", 4, 8), ("q4_k", 2, 8), ("iq2_xxs", 4, 4)])
def test_skinny_grid_within_its_lds(dtype, mt, sl):
    """skinny's persistent grid is at most the workgroups a WGP's LDS holds at once (those past
    them would start only as others end): the build's estimate of its LDS against the compiled
    kernel's."""
    import re

    import thin
    from examples.gfx1201.gemm import launch, model, skinny

    fmt = {"g": 32, "zero": "ab", "kscale": "q4_k"} if dtype == "q4_k" else {}
    fmt |= {"g": 32, "zero": "ab", "kscale": "iq2_xxs"} if dtype == "iq2_xxs" else {}
    dt = "w4" if dtype == "q4_k" else dtype
    k = thin.compile(skinny.build_skinny, dtype=dt, k=4096, mt=mt, wr=2, sl=sl, lb=1, **fmt)
    lds = int(re.search(r"\.group_segment_fixed_size:\s*(\d+)", k.asm).group(1))
    assert k.manifest.max_grid[0] <= model.WGPS * min(4, launch.WGP_LDS // lds)
    assert k.manifest.max_grid[0] == model.WGPS * min(4, launch.WGP_LDS // lds)  # (not fewer)


def test_dense_group_by_the_model():
    """Dense's g (rows of tiles a group) is the model's: no group past the grid's rows (its
    padded tiles count), none whose A rows pass the last-level caches (re-read each round), g 8
    where W re-read once a group costs (f16 K 14336: 0.97 x g 4 measured)."""
    from examples.gfx1201.gemm import model

    t = (256, 1, 1, 2, 256, 64, 64)
    assert model.group(1024, 4096, 4096, t, 2)[1] == 4  # (4 rows of tiles)
    assert model.group(64, 4096, 4096, t, 2)[1] == 1
    assert model.group(4096, 4096, 14336, t, 2)[1] == 8
    g = model.group(8192, 5120, 32768, t, 2)[1]
    assert g * 256 * 32768 * 2 <= model.LLC


def test_typed_plans_fill_the_gaps_and_refuse_clearly():
    """plan.plan: every knob explicit and checked. An output quantization of 64 plans skinny's
    64-row groups (N in 64s) or a dense tile whose wave columns are whole groups; K 64 past M 64 a
    depth-1 tile (2 blocks); a combination skinny does not take is refused with its reason."""
    from examples.gfx1201.gemm import convert, plan, weight

    w16 = weight.pack({"B": np.zeros((256, 64), np.uint16), "dtype": "f16"}, 256)
    p = plan.plan(w16, 128)
    assert p.skeleton == "dense" and p.tile[3] == 1
    q = np.zeros((256, 512), np.int64)
    w4 = convert.pairs("w4", q, np.full((256, 4), 0.01), np.zeros((256, 4)), 128, "f16", "sz")
    g64 = plan.Options(oquant=("i8", 64))
    assert plan.plan(w4, 16, options=g64).wr == 4
    assert plan.plan(w4, 100, options=g64).tile[6] % 64 == 0
    bad = plan.SkinnyPlan(w4, "f16", (1, 4), 1, 1, 8, 2, options=plan.Options(oquant=("i8", 32)))
    with pytest.raises(plan.PlanError, match="an output quantization of 32"):
        bad.check()
    with pytest.raises(plan.PlanError, match="a bf16 W with f16 activations"):
        plan.plan(
            weight.pack({"B": np.zeros((32, 64), np.uint16), "dtype": "f16"}, 32, half="bf16"),
            4,
            "f16",
        )


def test_stream_k_needs_a_whole_unit():
    """Stream-K at a K of half its unit (f16 K 64: 128 B against 256 B) is refused: its snapped
    pieces ran past A (found by the fuzzer once K 64 past M 64 had a plan)."""
    import thin
    from examples.gfx1201.gemm import dense, plan, weight

    with pytest.raises(AssertionError, match="stream: K known, whole units"):
        thin.compile(dense.build_gemm, m=(65, 128), n=(2904, 2904), k=(64, 64),
                     tile=(64, 1, 1, 1, 128, 32, 32), stream=True)  # fmt: skip
    w = weight.facts("f16", 2904, 64, "f16")
    assert not plan.schedule(w, "f16", (65, 128), (64, 1, 1, 1, 128, 32, 32), plan.Options())[2]


@pytest.mark.parametrize(
    ("case", "m"),
    [("f16", 3), ("bf16", 70), ("gptq_act_order", 6), ("fp8", 5), ("i8", 100), ("oquant", 4)],
)
def test_linear(case, m):
    """api.linear: pack once, call with x (numpy: the emulator). Its plan, the 8-bit forms' per-
    token quantization of x, act-order's gather, the epilogue and output options against f64."""
    import ml_dtypes

    from examples.gfx1201.gemm import convert, weight
    from examples.gfx1201.gemm.api import linear

    rng = np.random.default_rng(61)
    n, k = 64, 512
    half = "bf16" if case == "bf16" else "f16"
    x = layout.codes(rng.standard_normal((m, k)), half)
    xv = layout.values(x, half)
    bias = layout.codes(rng.standard_normal(n), half)
    if case in ("f16", "bf16", "oquant"):
        w = layout.codes(rng.standard_normal((n, k)) * 0.05, half)
        pw, wv = weight.pack({"B": w, "dtype": "f16"}, n, half=half), layout.values(w, half)
    elif case == "gptq_act_order":
        layer, _ = _source_layer("gptq_sym", rng, n, k, 128)
        g_idx = np.repeat(np.arange(k // 128), 128)[rng.permutation(k)]
        pw, wv = convert.gptq_to_w4(**layer, g_idx=g_idx), convert.decode_gptq(**layer, g_idx=g_idx)
    else:
        if case == "fp8":
            wq = (rng.standard_normal((n, k)) * 2).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
        else:
            wq = rng.integers(-127, 128, (n, k)).astype(np.int8).view(np.uint8)
        sb = (rng.random(n) * 0.01 + 0.005).astype(np.float32)
        pw = weight.pack({"B": wq, "SB": sb, "dtype": case}, n)
        wv = _q8_values(wq, case) * sb.astype(np.float64)[:, None]
        amax = np.abs(xv).max(1, keepdims=True)  # (x as quant_a quantizes it: per token)
        qmax = 448.0 if case == "fp8" else 127.0
        y = xv * (qmax / amax)
        y = y.astype(ml_dtypes.float8_e4m3fn).astype(np.float64) if case == "fp8" else np.rint(y)
        xv = y * (amax / qmax)
    want = xv @ wv.T
    if case == "oquant":  # (int8 codes by groups of 32 columns, their f32 scales)
        d, ds = linear(x, pw, oquant=("i8", 32), half=half)
        got = d.view(np.int8).astype(np.float64) * np.repeat(ds.reshape(m, -1), 32, 1)
        _check(got, want, 1e-2)
        return
    got = linear(x, pw, bias, act="silu", half=half)
    want = _epilogue_ref(want, layout.values(bias, half), "silu", None)
    tol = 1e-2 if half == "f16" else 3e-2
    _check(layout.values(got, half).reshape(m, n), want, tol)


@pytest.mark.parametrize(
    ("dtype", "m", "lb", "n", "k"), [("f16", 1, 5, 32, 2880), ("w4", 1, 1, 129 * 16, 576)]
)
def test_skinny_ragged_k(dtype, m, lb, n, k):
    """K not whole rounds of units at 8 waves (2880: gpt-oss's hidden size; 576: 9 units): the last
    round's later waves take one unit fewer, and each row group's walk starts again at the wave's
    place (n 129 x 16: workgroup 0 walks two row groups)."""
    import thin
    from examples.gfx1201.gemm import skinny

    g = 32
    rng = np.random.default_rng(11)
    prm = _skp(dtype, n, 3072, m) | {"k": k, "sl": 8, "lb": lb, "stagger": False}
    if dtype == "f16":
        w = layout.codes(rng.standard_normal((n, k)) * 0.1, "f16")
        ins, want_w = {"B": layout.stripe(w, n)}, layout.values(w, "f16")
    else:
        ins = layout.wn_inputs(rng, n, k, g, "f16", 4)
        want_w = layout.dequantize(ins["B"], ins["SZ"], n, k, g, "f16", 4)
        prm["g"] = g
    assert k % (skinny.kb(prm["dtype"]) * 8 * lb) != 0  # (ragged)
    kern = thin.compile(skinny.build_skinny, **prm)
    a = layout.codes(rng.standard_normal((m, k)) / 4, "f16")
    d = np.full((m, n), 0x7E00, np.uint16)
    out = _run(kern, scheds=SCHEDS[:1], A=a.reshape(-1), D=d, m=m, n=n, **ins)
    want = layout.values(a, "f16").reshape(m, k) @ want_w.T
    _check(layout.values(out["D"], "f16").reshape(m, n), want, 1e-2)


def _gen_phased(**p):
    """skinny's body as another kernel's stage: setup(grid 64), prefetch, run; map_unit takes the
    row groups in reverse, store writes 2 x each part as f32 through fragments()."""
    import dataclasses

    from examples.gfx1201.gemm import skinny
    from thin.dsl import O

    d = skinny.build_skinny(**p)
    parts = skinny.body_parts(**p)

    class Reversed(skinny.Body):
        def map_unit(self, u):
            return self.b.s.u32(self.units - 1 - u, name="ru")

        def store(self, n0):
            v = self.b.v
            for _, _, row, col, tot, _ in self.fragments(n0):
                out = v.f32(n=4, name="o2")
                for e in range(4):
                    out[e] = tot[e] * 2.0
                with self.b.lanes(row < self.m_rows):
                    off = v.u32((row * self.n_cols + col) * 4, name="o2off")
                    self.b.emit(O.global_store(off, out, self.d_base))

    def body(b, kern):
        x = Reversed(b, kern, parts)
        x.setup(grid=64)
        x.prefetch()
        x.run()

    return dataclasses.replace(d, symbol=d.symbol + "_phased", body=body)


@pytest.mark.parametrize("dtype", ["f16", "q8_0"])
def test_skinny_body_phased(dtype):
    """The body in phases with both hooks (a megakernel's stage, examples' mk): D's row group g is
    W's group G - 1 - g, doubled, on a 64-workgroup walk (2 row groups each). q8_0: W's scale
    records fetched, 3 blocks a unit (the phased walk loads A after them)."""
    import thin
    from examples.gfx1201.gemm import convert, plan

    n, k, m = 128 * 16, 768, 1
    rng = np.random.default_rng(13)
    a = layout.codes(rng.standard_normal((m, k)), "f16")
    if dtype == "f16":
        w = layout.codes(rng.standard_normal((n, k)) * 0.1, "f16")
        ins, wv, prm = {"B": layout.stripe(w, n)}, layout.values(w, "f16"), _skp(dtype, n, k, m)
    else:
        raw = rng.integers(0, 256, (n, k // 32 * 34)).astype(np.uint8)
        raw.reshape(n, -1, 34)[..., 1] = 0x20  # (d: small f16s)
        pw = convert.to_records("q8_0", raw)
        ins, wv = pw.planes, convert.decode_q8_0(raw)
        prm = dict(plan.skinny_plan(pw, m, "f16", plan.Options()).build_params()) | {"lb": 3}
        prm = {x: v for x, v in prm.items() if x not in ("epilogue", "out", "oquant")}
    kern = thin.compile(_gen_phased, **prm)
    d = np.zeros(m * n, np.float32)
    args = {"A": a.reshape(-1), "D": d, "m": m, "n": n, **ins}
    kern.bind(grid=(64, 1), args=args).emulate()  # (64 workgroups: the walk's step is grid's)
    want = layout.values(a, "f16").reshape(m, k) @ wv.T
    groups = want.reshape(m, -1, 16)[:, ::-1].reshape(m, n)
    tol = 1e-5 if dtype == "f16" else 1e-2  # (f32 sums of f16 products; w4: W rounded to f16)
    assert _err(d.reshape(m, n), 2 * groups) < tol


def _gen_grouped(**p):
    """skinny's body with a_row0: unit u multiplies A's rows 2 (u & 1) .. + 1 (m 2), D [4][N]:
    row 2 (u & 1) + r of D's row group u (the unit's own rows), the rest untouched."""
    import dataclasses

    from examples.gfx1201.gemm import skinny
    from thin.dsl import O

    d = skinny.build_skinny(**p)
    parts = skinny.body_parts(**p)

    class Grouped(skinny.Body):
        def a_row0(self, u):
            return self.b.s.u32((u & 1) * 2, name="ar0")

        def store(self, n0):
            v, s = self.b.v, self.b.s
            r0 = s.u32(((n0 >> 4) & 1) * 2, name="sr0")
            for _, _, row, col, tot, _ in self.fragments(n0):
                with self.b.lanes(row < self.m_rows):
                    off = v.u32(((row + r0) * self.n_cols + col) * 4, name="goff")
                    self.b.emit(O.global_store(off, tot, self.d_base))

    def body(b, kern):
        x = Grouped(b, kern, parts)
        x.setup(grid=64)
        x.prefetch()
        x.run()

    return dataclasses.replace(d, symbol=d.symbol + "_grouped", body=body)


def test_skinny_body_a_row0():
    """a_row0 gives each unit its own rows of A (a grouped GEMV: an MoE's tokens of an expert)."""
    import thin

    n, k, m = 128 * 16, 512, 2
    rng = np.random.default_rng(14)
    a = layout.codes(rng.standard_normal((4, k)), "f16")
    w = layout.codes(rng.standard_normal((n, k)) * 0.1, "f16")
    p = _skp("f16", n, k, m)
    assert p["wr"] == 1  # (16-row groups: unit u's columns 16 u ..)
    kern = thin.compile(_gen_grouped, **p)
    d = np.zeros((4, n), np.float32)
    args = {"A": a, "B": layout.stripe(w, n), "D": d, "m": m, "n": n}
    kern.bind(grid=(64, 1), args=args).emulate()
    full = layout.values(a, "f16") @ layout.values(w, "f16").T  # [4][N]
    want = np.zeros((4, n))
    for u in range(n // 16):
        rows = slice(2 * (u & 1), 2 * (u & 1) + 2)
        want[rows, 16 * u : 16 * u + 16] = full[rows, 16 * u : 16 * u + 16]
    assert _err(d, want) < 1e-5

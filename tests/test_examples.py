"""Each example's kernels on the emulator, against numpy."""

from __future__ import annotations

import dataclasses
import math
import re
import struct

import ml_dtypes
import numpy as np
import pytest

import thin
from examples.gfx942 import gemm_bf16 as gfx942_gemm
from examples.gfx950 import gemm_bf16 as gfx950_gemm
from examples.gfx1201 import decode_transforms
from examples.gfx1201.gemm import api, convert, plan, weight
from examples.gfx1201.gemm.dense import build_gemm
from examples.gfx1201.gemm.finish import each, finish, silu, standard
from examples.gfx1201.gemm.formats import layout
from examples.gfx1201.gemm.formats.records import TYPES
from examples.gfx1201.mk import check_llama, gguf, llama
from examples.vadd import build_vadd
from tests.kernels import noise
from thin.dsl import fma, ptr
from thin.target import target_names, targeting


def near(got, want, tol):
    """The largest error is within ``tol`` of the values' root mean square."""
    assert np.abs(got - want).max() <= tol * np.sqrt(np.square(want, dtype=np.float64).mean())


@pytest.fixture(autouse=True)
def outputs(monkeypatch):
    """What `api.linear` makes holds noise."""
    monkeypatch.setattr(api, "_empty", lambda _, shape, kind: noise(shape, api._NP[kind]))


@pytest.mark.parametrize("target", target_names())
@pytest.mark.parametrize(("n", "laps"), [(1, False), (1000, False), (1000, True)])
def test_vadd(target, n, laps):
    x, y = np.random.default_rng(0).standard_normal((2, n), np.float32)
    z = noise(n + 1, np.float32)
    last = z[n]
    with targeting(target):
        thin.compile(build_vadd, laps=laps)(x=x, y=y, z=z, n=n).emulate()
    assert np.array_equal(z, [*(x + y), last])


@pytest.mark.parametrize(
    ("example", "target", "m", "n", "k", "tile"),
    [
        (gfx942_gemm, "gfx942", 128, 256, 256, (64, 256, 2)),
        (gfx942_gemm, "gfx942", 200, 512, 256, (112, 512, 6)),
        (gfx950_gemm, "gfx950", 100, 256, 256, (64, 128, 2)),
        (gfx950_gemm, "gfx950", 128, 256, 192, (128, 256, 1)),
    ],
)
def test_gemm_bf16(example, target, m, n, k, tile):
    rng = np.random.default_rng(m)
    a = (rng.standard_normal((m, k)) / 4).astype(ml_dtypes.bfloat16)
    b = (rng.standard_normal((k, n)) / 4).astype(ml_dtypes.bfloat16)
    c = noise((m, n), np.uint16)
    sizes = dict(zip(("BM", "BN", "GROUP_M"), tile, strict=True))
    with targeting(target):
        kernel = thin.compile(example.build_gemm_bf16, M=m, N=n, K=k, **sizes)
        kernel(a=a.view(np.uint16), b=b.view(np.uint16), c=c).emulate()
    want = a.astype(np.float32) @ b.astype(np.float32)
    near(c.view(ml_dtypes.bfloat16).astype(np.float32), want, 2e-2)


@finish(R=ptr, GAIN=ptr, SHIFT=ptr, SQD=ptr, D2=ptr)
def next_norm(part):
    """D = sums + R, its rows' squares, and D2, the next norm and SiLU of D."""
    r = part.load("R")
    gain, shift = part.load_col("GAIN", "f32"), part.load_col("SHIFT", "f32")
    y = yield
    y += r
    part.store("D", y)
    part.store_squares("SQD", y)
    part.store("D2", silu(each(fma, y, gain, shift)))


@finish(V=ptr, transposed=True)
def below(part):
    """The columns from 256 on, transposed: V [N - 256][M]."""
    y = yield
    part.store("V", y, at=((part.col - 256) * part.m + part.row) * 2)


TILES = [
    (128, 1, 1, 2, 128, 32, 64),
    (128, 2, 1, 2, 128, 64, 32),
    (64, 1, 1, 2, 64, 32, 32),
    (256, 1, 1, 2, 256, 64, 64),
]


def gemm(tile, made, more, norm=None, sums=False, m=304, n=384, k=256):
    """Run a GEMM with this finish on random A and W. Gives D, and what D is before the finish."""
    rng = np.random.default_rng(1)
    a = (rng.standard_normal((m, k)) * np.exp(rng.standard_normal((m, 1)))).astype(np.float16)
    w = (rng.standard_normal((n, k)) / 16).astype(np.float16)
    given = {"A": a.view(np.uint16), "D": noise((m, n), np.uint16), **more}
    given |= weight.pack({"B": w.view(np.uint16), "dtype": "f16"}, n, half="f16").planes
    given |= {"SQA": squares(a)} if sums else {}
    a = a.astype(np.float32)
    if norm:
        a /= np.sqrt(np.square(a).mean(1, keepdims=True) + norm)
    with targeting("gfx1201"):
        sizes = {"m": (1, 1024), "n": (n, n), "k": (k, k)}
        kernel = thin.compile(build_gemm, **sizes, tile=tile, finish=made, norm=norm, sums=sums)
        kernel(**given, m=m, n=n, k=k).emulate()
    return given["D"].view(np.float16), a @ w.T.astype(np.float32)


def squares(x):
    """Each row's sums of squares of 32 columns."""
    return np.square(x, dtype=np.float32).reshape(len(x), -1, 32).sum(2)


@pytest.mark.parametrize("tile", TILES, ids=str)
@pytest.mark.parametrize(("norm", "sums"), [(None, False), (1e-6, False), (1e-6, True)])
def test_gemm_finish(tile, norm, sums):
    """A finish with two outputs; A's rows by their root mean square."""
    if sums and tile[0] + tile[4] == 512:
        pytest.skip("no LDS left for the rows' scales")
    rng = np.random.default_rng(2)
    r = rng.standard_normal((304, 384)).astype(np.float16)
    gain, shift = rng.standard_normal((2, 384), np.float32)
    more = {"R": r.view(np.uint16), "GAIN": gain, "SHIFT": shift}
    more |= {"SQD": noise((304, 12), np.float32), "D2": noise((304, 384), np.uint16)}
    got, want = gemm(tile, next_norm, more, norm, sums)
    want = want + r
    near(got, want, 1e-2)
    near(more["SQD"], squares(want), 1e-2)
    x = want * gain + shift
    near(more["D2"].view(np.float16), x / (1 + np.exp(-x.clip(-80))), 2e-2)


@pytest.mark.parametrize("tile", TILES[:3], ids=str)
def test_gemm_spans(tile):
    """Two finishes for D's columns, the second of sums that stand below each other."""
    v = noise((128, 304), np.uint16)
    got, want = gemm(tile, ((256, standard()), (384, below)), {"V": v}, 1e-6)
    near(got[:, :256], want[:, :256], 1e-2)
    near(v.view(np.float16), want[:, 256:].T, 1e-2)


def test_finish_misused():
    """A finish without a `yield`, one with two, and one that changes what all rows share."""

    @finish()
    def none(part):
        part.b.v.u32(part.row)

    @finish()
    def two(part):
        y = yield
        part.store("D", y)
        yield

    @finish(GAIN=ptr)
    def shared(part):
        gain = part.load_col("GAIN", "f32")
        y = yield
        gain += y
        part.store("D", gain)

    for made, said in ((none, "one `yield`"), (two, "a second"), (shared, "every row's")):
        with pytest.raises(TypeError, match=said):
            gemm(TILES[0], made, {})


def test_skinny_finish():
    """The same kind of function in the skinny kernel: of 4 sums a lane, with its loads and D2."""

    @finish(SCALE=ptr, D2=ptr)
    def twice(part):
        scale = part.load_col("SCALE", "f32")
        y = yield
        part.store("D2", y + y, "f32")
        y *= scale
        part.store("D", y)

    rng = np.random.default_rng(3)
    a, w = (rng.standard_normal((x, 2048)).astype(np.float16) for x in (5, 256))
    pw = weight.pack({"B": w.view(np.uint16), "dtype": "f16"}, 256, half="f16")
    scale, d, d2 = (
        rng.random(256, np.float32),
        noise((5, 256), np.uint16),
        noise((5, 256), np.float32),
    )
    with targeting("gfx1201"):
        kernel = plan.skinny_plan(pw, 5, "f16", plan.Options(twice)).build()
        kernel(A=a.view(np.uint16), D=d, D2=d2, SCALE=scale, **pw.planes, m=5, n=256).emulate()
    want = a.astype(np.float32) @ w.T.astype(np.float32)
    near(d.view(np.float16), want * scale, 1e-2)
    near(d2, 2 * want, 1e-2)


@pytest.mark.parametrize(("tokens", "experts", "topk"), [(3, 33, 8), (9, 64, 5)])
def test_routing(tokens, experts, topk):
    logits = np.random.default_rng(1).standard_normal((tokens, experts), np.float32) * 4
    logits[0] = -500  # (ties: the first come first)
    logits[1, [0, -1]] = 25
    ids, weights = noise((tokens, topk), np.int32), noise((tokens, topk), np.float32)
    kernel = thin.compile(decode_transforms.build_routing, experts=experts, topk=topk)
    kernel(logits=logits, ids=ids, weights=weights).emulate()
    want = np.argsort(-logits, axis=1, kind="stable")[:, :topk]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    assert np.array_equal(ids, want)
    assert np.allclose(weights, np.take_along_axis(p, want, axis=1), rtol=1e-5)


@pytest.mark.parametrize(("tokens", "width"), [(1, 4), (5, 264)])
def test_token_fp8(tokens, width):
    x = np.random.default_rng(2).standard_normal((tokens, width)).astype(np.float16)
    codes, scale = noise(x.shape, np.uint8), noise(tokens, np.float32)
    kernel = thin.compile(decode_transforms.build_token_fp8, width=width)
    kernel(x=x, codes=codes, scale=scale).emulate()
    most = np.abs(x).max(axis=1).astype(np.float32)
    assert np.allclose(scale, most / 448, rtol=2e-7)
    # (It multiplies by a reciprocal: at a tie either neighbour will do.)
    exact = x / (most / 448)[:, None]
    best = exact.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
    got = codes.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    assert (np.abs(got - exact) < np.abs(best - exact) + 6e-5).all()


# The GEMM family. M 13 takes the skinny kernel, 75 the tiled one with the tiles' K split among
# workgroups, 140 the tiled one. None fills its last tile, nor does N, and K is of two groups.

N, K = 160, 1024


def multiply(rng, m, packed, weights, tol=1e-2, half="f16", **more):
    """x W^T of the kernel that `linear` chooses, against the values the weights stand for."""
    x = layout.codes(rng.standard_normal((m, K)) / 4, half)
    want = layout.values(x, half) @ weights.T
    near(layout.values(api.linear(x, packed, half=half, **more), half), want, tol)


@pytest.mark.parametrize("m", [13, 75, 140])
@pytest.mark.parametrize("half", ["f16", "bf16"])
def test_linear(half, m):
    rng = np.random.default_rng(3)
    w = layout.codes(rng.standard_normal((N, K)) / 20, half)
    packed = weight.pack({"B": w, "dtype": "f16"}, N, half=half)
    multiply(rng, m, packed, layout.values(w, half), 1e-2 if half == "f16" else 3e-2, half)


def test_linear_goes_on():
    """More rows of W than the skinny kernel's grid takes at once: the first workgroup takes two."""
    rng = np.random.default_rng(3)
    w = layout.codes(rng.standard_normal((2064, K)) / 20, "f16")
    packed = weight.pack({"B": w, "dtype": "f16"}, 2064, half="f16")
    multiply(rng, 1, packed, layout.values(w, "f16"))


@pytest.mark.parametrize("m", [13, 75, 140])
@pytest.mark.parametrize("dtype", ["i8", "fp8"])
def test_linear_8bit(dtype, m):
    """With an epilogue. x becomes 8 bits a value too, by each token's largest."""
    rng = np.random.default_rng(4)
    kind, most = {"i8": (np.int8, 127), "fp8": (ml_dtypes.float8_e4m3fn, 448)}[dtype]
    w = (rng.standard_normal((N, K)) * 20).astype(kind)
    scales = (rng.random(N) / 100 + 0.005).astype(np.float32)
    packed = weight.pack({"B": w.view(np.uint8), "SB": scales, "dtype": dtype}, N)
    x, bias = (layout.codes(rng.standard_normal(s), "f16") for s in ((m, K), N))
    exact = layout.values(x, "f16")
    step = np.abs(exact).max(axis=1, keepdims=True) / most
    held = exact / step
    held = np.rint(held) if dtype == "i8" else held.astype(kind).astype(np.float64)
    y = held * step @ w.astype(np.float64).T * scales + layout.values(bias, "f16")
    got = api.linear(x, packed, bias, act="silu")
    # (A value of x next to a tie may have become either neighbour.)
    near(layout.values(got, "f16"), y / (1 + np.exp(-y)), 3e-2)


@pytest.mark.parametrize("m", [13, 140])
@pytest.mark.parametrize(
    ("form", "pack", "decode"),
    [
        *((f, convert.to_kquant, None) for f in ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k")),
        *((f, convert.to_records, None) for f in ("q8_0", "mxfp4")),
        *((f, convert.to_records, convert.decode_legacy) for f in convert.LEGACY),
        *((f, convert.to_records, convert.decode_iq4) for f in ("iq4_nl", "iq4_xs")),
        *((f, convert.to_iq_xxs, convert.decode_iq_xxs) for f in ("iq2_xxs", "iq3_xxs")),
        *((f, convert.to_iq_s, convert.decode_iq_s) for f in ("iq2_xs", "iq2_s", "iq3_s")),
        *((f, convert.to_iq1, convert.decode_iq1) for f in ("iq1_s", "iq1_m")),
        *((f, convert.to_tq, convert.decode_tq) for f in ("tq1_0", "tq2_0")),
        ("nvfp4", lambda _, raw: convert.to_nvfp4(raw), None),
    ],
)
def test_linear_gguf(form, pack, decode, m):
    """The weight types of llama.cpp."""
    rng = np.random.default_rng(5)
    raw = convert.random_gguf(rng, form, N, K)
    exact = decode(form, raw) if decode else getattr(convert, f"decode_{form}")(raw)
    multiply(rng, m, pack(form, raw), exact)


@pytest.mark.parametrize("m", [13, 75, 140])
def test_linear_gptq(m):
    """Four bits a weight, its columns in the order of their groups: x is gathered first."""
    rng = np.random.default_rng(6)
    layer = {
        "qweight": rng.integers(0, 1 << 32, (K // 8, N), np.uint32).view(np.int32),
        "qzeros": np.full((K // 128, N // 8), 0x77777777, np.int32),
        "scales": rng.random((K // 128, N)).astype(np.float16).astype(np.float64) / 64,
        "g": 128,
        "g_idx": rng.permutation(np.repeat(np.arange(K // 128), 128)),
    }
    multiply(rng, m, convert.gptq_to_w4(**layer), convert.decode_gptq(**layer))


# A layer of a model in one launch, as its own check compares it: at its real shapes, from a file.


def write_gguf(path, fields, tensors):
    """A GGUF file of numbers and of tensors by name: its type, its shape, some of its rows."""

    def string(s):
        return struct.pack("<Q", len(s)) + s.encode()

    numbers = {name: k for k, name in gguf.BLOCK.items()} | {"F32": 0}
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(fields))
    for key, x in fields.items():
        head += string(key) + struct.pack("<If", 6, x)
    at, places = 0, []
    for name, (form, shape, _) in tensors.items():
        head += string(name) + struct.pack(f"<I{len(shape)}Q", len(shape), *shape[::-1])
        head += struct.pack("<IQ", numbers[form], at)
        places.append(at)
        row = shape[-1] * 4 if form == "F32" else shape[-1] // TYPES[form].k * TYPES[form].bytes
        at += -(-math.prod(shape[:-1]) * row // 32) * 32
    start = -(-len(head) // 32) * 32
    with open(path, "wb") as f:  # (what is not written is zeros, and takes no room)
        f.write(head)
        f.truncate(start + at)
        for place, (_, _, rows) in zip(places, tensors.values(), strict=True):
            for offset, x in rows.items():
                f.seek(start + place + offset * x[0].nbytes)
                f.write(x.tobytes())


def errors(capsys):
    """The errors a check printed, by what it compared."""
    out = capsys.readouterr().out
    assert "waits left" in out and re.search(r"waits left (\[0 0\]|0)\n", out)
    return {name: float(x) for name, x in re.findall(r"^(\w+) +rel err (\S+)$", out, re.M)}


def test_llama_layer(tmp_path, capsys):
    rng = np.random.default_rng(7)
    h, ffn = llama.H, llama.FFN

    shapes = {"attn_q": (h, h), "attn_k": (512, h), "attn_v": (512, h), "attn_output": (h, h)}
    shapes |= {"ffn_gate": (ffn, h), "ffn_up": (ffn, h), "ffn_down": (h, ffn)}
    tensors = {}
    for name, (n, k) in shapes.items():
        form = "q6_k" if name in ("attn_v", "ffn_down") else "q4_k"
        tensors[f"blk.0.{name}.weight"] = form, (n, k), {0: convert.random_gguf(rng, form, n, k)}
    for name, x in ("attn_norm", 1), ("ffn_norm", 0.03):  # (so that no f16 overflows)
        tensors[f"blk.0.{name}.weight"] = "F32", (h,), {0: np.full((1, h), x, np.float32)}
    tensors["rope_freqs.weight"] = "F32", (32,), {0: np.ones((1, 32), np.float32)}
    tensors["token_embd.weight"] = (
        "q6_k",
        (128001, h),
        {128000: convert.random_gguf(rng, "q6_k", 1, h)},
    )
    write_gguf(tmp_path / "llama.gguf", {"llama.rope.freq_base": 5e5}, tensors)
    check_llama.main([str(tmp_path / "llama.gguf"), "--emulate"])
    got = errors(capsys)
    assert len(got) == 9 and all(e < 2e-2 for e in got.values()), got


@pytest.mark.parametrize(("window", "batch"), [(0, 1), (128, 1), (0, 4)])
def test_gptoss_layer_compiles(window, batch):
    """(Its weights are too many to run it here: `check_gptoss` does, on the model's file.)"""
    from examples.gfx1201 import mk
    from examples.gfx1201.mk import gptoss

    rng, params = np.random.default_rng(8), []
    widths = {"q": gptoss.H, "k": gptoss.H, "v": gptoss.H, "o": gptoss.HEADS * gptoss.HD}
    for name, k in (widths | {"gu": gptoss.H, "down": gptoss.FF}).items():
        form = "mxfp4" if name in ("gu", "down") else "q8_0"
        packed = convert.to_records(form, convert.random_gguf(rng, form, 16, k))
        rows, m = gptoss.VIRT[name]
        whole = dataclasses.replace(packed, n=rows)
        made = gptoss.planned(whole, m, plan.Options(gptoss.ROLE[name]))
        params.append((name, tuple(sorted(made.items()))))
    kernel = mk.compile(gptoss.gen_layer, bps=tuple(params), window=window, batch=batch)
    assert kernel.manifest.resident * 32 >= mk.WGS


def test_gptoss_tokens_at_other_positions():
    """Up to the router each token of a batch is as it is alone. (16 rows of weights, repeated.)"""
    from examples.gfx1201 import mk
    from examples.gfx1201.mk import gptoss as g

    rng, heads = np.random.default_rng(8), g.HEADS * g.HD
    rows = {"q": heads, "k": g.KV * g.HD, "v": g.KV * g.HD, "o": g.H}
    params, weights, seen = [], {}, {}
    for name, n in rows.items():
        k = heads if name == "o" else g.H
        packed = convert.to_records("q8_0", convert.random_gguf(rng, "q8_0", 16, k))
        whole, m = dataclasses.replace(packed, n=n), g.VIRT[name][1]
        made = g.planned(whole, m, plan.Options(g.ROLE[name]))
        params.append((name, tuple(sorted(made.items()))))
        for plane, x in packed.planes.items():
            weights[f"{plane}_{name}"] = np.tile(np.asarray(x).reshape(-1), -(-n // 16))
        weights[f"BIAS_{name}"] = rng.normal(size=n).astype(np.float16)
    given = {x: rng.normal(size=n) for x, n in dict(g1=g.H, g2=g.H, sinks=g.HEADS).items()}
    given |= {"wr": rng.normal(size=(g.NE, g.H)), "br": rng.normal(size=g.NE)}
    given |= {"accin": rng.normal(size=(4, g.H)), "cs": rng.normal(size=(4, 64))}
    given = {x: a.astype(np.float32) for x, a in given.items()}
    half = {"hin": (4, g.H), "kc": (4, g.LMAX, g.KV, g.HD), "vc": (4, g.LMAX, g.KV, g.HD)}
    given |= {x: rng.normal(size=n).astype(np.float16) for x, n in half.items()}
    given["poss"] = np.array([3, 130, 8, 127], np.uint32)
    made = dict(x=g.H, xn=g.H, q=heads, k=rows["k"], v=rows["k"], attn=heads, h1=g.H, hn=g.H)
    for tokens in ([0, 1, 2, 3], [2]):
        nb = len(tokens)
        stages = g.stages((*params, ("gu", ()), ("down", ())), 128, nb)[:8]
        buffers = {x: ptr for x in g.BUFFERS if not x.startswith("act")}
        kernel = mk.compile(lambda st=stages, bufs=buffers: mk.build(st, "to_router", bufs))
        arrays = {x: np.full(nb * n, np.nan, np.float16) for x, n in made.items()}
        own = {x: given[x][tokens] for x in ("hin", "accin", "cs", "kc", "vc", "poss")}
        own |= {"acc": np.zeros(nb * g.H, np.float32), "claims": np.zeros(g.CLAIMS, np.uint32)}
        numbers = {f"m_{x}": nb for x in rows} | {f"n_{x}": n for x, n in rows.items()}
        numbers |= {"m": 1, "pos": 0, "err": np.zeros(4, np.uint32)}
        args = given | weights | own | arrays | numbers | mk.sizes(len(stages), stages[-1].mails)
        names = kernel.definition.args.names()
        kernel.bind(mk.WGS, {x: args[x] for x in names}).emulate(seed=1)
        seen[nb] = {x: a.reshape(nb, -1).astype(np.float32) for x, a in arrays.items()}
    for x, alone in seen[1].items():
        assert np.allclose(seen[4][x][2], alone[0], rtol=2e-2, atol=2e-2 * abs(alone).max()), x

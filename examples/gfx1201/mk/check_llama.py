"""Llama layer 0 against numpy (the dequantized weights), on the GPU or the emulator.

    python -m examples.gfx1201.mk.check_llama Llama-3.2-1B-Instruct-Q4_K_M.gguf [--pos P]

The caches hold random rows before P; each stage's output is compared (the max error relative to
the reference's max). The emulator takes minutes.
"""

import argparse
import time

import numpy as np

from examples.gfx1201 import mk
from examples.gfx1201.gemm import convert
from examples.gfx1201.mk import llama
from examples.gfx1201.mk.rt import run_numpy


def f32(a):
    """As f32."""
    return np.asarray(a, np.float32)


def h16(a):
    """Rounded to f16 (through f32)."""
    return f32(a).astype(np.float16)


def reference(ck, x, kc, vc, pos):
    """Layer 0's stage outputs in numpy (f16 where the kernel stores f16); kc, vc updated."""
    w = {}
    for n, t in [("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output")]:
        fmt, raw = ck.tensor(f"blk.0.{t}.weight")
        w[n] = getattr(convert, f"decode_{fmt}")(np.asarray(raw))
    for n in ("gate", "up", "down"):
        fmt, raw = ck.tensor(f"blk.0.ffn_{n}.weight")
        w[n] = getattr(convert, f"decode_{fmt}")(np.asarray(raw))
    g1 = ck.tensor("blk.0.attn_norm.weight").astype(np.float32)
    g2 = ck.tensor("blk.0.ffn_norm.weight").astype(np.float32)
    cs = ck.rope_table(pos)
    c, s = cs[:32], cs[32:]

    def rms(v, g):
        v = f32(v)
        return h16(v / np.sqrt((v * v).mean() + llama.EPS) * g)

    def rope(a):  # (llama's rope: dims 2 i, 2 i + 1)
        a = f32(a).reshape(-1, 32, 2)
        lo, hi = a[..., 0], a[..., 1]
        return h16(np.stack([lo * c - hi * s, lo * s + hi * c], -1).reshape(-1))

    xn = rms(x, g1)
    q, k, v = (h16(f32(xn) @ w[n].T) for n in ("q", "k", "v"))
    qr = np.concatenate([rope(q[h * 64 : (h + 1) * 64]) for h in range(llama.HEADS)])
    for j in range(llama.KV):
        kc[pos, j] = rope(k[j * 64 : (j + 1) * 64])
        vc[pos, j] = v[j * 64 : (j + 1) * 64]
    att = np.zeros(llama.HEADS * llama.HD, np.float16)
    for h in range(llama.HEADS):
        j = h // (llama.HEADS // llama.KV)
        sc = f32(kc[: pos + 1, j]) @ (f32(qr[h * 64 : (h + 1) * 64]) * 0.125)
        p = np.exp(sc - sc.max())
        att[h * 64 : (h + 1) * 64] = h16(p @ f32(vc[: pos + 1, j]) / p.sum())
    h1 = h16(f32(att) @ w["o"].T + f32(x))
    hn = rms(h1, g2)
    gate, up = f32(hn) @ w["gate"].T, f32(hn) @ w["up"].T
    act = h16(gate / (1 + np.exp(-gate)) * up)
    out = h16(f32(act) @ w["down"].T + f32(h1))
    return dict(xn=xn, q=q, k=k, v=v, attn=att, h1=h1, hn=hn, act=act, out=out), g1, g2, cs


def main(argv=None):
    """Runs layer 0 and prints each stage's error."""
    import thin

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gguf")
    ap.add_argument("--pos", type=int, default=3)
    ap.add_argument("--emulate", action="store_true", help="on the emulator (its checks)")
    a = ap.parse_args(argv)
    ck = llama.Checkpoint(a.gguf)
    pw, bps = ck.layer(0)
    rng = np.random.default_rng(0)
    x = ck.embedding(128000)
    kc = (rng.standard_normal((64, llama.KV, llama.HD)) * 0.5).astype(np.float16)
    vc = (rng.standard_normal((64, llama.KV, llama.HD)) * 0.5).astype(np.float16)
    kcr, vcr = kc.copy(), vc.copy()
    ref, g1, g2, cs = reference(ck, x, kcr, vcr, a.pos)
    h = llama.H
    sizes = dict(xn=h, q=2048, k=512, v=512, attn=h, h1=h, hn=h, act=llama.FFN, out=h)
    buf = {n: np.zeros(sz, np.float16) for n, sz in sizes.items()}
    err = np.zeros(4, np.uint32)
    args = {"x": x, "g1": g1, "g2": g2, "cs": cs, "kc": kc, "vc": vc, "m": 1, "pos": a.pos}
    args |= {"err": err, **buf, **mk.sizes(9)}
    for n, p in pw.items():
        args |= {f"{pl}_{n}": v for pl, v in p.planes.items()} | {f"n_{n}": p.n}
    t0 = time.time()
    kern = mk.check(thin.compile(llama.gen_layer, bps=bps))
    if a.emulate:  # (the checks: races, bounds, waits, hazards; a minute)
        kern.bind(grid=mk.WGS, args=args).emulate()
    else:
        run_numpy(kern, mk.WGS, args)
    how = "emulated" if a.emulate else "ran on the GPU"
    print(f"{how} in {time.time() - t0:.0f} s; waits left {err[0]}")
    print("k cache row", np.abs(f32(kc[a.pos]) - f32(kcr[a.pos])).max())
    print("v cache row", np.abs(f32(vc[a.pos]) - f32(vcr[a.pos])).max())
    for n, r in ref.items():
        got, r = f32(buf[n]), f32(r)
        print(f"{n:5s} rel err {np.abs(got - r).max() / np.abs(r).max():.2e}")


if __name__ == "__main__":
    main()

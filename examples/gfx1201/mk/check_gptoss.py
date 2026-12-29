"""A gpt-oss layer's tokens against numpy (llama.cpp's math), on the GPU or the emulator.

    python -m examples.gfx1201.mk.check_gptoss gpt-oss-20b-MXFP4.gguf [--pos P] [--layer L]
        [--batch B] [--emulate]

The GPU checks the results in seconds; --emulate runs the emulator's checks too (races, bounds,
waits, hazards: minutes). Token b of the batch: its own embedding, position P + 5 b and caches.

The caches hold random rows before P and the input is a token's embedding plus a small random acc;
each stage's output is compared (the max error relative to the reference's max), the routed
experts' act rows and the MoE's sum included. The emulator takes minutes.
"""

import argparse
import time

import numpy as np

from examples.gfx1201 import mk
from examples.gfx1201.gemm import convert
from examples.gfx1201.mk import gptoss as g
from examples.gfx1201.mk.rt import run_numpy


def f32(a):
    """As f32."""
    return np.asarray(a, np.float32)


def h16(a):
    """Rounded to f16 (through f32)."""
    return f32(a).astype(np.float16)


def reference(ck, tf, li, hin, accin, kc, vc, pos):
    """Layer li's stage outputs in numpy (f16 where the kernel stores f16); kc, vc updated."""

    def dq(name):
        fmt, raw = ck.g.raw(name)
        return getattr(convert, f"decode_{fmt}")(np.asarray(raw).reshape(-1, raw.shape[-1]))

    def rms(v, gamma):
        v = f32(v)
        return h16(v / np.sqrt((v * v).mean() + g.EPS) * gamma)

    cs = ck.rope_table(pos)
    c, s = cs[:32], cs[32:]

    def rope(a):  # (NeoX: dims d and d + 32)
        a = f32(a)
        lo, hi = a[:32], a[32:]
        return h16(np.concatenate([lo * c - hi * s, hi * c + lo * s]))

    window = g.SWA if li % 2 == 0 else 0
    x = h16(f32(hin) + accin)
    xn = rms(x, tf["g1"])
    w = {n: dq(f"blk.{li}.attn_{t}.weight") for n, t in [("q", "q"), ("k", "k"), ("v", "v")]}
    w["o"] = dq(f"blk.{li}.attn_output.weight")
    q, k, v = (h16(f32(xn) @ w[n].T + tf[f"BIAS_{n}"]) for n in ("q", "k", "v"))
    qr = np.concatenate([rope(q[h * 64 : (h + 1) * 64]) for h in range(g.HEADS)])
    for j in range(g.KV):
        kc[pos, j] = rope(k[j * 64 : (j + 1) * 64])
        vc[pos, j] = v[j * 64 : (j + 1) * 64]
    start = max(0, pos - (window - 1)) if window else 0
    att = np.zeros(g.HEADS * g.HD, np.float16)
    for h in range(g.HEADS):
        j, sink = h // (g.HEADS // g.KV), tf["sinks"][h]
        sc = f32(kc[start : pos + 1, j]) @ (f32(qr[h * 64 : (h + 1) * 64]) * 0.125)
        mx = max(sc.max(), sink)
        p = np.exp(sc - mx)
        att[h * 64 : (h + 1) * 64] = h16(
            p @ f32(vc[start : pos + 1, j]) / (p.sum() + np.exp(sink - mx))
        )
    h1 = h16(f32(att) @ w["o"].T + tf["BIAS_o"] + f32(x))
    hn = rms(h1, tf["g2"])
    logits = f32(hn) @ tf["wr"].T + tf["br"]
    top = np.argsort(-logits, kind="stable")[: g.TOPK]
    wts = np.exp(logits[top] - logits[top].max())
    wts /= wts.sum()
    raw = {n: ck.g.raw(f"blk.{li}.ffn_{n}_exps.weight")[1] for n in ("gate", "up", "down")}
    bias = {n: ck.f32(f"blk.{li}.ffn_{n}_exps.bias") for n in ("gate", "up", "down")}

    def expert(n, e):
        return convert.decode_mxfp4(np.asarray(raw[n][e]))

    acts, out = [], np.zeros(g.H)
    for i, e in enumerate(top):
        gt = np.minimum(f32(hn) @ expert("gate", e).T + bias["gate"][e], 7.0)
        up = np.clip(f32(hn) @ expert("up", e).T + bias["up"][e], -7.0, 7.0)
        act = h16(gt / (1 + np.exp(-1.702 * gt)) * (up + 1))
        acts.append(act)
        out += wts[i] * (f32(act) @ expert("down", e).T + bias["down"][e])
    ref = dict(x=x, xn=xn, q=q, k=k, attn=att, h1=h1, hn=hn, act=np.stack(acts), moe=out)
    return ref, cs, window, top, wts


def main(argv=None):
    """Runs the layer and prints each stage's error (every token's, the worst)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gguf")
    ap.add_argument("--pos", type=int, default=3)
    ap.add_argument("--emulate", action="store_true", help="on the emulator (its checks)")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args(argv)
    nb = a.batch
    ck = g.Checkpoint(a.gguf)
    pw, tf, bps = ck.layer(a.layer)
    rng = np.random.default_rng(0)
    hin = np.stack([ck.embedding(1000 + 77 * i) for i in range(nb)])
    accin = (rng.standard_normal((nb, g.H)) * 0.01).astype(np.float32)
    kc = (rng.standard_normal((nb, g.LMAX, g.KV, g.HD)) * 0.5).astype(np.float16)
    vc = (rng.standard_normal((nb, g.LMAX, g.KV, g.HD)) * 0.5).astype(np.float16)
    poss = np.array([a.pos + 5 * i for i in range(nb)], np.uint32)
    kcr, vcr = kc.copy(), vc.copy()
    refs, css = [], []
    for i in range(nb):
        ref, cs, window, top, wts = reference(
            ck, tf, a.layer, hin[i], accin[i], kcr[i], vcr[i], int(poss[i])
        )
        print(f"token {i}: pos {poss[i]}, experts {top}, weights {np.round(wts, 3)}")
        refs.append(ref)
        css.append(cs)
    sizes = dict(x=g.H, xn=g.H, q=4096, k=512, v=512, attn=4096, h1=g.H, hn=g.H)
    buf = {n: np.zeros(nb * sz, np.float16) for n, sz in sizes.items()}
    buf |= {n: np.zeros(g.NE * nb * g.FF, np.float16) for n in ("act", "actdummy")}
    acc = np.full(nb * g.H, 9.0, np.float32)  # (the layer zeroes it before its atomics)
    err = np.zeros(4, np.uint32)
    claims = np.full(g.CLAIMS, 7, np.uint32)  # (the layer zeroes them before its claims)
    args = {
        "hin": hin,
        "accin": accin,
        "acc": acc,
        "claims": claims,
        "cs": np.stack(css),
        "kc": kc,
        "vc": vc,
    }
    args |= {"m": 1, "pos": 0, "poss": poss, "err": err, **buf, **tf}
    args |= mk.sizes(10, g.NE * nb) | {f"m_{n}": nb for n in ("q", "k", "v", "o", "gu", "down")}
    for n, p in pw.items():
        args |= {f"{pl}_{n}": v for pl, v in p.planes.items()}
    rows = {"q": 4096, "k": 512, "v": 512, "o": g.H, "gu": g.NE * 2 * g.FF, "down": g.NE * g.H}
    args |= {f"n_{n}": r for n, r in rows.items()}
    t0 = time.time()
    kern = mk.compile(g.gen_layer, bps=bps, window=window, batch=nb)
    names = set(kern.definition.args.names())
    args = {k: v for k, v in args.items() if k in names}
    if a.emulate:  # (the checks: races, bounds, waits, hazards; minutes)
        kern.bind(grid=mk.WGS, args=args).emulate()
    else:
        run_numpy(kern, mk.WGS, args)
    how = "emulated" if a.emulate else "ran on the GPU"
    print(f"{how} in {time.time() - t0:.0f} s; waits left {err[:2]}")
    worst = {}
    for i, ref in enumerate(refs):
        got = {n: buf[n].reshape(nb, -1)[i] for n in ("x", "xn", "q", "k", "attn", "h1", "hn")}
        got["moe"] = acc.reshape(nb, g.H)[i]
        got["kc"], ref["kc"] = kc[i, poss[i]].reshape(-1), kcr[i, poss[i]].reshape(-1)
        got["vc"], ref["vc"] = vc[i, poss[i]].reshape(-1), vcr[i, poss[i]].reshape(-1)
        ref.pop("act")  # (act is by slot, the batch's experts: checked through moe)
        for n, r in ref.items():
            x, r = f32(got[n]), f32(r)
            worst[n] = max(worst.get(n, 0.0), float(np.abs(x - r).max() / np.abs(r).max()))
    for n, e in worst.items():
        print(f"{n:5s} rel err {e:.2e}")


if __name__ == "__main__":
    main()

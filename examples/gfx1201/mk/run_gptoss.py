"""gpt-oss-20b on the GPU: greedy decode of a prompt, the text, then one step's time.

    python -m examples.gfx1201.mk.run_gptoss gpt-oss-20b-MXFP4.gguf [--tokens N] [--prompt IDS]
        [--cache DIR] [--laps]

One mk megakernel a layer (24) and one for the tail; the prompt is fed one token a step through
the decode path. --prompt: token ids, comma-separated (default "The capital of France is", no BOS).
--cache: the layers' packed weights kept there (the experts' conversion takes seconds a layer).
--laps: the step's per-stage times of a few layers (mk.lap_report). Needs torch (ROCm).
"""

import argparse
import dataclasses
import os
import time

import numpy as np

from examples.gfx1201 import mk
from examples.gfx1201.gemm import weight
from examples.gfx1201.mk import gptoss as g
from examples.gfx1201.mk.rt import dev, print_laps, timed, zeros

PROMPT = (976, 9029, 328, 10128, 382)  # "The capital of France is"
LMAX = 512  # the caches' positions
ROWS = {"q": 4096, "k": 512, "v": 512, "o": g.H, "gu": 4 * 2 * g.FF, "down": 4 * g.H}


def load_layer(ck, li, cache):
    """Layer li's (packed weights, tensors, build parameters), through the cache directory."""
    path = cache and os.path.join(cache, f"l{li}.npz")
    if path and os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        meta = z["meta"].item()
        pw = {
            n: weight.PackedWeight(
                **meta["pw"][n], planes={pl: z[f"{n}.{pl}"] for pl in meta["planes"][n]}
            )
            for n in meta["pw"]
        }
        return pw, {k: z[f"t.{k}"] for k in meta["t"]}, meta["bps"]
    pw, t, bps = ck.layer(li)
    if path:
        os.makedirs(cache, exist_ok=True)
        fields = [f.name for f in dataclasses.fields(weight.PackedWeight) if f.name != "planes"]
        meta = {
            "pw": {n: {f: getattr(p, f) for f in fields} for n, p in pw.items()},
            "planes": {n: list(p.planes) for n, p in pw.items()},
            "t": list(t),
            "bps": bps,
        }
        arrays = {f"{n}.{pl}": a for n, p in pw.items() for pl, a in p.planes.items()}
        arrays |= {f"t.{k}": v for k, v in t.items()}
        np.savez(path, meta=np.array(meta, dtype=object), **arrays)
    return pw, t, bps


def main(argv=None):
    """Loads, generates, prints the text and the step's time."""
    import torch

    import thin

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gguf")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--prompt", default=",".join(map(str, PROMPT)))
    ap.add_argument("--cache")
    ap.add_argument("--laps", action="store_true")
    a = ap.parse_args(argv)
    prompt = [int(x) for x in a.prompt.split(",")]
    t0 = time.time()
    ck = g.Checkpoint(a.gguf)
    kernels, layers = {}, []
    for li in range(g.NLAYER):
        pw, t, bps = load_layer(ck, li, a.cache)
        key = (bps, g.SWA if li % 2 == 0 else 0)
        if key not in kernels:
            kern = thin.compile(g.gen_layer, bps=bps, window=key[1], laps=a.laps)
            kernels[key] = mk.check(kern)
        dpw = {n: weight.to(p, dev) for n, p in pw.items()}
        layers.append((dpw, {k: dev(v) for k, v in t.items()}, key))
    hp, hbp = ck.head()
    tail, head = mk.check(thin.compile(g.gen_tail, bp=hbp)), weight.to(hp, dev)
    vgprs = [k.manifest.vgpr for k in kernels.values()]
    gb = torch.cuda.memory_allocated() / 1e9
    print(
        f"setup {time.time() - t0:.0f} s: {len(kernels)} layer kernels, VGPRs {vgprs}, {gb:.1f} GB"
    )

    h1s = [zeros(g.H) for _ in range(g.NLAYER)]
    accs = [zeros(g.H, "float32") for _ in range(g.NLAYER)]
    emb, zero32 = zeros(g.H), zeros(g.H, "float32")
    sizes = dict(x=g.H, xn=g.H, q=4096, k=512, v=512, attn=4096, hn=g.H, act=4 * g.H)
    scratch = {n: zeros(sz) for n, sz in (sizes | {"actdummy": 4 * g.H}).items()}
    caches = [(zeros(LMAX * g.KV * g.HD), zeros(LMAX * g.KV * g.HD)) for _ in range(g.NLAYER)]
    cs, err, logits = zeros(64, "float32"), zeros(4, "int32"), zeros(g.VOCAB, "float32")
    gf = dev(ck.f32("output_norm.weight"))

    def binds(pos):
        out = []
        for li, (pw, t, key) in enumerate(layers):
            args = {
                "hin": emb if li == 0 else h1s[li - 1],
                "accin": zero32 if li == 0 else accs[li - 1],
                "h1": h1s[li],
                "acc": accs[li],
                "cs": cs,
                "err": err,
                "m": 1,
                "m_down": 4,
                "pos": pos,
                "kc": caches[li][0],
                "vc": caches[li][1],
                **scratch,
                **t,
                **mk.sizes(10, g.NE),
            }
            if a.laps:
                args |= mk.lap_decl(g.stages(*key)).sizes(mk.WGS)
            for n, p in pw.items():
                args |= {f"{pl}_{n}": v for pl, v in p.planes.items()} | {f"n_{n}": ROWS[n]}
            kern = kernels[key]
            names = set(kern.definition.args.names())
            out.append(kern.bind(grid=mk.WGS, args={k: v for k, v in args.items() if k in names}))
        targs = {
            "hin": h1s[-1],
            "accin": accs[-1],
            "xn": scratch["xn"],
            "gf": gf,
            "logits": logits,
            "err": err,
            "m": 1,
            "pos": pos,
            "n_lm": g.VOCAB,
            **{f"{pl}_lm": v for pl, v in head.planes.items()},
            **mk.sizes(2),
        }
        out.append(tail.bind(grid=mk.WGS, args=targs))
        return out

    toks = list(prompt)
    t1 = time.time()
    for pos in range(len(prompt) + a.tokens - 1):
        emb.copy_(dev(ck.embedding(toks[pos])))
        cs.copy_(dev(ck.rope_table(pos)))
        for b in binds(pos):
            b.run()
        torch.cuda.synchronize()
        if pos >= len(prompt) - 1:
            toks.append(int(torch.argmax(logits).item()))
    print(f"generated in {time.time() - t1:.1f} s, waits left {err[:2].tolist()}")
    print("text:", ck.detokenize(toks))
    print("ids:", toks[len(prompt) :])
    step = binds(len(toks) - 1)
    us = timed(lambda: [b.run() for b in step])
    print(
        f"decode step (graph): {us:.0f} us = {1e6 / us:.0f} tokens/s; waits left {err[:2].tolist()}"
    )
    if a.laps:
        for b in step:
            b.run()
        torch.cuda.synchronize()
        for li in (0, 1, g.NLAYER - 1):
            st = g.stages(*layers[li][2])
            report = mk.lap_report(mk.lap_decl(st), step[li].owned["laps"], st)
            print_laps(f"layer {li}", *report)


if __name__ == "__main__":
    main()

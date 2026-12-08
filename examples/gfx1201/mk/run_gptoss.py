"""gpt-oss-20b on the GPU: greedy decode of a prompt, the text, then one step's time.

    python -m examples.gfx1201.mk.run_gptoss gpt-oss-20b-MXFP4.gguf [--tokens N] [--prompt IDS]
        [--cache DIR] [--laps]

One mk megakernel a layer (24) and one for the tail; the prompt is fed one token a step through
the decode path. --prompt: token ids, comma-separated, prompts ;-separated (default "The capital
of France is", no BOS); --batch: sequences decoded together (the prompts repeated to fill them).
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
    ap.add_argument("--batch", type=int, default=1, help="sequences decoded together (1 2 4 8)")
    ap.add_argument("--cache")
    ap.add_argument("--laps", action="store_true")
    ap.add_argument(
        "--stats", action="store_true", help="each layer's routed experts, the roofline"
    )
    a = ap.parse_args(argv)
    prompts = [[int(x) for x in pr.split(",")] for pr in a.prompt.split(";")]
    nb = a.batch
    prompts = (prompts * nb)[:nb]  # (fewer prompts than sequences: repeated)
    t0 = time.time()
    ck = g.Checkpoint(a.gguf)
    kernels, layers = {}, []
    for li in range(g.NLAYER):
        pw, t, bps = load_layer(ck, li, a.cache)
        key = (bps, g.SWA if li % 2 == 0 else 0)
        if key not in kernels:
            kern = thin.compile(g.gen_layer, bps=bps, window=key[1], laps=a.laps, batch=nb)
            kernels[key] = mk.check(kern)
        dpw = {n: weight.to(p, dev) for n, p in pw.items()}
        layers.append((dpw, {k: dev(v) for k, v in t.items()}, key))
    hp, hbp = ck.head()
    tail, head = mk.check(thin.compile(g.gen_tail, bp=hbp, batch=nb)), weight.to(hp, dev)
    vgprs = [k.manifest.vgpr for k in kernels.values()]
    gb = torch.cuda.memory_allocated() / 1e9
    print(
        f"setup {time.time() - t0:.0f} s: {len(kernels)} layer kernels, VGPRs {vgprs}, {gb:.1f} GB"
    )

    h1s = [zeros(nb * g.H) for _ in range(g.NLAYER)]
    accs = [zeros(nb * g.H, "float32") for _ in range(g.NLAYER)]
    emb, zero32 = zeros(nb * g.H), zeros(nb * g.H, "float32")
    sizes = dict(x=g.H, xn=g.H, q=4096, k=512, v=512, attn=4096, hn=g.H)
    scratch = {n: zeros(nb * sz) for n, sz in sizes.items()}
    scratch |= {n: zeros(g.NE * nb * g.FF) for n in ("act", "actdummy")}
    row = nb * g.LMAX * g.KV * g.HD
    caches = [(zeros(row), zeros(row)) for _ in range(g.NLAYER)]
    cs, poss = zeros(nb * 64, "float32"), zeros(nb, "int32")
    err, logits = zeros(4, "int32"), zeros(nb * g.VOCAB, "float32")
    gf = dev(ck.f32("output_norm.weight"))
    ms = {f"m_{n}": nb for n in ("q", "k", "v", "o", "gu", "down", "lm")} if nb > 1 else {}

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
                "pos": 0,
                "poss": poss,
                **ms,
                "kc": caches[li][0],
                "vc": caches[li][1],
                **scratch,
                **t,
                **mk.sizes(10, g.NE * nb),
            }
            if a.laps:
                args |= mk.lap_decl(g.stages(*key, nb)).sizes(mk.WGS)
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
            "pos": 0,
            "n_lm": g.VOCAB,
            **ms,
            **{f"{pl}_lm": v for pl, v in head.planes.items()},
            **mk.sizes(2),
        }
        names = set(tail.definition.args.names())
        out.append(tail.bind(grid=mk.WGS, args={k: v for k, v in targs.items() if k in names}))
        return out

    toks = [list(pr) for pr in prompts]
    slots = []  # (a generated step's routed experts, a layer's each)
    steps = max(len(pr) for pr in prompts) + a.tokens - 1
    t1 = time.time()
    for pos in range(steps):  # (sequence i's token at pos: its prompt's, else its last made)
        emb.copy_(dev(np.concatenate([ck.embedding(tk[pos]) for tk in toks])))
        cs.copy_(dev(np.concatenate([ck.rope_table(pos)] * nb)))
        poss.copy_(dev(np.full(nb, pos, np.int32)))
        us_ = []
        for b in binds(pos):
            b.run()
            if a.stats and pos >= max(len(pr) for pr in prompts) - 1:
                torch.cuda.synchronize()
                us_.append(int(err[2]))
        if us_:
            slots.append(us_[: g.NLAYER])
        torch.cuda.synchronize()
        best = logits.view(nb, g.VOCAB).argmax(1).tolist()
        for tk, nxt, pr in zip(toks, best, prompts, strict=True):
            if pos >= len(pr) - 1 and len(tk) == pos + 1:
                tk.append(int(nxt))
    print(f"generated in {time.time() - t1:.1f} s, waits left {err[:2].tolist()}")
    for i, (tk, pr) in enumerate(zip(toks, prompts, strict=True)):
        print(f"text {i}:", repr(ck.detokenize(tk)))
        print(f"ids {i}:", tk[len(pr) :])
    step = binds(steps - 1)
    us = timed(lambda: [b.run() for b in step])
    rate = nb * 1e6 / us
    left = err[:2].tolist()
    if slots:  # (the bytes a step reads: attention, router, the routed experts, the head)

        def nbytes(p):
            return sum(v.numel() * v.element_size() for v in p.planes.values())

        attn = sum(nbytes(pw[n]) for pw, _, _ in layers for n in ("q", "k", "v", "o"))
        expert = sum(nbytes(pw["gu"]) + nbytes(pw["down"]) for pw, _, _ in layers) / g.NLAYER / g.NE
        fixed = attn + nbytes(head) + g.NLAYER * g.NE * g.H * 4
        mean_u = float(np.mean(slots))
        step_b = fixed + mean_u * g.NLAYER * expert
        roof = step_b / 633e9 * 1e6
        print(
            f"routed experts a layer: mean {mean_u:.1f} (min {np.min(slots)}, max {np.max(slots)})"
        )
        pct = roof / us * 100
        print(f"a step reads {step_b / 1e9:.2f} GB: roofline {roof:.0f} us")
        print(f"  = {nb * 1e6 / roof:.0f} tokens/s; measured {pct:.0f}% of it")
    print(f"decode step (graph, batch {nb}): {us:.0f} us = {rate:.0f} tokens/s; waits left {left}")
    if a.laps:
        for b in step:
            b.run()
        torch.cuda.synchronize()
        for li in (0, 1, g.NLAYER - 1):
            st = g.stages(*layers[li][2], nb)
            report = mk.lap_report(mk.lap_decl(st), step[li].owned["laps"], st)
            print_laps(f"layer {li}", *report)


if __name__ == "__main__":
    main()

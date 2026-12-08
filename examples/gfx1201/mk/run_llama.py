"""Llama 3.2 1B on the GPU: greedy decode of a prompt, the text, then one step's time.

    python -m examples.gfx1201.mk.run_llama Llama-3.2-1B-Instruct-Q4_K_M.gguf [--tokens N]
        [--prompt IDS] [--laps]

One mk megakernel a layer (16) and one for the tail; the prompt is fed one token a step through
the decode path. --prompt: token ids, comma-separated (default "<|begin_of_text|>The capital of
France is"). --laps: the step's per-stage times of a few layers. Needs torch (ROCm).
"""

import argparse
import time

import numpy as np

from examples.gfx1201 import mk
from examples.gfx1201.gemm import weight
from examples.gfx1201.mk import llama
from examples.gfx1201.mk.rt import dev, print_laps, timed, zeros

PROMPT = (128000, 791, 6864, 315, 9822, 374)  # "<|begin_of_text|>The capital of France is"
LMAX = 256  # the caches' positions


def main(argv=None):
    """Loads, generates, prints the text and the step's time."""
    import torch

    import thin

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gguf")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--prompt", default=",".join(map(str, PROMPT)))
    ap.add_argument("--laps", action="store_true")
    a = ap.parse_args(argv)
    prompt = [int(x) for x in a.prompt.split(",")]
    t0 = time.time()
    ck = llama.Checkpoint(a.gguf)
    kernels, layers = {}, []
    for li in range(llama.NLAYER):
        pw, bps = ck.layer(li)
        if bps not in kernels:
            kernels[bps] = mk.check(thin.compile(llama.gen_layer, bps=bps, laps=a.laps))
        layers.append(({n: weight.to(p, dev) for n, p in pw.items()}, bps))
    hp, hbp = ck.head()
    tail, head = mk.check(thin.compile(llama.gen_tail, bp=hbp)), weight.to(hp, dev)
    vgprs = [k.manifest.vgpr for k in kernels.values()]
    print(f"setup {time.time() - t0:.0f} s: {len(kernels)} layer kernels, VGPRs {vgprs}")

    h = llama.H
    xs = [zeros(h) for _ in range(llama.NLAYER + 1)]  # (layer li: x = xs[li], out = xs[li + 1])
    sizes = dict(xn=h, q=2048, k=512, v=512, attn=h, h1=h, hn=h, act=llama.FFN)
    scratch = {n: zeros(sz) for n, sz in sizes.items()}
    row = LMAX * llama.KV * llama.HD
    caches = [(zeros(row), zeros(row)) for _ in range(llama.NLAYER)]

    def gamma(name):
        return dev(ck.tensor(name).astype(np.float32))

    gammas = [
        (gamma(f"blk.{li}.attn_norm.weight"), gamma(f"blk.{li}.ffn_norm.weight"))
        for li in range(llama.NLAYER)
    ]
    cs, err, logits = zeros(64, "float32"), zeros(4, "int32"), zeros(llama.VOCAB)
    gf = gamma("output_norm.weight")

    def planes(name, p):
        return {f"{pl}_{name}": v for pl, v in p.planes.items()} | {f"n_{name}": p.n}

    def binds(pos):
        out = []
        for li, (pw, bps) in enumerate(layers):
            args = {
                "x": xs[li],
                "out": xs[li + 1],
                "g1": gammas[li][0],
                "g2": gammas[li][1],
                "cs": cs,
                "err": err,
                "m": 1,
                "pos": pos,
                "kc": caches[li][0],
                "vc": caches[li][1],
                **scratch,
                **mk.sizes(9),
            }
            if a.laps:
                args |= mk.lap_decl(llama.stages(bps)).sizes(mk.WGS)
            for n, p in pw.items():
                args |= planes(n, p)
            out.append(kernels[bps].bind(grid=mk.WGS, args=args))
        targs = {"x": xs[-1], "xn": scratch["xn"], "gf": gf, "logits": logits, "err": err}
        targs |= {"m": 1, "pos": pos, **planes("lm", head), **mk.sizes(2)}
        out.append(tail.bind(grid=mk.WGS, args=targs))
        return out

    toks = list(prompt)
    t1 = time.time()
    for pos in range(len(prompt) + a.tokens - 1):
        xs[0].copy_(dev(ck.embedding(toks[pos])))
        cs.copy_(dev(ck.rope_table(pos)))
        for b in binds(pos):
            b.run()
        torch.cuda.synchronize()
        if pos >= len(prompt) - 1:
            toks.append(int(torch.argmax(logits.float()).item()))
    print(f"generated in {time.time() - t1:.1f} s, waits left {int(err[0])}")
    print("text:", ck.detokenize(toks[1:]))
    step = binds(len(toks) - 1)
    us = timed(lambda: [b.run() for b in step], reps=50)
    print(f"decode step (graph): {us:.0f} us = {1e6 / us:.0f} tokens/s; waits left {int(err[0])}")
    if a.laps:
        for b in step:
            b.run()
        torch.cuda.synchronize()
        for li in (0, llama.NLAYER - 1):
            st = llama.stages(layers[li][1])
            report = mk.lap_report(mk.lap_decl(st), step[li].owned["laps"], st)
            print_laps(f"layer {li}", *report)


if __name__ == "__main__":
    main()

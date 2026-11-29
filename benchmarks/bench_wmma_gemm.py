"""example.wmma_gemm (D = A·Bᵀ, f16 or bf16) on a gfx1201 GPU: correctness, then time.

Correctness: every shape of ``CHECK`` (partial M, several tiles, the smaller tiles) against a
torch f32 reference on the GPU, the error relative to |want| + 1 below 2e-2 (bf16: 3e-2), and
``thin.check`` of the op on the GPU. Time: nacre's protocol, the best of 5 runs of 20 launches
(``Bound.time``, HIP events), in TFLOPS, beside nacre's figures for the same kernel on an
RX 9070 XT (examples/gfx1201/wmma_gemm.py there).

    python benchmarks/bench_wmma_gemm.py [--half f16|bf16] [--runs 5] [--iters 20] [--json out.json]
"""

from __future__ import annotations

import argparse
import json

import torch

import thin
from examples.wmma_gemm_op import Gemm, build_wmma_gemm

NACRE_TFLOPS = {  # nacre's best of 5 runs of 20 launches, f16, default tile
    (4096, 4096, 4096): 147,
    (8192, 8192, 8192): 126,
    (2048, 2048, 2048): 140,
    (4096, 4096, 8192): 131,
    (8192, 4096, 14336): 126,
    (8192, 14336, 4096): 128,
    (16384, 16384, 4096): 127,
}
CHECK = [  # (m, n, k, tile or None)
    (1, 256, 128, None),
    (1000, 512, 512, None),
    (4097, 4096, 4096, None),
    (3000, 1024, 2048, (128, 1, 2)),
    (777, 768, 1024, (64, 2, 1)),
]


def _codes(x: torch.Tensor, half: str) -> torch.Tensor:
    return x.to(torch.float16 if half == "f16" else torch.bfloat16).view(torch.int16)


def _values(c: torch.Tensor, half: str) -> torch.Tensor:
    return c.view(torch.float16 if half == "f16" else torch.bfloat16).float()


def _bound(m, n, k, half, tile=None, seed=0):
    kern = thin.compile(build_wmma_gemm, half=half, **({"tile": tile} if tile else {}))
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = _codes(torch.randn((m, k), device="cuda", generator=g), half)
    bt = _codes(torch.randn((n, k), device="cuda", generator=g), half)
    d = torch.full((m, n), 0x7E00, dtype=torch.int16, device="cuda")  # NaN where unstored
    return kern(A=a, B=bt, D=d, m=m, n=n, k=k), a, bt, d


def check(half: str) -> list[str]:
    """Run every CHECK shape and thin.check on the GPU; the failures."""
    bad = []
    for m, n, k, tile in CHECK:
        bound, a, bt, d = _bound(m, n, k, half, tile)
        bound.run()
        torch.cuda.synchronize()
        want = _values(a, half) @ _values(bt, half).T
        err = ((_values(d, half) - want).abs() / (want.abs() + 1)).max().item()
        ok = err < (2e-2 if half == "f16" else 3e-2)
        verdict = "ok" if ok else "FAIL"
        print(f"check {m}x{n}x{k} tile={tile or 'default'}: max rel err {err:.3g} {verdict}")
        if not ok:
            bad.append(f"{m}x{n}x{k}")
    fails = thin.check(
        Gemm(m=300, n=512, k=256, half=half), impl="tiled", device="gpu", seeds=(0, 1)
    )
    print(f"thin.check(example.wmma_gemm 300x512x256, device='gpu'): {len(fails)} failures")
    return bad + [str(f) for f in fails]


def time_shapes(half: str, runs: int, iters: int) -> list[dict]:
    """Time nacre's shapes: the best of `runs` means of `iters` launches."""
    rows = []
    for (m, n, k), ref in NACRE_TFLOPS.items():
        bound, *_ = _bound(m, n, k, half)
        us = min(bound.time(iters=iters) for _ in range(runs))
        tf = 2 * m * n * k / us / 1e6
        rows.append({"m": m, "n": n, "k": k, "us": us, "tflops": tf, "nacre_tflops": ref})
        print(f"{m:6} {n:6} {k:6}  {us:10.1f} us  {tf:6.1f} TFLOPS  (nacre {ref})")
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    """Check, then time."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--half", choices=("f16", "bf16"), default="f16")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--json")
    a = p.parse_args()
    bad = check(a.half)
    print("     M      N      K        time      rate")
    rows = time_shapes(a.half, a.runs, a.iters)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"half": a.half, "check_failures": bad, "rows": rows}, f, indent=1)
    if bad:
        raise SystemExit(f"FAIL: {bad}")


if __name__ == "__main__":
    main()

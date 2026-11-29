"""example.wmma_gemm (D = A·Bᵀ, f16 or bf16) on a gfx1201 GPU: correctness, then time.

Correctness: every shape of ``CHECK`` (partial M, several tiles, the smaller tiles) against a
torch f32 reference on the GPU, the error relative to |want| + 1 below 2e-2 (bf16: 3e-2), and
``thin.check`` of the op on the GPU. Time: nacre's protocol, the best of 5 runs of 20 launches
(``Bound.time``, HIP events), in TFLOPS, beside nacre's figures for the same kernel on an
RX 9070 XT (examples/gfx1201/wmma_gemm.py there).

Measured on an RX 9070 XT (f16, default tile, best of 5 runs of 20 launches; nacre's figures are
from another session):

    shapes in nacre's order, no cooldown     cool chip (--cooldown 30)
    M      N      K       TFLOPS (nacre)      TFLOPS  launch
    4096   4096   4096    146.5  (147)        147.2   -
    8192   8192   8192    126.6  (126)
    2048   2048   2048    123.7  (140)        132.5   14.4 us (129.6 us a launch)
    4096   4096   8192    125.6  (131)        139.7
    8192   4096   14336   126.0  (126)
    8192   14336  4096    127.7  (128)
    16384  16384  4096    126.8  (127)

The smaller shapes measured after the large ones ran on a chip at its power limit. The host's
launch cost (14 us) is far below the kernel's time. Correctness: every CHECK shape within 7.2e-4
relative error, and thin.check on the GPU with 0 failures.

    python benchmarks/bench_wmma_gemm.py [--half f16|bf16] [--runs 5] [--iters 20] [--json out.json]
        [--shapes 2048,2048,2048 4096,4096,8192 ...] [--cooldown S] [--no-check]

``--cooldown`` idles S seconds before each shape: the chip settles to its power limit within a
few hundred launches, and nacre's figures for the smaller shapes are a cool chip's. Each row also
reports the CPU time of a launch (``launch_us``: the host's cost of ``Bound.run``, measured without
waiting for the GPU). Where it nears the kernel's time, the timed loop is bound by the host.
"""

from __future__ import annotations

import argparse
import json
import time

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


def launch_us(bound, n: int = 50) -> float:
    """The host's microseconds per launch: n launches enqueued back to back, on the CPU's clock."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        bound.run()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6


def time_shapes(half: str, runs: int, iters: int, shapes, cooldown: float) -> list[dict]:
    """Time the shapes: the best of `runs` means of `iters` launches."""
    rows = []
    for m, n, k in shapes:
        ref = NACRE_TFLOPS.get((m, n, k))
        if cooldown:
            time.sleep(cooldown)
        bound, *_ = _bound(m, n, k, half)
        us = min(bound.time(iters=iters) for _ in range(runs))
        host = launch_us(bound)
        tf = 2 * m * n * k / us / 1e6
        rows.append(
            {"m": m, "n": n, "k": k, "us": us, "tflops": tf, "launch_us": host, "nacre_tflops": ref}
        )
        print(
            f"{m:6} {n:6} {k:6}  {us:10.1f} us  {tf:6.1f} TFLOPS"
            f"  launch {host:6.1f} us  (nacre {ref})"
        )
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    """Check, then time."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--half", choices=("f16", "bf16"), default="f16")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--json")
    p.add_argument("--shapes", nargs="*", help="M,N,K each (default: nacre's seven, in its order)")
    p.add_argument("--cooldown", type=float, default=0.0, help="seconds idle before each shape")
    p.add_argument("--no-check", action="store_true")
    a = p.parse_args()
    shapes = (
        [tuple(int(x) for x in sh.split(",")) for sh in a.shapes]
        if a.shapes
        else list(NACRE_TFLOPS)
    )
    bad = [] if a.no_check else check(a.half)
    print("     M      N      K        time      rate")
    rows = time_shapes(a.half, a.runs, a.iters, shapes, a.cooldown)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"half": a.half, "check_failures": bad, "rows": rows}, f, indent=1)
    if bad:
        raise SystemExit(f"FAIL: {bad}")


if __name__ == "__main__":
    main()

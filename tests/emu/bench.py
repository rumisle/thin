"""The table of goals of ``docs/emu.md``: time and memory of the old emulator and the new one.

    uv run python -m tests.emu.bench [old] [new]

The kernels are the old repository's, as its compiler made them. Each launch has a process of its
own, so its memory is what that one added, the copies of the buffers aside; the time is the best of
its runs, from the bytes of the code object to the results. The old one leaves out its checks for
global races and hazards, as ``Bound.emulate()`` does; the new one has no such choice.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from tests.emu.emulators import HAS_NEW, Emulator, Launch

KERNELS = Path(__file__).resolve().parents[1] / "data/emu/bench"


def vadd(n: int) -> Launch:
    """``z = x + y``, of ``n`` f32."""
    x, y = np.random.default_rng(0).random((2, n), np.float32)
    image = (KERNELS / "vadd.co").read_bytes()
    return Launch(image, [x, y, np.zeros_like(x), np.uint32(n)], -(-n // 256), 256, trusted=True)


def gemm(kind: str, n: int = 1024, k: int = 1024, m: int = 128) -> Launch:
    """One of ``k`` by ``n`` weights and ``m`` rows, of f16 or i8."""
    rng = np.random.default_rng(0)
    numbers = [np.uint32(x) for x in (m, n, k)]
    out = np.zeros((m, n), np.uint16)
    if kind == "f16":
        a, b = (rng.standard_normal(s).astype(np.float16) for s in ((m, k), n * k))
        given = [a, b, out, *numbers]
    else:
        a, b = (rng.integers(-127, 128, s).astype(np.int8) for s in ((m, k), n * k))
        given = [a, b, out, *(rng.random(s, np.float32) for s in (m, n)), *numbers]
    return Launch((KERNELS / f"gemm_{kind}.co").read_bytes(), given, 16, 256, trusted=True)


# What runs, its goal in milliseconds, and how often to run it.
ROWS = {
    "vadd, 2^21 elements": (vadd(1 << 21), 9, 5),
    "f16 GEMM, N 1024 K 1024 M 128": (gemm("f16"), 31, 3),
    "i8 GEMM, the same": (gemm("i8"), 25, 3),
    "vadd, one workgroup": (vadd(256), 1, 50),
}


def measure(name: str, launch: Launch, times: int):
    """The best time, the most memory added, and what was computed."""
    with Emulator(name) as emulator:
        first = emulator.launch(launch)
        runs = [first, *(emulator.launch(launch) for _ in range(times - 1))]
    if first.refused or first.findings:
        raise RuntimeError(f"{name}: {first.refused or first.findings}")
    return min(r.seconds for r in runs) * 1e3, first.added, first.memory


def main() -> None:
    """Prints it."""
    names = sys.argv[1:] or ["old", *["new"] * HAS_NEW]
    head = [f"{n} ms" for n in names] + [f"{n} MB" for n in names] + ["buffers MB", "goal ms"]
    print(f"{'':30}", *(f"{h:>11}" for h in head))
    for title, (launch, goal, times) in ROWS.items():
        done = [measure(name, launch, times) for name in names]
        if any(
            not np.array_equal(a, b) for d in done for a, b in zip(d[2], done[0][2], strict=True)
        ):
            title += " (differ!)"
        size = sum(a.nbytes for a in launch.args)
        cells = [f"{d[0]:.2f}" for d in done] + [f"{d[1] / 1e6:.1f}" for d in done]
        print(f"{title:30}", *(f"{c:>11}" for c in [*cells, f"{size / 1e6:.1f}", goal]), flush=True)


if __name__ == "__main__":
    main()

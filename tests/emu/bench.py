"""Time and memory of the emulator, and the goals.

    uv run python -m tests.emu.bench

Each launch has a process of its own, so its memory is what that one added, the copies of the
buffers aside; the time is the best of its runs, from the bytes of the code object to the results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.emu.emulators import Emulator, Launch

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


def measure(launch: Launch, times: int) -> tuple[float, int]:
    """The best time in milliseconds, and the most memory added."""
    with Emulator() as emulator:
        runs = [emulator.launch(launch) for _ in range(times)]
    if runs[0].refused or runs[0].findings:
        raise RuntimeError(runs[0].refused or runs[0].findings)
    return min(r.seconds for r in runs) * 1e3, runs[0].added


def main() -> None:
    """Prints it."""
    print(f"{'':30}", *(f"{h:>11}" for h in ("ms", "goal ms", "MB", "buffers MB")))
    for title, (launch, goal, times) in ROWS.items():
        ms, added = measure(launch, times)
        size = sum(a.nbytes for a in launch.args)
        cells = f"{ms:.2f}", goal, f"{added / 1e6:.1f}", f"{size / 1e6:.1f}"
        print(f"{title:30}", *(f"{c:>11}" for c in cells), flush=True)


if __name__ == "__main__":
    main()

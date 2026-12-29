"""Saves the launches of the old thin's GEMMs, for `cargo bench --bench launch -- DIRECTORY..`: the
code object, the arguments, and each array before and after the old emulator ran it.

    cd ~/work/thin-public && .venv/bin/python .../tests/launches.py WHERE
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import thin.runtime.bound as bound
from examples.gfx1201.gemm import api, weight
from examples.gfx1201.gemm.formats import layout

import thin

emulate = bound.emulate


def saving(at: Path):
    """An `emulate` that saves each launch in a directory of its own."""

    def run(b, *args, **kwargs):
        kernel = b.kernel
        to = at / kernel.manifest.symbol
        to.mkdir(parents=True, exist_ok=True)
        arrays = [name for name, says in kernel.args.items() if says["kind"] == "ptr"]
        marks = {name: (0x1111 + n) << 40 for n, name in enumerate(arrays)}
        block = b.kernarg(marks.get)
        (to / "kernel.o").write_bytes(kernel.co)
        lines = [f"groups {' '.join(map(str, b.grid))}", f"lanes {kernel.manifest.wgsize} 1 1"]
        lines.append(f"block {block.hex()}")
        for name in arrays:
            lines.append(f"array {name} {block.index(marks[name].to_bytes(8, 'little'))}")
            (to / f"{name}.in").write_bytes(bound.host_bytes(b.args[name]))
        (to / "call.txt").write_text("\n".join(lines) + "\n")
        out = emulate(b, *args, **kwargs)
        for name in arrays:
            (to / f"{name}.out").write_bytes(bound.host_bytes(b.args[name]))
        return out

    return run


def gemm(n: int, k: int, m: int, dtype: str) -> None:
    """Multiplies M x K inputs and N x K weights."""
    rng = np.random.default_rng(0)
    x = layout.codes(rng.standard_normal((m, k)), "f16")
    if dtype == "i8":
        weights = rng.integers(-127, 128, (n, k)).astype(np.int8).view(np.uint8)
        scales = (rng.random(n) * 0.01 + 0.005).astype(np.float32)
        packed = weight.pack({"B": weights, "SB": scales, "dtype": "i8"}, n)
    else:
        weights = layout.codes(rng.standard_normal((n, k)) * 0.05, "f16")
        packed = weight.pack({"B": weights, "dtype": "f16"}, n, half="f16")
    api.linear(x, packed, half="f16")


if __name__ == "__main__":
    thin.use_store(None)
    bound.emulate = saving(Path(sys.argv[1]))
    gemm(1024, 1024, 128, "f16")
    gemm(1024, 1024, 128, "i8")
    gemm(64, 64, 32, "f16")

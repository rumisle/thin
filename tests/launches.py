"""Saves launches of the old thin's kernels, and what its emulator made of them in what time, for
`cargo bench --bench launch -- DIRECTORY..`: the code object, the arguments, and each array before
and after.

    cd ~/work/thin-public && .venv/bin/python .../tests/launches.py WHERE gemm
    cd ~/work/thin-public && .venv/bin/python .../tests/launches.py WHERE llama
    cd ~/work/thin-public && .venv/bin/python .../tests/launches.py WHERE tests PYTEST'S..
    cd ~/work/aoc-in-thin && .venv/bin/python .../tests/launches.py WHERE days
"""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

from thin.runtime import emulated

import thin


def peak() -> int:
    """The most memory this process had, in KB."""
    lines = Path("/proc/self/status").read_text().splitlines()
    return next(int(x.split()[1]) for x in lines if x.startswith("VmHWM"))


def save(where: Path) -> None:
    """Has the old emulator's launches saved from here on, each in a directory of its own."""
    run, load = emulated.Emulator.run, emulated.EmulatedDevice.load
    images = {}

    def loading(self, image, code_object, *more):
        got = load(self, image, code_object, *more)
        images[id(got[0])] = got[0], bytes(image), code_object.symbol
        return got

    def running(self, launches, *more, **options):
        if len(launches) != 1:
            return run(self, launches, *more, **options)
        (_, _, (spec, _, block), grid, kernarg, *_) = launches[0]
        _, image, symbol = images[id(spec)]
        for _, k, data in self.staged:
            self.write(k, 0, data)
        buffers = [b for b in self.buffers if b.size]
        found = [
            (at, k, int(address) - b.base)
            for at in range(0, len(kernarg) - 7, 4)
            for address in [int.from_bytes(kernarg[at : at + 8], "little")]
            for k, b in enumerate(buffers)
            if b.base <= address < b.base + b.size
        ]
        before = [b.data for b in buffers]
        Path("/proc/self/clear_refs").write_text("5")
        memory, start = peak(), time.perf_counter()
        try:
            return run(self, launches, *more, **options)
        finally:
            took, memory = time.perf_counter() - start, peak() - memory
            count = sum(1 for _ in where.glob(f"{symbol}*"))
            to = where / f"{symbol}{f'-{count + 1}' if count else ''}"
            to.mkdir(parents=True)
            (to / "kernel.o").write_bytes(image)
            lines = [f"groups {' '.join(map(str, grid))}", f"lanes {block[0]} {block[1]} 1"]
            lines += [f"block {kernarg.hex()}", f"old {took * 1e3:.3f} {memory / 1024:.1f}"]
            for k, (b, data) in enumerate(zip(buffers, before, strict=True)):
                lines.append(f"array {k} {len(data)}")
                (to / f"{k}.in").write_bytes(data)
                (to / f"{k}.out").write_bytes(b.data)
            lines += [f"address {at} {k} {offset}" for at, k, offset in found]
            (to / "call.txt").write_text("\n".join(lines) + "\n")
            print(lines[0], symbol, f"{took * 1e3:.1f} ms", file=sys.stderr, flush=True)

    emulated.Emulator.run, emulated.EmulatedDevice.load = running, loading


def gemm(n: int, k: int, m: int, dtype: str) -> None:
    """Multiplies M x K inputs and N x K weights."""
    from examples.gfx1201.gemm import api, weight
    from examples.gfx1201.gemm.formats import layout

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


def llama() -> None:
    """A layer of Llama 3.2 1B at its real shapes, with weights made up."""
    from examples.gfx1201 import mk
    from examples.gfx1201.mk import llama

    rng = np.random.default_rng(0)
    rows = {"ffn_gate": llama.FFN, "ffn_up": llama.FFN, "attn_k": 512, "attn_v": 512}

    class Checkpoint(llama.Checkpoint):
        def __init__(self):
            pass

        def tensor(self, name):
            kind = name.split(".")[2]
            k = llama.FFN if kind == "ffn_down" else llama.H
            fmt, size, scale = (
                ("q4_k", 144, 0) if kind not in ("ffn_down", "attn_v") else ("q6_k", 210, 208)
            )
            raw = rng.integers(0, 256, (rows.get(kind, llama.H), k // 256, size), np.uint8)
            for at in range(scale, scale + 4, 2)[: 1 if scale else 2]:
                raw[..., at : at + 2] = np.frombuffer(np.float16(1e-4).tobytes(), np.uint8)
            return fmt, raw.reshape(len(raw), -1)

    packed, bps = Checkpoint().layer(0)
    sizes = {n: llama.H for n in ("xn", "q", "attn", "h1", "hn", "out")}
    args = {
        n: np.zeros(s, np.float16)
        for n, s in (sizes | {"k": 512, "v": 512, "act": llama.FFN}).items()
    }
    args |= {n: np.ones(llama.H, np.float32) for n in ("g1", "g2")}
    for cache in ("kc", "vc"):
        args[cache] = (rng.standard_normal((64, llama.KV, llama.HD)) * 0.5).astype(np.float16)
    angle = np.arange(32) / 32
    args |= {"x": rng.standard_normal(llama.H).astype(np.float16), "m": 1, "pos": 3}
    args |= {"cs": np.concatenate([np.cos(angle), np.sin(angle)]).astype(np.float32)}
    args |= {"err": np.zeros(4, np.uint32), **mk.sizes(9)}
    for n, p in packed.items():
        args |= {f"{plane}_{n}": v for plane, v in p.planes.items()} | {f"n_{n}": p.n}
    mk.compile(llama.gen_layer, bps=bps).bind(grid=mk.WGS, args=args).emulate()


def days() -> None:
    """The parts of Advent of Code, on their own inputs."""
    for file in sorted(Path().glob("day*/part*.py")):
        spec = importlib.util.spec_from_file_location(f"{file.parent.name}_{file.stem}", file)
        part = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(part)
        part.solve(Path(f"inputs/{file.parent.name[3:]}.txt").read_bytes())


if __name__ == "__main__":
    where, what, *more = sys.argv[1:]
    thin.use_store(None)
    save(Path(where))
    if what == "gemm":
        gemm(1024, 1024, 128, "f16")
        gemm(1024, 1024, 128, "i8")
        gemm(64, 64, 32, "f16")
    elif what == "tests":
        import pytest

        pytest.main(["-q", "-p", "no:cacheprovider", *more])
    else:
        {"llama": llama, "days": days}[what]()

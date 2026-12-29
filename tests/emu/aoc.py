"""The kernels of aoc-in-thin, which solve Advent of Code, as the old emulator ran them: loops,
queues in the LDS, hash tables, workgroups that hand work to each other.

    PYTHONPATH=. $AOC/.venv/bin/python -m tests.emu.aoc      # records them anew

The puzzles' inputs are not ours to put here, so the launches are in ``~/.cache/thin-next/aoc``, and
`kernels` runs those there are.
"""

from __future__ import annotations

import importlib.util
import os
import pickle
import sys
from pathlib import Path

import numpy as np

AOC = Path(os.environ.get("AOC", Path.home() / "work/aoc-in-thin"))
KEPT = Path.home() / ".cache/thin-next/aoc"
SLOW = ("aoc 10.2",)
"""Those that take seconds."""
WRONG = {"aoc 07.2": "stale-read", "aoc 10.2": "global-race"}
"""07.2 loads a row that another wave wrote before the barrier with no scope: from a WGP's other half
its cache may hold the old one. 10.2 reads an entry of 16 bytes while it is stored, and takes it to be
whole when its last dword is there: AMD promises that of 8."""


def kept(slow: bool = True) -> list[tuple]:
    """Each launch's name, itself, and what its arrays held after it by the arguments' places."""
    all_ = [pickle.loads(path.read_bytes()) for path in sorted(KEPT.glob("*.pickle"))]
    return [x for x in all_ if slow or not x[0].startswith(SLOW)]


def _launch(bound):
    """A call of the old runtime as a launch, and which of its arguments are the caller's arrays."""
    from tests.emu.emulators import Launch
    from thin.runtime.args import magic

    args, ours = [], []
    for name, about in bound.kernel.args.items():
        value = bound.args[name]
        if about["kind"] == "ptr" and about["owned"]:
            # (What it keeps starts as zeros, and of the rest it must not ask.)
            fill = 0 if about["owned"] == "kept" else 0xFF
            args.append(np.full(value, fill, np.uint8))
        elif about["kind"] == "ptr":
            ours.append(len(args))
            args.append(np.ascontiguousarray(value).copy())
        elif about.get("divisor"):
            args += [np.uint32(x) for x in (value, *magic(value))]
        else:
            args.append(
                np.dtype(about["kind"].replace("u", "uint").replace("i3", "int3")).type(value)
            )
    size = bound.kernel.manifest.wgsize
    return Launch(bound.kernel.co, args, tuple(bound.grid), size), ours


def record() -> None:
    """Solves every part, and keeps its launches."""
    from thin.runtime.bound import Bound

    sys.path.insert(0, str(AOC))
    KEPT.mkdir(parents=True, exist_ok=True)
    run, name, count = Bound.emulate, "", 0

    def emulate(self, *args, **more):
        nonlocal count
        launch, ours = _launch(self)
        done = run(self, *args, **more)
        names = [n for n, a in self.kernel.args.items() if a["kind"] == "ptr" and not a["owned"]]
        gave = {k: np.ascontiguousarray(done[n]).copy() for k, n in zip(ours, names, strict=True)}
        full = f"{name}.{count}" if count else name
        (KEPT / f"{full}.pickle").write_bytes(pickle.dumps((full, launch, gave)))
        count += 1
        return done

    Bound.emulate = emulate
    for day in range(1, 11):
        for part in (1, 2):
            path = AOC / f"day{day:02}/part{part}.py"
            spec = importlib.util.spec_from_file_location(f"day{day:02}_part{part}", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            name, count = f"aoc {day:02}.{part}", 0
            answer = module.solve((AOC / f"inputs/{day:02}.txt").read_bytes())
            print(name, answer, f"{count} launches", flush=True)


if __name__ == "__main__":
    record()

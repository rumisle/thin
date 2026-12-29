"""Keeps the launches of the old repository's kernels, compiled by this core, for `test_same.py`:
the GEMMs, the layer kernels and all that its tests run, and the parts of aoc-in-thin.

    uv run python -m tests.hw.record

They are in ``~/.cache/thin-next/hw``, which ``tools/gpu.sh`` copies along. (Until `kernel.py` runs
the old examples, and the chip's machine makes them itself.)
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
KEPT = Path.home() / ".cache/thin-next/hw"
MOST = 1 << 26
"""Bytes of a launch's arrays: what has more is left out."""


def kept() -> dict:
    """Every launch there is, by name."""
    from tests.emu.emulators import Launch

    return {p.stem: Launch(*pickle.loads(p.read_bytes())) for p in sorted(KEPT.glob("*.pickle"))}


def _launch(run, kernel, block, grid, group) -> tuple | None:
    """What `Launch` takes, of one of the old runtime: its addresses become arrays."""
    from thin.runtime import emulated

    image = next(key[0] for key, k in emulated._SPECS.items() if k is kernel)
    if run.target != "gfx1201" or sum(b.data.nbytes for b in run.buffers) > MOST:
        return None
    args, at = [], 0
    while at < len(block):
        address = int.from_bytes(block[at : at + 8], "little") if at % 8 == 0 else 0
        b = next((b for b in run.buffers if b.base <= address < b.base + b.data.nbytes), None)
        if b and b.base != address:
            return None
        args.append(b.data.copy() if b else np.frombuffer(block[at : at + 4], np.uint32)[0])
        at += 8 if b else 4
    return image, args, tuple(grid), tuple(group), kernel.name


@pytest.hookimpl(trylast=True)
def pytest_configure() -> None:
    """From here on what the old runtime launches is kept, once each, if it runs clean."""
    from thin.runtime import emulated

    run = emulated.Emulator.run

    def running(self, launches, *more, **options):
        one = None
        if len(launches) == 1:
            _, _, (kernel, _, group), grid, block, *_ = launches[0]
            for k, data in self.staged:
                self.write(k, 0, data)
            one = _launch(self, kernel, block, grid, group)
        run(self, launches, *more, **options)
        if one:
            image, args, grid, _, name = one
            what = [image, grid, *(a.tobytes()[:4096] for a in args)]
            name = f"{name}-{hashlib.sha1(repr(what).encode()).hexdigest()[:8]}"
            (KEPT / f"{name}.pickle").write_bytes(pickle.dumps(one))

    emulated.Emulator.run = running


def solve() -> None:
    """Runs every part of Advent of Code, two GEMMs and a layer of Llama."""
    from tests import old
    from tests.emu.aoc import AOC

    old.install()
    pytest_configure()
    from tests import launches

    launches.gemm(1024, 1024, 128, "f16")
    launches.gemm(1024, 1024, 128, "i8")
    sys.path.insert(0, str(AOC))
    for path in sorted(AOC.glob("day*/part*.py")):
        spec = importlib.util.spec_from_file_location(f"{path.parent.name}_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            answer = module.solve((AOC / f"inputs/{path.parent.name[3:]}.txt").read_bytes())
        except Exception as e:
            answer = f"{type(e).__name__}: {str(e)[:300]}"
        print(path.parent.name, path.stem, answer, flush=True)
    launches.llama()


def main() -> None:
    """Records them anew."""
    KEPT.mkdir(parents=True, exist_ok=True)
    for path in KEPT.glob("*.pickle"):
        path.unlink()
    # (`tests` is the old repository's there.)
    env = os.environ | {"PYTHONPATH": str(Path(__file__).parent)}
    suite = [sys.executable, ROOT / "tests/old_suite.py", "-p", "record"]
    subprocess.call([*suite, *sys.argv[1:]], env=env)
    subprocess.call([sys.executable, "-c", "from tests.hw.record import solve; solve()"], cwd=ROOT)


if __name__ == "__main__":
    main()

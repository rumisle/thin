"""Random programs of ``tests/fuzz.py`` on the two emulators: the memory at the end compared.

    uv run python -m tests.emu.programs [seconds] [first seed] [processes]

Each program is compiled by this repository's compiler. It is right by construction, so a finding of
either emulator is as wrong as another word.
"""

from __future__ import annotations

import collections
import concurrent.futures
import itertools
import sys
import time

import numpy as np

from tests import fuzz, old
from tests.emu.emulators import HAS_NEW, Emulator, Launch, Run


def launch(seed: int) -> tuple[str, Launch | None]:
    """The program of a seed, compiled; none that the compiler refuses."""
    from thin.runtime.args import pack

    target = fuzz.TARGETS[seed % 3]
    code = fuzz.text(fuzz.Program(seed, target).body)
    try:
        args, _, image = fuzz.build(target, code)
    except Exception:
        return code, None
    blob = pack([args[n] for n in args.names()], args.size, fuzz.GIVEN, lambda name: 0)
    x, out = fuzz.buffers()
    return code, Launch(image, [x, out, *np.frombuffer(blob[16:], np.uint32)], 2, 128)


def said(run: Run) -> str:
    """Why a run is of no use, or nothing."""
    if run.refused:
        return f"refused: {run.refused.text}"
    return "; ".join(f"{f.code}: {f.text}" for f in run.findings)


def judge(runs: list[Run]) -> str:
    """What the emulators do not agree on, or both say is wrong."""
    said_ = [said(r) for r in runs]
    if any(said_):
        return "; ".join(f"{n} says {s}" for n, s in zip(("old", "new"), said_, strict=False) if s)
    a, b = (r.memory[1] for r in (runs[0], runs[-1]))
    wrong = np.flatnonzero(a != b)
    if not wrong.size:
        return ""
    k = wrong[0]
    return f"{wrong.size} words differ, the first {k}: old {a[k]:#x}, new {b[k]:#x}"


def main(seconds: float = 30, first: int = 0, processes: int = 4) -> int:
    """Compares programs for so long, and prints the ones that are not alike."""
    old.install()
    seeds, end, counts = itertools.count(first), time.time() + seconds, collections.Counter()

    def work(_):
        with Emulator("old", threads=1) as a, Emulator("new", threads=1) as b:
            emulators = [a, b] if HAS_NEW else [a]
            while time.time() < end:
                seed = next(seeds)
                code, one = launch(seed)
                if not one:
                    counts["refused by the compiler"] += 1
                    continue
                why = judge([e.launch(one) for e in emulators])
                counts["wrong" if why else "alike"] += 1
                if why:
                    print(
                        f"== seed {seed}, {fuzz.TARGETS[seed % 3]}: {why[:500]}\n{code}", flush=True
                    )

    with concurrent.futures.ThreadPoolExecutor(processes) as pool:
        list(pool.map(work, range(processes)))
    print(f"{counts.total()} programs:", ", ".join(f"{n} {what}" for what, n in counts.items()))
    return counts["wrong"]


if __name__ == "__main__":
    sys.exit(min(1, main(*map(int, sys.argv[1:]))))

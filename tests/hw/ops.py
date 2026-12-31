"""Every form of every instruction on the chip, beside the emulator.

    THIN_GPU=.. tools/gpu.sh -- python -m tests.hw.ops [pattern of forms [rounds]]

The programs are those of `tests/emu/ops.py`. It prints what differs, by op, and writes what the
chip gave: a digest of each form's results, which `tests/data/emu/ops.npz` keeps for the emulator.
"""

from __future__ import annotations

import bisect
import collections
import re
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

from tests.emu import ops
from tests.hw.chip import Chip

STOPS = r"s_clause|s_buffer_load.*offset:-|s_load.* s11 offset:-"
"""What the chip ends the queue for: a clause that the next instructions do not fit, and offsets
that are negative before the base is added. What else it does so for is found one by one."""
OUT = Path.home() / ".cache/thin-tests/ops.npz"
"""Where they go: to `tests/data/emu/ops.npz`, once all is as it should be."""


def stops(chip, forms, file, given, no: set) -> int:
    """The first case that the chip stops at."""

    def dies(last: int) -> bool:
        ours = ops.run(chip.first, forms, file, given, {*no, *range(last + 1, len(file.cases))})
        try:
            chip.both(ours.launch)
        except RuntimeError:
            return True
        return False

    return bisect.bisect(range(len(file.cases)), 0, key=dies)


def compare(chip, only: str = "", seed: int = 1, mode: int | None = None):
    """Every form whose text has the pattern ``only`` in it, on inputs by ``seed``: what the chip
    gave, by op; what differs, by form; and how many of each there were."""
    digests, differ = (collections.defaultdict(list) for _ in range(2))
    counts = collections.Counter()
    with tempfile.TemporaryDirectory() as directory:
        forms = ops.forms("gfx1201", Path(directory), mode=mode)
        for file in forms.files:
            left = {k for k, c in enumerate(file.cases) if not re.search(only, c.text)}
            if len(left) == len(file.cases):
                continue
            given = ops.inputs(forms, file.grid, seed)
            no = left | {k for k, c in enumerate(file.cases) if re.match(STOPS, c.text)}
            while True:
                ours = ops.run(chip.first, forms, file, given, no)
                try:
                    ran = chip.both(ours.launch)[1]
                    break
                except RuntimeError:
                    no.add(one := stops(chip, forms, file, given, no))
                    print(f"the chip stops at `{file.cases[one].text}`", flush=True)
            if ran is None:
                raise RuntimeError("what ran clean does not again")
            for k, c in enumerate(file.cases):
                if k in ours.refused:
                    counts["not run"] += k not in left
                    digests[c.op].append(0)
                    continue
                a, b = (ops.case_results(r, c) for r in (ours.results, ran.memory[1]))
                digests[c.op].append(zlib.crc32(b.tobytes()) or 1)
                counts["alike" if (same := (a == b).all()) else "differs"] += 1
                if not same:
                    # The first words that differ: where, ours, the chip's, and its inputs.
                    for wg, row, lane in np.argwhere(a != b)[:60]:
                        what = ops.operands(forms, c, given[wg], lane)
                        at = int(wg), int(row) - 1, int(lane)
                        words = int(a[wg, row, lane]), int(b[wg, row, lane])
                        differ[c.op, c.text, c.mode].append((at, *words, what))
    return dict(digests), dict(differ), counts


def main(only: str = "", rounds: int = 0) -> None:
    """Compares them on the inputs whose results are kept; or in ``rounds``, each with others and
    under another MODE, the first under the usual one."""
    start, differ, counts = time.time(), {}, collections.Counter()
    modes = [ops.DEFAULT, *np.random.default_rng(rounds).permutation(256).tolist()]
    with Chip() as chip:
        for k in range(rounds or 1):
            how = (k + 2000, modes[k % 257]) if rounds else ()
            digests, wrong, n = compare(chip, only, *how)
            differ, counts = wrong | differ, counts + n
            if rounds:
                print(f"round {k}, MODE {how[1]:#x}: {dict(n)}", flush=True)
            elif not only:
                names = sorted(digests)
                each = [np.array(digests[op], np.uint32) for op in names]
                sizes = np.array([x.size for x in each], np.uint32)
                names = np.array("\n".join(names))
                np.savez_compressed(OUT, names=names, counts=sizes, digests=np.concatenate(each))
    print(f"{dict(counts)} in {time.time() - start:.0f} s")
    by = collections.Counter(op for op, *_ in differ)
    for op, n in sorted(by.items()):
        (_, text, mode), some = next(x for x in differ.items() if x[0][0] == op)
        (group, row, lane), ours, theirs, what = some[0]
        under = "" if mode == ops.DEFAULT else f" under MODE {mode:#x}"
        print(f"{op}: {n} forms: {text}{under}: workgroup {group}, dword {row}, lane {lane}: "
              f"ours {ours:#x}, chip {theirs:#x}; {what}")  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:2], *map(int, sys.argv[2:]))

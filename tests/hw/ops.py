"""Every form of every instruction on the chip, beside the emulator.

    THIN_GPU=.. tools/gpu.sh -- python -m tests.hw.ops [part of an op's name]

The programs are those of `tests/emu/ops.py`. It prints what differs, by op, and writes what the
chip gave: a digest of each form's results, which `tests/data/emu/ops.npz` keeps for the emulator.
"""

from __future__ import annotations

import bisect
import collections
import pickle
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
OUT = Path.home() / ".cache/thin-next/ops-chip.pickle"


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


def main(only: str = "") -> None:
    """Compares them."""
    start, counts = time.time(), collections.Counter()
    digests, differ = (collections.defaultdict(list) for _ in range(2))
    refused = collections.Counter()
    with tempfile.TemporaryDirectory() as directory, Chip() as chip:
        forms = ops.forms("gfx1201", Path(directory), only)
        for file in forms.files:
            given = ops.inputs(forms, file.grid)
            no = {k for k, c in enumerate(file.cases) if re.match(STOPS, c.text)}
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
                    counts["not run"] += 1
                    refused[c.op] += 1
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
    OUT.write_bytes(pickle.dumps((dict(digests), dict(differ), dict(refused))))
    print(f"{dict(counts)} in {time.time() - start:.0f} s")
    by = collections.Counter(op for op, *_ in differ)
    for op, n in sorted(by.items()):
        (_, text, mode), some = next(x for x in differ.items() if x[0][0] == op)
        (group, row, lane), ours, theirs, what = some[0]
        under = "" if mode == ops.DEFAULT else f" under MODE {mode:#x}"
        print(f"{op}: {n} of {len(digests[op])} forms: {text}{under}: workgroup {group}, "
              f"dword {row}, lane {lane}: ours {ours:#x}, chip {theirs:#x}; {what}")  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])

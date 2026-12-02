"""The emulator's memory for large buffers: the data, not a tag per byte."""

from __future__ import annotations

import subprocess
import sys

from tests import budgets

MB = 1 << 20

PROBE = """
import resource, sys
import numpy as np
from thin.emu import Memory
n = int(sys.argv[1])
a = np.full(n, 0x5A, np.uint8)
m = Memory()
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
b = m.alloc("big", n, tagged=sys.argv[2] == "1")
b.write(0, a)
b.write(n // 2, a[: n // 4])
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
del a
print((after - before) * 1024, int(m._native.tags(b.index)[-1]))
"""


def _added(n: int, tagged: bool) -> tuple[int, int]:
    out = subprocess.run(
        [sys.executable, "-c", PROBE, str(n), "1" if tagged else "0"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return int(out[0]), int(out[1])


def test_a_buffer_costs_its_bytes_tagged_or_not():
    limits = budgets.load()["emu-memory"]
    n = 16 * MB
    for tagged in (True, False):
        added, last_tag = _added(n, tagged)
        limit = limits["added_ratio"] * n + limits["slack_mb"] * MB
        assert added <= limit, (tagged, added / MB, limit / MB)
        if tagged:
            from thin.emu.memory import tag_make

            assert last_tag == tag_make(0, n - 1)
        else:
            assert last_tag == 0

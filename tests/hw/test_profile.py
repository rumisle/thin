"""What a profile counts on the chip is what the emulator counts, and what cannot be right is
refused.

Each test runs in a process of its own: a launch that is given up on ends its process's GPU.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tests.hw.chip import alone
from thin import codegen, emu
from thin.dsl import Args, ptr, u32
from thin.errors import LaunchError
from thin.kernel import Kernel
from thin.target import target

LANES = 256
KINDS = {
    "SQ_INSTS_VALU": ("v_",),
    "SQ_INSTS_SMEM": ("s_load",),
    "SQ_INSTS_LDS": ("ds_",),
    "SQ_INSTS_TEX_LOAD": ("global_load",),
    "SQ_INSTS_TEX_STORE": ("global_store",),
    "SQ_INSTS_SALU": ("s_mov", "s_add", "s_cmp", "s_and", "s_or", "s_sub", "s_lshl"),
}


def body(b, k):
    """Adds x to itself n times by way of the LDS, a barrier each time."""
    x, z, n = k.load()
    room = b.lds().region("room", (LANES,), "f32")
    off = b.v.u32((k.wgid * LANES + k.tid) * 4, name="off")
    a, s = b.v.f32(name="a"), b.v.f32(0.0, name="s")
    b.global_load(a, off, x)
    b.wait(a)
    for _ in b.loop(n):
        b.ds_write(room.at(k.tid), a)
        b.wait(room)
        b.barrier()
        t = b.v.f32(name="t")
        b.ds_read(t, room.at(k.tid))
        b.wait(t)
        s += t
        b.barrier()
    b.global_store(off, s, z)


def call(times: int, groups: int):
    args = Args(x=ptr, z=ptr, n=u32.within(1, 1 << 30))
    art = codegen.build("rounds", args, body, LANES, max_grid=(1 << 12,))
    x = np.arange(groups * LANES, dtype=np.float32)
    kernel = Kernel(art.co, artifact=art)
    return kernel.bind(grid=groups, args={"x": x, "z": np.zeros_like(x), "n": times})


def counts():
    """The counters and the trace are the emulator's counts."""
    c = call(5, 512)
    (ran,) = emu.run([c])[0]
    want = c.arrays()["z"].copy()
    c.arrays()["z"][:] = 0
    p = c.profile([*KINDS, "GL2C_HIT", "GL2C_MISS"], drop_limit=True)
    print(p, p.listing(), sep="\n\n")
    assert np.array_equal(c.arrays()["z"], want)
    waves = 512 * LANES // target("gfx1201").wave
    assert p.counters["SQ_WAVES"] == waves and p.lost == 0 and p.waves > 4
    rows = {at: (text, times) for _, at, text, times, *_ in p.rows}
    assert {at: times * waves // p.waves for at, (_, times) in rows.items()} == ran.counts
    for name, starts in KINDS.items():
        said = sum(n for at, n in ran.counts.items() if rows[at][0].startswith(starts))
        assert p.counters[name] == said, name


def held():
    """The power state is one process's at a time."""
    from thin.gpu import gpu
    from thin.profile.drm import Peak

    c = call(1, 8)
    with Peak(gpu().pci(), drop_limit=True) as peak:
        assert peak.held
        with pytest.raises(LaunchError, match="another process holds it"):
            c.profile(drop_limit=True)
    c.profile(drop_limit=True)


def late():
    """One that takes too long is given up on, and the next process measures as before."""
    c = call(2_000_000, 8)
    with pytest.raises(LaunchError, match=r"still ran after 0\.05 s"):
        c.profile(seconds=0.05, drop_limit=True)
    with pytest.raises(LaunchError, match="can no longer use the GPU"):
        call(1, 8).profile(drop_limit=True)


@pytest.mark.parametrize("name", ["counts", "held", "late", "counts"])
def test_profile(chip, name):
    run = [sys.executable, "-m", "tests.hw.test_profile", name]
    with alone():
        done = subprocess.run(run, timeout=20, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


if __name__ == "__main__":
    globals()[sys.argv[1]]()

"""Whole kernels give the emulator's bytes on the chip."""

import numpy as np

from tests.emu import kernels
from tests.emu.emulators import Launch
from tests.hw import record
from thin import codegen
from thin.dsl import Args, O, ptr, u32
from thin.target import targeting


def vadd(b, k):
    x, y, z, n = k.load("x", "y", "z", "n")
    i = b.v.u32(k.wgid * 256 + k.tid)
    with b.lanes(i < n):
        at, p, q = b.v.u32(i * 4), b.v.f32(), b.v.f32()
        b.emit(O.global_load(p, at, x))
        b.emit(O.global_load(q, at, y))
        b.wait(p, q)
        b.emit(O.global_store(at, b.v.f32(p + q), z))


def test_vadd(chip):
    with targeting("gfx1201"):
        args = Args(x=ptr, y=ptr, z=ptr, n=u32)
        art = codegen.build("vadd", args, vadd, 256, max_grid=(1 << 20,))
    x, y = np.random.default_rng(1).normal(size=(2, 1 << 20)).astype(np.float32)
    launch = Launch(art.co, [x, y, np.zeros_like(x), np.uint32(x.size - 3)], 1 << 12, 256)
    assert chip.differ([launch]) == [""]


def test_kernels_of_others(chip):
    """clang's and Triton's, and those whose workgroups just have room."""
    all_ = [w for w in kernels.kept() if w.gave and not w.name.startswith("abi")]
    why = dict(zip([w.name for w in all_], chip.differ([w.launch for w in all_]), strict=True))
    wrong = {name: x for name, x in why.items() if x}
    assert not wrong, f"{len(wrong)} of {len(why)}: {wrong}"


def test_our_kernels(chip):
    """The GEMMs, the library's kernels, aoc-in-thin: what `record` kept, but for what stores the
    time."""
    all_ = {name: x for name, x in record.kept().items() if "laps" not in name}
    why = dict(zip(all_, chip.differ(list(all_.values())), strict=True))
    wrong = {name: x for name, x in why.items() if x}
    assert not wrong, f"{len(wrong)} of {len(why)}: {wrong}"

"""Whole kernels give the emulator's bytes on the chip."""

import numpy as np

from tests.emu import kernels
from tests.emu.emulators import Launch
from tests.hw import assumed, places, wmma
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


def test_what_the_chip_reads_wrong_around_wmmas(chip):
    """`wmma.py`'s controls are right, and its case is still wrong: a rule rests on it."""
    assert all(wmma.tries(chip, does, 5) == [0, 0, 0] for does in wmma.RIGHT.values())
    # (Behind other kernels a launch in 40 comes out right.)
    wrong, before, after = wmma.tries(chip, wmma.WRONG["the case"], 20)
    assert wrong > 10 and before == after == 0


def test_offsets_and_ends_of_buffers(chip):
    assert not places.differ(chip)


def test_the_steps_of_a_division(chip):
    """In every rounding and flushing, near the exponents where they change what they do."""
    assert not assumed.division(chip)


def test_float_atomics(chip):
    """Near 0, where they flush as MODE says or do not, and near the largest."""
    assert not assumed.adds(chip)

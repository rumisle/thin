"""Whole kernels give what they gave on the GPU, or solve their puzzle."""

from tests.emu import aoc
from tests.emu.emulators import Emulator
from tests.emu.kernels import Whole, kept
from tests.emu.known import compare


def judged(wholes: list[Whole]) -> dict[str, str]:
    with Emulator("new") as emulator:
        found = {w.name: w.judge(emulator.launch(w.launch)) for w in wholes}
    return {name: why for name, why in found.items() if why}


def test_a_kernel_gives_what_it_gave_on_the_gpu():
    compare("kernels", judged(kept()))


def test_a_puzzles_kernel_gives_its_answer():
    assert not judged([Whole(*x) for x in aoc.kept(slow=False)])

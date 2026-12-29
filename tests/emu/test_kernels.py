"""Whole kernels give what they gave on the GPU."""

from tests.emu.emulators import Emulator
from tests.emu.kernels import kept
from tests.emu.known import compare


def test_a_kernel_gives_what_it_gave_on_the_gpu():
    with Emulator("new") as emulator:
        judged = {w.name: w.judge(emulator.launch(w.launch)) for w in kept()}
    compare("kernels", {name: why for name, why in judged.items() if why})

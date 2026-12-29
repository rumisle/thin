"""The emulator finds what is wrong with a kernel, and nothing where nothing is."""

from tests.emu.bugs import read
from tests.emu.emulators import Emulator
from tests.emu.known import compare


def test_a_wrong_kernel_gives_its_finding_and_the_right_one_none():
    bugs = read()
    with Emulator("new") as emulator:
        runs = emulator.launches([b.launch() for b in bugs])
    judged = {str(b): b.judge(run) for b, run in zip(bugs, runs, strict=True)}
    compare("bugs", {name: why for name, why in judged.items() if why})

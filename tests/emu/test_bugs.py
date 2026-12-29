"""The emulator finds what is wrong with a kernel, and nothing where nothing is."""

from tests.emu.bugs import read
from tests.emu.emulators import Emulator


def test_a_wrong_kernel_gives_its_finding_and_the_right_one_none():
    bugs = read()
    with Emulator("new") as emulator:
        runs = emulator.launches([b.launch() for b in bugs])
    judged = [(b, b.judge(run)) for b, run in zip(bugs, runs, strict=True)]
    assert not [f"{b}: {why}" for b, why in judged if why]

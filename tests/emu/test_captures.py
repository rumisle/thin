"""The emulator gives the hardware's words."""

from tests.emu.captures import kept, replay
from tests.emu.emulators import Emulator
from tests.emu.known import compare


def test_a_captured_instruction_gives_the_hardwares_words():
    with Emulator("new") as emulator:
        results = replay(emulator, kept())
    compare("captures", {r.capture.name: str(r) for r in results if r.refused or r.words})

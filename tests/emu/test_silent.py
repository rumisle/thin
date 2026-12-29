"""What the emulator does not model must not pass in silence."""

import numpy as np

from tests.emu.emulators import Emulator
from tests.emu.known import compare
from tests.emu.objects import assemble
from tests.emu.silent import CASES
from thin import emu


def test_nothing_is_ignored():
    with Emulator("new") as emulator:
        wrong = {str(case): case.wrong(emulator) for case in CASES}
        wrong["gfx950, how often the clock ticks is a guess"] = guessed()
    compare("silent", {name: why for name, why in wrong.items() if why})


def guessed() -> str | None:
    """Whether a run says that it used one."""
    image = assemble("gfx950", "s_memrealtime s[6:7]\ns_waitcnt lgkmcnt(0)\ns_endpgm")
    run = emu.CodeObject(image).kernel().launch(np.zeros(1, np.uint32), grid=64, group=64)
    return None if "s_memrealtime" in str(run.unverified) else "`unverified` has nothing"

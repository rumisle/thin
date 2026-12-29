"""The emulator gives the hardware's words."""

import pytest

from tests.emu.captures import kept, replay
from tests.emu.emulators import HAS_NEW, Emulator

# f8f6f4 sums that round, as nobody has found how the hardware does it: 38 of 4,096 words are an
# odd few ulp off with groups of 8 products cut 13 bits below their greatest exponent.
INEXACT = {f"gfx950/c{c}r{r}/c{c}r{r}": 38 for c in range(4) for r in range(4)}


@pytest.mark.skipif(not HAS_NEW, reason="there is no thin.emu yet")
def test_a_captured_instruction_gives_the_hardwares_words():
    with Emulator("new") as emulator:
        results = replay(emulator, kept())
    exact = [r for r in results if r.capture.name not in INEXACT]
    assert not [str(r) for r in exact if r.refused or r.words]
    assert sum(r.words for r in results) <= max(INEXACT.values())

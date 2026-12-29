"""Whole kernels give what they gave on the GPU."""

import pytest

from tests.emu.emulators import HAS_NEW, Emulator
from tests.emu.kernels import kept


@pytest.mark.skipif(not HAS_NEW, reason="there is no thin.emu yet")
def test_a_kernel_gives_what_it_gave_on_the_gpu():
    with Emulator("new") as emulator:
        judged = [(w.name, w.judge(emulator.launch(w.launch))) for w in kept()]
    assert not [f"{name}: {why}" for name, why in judged if why]

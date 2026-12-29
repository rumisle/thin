"""The emulator finds what is wrong with a kernel, and nothing where nothing is."""

from tests.emu.bugs import judged, read
from tests.emu.known import compare


def test_a_wrong_kernel_gives_its_finding_and_the_right_one_none():
    found = judged("new", read(), seeds=[None, 1, 2, 3])
    compare("bugs", {str(bug): why for bug, _, why in found if why})

"""What takes the emulator longer than it should."""

from tests.emu.bugs import Bug
from tests.emu.emulators import Emulator
from tests.emu.known import compare

SECONDS = 0.5


def crowd(waves: int) -> Bug:
    """1,000 workgroups that all add to one word."""
    title = f"1,000 workgroups of {waves} waves count in one word"
    words = {0: 32 * waves * 1000}
    return Bug(title, "gfx1201", "", set(), ["add v10, v11, dev"], waves, 1000, words=words)


def test_many_workgroups_with_one_word():
    slow = {}
    with Emulator("new") as emulator:
        for bug in map(crowd, (1, 4)):
            run = emulator.launch(bug.launch())
            assert not bug.judge(run)
            if run.seconds > SECONDS:
                slow[str(bug)] = f"{run.seconds:.1f} s"
    compare("time", slow)

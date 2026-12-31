"""What is known to be wrong, by test: a name and why. One that is right again must go."""

from __future__ import annotations

from pathlib import Path

TEXT = Path(__file__).with_suffix(".txt")


def known(test: str) -> set[str]:
    """The names of a test's section."""
    sections = dict(s.split("\n", 1) for s in TEXT.read_text().split("\n== ")[1:])
    return {line.partition(" # ")[0].strip() for line in sections[test].splitlines() if line}


def compare(test: str, wrong: dict[str, str]) -> None:
    """Fails for what is wrong and not known to be, and for what is known to be and is not."""
    here = known(test)
    new = [f"{name}: {why}" for name, why in wrong.items() if name not in here]
    assert not new, "\n".join(new)
    right = sorted(here - wrong.keys())
    assert not right, f"right again, take them out of {TEXT.name}: {right}"

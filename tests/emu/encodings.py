"""Bits of instructions that the emulator ignores, and encodings it takes that LLVM does not.

    uv run python -m tests.emu.encodings [gfx1201|gfx942|gfx950 ..] [--field NAME]

``ignored.rs`` turns over every bit of the instructions of ``forms.rs``, one at a time. A bit that
changes nothing the emulator does is one it ignores. LLVM's disassembler and then its assembler
say which of the others are no instruction. With ``--field`` it prints each of a field.
"""

from __future__ import annotations

import argparse
import collections
import re
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

from tests.emu.emulators import ROOT

TARGETS = "gfx1201", "gfx942", "gfx950"


class Turned(NamedTuple):
    """An instruction with a bit turned over that the emulator takes."""

    target: str
    was: str
    field: str
    how: str
    now: str
    bytes: str


def turned(target: str) -> list[Turned]:
    """All of a target."""
    example = ["cargo", "run", "--quiet", "--example"]
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([*example, "forms", "--", target, d], cwd=ROOT, check=True)
        done = subprocess.run(
            [*example, "ignored", "--", *Path(d).glob("*.co")],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    return [Turned(*line.split("\t")) for line in done.stdout.splitlines()]


def llvm(target: str, lines: list[str], *flags: str) -> tuple[list[str], dict[int, str]]:
    """What llvm-mc prints for lines, and what it says of each that is wrong."""
    command = ["llvm-mc", "-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", *flags]
    done = subprocess.run(command, input="\n".join(lines) + "\n", capture_output=True, text=True)
    said = re.finditer(r"<stdin>:(\d+):\d+: (?:warning|error): (.*)", done.stderr)
    out = [x.strip() for x in done.stdout.splitlines()]
    return [x for x in out if x and x[0] not in "./#"], {int(m[1]) - 1: m[2] for m in said}


def illegal(target: str, some: list[Turned]) -> list[tuple[str, Turned]]:
    """Those that LLVM does not take, and why."""
    _, bad = llvm(target, [x.bytes for x in some], "--disassemble")
    out = [(why, some[k]) for k, why in bad.items()]
    good = [x for k, x in enumerate(some) if k not in bad]
    text, _ = llvm(target, [x.bytes for x in good], "--disassemble")
    if len(text) != len(good):  # one of them it takes for two
        half = len(good) // 2
        return (
            out if not half else out + illegal(target, good[:half]) + illegal(target, good[half:])
        )
    _, bad = llvm(target, text, "-filetype=null")
    return out + [(why, good[k]) for k, why in bad.items()]


def main() -> None:
    """Prints how many there are of each kind, and one of them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("targets", nargs="*", default=TARGETS)
    parser.add_argument("--field", help="each bit of this field, or of an operand as `operand 1`")
    asked = parser.parse_args()
    for target in asked.targets:
        kinds = collections.defaultdict(list)
        # (One for each instruction, whatever its operands are.)
        all_ = {(x.was.split()[0], x.field, x.how, x.now.split()[0]): x for x in turned(target)}
        for x in all_.values():
            if x.how != "other" and asked.field in (None, x.field):
                kinds[f"{'ignored' if x.how == 'same' else 'a panic'}: {x.field}"].append(x)
        for why, x in illegal(target, [x for x in all_.values() if x.how == "other"]):
            if asked.field in (None, x.field):
                kinds[f"LLVM: {why}"].append(x)
        for kind, some in sorted(kinds.items(), key=lambda k: -len(k[1])):
            for x in some if asked.field else some[len(some) // 2 :][:1]:
                print(f"{target} {len(some):>5} {kind}\n        {x.was}\n     -> {x.now}")


if __name__ == "__main__":
    main()

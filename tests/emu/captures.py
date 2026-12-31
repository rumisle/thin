"""Single instructions as the hardware ran them, replayed on an emulator.

    uv run python -m tests.emu.captures [instruction ...] [--all DIRECTORY]

A few cases of each instruction are in ``tests/data/emu/captures.zip``; ``--all`` takes the whole
gfx1201 set beside them, 430 files with 567,564 cases, which are not here.

A capture is an ``ISAEV001`` file: a header of ``key=value`` lines, a line ``chunk tag how cases
seed`` for each set of cases, and the words. A ``raw`` chunk's inputs come from its seed.
"""

from __future__ import annotations

import argparse
import dataclasses
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

from tests.emu.emulators import Emulator, Launch

KEPT = Path(__file__).resolve().parents[1] / "data/emu/captures.zip"
MAGIC = b"ISAEV001"
# Kinds of a wave's lanes a case; of the others each case is a workgroup.
LANES = "valu vopc cndmask mad64 readfirstlane permlanex16 vgen".split()


@dataclasses.dataclass
class Capture:
    """Cases of one instruction, what went in and what came out, a row of words each."""

    name: str
    target: str
    image: bytes
    kernel: str
    inputs: np.ndarray
    outputs: np.ndarray
    lanes: int
    """The cases a workgroup runs."""

    def launch(self) -> Launch:
        """All of them at once."""
        args = [self.inputs.copy(), np.zeros_like(self.outputs)]
        wave = 32 if self.target == "gfx1201" else 64
        grid = len(self.inputs) // self.lanes
        return Launch(self.image, args, grid, wave, self.kernel, trusted=True)


def splitmix(seed: int, n: int) -> np.ndarray:
    """The first ``n`` words the capture tools' generator gives, their low 32 bits."""
    golden = np.uint64(0x9E3779B97F4A7C15)
    z = np.uint64(seed) + golden * np.arange(1, n + 1, dtype=np.uint64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return (z ^ (z >> np.uint64(31))).astype(np.uint32)


def inputs(kind: str, cases: int, words: int, seed: int) -> np.ndarray:
    """A ``raw`` chunk's inputs: random, but the same for a wave's lanes where it has one."""
    if not kind.startswith(tuple(LANES)):
        return splitmix(seed, cases * words).reshape(cases, words)
    scalars = {"vopc": [2], "cndmask": [2], "permlanex16": [1, 2]}.get(kind, [])
    lane = [k for k in range(words - 1) if k not in scalars]
    drawn = splitmix(seed, cases // 32 * (3 + 32 * len(lane))).reshape(cases // 32, -1)
    drawn[::2, 0] = 0xFFFFFFFF
    out = np.empty((cases // 32, 32, words), np.uint32)
    out[:, :, lane] = drawn[:, 3:].reshape(-1, 32, len(lane))
    for k, at in enumerate(scalars, 1):
        out[:, :, at] = drawn[:, k, None]
    out[:, :, words - 1] = drawn[:, 0, None]
    return out.reshape(cases, words)


def read(raw: bytes) -> tuple[dict, list]:
    """A file's header and its chunks: ``(line, inputs, outputs)``."""
    assert raw[:8] == MAGIC
    (size,) = struct.unpack("<I", raw[8:12])
    lines = raw[12 : 12 + size].decode().splitlines()
    meta = dict(line.split("=", 1) for line in lines if "=" in line)
    n, out = int(meta["in_words"]), int(meta["out_words"])
    words, at, chunks = np.frombuffer(raw[12 + size :], np.uint32), 0, []

    def take(cases, width):
        nonlocal at
        at += cases * width
        return words[at - cases * width : at].reshape(cases, width)

    for line in lines:
        if line.startswith("chunk "):
            _, _, how, cases, seed = line.split()
            cases = int(cases)
            given = inputs(meta["kind"], cases, n, int(seed)) if how == "raw" else take(cases, n)
            chunks.append((line, given, take(cases, out)))
    assert at == len(words)
    return meta, chunks


def capture(name: str, raw: bytes, image: bytes) -> Capture:
    """The capture a file holds, all its chunks as one."""
    meta, chunks = read(raw)
    lanes = {"gfx1201": 32}.get(meta["target"], 64)
    given, out = (np.concatenate([c[k] for c in chunks]) for k in (1, 2))
    each = lanes if meta["kind"].startswith(tuple(LANES)) else 1
    kernel = meta.get("kernel", f"probe_{meta['inst'].lower()}")
    return Capture(name, meta["target"], image, kernel, given, out, each)


def kept() -> list[Capture]:
    """The cases in the repository."""
    with zipfile.ZipFile(KEPT) as z:
        files = {n: z.read(n) for n in z.namelist()}
    return [
        capture(name.removesuffix(".isaev"), raw, files[f"{Path(name).parent}.co"])
        for name, raw in files.items()
        if name.endswith(".isaev")
    ]


def whole(directory: Path) -> dict[str, tuple[bytes, Path]]:
    """The whole gfx1201 set: a file and its probes' code object by name, a copy once."""
    out, seen = {}, set()
    for path in sorted(directory.glob("evidence*/*.isaev")):
        raw = path.read_bytes()
        if raw not in seen:
            seen.add(raw)
            part = path.parent.name.removeprefix("evidence").replace("-", "_")
            own = directory / f"build/probes{part}_gfx1201.co"
            image = own if own.exists() else directory / f"build/probes{part[:-3]}_gfx1201.co"
            out[f"{image.stem}/{path.name}"] = raw, image
    return out


# Replaying.


@dataclasses.dataclass
class Result:
    """What an emulator made of a capture."""

    capture: Capture
    refused: str
    wrong: np.ndarray
    """The cases with a word that differs."""
    words: int
    """The words that differ."""
    got: np.ndarray | None = None

    def __str__(self) -> str:
        c = self.capture
        if self.refused:
            return f"{c.name}: {self.refused}"
        out = [f"{c.name}: {len(self.wrong)} of {len(c.inputs)} cases, {self.words} words"]
        for k in self.wrong[:3]:
            show = lambda row: " ".join(f"{w:08x}" for w in row)  # noqa: E731
            out.append(f"  case {k}: {show(c.inputs[k])}")
            out.append(f"    hardware {show(c.outputs[k])}, emulator {show(self.got[k])}")
        return "\n".join(out)


def replay(emulator: Emulator, captures: list[Capture]) -> list[Result]:
    """Runs them all."""
    out = []
    runs = emulator.launches([c.launch() for c in captures])
    for c, run in zip(captures, runs, strict=True):
        found = [f"{f.code}: {f.text}" for f in run.findings]
        why = run.refused.text if run.refused else "; ".join(found)
        differs = run.memory[1] != c.outputs
        wrong = np.flatnonzero(differs.any(1))
        out.append(Result(c, why, wrong, int(differs.sum()), run.memory[1]))
    return out


def main() -> int:
    """Replays what the command line asks for."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("instructions", nargs="*")
    parser.add_argument("--all", type=Path)
    given = parser.parse_args()
    captures = kept()
    if given.all:
        captures = [c for c in captures if not c.name.startswith("probes")]
        captures += [
            capture(name.removesuffix(".isaev"), raw, image.read_bytes())
            for name, (raw, image) in whole(given.all).items()
        ]
    wanted = [x.lower() for x in given.instructions]
    captures = [c for c in captures if not wanted or Path(c.name).name.lower() in wanted]
    with Emulator() as emulator:
        results = replay(emulator, captures)
    bad = [r for r in results if r.refused or r.words]
    print(*bad, sep="\n")
    cases = sum(len(r.capture.inputs) for r in results)
    refused, words = sum(bool(r.refused) for r in bad), sum(r.words for r in bad if not r.refused)
    print(f"{len(results)} captures, {cases:,} cases: {len(bad)} wrong", end=" ")
    print(f"({refused} not run), {words} words differ")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())

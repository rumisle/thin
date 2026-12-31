"""Every op, in every form of its operands and fields, beside what a gfx1201 gave.

    uv run python -m tests.emu.ops [--only PATTERN] [--jobs N]

``forms.rs`` writes the programs from the tables, for each target. Every case gives what its
instruction wrote and the scalar state after it.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import concurrent.futures
import dataclasses
import functools
import re
import subprocess
import tempfile
import threading
import zlib
from pathlib import Path

import numpy as np

from tests.emu import values
from tests.emu.emulators import ROOT, Emulator, Launch
from tests.emu.known import compare as compare_known

TARGETS = "gfx1201", "gfx942", "gfx950"
STATE = "scc", "exec_lo", "vcc_lo", "m0", "exec_hi", "vcc_hi"


@dataclasses.dataclass
class Case:
    """An instruction and where its results are."""

    first: int
    """Where it starts: what it is given, itself, and what stores its results."""
    offset: int
    """Its bytes from the start of the code."""
    size: int
    row: int
    """Its first row, of scalars. Then a row a dword of VGPRs it writes, and of the memory."""
    rows: int
    """After the first."""
    scalars: int
    mode: int
    op: str
    text: str
    slots: str
    """Its operands: ``r``, ``w``, ``rw``, or ``at`` for an address; bits; the VGPR with what was in
    it before."""


@dataclasses.dataclass
class File:
    """A kernel of cases."""

    image: bytes
    start: int
    """Where the code is in it."""
    end: int
    """How long it is, without the end of the program."""
    rows: int
    """Of a workgroup's results: a dword a lane each."""
    grid: int
    cases: list[Case] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(eq=False)
class Forms:
    """A target's programs."""

    target: str
    wave: int
    banks: dict[str, tuple[int, int]]
    """The first row and the first scalar of each kind of value."""
    rows: int
    """Of a workgroup's inputs."""
    wide: int
    """The first row of the wide operands."""
    files: list[File]
    left_out: dict[str, str]


def forms(target: str, directory: Path, only: str = "", mode: int | None = None) -> Forms:
    """Writes a target's programs and reads them; all of them under one ``mode``, if it is given."""
    command = ["cargo", "run", "--quiet", "--example", "forms", "--", target, directory, only]
    command += [] if mode is None else [str(mode)]
    subprocess.run(command, cwd=ROOT, check=True)
    out = Forms(target, 32 if target == "gfx1201" else 64, {}, 0, 0, [], {})
    for line in (directory / "forms.tsv").read_text().splitlines():
        kind, *f = line.split("\t")
        if kind == "bank":
            out.banks[f[0]] = int(f[1]), int(f[2])
        elif kind == "inputs":
            out.rows, out.wide = int(f[0]), int(f[1])
        elif kind == "out":
            out.left_out[f[0]] = f[1]
        elif kind == "file":
            # A scalar op does one thing a wave, a vector op one a lane.
            grid = 128 if int(f[4]) else 16
            image = (directory / f"{f[0]}.co").read_bytes()
            out.files.append(File(image, int(f[1]), int(f[2]), int(f[3]), grid))
        else:
            numbers = [int(x, 0) for x in f[:7]]
            out.files[-1].cases.append(Case(*numbers, *f[7:]))
    return out


@functools.cache
def inputs(forms: Forms, grid: int, seed: int = 1) -> np.ndarray:
    """What the registers hold: by workgroup, row and lane."""
    rng, wave = np.random.default_rng(seed), forms.wave
    out = np.zeros((grid, forms.rows, wave), np.uint32)
    scalars = out.reshape(grid, -1)

    def fill(kind, shape):
        if kind != "packed":
            out = values.dwords(kind, (grid, *shape), rng)
            return out if seed == 1 else values.near(kind, out, rng)
        return np.stack([values.vectors(shape, style, rng) for style in range(grid)])

    for kind, (row, scalar) in forms.banks.items():
        # (an operand's dwords last)
        lanes = fill(kind, (4, wave, 4))
        out[:, row : row + 16] = lanes.transpose(0, 1, 3, 2).reshape(grid, 16, wave)
        scalars[:, scalar : scalar + 6] = fill(kind, (6,))
    out[:, forms.wide :] = fill("packed", (forms.rows - forms.wide, wave))
    lane = rng.integers(0, wave, grid)
    some = rng.integers(0, 1 << 32, (grid, 2), dtype=np.uint32)
    one = np.stack([np.where(lane // 32 == k, 1 << lane % 32, 0) for k in (0, 1)], 1)
    full, none = np.full((grid, 2), 0xFFFFFFFF), np.zeros((grid, 2))
    masks = np.stack([full, some, full, one, some, none, full, some])
    scalars[:, 30:32] = masks[np.arange(grid) % 8, np.arange(grid)]
    scalars[:, 32:34] = rng.integers(0, 1 << 32, (grid, 2), dtype=np.uint32)
    scalars[:, 34] = rng.integers(0, 1 << 32, grid, dtype=np.uint32)
    scalars[:, 35] = rng.integers(0, 2, grid)
    return out


@dataclasses.dataclass
class Answer:
    """What an emulator made of a file: its results, and why it ran some cases not."""

    results: np.ndarray
    refused: dict[int, str]
    launch: Launch | None = None
    """That of the cases it runs, for another to run."""


def memory(forms: Forms, file: File) -> np.ndarray:
    """What the memory ops find, beside where the results go."""
    some = values.vectors((100_003,), 1, np.random.default_rng(2))
    return np.resize(some, (file.grid, file.rows, forms.wave))


def run(emulator: Emulator, forms: Forms, file: File, given: np.ndarray, no=()) -> Answer:
    """Runs a file's cases but those ``no``. One the emulator stops at makes way for
    ``s_nop``, and it runs again."""
    refused = {k: "left out" for k in no}
    before = memory(forms, file)
    ends = [*(c.first for c in file.cases[1:]), file.end]

    def launch(grid: int, without) -> Launch:
        image = bytearray(file.image)
        for k in without:
            first, end = file.start + file.cases[k].first, file.start + ends[k]
            image[first:end] = bytes.fromhex("000080bf") * ((end - first) // 4)
        args = [given[:grid], before[:grid].copy()]
        return Launch(bytes(image), args, grid, forms.wave, trusted=True)

    def dies(grid: int, last: int) -> bool:
        try:
            emulator.launch(launch(grid, {*refused, *range(last + 1, len(file.cases))}))
        except RuntimeError:
            return True
        return False

    grid = 1  # until it runs through: what is refused is so whatever the numbers, but for a few
    while True:
        try:
            run = emulator.launch(launch(grid, refused))
        except RuntimeError as e:
            k = bisect.bisect(range(len(file.cases)), 0, key=lambda last: dies(grid, last))
            if k == len(file.cases):
                raise
            refused[k] = f"it died: {e}"
            continue
        stop = run.refused or next(iter(run.findings), None)
        if not stop and grid == file.grid:
            return Answer(run.memory[1], refused, launch(grid, refused))
        if not stop:
            grid = file.grid
            continue
        at = stop.offset or 0
        k = bisect.bisect([c.first for c in file.cases], at) - 1
        if k < 0 or k in refused:
            raise RuntimeError(f"stopped outside the cases, at {at}: {stop.text}")
        refused[k] = stop.text


# Telling what came of it.

DEFAULT = 0xF0


def case_results(results: np.ndarray, c: Case) -> np.ndarray:
    """What a case gave, without the lanes that are not written."""
    out = results[:, c.row : c.row + 1 + c.rows].copy()
    out[:, 0, c.scalars :] = 0
    return out


def operands(forms: Forms, case: Case, given: np.ndarray, lane: int) -> str:
    """What the registers a case names held, in one lane."""
    out, wave = [], forms.wave
    scalars = given.reshape(-1)
    for name, file, one, first, last in re.findall(
        r"(([sva])(?:(\d+)|\[(\d+):(\d+)\]))", case.text
    ):
        lo, hi = (int(one), int(one)) if one else (int(first), int(last))
        if file == "s" and 20 <= lo < 56:
            words = scalars[lo - 20 : hi - 19]
        elif file != "s" and 40 <= lo < 40 + forms.rows - 2:
            words = given[lo - 38 : hi - 37, lane]
        else:
            continue
        out.append(f"{name}={'_'.join(f'{w:08x}' for w in words[::-1])}")
    state = [int(x) for x in scalars[30:36]]
    exec_ = state[0] | (state[1] << 32 if wave == 64 else 0)
    vcc = state[2] | (state[3] << 32 if wave == 64 else 0)
    return " ".join([*out, f"exec={exec_:#x} vcc={vcc:#x} m0={state[4]:#x} scc={state[5]}"])


CHIP = Path(__file__).resolve().parents[1] / "data/emu/ops.npz"
"""A CRC of what a gfx1201 gave for each form, by op; 0: not asked (`tests/hw/ops.py`)."""
CAUSES = {
    "f64 rcp, rsq, sqrt": r"v_(rcp|rsq|sqrt)_f64",
}
"""Why the emulator is not as the chip, by what the forms look like."""


def beside_chip(only: str = "", jobs: int = 4) -> dict[str, list[str]]:
    """The forms in which the emulator is not as the gfx1201 was, by cause."""
    kept = np.load(CHIP)
    names, ends = str(kept["names"]).split("\n"), np.cumsum(kept["counts"])
    chip = dict(zip(names, np.split(kept["digests"], ends[:-1]), strict=True))
    here, wrong, place = threading.local(), collections.defaultdict(list), collections.Counter()

    def one(work):
        file, ours = work[0], getattr(here, "ours", None)
        here.ours = ours = ours or Emulator(threads=1)
        no = {k for k, x in enumerate(work[1]) if not x}
        return run(ours, all_, file, inputs(all_, file.grid), no)

    with (
        tempfile.TemporaryDirectory() as directory,
        concurrent.futures.ThreadPoolExecutor(jobs) as pool,
    ):
        # (All of them: what the registers hold depends on which there are.)
        all_ = forms("gfx1201", Path(directory))
        work = []
        for file in all_.files:
            asked = []
            for c in file.cases:
                asked.append(int(chip[c.op][place[c.op]]) if re.search(only, c.op) else 0)
                place[c.op] += 1
            if any(asked):
                work.append((file, asked))
        for (file, asked), ours in zip(work, pool.map(one, work), strict=True):
            for k, (c, want) in enumerate(zip(file.cases, asked, strict=True)):
                got = zlib.crc32(case_results(ours.results, c).tobytes()) or 1
                if want and (k in ours.refused or got != want):
                    cause = next((n for n, r in CAUSES.items() if re.match(r, c.text)), c.op)
                    wrong[cause].append(f"{c.text} MODE {c.mode:#x}")
    return wrong


def reason(text: str) -> str:
    """Why a form is refused, without what is of that form only."""
    parts = text.split(": ")
    if "does not decode" in text:
        why = "undecoded, " + parts[-1]
    else:
        why = parts[0] if "not emulated" in parts[0] else parts[-1]
    why = re.sub(r" \(workgroup.*", "", why)
    why = re.sub(r"(?<!field )`[^`]*`|\b[vs](\.\w+)+", "it", why)
    why = re.sub(r"\b(src|code)\w*\b.*", r"\1", why) if "undecoded" in why else why
    return re.sub(r"\b0x[0-9a-f]+\b|\b\d+\b", "#", why)


def main() -> None:
    """Prints where the emulator is not as the chip, by cause."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", default="", help="ops whose name has this in it")
    parser.add_argument("--jobs", type=int, default=4)
    given = parser.parse_args()
    wrong = beside_chip(given.only, given.jobs)
    for cause, some in sorted(wrong.items()):
        print(f"{len(some):>5} {cause}: {some[0]}")
    if not given.only:
        compare_known("ops", {cause: some[0] for cause, some in wrong.items()})


if __name__ == "__main__":
    main()

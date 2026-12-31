"""The emulator: runs a call of any kernel on the CPU, and says where it is wrong.

    co = emu.CodeObject("vadd.co")
    run = co.kernel("vadd").launch(x, y, z, n, grid=8192, group=256)

``run`` runs several calls on one memory, and several ranks at once.

An array is used in place. What a run did wrong is raised, a finding for each cause.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from thin import _core
from thin.errors import Finding, LaunchError, RunError, fail, raised, refusing, spot
from thin.kernel import Call, Kernel, is_tensor, three

__all__ = ["CodeObject", "Launch", "Memory", "Missed", "Run", "missed", "run"]


@dataclass(frozen=True)
class Run:
    """A run that found nothing wrong, or what an error's run did up to there."""

    counts: dict[int, int]
    """How often each instruction ran, by its address in the code."""
    unverified: dict[str, str]
    """The instructions it ran that were never compared with this chip and no manual describes, and
    what was taken for them."""


class Missed(NamedTuple):
    """A place in a kernel that its runs did not try."""

    where: str
    """The file and the line, or the address of code that was not compiled here."""
    source: str
    what: str
    """``never ran``, or a branch that was ``never taken`` or ``always taken``."""
    instructions: int
    """How many never ran from there on."""

    def __str__(self) -> str:
        more = f" ({self.instructions} instructions)" if self.instructions else ""
        return f"{self.where}: {self.what}{more}: {self.source}"


def missed(kernel: Kernel, runs: Iterable[Run]) -> list[Missed]:
    """What none of the runs of a kernel reached: code that never ran, branches that went one way.

    Of a condition on lanes it says nothing: its code runs with the lanes that are on. Nor of a
    branch right before a place that another jumps to.
    """
    counts: Counter = Counter()
    for r in runs:
        counts.update(r.counts)
    code = kernel._core.code()
    entered = {to for *_, to in code if to is not None}
    out: list[Missed] = []

    def add(loc: int, what: str, n: int) -> None:
        at = spot(kernel.sites.place(loc)[0])
        out.append(Missed(at.where, at.source, what, n))

    idle = False
    for k, (at, text, loc, to) in enumerate(code):
        ran, was = counts[at], idle
        idle = not ran
        if idle and was:
            out[-1] = out[-1]._replace(instructions=out[-1].instructions + 1)
        elif idle:
            add(loc, "never ran", 1)
        elif to is not None and "_cbranch" in text and k + 1 < len(code):
            after = code[k + 1][0]
            if after not in entered and counts[after] in (0, ran):
                add(loc, "always taken" if not counts[after] else "never taken", 0)
    return out


class Memory:
    """Arrays at addresses of their own, which stay from one launch to the next."""

    def __init__(self):
        self.arrays: list = []
        """Name, address, the array, its address here and its bytes."""
        self._end = 0

    def add(self, array: np.ndarray, name: str = "") -> int:
        """The address of an array, used in place.

        One that numpy says is read-only the kernel may only read.
        """
        array = np.asarray(array)
        if not array.flags.c_contiguous:
            what = f"{name or 'an array'} is not in one piece, and a kernel uses it in place"
            fail(LaunchError, "bad-argument", what, help=["pass np.ascontiguousarray(..)"])
        here, size = array.ctypes.data, array.nbytes
        for known, at, _, there, len_ in self.arrays:
            if size and there < here + size and here < there + len_:
                if there <= here and here + size <= there + len_:
                    return at + here - there
                what = f"{name or 'an array'} shares part of its memory with {known or 'another'}"
                fail(LaunchError, "bad-argument", what, help=["pass the whole array first"])
        at = _core.place(self._end, size)
        self._end = at + size
        self.arrays.append((name, at, array, here, size))
        return at


class CodeObject:
    """A loaded code object: a file, its bytes, or a kernel compiled here."""

    def __init__(self, source):
        self._artifact = None if isinstance(source, (bytes, str, os.PathLike)) else source
        if self._artifact is not None:
            source = source.co
        elif not isinstance(source, bytes):
            with open(source, "rb") as f:
                source = f.read()
        self.co = source
        code = refusing(_core.Object, source)
        self.target: str = code.target
        self.kernels: list[str] = code.kernels

    def kernel(self, name: str | None = None) -> Kernel:
        """The kernel of this name, or the only one."""
        return Kernel(self.co, name, artifact=self._artifact)


class Launch(Call):
    """A call as other runtimes have it: its arguments in order, and a grid that counts lanes.

    Those may be one block of bytes too, with the addresses that arrays have in a `Memory`.
    ``grid`` and ``group`` are a number each, or one for x, y and z. ``lds`` is bytes of LDS beside
    the kernel's own that no argument has. ``only`` are the workgroups to run, by x, y and z.
    """

    def __init__(self, kernel: Kernel, *args, grid, group=None, lds: int = 0, only=None):
        group = group or kernel.group
        if group is None:
            what = f"`{kernel.name}` takes workgroups of several sizes"
            fail(LaunchError, "bad-launch", what, help=["say which: group=.."])
        if len(args) == 1 and isinstance(args[0], bytes):
            args = args[0]
        elif len(args) != len(kernel.args):
            names = ", ".join(f"`{a.name}`" for a in kernel.args if a.name)
            what = f"`{kernel.name}` takes {len(kernel.args)} arguments, not {len(args)}"
            fail(LaunchError, "bad-argument", what, notes=[f"they are {names}"] if names else [])
        grid, group = three(grid), three(group)
        if any(n % g for n, g in zip(grid, group, strict=True)):
            what = f"a grid of {grid} lanes is no whole number of workgroups of {group}"
            fail(LaunchError, "bad-launch", what)
        groups = [n // g for n, g in zip(grid, group, strict=True)]
        super().__init__(kernel, groups, group, args, lds=lds, only=only)


def run(
    *ranks: list[Call],
    memory: Memory | None = None,
    seed: int | None = None,
    threads: int | None = None,
) -> list[list[Run]]:
    """Runs the calls of each rank one after another, and the ranks at once, on one memory.

    ``memory`` has the arrays whose addresses the calls were given as numbers. With ``seed``
    workgroups and waves take turns by chance, the same ones each time, and what nobody wrote is a
    number and not a NaN.
    """
    memory = memory or Memory()
    asked = [
        (rank, call, _asked(rank, len(ranks), call, memory, seed))
        for rank, calls in enumerate(ranks)
        for call in calls
    ]
    # (One rank alone has nobody to race with but itself.)
    batches = [asked] if len(ranks) > 1 else [[x] for x in asked]
    done = iter([did for batch in batches for did in _run(batch, memory, seed, threads)])
    return [[next(done) for _ in calls] for calls in ranks]


def _asked(rank: int, world: int, call: Call, memory: Memory, seed: int | None) -> tuple:
    """A call as the machine is asked for it."""

    def make(size: int, first: int | None, _uncached: bool) -> np.ndarray:
        # (What nobody wrote reads as registers that nobody wrote do.)
        return np.full(size // 4, _core.unwritten(seed) if first is None else first, np.uint32)

    call.owned = call.own(("emulated", rank), make)

    def address(a, v):
        if a.kind == "ranks":
            if a.size != 8 * (world + 1):
                what = f"argument `{a.name}` is for {a.size // 8 - 1} ranks, and {world} run"
                fail(LaunchError, "bad-launch", what)
            if a.own:
                v = [call.own(("emulated", q), make)[a.name] for q in range(world)]
            each = [memory.add(x, f"{a.name}[{q}]") for q, x in enumerate(v)]
            return [*each, each[rank]]
        if a.own:
            return memory.add(call.owned[a.name], a.name)
        if is_tensor(v):
            what = f"argument `{a.name}` is a torch tensor, and the emulator takes numpy arrays"
            fail(LaunchError, "bad-argument", what, help=["run() it, or pass x.cpu().numpy()"])
        return v if isinstance(v, int) else memory.add(v, a.name)

    nx, ny, _ = call.grid
    only = None if call.only is None else [x + nx * (y + ny * z) for x, y, z in call.only]
    shape = [call.grid, call.group]
    # (Of a kernel that somebody else compiled nobody knows.)
    whole = call.kernel.manifest is None or bool(call.kernel.manifest.needs)
    return rank, call.kernel._core, call.block(address), shape, call.lds, only, whole


def _run(launches: list, memory: Memory, seed: int | None, threads: int | None) -> list[Run]:
    arrays = [
        (name, at, here, size, not array.flags.writeable)
        for name, at, array, here, size in memory.arrays
    ]
    asked = [one for *_, one in launches]
    threads = threads or len(os.sched_getaffinity(0))
    sites = _Several([call.kernel.sites for _, call, _ in launches])
    found, did = refusing(_core.emulate, arrays, asked, seed, threads, sites=sites)
    runs = [Run(dict(counts), dict(unverified)) for counts, unverified in did]
    if found:
        rows = [
            (*row[:3], [(n and (k, n), t) for k, (n, t) in zip(of, row[3], strict=True)], *row[4:])
            for row, of in found
        ]
        error = raised(rows, sites)
        error.run = runs[found[0][1][0]]
        raise error
    for _, call, _ in launches:
        _left(call)
    return runs


def _left(call: Call) -> None:
    """Refuses a run that left memory which is kept from run to run another than it found it."""
    for a, _ in call.pointers:
        changed = np.flatnonzero(call.owned[a.name]) if a.own == "kept" else ()
        if len(changed):
            what = f"`{call.kernel.name}` leaves its kept memory `{a.name}` changed"
            notes = [f"{len(changed)} dwords are not 0, the first at byte {4 * changed[0]}"]
            help_ = "clear it before the end, or declare it carried"
            call.owned[a.name][:] = 0
            raise RunError(Finding("kept-changed", what, [], tuple(notes), (help_,)))


class _Several(list):
    """The author's calls of several kernels: a place is which kernel's, and the number there."""

    def place(self, at: tuple) -> list:
        k, n = at
        return self[k].place(n)

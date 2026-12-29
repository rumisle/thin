"""The emulator: runs a kernel of any code object on the CPU, and says where it is wrong.

    co = emu.CodeObject("vadd.co")
    run = co.kernel("vadd").launch(x, y, z, n, grid=8192, group=256)

``run`` runs several launches on one memory, and several ranks at once.

An array is used in place. What a run did wrong is raised, a finding for each cause.
"""

from __future__ import annotations

import math
import os
import random
import struct
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from thin import _core
from thin.errors import Disassembly, LaunchError, fail, raised

__all__ = ["CodeObject", "Kernel", "Launch", "Lds", "Memory", "Run", "run"]


class Lds(NamedTuple):
    """An argument that is a part of the workgroup's LDS."""

    bytes: int


@dataclass(frozen=True)
class Run:
    """A run that found nothing wrong, or what an error's run did up to there."""

    counts: dict[int, int]
    """How often each instruction ran, by its address in the code."""
    unverified: dict[str, str]
    """The instructions it ran that were never compared with this chip and no manual describes, and
    what was taken for them."""


class Memory:
    """Arrays at addresses of their own, which stay from one launch to the next."""

    def __init__(self):
        self._arrays: list = []
        """Name, address, the bytes and where they are here."""
        self._end = 0

    def add(self, array: np.ndarray, name: str = "") -> int:
        """The address of an array, which the kernel uses in place: one numpy says is read-only, it
        may only read."""
        array = np.asarray(array)
        if not array.flags.c_contiguous:
            what = f"{name or 'an array'} is not in one piece, and a kernel uses it in place"
            fail(LaunchError, "bad-argument", what, help=["pass np.ascontiguousarray(..)"])
        here, size = array.ctypes.data, array.nbytes
        for known, at, _, there, len_ in self._arrays:
            if size and there < here + size and here < there + len_:
                if there <= here and here + size <= there + len_:
                    return at + here - there
                what = f"{name or 'an array'} shares part of its memory with {known or 'another'}"
                fail(LaunchError, "bad-argument", what, help=["pass the whole array first"])
        at = _core.place(self._end, size)
        self._end = at + size
        self._arrays.append((name, at, array, here, size))
        return at


class CodeObject:
    """A loaded code object: a file, its bytes, or a kernel compiled here."""

    def __init__(self, source, target: str | None = None):
        self._artifact = None if isinstance(source, (bytes, str, os.PathLike)) else source
        if self._artifact is not None:
            source = source.co
        elif not isinstance(source, bytes):
            with open(source, "rb") as f:
                source = f.read()
        self._core = _refused(_core.Object, source, target)
        self.target: str = self._core.target
        self.kernels: list[str] = self._core.kernels

    def kernel(self, name: str | None = None) -> Kernel:
        """The kernel of this name, or the only one."""
        return Kernel(self, name)


class Kernel:
    """A kernel that can be launched."""

    def __init__(self, co: CodeObject, name: str | None):
        art = co._artifact
        self._core = _refused(co._core.kernel, name, art and art.listing)
        self.name: str = self._core.name
        self._sites = art.sites if art else Disassembly(self.name, self._core.around)
        self._manifest: dict | None = art and art.manifest
        self.group: list[int] | None = [art.manifest["wgsize"], 1, 1] if art else self._core.group
        """The workgroup it takes, or none if its code object takes several."""

    def check(self) -> None:
        """Refuses code that lacks a wait or a wait state on some path."""
        found = self._core.check()
        if found:
            raise raised(found, Disassembly(self.name, self._core.around))

    def launch(self, *args, seed: int | None = None, threads: int | None = None, **shape) -> Run:
        """Runs it: see `Launch` and `run`."""
        return run([Launch(self, *args, **shape)], seed=seed, threads=threads)[0][0]

    def _given(self, values: tuple, memory: Memory) -> list:
        """What the machine is given for the arguments."""
        manifest = self._manifest
        # (A kernel compiled here says in its code object only that it takes one block.)
        packed = manifest is None or [type(v) for v in values] == [bytes]
        args = self._core.args if packed else [_record(a) for a in manifest["args"]]
        if len(values) != len(args):
            names = ", ".join(f"`{a[0]}`" for a in args if a[0])
            what = f"`{self.name}` takes {len(args)} arguments, not {len(values)}"
            fail(LaunchError, "bad-argument", what, notes=[f"they are {names}"] if names else [])
        given = [_value(*a, v, memory) for a, v in zip(args, values, strict=True)]
        if packed:
            return given
        block = bytearray(manifest["kernarg_bytes"])
        for a, v in zip(manifest["args"], given, strict=True):
            raw = v if isinstance(v, bytes) else struct.pack("<Q", v)
            block[a["offset"] : a["offset"] + len(raw)] = raw
        return [bytes(block)]


class Launch:
    """A kernel with its arguments, ``grid`` lanes in workgroups of ``group``, each a number or one
    for x, y and z.

    ``memory`` has arrays that other launches use too, or whose addresses are in other arrays.
    ``lds`` is bytes of LDS beside the kernel's own that no argument has. ``only`` are the workgroups
    to run, by x, y and z.
    """

    def __init__(
        self,
        kernel: Kernel,
        *args,
        grid,
        group=None,
        memory: Memory | None = None,
        lds: int = 0,
        only: list | None = None,
    ):
        group = group or kernel.group
        if group is None:
            what = f"`{kernel.name}` takes workgroups of several sizes"
            fail(LaunchError, "bad-launch", what, help=["say which: group=.."])
        grid, group = _three(grid), _three(group)
        if any(n % g for n, g in zip(grid, group, strict=True)):
            what = f"a grid of {grid} lanes is no whole number of workgroups of {group}"
            fail(LaunchError, "bad-launch", what)
        self.kernel, self.memory, self.lds = kernel, memory or Memory(), lds
        self._shape = [[n // g for n, g in zip(grid, group, strict=True)], group]
        nx, ny, _ = self._shape[0]
        self._order = None if only is None else [x + nx * (y + ny * z) for x, y, z in only]
        self._args = kernel._given(args, self.memory)

    def _asked(self, rank: int, seed: int | None) -> tuple:
        """It as the machine is asked for it; a seed starts its workgroups in another order."""
        order = self._order
        if seed is not None:
            order = list(range(math.prod(self._shape[0])) if order is None else order)
            random.Random(seed).shuffle(order)
        return rank, self.kernel._core, self._args, self._shape, self.lds, order


def run(
    *ranks: list[Launch], seed: int | None = None, threads: int | None = None
) -> list[list[Run]]:
    """Runs the launches of each rank one after another, and the ranks at once, on one memory.

    With ``seed`` workgroups and waves take turns by chance, the same ones each time.
    """
    launches = [(rank, launch) for rank, all_ in enumerate(ranks) for launch in all_]
    memory = launches[0][1].memory
    if any(launch.memory is not memory for _, launch in launches):
        what = "launches that run together are on one memory"
        fail(LaunchError, "bad-launch", what, help=["give each the same emu.Memory()"])
    # (One rank alone has nobody to race with but itself.)
    batches = [launches] if len(ranks) > 1 else [[x] for x in launches]
    ran = [did for batch in batches for did in _run(batch, memory, seed, threads)]
    done = iter(ran)
    return [[next(done) for _ in all_] for all_ in ranks]


def _run(launches: list, memory: Memory, seed: int | None, threads: int | None) -> list[Run]:
    arrays = [
        (name, at, here, size, not array.flags.writeable)
        for name, at, array, here, size in memory._arrays
    ]
    asked = [launch._asked(rank, seed) for rank, launch in launches]
    threads = threads or len(os.sched_getaffinity(0))
    sites = _Several([launch.kernel._sites for _, launch in launches])
    found, did = _refused(_core.emulate, arrays, asked, seed, threads, sites=sites)
    runs = [Run(dict(counts), dict(unverified)) for counts, unverified in did]
    if found:
        rows = [
            (*row[:3], [(n and (k, n), t) for k, (n, t) in zip(of, row[3], strict=True)], *row[4:])
            for row, of in found
        ]
        error = raised(rows, sites)
        error.run = runs[found[0][1][0]]
        raise error
    return runs


class _Several(list):
    """The author's calls of several kernels: a place is which kernel's, and the number there."""

    def place(self, at: tuple) -> list:
        k, n = at
        return self[k].place(n)


def _record(a: dict) -> tuple:
    """An argument of the manifest as a code object's metadata has one."""
    kind = "buffer" if a["kind"] == "ptr" and a["ranks"] is None else "value"
    return a["name"], kind, a["kind"], a["offset"], a["bytes"]


FLOATS = {2: "e", 4: "f", 8: "d"}
INTS = ("u32", "i32", "u64")
"""What a manifest calls them."""


def _value(name: str, kind: str, ctype: str, _at: int, size: int, v, memory: Memory):
    """What the machine is given for one: an address, bytes, or how much LDS."""

    def refuse(takes: str):
        what = f"argument `{name}` is {takes}, not {type(v).__name__}"
        fail(LaunchError, "bad-argument", what)

    if kind == "lds":
        return v if isinstance(v, Lds) else refuse("a part of the LDS: emu.Lds(bytes)")
    if kind == "buffer":
        if isinstance(v, np.ndarray):
            return memory.add(v, name)
        return v or 0 if v is None or isinstance(v, int) else refuse("an array")
    if isinstance(v, (bytes, np.generic, np.ndarray)):
        raw = bytes(v) if isinstance(v, bytes) else v.tobytes()
        return raw if len(raw) == size else refuse(f"{size} bytes")
    if isinstance(v, int) and ctype not in ("f32", "float", "double"):
        if size == 16 and v > 0:  # a divisor: with its inverse and that one's shift
            shift = (v - 1).bit_length()
            inverse = -(-(1 << 32 + shift) // v) - (1 << 32)
            return struct.pack("<4I", v, inverse % (1 << 32), shift, 0)
        if -1 << 8 * size - 1 <= v < 1 << 8 * size:
            return (v % (1 << 8 * size)).to_bytes(size, "little")
    elif isinstance(v, (int, float)) and size in FLOATS and ctype not in INTS:
        return struct.pack("<" + FLOATS[size], v)
    return refuse(f"{size} bytes, which {v!r} does not fit")


def _refused(call, *args, sites=None):
    """``call(*args)``, its refusal as the exception it is."""
    try:
        return call(*args)
    except _core.Refused as e:
        raise raised(e.args[0], sites) from None


def _three(n) -> list[int]:
    n = [n] if isinstance(n, int) else list(n)
    return n + [1] * (3 - len(n))

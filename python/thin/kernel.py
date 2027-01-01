"""A kernel, and a call of it: the one record that the emulator, the GPU and the profiler take."""

from __future__ import annotations

import inspect
import operator
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from thin import _core, codegen
from thin.errors import Disassembly, FormError, LaunchError, fail, raised, refusing
from thin.target import said, targeting
from thin.target import target as facts_of

__all__ = ["Call", "Kernel", "KernelDef", "cdiv", "compile", "is_tensor"]


@dataclass(frozen=True, eq=False)
class KernelDef:
    """What a generator returns."""

    symbol: str
    args: object
    """Its `dsl.Args`."""
    body: object
    """``body(b, k)`` records its code: b is the Builder and k the entry of ``args``."""
    wgsize: int
    """Lanes of a workgroup."""
    max_grid: tuple = ()
    """The largest grid its ranges are proven for, if not any."""
    host: object = None
    """``host(bind, **given)`` makes a `Call` of what a caller gives by name, if it has one."""
    wg: int = 1
    """Ids of a workgroup that it reads: 1 for x, 2 for x and y."""
    preload: int = 0
    """Dwords of its arguments that are in SGPRs at entry."""
    meta: dict = field(default_factory=dict)
    """What its author keeps with it."""
    grid: tuple = ()
    """The grid of a bind that names none."""
    vgprs: int | None = None
    """The VGPRs it may take, if fewer than the target has."""
    target: str | None = field(default_factory=said)
    """The target it was made for, if one was said."""
    options: codegen.Options | None = field(default_factory=codegen.said)
    """The same of the options."""

    def compile(self, target: str | None = None, options=None, *, build=None) -> Kernel:
        """Compiles it for a target, by default the one in force or else its own.

        ``options`` are a `codegen.Options`, and ``build`` is kept in its manifest.
        """
        now = target or said()
        if now and self.target and now != self.target:
            what = f"`{self.symbol}` was made for {self.target}, and is to be compiled for {now}"
            fail(FormError, "other-target", what, help=["run its generator for that target"])
        now, options = now or self.target, options or codegen.said() or self.options
        shape = {"wg": self.wg, "preload": self.preload, "vgprs": self.vgprs}
        kept = {"grid": self.grid, "max_grid": self.max_grid, "build": build}
        with targeting(now or facts_of().name), codegen.using(options):
            art = codegen.build(self.symbol, self.args, self.body, self.wgsize, **shape, **kept)
        return Kernel(art.co, artifact=art, definition=self)


def compile(generator, target: str | None = None, options=None, /, **params) -> Kernel:
    """Runs a generator with these parameters and compiles what it returns.

    That is for ``target``, by default the one in force, and with ``options``, a
    `codegen.Options`. (The two are given by place, so that a parameter may have any name.)
    """
    with targeting(target or facts_of().name), codegen.using(options):
        return _compile(generator, params)


def _compile(generator, params: dict) -> Kernel:
    definition = generator(**params)
    if not isinstance(definition, KernelDef):
        what = f"`{generator.__qualname__}` returned {type(definition).__name__}, no KernelDef"
        help_ = "return thin.KernelDef(symbol, args, body, wgsize=..)"
        fail(LaunchError, "bad-generator", what, help=[help_])
    given = inspect.signature(generator).bind(**params)
    given.apply_defaults()
    return definition.compile(build={name: repr(v) for name, v in given.arguments.items()})


def cdiv(a: int, b: int) -> int:
    """``a / b``, rounded up."""
    return -(-a // b)


class Arg(NamedTuple):
    """An argument of a kernel, and where in the block it is."""

    name: str
    kind: str
    """``ptr``, ``ranks`` (an address for each rank, and its own), ``lds`` (bytes of it),
    ``divisor``, a number's type, or ``bytes`` where a code object says no more."""
    at: int
    size: int
    own: str | None = None
    """What kind of memory of the kernel's own it is, if it is that."""
    uncached: bool = False
    range: tuple = ()
    """The least and the greatest number it may be, and what it is a multiple of."""
    needs: Callable | None = None
    """How many bytes the kernel uses there, by the numbers it is given."""

    def refuse(self, takes: str, v, **more):
        """That ``v`` is not what it takes."""
        given = f"{v!r}" if isinstance(v, (int, float)) else type(v).__name__
        what = f"argument `{self.name}` is {takes}, not {given}"
        fail(LaunchError, "bad-argument", what, **more)

    def number(self, v) -> bytes:
        """The bytes of a number."""
        if self.kind == "bytes":
            return self._foreign(v)
        if self.kind == "f32":
            try:
                return struct.pack("<f", v)
            except (struct.error, OverflowError, TypeError):
                self.refuse("an f32", v)
        try:
            n = None if isinstance(v, bool) else operator.index(v)
        except TypeError:
            n = None
        low, high, multiple = self.range
        if n is None or not low <= n <= high or n % multiple:
            of = f", a multiple of {multiple}" if multiple > 1 else ""
            self.refuse(f"a whole number from {low} to {high}{of}", v)
        if self.kind == "divisor":  # with its inverse and that one's shift
            shift = (n - 1).bit_length()
            inverse = -(-(1 << 32 + shift) // n) - (1 << 32)
            return struct.pack("<4I", n, inverse % (1 << 32), shift, 0)
        return (n % (1 << 8 * self.size)).to_bytes(self.size, "little")

    def _foreign(self, v) -> bytes:
        """The bytes of one that says no more than how many it has."""
        n = self.size
        if isinstance(v, (bytes, np.generic, np.ndarray)):
            raw = v if isinstance(v, bytes) else v.tobytes()
            return raw if len(raw) == n else self.refuse(f"{n} bytes", v)
        if isinstance(v, int) and -1 << 8 * n - 1 <= v < 1 << 8 * n:
            return (v % (1 << 8 * n)).to_bytes(n, "little")
        return self.refuse(f"{n} bytes", v, help=["say of what type: np.float32(..)"])


INTS = {"u32": (0, (1 << 32) - 1), "i32": (-1 << 31, (1 << 31) - 1), "u64": (0, (1 << 64) - 1)}


def _ours(a: dict) -> Arg:
    """An argument as the manifest has it."""
    kind = "ranks" if a["ranks"] else "divisor" if a["divisor"] else a["kind"]
    low, high = INTS.get(a["kind"], (0, 0))
    low = low if a["lo"] is None else a["lo"]
    high = high if a["hi"] is None else a["hi"]
    where = a["offset"], a["bytes"], a["owned"], a["mem"] == "uncached"
    return Arg(a["name"], kind, *where, (low, high, a["multiple"]), a["needs"])


def _theirs(name: str, kind: str, ctype: str, at: int, size: int) -> Arg:
    """An argument as a code object's metadata has it."""
    kind = {"buffer": "ptr", "lds": "lds"}.get(kind, "f32" if ctype == "float" else "bytes")
    return Arg(name, kind, at, size, range=(0, 1 << 20, 1))


class Kernel:
    """A kernel of a code object: one compiled here, or somebody else's (`emu.CodeObject`)."""

    def __init__(self, co: bytes, name: str | None = None, *, artifact=None, definition=None):
        self.co, self.definition, self._artifact = co, definition, artifact
        code = refusing(_core.Object, co)
        self.target: str = code.target
        self._core = refusing(code.kernel, name, artifact and artifact.listing)
        self.name: str = self._core.name
        self.sites = artifact.sites if artifact else Disassembly(self.name, self._core.around)
        """Where the author's lines are, for a finding."""
        self.manifest = artifact and SimpleNamespace(**artifact.manifest)
        """What a launch must know, of one compiled here."""
        self.args: list[Arg] = (
            [_ours(a) for a in self.manifest.args]
            if artifact
            else [_theirs(*a) for a in self._core.args]
        )
        self.group: list[int] | None = (
            [self.manifest.wgsize, 1, 1] if artifact else self._core.group
        )
        """The workgroup it takes, or none if its code object takes several."""
        self.kept: dict = {}
        """Its own memory that stays, by where that is, the grid and the sizes."""

    @property
    def asm(self) -> str:
        """Its assembly, if it was compiled here."""
        return self._artifact.asm

    @property
    def summary(self) -> str:
        """What it takes, what was proved, and by line what was not, if it was compiled here."""
        return self._artifact.summary

    def check(self) -> None:
        """Refuses code that lacks a wait or a wait state on some path."""
        found = self._core.check()
        if found:
            raise raised(found, Disassembly(self.name, self._core.around))

    def launch(self, *args, memory=None, seed=None, threads=None, **shape):
        """Runs it on the emulator: see `emu.Launch` and `emu.run`."""
        from thin import emu

        call = emu.Launch(self, *args, **shape)
        return emu.run([call], memory=memory, seed=seed, threads=threads)[0][0]

    def __call__(self, **given) -> Call:
        """The call its host makes of what is given."""
        if self.definition is None or self.definition.host is None:
            what = f"`{self.name}` has no host that would bind its arguments"
            fail(LaunchError, "bad-launch", what, help=["bind it: kernel.bind(grid=.., args={..})"])
        return self.definition.host(self.bind, **given)

    def bind(self, grid=None, args: dict | None = None) -> Call:
        """A call with these arguments, by name, on so many workgroups."""
        args, names = args or {}, [a.name for a in self.args]
        if args.keys() != set(names):
            lacks = [f"`{n}` is missing" for n in names if n not in args]
            lacks += [f"it takes no `{n}`" for n in args if n not in names]
            takes = "it takes " + (", ".join(f"`{n}`" for n in names) or "none")
            what = f"`{self.name}` is given other arguments than it takes: {', '.join(lacks)}"
            fail(LaunchError, "bad-argument", what, notes=[takes])
        m, grid = self.manifest, grid or (self.manifest and self.manifest.grid)
        if not grid:
            fail(LaunchError, "bad-launch", f"`{self.name}` has no grid of its own: say which")
        grid = three(grid)
        if min(grid) < 1:
            what = f"a grid is of 1 or more workgroups, not {grid}"
            fail(LaunchError, "bad-launch", what)
        most = three(m.max_grid) if m and m.max_grid else [1 << 32] * (2 + m.wgy if m else 3)
        most += [1] * (3 - len(most))
        if any(n > top for n, top in zip(grid, most, strict=True)):
            what = f"`{self.name}` was compiled for a grid of {most} workgroups at most, not {grid}"
            help_ = "a dimension whose id the kernel does not read (wg=) has one workgroup"
            fail(LaunchError, "bad-launch", what, help=[help_])
        return Call(self, grid, self.group, [args[n] for n in names])


class Call:
    """A kernel with its arguments, on so many workgroups, ready to run.

    ``values`` are the arguments in order, or their block with the addresses in it.
    """

    def __init__(self, kernel: Kernel, grid, group, values, *, lds: int = 0, only=None):
        self.kernel, self.grid, self.group = kernel, tuple(three(grid)), tuple(three(group))
        self.lds, self.only = lds, only
        """Bytes of LDS that neither the kernel nor an argument has, and the workgroups that the
        emulator runs, by x, y and z, if not all."""
        self.owned: dict = {}
        """The kernel's own memory as the last run left it, by name."""
        self.placed = None
        """It on the GPU, once it was there: with the memory of the stream that it ran on last."""
        self.streams: dict = {}
        """It on the GPU, by stream."""
        self.pointers: list = []
        """The arguments that are addresses, each with what it is the address of."""
        size = max((a.at + a.size for a in kernel.args), default=0)
        size = kernel.manifest.kernarg_bytes if kernel.manifest else size
        # (What is between them reads as registers that nobody wrote do.)
        self._block = bytearray(b"\xc1\x7f" * cdiv(size, 2))
        needs = [*kernel.manifest.needs.values()] if kernel.manifest else []
        if needs and self.workgroups > (
            most := kernel.manifest.resident * facts_of(kernel.target).cus
        ):
            what = f"`{kernel.name}` runs on {self.workgroups} workgroups, and the GPU has {most}"
            fail(LaunchError, "bad-launch", f"{what} at once", notes=[f"it needs that: {needs[0]}"])
        if isinstance(values, bytes):
            if len(values) != size:
                what = f"`{kernel.name}` takes {size} bytes of arguments, not {len(values)}"
                fail(LaunchError, "bad-argument", what)
            self._block, values = bytearray(values), []
        for a, v in zip(kernel.args, values, strict=False):
            if a.kind in ("ptr", "ranks"):
                self.pointers.append((a, _pointed(a, v)))
            else:
                self._block[a.at : a.at + a.size] = a.number(v)
        given = dict(zip((a.name for a in kernel.args), values, strict=False))
        for a, v in self.pointers:
            _holds(a, v, given)

    @property
    def workgroups(self) -> int:
        """How many there are."""
        x, y, z = self.grid
        return x * y * z

    def block(self, address) -> bytes:
        """The bytes of its arguments: ``address(argument, value)`` gives each one's address."""
        out = bytearray(self._block)
        for a, v in self.pointers:
            at = address(a, v)
            at = at if a.kind == "ranks" else [at]
            struct.pack_into(f"<{len(at)}Q", out, a.at, *at)
        return bytes(out)

    def own(self, where, make) -> dict:
        """The kernel's own memory for a run at ``where``.

        ``make(size, first, uncached)`` makes some whose dwords are ``first``, or anything if that
        is none.
        """
        sizes = [(a, v) for a, v in self.pointers if a.own]
        key = where, self.grid, tuple(v for a, v in sizes if a.own != "scratch")
        stays = self.kernel.kept.setdefault(key, {})
        for a, v in sizes:
            if a.own != "scratch" and a.name not in stays:
                stays[a.name] = make(v, FIRST[a.own], a.uncached)
        fresh = {a.name: make(v, None, False) for a, v in sizes if a.own == "scratch"}
        return stays | fresh

    def arrays(self) -> dict:
        """What the caller gave for its pointers, by name."""
        return {a.name: v for a, v in self.pointers if not a.own}

    def emulate(self, *, seed: int | None = None, threads: int | None = None) -> dict:
        """Runs it on the CPU, on the arrays in place, and gives them by name.

        With ``seed`` waves and workgroups take turns by chance.
        """
        from thin import emu

        emu.run([self], seed=seed, threads=threads)
        return self.arrays()

    def run(self, *, seconds: float = 10) -> dict:
        """Runs it on the GPU, and gives its arrays by name.

        numpy arrays go there and back: it waits for all that the process has on the GPU, and more
        than ``seconds`` is an error. torch
        tensors are used in place, on torch's current stream, and nothing waits.
        """
        from thin import gpu

        gpu.run(self, seconds)
        return self.arrays()

    def time(self, iters: int = 20, *, seconds: float = 10) -> float:
        """The microseconds a run takes on the GPU: the mean of ``iters`` after a first one."""
        from thin import gpu

        return gpu.time(self, iters, seconds)

    def profile(self, counters=None, *, seconds: float = 10, drop_limit: bool = False):
        """Runs it once on the GPU between counters, and says where its clocks went, by line.

        ``counters`` are read instead of the standard ones: see `profile.Profile`. A GPU whose power
        level was set by hand loses that, so it is refused without ``drop_limit``.
        """
        from thin import profile

        asked = counters or profile.STANDARD
        return profile.profile(self, asked, seconds=seconds, drop_limit=drop_limit)


FIRST = {"kept": 0, "carried": 0, "gens": (1 << 32) - 3, "mapped": 0}
"""What each kind of memory that stays holds before its first run."""


def is_tensor(v) -> bool:
    """Whether it is a torch tensor, without importing torch."""
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(v, torch.Tensor)


def _pointed(a: Arg, v):
    """What an address is of, if it can be that."""
    if a.own:
        ok = type(v) is int and v > 0 and v % 4 == 0
        return v if ok else a.refuse("the kernel's own memory: a multiple of 4 bytes", v)
    if a.kind == "ranks":
        ok = isinstance(v, (list, tuple)) and len(v) == a.size // 8 - 1
        what = f"a list of arrays, one for each of {a.size // 8 - 1} ranks"
        return [_pointed(a._replace(kind="ptr"), x) for x in v] if ok else a.refuse(what, v)
    if isinstance(v, np.ndarray):
        whole = v.flags.c_contiguous
    elif is_tensor(v):
        whole = v.is_contiguous()
    else:
        return v or 0 if v is None or type(v) is int else a.refuse("an array", v)
    if not whole:
        what = f"argument `{a.name}` is not in one piece, and a kernel uses it in place"
        fail(LaunchError, "bad-argument", what, help=["pass a contiguous copy"])
    return v


def _holds(a: Arg, array, given: dict) -> None:
    """Refuses an array with fewer bytes than the kernel uses."""
    size = getattr(array, "nbytes", None)
    if a.needs is None or size is None:
        return
    by = {n: given[n] for n in inspect.signature(a.needs).parameters}
    if size < (least := a.needs(**by)):
        what = f"argument `{a.name}` has {size} bytes, and the kernel uses {least}"
        why = [", ".join(f"`{n}` is {v}" for n, v in by.items())] if by else []
        fail(LaunchError, "bad-argument", what, notes=why)


def three(n) -> list[int]:
    """One number, or one each for x, y and z, as three."""
    n = [int(n)] if isinstance(n, (int, np.integer)) else [int(x) for x in n]
    return n + [1] * (3 - len(n))

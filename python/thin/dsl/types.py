"""Value types, argument kinds and the argument block."""

from __future__ import annotations

import inspect
from types import MappingProxyType

from thin.errors import FormError, fail

__all__ = """
    Args DslType Kind carried f32 f32x2 gens i32 kept lib_arg mapped mask peers ptr scratch u32
    u64
""".split()


class DslType:
    """A value type, compared by identity."""

    __slots__ = ("dwords", "name", "sort")

    def __init__(self, name: str, dwords: int, sort: str):
        self.name, self.dwords, self.sort = name, dwords, sort

    def __call__(self, x):
        """The bits of ``x`` read as this type.

        ``ptr(lambda n: n * 4)`` is the kind of an argument with so many bytes there at least, by
        the numbers that the arguments of these names are.
        """
        if self is ptr and callable(x):
            return self.kind.with_("(..)", needs=x)
        from thin.dsl.expr import cast

        return cast(self, x)

    @property
    def kind(self) -> Kind:
        """The type as an argument kind."""
        if self not in (ptr, u32, i32, f32, u64):
            fail(FormError, "argument-kind", f"an argument is a ptr, u32, i32, f32 or u64: {self}")
        return Kind(self.name, kind=self.name, bytes=4 * self.dwords)

    def within(self, lo: int, hi: int) -> Kind:
        """An integer argument in ``lo .. hi``."""
        if self.sort != "int" or lo > hi:
            fail(FormError, "argument-range", f"{self}.within({lo}, {hi}) holds no integer")
        return self.kind.with_(f".within({lo}, {hi})", lo=lo, hi=hi)

    def __reduce__(self):
        return self.name

    def __repr__(self) -> str:
        return self.name


u32, i32, f32 = DslType("u32", 1, "int"), DslType("i32", 1, "int"), DslType("f32", 1, "float")
u64, ptr = DslType("u64", 2, "wide"), DslType("ptr", 2, "wide")
f32x2 = DslType("f32x2", 2, "pair")
mask, mask32 = DslType("mask", 2, "lanes"), DslType("mask32", 1, "lanes")
cond = DslType("cond", 0, "lanes")


class Kind:
    """An argument's kind: what its author says of it."""

    __slots__ = ("facts", "text")

    def __init__(self, text: str, **facts):
        self.text, self.facts = text, facts

    def with_(self, suffix: str, **more) -> Kind:
        """The kind with more said of it."""
        return Kind(self.text + suffix, **{**self.facts, **more})

    def multiple_of(self, m: int) -> Kind:
        """Only multiples of ``m``."""
        lo, hi = self.facts.get("lo"), self.facts.get("hi")
        if type(m) is not int or m < 2 or "multiple" in self.facts or "owned" in self.facts:
            fail(FormError, "argument-multiple", f"{self}.multiple_of({m!r}): one int, 2 or more")
        if lo is not None and -(-lo // m) * m > hi:
            fail(FormError, "argument-range", f"{self} holds no multiple of {m}")
        return self.with_(f".multiple_of({m})", multiple=m)

    def divisor(self) -> Kind:
        """A u32 the kernel divides by: its magic multiplier and shift come with it."""
        f = self.facts
        if f["kind"] != "u32" or not (f.get("lo") or 0) >= 1 or f["hi"] > 1 << 31:
            text = f"{self}.divisor(): the divisor's range is not known to be in 1 .. 2^31"
            fail(FormError, "argument-range", text, help=["u32.within(1, hi).divisor()"])
        return self.with_(".divisor()", divisor=True, bytes=16)

    @property
    def uncached(self) -> Kind:
        """The memory with every access past the L2."""
        if self.facts.get("owned") not in ("kept", "carried", "gens") or "mem" in self.facts:
            fail(FormError, "argument-kind", f"{self}.uncached: of kept, carried or gens memory")
        return self.with_(".uncached", mem="uncached")

    def __repr__(self) -> str:
        return self.text


def _own(name: str, **more) -> Kind:
    return Kind(name, kind="ptr", bytes=8, owned=name, **more)


scratch, kept, carried, gens = map(_own, ("scratch", "kept", "carried", "gens"))


def _ranked(name: str, world: int, **more) -> Kind:
    if type(world) is not int or not 2 <= world <= 8:
        fail(FormError, "argument-kind", f"{name}({world!r}): a group has 2 .. 8 ranks")
    text = f"{name}({world})"
    return Kind(text, kind="ptr", bytes=8 * (world + 1), ranks=world, **more)


def mapped(world: int) -> Kind:
    """A group's carried memory, a buffer a rank."""
    return _ranked("mapped", world, owned="mapped")


def peers(world: int) -> Kind:
    """Every rank's copy of a tensor the group shares."""
    return _ranked("peers", world)


def lib_arg(kind, library: str) -> Kind:
    """An argument a library adds and loads itself."""
    kind = kind if isinstance(kind, Kind) else kind.kind
    return kind.with_(f" ({library}'s)", library=library)


_RECORD = {
    "lo": None,
    "hi": None,
    "divisor": False,
    "multiple": 1,
    "owned": None,
    "library": None,
    "mem": None,
    "ranks": None,
    "needs": None,
}


def _end(record: dict) -> int:
    return record["offset"] + record["bytes"]


class Args:
    """A kernel's argument block: a record an argument, in keyword order."""

    __slots__ = ("_records",)

    def __init__(self, at: dict | None = None, **kinds):
        self._records: dict = {}
        at, end = at or {}, 0
        for name in {**kinds, **at}:
            kind = kinds.get(name)
            kind = kind.kind if isinstance(kind, DslType) else kind
            if not isinstance(kind, Kind):
                fail(FormError, "argument-kind", f"argument {name} has no kind: {kind!r}")
            size = kind.facts["bytes"]
            align = min(size, 8)
            offset = at.get(name, -(-end // align) * align)
            end = offset + size
            clash = [r["name"] for r in self.records() if r["offset"] < end and offset < _end(r)]
            if offset % align or clash:
                why = f"overlaps {clash[0]}" if clash else f"is not {align}-aligned"
                fail(FormError, "argument-place", f"argument {name} at byte {offset} {why}")
            self._records[name] = {"name": name, "offset": offset, **_RECORD, **kind.facts}
        numbers = [r["name"] for r in self.records() if r["kind"] != "ptr"]
        for r in self.records():
            for of in inspect.signature(r["needs"]).parameters if r["needs"] else ():
                if of not in numbers:
                    what = (
                        f"argument {r['name']}: its size is by `{of}`, which is no number of these"
                    )
                    fail(FormError, "argument-size", what, notes=[f"the numbers: {numbers}"])

    @property
    def size(self) -> int:
        """The block's bytes."""
        return max(map(_end, self.records()), default=0)

    def names(self) -> list[str]:
        """Every argument."""
        return list(self._records)

    def own(self) -> list[str]:
        """The arguments no library added."""
        return [n for n, a in self._records.items() if a["library"] is None]

    def records(self) -> list[dict]:
        """Every argument's record."""
        return list(self._records.values())

    def __getitem__(self, name: str) -> MappingProxyType:
        return MappingProxyType(self._records[name])

    def __contains__(self, name) -> bool:
        return name in self._records

    def __iter__(self):
        return iter(self._records)

    def __len__(self) -> int:
        return len(self._records)

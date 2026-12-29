"""The LDS layout: named regions, and the addresses of their elements."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace

from thin.dsl.address import Address, plus, scaled, split
from thin.dsl.expr import file_of, text
from thin.dsl.types import DslType
from thin.errors import MemError, fail

_SIZES = {
    16: "b128",
    8: "b64 u64",
    4: "u32 i32 f32 b32",
    2: "bf16 f16 u16 i16",
    1: "u8 i8 b8 e4m3 e5m2 e2m1x2 e8m0",
}
ELEMENTS = {name: size for size, names in _SIZES.items() for name in names.split()}


@dataclass(frozen=True)
class Xor:
    """A swizzle: element c along ``into`` is stored at ``c ^ ((idx[by] >> shift) & mask)``."""

    by: int
    into: int
    mask: int
    shift: int = 0

    def __str__(self) -> str:
        key = f"[{self.by}] >> {self.shift}" if self.shift else f"[{self.by}]"
        return f"[{self.into}] ^= {key} & {self.mask}"


@dataclass(eq=False)
class Group:
    """Regions one after another, or a union: regions from one start."""

    name: str
    align: int | None
    at_: int | None
    union: bool = False
    members: list = field(default_factory=list, repr=False)
    start: int = 0
    size: int = 0


@dataclass(eq=False)
class Region:
    """A named part of the LDS: an array of elements."""

    layout: Layout
    name: str
    align: int
    at_: int | None
    shape: tuple
    elem: str
    strides: tuple
    size: int
    swizzle: Xor | None
    parent: Region | None = None
    members: list = field(default_factory=list)
    """Its parts."""
    start: int = 0
    number: int = 0

    def __post_init__(self):
        self.layout.add(self)

    @property
    def base(self) -> int:
        """Its first byte; reading it ends the layout."""
        self.layout.place()
        return self.start

    @property
    def whole(self) -> list[str]:
        """The names of the regions it is part of, outermost first."""
        return [*self.parent.whole, self.parent.name] if self.parent else []

    def parts(self, *names: str) -> list[Region]:
        """The entries of the first dimension as regions of their own."""
        x = self.swizzle
        if len(names) != (self.shape or (0,))[0] or self.members or (x and 0 in (x.by, x.into)):
            fail(
                MemError,
                "bad-region",
                f"{self.name}{list(self.shape)} has no {len(names)} parts",
                notes=["one name for each entry of its first dimension, which no swizzle uses"],
            )
        x = x and Xor(x.by - 1, x.into - 1, x.mask, x.shift)
        size, *strides = self.strides
        shape = dict(shape=self.shape[1:], strides=tuple(strides), size=size, swizzle=x)
        self.members = [
            replace(self, name=name, at_=None, parent=self, members=[], **shape) for name in names
        ]
        return list(self.members)

    def stored(self, *idx) -> tuple:
        """Where the swizzle puts an element."""
        x, idx = self.swizzle, list(idx)
        if x and len(idx) > max(x.by, x.into):
            key = idx[x.by] >> x.shift if x.shift else idx[x.by]
            c, key = idx[x.into], key & x.mask
            idx[x.into] = key if type(c) is int and c == 0 else c ^ key
        return tuple(idx)

    def offset(self, *idx, swizzled: bool = True):
        """The byte an element starts at, from the region's start."""
        if len(idx) > len(self.shape):
            what = f"{self.name}{list(self.shape)} has no element {text_of(idx)}"
            fail(MemError, "bad-index", what, notes=[f"it has {len(self.shape)} dimensions"])
        total, rest = 0, 0
        for i, stride in zip(self.stored(*idx) if swizzled else idx, self.strides, strict=False):
            x, c = split(i)
            rest += c * stride
            total = plus(total, x if type(x) is int else scaled(x, stride))
        return plus(total, rest)

    def at(self, *idx) -> Address:
        """An element's address."""
        return self + self.offset(*idx)

    def pointer(self, *idx, name: str | None = None) -> Pointer:
        """A value holding an element's address."""
        x = plus(self.offset(*idx), self.base)
        return Pointer(self.layout.b.files[file_of(x)].u32(x, name=name), self, idx)

    def __add__(self, more) -> Address:
        return Address(self, 0) + more

    __radd__ = __add__

    def __repr__(self) -> str:
        return self.name


def text_of(idx) -> str:
    """An index as its author would write it."""
    return f"[{', '.join(map(text, idx))}]"


@dataclass(frozen=True)
class Pointer:
    """An element's address in a register."""

    value: object
    region: Region
    idx: tuple

    @property
    def reg(self) -> tuple:
        """The register."""
        return self.value.reg

    def at(self, *by) -> Address:
        """The element ``by`` further on, constants."""
        r, x, name = self.region, self.region.swizzle, self.value.name
        move = r.offset(*by, swizzled=False)
        keeps = type(move) is int
        if keeps and x and len(by) > min(x.by, x.into):  # the swizzle must stay what it was
            along, across = ((*by, *[0] * len(r.shape))[d] for d in (x.into, x.by))
            period = x.mask + 1
            known = len(self.idx) > max(x.by, x.into)
            keeps = known and not along % period and not across % (period << x.shift)
        if not keeps:
            fail(
                MemError,
                "bad-move",
                f"`{name}` cannot move by {text_of(by)}",
                notes=[
                    "a pointer moves by constants"
                    + (f", and by none that change what the swizzle {x} does" if x else "")
                ],
                help=[f"{r.name}.at(..) of the whole index, or another pointer"],
            )
        k = self.idx[0] + by[0] if by and self.idx and type(self.idx[0]) is int else -1
        if 0 <= k < len(r.members):
            r = r.members[k]
        return Address(r, plus(self.value, move - r.base), f"{r.name}: {name} + {move}")


class Layout:
    """A kernel's LDS."""

    def __init__(self, b, budget: int | None, made: list):
        self.b, self.budget, self._made = b, budget, made
        self.regions: dict[str, Region] = {}
        self._root = Group("the layout", None, None)
        self._open, self._placed = [self._root], False

    def add(self, region: Region) -> None:
        """Takes a new region in."""
        if region.name in self.regions:
            fail(MemError, "bad-region", f"region {region.name} is declared twice")
        if self._placed:
            what = f"region {region.name} comes after the layout's size or a base was read"
            fail(MemError, "bad-region", what)
        region.number = len(self.regions)
        self.regions[region.name] = region
        if region.parent is None:
            self._open[-1].members.append(region)

    def region(
        self,
        name: str,
        shape=(),
        elem="u8",
        *,
        pitch=None,
        nbytes: int | None = None,
        align: int | None = None,
        at: int | None = None,
        swizzle: Xor | None = None,
    ) -> Region:
        """Declares a region of ``shape`` elements, row by row."""

        def check(good, what):
            if not good:
                fail(MemError, "bad-region", f"region {name}: {what}")

        elem = elem.name if isinstance(elem, DslType) else elem
        check(elem in ELEMENTS, f"{elem!r} is no element: {', '.join(ELEMENTS)}")
        shape, unit, n = tuple(shape), ELEMENTS[elem], len(shape)
        given = pitch if isinstance(pitch, dict) else {} if pitch is None else {n - 2: pitch}
        check(min(shape, default=1) > 0, f"shape {list(shape)}")
        check(n > 1 or not (given or swizzle), "a pitch or a swizzle is of two dimensions or more")
        given = {d % n: p for d, p in given.items()}
        strides, row = [], unit
        for d in reversed(range(n)):
            stride = given.get(d, row)
            what = f"pitch {stride} of dimension {d}, whose entries have {row} bytes"
            check(stride >= row and stride % unit == 0, what)
            strides.insert(0, stride)
            row = shape[d] * stride
        own = row if n else 0
        size = nbytes or own
        check(size >= max(own, 1), f"{size} bytes for a shape of {own}")
        x = swizzle and Xor(swizzle.by % n, swizzle.into % n, swizzle.mask, swizzle.shift)
        if x:
            period = x.mask + 1
            good = x.mask > 0 and x.mask & period == 0 and shape[x.into] % period == 0
            what = f"swizzle {x}: two dimensions, and a mask 2^k - 1 with 2^k dividing `into`"
            check(good and x.by != x.into, what)
        return Region(self, name, align or 16, at, shape, elem, tuple(strides), size, x)

    @contextlib.contextmanager
    def _group(self, group: Group):
        self._open[-1].members.append(group)
        self._open.append(group)
        try:
            yield self
        finally:
            self._open.pop()

    def struct(self, name: str = "struct", *, align=None, at=None):
        """The regions declared in the block follow one another."""
        return self._group(Group(name, align, at))

    def union(self, name: str = "union", *, align=None, at=None):
        """The regions declared in the block share their start: arms, never live together."""
        return self._group(Group(name, align, at, union=True))

    def place(self) -> None:
        """Gives every region its bytes, once."""
        if self._placed:
            return
        self._placed = True
        self._put(self._root, 0)
        size, room = self._root.size, self.b.target.lds_max
        most = room if self.budget is None else min(self.budget, room)
        if size > most:
            whose = "its budget" if most < room else "a workgroup"
            what = f"the layout takes {size} bytes of LDS, and {whose} has {most}"
            fail(MemError, "lds-size", what, place=self._made, notes=self.table())

    def _put(self, node, cursor: int) -> int:
        """Places a node at the first place from ``cursor``; returns its end."""
        align = _align(node)
        node.start = -(-cursor // align) * align if node.at_ is None else node.at_
        if isinstance(node, Region):
            for k, part in enumerate(node.members):
                part.at_ = node.start + k * node.strides[0]
                self._put(part, 0)
            return node.start + node.size
        end, before = node.start, None
        for m in node.members:
            stop = self._put(m, node.start if node.union else end)
            if m.start < end and not node.union:
                what = f"{m.name} [{m.start}, {stop}) starts inside {before.name}"
                how = ["regions that share bytes are arms of a union"]
                fail(MemError, "lds-overlap", what, place=self._made, help=how)
            end, before = max(end, stop), m
        node.size = end - node.start
        return end

    @property
    def size(self) -> int:
        """Its bytes; reading them ends the layout."""
        self.place()
        return self._root.size

    def table(self) -> list[str]:
        """The layout, a line a region."""
        of = f" of {self.budget}" if self.budget else ""
        out = [f"lds: {self.size} B{of}", f"{'offset':>8} {'size':>7}  region"]

        def show(node, depth):
            line = f"{node.start:>8} {node.size:>7}  {'  ' * depth}{node.name}"
            if isinstance(node, Region):
                strides = " x ".join(map(str, node.strides))
                line += f" {list(node.shape)} {node.elem}, strides {strides}" if node.shape else ""
                line += f", swizzle {node.swizzle}" if node.swizzle else ""
            elif node.union:
                line += ": one at a time"
            out.append(line)
            for m in node.members:
                show(m, depth + 1)

        for m in self._root.members:
            show(m, 0)
        return out


def _align(node) -> int:
    return node.align or max(map(_align, node.members), default=1)

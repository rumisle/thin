"""The LDS layout, and addresses of every memory as formulas."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

from thin.dsl.expr import Expr, Tree, binary, file_of, mul24, text
from thin.dsl.lower import M0
from thin.dsl.types import DslType, i32, u32
from thin.errors import ExprError, MemError, fail

# --- Formulas of bytes ------------------------------------------------------------------


def plus(a, b):
    """``a + b`` of ints and formulas."""
    if type(a) is int and type(b) is int:
        return a + b
    if type(a) is int:
        a, b = b, a
    if type(b) is int and b <= 0:
        return a - -b if b else a
    return a + b


def split(x):
    """A formula as one without its constant part, and that constant."""
    if type(x) is int:
        return 0, x
    if isinstance(x, Tree) and x.type.sort == "int":
        a, b = x.args[0], x.args[-1]
        if x.op == "add":
            (p, m), (q, n) = split(a), split(b)
            return plus(p, q), m + n
        if x.op == "sub" and type(b) is int:
            p, m = split(a)
            return p, m - b
        if x.op in ("mul", "shl") and type(b) is int:
            p, m = split(a)
            if m:
                by = b if x.op == "mul" else 1 << b
                return 0 if type(p) is int else binary(x.op, p, b), m * by
    return x, 0


def scaled(x, by: int):
    """``x * by``, a constant factor of ``x`` taken into it."""
    if isinstance(x, Tree) and x.op in ("mul", "shl") and type(x.args[1]) is int:
        k = x.args[1]
        x, by = x.args[0], by * k if x.op == "mul" else by << k
    return x * by if by & (by - 1) == 0 else mul24(x, by)


# --- The layout -------------------------------------------------------------------------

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


class Region:
    """A named part of the LDS: an array of elements."""

    def __init__(self, layout, name, shape, elem, strides, size, align, at, swizzle, parent=None):
        self.layout, self.name, self.shape, self.elem = layout, name, shape, elem
        self.strides, self.size, self.align, self.at_ = strides, size, align, at
        self.swizzle, self.parent, self.children = swizzle, parent, []
        self.start, self.number = 0, len(layout.regions)
        layout.add(self)

    @property
    def base(self) -> int:
        """Its first byte; reading it ends the layout."""
        self.layout.place()
        return self.start

    def parts(self, *names: str) -> list[Region]:
        """The entries of the first dimension as regions of their own."""
        x = self.swizzle
        if len(names) != (self.shape or (0,))[0] or self.children or (x and 0 in (x.by, x.into)):
            fail(
                MemError,
                "bad-region",
                f"{self.name}{list(self.shape)} has no {len(names)} parts",
                notes=["one name for each entry of its first dimension, which no swizzle uses"],
            )
        inner = x and Xor(x.by - 1, x.into - 1, x.mask, x.shift)
        for name in names:
            part = Region(
                self.layout,
                name,
                self.shape[1:],
                self.elem,
                self.strides[1:],
                self.strides[0],
                self.align,
                None,
                inner,
                self,
            )
            self.children.append(part)
        return list(self.children)

    def tags(self) -> list[str]:
        """The regions a wait on it is about: itself, its whole and its parts."""
        return [r.name for r in (self, self.parent, *self.children) if r]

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
            fail(
                MemError,
                "bad-index",
                f"{self.name}{list(self.shape)} takes {len(self.shape)} "
                f"indices at most, not {len(idx)}",
            )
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
        made = self.layout.b.files[file_of(x)].u32(x, name=name)
        return Pointer(made, self, idx)

    def __add__(self, more) -> Address:
        return Address(self, 0) + more

    __radd__ = __add__

    def __repr__(self) -> str:
        return self.name


class Address:
    """A byte of a region."""

    __slots__ = ("offset", "region", "text")

    def __init__(self, region: Region, offset, text: str | None = None):
        self.region, self.offset, self.text = region, offset, text

    def __add__(self, more) -> Address:
        if isinstance(more, (Region, Address)):
            fail(MemError, "two-addresses", f"`{self}` + `{more}` adds two addresses")
        same = type(more) is int and more == 0
        return self if same else Address(self.region, plus(self.offset, more))

    __radd__ = __add__

    def __sub__(self, less) -> Address:
        return Address(
            self.region, plus(self.offset, -less) if type(less) is int else self.offset - less
        )

    def __repr__(self) -> str:
        if self.text or (type(self.offset) is int and self.offset == 0):
            return self.text or self.region.name
        return f"{self.region.name} + {text(self.offset)}"


class Pointer:
    """An element's address in a register."""

    __slots__ = ("idx", "region", "value")

    def __init__(self, value, region: Region, idx: tuple):
        self.value, self.region, self.idx = value, region, idx

    @property
    def reg(self) -> tuple:
        """The register."""
        return self.value.reg

    def at(self, *by) -> Address:
        """The element ``by`` further on, constants."""
        r, name = self.region, self.value.name
        move = r.offset(*by, swizzled=False)
        x = r.swizzle
        if type(move) is not int:
            fail(
                MemError,
                "bad-move",
                f"`{name}` moves by constants, not by `{text(move)}`",
                help=[f"{r.name}.at(..) of the whole index, or another pointer"],
            )
        if x and len(by) > min(x.by, x.into):
            along, across = ((*by, *[0] * len(r.shape))[d] for d in (x.into, x.by))
            keep = x.mask + 1
            if len(self.idx) <= max(x.by, x.into) or along % keep or across % (keep << x.shift):
                fail(
                    MemError,
                    "bad-move",
                    f"moving `{name}` by {by} changes what {r.name}'s swizzle ({x}) does",
                    help=[f"{r.name}.at(..) of the whole index"],
                )
        k = self.idx[0] + by[0] if by and self.idx and type(self.idx[0]) is int else -1
        if 0 <= k < len(r.children):
            r = r.children[k]
        return Address(r, plus(self.value, move - r.base), f"{r.name}: {name} + {move}")

    def __repr__(self) -> str:
        return repr(self.value)


@dataclass
class _Group:
    """Regions one after another, or a union: regions from one start."""

    name: str
    union: bool = False
    align: int | None = None
    at_: int | None = None
    members: list = field(default_factory=list)
    start: int = 0
    size: int = 0


class Layout:
    """A kernel's LDS."""

    def __init__(self, b, budget: int | None, made: list):
        self.b, self.budget, self._made = b, budget, made
        self.regions: dict[str, Region] = {}
        self._root = _Group("the layout")
        self._open, self._placed = [self._root], False

    def add(self, region: Region) -> None:
        """Takes a new region in."""
        if self._placed or region.name in self.regions:
            why = (
                "is declared twice"
                if region.name in self.regions
                else ("comes after the layout's size or a base was read")
            )
            fail(MemError, "bad-region", f"region {region.name} {why}")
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
        nbytes=None,
        align=None,
        at=None,
        swizzle: Xor | None = None,
    ) -> Region:
        """Declares a region of ``shape`` elements, row by row."""

        def wrong(what, **more):
            fail(MemError, "bad-region", f"region {name}: {what}", **more)

        elem = elem.name if isinstance(elem, DslType) else elem
        if elem not in ELEMENTS:
            wrong(f"no element {elem!r}", help=[", ".join(ELEMENTS)])
        shape, unit, n = tuple(shape), ELEMENTS[elem], len(shape)
        given = pitch if isinstance(pitch, dict) else {} if pitch is None else {n - 2: pitch}
        given = {d % n: p for d, p in given.items()} if n > 1 else given
        if min(shape, default=1) < 1 or (given and n < 2):
            wrong(f"shape {list(shape)} with pitch {pitch}")
        strides = [unit] * n
        for d in reversed(range(n - 1)):
            row = shape[d + 1] * strides[d + 1]
            strides[d] = given.get(d, row)
            if strides[d] < row or strides[d] % unit:
                wrong(f"pitch {strides[d]} of dimension {d}, whose entries have {row} bytes")
        own = shape[0] * strides[0] if shape else 0
        size = nbytes or own
        if size < max(own, 1):
            wrong(f"{size} bytes for a shape of {own}")
        x = swizzle and Xor(swizzle.by % n, swizzle.into % n, swizzle.mask, swizzle.shift)
        if x and (
            x.by == x.into or x.mask < 1 or x.mask & (x.mask + 1) or shape[x.into] % (x.mask + 1)
        ):
            wrong(
                f"swizzle {x} on {list(shape)}",
                notes=[
                    "two dimensions, and a mask one less than a power of two that divides `into`"
                ],
            )
        return Region(self, name, shape, elem, tuple(strides), size, align or 16, at, x)

    @contextlib.contextmanager
    def _group(self, name, union, align, at):
        group = _Group(name or ("union" if union else "struct"), union, align, at)
        self._open[-1].members.append(group)
        self._open.append(group)
        try:
            yield self
        finally:
            self._open.pop()

    def struct(self, name=None, *, align=None, at=None):
        """The regions declared in the block follow one another."""
        return self._group(name, False, align, at)

    def union(self, name=None, *, align=None, at=None):
        """The regions declared in the block share their start: arms, never live together."""
        return self._group(name, True, align, at)

    def place(self) -> None:
        """Gives every region its bytes, once."""
        if self._placed:
            return
        self._placed = True
        self._put(self._root, 0)
        for r in self.regions.values():
            if r.parent:
                r.start = r.parent.start + r.parent.children.index(r) * r.parent.strides[0]
        most = self.budget or self.b.target.lds
        if self._root.size > most:
            what = "its budget" if self.budget else "a workgroup"
            fail(
                MemError,
                "lds-size",
                f"the layout takes {self._root.size} bytes of LDS, and {what} has {most}",
                place=self._made,
                notes=self.table(),
            )

    def _put(self, node, cursor: int) -> int:
        """Places a node at the first place from ``cursor``; returns its end."""
        align = node.align or max((_align(m) for m in node.members), default=1)
        node.start = -(-cursor // align) * align if node.at_ is None else node.at_
        if isinstance(node, Region):
            return node.start + node.size
        end, before = node.start, None
        for m in node.members:
            stop = self._put(m, node.start if node.union else end)
            if m.start < end and not node.union:
                fail(
                    MemError,
                    "lds-overlap",
                    f"{m.name} [{m.start}, {stop}) starts inside {before.name}",
                    place=self._made,
                    help=["regions that share bytes are arms of a union"],
                )
            end, before = max(end, stop), m
        node.size = end - node.start
        return end

    @property
    def size(self) -> int:
        """Its bytes; reading them ends the layout."""
        self.place()
        return self._root.size

    def leaves(self) -> list[Region]:
        """The regions declared, without their parts."""
        return [r for r in self.regions.values() if r.parent is None]

    def table(self) -> list[str]:
        """The layout, a line a region."""
        of = f" of {self.budget}" if self.budget else ""
        out = [f"lds: {self.size} B{of}", f"{'offset':>8} {'size':>7}  region"]

        def show(node, depth):
            line = f"{node.start:>8} {node.size:>7}  {'  ' * depth}{node.name}"
            if isinstance(node, Region):
                by = " x ".join(map(str, node.strides))
                line += f" {list(node.shape)} {node.elem}, strides {by}" if node.shape else ""
                line += f", swizzle {node.swizzle}" if node.swizzle else ""
            elif node.union:
                line += ": one at a time"
            out.append(line)
            for m in node.children if isinstance(node, Region) else node.members:
                show(m, depth + 1)

        for m in self._root.members:
            show(m, 0)
        return out


def _align(node) -> int:
    if node.align:
        return node.align
    return max((_align(m) for m in node.members), default=1)


# --- Addresses into registers and fields ------------------------------------------------


def _fields(ins, **more):
    """An instruction's fields without its offset, with ``more``."""
    out = {k: v for k, v in (ins.fields or {}).items() if k not in ("offset", "ordered")}
    out.update((k, v) for k, v in more.items() if v)
    return out or None


def _said(what: str, comment: str) -> str:
    return f"{what}: {comment}" if comment else what


def _immediate(ins) -> int:
    return (ins.fields or {}).get("offset", 0)


def _register(b, kind: str, x, c: int):
    """``x + c`` as a VGPR and what the instruction's offset field holds."""
    low, high = b.target.offsets[kind]
    if not low <= c <= high:
        x, c = plus(x, c), 0
    if isinstance(x, Expr) and not isinstance(x, Tree) and x.file == "v" and x.type.sort == "int":
        return x.reg, c
    if isinstance(x, Expr) and x.type is i32:
        x = u32(x)
    return b.v.u32(x, name="adr").reg, c


def access(b, ins):
    """An LDS access: its region's base and a formula's constant go into the offset field."""
    k = next(k for k, a in enumerate(ins.args) if type(a) is Address)
    to = ins.args[k]
    x, c = split(to.offset)
    reg, c = _register(b, "ds", x, c + to.region.base + _immediate(ins))
    args = (*ins.args[:k], reg, *ins.args[k + 1 :])
    what = str(to + _immediate(ins))
    extra = {"access": (to.region.number, what, (ins.fields or {}).get("ordered", ""))}
    return args, _fields(ins, offset=c), _said(what, ins.comment), extra


def _pointer_and_rest(x):
    """A 64-bit sum as its scalar pointer and the 32-bit terms."""
    terms, pointers, rest = [x], [], 0
    while terms:
        t = terms.pop()
        if isinstance(t, Tree) and t.op == "add" and t.type.sort == "wide":
            terms += reversed(t.args)
        elif isinstance(t, Expr) and t.type.sort == "wide":
            pointers.append(t)
        else:
            rest = plus(rest, t)
    if len(pointers) != 1 or isinstance(pointers[0], Tree) or pointers[0].file != "s":
        fail(
            ExprError,
            "bad-address",
            f"`{text(x)}` is no scalar pointer plus u32 terms",
            help=["add it up into a pointer first: p = S.ptr(..)"],
        )
    return pointers[0], rest


def _global_parts(b, ins, addr, base):
    """The address register, the base, the offset field and what they add up to."""
    if base is None and isinstance(addr, Expr) and not isinstance(addr, Tree) and addr.file == "v":
        return addr.reg, ("off", 0), _immediate(ins), ""
    said = ""
    if base is None:
        base, addr = _pointer_and_rest(addr)
        said = base.name
    if type(addr) is int or isinstance(addr, Tree):
        what = text(plus(addr, _immediate(ins)))
        said = f"{said} + {what}" if said else what
    x, c = split(addr)
    reg, c = _register(b, "global", x, c + _immediate(ins))
    return reg, base.reg, c, said


def split_global(b, ins):
    """A global access: a scalar pointer as the base, the rest a VGPR and the offset field."""
    data, addr, base = ins.args
    reg, base, c, said = _global_parts(b, ins, addr, base)
    args = (data, reg, base) if ".load." in ins.op else (reg, data, base)
    comment = _said(said, ins.comment) if said else ins.comment
    return args, _fields(ins, offset=c), comment, None


def _buffer_parts(b, ins, voffset, desc, soffset):
    c = _immediate(ins)
    if voffset is None:
        reg = ("off", 0)
    else:
        x, more = split(voffset)
        c += more
        if not 0 <= c <= b.target.offsets["buffer"][1]:
            soffset, c = b.s.u32(plus(soffset, c), name="soff"), 0
        reg, c = _register(b, "buffer", x, c)
    soffset = soffset if type(soffset) is int else soffset.reg
    return (reg, desc.reg, soffset), {"offen": voffset is not None, "offset": c}


def split_buffer(b, ins):
    """A buffer access: an offset past its field goes into the scalar offset."""
    data, *where = ins.args
    parts, fields = _buffer_parts(b, ins, *where)
    return (data, *parts), _fields(ins, **fields), ins.comment, None


def split_scalar(b, ins):
    """A scalar access: the offset a constant that fits, or an SGPR."""
    data, base, offset = ins.args
    said = ""
    if isinstance(base, Tree):
        base, rest = _pointer_and_rest(base)
        offset = plus(rest, offset)
        said = f"{base.name} + {text(offset)}"
    low, high = b.target.offsets["smem"]
    if type(offset) is not int or not low <= offset <= high:
        offset = (
            b.s.u32(offset, name="soff").reg
            if type(offset) is int or isinstance(offset, Tree)
            else offset.reg
        )
    comment = _said(said, ins.comment) if said else ins.comment
    return (data, base.reg, offset), _fields(ins), comment, None


def dma(b, ins):
    """A load into the LDS: M0 and the instruction's offset field are where in it."""
    to, addr, *where = ins.args
    what = str(to)
    if ins.op.startswith("global"):
        reg, base, c, _ = _global_parts(b, ins, addr, *where)
        parts, fields = (reg, base), {"offset": c}
    else:
        parts, fields = _buffer_parts(b, ins, addr, *where)
        fields["lds"] = True
    x, c = split(to.offset)
    if file_of(x) == "v":
        fail(
            MemError,
            "lane-address",
            f"`{what}` differs from lane to lane: a load into the LDS "
            "goes to one place, each lane's data after the lane's before it",
        )
    m0 = plus(x, c + to.region.base - fields["offset"])  # (the hardware adds the field to it)
    if type(m0) is int and m0 < 0:
        fail(
            MemError,
            "bad-address",
            f"`{what}` starts below the offset {fields['offset']}, which moves the LDS address too",
            help=["add the offset to the memory address"],
        )
    b.lower(m0, M0, u32)
    extra = {"access": (to.region.number, what, "")}
    return parts, _fields(ins, **fields), _said(what, ins.comment), extra

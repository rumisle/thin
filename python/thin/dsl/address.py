"""Addresses as formulas, and how an instruction holds one: a register, and its offset field."""

from __future__ import annotations

from thin.dsl.expr import Expr, Tree, binary, file_of, mul24, text
from thin.dsl.lower import M0
from thin.dsl.types import i32, u32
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


def pointer_and_rest(x):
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


# --- An instruction's address operands --------------------------------------------------


class Address:
    """A byte of a region of the LDS."""

    __slots__ = ("offset", "region", "text")

    def __init__(self, region, offset, text: str | None = None):
        self.region, self.offset, self.text = region, offset, text

    def __add__(self, more) -> Address:
        if not isinstance(more, (int, Expr)):
            fail(MemError, "two-addresses", f"`{self}` + `{more}` adds two addresses")
        same = type(more) is int and more == 0
        return self if same else Address(self.region, plus(self.offset, more))

    __radd__ = __add__

    def __sub__(self, less) -> Address:
        return self + -less if type(less) is int else Address(self.region, self.offset - less)

    def __repr__(self) -> str:
        if self.text or (type(self.offset) is int and self.offset == 0):
            return self.text or self.region.name
        return f"{self.region.name} + {text(self.offset)}"


class Offset:
    """The bytes past a pointer or a descriptor; ``base`` names the pointer it was written with."""

    __slots__ = ("base", "space", "x")

    def __init__(self, space: str, x, base: str = ""):
        self.space, self.x, self.base = space, x, base


ADDRESSES = {Address, Offset}


def _held(b, space: str, x, c: int):
    """``x + c`` as an operand, and what is left for the instruction's offset field."""
    low, high = b.target.offsets[space]
    if space == "smem":  # reads a constant or a register, not both
        if type(x) is int and low <= x + c <= high:
            return x + c, 0
        x, c = plus(x, c), 0
        plain = isinstance(x, Expr) and not isinstance(x, Tree)
        return (x if plain else b.s.u32(x, name="soff")).reg, c
    if not low <= c <= high:
        x, c = plus(x, c), 0
    if isinstance(x, Expr) and not isinstance(x, Tree) and x.file == "v" and x.type.sort == "int":
        return x.reg, c
    if isinstance(x, Expr) and x.type is i32:
        x = u32(x)
    return b.v.u32(x, name="adr").reg, c


def place(b, ins) -> tuple:
    """An instruction's operands, fields, comment and extra with its addresses put in registers.

    An address in the LDS is a register too, but where another memory is loaded into the LDS: then
    M0 and the instruction's offset field, which moves both addresses, are where in it.
    """
    args, fields, extra, what = list(ins.args), dict(ins.fields or {}), ins.extra, ""
    c, ordered = fields.pop("offset", 0), fields.pop("ordered", "")
    at = {type(a): k for k, a in enumerate(args)}
    k, m = at.get(Address), at.get(Offset)
    if m is not None:
        there = args[m]
        x, more = split(there.x)
        args[m], left = _held(b, there.space, x, c + more)
        what = there.base and f"{there.base} + {text(plus(there.x, c))}"
        c = left
    if k is not None:
        to = args[k] if m is not None else args[k] + c
        extra = {**(extra or {}), "access": (to.region.number, str(to), ordered)}
        x, more = split(to.offset)
        more += to.region.base
        if m is None:
            args[k], c = _held(b, "ds", x, more)
        else:
            _into_m0(b, to, plus(x, more - c))
            del args[k]
        what = str(to)
    if c:
        fields["offset"] = c
    return args, fields or None, ": ".join(filter(None, (what, ins.comment))), extra


def _into_m0(b, to: Address, start) -> None:
    if file_of(start) == "v":
        fail(
            MemError,
            "lane-address",
            f"`{to}` differs from lane to lane: a load into the LDS "
            "goes to one place, each lane's data after the lane's before it",
        )
    if type(start) is int and start < 0:
        fail(
            MemError,
            "bad-address",
            f"`{to}` is below the load's offset field, which moves the LDS address too",
            help=["add the offset to the memory address"],
        )
    b.lower(start, M0, u32)

"""Values and the register files that make them."""

from __future__ import annotations

import re

from thin.dsl.expr import INFIX, MIRROR, Expr, _divide, binary
from thin.dsl.types import f32, f32x2, i32, mask, ptr, u32, u64
from thin.errors import AssignError, ExprError, FormError, fail

_NAME = re.compile(r"[A-Za-z0-9_.]+")


class TypedValue(Expr):
    """Registers the author named: a whole value, or a view of a part."""

    __slots__ = ("b", "divisor", "file", "n", "name", "reg", "type")

    def __init__(self, b, file: str, ty, n: int, name: str, reg: tuple, divisor=False):
        self.b, self.file, self.type, self.n, self.name = b, file, ty, n, name
        self.reg, self.divisor = reg, divisor

    def view(self, ty, at: int, dwords: int, part: str, divisor=False) -> TypedValue:
        """``dwords`` registers from ``at`` on, read as ``ty``."""
        reg = (self.reg[0], self.reg[1] + at, dwords, 0)
        return TypedValue(
            self.b, self.file, ty, dwords // ty.dwords, self.name + part, reg, divisor
        )

    @property
    def width(self) -> int:
        """Its dwords."""
        return self.reg[2]

    @property
    def sub(self) -> int:
        """Its first dword in the value it is a part of."""
        return self.reg[1]

    def __getitem__(self, k) -> TypedValue:
        w = self.type.dwords
        if type(k) is int:
            if not -self.n <= k < self.n:
                raise IndexError(f"{self.name}[{k}]: {self.n} elements")
            k %= self.n
            return self.view(self.type, k * w, w, f"[{k}]")
        lo, hi, step = k.indices(self.n)
        if step != 1 or hi <= lo:
            raise IndexError(
                f"{self.name}[{k.start}:{k.stop}:{k.step}]: one element or more, in a row"
            )
        return self.view(self.type, lo * w, (hi - lo) * w, f"[{lo}:{hi}]")

    def __setitem__(self, k, x) -> None:
        self.b.assign(self if k is Ellipsis else self[k], x)

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        return (self[k] for k in range(self.n))

    def _half(self, k: int, name: str) -> TypedValue:
        if self.reg[2] != 2 or self.n != 1:
            fail(ExprError, "no-halves", f"{self.name}.{name}: `{self.name}` is no 64-bit value")
        return self.view(f32 if self.type is f32x2 else u32, k, 1, "." + name)

    @property
    def lo(self) -> TypedValue:
        """The low dword."""
        return self._half(0, "lo")

    @property
    def hi(self) -> TypedValue:
        """The high dword."""
        return self._half(1, "hi")

    @property
    def mul(self) -> TypedValue:
        """A divisor's magic multiplier."""
        return self.view(u32, 1, 1, ".mul")

    @property
    def shr(self) -> TypedValue:
        """A divisor's shift."""
        return self.view(u32, 2, 1, ".shr")

    def __repr__(self) -> str:
        name = self.b.values[self.reg[0]][5]
        k = sum(v[5] == name for v in self.b.values[: self.reg[0] + 1])
        return f"{self.file}:{name}#{k}{self.name.removeprefix(name)}"


def _update(op: str):
    def update(self, other):
        self.b.assign(self, binary(op, self, other))
        return self

    return update


for _op in set(INFIX) - set(MIRROR) - {"div", "mod"}:
    _name = {"shl": "lshift", "shr": "rshift"}.get(_op, _op)
    setattr(TypedValue, f"__i{_name}__", _update(_op))


def _update_divided(op: str):
    def update(self, d):
        self.b.assign(self, _divide(op, self, d))
        return self

    return update


TypedValue.__ifloordiv__ = _update_divided("div")
TypedValue.__imod__ = _update_divided("mod")


class RegFile:
    """A register file: makes values, which the compiler places."""

    __slots__ = ("b", "covered", "letter", "limit")

    def __init__(self, b, letter: str, limit: int):
        self.b, self.letter, self.limit, self.covered = b, letter, limit, set()

    def make(self, ty, n: int, name, at=None, same_as=None) -> TypedValue:
        """A value of ``n`` elements, nothing written into it."""
        if type(n) is not int or n < 1:
            fail(FormError, "bad-value", f"a value of n={n!r} elements")
        if name is not None and not _NAME.fullmatch(name):
            fail(FormError, "bad-value", f"name {name!r}: letters, digits, _ and . only")
        if (ty.sort == "lanes" and self.letter != "s") or (ty is f32x2 and self.letter == "s"):
            home = "S" if ty.sort == "lanes" else "V"
            text = f"{'an' if ty is f32x2 else 'a'} {ty} in the {self.letter} file"
            fail(FormError, "wrong-file", text, help=[f"{home}.{ty}(..)"])
        if self.limit == 0:
            text = f"{self.b.target.name} has no {self.letter} registers"
            fail(AssignError, "no-registers", text)
        name, w = name or "t", n * ty.dwords
        share = None
        if same_as is not None:
            r = same_as.reg
            if same_as.file != self.letter or r[1] or r[2] != w or self.b.values[r[0]][1] != w:
                text = f"{name} cannot share {same_as.name}'s registers"
                note = [f"same_as= takes a whole value of the {self.letter} file with {w} dwords"]
                fail(AssignError, "bad-share", text, notes=note)
            share = r[0]
        values = self.b.values
        reg = (len(values), 0, w, 0)
        values.append((self.letter, w, 4 if w > 3 else 1 if w == 1 else 2, at, share, name))
        value = TypedValue(self.b, self.letter, ty, n, name, reg)
        if name in self.covered:
            self.b.undefined(value, why="the lanes written are the lanes read")
        return value

    def _written(self, ty, init, n, name, at, same_as) -> TypedValue:
        value = self.make(ty, n, name, at, same_as)
        if init is not None:
            for e in value if n > 1 else (value,):
                self.b.assign(e, init)
        return value

    def u32(self, init=None, *, n=1, name=None, at=None, same_as=None) -> TypedValue:
        """A u32 value."""
        return self._written(u32, init, n, name, at, same_as)

    def i32(self, init=None, *, n=1, name=None, at=None, same_as=None) -> TypedValue:
        """An i32 value."""
        return self._written(i32, init, n, name, at, same_as)

    def f32(self, init=None, *, n=1, name=None, at=None, same_as=None) -> TypedValue:
        """An f32 value."""
        return self._written(f32, init, n, name, at, same_as)

    def u64(self, init=None, *, n=1, name=None, at=None, same_as=None) -> TypedValue:
        """A u64 value."""
        return self._written(u64, init, n, name, at, same_as)

    def ptr(self, init=None, *, n=1, name=None, at=None, same_as=None) -> TypedValue:
        """An address."""
        return self._written(ptr, init, n, name, at, same_as)

    def f32x2(self, init=None, *, n=1, name=None, at=None, same_as=None) -> TypedValue:
        """A pair of f32."""
        return self._written(f32x2, init, n, name, at, same_as)

    def mask(self, init=None, *, name=None, at=None, same_as=None) -> TypedValue:
        """A lane mask."""
        ty = self.b.mask_type if self.letter == "s" else mask
        return self._written(ty, init, 1, name, at, same_as)

    def lanes_covered(self, *names: str) -> None:
        """Values made with these names from here on are read only in the lanes that wrote them."""
        self.covered.update(names)

    def __repr__(self) -> str:
        return f"<file {self.letter}>"

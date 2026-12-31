"""Expressions: formulas over values and constants. Nothing here emits an instruction."""

from __future__ import annotations

import builtins

from thin.dsl.types import DslType, cond, f32, f32x2, i32, ptr, u32, u64
from thin.errors import ExprError, fail
from thin.target import target

__all__ = """
    Tree across all any bf16 bf16_hi bf16_lo cvt_f32 cvt_i32 cvt_u32 exp2 first first_lane fma
    lane_read lane_write log2 mad24 magic max max3 med3 min min3 mul24 mul_wide mulhi op pack2
    pair pk_bf16 popcount rank rcp rsq scan select shuffle sqrt unpack unpack2
""".split()

M32 = 0xFFFF_FFFF

INFIX = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "and": "&",
    "or": "|",
    "xor": "^",
    "shl": "<<",
    "shr": ">>",
    "div": "//",
    "mod": "%",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "eq": "==",
    "ne": "!=",
}
MIRROR = {"lt": "gt", "gt": "lt", "le": "ge", "ge": "le", "eq": "eq", "ne": "ne"}
"""The compares, each with its operands exchanged."""
_OPPOSITE = {"lt": "ge", "ge": "lt", "le": "gt", "gt": "le", "eq": "ne", "ne": "eq"}


def _forward(op):
    return lambda self, other: binary(op, self, other)


def _backward(op):
    return lambda self, other: binary(op, other, self)


class Expr:
    """What the operators work on: a value, a named mask or a formula."""

    __slots__ = ()

    n = 1
    """Its elements."""

    __hash__ = object.__hash__

    def __bool__(self):
        fail(
            ExprError,
            "not-a-bool",
            f"`{text(self)}` is known when the kernel runs, not when Python builds it",
            help=[
                "to branch on it: with b.when(c)",
                "to choose a value by it: select(c, x, y)",
                "to join compares: (a < b) & (b < c)",
            ],
        )


METHODS = {op: op for op in INFIX if op not in MIRROR}
METHODS |= {"shl": "lshift", "shr": "rshift", "div": "floordiv"}
"""What Python calls an operator's method."""
for _op, _name in METHODS.items():
    setattr(Expr, f"__{_name}__", _forward(_op))
    setattr(Expr, f"__r{_name}__", _backward(_op))
for _op in MIRROR:
    setattr(Expr, f"__{_op}__", lambda self, other, op=_op: _compare(op, self, other))
Expr.__invert__ = lambda self: _invert(self)
Expr.__neg__ = lambda self: Tree("neg", _operation("neg", self), "v", (self,))
Expr.__abs__ = lambda self: Tree("abs", _operation("abs", self), "v", (self,))


class Named(Expr):
    """A register the hardware names; VCC and EXEC are lane masks."""

    __slots__ = ("file", "name", "reg", "type")

    def __init__(self, name: str):
        self.name, self.reg, self.file = name, (name, 0), "s"
        self.type = cond if name in ("vcc", "exec") else u32

    def __repr__(self) -> str:
        return self.name


class Tree(Expr):
    """An operator over operands."""

    __slots__ = ("args", "file", "op", "type", "val")

    def __init__(self, op: str, ty: DslType, file: str, args: tuple, val=None):
        self.op, self.type, self.file, self.args, self.val = op, ty, file, args, val

    def __repr__(self) -> str:
        return text(self)


def text(x, nested: bool = False) -> str:
    """An expression as its author would write it."""
    if not isinstance(x, Tree):
        if isinstance(x, Expr):
            return x.name
        return hex(x) if type(x) is int and abs(x) >= 4096 else repr(x)
    sign = INFIX.get(x.op)
    if sign:
        s = f"{text(x.args[0], True)} {sign} {text(x.args[1], True)}"
        if x.op in MIRROR and x.val[1]:
            return f"~({s})"
        return f"({s})" if nested else s
    if x.op == "not":
        return f"~{text(x.args[0], True)}"
    if x.op == "neg":
        return f"-{text(x.args[0], True)}"
    if x.op == "cast":
        return f"{x.type}({text(x.args[0])})"
    name, more = (x.val[0], ()) if x.op == "op" else (x.op, x.val or ())
    return f"{name}({', '.join([text(a) for a in x.args] + [str(m) for m in more])})"


def type_of(x) -> DslType | None:
    """An operand's type, or None for a constant."""
    if isinstance(x, Expr):
        if x.n != 1:
            fail(
                ExprError,
                "many-elements",
                f"`{x.name}` is {x.n} elements, and a formula computes one",
                help=[f"name the element, as {x.name}[0]"],
            )
        return x.type
    if type(x) is not int and type(x) is not float:
        what = f"{x!r} is a {type(x).__name__}, and an operand is a value, an int or a float"
        fail(ExprError, "not-an-operand", what)
    return None


OPERATORS = {
    "int": "add sub mul and or xor shl shr not lt le gt ge eq ne",
    "wide": "add sub lt le gt ge eq ne",
    "float": "add sub mul neg abs lt le gt ge eq ne",
    "pair": "add sub mul neg",
    "lanes": "and or xor not",
}
"""What each sort of values can be asked."""
OPERATORS = {sort: dict.fromkeys(ops.split()) for sort, ops in OPERATORS.items()}
SUMS = {"add", "sub"}
"""How a 64-bit value and a 32-bit one meet."""


def _operation(op: str, *args, before: tuple = ()) -> DslType:
    """The type ``op`` computes in; refuses operands it does not take, or not together."""
    ta, tb = type_of(args[0]), type_of(args[-1])
    t = None
    if ta is tb or tb is None:
        t = ta
    elif ta is None:
        t = tb
    elif ta.sort == tb.sort == "lanes":
        t = cond
    elif ta.sort == tb.sort == "wide" or (ta.sort == "wide" and tb.sort == "int" and op in SUMS):
        t = ta
    elif ta.sort == "int" and tb.sort == "wide" and op == "add":
        t = tb
    takes = OPERATORS[t.sort] if t else ()
    if t and t is not f32x2 and (op in takes or op not in _SIGNS):
        return t
    wrote = text(Tree(op, cond, "s", (*before, *args), (None, False) if op in MIRROR else None))
    if ta is tb is None:
        fail(ExprError, "two-constants", f"`{wrote}` has no value in it: Python computes it")
    if t is None or (t is f32x2 and None in (ta, tb)):
        how = [f"read one as the other's type (no instruction): {ta}(..) or {tb}(..)"]
        both = " and ".join(str(x or "a constant") for x in (ta, tb))
        fail(ExprError, "mixed-types", f"`{wrote}` mixes {both}", help=how if t is None else [])
    if op in _SIGNS and op not in takes:
        signs = " ".join(_SIGNS[o] for o in takes)
        how = ["0 - x"] if op == "neg" else []
        fail(ExprError, "no-such-operator", f"`{wrote}`: {_a(t)} takes {signs}", help=how)
    return t


_SIGNS = {**INFIX, "not": "~", "neg": "-x", "abs": "abs(x)"}


def by_lane(x) -> bool:
    """Whether a condition holds lane by lane: any but a scalar compare."""
    return not isinstance(x, Tree) or x.file == "v"


def file_of(*xs) -> str:
    """The file operands are read from: ``v``, or ``s`` if all are scalars and constants."""
    for x in xs:
        if isinstance(x, Expr) and x.file != "s":
            return "v"
    return "s"


def binary(op: str, a, b) -> Tree:
    """``a op b``."""
    if op in ("div", "mod"):
        return _divide(op, a, b)
    t = _operation(op, a, b)
    if t.sort == "lanes":
        return Tree(op, cond, "v" if by_lane(a) or by_lane(b) else "s", (a, b))
    return Tree(op, t, "v" if t.sort in ("float", "pair") else file_of(a, b), (a, b))


def _compare(op: str, a, b) -> Tree:
    t = _operation(op, a, b)
    file = "v" if t is f32 else file_of(a, b)
    return Tree(op, cond, file, (a, b), (u64 if t is ptr else t, False))


def _divide(op: str, x, d) -> Tree:
    by = (type(d) is int and d > 0) or getattr(d, "divisor", False)
    if type_of(x) is not u32 or not by:
        fail(
            ExprError,
            "bad-division",
            f"`{text(Tree(op, u32, 's', (x, d)))}`: a u32 is divided, by a positive constant "
            "or an argument that is a divisor",
            help=["declare the argument u32.within(1, hi).divisor()"],
        )
    return Tree(op, u32, file_of(x, d), (x, d))


def _invert(x) -> Tree:
    if isinstance(x, Tree) and x.op in MIRROR:
        t, negated = x.val
        if t is f32:  # with a NaN, neither a < b nor a >= b holds
            return Tree(x.op, cond, x.file, x.args, (t, not negated))
        return Tree(_OPPOSITE[x.op], cond, x.file, x.args, x.val)
    t = _operation("not", x)
    if t.sort == "lanes":
        return Tree("not", cond, "v" if by_lane(x) else "s", (x,))
    return Tree("not", t, x.file, (x,))


def _a(t: DslType) -> str:
    return f"{'an' if t.name[0] in 'if' else 'a'} {t}"


def cast(t: DslType, x):
    """``x``'s bits as a ``t``."""
    if t is f32x2 and not isinstance(x, Tree) and file_of(x) == "v" and x.reg[2] == 2:
        return x.view(f32x2, 0, 2, "")
    was = type_of(x)
    if was is t:
        return x
    if was and was.sort == "lanes" and t in (u32, u64) and 32 * t.dwords == target().wave:
        return Tree("cast", t, "s", (x,))
    if (was and (was.dwords != t.dwords or "lanes" in (was.sort, t.sort))) or t is f32x2:
        what = f"`{t}({text(x)})`: {_a(was) if was else 'a constant'} has not {_a(t)}'s bits"
        how = ["two elements of a VGPR value: f32x2(x[2:4])"] if t is f32x2 else []
        if was and was.sort == "lanes":
            how = [f"a number of a bit a lane: u{target().wave}({text(x)})"]
            how.append(f"a 1 or a 0 in each lane: select({text(x)}, 1, 0)")
        fail(ExprError, "bad-cast", what, help=how)
    return Tree("cast", t, file_of(x), (x,))


# --- Functions --------------------------------------------------------------------------


_WANTED = {
    "float": "an f32",
    "int": "a u32 or an i32",
    "wide": "a 64-bit value",
    "lanes": "a compare or a mask",
    "pair": "an f32x2",
}


def _taken(name: str, sorts: str, *xs) -> tuple:
    """A function's operands, each of one of these sorts; a float function's ints as floats."""
    for x in xs:
        t = type_of(x)
        if t.sort not in sorts.split() if t else sorts in ("lanes", "pair"):
            want = " or ".join(_WANTED[s] for s in sorts.split())
            is_ = f"`{text(x)}` is {_a(t) if t else 'a constant'}"
            fail(ExprError, "bad-operand", f"{name}(..) takes {want}: {is_}")
    return tuple(float(x) if type(x) is int else x for x in xs) if sorts == "float" else xs


def op(name: str, *args, ty: DslType | None = None, **fields) -> Tree:
    """Any instruction as an operand: the first register it writes."""
    ty = ty or _RESULTS.get(name.replace(".", "_").rsplit("_", 1)[-1])
    if ty is None:
        what = f"the type of what {name} gives is not in its name"
        fail(ExprError, "no-type", what, help=[f'op("{name}", .., ty=u32)'])
    for a in args:
        type_of(a)
    return Tree("op", ty, "v" if name[0] == "v" else "s", args, (name, name, fields))


_RESULTS = {"f32": f32, "u32": u32, "b32": u32, "i32": i32, "b64": u64, "u64": u64}


def _named(f, name: str, doc: str):
    f.__name__ = f.__qualname__ = name
    f.__doc__ = doc
    return f


def _one(name: str, instruction: str, ty: DslType, doc: str):
    """A function of f32 that is one VALU instruction."""

    def f(*xs):
        return Tree("op", ty, "v", _taken(name, "float", *xs), (name, instruction, {}))

    return _named(f, name, doc)


exp2 = _one("exp2", "v.exp.f32", f32, "2 to the power x.")
log2 = _one("log2", "v.log.f32", f32, "The base-2 logarithm.")
rcp = _one("rcp", "v.rcp.f32", f32, "1 / x.")
rsq = _one("rsq", "v.rsq.f32", f32, "1 / sqrt(x).")
sqrt = _one("sqrt", "v.sqrt.f32", f32, "The square root.")
cvt_u32 = _one("cvt_u32", "v.cvt.u32.f32", u32, "An f32 as a u32, toward zero.")
cvt_i32 = _one("cvt_i32", "v.cvt.i32.f32", i32, "An f32 as an i32, toward zero.")
pk_bf16 = _one("pk_bf16", "v.cvt.pk.bf16.f32", u32, "Two f32 as a pair of bf16.")
_fma = _one("fma", "v.fma.f32", f32, "")


def cvt_f32(x) -> Tree:
    """An integer as an f32."""
    args = _taken("cvt_f32", "int", x)
    name = "v.cvt.f32.i32" if type_of(x) is i32 else "v.cvt.f32.u32"
    return Tree("op", f32, "v", args, ("cvt_f32", name, {}))


def fma(a, b, c) -> Tree:
    """``a * b + c`` rounded once, of f32 or of f32x2."""
    pairs = builtins.any(isinstance(x, Expr) and x.type is f32x2 for x in (a, b, c))
    return Tree("fma", f32x2, "v", _taken("fma", "pair", a, b, c)) if pairs else _fma(a, b, c)


def bf16_lo(w):
    """The low bf16 of a dword as an f32."""
    return f32(u32(w) << 16)


def bf16_hi(w):
    """The high bf16 of a dword as an f32."""
    return f32(u32(w) & 0xFFFF_0000)


def bf16(x):
    """``x`` rounded to a bf16."""
    return bf16_lo(pk_bf16(x, 0.0))


def _integer(name: str, ty: DslType, doc: str):
    def f(*xs):
        return Tree(name, ty, file_of(*xs), _taken(name, "int", *xs))

    return _named(f, name, doc)


mul24 = _integer("mul24", u32, "The product of the low 24 bits.")
mulhi = _integer("mulhi", u32, "The high dword of the product.")
mul_wide = _integer("mul_wide", u64, "The whole product.")
_mad24 = _integer("mad24", u32, "")


def mad24(a, b, c) -> Tree:
    """``mul24(a, b) + c``."""
    t = _mad24(a, b, c)
    return t if t.file == "v" else mul24(a, b) + c


def _order(name: str, doc: str):
    """``min``, ``max`` and their kin over numbers of one type."""
    two = name in ("min", "max")

    def f(*xs):
        t = None
        for x in _taken(name, "int float", *xs):
            t = _operation(name, x if t is None else xs[0], x) if isinstance(x, Expr) else t
        file = "v" if t is f32 or not two else file_of(*xs)
        if two and len(xs) > 2:
            return (
                Tree(name + "3", t, file, xs)
                if len(xs) == 3 and file == "v"
                else f(f(*xs[:-1]), xs[-1])
            )
        return Tree(name, t, file, _taken(name, t.sort, *xs))

    return _named(f, name, doc)


min3 = _order("min3", "The least of three.")
max3 = _order("max3", "The greatest of three.")
med3 = _order("med3", "The middle one of three.")
_min, _max = _order("min", ""), _order("max", "")


def _formula(xs) -> bool:
    return builtins.any(isinstance(x, Expr) for x in xs)


def min(*xs, **kw):
    """The least; Python's own where no value is among them."""
    return _min(*xs) if _formula(xs) else builtins.min(*xs, **kw)


def max(*xs, **kw):
    """The greatest; Python's own where no value is among them."""
    return _max(*xs) if _formula(xs) else builtins.max(*xs, **kw)


def any(x, *rest):
    """Whether a condition holds in some lane that is on."""
    if rest or not isinstance(x, Expr):
        return builtins.any(x, *rest)
    return Tree("any", cond, "s", _taken("any", "lanes", x))


def all(x, *rest):
    """Whether a condition holds in every lane that is on."""
    if rest or not isinstance(x, Expr):
        return builtins.all(x, *rest)
    return Tree("all", cond, "s", _taken("all", "lanes", x))


def select(c, a, b) -> Tree:
    """``a`` where the condition holds, else ``b``."""
    _taken("select", "lanes", c)
    _taken("select", "int float wide", a, b)
    if _formula((a, b)):
        t = _operation("select", a, b, before=(c,))
    else:
        t = f32 if float in (type(a), type(b)) else u32
    return Tree("select", t, "v" if by_lane(c) else file_of(a, b), (c, a, b))


def popcount(x) -> Tree:
    """The bits set in an integer, or the lanes in a mask."""
    (x,) = _taken("popcount", "int lanes", x)
    lanes = type_of(x) is not None and x.type.sort == "lanes"
    return Tree("popcount", u32, "s" if lanes else file_of(x), (x,))


def first(m) -> Tree:
    """The lowest lane of a mask."""
    return Tree("first", u32, "s", _taken("first", "lanes", m))


def rank(m, base=0) -> Tree:
    """In each lane, ``base`` and the mask's lanes below it."""
    return Tree("rank", u32, "v", (*_taken("rank", "lanes", m), base))


def first_lane(x) -> Tree:
    """``x`` in the lowest lane that is on, a scalar."""
    return Tree("first_lane", type_of(x) or u32, "s", (x,))


def lane_read(x, k) -> Tree:
    """``x`` in lane ``k``, a scalar."""
    return Tree("lane_read", type_of(x) or u32, "s", (x, k))


def lane_write(x, k, s) -> Tree:
    """``x`` with lane ``k`` set to the scalar ``s``; written into ``x`` itself."""
    return Tree("lane_write", type_of(x) or u32, "v", (x, k, s))


def shuffle(x, j) -> Tree:
    """In each lane, ``x`` of lane ``j``."""
    return Tree("shuffle", type_of(x) or u32, "v", (x, *_taken("shuffle", "int", j)))


def _over_lanes(name: str, x, how: str, lanes: int, sizes) -> Tree:
    if how not in ("add", "min", "max") or lanes not in sizes:
        what = f'"add", "min" or "max", over {", ".join(map(str, sizes))} lanes'
        fail(ExprError, "bad-operand", f"{name}(x, {how!r}, {lanes}): {what}")
    return Tree(name, type_of(x) or f32, "v", _taken(name, "int float", x), (how, lanes))


def across(x, op: str, lanes: int) -> Tree:
    """``op`` over each group of ``lanes`` lanes, in every lane of it."""
    return _over_lanes("across", x, op, lanes, (2, 4, 8, 16, 32, 64))


def scan(x, op: str, lanes: int = 64) -> Tree:
    """``op`` over each group of ``lanes`` lanes, up to and with each lane."""
    return _over_lanes("scan", x, op, lanes, (16, 32, 64))


def pair(a, b) -> Tree:
    """Two f32 as an f32x2."""
    return Tree("pair", f32x2, "v", _taken("pair", "float", a, b))


_FP8 = {"e4m3fn": "fp8", "e5m2": "bf8"}


def _format(name: str, fmt, takes, at, last: int) -> str:
    fmt = getattr(fmt, "name", fmt)
    if fmt not in takes:
        how = ["bf16 has functions of its own: bf16_lo, bf16_hi, pk_bf16"] if fmt == "bf16" else []
        what = f"{name}(.., {fmt!r}): it converts {', '.join(takes)}"
        fail(ExprError, "no-such-format", what, help=how)
    if type(at) is not int or not 0 <= at <= last:
        fail(ExprError, "bad-operand", f"{name}(.., {fmt!r}, at={at!r}): at is 0 .. {last}")
    return fmt


def unpack(w, fmt, at: int = 0) -> Tree:
    """An element of a dword in a storage format as an f32."""
    fmt = _format("unpack", fmt, ("f16", *_FP8), at, 1 if fmt == "f16" else 0)
    (w,) = _taken("unpack", "int", w)
    name = f"v.cvt.f32.{_FP8.get(fmt, fmt)}"
    return Tree("op", f32, "v", (w >> 16 if at else w,), (f"unpack_{fmt}", name, {}))


def unpack2(w, fmt, at: int = 0) -> Tree:
    """The two low fp8 elements of a dword as an f32x2."""
    fmt = _format("unpack2", fmt, tuple(_FP8), at, 0)
    name = f"v.cvt.pk.f32.{_FP8[fmt]}"
    return Tree("op", f32x2, "v", _taken("unpack2", "int", w), (f"unpack2_{fmt}", name, {}))


def pack2(a, b, fmt, into=None, at: int = 0) -> Tree:
    """Two f32 as a dword of f16, or as fp8 in half ``at`` of the dword ``into``."""
    fmt = _format("pack2", fmt, ("f16", *_FP8), at, 0 if fmt == "f16" else 1)
    xs = _taken("pack2", "float", a, b)
    if fmt == "f16":
        return op("v.cvt.pk.f16.f32", *xs, ty=u32)
    if into is None:
        what = f"pack2(.., {fmt!r}) keeps the dword's other half"
        how = ["say which dword: w[...] = pack2(a, b, fmt, into=w)"]
        fail(ExprError, "no-destination", what, help=how)
    _taken("pack2", "int", into)
    return Tree("pack2", type_of(into) or u32, "v", (*xs, into), (f"v.cvt.pk.{_FP8[fmt]}.f32", at))


def magic(d: int) -> tuple[int, int, bool]:
    """``(m, s, short)`` of a division by ``d``.

    Short: ``mulhi(x, m) >> s``. Else ``(((x - q) >> 1) + q) >> (s - 1)`` of ``q = mulhi(x, m)``.
    """
    for s in range(32):
        m = -(-(1 << (32 + s)) // d)
        if m <= M32 and m * d - (1 << (32 + s)) <= 1 << s:
            return m, s, True
    s = (d - 1).bit_length()
    return -(-(1 << (32 + s)) // d) - (1 << 32), s, False

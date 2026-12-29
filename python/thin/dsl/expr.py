"""Expressions: formulas over values and constants. Nothing here emits an instruction."""

from __future__ import annotations

import builtins

from thin.dsl.types import DslType, cond, f32, f32x2, i32, ptr, u32, u64
from thin.errors import ExprError, FormError, fail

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

    __hash__ = object.__hash__

    def __invert__(self):
        return _invert(self)

    def __neg__(self):
        return _signed("neg", self, "0 - x")

    def __abs__(self):
        return _signed("abs", self, "max(x, 0 - x)")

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


for _op, _name in (
    ("add", "add"),
    ("sub", "sub"),
    ("mul", "mul"),
    ("and", "and"),
    ("or", "or"),
    ("xor", "xor"),
    ("shl", "lshift"),
    ("shr", "rshift"),
):
    setattr(Expr, f"__{_name}__", _forward(_op))
    setattr(Expr, f"__r{_name}__", _backward(_op))
for _op in MIRROR:
    setattr(Expr, f"__{_op}__", lambda self, other, op=_op: _compare(op, self, other))
Expr.__floordiv__ = lambda self, d: _divide("div", self, d)
Expr.__mod__ = lambda self, d: _divide("mod", self, d)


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
        if type(x) is int and abs(x) >= 4096:
            return hex(x)
        return repr(x) if isinstance(x, (int, float)) else x.name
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
        n = getattr(x, "n", 1)
        if n != 1:
            fail(
                ExprError,
                "many-elements",
                f"`{x.name}` is {n} elements, and a formula computes one",
                help=[f"name the element, as {x.name}[0]"],
            )
        return x.type
    if type(x) is not int and type(x) is not float:
        kind = "a bool" if isinstance(x, bool) else f"a {type(x).__name__}"
        fail(
            ExprError,
            "not-an-operand",
            f"{x!r} is {kind}: an operand is a value, an int or a float",
            help=["1 or 0"] if isinstance(x, bool) else [],
        )
    return None


def _shared(a, b, wrote) -> DslType:
    ta, tb = type_of(a), type_of(b)
    if ta is tb or tb is None:
        if ta is None:
            fail(ExprError, "two-constants", f"`{wrote()}` has no value in it: Python computes it")
        return ta
    if ta is None:
        return tb
    if ta.sort == tb.sort == "lanes":
        return cond
    if ta.sort == "wide" and tb.sort in ("int", "wide"):
        return ta
    if tb.sort == "wide" and ta.sort == "int":
        return tb
    fail(
        ExprError,
        "mixed-types",
        f"`{wrote()}` mixes {ta} and {tb}",
        help=[f"read one as the other's type (no instruction): {ta}(..) or {tb}(..)"],
    )


def by_lane(x) -> bool:
    """Whether a condition holds lane by lane: any but a scalar compare."""
    return not isinstance(x, Tree) or x.file == "v"


def file_of(x) -> str:
    """The file an operand is read from: ``v``, or ``s`` for a scalar or a constant."""
    return "v" if isinstance(x, Expr) and x.file != "s" else "s"


def binary(op: str, a, b) -> Tree:
    """``a op b``."""

    def wrote():
        return f"{text(a, True)} {INFIX[op]} {text(b, True)}"

    t = _shared(a, b, wrote)
    sort = t.sort
    if sort != "int":
        allowed = {
            "float": "add sub mul",
            "pair": "add sub mul",
            "wide": "add sub",
            "lanes": "and or xor",
        }[sort].split()
        if op not in allowed:
            signs = " ".join(INFIX[o] for o in allowed)
            fail(ExprError, "no-such-operator", f"`{wrote()}`: {_a(t)} takes {signs}")
        if sort == "wide" and op == "sub" and (type_of(a) or t).sort != "wide":
            fail(ExprError, "mixed-types", f"`{wrote()}` takes a 64-bit value from a 32-bit one")
        if sort == "pair" and type_of(a) is not type_of(b):
            fail(ExprError, "mixed-types", f"`{wrote()}`: an f32x2 with an f32x2: pair(x, y)")
        if sort == "lanes":
            return Tree(op, cond, "v" if by_lane(a) or by_lane(b) else "s", (a, b))
        if sort != "wide":
            return Tree(op, t, "v", (a, b))
    return Tree(op, t, "v" if "v" in (file_of(a), file_of(b)) else "s", (a, b))


def _compare(op: str, a, b) -> Tree:
    t = _shared(a, b, lambda: f"{text(a, True)} {INFIX[op]} {text(b, True)}")
    if t.sort in ("lanes", "pair"):
        fail(ExprError, "no-such-operator", f"{_a(t)} has no order: compare numbers")
    file = "v" if t is f32 or "v" in (file_of(a), file_of(b)) else "s"
    return Tree(op, cond, file, (a, b), (u64 if t is ptr else t, False))


def _divide(op: str, x, d) -> Tree:
    if type_of(x) is not u32:
        fail(ExprError, "bad-division", f"`{text(x)}` is {_a(x.type)}: only a u32 is divided")
    if not (type(d) is int and d >= 1) and not getattr(d, "divisor", False):
        fail(
            ExprError,
            "bad-division",
            f"{text(d) if isinstance(d, Expr) else repr(d)} is no divisor",
            help=["a positive constant, or an argument declared u32.within(1, hi).divisor()"],
        )
    return Tree(op, u32, "v" if "v" in (file_of(x), file_of(d)) else "s", (x, d))


def _invert(x) -> Tree:
    if isinstance(x, Tree) and x.op in MIRROR:
        t, negated = x.val
        if t is f32:  # with a NaN, neither a < b nor a >= b holds
            return Tree(x.op, cond, x.file, x.args, (t, not negated))
        return Tree(_OPPOSITE[x.op], cond, x.file, x.args, x.val)
    t = type_of(x)
    if t.sort == "lanes":
        return Tree("not", cond, "v" if by_lane(x) else "s", (x,))
    if t.sort != "int":
        fail(ExprError, "no-such-operator", f"`~{text(x, True)}`: {_a(t)} has no bits to flip")
    return Tree("not", t, x.file, (x,))


def _signed(op: str, x, instead: str) -> Tree:
    if type_of(x) is not f32 and not (x.type is f32x2 and op == "neg"):
        what = f"{op}({text(x)})"
        fail(
            ExprError,
            "no-such-operator",
            f"`{what}` of {_a(x.type)}: {op} is a float's",
            help=[instead],
        )
    return Tree(op, x.type, "v", (x,))


def _a(t: DslType) -> str:
    return f"{'an' if t.name[0] in 'if' else 'a'} {t}"


def cast(t: DslType, x):
    """``x``'s bits as a ``t``."""
    if t is f32x2 and getattr(x, "type", None) is not f32x2:
        if isinstance(x, Tree) or getattr(x, "file", "") != "v" or x.reg[2] != 2:
            fail(ExprError, "bad-cast", "an f32x2 is two elements of a VGPR value: f32x2(x[2:4])")
        return x.view(f32x2, 0, 2, "")
    was = type_of(x)
    if was is t:
        return x
    if was is not None and (was.dwords != t.dwords or "lanes" in (was.sort, t.sort)):
        fail(ExprError, "bad-cast", f"`{t}({text(x)})`: {_a(was)} has not {_a(t)}'s bits")
    return Tree("cast", t, file_of(x), (x,))


# --- Functions --------------------------------------------------------------------------


def _taken(name: str, sort: str, xs) -> tuple:
    """A function's operands: of its sort, an int constant of a float function a float."""
    for x in xs:
        t = type_of(x)
        if t is not None and t.sort != sort:
            want = "an f32" if sort == "float" else "a u32 or an i32"
            fail(ExprError, "bad-operand", f"{name}(..) takes {want}: `{text(x)}` is {_a(t)}")
    return tuple(float(x) if type(x) is int and sort == "float" else x for x in xs)


def op(name: str, *args, ty: DslType | None = None, **fields) -> Tree:
    """Any instruction as an operand: the first register it writes."""
    if ty is None:
        ty = _RESULTS.get(name.replace(".", "_").rsplit("_", 1)[-1])
        if ty is None:
            fail(
                ExprError,
                "no-type",
                f"the type of what {name} gives is not in its name",
                help=[f'op("{name}", .., ty=u32)'],
            )
    for a in args:
        type_of(a)
    return Tree("op", ty, "v" if name[0] == "v" else "s", args, (name, name, fields))


_RESULTS = {"f32": f32, "u32": u32, "b32": u32, "i32": i32, "b64": u64, "u64": u64}


def _vector(name: str, instruction: str, sort: str, ty: DslType, doc: str):
    """A function that is one VALU instruction."""

    def f(*xs):
        return Tree("op", ty, "v", _taken(name, sort, xs), (name, instruction, {}))

    f.__name__ = f.__qualname__ = name
    f.__doc__ = doc
    return f


exp2 = _vector("exp2", "v.exp.f32", "float", f32, "2 to the power x.")
log2 = _vector("log2", "v.log.f32", "float", f32, "The base-2 logarithm.")
rcp = _vector("rcp", "v.rcp.f32", "float", f32, "1 / x.")
rsq = _vector("rsq", "v.rsq.f32", "float", f32, "1 / sqrt(x).")
sqrt = _vector("sqrt", "v.sqrt.f32", "float", f32, "The square root.")
cvt_u32 = _vector("cvt_u32", "v.cvt.u32.f32", "float", u32, "An f32 as a u32, toward zero.")
cvt_i32 = _vector("cvt_i32", "v.cvt.i32.f32", "float", i32, "An f32 as an i32, toward zero.")
pk_bf16 = _vector("pk_bf16", "v.cvt.pk.bf16.f32", "float", u32, "Two f32 as a pair of bf16.")


def cvt_f32(x) -> Tree:
    """An integer as an f32."""
    (x,) = _taken("cvt_f32", "int", (x,))
    name = "v.cvt.f32.i32" if type_of(x) is i32 else "v.cvt.f32.u32"
    return Tree("op", f32, "v", (x,), ("cvt_f32", name, {}))


def fma(a, b, c) -> Tree:
    """``a * b + c`` rounded once, of f32 or of f32x2."""
    if builtins.any(isinstance(x, Expr) and x.type is f32x2 for x in (a, b, c)):
        return Tree("fma", f32x2, "v", (a, b, c))
    return Tree("op", f32, "v", _taken("fma", "float", (a, b, c)), ("fma", "v.fma.f32", {}))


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
        xs = _taken(name, "int", xs)
        return Tree(name, ty, "v" if _vectors(xs) else "s", xs)

    f.__name__ = f.__qualname__ = name
    f.__doc__ = doc
    return f


mul24 = _integer("mul24", u32, "The product of the low 24 bits.")
mulhi = _integer("mulhi", u32, "The high dword of the product.")
mul_wide = _integer("mul_wide", u64, "The whole product.")
_mad24 = _integer("mad24", u32, "``mul24(a, b) + c``.")


def mad24(a, b, c) -> Tree:
    """``mul24(a, b) + c``."""
    t = _mad24(a, b, c)
    return t if t.file == "v" else mul24(a, b) + c


def _order(name: str):
    """``min``, ``max`` and their kin over numbers of one type."""

    def f(*xs):
        numbers = [x for x in xs if isinstance(x, Expr)]
        t = numbers[0].type if numbers else None
        if t is None or t.sort not in ("int", "float"):
            fail(ExprError, "bad-operand", f"{name}(..) takes u32, i32 or f32 values")
        for x in numbers:
            _shared(numbers[0], x, lambda x=x: f"{name}({text(numbers[0])}, {text(x)})")
        xs = _taken(name, t.sort, xs)
        two = name in ("min", "max")
        file = "v" if t is f32 or not two or _vectors(xs) else "s"
        if two and len(xs) > 2:
            if len(xs) == 3 and file == "v":
                return Tree(name + "3", t, file, xs)
            return f(f(*xs[:-1]), xs[-1])
        return Tree(name, t, file, xs)

    return f


def _vectors(xs) -> bool:
    return builtins.any(file_of(x) == "v" for x in xs)


min3, max3, med3 = _order("min3"), _order("max3"), _order("med3")
_min, _max = _order("min"), _order("max")


def _formula(xs) -> bool:
    return builtins.any(isinstance(x, Expr) for x in xs)


def min(*xs, **kw):
    """The least; Python's own where no value is among them."""
    return _min(*xs) if _formula(xs) else builtins.min(*xs, **kw)


def max(*xs, **kw):
    """The greatest; Python's own where no value is among them."""
    return _max(*xs) if _formula(xs) else builtins.max(*xs, **kw)


def _condition(name: str, c):
    if type_of(c) is None or c.type.sort != "lanes":
        what = text(c)
        fail(ExprError, "not-a-condition", f"{name}(..) takes a compare or a mask: `{what}`")
    return c


def any(x, *rest):
    """Whether a condition holds in some lane that is on."""
    if rest or not isinstance(x, Expr):
        return builtins.any(x, *rest)
    return Tree("any", cond, "s", (_condition("any", x),))


def all(x, *rest):
    """Whether a condition holds in every lane that is on."""
    if rest or not isinstance(x, Expr):
        return builtins.all(x, *rest)
    return Tree("all", cond, "s", (_condition("all", x),))


def select(c, a, b) -> Tree:
    """``a`` where the condition holds, else ``b``."""
    _condition("select", c)
    ta, tb = type_of(a), type_of(b)
    if ta is None and tb is None:
        t = f32 if float in (type(a), type(b)) else u32
    else:
        t = _shared(a, b, lambda: f"select(.., {text(a)}, {text(b)})")
    if t.sort in ("pair", "lanes"):
        fail(
            ExprError,
            "bad-operand",
            f"select(..) chooses numbers, not {t}",
            help=["choose its halves: .lo and .hi"] if t is f32x2 else [],
        )
    return Tree(
        "select", t, "v" if by_lane(c) or "v" in (file_of(a), file_of(b)) else "s", (c, a, b)
    )


def popcount(x) -> Tree:
    """The bits set in an integer, or the lanes in a mask."""
    if type_of(x) is not None and x.type.sort == "lanes":
        return Tree("popcount", u32, "s", (x,))
    (x,) = _taken("popcount", "int", (x,))
    return Tree("popcount", u32, file_of(x), (x,))


def first(m) -> Tree:
    """The lowest lane of a mask."""
    return Tree("first", u32, "s", (_condition("first", m),))


def rank(m, base=0) -> Tree:
    """In each lane, ``base`` and the mask's lanes below it."""
    return Tree("rank", u32, "v", (_condition("rank", m), base))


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
    _taken("shuffle", "int", (j,))
    return Tree("shuffle", type_of(x) or u32, "v", (x, j))


def _over_lanes(name: str, x, how: str, lanes: int, sizes) -> Tree:
    if how not in ("add", "min", "max") or lanes not in sizes:
        fail(
            ExprError,
            "bad-operand",
            f'{name}(x, {how!r}, {lanes}): "add", "min" or "max", '
            f"over {', '.join(map(str, sizes))} lanes",
        )
    t = type_of(x) or f32
    return Tree(name, t, "v", _taken(name, t.sort, (x,)), (how, lanes))


def across(x, op: str, lanes: int) -> Tree:
    """``op`` over each group of ``lanes`` lanes, in every lane of it."""
    return _over_lanes("across", x, op, lanes, (2, 4, 8, 16, 32, 64))


def scan(x, op: str, lanes: int = 64) -> Tree:
    """``op`` over each group of ``lanes`` lanes, up to and with each lane."""
    return _over_lanes("scan", x, op, lanes, (16, 32, 64))


def pair(a, b) -> Tree:
    """Two f32 as an f32x2."""
    return Tree("pair", f32x2, "v", _taken("pair", "float", (a, b)))


_FP8 = {"e4m3fn": "fp8", "e5m2": "bf8"}


def _format(name: str, fmt, takes, at, last: int) -> str:
    fmt = getattr(fmt, "name", fmt)
    if fmt not in takes:
        other = ["bf16 has functions of its own: bf16_lo, bf16_hi, pk_bf16"]
        fail(
            ExprError,
            "no-such-format",
            f"{name}(.., {fmt!r}): it converts {', '.join(takes)}",
            help=other if fmt == "bf16" else [],
        )
    if type(at) is not int or not 0 <= at <= last:
        fail(ExprError, "bad-operand", f"{name}(.., {fmt!r}, at={at!r}): at is 0 .. {last}")
    return fmt


def unpack(w, fmt, at: int = 0) -> Tree:
    """An element of a dword in a storage format as an f32."""
    fmt = _format("unpack", fmt, ("f16", *_FP8), at, 1 if fmt == "f16" else 0)
    (w,) = _taken("unpack", "int", (w,))
    name = f"v.cvt.f32.{_FP8.get(fmt, fmt)}"
    return op(name, w >> 16 if at else w, ty=f32)


def unpack2(w, fmt, at: int = 0) -> Tree:
    """The two low fp8 elements of a dword as an f32x2."""
    fmt = _format("unpack2", fmt, tuple(_FP8), at, 0)
    return op(f"v.cvt.pk.f32.{_FP8[fmt]}", *_taken("unpack2", "int", (w,)), ty=f32x2)


def pack2(a, b, fmt, into=None, at: int = 0) -> Tree:
    """Two f32 as a dword of f16, or as fp8 in half ``at`` of the dword ``into``."""
    fmt = _format("pack2", fmt, ("f16", *_FP8), at, 0 if fmt == "f16" else 1)
    xs = _taken("pack2", "float", (a, b))
    if fmt == "f16":
        return op("v.cvt.pk.f16.f32", *xs, ty=u32)
    if into is None:
        fail(
            FormError,
            "no-destination",
            f"pack2(.., {fmt!r}) keeps the dword's other half",
            help=["say which dword: w[...] = pack2(a, b, fmt, into=w)"],
        )
    _taken("pack2", "int", (into,))
    return Tree("pack2", into.type, "v", (*xs, into), (f"v.cvt.pk.{_FP8[fmt]}.f32", at))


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

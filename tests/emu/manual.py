"""What AMD's guides say an instruction computes, run: the third opinion, where the old emulator has
none or is wrong.

    uv run python -m tests.emu.manual [targets..] [--only PART] [--show OP]

The guides give each instruction as a little program. They are read from ``GUIDES`` (not ours to put
here), and each is run on the plain forms of ``ops.py``, lane by lane. That a NaN comes out is
compared, not which one.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import dataclasses
import functools
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tests.emu import ops
from tests.emu.emulators import Emulator

GUIDES = {
    "gfx1201": Path(os.environ.get("RDNA4_GUIDE", Path.home() / "scratch/rdna4-isa.pdf")),
    "cdna": Path(
        os.environ.get(
            "CDNA4_GUIDE",
            Path.home()
            / "work/cdna4-isa-markdown/amd-instinct-cdna4-instruction-set-architecture.md",
        )
    ),
}


class UnknownError(Exception):
    """A guide's program uses what is not known here."""


# --- Reading the guides -----------------------------------------------------------------


@functools.cache
def programs(guide: str) -> dict[str, str]:
    """Each instruction's program, by its name in capitals."""
    path, out = GUIDES[guide], {}
    if path.suffix == ".pdf":
        text = subprocess.run(
            ["pdftotext", "-layout", path, "-"], capture_output=True, text=True, check=True
        ).stdout
        text = re.sub(r"\n[^\n]*\d+ of \d+\n\f?[^\n]*Instruction Set Architecture\n", "\n", text)
        parts = re.split(r"^([A-Z][A-Z0-9]*_[A-Z0-9_]+) {8,}\d+$", text, flags=re.M)
        for name, body in zip(parts[1::2], parts[2::2], strict=True):
            body = re.split(r"^Notes$", body, flags=re.M)[0]
            code = "\n".join(x for x in body.split("\n") if x.startswith("  "))
            if code.strip():
                out.setdefault(name, code)
        return out
    title = r"^(?:#+ )?(?:<span[^>]*></span>)?\*\*((?:[A-Z0-9]+\\_)+[A-Z0-9\\_]+) +\d+\*\*$"
    parts = re.split(title, path.read_text(), flags=re.M)
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        code = re.findall(r"```\n(.*?)```", body.split("Notes**")[0], re.S)
        code = [x for x in code if "=>" not in x]  # (examples)
        if code:
            out.setdefault(name.replace("\\_", "_"), "\n".join(code))
    return out


# --- Numbers ----------------------------------------------------------------------------


class Num(NamedTuple):
    """Bits, and what they are read as: ``u``, ``i``, ``b``, ``f`` or ``bf``."""

    bits: int
    width: int
    kind: str = "u"

    @property
    def is_float(self) -> bool:
        return self.kind in ("f", "bf")

    def int(self) -> int:
        """Its value as a whole number."""
        if self.is_float:
            raise UnknownError("a float where a whole number is needed")
        top = self.kind == "i" and self.width and self.bits >> (self.width - 1) & 1
        return self.bits - (1 << self.width) if top else self.bits

    def float(self) -> float:
        """Its value as a float: an f64 holds all of them."""
        if not self.is_float:
            return float(self.int())
        e, m = FORMATS[self.kind, self.width]
        sign = -1.0 if self.bits >> (e + m) & 1 else 1.0
        exponent, fraction = self.bits >> m & (1 << e) - 1, self.bits & (1 << m) - 1
        if exponent == (1 << e) - 1:
            return math.nan if fraction else sign * math.inf
        one = 1 << m if exponent else 0
        return sign * math.ldexp(fraction | one, max(exponent, 1) - (1 << e - 1) + 1 - m)


# Bits of the exponent and of the fraction.
FORMATS = {("f", 16): (5, 10), ("bf", 16): (8, 7), ("f", 32): (8, 23), ("f", 64): (11, 52)}


def whole(x: int, width: int, kind: str = "u") -> Num:
    """A whole number, wrapped."""
    return Num(x & (1 << width) - 1, width, kind)


def rounded(x, kind: str, width: int, negative: bool | None = None) -> Num:
    """A float or an exact fraction as a float of a format, to the nearest even."""
    e, m = FORMATS[kind, width]
    if negative is None:
        negative = math.copysign(1, x) < 0 if isinstance(x, float) else x < 0
    sign, most = int(negative) << (e + m), (1 << e) - 1
    if isinstance(x, float) and math.isnan(x):
        return Num(most << m | 1 << (m - 1), width, kind)
    if isinstance(x, float) and math.isinf(x):
        return Num(sign | most << m, width, kind)
    x = abs(Fraction(x))
    if not x:
        return Num(sign, width, kind)
    bias = (1 << e - 1) - 1
    power = x.numerator.bit_length() - x.denominator.bit_length()
    power -= x < Fraction(2) ** power
    power = max(power, 1 - bias)
    fraction = round(x / Fraction(2) ** (power - m))  # (Python's rounds to even)
    bits = fraction if fraction < 1 << m else fraction + ((power + bias - 1) << m)
    return Num(sign | min(bits, most << m), width, kind)


def cast(x: Num, kind: str, width: int) -> Num:
    """A number as another type, its value kept as far as it goes."""
    if kind in ("f", "bf"):
        if x.kind == "b":
            return Num(x.bits & (1 << width) - 1, width, kind)
        if x.is_float and x != (kind, width) and math.isnan(x.float()):
            # A NaN keeps its first bits, a signaling one stays one.
            (_, a), (e, b) = FORMATS[x.kind, x.width], FORMATS[kind, width]
            fraction = x.bits & (1 << a) - 1
            fraction = fraction << (b - a) if b > a else fraction >> (a - b) or 1
            sign = x.bits >> (x.width - 1) << (width - 1)
            return Num(sign | ((1 << e) - 1) << b | fraction, width, kind)
        return rounded(x.float() if x.is_float else Fraction(x.int()), kind, width)
    if x.is_float and kind != "b":
        x = x.float()
        return whole(0 if math.isnan(x) else clamp(x, kind, width), width, kind)
    return whole(x.bits if x.is_float or kind == "b" else x.int(), width, kind)


def clamp(x: float, kind: str, width: int) -> int:
    """The whole part of a float, or the nearest a type has."""
    low, high = (-(1 << width - 1), (1 << width - 1) - 1) if kind == "i" else (0, (1 << width) - 1)
    return low if x < low else high if x > high else int(x)


def common(a: Num, b: Num) -> tuple[str, int]:
    """The type both are brought to."""
    if a.is_float or b.is_float:
        both = [x for x in (a, b) if x.is_float]
        best = max(both, key=lambda x: x.width)
        return best.kind, best.width
    return "i" if a.kind == b.kind == "i" else "u", max(a.width, b.width)


def compute(op: str, a: Num, b: Num) -> Num:
    """An operator on two numbers."""
    kind, width = common(a, b)
    if op in ("<<", ">>"):
        by = b.int()
        x = a.int() << by if op == "<<" else a.int() >> by
        return whole(x, a.width, a.kind)
    if op in COMPARE:
        if kind in ("f", "bf"):
            x, y = a.float(), b.float()
        else:
            x, y = cast(a, kind, width).int(), cast(b, kind, width).int()
        return whole(COMPARE[op](x, y), 1)
    if op == "**":
        return rounded(Fraction(a.float()) ** max(-5000, min(b.int(), 5000)), a.kind, a.width)
    if kind in ("f", "bf"):
        return arithmetic(op, cast(a, kind, width), cast(b, kind, width))
    width = max(width, 32)  # as in C
    x, y = cast(a, kind, width).int(), cast(b, kind, width).int()
    if op in "/%" and not y:
        raise UnknownError("a division by 0")
    return whole(WHOLE[op](x, y), width, kind)


def arithmetic(op: str, a: Num, b: Num) -> Num:
    """``+ - * /`` on two floats of a type, rounded once."""
    x, y = a.float(), b.float()
    if op == "/":
        if y == 0 or not (math.isfinite(x) and math.isfinite(y)):
            sign = math.copysign(1, x) * math.copysign(1, y)
            nan = math.isnan(x) or math.isnan(y) or x == y == 0 or (math.isinf(x) and math.isinf(y))
            return rounded(
                math.nan if nan else sign * (0.0 if math.isinf(y) else math.inf), *a[:0:-1]
            )
        return rounded(
            Fraction(x) / Fraction(y), *a[:0:-1], math.copysign(1, x) != math.copysign(1, y)
        )
    host = {"+": x + y, "-": x - y, "*": x * y}[op]
    if not (math.isfinite(x) and math.isfinite(y)):
        return rounded(host, *a[:0:-1])
    x, y = Fraction(x), Fraction(y)
    exact = {"+": x + y, "-": x - y, "*": x * y}[op]
    return rounded(exact, *a[:0:-1], None if exact else math.copysign(1, host) < 0)


COMPARE = {
    "==": lambda x, y: x == y,
    "!=": lambda x, y: x != y,
    "<>": lambda x, y: x < y or x > y,
    "<": lambda x, y: x < y,
    ">": lambda x, y: x > y,
    "<=": lambda x, y: x <= y,
    ">=": lambda x, y: x >= y,
}
WHOLE = {
    "+": lambda x, y: x + y,
    "-": lambda x, y: x - y,
    "*": lambda x, y: x * y,
    "/": lambda x, y: x // y,
    "%": lambda x, y: x % y,
    "&": lambda x, y: x & y,
    "|": lambda x, y: x | y,
    "^": lambda x, y: x ^ y,
}


def fma(a: Num, b: Num, c: Num) -> Num:
    """``a * b + c``, rounded once."""
    x, y, z = a.float(), b.float(), c.float()
    sign = math.copysign(1, x) * math.copysign(1, y)
    if not (math.isfinite(x) and math.isfinite(y)):
        return rounded(x * y + z, c.kind, c.width)
    if not math.isfinite(z):
        return rounded(z, c.kind, c.width)
    exact = Fraction(x) * Fraction(y) + Fraction(z)
    zero = sign < 0 and math.copysign(1, z) < 0
    return rounded(exact, c.kind, c.width, None if exact else zero)


def to_whole(x: Num, kind: str, width: int, how=int) -> Num:
    """A float as a whole number, or the nearest there is."""
    x = x.float()
    x = 0.0 if math.isnan(x) else x
    return whole(clamp(how(x) if math.isfinite(x) else x, kind, width), width, kind)


def normal(x: Num, kind: str) -> Num:
    """A float as a part of the largest 16-bit number."""
    v = x.float()
    v = 0.0 if math.isnan(v) else max(-1.0 if kind == "i" else 0.0, min(1.0, v))
    return whole(round(Fraction(v) * (32767 if kind == "i" else 65535)), 16, kind)


def like(x: Num, value: float) -> Num:
    """A float of the type of another."""
    return rounded(value, x.kind, x.width)


def split(x: Num) -> tuple[int, int, int]:
    """A float's sign, exponent and fraction."""
    e, m = FORMATS[x.kind, x.width]
    return x.bits >> (e + m) & 1, x.bits >> m & (1 << e) - 1, x.bits & (1 << m) - 1


def quiet(x: Num) -> int:
    return x.bits >> (FORMATS[x.kind, x.width][1] - 1) & 1


def to_even(v: float) -> float:
    return math.copysign(float(round(v)), v)


def same(f):
    """A function of floats that keeps their type, and what is not finite."""

    def of(x: Num) -> Num:
        v = x.float()
        return like(x, math.copysign(float(f(v)), v) if math.isfinite(v) else v)

    return of


FUNCTIONS = {
    "fma": fma,
    "abs": lambda x: (
        Num(x.bits & (1 << x.width - 1) - 1, x.width, x.kind)
        if x.is_float
        else whole(abs(x.int()), x.width, x.kind)
    ),
    "isNAN": lambda x: whole(math.isnan(x.float()), 1),
    "isQuietNAN": lambda x: whole(math.isnan(x.float()) and quiet(x), 1),
    "isSignalNAN": lambda x: whole(math.isnan(x.float()) and not quiet(x), 1),
    "cvtToQuietNAN": lambda x: Num(x.bits | 1 << FORMATS[x.kind, x.width][1] - 1, x.width, x.kind),
    "sign": lambda x: whole(split(x)[0], 1),
    "exponent": lambda x: whole(split(x)[1], 32, "i"),
    "mantissa": lambda x: like(x, math.frexp(x.float())[0]),
    "floor": same(math.floor),
    "trunc": same(math.trunc),
    "isEven": lambda x: whole(x.float() % 2 == 0, 1),
    "fract": lambda x: compute("-", x, FUNCTIONS["floor"](x)),
    "bitCount": lambda x: whole(x.bits.bit_count(), 32),
    "count_ones": lambda x: whole(x.bits.bit_count(), 32),
    "sqrt": lambda x: rounded(
        math.sqrt(x.float()) if x.float() >= 0 else math.nan if x.float() else x.float(),
        x.kind,
        x.width,
    ),
    "countbits": lambda x: whole(x.bits.bit_count(), 32),
    "reverse_bits": lambda x: whole(int(f"{x.bits:0{x.width}b}"[::-1], 2), x.width),
    "signext": lambda x: whole(Num(x.bits, x.width, "i").int(), 64, "i"),
    "signext_from_bit": lambda x, n: whole(
        Num(x.bits & (1 << n.int()) - 1, n.int(), "i").int(), x.width, "i"
    ),
    "f16_to_snorm": lambda x: normal(x, "i"),
    "f32_to_snorm": lambda x: normal(x, "i"),
    "f16_to_unorm": lambda x: normal(x, "u"),
    "f32_to_unorm": lambda x: normal(x, "u"),
}
CASTS = """f32_to_i32 f32_to_u32 f64_to_i32 f64_to_u32 f16_to_i16 f16_to_u16 f32_to_u8 f32_to_f16
    f16_to_f32 f32_to_f64 f64_to_f32 bf16_to_f32 f32_to_bf16 i32_to_f32 u32_to_f32 i32_to_f64
    u32_to_f64 i16_to_f16 u16_to_f16 i16_to_i32 u16_to_u32 i8_to_i32 u8_to_u32 i4_to_i32
    u4_to_u32"""
for _name in CASTS.split():
    _to = re.fullmatch(r"(bf|f|i|u)(\d+)", _name.split("_to_")[1])
    FUNCTIONS[_name] = lambda x, kind=_to[1], width=int(_to[2]): cast(x, kind, width)


# --- Running a program ------------------------------------------------------------------

TOKEN = re.compile(
    r"""\s+|//[^\n]*|(?P<cast>\d+'(?:BF|[UIFB])\b)|(?P<sized>\d+'(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)U?)
    |(?P<hex>0x[0-9a-fA-F]+)(?P<hs>ULL|LL|U)?|(?P<real>\d+\.\d+(?:e[-+]?\d+)?)(?P<rs>F)?
    |(?P<int>\d+)(?P<is>ULL|LL|U)?|(?P<name>[A-Za-z_]\w*)
    |(?P<op>\*\*|\+:|<<|>>|<=|>=|==|!=|<>|&&|\|\||[-+*/%&|^]=|[-+*/%&|^~!<>=?:;,.()\[\]{}])""",
    re.X,
)
LEVELS = (["||"], ["&&"], ["|"], ["^"], ["&"], ["==", "!=", "<>"], ["<", ">", "<=", ">="])
LEVELS += (["<<", ">>"], ["+", "-"], ["*", "/", "%"], ["**"])
CONSTANTS = {
    "INF": rounded(math.inf, "f", 64),
    "PI": rounded(math.pi, "f", 64),
    "NAN": rounded(math.nan, "f", 64),
    # (Where the nearest is taken.)
    **{f"OVERFLOW_F{n}": rounded(math.inf, "f", n) for n in (16, 32, 64)},
    **{f"UNDERFLOW_F{n}": rounded(0.0, "f", n) for n in (16, 32, 64)},
}


class Program:
    """A guide's program as statements to run."""

    def __init__(self, text: str):
        self.tokens, at = [], 0
        while at < len(text):
            m = TOKEN.match(text, at)
            if not m:
                raise UnknownError(f"the text {text[at : at + 20]!r}")
            if m.lastgroup:
                self.tokens.append(m)
            at = m.end()
        self.at = 0
        self.body = self.block(())
        if self.at < len(self.tokens):
            raise UnknownError(f"`{self.tokens[self.at][0]}`")

    def peek(self) -> str:
        return self.tokens[self.at][0] if self.at < len(self.tokens) else ""

    def take(self, *what) -> str:
        found = self.peek()
        if what and found not in what:
            raise UnknownError(f"`{found}` where `{what[0]}` was expected")
        self.at += 1
        return found

    def block(self, ends) -> list:
        out = []
        while self.peek() not in ("", *ends):
            if self.peek() == ";":
                self.take()
            else:
                out.append(self.statement())
        return out

    def statement(self):
        first = self.peek()
        if first == "if":
            arms, other = [], []
            while self.peek() in ("if", "elsif"):
                self.take()
                test = self.expression()
                self.take("then")
                arms.append((test, self.block(("elsif", "else", "endif"))))
            if self.peek() == "else":
                self.take()
                other = self.block(("endif",))
            self.take("endif")
            return "if", arms, other
        if first == "for":
            self.take()
            name = self.take()
            self.take("in")
            low = self.expression()
            self.take(":")
            high = self.expression()
            self.take("do")
            body = self.block(("endfor",))
            self.take("endfor")
            return "for", name, low, high, body
        if first == "declare":
            self.take()
            name = self.take()
            self.take(":")
            kind = self.tokens[self.at]
            self.take()
            width, kind = kind[0].split("'") if "'" in kind[0] else (None, None)
            if not width:
                raise UnknownError("a type of no name")
            many = None
            if self.peek() == "[":
                self.take()
                many = self.expression()
                self.take("]")
            return "declare", name, int(width), kind.lower(), many
        if first == "break":
            return (self.take(),)
        if first == "return":
            self.take()
            return "return", self.expression()
        target = self.unary()
        op = self.take("=", "+=", "-=", "*=", "|=", "&=", "^=", ":")
        if self.peek() == "lambda":
            self.take()
            self.take("(")
            names = []
            while self.peek() != ")":
                names.append(self.take())
                if self.peek() == ",":
                    self.take()
            self.take(")")
            self.take("(")
            if self.peek() in ("if", "for", "declare", "return"):
                body = "do", self.block((")",))
            else:
                body = self.expression()
            self.take(")")
            return "lambda", target[1], names, body
        value = self.expression()
        if self.peek() == "=":
            self.take()
            return "set", target, value, self.expression()
        if op != "=":
            value = "binary", op[:-1], target, value
        return "set", target, value

    def expression(self):
        test = self.level(0)
        if self.peek() != "?":
            return test
        self.take()
        yes = self.expression()
        self.take(":")
        return "choose", test, yes, self.expression()

    def level(self, n: int):
        if n == len(LEVELS):
            return self.unary()
        left = self.level(n + 1)
        while self.peek() in LEVELS[n]:
            op = self.take()
            left = "binary", op, left, self.level(n + 1)
        return left

    def unary(self):
        if self.peek() in ("-", "+", "!", "~"):
            return "unary", self.take(), self.unary()
        token = self.tokens[self.at] if self.at < len(self.tokens) else None
        if token is None:
            raise UnknownError("the end")
        self.at += 1
        if token["cast"]:
            width, kind = token["cast"].split("'")
            self.take("(")
            x = self.expression()
            self.take(")")
            node = "cast", x, kind.lower(), int(width)
        elif token["sized"]:
            width, value = token["sized"].rstrip("U").split("'")
            if "." in value:
                node = "number", rounded(Fraction(value), "f", int(width))
            else:
                kind = "u" if token["sized"][-1] == "U" else "i"
                node = "number", whole(int(value, 0), int(width), kind)
        elif token["hex"] or token["int"]:
            suffix = token["hs"] or token["is"] or ""
            width = 64 if "LL" in suffix else 32
            kind = "b" if token["hex"] else "u" if "U" in suffix else "i"
            node = "number", whole(int(token["hex"] or token["int"], 0), width, kind)
        elif token["real"]:
            width = 32 if token["rs"] else 64
            node = "number", rounded(Fraction(token["real"]), "f", width)
        elif token[0] == "(":
            node = self.expression()
            self.take(")")
        elif token[0] == "{":
            parts = [self.expression()]
            while self.peek() == ",":
                self.take()
                parts.append(self.expression())
            self.take("}")
            node = "join", parts
        elif token["name"]:
            node = "name", token[0]
        else:
            raise UnknownError(f"`{token[0]}`")
        while self.peek() in (".", "[", "("):
            what = self.take()
            if what == ".":
                node = "as", node, self.take()
            elif what == "[":
                high = self.expression()
                low = None
                if self.peek() == ":":
                    self.take()
                    low = self.expression()
                elif self.peek() == "+:":
                    self.take()
                    low = high
                    one = "number", whole(1, 32)
                    high = "binary", "+", low, ("binary", "-", self.expression(), one)
                self.take("]")
                node = "part", node, high, low
            else:
                args = []
                while self.peek() != ")":
                    args.append(self.expression())
                    if self.peek() == ",":
                        self.take()
                self.take(")")
                node = "call", node, args
        return node


@functools.cache
def parsed(guide: str, name: str) -> Program:
    """An instruction's program."""
    code = programs(guide).get(name)
    if not code:
        raise UnknownError("it is not in the guide")
    return Program(code)


# (The nearest is taken.)
MODE = {"IEEE": Num(1, 1), "ROUND_MODE": Num(0, 2)}
KIND = re.compile(r"(bf|f|i|u|b)(\d+)")


class LoopError(Exception):
    """Out of a loop."""


class ReturnError(Exception):
    """Out of a function, with its value."""


class Run:
    """One lane's run of a program: ``state`` is what its names hold, ``wrote`` which bits."""

    def __init__(self, guide: str, state: dict[str, Num], memory: bytearray | None = None):
        self.guide, self.state, self.memory = guide, state, memory
        self.wrote: dict[str, int] = collections.defaultdict(int)
        self.lambdas: dict = {}

    def run(self, body: list) -> None:
        for s in body:
            if s[0] == "set":
                value = self.get(s[-1])
                for to in s[1:-1]:
                    self.set(to, value)
            elif s[0] == "if":
                done = next((b for test, b in s[1] if self.get(test).bits), s[2])
                self.run(done)
            elif s[0] == "for":
                with contextlib.suppress(LoopError):
                    for k in range(self.get(s[2]).int(), self.get(s[3]).int() + 1):
                        self.state[s[1]] = whole(k, 32, "i")
                        self.run(s[4])
            elif s[0] == "declare":
                one = whole(0, s[2], s[3])
                self.state[s[1]] = [one] * self.get(s[4]).int() if s[4] else one
            elif s[0] == "break":
                raise LoopError
            elif s[0] == "return":
                raise ReturnError(self.get(s[1]))
            else:
                self.lambdas[s[1]] = s[2:]

    def get(self, x) -> Num:
        what = x[0]
        if what == "number":
            return x[1]
        if what == "name":
            if x[1] in self.state:
                return self.state[x[1]]
            if x[1] in CONSTANTS:
                return CONSTANTS[x[1]]
            raise UnknownError(f"`{x[1]}`")
        if what == "binary":
            if x[1] in ("&&", "||"):
                a = bool(self.get(x[2]).bits)
                stop = a == (x[1] == "||")
                return whole(a if stop else bool(self.get(x[3]).bits), 1)
            power = x[3][1] if x[3][0] == "cast" else x[3]
            if x[1] == "*" and power[:2] == ("binary", "**"):
                # The power alone may be out of a float's range.
                a, base, by = self.get(x[2]), self.get(power[2]), self.get(power[3]).int()
                base = cast(base, a.kind, a.width)
                if not math.isfinite(a.float()) or not a.float():
                    return cast(a, *common(a, base))
                exact = Fraction(a.float()) * Fraction(base.float()) ** max(-5000, min(by, 5000))
                return rounded(exact, *common(a, base))
            if x[1] == "==" and x[3][0] == "unary" and x[3][2] == ("number", Num(0, 64, "f")):
                a = self.get(x[2])  # `+0.0` or `-0.0`: the one and not the other
                return whole(not a.float() and split(a)[0] == (x[3][1] == "-"), 1)
            return compute(x[1], self.get(x[2]), self.get(x[3]))
        if what == "unary":
            a = self.get(x[2])
            if x[1] == "!":
                return whole(not a.bits, 1)
            if x[1] == "~":
                return whole(~a.bits, a.width, a.kind)
            if x[1] == "+":
                return a
            return Num(a.bits ^ 1 << a.width - 1, *a[1:]) if a.is_float else whole(-a.int(), *a[1:])
        if what == "choose":
            return self.get(x[2] if self.get(x[1]).bits else x[3])
        if what == "cast":
            return cast(self.get(x[1]), x[2], x[3])
        if what == "join":
            bits = width = 0
            for part in map(self.get, x[1]):
                bits, width = bits << part.width | part.bits, width + part.width
            return Num(bits, width, "b")
        if what == "do":
            try:
                self.run(x[1])
            except ReturnError as done:
                return done.args[0]
            raise UnknownError("a function that gives nothing")
        if what == "as":
            if x[1] == ("name", "WAVE_MODE"):
                return self.get(("name", x[2]))
            m = KIND.fullmatch(x[2])
            if not m:
                raise UnknownError(f"the type `{x[2]}`")
            if x[1] == ("name", "INF") or x[1] == ("name", "NAN"):
                return cast(self.get(x[1]), m[1], int(m[2]))
            if x[1][0] == "part" and x[1][1] == ("name", "MEM"):
                at, n = self.get(x[1][2]).int(), int(m[2]) // 8
                return Num(int.from_bytes(self.memory[at : at + n], "little"), 8 * n, m[1])
            a = self.get(x[1])
            return Num(a.bits & (1 << int(m[2])) - 1, int(m[2]), m[1])
        if what == "part":
            a = self.get(x[1])
            high = self.get(x[2]).int()
            if isinstance(a, list):
                return a[high]
            low = high if x[3] is None else self.get(x[3]).int()
            if high < low:  # from the last bit to the first
                bits = whole(a.bits >> high, low - high + 1)
                return FUNCTIONS["reverse_bits"](bits)
            return whole(a.bits >> low, high - low + 1)
        return self.call(x)

    def call(self, x) -> Num:
        if x[1][0] != "name":
            raise UnknownError("a call of no name")
        name = x[1][1]
        if name.startswith("Calc") and name.endswith("Addr"):
            return whole(0, 64)
        args = [self.get(a) for a in x[2]]
        if name in self.lambdas:
            names, body = self.lambdas[name]
            inner = Run(self.guide, self.state | dict(zip(names, args, strict=True)))
            inner.lambdas = self.lambdas
            return inner.get(body)
        if name in FUNCTIONS:
            return FUNCTIONS[name](*args)
        if name[:2] in ("v_", "s_"):
            mode = {k: v for k, v in self.state.items() if k in MODE}
            inner = Run(self.guide, mode | {f"S{k}": a for k, a in enumerate(args)})
            inner.run(parsed(self.guide, name.upper()).body)
            return inner.state["D0"]
        raise UnknownError(f"`{name}()`")

    def set(self, to, value: Num) -> None:
        at, width, kind = 0, None, None
        if to[0] == "as" and to[1] == ("name", "TRAPSTS"):
            return
        if to[0] == "part" and to[1][0] == "name" and isinstance(self.state.get(to[1][1]), list):
            some = self.state[to[1][1]] = self.state[to[1][1]].copy()
            k = self.get(to[2]).int()
            some[k] = cast(value, some[k].kind, some[k].width)
            return
        while to[0] != "name":
            if to[0] == "as":
                m = KIND.fullmatch(to[2])
                if not m:
                    raise UnknownError(f"the type `{to[2]}`")
                if width is None:
                    width, kind = int(m[2]), m[1]
                if to[1][0] == "part" and to[1][1] == ("name", "MEM"):
                    where, n = self.get(to[1][2]).int(), width // 8
                    self.memory[where : where + n] = cast(value, kind, width).bits.to_bytes(
                        n, "little"
                    )
                    self.wrote["MEM"] |= told(cast(value, kind, width)) << 8 * where
                    return
            elif to[0] == "part":
                high = self.get(to[2]).int()
                low = high if to[3] is None else self.get(to[3]).int()
                at += low
                width = high - low + 1 if width is None else width
                kind = kind or "b"
            else:
                raise UnknownError("an assignment to no name")
            to = to[1]
        name, old = to[1], self.state.get(to[1])
        if width is None:
            width = old.width if old and name not in ("D0", "D1", "RETURN_DATA") else value.width
            kind = old.kind if old and name not in ("D0", "D1", "RETURN_DATA") else value.kind
        value = cast(value, kind, width)
        mask = (1 << width) - 1 << at
        rest = old.bits & ~mask if old else 0
        new = Num(rest | value.bits << at, max(at + width, old.width if old else 0), kind)
        self.state[name] = (
            new if at or (old and old.width > width) else Num(value.bits, width, kind)
        )
        self.wrote[name] = self.wrote[name] & ~mask | told(value) << at


# --- On the forms -----------------------------------------------------------------------

REGISTER = re.compile(r"([vsa])(?:(\d+)|\[(\d+):(\d+)\])")


def in_lanes(arg: str) -> bool:
    """Whether an operand is a VGPR or an AGPR."""
    return re.match(r"[va][\d\[]", arg) is not None


FORMS = 8
"""Plain forms of an op that are compared: how operands are read is not what is asked here."""
PLAIN = "th:TH_ATOMIC_RETURN", "sc0:1", "offen:1"


@dataclasses.dataclass
class Want:
    """What a case must give: which bits of the results' dwords, by row and lane, and what."""

    mask: np.ndarray
    value: np.ndarray


def want(forms: ops.Forms, given: np.ndarray, before: np.ndarray, case: ops.Case) -> Want:
    """What the guide says of a case, in one workgroup."""
    guide = "gfx1201" if forms.target == "gfx1201" else "cdna"
    name = re.sub(r"_(e32|e64)$", "", case.op).upper()
    program = parsed(guide, name)
    text, _, more = case.text.partition(";")
    words = text.split(" ", 1)[1] if " " in text else ""
    for x in PLAIN:
        words = words.replace(x, "")
    if more or case.mode != ops.DEFAULT or re.search(r":(?!\d+\])", words):
        raise UnknownError("a form that is not plain")
    args = [x.strip() for x in re.split(r",\s*(?![^\[]*\])", words)] if words.strip() else []
    slots = [x.split(":") for x in case.slots.split()]
    if len(args) != len(slots):
        raise UnknownError("its operands")
    wave, scalars = forms.wave, given.reshape(-1)
    state = {
        n: int(scalars[k])
        for n, k in zip(("exec", "vcc", "m0", "scc"), (30, 32, 34, 35), strict=True)
    }
    if wave == 64 or case.op.startswith("s_"):
        state["exec"] |= int(scalars[31]) << 32
        state["vcc"] |= int(scalars[33]) << 32
    lanes = case.op.startswith(("v_", "ds_", "flat_", "global_", "buffer_", "scratch_"))
    shape = 1 + case.rows, wave
    out = Want(np.zeros(shape, np.uint32), np.zeros(shape, np.uint32))
    masks: dict[int, int] = {}
    reached = lanes and not case.op.startswith("v_")
    n = len(slots)

    def read(k: int, lane: int) -> Num:
        bits = int(slots[k][1])
        if m := REGISTER.fullmatch(args[k]):
            low = int(m[2] or m[3])
            low, words = (low - 20, scalars) if m[1] == "s" else (low - 38, given[:, lane])
            if not 0 <= low < (36 if m[1] == "s" else forms.rows):
                raise UnknownError("a register of another use")
            count = (bits + 31) // 32
            return Num(
                sum(int(w) << 32 * d for d, w in enumerate(words[low : low + count])), max(bits, 32)
            )
        named = {"vcc": "vcc", "vcc_lo": "vcc", "exec": "exec", "exec_lo": "exec", "m0": "m0"}
        if args[k] in named or args[k] == "scc":
            return whole(state[named.get(args[k], "scc")], max(bits, 32))
        if re.fullmatch(r"-?\d+", args[k]):
            return whole(int(args[k]), max(bits, 32))
        raise UnknownError("an operand that is no register")

    for lane in range(wave if lanes else 1):
        if lanes and not state["exec"] >> lane & 1:
            continue
        have = {
            "laneId": whole(lane, 32),
            "EXEC": Num(state["exec"], 64),
            "VCC": Num(state["vcc"], 64),
        }
        have |= {"SCC": Num(state["scc"], 1), "M0": Num(state["m0"], 32)} | MODE
        have |= {"WAVE32": Num(wave == 32, 1), "WAVE64": Num(wave == 64, 1)}
        have |= {"NEG": Num(0, 3), "NEG_HI": Num(0, 3), "OPSEL": Num(0, 4), "ADDR": Num(0, 64)}
        have |= {x: Num(0, 32) for x in ("OFFSET", "OFFSET0", "OFFSET1")}
        have |= {"D0": Num(0, 0), "D1": Num(0, 0)}
        source, data = 0, 0
        for k, (role, bits, old) in enumerate(slots):
            if role in ("w", "rw") and in_lanes(args[k]):
                low, count = int(old) - 38, (int(bits) + 31) // 32
                was = sum(int(w) << 32 * d for d, w in enumerate(given[low : low + count, lane]))
                have["D0" if not reached else "RETURN_DATA"] = Num(was, 32 * count)
            if role in ("w", "rw") and not lanes and args[k][0] == "s" and int(bits) <= 64:
                have["D0"] = Num(
                    sum(int(scalars[4 + d]) << 32 * d for d in range(int(bits) // 32 or 1)),
                    max(int(bits), 32),
                )
            if role == "r" and not reached:
                x = read(k, lane)
                if (
                    not in_lanes(args[k])
                    and not re.fullmatch(r"-?\d+", args[k])
                    and int(bits) == wave
                    and lanes
                    and source == 2
                    and "VCC" in programs(guide)[name]
                ):
                    have["VCC"] = x
                else:
                    have[f"S{source}"] = x
                source += 1
            elif role == "r":
                have["DATA2" if data else "DATA"] = read(k, lane)
                data += 1
        memory = None
        if reached:
            memory = bytearray(place(forms, given, before, case, lane)[0].tobytes())
        run = Run(guide, have, memory)
        run.run(program.body)
        store(out, forms, case, args, slots, run, lane, masks, given, before)
    names = ops.STATE if wave == 64 else ops.STATE[:4]
    full = (1 << wave) - 1
    for k, bits in masks.items():
        # A lane that is off gets a 0.
        for d in range(wave // 32):
            if args[k] == "null":
                continue
            if args[k] == "vcc":
                at = names.index(("vcc_lo", "vcc_hi")[d])
            elif args[k] == "exec":
                at = names.index(("exec_lo", "exec_hi")[d])
            else:
                at = len(names) + d + (4 if k and args[0][0] == "s" else 0)
            out.mask[0, at], out.value[0, at] = full & 0xFFFFFFFF, bits >> 32 * d & 0xFFFFFFFF
    del n
    return out


def place(forms, given, before, case, lane: int):
    """The dwords a lane reaches, what they hold before and where the results have them."""
    # Dwords from lane to lane.
    each = (
        int(re.search(r"b(\d+)$", case.op)[1]) // 32 if "st" in case.op and "64_b" in case.op else 8
    )
    first = case.row + 1 + vectors(case)
    near = case.op.startswith(("ds_", "scratch_"))
    rows, cols, was = [], [], []
    for d in range(each):
        at = lane * each + d
        if case.op.startswith("ds_"):
            block, of_lane = divmod(at, 4 * forms.wave)
            row, col = 4 * block + of_lane % 4, of_lane // 4
        elif near:
            row, col = d, lane
        else:
            row, col = divmod(at, forms.wave)
        rows.append(first + row)
        cols.append(col)
        if near:
            was.append(given[forms.wide + row, col])
        else:
            was.append(before[first + row, col])
    return np.array(was, np.uint32), rows, cols


def vectors(case: ops.Case) -> int:
    """The rows of the VGPRs a case writes."""
    first = case.text.split(" ", 1)[1].split(",")[0] if " " in case.text else ""
    written = [s for s in case.slots.split() if s.split(":")[0] in ("w", "rw")]
    if not written or not in_lanes(first):
        return 0
    return ((int(written[0].split(":")[1]) + 31) // 32 + 3) // 4 * 4


def told(x: Num) -> int:
    """The bits of a number that are asked for: of a NaN those that say it is one, or a quiet one
    (a chip quiets what a guide's program only moves)."""
    if not x.is_float or not math.isnan(x.float()):
        return (1 << x.width) - 1
    e, m = FORMATS[x.kind, x.width]
    return ((1 << e) - 1 << m) | quiet(x) << m - 1


def store(out, forms, case, args, slots, run, lane, masks, given, before) -> None:
    """Puts what a lane's run wrote where the results have it."""
    lanes = forms.wave if case.op.startswith("v_") else 0

    def put(row: int, col: int, name: str) -> None:
        x, wrote = run.state[name], run.wrote[name]
        for d in range((wrote.bit_length() + 31) // 32):
            out.mask[row + d, col] = wrote >> 32 * d & 0xFFFFFFFF
            out.value[row + d, col] = x.bits >> 32 * d & 0xFFFFFFFF

    names = ops.STATE if forms.wave == 64 else ops.STATE[:4]
    if not case.op.startswith(("v_", "s_")):
        if run.wrote["RETURN_DATA"] and in_lanes(args[0]) and vectors(case):
            put(1, lane, "RETURN_DATA")
        _, rows, cols = place(forms, given, before, case, lane)
        for d, (row, col) in enumerate(zip(rows, cols, strict=True)):
            row -= case.row
            if row <= case.rows and run.wrote["MEM"] >> 32 * d & 0xFFFFFFFF:
                out.mask[row, col] = run.wrote["MEM"] >> 32 * d & 0xFFFFFFFF
                out.value[row, col] = int.from_bytes(run.memory[4 * d : 4 * d + 4], "little")
        return
    if lanes:
        mask = [k for k, s in enumerate(slots) if s[0] in ("w", "rw") and not in_lanes(args[k])]
        if run.wrote["D0"] and args and slots[0][0] != "r" and in_lanes(args[0]):
            put(1, lane, "D0")
        elif run.wrote["D0"] and mask:
            masks[0] = masks.get(0, 0) | run.state["D0"].bits & 1 << lane
        if run.wrote["VCC"] and mask and mask[-1]:
            masks[mask[-1]] = masks.get(mask[-1], 0) | run.state["VCC"].bits & 1 << lane
        return
    if run.wrote["SCC"]:
        out.mask[0, 0], out.value[0, 0] = 1, run.state["SCC"].bits
    if run.wrote["D0"] and args and args[0][0] == "s":
        x, wrote = run.state["D0"], run.wrote["D0"]
        for d in range((wrote.bit_length() + 31) // 32):
            out.mask[0, len(names) + d] = wrote >> 32 * d & 0xFFFFFFFF
            out.value[0, len(names) + d] = x.bits >> 32 * d & 0xFFFFFFFF


@dataclasses.dataclass
class Verdict:
    """What the guide says of what the emulator gave."""

    target: str
    case: ops.Case
    how: str
    """``agrees``, ``differs``, ``not run`` or ``no guide``."""
    why: str = ""


# What the guides' programs do not say well, or a chip was seen to do otherwise.
APART = {
    "v_(s_)?(rcp|rsq|sqrt)_.*": "an approximation: the captures have it",
    "[vs]_rndne_.*": "a negative that rounds to 0 is -0",
    "v_fract_.*": "below 1 always, so that what rounds up to 1 is the float before it",
    "v_frexp_exp_.*": "0 has the exponent 0, a subnormal its own",
    "v_div_(scale|fmas|fixup)_.*": "captures",
    "v_dot2c?_f32_.*": "how it rounds is in captures",
    "v_cvt_(flr|floor|rpi|nearest)_i32_f32": "a NaN gives the least or the greatest: captures",
    "v_cvt_pk_u8_f32": "it rounds: captures",
    "v_med3_f(16|32)": "of two zeros either",
    "v_pack_b32_f16": "it quiets a signaling NaN, says the old one: nobody measured it",
    "v_lshl_add_u64": "a shift beyond 4 is not supported",
    "v_cvt_off_f32_i4": "the guide's table is a picture",
}


def nans_alike(op: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Where a packed op's floats are the same but for a NaN that is another: its program makes them
    one by one, then moves them as one."""
    m = re.search(r"_pk_.*(bf16|f16|f32)(_e\d+)?$", op)
    if not m:
        return np.zeros(a.shape, bool)
    out, width = np.ones(a.shape, bool), int(m[1][-2:])
    quiet_ = {"bf16": 0x7FC0, "f16": 0x7E00, "f32": 0x7FC00000}[m[1]]
    for k in range(0, 32, width):
        x, y = (n >> k & (1 << width) - 1 for n in (a, b))
        out &= (x == y) | (x & quiet_ == quiet_) & (y & quiet_ == quiet_)
    return out


def judge(forms: ops.Forms, file: ops.File, emulator: Emulator, groups: int) -> list[Verdict]:
    """Compares the first workgroups of a file's plain cases."""
    given, out = ops.inputs(forms, file.grid), []
    answer, before = ops.run(emulator, forms, file, given), ops.memory(forms, file)
    done = collections.Counter()
    for k, c in enumerate(file.cases):
        if done[c.op] == FORMS:
            continue
        if k in answer.refused:
            out.append(Verdict(forms.target, c, "not run", answer.refused[k]))
            continue
        try:
            wrong = ""
            want(forms, given[0], before[0], c)
            done[c.op] += 1
            for g in range(groups):
                w = want(forms, given[g], before[g], c)
                got = answer.results[g, c.row : c.row + 1 + c.rows]
                bad = (got & w.mask) != (w.value & w.mask)
                bad &= ~nans_alike(c.op, got, w.value)
                if bad.any():
                    row, lane = (int(x[0]) for x in np.nonzero(bad))
                    if any(re.fullmatch(x + "(_e32|_e64)?", c.op) for x in APART):
                        break
                    how = f"guide {w.value[row, lane]:#x}"
                    wrong = f"{int(bad.sum())} words; row {row}, lane {lane}: {how}"
                    wrong += f" of {w.mask[row, lane]:#x}, here {got[row, lane]:#x}; "
                    wrong += (
                        f"now {[f'{x:08x}' for x in got[1:5, lane]]} "
                        if lane < got.shape[1]
                        else ""
                    )
                    wrong += ops.operands(forms, c, given[g], lane)
                    break
            out.append(Verdict(forms.target, c, "differs" if wrong else "agrees", wrong))
        except (
            UnknownError,
            ArithmeticError,
            LookupError,
            TypeError,
            ValueError,
            AttributeError,
        ) as e:
            out.append(Verdict(forms.target, c, "no guide", f"{type(e).__name__}: {e}"))
    return out


_mine: list = []
"""A process's targets' forms, and its emulator."""


def _begin(forms: list[ops.Forms]) -> None:
    _mine[:] = forms, Emulator("new", threads=1)


def _judge(work) -> list[Verdict]:
    """``judge`` in a process of its own."""
    target, file, groups = work
    forms = _mine[0][target]
    return judge(forms, forms.files[file], _mine[1], groups)


def main() -> int:
    """Compares, and prints what differs and what is not covered."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("targets", nargs="*", default=ops.TARGETS)
    parser.add_argument("--only", default="", help="ops whose names have this")
    parser.add_argument("--groups", type=int, default=8, help="workgroups to compare")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--keep", type=Path, help="a file for every form's verdict")
    parser.add_argument("--show", action="store_true", help="every form that differs")
    given = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        work, all_ = [], []
        for n, target in enumerate(given.targets):
            here = Path(directory) / target
            here.mkdir()
            all_.append(ops.forms(target, here, given.only))
            work += [(n, k, given.groups) for k in range(len(all_[n].files))]
        with concurrent.futures.ProcessPoolExecutor(
            given.jobs, initializer=_begin, initargs=(all_,)
        ) as pool:
            verdicts = [v for some in pool.map(_judge, work, chunksize=8) for v in some]
    by = collections.defaultdict(list)
    for v in verdicts:
        by[v.target, v.case.op].append(v)
    if given.keep:
        rows = ([v.target, v.case.op, v.case.text, v.how, v.why] for v in verdicts)
        given.keep.write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts = collections.Counter()
    for (target, op), some in sorted(by.items()):
        hows = {v.how for v in some}
        how = next(h for h in ("differs", "agrees", "not run", "no guide") if h in hows)
        counts[target, how] += 1
        if how == "differs":
            wrong = [v for v in some if v.how == "differs"]
            agree = sum(v.how == "agrees" for v in some)
            print(f"{target} {op}: {len(wrong)} forms differ, {agree} agree")
            for v in wrong if given.show else wrong[:1]:
                print(f"    {v.case.text}: {v.why}")
    # Why the others are not compared.
    why = collections.defaultdict(set)
    for (target, op), some in by.items():
        if not {v.how for v in some} & {"agrees", "differs"}:
            for v in some:
                if "that is not plain" not in v.why:
                    reason = ops.reason(v.why) if v.how == "not run" else v.why
                    why[target, v.how, reason].add(op)
    for (target, how, reason), some in sorted(why.items(), key=lambda x: (x[0][:2], -len(x[1]))):
        print(f"{target}: {how}, {reason}: {len(some)} ops, {' '.join(sorted(some)[:6])}")
    for (target, how), n in sorted(counts.items()):
        print(f"{target}: {n} ops {how}")
    return any(v.how == "differs" for v in verdicts)


if __name__ == "__main__":
    sys.exit(main())

"""What becomes of a GEMM's sums, as a function that you write.

Each lane holds a few sums that stand side by side in a row of D (8 of them, 4 in the skinny
kernel). The function gets that part of D, and says what to load for it, what to compute and where
to store it:

    @finish(R=ptr)
    def add_residual(part):
        r = part.load("R")       # R's values at the part's place
        y = yield                # the sums
        y += r
        part.store("D", y)

    thin.compile(build_gemm, finish=add_residual, ..)

It is a generator with one `yield`. What it loads before, the kernel starts while the multiplies
still run where it has the registers, so nothing waits for memory at the end. The names given to
`finish` are the arguments that the kernel gets besides its own.

`standard` makes the common ones: a bias, an activation, a residual, SwiGLU.
"""

from __future__ import annotations

import functools
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass

from examples.gfx1201.gemm.epilogue import to_half
from thin.dsl import O, bf16_hi, bf16_lo, exp2, ptr, rcp, select, unpack
from thin.dsl import min as vmin

__all__ = ["SUMS", "Finish", "Part", "Row", "each", "finish", "gelu_tanh", "silu", "standard"]

LOG2E = 1.0 / math.log(2.0)
GELU_C = 2.0 * math.sqrt(2.0 / math.pi)  # the sigmoid form's factor: tanh(u) = 2 sigmoid(2u) - 1
BYTES = {"f16": 2, "bf16": 2, "f32": 4}


@dataclass(frozen=True, eq=False)
class Finish:
    """A function of a Part, and what the kernel has to know of it.

    args: the arguments it adds. pairs: W's rows come as blocks of 16 in pairs (gate and up rows,
    say), `yield` gives the sums of both, and D has N / 2 columns. name: its part of the kernel's.
    """

    run: Callable
    args: dict
    pairs: bool = False
    name: str = ""


def finish(*, pairs: bool = False, name: str | None = None, **args):
    """Make a Finish of the function below: @finish(R=ptr)."""
    return lambda f: Finish(f, args, pairs, f"_{f.__name__}" if name is None else name)


class Row:
    """Values side by side. What an operator does, it does to each; `y += r` changes y in place."""

    def __init__(self, v, values):
        self._v, self._values = v, values

    @property
    def values(self):
        """The registers."""
        return self._values

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, e):
        return self.values[e]

    def __setitem__(self, e, x) -> None:
        self.values[e] = x

    def _into(self, f, other):
        xs = other if isinstance(other, Row) else [other] * len(self)
        xs = xs.values if isinstance(xs, Row) else xs
        for e in range(len(self)):
            self[e] = f(self[e], xs[e])
        return self

    def __add__(self, other):
        return each(operator.add, self, other)

    def __mul__(self, other):
        return each(operator.mul, self, other)

    def __iadd__(self, other):
        return self._into(operator.add, other)

    def __imul__(self, other):
        return self._into(operator.mul, other)


class _Loaded(Row):
    """Values on their way: waited for, and made f32, where they are first used."""

    def __init__(self, b, words, kind: str):
        super().__init__(b.v, None)
        self._b, self._words, self._kind = b, words, kind

    @property
    def values(self):
        if self._values is None:
            self._b.wait(self._words)
            self._values = self._words if self._kind == "f32" else list(self._halves())
        return self._values

    def _halves(self):
        for w in self._words:
            for at in (0, 1):
                if self._kind == "bf16":
                    yield self._v.f32(bf16_hi(w) if at else bf16_lo(w), name="eh")
                else:
                    yield self._v.f32(unpack(w, "f16", at=at), name="eh")


def each(f, *xs) -> Row:
    """New values: f of the xs' first values, of their second and so on. A number goes to all."""
    first = next(x for x in xs if isinstance(x, Row))
    values = [x.values if isinstance(x, Row) else [x] * len(first) for x in xs]
    new = first._v.f32(n=len(first), name="y")
    for e, args in enumerate(zip(*values, strict=True)):
        new[e] = f(*args)
    return Row(first._v, new)


def silu(x: Row) -> Row:
    """X sigmoid(x), in place."""
    return _by_sigmoid(x, lambda x: x)


def gelu_tanh(x: Row) -> Row:
    """GELU's tanh form, in place: x sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3))."""
    return _by_sigmoid(x, lambda x: GELU_C * (x + 0.044715 * (x * x * x)))


def _by_sigmoid(xs, of):
    """X sigmoid(of(x)), the sigmoid as rcp(1 + exp2(-z log2 e)).

    On the hardware's transcendentals: about 1 ulp each, not correctly rounded. f(-inf) = -0,
    f(+inf) = +inf, a NaN stays one.
    """
    for e, x in enumerate(xs.values):
        sig = xs._v.f32(rcp(1.0 + exp2(of(x) * -LOG2E)), name="sig")
        xs[e] = select(x < -3.4028234e38, -0.0, x * sig)
    return xs


class Part:
    """The values of D that a lane holds: `count` of row `row`, from column `col` on.

    With pairs, D's columns are half of W's rows, and the bias of gate block 2 j is at W's row
    32 j: `load_col` counts W's rows, all else D's columns. Lanes past M or N load what is at the
    edge, and store nothing.

    The kernel makes it: `store_d` stores D, `place` is its own word for where this is, `col` a
    function for a column not computed yet.
    """

    def __init__(self, kernel, count: int, row, col, wcol, place):
        self.b, self.kern, self.half = kernel.b, kernel.kern, kernel.p.half
        self.count, self.row, self.wcol, self.place = count, row, wcol, place
        self.m, self.w_rows = kernel.m_rows, kernel.n_cols
        self.n = self.w_rows >> 1 if kernel.p.finish.pairs else self.w_rows
        self._kernel, self._col = kernel, col
        self.by_w = False  # whether `load_col` was called

    @property
    def col(self):
        """The first of its columns of D."""
        if callable(self._col):
            self._col = self._col()
        return self._col

    def load(self, name: str, kind: str | None = None) -> Row:
        """The values at this place of a tensor shaped as D; kind "f32", or the kernel's 16 bits."""
        v, kind = self.b.v, kind or self.half
        (base,) = self.kern.load(name)
        row = v.u32(vmin(self.row, self.m - 1), name="rrow")
        col = vmin(self.col, self.n - self.count)
        words = self._words(kind)
        self._start(words, v.u32((row * self.n + col) * BYTES[kind], name="roff"), base)
        return _Loaded(self.b, words, kind)

    def load_col(self, name: str, kind: str | None = None, block: int = 0) -> Row:
        """The values for these columns of a tensor of N; block 1: for the second of a pair."""
        kind = kind or self.half
        (base,) = self.kern.load(name)
        col = self.wcol + 16 * block if block else self.wcol
        self.by_w = True
        off = self.b.v.u32(vmin(col, self.w_rows - self.count) * BYTES[kind], name="boff")
        words = self._words(kind)
        self._start(words, off, base)
        return _Loaded(self.b, words, kind)

    def _words(self, kind):
        n = self.count * BYTES[kind] // 4
        return self.b.v.f32(n=n, name="ew") if kind == "f32" else self.b.v.u32(n=n, name="ew")

    def _start(self, words, off, base):
        for at in range(0, words.n, 4):
            more = {"offset": 4 * at} if at else {}
            self.b.emit(O.global_load(words[at : at + 4], off, base, **more))

    def store(self, name: str, y: Row, kind: str | None = None) -> None:
        """Store y at this place of D, or of another tensor shaped as it."""
        if name == "D":
            assert kind is None, "D's type is the kernel's `out`"
            self._kernel.store_d(self, y)
            return
        b, v, kind = self.b, self.b.v, kind or self.half
        (base,) = self.kern.load(name)
        words = y.values if kind == "f32" else to_half(b, list(y.values), kind)
        off = v.u32((self.row * self.n + self.col) * BYTES[kind], name="soff")
        with b.lanes(self.row < self.m, self.col < self.n):
            for at in range(0, words.n, 4):
                more = {"offset": 4 * at} if at else {}
                b.emit(O.global_store(off, words[at : at + 4], base, **more))


def started(made: Finish, part: Part):
    """The function on its part, run up to its `yield`: its loads are on their way."""
    steps = made.run(part)
    next(steps)
    return steps


def ended(steps, sums) -> None:
    """Give it the sums, and let it end."""
    try:
        steps.send(sums)
    except StopIteration:
        return
    raise TypeError("a finish has one `yield`")


@functools.cache
def standard(
    bias: bool = False, act: str | None = None, residual: bool = False, glu: bool = False
) -> Finish:
    """D = act(sums + BIAS) + R, each of them if asked for; act "silu" or "gelu_tanh".

    glu: D = act(gate + BIAS) (up + BIAS) + R of W's gate and up rows, interleaved in blocks of 16
    (SwiGLU with "silu", GeGLU with "gelu_tanh"). BIAS has W's N rows, R is shaped as D.
    """
    apply = {None: None, "silu": silu, "gelu_tanh": gelu_tanh}[act]
    assert apply or not glu, "glu needs an activation"

    def run(part):
        r = part.load("R") if residual and not glu else None
        sums = yield
        blocks = sums if glu else (sums,)
        y = blocks[0]
        for k, x in enumerate(blocks) if bias else ():
            x += part.load_col("BIAS", block=k)
        if apply:
            apply(y)
        if glu:
            y *= blocks[1]
        if residual:
            y += r or part.load("R")
        part.store("D", y)

    args = ({"BIAS": ptr} if bias else {}) | ({"R": ptr} if residual else {})
    names = ["b"] * bias + [f"glu_{act}" if glu else act] * bool(act) + ["r"] * residual
    return Finish(run, args, glu, "".join(f"_{x}" for x in names))


SUMS = standard()
"""D = the sums."""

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
still run where it has the registers, so nothing waits for memory at the end. These registers can
cost a kernel waves, though: for many loads or a small M, time it with the loads after the `yield`
too. The names given to `finish` are the arguments that the kernel gets besides its own.

`standard` makes the common ones: a bias, an activation, a residual, SwiGLU.
"""

from __future__ import annotations

import functools
import math
import operator
from collections.abc import Callable, Generator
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
    say), `yield` gives the sums of both, and D has N / 2 columns. transposed: a lane's sums stand
    below each other, 8 rows of a column. name: its part of the kernel's.
    """

    run: Callable
    args: dict
    pairs: bool = False
    transposed: bool = False
    name: str = ""


def finish(*, pairs: bool = False, transposed: bool = False, name: str | None = None, **args):
    """Make a Finish of the function below: @finish(R=ptr)."""
    return lambda f: Finish(f, args, pairs, transposed, f"_{f.__name__}" if name is None else name)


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

    def __init__(self, b, words, kind: str, shared: bool):
        super().__init__(b.v, None)
        self._b, self._words, self._kind, self._shared = b, words, kind, shared

    def __setitem__(self, e, x) -> None:
        if self._shared:
            raise TypeError("what `load_col` gives is every row's: y = x * 2 makes a new one")
        super().__setitem__(e, x)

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

    Where a tensor is not shaped as D, `at` says where the values are, in bytes from its start.
    A transposed finish's part is `count` rows from `row` on, of column `col`, and needs that.

    A kernel's wave holds many parts, in rows and columns. What is the same for those side by side,
    or below each other, `per_row` and `per_col` compute once.

    The kernel makes it, and its `store_part` stores what is shaped as D. `place` is the part's row
    and column among the wave's parts, `col` a function for a column not computed yet, `shared`
    what the parts share.
    """

    def __init__(self, kernel, count: int, row, col, wcol, place, shared=None):
        self.b, self.kern, self.half = kernel.b, kernel.kern, kernel.p.half
        self.count, self.row, self.wcol, self.place = count, row, wcol, place
        self.m, self.w_rows = kernel.m_rows, kernel.n_cols
        self.n = self.w_rows >> 1 if kernel.made.pairs else self.w_rows
        self._kernel, self._col = kernel, col
        self._shared = {} if shared is None else shared
        self.by_w = False  # whether `load_col` was called
        self.held = [
            0,
            0,
        ]  # the registers of its loads: until it ends, and until the last part does

    @property
    def col(self):
        """The first of its columns of D."""
        if callable(self._col):
            self._col = self._col()
        return self._col

    def load(self, name: str, kind: str | None = None, *, at=None, count: int = 0) -> Row:
        """The values at this place of a tensor shaped as D; kind "f32", or the kernel's 16 bits.

        Or `count` values (the part's, by default) from byte `at` of any tensor.
        """
        kind = kind or self.half
        (base,) = self.kern.load(name)
        if at is None:
            row = self.b.v.u32(vmin(self.row, self.m - 1), name="rrow")
            at = (row * self.n + vmin(self.col, self.n - self.count)) * BYTES[kind]
        return self._load(base, at, kind, count or self.count, False)

    def load_col(self, name: str, kind: str | None = None, block: int = 0) -> Row:
        """The values for these columns of a tensor of N; block 1: for the second of a pair.

        They are loaded once for all the rows, so they cannot be changed in place.
        """
        kind = kind or self.half
        self.by_w = True

        def load():
            (base,) = self.kern.load(name)
            at = vmin(self.wcol + 16 * block, self.w_rows - self.count) * BYTES[kind]
            return self._load(base, at, kind, self.count, True)

        return self.per_col((name, kind, block), load)

    def per_row(self, name, make):
        """What make() gives, for all the parts of these rows: called for the first of them."""
        return self.once((name, "row", self.place and self.place[0]), make)

    def per_col(self, name, make):
        """What make() gives, for all the parts of these columns: called for the first of them."""
        return self.once((name, "col", self.place and self.place[1]), make)

    def once(self, key, make):
        """What make() gives, called once for a key."""
        if key not in self._shared:
            self._shared[key] = make()
        return self._shared[key]

    def _load(self, base, at, kind, count, shared) -> _Loaded:
        v, n = self.b.v, count * BYTES[kind] // 4
        words = (v.f32 if kind == "f32" else v.u32)(n=n, name="ew")
        off = v.u32(at, name="eoff")
        for w in range(0, n, 4):
            more = {"offset": 4 * w} if w else {}
            self.b.emit(O.global_load(words[w : w + 4], off, base, **more))
        self.held[shared] += n
        return _Loaded(self.b, words, kind, shared)

    def store(self, name: str, y: Row, kind: str | None = None, *, at=None) -> None:
        """Store y at this place of D, or of another tensor shaped as it; or from byte `at` on."""
        b, v, out = self.b, self.b.v, self._kernel.p.output.type
        assert name != "D" or kind in (None, out) or at is not None, "D is of the kernel's type"
        kind = out if name == "D" else kind or self.half
        if at is None and kind == out:
            self._kernel.store_part(self, name, y)
            return
        (base,) = self.kern.load(name)
        words = y.values if kind == "f32" else to_half(b, list(y.values), kind)
        at = (self.row * self.n + self.col) * BYTES[kind] if at is None else at
        off = v.u32(at, name="soff")
        with b.lanes(self.row < self.m, self.col < self.n):
            for w in range(0, words.n, 4):
                more = {"offset": 4 * w} if w else {}
                b.emit(O.global_store(off, words[w : w + 4], base, **more))

    def store_squares(self, name: str, y: Row) -> None:
        """Add y's squares to its row's sums in `name`, f32 [M][N / 32]: one of each 32 columns.

        The GEMM that reads D as its A can take a norm from them (build_gemm's sums).
        """
        self._kernel.store_squares(self, name, y)


def started(made: Finish, part: Part):
    """The function on its part, run up to its `yield`: its loads are on their way."""
    steps = made.run(part)
    if not isinstance(steps, Generator) or next(steps, steps) is steps:
        raise TypeError(f"{made.name}: a finish has one `yield`, which gives it the sums")
    return steps


def ended(steps, sums) -> None:
    """Give it the sums, and let it end."""
    try:
        steps.send(sums)
    except StopIteration:
        return
    raise TypeError("a finish has one `yield`, and here is a second")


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
    return Finish(run, args, glu, name="".join(f"_{x}" for x in names))


SUMS = standard()
"""D = the sums."""

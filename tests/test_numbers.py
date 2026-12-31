"""What expressions compute: random ones of the fuzzer's, in every type, beside numpy."""

import operator

import numpy as np
import pytest

import thin
from tests.fuzz import CONST, GIVEN, VARS, Program, buffers, define, text
from thin.target import target, target_names, targeting

LANES = 256
TYPES = {"u32": np.uint32, "i32": np.int32, "u64": np.uint64, "f32": np.float32, "cond": np.bool_}


class Number:
    """A value of every lane."""

    def __init__(self, a, ty: str):
        self.a, self.ty = np.broadcast_to(np.asarray(a), LANES).astype(TYPES[ty]), ty

    def __getitem__(self, k):
        raise TypeError("not one of several")

    def with_(self, other) -> np.ndarray:
        """Another operand as this one's type; for a u64 widened, an i32 by its sign."""
        if not isinstance(other, Number):
            if self.ty in ("f32", "cond"):
                return np.asarray(other, TYPES[self.ty])
            other = np.asarray(other % (1 << 64), np.uint64)
        else:
            other = other.a
        if self.ty == "u64":
            other = other.astype(np.int64)
        return other.astype(TYPES[self.ty])


def _binary(f, gives=None, turned=False):
    def op(self, other):
        a, b = self.a, self.with_(other)
        return Number(f(b, a) if turned else f(a, b), gives or self.ty)

    return op


for name in "add sub mul and_ or_ xor lshift rshift floordiv mod".split():
    f, name = getattr(operator, name), name.strip("_")
    setattr(Number, f"__{name}__", _binary(f))
    setattr(Number, f"__r{name}__", _binary(f, turned=True))
for name in "lt le gt ge eq ne".split():
    setattr(Number, f"__{name}__", _binary(getattr(operator, name), "cond"))
Number.__hash__ = None
Number.__invert__ = lambda x: Number(~x.a, x.ty)
Number.__neg__ = lambda x: Number(-x.a, x.ty)
Number.__abs__ = lambda x: Number(abs(x.a), x.ty)


def functions(wave: int) -> dict:
    """The language's functions on such values, in waves of so many lanes."""

    def waves(x, n=wave):
        return x.a.reshape(-1, n)

    def of(x, a):
        """One number of each wave, for all its lanes."""
        return Number(np.repeat(a, wave), x)

    def folded(f):
        def of_all(x, *more):
            typed = next(y for y in (x, *more) if isinstance(y, Number))
            out = typed.with_(x)
            for y in more:
                out = f(out, typed.with_(y))
            return Number(out, typed.ty)

        return of_all

    def med3(x, y, z):
        three = [np.broadcast_to(x.with_(v), LANES) for v in (x, y, z)]
        return Number(np.sort(three, axis=0)[1], x.ty)

    def select(c, x, y):
        typed = x if isinstance(x, Number) else y
        return Number(np.where(c.a, typed.with_(x), typed.with_(y)), typed.ty)

    def across(x, op, n):
        a = waves(x, n)
        # (Lane 0 with 4, 2 with 6 and so on: a sum of floats is rounded by its order.)
        for half in (n >> k for k in range(1, n.bit_length())):
            a = (np.add if op == "add" else np.fmax)(a[:, :half], a[:, half : 2 * half])
        return Number(np.repeat(a[:, 0], n), "f32")

    def rank(c, base):
        before = np.cumsum(waves(c), 1) - waves(c)
        return Number(before.ravel(), "u32") + base

    def cvt_u32(x):
        return Number(np.clip(np.nan_to_num(x.a.astype(np.float64)), 0, 2**32 - 1), "u32")

    def popcount(x):
        if x.ty == "cond":
            return of("u32", waves(x).sum(1))
        return Number(np.bitwise_count(x.a), "u32")

    def fma(x, y, z):
        return Number(x.a.astype(np.longdouble) * x.with_(y) + z, "f32")

    wide = lambda x, y: x.a.astype(np.uint64) * x.with_(y)  # noqa: E731
    return {
        "min": folded(np.fmin),
        "max": folded(np.fmax),
        "min3": folded(np.fmin),
        "max3": folded(np.fmax),
        "med3": med3,
        "select": select,
        "across": across,
        "rank": rank,
        "popcount": popcount,
        "fma": fma,
        "cvt_u32": cvt_u32,
        "cvt_f32": lambda x: Number(x.a, "f32"),
        "first_lane": lambda x: of(x.ty, waves(x)[:, 0]),
        "lane_read": lambda x, k: of(x.ty, waves(x)[:, k.a[0] if isinstance(k, Number) else k]),
        "shuffle": lambda x, k: Number(np.take_along_axis(waves(x), waves(k), 1).ravel(), x.ty),
        "any": lambda x: of("cond", waves(x).any(1)),
        "all": lambda x: of("cond", waves(x).all(1)),
        "mulhi": lambda x, y: Number(wide(x, y) >> np.uint64(32), "u32"),
        "mul_wide": lambda x, y: Number(wide(x, y), "u64"),
        "mad24": lambda x, y, z: x * y + z,
        "u32": lambda x: Number(x.a, "u32"),
        "i32": lambda x: Number(x.a, "i32"),
    }


def variables() -> dict:
    """What the fuzzer's programs begin with."""
    i = Number(np.arange(LANES), "u32")
    several = [Number((i.a & 7).astype(np.float32) + n, "f32") for n in range(12)]
    n, w = GIVEN["n"], Number(GIVEN["w"], "u64")
    out = {"i": i, "n": Number(n, "u32"), "j": Number(i.a.astype(np.int32) - 100, "i32")}
    out |= {"h": Number(n - 9, "i32"), "w": w, "q": w + i, "f": Number(i.a * 0.5, "f32")}
    return out | {"m": (i & 3) == 1, "d": Number(GIVEN["d"], "u32")} | {
        "e": several[:4], "g": several[4:]
    }  # fmt: skip


SLOTS = 14


def expressions(seed: int, target: str) -> list[tuple[str, str]]:
    """Some, and their types."""
    p = Program(seed, target)
    p.vars = [*VARS]
    # (How a chip approximates those is another test's.)
    p.forms = [
        [*r[:4], [c for c in r[4] if c not in ("sqrt", "rcp", "exp2")], r[5]] for r in p.forms
    ]
    each = [(p.choice([*CONST]), p.choice("vvs")) for _ in range(SLOTS)]
    each = [(t, "v" if t == "f32" else file) for t, file in each]
    return [(text(p.expr(t, file, 4)), t) for t, file in each]


@pytest.mark.parametrize("name", target_names())
def test_expressions_compute_what_numpy_does(name):
    with targeting(name):
        wave = target().wave
        for seed in range(100):
            some = expressions(seed, name)
            code = "".join(f"put({k}, {x}, '{t}')\n" for k, (x, t) in enumerate(some))
            x, out = buffers()
            kernel = thin.compile(lambda code=code: define("k", code))
            kernel.bind(2, {"x": x, "out": out, **GIVEN}).emulate()
            rows = out.reshape(LANES, 32)
            for k, (expression, t) in enumerate(some):
                size = 2 if t == "u64" else 1
                got = rows[:, 2 * k : 2 * k + size].copy().view(TYPES[t])[:, 0]
                with np.errstate(all="ignore"):
                    want = eval(expression, functions(wave) | variables())
                want = Number(want.a if isinstance(want, Number) else want, t).a
                wrong = np.flatnonzero((got != want) & ~((got != got) & (want != want)))
                assert not wrong.size, (
                    f"seed {seed}: {expression}: lane {wrong[0]}: {got[wrong[0]]}, "
                    f"numpy {want[wrong[0]]}"
                )

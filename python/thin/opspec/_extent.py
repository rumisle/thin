"""Extents: a tensor's bytes as a formula of a kernel's arguments, for the prover's hints.

An op lowered through an implementation knows the size of every tensor it hands
a kernel: the signature's shape at the served view. A served field is a kernel
argument of the same name (``lower`` refuses an implementation where it is not),
every other field is fixed for the kernels the implementation compiled for the op.
So the signature, evaluated with each served field standing for its argument,
gives each tensor's bytes as a polynomial in the kernel's arguments.
"""

from __future__ import annotations

import operator

__all__ = ["extents"]


class Unstated(Exception):
    """A size the formulas cannot state (a division, a power): no extent."""


class Arg(int):
    """A served field in a signature: its value, and the polynomial it stands for.

    ``poly``: monomial (sorted argument names) → coefficient. Only ``+``, ``-``
    and ``*`` keep a polynomial; anything else raises Unstated, so a size is a
    formula or no extent at all, never the value at the op.
    """

    def __new__(cls, value, poly):
        """The int value standing for poly."""
        a = super().__new__(cls, value)
        a.poly = poly
        return a

    @classmethod
    def of(cls, name: str, value: int) -> Arg:
        """The argument name, at value."""
        return cls(value, {(name,): 1})

    @staticmethod
    def _poly(v) -> dict:
        if isinstance(v, Arg):
            return v.poly
        if isinstance(v, bool) or not isinstance(v, int):
            raise Unstated(f"{v!r} in a size")
        return {(): int(v)} if v else {}

    @staticmethod
    def _sum(p: dict, q: dict, sign: int) -> dict:
        out = dict(p)
        for m, c in q.items():
            out[m] = out.get(m, 0) + sign * c
        return {m: c for m, c in out.items() if c}

    @staticmethod
    def _prod(p: dict, q: dict) -> dict:
        out: dict = {}
        for m1, c1 in p.items():
            for m2, c2 in q.items():
                m = tuple(sorted(m1 + m2))
                out[m] = out.get(m, 0) + c1 * c2
        return {m: c for m, c in out.items() if c}

    def __add__(self, o):
        return Arg(int(self) + int(o), self._sum(self.poly, self._poly(o), 1))

    def __radd__(self, o):
        return Arg(int(o) + int(self), self._sum(self._poly(o), self.poly, 1))

    def __sub__(self, o):
        return Arg(int(self) - int(o), self._sum(self.poly, self._poly(o), -1))

    def __rsub__(self, o):
        return Arg(int(o) - int(self), self._sum(self._poly(o), self.poly, -1))

    def __mul__(self, o):
        return Arg(int(self) * int(o), self._prod(self.poly, self._poly(o)))

    def __rmul__(self, o):
        return Arg(int(o) * int(self), self._prod(self._poly(o), self.poly))

    def _unstated(self, *_):
        raise Unstated("a size divides, shifts or raises a served field")

    __floordiv__ = __rfloordiv__ = __truediv__ = __rtruediv__ = _unstated
    __mod__ = __rmod__ = __pow__ = __rpow__ = __neg__ = _unstated
    __lshift__ = __rlshift__ = __rshift__ = __rrshift__ = __divmod__ = _unstated
    __and__ = __rand__ = __or__ = __ror__ = __xor__ = __rxor__ = _unstated


def formula(v) -> str:
    """The hints' text of a size: ``"16384"``, ``"4*n"``, ``"2*K*M + 4"``."""
    poly = Arg._poly(v)
    terms = sorted(poly.items(), key=lambda t: (-len(t[0]), t[0]))
    out = ""
    for m, c in terms:
        mag = abs(c)
        text = "*".join(([str(mag)] if mag != 1 or not m else []) + list(m))
        out += (" - " if c < 0 else " + ") + text if out else ("-" if c < 0 else "") + text
    return out or "0"


def _bytes(t) -> object:
    """A signature tensor's bytes, an int or an Arg; Unstated below a byte an element."""
    width = t.dtype.width
    if width % 8:
        raise Unstated(f"{t.dtype.name}: {width}-bit elements")
    n = width // 8
    for s in t.shape:
        operator.index(s)
        n = n * s
    return n


def sizes(view, served) -> dict:
    """Tensor name → its bytes (int or Arg) at the served view; tensors it cannot state left out."""
    sym = object.__new__(type(view))
    sym.__dict__.update(view.__dict__)
    for n in served:
        sym.__dict__[n] = Arg.of(n, int(view.__dict__[n]))
    try:
        signature = type(view).signature(sym)
    except Unstated:
        return {}
    out = {}
    for name, t in signature.items():
        if t.shared:
            continue
        try:
            out[name] = _bytes(t)
        except Unstated:
            continue
    return out


def extents(view, served, op, bound) -> dict:
    """Pointer argument → extent formula for one Bound: each pointer given one of op's tensors.

    A formula names only the kernel's own scalar arguments, bound to the corresponding
    op values; otherwise it is left out.
    """
    known = sizes(view, served)
    scalars = {n for n, r in bound.kernel.args.items() if r.get("kind") != "ptr"}
    out = {}
    for arg, v in bound.args.items():
        if bound.kernel.args.get(arg, {}).get("kind") != "ptr":
            continue
        tensor = next((n for n, t in op.tensors.items() if v is t), None)
        if tensor is None or tensor not in known:
            continue
        size = known[tensor]
        names = {a for m in Arg._poly(size) for a in m}
        if names <= scalars and all(bound.args.get(n) == getattr(op, n) for n in names):
            out[arg] = formula(size)
    return out

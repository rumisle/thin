"""A weight packed for the gfx1201 GEMM family: every fact of its layout decided once.

A raw weight (a checkpoint's tensors, GGUF blocks, a 16-bit or 8-bit matrix) is converted once
(convert.py) into a PackedWeight: its planes in their one device layout (formats.canonical: the
codes in 16-row stripes, the side plane in side16; W's rows padded where plan.ldb_of says) and
the facts the planner and the kernels read from it (its plane form, N, K, the format's group, zero
convention, records, code table, act-order's gather). The forward path only reads it.

    pw = convert.gptq_to_w4(qweight, qzeros, scales, g=128)   # a PackedWeight
    pw = pack({"B": w16, "dtype": "f16"}, n, half="bf16")       # a 16-bit W
"""

from __future__ import annotations

from collections.abc import Mapping  # (pack's input: a converter's planes and facts)
from dataclasses import dataclass, field, replace

import numpy as np

from examples.gfx1201.gemm.formats import BITS, canonical, plumbing
from examples.gfx1201.gemm.formats.layout import pad_ldb

PLANES = ("B", "B2", "SZ", "H", "GS", "GRID", "SB")  # a weight's kernel arguments (SB: 8-bit W's)
FORMAT = ("g", "zero", "kscale", "table", "side16")  # the build's format parameters


def code_bits(dtype: str) -> int:
    """The bits a k of a plane form's codes plane B."""
    p = plumbing(dtype)
    return 16 if p in ("f16", "bf16") else BITS.get(p, 8)


@dataclass(frozen=True, eq=False)
class PackedWeight:
    """A weight in its device layout and the facts of it (pack makes one)."""

    dtype: str  # the plane form the kernels build for (f16, i8, fp8, w4, w2, w8g, f8, iq2_xxs, ...)
    n: int  # W's rows (D's columns)
    k: int
    planes: dict = field(repr=False)  # the kernel arguments it fills, by name (PLANES)
    half: str | None = None  # the 16-bit type its values are in (f16 W, pairs); None: either
    g: int | None = None  # the group of a pair / record form (along K)
    zero: str | None = None  # "sz" / "ab" (formats.layout.ZEROS)
    kscale: str | None = None  # the records' type (formats.records.SPEC)
    table: tuple | None = None  # a code table (w4's)
    side16: bool = False  # the side plane in 16-row blocks
    ldb: int | None = None  # B's rows ldb k apart (padded; plan.ldb_of), None: K apart
    perm: np.ndarray | None = field(default=None, repr=False)  # act-order: A's gather
    exact: bool | None = None  # the conversion is exact (its 16-bit values represent the source)

    @property
    def form(self) -> str:
        """The planner's and the table's name of it: its plane form, bf16 for bf16 16-bit W."""
        return "bf16" if self.dtype == "f16" and self.half == "bf16" else self.dtype

    @property
    def bits(self) -> int:
        """The bits a k of its codes plane."""
        return code_bits(self.dtype)

    @property
    def fmt(self) -> dict:
        """Its format's build parameters (those set)."""
        return {x: getattr(self, x) for x in FORMAT if _set(getattr(self, x))}


def facts(dtype, n, k, half=None, g=None, zero=None, kscale=None, table=None, ldb="auto"):
    """A PackedWeight of a form's facts and no planes (a plan's input; a benchmark's own planes).

    side16 and ldb decided as pack decides them (formats.canonical, model.ldb_of).
    """
    from examples.gfx1201.gemm import model
    from examples.gfx1201.gemm.formats import WeightFormat

    wf = WeightFormat(dtype, half or "f16", g or 128, zero or "sz", kscale, table)
    side16 = n % 16 == 0 and (wf.grouped or bool(wf.kscale))
    ldb = model.ldb_of(k, code_bits(dtype)) if ldb == "auto" else ldb
    table = tuple(int(x) for x in table) if table is not None and table[0] != "f16" else table
    return PackedWeight(dtype, n, k, {}, half, g, zero, kscale, table, side16, ldb)


def to(pw: PackedWeight, fn) -> PackedWeight:
    """Return pw with fn applied to its planes and act-order gather (e.g. torch tensors, a GPU)."""
    perm = None if pw.perm is None else fn(pw.perm)
    return replace(pw, planes={x: fn(v) for x, v in pw.planes.items()}, perm=perm)


def padded(pw: PackedWeight, ldb: int, fill: int = 0) -> PackedWeight:
    """Return pw (unpadded) with its codes plane's rows ldb k apart (striped: 16-row groups)."""
    if pw.ldb is not None:
        raise ValueError(f"{pw.dtype}: already padded (ldb {pw.ldb})")
    b = pad_ldb(pw.planes["B"], pw.n, pw.k, ldb, plumbing(pw.dtype), fill)
    return replace(pw, planes={**pw.planes, "B": b}, ldb=ldb)


def _set(v) -> bool:
    return v is not None and v is not False


def pack(c: Mapping, n: int, k: int | None = None, half: str | None = None, ldb="auto"):
    """A PackedWeight of a converter's planes and parameters c (a dict, or a PackedWeight).

    The planes in their device layout (formats.canonical); ldb "auto": W's rows padded where
    plan.ldb_of says (a row-major plane at a conflicting row stride), a number: that stride,
    None: not padded. K from the codes plane's bytes where not given.
    """
    from examples.gfx1201.gemm import model

    if isinstance(c, PackedWeight):
        return c
    c = dict(c)
    dtype = c.pop("dtype")
    bits = code_bits(dtype)
    b = np.ascontiguousarray(c["B"])
    if k is None:
        k, rest = divmod(b.nbytes * 8, n * bits)
        if rest:
            raise ValueError(f"{dtype}: B's {b.nbytes} bytes are not N {n} rows of whole k")
    c = canonical({**c, "dtype": dtype}, n)
    if ldb == "auto":
        ldb = model.ldb_of(k, bits)
    if ldb is not None and ldb != k:
        if ldb < k or ldb % 16:
            raise ValueError(f"{dtype}: ldb {ldb}: K {k} or more, in 16s")
        c["B"] = pad_ldb(c["B"], n, k, ldb, plumbing(dtype))
    planes = {x: c[x] for x in PLANES if c.get(x) is not None}
    facts = {x: c[x] for x in (*FORMAT, "perm", "exact") if c.get(x) is not None}
    if "table" in facts and not isinstance(facts["table"], tuple):  # (a build parameter: hashable)
        facts["table"] = tuple(int(x) for x in facts["table"])
    return PackedWeight(dtype, n, k, planes, half=half, ldb=ldb, **facts)

"""Numbers to try instructions with: the edges of each kind, random bits, and moderate ones."""

from __future__ import annotations

import numpy as np

INT = """0 1 2 3 7 8 15 16 23 31 32 33 63 64 255 256 0x7FFF 0x8000 0xFFFF 0x10000 0x7FFFFF 0x800000
    0xFFFFFF 0x1000000 0x7FFFFFFF 0x80000000 0x80000001 0xAAAAAAAA 0x55555555 0xFFFFFF80
    0xFFFFFFF0 0xFFFFFFFE 0xFFFFFFFF"""
F16 = """0 0x8000 1 0x8001 0x3FF 0x400 0x8400 0x401 0x3800 0x3C00 0xBC00 0x3C01 0x3BFF 0x3E00
    0x4000 0x4100 0xC248 0x5BFF 0x6400 0x6800 0x7800 0x7BFF 0xFBFF 0x7C00 0xFC00 0x7C01 0xFD55
    0x7E00 0xFE00 0x7E55 0x1400 0x9000"""
F32 = """0 0x80000000 1 0x80000001 0x7FFFFF 0x807FFFFF 0x800000 0x80800000 0x800001 0x3F000000
    0xBF000000 0x3F800000 0xBF800000 0x3F800001 0x3F7FFFFF 0x3FC00000 0x40000000 0x40200000
    0x40490FDB 0x477FE000 0x477FF000 0x477FEFFF 0x38800000 0x387FC000 0x33000000 0x33000001
    0x4B000000 0x4B800000 0x4EFFFFFF 0x4F000000 0xCF000000 0x4F7FFFFF 0x4F800000 0x5F000000
    0x5F800000 0x7F7FFFFF 0xFF7FFFFF 0x7F800000 0xFF800000 0x7F800001 0xFFA00000 0x7FC00000
    0xFFC54321 0x43000000 0xC3160000 0xC2FC0000 0x1F800000 0x1F000000"""
F64 = """0 0x8000000000000000 1 0x8000000000000001 0xFFFFFFFFFFFFF 0x10000000000000
    0x3FE0000000000000 0x3FF0000000000000 0xBFF0000000000000 0x3FF0000000000001
    0x3FEFFFFFFFFFFFFF 0x4004000000000000 0x41DFFFFFFFC00000 0x41E0000000000000
    0xC1E0000000000000 0xC1E0000000200000 0x41EFFFFFFFE00000 0x41F0000000000000
    0x47EFFFFFE0000000 0x47EFFFFFF0000000 0x3690000000000000 0x3690000000000001
    0x380FFFFFE0000000 0x7FEFFFFFFFFFFFFF 0x7FF0000000000000 0xFFF0000000000000
    0x7FF0000000000001 0x7FF8000000000000 0xFFF8000000012345 0x4330000000000001
    0x3CA0000000000000"""


def _edges(text: str) -> np.ndarray:
    return np.array([int(x, 0) for x in text.split()], np.uint64)


EDGES = {"int": _edges(INT), "f16": _edges(F16), "f32": _edges(F32), "f64": _edges(F64)}
BITS = {"int": 32, "f16": 16, "f32": 32, "f64": 64}


def _moderate(kind: str, n: int, rng) -> np.ndarray:
    """Numbers whose sums and products are numbers."""
    if kind == "int":
        return rng.integers(-40, 70, n).astype(np.uint32)
    if kind == "bf16":
        return rng.normal(0, 4, n).astype(np.float32).view(np.uint32) >> 16
    dtype = {"f16": np.float16, "f32": np.float32, "f64": np.float64}[kind]
    x = (rng.normal(0, 1, n) * 2.0 ** rng.integers(-6, 7, n)).astype(dtype)
    return x.view(f"u{dtype().nbytes}")


def of(kind: str, n: int, rng) -> np.ndarray:
    """``n`` numbers' bits: half are edges, the others random bits or moderate."""
    bits = BITS[kind]
    out = rng.choice(EDGES[kind], n)
    wild = rng.integers(0, 1 << bits, n, dtype=np.uint64, endpoint=False)
    how = rng.random(n)
    out = np.where(how < 0.25, wild, out)
    return np.where(how > 0.75, _moderate(kind, n, rng).astype(np.uint64), out)


def dwords(kind: str, shape: tuple, rng) -> np.ndarray:
    """An array of dwords, the last axis one operand's from its lowest up."""
    n = int(np.prod(shape))
    if kind == "f64":
        both = of("f64", n // 2, rng).astype("<u8").view("<u4")
        return both.reshape(shape)
    if kind == "f16":
        half = of("f16", 2 * n, rng).astype("<u2")
        return half.view("<u4").reshape(shape)
    return of(kind, n, rng).astype(np.uint32).reshape(shape)


def near(kind: str, x: np.ndarray, rng) -> np.ndarray:
    """The numbers of ``dwords``, a third of them a few steps further."""
    size = {"f16": 2, "f64": 8}.get(kind, 4)
    out = x.reshape(-1).view(f"u{size}")
    step = np.where(rng.random(out.size) < 1 / 3, rng.integers(-3, 4, out.size), 0)
    return (out + step.astype(out.dtype)).view(np.uint32).reshape(x.shape)


def vectors(shape: tuple, style: int, rng) -> np.ndarray:
    """Dwords of several small numbers each, which ones by ``style``."""
    n = int(np.prod(shape))
    halves = [
        lambda: rng.integers(0, 1 << 16, 2 * n),
        lambda: of("f16", 2 * n, rng),
        lambda: _moderate("f16", 2 * n, rng),
        lambda: _moderate("bf16", 2 * n, rng),
    ][style % 4]()
    return halves.astype("<u2").view("<u4").reshape(shape)

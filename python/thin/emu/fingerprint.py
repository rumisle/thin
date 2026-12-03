"""The fingerprint shadow's values as host arrays (``launch(field=...)``).

A field value is a pair ``(a mod N, y mod Q)`` with ``Q = 2N + 1`` a safe
prime and ``G`` of order ``N`` in F_Q (``exp2`` maps ``(a, _)`` to
``(⊥, G**a mod Q)``). The emulator keeps it in the per-byte tags: a
positive tag with bit 62 set holds the pair, the element's width and the
byte's position. An untagged byte is public (its float value is its field
value). See docs/dev/emulator.md, "Fingerprints".
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "BOT",
    "CONFIG",
    "NONFINITE",
    "SEED",
    "G",
    "N",
    "Q",
    "check_config",
    "decode",
    "decode_precision",
    "encode",
    "is_precision",
    "random",
    "status",
]

Q = 536_869_559
N = 268_434_779
G = 2
SEED = 0x5EED
CONFIG = (Q, N, G, SEED)
"""The default field: (q, n, g, oracle seed)."""

BOT = N
"""The exponent component after an exp (undefined)."""
NONFINITE = Q
"""The value component of a non-finite float."""

_FLAG = 1 << 62
_HIGH4 = 1 << 57
_WCODE = {1: 0, 2: 1, 4: 2, 8: 3}
_M28 = (1 << 28) - 1
_M29 = (1 << 29) - 1


def _is_prime(m: int) -> bool:
    if m < 2:
        return False
    d = 2
    while d * d <= m:
        if m % d == 0:
            return False
        d += 1
    return True


def check_config(config) -> tuple:
    """``config`` as ``(q, n, g, seed)``, checked; else ``ValueError``.

    Exactly four integers, ``q = 2n + 1`` below 2^29 with both prime, ``g`` of order ``n`` mod
    ``q``, a 64-bit seed.
    """
    try:
        c = tuple(config)
    except TypeError:
        raise ValueError(f"field config {config!r}: (q, n, g, seed)") from None
    if len(c) != 4 or not all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in c
    ):
        raise ValueError(f"field config {config!r}: exactly four integers (q, n, g, seed)")
    q, n, g, seed = (int(v) for v in c)
    if not (7 <= q < 1 << 29) or q != 2 * n + 1:
        # (n ≥ 3: 2 is invertible in both components, so dyadic values embed)
        raise ValueError(f"field config: q = {q}, n = {n}: need q = 2n + 1 in [7, 2^29)")
    if not (_is_prime(n) and _is_prime(q)):
        raise ValueError(f"field config: q = {q}, n = {n}: both must be prime")
    if not (1 < g < q) or pow(g, n, q) != 1:
        raise ValueError(f"field config: g = {g} is not of order n = {n} mod q = {q}")
    if not (0 <= seed < 1 << 64):
        raise ValueError(f"field config: seed {seed} is not a 64-bit integer")
    return (q, n, g, seed)


def encode(a, y, width: int) -> np.ndarray:
    """The tags (int64, one per byte, elements in order) of field values ``(a, y)``.

    ``a`` must be below 2^29 (below 2^28 for an 8-byte element) and ``y`` below 2^29.
    """
    if width not in _WCODE:
        raise ValueError(f"element width {width}: 1, 2, 4 or 8")
    a = np.asarray(a, np.int64).reshape(-1)
    y = np.asarray(y, np.int64).reshape(-1)
    amax = _M28 if width == 8 else _M29
    if (a < 0).any() or (a > amax).any() or (y < 0).any() or (y > _M29).any():
        raise ValueError("field values out of range for the tag encoding")
    base = _FLAG | (_WCODE[width] << 58) | (a << 29) | y
    p = np.arange(width, dtype=np.int64)
    pos = ((p & 3) << 60) | np.where(p >= 4, _HIGH4, 0)
    return (base[:, None] | pos[None, :]).reshape(-1)


def random(n: int, rng, width: int = 4, config=CONFIG) -> tuple:
    """``(a, y, tags)``: ``n`` random field values of the field ``config`` and their tags.

    The tags are for elements of ``width`` bytes; ``rng`` is a ``numpy.random.Generator``.
    """
    q, nn, _, _ = check_config(config)
    a = rng.integers(0, nn, n)
    y = rng.integers(0, q, n)
    return a, y, encode(a, y, width)


def _fields(t):
    flag = (t > 0) & ((t & _FLAG) != 0)
    wid = 1 << ((t >> 58) & 3)
    w8 = wid == 8
    pos = ((t >> 60) & 3) | np.where(w8, ((t >> 57) & 1) << 2, 0)
    pair = t & np.where(w8, (1 << 57) - 1, (1 << 58) - 1)
    return flag, pos, wid, pair


def status(tags, width: int, data=None) -> np.ndarray:
    """Per element: 0 a field value, 1 public (untagged), 2 anything else.

    As the emulator reads an element: its top bytes hold the top bytes of one field element in
    place (all of them: the element; fewer: a truncation, as a bf16 read from an f32's high
    half), and the bytes below are untagged (and zero in ``data``, when given): a widening.
    """
    t = np.asarray(tags, np.int64).reshape(-1, width)
    flag, pos, wid, pair = _fields(t)
    top = width - 1
    ok = flag[:, top] & (pos[:, top] == wid[:, top] - 1)
    run = np.ones(len(t), bool)
    k = np.ones(len(t), np.int64)
    for i in range(1, width):
        b = top - i
        same = run & flag[:, b] & (pair[:, b] == pair[:, top]) & (wid[:, b] == wid[:, top])
        same &= pos[:, b] == pos[:, top] - i
        k += same
        run = same
    low = np.arange(width)[None, :] < (width - k)[:, None]
    lowok = ~(low & (t != 0)).any(1)
    if data is not None:
        d = np.frombuffer(np.ascontiguousarray(data).tobytes(), np.uint8).reshape(-1, width)
        lowok &= ~(low & (d != 0)).any(1)
    out = np.full(len(t), 2, np.int8)
    out[ok & lowok] = 0
    out[(t == 0).all(1)] = 1
    return out


def decode(tags, width: int, data=None):
    """``(a, y, status)`` per element (``a``, ``y`` meaningful where status is 0)."""
    t = np.asarray(tags, np.int64).reshape(-1, width)[:, -1]
    w8 = (1 << ((t >> 58) & 3)) == 8
    a = (t >> 29) & np.where(w8, _M28, _M29)
    y = t & _M29
    return a, y, status(tags, width, data)


def is_precision(tags) -> np.ndarray:
    """Per tag: whether it is a precision-lint tag.

    A lint tag has the field flag with bits 58-61 = 0b1100 (position 3 of a 1-byte element),
    which no field value's tag has.
    """
    t = np.asarray(tags, np.int64)
    return (t > 0) & ((t & _FLAG) != 0) & (((t >> 58) & 15) == 12)


def decode_precision(tags, width: int) -> dict:
    """The precision lint's state per element of ``width`` bytes.

    After a ``field={"mode": "precision"}`` run: whether a byte is ``narrowed`` (holds a value
    narrowed to a 16- or 8-bit format), ``influenced`` (computed from a narrowed value that an
    arithmetic operation read, or by 16-bit arithmetic), ``sanctioned`` (computed from a
    narrowed matrix, dot2 or mixed-FMA input in its own format) or ``truncated`` (holds part of
    an f32 result moved by bytes, as a bf16 kept from an f32's high half, that no recognised
    instruction narrowed). ``site``: per element, the low 32 bits of its first tag carrying a
    narrowing or an influence (an id named by the run's ``site <id>: …`` counters; 0: none).
    A hint where to look, not complete provenance.
    """
    t = np.asarray(tags, np.int64).reshape(-1, width)
    lint = is_precision(t)

    def bit(b):
        return lint & ((t >> b) & 1).astype(bool)

    a = bit(53)
    inplace = ((t >> 48) & 3) == (np.arange(width)[None, :] % 4)
    whole = (a & inplace).sum(1) == 4
    truncated = a.any(1) & ~whole & ~bit(56).any(1)
    has = bit(56) | bit(55)
    first = np.argmax(has, axis=1)
    site = np.where(has.any(1), t[np.arange(len(t)), first] & 0xFFFFFFFF, 0)
    return {
        "narrowed": bit(56).any(1),
        "influenced": bit(55).any(1),
        "sanctioned": bit(54).any(1),
        "truncated": truncated,
        "site": site,
    }

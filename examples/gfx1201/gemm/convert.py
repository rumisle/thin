"""Load-time converters from checkpoint formats to the family's canonical weights.

Each source format has two functions here, written separately from the source's definition:
`decode_<fmt>` (the exact values, f64: the reference) and `to_<form>` (the canonical buffers a
kernel reads). Tests check that the canonical buffers decode to the same values (up to the one
rounding COMPAT.md lists for the form) and that the kernels match the reference.

GGUF Q4_K (ggml's block_q4_K, 256 weights in 144 bytes):
    d: f16, dmin: f16, scales: 12 bytes (8 six-bit scales and 8 six-bit mins), qs: 128 bytes
    sub-block j (32 weights): w = d sc_j q - dmin m_j, q in 0 .. 15
    weights 64 c + l (l < 32) are the low nibbles of qs[32 c + l], 64 c + 32 + l the high nibbles
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from examples.gfx1201.gemm import weight
from examples.gfx1201.gemm.formats.iq_tables import grid, ksigns
from examples.gfx1201.gemm.formats.layout import codes, pack, pack_split, values
from examples.gfx1201.gemm.formats.records import TQ1_0_BYTES, TYPES
from examples.gfx1201.gemm.weight import PackedWeight


def _q4_k_fields(raw: np.ndarray):
    """Split [rows][blocks * 144] bytes into d, dmin (f64), scales and mins [.., 8], q [.., 256]."""
    rows = raw.shape[0]
    blk = TYPES["q4_k"].blocks(raw)
    d = blk[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float64)
    dmin = blk[..., 2:4].copy().view(np.float16)[..., 0].astype(np.float64)
    sc = blk[..., 4:16].astype(np.int64)
    scale = np.zeros((*sc.shape[:-1], 8), np.int64)
    mins = np.zeros_like(scale)
    for j in range(8):  # ggml's get_scale_min_k4
        if j < 4:
            scale[..., j] = sc[..., j] & 63
            mins[..., j] = sc[..., j + 4] & 63
        else:
            scale[..., j] = (sc[..., j + 4] & 0xF) | ((sc[..., j - 4] >> 6) << 4)
            mins[..., j] = (sc[..., j + 4] >> 4) | ((sc[..., j] >> 6) << 4)
    qs = blk[..., 16:144].astype(np.int64).reshape(rows, -1, 4, 32)
    q = np.concatenate([qs & 0xF, qs >> 4], axis=-1).reshape(rows, -1, 256)  # 64 c + 32 h + l
    return d, dmin, scale, mins, q


def decode_q4_k(raw: np.ndarray) -> np.ndarray:
    """The exact weights, [rows][K] f64, of Q4_K blocks [rows][K / 256 * 144] (uint8)."""
    d, dmin, scale, mins, q = _q4_k_fields(raw)
    rows, nb = d.shape
    a = d[..., None] * scale  # [rows][blocks][8]
    b = dmin[..., None] * mins
    w = q.reshape(rows, nb, 8, 32) * a[..., None] - b[..., None]
    return w.reshape(rows, nb * 256)


# ---- GGUF Q8_0 (block_q8_0, 32 weights in 34 bytes): d f16, qs int8[32]; w = d q


def decode_q8_0(raw: np.ndarray) -> np.ndarray:
    """The exact weights, [rows][K] f64, of Q8_0 blocks [rows][K / 32 * 34] (uint8)."""
    rows = raw.shape[0]
    blk = TYPES["q8_0"].blocks(raw)
    d = blk[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float64)
    q = blk[..., 2:].copy().view(np.int8).astype(np.float64)
    return (d[..., None] * q).reshape(rows, -1)


# ---- 4-bit GPTQ / AWQ / compressed-tensors → the w4 (s, z) form: W = (q - z) s, an integer z
#
# GPTQ (AutoGPTQ / GPTQModel): qweight int32 [K / 8][N], nibble i of row r = k 8 r + i;
#   qzeros int32 [K / G][N / 8], nibble i = column 8 c + i, stored z - 1 ("gptq", v1) or z
#   ("gptq_v2"); scales f16 [K / G][N]; g_idx [K] (static order only: k // G).
# AWQ (AutoAWQ GEMM): qweight int32 [K][N / 8] and qzeros int32 [K / G][N / 8], nibble i holds
#   column 8 c + AWQ_ORDER[i]; scales f16 [K / G][N]; zeros stored as they are.
# compressed-tensors pack-quantized W4A16 (symmetric): weight_packed int32 [N][K / 8], nibble i =
#   k 8 c + i, stored q + 8 (uint4b8); weight_scale [N][K / G]; W = (stored - 8) s.

AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def _nibbles(x: np.ndarray, axis: int, order=tuple(range(8))) -> np.ndarray:
    """Unpack int32 x's 8 nibbles along `axis` (nibble i → index 8 c + order[i])."""
    u = np.moveaxis(np.asarray(x).astype(np.int64) & 0xFFFFFFFF, axis, -1)
    out = np.zeros((*u.shape[:-1], u.shape[-1] * 8), np.int64)
    for i, j in enumerate(order):
        out[..., j::8] = (u >> (4 * i)) & 0xF
    return np.moveaxis(out, -1, axis)


def _w4_group(k: int, g: int) -> int:
    """The kernel's group for a source group g: g, or for -1 or K (per channel) 128, 64 or 32."""
    if g in (-1, k):
        g = next(x for x in (128, 64, 32) if k % x == 0)
    assert g >= 32 and g & (g - 1) == 0 and k % g == 0, f"group {g} of K {k}"
    return g


def _to_w4(q: np.ndarray, s: np.ndarray, z: np.ndarray, g_src: int, half: str) -> PackedWeight:
    """Make the w4 (s, z) form of q [N][K], s and z [N][K / g_src] (per channel: replicated)."""
    return _grouped("w4", q, s, z, g_src if g_src not in (-1,) else q.shape[1], half, 15)


def _values(c, half):
    return values(c, half)


def pairs(
    form: str, q, a, b, g: int, half: str = "f16", zero: str = "ab", table=None
) -> PackedWeight:
    """The generic pair form: codes q [N][K] in `form`'s planes, a 16-bit pair a group of g.

    zero "ab": (a, b) [N][K / g], W = a q + b; "sz": (s, z), W = (q - z) s with an integer z.
    Each value is rounded once to `half`. form: w1, w2, w4 (packed), w3, w5, w6 (split: B and
    B2), w8g (a byte a code). table: w4's code table (16 int8, or ("f16", 16 bit patterns)).
    """
    q = np.asarray(q, np.int64)
    sz = codes(a, half).astype(np.uint32) | (codes(b, half).astype(np.uint32) << 16)
    out = {"SZ": sz.reshape(-1), "g": g, "zero": zero, "dtype": form}
    if table is not None:
        out["table"] = table
    if form == "w8g":
        out["B"] = q.astype(np.uint8).reshape(-1)
    elif form in ("w3", "w5", "w6"):
        lo, hi = pack_split(q, form)
        out |= {"B": lo.reshape(-1), "B2": hi.reshape(-1)}
    else:
        out["B"] = pack(q, {"w4": 4, "w2": 2, "w1": 1}[form]).reshape(-1)
    return weight.pack(out, q.shape[0], q.shape[1], half)


def decode_gptq(qweight, qzeros, scales, g: int, v2: bool = False, g_idx=None) -> np.ndarray:
    """The exact weights [N][K] f64 of a 4-bit GPTQ layer (act-order: by g_idx)."""
    q = _nibbles(qweight, 0).T  # [N][K]
    gi = _group_index(q.shape[1], g, g_idx)
    z = (_nibbles(qzeros, 1).T + (0 if v2 else 1)) & 15  # [N][K / G]; v1: z - 1 mod 16
    s = np.asarray(scales, np.float64).T
    return (q - z[:, gi]) * s[:, gi]


def gptq_to_w4(
    qweight, qzeros, scales, g: int, v2: bool = False, g_idx=None, half="f16"
) -> PackedWeight:
    """A 4-bit GPTQ layer → the w4 (s, z) form; act-order columns permuted ("perm": A's gather)."""
    q = _nibbles(qweight, 0).T
    perm = None if g_idx is None else act_order(g_idx, q.shape[1] if g == -1 else g)
    if perm is not None:
        q = q[:, perm]
    z = (_nibbles(qzeros, 1).T + (0 if v2 else 1)) & 15
    out = _to_w4(q, np.asarray(scales, np.float64).T, z.astype(np.float64), g, half)
    return replace(out, perm=perm)


def decode_awq(qweight, qzeros, scales, g: int) -> np.ndarray:
    """The exact weights [N][K] f64 of an AWQ (GEMM layout) layer."""
    q = _nibbles(qweight, 1, AWQ_ORDER).T  # [N][K]
    z = _nibbles(qzeros, 1, AWQ_ORDER).T
    s = np.asarray(scales, np.float64).T
    return (q - np.repeat(z, g, axis=1)) * np.repeat(s, g, axis=1)


def awq_to_w4(qweight, qzeros, scales, g: int, half="f16") -> PackedWeight:
    """An AWQ (GEMM layout) layer → the w4 (s, z) form."""
    q = _nibbles(qweight, 1, AWQ_ORDER).T
    z = _nibbles(qzeros, 1, AWQ_ORDER).T.astype(np.float64)
    return _to_w4(q, np.asarray(scales, np.float64).T, z, g, half)


def _group_index(k: int, g: int, g_idx) -> np.ndarray:
    """Each k's group: g_idx (act-order) or k // g."""
    if g_idx is not None:
        return np.asarray(g_idx, np.int64)
    return np.arange(k) // (k if g == -1 else g)


def act_order(g_idx, g: int) -> np.ndarray | None:
    """The K permutation that makes an act-order layer's groups contiguous (None: identity).

    perm = a stable argsort of g_idx. W's columns are stored in perm's order (W'[:, j] =
    W[:, perm[j]]) and A is gathered the same way (A'[:, j] = A[:, perm[j]]): A' W'^T = A W^T.
    Every group must then be g whole columns, in group order (checked).
    """
    g_idx = np.asarray(g_idx, np.int64)
    k = g_idx.size
    if np.array_equal(g_idx, np.arange(k) // g):
        return None
    perm = np.argsort(g_idx, kind="stable").astype(np.uint32)  # (the gather's PERM)
    if not np.array_equal(g_idx[perm], np.arange(k) // g):
        raise ValueError("act-order groups are not g equal-sized groups")
    return perm


def decode_ct_w4a16(weight_packed, weight_scale, g: int, g_idx=None) -> np.ndarray:
    """The exact weights [N][K] f64 of a symmetric compressed-tensors pack-quantized W4A16 layer.

    actorder "group": a K-long g_idx gives each column's group.
    """
    q = _nibbles(weight_packed, 1)  # [N][K], stored q + 8
    gi = _group_index(q.shape[1], g, g_idx)
    return (q - 8) * np.asarray(weight_scale, np.float64)[:, gi]


def ct_w4a16_to_w4(weight_packed, weight_scale, g: int, half="f16", g_idx=None) -> PackedWeight:
    """A symmetric compressed-tensors W4A16 layer → the w4 (s, z) form, z = 8.

    With act-order (g_idx not k // g) the columns are permuted to make groups contiguous; the
    result's "perm" is the gather the kernel applies to A (None: none).
    """
    q = _nibbles(weight_packed, 1)
    s = np.asarray(weight_scale, np.float64)
    perm = None if g_idx is None else act_order(g_idx, g)
    if perm is not None:
        q = q[:, perm]
    return replace(_to_w4(q, s, np.full(s.shape, 8.0), g, half), perm=perm)


# ---- GGUF Q6_K (block_q6_K, 256 weights in 210 bytes): ql[128] (low 4 bits), qh[64] (high 2
#      bits), scales int8[16] (one a 16), d f16. w = d sc_j (q - 32), q in 0 .. 63.
#      Half n (128 weights) uses ql[64 n ..], qh[32 n ..], scales[8 n ..]; for l < 32:
#      w[128 n + l]      = (ql[l] & 15)      | ((qh[l] >> 0) & 3) << 4
#      w[128 n + 32 + l] = (ql[32 + l] & 15) | ((qh[l] >> 2) & 3) << 4
#      w[128 n + 64 + l] = (ql[l] >> 4)      | ((qh[l] >> 4) & 3) << 4
#      w[128 n + 96 + l] = (ql[32 + l] >> 4) | ((qh[l] >> 6) & 3) << 4


def _q6_k_fields(raw: np.ndarray):
    """Split Q6_K blocks into q [rows][blocks][256] (0 .. 63), sc [.., 16] and d [..] (f64)."""
    blk = TYPES["q6_k"].blocks(raw)
    ql = blk[..., 0:128].astype(np.int64)
    qh = blk[..., 128:192].astype(np.int64)
    sc = blk[..., 192:208].copy().view(np.int8).astype(np.int64)
    d = blk[..., 208:210].copy().view(np.float16)[..., 0].astype(np.float64)
    q = np.zeros((*blk.shape[:2], 256), np.int64)
    for n in range(2):
        lo, hi = ql[..., 64 * n : 64 * n + 64], qh[..., 32 * n : 32 * n + 32]
        b = 128 * n
        q[..., b : b + 32] = (lo[..., :32] & 15) | ((hi & 3) << 4)
        q[..., b + 32 : b + 64] = (lo[..., 32:] & 15) | (((hi >> 2) & 3) << 4)
        q[..., b + 64 : b + 96] = (lo[..., :32] >> 4) | (((hi >> 4) & 3) << 4)
        q[..., b + 96 : b + 128] = (lo[..., 32:] >> 4) | (((hi >> 6) & 3) << 4)
    return q, sc, d


def decode_q6_k(raw: np.ndarray) -> np.ndarray:
    """The exact weights, [rows][K] f64, of Q6_K blocks [rows][K / 256 * 210] (uint8)."""
    q, sc, d = _q6_k_fields(raw)
    rows, nb = d.shape
    a = d[..., None] * sc  # [rows][blocks][16]
    return ((q.reshape(rows, nb, 16, 16) - 32) * a[..., None]).reshape(rows, nb * 256)


# ---- 8-bit GPTQ and compressed-tensors W8A16 (int) → w8g (s, z): a byte a weight, (s, z) pairs
#      a group (per channel: replicated to groups of 128 / 64 / 32). GPTQ 8-bit: qweight int32
#      [K / 4][N], byte i of row r = k 4 r + i; qzeros int32 [K / G][N / 4] (v1: z - 1).
#      compressed-tensors W8A16 (symmetric, uint8b128): weight_packed int32 [N][K / 4], byte i =
#      k 4 c + i, stored q + 128.


def _bytes(x: np.ndarray, axis: int) -> np.ndarray:
    """Unpack int32 x's 4 bytes along `axis` (byte i → index 4 c + i)."""
    u = np.moveaxis(np.asarray(x).astype(np.int64) & 0xFFFFFFFF, axis, -1)
    out = np.zeros((*u.shape[:-1], u.shape[-1] * 4), np.int64)
    for i in range(4):
        out[..., i::4] = (u >> (8 * i)) & 0xFF
    return np.moveaxis(out, -1, axis)


def _to_w8g(q: np.ndarray, s: np.ndarray, z: np.ndarray, g_src: int, half: str) -> PackedWeight:
    """Make the w8g (s, z) form of q [N][K], s and z [N][K / g_src] (per channel: replicated)."""
    return _grouped("w8g", q, s, z, g_src, half, 255)


def _grouped(form, q, s, z, g_src, half, top) -> PackedWeight:
    """The (s, z) pair form with the kernel's group (_w4_group) and an integer z in 0 .. top."""
    k = q.shape[1]
    g = _w4_group(k, g_src)
    rep = (k // s.shape[1]) // g
    s, z = np.repeat(s, rep, axis=1), np.repeat(z, rep, axis=1)
    assert (z == np.round(z)).all() and (z >= 0).all() and (z <= top).all()
    exact = bool(np.array_equal(_values(codes(s, half), half), s))
    return replace(pairs(form, q, s, z, g, half, "sz"), exact=exact)


def decode_gptq8(qweight, qzeros, scales, g: int, v2: bool = False, g_idx=None) -> np.ndarray:
    """The exact weights [N][K] f64 of an 8-bit GPTQ layer (act-order: by g_idx)."""
    q = _bytes(qweight, 0).T
    gi = _group_index(q.shape[1], g, g_idx)
    z = (_bytes(qzeros, 1).T + (0 if v2 else 1)) & 255
    s = np.asarray(scales, np.float64).T
    return (q - z[:, gi]) * s[:, gi]


def gptq8_to_w8g(qweight, qzeros, scales, g: int, v2: bool = False, g_idx=None, half="f16"):
    """An 8-bit GPTQ layer → the w8g (s, z) form; act-order columns permuted ("perm")."""
    q = _bytes(qweight, 0).T
    perm = None if g_idx is None else act_order(g_idx, q.shape[1] if g == -1 else g)
    if perm is not None:
        q = q[:, perm]
    z = ((_bytes(qzeros, 1).T + (0 if v2 else 1)) & 255).astype(np.float64)
    return replace(_to_w8g(q, np.asarray(scales, np.float64).T, z, g, half), perm=perm)


def decode_ct_w8a16(weight_packed, weight_scale, g: int) -> np.ndarray:
    """The exact weights [N][K] f64 of a symmetric compressed-tensors W8A16 (int) layer."""
    q = _bytes(weight_packed, 1)
    k = q.shape[1]
    s = np.asarray(weight_scale, np.float64)
    return (q - 128) * np.repeat(s, k // s.shape[1], axis=1)


def ct_w8a16_to_w8g(weight_packed, weight_scale, g: int, half="f16") -> PackedWeight:
    """A symmetric compressed-tensors W8A16 (int) layer → the w8g (s, z) form, z = 128."""
    q = _bytes(weight_packed, 1)
    s = np.asarray(weight_scale, np.float64)
    return _to_w8g(q, s, np.full(s.shape, 128.0), g, half)


# ---- GGUF legacy block-32 types and Q5_K
#      Q4_0 (18 B): d, qs[16]; weight j = qs[j] & 15, j + 16 = qs[j] >> 4; w = d (q - 8)
#      Q4_1 (20 B): d, m, qs[16]; w = d q + m
#      Q5_0 (22 B): d, qh (u32), qs[16]; bit 4 of weight j is bit j of qh; w = d (q - 16)
#      Q5_1 (24 B): d, m, qh, qs[16]; w = d q + m
#      Q5_K (176 B): d, dmin, scales[12] (as Q4_K), qh[32], qs[128]; chunk c (64 weights):
#        weight 64 c + l = (qs[32 c + l] & 15) + 16 (qh[l] >> 2 c & 1),
#        64 c + 32 + l = (qs[32 c + l] >> 4) + 16 (qh[l] >> (2 c + 1) & 1); w = d sc q - dmin m

LEGACY = ("q4_0", "q4_1", "q5_0", "q5_1")


def _f16(b):
    return b.copy().view(np.float16)[..., 0].astype(np.float64)


def _legacy_fields(fmt: str, raw: np.ndarray):
    """Return q [rows][blocks][32], d and m (or None) [rows][blocks] of a legacy block-32 type."""
    blk = TYPES[fmt].blocks(raw)
    d = _f16(blk[..., 0:2])
    off = 2
    m = None
    if fmt in ("q4_1", "q5_1"):
        m, off = _f16(blk[..., 2:4]), 4
    qh = None
    if fmt in ("q5_0", "q5_1"):
        qh = blk[..., off : off + 4].copy().view(np.uint32)[..., 0].astype(np.int64)
        off += 4
    qs = blk[..., off : off + 16].astype(np.int64)
    q = np.concatenate([qs & 15, qs >> 4], axis=-1)  # weights 0 .. 15, 16 .. 31
    if qh is not None:
        q = q | (((qh[..., None] >> np.arange(32)) & 1) << 4)
    return q, d, m


def decode_legacy(fmt: str, raw: np.ndarray) -> np.ndarray:
    """The exact weights [rows][K] f64 of Q4_0, Q4_1, Q5_0 or Q5_1 blocks."""
    q, d, m = _legacy_fields(fmt, raw)
    if m is None:
        w = d[..., None] * (q - (8 if fmt == "q4_0" else 16))
    else:
        w = d[..., None] * q + m[..., None]
    return w.reshape(raw.shape[0], -1)


def _q5_k_fields(raw: np.ndarray):
    rows = raw.shape[0]
    blk = TYPES["q5_k"].blocks(raw)
    head = np.concatenate([blk[..., 0:16], np.zeros((*blk.shape[:2], 128), np.uint8)], -1)
    d, dmin, scale, mins, _ = _q4_k_fields(head.reshape(rows, -1))  # d, dmin, scales as Q4_K
    qh = blk[..., 16:48].astype(np.int64)
    qs = blk[..., 48:176].astype(np.int64).reshape(rows, -1, 4, 32)
    c = np.arange(4)[None, None, :, None]
    lo = (qs & 15) + 16 * ((qh[:, :, None, :] >> (2 * c)) & 1)
    hi = (qs >> 4) + 16 * ((qh[:, :, None, :] >> (2 * c + 1)) & 1)
    q = np.concatenate([lo, hi], axis=-1).reshape(rows, -1, 256)
    return d, dmin, scale, mins, q


def decode_q5_k(raw: np.ndarray) -> np.ndarray:
    """The exact weights, [rows][K] f64, of Q5_K blocks [rows][K / 256 * 176] (uint8)."""
    d, dmin, scale, mins, q = _q5_k_fields(raw)
    rows, nb = d.shape
    a = d[..., None] * scale
    b = dmin[..., None] * mins
    return (q.reshape(rows, nb, 8, 32) * a[..., None] - b[..., None]).reshape(rows, nb * 256)


# ---- GGUF IQ4_NL (block 32: d f16, qs[16]) and IQ4_XS (block 256: d f16, scales_h u16,
#      scales_l[4], qs[128]): 4-bit codes into the 16-entry table KVALUES_IQ4NL; weight j of a
#      32-block = low nibble of qs[j], j + 16 the high nibble. IQ4_XS sub-block ib (32 weights):
#      ls = (scales_l[ib / 2] >> 4 (ib % 2) & 15) | ((scales_h >> 2 ib) & 3) << 4, d (ls - 32).

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _iq4_fields(fmt: str, raw: np.ndarray):
    """Return codes [rows][K] and each 32-block's scale [rows][K / 32] (f64)."""
    rows = raw.shape[0]
    if fmt == "iq4_nl":
        blk = TYPES["iq4_nl"].blocks(raw)
        d = _f16(blk[..., 0:2])
        qs = blk[..., 2:18].astype(np.int64)
        q = np.concatenate([qs & 15, qs >> 4], axis=-1)
        return q.reshape(rows, -1), d
    blk = TYPES["iq4_xs"].blocks(raw)
    d = _f16(blk[..., 0:2])
    sh = blk[..., 2:4].copy().view(np.uint16)[..., 0].astype(np.int64)
    sl = blk[..., 4:8].astype(np.int64)
    ib = np.arange(8)
    ls = ((sl[..., ib // 2] >> (4 * (ib % 2))) & 15) | (((sh[..., None] >> (2 * ib)) & 3) << 4)
    qs = blk[..., 8:136].astype(np.int64).reshape(rows, -1, 8, 16)
    q = np.concatenate([qs & 15, qs >> 4], axis=-1)  # [rows][blocks][8][32]
    return q.reshape(rows, -1), (d[..., None] * (ls - 32)).reshape(rows, -1)


def decode_iq4(fmt: str, raw: np.ndarray) -> np.ndarray:
    """The exact weights [rows][K] f64 of IQ4_NL or IQ4_XS blocks."""
    q, scale = _iq4_fields(fmt, raw)
    return np.asarray(KVALUES_IQ4NL, np.float64)[q] * np.repeat(scale, 32, axis=1)


# ---- GGUF MXFP4 (block 32: e (e8m0) u8, qs[16]): w = KVALUES_MXFP4[q] 2^(e - 128) (ggml's doubled
#      e2m1 values with the half-valued scale; the same as OCP's e2m1(q) 2^(e - 127)).

KVALUES_MXFP4 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def _mxfp4_fields(raw: np.ndarray):
    rows = raw.shape[0]
    blk = TYPES["mxfp4"].blocks(raw)
    e = blk[..., 0].astype(np.int64)
    qs = blk[..., 1:].astype(np.int64)
    q = np.concatenate([qs & 15, qs >> 4], axis=-1).reshape(rows, -1)
    return q, e


def decode_mxfp4(raw: np.ndarray) -> np.ndarray:
    """The exact weights [rows][K] f64 of GGUF MXFP4 blocks."""
    q, e = _mxfp4_fields(raw)
    return np.asarray(KVALUES_MXFP4, np.float64)[q] * np.repeat(np.ldexp(1.0, e - 128), 32, axis=1)


# ---- GGUF Q3_K (block_q3_K, 256 weights in 110 bytes): hmask[32], qs[64], scales[12], d f16.
#      Weight i = 128 n + 32 j + t (t < 32): low 2 bits (qs[32 n + t] >> 2 j) & 3, high bit
#      (hmask[t] >> (4 n + j)) & 1; ggml's value low2 - (high ? 0 : 4) = q3 - 4 with q3 = low2 +
#      4 high in 0 .. 7. Sub-block i / 16's 6-bit scale (ggml's kmask unpacking), biased by 32:
#      w = d (sc - 32) (q3 - 4).


def _q3_k_fields(raw: np.ndarray):
    """Return q3 [rows][blocks][256] (0 .. 7), the 16 scales (sc - 32) and d."""
    blk = TYPES["q3_k"].blocks(raw)
    hm = blk[..., 0:32].astype(np.int64)
    qs = blk[..., 32:96].astype(np.int64)
    sc = blk[..., 96:108].copy().view(np.uint32).astype(np.int64)  # aux[0 .. 2]
    d = _f16(blk[..., 108:110])
    k1, k2 = 0x03030303, 0x0F0F0F0F
    tmp = sc[..., 2]
    aux = np.stack(
        [
            (sc[..., 0] & k2) | (((tmp >> 0) & k1) << 4),
            (sc[..., 1] & k2) | (((tmp >> 2) & k1) << 4),
            ((sc[..., 0] >> 4) & k2) | (((tmp >> 4) & k1) << 4),
            ((sc[..., 1] >> 4) & k2) | (((tmp >> 6) & k1) << 4),
        ],
        axis=-1,
    ).astype(np.uint32)
    scales = aux.view(np.int8).astype(np.int64).reshape(*blk.shape[:2], 16) - 32
    q = np.zeros((*blk.shape[:2], 256), np.int64)
    for n in range(2):
        for j in range(4):
            t = np.arange(32)
            low = (qs[..., 32 * n + t] >> (2 * j)) & 3
            high = (hm[..., t] >> (4 * n + j)) & 1
            q[..., 128 * n + 32 * j + t] = low + 4 * high
    return q, scales, d


def decode_q3_k(raw: np.ndarray) -> np.ndarray:
    """The exact weights, [rows][K] f64, of Q3_K blocks [rows][K / 256 * 110] (uint8)."""
    q, scales, d = _q3_k_fields(raw)
    rows, nb = d.shape
    a = d[..., None] * scales
    return ((q.reshape(rows, nb, 16, 16) - 4) * a[..., None]).reshape(rows, nb * 256)


# ---- GGUF Q2_K (block_q2_K, 256 weights in 84 bytes): scales[16] (sc | m << 4), qs[64], d, dmin.
#      Weight i = 128 n + 32 j + t: q = (qs[32 n + t] >> 2 j) & 3; group i / 16:
#      w = d (sc & 15) q - dmin (sc >> 4).


def _q2_k_q(raw: np.ndarray) -> np.ndarray:
    blk = TYPES["q2_k"].blocks(raw)
    qs = blk[..., 16:80].astype(np.int64)
    q = np.zeros((*blk.shape[:2], 256), np.int64)
    t = np.arange(32)
    for n in range(2):
        for j in range(4):
            q[..., 128 * n + 32 * j + t] = (qs[..., 32 * n + t] >> (2 * j)) & 3
    return q


def decode_q2_k(raw: np.ndarray) -> np.ndarray:
    """The exact weights, [rows][K] f64, of Q2_K blocks [rows][K / 256 * 84] (uint8)."""
    rows = raw.shape[0]
    blk = TYPES["q2_k"].blocks(raw)
    sc = blk[..., 0:16].astype(np.int64)
    d, dmin = _f16(blk[..., 80:82]), _f16(blk[..., 82:84])
    q = _q2_k_q(raw).reshape(*d.shape, 16, 16)
    w = d[..., None, None] * (sc & 15)[..., None] * q - (dmin[..., None] * (sc >> 4))[..., None]
    return w.reshape(rows, -1)


# ---- the k-quants with their own two-level scales (formats.records): codes repacked, the
#      scale bytes kept as records in H. The planes hold exactly the GGUF file's bytes.


def gguf_planes(fmt: str, raw: np.ndarray, q=None, **planes) -> PackedWeight:
    """A GGUF type's canonical planes and build parameters.

    H its records (the file's scale bytes, gguf.py), B (and B2) the codes q [rows][K] in the
    type's form; or the planes given.
    """
    t = TYPES[fmt]
    out = {"H": t.records(raw) if "H" not in planes else planes.pop("H")}
    out |= {"kscale": fmt, "g": t.group, "zero": "ab"}
    out["dtype"] = fmt if fmt in IQ_FORMS else t.form
    if fmt in IQ_FORMS:  # (the codebook: a kernel argument of the weight's)
        from examples.gfx1201.gemm.formats import grid, iq_tables

        if fmt in grid.IQ1:
            out["GRID"] = iq_tables.iq1_table("f16")
        else:
            out["GRID"] = np.ascontiguousarray(iq_tables.grid(grid.FORMS[fmt][3]))
    if fmt in ("iq4_nl", "iq4_xs"):
        out["table"] = KVALUES_IQ4NL
    if fmt in ("mxfp4", "nvfp4"):
        out["table"] = KVALUES_MXFP4
    rows = raw.shape[0]
    if q is None:
        return weight.pack(out | planes, rows)
    q = np.asarray(q).reshape(rows, -1)
    if t.form == "w8g":
        out["B"] = q.astype(np.uint8).reshape(-1)
    elif t.form in ("w3", "w5", "w6"):
        lo, hi = pack_split(q, t.form)
        out |= {"B": lo.reshape(-1), "B2": hi.reshape(-1)}
    else:
        out["B"] = pack(q, {"w4": 4, "w2": 2}[t.form]).reshape(-1)
    return weight.pack(out, rows)


IQ_FORMS = ("iq2_xxs", "iq3_xxs", "iq2_xs", "iq2_s", "iq3_s", "iq1_s", "iq1_m")  # (codebooks)


def to_kquant(fmt: str, raw: np.ndarray) -> PackedWeight:
    """A k-quant's blocks → codes (B, and B2 for the split forms) and records H (records)."""
    fields = {
        "q2_k": _q2_k_q,
        "q3_k": lambda r: _q3_k_fields(r)[0],
        "q4_k": lambda r: _q4_k_fields(r)[4],
        "q5_k": lambda r: _q5_k_fields(r)[4],
        "q6_k": lambda r: _q6_k_fields(r)[0],
    }
    return gguf_planes(fmt, raw, fields[fmt](raw))


def to_records(fmt: str, raw: np.ndarray) -> PackedWeight:
    """A block type's blocks → codes (B, B2) and its scale records H: the file's bytes exactly."""
    if fmt in LEGACY:
        q = _legacy_fields(fmt, raw)[0]
    elif fmt == "q8_0":
        q = TYPES[fmt].blocks(raw)[..., 2:].copy().view(np.int8).astype(np.int64) + 128
    elif fmt == "mxfp4":
        q = _mxfp4_fields(raw)[0]
    else:
        q = _iq4_fields(fmt, raw)[0]
    return gguf_planes(fmt, raw, q)


# ---- GGUF IQ2_XXS (66 B / 256: d, qs[64]) and IQ3_XXS (98 B / 256: d, qs[64], sas[32]):
#      a 32-block ib's codes: IQ2_XXS 8 bytes (4 grid indices of 8 values, a dword of 4 7-bit sign
#      indices and a 4-bit scale s at bits 28..31: d (0.5 + s) / 4); IQ3_XXS 8 index bytes (grids
#      of 4 values) and a sas dword (signs, s: d (0.5 + s) / 2). Signs: KSIGNS_IQ2XS[7-bit index].


def decode_iq_xxs(fmt: str, raw: np.ndarray) -> np.ndarray:
    """The exact weights [rows][K] f64 of IQ2_XXS or IQ3_XXS blocks."""
    rows = raw.shape[0]
    size = TYPES[fmt].bytes
    blk = raw.reshape(rows, -1, size)
    d = _f16(blk[..., 0:2])
    nb = d.shape[1]
    signs = np.unpackbits(ksigns()[:, None], axis=1, bitorder="little").astype(np.float64)
    signs = 1.0 - 2.0 * signs  # [128][8]: +1 / -1
    if fmt == "iq2_xxs":
        qs = blk[..., 2:66].copy().view(np.uint32).reshape(rows, nb, 8, 2).astype(np.int64)
        idx = (qs[..., 0:1] >> (8 * np.arange(4))) & 255  # [.., 8][4]
        aux = qs[..., 1]
        g = grid("iq2xxs").astype(np.float64)[idx]  # [.., 8, 4, 8]
        scale = 0.25
    else:
        q3 = blk[..., 2:66].astype(np.int64).reshape(rows, nb, 8, 4, 2)  # [ib][l][two grids]
        aux = blk[..., 66:98].copy().view(np.uint32).reshape(rows, nb, 8).astype(np.int64)
        g = grid("iq3xxs").astype(np.float64)[q3].reshape(rows, nb, 8, 4, 8)
        scale = 0.5
    sidx = (aux[..., None] >> (7 * np.arange(4))) & 127  # [.., 8][4]
    db = d[..., None] * (0.5 + (aux >> 28)) * scale  # [.., 8]
    w = g * signs[sidx] * db[..., None, None]
    return w.reshape(rows, nb * 256)


def to_iq_xxs(fmt: str, raw: np.ndarray) -> PackedWeight:
    """IQ2_XXS / IQ3_XXS blocks → codes as the file has them, and d as records H.

    B: the 8-byte 32-blocks (IQ2_XXS) or the index bytes (IQ3_XXS, whose sas dwords are B2):
    exactly the file's bytes.
    """
    blk = TYPES[fmt].blocks(raw)
    planes = {"B": np.ascontiguousarray(blk[..., 2:66]).reshape(-1)}
    if fmt == "iq3_xxs":
        planes["B2"] = np.ascontiguousarray(blk[..., 66:98]).reshape(-1)
    return gguf_planes(fmt, raw, **planes)


# ---- GGUF IQ2_XS (74 B / 256: d, qs u16[32], scales[8]), IQ2_S (82 B: d, qs[32], signs[32],
#      qh[8], scales[8]) and IQ3_S (110 B: d, qs[64], qh[8], signs[32], scales[4]): the codes in
#      B (and IQ3_S's signs in B2), d and the per-32-block bytes in the records H (formats/grid.py).


def _iq_s_fields(fmt: str, raw: np.ndarray) -> dict:
    """The blocks' fields, [rows][blocks][...] uint8 (d as f64)."""
    blk = TYPES[fmt].blocks(raw)
    f = {"d": _f16(blk[..., 0:2]), "draw": blk[..., 0:2]}
    if fmt == "iq2_xs":
        f |= {"qs": blk[..., 2:66], "scales": blk[..., 66:74]}
    elif fmt == "iq2_s":
        f |= {"qs": blk[..., 2:34], "signs": blk[..., 34:66], "qh": blk[..., 66:74]}
        f |= {"scales": blk[..., 74:82]}
    else:
        f |= {"qs": blk[..., 2:66], "qh": blk[..., 66:74], "signs": blk[..., 74:106]}
        f |= {"scales": blk[..., 106:110]}
    return f


def decode_iq_s(fmt: str, raw: np.ndarray) -> np.ndarray:
    """The exact weights [rows][K] f64 of IQ2_XS, IQ2_S or IQ3_S blocks."""
    f = _iq_s_fields(fmt, raw)
    rows, nb = f["d"].shape
    bits = lambda x: np.unpackbits(x[..., None], axis=-1, bitorder="little").astype(np.int64)  # noqa: E731
    sc = np.stack([f["scales"] & 15, f["scales"] >> 4], -1).reshape(rows, nb, -1).astype(np.int64)
    if fmt == "iq2_xs":
        q = f["qs"].copy().view(np.uint16).astype(np.int64)  # [.., 32]
        g = grid("iq2xs").astype(np.float64)[q & 511]  # [.., 32, 8]
        s = 1.0 - 2.0 * bits(ksigns()[q >> 9])
        db = np.repeat(f["d"][..., None] * (2 * sc + 1) / 8, 2, axis=-1)  # a scale each 16
    elif fmt == "iq2_s":
        hi = (f["qh"][..., None] >> (2 * np.arange(4))) & 3  # [.., 8, 4]
        q = f["qs"].astype(np.int64) | (hi.reshape(rows, nb, 32).astype(np.int64) << 8)
        g = grid("iq2s").astype(np.float64)[q]
        s = 1.0 - 2.0 * bits(f["signs"])
        db = np.repeat(f["d"][..., None] * (2 * sc + 1) / 8, 2, axis=-1)
    else:
        hi = bits(f["qh"]).reshape(rows, nb, 64)
        q = f["qs"].astype(np.int64) | (hi << 8)
        g = grid("iq3s").astype(np.float64)[q].reshape(rows, nb, 32, 8)
        s = 1.0 - 2.0 * bits(f["signs"])
        db = np.repeat(f["d"][..., None] * (2 * sc + 1), 4, axis=-1)  # a scale each 32
    return (g * s * db[..., None]).reshape(rows, nb * 256)


def to_iq_s(fmt: str, raw: np.ndarray) -> PackedWeight:
    """IQ2_XS / IQ2_S / IQ3_S blocks → B (B2), H: exactly the file's bytes (formats/grid.py).

    IQ2_S's B is (qs_l, signs_l) a step of 8 weights, so each step's code is a u16 as IQ2_XS's.
    """
    f = _iq_s_fields(fmt, raw)
    flat = lambda x: np.ascontiguousarray(x).reshape(-1)  # noqa: E731
    if fmt == "iq2_xs":
        return gguf_planes(fmt, raw, B=flat(f["qs"]))
    if fmt == "iq2_s":
        return gguf_planes(fmt, raw, B=flat(np.stack([f["qs"], f["signs"]], -1)))
    return gguf_planes(fmt, raw, B=flat(f["qs"]), B2=flat(f["signs"]))


# ---- GGUF TQ2_0 (66 B / 256: qs[64], d) and TQ1_0 (54 B / 256: qs[48] base-3, qh[4], d): ternary
#      w = d (q - 1), q in 0 .. 2. Both become the w2 form with d as a record (kscale "tq2_0"):
#      TQ2_0's bytes exactly, TQ1_0's lossless at 66 B (+22 %: 2 bits a trit, COMPAT).


def _tq_codes(fmt: str, raw: np.ndarray) -> tuple:
    """(q [rows][K] in 0 .. 2, d bytes [rows][blocks][2])."""
    rows = raw.shape[0]
    size = TYPES[fmt].bytes if fmt == "tq2_0" else TQ1_0_BYTES
    blk = raw.reshape(rows, -1, size)
    nb = blk.shape[1]
    if fmt == "tq2_0":
        qs = blk[..., :64].reshape(rows, nb, 2, 1, 32) >> (
            2 * np.arange(4, dtype=np.uint8)
        ).reshape(1, 1, 1, 4, 1)
        q = (qs & 3).reshape(rows, nb * 256)
    else:
        pw = np.array([1, 3, 9, 27, 81], np.uint8)
        qs0 = (blk[..., :32].reshape(rows, nb, 1, 32) * pw.reshape(1, 1, 5, 1)).reshape(
            rows, nb, 160
        )
        qs1 = (blk[..., 32:48].reshape(rows, nb, 1, 16) * pw.reshape(1, 1, 5, 1)).reshape(
            rows, nb, 80
        )
        qh = (blk[..., 48:52].reshape(rows, nb, 1, 4) * pw[:4].reshape(1, 1, 4, 1)).reshape(
            rows, nb, 16
        )
        t = np.concatenate([qs0, qs1, qh], -1).astype(np.uint16)
        q = ((t * 3) >> 8).reshape(rows, nb * 256)
    return q.astype(np.int64), blk[..., size - 2 : size]


def decode_tq(fmt: str, raw: np.ndarray) -> np.ndarray:
    """The exact weights [rows][K] f64 of TQ2_0 or TQ1_0 blocks."""
    q, dbytes = _tq_codes(fmt, raw)
    d = _f16(dbytes)
    return (q - 1).astype(np.float64) * np.repeat(d, 256, axis=1)


def to_tq(fmt: str, raw: np.ndarray) -> PackedWeight:
    """TQ2_0 / TQ1_0 blocks → the w2 form (B) with d records (H), kscale tq2_0, groups of 256."""
    q, dbytes = _tq_codes(fmt, raw)
    if (q > 2).any():
        raise ValueError(f"{fmt}: a code past 2 (not a ternary block)")
    h = np.ascontiguousarray(dbytes).reshape(-1)  # (TQ1_0's d: TQ2_0's records)
    return gguf_planes("tq2_0", raw, H=h, B=pack(q, 2).reshape(-1))


# ---- GGUF IQ1_S (50 B / 256: d, qs[32], qh u16[8]) and IQ1_M (56 B: qs[32], qh[16], scales u16[4]
#      with d in their top nibbles): w = d (2 s + 1) (g + e / 8), g in the 2048 x 8 grid (-1, 0, 1),
#      e = ±1 a 32-block (IQ1_S) or 8 weights (IQ1_M), s a 32-block (IQ1_S) or 16 weights (IQ1_M).
#      Codes qs → B (the w1 plane: a byte a step); IQ1_S's record d, qh[8] (18 B); IQ1_M's scales,
#      qh (24 B): the file's bytes.


def _iq1_fields(fmt: str, raw: np.ndarray) -> dict:
    blk = TYPES[fmt].blocks(raw)
    if fmt == "iq1_s":
        return {"d": blk[..., 0:2], "qs": blk[..., 2:34], "qh": blk[..., 34:50]}
    return {"qs": blk[..., 0:32], "qh": blk[..., 32:48], "scales": blk[..., 48:56]}


def decode_iq1(fmt: str, raw: np.ndarray) -> np.ndarray:
    """The exact weights [rows][K] f64 of IQ1_S or IQ1_M blocks."""
    f = _iq1_fields(fmt, raw)
    rows, nb = f["qs"].shape[:2]
    g = grid("iq1s").view(np.int8).astype(np.float64)
    qs = f["qs"].astype(np.int64)  # [.., 32]: a step each
    if fmt == "iq1_s":
        qh = f["qh"].copy().view(np.uint16).astype(np.int64)  # [.., 8]
        d = _f16(f["d"])
        hi = (qh[..., None] >> (3 * np.arange(4))) & 7  # [.., 8, 4]
        idx = qs.reshape(rows, nb, 8, 4) | (hi << 8)
        dl = d[..., None] * (2 * ((qh >> 12) & 7) + 1)  # [.., 8]
        sg = np.where(qh & 0x8000, -1.0, 1.0)
        w = (g[idx] + (sg / 8)[..., None, None]) * dl[..., None, None]
        return w.reshape(rows, nb * 256)
    sc = f["scales"].copy().view(np.uint16).astype(np.int64)  # [.., 4]
    d16 = (
        (sc[..., 0] >> 12)
        | ((sc[..., 1] >> 8) & 0xF0)
        | ((sc[..., 2] >> 4) & 0xF00)
        | (sc[..., 3] & 0xF000)
    )
    d = d16.astype(np.uint16).view(np.float16).astype(np.float64)
    s = (sc[..., None] >> (3 * np.arange(4))) & 7  # [.., 4, 4]: 16 scales, a 16 each
    dl = d[..., None] * (2 * s.reshape(rows, nb, 16) + 1)
    qh = f["qh"].astype(np.int64)  # [.., 16]: a byte a 16 (low nibble: step 2 i, high: 2 i + 1)
    nib = np.stack([qh & 15, qh >> 4], -1).reshape(rows, nb, 32)
    idx = qs | ((nib & 7) << 8)
    sg = np.where(nib & 8, -1.0, 1.0)
    w = (g[idx] + (sg / 8)[..., None]) * np.repeat(dl, 2, axis=-1)[..., None]
    return w.reshape(rows, nb * 256)


def to_iq1(fmt: str, raw: np.ndarray) -> PackedWeight:
    """IQ1_S / IQ1_M blocks → B (qs) and records H (IQ1_S: d, qh; IQ1_M: scales, qh)."""
    return gguf_planes(fmt, raw, B=np.ascontiguousarray(_iq1_fields(fmt, raw)["qs"]).reshape(-1))


# ---- GGUF NVFP4 (36 B / 64: d[4] ue4m3 a 16, qs[32]: a 16's 8 bytes, low nibbles its first 8):
#      w = KVALUES_MXFP4[q] ue4m3(d) / 2 (ggml's doubled e2m1 with the half-valued scale). The
#      w4 form with the table, d as records (kscale nvfp4): the file's bytes.


def _nvfp4_fields(raw: np.ndarray):
    rows = raw.shape[0]
    blk = TYPES["nvfp4"].blocks(raw)
    qs = blk[..., 4:].reshape(rows, -1, 4, 8).astype(np.int64)
    q = np.concatenate([qs & 15, qs >> 4], axis=-1).reshape(rows, -1)
    return q, blk[..., :4]


def decode_nvfp4(raw: np.ndarray) -> np.ndarray:
    """The exact weights [rows][K] f64 of GGUF NVFP4 blocks."""
    q, d = _nvfp4_fields(raw)
    d = d.astype(np.int64)
    e, m = (d >> 3) & 15, (d & 7).astype(np.float64)
    sc = np.where(e == 0, m * 2.0**-9, (1 + m / 8) * np.ldexp(1.0, e - 7))
    sc = np.where((d == 0) | (d == 0x7F), 0.0, sc * 0.5).reshape(q.shape[0], -1)
    return np.asarray(KVALUES_MXFP4, np.float64)[q] * np.repeat(sc, 16, axis=1)


def to_nvfp4(raw: np.ndarray) -> PackedWeight:
    """NVFP4 blocks → w4 codes with the KVALUES_MXFP4 table and the scale bytes as records."""
    return gguf_planes("nvfp4", raw, _nvfp4_fields(raw)[0])


# ---- random blocks of the GGUF types (the tests'): random bytes, the f16 scale fields small and
# finite. (offset, fields, d_scale, absolute) a type; mxfp4, nvfp4, tq and iq1 are their own.
D_FIELDS = {
    **{f: (0, 1, 1e-2, False) for f in ("q4_0", "q5_0", "q8_0")},
    **{f: (0, 2, 1e-2, False) for f in ("q4_1", "q5_1")},
    **{f: (0, 1, 1e-3, False) for f in ("iq4_nl", "iq4_xs")},
    **{f: (0, 1, 1e-3, True) for f in ("iq2_xxs", "iq3_xxs", "iq2_xs", "iq2_s", "iq3_s")},
    "q2_k": (80, 2, 1e-2, True),
    "q3_k": (108, 1, 1e-3, True),
    "q4_k": (0, 2, 1e-3, True),
    "q5_k": (0, 2, 1e-2, True),
    "q6_k": (208, 1, 1e-3, True),
}


def random_gguf(rng, fmt: str, rows: int, k: int) -> np.ndarray:
    """Random blocks [rows][K / k * bytes] of a GGUF type (TQ1_0 too), finite and small."""
    size = TQ1_0_BYTES if fmt == "tq1_0" else TYPES[fmt].bytes
    nb = k // (256 if fmt == "tq1_0" else TYPES[fmt].k)
    if fmt in ("tq2_0", "tq1_0"):
        return _random_tq(rng, fmt, rows, nb).reshape(rows, nb * size)
    raw = rng.integers(0, 256, (rows, nb, size)).astype(np.uint8)
    if fmt == "mxfp4":
        raw[..., 0] = rng.integers(118, 132, (rows, nb))
    elif fmt == "nvfp4":  # scale bytes 0x20 .. 0x50: 2^-3 .. 2^3 and their mantissas
        raw[..., :4] = rng.integers(0x20, 0x50, (rows, nb, 4))
    elif fmt in ("iq1_s", "iq1_m"):  # d normal and positive
        d = (np.abs(rng.standard_normal((rows, nb))) * 1e-2 + 1e-2 / 4).astype(np.float16)
        if fmt == "iq1_s":
            raw[..., 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
        else:  # d's nibbles into the top of the 4 scale u16s
            dv = d.view(np.uint16).astype(np.int64)
            sc = raw[..., 48:56].copy().view(np.uint16).astype(np.int64) & 0x0FFF
            for i in range(4):
                sc[..., i] |= ((dv >> (4 * i)) & 15) << 12
            raw[..., 48:56] = sc.astype(np.uint16).view(np.uint8).reshape(rows, nb, 8)
    else:
        at, nf, scale, absolute = D_FIELDS[fmt]
        d = rng.standard_normal((rows, nb, nf))
        d = (np.abs(d) if absolute else d) * scale
        raw[..., at : at + 2 * nf] = d.astype(np.float16).view(np.uint8).reshape(rows, nb, 2 * nf)
    return raw.reshape(rows, nb * size)


def _random_tq(rng, fmt, rows, nb):
    """TQ2_0 / TQ1_0 blocks of codes 0 .. 2."""
    q = rng.integers(0, 3, (rows, nb, 256))
    d = (np.abs(rng.standard_normal((rows, nb))) * 1e-2).astype(np.float16).view(np.uint8)
    if fmt == "tq2_0":
        qs = np.zeros((rows, nb, 64), np.uint8)
        g = q.reshape(rows, nb, 2, 4, 32)
        for sh in range(4):
            qs.reshape(rows, nb, 2, 32)[...] |= (g[:, :, :, sh, :] << (2 * sh)).astype(np.uint8)
        return np.concatenate([qs, d.reshape(rows, nb, 2)], -1)

    def enc(trits, n):  # n trits a byte, first the most significant: byte = ceil(v 256 / 3^n)
        v = np.zeros(trits.shape[:-1], np.int64)
        for i in range(n):
            v = v * 3 + trits[..., i]
        return ((v * 256 + 3**n - 1) // 3**n).astype(np.uint8)

    qs0 = enc(q[..., :160].reshape(rows, nb, 5, 32).transpose(0, 1, 3, 2), 5)
    qs1 = enc(q[..., 160:240].reshape(rows, nb, 5, 16).transpose(0, 1, 3, 2), 5)
    qh = enc(q[..., 240:256].reshape(rows, nb, 4, 4).transpose(0, 1, 3, 2), 4)
    return np.concatenate([qs0, qs1, qh, d.reshape(rows, nb, 2)], -1)


# ---- gpt-oss MXFP4 (safetensors `*_blocks` u8 [.., K / 32, 16]: nibbles interleaved, the low one
#      the even element; `*_scales` u8 [.., K / 32] e8m0): w = FP4[q] 2^(e - 127). The same
#      arithmetic as GGUF MXFP4 (the doubled table with 2^(e - 128)): codes into the w4 form,
#      the scale bytes as records (kscale mxfp4), byte for byte.

FP4_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def decode_gptoss_mxfp4(blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """gpt-oss's reference decode (gpt_oss/torch/weights.py), [rows][K] f64."""
    rows, g, _ = blocks.shape
    lut = np.asarray(FP4_VALUES, np.float64)
    out = np.empty((rows, g, 32))
    out[..., 0::2] = lut[blocks & 15]
    out[..., 1::2] = lut[blocks >> 4]
    return np.ldexp(out, scales.astype(np.int64)[..., None] - 127).reshape(rows, g * 32)


def gptoss_mxfp4_to_records(blocks: np.ndarray, scales: np.ndarray) -> PackedWeight:
    """gpt-oss MXFP4 → the w4 form with the KVALUES_MXFP4 table and e8m0 records (= GGUF MXFP4)."""
    rows, g, _ = blocks.shape
    q = np.empty((rows, g, 32), np.int64)
    q[..., 0::2], q[..., 1::2] = blocks & 15, blocks >> 4
    out = {
        "B": pack(q.reshape(rows, -1), 4).reshape(-1),
        "H": np.ascontiguousarray(scales).reshape(-1),
    }
    out |= {"g": 32, "zero": "ab", "kscale": "mxfp4", "dtype": "w4", "table": KVALUES_MXFP4}
    return weight.pack(out, rows)


# ---- fp8 e4m3 weights with an f32 scale a row (compressed-tensors W8A16 fp8, fp8 per channel,
#      GGUF F8_E4M3 with a tensor scale replicated): the f8 form, the bytes as they are.


def decode_fp8_rows(w: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The exact weights [rows][K] f64 of e4m3fn bytes times an f32 scale a row."""
    import ml_dtypes

    return w.view(ml_dtypes.float8_e4m3fn).astype(np.float64) * scale.astype(np.float64)[:, None]


def fp8_rows_to_f8(w: np.ndarray, scale: np.ndarray) -> PackedWeight:
    """e4m3fn bytes [N][K] and an f32 scale [N] → the f8 form (B: the bytes, SZ: the scale's)."""
    c = {
        "B": np.ascontiguousarray(w).reshape(-1),
        "SZ": np.ascontiguousarray(scale, np.float32).view(np.uint32),
        "dtype": "f8",
    }
    return weight.pack(c, w.shape[0], w.shape[1])


# ---- HQQ (axis 1: groups of G along K; W_q packed by rows of groups: 4-bit "4bit_u8" halves,
#      2-bit "2bit_u8" quarters along dim 0; scale, zero float a group): w = (q - zero) scale. The
#      (a, b) form: a = scale, b = -zero scale, each rounded once to `half` (zero is a float, so
#      (q - z) s is not exact in f16): the same bytes as HQQ's f16 scale and zero.


def _hqq_codes(w_q: np.ndarray, nbits: int, shape: tuple) -> np.ndarray:
    w_q = np.asarray(w_q, np.uint8)
    if nbits == 4:
        full = np.concatenate([w_q >> 4, w_q & 15])
    elif nbits == 2:
        full = np.concatenate([w_q >> 6, (w_q >> 4) & 3, (w_q >> 2) & 3, w_q & 3])
    else:
        raise ValueError(f"hqq: {nbits}-bit: only 4 and 2 here")
    return full.astype(np.int64).reshape(shape)


def decode_hqq(w_q, scale, zero, nbits: int, shape: tuple) -> np.ndarray:
    """The exact weights [N][K] f64: (q - zero) scale, scale and zero as given."""
    q = _hqq_codes(w_q, nbits, shape)
    n, k = shape
    s = np.asarray(scale, np.float64).reshape(n, -1)
    z = np.asarray(zero, np.float64).reshape(n, -1)
    g = k // s.shape[1]
    return (q - np.repeat(z, g, axis=1)) * np.repeat(s, g, axis=1)


def hqq_to_ab(w_q, scale, zero, nbits: int, shape: tuple, half: str = "f16") -> PackedWeight:
    """An HQQ layer (axis 1) → the w4 / w2 form with (a, b) = (s, -z s) pairs."""
    q = _hqq_codes(w_q, nbits, shape)
    n, k = shape
    s = np.asarray(scale, np.float64).reshape(n, -1)
    z = np.asarray(zero, np.float64).reshape(n, -1)
    return pairs(f"w{nbits}", q, s, -z * s, k // s.shape[1], half)


# ---- bitsandbytes NF4 / FP4 (quantize_4bit: the weight flattened row-major, two codes a byte, the
#      first in the high nibble; absmax a block of 64 (K % 64 = 0: blocks along K), f32, or nested:
#      uint8 codes of absmax - offset with their own blockwise state). w = code[q] absmax. The w4
#      form with a 16-bit table (code rounded to f16) and (a, b) = (absmax, 0): plain absmax's
#      bytes exactly; nested absmax dequantized to the pairs (+0.375 bit a weight).


def _bnb_codes(packed: np.ndarray, shape: tuple) -> np.ndarray:
    p = np.asarray(packed, np.uint8).reshape(-1)
    return np.stack([p >> 4, p & 15], -1).reshape(shape).astype(np.int64)


def decode_bnb4(packed, absmax, code, shape: tuple, blocksize: int = 64) -> np.ndarray:
    """The exact weights [N][K] f64: code[q] absmax (absmax dequantized when nested)."""
    q = _bnb_codes(packed, shape)
    am = np.repeat(np.asarray(absmax, np.float64).reshape(-1), blocksize).reshape(shape)
    return np.asarray(code, np.float64)[q] * am


def bnb4_to_w4(
    packed, absmax, code, shape: tuple, blocksize: int = 64, half: str = "f16"
) -> PackedWeight:
    """A bitsandbytes 4-bit layer → the w4 form, the 16-bit table of `code`, (absmax, 0) pairs."""
    n, k = shape
    assert k % blocksize == 0, "bitsandbytes blocks must not cross rows"
    q = _bnb_codes(packed, shape)
    am = np.asarray(absmax, np.float64).reshape(n, k // blocksize)
    t16 = tuple(int(x) for x in np.asarray(code, np.float32).astype(np.float16).view(np.uint16))
    return pairs("w4", q, am, np.zeros_like(am), blocksize, half, table=("f16", t16))


# ---- compressed-tensors NVFP4 W4A16 (nvfp4-pack-quantized: weight_packed u8 [N][K / 2], the low
#      nibble the even element; weight_scale e4m3fn [N][K / 16]; weight_global_scale f32, a
#      divisor): w = FP4[q] e4m3(s) / global. The w4 form with the doubled table, the scale bytes
#      as records (kscale nvfp4ct) and GS = 0.5 / global (an f32 argument, rounded once).


def decode_ct_nvfp4(packed, scale, global_scale) -> np.ndarray:
    """The exact weights [N][K] f64."""
    import ml_dtypes

    p = np.asarray(packed, np.uint8)
    n = p.shape[0]
    q = np.stack([p & 15, p >> 4], -1).reshape(n, -1).astype(np.int64)
    s = np.asarray(scale, np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    w = np.asarray(FP4_VALUES, np.float64)[q] * np.repeat(s, 16, axis=1)
    return w / float(np.float32(global_scale))


def ct_nvfp4_to_w4(packed, scale, global_scale) -> PackedWeight:
    """A compressed-tensors NVFP4 layer → the w4 form, table KVALUES_MXFP4, records, GS."""
    p = np.asarray(packed, np.uint8)
    n = p.shape[0]
    q = np.stack([p & 15, p >> 4], -1).reshape(n, -1).astype(np.int64)
    gs = np.array([0.5 / float(np.float32(global_scale))], np.float32)
    out = {
        "B": pack(q, 4).reshape(-1),
        "H": np.ascontiguousarray(scale, np.uint8).reshape(-1),
        "GS": gs,
    }
    out |= {"g": 16, "zero": "ab", "kscale": "nvfp4ct", "dtype": "w4", "table": KVALUES_MXFP4}
    return weight.pack(out, n)

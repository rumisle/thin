"""The weight forms and their bytes on the host: what each form is, and how its planes are packed.

What gfx1201's quantized GEMMs share.

The 4-bit layout on the host, the dequantization and the f16 packing in a kernel.

W4 (A16W4: an asymmetric 4-bit W, an (s, z) pair a group of G along K): W[n][k] = (q[n][k] -
z[n][g]) s[n][g] for g = k / G, q in 0 .. 15, s and z f16. Q holds q as [N][K / 8] dwords, k = 8 j +
(0, 2, 4, 6, 1, 3, 5, 7) at nibbles 0 .. 7 of dword j (pack makes it), so that (dword >> 4 i) &
0x000F000F is the pair k = 8 j + 2 i, 8 j + 2 i + 1 in two halves; or-ed with 0x6400 each half is
the f16 1024 + q. SZ holds (s, z) as f16 pairs, [N][K / G].

W2 and W1 (A16W2 and A16W1) are W4's with q of 2 bits or 1: a dword holds 32 / b of them,
value i of its low half k = 2 i of the dword's and value i of its high half k = 2 i + 1 (W4's
order is that for b = 4).

W8 (A16W8): W[n][k] = (q[n][k] - z[n]) s[n], q a byte, (s, z) an f16 pair a row.

With bf16 activations (half = "bf16") s and z are bf16, and so is W made for the WMMA. gfx1201 has
no bf16 arithmetic but its WMMAs and dot2s, so that W is made in f32 (each q a byte by
v_cvt_f32_ubyte, w4's nibbles first masked into bytes) and rounded to bf16.
"""

import numpy as np

BITS = {"w4": 4, "w2": 2, "w1": 1}  # the packed forms' bits a value
# the split forms: a packed plane of the low bits and a plane of the high bits (pack_split)
SPLIT = {"w3": ("w2", 1), "w5": ("w4", 1), "w6": ("w4", 2)}
# A group's pair of 16-bit values: "sz" (s, z), W = (q - z) s with an integer z (GPTQ, AWQ,
# compressed-tensors; one rounding); "ab" (a, b), W = a q + b (the GGUF min forms and k-quants:
# a = d sc, b = -dmin m, each rounded to 16 bits once; float zeros as b = -z s)
ZEROS = ("sz", "ab")
EIGHT = ("i8", "fp8", "bf8")  # W and A of the same 8-bit type (the 8-bit GEMMs)
# The plane forms whose codes plane B the device holds in 16-row stripes, and each one's unit u:
# each 16 rows' bytes re-tiled into columns of u bytes, [N / 16][row bytes / u][16 rows][u B]
# (stripe), u a lane's load (skinny's), so that the lanes of 16 rows at one k read contiguous
# bytes (w4: skinny's 512 B, dense's 256 B; w2: 2 x 128 B and 128 B). ldb pads a
# 16-row group's stride: its rows' bytes, then 16 (ldb - K) k's (pad_ldb). Every plane read 16 rows
# at a time is striped: 16-bit W too (dense 64 x 128 at M 64 0.83 - 0.90 on K 4096 and the gateups,
# where 64 B pieces of rows 4 KB+ apart cost DRAM efficiency; decode 0.998, M 64 - 1024 ~1.00).
STRIPED = {"w4": 16, "w2": 8, "w8": 16, "i8": 16, "fp8": 16, "bf8": 16, "f16": 16}
STRIPED_BITS = {4: 16, 2: 8, 8: 16, 16: 16}  # (a codes plane's bits a k: its unit)
# A split form's high plane B2 (w3, w5: a bit a k; w6: two) in 16-row stripes too, its unit a lane's
# load of it: 4 hib bytes
HIGH_UNIT = {1: 4, 2: 8}


def stripe(plane, n: int, unit: int = 16):
    """A codes plane [N][row bytes] in 16-row stripes of `unit` bytes; N a multiple of 16."""
    raw = np.ascontiguousarray(plane).view(np.uint8).reshape(n, -1)
    if n % 16 or raw.shape[1] % unit:
        raise ValueError(f"stripes: N {n} in 16s, a row's {raw.shape[1]} bytes in {unit}s")
    out = raw.reshape(n // 16, 16, raw.shape[1] // unit, unit).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(out).reshape(-1).view(np.asarray(plane).dtype)


def unstripe(plane, n: int, unit: int = 16):
    """Return stripe's inverse: [N][row bytes]."""
    raw = np.ascontiguousarray(plane).view(np.uint8).reshape(n // 16, -1, 16, unit)
    out = raw.transpose(0, 2, 1, 3)
    return np.ascontiguousarray(out).reshape(-1).view(np.asarray(plane).dtype)


def pad_ldb(plane, n: int, k: int, ldb: int, form: str, fill: int = 0):
    """A codes plane (its device layout) with its rows ldb k's apart.

    Row-major rows padded, or a striped form's 16-row groups (their stride 16 rows of ldb k's, the
    pad at a group's end).
    """
    raw = np.ascontiguousarray(plane).view(np.uint8)
    groups = n // 16 if form in STRIPED else n
    rb = raw.size // groups  # (a row's bytes, or a group's)
    extra = rb * (ldb - k) // k
    body = raw.reshape(groups, rb)
    return np.concatenate([body, np.full((groups, extra), fill, np.uint8)], axis=1).reshape(-1)


def device_plane(plane, n: int, bits: int):
    """A packed codes plane of `bits` in its device layout (STRIPED: stripes)."""
    return stripe(plane, n, STRIPED_BITS[bits]) if bits in STRIPED_BITS else plane


def host_plane(plane, n: int, bits: int):
    """device_plane's inverse: [N][row bytes]."""
    return unstripe(plane, n, STRIPED_BITS[bits]) if bits in STRIPED_BITS else plane


def plumbing(dtype: str) -> str:
    """The plane form a skeleton moves for `dtype`.

    w1 / w2 / w4 (a split form's low plane, an I-quant's codes), w8 (w8, w8g, f8), f16, or an
    8-bit type.
    """
    from examples.gfx1201.gemm.formats.grid import FORMS as GRID_FORMS

    if dtype in GRID_FORMS:
        dtype = GRID_FORMS[dtype][0]
    if dtype in ("w8g", "f8"):
        return "w8"
    return SPLIT.get(dtype, (dtype, 0))[0]


def places(bits: int) -> list:
    """Return the k of each of a dword's values in order (value i at bits * i).

    The low half's k 0, 2, 4, .., then the high half's 1, 3, 5, ..
    """
    per = 16 // bits
    return [2 * i for i in range(per)] + [2 * i + 1 for i in range(per)]


def pack(q: np.ndarray, bits: int = 4) -> np.ndarray:
    """Return Q's dwords for q, [N][K] in 0 .. 2^bits - 1, in places(bits)."""
    n, k = q.shape
    per = 32 // bits
    g = q.reshape(n, k // per, per).astype(np.uint32)
    out = np.zeros((n, k // per), np.uint32)
    for v, kk in enumerate(places(bits)):
        out |= g[:, :, kk] << np.uint32(bits * v)
    return out


def pack6(q: np.ndarray) -> tuple:
    """Return w6's two planes for q [N][K] in 0 .. 63: Q (w4's dwords of the low 4 bits) and Q2.

    Q2 holds the high 2 bits, a dword a 16 k: for w4 dwords 2 c + jj (jj 0, 1) and pair i of each
    (k 8 (2 c + jj) + 2 i and that + 1), p = 4 jj + i, bits 2 p .. 2 p + 1 hold the first k's and
    bits 16 + 2 p .. the second's.
    """
    n, k = q.shape
    q = np.asarray(q, np.int64)
    lo = pack(q & 15, 4)
    hi = (q >> 4).reshape(n, k // 16, 2, 4, 2).astype(np.uint32)  # [c][jj][i][half]
    q2 = np.zeros((n, k // 16), np.uint32)
    for jj in range(2):
        for i in range(4):
            p = 4 * jj + i
            q2 |= hi[:, :, jj, i, 0] << np.uint32(2 * p)
            q2 |= hi[:, :, jj, i, 1] << np.uint32(16 + 2 * p)
    return lo, q2


def pack_split(q: np.ndarray, form: str) -> tuple:
    """Return a split form's two planes for q [N][K] (w3: 0 .. 7, w5: 0 .. 31, w6: 0 .. 63).

    w3: pack3's. Otherwise the low plane is w4's dwords (`pack`), the high plane pack5's (one bit a
    value, a dword a 32 k) or pack6's (two bits, a dword a 16 k), by each value's k.
    """
    base, hib = SPLIT[form]
    bits = BITS[base]
    q = np.asarray(q, np.int64)
    if form == "w3":
        return pack3(q)
    lo = pack(q & ((1 << bits) - 1), bits)
    hi = q >> bits
    if hib == 2:
        return lo, pack6((hi << 4) | 0)[1]
    return lo, pack5(hi << 4)[1]


def unpack_split(qd, q2, n: int, k: int, form: str) -> np.ndarray:
    """Return q [N][K] of a split form's planes (pack_split's inverse; their device layouts)."""
    base, hib = SPLIT[form]
    bits = BITS[base]
    qd = host_plane(qd, n, bits)
    if form == "w3":
        return unpack3(qd, unstripe(q2, n, HIGH_UNIT[hib]), n, k)
    q = np.zeros((n, k), np.int64)
    per = 32 // bits
    d = np.asarray(qd).reshape(n, k // per)
    for v, kk in enumerate(places(bits)):
        q[:, kk::per] = (d >> np.uint32(bits * v)) & ((1 << bits) - 1)
    zero = np.zeros(n * k // 8, np.uint32)
    hi = (unpack6 if hib == 2 else unpack5)(zero, q2, n, k) >> 4
    return q + (hi << bits)


def _places3() -> tuple:
    """w3's places in a 32 k: (k of low field f of dword d, k of high bit b), each 16 / 32 long.

    The low plane's field f (bits 2 f, 2 f + 1) of the 32 k's dword d is step 2 d + f % 2's value
    at nibble f / 2, the high plane's bit 4 j + t step t's at nibble j (k 8 t + places(4)[j]): a
    v_bfi_b32 of the low dword (or it >> 2) and the high one shifted lays a step's 3 bits out as
    w4's nibbles (bit 3 unused).
    """
    p4 = places(4)
    lo = [[16 * d + 8 * (f % 2) + p4[f // 2] for f in range(16)] for d in range(2)]
    hi = [8 * (b % 4) + p4[b // 4] for b in range(32)]
    return lo, hi


def pack3(q: np.ndarray) -> tuple:
    """Return w3's two planes for q [N][K] in 0 .. 7 (_places3)."""
    n, k = q.shape
    g = np.asarray(q, np.int64).reshape(n, k // 32, 32).astype(np.uint32)
    lo_k, hi_k = _places3()
    lo = np.zeros((n, k // 32, 2), np.uint32)
    hi = np.zeros((n, k // 32), np.uint32)
    for d in range(2):
        for f, kk in enumerate(lo_k[d]):
            lo[:, :, d] |= (g[:, :, kk] & 3) << np.uint32(2 * f)
    for b_, kk in enumerate(hi_k):
        hi |= (g[:, :, kk] >> 2) << np.uint32(b_)
    return lo.reshape(n, k // 16), hi


def unpack3(qd, q2, n: int, k: int) -> np.ndarray:
    """Return q [N][K] of w3's planes (pack3's inverse)."""
    lo_k, hi_k = _places3()
    d = np.asarray(qd).reshape(n, k // 32, 2).astype(np.int64)
    h = np.asarray(q2).reshape(n, k // 32).astype(np.int64)
    q = np.zeros((n, k // 32, 32), np.int64)
    for dd in range(2):
        for f, kk in enumerate(lo_k[dd]):
            q[:, :, kk] |= (d[:, :, dd] >> (2 * f)) & 3
    for b_, kk in enumerate(hi_k):
        q[:, :, kk] |= ((h >> b_) & 1) << 2
    return q.reshape(n, k)


def pack5(q: np.ndarray) -> tuple:
    """Return w5's two planes for q [N][K] in 0 .. 31: Q (w4's dwords of the low 4 bits) and Q2.

    Q2 holds bit 4, a dword a 32 k: for w4 dwords 4 c + jj (jj 0 .. 3) and pair i of each, p = 4 jj
    + i, bit p holds the first k's and bit 16 + p the second's.
    """
    n, k = q.shape
    q = np.asarray(q, np.int64)
    hi = (q >> 4).reshape(n, k // 32, 4, 4, 2).astype(np.uint32)  # [c][jj][i][half]
    q2 = np.zeros((n, k // 32), np.uint32)
    for jj in range(4):
        for i in range(4):
            p = 4 * jj + i
            q2 |= hi[:, :, jj, i, 0] << np.uint32(p)
            q2 |= hi[:, :, jj, i, 1] << np.uint32(16 + p)
    return pack(q & 15, 4), q2


def unpack5(qd, q2, n: int, k: int) -> np.ndarray:
    """Return q [N][K] of w5's planes (pack5's inverse; their device layouts)."""
    q = np.zeros((n, k), np.int64)
    d = np.asarray(host_plane(qd, n, 4)).reshape(n, k // 8)
    for v, kk in enumerate(places(4)):
        q[:, kk::8] = (d >> np.uint32(4 * v)) & 15
    h = np.asarray(unstripe(q2, n, HIGH_UNIT[1])).reshape(n, k // 32).astype(np.int64)
    hi = np.zeros((n, k // 32, 4, 4, 2), np.int64)
    for jj in range(4):
        for i in range(4):
            p = 4 * jj + i
            hi[:, :, jj, i, 0] = (h >> p) & 1
            hi[:, :, jj, i, 1] = (h >> (16 + p)) & 1
    return q + (hi.reshape(n, k) << 4)


def unpack6(qd, q2, n: int, k: int) -> np.ndarray:
    """Return q [N][K] of w6's planes (pack6's inverse; their device layouts)."""
    q = np.zeros((n, k), np.int64)
    d = np.asarray(host_plane(qd, n, 4)).reshape(n, k // 8)
    for v, kk in enumerate(places(4)):
        q[:, kk::8] = (d >> np.uint32(4 * v)) & 15
    h = np.asarray(unstripe(q2, n, HIGH_UNIT[2])).reshape(n, k // 16).astype(np.int64)
    hi = np.zeros((n, k // 16, 2, 4, 2), np.int64)
    for jj in range(2):
        for i in range(4):
            p = 4 * jj + i
            hi[:, :, jj, i, 0] = (h >> (2 * p)) & 3
            hi[:, :, jj, i, 1] = (h >> (16 + 2 * p)) & 3
    return q + (hi.reshape(n, k) << 4)


def dequantize(qd, sz, n: int, k: int, g: int, half: str = "f16", bits: int = 4, zero: str = "sz"):
    """Return W, [n][k] f64, of Q's dwords and SZ's (s, z) or (a, b) pairs with groups of g.

    Q in its device layout (stripes for the STRIPED forms).
    """
    q = np.zeros((n, k), np.float64)
    per = 32 // bits
    d = np.asarray(host_plane(qd, n, bits)).reshape(n, k // per)
    for v, kk in enumerate(places(bits)):
        q[:, kk::per] = (d >> np.uint32(bits * v)) & ((1 << bits) - 1)
    s, z = halves(sz.reshape(n, -1), half)
    assert zero == "ab" or (z == np.round(z)).all(), "the (s, z) form's zeros are integers"
    if zero == "ab":
        return q * np.repeat(s, g, axis=1) + np.repeat(z, g, axis=1)
    return (q - np.repeat(z, g, axis=1)) * np.repeat(s, g, axis=1)


def sz_pairs(s, z, half: str) -> np.ndarray:
    """Return (s, z) pairs of `half` as dwords."""
    return codes(s, half).astype(np.uint32) | (codes(z, half).astype(np.uint32) << 16)


def wn_inputs(rng, n: int, k: int, g: int, half: str = "f16", bits: int = 4) -> dict:
    """Return a random W of `bits`: Q and SZ, s below 2e-2 and an integer z in 0 .. 2^bits - 1."""
    top = (1 << bits) - 1
    q = rng.integers(0, top + 1, (n, k))
    z = rng.integers(0, top + 1, (n, k // g)).astype(np.float64)
    sz = sz_pairs(rng.random((n, k // g)) * 2e-2, z, half)
    return {"B": device_plane(pack(q, bits), n, bits).reshape(-1), "SZ": sz.reshape(-1)}


def halves(sz: np.ndarray, half: str = "f16") -> tuple:
    """Return the f64 s and z of (s, z) pairs of `half`."""
    return values(sz & 0xFFFF, half), values(sz >> 16, half)


def values(x: np.ndarray, half: str) -> np.ndarray:
    """Return the f64 values of 16-bit `half` codes."""
    if half == "bf16":
        return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return x.astype(np.uint16).view(np.float16).astype(np.float64)


def codes(x: np.ndarray, half: str) -> np.ndarray:
    """Return the 16-bit `half` codes of x, rounded to nearest."""
    if half == "bf16":
        b = np.asarray(x, np.float32).view(np.uint32)
        return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)
    return np.asarray(x, np.float16).view(np.uint16)

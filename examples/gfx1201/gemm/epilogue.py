"""The GEMM family's epilogue: what happens to a lane's f32 sums between the accumulators and D.

The stages run in a fixed order, each optional:

    sums (f32, scales applied)  ->  + bias[col]  ->  activation  ->  + residual[row][col]  ->  D

- bias: one value a column of D, of the output's 16-bit type, `BIAS` (N values).
- activation: "silu" (x sigmoid(x)) or "gelu_tanh" (x sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3)), the
  tanh form written with a sigmoid). The sigmoid is rcp(1 + exp2(-z log2 e)) on the hardware's
  transcendentals (about 1 ulp each, not correctly rounded). Special values: f(-inf) = -0,
  f(+inf) = +inf, NaN stays NaN.
- residual: a tensor `R` shaped as D (row stride N), of the output's type, added last.

A stage's loads read the columns [col, col + count) of one row; rows past M read row M - 1 and
columns past N the last count columns (their D is not stored), so no load leaves its tensor.

The output quantizer's arithmetic. One numeric contract for the A8
activations (quant_a) and the fused output quantization (dense, skinny).

A group of values gives S = amax · fl(1 / QMAX) and the codes RNE(x · QMAX · rcp(amax)) clamped to
±QMAX (e4m3: the cvt's RNE, below its 464 midpoint), so a code is within half a code (and an ulp or
two) of x / S. An all-zero group gets S = 1 and codes 0; a NaN or an infinity in a group makes its S
NaN (the check `bad` is 0, or NaN, and is added to S).

And the kernels' shared steps between the accumulators and D: the waves' fixed-order merge, interval
scales, and the rounding to 16 bits (to_half).
"""

from __future__ import annotations

from dataclasses import dataclass

from thin.dsl import O, cvt_i32, fma, med3, pack2, ptr, rcp, select, shuffle, u32
from thin.dsl import max as vmax
from thin.dsl import min as vmin

# ================================================================================================
# What comes before a finish, and after it
# ================================================================================================


@dataclass(frozen=True)
class Scales:
    """The stage before the Epilogue's: the 8-bit forms' scales.

    rowcol: D = sums SA[m] SB[n] (SA f32 [M], one a row of A; SB f32 [N], one a column of D).
    """

    rowcol: bool = False

    def args(self) -> dict:
        """The stage's pointer arguments, by name."""
        return {"SA": ptr, "SB": ptr} if self.rowcol else {}

    def load_row(self, b, ptr, row, mm, sa=None):
        """Load SA of `row` (rows past M: M - 1's) into sa (a new f32 by default)."""
        v = b.v
        sa = sa if sa is not None else v.f32(name="sa")
        srow = v.u32(vmin(row, mm - 1), name="srow")
        b.emit(O.global_load(sa, v.u32(srow * 4, name="saoff"), ptr))
        return sa

    def load_cols(self, b, ptr, x, col) -> None:
        """Load the column values (SB) of columns col .. into x (4 a 16 B load)."""
        o = b.v.u32(col * 4, name="coff")
        for c in range(len(x) // 4):
            b.emit(O.global_load(x[4 * c : 4 * c + 4], o, ptr, **({"offset": 16 * c} if c else {})))

    @staticmethod
    def scale(sa, rows) -> None:
        """Each (vals, sb) of rows times sb and sa, element by element (interleaved)."""
        for e in range(len(rows[0][0])):
            for vals, sb in rows:
                vals[e] = vals[e] * sb[e]
                vals[e] = vals[e] * sa


@dataclass(frozen=True)
class Output:
    """The last stage: D's type (`half`, or f32 for a postpass) or its fused quantization.

    oquant (qtype, G): D the codes (int8 / fp8 e4m3, a byte each), DS f32 [M][ceil(N / G)] the
    scales, a group G (32 or 64) columns of a row, from the f32 values after the epilogue
    (quant.py's arithmetic; columns past N take no part).
    """

    half: str = "f16"
    out: str | None = None
    oquant: tuple | None = None

    def __post_init__(self):
        assert self.half in ("f16", "bf16") and (self.out or self.half) in (self.half, "f32")
        if self.oquant:
            qtype, g = self.oquant
            assert qtype in ("i8", "fp8") and g in (32, 64) and self.out in (None, self.half)

    @property
    def type(self) -> str:
        """D's element type (before a fused quantization)."""
        return self.out or self.half

    @property
    def bytes(self) -> int:
        """D's bytes an element."""
        return 1 if self.oquant else 4 if self.type == "f32" else 2

    def args(self) -> dict:
        """The stage's pointer arguments (the scales' DS)."""
        return {"DS": ptr} if self.oquant else {}

    def name(self) -> str:
        """The stage's part of a kernel's name."""
        q = f"_q{self.oquant[0]}g{self.oquant[1]}" if self.oquant else ""
        return ("_f32" if self.type == "f32" else "") + q


# ================================================================================================
# The quantizer's arithmetic
# ================================================================================================

QMAX = {"i8": 127.0, "fp8": 448.0}
RNE = 12582912.0  # 1.5 2^23: (x + RNE) - RNE is x rounded to the nearest even integer (|x| < 2^22)


def fold(amax, bad, x) -> None:
    """Fold the value x into a group's running amax and NaN check."""
    amax[...] = vmax(amax, abs(x))
    bad[...] = bad + (x - x)  # (0, or NaN for a NaN or an infinity)


def meet_halves(amax, bad, lane) -> None:
    """A group split over lanes l and l ^ 16 (a WMMA row's two halves): each lane gets the whole."""
    other = lane ^ 16
    amax[...] = vmax(amax, shuffle(amax, other))
    bad[...] = bad + shuffle(bad, other)


def scale_inv(v, amax, bad, qmax: float, names=("scale", "inv")) -> tuple:
    """S and the codes' factor of a group's amax and NaN check."""
    zero = amax == 0.0
    scale = v.f32(select(zero, 1.0, amax * (1.0 / qmax)) + bad, name=names[0])
    inv = v.f32(select(zero, 0.0, rcp(amax) * qmax), name=names[1])
    return scale, inv


def encode(v, xs, inv, qtype: str, lo=None):
    """The codes of the f32 values xs (4 a dword, in order) times inv: a u32 value of len(xs) / 4.

    int8: RNE, clamped to lo (default -QMAX) .. QMAX. fp8: e4m3 by the saturating cvt of values
    clamped to ±448. (The two int8 codings differ in their registers only: quant_a's gives lo.)
    """
    qmax = QMAX[qtype]
    q = v.u32(n=len(xs) // 4, name="q")
    if qtype == "fp8":
        for e in range(len(xs) // 4):
            q[e] = 0
        for e in range(0, len(xs), 2):
            a = v.f32(med3(xs[e] * inv, -qmax, qmax), name="r")
            b = v.f32(med3(xs[e + 1] * inv, -qmax, qmax), name="r")
            q[e // 4] = pack2(a, b, "e4m3fn", into=q[e // 4], at=(e // 2) % 2)
        return q
    for e, f in enumerate(xs):
        if lo is None:  # (one statement; with lo given, the steps apart)
            r = v.f32(med3((f * inv + RNE) - RNE, -qmax, qmax), name="r")
        else:
            r = v.f32((f * inv + RNE) - RNE, name="r")
            r[...] = med3(r, lo, qmax)
        c = v.u32(u32(cvt_i32(r)) & 255, name="c")
        q[e // 4] = c if e % 4 == 0 else q[e // 4] | (c << (8 * (e % 4)))
    return q


# ================================================================================================
# Sums to D: merge, interval scales, rounding
# ================================================================================================


def to_half(b, xs, half: str = "f16", fresh: bool = False):
    """Return the `half` pairs of the f32 values xs (an even count): len(xs) / 2 dwords.

    bf16 is each value's top half, rounded to nearest even (as torch and `codes` do): x + 0x7fff +
    bit 16 of x, then the top half. Infinities stay; a NaN stays a NaN unless its payload's low 16
    bits carry into the exponent (never for the canonical NaNs the arithmetic makes).
    """
    v = b.v
    h = v.u32(n=len(xs) // 2, name="h")
    if half == "bf16":
        r = [v.u32(name="r") for _ in xs]
        for t, x in zip(r, xs, strict=False):
            b.emit(O.op("v_bfe_u32", t, x, 16, 1))
            b.emit(O.op("v_add3_u32", t, x, 0x7FFF, t))
        for e in range(len(xs) // 2):
            b.emit(O.op("v_perm_b32", h[e], r[2 * e + 1], r[2 * e], 0x07060302))
        return h
    for e in range(len(xs) // 2):
        lo, hi = v.u32(name="lo"), v.u32(name="hi")
        if fresh:  # (a whole write first: v_cvt_f16_f32 writes the low half and keeps the rest,
            # which in a loop would hold the last trip's value live through the loop)
            lo[...] = 0
            hi[...] = 0
        b.emit(O.op("v_cvt_f16_f32", lo, xs[2 * e]))
        b.emit(O.op("v_cvt_f16_f32", hi, xs[2 * e + 1]))
        b.emit(O.op("v_pack_b32_f16", h[e], lo, hi))
    return h


def merge_part(b, part, p, lane, waves: int, name: str = "tot"):
    """The sum of part p of the waves' sums, added in wave order (a fixed-order merge).

    `part` is the LDS region [waves][parts][32] of 4 f32 a lane.
    """
    v = b.v
    tot = v.f32(n=4, name=name)
    pvs = []  # (every wave's read issued, then added in wave order: one LDS round trip)
    for w in range(waves):
        pv = v.f32(n=4, name="pv")
        b.emit(O.ds_read(pv, part.at(w, p, lane)))
        pvs.append(pv)
    for w, pv in enumerate(pvs):
        b.wait(pv)
        for e in range(4):
            tot[e] = pv[e] if w == 0 else tot[e] + pv[e]
    return tot


def interval_add(acc, e, sums, alpha) -> None:
    """A K interval's sums into the accumulator: acc[e] += alpha sums[e] (one fma, one rounding).

    The interval scales: fp8 128-k blocks (alpha = SA SB).
    """
    acc[e] = fma(alpha, sums[e], acc[e])

"""The skinny GEMM of block-scaled fp8 (decode M 1 - 16): D = A W^T, A and W e4m3.

DeepSeek-style 128 x 128 block scales (Qwen3-FP8, DeepSeek checkpoints) prescribe A's
quantization (A8 is the format, not an option), so A arrives as e4m3 codes with its scales S
[M][K / 128] (quant_a, group 128), W as e4m3 codes with SW [ceil(N / 128)][K / 128] f32 (argument
SB), and the products run on the fp8 WMMA with f32 sums. A unit is one 128-k interval: its 8 WMMAs
chained (the products exact, the WMMA's summation), then SW S[row] and one fma into the
accumulator.

The algorithm: a workgroup takes 16 wr rows of W; its waves split K by units of lb 32-blocks
(unit u is wave u % waves'); each wave loads a unit's A (lane r + 16 h: A row r, the 8 k at 8 h of
each 16) and W (row 16 j + r, the same k) and multiplies it in; the waves' sums meet in the LDS
and wave p % waves adds part p up and stores it. Lane r + 16 h's accumulators are W row r against
A rows 8 h .. 8 h + 7, so a lane's scale of W applies to all of them.
"""

from __future__ import annotations

from examples.gfx1201.gemm.epilogue import interval_add, merge_part, to_half
from examples.gfx1201.gemm.launch import host_of
from thin import KernelDef
from thin.dsl import Args, O, first_lane, mul_wide, ptr, u32
from thin.dsl import min as vmin

FP8_WMMA = "v_wmma_f32_16x16x16_fp8_fp8"


def build_skinny8(
    k: int = 4096,
    half: str = "f16",
    sl: int = 4,
    wr: int = 2,
    m: tuple = (1, 16),
    n: tuple | None = None,
):
    """Define the block-scaled fp8 skinny kernel.

    sl waves, wr blocks of 16 W rows a workgroup, units of 4 32-blocks (one 128-k interval). K a
    multiple of 256 and of 128 sl, M up to 16, N a multiple of 16 wr; D [M][N] of `half`.
    """
    lb = 4  # (a unit is one 128-k interval)
    assert half in ("f16", "bf16") and m[1] <= 16
    assert k % 256 == 0 and k % (32 * sl * lb) == 0
    rows = 16 * wr
    top = min(1 << 20, ((1 << 32) - 1) // k // rows * rows)
    n = n or (rows, top)
    if m[1] * n[1] * 2 >= 1 << 32 or n[1] * k >= 1 << 32:
        raise ValueError(f"skinny8: N <= {n[1]}, K = {k}: an offset passes 2^32")
    args = Args(
        A=ptr, SA=ptr, B=ptr, SB=ptr, D=ptr, m=u32.within(*m), n=u32.within(*n).multiple_of(rows)
    )
    contract = (("n", rows, 1, 0),)  # plan.grid_of
    host = host_of(contract, args.names())

    def body(b, kern):
        v, s = b.v, b.s
        a_base, sa_base, w_base, sb_base, d_base, mm, nn = kern.load(
            "A", "SA", "B", "SB", "D", "m", "n"
        )
        tid = kern.tid
        wave = s.u32(first_lane(tid >> 5), name="wave")
        lane = v.u32(tid & 31, name="lane")
        r, h = v.u32(lane & 15, name="r"), v.u32(lane >> 4, name="hl")
        group = s.u32(kern.wgid, name="gx")  # this workgroup's row group of W
        w_group = s.ptr(w_base + mul_wide(group, rows * k), name="qb")
        a_offset = v.u32(vmin(r, mm - 1) * k + h * 8, name="aoff")
        # W in 16-row stripes (formats.layout.stripe): row r's 16 B columns 256 B apart, h's 8 B in
        # each; a group of 16 rows 16 k bytes
        w_offset = [v.u32(16 * j * k + r * 16 + h * 8, name=f"qoff{j}") for j in range(wr)]
        unit_regs = [  # each 32-block's A (two 16-k halves) and W (wr blocks)
            (
                [v.u32(n=2, name=f"xa{u}{t}") for t in range(2)],
                [v.u32(n=4, name=f"xq{u}{j}") for j in range(wr)],
            )
            for u in range(lb)
        ]
        kn = s.u32(wave * (32 * lb), name="kn")  # the wave's unit's first k
        n_first = s.u32(group * rows, name="n0s")
        a_rows = [vmin(h * 8 + e, mm - 1) for e in range(8)]  # this lane's 8 rows of A
        # the unit's scales: W row 16 j + r's block, A rows 8 h + e (S [M][K / 128])
        w_scale = [v.f32(name=f"xsw{j}") for j in range(wr)]
        a_scale = v.f32(n=8, name="xsa")
        sw_offset = [
            v.u32(((n_first + 16 * j + r) >> 7) * (k // 128 * 4), name=f"swoff{j}")
            for j in range(wr)
        ]
        sa_offset = [v.u32(a_rows[e] * (k // 128 * 4), name=f"saoff{e}") for e in range(8)]

        def fetch():
            """Load the unit at k kn: its scales, then each block's A and W."""
            g4 = s.u32((kn >> 7) * 4, name="g4")
            for j in range(wr):
                b.emit(O.global_load(w_scale[j], v.u32(sw_offset[j] + g4, name="adr"), sb_base))
            for e in range(8):
                adr = v.u32(sa_offset[e] + g4, name="adr")
                b.emit(O.global_load(a_scale[e : e + 1], adr, sa_base))
            for u, (xa, xq) in enumerate(unit_regs):
                adr = v.u32(a_offset + kn, name="adr")
                for t in range(2):
                    b.emit(O.global_load(xa[t], adr, a_base, offset=32 * u + 16 * t))
                for j in range(wr):
                    adr = v.u32(w_offset[j] + (kn << 4), name="adr")
                    for t in range(2):
                        o = (32 * u + 16 * t) * 16
                        b.emit(O.global_load(xq[j][2 * t : 2 * t + 2], adr, w_group, offset=o))

        acc = [v.f32(n=8, name=f"acc{j}") for j in range(wr)]
        for j in range(wr):
            for e in range(8):
                acc[j][e] = 0.0

        def unit128():
            """The unit's 8 WMMAs chained a W block, then its scales."""
            b.wait(*[x for unit in unit_regs for x in (*unit[0], *unit[1])], *w_scale, a_scale)
            for j in range(wr):
                isum = v.f32(n=8, name="fsum")
                first = True
                for xa, xq in unit_regs:
                    for t in range(2):
                        b.emit(
                            O.op(
                                FP8_WMMA,
                                isum,
                                xa[t],
                                xq[j][2 * t : 2 * t + 2],
                                zero if first else isum,
                            )
                        )
                        first = False
                for e in range(8):
                    interval_add(acc[j], e, isum, v.f32(w_scale[j] * a_scale[e], name="al"))

        zero = v.f32(n=8, name="zerof")
        for e in range(8):
            zero[e] = 0.0
        for _ in b.loop(s.u32(k // (32 * sl * lb), name="trips"), name="unit"):
            fetch()
            unit128()
            kn[...] = kn + 32 * sl * lb

        # the waves' sums meet in the LDS; wave p % sl adds part p up (4 of a lane's sums: A rows
        # 8 h + 4 c .. + 3, W row 16 j + r) and stores it (the scales are already in the sums)
        part = b.lds().region("part", (sl, wr * 2, 32), "b128")
        for j in range(wr):
            for c in range(2):
                b.emit(O.ds_write(part.at(wave, j * 2 + c, lane), acc[j][4 * c : 4 * c + 4]))
        b.wait(part)
        b.barrier("the waves' sums stored")
        n0 = s.u32(group * rows, name="n0")
        for p in range(wr * 2):
            j, c = divmod(p, 2)
            with b.when(wave == p % sl):
                d_rows = [v.u32(h * 8 + 4 * c + e, name="mrow") for e in range(4)]
                tot = merge_part(b, part, p, lane, sl)
                hv = to_half(b, [tot[e] for e in range(4)], half)
                col = v.u32(n0 + 16 * j + r, name="col")
                for e in range(4):
                    word = hv[e // 2] if e % 2 == 0 else v.u32(hv[e // 2] >> 16, name="hw")
                    with b.lanes(d_rows[e] < mm):
                        off = v.u32((d_rows[e] * nn + col) * 2, name="doff")
                        b.emit(O.global_store(off, word, d_base, bytes=2))

    return KernelDef(
        f"skinny8_fp8_b128_k{k}_r{wr}_s{sl}_l{lb}" + ("_bf16" if half == "bf16" else ""),
        args,
        body,
        wgsize=32 * sl,
        max_grid=(n[1] // rows,),
        host=host,
        meta={"grid": contract},
    )

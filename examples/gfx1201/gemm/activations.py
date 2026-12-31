"""A's transforms before the GEMM: the quantizer of the A8 paths, and act-order's gather.

The quantizer. X [M][K] (f16, bf16 or f32) → Q [M][K] (int8 or fp8 e4m3fn) and S (f32): per token (S
[M]) or per 1 x 128 group along K (S [M][K / 128], DeepSeek-style fp8 A). S = amax · fl(1/QMAX)
(QMAX 127 or 448); codes RNE(x · QMAX · rcp(amax)) clamped to ±QMAX (e4m3: the cvt's RNE, below its
464 midpoint), so a code is within half a code (and an ulp or two) of x / S, not the correctly
rounded quotient: the quantized-operand references take Q and S as this kernel made them. An
all-zero group gets S = 1 and codes 0; a NaN or an infinity in a group makes its S NaN.

The same kernel is the output quantization's postpass (per-token output codes read the
GEMM's f32 output, `out="f32"`, so the codes come from unrounded values).

One wave a row; lane l takes elements 8 (32 c + l) .. + 7 of chunk c; the lanes past K in the last
chunk take no part (K a multiple of 8 per token, of 128 per group: a tail group uses its valid
elements only). Per token: a pass for amax (and the NaN check), a second for the codes. Per 128: a
chunk holds two groups (lanes 0 - 15, 16 - 31), quantized in one pass.

The gather. Act-order's gather of A: A'[m][j] = A[m][perm[j]], 16-bit elements.

An act-order (GPTQ desc_act, compressed-tensors actorder "group") weight is stored with its K
columns permuted so that its groups are contiguous (convert.act_order); A' W'^T = A W^T when A is
gathered by the same permutation. This kernel makes A' (M K 2 bytes: small at decode M), and the
GEMM then reads A' as any A. A table entry past K reads column K - 1 (a bad table cannot make a load
leave A; its result is then wrong, not unsafe).
"""

from __future__ import annotations

from examples.gfx1201.gemm import grid_of
from examples.gfx1201.gemm.epilogue import QMAX, encode, fold, scale_inv
from thin import KernelDef
from thin.dsl import Args, O, across, bf16_hi, bf16_lo, first_lane, ptr, rcp, u32, unpack
from thin.dsl import max as vmax
from thin.dsl import min as vmin

# ================================================================================================
# A's quantizer
# ================================================================================================

PER = 8  # a lane's elements a chunk
CHUNK = 32 * PER
SRC_BYTES = {"f16": 2, "bf16": 2, "f32": 4}


def build_quant_a(
    half: str = "f16",
    m: tuple = (1, 1 << 11),
    k: tuple = (8, 1 << 16),
    qtype: str = "i8",
    group: int = 0,
    fixed: int = 0,
    static: str = "",
):
    """Define the quantizer of X [M][K] (`half`: f16, bf16 or f32) into Q [M][K] (`qtype`) and S.

    group 0: one scale a row (S [M]); 128: a scale each 128 of a row (S [M][K / 128]). fixed K (a
    layer's, known at plan time): up to 8 waves a row, every lane's chunks loaded at once and kept
    in registers, the row's amax met in the LDS: one pass over X (the decode path's quantizer).
    static "sym" (int8: compressed-tensors' static input_scale): S is given (argument S, one f32),
    codes RNE(x rcp(S)) clamped to -128 .. 127 (static int8 quantization), and SA[m] = S
    for every row (the 8-bit GEMMs read SA a row).
    """
    assert half in SRC_BYTES and qtype in QMAX and group in (0, 128)
    eb, qmax = SRC_BYTES[half], QMAX[qtype]
    assert m[1] * k[1] * eb < 1 << 32
    unit = group or PER  # K's multiple
    k = (fixed, fixed) if fixed else (max(k[0], unit), k[1])
    assert not fixed or fixed % unit == 0
    waves = min(8, -(-fixed // CHUNK)) if fixed else 1
    nchunk = -(-fixed // (CHUNK * waves)) if fixed else 0  # a lane's chunks (fixed)
    assert static in ("", "sym") and (not static or (qtype == "i8" and not group and not fixed))
    side = {"S": ptr} if static else {}
    x, codes = ptr(lambda m, k: eb * m * k), ptr(lambda m, k: m * k)
    scales = ptr(lambda m, k: 4 * m * (k // group if group else 1))
    sizes = {"m": u32.within(*m), "k": u32.within(*k).multiple_of(unit)}
    args = Args(A=x, AQ=codes, SA=scales, **side, **sizes)
    contract = (("m", 1, 1, 0),)  # gemm.grid_of

    def host(bind, A, AQ, SA, m, k, **given):  # noqa: N803 - the arguments' names
        args = {"A": A, "AQ": AQ, "SA": SA, **given, "m": m, "k": k}
        return bind(grid=grid_of(contract, {"m": m}), args=args)

    def body(b, kern):
        v, s = b.v, b.s
        a_ptr, q_ptr, s_ptr, kk = kern.load("A", "AQ", "SA", "k")
        row = kern.wgid
        lane = v.u32(kern.tid & 31, name="lane")
        trips = s.u32((kk + (CHUNK - 1)) >> (CHUNK.bit_length() - 1), name="trips")
        nreg = PER * eb // 4  # a chunk's dwords of X a lane
        lofs = lane * PER  # the lane's first element in its chunk

        def loads(x, aoff, off):
            """A lane's 8 elements into x."""
            for c in range(nreg // 4):
                b.emit(O.global_load(x[4 * c : 4 * c + 4], aoff, a_ptr, offset=off + 16 * c))

        def issue(aoff, off=0):
            x = v.f32(n=nreg, name="xa") if half == "f32" else v.u32(n=nreg, name="xa")
            loads(x, aoff, off)
            return x

        def load(aoff, x=None):
            x = x if x is not None else issue(aoff)
            b.wait(x)
            if half == "f32":
                vals = [x[e] for e in range(PER)]
            elif half == "f16":
                vals = [v.f32(unpack(x[e // 2], "f16", at=e % 2), name="x") for e in range(PER)]
            else:
                vals = [
                    v.f32((bf16_hi if e % 2 else bf16_lo)(x[e // 2]), name="x") for e in range(PER)
                ]
            return vals

        def scales(amax, bad):
            """S and the codes' factor of a group's amax and NaN check."""
            return scale_inv(v, amax, bad, qmax)

        lo_q = -qmax  # (static: -128 .. 127)

        def codes(xs, inv, qoff, off=0):
            q = encode(v, xs, inv, qtype, lo_q)
            b.emit(O.global_store(qoff, q, q_ptr, offset=off))

        def fast(lane, issue, load, scales, codes):
            """Fixed K: wave w's lane takes chunks w + WAVES i, all loaded at once."""
            wave = s.u32(first_lane(kern.tid >> 5), name="wave")
            col0 = v.u32(wave * CHUNK + lane * PER, name="col0")  # the lane's first element
            aoff = v.u32((row * kk + wave * CHUNK + lofs) * eb, name="aoff")
            qoff = v.u32(row * kk + col0, name="qoff")
            step = waves * CHUNK  # elements from one of a lane's chunks to the next
            parts = []  # (all lanes in range, the column, the raw registers)
            for i in range(nchunk):
                whole = (i + 1) * step <= fixed
                col = v.u32(col0 + i * step, name="col") if not whole else None
                if whole:
                    parts.append((True, None, issue(aoff, i * step * eb)))
                    continue
                x = v.f32(n=nreg, name="xa") if half == "f32" else v.u32(n=nreg, name="xa")
                for e in range(nreg):
                    x[e] = 0.0 if half == "f32" else 0
                with b.lanes(col < kk):
                    loads(x, aoff, i * step * eb)
                parts.append((False, col, x))
            xs = [load(None, x) for _, _, x in parts]

            def stats(vals, lanes):
                amax, bad = v.f32(0.0, name="amax"), v.f32(0.0, name="bad")
                for f in vals:
                    fold(amax, bad, f)
                return v.f32(across(amax, "max", lanes), name="amaxr"), v.f32(
                    across(bad, "add", lanes), name="badr"
                )

            def guarded(whole, col, fn):
                if whole:
                    fn()
                else:
                    with b.lanes(col < kk):
                        fn()

            if group:  # each chunk: two groups, one a half-wave
                for i, ((whole, col, _), vals) in enumerate(zip(parts, xs, strict=True)):
                    amax, bad = stats(vals, 16)
                    scale, inv = scales(amax, bad)
                    soff = v.u32(((row * kk + col0 + i * step) >> 7) * 4, name="soff")

                    def put(scale=scale, inv=inv, soff=soff, vals=vals, i=i):
                        with b.lanes((lane & 15) == 0):
                            b.emit(O.global_store(soff, scale, s_ptr))
                        codes(vals, inv, qoff, i * step)

                    guarded(whole, col, put)
                return
            amax, bad = stats([f for vals in xs for f in vals], 32)
            if waves > 1:  # the waves' amax and check meet in the LDS
                red = b.lds().region("red", (2, waves), "u32")
                with b.lanes(lane == 0):
                    b.emit(O.ds_write(red.at(0, wave), amax))
                    b.emit(O.ds_write(red.at(1, wave), bad))
                b.wait(red)
                b.barrier("the waves' amax stored")
                for w in range(waves):
                    t = v.f32(name="t")
                    u = v.f32(name="u")
                    b.emit(O.ds_read(t, red.at(0, w)))
                    b.emit(O.ds_read(u, red.at(1, w)))
                    b.wait(t, u)
                    if w == 0:
                        am, bd = v.f32(t, name="am"), v.f32(u, name="bd")
                    else:
                        am[...] = vmax(am, t)
                        bd[...] = bd + u
                amax, bad = am, bd
            scale, inv = scales(amax, bad)
            with b.when(wave == 0), b.lanes(lane == 0):
                b.emit(O.global_store(v.u32(row * 4, name="soff"), scale, s_ptr))
            for i, ((whole, col, _), vals) in enumerate(zip(parts, xs, strict=True)):
                guarded(whole, col, lambda vals=vals, i=i: codes(vals, inv, qoff, i * step))

        if fixed:
            fast(lane, issue, load, scales, codes)
            return
        aoff = v.u32((row * kk + lofs) * eb, name="aoff")
        qoff = v.u32(row * kk + lane * PER, name="qoff")
        col = v.u32(lane * PER, name="col")  # the lane's first element in the row
        if group:  # a chunk is two groups: amax over each half-wave, one pass
            soff = v.u32((row * (kk >> 7) + (lane >> 4)) * 4, name="soff")
            for _ in b.loop(trips, name="chunk"):
                amax, bad = v.f32(0.0, name="amax"), v.f32(0.0, name="bad")
                xs = [v.f32(0.0, name="x") for _ in range(PER)]
                with b.lanes(col < kk):
                    for e, f in enumerate(load(aoff)):
                        xs[e][...] = f
                        fold(amax, bad, f)
                amax = v.f32(across(amax, "max", 16), name="amaxr")
                bad = v.f32(across(bad, "add", 16), name="badr")
                scale, inv = scales(amax, bad)
                with b.lanes(col < kk):
                    with b.lanes((lane & 15) == 0):
                        b.emit(O.global_store(soff, scale, s_ptr))
                    codes(xs, inv, qoff)
                aoff[...] = aoff + CHUNK * eb
                qoff[...] = qoff + CHUNK
                soff[...] = soff + 8
                col[...] = col + CHUNK
            return

        if static:  # S given: one pass
            (sp,) = kern.load("S")
            scale = v.f32(name="scale")
            b.emit(O.global_load(scale, v.u32(0, name="z0"), sp))
            b.wait(scale)
            inv = v.f32(rcp(scale), name="inv")
            lo_q = -128.0
            with b.lanes(lane == 0):
                b.emit(O.global_store(v.u32(row * 4, name="soff"), scale, s_ptr))
            for _ in b.loop(trips, name="codes"):
                with b.lanes(col < kk):
                    codes(load(aoff), inv, qoff)
                aoff[...] = aoff + CHUNK * eb
                qoff[...] = qoff + CHUNK
                col[...] = col + CHUNK
            return

        amax, bad = v.f32(0.0, name="amax"), v.f32(0.0, name="bad")
        for _ in b.loop(trips, name="amax"):
            with b.lanes(col < kk):
                for f in load(aoff):
                    fold(amax, bad, f)
            aoff[...] = aoff + CHUNK * eb
            col[...] = col + CHUNK
        scale, inv = scales(
            v.f32(across(amax, "max", 32), name="amaxr"), v.f32(across(bad, "add", 32), name="badr")
        )
        with b.lanes(lane == 0):
            b.emit(O.global_store(v.u32(row * 4, name="soff"), scale, s_ptr))
        aoff = v.u32((row * kk + lofs) * eb, name="aoff")
        col = v.u32(lane * PER, name="col")
        for _ in b.loop(trips, name="codes"):
            with b.lanes(col < kk):
                codes(load(aoff), inv, qoff)
            aoff[...] = aoff + CHUNK * eb
            qoff[...] = qoff + CHUNK
            col[...] = col + CHUNK

    name = f"gemm_quant_{qtype}_{half}" + (f"_g{group}" if group else "")
    name += f"_k{fixed}" if fixed else ""
    name += f"_static{static}" if static else ""
    return KernelDef(
        name, args, body, wgsize=32 * waves, max_grid=(m[1],), host=host, meta={"grid": contract}
    )


# ================================================================================================
# Act-order's gather of A
# ================================================================================================

PER = 8  # a lane's elements: 16 B of A'
WG = 256


def build_gather(m: tuple = (1, 1 << 14), k: tuple = (8, 1 << 16)) -> KernelDef:
    """Define the gather of A [M][K] by PERM [K] (u32) into D [M][K]: K a multiple of 8."""
    assert m[1] * k[1] * 2 < 1 << 32
    x, perm = ptr(lambda m, k: 2 * m * k), ptr(lambda k: 4 * k)
    args = Args(A=x, PERM=perm, D=x, m=u32.within(*m), k=u32.within(*k).multiple_of(PER))

    contract = (("k", PER * WG, 1, 0), ("m", 1, 1, 0))  # gemm.grid_of

    def host(bind, A, PERM, D, m, k):  # noqa: N803 - the arguments' names
        args = {"A": A, "PERM": PERM, "D": D, "m": m, "k": k}
        return bind(grid=grid_of(contract, {"m": m, "k": k}), args=args)

    def body(b, kern):
        v = b.v
        a_ptr, p_ptr, d_ptr, kk = kern.load("A", "PERM", "D", "k")
        j = v.u32((kern.wgid * WG + kern.tid) * PER, name="j")
        row = kern.wgid_y
        with b.lanes(j < kk):
            idx = v.u32(n=PER, name="idx")
            b.emit(O.global_load(idx[0:4], v.u32(j * 4, name="poff"), p_ptr))
            b.emit(O.global_load(idx[4:8], v.u32(j * 4, name="poff"), p_ptr, offset=16))
            b.wait(idx)
            t = [v.u32(name=f"t{e}") for e in range(PER)]
            for e in range(PER):
                col = vmin(idx[e], kk - 1)
                off = v.u32((row * kk + col) * 2, name="aoff")
                b.emit(O.global_load(t[e], off, a_ptr, bytes=2))
            h = v.u32(n=PER // 2, name="h")
            for e in range(PER // 2):
                b.wait(t[2 * e], t[2 * e + 1])
                b.emit(O.op("v_lshl_or_b32", h[e], t[2 * e + 1], 16, t[2 * e]))
            b.emit(O.global_store(v.u32((row * kk + j) * 2, name="doff"), h, d_ptr))

    return KernelDef(
        "gemm_gather_a",
        args,
        body,
        wgsize=WG,
        max_grid=(-(-k[1] // (PER * WG)), m[1]),
        wg=2,
        host=host,
        meta={"grid": contract},
    )

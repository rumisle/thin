"""High-performance CDNA 3 (gfx942 / MI300X) square BF16 GEMM (`C = A @ B`) in thin.

Architecture (`v12` — 304-CU Quantization-Matched Tiles + Hybrid `AGPR+VGPR` + `DTV_B` FIFO):
1. **304-CU Wave-Quantization-Matched Tiles (`64x256`, `112x512`, `144x512`, `160x512`)**:
   - Uses CDNA 3 buffer descriptor (`SRD`) hardware OOB clamping on outer dimension `M` of `A`/`C`
     to match `304 = 16 x 19` CUs (`256 / 296 / 912 / 3296` WGs) with zero inner-loop predication.
   - Per-304-CU-wave 8-XCD remap (`WGMXCCG = 304`) + exact non-power-of-two `GROUP_M` (`6, 8, 12`)
     via magic-multiply scalar division keeps concurrent tile blocks inside MI300X's 4 MiB XCD L2
     and 256 MiB MALL Infinity Cache (`80%–83%` L2 hit rate across `2048..16384`).
   - Hybrid `AGPR + Arch-VGPR` accumulators (`a[0:255]` + overflow `v` up to `80` `16x16` tiles).
2. **Direct-to-VGPR `B` (`DTV_B=True`) + Double-Buffered `LDS_A` (`BK = 64`)**:
   - Each wave (`WM_WAVES=1, WN_WAVES=4`) owns disjoint output columns (`WN in {64, 128}`),
     streaming `B` directly from L2/MALL into a sliding `PGR=2` VGPR ring with overlapped
     `v_perm_b32` in-lane transpose, precomputed multi-row `voffset`s, folded wave LDS offsets,
     `ds_read_b128` dual-substep `A` reads (`0` LDS bank conflicts), and 1 `s_barrier` per `BK=64`.
   - Coalesced unmasked `buffer_store_dwordx2` / `buffer_store_dwordx4 ... nt` RNE BF16 epilogue.
"""

from __future__ import annotations

import math

from thin import KernelDef
from thin.dsl import VM, Args, O, ptr


def _make_srd(b, base_ptr, num_bytes: int, name: str):
    """Builds a 128-bit CDNA 3 buffer descriptor (`SRD`, flags `0x00020000`)."""
    desc = b.s.u32(n=4, name=name)
    b.emit(O.op("s_mov_b32", desc[0], base_ptr.lo))
    b.emit(O.op("s_and_b32", desc[1], base_ptr.hi, 0xFFFF))
    b.emit(O.op("s_mov_b32", desc[2], min(num_bytes, 0xFFFF_FFFF)))
    b.emit(O.op("s_mov_b32", desc[3], 0x0002_0000))
    return desc


def _const_udivmod(b, s_ns, x_reg, d: int, x_max: int, tag: str):
    """Exact unsigned `(x // d, x % d)` for `0 <= x <= x_max` without `s_udiv`."""
    if d == 1:
        return x_reg, s_ns.u32(0, name=f"{tag}_r")
    if (d & (d - 1)) == 0:
        sh = int(math.log2(d))
        return s_ns.u32(x_reg >> sh, name=f"{tag}_q"), s_ns.u32(x_reg & (d - 1), name=f"{tag}_r")
    mul = (1 << 32) // d + 1
    assert all(((v * mul) >> 32) == (v // d) for v in range(x_max + 1)), (d, x_max)
    s_mul = s_ns.u32(mul, name=f"{tag}_mul")
    q = s_ns.u32(name=f"{tag}_q")
    b.emit(O.op("s_mul_hi_u32", q, x_reg, s_mul))
    r = s_ns.u32(x_reg - q * d, name=f"{tag}_r")
    return q, r


def _run_interleaved(mfma_fns: list, side_fns: list) -> None:
    """Interleaves `side_fns` across the early portion of `mfma_fns`."""
    n_m = len(mfma_fns)
    n_s = len(side_fns)
    if n_m == 0:
        for fn in side_fns:
            fn()
        return
    s_idx = 0
    for m_idx, m_fn in enumerate(mfma_fns):
        target_s = ((m_idx + 1) * n_s + n_m - 1) // n_m
        m_fn()
        while s_idx < target_s:
            side_fns[s_idx]()
            s_idx += 1
    while s_idx < n_s:
        side_fns[s_idx]()
        s_idx += 1


def default_gemm_config(M: int) -> dict:  # noqa: N803
    """Returns the best GPU-verified MI300X (`gfx942`) tile config for square size `M`."""
    if M <= 2048:
        return {
            "BM": 64,
            "BN": 256,
            "WM_WAVES": 1,
            "WN_WAVES": 4,
            "GROUP_M": 8,
            "XCD_REMAP": True,
            "DTV_B": True,
            "FORCE_1WG_CU": True,
            "NT_C": True,
        }
    if M <= 4096:
        return {
            "BM": 112,
            "BN": 512,
            "WM_WAVES": 1,
            "WN_WAVES": 4,
            "GROUP_M": 6,
            "XCD_REMAP": True,
            "DTV_B": True,
            "NT_C": True,
        }
    if M <= 8192:
        return {
            "BM": 144,
            "BN": 512,
            "WM_WAVES": 1,
            "WN_WAVES": 4,
            "GROUP_M": 6,
            "XCD_REMAP": True,
            "DTV_B": True,
            "NT_C": True,
        }
    return {
        "BM": 160,
        "BN": 512,
        "WM_WAVES": 1,
        "WN_WAVES": 4,
        "GROUP_M": 12,
        "XCD_REMAP": True,
        "DTV_B": True,
        "NT_C": True,
    }


def build_gemm_bf16(
    M: int,  # noqa: N803
    N: int | None = None,  # noqa: N803
    K: int | None = None,  # noqa: N803
    *,
    BM: int = 128,  # noqa: N803
    BN: int = 512,  # noqa: N803
    WM_WAVES: int = 1,  # noqa: N803
    WN_WAVES: int = 4,  # noqa: N803
    GROUP_M: int = 8,  # noqa: N803
    XCD_REMAP: bool = True,  # noqa: N803
    XCDS: int = 8,  # noqa: N803
    DTV_B: bool = True,  # noqa: N803
    GLC: bool = False,  # noqa: N803
    NT_C: bool = True,  # noqa: N803
    SK_GRID: int = 0,  # noqa: N803
    SPLIT_K: int = 1,  # noqa: N803
    FORCE_1WG_CU: bool = False,  # noqa: N803
    FORCE_2WG_CU: bool = False,  # noqa: N803
) -> KernelDef:
    """Builds a specialized CDNA 3 BF16 GEMM kernel (`C[M, N] = A[M, K] @ B[K, N]`, bf16 out)."""
    if N is None:
        N = M  # noqa: N806
    if K is None:
        K = M  # noqa: N806

    NWAVES = WM_WAVES * WN_WAVES  # noqa: N806
    WGSIZE = 64 * NWAVES  # noqa: N806
    assert BM % (16 * WM_WAVES) == 0 and BN % (16 * WN_WAVES) == 0, (BM, BN, WM_WAVES, WN_WAVES)
    assert WM_WAVES == 1 or BM % 32 == 0, "Multi-wave M split requires 32-row alignment"
    WM = BM // WM_WAVES  # noqa: N806
    WN = BN // WN_WAVES  # noqa: N806
    MTILES = WM // 16  # noqa: N806
    NTILES = WN // 16  # noqa: N806

    assert NWAVES in (4, 8), "Schedule uses 4 or 8 waves/WG (wgsize=256 or 512)"
    assert WN in (32, 64, 128) and NTILES in (2, 4, 8), (WN, NTILES)
    assert 2 <= MTILES <= 16 and MTILES * NTILES <= 80, (MTILES, NTILES)
    assert BN in (128, 256, 512) and N % BN == 0, (N, BN)
    assert SPLIT_K in (1, 2, 4) and not (SK_GRID > 0 and SPLIT_K > 1), (SK_GRID, SPLIT_K)
    assert K % (128 * SPLIT_K) == 0 and (K // SPLIT_K) >= 128, (K, SPLIT_K)
    if not DTV_B:
        assert NWAVES == 4 and BN == 128 and SK_GRID == 0 and SPLIT_K == 1, (
            NWAVES,
            BN,
            SK_GRID,
            SPLIT_K,
        )

    row_align = 8 * NWAVES
    a_alloc_rows = ((BM + row_align - 1) // row_align) * row_align
    a_stage_bytes = a_alloc_rows * 128
    if not DTV_B:
        assert a_stage_bytes <= 16384, (BM, a_stage_bytes)
    a_wave_bytes = a_stage_bytes // NWAVES
    a_wave_rows = a_alloc_rows // NWAVES
    a_loads = a_wave_bytes // 1024
    b_row_bytes = BN * 2
    b_stage_bytes = 16384 if not DTV_B else 0

    grid_m = (M + BM - 1) // BM
    grid_n = N // BN
    num_tiles = grid_m * grid_n
    stride_a = K * 2
    stride_b = N * 2
    stride_c = N * 2
    a_total_bytes = M * K * 2
    b_total_bytes = K * N * 2
    c_total_bytes = M * N * 2

    eff_group_m = max(1, min(GROUP_M, grid_m))
    assert (grid_n & (grid_n - 1)) == 0
    log_gn = int(math.log2(grid_n))
    full_groups = grid_m // eff_group_m
    rem_m = grid_m - full_groups * eff_group_m
    m_tail_rem_rows = M - (grid_m - 1) * BM
    m_tail_valid_mt = (m_tail_rem_rows + 15) // 16 if WM_WAVES == 1 else MTILES
    tile_f32_bytes = BM * BN * 4
    wave_f32_bytes = tile_f32_bytes // NWAVES

    if SK_GRID > 0:
        assert K % 128 == 0, "Stream-K uses 128-K (2 x BK=64) work units"
        u_tile = K // 128
        assert (u_tile & (u_tile - 1)) == 0, "U_TILE must be power of two"
        log_u_tile = int(math.log2(u_tile))
        assert SK_GRID % XCDS == 0 and num_tiles * u_tile >= SK_GRID, (SK_GRID, XCDS, num_tiles)
        per_xcd_g = SK_GRID // XCDS
        dp_rounds = num_tiles // SK_GRID
        dp_tiles = dp_rounds * SK_GRID
        sk_tiles = num_tiles - dp_tiles
        total_u = sk_tiles * u_tile
        base_q = total_u // SK_GRID
        rem_r = total_u % SK_GRID
        ws_slots = SK_GRID
    elif SPLIT_K > 1:
        u_tile = log_u_tile = total_u = per_xcd_g = base_q = rem_r = 0
        dp_rounds = dp_tiles = sk_tiles = 0
        ws_slots = num_tiles * (SPLIT_K - 1)
    else:
        u_tile = log_u_tile = total_u = per_xcd_g = base_q = rem_r = 0
        dp_rounds = dp_tiles = sk_tiles = 0
        ws_slots = 0

    def body(b, k):
        V, S = b.v, b.s  # noqa: N806
        if ws_slots > 0:
            a_ptr, b_ptr, c_ptr, ws_ptr, flags_ptr = k.load("a", "b", "c", "ws", "flags")
            rsrc_ws = _make_srd(b, ws_ptr, ws_slots * tile_f32_bytes, "rsrc_ws")
            rsrc_flags = _make_srd(b, flags_ptr, ws_slots * 4, "rsrc_flags")
        else:
            a_ptr, b_ptr, c_ptr = k.load("a", "b", "c")
            rsrc_ws = rsrc_flags = None

        rsrc_a = _make_srd(b, a_ptr, a_total_bytes, "rsrc_a")
        rsrc_b = _make_srd(b, b_ptr, b_total_bytes, "rsrc_b")
        rsrc_c = _make_srd(b, c_ptr, c_total_bytes, "rsrc_c")

        wave = k.wave
        b.wave_index(wave, NWAVES)
        lane = V.u32(k.lane, name="lane")
        wave_m = S.u32(wave >> int(math.log2(WN_WAVES)), name="wave_m")
        wave_n = S.u32(wave & (WN_WAVES - 1), name="wave_n")

        i_lane = V.u32(lane & 15, name="i_lane")
        g_lane = V.u32(lane >> 4, name="g_lane")

        lds = b.lds()
        lds_a0 = lds.region("lds_a0", nbytes=a_stage_bytes, align=16)
        lds_a1 = lds.region("lds_a1", nbytes=a_stage_bytes, align=16)
        if not DTV_B:
            lds_b0 = lds.region("lds_b0", nbytes=b_stage_bytes, align=16)
            lds_b1 = lds.region("lds_b1", nbytes=b_stage_bytes, align=16)
        elif FORCE_1WG_CU and 2 * a_stage_bytes <= 32768:
            lds.region("lds_occ_pad", nbytes=33024 - 2 * a_stage_bytes, align=16)
            lds_b0 = lds_b1 = None
        elif FORCE_2WG_CU and 2 * a_stage_bytes < 24576:
            lds.region("lds_occ_pad2", nbytes=24576 - 2 * a_stage_bytes, align=16)
            lds_b0 = lds_b1 = None
        else:
            lds_b0 = lds_b1 = None

        m0_wave_a = S.u32(wave * a_wave_bytes, name="m0_wave_a")
        u_a = V.u32(lane & 7, name="u_a")
        r8_a = V.u32(lane >> 3, name="r8_a")
        voff_a_base = V.u32(r8_a * stride_a + (u_a << 4), name="voff_a0")
        voff_a_r = [voff_a_base] + [
            V.u32(voff_a_base + i * 8 * stride_a, name=f"voff_a{i}") for i in range(1, a_loads)
        ]

        wr_a_local = V.u32((r8_a << 7) + ((u_a ^ r8_a) << 4), name="wr_a_loc")
        wr_a_wave = V.u32(wr_a_local + m0_wave_a, name="wr_a")
        b.assume(
            wr_a_wave,
            lo=0,
            hi=a_stage_bytes - 1024 + 1008,
            why="wave slice + 1 KiB block offset within LDS_A stage",
        )

        i_low3 = V.u32(i_lane & 7, name="i_low3")
        wm_a_off = S.u32(wave_m * (WM * 128), name="wm_a_off")
        rd_a = []
        for s_half in range(2):
            u_log = V.u32(4 * s_half + g_lane, name=f"ulog_a{s_half}")
            u_phys = V.u32(u_log ^ i_low3, name=f"uphys_a{s_half}")
            base_ra = V.u32((i_lane << 7) + (u_phys << 4), name=f"bra_{s_half}")
            rd_a.append(V.u32(base_ra + wm_a_off, name=f"rd_a{s_half}"))

        s_sel_lo = S.u32(0x0504_0100, name="s_sel_lo")
        s_sel_hi = S.u32(0x0706_0302, name="s_sel_hi")

        out_words = NTILES // 2
        c_lane_shift = 2 if out_words == 1 else (3 if out_words == 2 else 4)

        def make_voff_c_r():
            c_i = V.u32(lane & 15, name="c_i_lane")
            c_g = V.u32(lane >> 4, name="c_g_lane")
            c_row_base = V.u32(c_g << 2, name="c_row_base")
            return [
                V.u32((c_row_base + r) * stride_c + (c_i << c_lane_shift), name=f"voff_cr{r}")
                for r in range(4)
            ]

        def map_pid_to_tile(pid_reg):
            # Exact Tensile `label_WGMPositive` 2D L2 grouping (`GROUP_M = 6`, `8`, etc.)
            if eff_group_m <= 1:
                tm = S.u32(pid_reg >> log_gn, name="tile_m")
                tn = S.u32(pid_reg & (grid_n - 1), name="tile_n")
                return tm, tn
            s3_0 = S.u32(pid_reg >> log_gn, name="s3_0")
            s2_0 = S.u32(pid_reg & (grid_n - 1), name="s2_0")
            slab_m, rem_s3 = _const_udivmod(b, S, s3_0, eff_group_m, grid_m, "wgm_s3")
            idx = S.u32(rem_s3 * grid_n + s2_0, name="wgm_idx")
            if rem_m == 0:
                tn, in_m = _const_udivmod(b, S, idx, eff_group_m, eff_group_m * grid_n, "wgm_f")
                tm = S.u32(slab_m * eff_group_m + in_m, name="tile_m")
                return tm, tn
            tm = S.u32(name="tile_m")
            tn = S.u32(name="tile_n")
            with b.when(slab_m < full_groups, name="wgm_full"):
                tn_f, in_f = _const_udivmod(b, S, idx, eff_group_m, eff_group_m * grid_n, "wgm_f")
                tm_f = S.u32(slab_m * eff_group_m + in_f, name="tm_f")
                b.emit(O.op("s_mov_b32", tm, tm_f))
                b.emit(O.op("s_mov_b32", tn, tn_f))
            with b.otherwise():
                tn_r, in_r = _const_udivmod(b, S, idx, rem_m, rem_m * grid_n, "wgm_t")
                tm_r = S.u32((full_groups * eff_group_m) + in_r, name="tm_r")
                b.emit(O.op("s_mov_b32", tm, tm_r))
                b.emit(O.op("s_mov_b32", tn, tn_r))
            return tm, tn

        def emit_dtv_tile_compute(soff_a, soff_b, n_pairs_reg_or_int):
            """Runs `2 * (n_pairs + 1)` BK=64 stages and returns `accs[MTILES][NTILES]`."""
            # Hybrid AGPR + Arch-VGPR accumulators: first 64 tiles in `a[0:255]`, overflow in `v`!
            accs = [
                [
                    b.mfma_acc(
                        "f32_16x16x16_bf16",
                        init=0,
                        acc="a" if (mt * NTILES + nt) < 64 else "v",
                        name=f"acc_{mt}_{nt}",
                    )
                    for nt in range(NTILES)
                ]
                for mt in range(MTILES)
            ]
            ga = [V.u32(n=4, name=f"ga{i}") for i in range(a_loads)]
            total_sub_tiles = MTILES * NTILES
            agprs_per_wave = min(64, total_sub_tiles) * 4
            split_fa1 = False
            b_slots = 8 if (total_sub_tiles > 72 or NWAVES == 8) else 16
            overlap_b_perm = (
                (NWAVES == 4)
                and (MTILES >= 4)
                and not (
                    not FORCE_1WG_CU and a_stage_bytes <= 16384 and 96 <= agprs_per_wave <= 128
                )
            )

            b_dwords = NTILES // 2
            b_lane_shift = 2 if b_dwords == 1 else (3 if b_dwords == 2 else 4)
            voff_b_dtv0 = V.u32(
                (g_lane * 8) * stride_b + (i_lane << b_lane_shift), name="voff_b_dtv0"
            )
            voff_b_dtv_r = [voff_b_dtv0] + [
                V.u32(voff_b_dtv0 + j * stride_b, name=f"voff_b_dtv{j}") for j in range(1, 4)
            ]
            gb_dtv = [
                (V.u32(name=f"gbd_{i}") if b_dwords == 1 else V.u32(n=b_dwords, name=f"gbd_{i}"))
                for i in range(b_slots)
            ]

            def issue_a_into(dst_vec, idx: int):
                b.emit(O.buffer_load(dst_vec, voff_a_r[idx], rsrc_a, soff_a, sc0=GLC))
                if idx == a_loads - 1:
                    b.emit(O.op("s_add_u32", soff_a, soff_a, 128))

            def issue_one_a_load(idx: int):
                issue_a_into(ga[idx], idx)

            def issue_one_b_dtv(idx: int):
                slot = idx & (b_slots - 1)
                sub = idx & 3
                b.emit(O.buffer_load(gb_dtv[slot], voff_b_dtv_r[sub], rsrc_b, soff_b, sc0=GLC))
                if idx in (3, 11):
                    b.emit(O.op("s_add_u32", soff_b, soff_b, 4 * stride_b))
                elif idx in (7, 15):
                    b.emit(O.op("s_add_u32", soff_b, soff_b, 28 * stride_b))

            def make_transpose_b_thunks(dst_fb, src_rb):
                if b_dwords == 1:
                    return [
                        lambda fb=dst_fb, sr=src_rb: (
                            b.emit(O.op("v_perm_b32", fb[0][0], sr[1], sr[0], s_sel_lo)),
                            b.emit(O.op("v_perm_b32", fb[0][1], sr[3], sr[2], s_sel_lo)),
                        ),
                        lambda fb=dst_fb, sr=src_rb: (
                            b.emit(O.op("v_perm_b32", fb[1][0], sr[1], sr[0], s_sel_hi)),
                            b.emit(O.op("v_perm_b32", fb[1][1], sr[3], sr[2], s_sel_hi)),
                        ),
                    ]
                thunks = []
                for blk in range(NTILES // 4):
                    d0 = 2 * blk
                    d1 = 2 * blk + 1
                    f0 = 4 * blk
                    thunks.extend(
                        [
                            lambda fb=dst_fb, sr=src_rb, _f=f0, _d=d0: (
                                b.emit(
                                    O.op(
                                        "v_perm_b32", fb[_f + 0][0], sr[1][_d], sr[0][_d], s_sel_lo
                                    )
                                ),
                                b.emit(
                                    O.op(
                                        "v_perm_b32", fb[_f + 0][1], sr[3][_d], sr[2][_d], s_sel_lo
                                    )
                                ),
                            ),
                            lambda fb=dst_fb, sr=src_rb, _f=f0, _d=d0: (
                                b.emit(
                                    O.op(
                                        "v_perm_b32", fb[_f + 1][0], sr[1][_d], sr[0][_d], s_sel_hi
                                    )
                                ),
                                b.emit(
                                    O.op(
                                        "v_perm_b32", fb[_f + 1][1], sr[3][_d], sr[2][_d], s_sel_hi
                                    )
                                ),
                            ),
                            lambda fb=dst_fb, sr=src_rb, _f=f0, _d=d1: (
                                b.emit(
                                    O.op(
                                        "v_perm_b32", fb[_f + 2][0], sr[1][_d], sr[0][_d], s_sel_lo
                                    )
                                ),
                                b.emit(
                                    O.op(
                                        "v_perm_b32", fb[_f + 2][1], sr[3][_d], sr[2][_d], s_sel_lo
                                    )
                                ),
                            ),
                            lambda fb=dst_fb, sr=src_rb, _f=f0, _d=d1: (
                                b.emit(
                                    O.op(
                                        "v_perm_b32", fb[_f + 3][0], sr[1][_d], sr[0][_d], s_sel_hi
                                    )
                                ),
                                b.emit(
                                    O.op(
                                        "v_perm_b32", fb[_f + 3][1], sr[3][_d], sr[2][_d], s_sel_hi
                                    )
                                ),
                            ),
                        ]
                    )
                return thunks

            def make_ds_read_a_half_thunks(lds_a_src, dst_fa, s_half: int):
                return [
                    lambda m_i=mt: b.emit(
                        O.ds_read(dst_fa[m_i], lds_a_src + rd_a[s_half], offset=m_i * 2048)
                    )
                    for mt in range(MTILES)
                ]

            def make_a_fifo_thunks(lds_a_dst, *, reload_a: bool):
                thunks = []
                for ai in range(a_loads):

                    def _sa(a_i=ai):
                        b.wait(ga[a_i], comment=f"ga slot {a_i}")
                        b.emit(O.ds_write(lds_a_dst + wr_a_wave, ga[a_i], offset=a_i * 1024))
                        if reload_a:
                            issue_one_a_load(a_i)

                    thunks.append(_sa)
                return thunks

            # Zero-bubble prologue: issue stage0 A (`ga_pro`) + steady-state `gb_dtv`/stage1 `ga`
            # at `t = 0` so `b.wait(*ga_pro)` is `vmcnt(b_slots + a_loads)` instead of `vmcnt(0)`.
            ga_pro = [V.u32(n=4, name=f"gap_{i}") for i in range(a_loads)]
            for i in range(a_loads):
                issue_a_into(ga_pro[i], i)

            half_a_pro = a_loads // 2
            if b_slots == 8:
                for i in range(a_loads):
                    issue_one_a_load(i)
                for i in range(8):
                    issue_one_b_dtv(i)
            else:
                for i in range(4):
                    issue_one_b_dtv(i)
                for i in range(half_a_pro):
                    issue_one_a_load(i)
                for i in range(4, 8):
                    issue_one_b_dtv(i)
                for i in range(half_a_pro, a_loads):
                    issue_one_a_load(i)
                for i in range(8, 16):
                    issue_one_b_dtv(i)

            b.wait(*ga_pro, comment="pro stage0 A overlapped")
            for i in range(a_loads):
                b.emit(O.ds_write(lds_a0 + wr_a_wave, ga_pro[i], offset=i * 1024))
            del ga_pro

            # Allocate `fa0/fa1/fb_cur/fb_alt` AFTER `ga_pro` dies so `ga_pro` adds 0 peak VGPRs!
            fa0 = [V.u32(n=4, name=f"fa0_{mt}") for mt in range(MTILES)]
            fa1 = [V.u32(n=2 if split_fa1 else 4, name=f"fa1_{mt}") for mt in range(MTILES)]
            fb_cur = [V.u32(n=2, name=f"fb_{nt}") for nt in range(NTILES)]
            fb_alt = (
                [V.u32(n=2, name=f"fba_{nt}") for nt in range(NTILES)] if overlap_b_perm else None
            )

            def emit_transpose_b(src_rb):
                for fn in make_transpose_b_thunks(fb_cur, src_rb):
                    fn()

            def make_substep_mfma_thunks(src_fa, hi_half: int, src_fb=None):
                if src_fb is None:
                    src_fb = fb_cur
                sl = slice(2, 4) if hi_half else slice(0, 2)
                return [
                    lambda m_i=mt, n_i=nt, fb=src_fb: b.emit(
                        O.mfma(
                            "f32_16x16x16_bf16",
                            accs[m_i][n_i],
                            src_fa[m_i][sl],
                            fb[n_i],
                            accs[m_i][n_i],
                        )
                    )
                    for mt in range(MTILES)
                    for nt in range(NTILES)
                ]

            b.wait(lds_a0, comment="pro lds_a0 ready")
            b.barrier("pro sync")
            for fn in make_ds_read_a_half_thunks(lds_a0, fa0, 0):
                fn()
            if overlap_b_perm:
                b.wait(*gb_dtv[0:4], comment="pro k0 b")
                emit_transpose_b(gb_dtv[0:4])

            def run_dtv_stage(
                lds_a_curr, lds_a_next, *, has_next: bool, has_next2_a: bool, tag: str
            ):
                fb_odd = fb_alt if overlap_b_perm else fb_cur
                n_sub_mfmas = MTILES * NTILES
                perm_tail = min(12, max(2, (n_sub_mfmas - 2 * NTILES) // 2))
                gb_k2 = gb_dtv[0:4] if b_slots == 8 else gb_dtv[8:12]
                gb_k3 = gb_dtv[4:8] if b_slots == 8 else gb_dtv[12:16]
                re_k01 = True if b_slots == 8 else has_next
                idx_k01_base = 8 if b_slots == 8 else 0
                idx_k23_base = 0 if b_slots == 8 else 8

                if overlap_b_perm:
                    b.wait(fa0[0], comment=f"{tag} k0 fa0_0")
                else:
                    b.wait(*gb_dtv[0:4], fa0[0], comment=f"{tag} k0 ready")
                    emit_transpose_b(gb_dtv[0:4])
                mfmas_0 = make_substep_mfma_thunks(fa0, 0, fb_cur)
                if re_k01:
                    _run_interleaved(
                        mfmas_0[:NTILES],
                        [lambda idx=idx_k01_base + i: issue_one_b_dtv(idx) for i in range(4)],
                    )
                else:
                    for fn in mfmas_0[:NTILES]:
                        fn()
                if MTILES > 1:
                    b.wait(fa0[1], comment=f"{tag} fa0_1")
                for fn in mfmas_0[NTILES : 2 * NTILES]:
                    fn()
                if MTILES > 2:
                    b.wait(*fa0[2:], comment=f"{tag} fa0 rest")

                a_fifo = make_a_fifo_thunks(lds_a_next, reload_a=has_next2_a) if has_next else []
                half_a = len(a_fifo) // 2
                side_0 = make_ds_read_a_half_thunks(lds_a_curr, fa1, 1) + a_fifo[:half_a]
                if overlap_b_perm:
                    mid_0 = mfmas_0[2 * NTILES : len(mfmas_0) - perm_tail]
                    _run_interleaved(mid_0, side_0)
                    b.wait(*gb_dtv[4:8], comment=f"{tag} k1 b")
                    _run_interleaved(
                        mfmas_0[len(mfmas_0) - perm_tail :],
                        make_transpose_b_thunks(fb_odd, gb_dtv[4:8]),
                    )
                else:
                    _run_interleaved(mfmas_0[2 * NTILES :], side_0)

                if not overlap_b_perm:
                    b.wait(*gb_dtv[4:8], comment=f"{tag} k1 b")
                    emit_transpose_b(gb_dtv[4:8])
                mfmas_1 = make_substep_mfma_thunks(fa0, 1, fb_odd)
                side_1 = (
                    [lambda idx=idx_k01_base + 4 + i: issue_one_b_dtv(idx) for i in range(4)]
                    if re_k01
                    else []
                ) + a_fifo[half_a:]
                if overlap_b_perm:
                    _run_interleaved(mfmas_1[: len(mfmas_1) - perm_tail], side_1)
                    b.wait(*gb_k2, comment=f"{tag} k2 b")
                    _run_interleaved(
                        mfmas_1[len(mfmas_1) - perm_tail :],
                        make_transpose_b_thunks(fb_cur, gb_k2),
                    )
                else:
                    _run_interleaved(mfmas_1, side_1)

                if overlap_b_perm:
                    b.wait(*fa1, comment=f"{tag} k2 fa1")
                else:
                    b.wait(*gb_k2, *fa1, comment=f"{tag} k2 ready")
                    emit_transpose_b(gb_k2)
                mfmas_2 = make_substep_mfma_thunks(fa1, 0, fb_cur)
                b_re2 = (
                    [lambda idx=idx_k23_base + i: issue_one_b_dtv(idx) for i in range(4)]
                    if has_next
                    else []
                )
                head_2 = min(8, n_sub_mfmas)
                if overlap_b_perm:
                    _run_interleaved(mfmas_2[: len(mfmas_2) - perm_tail], b_re2)
                    b.wait(*gb_k3, comment=f"{tag} k3 b")
                    _run_interleaved(
                        mfmas_2[len(mfmas_2) - perm_tail :],
                        make_transpose_b_thunks(fb_odd, gb_k3),
                    )
                else:
                    _run_interleaved(mfmas_2[:head_2], b_re2)
                    for fn in mfmas_2[head_2:]:
                        fn()

                if not overlap_b_perm:
                    b.wait(*gb_k3, comment=f"{tag} k3 b")
                    emit_transpose_b(gb_k3)
                mfmas_3 = make_substep_mfma_thunks(fa1, 1, fb_odd)
                if not has_next:
                    for fn in mfmas_3:
                        fn()
                    return

                head_3 = min(8, n_sub_mfmas // 2)
                _run_interleaved(
                    mfmas_3[:head_3],
                    [lambda idx=idx_k23_base + 4 + i: issue_one_b_dtv(idx) for i in range(4)],
                )
                b.wait(lds_a_next, comment=f"{tag} next A lds ready")
                b.barrier(f"{tag} sync")
                rem_3 = mfmas_3[head_3:]
                if overlap_b_perm:
                    tail_3 = min(12, max(2, len(rem_3) - MTILES))
                    _run_interleaved(
                        rem_3[: len(rem_3) - tail_3],
                        make_ds_read_a_half_thunks(lds_a_next, fa0, 0),
                    )
                    b.wait(*gb_dtv[0:4], comment=f"{tag} next k0 b")
                    _run_interleaved(
                        rem_3[len(rem_3) - tail_3 :],
                        make_transpose_b_thunks(fb_cur, gb_dtv[0:4]),
                    )
                else:
                    pure_tail = min(12, max(0, len(rem_3) - MTILES))
                    span_ds = len(rem_3) - pure_tail
                    _run_interleaved(
                        rem_3[:span_ds], make_ds_read_a_half_thunks(lds_a_next, fa0, 0)
                    )
                    for fn in rem_3[span_ds:]:
                        fn()

            if isinstance(n_pairs_reg_or_int, int):
                if n_pairs_reg_or_int > 0:
                    trips = S.u32(n_pairs_reg_or_int, name="trips")
                    for _ in b.loop(trips, name="k_mainloop"):
                        run_dtv_stage(lds_a0, lds_a1, has_next=True, has_next2_a=True, tag="ping")
                        run_dtv_stage(lds_a1, lds_a0, has_next=True, has_next2_a=True, tag="pong")
            else:
                for _ in b.loop(n_pairs_reg_or_int, name="k_mainloop"):
                    run_dtv_stage(lds_a0, lds_a1, has_next=True, has_next2_a=True, tag="ping")
                    run_dtv_stage(lds_a1, lds_a0, has_next=True, has_next2_a=True, tag="pong")

            run_dtv_stage(lds_a0, lds_a1, has_next=True, has_next2_a=False, tag="penult")
            run_dtv_stage(lds_a1, None, has_next=False, has_next2_a=False, tag="final")
            return accs

        def emit_lds_ab_tile_compute(soff_a, soff_b, n_pairs_int: int):
            """Double-buffered `LDS_A` + pre-transposed `LDS_B` (`64 KiB` LDS, 1 barrier/stage)."""
            accs = [
                [
                    b.mfma_acc(
                        "f32_16x16x16_bf16",
                        init=0,
                        acc="a" if (mt * NTILES + nt) < 64 else "v",
                        name=f"acc_{mt}_{nt}",
                    )
                    for nt in range(NTILES)
                ]
                for mt in range(MTILES)
            ]
            b_vecs = NTILES // 2
            m0_wave_b = S.u32(wave * 4096, name="m0_wave_b")
            wr_b_wave = []
            for p in range(4):
                cp_w = V.u32((i_lane << 2) + p, name=f"cpw_{p}")
                cp_ws = V.u32((cp_w >> 3) & 3, name=f"cpws_{p}")
                cp_wp = V.u32(cp_w ^ cp_ws, name=f"cpwp_{p}")
                wrb_l = V.u32((g_lane << 10) + (cp_wp << 4), name=f"wrbl_{p}")
                wrb_w = V.u32(wrb_l + m0_wave_b, name=f"wrb_{p}")
                b.assume(wrb_w, lo=0, hi=16368, why="within 16 KiB LDS_B stage")
                wr_b_wave.append(wrb_w)

            rd_b = []
            for e in range(b_vecs):
                cp_r = V.u32(b_vecs * ((wave_n << 4) + i_lane) + e, name=f"cpr_{e}")
                cp_rs = V.u32((cp_r >> 3) & 3, name=f"cprs_{e}")
                cp_rp = V.u32(cp_r ^ cp_rs, name=f"cprp_{e}")
                rdb_e = V.u32((g_lane << 10) + (cp_rp << 4), name=f"rdb_{e}")
                b.assume(rdb_e, lo=0, hi=4080, why="within 4 KiB substep of LDS_B")
                rd_b.append(rdb_e)

            voff_bl0 = V.u32((g_lane * 8) * stride_b + (i_lane << 4), name="voff_bl0")
            voff_b_lds_r = [voff_bl0] + [
                V.u32(voff_bl0 + j * stride_b, name=f"voff_bl{j}") for j in range(1, 4)
            ]

            ga = [V.u32(n=4, name=f"ga{i}") for i in range(a_loads)]
            gb = [V.u32(n=4, name=f"gb{j}") for j in range(4)]

            def issue_a_into(dst_vec, idx: int):
                b.emit(O.buffer_load(dst_vec, voff_a_r[idx], rsrc_a, soff_a, sc0=GLC))
                if idx == a_loads - 1:
                    b.emit(O.op("s_add_u32", soff_a, soff_a, 128))

            def issue_b_all_into(dst_gb):
                for j in range(4):
                    b.emit(O.buffer_load(dst_gb[j], voff_b_lds_r[j], rsrc_b, soff_b, sc0=GLC))
                b.emit(O.op("s_add_u32", soff_b, soff_b, 64 * stride_b))

            def pack_and_write_b_col(lds_b_dst, src_gb, dst_tb, p: int):
                b.emit(O.op("v_perm_b32", dst_tb[0], src_gb[1][p], src_gb[0][p], s_sel_lo))
                b.emit(O.op("v_perm_b32", dst_tb[1], src_gb[3][p], src_gb[2][p], s_sel_lo))
                b.emit(O.op("v_perm_b32", dst_tb[2], src_gb[1][p], src_gb[0][p], s_sel_hi))
                b.emit(O.op("v_perm_b32", dst_tb[3], src_gb[3][p], src_gb[2][p], s_sel_hi))
                b.emit(O.ds_write(lds_b_dst + wr_b_wave[p], dst_tb))

            # Zero-bubble prologue: overlap stage-0 and stage-1 A+B global loads (`16 x dwordx4`)
            ga_pro = [V.u32(n=4, name=f"gap_{i}") for i in range(a_loads)]
            gb_pro = [V.u32(n=4, name=f"gbp_{j}") for j in range(4)]
            for i in range(a_loads):
                issue_a_into(ga_pro[i], i)
            issue_b_all_into(gb_pro)
            for i in range(a_loads):
                issue_a_into(ga[i], i)
            issue_b_all_into(gb)

            b.wait(*ga_pro, comment="pro stage0 A")
            for i in range(a_loads):
                b.emit(O.ds_write(lds_a0 + wr_a_wave, ga_pro[i], offset=i * 1024))
            del ga_pro

            tb = [V.u32(n=4, name=f"tb_{p}") for p in range(4)]
            b.wait(*gb_pro, comment="pro stage0 B")
            for p in range(4):
                pack_and_write_b_col(lds_b0, gb_pro, tb[p], p)
            del gb_pro

            fa0 = [V.u32(n=4, name=f"fa0_{mt}") for mt in range(MTILES)]
            fa1 = [V.u32(n=4, name=f"fa1_{mt}") for mt in range(MTILES)]
            fb_even = [V.u32(n=4, name=f"fbe_{e}") for e in range(b_vecs)]
            fb_odd = [V.u32(n=4, name=f"fbo_{e}") for e in range(b_vecs)]

            def make_ds_read_a_thunks(lds_a_src, dst_fa, s_half: int):
                return [
                    lambda m_i=mt: b.emit(
                        O.ds_read(dst_fa[m_i], lds_a_src + rd_a[s_half], offset=m_i * 2048)
                    )
                    for mt in range(MTILES)
                ]

            def make_ds_read_b_thunks(lds_b_src, dst_fb, k_sub: int):
                return [
                    lambda e_i=e: b.emit(
                        O.ds_read(dst_fb[e_i], lds_b_src + rd_b[e_i], offset=k_sub * 4096)
                    )
                    for e in range(b_vecs)
                ]

            def make_mfma_thunks(src_fa, hi_half: int, src_fb):
                sl_a = slice(2, 4) if hi_half else slice(0, 2)
                return [
                    lambda m_i=mt, n_i=nt: b.emit(
                        O.mfma(
                            "f32_16x16x16_bf16",
                            accs[m_i][n_i],
                            src_fa[m_i][sl_a],
                            src_fb[n_i >> 1][2:4] if (n_i & 1) else src_fb[n_i >> 1][0:2],
                            accs[m_i][n_i],
                        )
                    )
                    for mt in range(MTILES)
                    for nt in range(NTILES)
                ]

            b.wait(lds_a0, lds_b0, comment="pro lds ready")
            b.barrier("pro sync")
            for fn in make_ds_read_b_thunks(lds_b0, fb_even, 0):
                fn()
            for fn in make_ds_read_a_thunks(lds_a0, fa0, 0):
                fn()

            def run_lds_ab_stage(
                lds_a_curr,
                lds_b_curr,
                lds_a_next,
                lds_b_next,
                *,
                has_next: bool,
                has_next2: bool,
                tag: str,
            ):
                b.wait(fa0[0], *fb_even, comment=f"{tag} k0 ready")
                mfmas_0 = make_mfma_thunks(fa0, 0, fb_even)
                for fn in mfmas_0[:NTILES]:
                    fn()
                if MTILES > 1:
                    b.wait(fa0[1], comment=f"{tag} fa0_1")
                for fn in mfmas_0[NTILES : 2 * NTILES]:
                    fn()
                if MTILES > 2:
                    b.wait(*fa0[2:], comment=f"{tag} fa0 rest")

                a_thunks = []
                if has_next:
                    for ai in range(a_loads):

                        def _sa(a_i=ai):
                            if a_i == 0:
                                b.wait(*ga, comment=f"{tag} ga ready")
                            b.emit(O.ds_write(lds_a_next + wr_a_wave, ga[a_i], offset=a_i * 1024))
                            if has_next2 and a_i == a_loads - 1:
                                for r_i in range(a_loads):
                                    issue_a_into(ga[r_i], r_i)

                        a_thunks.append(_sa)

                side_0 = (
                    make_ds_read_b_thunks(lds_b_curr, fb_odd, 1)
                    + make_ds_read_a_thunks(lds_a_curr, fa1, 1)
                    + a_thunks
                )
                _run_interleaved(mfmas_0[2 * NTILES :], side_0)

                b.wait(*fb_odd, comment=f"{tag} k1 fb_odd")
                mfmas_1 = make_mfma_thunks(fa0, 1, fb_odd)
                b_thunks = []
                if has_next:
                    for pi in range(4):

                        def _sb(p_i=pi):
                            if p_i == 0:
                                b.wait(*gb, comment=f"{tag} gb ready")
                            pack_and_write_b_col(lds_b_next, gb, tb[p_i], p_i)
                            if has_next2 and p_i == 3:
                                issue_b_all_into(gb)

                        b_thunks.append(_sb)
                side_1 = make_ds_read_b_thunks(lds_b_curr, fb_even, 2) + b_thunks
                _run_interleaved(mfmas_1, side_1)

                b.wait(*fa1, *fb_even, comment=f"{tag} k2 ready")
                mfmas_2 = make_mfma_thunks(fa1, 0, fb_even)
                head_2 = min(4, len(mfmas_2))
                _run_interleaved(mfmas_2[:head_2], make_ds_read_b_thunks(lds_b_curr, fb_odd, 3))
                for fn in mfmas_2[head_2:]:
                    fn()

                b.wait(*fb_odd, comment=f"{tag} k3 fb_odd")
                mfmas_3 = make_mfma_thunks(fa1, 1, fb_odd)
                if not has_next:
                    for fn in mfmas_3:
                        fn()
                    return

                head_3 = min(4, len(mfmas_3) // 3)
                for fn in mfmas_3[:head_3]:
                    fn()
                b.wait(lds_a_next, lds_b_next, comment=f"{tag} next AB lds ready")
                b.barrier(f"{tag} sync")
                rem_3 = mfmas_3[head_3:]
                next_k0_reads = make_ds_read_b_thunks(
                    lds_b_next, fb_even, 0
                ) + make_ds_read_a_thunks(lds_a_next, fa0, 0)
                span_ds = min(len(rem_3), max(len(next_k0_reads), len(rem_3) // 2))
                _run_interleaved(rem_3[:span_ds], next_k0_reads)
                for fn in rem_3[span_ds:]:
                    fn()

            if n_pairs_int > 0:
                trips = S.u32(n_pairs_int, name="trips")
                for _ in b.loop(trips, name="k_mainloop"):
                    run_lds_ab_stage(
                        lds_a0,
                        lds_b0,
                        lds_a1,
                        lds_b1,
                        has_next=True,
                        has_next2=True,
                        tag="ping",
                    )
                    run_lds_ab_stage(
                        lds_a1,
                        lds_b1,
                        lds_a0,
                        lds_b0,
                        has_next=True,
                        has_next2=True,
                        tag="pong",
                    )

            run_lds_ab_stage(
                lds_a0, lds_b0, lds_a1, lds_b1, has_next=True, has_next2=False, tag="penult"
            )
            run_lds_ab_stage(
                lds_a1, lds_b1, None, None, has_next=False, has_next2=False, tag="final"
            )
            return accs

        if SK_GRID > 0:
            # --- TWO-PHASE HYBRID PERSISTENT STREAM-K (DP PREFIX + RIGHT-TO-LEFT TAIL) ---
            wgid = k.wgid
            xcd = S.u32(wgid & (XCDS - 1), name="xcd")
            within = S.u32(wgid >> int(math.log2(XCDS)), name="within")
            sk_id = S.u32(xcd * per_xcd_g + within, name="sk_id")

            if dp_rounds > 0:
                dp_r = S.u32(0, name="dp_r")
                dp_pid_cur = S.u32(sk_id, name="dp_pid_cur")
            if sk_tiles > 0:
                if rem_r > 0:
                    s_rem_r = S.u32(rem_r, name="s_rem_r")
                    extra = S.u32(name="extra")
                    b.emit(O.op("s_min_u32", extra, sk_id, s_rem_r))
                    u_start = S.u32(sk_id * base_q + extra, name="u_start")
                    u_len = S.u32(base_q, name="u_len")
                    with b.when(sk_id < rem_r, name="sk_has_rem"):
                        b.emit(O.op("s_add_u32", u_len, u_len, 1))
                    u_hi = S.u32(u_start + u_len, name="u_hi")
                else:
                    u_start = S.u32(sk_id * base_q, name="u_start")
                    u_hi = S.u32(u_start + base_q, name="u_hi")

            all_done = S.u32(0, name="all_done")
            for _ in b.loop(until=(all_done != 0), name="sk_tile_loop"):
                pid = S.u32(name="pid")
                u_in_tile = S.u32(name="u_in_tile")
                n_pairs = S.u32(name="n_pairs")
                is_pstart = S.u32(name="is_pstart")
                is_pend = S.u32(name="is_pend")

                def emit_rtl_sk_slice(
                    _pid=pid,
                    _uit=u_in_tile,
                    _np=n_pairs,
                    _ps=is_pstart,
                    _pe=is_pend,
                ):
                    last_u = S.u32(u_hi - 1, name="last_u")
                    rel_pid = S.u32(last_u >> log_u_tile, name="rel_pid")
                    b.emit(O.op("s_add_u32", _pid, rel_pid, dp_tiles))
                    tile_u_start = S.u32(rel_pid << log_u_tile, name="tile_u_start")
                    tile_u_end = S.u32((rel_pid + 1) << log_u_tile, name="tile_u_end")
                    u_lo = S.u32(name="u_lo")
                    b.emit(O.op("s_max_u32", u_lo, u_start, tile_u_start))
                    b.emit(O.op("s_sub_u32", _uit, u_lo, tile_u_start))
                    u_count = S.u32(u_hi - u_lo, name="u_count")
                    b.emit(O.op("s_sub_u32", _np, u_count, 1))
                    b.emit(O.op("s_mov_b32", _ps, _uit))
                    b.emit(O.op("s_sub_u32", _pe, tile_u_end, u_hi))
                    b.emit(O.op("s_mov_b32", u_hi, u_lo))
                    with b.when(u_hi <= u_start, name="sk_tail_done"):
                        b.emit(O.op("s_mov_b32", all_done, 1))

                if dp_rounds > 0 and sk_tiles > 0:
                    with b.when(dp_r < dp_rounds, name="sk_dp_phase"):
                        b.emit(O.op("s_mov_b32", pid, dp_pid_cur))
                        b.emit(O.op("s_add_u32", dp_pid_cur, dp_pid_cur, SK_GRID))
                        b.emit(O.op("s_mov_b32", u_in_tile, 0))
                        b.emit(O.op("s_mov_b32", n_pairs, u_tile - 1))
                        b.emit(O.op("s_mov_b32", is_pstart, 0))
                        b.emit(O.op("s_mov_b32", is_pend, 0))
                        b.emit(O.op("s_add_u32", dp_r, dp_r, 1))
                        with (
                            b.when(dp_r >= dp_rounds, name="sk_dp_last"),
                            b.when(u_hi <= u_start, name="sk_no_tail"),
                        ):
                            b.emit(O.op("s_mov_b32", all_done, 1))
                    with b.otherwise():
                        emit_rtl_sk_slice()
                elif dp_rounds > 0:
                    b.emit(O.op("s_mov_b32", pid, dp_pid_cur))
                    b.emit(O.op("s_add_u32", dp_pid_cur, dp_pid_cur, SK_GRID))
                    b.emit(O.op("s_mov_b32", u_in_tile, 0))
                    b.emit(O.op("s_mov_b32", n_pairs, u_tile - 1))
                    b.emit(O.op("s_mov_b32", is_pstart, 0))
                    b.emit(O.op("s_mov_b32", is_pend, 0))
                    b.emit(O.op("s_add_u32", dp_r, dp_r, 1))
                    with b.when(dp_r >= dp_rounds, name="sk_dp_only_done"):
                        b.emit(O.op("s_mov_b32", all_done, 1))
                else:
                    emit_rtl_sk_slice()

                tile_m, tile_n = map_pid_to_tile(pid)
                soff_a = S.u32(
                    (tile_m * BM + wave * a_wave_rows) * stride_a + u_in_tile * 256,
                    name="soff_a",
                )
                soff_b = S.u32(
                    (u_in_tile * 128) * stride_b + tile_n * b_row_bytes + wave_n * (WN * 2),
                    name="soff_b",
                )

                accs = emit_dtv_tile_compute(soff_a, soff_b, n_pairs)
                b.wait(lds_a0, lds_a1, comment="sk lds drain")
                b.barrier("sk tile sync")

                ws_voff = V.u32(lane << 4, name="ws_voff")
                zero_voff = V.u32(0, name="zero_voff")
                v_one = V.u32(1, name="v_one")
                v_zero = V.u32(0, name="v_zero")
                voff_c_r = make_voff_c_r()

                # 1) Acquire peer partial tile (`sk_id - 1`) if `is_pstart != 0`:
                with b.when(is_pstart != 0, name="sk_acquire"):
                    prev_flag_soff = S.u32((sk_id - 1) * 4, name="prev_flag_soff")
                    with b.waves([0]):
                        s_flag = S.u32(0, name="s_flag")
                        v_flag = V.u32(name="v_flag")
                        for _ in b.loop(until=(s_flag == 1), name="spin_peer"):
                            b.emit(
                                O.buffer_load(
                                    v_flag,
                                    zero_voff,
                                    rsrc_flags,
                                    prev_flag_soff,
                                    sc0=True,
                                    sc1=True,
                                    nt=True,
                                )
                            )
                            b.wait(v_flag, comment="flag loaded")
                            b.emit(O.op("v_readfirstlane_b32", s_flag, v_flag))
                            with b.when(s_flag == 0, name="spin_pause"):
                                b.emit(O.op("s_sleep", 1))
                        # Self-clean `flags[sk_id - 1] = 0` for subsequent launches!
                        with b.lanes(lane == 0):
                            b.emit(
                                O.buffer_store(
                                    v_zero,
                                    zero_voff,
                                    rsrc_flags,
                                    prev_flag_soff,
                                    sc0=True,
                                    sc1=True,
                                    nt=True,
                                )
                            )
                        b.wait(VM, comment="flag cleared")
                    b.barrier("sk acquire sync")

                # 2) Epilogue: accumulate `ws[sk_id - 1]` if needed, then write `ws` or `C`:
                rbias = V.u32(0x7FFF, name="rbias")
                v_sel_hi = V.u32(0x0706_0302, name="v_sel_hi")
                lsb0 = V.u32(name="lsb0")
                lsb1 = V.u32(name="lsb1")
                rnd0 = V.u32(name="rnd0")
                rnd1 = V.u32(name="rnd1")
                out_vec = (
                    V.u32(name="out_vec") if out_words == 1 else V.u32(n=out_words, name="out_vec")
                )
                ws_step = min(4, NTILES)
                ws_tmps = [V.u32(n=4, name=f"ws_tmp{j}") for j in range(ws_step)]

                soff_c_wave = S.u32(
                    (tile_m * BM + wave_m * WM) * stride_c + (tile_n * BN + wave_n * WN) * 2,
                    name="soff_c_wave",
                )
                soff_ws_prev = S.u32(
                    (sk_id - 1) * tile_f32_bytes + wave * wave_f32_bytes,
                    name="soff_ws_prev",
                )
                soff_ws_self = S.u32(
                    sk_id * tile_f32_bytes + wave * wave_f32_bytes,
                    name="soff_ws_self",
                )

                for mt in range(MTILES):
                    soff_c_mt = S.u32(soff_c_wave + mt * 16 * stride_c, name=f"sc_mt{mt}")
                    vcs = [b.read_acc(accs[mt][nt], name=f"vc_{mt}_{nt}") for nt in range(NTILES)]

                    with b.when(is_pstart != 0, name=f"sk_add_{mt}"):
                        for blk in range(NTILES // ws_step):
                            for j in range(ws_step):
                                b.emit(
                                    O.buffer_load(
                                        ws_tmps[j],
                                        ws_voff,
                                        rsrc_ws,
                                        soff_ws_prev,
                                        offset=j * 1024,
                                        sc0=True,
                                        sc1=True,
                                    )
                                )
                            for j in range(ws_step):
                                nt_idx = ws_step * blk + j
                                b.wait(ws_tmps[j], comment=f"ws chunk {j}")
                                for r in range(4):
                                    b.emit(
                                        O.op(
                                            "v_add_f32",
                                            vcs[nt_idx][r],
                                            vcs[nt_idx][r],
                                            ws_tmps[j][r],
                                        )
                                    )
                            b.emit(O.op("s_add_u32", soff_ws_prev, soff_ws_prev, ws_step * 1024))

                    with b.when(is_pend != 0, name=f"sk_st_ws_{mt}"):
                        for blk in range(NTILES // ws_step):
                            for j in range(ws_step):
                                nt_idx = ws_step * blk + j
                                b.emit(
                                    O.buffer_store(
                                        vcs[nt_idx],
                                        ws_voff,
                                        rsrc_ws,
                                        soff_ws_self,
                                        offset=j * 1024,
                                        sc0=True,
                                        sc1=True,
                                    )
                                )
                            b.emit(O.op("s_add_u32", soff_ws_self, soff_ws_self, ws_step * 1024))
                    with b.otherwise():
                        for r in range(4):
                            for w_i in range(out_words):
                                dst_w = out_vec if out_words == 1 else out_vec[w_i]
                                b.emit(O.op("v_bfe_u32", lsb0, vcs[2 * w_i][r], 16, 1))
                                b.emit(O.op("v_add3_u32", rnd0, vcs[2 * w_i][r], rbias, lsb0))
                                b.emit(O.op("v_bfe_u32", lsb1, vcs[2 * w_i + 1][r], 16, 1))
                                b.emit(O.op("v_add3_u32", rnd1, vcs[2 * w_i + 1][r], rbias, lsb1))
                                b.emit(O.op("v_perm_b32", dst_w, rnd1, rnd0, v_sel_hi))
                            b.emit(
                                O.buffer_store(
                                    out_vec, voff_c_r[r], rsrc_c, soff_c_mt, sc0=GLC, nt=NT_C
                                )
                            )

                # 3) Release partial tile to `sk_id + 1` if `is_pend != 0`:
                with b.when(is_pend != 0, name="sk_release"):
                    b.wait(VM, comment="ws stores landed")
                    b.barrier("sk rel sync")
                    self_flag_soff = S.u32(sk_id * 4, name="self_flag_soff")
                    with b.waves([0]):
                        with b.lanes(lane == 0):
                            b.emit(
                                O.buffer_store(
                                    v_one,
                                    zero_voff,
                                    rsrc_flags,
                                    self_flag_soff,
                                    sc0=True,
                                    sc1=True,
                                    nt=True,
                                )
                            )
                        b.wait(VM, comment="flag set")
        elif SPLIT_K > 1:
            # --- SAME-XCD PARALLEL SPLIT-K (`SPLIT_K in {2, 4}`) ---
            wgid = k.wgid
            log_sk = int(math.log2(SPLIT_K))
            k_chunk = K // SPLIT_K
            if XCD_REMAP and num_tiles >= XCDS and num_tiles % XCDS == 0:
                per_xcd = num_tiles // XCDS
                xcd = S.u32(wgid & (XCDS - 1), name="xcd")
                within = S.u32(wgid >> int(math.log2(XCDS)), name="within")
                sk_slice = S.u32(within & (SPLIT_K - 1), name="sk_slice")
                local_t = S.u32(within >> log_sk, name="local_t")
                pid = S.u32(xcd * per_xcd + local_t, name="pid")
            else:
                sk_slice = S.u32(wgid & (SPLIT_K - 1), name="sk_slice")
                pid = S.u32(wgid >> log_sk, name="pid")

            tile_m, tile_n = map_pid_to_tile(pid)
            soff_a = S.u32(
                (tile_m * BM + wave * a_wave_rows) * stride_a + sk_slice * (k_chunk * 2),
                name="soff_a",
            )
            soff_b = S.u32(
                (sk_slice * k_chunk) * stride_b + tile_n * b_row_bytes + wave_n * (WN * 2),
                name="soff_b",
            )
            accs = emit_dtv_tile_compute(soff_a, soff_b, (k_chunk // 128) - 1)

            ws_voff = V.u32(lane << 4, name="ws_voff")
            zero_voff = V.u32(0, name="zero_voff")
            v_one = V.u32(1, name="v_one")
            v_zero = V.u32(0, name="v_zero")
            ws_step = min(4, NTILES)

            with b.when(sk_slice != 0, name="spk_producer"):
                slot = S.u32(pid * (SPLIT_K - 1) + (sk_slice - 1), name="spk_slot")
                soff_ws = S.u32(slot * tile_f32_bytes + wave * wave_f32_bytes, name="soff_ws")
                for mt in range(MTILES):
                    vcs = [b.read_acc(accs[mt][nt], name=f"vcp_{mt}_{nt}") for nt in range(NTILES)]
                    for blk in range(NTILES // ws_step):
                        for j in range(ws_step):
                            b.emit(
                                O.buffer_store(
                                    vcs[ws_step * blk + j],
                                    ws_voff,
                                    rsrc_ws,
                                    soff_ws,
                                    offset=j * 1024,
                                    sc0=True,
                                    sc1=True,
                                )
                            )
                        b.emit(O.op("s_add_u32", soff_ws, soff_ws, ws_step * 1024))
                b.wait(VM, comment="spk ws landed")
                b.barrier("spk rel sync")
                flag_soff = S.u32(slot * 4, name="spk_flag_soff")
                with b.waves([0]):
                    with b.lanes(lane == 0):
                        b.emit(
                            O.buffer_store(
                                v_one,
                                zero_voff,
                                rsrc_flags,
                                flag_soff,
                                sc0=True,
                                sc1=True,
                                nt=True,
                            )
                        )
                    b.wait(VM, comment="spk flag set")
            with b.otherwise():
                base_slot = S.u32(pid * (SPLIT_K - 1), name="spk_base_slot")
                with b.waves([0]):
                    for peer_i in range(SPLIT_K - 1):
                        peer_f_soff = S.u32((base_slot + peer_i) * 4, name=f"pf_soff{peer_i}")
                        s_flag = S.u32(0, name=f"spf_{peer_i}")
                        v_flag = V.u32(name=f"vpf_{peer_i}")
                        for _ in b.loop(until=(s_flag == 1), name=f"spk_spin_{peer_i}"):
                            b.emit(
                                O.buffer_load(
                                    v_flag,
                                    zero_voff,
                                    rsrc_flags,
                                    peer_f_soff,
                                    sc0=True,
                                    sc1=True,
                                    nt=True,
                                )
                            )
                            b.wait(v_flag, comment="spk flag")
                            b.emit(O.op("v_readfirstlane_b32", s_flag, v_flag))
                            with b.when(s_flag == 0, name=f"spk_pause_{peer_i}"):
                                b.emit(O.op("s_sleep", 1))
                        with b.lanes(lane == 0):
                            b.emit(
                                O.buffer_store(
                                    v_zero,
                                    zero_voff,
                                    rsrc_flags,
                                    peer_f_soff,
                                    sc0=True,
                                    sc1=True,
                                    nt=True,
                                )
                            )
                    b.wait(VM, comment="spk flags cleared")
                b.barrier("spk acq sync")

                rbias = V.u32(0x7FFF, name="rbias")
                v_sel_hi = V.u32(0x0706_0302, name="v_sel_hi")
                lsb0 = V.u32(name="lsb0")
                lsb1 = V.u32(name="lsb1")
                rnd0 = V.u32(name="rnd0")
                rnd1 = V.u32(name="rnd1")
                out_vec = (
                    V.u32(name="out_vec") if out_words == 1 else V.u32(n=out_words, name="out_vec")
                )
                voff_c_r = make_voff_c_r()
                ws_tmps = [V.u32(n=4, name=f"spk_wt{j}") for j in range(NTILES)]
                soff_c_wave = S.u32(
                    (tile_m * BM + wave_m * WM) * stride_c + (tile_n * BN + wave_n * WN) * 2,
                    name="soff_c_wave",
                )
                soff_ws_peers = [
                    S.u32(
                        (base_slot + peer_i) * tile_f32_bytes + wave * wave_f32_bytes,
                        name=f"sws_p{peer_i}",
                    )
                    for peer_i in range(SPLIT_K - 1)
                ]
                # Accumulate all peers into `accs[mt][nt]` first, then issue `C` stores cleanly:
                for mt in range(MTILES):
                    vcs = [b.read_acc(accs[mt][nt], name=f"vcc_{mt}_{nt}") for nt in range(NTILES)]
                    for peer_i in range(SPLIT_K - 1):
                        for blk in range(NTILES // ws_step):
                            for j in range(ws_step):
                                nt_idx = ws_step * blk + j
                                b.emit(
                                    O.buffer_load(
                                        ws_tmps[nt_idx],
                                        ws_voff,
                                        rsrc_ws,
                                        soff_ws_peers[peer_i],
                                        offset=j * 1024,
                                        sc0=True,
                                        sc1=True,
                                    )
                                )
                            b.emit(
                                O.op(
                                    "s_add_u32",
                                    soff_ws_peers[peer_i],
                                    soff_ws_peers[peer_i],
                                    ws_step * 1024,
                                )
                            )
                        for nt_idx in range(NTILES):
                            b.wait(ws_tmps[nt_idx], comment=f"spk wt {nt_idx}")
                            for r in range(4):
                                b.emit(
                                    O.op(
                                        "v_add_f32",
                                        vcs[nt_idx][r],
                                        vcs[nt_idx][r],
                                        ws_tmps[nt_idx][r],
                                    )
                                )
                    for nt_idx in range(NTILES):
                        b.write_acc(vcs[nt_idx], dst=accs[mt][nt_idx])
                for mt in range(MTILES):
                    soff_c_mt = S.u32(soff_c_wave + mt * 16 * stride_c, name=f"sc_mt{mt}")
                    vcs = [b.read_acc(accs[mt][nt], name=f"vcf_{mt}_{nt}") for nt in range(NTILES)]
                    for r in range(4):
                        for w_i in range(out_words):
                            dst_w = out_vec if out_words == 1 else out_vec[w_i]
                            b.emit(O.op("v_bfe_u32", lsb0, vcs[2 * w_i][r], 16, 1))
                            b.emit(O.op("v_add3_u32", rnd0, vcs[2 * w_i][r], rbias, lsb0))
                            b.emit(O.op("v_bfe_u32", lsb1, vcs[2 * w_i + 1][r], 16, 1))
                            b.emit(O.op("v_add3_u32", rnd1, vcs[2 * w_i + 1][r], rbias, lsb1))
                            b.emit(O.op("v_perm_b32", dst_w, rnd1, rnd0, v_sel_hi))
                        b.emit(
                            O.buffer_store(
                                out_vec, voff_c_r[r], rsrc_c, soff_c_mt, sc0=GLC, nt=NT_C
                            )
                        )
        else:
            # --- STANDARD DATA-PARALLEL MODE (`SK_GRID == 0, SPLIT_K == 1`) ---
            wgid = k.wgid
            xcc_group = 38 * XCDS
            if XCD_REMAP and num_tiles >= XCDS and num_tiles % XCDS == 0:
                log_xcds = int(math.log2(XCDS))
                if num_tiles <= xcc_group:
                    per_xcd = num_tiles // XCDS
                    xcd = S.u32(wgid & (XCDS - 1), name="xcd")
                    within = S.u32(wgid >> log_xcds, name="within")
                    pid = S.u32(xcd * per_xcd + within, name="pid")
                else:
                    full_waves = num_tiles // xcc_group
                    full_wgids = full_waves * xcc_group
                    rem_wave = num_tiles - full_wgids
                    if rem_wave == 0:
                        wq, wr = _const_udivmod(b, S, wgid, xcc_group, num_tiles, "xccg")
                        xcd = S.u32(wr & (XCDS - 1), name="xcd")
                        within = S.u32(wr >> log_xcds, name="within")
                        pid = S.u32(wq * xcc_group + xcd * 38 + within, name="pid")
                    else:
                        pid = S.u32(name="pid")
                        with b.when(wgid < full_wgids, name="xccg_full"):
                            wq, wr = _const_udivmod(b, S, wgid, xcc_group, full_wgids, "xccg")
                            xcd_f = S.u32(wr & (XCDS - 1), name="xcd_f")
                            win_f = S.u32(wr >> log_xcds, name="win_f")
                            pid_f = S.u32(wq * xcc_group + xcd_f * 38 + win_f, name="pid_f")
                            b.emit(O.op("s_mov_b32", pid, pid_f))
                        with b.otherwise():
                            wr_t = S.u32(wgid - full_wgids, name="wr_t")
                            xcd_t = S.u32(wr_t & (XCDS - 1), name="xcd_t")
                            win_t = S.u32(wr_t >> log_xcds, name="win_t")
                            pid_t = S.u32(
                                full_wgids + xcd_t * (rem_wave // XCDS) + win_t, name="pid_t"
                            )
                            b.emit(O.op("s_mov_b32", pid, pid_t))
            else:
                pid = S.u32(wgid, name="pid")

            tile_m, tile_n = map_pid_to_tile(pid)
            soff_a = S.u32((tile_m * BM + wave * a_wave_rows) * stride_a, name="soff_a")

            assert K % 128 == 0, "even BK=64 pairs"
            if DTV_B:
                soff_b = S.u32(tile_n * b_row_bytes + wave_n * (WN * 2), name="soff_b")
                accs = emit_dtv_tile_compute(soff_a, soff_b, (K // 128) - 1)
            else:
                w_k_base = S.u32(((wave >> 1) * 32) + ((wave & 1) * 4), name="w_k_base")
                soff_b = S.u32(w_k_base * stride_b + tile_n * b_row_bytes, name="soff_b")
                accs = emit_lds_ab_tile_compute(soff_a, soff_b, (K // 128) - 1)

            rbias = V.u32(0x7FFF, name="rbias")
            v_sel_hi = V.u32(0x0706_0302, name="v_sel_hi")
            lsb0 = V.u32(name="lsb0")
            lsb1 = V.u32(name="lsb1")
            rnd0 = V.u32(name="rnd0")
            rnd1 = V.u32(name="rnd1")
            out_vec = (
                V.u32(name="out_vec") if out_words == 1 else V.u32(n=out_words, name="out_vec")
            )
            voff_c_r = make_voff_c_r()
            soff_c_wave = S.u32(
                (tile_m * BM + wave_m * WM) * stride_c + (tile_n * BN + wave_n * WN) * 2,
                name="soff_c_wave",
            )

            def emit_c_mt_stores(mt_idx: int):
                soff_c_mt = S.u32(soff_c_wave + mt_idx * 16 * stride_c, name=f"sc_mt{mt_idx}")
                vcs = [
                    b.read_acc(accs[mt_idx][nt], name=f"vc_{mt_idx}_{nt}") for nt in range(NTILES)
                ]
                for r in range(4):
                    for w_i in range(out_words):
                        dst_w = out_vec if out_words == 1 else out_vec[w_i]
                        b.emit(O.op("v_bfe_u32", lsb0, vcs[2 * w_i][r], 16, 1))
                        b.emit(O.op("v_add3_u32", rnd0, vcs[2 * w_i][r], rbias, lsb0))
                        b.emit(O.op("v_bfe_u32", lsb1, vcs[2 * w_i + 1][r], 16, 1))
                        b.emit(O.op("v_add3_u32", rnd1, vcs[2 * w_i + 1][r], rbias, lsb1))
                        b.emit(O.op("v_perm_b32", dst_w, rnd1, rnd0, v_sel_hi))
                    b.emit(
                        O.buffer_store(out_vec, voff_c_r[r], rsrc_c, soff_c_mt, sc0=GLC, nt=NT_C)
                    )

            for mt in range(m_tail_valid_mt):
                emit_c_mt_stores(mt)
            if m_tail_valid_mt < MTILES:
                with b.when(tile_m < grid_m - 1, name="c_mt_interior"):
                    for mt in range(m_tail_valid_mt, MTILES):
                        emit_c_mt_stores(mt)

    if SK_GRID > 0:
        sk_tag = f"sk{SK_GRID}"
    elif SPLIT_K > 1:
        sk_tag = f"spk{SPLIT_K}"
    else:
        sk_tag = "dp"
    occ_tag = "_occ1" if FORCE_1WG_CU else ("_occ2" if FORCE_2WG_CU else "")
    dtv_tag = "" if DTV_B else "_ldsb"
    glc_tag = "glc1" if GLC else ("nt1" if NT_C else "glc0")
    name = (
        f"gemm_bf16_{M}x{N}x{K}_t{BM}x{BN}x64_w{WM_WAVES}x{WN_WAVES}"
        f"_g{eff_group_m}_{sk_tag}{occ_tag}{dtv_tag}_{glc_tag}"
    )
    k_args = (
        Args(a=ptr, b=ptr, c=ptr, ws=ptr, flags=ptr) if ws_slots > 0 else Args(a=ptr, b=ptr, c=ptr)
    )
    m_grid = (SK_GRID,) if SK_GRID > 0 else (num_tiles * SPLIT_K,)
    return KernelDef(
        name,
        k_args,
        body,
        wgsize=WGSIZE,
        max_grid=m_grid,
    )

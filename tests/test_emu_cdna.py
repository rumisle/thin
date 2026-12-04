"""gfx950 (CDNA 4) forms of LLVM-compiled kernels through thin's reader and emulator.

LLVM's f32 division, scratch, d16_hi stores, apertures, numeric labels and the
ALU golden cases' reference model."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

LOAD2 = """\
\ts_load_dwordx4 s[4:7], s[0:1], 0x0
\ts_load_dwordx2 s[8:9], s[0:1], 0x10
\tv_lshlrev_b32_e32 v20, 2, v0
\ts_waitcnt lgkmcnt(0)
\tglobal_load_dword v18, v20, s[4:5]
\tglobal_load_dword v19, v20, s[6:7]
\ts_waitcnt vmcnt(0)
"""

# LLVM's expansion of an f32 division x / y with IEEE denormals: what
# `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx950` (LLVM 22) gives for
# `fdiv float %x, %y`, with x in v18, y in v19 and the quotient in v0.
FDIV = """\
\tv_div_scale_f32 v2, s[2:3], v19, v19, v18
\tv_rcp_f32_e32 v3, v2
\ts_nop 0
\tv_fma_f32 v4, -v2, v3, 1.0
\tv_fmac_f32_e32 v3, v4, v3
\tv_div_scale_f32 v4, vcc, v18, v19, v18
\tv_mul_f32_e32 v5, v4, v3
\tv_fma_f32 v6, -v2, v5, v4
\tv_fmac_f32_e32 v5, v6, v3
\tv_fma_f32 v2, -v2, v5, v4
\tv_div_fmas_f32 v2, v2, v3, v5
\tv_div_fixup_f32 v0, v2, v19, v18
\tglobal_store_dword v20, v0, s[8:9]
\ts_endpgm
"""


def _run(text, ins, nv=32, lds=0, waves=1, private=None, strict=False):
    """Runs `text` on gfx950: `ins` are u32 arrays given as buffers whose
    addresses fill the kernel arguments in order; returns the buffers."""
    from thin.emu import Memory, load_kernel
    from thin.target import targeting

    if private is not None:
        text += (
            "\t.section .rodata\n\t.amdhsa_kernel k\n"
            f"\t\t.amdhsa_private_segment_fixed_size {private}\n"
            "\t\t.amdhsa_user_sgpr_count 2\n\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1\n"
            "\t\t.amdhsa_system_sgpr_workgroup_id_x 1\n\t.end_amdhsa_kernel\n"
        )
    with targeting("gfx950"):
        m = Memory()
        bufs = []
        for a in ins:
            b = m.alloc(f"b{len(bufs)}", max(4 * len(a), 16))
            b.write(0, np.asarray(a, dtype=np.uint32).tobytes())
            bufs.append(b)
        k = m.alloc("k", max(8 * len(bufs), 16), tagged=False)
        k.write(0, np.array([b.base for b in bufs], dtype=np.uint64).tobytes())
        mach = load_kernel(text, nv, 0, lds, m).configure(lds_strict_ww=strict)
        ws = mach.run_wg(k.base, (0, 0, 0), waves)
        got = [
            np.frombuffer(b.data, dtype=np.uint32)[: len(a)] for b, a in zip(bufs, ins, strict=True)
        ]
        return got, ws


def _f32(xs):
    return np.asarray(xs, dtype=np.float32).view(np.uint32)


EXPONENTS = [0, 1, 2, 20, 23, 24, 25, 100, 126, 127, 128, 150, 200, 229, 250, 253, 254, 255]


@pytest.mark.parametrize("seed", range(6))
def test_llvms_f32_division_is_the_ieee_quotient(seed):
    """div_scale / div_fmas / div_fixup, as read in ext.rs, make the macro exact.

    Random bits, exponents pushed to the edges (denormals, near overflow,
    infinities and NaNs) and the specials.
    """
    rng = np.random.default_rng(seed)
    x, y = (rng.integers(0, 2**32, 64, dtype=np.uint64).astype(np.uint32) for _ in "xy")
    if seed % 2:
        for v in (x, y):
            v &= 0x807FFFFF
            v |= rng.choice(EXPONENTS, 64).astype(np.uint32) << 23
    if seed == 0:
        sp = _f32(
            [
                0.0,
                -0.0,
                np.inf,
                -np.inf,
                np.nan,
                1e-45,
                -1e-45,
                1.17549435e-38,
                3.4028235e38,
                1.0,
                -3.0,
            ]
        )
        x[: len(sp) ** 2 // 2] = np.repeat(sp, len(sp))[: len(sp) ** 2 // 2]
        y[: len(sp) ** 2 // 2] = np.tile(sp, len(sp))[: len(sp) ** 2 // 2]
    out, _ = _run(LOAD2 + FDIV, [x, y, np.zeros(64, np.uint32)])
    with np.errstate(all="ignore"):
        q = x.view(np.float32) / y.view(np.float32)
    got = out[2]
    nan = np.isnan(q)
    bad = [
        (hex(a), hex(b), hex(g), hex(w))
        for a, b, g, w in zip(x, y, got, q.view(np.uint32), strict=False)
        if g != w
    ]
    bad = [t for t, n in zip(bad, nan[got != q.view(np.uint32)], strict=False) if not n]
    assert not bad, bad[:5]
    assert np.all(np.isnan(got[nan].view(np.float32)))


SCRATCH = """\
\tv_lshlrev_b32_e32 v1, 3, v0
\tscratch_store_dword off, v0, off offset:4
\tscratch_store_dword v2, v1, off
\ts_waitcnt vmcnt(0)
\tscratch_load_dword v3, off, off offset:4
\tscratch_load_dword v4, v2, off
\ts_waitcnt vmcnt(0)
\tv_add_u32_e32 v5, v3, v4
\ts_load_dwordx2 s[4:5], s[0:1], 0x0
\tv_lshlrev_b32_e32 v6, 2, v0
\ts_waitcnt lgkmcnt(0)
\tglobal_store_dword v6, v5, s[4:5]
\ts_endpgm
"""


def test_scratch_is_private_to_each_lane():
    text = "k:\n\tv_mov_b32_e32 v2, 8\n" + SCRATCH
    out, _ = _run(text, [np.zeros(64, np.uint32)], private=16)
    assert list(out[0]) == [9 * i for i in range(64)]


def test_scratch_past_the_private_segment_is_a_fault():
    from thin.emu import EmuError

    text = "k:\n\tv_mov_b32_e32 v2, 16\n" + SCRATCH
    with pytest.raises(EmuError, match="past its 16-byte private segment"):
        _run(text, [np.zeros(64, np.uint32)], private=16)
    with pytest.raises(EmuError, match="no private segment"):
        _run("k:\n\tv_mov_b32_e32 v2, 8\n" + SCRATCH, [np.zeros(64, np.uint32)], private=0)


def test_a_scratch_load_lands_at_its_wait():
    from thin.emu import RegisterInFlight

    text = (
        "k:\n\tscratch_store_dword off, v0, off\n\tscratch_load_dword v3, off, off\n"
        "\tv_mov_b32_e32 v4, v3\n\ts_endpgm\n"
    )
    with pytest.raises(RegisterInFlight):
        _run(text, [], private=4)


def test_d16_hi_stores_take_the_high_half():
    text = """\
\ts_load_dwordx2 s[4:5], s[0:1], 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\tv_lshlrev_b32_e32 v2, 16, v0
\tv_or_b32_e32 v2, 0xab, v2
\tds_write_b16_d16_hi v1, v2 offset:2
\tds_write_b16 v1, v2
\ts_waitcnt lgkmcnt(0)
\tds_read_b32 v3, v1
\ts_waitcnt lgkmcnt(0)
\ts_waitcnt lgkmcnt(0)
\tv_lshlrev_b32_e32 v4, 3, v0
\ts_waitcnt lgkmcnt(0)
\tglobal_store_dword v4, v3, s[4:5]
\tglobal_store_short_d16_hi v4, v2, s[4:5] offset:4
\tglobal_store_byte_d16_hi v4, v2, s[4:5] offset:6
\ts_endpgm
"""
    zeros = np.full(128, 0xEEEEEEEE, np.uint32)
    out, _ = _run(text, [zeros], lds=256)
    got = out[0]
    i = np.arange(64, dtype=np.uint32)
    assert np.array_equal(got[0::2], (i << 16) | 0xAB)
    assert np.array_equal(got[1::2], 0xEE000000 | (i & 0xFF) << 16 | i)


def test_src_shared_base_reads_the_aperture():
    text = """\
\ts_mov_b64 s[6:7], src_shared_base
\ts_load_dwordx2 s[4:5], s[0:1], 0x0
\tv_mov_b32_e32 v1, s7
\tv_lshlrev_b32_e32 v2, 2, v0
\ts_waitcnt lgkmcnt(0)
\tglobal_store_dword v2, v1, s[4:5]
\ts_endpgm
"""
    out, _ = _run(text, [np.zeros(64, np.uint32)])
    assert set(out[0]) == {0x10000}


def test_numeric_local_labels():
    text = """\
\ts_mov_b32 s3, 0
\ts_cmp_eq_u32 s3, 0
\ts_cbranch_scc1 1f
\ts_mov_b32 s3, 5
1:
\ts_add_u32 s3, s3, 1
\ts_cmp_lt_u32 s3, 3
\ts_cbranch_scc1 1b
\ts_load_dwordx2 s[4:5], s[0:1], 0x0
\tv_mov_b32_e32 v1, s3
\tv_lshlrev_b32_e32 v2, 2, v0
\ts_waitcnt lgkmcnt(0)
\tglobal_store_dword v2, v1, s[4:5]
\ts_endpgm
"""
    out, _ = _run(text, [np.zeros(64, np.uint32)])
    assert set(out[0]) == {3}


def test_a_spaced_op_sel_list_reads():
    from thin.emu import read_program
    from thin.target import targeting

    with targeting("gfx950"):
        p = read_program("\tv_cvt_pk_fp8_f32 v1, v4, v2 op_sel:[0, 0, 1]\n")
    assert p.ins[0].mods["op_sel"] == [0, 0, 1]


def test_the_alu_golden_cases_match_the_reference_model():
    r = subprocess.run(
        [sys.executable, "-m", "tools.emu_cdna_reference", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def _cvt8(ovfl):
    """v_cvt_pk_{fp8,bf8}_f32 of (x, y) lane by lane, MODE.FP16_OVFL = ovfl; (fp8, bf8) words."""
    text = (
        LOAD2
        + "\ts_load_dwordx2 s[12:13], s[0:1], 0x18\n\ts_waitcnt lgkmcnt(0)\n"
        + f"\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), {ovfl}\n"
        + "\tv_cvt_pk_fp8_f32 v2, v18, v19\n\tv_cvt_pk_bf8_f32 v3, v18, v19\n"
        + "\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0\n"
        + "\tglobal_store_dword v20, v2, s[8:9]\n"
        + "\tglobal_store_dword v20, v3, s[12:13]\n\ts_endpgm\n"
    )
    inf, nan = np.float32("inf"), np.float32("nan")
    x = _f32([1000.0, inf, nan, 2.0] * 16)
    y = _f32([-1e6, -inf, 448.0, -57344.0] * 16)
    got, _ = _run(text, [x, y, np.zeros(64, np.uint32), np.zeros(64, np.uint32)])
    return got[2][:4] & 0xFFFF, got[3][:4] & 0xFFFF


def test_fp16_ovfl_clamps_conversions_to_fp8_and_bf8():
    """CDNA 4 ISA §7.3 FP16_OVFL rule: set, past-max values (and ±inf into
    e4m3) become ±max finite; NaN stays NaN; ±inf into e5m2 stays ±inf."""
    fp8, bf8 = _cvt8(1)
    #           x: 1000, inf, nan, 2     y: -1e6, -inf, 448, -57344
    assert [hex(v) for v in fp8] == ["0xfe7e", "0xfe7e", "0x7eff", "0xfe40"]
    assert [hex(v) for v in bf8] == ["0xfb64", "0xfc7c", "0x5ffe", "0xfb40"]
    fp8, bf8 = _cvt8(0)  # cleared: NaN (e4m3) / inf (e5m2) on overflow
    assert [hex(v) for v in fp8] == ["0xff7f", "0xff7f", "0x7eff", "0xff40"]
    assert [hex(v) for v in bf8] == ["0xfc64", "0xfc7c", "0x5ffe", "0xfb40"]


def test_fp16_ovfl_clamps_a_scaled_conversion_to_f16_but_keeps_a_true_infinity():
    """CDNA 4 ISA, MODE.FP16_OVFL: "an overflowed FP16 result is clamped to +/- MAX_FP16,
    regardless of round mode, while still preserving true INF values". bf8 57344 (0x7b)
    times the scale 2.0 overflows f16; bf8 inf (0x7c) is an infinity either way."""

    def run(ovfl):
        text = (
            LOAD2
            + f"\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), {ovfl}\n"
            + "\tv_cvt_scalef32_pk_f16_bf8 v2, v18, 2.0\n"
            + "\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0\n"
            + "\tglobal_store_dword v20, v2, s[8:9]\n\ts_endpgm\n"
        )
        x = np.full(64, 0xFC7C, np.uint32)  # bytes: 0x7c (inf), 0xfc (-inf)
        x[1::2] = 0xFB7B  # 57344, -57344
        got, _ = _run(text, [x, np.zeros(64, np.uint32), np.zeros(64, np.uint32)])
        return [hex(v) for v in got[2][:2]]

    assert run(1) == ["0xfc007c00", "0xfbff7bff"]
    assert run(0) == ["0xfc007c00", "0xfc007c00"]


def test_fp16_ovfl_clamps_f32_to_f16_conversions():
    """FP16_OVFL set: 1e6 converts to MAX_FP16 (0x7bff), inf stays inf; cleared: both inf."""

    def run(ovfl):
        text = (
            LOAD2
            + f"\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), {ovfl}\n"
            + "\tv_cvt_pk_f16_f32 v2, v18, v19\n"
            + "\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0\n"
            + "\tglobal_store_dword v20, v2, s[8:9]\n\ts_endpgm\n"
        )
        x = _f32([1e6] * 64)
        y = _f32([-np.inf] * 64)
        got, _ = _run(text, [x, y, np.zeros(64, np.uint32)])
        return hex(got[2][0])

    assert run(1) == "0xfc007bff"
    assert run(0) == "0xfc007c00"


def test_vcc_hi_is_the_high_half_of_the_wave64_mask():
    text = (
        "\ts_load_dwordx2 s[4:5], s[0:1], 0x0\n\tv_lshlrev_b32_e32 v1, 2, v0\n"
        "\ts_mov_b32 vcc_lo, 1\n\ts_mov_b32 vcc_hi, 2\n\tv_cndmask_b32_e32 v2, 5, 7, vcc\n"
        "\ts_mov_b32 s8, vcc_hi\n\tv_add_u32_e32 v2, s8, v2\n"
        "\ts_waitcnt lgkmcnt(0)\n\tglobal_store_dword v1, v2, s[4:5]\n\ts_endpgm\n"
    )
    got, _ = _run(text, [np.zeros(64, np.uint32)])
    want = np.full(64, 7, np.uint32)
    want[[0, 33]] = 9
    assert np.array_equal(got[0], want)


def test_an_lds_dma_lands_at_m0_plus_its_offset():
    """CDNA3/CDNA4 ISA: LDS_ADDR = LDSbase + M0 + inst_offset + lane * size, for
    global (`global_load_lds_*`) and buffer (`buffer_load_* ... lds`) DMAs alike:
    the immediate offset moves the LDS address as well as the memory address."""
    text = (
        LOAD2
        + "\ts_mov_b32 m0, 0x100\n\ts_nop 0\n"
        + "\tglobal_load_lds_dword v20, s[4:5] offset:16\n"
        + "\ts_mov_b32 s12, s6\n\ts_and_b32 s13, s7, 0xffff\n\ts_movk_i32 s14, 0x400\n"
        + "\ts_mov_b32 s15, 0x20000\n\ts_mov_b32 m0, 0x200\n\ts_nop 0\n"
        + "\tbuffer_load_dword v20, s[12:15], 0 offen offset:32 lds\n"
        + "\ts_waitcnt vmcnt(0)\n\ts_barrier\n"
        + "\tds_read_b32 v2, v20 offset:0x110\n\tds_read_b32 v3, v20 offset:0x220\n"
        + "\ts_waitcnt lgkmcnt(0)\n\tv_add_u32_e32 v2, v2, v3\n"
        + "\tglobal_store_dword v20, v2, s[8:9]\n\ts_endpgm\n"
    )
    x = np.arange(256, dtype=np.uint32) * 3 + 1
    y = np.arange(256, dtype=np.uint32) * 1000 + 7
    got, _ = _run(text, [x, y, np.zeros(64, np.uint32)], lds=4096)
    lane = np.arange(64)
    # lane l: x[l + 16/4] at LDS 0x100 + 16 + 4l; y[l + 32/4] at 0x200 + 32 + 4l
    assert np.array_equal(got[2], x[lane + 4] + y[lane + 8])


def test_an_lds_dma_masks_off_the_lanes_whose_lds_destination_is_out_of_range():
    """CDNA4 ISA §3.11: "Memory Buffer to LDS does NOT return a memory violation if the LDS
    address is out of range, but masks off EXEC bits of threads that would go out of range";
    M0 gives the LDS offset's low 18 bits (§9.1.9). M0 = LDS size - 8: lanes 0 and 1 land,
    the rest are skipped; M0 = 0x7fffffff with every lane past num_records (how compiled
    code skips a masked transfer) does nothing."""
    text = (
        LOAD2
        + "\ts_mov_b32 s12, s4\n\ts_and_b32 s13, s5, 0xffff\n\ts_movk_i32 s14, 0x400\n"
        + "\ts_mov_b32 s15, 0x20000\n\ts_movk_i32 m0, 0xff8\n\ts_nop 0\n"
        + "\tbuffer_load_dword v20, s[12:15], 0 offen lds\n"
        + "\tv_bfrev_b32_e32 v21, 1\n\ts_brev_b32 m0, -2\n\ts_nop 0\n"
        + "\tbuffer_load_dword v21, s[12:15], 0 offen lds\n"
        + "\ts_waitcnt vmcnt(0)\n\ts_barrier\n"
        + "\tv_and_b32_e32 v3, 1, v0\n\tv_lshlrev_b32_e32 v3, 2, v3\n"
        + "\tds_read_b32 v2, v3 offset:0xff8\n"
        + "\ts_waitcnt lgkmcnt(0)\n\tglobal_store_dword v20, v2, s[8:9]\n\ts_endpgm\n"
    )
    x = np.arange(256, dtype=np.uint32) * 3 + 1
    got, _ = _run(text, [x, np.zeros(256, np.uint32), np.zeros(64, np.uint32)], lds=4096)
    np.testing.assert_array_equal(got[2], x[np.arange(64) % 2])


def test_buffer_integer_atomics_add_and_return_the_old_value():
    """`buffer_atomic_add` / `_umax` (sc0: returning, into vdata): each lane's word updated,
    the old value returned; a lane past num_records does nothing and returns 0."""
    text = (
        LOAD2
        + "\ts_mov_b32 s12, s4\n\ts_and_b32 s13, s5, 0xffff\n\ts_movk_i32 s14, 0xf0\n"
        + "\ts_mov_b32 s15, 0x20000\n"
        + "\tv_mov_b32 v2, v19\n\tbuffer_atomic_add v2, v20, s[12:15], 0 offen sc0\n"
        + "\tv_mov_b32 v3, 5\n\tbuffer_atomic_umax v3, v20, s[12:15], 0 offen\n"
        + "\ts_waitcnt vmcnt(0)\n\tglobal_store_dword v20, v2, s[8:9]\n\ts_endpgm\n"
    )
    x = np.arange(64, dtype=np.uint32) * 3
    y = np.full(64, 2, np.uint32)
    got, _ = _run(text, [x, y, np.zeros(64, np.uint32)])
    lane = np.arange(64)
    inside = lane * 4 + 4 <= 0xF0
    np.testing.assert_array_equal(got[2], np.where(inside, x, 0))  # the old values
    np.testing.assert_array_equal(got[0], np.where(inside, np.maximum(x + 2, 5), x))


def test_a_returning_64_bit_atomic_add_returns_the_old_value_in_both_dwords():
    text = (
        "\ts_load_dwordx2 s[4:5], s[0:1], 0x0\n\ts_load_dwordx2 s[8:9], s[0:1], 0x8\n"
        "\tv_lshlrev_b32_e32 v20, 3, v0\n\tv_mov_b32_e32 v2, 1\n\tv_mov_b32_e32 v3, 1\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        "\tglobal_atomic_add_x2 v[4:5], v20, v[2:3], s[4:5] sc0\n\ts_waitcnt vmcnt(0)\n"
        "\tglobal_store_dwordx2 v20, v[4:5], s[8:9]\n\ts_endpgm\n"
    )
    x = (np.arange(64, dtype=np.uint64) << 32 | 0xFFFFFFFF).view(np.uint32)
    got, _ = _run(text, [x.copy(), np.zeros(128, np.uint32)])
    old = got[1].view(np.uint64)
    np.testing.assert_array_equal(old, x.view(np.uint64))
    np.testing.assert_array_equal(got[0].view(np.uint64), x.view(np.uint64) + (1 << 32 | 1))


def test_packed_u16_mul_lo_with_op_sel_hi_and_s_flbit_and_v_fmac_f64():
    """v_pk_mul_lo_u16 v2, v2, 10 op_sel_hi:[1,0]: the high half multiplies by the literal's
    low half too; s_flbit_i32_b32: leading zeros, -1 for 0; v_fmac_f64: fma into D;
    v_mul_hi_u32_u24 (SDWA): bits 47:32 of the 24-bit product."""
    text = (
        LOAD2
        + "\tv_mov_b32_e32 v2, 0x00070003\n\tv_pk_mul_lo_u16 v2, v2, 10 op_sel_hi:[1,0]\n"
        + "\ts_mov_b32 s12, 0x00100000\n\ts_flbit_i32_b32 s13, s12\n\ts_mov_b32 s14, 0\n"
        + "\ts_flbit_i32_b32 s15, s14\n\tv_mov_b32_e32 v3, s13\n\tv_mov_b32_e32 v4, s15\n"
        + "\tv_mov_b32_e32 v6, 0\n\tv_mov_b32_e32 v7, 0x40080000\n"  # 3.0
        + "\tv_mov_b32_e32 v8, 0\n\tv_mov_b32_e32 v9, 0x40000000\n"  # 2.0
        + "\tv_mov_b32_e32 v10, 0\n\tv_mov_b32_e32 v11, 0x3ff00000\n"  # 1.0
        + "\tv_fmac_f64_e32 v[10:11], v[6:7], v[8:9]\n"  # 1 + 3 * 2 = 7
        + "\tv_mov_b32_e32 v12, 0xffffff\n\tv_mov_b32_e32 v13, 0x1ffffff\n"
        + "\tv_mul_hi_u32_u24_sdwa v14, v12, v13 dst_sel:DWORD dst_unused:UNUSED_PAD"
        + " src0_sel:DWORD src1_sel:DWORD\n"
        + "\tv_lshlrev_b32_e32 v20, 5, v0\n"
        + "\tglobal_store_dwordx4 v20, v[2:5], s[8:9]\n"
        + "\tglobal_store_dwordx4 v20, v[10:13], s[8:9] offset:16\n"
        + "\tglobal_store_dword v20, v14, s[8:9] offset:28\n\ts_endpgm\n"
    )
    got, _ = _run(
        text, [np.zeros(64, np.uint32), np.zeros(64, np.uint32), np.zeros(512, np.uint32)]
    )
    r = got[2][:8]
    assert hex(r[0]) == hex(70 << 16 | 30)
    assert (r[1], r[2]) == (11, 0xFFFFFFFF)
    assert r[4:6].view(np.float64)[0] == 7.0
    assert r[7] == (0xFFFFFF * 0xFFFFFF) >> 32


def test_ds_wrxchg_rtn_b32_swaps_and_returns_the_old_word():
    text = (
        "\ts_load_dwordx2 s[4:5], s[0:1], 0x0\n\tv_lshlrev_b32_e32 v1, 2, v0\n"
        "\tv_add_u32_e32 v2, 100, v0\n\tds_write_b32 v1, v2\n\ts_waitcnt lgkmcnt(0)\n"
        "\tv_add_u32_e32 v3, 7, v0\n\tds_wrxchg_rtn_b32 v4, v1, v3\n\ts_waitcnt lgkmcnt(0)\n"
        "\tds_read_b32 v5, v1\n\ts_waitcnt lgkmcnt(0)\n\tv_lshlrev_b32_e32 v6, 3, v0\n"
        "\tglobal_store_dwordx2 v6, v[4:5], s[4:5]\n\ts_endpgm\n"
    )
    got, _ = _run(text, [np.zeros(128, np.uint32)], lds=256)
    lane = np.arange(64)
    np.testing.assert_array_equal(got[0][0::2], lane + 100)
    np.testing.assert_array_equal(got[0][1::2], lane + 7)


def test_a_32_bit_literal_on_a_64_bit_scalar_operand_is_zero_extended_unless_signed():
    """CDNA 4 ISA §6.2.1.1: a literal for a 64-bit unsigned integer is zero-extended, for a
    signed one sign-extended; an inline integer is its 64-bit value."""
    text = (
        "\ts_load_dwordx2 s[4:5], s[0:1], 0x0\n"
        "\ts_mov_b64 s[6:7], 0x80000000\n\ts_mov_b64 s[8:9], -1\n"
        "\ts_ashr_i64 s[10:11], 0x80000000, 4\n\ts_bfe_i64 s[12:13], 0x80000000, 0x200000\n"
        "\tv_mov_b32_e32 v2, s7\n\tv_mov_b32_e32 v3, s9\n\tv_mov_b32_e32 v4, s11\n"
        "\tv_mov_b32_e32 v5, s13\n\tv_lshlrev_b32_e32 v1, 4, v0\n\ts_waitcnt lgkmcnt(0)\n"
        "\tglobal_store_dwordx4 v1, v[2:5], s[4:5]\n\ts_endpgm\n"
    )
    got, _ = _run(text, [np.zeros(256, np.uint32)])
    assert [hex(v) for v in got[0][:4]] == ["0x0", "0xffffffff", "0xffffffff", "0xffffffff"]


def test_sdwa_v_mul_i32_i24_sign_extends_the_selected_24_bits():
    text = (
        LOAD2
        + "\tv_mov_b32_e32 v2, 0xfffffe\n\tv_mov_b32_e32 v3, 0x800003\n"  # -2, -8388605
        + "\tv_mul_i32_i24_sdwa v4, v2, v3 dst_sel:DWORD dst_unused:UNUSED_PAD"
        + " src0_sel:DWORD src1_sel:DWORD\n"
        + "\tv_mul_hi_i32_i24_sdwa v5, v2, v3 dst_sel:DWORD dst_unused:UNUSED_PAD"
        + " src0_sel:DWORD src1_sel:DWORD\n"
        + "\tv_lshlrev_b32_e32 v20, 3, v0\n\tglobal_store_dwordx2 v20, v[4:5], s[8:9]\n\ts_endpgm\n"
    )
    got, _ = _run(
        text, [np.zeros(64, np.uint32), np.zeros(64, np.uint32), np.zeros(128, np.uint32)]
    )
    p = -2 * -8388605
    assert (got[2][0], got[2][1]) == (p & 0xFFFFFFFF, (p >> 32) & 0xFFFFFFFF)


def test_cdna_ops_under_a_flushing_mode_set_by_s_setreg():
    """CDNA 4 ISA 6.4 / 7.x under MODE.FP_DENORM set at run time: f32 flush (mode 0xc0) on
    v_pk_mul_f32 (op_sel_hi:[1,0]: both halves times s12), a DPP v_add_f32, f32 to bf16;
    f16 output flush (mode 0x30) on v_cvt_pk_f16_f32; MFMA-free; the mode put back to
    keep denormals for the stores."""
    d = 0x00080000  # 2^-130, an f32 denormal
    text = (
        LOAD2
        + f"\ts_mov_b32 s12, 1.0\n\tv_mov_b32 v2, {d:#x}\n\tv_mov_b32 v3, 0x3f800000\n"
        + "\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 4), 0xc\n"  # f32 flush, f16 keep
        + "\tv_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[1,0]\n"
        + "\tv_add_f32_dpp v6, v2, v2 row_ror:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n"
        + "\tv_cvt_pk_bf16_f32 v7, v2, v3\n"
        + "\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 4), 0x3\n"  # f32 keep, f16 flush
        + "\tv_mov_b32 v8, 0x33800000\n"  # 2^-24: an f16 denormal
        + "\tv_cvt_pk_f16_f32 v9, v8, v3\n"
        + "\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 4), 0xf\n"
        + "\tv_lshlrev_b32_e32 v20, 5, v0\n"
        + "\tglobal_store_dwordx4 v20, v[4:7], s[8:9]\n"
        + "\tglobal_store_dword v20, v7, s[8:9] offset:16\n"
        + "\tglobal_store_dword v20, v9, s[8:9] offset:20\n\ts_endpgm\n"
    )
    got, _ = _run(text, [np.zeros(64, np.uint32)] * 2 + [np.zeros(512, np.uint32)])
    r = got[2][:6]
    # pk_mul: the denormal half flushed to +0, 1.0 * 1.0 kept; DPP add of two denormals: +0;
    # bf16 of the denormal: +0 (low half), of 1.0: 0x3f80 (high half); f16 of 2^-24: +0.
    assert [hex(v) for v in r] == [
        "0x0",
        "0x3f800000",
        "0x0",
        "0x3f800000",
        "0x3f800000",
        "0x3c000000",
    ]


def test_a_negated_constant_reads_negated():
    """`neg(c)` is the neg modifier on a constant: neg(1.0) + 0 is -1.0; v_fma_mix_f32 with
    the addend neg(0) (-0.0) gives -0 for the product -0 * 1 and +0 for +0 * 1 (RNE)."""
    text = (
        LOAD2
        + "\tv_add_f32_e64 v1, neg(1.0), 0\n"
        + "\tv_mov_b32 v2, 0x80000000\n"  # -0.0
        + "\tv_fma_mix_f32 v3, v2, 1.0, neg(0) op_sel_hi:[0,0,0]\n"
        + "\tv_fma_mix_f32 v4, 0, 1.0, neg(0) op_sel_hi:[0,0,0]\n"
        + "\tv_lshlrev_b32_e32 v20, 4, v0\n"
        + "\tglobal_store_dword v20, v1, s[8:9]\n"
        + "\tglobal_store_dwordx2 v20, v[3:4], s[8:9] offset:4\n\ts_endpgm\n"
    )
    got, _ = _run(text, [np.zeros(64, np.uint32)] * 2 + [np.zeros(256, np.uint32)])
    assert [hex(v) for v in got[2][:3]] == ["0xbf800000", "0x80000000", "0x0"]


def test_fp16_ovfl_clamps_f16_arithmetic_but_keeps_a_true_infinity():
    """MODE.FP16_OVFL on f16 arithmetic: MAX_FP16 + MAX_FP16 and the packed product
    MAX_FP16 * 2 overflow to +/-MAX_FP16 (0x7bff) when set, +/-inf when cleared; inf + 1
    is inf either way. An f16 op whose clamp is not modelled is refused while set."""

    def run(ovfl):
        text = (
            LOAD2
            + "\tv_mov_b32 v1, 0x7bff\n\tv_mov_b32 v2, 0x7c00\n\tv_mov_b32 v3, 0x40007bff\n"
            + "\tv_mov_b32 v7, 0x3c00\n\tv_mov_b32 v8, 0xc000c000\n"
            + f"\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), {ovfl}\n"
            + "\tv_add_f16_e32 v4, v1, v1\n"
            + "\tv_add_f16_e32 v5, v2, v7\n"
            + "\tv_pk_mul_f16 v6, v3, v8\n"
            + "\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 0\n"
            + "\tv_lshlrev_b32_e32 v20, 4, v0\n"
            + "\tglobal_store_dwordx3 v20, v[4:6], s[8:9]\n\ts_endpgm\n"
        )
        got, _ = _run(text, [np.zeros(64, np.uint32)] * 2 + [np.zeros(256, np.uint32)])
        return [hex(v & 0xFFFF) for v in got[2][:2]] + [hex(got[2][2])]

    assert run(1) == ["0x7bff", "0x7c00", "0xc400fbff"]
    assert run(0) == ["0x7c00", "0x7c00", "0xc400fc00"]
    from thin.emu import EmuError

    text = (
        LOAD2
        + "\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1\n\tv_ldexp_f16_e32 v2, v18, v19\n"
        + "\tglobal_store_dword v20, v2, s[8:9]\n\ts_endpgm\n"
    )
    with pytest.raises(EmuError, match="FP16_OVFL is set: clamping"):
        _run(text, [np.zeros(64, np.uint32)] * 3)


def test_a_float_inline_constant_as_an_f16_mix_source_is_its_binary16_value():
    """v_fma_mix_f32 with op_sel_hi set reads a float inline constant as the binary16 value
    (LLVM's mix operands: "the inline immediate values are really f16 converted to f32"):
    2.0 * -0.5 + v = v - 1; 1/(2*pi), not exact in binary16, is refused."""
    text = (
        LOAD2
        + "\tv_fma_mix_f32 v2, 2.0, -0.5, v18 op_sel_hi:[1,1,0]\n"
        + "\tglobal_store_dword v20, v2, s[8:9]\n\ts_endpgm\n"
    )
    x = _f32([3.0] * 64)
    got, _ = _run(text, [x, np.zeros(64, np.uint32), np.zeros(64, np.uint32)])
    assert got[2][0] == np.float32(2.0).view(np.uint32)
    from thin.emu import EmuError

    with pytest.raises(EmuError, match=r"0\.15915494 as an f16 mix source"):
        _run(
            text.replace("-0.5", "0.15915494"),
            [x, np.zeros(64, np.uint32), np.zeros(64, np.uint32)],
        )


def test_64_bit_global_atomics_compute_their_own_op():
    """global_atomic_cmpswap_x2 (data: src in dwords 0-1, cmp in 2-3) swaps only on a match
    and returns the old value; smax_x2 compares signed, swap_x2 swaps; 32-bit cmpswap too.
    (They were all computed as an add.)"""
    text = (
        "\ts_load_dwordx2 s[8:9], s[0:1], 0x10\n\tv_lshlrev_b32_e32 v20, 6, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        # word 0 (5): cmp 5 -> 0x1_00000007, old returned in v[10:11]
        "\tv_mov_b32 v4, 7\n\tv_mov_b32 v5, 1\n\tv_mov_b32 v6, 5\n\tv_mov_b32 v7, 0\n"
        "\tglobal_atomic_cmpswap_x2 v[10:11], v20, v[4:7], s[8:9] sc0\n"
        # word 1 (5): cmp 6 -> unchanged
        "\tv_mov_b32 v6, 6\n"
        "\tglobal_atomic_cmpswap_x2 v20, v[4:7], s[8:9] offset:8\n"
        # word 2 (-3): smax with 2 -> 2
        "\tv_mov_b32 v4, 2\n\tv_mov_b32 v5, 0\n"
        "\tglobal_atomic_smax_x2 v20, v[4:5], s[8:9] offset:16\n"
        # word 3 (1): swap with 0x2_00000000
        "\tv_mov_b32 v4, 0\n\tv_mov_b32 v5, 2\n"
        "\tglobal_atomic_swap_x2 v20, v[4:5], s[8:9] offset:24\n"
        # dword 8 (9): 32-bit cmpswap, cmp 9 -> 11; dword 9 (9): cmp 8 -> unchanged
        "\tv_mov_b32 v4, 11\n\tv_mov_b32 v5, 9\n"
        "\tglobal_atomic_cmpswap v20, v[4:5], s[8:9] offset:32\n"
        "\tv_mov_b32 v5, 8\n"
        "\tglobal_atomic_cmpswap v20, v[4:5], s[8:9] offset:36\n"
        "\ts_waitcnt vmcnt(0)\n"
        "\tglobal_store_dwordx2 v20, v[10:11], s[8:9] offset:40\n\ts_endpgm\n"
    )
    buf = np.zeros(64 * 16, np.uint32)
    w = buf.reshape(64, 16)
    w[:, 0], w[:, 2], w[:, 4:6], w[:, 6], w[:, 8], w[:, 9] = 5, 5, [0xFFFFFFFD, 0xFFFFFFFF], 1, 9, 9
    got, _ = _run(text, [np.zeros(64, np.uint32), np.zeros(64, np.uint32), buf])
    r = got[2].reshape(64, 16)[0]
    assert [hex(int(v)) for v in r[:12]] == [
        "0x7",
        "0x1",
        "0x5",
        "0x0",
        "0x2",
        "0x0",
        "0x0",
        "0x2",
        "0xb",
        "0x9",
        "0x5",
        "0x0",
    ]


def test_global_atomic_add_f64_adds_floats():
    """global_atomic_add_f64 is an IEEE add of the doubles (it was an integer add of the
    bits): 1.5 + 2.25 = 3.75."""
    text = (
        "\ts_load_dwordx2 s[8:9], s[0:1], 0x10\n\tv_lshlrev_b32_e32 v20, 3, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        "\tv_mov_b32 v4, 0\n\tv_mov_b32 v5, 0x40020000\n"  # 2.25
        "\tglobal_atomic_add_f64 v20, v[4:5], s[8:9]\n\ts_endpgm\n"
    )
    buf = np.full(64, 1.5, np.float64).view(np.uint32).copy()
    got, _ = _run(text, [np.zeros(64, np.uint32), np.zeros(64, np.uint32), buf])
    assert got[2].view(np.float64)[0] == 3.75


def test_glc_on_vector_memory_is_refused_on_gfx950():
    """gfx950's vector cache bits are sc0 / sc1 / nt (LLVM refuses `glc` there): an
    atomic written with `glc` was taken and silently did not return its old value."""
    from thin.emu import EmuError

    text = (
        "\ts_load_dwordx2 s[8:9], s[0:1], 0x10\n\tv_lshlrev_b32_e32 v20, 3, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n\tv_mov_b32 v4, 1\n\tv_mov_b32 v5, 0\n"
        "\tglobal_atomic_add_x2 v[10:11], v20, v[4:5], s[8:9] glc\n\ts_endpgm\n"
    )
    with pytest.raises(EmuError, match="glc"):
        _run(text, [np.zeros(64, np.uint32)] * 2 + [np.zeros(128, np.uint32)])


def test_sdwa_integer_max_and_min():
    """v_max/min_{u32,i32}_sdwa compare the selected, extended operands: max_u32 of WORD_1 of
    0x0005fff0 (5) and WORD_0 of 0x00030007 (7) is 7; min_i32 of sext BYTE_0 (0xf0: -16) and
    0x00030007 is -16."""
    text = (
        "\ts_load_dwordx2 s[8:9], s[0:1], 0x10\n\tv_lshlrev_b32_e32 v20, 3, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n\tv_mov_b32 v2, 0x5fff0\n\tv_mov_b32 v3, 0x30007\n"
        "\tv_max_u32_sdwa v4, v2, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1"
        " src1_sel:WORD_0\n"
        "\tv_min_i32_sdwa v5, sext(v2), v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0"
        " src1_sel:DWORD\n"
        "\tglobal_store_dwordx2 v20, v[4:5], s[8:9]\n\ts_endpgm\n"
    )
    got, _ = _run(text, [np.zeros(64, np.uint32)] * 2 + [np.zeros(128, np.uint32)])
    assert [hex(int(v)) for v in got[2][:2]] == ["0x7", "0xfffffff0"]


def test_v_pk_mad_u16_per_half_with_op_sel():
    """v_pk_mad_u16: each half a * b + c, the low 16 bits: (2*4 + 0xffff, 3*5 + 1) is
    0x00100007; op_sel:[1,0,0] op_sel_hi:[0,1,1] takes a's halves swapped: (3*4 + 0xffff,
    2*5 + 1) is 0x000b000b."""
    text = (
        "\ts_load_dwordx2 s[8:9], s[0:1], 0x10\n\tv_lshlrev_b32_e32 v20, 3, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n\tv_mov_b32 v2, 0x30002\n\tv_mov_b32 v3, 0x50004\n"
        "\tv_mov_b32 v5, 0x1ffff\n"
        "\tv_pk_mad_u16 v4, v2, v3, v5\n"
        "\tv_pk_mad_u16 v6, v2, v3, v5 op_sel:[1,0,0] op_sel_hi:[0,1,1]\n"
        "\tv_mov_b32 v5, v6\n"
        "\tglobal_store_dwordx2 v20, v[4:5], s[8:9]\n\ts_endpgm\n"
    )
    got, _ = _run(text, [np.zeros(64, np.uint32)] * 2 + [np.zeros(128, np.uint32)])
    assert [hex(int(v)) for v in got[2][:2]] == ["0x100007", "0xb000b"]


def test_v_cvt_pk_bf16_f32_clamp_limits_to_0_1():
    """CLAMP on a float result: [0.0, 1.0] (CDNA 4 ISA 6.5), a NaN to 0 (DX10_CLAMP):
    (2.0, -0.5) -> (1.0, 0.0) = 0x00003f80; (NaN, 0.25) -> (0, 0.25) = 0x3e800000."""
    text = (
        "\ts_load_dwordx2 s[8:9], s[0:1], 0x10\n\tv_lshlrev_b32_e32 v20, 3, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n\tv_mov_b32 v2, 2.0\n\tv_mov_b32 v3, -0.5\n"
        "\tv_cvt_pk_bf16_f32 v4, v2, v3 clamp\n"
        "\tv_mov_b32 v2, 0x7fc00000\n\tv_mov_b32 v3, 0x3e800000\n"
        "\tv_cvt_pk_bf16_f32 v5, v2, v3 clamp\n"
        "\tglobal_store_dwordx2 v20, v[4:5], s[8:9]\n\ts_endpgm\n"
    )
    got, _ = _run(text, [np.zeros(64, np.uint32)] * 2 + [np.zeros(128, np.uint32)])
    assert [hex(int(v)) for v in got[2][:2]] == ["0x3f80", "0x3e800000"]


def test_sdwa_u16_add_sub_clamp_saturates_and_dot2c_f32_f16():
    """SDWA v_sub_u16 / v_add_u16 with clamp saturate (CDNA 4 ISA 6.5): BYTE_0 of 0x05 minus
    7 is 0 (not 0xfffe), 0xfff0 + 0x20 is 0xffff; v_dot2c_f32_f16 accumulates into its
    destination: 1.0 + (1.0*2.0 + 0.5*4.0) = 5.0."""
    text = (
        "\ts_load_dwordx2 s[8:9], s[0:1], 0x10\n\tv_lshlrev_b32_e32 v20, 4, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n\tv_mov_b32 v2, 5\n\tv_mov_b32 v3, 7\n"
        "\tv_sub_u16_sdwa v4, v2, v3 clamp dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0"
        " src1_sel:DWORD\n"
        "\tv_mov_b32 v2, 0xfff0\n\tv_mov_b32 v3, 0x20\n"
        "\tv_add_u16_sdwa v5, v2, v3 clamp dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0"
        " src1_sel:WORD_0\n"
        "\tv_mov_b32 v2, 0x38003c00\n\tv_mov_b32 v3, 0x44004000\n\tv_mov_b32 v6, 1.0\n"
        "\tv_dot2c_f32_f16_e32 v6, v2, v3\n\tv_mov_b32 v7, 0\n"
        "\tglobal_store_dwordx4 v20, v[4:7], s[8:9]\n\ts_endpgm\n"
    )
    got, _ = _run(text, [np.zeros(64, np.uint32)] * 2 + [np.zeros(256, np.uint32)])
    r = got[2][:3]
    assert [hex(int(r[0])), hex(int(r[1])), float(r[2:3].view(np.float32)[0])] == [
        "0x0",
        "0xffff",
        5.0,
    ]

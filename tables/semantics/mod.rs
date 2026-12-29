//! What each instruction computes, and how we know it.
//!
//! A row names the instructions it is for: often one name on RDNA 4 and another on CDNA. What it
//! computes is a function of the operands in their order, then of what is read unwritten and of
//! the fields it asks for. Encodings are not told apart, and what is the same for every
//! instruction is not said: modifiers of operands and results, halves of registers, EXEC.
//!
//! How we know: a name in [`MEASURED`] was compared with that chip; elsewhere a row says what it
//! rests on, `Manual` where AMD's guides say it.

use super::across::{self, Into6};
use super::wave::{Compute, Exec, Step, Wave, Work};
use super::{does, row, Cache, Known::*, Row, Sem};
use crate::sem::convert::{self, down, down_with_noise, floor, next_noise, part, to, toward_zero, up, with_noise, ONE};
use crate::sem::divide::{fixup, fixup_half, fmas, scale};
use crate::sem::float::{add, fma, fma_half, fract, frexp, is_class, ldexp, max, med3, min, mul, mul_zero_wins, neg, read, settle, whole, Bf16, Float, F16, Mode, NanRule::*};
use crate::sem::format::{self, E2M1, E2M3, E3M2, E4M3, E4M3_FNUZ, E5M2, E5M2_FNUZ};
use crate::sem::int::{self, add_with, by_table, clipped, distance, distances, field, leading, leading_signs, low24, means, nonzero, pair, permuted, signed_field, sub_with, trailing, twice, two, zip, zip3};
use crate::sem::trans::{exp2, half, log2, log2_legacy, rcp, rough, rsq, sqrt};

const GFX1201: &[&str] = &["gfx1201"];
const GFX942: &[&str] = &["gfx942"];
const GFX950: &[&str] = &["gfx950"];
const CDNA: &[&str] = &["gfx942", "gfx950"];
const ALL: &[&str] = &["gfx1201", "gfx942", "gfx950"];

/// One function for several types, each `T` in it.
macro_rules! rows {
    ($targets:expr, $known:expr, $sem:expr; $($name:literal $t:ty),+) => {
        &[$(row($name, $targets, { type T = $t; $sem }, $known)),+]
    };
}

/// On integers, and what it is instead where the field `clamp` is set.
macro_rules! clamped {
    (|$a:ident, $b:ident: $t:ty| $wraps:expr, $stops:expr) => {
        lanes!(|$a: $t, $b: $t| $wraps).clamped(&const { lanes!(|$a: $t, $b: $t| $stops) })
    };
}

/// On masks of either width; SCC is whether the result is not 0.
macro_rules! masks {
    ($($f:expr; $($name:literal)+),+ $(,)?) => {
        &[$(
            row(concat!($($name, "_b32 "),+), ALL, { type T = u32; scalar!(|a: T, b: T| nonzero($f(a, b))) }, Manual),
            row(concat!($($name, "_b64 "),+), ALL, { type T = u64; scalar!(|a: T, b: T| nonzero($f(a, b))) }, Manual),
        )+]
    };
}

/// On a mask and EXEC, which the result replaces: a register keeps what it was, or (`_wrexec`) is.
macro_rules! exec_masks {
    ($keep:expr; $($f:expr; $name:literal $($other:literal)?),+ $(,)?) => {
        &[$(
            row(concat!($name, "_b32"), ALL, { type T = u32; scalar!(|a: T, exec: T| $keep(exec, $f(a, exec))) }, Manual),
            row(concat!($name, "_b64" $(, " ", $other, "_b64")?), ALL, { type T = u64; scalar!(|a: T, exec: T| $keep(exec, $f(a, exec))) }, Manual),
        )+]
    };
}

/// What is assumed of one under a MODE that no guide speaks of for it.
const NEAREST: &str = "it rounds to the nearest and keeps subnormals whatever MODE says";
/// The same of one with noise.
const CUT: &str = "it adds its noise and cuts, and keeps subnormals, whatever MODE says";

/// One on fp8, bf8, fp6, bf6 or fp4 under any MODE. (They round to the nearest, the guide says.)
const fn small(sem: Compute) -> Compute {
    sem.any_mode().guessing(
        Mode::SUBNORMALS,
        "a flush does not reach the subnormals of formats under 16 bits",
    )
}

/// A function across lanes with the arguments it needs besides.
macro_rules! wide {
    ($what:ident::<$t:ty>, $($with:expr),+) => {{
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
            across::$what::<$t, W>(wave, step, $($with),+);
        }
        small(wave!(run))
    }};
    ($what:ident, $($with:expr),+) => {{
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
            across::$what(wave, step, $($with),+);
        }
        wave!(run)
    }};
}

/// The lane that lane `l` of `lanes` reads under DPP's `control`, by the codes of `DPP_RDNA4` and
/// `DPP_CDNA`; inside, none where it would be past the row or the wave. A row is 16 lanes.
/// (`row_bcast` measured on gfx942: the lanes with no row before them read themselves.)
pub fn lane_of(control: u64, l: usize, lanes: usize) -> Option<Option<usize>> {
    let (row, at, by) = (l & !15, l & 15, control as usize & 15);
    Some(match control {
        0..=0xFF => Some((l & !3) + (control as usize >> (2 * (l & 3)) & 3)),
        0x101..=0x10F => (at + by < 16).then_some(l + by),
        0x111..=0x11F => (at >= by).then(|| l - by),
        0x121..=0x12F => Some(row + (at + 16 - by) % 16),
        0x130 => (l + 1 < lanes).then_some(l + 1),
        0x134 => Some((l + 1) % lanes),
        0x138 => l.checked_sub(1),
        0x13C => Some((l + lanes - 1) % lanes),
        0x140 => Some(row + 15 - at),
        0x141 => Some((l & !7) + 7 - (l & 7)),
        0x142 => Some(if l < 16 { l } else { row - 1 }),
        0x143 => Some(if l < 32 { l } else { 31 }),
        0x150..=0x15F => Some(row + by),
        0x160..=0x16F => Some(row + (at ^ by)),
        _ => return None,
    })
}

/// The lowest bit and the width of the part of a dword that an SDWA select is, by the codes of
/// `SEL`. (The guide calls the bytes reserved; LLVM emits them.)
pub fn part_of(select: u64) -> (u32, u32) {
    match select {
        0..=3 => (8 * select as u32, 8),
        4 | 5 => (16 * (select as u32 - 4), 16),
        _ => (0, 32),
    }
}

// (A file each, so that they are compiled side by side, and one alone when it changes.)
mod memory;
mod scalars;
mod integers;
mod comparisons;
mod floats;
mod conversions;

/// Every row.
pub static ROWS: &[&[&[Row]]] = &[memory::ROWS, scalars::ROWS, integers::ROWS, comparisons::ROWS, floats::ROWS, conversions::ROWS];

/// The instructions that were compared with a chip, bit for bit, on tens of thousands of inputs each:
/// the captures that the tests replay, and those of the old repository's `tests/hw`.
pub static MEASURED: &[(&str, &str)] = &[
    ("gfx1201", "\
        s_abs_i32 s_add_co_ci_u32 s_add_co_i32 s_add_co_u32 s_add_f32 s_add_nc_u64 s_addk_co_i32 s_and_b32 \
        s_and_b64 s_and_not1_b32 s_and_not1_saveexec_b32 s_and_saveexec_b32 s_and_saveexec_b64 s_ashr_i32 \
        s_ashr_i64 s_bfe_i32 s_bfm_b32 s_bitcmp0_b32 s_bitcmp1_b32 s_cmov_b32 s_cmp_eq_f32 s_cmp_eq_i32 \
        s_cmp_eq_u32 s_cmp_eq_u64 s_cmp_ge_f32 s_cmp_ge_i32 s_cmp_ge_u32 s_cmp_gt_f32 s_cmp_gt_i32 s_cmp_gt_u32 \
        s_cmp_le_f32 s_cmp_le_i32 s_cmp_le_u32 s_cmp_lg_f32 s_cmp_lg_u32 s_cmp_lg_u64 s_cmp_lt_f32 s_cmp_lt_i32 \
        s_cmp_lt_u32 s_cmp_neq_f32 s_cselect_b32 s_ctz_i32_b32 s_cvt_f32_i32 s_cvt_f32_u32 s_cvt_i32_f32 \
        s_cvt_u32_f32 s_fmaak_f32 s_fmac_f32 s_fmamk_f32 s_lshl2_add_u32 s_lshl_b32 s_lshl_b64 s_lshr_b32 \
        s_lshr_b64 s_max_i32 s_max_u32 s_min_i32 s_min_u32 s_mov_b32 s_mov_b64 s_movk_i32 s_mul_f32 s_mul_hi_i32 \
        s_mul_hi_u32 s_mul_i32 s_mul_u64 s_mulk_i32 s_or_b32 s_or_b64 s_or_saveexec_b32 s_or_saveexec_b64 \
        s_sext_i32_i16 s_sub_co_ci_u32 s_sub_co_i32 s_sub_co_u32 s_sub_f32 s_sub_nc_u64 s_trunc_f32 s_xor_b32 \
        v_add3_u32 v_add_co_ci_u32 v_add_co_u32 v_add_f16 v_add_f32 v_add_f64 v_add_lshl_u32 v_add_nc_i32 \
        v_add_nc_u16 v_add_nc_u32 v_alignbit_b32 v_alignbyte_b32 v_and_b32 v_and_or_b32 v_ashrrev_i16 \
        v_ashrrev_i32 v_bfe_i32 v_bfe_u32 v_bfi_b32 v_ceil_f32 v_cmp_class_f32 v_cmp_eq_f32 v_cmp_eq_f64 \
        v_cmp_eq_u16 v_cmp_eq_u32 v_cmp_eq_u64 v_cmp_ge_i32 v_cmp_ge_u32 v_cmp_gt_f32 v_cmp_gt_i32 v_cmp_gt_u16 \
        v_cmp_gt_u32 v_cmp_gt_u64 v_cmp_le_i32 v_cmp_le_u32 v_cmp_lt_f32 v_cmp_lt_i32 v_cmp_lt_u16 v_cmp_lt_u32 \
        v_cmp_lt_u64 v_cmp_ne_u32 v_cmp_ne_u64 v_cmp_ngt_f32 v_cmp_nlg_f32 v_cmp_nlt_f32 v_cmp_o_f16 v_cmp_o_f32 \
        v_cmp_u_f16 v_cmp_u_f32 v_cmpx_lt_u32 v_cndmask_b16 v_cndmask_b32 v_cvt_f16_f32 v_cvt_f16_i16 \
        v_cvt_f32_bf8 v_cvt_f32_f16 v_cvt_f32_f64 v_cvt_f32_fp8 v_cvt_f32_i32 v_cvt_f32_u32 v_cvt_f32_ubyte0 \
        v_cvt_f64_f32 v_cvt_i32_f32 v_cvt_pk_bf8_f32 v_cvt_pk_f32_bf8 v_cvt_pk_f32_fp8 v_cvt_pk_fp8_f32 \
        v_cvt_pk_rtz_f16_f32 v_cvt_u32_f32 v_div_fixup_f32 v_div_fixup_f64 v_div_fmas_f32 v_div_fmas_f64 \
        v_div_scale_f32 v_div_scale_f64 v_exp_f16 v_exp_f32 v_floor_f32 v_fma_f16 v_fma_f32 v_fma_f64 \
        v_fma_mix_f32 v_fma_mixhi_f16 v_fma_mixlo_f16 v_fmaak_f32 v_fmac_f32 v_fmamk_f32 v_frexp_exp_i32_f32 \
        v_frexp_mant_f32 v_ldexp_f32 v_log_f16 v_log_f32 v_lshl_add_u32 v_lshl_or_b32 v_lshlrev_b16 \
        v_lshlrev_b32 v_lshlrev_b64 v_lshrrev_b16 v_lshrrev_b32 v_lshrrev_b64 v_mad_co_u64_u32 v_mad_u32_u16 \
        v_mad_u32_u24 v_max3_num_f32 v_max_i32 v_max_num_f16 v_max_num_f32 v_max_num_f64 v_max_u32 \
        v_maximum3_f32 v_mbcnt_lo_u32_b32 v_med3_i32 v_med3_num_f32 v_min3_num_f32 v_min_i32 v_min_num_f32 \
        v_min_num_f64 v_minimum3_f32 v_minmax_i32 v_minmax_num_f32 v_mov_b32 v_mul_dx9_zero_f32 v_mul_f32 \
        v_mul_f64 v_mul_hi_u32 v_mul_i32_i24 v_mul_lo_u32 v_mul_u32_u24 v_not_b32 v_or3_b32 v_or_b32 \
        v_pack_b32_f16 v_perm_b32 v_permlane16_b32 v_permlanex16_b32 v_pk_lshlrev_b16 v_pk_mul_f16 v_rcp_f16 \
        v_rcp_f32 v_rcp_iflag_f32 v_readfirstlane_b32 v_readlane_b32 v_rndne_f32 v_rsq_f16 v_rsq_f32 v_s_rcp_f32 \
        v_sqrt_f16 v_sqrt_f32 v_sub_co_ci_u32 v_sub_co_u32 v_sub_f32 v_sub_nc_u32 v_subrev_co_ci_u32 \
        v_subrev_f32 v_subrev_nc_u32 v_trunc_f32 v_writelane_b32 v_xad_u32 v_xor_b32"),
    ("gfx942", "\
        v_cvt_f32_fp8 v_cvt_flr_i32_f32 v_cvt_pknorm_i16_f32 v_cvt_pknorm_u16_f32 v_cvt_rpi_i32_f32 \
        v_cvt_sr_bf8_f32 v_cvt_sr_fp8_f32 v_div_fixup_f32 v_div_fmas_f32 v_div_scale_f32 v_exp_f16 v_exp_f32 \
        v_fma_mix_f32 v_fma_mixhi_f16 v_fma_mixlo_f16 v_fract_f32 v_lerp_u8 v_log_f16 v_log_f32 v_max3_f32 \
        v_max_f16 v_max_f32 v_med3_f32 v_min3_f32 v_min_f16 v_min_f32 v_msad_u8 v_pk_add_f16 v_pk_fma_f16 \
        v_pk_max_f16 v_pk_min_f16 v_pk_mul_f16 v_rcp_f16 v_rcp_f32 v_rcp_iflag_f32 v_rsq_f16 v_rsq_f32 v_sad_u32 \
        v_sqrt_f16 v_sqrt_f32"),
    ("gfx950", "\
        v_cvt_f16_f32 v_cvt_f32_bf8 v_cvt_f32_fp8 v_cvt_pk_bf8_f32 v_cvt_pk_f16_f32 v_cvt_pk_f32_bf8 \
        v_cvt_pk_f32_fp8 v_cvt_pk_fp8_f32 v_cvt_pkrtz_f16_f32 v_cvt_scalef32_2xpk16_bf6_f32 \
        v_cvt_scalef32_2xpk16_fp6_f32 v_cvt_scalef32_f16_bf8 v_cvt_scalef32_f16_fp8 v_cvt_scalef32_f32_bf8 \
        v_cvt_scalef32_f32_fp8 v_cvt_scalef32_pk32_bf16_bf6 v_cvt_scalef32_pk32_bf16_fp6 \
        v_cvt_scalef32_pk32_bf6_bf16 v_cvt_scalef32_pk32_bf6_f16 v_cvt_scalef32_pk32_f16_bf6 \
        v_cvt_scalef32_pk32_f16_fp6 v_cvt_scalef32_pk32_f32_bf6 v_cvt_scalef32_pk32_f32_fp6 \
        v_cvt_scalef32_pk32_fp6_bf16 v_cvt_scalef32_pk32_fp6_f16 v_cvt_scalef32_pk_bf16_bf8 \
        v_cvt_scalef32_pk_bf16_fp4 v_cvt_scalef32_pk_bf16_fp8 v_cvt_scalef32_pk_bf8_bf16 \
        v_cvt_scalef32_pk_bf8_f16 v_cvt_scalef32_pk_bf8_f32 v_cvt_scalef32_pk_f16_bf8 v_cvt_scalef32_pk_f16_fp4 \
        v_cvt_scalef32_pk_f16_fp8 v_cvt_scalef32_pk_f32_bf8 v_cvt_scalef32_pk_f32_fp4 v_cvt_scalef32_pk_f32_fp8 \
        v_cvt_scalef32_pk_fp4_bf16 v_cvt_scalef32_pk_fp4_f16 v_cvt_scalef32_pk_fp4_f32 \
        v_cvt_scalef32_pk_fp8_bf16 v_cvt_scalef32_pk_fp8_f16 v_cvt_scalef32_pk_fp8_f32"),
];

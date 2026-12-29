//! Arithmetic of floats, of vectors and scalars.
//!
//! A NaN among the operands comes out quieted, the first of them; an invalid operation gives the
//! format's own. Under a MODE that is not the default all is computed exactly and rounded once.

use super::*;

/// `f` of three operands that are an f16 or an f32, as `op_sel_hi` says of each.
macro_rules! mixed {
    ($m:ident, $f:ident, $a:ident, $b:ident, $c:ident, $halves:ident) => {
        $f($m, convert::mixed($m, $a, $halves & 1), convert::mixed($m, $b, $halves & 2), convert::mixed($m, $c, $halves & 4))
    };
}

/// What a gfx1201 does with a quotient.
const PAST: &str = "it rounds what is past the largest or below the smallest number as MODE says";
/// The fields of MODE that an f16 function does not follow.
const ROUNDED: u32 = Mode::ROUNDS | Mode::SATURATE;

pub static ROWS: &[&[Row]] = &[
    op!("v_add_f32" f32, "v_add_f16" F16, "v_add_f64" f64, "s_add_f32" f32, "s_add_f16" F16 => |m, a: T, b: T| add(m, a, b)),
    op!("v_sub_f32" f32, "v_sub_f16" F16, "s_sub_f32" f32, "s_sub_f16" F16 => |m, a: T, b: T| add(m, a, neg(b))),
    op!("v_subrev_f32" f32, "v_subrev_f16" F16 => |m, a: T, b: T| add(m, neg(a), b)),
    op!("v_mul_f32" f32, "v_mul_f16" F16, "v_mul_f64" f64, "s_mul_f32" f32, "s_mul_f16" F16 => |m, a: T, b: T| mul(m, a, b)),
    op!("v_mul_dx9_zero_f32 v_mul_legacy_f32" => |m, a: f32, b: f32| mul_zero_wins(m, a, b)),
    op!("v_fma_f32 v_fmaak_f32 v_fmamk_f32" f32, "v_fma_f16 v_fmaak_f16 v_fmamk_f16" F16, "v_fma_f64" f64, "s_fmaak_f32 s_fmamk_f32" f32 => |m, a: T, b: T, c: T| fma(m, a, b, c)),
    op!("v_fmac_f32" f32, "v_fmac_f16" F16, "v_fmac_f64" f64, "s_fmac_f32" f32, "s_fmac_f16" F16 => |m, d: T, a: T, b: T| fma(m, a, b, d)),
    op!("v_pk_add_f16" F16, "v_pk_add_f32" f32 => |m, a: [T; 2], b: [T; 2]| zip(a, b, |a, b| add(m, a, b))),
    op!("v_pk_mul_f16" F16, "v_pk_mul_f32" f32 => |m, a: [T; 2], b: [T; 2]| zip(a, b, |a, b| mul(m, a, b))),
    op!("v_pk_fma_f16" F16, "v_pk_fma_f32" f32 => |m, a: [T; 2], b: [T; 2], c: [T; 2]| zip3(a, b, c, |a, b, c| fma(m, a, b, c))),
    op!("v_pk_fmac_f16" => |m, d: [F16; 2], a: [F16; 2], b: [F16; 2]| zip3(a, b, d, |a, b, d| fma(m, a, b, d))),
    op!("v_fma_mix_f32" => |m, a: [u16; 2], b: [u16; 2], c: [u16; 2], halves: u32| mixed!(m, fma, a, b, c, halves); fields(&["op_sel_hi"]).copied("gfx1201")),
    op!("v_fma_mixlo_f16" => |m, a: [u16; 2], b: [u16; 2], c: [u16; 2], halves: u32| mixed!(m, fma_half, a, b, c, halves); fields(&["op_sel_hi"]).copied("gfx1201")),
    op!("v_fma_mixhi_f16" => |m, a: [u16; 2], b: [u16; 2], c: [u16; 2], halves: u32| mixed!(m, fma_half, a, b, c, halves); fields(&["op_sel_hi"]).high().copied("gfx1201")),

    // The greater and the lesser, by what becomes of a NaN. `Number`: the other operand comes out.
    op!("v_max_num_f32" f32, "v_max_num_f16" F16, "v_max_num_f64" f64, "s_max_num_f32" f32, "s_max_num_f16" F16 => |m, a: T, b: T| max(m, Number, a, b)),
    op!("v_min_num_f32" f32, "v_min_num_f16" F16, "v_min_num_f64" f64, "s_min_num_f32" f32, "s_min_num_f16" F16 => |m, a: T, b: T| min(m, Number, a, b)),
    op!("v_max3_num_f32" f32, "v_max3_num_f16" F16 => |m, a: T, b: T, c: T| max(m, Number, max(m, Number, a, b), c)),
    op!("v_min3_num_f32" f32, "v_min3_num_f16" F16 => |m, a: T, b: T, c: T| min(m, Number, min(m, Number, a, b), c)),
    op!("v_med3_num_f32" f32, "v_med3_num_f16" F16 => |m, a: T, b: T, c: T| med3(m, Number, a, b, c)),
    op!("v_minmax_num_f32" f32, "v_minmax_num_f16" F16 => |m, a: T, b: T, c: T| max(m, Number, min(m, Number, a, b), c)),
    op!("v_maxmin_num_f32" f32, "v_maxmin_num_f16" F16 => |m, a: T, b: T, c: T| min(m, Number, max(m, Number, a, b), c)),
    op!("v_pk_max_num_f16" => |m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| max(m, Number, a, b))),
    op!("v_pk_min_num_f16" => |m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| min(m, Number, a, b))),
    // `Signals`, CDNA's: so does it, but of one that signals the quieted NaN. Two quiet ones give the
    // first, where the guide has the second (measured on gfx942 for f32 and f16).
    op!("v_max_f32" f32, "v_max_f16" F16, "v_max_f64" f64 => |m, a: T, b: T| max(m, Signals, a, b); copied("gfx942")),
    op!("v_min_f32" f32, "v_min_f16" F16, "v_min_f64" f64 => |m, a: T, b: T| min(m, Signals, a, b); copied("gfx942")),
    op!("v_max3_f32" f32, "v_max3_f16" F16 => |m, a: T, b: T, c: T| max(m, Signals, max(m, Signals, a, b), c); copied("gfx942")),
    op!("v_min3_f32" f32, "v_min3_f16" F16 => |m, a: T, b: T, c: T| min(m, Signals, min(m, Signals, a, b), c); copied("gfx942")),
    op!("v_med3_f32" f32, "v_med3_f16" F16 => |m, a: T, b: T, c: T| med3(m, Signals, a, b, c); copied("gfx942")),
    op!("v_pk_max_f16" => |m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| max(m, Signals, a, b)); copied("gfx942")),
    op!("v_pk_min_f16" => |m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| min(m, Signals, a, b)); copied("gfx942")),
    // `Propagates`: the NaN does.
    op!("v_maximum_f32" f32, "v_maximum_f16" F16, "v_maximum_f64" f64, "s_maximum_f32" f32, "s_maximum_f16" F16 => |m, a: T, b: T| max(m, Propagates, a, b)),
    op!("v_minimum_f32" f32, "v_minimum_f16" F16, "v_minimum_f64" f64, "s_minimum_f32" f32, "s_minimum_f16" F16 => |m, a: T, b: T| min(m, Propagates, a, b)),
    op!("v_maximum3_f32" f32, "v_maximum3_f16" F16 => |m, a: T, b: T, c: T| max(m, Propagates, max(m, Propagates, a, b), c); copied("gfx1201")),
    op!("v_minimum3_f32" f32, "v_minimum3_f16" F16 => |m, a: T, b: T, c: T| min(m, Propagates, min(m, Propagates, a, b), c); copied("gfx1201")),
    op!("v_minimummaximum_f32" f32, "v_minimummaximum_f16" F16 => |m, a: T, b: T, c: T| max(m, Propagates, min(m, Propagates, a, b), c)),
    op!("v_maximumminimum_f32" f32, "v_maximumminimum_f16" F16 => |m, a: T, b: T, c: T| min(m, Propagates, max(m, Propagates, a, b), c)),
    op!("v_pk_maximum_f16" => |m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| max(m, Propagates, a, b))),
    op!("v_pk_minimum_f16" => |m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| min(m, Propagates, a, b))),
    op!("v_pk_maximum3_f16" => |m, a: [F16; 2], b: [F16; 2], c: [F16; 2]| zip3(a, b, c, |a, b, c| max(m, Propagates, max(m, Propagates, a, b), c)); copied("gfx1201")),
    op!("v_pk_minimum3_f16" => |m, a: [F16; 2], b: [F16; 2], c: [F16; 2]| zip3(a, b, c, |a, b, c| min(m, Propagates, min(m, Propagates, a, b), c)); copied("gfx1201")),

    op!("v_ceil_f32" f32, "v_ceil_f16" F16, "v_ceil_f64" f64, "s_ceil_f32" f32, "s_ceil_f16" F16 => |m, a: T| whole(m, a, f64::ceil)),
    op!("v_floor_f32" f32, "v_floor_f16" F16, "v_floor_f64" f64, "s_floor_f32" f32, "s_floor_f16" F16 => |m, a: T| whole(m, a, f64::floor)),
    op!("v_trunc_f32" f32, "v_trunc_f16" F16, "v_trunc_f64" f64, "s_trunc_f32" f32, "s_trunc_f16" F16 => |m, a: T| whole(m, a, f64::trunc)),
    op!("v_rndne_f32" f32, "v_rndne_f16" F16, "v_rndne_f64" f64, "s_rndne_f32" f32, "s_rndne_f16" F16 => |m, a: T| whole(m, a, f64::round_ties_even)),
    op!("v_fract_f32" f32, "v_fract_f16" F16, "v_fract_f64" f64 => |m, a: T| fract(m, a)),
    op!("v_frexp_mant_f32" f32, "v_frexp_mant_f16" F16, "v_frexp_mant_f64" f64 => |m, a: T| frexp(m, a).0),
    op!("v_frexp_exp_i32_f32" f32, "v_frexp_exp_i32_f64" f64 => |m, a: T| frexp(m, a).1),
    op!("v_frexp_exp_i16_f16" => |m, a: F16| frexp(m, a).1 as i16),
    op!("v_ldexp_f32" f32, "v_ldexp_f64" f64 => |m, a: T, by: i32| ldexp(m, a, by)),
    op!("v_ldexp_f16" => |m, a: F16, by: i16| ldexp(m, a, by.into())),

    // Of f32 there is one unit on every chip we asked, and MODE does nothing to it. Of f16 it gives the
    // nearest, of f64 something within 2^-24.5 with 34 or 35 bits (measured on gfx1201 for rcp and sqrt):
    // here that is the exact result with 26 bits. (gfx1201's `v_s_` are of a scalar: rcp was compared.)
    op!("v_rcp_f32 v_rcp_iflag_f32" f32, "v_s_rcp_f32" f32 => |a: T| rcp(a); any_mode().copied("gfx942")),
    op!("v_rsq_f32" f32, "v_s_rsq_f32" f32 => |a: T| rsq(a); any_mode().copied("gfx942")),
    op!("v_sqrt_f32" f32, "v_s_sqrt_f32" f32 => |a: T| sqrt(a); any_mode().copied("gfx942")),
    op!("v_exp_f32 v_exp_legacy_f32" f32, "v_s_exp_f32" f32 => |a: T| exp2(a); any_mode().copied("gfx942")),
    op!("v_log_f32" f32, "v_s_log_f32" f32 => |a: T| log2(a); any_mode().copied("gfx942")),
    op!("v_log_legacy_f32" => |a: f32| log2_legacy(a); any_mode().assumed("v_log_f32 with the least number for minus infinity")),
    op!("v_rcp_f16" F16, "v_s_rcp_f16" F16 => |m, a: T| half(m, a, f64::recip); guessing(ROUNDED, NEAREST).copied("gfx942")),
    op!("v_rsq_f16" F16, "v_s_rsq_f16" F16 => |m, a: T| half(m, a, |x| x.sqrt().recip()); guessing(ROUNDED, NEAREST).copied("gfx942")),
    op!("v_sqrt_f16" F16, "v_s_sqrt_f16" F16 => |m, a: T| half(m, a, f64::sqrt); guessing(ROUNDED, NEAREST).copied("gfx942")),
    op!("v_exp_f16" F16, "v_s_exp_f16" F16 => |m, a: T| half(m, a, f64::exp2); guessing(ROUNDED, NEAREST).copied("gfx942")),
    op!("v_log_f16" F16, "v_s_log_f16" F16 => |m, a: T| half(m, a, f64::log2); guessing(ROUNDED, NEAREST).copied("gfx942")),
    op!("v_rcp_f64" => |a: f64| settle(rough(a.recip()), [a]); any_mode().assumed("the nearest of 26 bits")),
    op!("v_rsq_f64" => |a: f64| settle(rough(a.sqrt().recip()), [a]); any_mode().assumed("the nearest of 26 bits")),
    op!("v_sqrt_f64" => |a: f64| settle(rough(a.sqrt()), [a]); any_mode().assumed("the nearest of 26 bits")),

    // The steps of a division. CDNA's first hands a signaling NaN on (measured on gfx942 for f32).
    op!("v_div_scale_f32" f32, "v_div_scale_f64" f64 => |m, a: T, den: T, num: T| scale(m, a, den, num, true); on(GFX1201)),
    op!("v_div_scale_f32" f32, "v_div_scale_f64" f64 => |m, a: T, den: T, num: T| scale(m, a, den, num, false); guessing(Mode::ROUNDS, PAST).on(CDNA).copied("gfx942")),
    op!("v_div_fmas_f32" f32, "v_div_fmas_f64" f64 => |m, a: T, b: T, c: T, back: bool| fmas(m.kept(), a, b, c, back); on(GFX1201)),
    op!("v_div_fmas_f32" f32, "v_div_fmas_f64" f64 => |m, a: T, b: T, c: T, back: bool| fmas(m, a, b, c, back); guessing(Mode::ROUNDS, NEAREST).on(CDNA).copied("gfx942")),
    op!("v_div_fixup_f16" => |m, a: F16, den: F16, num: F16| fixup(m, a, den, num, true); on(GFX1201)),
    op!("v_div_fixup_f32" f32, "v_div_fixup_f64" f64 => |m, a: T, den: T, num: T| fixup(m, a, den, num, false); on(GFX1201)),
    op!("v_div_fixup_f32" f32, "v_div_fixup_f64" f64 => |m, a: T, den: T, num: T| write(m, fixup(m, read(m, a), den, num, false)); guessing(Mode::ROUNDS, PAST).on(CDNA).copied("gfx942")),
    op!("v_div_fixup_f16" => |m, a: F16, den: F16, num: F16| fixup_half(m, a, den, num); guessing(ROUNDED, NEAREST).on(CDNA)),
];

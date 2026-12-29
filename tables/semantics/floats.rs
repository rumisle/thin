//! Floats.

use super::*;

/// `a * b + c` of f16 and f32, as `op_sel_hi` says of each, into an f16.
macro_rules! mixed_half {
    () => {
        lanes!(|m, a: [u16; 2], b: [u16; 2], c: [u16; 2], halves: u32| {
            fma_half(m, convert::mixed(m, a, halves & 1), convert::mixed(m, b, halves & 2), convert::mixed(m, c, halves & 4))
        }).fields(&["op_sel_hi"])
    };
}

pub static ROWS: &[&[Row]] = &[
    rows![ALL, Manual, lanes!(|m, a: T, b: T| add(m, a, b)); "v_add_f32" f32, "v_add_f16" F16, "v_add_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T, b: T| add(m, a, neg(b))); "v_sub_f32" f32, "v_sub_f16" F16],
    rows![ALL, Manual, lanes!(|m, a: T, b: T| add(m, neg(a), b)); "v_subrev_f32" f32, "v_subrev_f16" F16],
    rows![ALL, Manual, lanes!(|m, a: T, b: T| mul(m, a, b)); "v_mul_f32" f32, "v_mul_f16" F16, "v_mul_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T, b: T, c: T| fma(m, a, b, c)); "v_fma_f32 v_fmaak_f32 v_fmamk_f32" f32, "v_fma_f16 v_fmaak_f16 v_fmamk_f16" F16, "v_fma_f64" f64],
    rows![ALL, Manual, lanes!(|m, d: T, a: T, b: T| fma(m, a, b, d)); "v_fmac_f32" f32, "v_fmac_f16" F16, "v_fmac_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: [T; 2], b: [T; 2]| zip(a, b, |a, b| add(m, a, b))); "v_pk_add_f16" F16, "v_pk_add_f32" f32],
    rows![ALL, Manual, lanes!(|m, a: [T; 2], b: [T; 2]| zip(a, b, |a, b| mul(m, a, b))); "v_pk_mul_f16" F16, "v_pk_mul_f32" f32],
    rows![ALL, Manual, lanes!(|m, a: [T; 2], b: [T; 2], c: [T; 2]| zip3(a, b, c, |a, b, c| fma(m, a, b, c))); "v_pk_fma_f16" F16, "v_pk_fma_f32" f32],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| add(m, a, b)); "s_add_f32" f32, "s_add_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| add(m, a, neg(b))); "s_sub_f32" f32, "s_sub_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| mul(m, a, b)); "s_mul_f32" f32, "s_mul_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, d: T, a: T, b: T| fma(m, a, b, d)); "s_fmac_f32" f32, "s_fmac_f16" F16],
    &[
        row("s_fmaak_f32 s_fmamk_f32", GFX1201, scalar!(|m, a: f32, b: f32, c: f32| fma(m, a, b, c)), Manual),
        row("v_pk_fmac_f16", ALL, lanes!(|m, d: [F16; 2], a: [F16; 2], b: [F16; 2]| zip3(a, b, d, |a, b, d| fma(m, a, b, d))), Manual),
        row("v_mul_dx9_zero_f32 v_mul_legacy_f32", ALL, lanes!(|m, a: f32, b: f32| mul_zero_wins(m, a, b)), Manual),
        // `op_sel_hi` says which operands are f16.
        row("v_fma_mix_f32", ALL, lanes!(|m, a: [u16; 2], b: [u16; 2], c: [u16; 2], halves: u32| {
            fma(m, convert::mixed(m, a, halves & 1), convert::mixed(m, b, halves & 2), convert::mixed(m, c, halves & 4))
        }).fields(&["op_sel_hi"]), Copied("gfx1201")),
        row("v_fma_mixlo_f16", ALL, mixed_half!(), Copied("gfx1201")),
        row("v_fma_mixhi_f16", ALL, mixed_half!().high(), Copied("gfx1201")),
    ],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T| max(m, Number, a, b)); "v_max_num_f32" f32, "v_max_num_f16" F16, "v_max_num_f64" f64],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T| min(m, Number, a, b)); "v_min_num_f32" f32, "v_min_num_f16" F16, "v_min_num_f64" f64],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| max(m, Number, max(m, Number, a, b), c)); "v_max3_num_f32" f32, "v_max3_num_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| min(m, Number, min(m, Number, a, b), c)); "v_min3_num_f32" f32, "v_min3_num_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| med3(m, Number, a, b, c)); "v_med3_num_f32" f32, "v_med3_num_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| max(m, Number, min(m, Number, a, b), c)); "v_minmax_num_f32" f32, "v_minmax_num_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| min(m, Number, max(m, Number, a, b), c)); "v_maxmin_num_f32" f32, "v_maxmin_num_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| max(m, Number, a, b)); "s_max_num_f32" f32, "s_max_num_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| min(m, Number, a, b)); "s_min_num_f32" f32, "s_min_num_f16" F16],
    // CDNA: the IEEE bit is set in every kernel. Two quiet NaNs give the first, where the guide has
    // the second (measured on gfx942 for f32 and f16).
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T| max(m, Signals, a, b)); "v_max_f32" f32, "v_max_f16" F16, "v_max_f64" f64],
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T| min(m, Signals, a, b)); "v_min_f32" f32, "v_min_f16" F16, "v_min_f64" f64],
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T, c: T| max(m, Signals, max(m, Signals, a, b), c)); "v_max3_f32" f32, "v_max3_f16" F16],
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T, c: T| min(m, Signals, min(m, Signals, a, b), c)); "v_min3_f32" f32, "v_min3_f16" F16],
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T, c: T| med3(m, Signals, a, b, c)); "v_med3_f32" f32, "v_med3_f16" F16],
    &[
        row("v_pk_max_num_f16", GFX1201, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| max(m, Number, a, b))), Manual),
        row("v_pk_min_num_f16", GFX1201, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| min(m, Number, a, b))), Manual),
        row("v_pk_max_f16", CDNA, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| max(m, Signals, a, b))), Copied("gfx942")),
        row("v_pk_min_f16", CDNA, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| min(m, Signals, a, b))), Copied("gfx942")),
        row("v_pk_maximum_f16", GFX1201, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| max(m, Propagates, a, b))), Manual),
        row("v_pk_minimum_f16", GFX1201, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| min(m, Propagates, a, b))), Manual),
        row("v_pk_maximum3_f16", GFX950, lanes!(|m, a: [F16; 2], b: [F16; 2], c: [F16; 2]| zip3(a, b, c, |a, b, c| max(m, Propagates, max(m, Propagates, a, b), c))), Copied("gfx1201")),
        row("v_pk_minimum3_f16", GFX950, lanes!(|m, a: [F16; 2], b: [F16; 2], c: [F16; 2]| zip3(a, b, c, |a, b, c| min(m, Propagates, min(m, Propagates, a, b), c))), Copied("gfx1201")),
    ],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T| max(m, Propagates, a, b)); "v_maximum_f32" f32, "v_maximum_f16" F16, "v_maximum_f64" f64],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T| min(m, Propagates, a, b)); "v_minimum_f32" f32, "v_minimum_f16" F16, "v_minimum_f64" f64],
    rows![ALL, Copied("gfx1201"), lanes!(|m, a: T, b: T, c: T| max(m, Propagates, max(m, Propagates, a, b), c)); "v_maximum3_f32" f32, "v_maximum3_f16" F16],
    rows![ALL, Copied("gfx1201"), lanes!(|m, a: T, b: T, c: T| min(m, Propagates, min(m, Propagates, a, b), c)); "v_minimum3_f32" f32, "v_minimum3_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| max(m, Propagates, min(m, Propagates, a, b), c)); "v_minimummaximum_f32" f32, "v_minimummaximum_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| min(m, Propagates, max(m, Propagates, a, b), c)); "v_maximumminimum_f32" f32, "v_maximumminimum_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| max(m, Propagates, a, b)); "s_maximum_f32" f32, "s_maximum_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| min(m, Propagates, a, b)); "s_minimum_f32" f32, "s_minimum_f16" F16],
    rows![ALL, Manual, lanes!(|m, a: T| whole(m, a, f64::ceil)); "v_ceil_f32" f32, "v_ceil_f16" F16, "v_ceil_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| whole(m, a, f64::floor)); "v_floor_f32" f32, "v_floor_f16" F16, "v_floor_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| whole(m, a, f64::trunc)); "v_trunc_f32" f32, "v_trunc_f16" F16, "v_trunc_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| whole(m, a, f64::round_ties_even)); "v_rndne_f32" f32, "v_rndne_f16" F16, "v_rndne_f64" f64],
    rows![GFX1201, Manual, scalar!(|m, a: T| whole(m, a, f64::ceil)); "s_ceil_f32" f32, "s_ceil_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T| whole(m, a, f64::floor)); "s_floor_f32" f32, "s_floor_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T| whole(m, a, f64::trunc)); "s_trunc_f32" f32, "s_trunc_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T| whole(m, a, f64::round_ties_even)); "s_rndne_f32" f32, "s_rndne_f16" F16],
    rows![ALL, Manual, lanes!(|m, a: T| fract(m, a)); "v_fract_f32" f32, "v_fract_f16" F16, "v_fract_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| frexp(m, a).0); "v_frexp_mant_f32" f32, "v_frexp_mant_f16" F16, "v_frexp_mant_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| frexp(m, a).1); "v_frexp_exp_i32_f32" f32, "v_frexp_exp_i32_f64" f64],
    &[row("v_frexp_exp_i16_f16", ALL, lanes!(|m, a: F16| frexp(m, a).1 as i16), Manual)],
    rows![ALL, Manual, lanes!(|m, a: T, by: i32| ldexp(m, a, by)); "v_ldexp_f32" f32, "v_ldexp_f64" f64],
    &[row("v_ldexp_f16", ALL, lanes!(|m, a: F16, by: i16| ldexp(m, a, by.into())), Manual)],
    rows![ALL, Manual, lanes!(|a: T, wanted: u32| is_class(a, wanted)).any_mode(); "v_cmp_class_f32" f32, "v_cmp_class_f64" f64],
    rows![GFX1201, Manual, lanes!(|a: T, wanted: u32| is_class(a, wanted)).any_mode(); "v_cmpx_class_f32" f32, "v_cmpx_class_f64" f64],
    rows![CDNA, Manual, lanes!(|a: T, wanted: u32| twice(is_class(a, wanted))).any_mode(); "v_cmpx_class_f32" f32, "v_cmpx_class_f64" f64],
    &[
        row("v_cmp_class_f16", ALL, lanes!(|a: F16, wanted: u16| is_class(a, wanted.into())).any_mode(), Manual),
        row("v_cmpx_class_f16", GFX1201, lanes!(|a: F16, wanted: u16| is_class(a, wanted.into())).any_mode(), Manual),
        row("v_cmpx_class_f16", CDNA, lanes!(|a: F16, wanted: u16| twice(is_class(a, wanted.into()))).any_mode(), Manual),
    ],

    &[
        // One unit on every chip we asked, whatever MODE says.
        row("v_rcp_f32 v_rcp_iflag_f32", ALL, lanes!(|a: f32| rcp(a)).any_mode(), Copied("gfx942")),
        row("v_rsq_f32", ALL, lanes!(|a: f32| rsq(a)).any_mode(), Copied("gfx942")),
        row("v_sqrt_f32", ALL, lanes!(|a: f32| sqrt(a)).any_mode(), Copied("gfx942")),
        row("v_exp_f32 v_exp_legacy_f32", ALL, lanes!(|a: f32| exp2(a)).any_mode(), Copied("gfx942")),
        row("v_log_f32", ALL, lanes!(|a: f32| log2(a)).any_mode(), Copied("gfx942")),
        row("v_log_legacy_f32", GFX950, lanes!(|a: f32| log2_legacy(a)).any_mode(), Assumed("v_log_f32 with the least number for minus infinity")),
        row("v_rcp_f16", ALL, lanes!(|m, a: F16| half(m, a, f64::recip)).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Copied("gfx942")),
        row("v_rsq_f16", ALL, lanes!(|m, a: F16| half(m, a, |x| x.sqrt().recip())).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Copied("gfx942")),
        row("v_sqrt_f16", ALL, lanes!(|m, a: F16| half(m, a, f64::sqrt)).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Copied("gfx942")),
        row("v_exp_f16", ALL, lanes!(|m, a: F16| half(m, a, f64::exp2)).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Copied("gfx942")),
        row("v_log_f16", ALL, lanes!(|m, a: F16| half(m, a, f64::log2)).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Copied("gfx942")),
        row("v_s_rcp_f32", GFX1201, scalar!(|a: f32| rcp(a)).any_mode(), Assumed("as v_rcp_f32")),
        row("v_s_rsq_f32", GFX1201, scalar!(|a: f32| rsq(a)).any_mode(), Assumed("as v_rsq_f32")),
        row("v_s_sqrt_f32", GFX1201, scalar!(|a: f32| sqrt(a)).any_mode(), Assumed("as v_sqrt_f32")),
        row("v_s_exp_f32", GFX1201, scalar!(|a: f32| exp2(a)).any_mode(), Assumed("as v_exp_f32")),
        row("v_s_log_f32", GFX1201, scalar!(|a: f32| log2(a)).any_mode(), Assumed("as v_log_f32")),
        row("v_s_rcp_f16", GFX1201, scalar!(|m, a: F16| half(m, a, f64::recip)).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Assumed("as v_rcp_f16")),
        row("v_s_rsq_f16", GFX1201, scalar!(|m, a: F16| half(m, a, |x| x.sqrt().recip())).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Assumed("as v_rsq_f16")),
        row("v_s_sqrt_f16", GFX1201, scalar!(|m, a: F16| half(m, a, f64::sqrt)).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Assumed("as v_sqrt_f16")),
        row("v_s_exp_f16", GFX1201, scalar!(|m, a: F16| half(m, a, f64::exp2)).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Assumed("as v_exp_f16")),
        row("v_s_log_f16", GFX1201, scalar!(|m, a: F16| half(m, a, f64::log2)).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Assumed("as v_log_f16")),
        // Within 2^-24.5 of it on gfx1201 (measured for rcp and sqrt), with 34 or 35 bits.
        row("v_rcp_f64", ALL, lanes!(|a: f64| settle(rough(a.recip()), [a])).any_mode(), Assumed("the nearest of 26 bits")),
        row("v_rsq_f64", ALL, lanes!(|a: f64| settle(rough(a.sqrt().recip()), [a])).any_mode(), Assumed("the nearest of 26 bits")),
        row("v_sqrt_f64", ALL, lanes!(|a: f64| settle(rough(a.sqrt()), [a])).any_mode(), Assumed("the nearest of 26 bits")),
        row("v_div_fixup_f16", ALL, lanes!(|m, a: F16, den: F16, num: F16| fixup_half(m, a, den, num)).guessing(Mode::ROUNDS | Mode::SATURATE, NEAREST), Manual),
    ],
    rows![GFX1201, Manual, lanes!(|m, a: T, den: T, num: T| scale(m, a, den, num, true)).guessing(Mode::ROUNDS, NEAREST); "v_div_scale_f32" f32, "v_div_scale_f64" f64],
    // A signaling NaN is handed on as it is (measured on gfx942 for f32).
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, den: T, num: T| scale(m, a, den, num, false)).guessing(Mode::ROUNDS, NEAREST); "v_div_scale_f32" f32, "v_div_scale_f64" f64],
    rows![ALL, Copied("gfx942"), lanes!(|m, a: T, b: T, c: T, back: bool| fmas(m, a, b, c, back)).guessing(Mode::ROUNDS, NEAREST); "v_div_fmas_f32" f32, "v_div_fmas_f64" f64],
    rows![ALL, Copied("gfx942"), lanes!(|m, a: T, den: T, num: T| fixup(m, a, den, num)).guessing(Mode::ROUNDS, NEAREST); "v_div_fixup_f32" f32, "v_div_fixup_f64" f64],

];

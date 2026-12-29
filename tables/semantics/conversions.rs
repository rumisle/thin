//! From one format to another.

use super::*;

/// fp8 and bf8 as the target has them, with other formats and a scale.
macro_rules! bytes {
    ($targets:expr, $known:expr, $fp8:expr, $bf8:expr; $($sem:expr; $fp8_name:literal $bf8_name:literal),+ $(,)?) => {
        &[$(
            row($fp8_name, $targets, { const F: format::Format = $fp8; small($sem) }, $known),
            row($bf8_name, $targets, { const F: format::Format = $bf8; small($sem) }, $known),
        )+]
    };
}

/// Those without a scale.
macro_rules! unscaled {
    ($targets:expr, $fp8:expr, $bf8:expr) => {
        bytes![$targets, Manual, $fp8, $bf8;
            lanes!(|m, a: u8| up::<f32>(m, F, a.into(), ONE)); "v_cvt_f32_fp8" "v_cvt_f32_bf8",
            lanes!(|m, a: u16| two(a, 8).map(|a| up::<f32>(m, F, a, ONE))); "v_cvt_pk_f32_fp8" "v_cvt_pk_f32_bf8",
            lanes!(|m, a: f32, b: f32| pair(down(m, F, a, ONE), down(m, F, b, ONE), 8) as u32); "v_cvt_pk_fp8_f32" "v_cvt_pk_bf8_f32",
            lanes!(|m, a: f32, noise: u32| down_with_noise(m, F, a, noise, ONE)); "v_cvt_sr_fp8_f32" "v_cvt_sr_bf8_f32",
        ]
    };
}

/// 32 numbers at once, to codes of six bits and from them.
macro_rules! sixes {
    ($($s:literal $f:expr),+) => {
        &[$(
            row(concat!("v_cvt_scalef32_2xpk16_", $s, "_f32"), GFX950, wide!(pack_6::<f32>, $f, Into6::InTurns), Manual),
            row(concat!("v_cvt_scalef32_pk32_", $s, "_f16"), GFX950, wide!(pack_6::<F16>, $f, Into6::Nearest), Manual),
            row(concat!("v_cvt_scalef32_pk32_", $s, "_bf16"), GFX950, wide!(pack_6::<Bf16>, $f, Into6::Nearest), Manual),
            row(concat!("v_cvt_scalef32_sr_pk32_", $s, "_f32"), GFX950, wide!(pack_6::<f32>, $f, Into6::Noisy), Manual),
            row(concat!("v_cvt_scalef32_sr_pk32_", $s, "_f16"), GFX950, wide!(pack_6::<F16>, $f, Into6::Noisy), Manual),
            row(concat!("v_cvt_scalef32_sr_pk32_", $s, "_bf16"), GFX950, wide!(pack_6::<Bf16>, $f, Into6::Noisy), Manual),
            row(concat!("v_cvt_scalef32_pk32_f32_", $s), GFX950, wide!(unpack_6::<f32>, $f), Manual),
            row(concat!("v_cvt_scalef32_pk32_f16_", $s), GFX950, wide!(unpack_6::<F16>, $f), Manual),
            row(concat!("v_cvt_scalef32_pk32_bf16_", $s), GFX950, wide!(unpack_6::<Bf16>, $f), Manual),
        )+]
    };
}

pub static ROWS: &[&[Row]] = &[
    rows![ALL, Manual, lanes!(|m, a: T| read(m, a) as i32); "v_cvt_i32_f32" f32, "v_cvt_i32_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| read(m, a) as u32); "v_cvt_u32_f32" f32, "v_cvt_u32_f64" f64],
    &[
        row("v_cvt_i16_f16", ALL, lanes!(|m, a: F16| read(m, a).wide() as i16), Manual),
        row("v_cvt_u16_f16", ALL, lanes!(|m, a: F16| read(m, a).wide() as u16), Manual),
        row("s_cvt_i32_f32", GFX1201, scalar!(|m, a: f32| read(m, a) as i32), Manual),
        row("s_cvt_u32_f32", GFX1201, scalar!(|m, a: f32| read(m, a) as u32), Manual),
        row("v_cvt_floor_i32_f32 v_cvt_flr_i32_f32", ALL, lanes!(|m, a: f32| floor(read(m, a), 0.0)), Copied("gfx942")),
        row("v_cvt_nearest_i32_f32 v_cvt_rpi_i32_f32", ALL, lanes!(|m, a: f32| floor(read(m, a), 0.5)), Copied("gfx942")),
        row("v_cvt_f16_i16", ALL, lanes!(|m, a: i16| convert::whole::<F16>(m, a.into())), Manual),
        row("v_cvt_f16_u16", ALL, lanes!(|m, a: u16| convert::whole::<F16>(m, a.into())), Manual),
        row("v_cvt_f32_i32", ALL, lanes!(|m, a: i32| convert::whole::<f32>(m, a.into())), Manual),
        row("v_cvt_f32_u32", ALL, lanes!(|m, a: u32| convert::whole::<f32>(m, a.into())), Manual),
        row("v_cvt_f64_i32", ALL, lanes!(|a: i32| f64::from(a)).any_mode(), Manual),
        row("v_cvt_f64_u32", ALL, lanes!(|a: u32| f64::from(a)).any_mode(), Manual),
        row("s_cvt_f32_i32", GFX1201, scalar!(|m, a: i32| convert::whole::<f32>(m, a.into())), Manual),
        row("s_cvt_f32_u32", GFX1201, scalar!(|m, a: u32| convert::whole::<f32>(m, a.into())), Manual),
        row("v_cvt_f32_ubyte0", ALL, lanes!(|a: u32| (a & 0xFF) as f32).any_mode(), Manual),
        row("v_cvt_f32_ubyte1", ALL, lanes!(|a: u32| (a >> 8 & 0xFF) as f32).any_mode(), Manual),
        row("v_cvt_f32_ubyte2", ALL, lanes!(|a: u32| (a >> 16 & 0xFF) as f32).any_mode(), Manual),
        row("v_cvt_f32_ubyte3", ALL, lanes!(|a: u32| (a >> 24) as f32).any_mode(), Manual),
        row("v_cvt_off_f32_i4", ALL, lanes!(|a: u32| ((a << 28) as i32 >> 28) as f32 / 16.0).any_mode(), Manual),
        row("v_cvt_i32_i16", GFX1201, lanes!(|a: i16| i32::from(a)), Manual),
        row("v_cvt_u32_u16", GFX1201, lanes!(|a: u16| u32::from(a)), Manual),
        row("v_cvt_pk_i16_i32", ALL, lanes!(|a: i32, b: i32| [clipped(a, -32768, 32767) as u16, clipped(b, -32768, 32767) as u16]), Manual),
        row("v_cvt_pk_u16_u32", ALL, lanes!(|a: u32, b: u32| [a.min(0xFFFF) as u16, b.min(0xFFFF) as u16]), Manual),
        row("v_cvt_pk_norm_i16_f32 v_cvt_pknorm_i16_f32", ALL, lanes!(|a: f32, b: f32| [part(a, true, 32767.0) as i16, part(b, true, 32767.0) as i16]).any_mode().guessing(Mode::FIELDS, NEAREST), Copied("gfx942")),
        row("v_cvt_pk_norm_u16_f32 v_cvt_pknorm_u16_f32", ALL, lanes!(|a: f32, b: f32| [part(a, false, 65535.0) as u16, part(b, false, 65535.0) as u16]).any_mode().guessing(Mode::FIELDS, NEAREST), Copied("gfx942")),
        row("v_cvt_pk_norm_i16_f16 v_cvt_pknorm_i16_f16", ALL, lanes!(|a: F16, b: F16| [part(a, true, 32767.0) as i16, part(b, true, 32767.0) as i16]).any_mode().guessing(Mode::FIELDS, NEAREST), Assumed("as from f32")),
        row("v_cvt_pk_norm_u16_f16 v_cvt_pknorm_u16_f16", ALL, lanes!(|a: F16, b: F16| [part(a, false, 65535.0) as u16, part(b, false, 65535.0) as u16]).any_mode().guessing(Mode::FIELDS, NEAREST), Assumed("as from f32")),
        row("v_cvt_norm_i16_f16", ALL, lanes!(|a: F16| part(a, true, 32767.0) as i16).any_mode().guessing(Mode::FIELDS, NEAREST), Assumed("as from f32")),
        row("v_cvt_norm_u16_f16", ALL, lanes!(|a: F16| part(a, false, 65535.0) as u16).any_mode().guessing(Mode::FIELDS, NEAREST), Assumed("as from f32")),
        row("v_cvt_pk_u8_f32", ALL, lanes!(|a: f32, at: u32, rest: u32| {
            let shift = 8 * (at & 3);
            rest & !(0xFF << shift) | u32::from(a.round_ties_even() as u8) << shift
        }).any_mode().guessing(Mode::FIELDS, NEAREST), Manual),
        row("v_cvt_f16_f32", ALL, lanes!(|m, a: f32| to::<f32, F16>(m, a)), Manual),
        row("v_cvt_f32_f16", ALL, lanes!(|m, a: F16| to::<F16, f32>(m, a)), Manual),
        row("v_cvt_f32_f64", ALL, lanes!(|m, a: f64| to::<f64, f32>(m, a)), Manual),
        row("v_cvt_f64_f32", ALL, lanes!(|m, a: f32| to::<f32, f64>(m, a)), Manual),
        row("s_cvt_f16_f32", GFX1201, scalar!(|m, a: f32| to::<f32, F16>(m, a)), Manual),
        row("s_cvt_f32_f16", GFX1201, scalar!(|m, a: F16| to::<F16, f32>(m, a)), Manual),
        row("s_cvt_hi_f32_f16", GFX1201, scalar!(|m, a: [F16; 2]| to::<F16, f32>(m, a[1])), Manual),
        row("v_cvt_pk_f16_f32", GFX950, lanes!(|m, a: f32, b: f32| [to::<f32, F16>(m, a), to(m, b)]), Manual),
        row("v_cvt_pk_rtz_f16_f32 v_cvt_pkrtz_f16_f32", ALL, lanes!(|m, a: f32, b: f32| [toward_zero(m, a), toward_zero(m, b)]), Manual),
        row("s_cvt_pk_rtz_f16_f32", GFX1201, scalar!(|m, a: f32, b: f32| [toward_zero(m, a), toward_zero(m, b)]), Manual),
        row("v_cvt_f32_bf16", GFX950, lanes!(|m, a: Bf16| to::<Bf16, f32>(m, a)), Assumed("a NaN comes out quieted")),
        row("v_cvt_pk_bf16_f32", GFX950, lanes!(|m, a: f32, b: f32| [to::<f32, Bf16>(m, a), to(m, b)]), Assumed("rounding and NaNs as for f16")),
        row("v_cvt_sr_f16_f32", GFX950, lanes!(|a: f32, noise: u32| with_noise::<F16>(a, noise)).any_mode().guessing(Mode::FIELDS, CUT).keeps(), Manual),
        row("v_cvt_sr_bf16_f32", GFX950, lanes!(|a: f32, noise: u32| with_noise::<Bf16>(a, noise)).any_mode().guessing(Mode::FIELDS, CUT).keeps(), Manual),
        row("v_pack_b32_f16", ALL, lanes!(|a: F16, b: F16| [settle(a, [a]), settle(b, [b])]).any_mode().guessing(Mode::FIELDS, "it moves subnormals as they are"), Copied("gfx1201")),
    ],
    unscaled!(GFX1201, E4M3, E5M2), unscaled!(GFX942, E4M3_FNUZ, E5M2_FNUZ), unscaled!(GFX950, E4M3, E5M2),
    bytes![GFX950, Manual, E4M3, E5M2;
        lanes!(|m, a: u8, by: u32| up::<f32>(m, F, a.into(), by)); "v_cvt_scalef32_f32_fp8" "v_cvt_scalef32_f32_bf8",
        lanes!(|m, a: u8, by: u32| up::<F16>(m, F, a.into(), by)).keeps(); "v_cvt_scalef32_f16_fp8" "v_cvt_scalef32_f16_bf8",
        lanes!(|m, a: u16, by: u32| two(a, 8).map(|a| up::<f32>(m, F, a, by))); "v_cvt_scalef32_pk_f32_fp8" "v_cvt_scalef32_pk_f32_bf8",
        lanes!(|m, a: u16, by: u32| two(a, 8).map(|a| up::<F16>(m, F, a, by))); "v_cvt_scalef32_pk_f16_fp8" "v_cvt_scalef32_pk_f16_bf8",
        lanes!(|m, a: u16, by: u32| two(a, 8).map(|a| up::<Bf16>(m, F, a, by))); "v_cvt_scalef32_pk_bf16_fp8" "v_cvt_scalef32_pk_bf16_bf8",
        lanes!(|m, a: f32, b: f32, by: u32| pair(down(m, F, a, by), down(m, F, b, by), 8) as u32); "v_cvt_scalef32_pk_fp8_f32" "v_cvt_scalef32_pk_bf8_f32",
        lanes!(|m, a: [F16; 2], by: u32| pair(down(m, F, a[0], by), down(m, F, a[1], by), 8) as u32); "v_cvt_scalef32_pk_fp8_f16" "v_cvt_scalef32_pk_bf8_f16",
        lanes!(|m, a: [Bf16; 2], by: u32| pair(down(m, F, a[0], by), down(m, F, a[1], by), 8) as u32); "v_cvt_scalef32_pk_fp8_bf16" "v_cvt_scalef32_pk_bf8_bf16",
        lanes!(|m, a: f32, noise: u32, by: u32| down_with_noise(m, F, a, noise, by)); "v_cvt_scalef32_sr_fp8_f32" "v_cvt_scalef32_sr_bf8_f32",
        lanes!(|m, a: F16, noise: u32, by: u32| down_with_noise(m, F, a, noise, by)); "v_cvt_scalef32_sr_fp8_f16" "v_cvt_scalef32_sr_bf8_f16",
        lanes!(|m, a: Bf16, noise: u32, by: u32| down_with_noise(m, F, a, noise, by)); "v_cvt_scalef32_sr_fp8_bf16" "v_cvt_scalef32_sr_bf8_bf16",
    ],
    &[
        row("v_cvt_scalef32_pk_f32_fp4", GFX950, small(lanes!(|m, a: u8, by: u32| two(a.into(), 4).map(|a| up::<f32>(m, E2M1, a, by)))), Manual),
        row("v_cvt_scalef32_pk_f16_fp4", GFX950, small(lanes!(|m, a: u8, by: u32| two(a.into(), 4).map(|a| up::<F16>(m, E2M1, a, by)))), Manual),
        row("v_cvt_scalef32_pk_bf16_fp4", GFX950, small(lanes!(|m, a: u8, by: u32| two(a.into(), 4).map(|a| up::<Bf16>(m, E2M1, a, by)))), Manual),
        row("v_cvt_scalef32_pk_fp4_f32", GFX950, small(lanes!(|m, a: f32, b: f32, by: u32| pair(down(m, E2M1, a, by), down(m, E2M1, b, by), 4) as u32)), Manual),
        row("v_cvt_scalef32_pk_fp4_f16", GFX950, small(lanes!(|m, a: [F16; 2], by: u32| pair(down(m, E2M1, a[0], by), down(m, E2M1, a[1], by), 4) as u32)), Manual),
        row("v_cvt_scalef32_pk_fp4_bf16", GFX950, small(lanes!(|m, a: [Bf16; 2], by: u32| pair(down(m, E2M1, a[0], by), down(m, E2M1, a[1], by), 4) as u32)), Manual),
    ],
    rows![GFX950, Manual, small(lanes!(|m, a: [T; 2], noise: u32, by: u32| {
        let [lo, hi] = [(a[0], noise), (a[1], next_noise(noise))].map(|(a, noise)| down_with_noise(m, E2M1, a, noise, by));
        pair(lo, hi, 4) as u32
    })); "v_cvt_scalef32_sr_pk_fp4_f32" f32, "v_cvt_scalef32_sr_pk_fp4_f16" F16, "v_cvt_scalef32_sr_pk_fp4_bf16" Bf16],
    sixes!["fp6" E2M3, "bf6" E3M2],
];

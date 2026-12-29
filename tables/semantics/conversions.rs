//! From one format to another.
//!
//! `_sr`: noise is added below the last bit that stays, and the rest cut. `_scalef32`: over a power of
//! two, or times it, that is the exponent of an f32. Formats under 16 bits are rounded to the nearest
//! whatever MODE says; its FP16_OVFL makes the largest number of what is too large for them.

use super::*;

const CUT: &str = "it adds its noise and cuts, and keeps subnormals, whatever MODE says";

impl Row {
    /// This, to or from a format under 16 bits.
    const fn small(self) -> Row {
        self.guessing(Mode::SUBNORMALS, "a flush does not reach the subnormals of formats under 16 bits")
    }
}

/// `rest` with `x` as its byte `at`.
fn into_byte(rest: u32, at: u32, x: u8) -> u32 {
    let shift = 8 * (at % 4);
    rest & !(0xFF << shift) | u32::from(x) << shift
}

/// To or from fp8 and bf8: `F` is what the target has for them, IEEE's kind or gfx942's `FNUZ`.
macro_rules! bytes {
    (@all $what:tt $fp8:literal $bf8:literal) => { &[
        bytes!(@one $fp8 E4M3 $what).on(&["gfx1201", "gfx950"]),
        bytes!(@one $bf8 E5M2 $what).on(&["gfx1201", "gfx950"]),
        bytes!(@one $fp8 E4M3_FNUZ $what).on(GFX942),
        bytes!(@one $bf8 E5M2_FNUZ $what).on(GFX942),
    ] };
    (@one $name:literal $f:ident [$($sem:tt)+]) => {{
        const F: Format = $f;
        op!(@one $name [] [$($sem)+]).small()
    }};
    ($fp8:literal $bf8:literal => $($what:tt)+) => { bytes!(@all [$($what)+] $fp8 $bf8) };
}

pub static ROWS: &[&[Row]] = &[
    op!("v_cvt_i32_f32" f32, "v_cvt_i32_f64" f64, "s_cvt_i32_f32" f32 => |m, a: T| read(m, a) as i32),
    op!("v_cvt_u32_f32" f32, "v_cvt_u32_f64" f64, "s_cvt_u32_f32" f32 => |m, a: T| read(m, a) as u32),
    op!("v_cvt_i16_f16" => |m, a: F16| read(m, a).wide() as i16),
    op!("v_cvt_u16_f16" => |m, a: F16| read(m, a).wide() as u16),
    op!("v_cvt_floor_i32_f32 v_cvt_flr_i32_f32" => |m, a: f32| floor(read(m, a), 0.0); copied("gfx942")),
    op!("v_cvt_nearest_i32_f32 v_cvt_rpi_i32_f32" => |m, a: f32| floor(read(m, a), 0.5); copied("gfx942")),
    op!("v_cvt_f16_i16" i16, "v_cvt_f16_u16" u16 => |m, a: T| convert::whole::<F16>(m, a.into())),
    op!("v_cvt_f32_i32" i32, "v_cvt_f32_u32" u32, "s_cvt_f32_i32" i32, "s_cvt_f32_u32" u32 => |m, a: T| convert::whole::<f32>(m, a.into())),
    op!("v_cvt_f64_i32" i32, "v_cvt_f64_u32" u32 => |a: T| f64::from(a); any_mode()),
    op!("v_cvt_f32_ubyte0" => |a: u32| (a & 0xFF) as f32; any_mode()),
    op!("v_cvt_f32_ubyte1" => |a: u32| (a >> 8 & 0xFF) as f32; any_mode()),
    op!("v_cvt_f32_ubyte2" => |a: u32| (a >> 16 & 0xFF) as f32; any_mode()),
    op!("v_cvt_f32_ubyte3" => |a: u32| (a >> 24) as f32; any_mode()),
    op!("v_cvt_off_f32_i4" => |a: u32| ((a << 28) as i32 >> 28) as f32 / 16.0; any_mode()),
    op!("v_cvt_i32_i16" => |a: i16| i32::from(a)),
    op!("v_cvt_u32_u16" => |a: u16| u32::from(a)),
    op!("v_cvt_pk_i16_i32" => |a: i32, b: i32| [clipped(a, -32768, 32767) as u16, clipped(b, -32768, 32767) as u16]),
    op!("v_cvt_pk_u16_u32" => |a: u32, b: u32| [a.min(0xFFFF) as u16, b.min(0xFFFF) as u16]),
    // From -1 or 0 to 1, as that part of the largest.
    op!("v_cvt_pk_norm_i16_f32 v_cvt_pknorm_i16_f32" => |a: f32, b: f32| [a, b].map(|x| part(x, true, 32767.0) as i16); any_mode().guessing(Mode::ROUNDS, NEAREST).copied("gfx942")),
    op!("v_cvt_pk_norm_u16_f32 v_cvt_pknorm_u16_f32" => |a: f32, b: f32| [a, b].map(|x| part(x, false, 65535.0) as u16); any_mode().guessing(Mode::ROUNDS, NEAREST).copied("gfx942")),
    op!("v_cvt_pk_norm_i16_f16" => |m, a: F16, b: F16| [a, b].map(|x| part(read(m, x), true, 32767.0) as i16); on(GFX1201)),
    op!("v_cvt_pknorm_i16_f16" => |a: F16, b: F16| [a, b].map(|x| part(x, true, 32767.0) as i16); any_mode().guessing(Mode::ROUNDS, NEAREST).assumed("as from f32")),
    op!("v_cvt_pk_norm_u16_f16" => |m, a: F16, b: F16| [a, b].map(|x| part(read(m, x), false, 65535.0) as u16); on(GFX1201)),
    op!("v_cvt_pknorm_u16_f16" => |a: F16, b: F16| [a, b].map(|x| part(x, false, 65535.0) as u16); any_mode().guessing(Mode::ROUNDS, NEAREST).assumed("as from f32")),
    op!("v_cvt_norm_i16_f16" => |m, a: F16| part(read(m, a), true, 32767.0) as i16; on(GFX1201)),
    op!("v_cvt_norm_i16_f16" => |a: F16| part(a, true, 32767.0) as i16; any_mode().guessing(Mode::ROUNDS, NEAREST).assumed("as from f32").on(CDNA)),
    op!("v_cvt_norm_u16_f16" => |m, a: F16| part(read(m, a), false, 65535.0) as u16; on(GFX1201)),
    op!("v_cvt_norm_u16_f16" => |a: F16| part(a, false, 65535.0) as u16; any_mode().guessing(Mode::ROUNDS, NEAREST).assumed("as from f32").on(CDNA)),
    op!("v_cvt_pk_u8_f32" => |m, a: f32, at: u32, rest: u32| into_byte(rest, at, byte(m, a)); on(GFX1201)),
    op!("v_cvt_pk_u8_f32" => |a: f32, at: u32, rest: u32| into_byte(rest, at, a.round_ties_even() as u8); any_mode().guessing(Mode::ROUNDS, NEAREST).on(CDNA)),

    op!("v_cvt_f16_f32" f32, "s_cvt_f16_f32" f32 => |m, a: T| to::<T, F16>(m, a)),
    op!("v_cvt_f32_f16" F16, "v_cvt_f32_f64" f64, "s_cvt_f32_f16" F16 => |m, a: T| to::<T, f32>(m, a)),
    op!("s_cvt_hi_f32_f16" => |m, a: [F16; 2]| to::<F16, f32>(m, a[1]); constants(F16::FORMAT, true)),
    op!("v_cvt_f64_f32" => |m, a: f32| to::<f32, f64>(m, a)),
    op!("v_cvt_pk_f16_f32" => |m, a: f32, b: f32| [to::<f32, F16>(m, a), to(m, b)]),
    op!("v_cvt_pk_rtz_f16_f32" f32, "s_cvt_pk_rtz_f16_f32" f32 => |m, a: T, b: T| [toward_zero(m, a), toward_zero(m, b)]; unclamped()),
    op!("v_cvt_pkrtz_f16_f32" => |m, a: f32, b: f32| [toward_zero(m, a), toward_zero(m, b)]),
    op!("v_cvt_f32_bf16" => |m, a: Bf16| to::<Bf16, f32>(m, a); assumed("a NaN comes out quieted")),
    op!("v_cvt_pk_bf16_f32" => |m, a: f32, b: f32| [to::<f32, Bf16>(m, a), to(m, b)]; assumed("rounding and NaNs as for f16")),
    op!("v_cvt_sr_f16_f32" => |a: f32, noise: u32| with_noise::<F16>(a, noise); any_mode().guessing(Mode::FIELDS, CUT).keeps()),
    op!("v_cvt_sr_bf16_f32" => |a: f32, noise: u32| with_noise::<Bf16>(a, noise); any_mode().guessing(Mode::FIELDS, CUT).keeps()),
    op!("v_pack_b32_f16" => |m, a: F16, b: F16| [a, b].map(|x| settle(read(m, x), [x])); on(GFX1201)),
    op!("v_pack_b32_f16" => |a: F16, b: F16| [settle(a, [a]), settle(b, [b])]; any_mode().guessing(Mode::FIELDS, "it moves subnormals as they are").on(CDNA).copied("gfx1201")),

    bytes!("v_cvt_f32_fp8" "v_cvt_f32_bf8" => |m, a: u8| up::<f32>(m, F, a.into(), ONE)),
    bytes!("v_cvt_pk_f32_fp8" "v_cvt_pk_f32_bf8" => |m, a: u16| two(a, 8).map(|a| up::<f32>(m, F, a, ONE))),
    bytes!("v_cvt_pk_fp8_f32" "v_cvt_pk_bf8_f32" => |m, a: f32, b: f32| pair(down(m, F, a, ONE), down(m, F, b, ONE), 8) as u32),
    bytes!("v_cvt_sr_fp8_f32" "v_cvt_sr_bf8_f32" => |m, a: f32, noise: u32| down_with_noise(m, F, a, noise, ONE)),
    bytes!("v_cvt_scalef32_f32_fp8" "v_cvt_scalef32_f32_bf8" => |m, a: u8, by: u32| up::<f32>(m, F, a.into(), by)),
    bytes!("v_cvt_scalef32_f16_fp8" "v_cvt_scalef32_f16_bf8" => |m, a: u8, by: u32| up::<F16>(m, F, a.into(), by); keeps()),
    bytes!("v_cvt_scalef32_pk_f32_fp8" "v_cvt_scalef32_pk_f32_bf8" => |m, a: u16, by: u32| two(a, 8).map(|a| up::<f32>(m, F, a, by))),
    bytes!("v_cvt_scalef32_pk_f16_fp8" "v_cvt_scalef32_pk_f16_bf8" => |m, a: u16, by: u32| two(a, 8).map(|a| up::<F16>(m, F, a, by))),
    bytes!("v_cvt_scalef32_pk_bf16_fp8" "v_cvt_scalef32_pk_bf16_bf8" => |m, a: u16, by: u32| two(a, 8).map(|a| up::<Bf16>(m, F, a, by))),
    bytes!("v_cvt_scalef32_pk_fp8_f32" "v_cvt_scalef32_pk_bf8_f32" => |m, a: f32, b: f32, by: u32| pair(down(m, F, a, by), down(m, F, b, by), 8) as u32),
    bytes!("v_cvt_scalef32_pk_fp8_f16" "v_cvt_scalef32_pk_bf8_f16" => |m, a: [F16; 2], by: u32| pair(down(m, F, a[0], by), down(m, F, a[1], by), 8) as u32),
    bytes!("v_cvt_scalef32_pk_fp8_bf16" "v_cvt_scalef32_pk_bf8_bf16" => |m, a: [Bf16; 2], by: u32| pair(down(m, F, a[0], by), down(m, F, a[1], by), 8) as u32),
    bytes!("v_cvt_scalef32_sr_fp8_f32" "v_cvt_scalef32_sr_bf8_f32" => |m, a: f32, noise: u32, by: u32| down_with_noise(m, F, a, noise, by)),
    bytes!("v_cvt_scalef32_sr_fp8_f16" "v_cvt_scalef32_sr_bf8_f16" => |m, a: F16, noise: u32, by: u32| down_with_noise(m, F, a, noise, by)),
    bytes!("v_cvt_scalef32_sr_fp8_bf16" "v_cvt_scalef32_sr_bf8_bf16" => |m, a: Bf16, noise: u32, by: u32| down_with_noise(m, F, a, noise, by)),

    op!("v_cvt_scalef32_pk_f32_fp4" f32, "v_cvt_scalef32_pk_f16_fp4" F16, "v_cvt_scalef32_pk_bf16_fp4" Bf16 => |m, a: u8, by: u32| two(a.into(), 4).map(|a| up::<T>(m, E2M1, a, by)); small()),
    op!("v_cvt_scalef32_pk_fp4_f32" => |m, a: f32, b: f32, by: u32| pair(down(m, E2M1, a, by), down(m, E2M1, b, by), 4) as u32; small()),
    op!("v_cvt_scalef32_pk_fp4_f16" F16, "v_cvt_scalef32_pk_fp4_bf16" Bf16 => |m, a: [T; 2], by: u32| pair(down(m, E2M1, a[0], by), down(m, E2M1, a[1], by), 4) as u32; small()),
    op!("v_cvt_scalef32_sr_pk_fp4_f32" f32, "v_cvt_scalef32_sr_pk_fp4_f16" F16, "v_cvt_scalef32_sr_pk_fp4_bf16" Bf16 => |m, a: [T; 2], noise: u32, by: u32| {
        let [lo, hi] = [(a[0], noise), (a[1], next_noise(noise))].map(|(a, noise)| down_with_noise(m, E2M1, a, noise, by));
        pair(lo, hi, 4) as u32
    }; small()),

    // 32 numbers at once, side by side in six registers.
    op!("v_cvt_scalef32_2xpk16_fp6_f32" => across pack_6::<f32>(E2M3, Into6::InTurns); small()),
    op!("v_cvt_scalef32_2xpk16_bf6_f32" => across pack_6::<f32>(E3M2, Into6::InTurns); small()),
    op!("v_cvt_scalef32_pk32_fp6_f16" F16, "v_cvt_scalef32_pk32_fp6_bf16" Bf16 => across pack_6::<T>(E2M3, Into6::Nearest); small()),
    op!("v_cvt_scalef32_pk32_bf6_f16" F16, "v_cvt_scalef32_pk32_bf6_bf16" Bf16 => across pack_6::<T>(E3M2, Into6::Nearest); small()),
    op!("v_cvt_scalef32_sr_pk32_fp6_f32" f32, "v_cvt_scalef32_sr_pk32_fp6_f16" F16, "v_cvt_scalef32_sr_pk32_fp6_bf16" Bf16 => across pack_6::<T>(E2M3, Into6::Noisy); small()),
    op!("v_cvt_scalef32_sr_pk32_bf6_f32" f32, "v_cvt_scalef32_sr_pk32_bf6_f16" F16, "v_cvt_scalef32_sr_pk32_bf6_bf16" Bf16 => across pack_6::<T>(E3M2, Into6::Noisy); small()),
    op!("v_cvt_scalef32_pk32_f32_fp6" f32, "v_cvt_scalef32_pk32_f16_fp6" F16, "v_cvt_scalef32_pk32_bf16_fp6" Bf16 => across unpack_6::<T>(E2M3); small()),
    op!("v_cvt_scalef32_pk32_f32_bf6" f32, "v_cvt_scalef32_pk32_f16_bf6" F16, "v_cvt_scalef32_pk32_bf16_bf6" Bf16 => across unpack_6::<T>(E3M2); small()),
];

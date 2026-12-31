//! Conversions between formats, and between floats and integers.

use super::float::{invalid, is_nan, read, settle, Float, Mode, F16};
use super::format::{odd, Env, Format, Kind, Round, Value, F32, NEAREST};

/// `x` as a `To`. A NaN keeps its sign and as much of its payload as there is room for.
#[inline(always)]
pub fn to<From: Float, To: Float>(m: Mode, x: From) -> To {
    let y = if m.is_default() {
        To::nearest(x.wide())
    } else {
        rounded(m, x, m.env(To::FORMAT))
    };
    if is_nan(x) {
        nan(x)
    } else {
        y
    }
}

/// An operand that is an f32, or if `half` the F16 in its low half, as an f32.
#[inline(always)]
pub fn mixed(m: Mode, x: [u16; 2], half: u32) -> f32 {
    if half != 0 {
        to(m, F16(x[0]))
    } else {
        f32::from_bits(u32::from(x[1]) << 16 | u32::from(x[0]))
    }
}

/// `x` as the F16 toward zero.
pub fn toward_zero(m: Mode, x: f32) -> F16 {
    let round = Round::ToZero;
    let y = rounded(
        m,
        x,
        Env {
            round,
            ..m.env(F16::FORMAT)
        },
    );
    if is_nan(x) {
        nan(x)
    } else {
        y
    }
}

fn rounded<From: Float, To: Float>(m: Mode, x: From, env: Env) -> To {
    let x = From::FORMAT.decode(read(m, x).code());
    To::of(To::FORMAT.encode(x, env))
}

/// `x` as a `To`, `noise` added below the last bit, then cut: as many bits as an f32 has more.
pub fn with_noise<To: Float>(x: f32, noise: u32) -> To {
    if is_nan(x) {
        return nan(x);
    }
    let round = Round::Random(taken(noise, To::FORMAT));
    To::of(To::FORMAT.encode(F32.decode(x.code()), Env { round, ..NEAREST }))
}

/// The bits of `noise` that count for `f`: its first.
fn taken(noise: u32, f: Format) -> u32 {
    noise & (u32::MAX << (32 - (F32.frac - f.frac)))
}

/// The NaN `x`, quieted, as a `To`.
#[inline(always)]
fn nan<From: Float, To: Float>(x: From) -> To {
    let (from, to) = (From::FORMAT, To::FORMAT);
    let payload = x.code() << (64 - from.frac) >> (64 - to.frac);
    let sign = if x.code() & from.zero(true) != 0 {
        to.zero(true)
    } else {
        0
    };
    To::of(sign | to.inf(false) | 1 << (to.frac - 1) | payload)
}

/// A whole number as a `T`.
#[inline(always)]
pub fn whole<T: Float>(m: Mode, x: i64) -> T {
    if m.is_default() {
        // (None has more than 32 bits.)
        T::nearest(x as f64)
    } else {
        let sig = u128::from(x.unsigned_abs());
        let kind = if x == 0 {
            Kind::Zero
        } else {
            Kind::Number { sig, exp: 0 }
        };
        T::of(T::FORMAT.encode(Value { neg: x < 0, kind }, m.env(T::FORMAT)))
    }
}

/// The greatest whole number not above `x`; a NaN is the end of the range its sign says.
#[inline(always)]
pub fn floor(x: f32, up: f64) -> i32 {
    if !x.is_nan() {
        (x.wide() + up).floor() as i32
    } else if x.is_sign_negative() {
        i32::MIN
    } else {
        i32::MAX
    }
}

/// `x` from -1 (0 if not `signed`) to 1 as that part of `most`.
#[inline(always)]
pub fn part<T: Float>(x: T, signed: bool, most: f64) -> i32 {
    let least = if signed { -1.0 } else { 0.0 };
    (x.wide().clamp(least, 1.0) * most).round_ties_even() as i32
}

/// `x` as a whole number from 0 to 255, rounded as MODE says.
#[inline(always)]
pub fn byte(m: Mode, x: f32) -> u8 {
    let x = read(m, x);
    let whole = match m.env(F32).round {
        Round::Up => x.ceil(),
        Round::Down => x.floor(),
        Round::ToZero => x.trunc(),
        _ => x.round_ties_even(),
    };
    whole as u8
}

// ---------------------------------------------------------------- small formats

/// 2 to how much a scale stands for: the exponent of an f32. None for that of its infinity.
#[inline(always)]
fn scale(x: u32) -> Option<i32> {
    match x >> F32.frac & 0xFF {
        0xFF => None,
        stored => Some(stored as i32 - F32.bias),
    }
}

/// 1, as a scale.
pub const ONE: u32 = 0x3F80_0000;

/// How MODE has a small format rounded: it says only what becomes of what is too large.
#[inline(always)]
fn small(m: Mode, round: Round) -> Env {
    Env {
        round,
        saturate: m.0 & Mode::SATURATE != 0,
        ..NEAREST
    }
}

/// The code of `x` over a scale.
#[inline(always)]
pub fn down<T: Float>(m: Mode, f: Format, x: T, by: u32) -> u32 {
    match scale(by) {
        Some(by) if m.is_default() => f.nearest(odd(x.wide() * power(-by))),
        _ => down_exactly(f, x, by, small(m, Round::Nearest)),
    }
}

/// [`down`] as [`with_noise`].
pub fn down_with_noise<T: Float>(m: Mode, f: Format, x: T, noise: u32, by: u32) -> u32 {
    down_exactly(f, x, by, small(m, Round::Random(taken(noise, f))))
}

fn down_exactly<T: Float>(f: Format, x: T, by: u32, env: Env) -> u32 {
    let x = T::FORMAT.decode(x.code());
    let x = match scale(by) {
        Some(by) => x.scaled(-by),
        None => Value {
            kind: Kind::Nan,
            ..x
        },
    };
    f.encode(x, env) as u32
}

/// What a code stands for, times a scale.
#[inline(always)]
pub fn up<T: Float>(m: Mode, f: Format, code: u32, by: u32) -> T {
    let Some(by) = scale(by) else {
        return invalid();
    };
    let x = f.widen(code);
    let y = if m.is_default() {
        T::nearest(f64::from(x) * power(by))
    } else {
        let x = f.decode(code.into()).scaled(by);
        T::of(T::FORMAT.encode(x, small(m, Round::Nearest)))
    };
    settle(y, [])
}

#[inline(always)]
fn power(of_two: i32) -> f64 {
    f64::from_bits(((of_two + 1023) as u64) << 52)
}

/// The next noise after `x`, of a shift register.
#[inline(always)]
pub fn next_noise(x: u32) -> u32 {
    x << 1 ^ if x >> 31 == 1 { 197 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::super::float::Bf16;
    use super::super::format::{E2M1, E4M3, E4M3_FNUZ, E5M2};
    use super::*;

    const M: Mode = Mode::DEFAULT;
    const SATURATING: Mode = Mode(0xF0 | Mode::SATURATE);

    #[test]
    fn a_nan_keeps_what_there_is_room_for() {
        let x = f32::from_bits(0xFF81_2345);
        assert_eq!(to::<_, F16>(M, x).0, 0xFE09);
        assert_eq!(to::<_, Bf16>(M, x).0, 0xFFC1);
        assert_eq!(to::<_, f64>(M, x).to_bits(), 0xFFF8_2468_A000_0000);
        assert_eq!(to::<_, f32>(M, F16(0x7C01)).to_bits(), 0x7FC0_2000);
        assert_eq!(with_noise::<F16>(x, 0).0, 0xFE09);
    }

    #[test]
    fn an_f16_from_an_f32() {
        assert_eq!(to::<_, F16>(M, 65520f32).0, 0x7C00);
        assert_eq!(to::<_, F16>(SATURATING, 65520f32).0, 0x7BFF);
        assert_eq!(to::<_, F16>(SATURATING, f32::INFINITY).0, 0x7C00);
        assert_eq!(toward_zero(M, -65520f32).0, 0xFBFF);
        assert_eq!(toward_zero(M, 1.9995117f32).0, 0x3FFF);
        // The subnormals of f16 have the f64 fields of MODE.
        assert_eq!(to::<_, F16>(Mode(0x30), 1e-6f32).0, 0);
    }

    #[test]
    fn whole_numbers() {
        assert_eq!(whole::<f32>(M, 0x7FFF_FFFF), 2f32.powi(31));
        assert_eq!(whole::<f32>(Mode(0xF3), 0x7FFF_FFFF), 2_147_483_520.0);
        assert_eq!(whole::<F16>(M, 65520).0, 0x7C00);
        assert_eq!(
            (floor(-1.5, 0.0), floor(-1.5, 0.5), floor(-f32::NAN, 0.0)),
            (-2, -1, i32::MIN)
        );
        assert_eq!(part(2f32, false, 65535.0), 65535);
        assert_eq!(part(-0.5f32, true, 32767.0), -16384);
        assert_eq!(part(f32::NAN, true, 32767.0), 0);
    }

    #[test]
    fn small_codes() {
        let two = 2f32.to_bits();
        assert_eq!(down(M, E4M3, 1f32, ONE), 0x38);
        assert_eq!(down(M, E4M3, 1f32, two), 0x30);
        assert_eq!(down(M, E4M3, 1e9f32, ONE), 0x7F);
        assert_eq!(down(SATURATING, E4M3, f32::NEG_INFINITY, ONE), 0xFE);
        assert_eq!(down(SATURATING, E5M2, f32::INFINITY, ONE), 0x7C);
        assert_eq!(down(M, E4M3_FNUZ, -0f32, ONE), 0);
        assert_eq!(down(M, E2M1, -1f32, f32::INFINITY.to_bits()), 0xF);
        assert_eq!(up::<f32>(M, E4M3, 0x38, two), 2.0);
        assert_eq!(up::<f32>(M, E4M3, 0x7F, ONE).to_bits(), 0xFFC0_0000);
        assert_eq!(up::<F16>(M, E5M2, 0x7B, two).0, 0x7C00);
        assert_eq!(up::<F16>(SATURATING, E5M2, 0x7B, two).0, 0x7BFF);
        assert_eq!(up::<F16>(SATURATING, E5M2, 0x7C, two).0, 0x7C00);
        // Noise carries from where it fills the bits cut off.
        assert_eq!(down_with_noise(M, E4M3, 1.0625f32, 0x7FFF_FFFF, ONE), 0x38);
        assert_eq!(down_with_noise(M, E4M3, 1.0625f32, 0x8000_0000, ONE), 0x39);
    }
}

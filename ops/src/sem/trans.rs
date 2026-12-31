//! Reciprocals, roots, logarithms and powers: the chip's f32 unit bit for bit, and the f16 ones.
//!
//! The f32 unit is within one last place, not the nearest. It takes the top bits of the fraction to
//! choose a cubic and computes that in fixed point, each term cut to its own width (found by AMD's
//! rocjitsu, MIT). Whatever MODE says it reads a subnormal as a zero and gives a zero for one.

use super::float::{invalid, read, settle, write, Float, Mode, F16};

#[path = "../../../tables/measured/trans.rs"]
#[rustfmt::skip]
mod measured;
use measured::{Cubic, EXP, LOG, LOG_ABOVE, LOG_BELOW, RCP, RCP_OFF, RSQ, RSQ_OFF, SQRT, SQRT_OFF};

const ONE: u32 = 0x3F80_0000;
const INF: u32 = 0x7F80_0000;
const SIGN: u32 = 1 << 31;
const FRAC: u32 = (1 << 23) - 1;

/// What an f32 is to the unit.
enum Input {
    /// A NaN: what comes out of it.
    Nan(f32),
    /// A zero or a subnormal.
    Zero,
    Inf,
    /// A normal number: its exponent and fraction.
    Number(i32, u32),
}

#[inline(always)]
fn input(x: f32) -> Input {
    let size = x.to_bits() & !SIGN;
    if size > INF {
        Input::Nan(settle(x, [x]))
    } else if size == INF {
        Input::Inf
    } else if size <= FRAC {
        Input::Zero
    } else {
        Input::Number((size >> 23) as i32 - 127, size & FRAC)
    }
}

/// `x / 2^shift` to the nearest even.
#[inline(always)]
fn round(x: u64, shift: u32) -> u64 {
    let half = 1 << (shift - 1);
    (x + half - 1 + (x >> shift & 1)) >> shift
}

/// [`round`] to 24 bits at most.
#[inline(always)]
fn round24(x: u64, shift: u32) -> u64 {
    if x >> (shift + 24) == 0 {
        round(x, shift)
    } else {
        round(x, shift + 1) * 2
    }
}

/// `code`, one up or down where `off` has `key`.
fn corrected(code: u32, key: u32, off: &[u32]) -> u32 {
    let at = off.partition_point(|&e| e >> 1 < key);
    match off.get(at) {
        Some(&e) if e >> 1 == key => code - 1 + 2 * (e & 1),
        _ => code,
    }
}

/// `code * 2^by`, a zero if that is subnormal.
fn scaled(code: u32, by: i32) -> f32 {
    if (code >> 23) as i32 + by <= 0 {
        0.0
    } else {
        f32::from_bits(code.wrapping_add_signed(by << 23))
    }
}

/// The code of a function that falls, by one of `rows` for each 2^18 of `key`. `point`: bits the
/// linear term has too many.
#[inline(always)]
fn falling(rows: &[Cubic], key: u32, point: u32) -> u32 {
    let [c0, c1, c2, c3] = rows[(key >> 18) as usize].map(u64::from);
    let f = u64::from(key & 0x3_FFFF);
    let linear = round24(c1 * f, point);
    let square = u128::from(f & !1) * u128::from(f & !1);
    let bent = ((u128::from((c2 << 18) - c3 * f) * square) >> 51) as u64;
    let units = (c0 << (18 - point)) - linear + (bent << (15 - point));
    0x3E80_0000 + ((units + (1 << (19 - point))) >> (20 - point)) as u32
}

/// 1/x.
pub fn rcp(x: f32) -> f32 {
    let size = match input(x) {
        Input::Nan(nan) => return nan,
        Input::Zero => f32::INFINITY,
        Input::Inf => 0.0,
        Input::Number(exp, frac) => {
            scaled(corrected(falling(&RCP, frac, 14), frac, &RCP_OFF), -exp)
        }
    };
    size.copysign(x)
}

/// 1/sqrt(x); that of a zero has its sign.
pub fn rsq(x: f32) -> f32 {
    match input(x) {
        Input::Nan(nan) => nan,
        Input::Zero => f32::INFINITY.copysign(x),
        _ if x < 0.0 => invalid(),
        Input::Inf => 0.0,
        Input::Number(exp, frac) => {
            let key = (exp as u32 & 1) << 23 | frac;
            scaled(
                corrected(falling(&RSQ, key, 13), key, &RSQ_OFF),
                -(exp >> 1),
            )
        }
    }
}

/// sqrt(x).
pub fn sqrt(x: f32) -> f32 {
    match input(x) {
        Input::Nan(nan) => nan,
        Input::Zero => 0f32.copysign(x),
        _ if x < 0.0 => invalid(),
        Input::Inf => x,
        Input::Number(exp, frac) => {
            let key = (exp as u32 & 1) << 23 | frac;
            scaled(corrected(rising(key), key, &SQRT_OFF), exp >> 1)
        }
    }
}

/// The code of sqrt from 1 to 4.
fn rising(key: u32) -> u32 {
    let [c0, c1, c2, c3] = SQRT[(key >> 19) as usize].map(i64::from);
    let f = i64::from(key & 0x7_FFFF);
    let p = c1 * f;
    let linear = (p + (1 << if p >> 40 == 0 { 15 } else { 16 })) >> 17;
    let square = ((f & !3) * (f & !3)) >> 14;
    let bent = ((c2 << 8) + ((256 - c3 * f) >> 10)) * square;
    let bent = match bent >> 47 {
        0 => ((1 << 22) - bent) >> 23,
        _ => (((1 << 23) - bent) >> 24) * 2,
    };
    let units = (c0 << 22) + (linear << 19) + (bent << 12);
    ONE + round(units as u64, 24) as u32
}

/// 2^x.
pub fn exp2(x: f32) -> f32 {
    let (exp, frac) = match input(x) {
        Input::Nan(nan) => return nan,
        Input::Inf => (128, 0),
        Input::Zero => return 1.0,
        Input::Number(exp, frac) => (exp, frac),
    };
    if exp < -24 {
        return 1.0;
    } else if x >= 128.0 {
        return f32::INFINITY;
    } else if x < -126.0 {
        return 0.0;
    }
    // 29 bits behind the point.
    let sig = i64::from(frac | 1 << 23);
    let size = if exp >= -6 {
        sig << (exp + 6)
    } else {
        sig >> -(exp + 6)
    };
    let phase = if x < 0.0 { !size } else { size };
    let [c0, c1, c2, c3] = EXP[(phase >> 24 & 31) as usize].map(u64::from);
    let f = phase as u64 & 0xFF_FFFF;
    let linear = c1 * f;
    let linear = match linear >> 47 {
        0 => round(linear, 23) >> 1,
        _ => round(linear, 24),
    };
    let square = ((f >> 6) * (f >> 6)) >> 12;
    let bent = round24(round((c2 << 7) + c3 * (f >> 6), 7) * square, 23);
    let sum = round(((c0 + linear) << 8) + bent, 13);
    f32::from_bits((((phase >> 29) + 126) * (1 << 23) + sum as i64) as u32)
}

/// log2(x).
pub fn log2(x: f32) -> f32 {
    match input(x) {
        Input::Nan(nan) => nan,
        Input::Zero => f32::NEG_INFINITY,
        _ if x < 0.0 => invalid(),
        Input::Inf => x,
        Input::Number(0, 0) => 0.0,
        Input::Number(-1, frac) if frac >= 0x7C_0000 => log2_below_one(FRAC + 1 - frac),
        Input::Number(0, frac) if frac < 0x4_0000 => log2_above_one(frac),
        Input::Number(exp, frac) => log2_elsewhere(exp, frac),
    }
}

/// `sig / 2^point` cut to 24 bits, `more` than that added first by the size of the last of them.
#[inline(always)]
fn cut(neg: bool, sig: u64, point: u32, more: impl Fn(u64) -> u64) -> f32 {
    let last = 63 - sig.leading_zeros() - 23;
    let cut = (sig + more(1 << last)) >> last;
    // (A carry out of the fraction makes the exponent one greater.)
    let exp = u64::from(last + 23 + 126 - point);
    f32::from_bits(u32::from(neg) << 31 | ((exp << 23) + cut) as u32)
}

/// How far a distance from 1 is moved left, by fours, to keep its bits.
#[inline(always)]
fn moved(distance: u32) -> u32 {
    18u32.saturating_sub(32 - distance.leading_zeros()) & !3
}

/// The quadratic coefficient with the cubic term in it.
#[inline(always)]
fn bend(c2: u64, c3: u64, f: u64) -> u64 {
    round((c2 << 22) - c3 * (2 * f + 1), 22)
}

/// log2(1 - k/2^24).
fn log2_below_one(k: u32) -> f32 {
    let [c0, c1, c2, c3] = LOG_BELOW[(k >> 17).min(1) as usize].map(u64::from);
    let by = moved(k);
    let k = u64::from(k);
    let kept = |x: u64, bits: u32| x >> (bits.saturating_sub(by)) << bits.saturating_sub(by);
    let bent = round((c2 << 22) + c3 * (k - 1), 22) * kept(k * k, 12);
    let bent = bent.div_ceil(1 << (38 - by)) << (16 - by);
    let sum = (kept(2 * c1 * k, 14) << 2) + bent - (c0 << 16);
    cut(true, sum, 50, |last| last - 1)
}

/// log2(1 + i/2^23).
fn log2_above_one(i: u32) -> f32 {
    let [c0, c1, c2, c3] = LOG_ABOVE[(i >> 16).min(2) as usize].map(u64::from);
    let by = moved(i);
    let i = u64::from(i);
    let linear = (c1 * (i << by)) >> 13 << 2;
    let bent = round24(bend(c2, c3, i) * (((i << by) * i) >> 12), 23);
    cut(false, c0 + linear - bent, 35 + by, |last| last)
}

fn log2_elsewhere(exp: i32, frac: u32) -> f32 {
    let row = match frac >> 17 {
        3 => 32,
        half => half >> 1,
    };
    let [c0, c1, c2, c3] = LOG[row as usize].map(u64::from);
    let f = u64::from(frac & 0x3_FFFF);
    let bent = round24(bend(c2, c3, f) * ((f * f) >> 12), 23);
    let sum = ((c0 + ((c1 * f) >> 16)) << 5) - bent;
    let sum = (i64::from(exp) << 35) + sum as i64;
    let neg = sum < 0;
    cut(
        neg,
        sum.unsigned_abs(),
        35,
        |last| if neg { last - 1 } else { 0 },
    )
}

/// [`log2`], but the least number for a zero or a subnormal.
pub fn log2_legacy(x: f32) -> f32 {
    match input(x) {
        Input::Zero => f32::MIN,
        _ => log2(x),
    }
}

/// An f16 function: the nearest to the exact value.
#[inline(always)]
pub fn half(m: Mode, x: F16, f: impl Fn(f64) -> f64) -> F16 {
    let x = read(m, x);
    settle(write(m, F16::nearest(f(x.wide()))), [x])
}

/// `x` rounded to 26 bits: about as far from the exact result as the f64 approximations are.
pub fn rough(x: f64) -> f64 {
    const DROPPED: u64 = (1 << 27) - 1;
    if x.is_finite() {
        f64::from_bits((x.to_bits() + DROPPED / 2 + 1) & !DROPPED)
    } else {
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Unary = fn(f32) -> f32;

    /// One in 4099 of all inputs, by a sum over the results of thin 0.1's emulator, which agreed with
    /// a gfx1201 on every one.
    #[test]
    fn as_the_chip() {
        let functions: [(Unary, u64); 5] = [
            (rcp, 0x28fd_395b_c36c_1c34),
            (rsq, 0xd98f_0eda_440a_8dba),
            (sqrt, 0x3868_efc1_2b55_8aa4),
            (exp2, 0x07ad_9849_a33a_6e3c),
            (log2, 0x7b23_71c1_4e1f_6e58),
        ];
        for (n, (f, want)) in functions.into_iter().enumerate() {
            let sum = (0..1u64 << 32).step_by(4099).fold(0u64, |sum, x| {
                let y = f(f32::from_bits(x as u32)).to_bits();
                (sum ^ u64::from(y)).wrapping_mul(0x0000_0100_0000_01B3)
            });
            assert_eq!(sum, want, "{n}");
        }
    }

    #[test]
    fn halves() {
        let bits = |x, f: fn(f64) -> f64| half(Mode::DEFAULT, F16(x), f).0;
        assert_eq!(bits(0x0001, f64::recip), 0x7C00);
        assert_eq!(bits(0x4200, f64::recip), 0x3555);
        assert_eq!(bits(0xBC00, f64::sqrt), 0xFE00);
        assert_eq!(bits(0xC900, f64::exp2), 0x1400);
        assert_eq!(bits(0xFD01, f64::log2), 0xFF01);
    }
}

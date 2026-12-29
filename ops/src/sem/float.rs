//! Float arithmetic: the host's where MODE is at its default, exact and rounded once elsewhere.
//!
//! A NaN among the operands comes out quieted, the first of them; an invalid operation gives the
//! format's own ([`Format::nan`]).

use std::cmp::Ordering;
use std::ops::{Add, Mul};

use super::format::{self, odd, Env, Format, Kind, Round, Value};

/// The MODE register: how f32 is rounded and its subnormals treated (and bf16's), and how f16 and
/// f64.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mode(pub u32);

impl Mode {
    /// To the nearest even, subnormals kept, and NaNs as IEEE 754 has them.
    pub const DEFAULT: Mode = Mode(0xF0 | Mode::NANS);
    /// The fields arithmetic reads: rounding, subnormals, and the one that keeps an f16 finite.
    pub const FIELDS: u32 = Mode::SATURATE | 0xFF;
    /// The fields of rounding.
    pub const ROUNDS: u32 = 0xF;
    /// The fields of subnormals.
    pub const SUBNORMALS: u32 = 0xF0;
    /// CDNA's two of NaNs; other chips do as if they were set.
    pub const NANS: u32 = Mode::CLAMPS | Mode::SIGNALS;
    /// A clamp makes 0 of a NaN.
    pub const CLAMPS: u32 = 1 << 8;
    /// `max` and `min` give a NaN that signals, not the other operand.
    pub const SIGNALS: u32 = 1 << 9;
    /// An f16 that would be infinite, but of an infinity, is the largest number.
    pub const SATURATE: u32 = 1 << 23;
    /// Vector instructions are passed over.
    pub const SKIPS: u32 = 1 << 28;

    /// Whether arithmetic is as the host does it.
    #[inline(always)]
    pub const fn is_default(self) -> bool {
        self.0 & (Mode::FIELDS | Mode::NANS) == Mode::DEFAULT.0
    }

    /// This, but rounding to the nearest.
    pub const fn nearest(self) -> Mode {
        Mode(self.0 & !0xF)
    }

    /// What it asks of an op on numbers of `f`.
    pub fn env(self, f: Format) -> Env {
        let by = if f == format::F16 || f == format::F64 {
            2
        } else {
            0
        };
        let (round, kept) = (self.0 >> by & 3, self.0 >> (4 + by));
        Env {
            round: [Round::Nearest, Round::Up, Round::Down, Round::ToZero][round as usize],
            flush_in: kept & 1 == 0,
            flush_out: kept & 2 == 0,
            saturate: f == format::F16 && self.0 & Mode::SATURATE != 0,
        }
    }
}

/// A float type.
pub trait Float: Copy {
    /// Its format.
    const FORMAT: Format;
    /// Its bits.
    fn code(self) -> u64;
    /// The number of these bits.
    fn of(code: u64) -> Self;
    /// Its value.
    fn wide(self) -> f64;
    /// The nearest to a value, of two as near the even one.
    fn nearest(value: f64) -> Self;
}

/// One that instructions compute in.
pub trait Real: Float + PartialOrd + Add<Output = Self> + Mul<Output = Self> {
    /// `self * by + more`, rounded once to the nearest even.
    fn fused(self, by: Self, more: Self) -> Self;
}

/// binary16.
#[derive(Clone, Copy, Debug)]
pub struct F16(pub u16);

/// bfloat16: converted, never computed in.
#[derive(Clone, Copy, Debug)]
pub struct Bf16(pub u16);

macro_rules! float {
    ($t:ty, $format:expr, |$x:ident| $code:expr, |$c:ident| $of:expr, $wide:expr, $nearest:expr) => {
        impl Float for $t {
            const FORMAT: Format = $format;
            #[inline(always)]
            fn code(self) -> u64 {
                let $x = self;
                $code
            }
            #[inline(always)]
            fn of($c: u64) -> $t {
                $of
            }
            #[inline(always)]
            fn wide(self) -> f64 {
                $wide(self)
            }
            #[inline(always)]
            fn nearest(value: f64) -> $t {
                $nearest(value)
            }
        }
    };
}

float!(
    f32,
    format::F32,
    |x| x.to_bits().into(),
    |c| f32::from_bits(c as u32),
    f64::from,
    |x| x as f32
);
float!(
    f64,
    format::F64,
    |x| x.to_bits(),
    |c| f64::from_bits(c),
    |x| x,
    |x| x
);
float!(
    F16,
    format::F16,
    |x| x.0.into(),
    |c| F16(c as u16),
    |x: F16| x.single().into(),
    |x| F16::round(odd(x))
);
float!(
    Bf16,
    format::BF16,
    |x| x.0.into(),
    |c| Bf16(c as u16),
    |x: Bf16| f32::from_bits(u32::from(x.0) << 16).into(),
    |x| Bf16(format::BF16.nearest(odd(x)) as u16)
);

impl F16 {
    #[inline(always)]
    fn single(self) -> f32 {
        format::F16.widen(self.0.into())
    }

    #[inline(always)]
    fn round(x: f32) -> F16 {
        F16(format::F16.nearest(x) as u16)
    }
}

impl Real for f32 {
    #[inline(always)]
    fn fused(self, by: f32, more: f32) -> f32 {
        self.mul_add(by, more)
    }
}

impl Real for f64 {
    #[inline(always)]
    fn fused(self, by: f64, more: f64) -> f64 {
        self.mul_add(by, more)
    }
}

impl Real for F16 {
    #[inline(always)]
    fn fused(self, by: F16, more: F16) -> F16 {
        // The product is exact; what the sum loses is seen in its last bit.
        let (product, more) = (self.single() * by.single(), more.single());
        let sum = product + more;
        let there = sum - product;
        let lost = (product - (sum - there)) + (more - there);
        // (Neither where the sum is infinite.)
        let (above, below) = (lost > 0.0, lost < 0.0);
        let past = if sum > 0.0 { below } else { above };
        let toward_zero = sum.to_bits() - u32::from(past);
        F16::round(f32::from_bits(toward_zero | u32::from(above || below)))
    }
}

// (binary32 has more than twice the bits: rounded there first, a sum or a product is the same.)
impl Add for F16 {
    type Output = F16;
    #[inline(always)]
    fn add(self, other: F16) -> F16 {
        F16::round(self.single() + other.single())
    }
}

impl Mul for F16 {
    type Output = F16;
    #[inline(always)]
    fn mul(self, other: F16) -> F16 {
        F16::round(self.single() * other.single())
    }
}

impl PartialEq for F16 {
    #[inline(always)]
    fn eq(&self, other: &F16) -> bool {
        self.single() == other.single()
    }
}

impl PartialOrd for F16 {
    #[inline(always)]
    fn partial_cmp(&self, other: &F16) -> Option<Ordering> {
        self.single().partial_cmp(&other.single())
    }
}

// ---------------------------------------------------------------- bits

/// Whether `x` is a NaN.
#[inline(always)]
pub fn is_nan<T: Float>(x: T) -> bool {
    T::FORMAT.is_nan(x.code())
}

#[inline(always)]
fn is_negative<T: Float>(x: T) -> bool {
    x.code() & T::FORMAT.zero(true) != 0
}

/// The NaN `x`, no longer signaling.
#[inline(always)]
pub fn quiet<T: Float>(x: T) -> T {
    T::of(x.code() | 1 << (T::FORMAT.frac - 1))
}

#[inline(always)]
fn signals<T: Float>(x: T) -> bool {
    is_nan(x) && x.code() != quiet(x).code()
}

/// What an invalid operation gives.
#[inline(always)]
pub fn invalid<T: Float>() -> T {
    T::of(T::FORMAT.nan())
}

/// `x` with its sign flipped, a NaN's too.
#[inline(always)]
pub fn neg<T: Float>(x: T) -> T {
    T::of(x.code() ^ T::FORMAT.zero(true))
}

/// `x` without its sign.
#[inline(always)]
pub fn abs<T: Float>(x: T) -> T {
    T::of(x.code() & !T::FORMAT.zero(true))
}

/// The result `r` of an op on `operands`: if a NaN, the one it is on the hardware.
#[inline(always)]
pub fn settle<T: Float, const N: usize>(r: T, operands: [T; N]) -> T {
    let first = (operands.into_iter().rev()).fold(invalid(), |nan, x| match is_nan(x) {
        true => quiet(x),
        false => nan,
    });
    if is_nan(r) {
        first
    } else {
        r
    }
}

/// `x` as an op reads it: under some MODEs a subnormal is a zero.
#[inline(always)]
pub fn read<T: Float>(m: Mode, x: T) -> T {
    if m.is_default() {
        x
    } else {
        T::of(T::FORMAT.flushed(x.code(), m.env(T::FORMAT).flush_in))
    }
}

/// `x` as an op that hands it on writes it: under some MODEs a subnormal is a zero.
#[inline(always)]
pub fn write<T: Float>(m: Mode, x: T) -> T {
    if m.is_default() {
        x
    } else {
        T::of(T::FORMAT.flushed(x.code(), m.env(T::FORMAT).flush_out))
    }
}

/// An op's result under any MODE, from the exact values of its operands.
fn exact<T: Float, const N: usize>(
    m: Mode,
    operands: [T; N],
    op: impl Fn([Value; N], Round) -> Value,
) -> T {
    let env = m.env(T::FORMAT);
    let operands = operands.map(|x| read(m, x));
    let value = op(operands.map(|x| T::FORMAT.decode(x.code())), env.round);
    settle(T::of(T::FORMAT.encode(value, env)), operands)
}

// ---------------------------------------------------------------- arithmetic

/// `a + b`.
#[inline(always)]
pub fn add<T: Real>(m: Mode, a: T, b: T) -> T {
    if m.is_default() {
        settle(a + b, [a, b])
    } else {
        exact(m, [a, b], |[a, b], round| a.plus(b, round))
    }
}

/// `a * b`.
#[inline(always)]
pub fn mul<T: Real>(m: Mode, a: T, b: T) -> T {
    if m.is_default() {
        settle(a * b, [a, b])
    } else {
        exact(m, [a, b], |[a, b], _| a.times(b))
    }
}

/// `a * b`, 0 if either is.
#[inline(always)]
pub fn mul_zero_wins<T: Real>(m: Mode, a: T, b: T) -> T {
    let zero = T::of(0);
    if read(m, a) == zero || read(m, b) == zero {
        zero
    } else {
        mul(m, a, b)
    }
}

/// `a * b + c`, rounded once. The product is made before `c` is looked at: if it is invalid, a NaN
/// in `c` is not seen.
#[inline(always)]
pub fn fma<T: Real>(m: Mode, a: T, b: T, c: T) -> T {
    if m.is_default() {
        settle(a.fused(b, c), [a, b, seen(a, b, c)])
    } else {
        let [x, y, z] = [a, b, c].map(|x| read(m, x));
        exact(m, [x, y, seen(x, y, z)], |[a, b, c], round| {
            a.times(b).plus(c, round)
        })
    }
}

/// `c`, or a zero where `a * b` is zero times infinity.
#[inline(always)]
fn seen<T: Real>(a: T, b: T, c: T) -> T {
    let [zero, inf] = [0, T::FORMAT.inf(false)];
    let (a, b) = (abs(a).code(), abs(b).code());
    if (a == zero && b == inf) || (a == inf && b == zero) {
        T::of(zero)
    } else {
        c
    }
}

/// [`fma`] rounded once to an F16.
#[inline(always)]
pub fn fma_half(m: Mode, a: f32, b: f32, c: f32) -> F16 {
    let [a, b, c] = [a, b, c].map(|x| read(m, x));
    // Exact, as for an F16's own; the bit that says the sum goes on is binary64's last.
    let (product, more) = (a.wide() * b.wide(), c.wide());
    let sum = product + more;
    let there = sum - product;
    let lost = (product - (sum - there)) + (more - there);
    let (above, below) = (lost > 0.0, lost < 0.0);
    let past = if sum > 0.0 { below } else { above };
    let toward_zero = sum.to_bits() - u64::from(past);
    let odd = f64::from_bits(toward_zero | u64::from(above || below));
    let half = if m.is_default() {
        F16::nearest(odd)
    } else {
        let env = m.env(F16::FORMAT);
        F16::of(F16::FORMAT.encode(format::F64.decode(odd.to_bits()), env))
    };
    let single = fma(Mode::DEFAULT, a, b, c);
    if is_nan(single) {
        super::convert::to(Mode::DEFAULT, single)
    } else {
        half
    }
}

/// `(a * b + c) * 2^by`, rounded once; `by` acts on finite operands only.
pub fn fma_scaled<T: Real>(m: Mode, a: T, b: T, c: T, by: i32) -> T {
    let [x, y, z] = [a, b, c].map(|x| read(m, x));
    exact(m, [x, y, seen(x, y, z)], |[a, b, c], round| {
        a.times(b).plus(c, round).scaled(by)
    })
}

/// `x * 2^by`.
#[inline(always)]
pub fn ldexp<T: Real>(m: Mode, x: T, by: i32) -> T {
    if m.is_default() && T::FORMAT != format::F64 {
        // Exact in binary64, and past either end of a smaller format.
        let scale = f64::from_bits(((by.clamp(-400, 400) + 1023) as u64) << 52);
        settle(T::nearest(x.wide() * scale), [x])
    } else {
        exact(m, [x], |[x], _| x.scaled(by.clamp(-5000, 5000)))
    }
}

/// `x` as a whole number, by one of the host's roundings.
#[inline(always)]
pub fn whole<T: Real>(m: Mode, x: T, how: impl Fn(f64) -> f64) -> T {
    let x = read(m, x);
    settle(T::nearest(how(x.wide())), [x])
}

/// `x - floor(x)`, below 1.
#[inline(always)]
pub fn fract<T: Real>(m: Mode, x: T) -> T {
    let one = T::nearest(1.0);
    let whole = T::nearest(read(m, x).wide().floor());
    let part = add(m, x, neg(whole));
    if part.code() == one.code() {
        T::of(one.code() - 1)
    } else {
        part
    }
}

/// The parts of `x`: a number of at least 1/2 and below 1, and the power of two it is times. A
/// zero, an infinity and a NaN are their own.
#[inline(always)]
pub fn frexp<T: Real>(m: Mode, x: T) -> (T, i32) {
    let x = read(m, x);
    let f = T::FORMAT;
    match f.decode(x.code()).kind {
        Kind::Nan => (quiet(x), 0),
        Kind::Inf | Kind::Zero => (x, 0),
        Kind::Number { sig, .. } => {
            let up = f.frac as i32 + 1 - (128 - sig.leading_zeros() as i32);
            let normal = (sig as u64) << up & ((1 << f.frac) - 1);
            let half = (f.bias as u64 - 1) << f.frac;
            let exp = (abs(x).code() >> f.frac).max(1) as i32 - (f.bias - 1) - up;
            let sign = x.code() & f.zero(true);
            (T::of(sign | half | normal), exp)
        }
    }
}

// ---------------------------------------------------------------- order

/// The greater of two numbers, +0 above -0.
#[inline(always)]
fn greater<T: Real>(a: T, b: T) -> T {
    if a > b || (a == b && is_negative(b)) {
        a
    } else {
        b
    }
}

/// The lesser of two numbers, -0 below +0.
#[inline(always)]
fn lesser<T: Real>(a: T, b: T) -> T {
    if a < b || (a == b && is_negative(a)) {
        a
    } else {
        b
    }
}

/// Which operand a NaN leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NanRule {
    /// The other one (IEEE maximumNumber); of two NaNs the first, quieted.
    Number,
    /// One that signals, quieted, if MODE says so; else as [`NanRule::Number`].
    Signals,
    /// The NaN, quieted (IEEE maximum).
    Propagates,
}

#[inline(always)]
fn choose<T: Real>(m: Mode, rule: NanRule, a: T, b: T, pick: impl Fn(T, T) -> T) -> T {
    let shows = |x: T| match rule {
        NanRule::Number => false,
        NanRule::Signals => m.0 & Mode::SIGNALS != 0 && signals(x),
        NanRule::Propagates => is_nan(x),
    };
    if shows(a) {
        quiet(a)
    } else if shows(b) {
        quiet(b)
    } else if is_nan(a) && is_nan(b) {
        quiet(a)
    } else if is_nan(a) {
        b
    } else if is_nan(b) {
        a
    } else {
        pick(a, b)
    }
}

/// The greater operand, +0 above -0.
#[inline(always)]
pub fn max<T: Real>(m: Mode, rule: NanRule, a: T, b: T) -> T {
    choose(m, rule, read(m, a), read(m, b), greater)
}

/// The lesser operand, -0 below +0.
#[inline(always)]
pub fn min<T: Real>(m: Mode, rule: NanRule, a: T, b: T) -> T {
    choose(m, rule, read(m, a), read(m, b), lesser)
}

/// The middle one of three; with a NaN among them the least, two at a time.
#[inline(always)]
pub fn med3<T: Real>(m: Mode, rule: NanRule, a: T, b: T, c: T) -> T {
    let [a, b, c] = [a, b, c].map(|x| read(m, x));
    if is_nan(a) || is_nan(b) || is_nan(c) {
        choose(m, rule, choose(m, rule, a, b, lesser), c, lesser)
    } else {
        greater(lesser(a, b), lesser(greater(a, b), c))
    }
}

/// Kept from 0 to 1; a NaN is 0.
#[inline(always)]
pub fn unit<T: Float>(x: T) -> T {
    if x.wide() >= 1.0 {
        T::nearest(1.0)
    } else if x.wide() > 0.0 {
        x
    } else {
        T::of(0)
    }
}

/// Whether `x` is of one of the classes in `wanted`: a NaN that signals, one that does not, then
/// from minus infinity up: infinite, normal, subnormal, zero, and back.
#[inline(always)]
pub fn is_class<T: Real>(x: T, wanted: u32) -> bool {
    let f = T::FORMAT;
    let size = abs(x).code();
    let from_end = if size == f.inf(false) {
        0
    } else if size >= 1 << f.frac {
        1
    } else if size > 0 {
        2
    } else {
        3
    };
    let class = if is_nan(x) {
        u32::from(!signals(x))
    } else if size != x.code() {
        2 + from_end
    } else {
        9 - from_end
    };
    wanted >> class & 1 == 1
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Bits whose exponents meet often: specials, small numbers and any.
    pub(crate) struct Codes(u64);

    impl Codes {
        pub(crate) fn new() -> Codes {
            Codes(0x9E37_79B9_7F4A_7C15)
        }

        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        pub(crate) fn one<T: Float>(&mut self) -> T {
            let f = T::FORMAT;
            let (kind, sign) = (self.next() % 16, self.next() % 2);
            let any = self.next() & (f.zero(true) - 1);
            let near = any & ((1 << f.frac) - 1) | (f.bias as u64 - 3 + self.next() % 8) << f.frac;
            let size = match kind {
                0 => 0,
                1 => f.inf(false),
                2 => f.inf(false) | any,
                3 => any & ((1 << f.frac) - 1),
                4 => f.max(),
                5 => 1 << f.frac,
                6..11 => near,
                _ => any,
            };
            T::of(size | sign << (f.bits() - 1))
        }
    }

    const NUMBER: NanRule = NanRule::Number;
    const SIGNALS: NanRule = NanRule::Signals;

    /// The native path is the exact one at the default MODE.
    fn agree<T: Real>() {
        let mut codes = Codes::new();
        let m = Mode::DEFAULT;
        for _ in 0..300_000 {
            let [a, b, c]: [T; 3] = std::array::from_fn(|_| codes.one());
            let same = |x: T, y: T| {
                let show = [a, b, c, x, y].map(|x| x.code());
                assert_eq!(x.code(), y.code(), "{:?} {show:x?}", T::FORMAT);
            };
            same(add(m, a, b), exact(m, [a, b], |[a, b], r| a.plus(b, r)));
            same(mul(m, a, b), exact(m, [a, b], |[a, b], _| a.times(b)));
            same(fma(m, a, b, c), fma_scaled(m, a, b, c, 0));
            let by = c.code() as i32 % 300;
            same(ldexp(m, a, by), exact(m, [a], |[a], _| a.scaled(by)));
        }
    }

    #[test]
    fn a_nan_that_signals_goes_by_mode() {
        let signals = f32::from_bits(0x7F80_0001);
        let of = |m| max(Mode(m), NanRule::Signals, 1.0, signals).to_bits();
        assert_eq!(of(Mode::DEFAULT.0), 0x7FC0_0001);
        assert_eq!(of(Mode::DEFAULT.0 & !Mode::SIGNALS), 1f32.to_bits());
    }

    #[test]
    fn native_is_exact() {
        agree::<f32>();
        agree::<f64>();
        agree::<F16>();
    }

    /// Up and down are the two neighbours of what lies between, and toward zero is one of them.
    #[test]
    fn directed_roundings() {
        let mut codes = Codes::new();
        let kept = |round: u32| Mode(0xF0 | round | round << 2);
        for _ in 0..200_000 {
            let [a, b, c]: [f32; 3] = std::array::from_fn(|_| codes.one());
            let [near, up, down, zero] = [0, 1, 2, 3].map(|r| fma(kept(r), a, b, c));
            if near.is_nan() {
                assert!(up.is_nan() && down.is_nan() && zero.is_nan());
                continue;
            }
            assert!(down <= near && near <= up);
            assert!(up == down || up == down.next_up(), "{a:e} {b:e} {c:e}");
            assert_eq!(zero, if down >= 0.0 { down } else { up });
            let sum = f64::from(a) * f64::from(b) + f64::from(c);
            assert!(f64::from(down).next_down() <= sum && sum <= f64::from(up).next_up());
        }
    }

    #[test]
    fn the_nan_that_comes_out() {
        let m = Mode::DEFAULT;
        let [a, b] = [0x7F80_1234, 0xFFC0_0056].map(f32::from_bits);
        let bits = |x: f32| x.to_bits();
        assert_eq!(bits(add(m, a, b)), 0x7FC0_1234);
        assert_eq!(bits(add(m, 1.0, neg(b))), 0x7FC0_0056);
        assert_eq!(bits(mul(m, 0.0, f32::INFINITY)), 0xFFC0_0000);
        assert_eq!(bits(fma(m, 0.0, f32::INFINITY, b)), 0xFFC0_0000);
        assert_eq!(bits(fma(m, 1.0, 1.0, b)), 0xFFC0_0056);
        // A subnormal read as a zero makes the product invalid.
        let flushing = Mode(0);
        let tiny = f32::from_bits(1);
        assert_eq!(bits(fma(flushing, tiny, f32::INFINITY, b)), 0xFFC0_0000);

        assert_eq!(max(m, NUMBER, a, 1.0), 1.0);
        assert_eq!(bits(max(m, NUMBER, a, b)), 0x7FC0_1234);
        assert_eq!(bits(max(m, SIGNALS, 1.0, a)), 0x7FC0_1234);
        assert_eq!(max(m, SIGNALS, b, 1.0), 1.0);
        assert_eq!(bits(max(m, NanRule::Propagates, 1.0, b)), 0xFFC0_0056);
        assert_eq!(bits(max(m, NUMBER, -0.0, 0.0)), 0);
        assert_eq!(bits(min(m, NUMBER, 0.0, -0.0)), 0x8000_0000);
        assert_eq!(bits(med3(m, NUMBER, -4.0, -0.0, 0.0)), 0x8000_0000);
        assert_eq!(med3(m, NUMBER, b, 3.0, 2.0), 2.0);
    }

    #[test]
    fn parts() {
        let m = Mode::DEFAULT;
        let mut codes = Codes::new();
        for _ in 0..100_000 {
            let x: f32 = codes.one();
            let (part, exp) = frexp(m, x);
            if x.is_finite() && x != 0.0 {
                assert!((0.5..1.0).contains(&part.abs()), "{x:e} {part}");
                assert_eq!(f64::from(part) * 2f64.powi(exp), f64::from(x));
            }
        }
        assert_eq!(fract(Mode::DEFAULT, -1e-10f32), 1.0 - 2f32.powi(-24));
        assert_eq!(fract(Mode::DEFAULT, -0.25f32), 0.75);
        assert_eq!(fract(Mode::DEFAULT, f32::INFINITY).to_bits(), 0xFFC0_0000);
        assert_eq!(whole(m, F16(0x4100), f64::round_ties_even).0, 0x4000);
        assert_eq!(whole(m, -0.3f32, f64::ceil).to_bits(), 0x8000_0000);
    }

    #[test]
    fn classes() {
        let numbers = [
            0x7F80_0001,
            0x7FC0_0000,
            0xFF80_0000,
            0xBF80_0000,
            0x8000_0001,
            0x8000_0000,
            0,
            1,
            0x3F80_0000,
            0x7F80_0000,
        ];
        for (k, bits) in numbers.into_iter().enumerate() {
            for wanted in 0..10 {
                assert_eq!(is_class(f32::from_bits(bits), 1 << wanted), wanted == k);
            }
        }
    }
}

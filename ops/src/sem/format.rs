//! Float formats as data, with one decoding and one rounding for all of them.

use std::cmp::Ordering;

/// What the codes with every exponent bit set are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Top {
    /// Infinity and NaNs.
    Ieee,
    /// Numbers, but for the last, a NaN (OCP fp8).
    LastIsNan,
    /// Numbers: the only NaN is the code of -0 (CDNA 3's fp8 and bf8).
    MinusZeroIsNan,
    /// Numbers.
    Finite,
}

/// How a number is packed into bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// Bits of exponent.
    pub exp: u32,
    /// Bits of fraction.
    pub frac: u32,
    /// What the exponent is stored with.
    pub bias: i32,
    /// The codes of the greatest exponent.
    pub top: Top,
}

const fn format(exp: u32, frac: u32, bias: i32, top: Top) -> Format {
    Format {
        exp,
        frac,
        bias,
        top,
    }
}

/// binary64.
pub const F64: Format = format(11, 52, 1023, Top::Ieee);
/// binary32.
pub const F32: Format = format(8, 23, 127, Top::Ieee);
/// bfloat16.
pub const BF16: Format = format(8, 7, 127, Top::Ieee);
/// binary16.
pub const F16: Format = format(5, 10, 15, Top::Ieee);
/// OCP fp8.
pub const E4M3: Format = format(4, 3, 7, Top::LastIsNan);
/// OCP bf8.
pub const E5M2: Format = format(5, 2, 15, Top::Ieee);
/// CDNA 3's fp8.
pub const E4M3_FNUZ: Format = format(4, 3, 8, Top::MinusZeroIsNan);
/// CDNA 3's bf8.
pub const E5M2_FNUZ: Format = format(5, 2, 16, Top::MinusZeroIsNan);
/// fp6.
pub const E2M3: Format = format(2, 3, 1, Top::Finite);
/// bf6.
pub const E3M2: Format = format(3, 2, 3, Top::Finite);
/// fp4.
pub const E2M1: Format = format(2, 1, 1, Top::Finite);

/// The exponent an e8m0 code scales by, none for its NaN.
pub const fn e8m0(code: u8) -> Option<i32> {
    match code {
        255 => None,
        _ => Some(code as i32 - 127),
    }
}

/// What a code stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Not a number.
    Nan,
    /// An infinity.
    Inf,
    /// A zero.
    Zero,
    /// `sig * 2^exp`, `sig` not 0.
    Number {
        /// The significand.
        sig: u128,
        /// Its last bit's exponent.
        exp: i32,
    },
}

/// A decoded value and its sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    /// Its sign, a zero's or a NaN's too.
    pub neg: bool,
    /// The rest.
    pub kind: Kind,
}

/// Which neighbour a result between two becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    /// The nearest, of two as near the even one.
    Nearest,
    /// The greater.
    Up,
    /// The lesser.
    Down,
    /// The one nearer zero.
    ToZero,
    /// The one toward zero of the value plus this many 2^-32nds of the gap.
    Random(u32),
}

/// How an op rounds and what it does with subnormals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Env {
    /// The rounding.
    pub round: Round,
    /// Subnormal inputs are zeros.
    pub flush_in: bool,
    /// Results that would be subnormal are zeros.
    pub flush_out: bool,
    /// What is too large becomes the largest number; an infinity stays one where there is one.
    pub saturate: bool,
}

impl Env {
    /// Subnormals kept.
    pub const fn new(round: Round) -> Env {
        Env {
            round,
            flush_in: false,
            flush_out: false,
            saturate: false,
        }
    }
}

/// What MODE says unless a kernel asks otherwise.
pub const NEAREST: Env = Env::new(Round::Nearest);

impl Format {
    /// How many bits a code has.
    #[inline(always)]
    pub const fn bits(self) -> u32 {
        1 + self.exp + self.frac
    }

    #[inline(always)]
    const fn sign(self) -> u64 {
        1 << (self.exp + self.frac)
    }

    #[inline(always)]
    const fn every_bit(self) -> u64 {
        u64::MAX >> (64 - self.bits())
    }

    #[inline(always)]
    const fn largest_exp(self) -> u64 {
        (1 << self.exp) - 1
    }

    /// The exponent of the smallest normal number.
    #[inline(always)]
    pub const fn least(self) -> i32 {
        1 - self.bias
    }

    /// The NaN an invalid operation gives.
    #[inline(always)]
    pub const fn nan(self) -> u64 {
        match self.top {
            Top::Ieee => self.sign() | self.largest_exp() << self.frac | 1 << (self.frac - 1),
            Top::LastIsNan | Top::Finite => self.every_bit(),
            Top::MinusZeroIsNan => self.sign(),
        }
    }

    /// What a NaN of that sign becomes here.
    #[inline(always)]
    const fn instead_of_nan(self, neg: bool) -> u64 {
        match self.top {
            Top::Finite => self.signed(neg, self.max()),
            _ => self.nan(),
        }
    }

    /// The largest number.
    #[inline(always)]
    pub const fn max(self) -> u64 {
        match self.top {
            Top::Ieee => (self.largest_exp() << self.frac) - 1,
            Top::LastIsNan => self.sign() - 2,
            Top::MinusZeroIsNan | Top::Finite => self.sign() - 1,
        }
    }

    /// Whether `code` is a NaN.
    #[inline(always)]
    pub const fn is_nan(self, code: u64) -> bool {
        let code = code & self.every_bit();
        match self.top {
            Top::Ieee => code & (self.sign() - 1) > self.largest_exp() << self.frac,
            Top::LastIsNan => code & (self.sign() - 1) == self.sign() - 1,
            Top::MinusZeroIsNan => code == self.sign(),
            Top::Finite => false,
        }
    }

    /// Whether `code` is a number below the normal ones, not a zero.
    #[inline(always)]
    pub const fn is_subnormal(self, code: u64) -> bool {
        let size = code & (self.sign() - 1);
        size != 0 && size < 1 << self.frac
    }

    /// `code`, a subnormal as a zero of its sign if `flush`.
    #[inline(always)]
    pub const fn flushed(self, code: u64, flush: bool) -> u64 {
        if flush && self.is_subnormal(code) {
            code & self.sign()
        } else {
            code
        }
    }

    /// `code` with `neg` as its sign.
    #[inline(always)]
    const fn signed(self, neg: bool, code: u64) -> u64 {
        if neg {
            code | self.sign()
        } else {
            code
        }
    }

    /// A zero, in a format without -0 always +0.
    #[inline(always)]
    pub const fn zero(self, neg: bool) -> u64 {
        self.signed(neg && !matches!(self.top, Top::MinusZeroIsNan), 0)
    }

    /// An infinity, or what stands for it.
    #[inline(always)]
    pub const fn inf(self, neg: bool) -> u64 {
        match self.top {
            Top::Ieee => self.signed(neg, self.largest_exp() << self.frac),
            Top::LastIsNan => self.signed(neg, self.sign() - 1),
            Top::MinusZeroIsNan => self.nan(),
            Top::Finite => self.signed(neg, self.max()),
        }
    }

    /// What `code` stands for; bits above the format's are ignored.
    pub fn decode(self, code: u64) -> Value {
        let size = code & (self.sign() - 1);
        let (exp, frac) = (size >> self.frac, size & ((1 << self.frac) - 1));
        let kind = if self.is_nan(code) {
            Kind::Nan
        } else if size == 0 {
            Kind::Zero
        } else if self.top == Top::Ieee && exp == self.largest_exp() {
            Kind::Inf
        } else {
            Kind::Number {
                sig: u128::from(frac | u64::from(exp > 0) << self.frac),
                exp: exp.max(1) as i32 - self.bias - self.frac as i32,
            }
        };
        let neg = code & self.sign() != 0;
        Value { neg, kind }
    }

    /// `code` in binary64, exact for every smaller format.
    pub fn value(self, code: u64) -> f64 {
        f64::from_bits(F64.encode(self.decode(code), NEAREST))
    }

    /// What an instruction gets for the inline constant `x`: a bf16 is the high half of its binary32
    /// (measured with 1/(2 pi), the only one that shows it).
    pub fn inline(self, x: f64) -> u64 {
        let round = match self {
            BF16 => Round::ToZero,
            _ => Round::Nearest,
        };
        self.encode(F64.decode(x.to_bits()), Env::new(round))
    }

    /// The code of a value. One that is no NaN is rounded once.
    pub fn encode(self, v: Value, env: Env) -> u64 {
        match v.kind {
            Kind::Nan => self.instead_of_nan(v.neg),
            Kind::Inf if env.saturate && self.top != Top::Ieee => self.signed(v.neg, self.max()),
            Kind::Inf => self.inf(v.neg),
            Kind::Zero => self.zero(v.neg),
            Kind::Number { sig, exp } => self.round(v.neg, sig, exp, env),
        }
    }

    /// The code of `x`, rounded once to the nearest even: [`Format::encode`] for a loop over lanes,
    /// for the formats smaller than binary32.
    #[inline(always)]
    pub fn nearest(self, x: f32) -> u32 {
        const ONE: u32 = 1 << F32.frac;
        let (size, neg) = (x.abs().to_bits(), x.is_sign_negative());
        // `x` is `sig` units of 2^(exp - 23), the result a number of units 2^shift as large.
        let stored = (size / ONE).max(1);
        let sig = size - (stored - 1) * ONE;
        let over = stored as i32 - F32.bias - self.least();
        let shift = (F32.frac - self.frac + (-over).max(0) as u32).min(F32.frac + 2);
        let half_or_less = (1 << (shift - 1)) - 1 + (sig >> shift & 1);
        let code = ((over.max(0) as u32) << self.frac) + ((sig + half_or_less) >> shift);
        let code = if x.is_nan() {
            self.instead_of_nan(neg)
        } else if x.is_infinite() || code > self.max() as u32 {
            self.inf(neg)
        } else if code == 0 {
            self.zero(neg)
        } else {
            self.signed(neg, u64::from(code))
        };
        code as u32
    }

    /// `code` in binary32, exact for every format smaller than it: [`Format::decode`] for a loop
    /// over lanes. A NaN keeps its sign and payload where the format has them, and is quiet.
    #[inline(always)]
    pub fn widen(self, code: u32) -> f32 {
        let size = code & (self.sign() - 1) as u32;
        let sign = u32::from(u64::from(code) & self.sign() != 0) << 31;
        let bits = size << (F32.frac - self.frac);
        let scale = f32::from_bits(((2 * F32.bias - self.bias) as u32) << F32.frac);
        let number = (f32::from_bits(bits) * scale).to_bits();
        let quiet = u32::from(self.is_nan(u64::from(code))) << (F32.frac - 1);
        let bits = match self.top {
            Top::Ieee if u64::from(size) >= self.inf(false) => bits | F32.inf(false) as u32 | quiet,
            Top::Ieee | Top::Finite => number,
            Top::LastIsNan | Top::MinusZeroIsNan if quiet != 0 => F32.nan() as u32,
            Top::LastIsNan | Top::MinusZeroIsNan => number,
        };
        f32::from_bits(bits | sign)
    }

    /// The code of `sig * 2^exp`, `sig` not 0, rounded once.
    fn round(self, neg: bool, sig: u128, exp: i32, env: Env) -> u64 {
        let frac = self.frac as i32;
        let top = exp + 127 - sig.leading_zeros() as i32;
        let units = |unit: i32| rounded(sig, unit - exp, neg, env.round);
        if env.flush_out && top < self.least() {
            // It is small if it is after rounding to a full fraction.
            let carried = units(top - frac) >> (frac + 1) != 0;
            if !carried || top + 1 < self.least() {
                return self.zero(neg);
            }
        }
        let unit = top.max(self.least()) - frac;
        // A carry out of the fraction adds one to the exponent, as it should.
        // (What is past the largest is so by any exponent, and binary64's code has room for few.)
        let base = (unit + frac + self.bias - 1).min(2 * self.bias + 1) as u64;
        let code = (base << self.frac) + units(unit) as u64;
        if code == 0 || (env.flush_out && code < 1 << self.frac) {
            self.zero(neg)
        } else if code <= self.max() {
            self.signed(neg, code)
        } else {
            let away = match env.round {
                Round::Nearest | Round::Random(_) => true,
                Round::Up => !neg,
                Round::Down => neg,
                Round::ToZero => false,
            };
            if away && !env.saturate {
                self.inf(neg)
            } else {
                self.signed(neg, self.max())
            }
        }
    }
}

/// `x` in binary32, with an odd last bit if it is not all there: rounding that to a smaller
/// format rounds `x`.
#[inline(always)]
pub fn odd(x: f64) -> f32 {
    let near = x as f32;
    let past = f64::from(near).abs() > x.abs();
    let toward_zero = near.to_bits() - u32::from(past);
    f32::from_bits(toward_zero | u32::from(f64::from(near) != x))
}

/// `sig / 2^shift` as a whole number.
fn rounded(sig: u128, shift: i32, neg: bool, round: Round) -> u128 {
    if shift <= 0 {
        return sig << -shift;
    }
    let shift = shift as u32;
    let (whole, rest) = match shift {
        0..=127 => (sig >> shift, sig << (128 - shift)),
        128 => (0, sig),
        _ => (0, 1),
    };
    let half = 1 << 127;
    let up = match round {
        Round::Nearest => rest > half || (rest == half && whole & 1 == 1),
        Round::Up => rest > 0 && !neg,
        Round::Down => rest > 0 && neg,
        Round::ToZero => false,
        Round::Random(noise) => rest.checked_add(u128::from(noise) << 96).is_none(),
    };
    whole + u128::from(up)
}

impl Value {
    /// With the other sign.
    pub fn negated(self) -> Value {
        Value {
            neg: !self.neg,
            ..self
        }
    }

    /// The product.
    pub fn times(self, other: Value) -> Value {
        let kind = match (self.kind, other.kind) {
            (Kind::Nan, _) | (_, Kind::Nan) => Kind::Nan,
            (Kind::Inf, Kind::Zero) | (Kind::Zero, Kind::Inf) => Kind::Nan,
            (Kind::Inf, _) | (_, Kind::Inf) => Kind::Inf,
            (Kind::Zero, _) | (_, Kind::Zero) => Kind::Zero,
            (Kind::Number { sig: a, exp: p }, Kind::Number { sig: b, exp: q }) => Kind::Number {
                sig: a * b,
                exp: p + q,
            },
        };
        let neg = self.neg != other.neg;
        Value { neg, kind }
    }

    /// The sum: exact, or with an odd last bit far below any format's that says it goes on.
    pub fn plus(self, other: Value, round: Round) -> Value {
        let nothing = Value {
            neg: round == Round::Down,
            kind: Kind::Zero,
        };
        let same_sign = self.neg == other.neg;
        let ((a, p), (b, q)) = match (self.kind, other.kind) {
            (Kind::Nan, _) => return self,
            (_, Kind::Nan) => return other,
            (Kind::Inf, Kind::Inf) if !same_sign => {
                return Value {
                    kind: Kind::Nan,
                    ..self
                }
            }
            (Kind::Zero, Kind::Zero) if !same_sign => return nothing,
            (Kind::Inf, _) | (_, Kind::Zero) => return self,
            (_, Kind::Inf) | (Kind::Zero, _) => return other,
            (Kind::Number { sig: a, exp: p }, Kind::Number { sig: b, exp: q }) => ((a, p), (b, q)),
        };
        // Both with one last bit, the greater one's first at 126.
        let first = |sig: u128, exp: i32| exp + 127 - sig.leading_zeros() as i32;
        let exp = first(a, p).max(first(b, q)) - 126;
        let shifted = |sig: u128, by: i32| match by {
            0.. => sig << by,
            -127..0 => sig >> -by | u128::from(sig << (128 + by) != 0),
            _ => 1,
        };
        let (a, b) = (shifted(a, p - exp), shifted(b, q - exp));
        let (neg, sig) = match (same_sign, a.cmp(&b)) {
            (true, _) => (self.neg, a + b),
            (false, Ordering::Greater) => (self.neg, a - b),
            (false, Ordering::Less) => (other.neg, b - a),
            (false, Ordering::Equal) => return nothing,
        };
        let kind = Kind::Number { sig, exp };
        Value { neg, kind }
    }

    /// Times `2^by`.
    pub fn scaled(self, by: i32) -> Value {
        let kind = match self.kind {
            Kind::Number { sig, exp } => Kind::Number {
                sig,
                exp: exp.saturating_add(by),
            },
            kind => kind,
        };
        Value { kind, ..self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: [Format; 9] = [
        BF16, F16, E4M3, E5M2, E4M3_FNUZ, E5M2_FNUZ, E2M3, E3M2, E2M1,
    ];

    fn codes(f: Format) -> std::ops::Range<u64> {
        0..1 << f.bits()
    }

    #[test]
    fn a_code_is_the_nearest_to_its_own_value() {
        for f in SMALL {
            for code in codes(f) {
                for round in [Round::Nearest, Round::Up, Round::Down, Round::ToZero] {
                    let back = f.encode(f.decode(code), Env::new(round));
                    let same = if f.is_nan(code) { f.nan() } else { code };
                    assert_eq!(back, same, "{f:?} {code:#x}");
                }
            }
        }
    }

    #[test]
    fn the_largest_and_the_least() {
        let most = SMALL.map(|f| f.value(f.max()));
        let bf16 = (2.0 - 2f64.powi(-7)) * 2f64.powi(127);
        let want = [
            bf16, 65504.0, 448.0, 57344.0, 240.0, 57344.0, 7.5, 28.0, 6.0,
        ];
        assert_eq!(most, want);
        let least = [E4M3, E5M2, E4M3_FNUZ, E5M2_FNUZ, E2M3, E3M2, E2M1].map(|f| f.value(1));
        assert_eq!(least, [-9, -16, -10, -17, -3, -4, -1].map(|e| 2f64.powi(e)));
    }

    /// Between any two neighbours: the three points around the middle, in every rounding.
    #[test]
    fn between_two_codes() {
        for f in SMALL {
            for low in 0..f.max() {
                let (a, b) = (f.value(low), f.value(low + 1));
                let middle = (a + b) / 2.0;
                let even = low + (low & 1);
                for (x, near) in [
                    (middle.next_down(), low),
                    (middle, even),
                    (middle.next_up(), low + 1),
                ] {
                    let to = |x: f64, round| {
                        f.encode(F64.decode(x.to_bits()), Env::new(round)) & (f.sign() - 1)
                    };
                    assert_eq!(to(x, Round::Nearest), near, "{f:?} {x}");
                    assert_eq!(to(x, Round::ToZero), low);
                    assert_eq!(to(x, Round::Up), low + 1);
                    assert_eq!(to(-x, Round::Down), low + 1);
                }
            }
        }
    }

    #[test]
    fn noise_carries_from_where_it_reaches_the_next() {
        for f in SMALL {
            for low in 0..f.max() {
                let (a, b) = (f.value(low), f.value(low + 1));
                let quarter = F64.decode((a + (b - a) / 4.0).to_bits());
                let to = |noise| f.encode(quarter, Env::new(Round::Random(noise)));
                assert_eq!((to(0), to((3 << 30) - 1), to(3 << 30)), (low, low, low + 1));
            }
        }
    }

    #[test]
    fn what_is_too_large() {
        let code = |f: Format, x: f64, saturate| {
            let env = Env {
                saturate,
                ..NEAREST
            };
            f.encode(F64.decode(x.to_bits()), env)
        };
        let inf = f64::INFINITY;
        for (f, over, clamped, infinite) in [
            (F16, 0x7C00, 0x7BFF, 0x7C00),
            (E4M3, 0x7F, 0x7E, 0x7E),
            (E5M2, 0x7C, 0x7B, 0x7C),
            (E4M3_FNUZ, 0x80, 0x7F, 0x7F),
            (E2M1, 7, 7, 7),
        ] {
            assert_eq!(code(f, 1e9, false), over, "{f:?}");
            assert_eq!(code(f, inf, false), over);
            assert_eq!(code(f, 1e9, true), clamped);
            assert_eq!(code(f, inf, true), infinite);
        }
        assert_eq!(code(E4M3, -1e9, false), 0xFF);
        // Half a gap past the largest rounds back to it.
        assert_eq!(code(E4M3, 463.0, false), 0x7E);
        assert_eq!(code(E4M3, 465.0, false), 0x7F);
    }

    #[test]
    fn the_quick_ones_agree() {
        for f in SMALL {
            for code in codes(f) {
                let quick = f64::from(f.widen(code as u32));
                let exact = f.value(code);
                assert!(quick.to_bits() == exact.to_bits() || quick.is_nan() && exact.is_nan());
                assert_eq!(quick.is_nan(), f.is_nan(code), "{f:?} {code:#x}");
            }
            for low in 0..=f.max() {
                let (a, b) = (f.value(low), f.value((low + 1).min(f.max())));
                let middle = (a + b) / 2.0;
                for x in [
                    a,
                    middle.next_down(),
                    middle,
                    middle.next_up(),
                    1.07 * a,
                    1e300,
                ] {
                    for x in [x, -x] {
                        let exact = f.encode(F64.decode(x.to_bits()), NEAREST);
                        assert_eq!(u64::from(f.nearest(odd(x))), exact, "{f:?} {x:e}");
                    }
                }
            }
            for x in [f64::INFINITY, -f64::INFINITY, f64::NAN, 1e-320, -0.0] {
                let exact = f.encode(F64.decode(x.to_bits()), NEAREST);
                assert_eq!(u64::from(f.nearest(odd(x))), exact);
            }
        }
    }

    /// gfx1201: a result is small if it still is when rounded to a full fraction.
    #[test]
    fn flushed_results() {
        let env = |round| Env {
            flush_out: true,
            ..Env::new(round)
        };
        let below = |sig: u128, exp| Value {
            neg: true,
            kind: Kind::Number { sig, exp },
        };
        // 2^-126 less an eighth and a half of the last subnormal's gap.
        let (just, more) = (below((1 << 27) - 1, -153), below((1 << 24) - 1, -150));
        assert_eq!(F32.encode(just, env(Round::Down)), 0x8080_0000);
        assert_eq!(F32.encode(more, env(Round::Down)), 0x8000_0000);
        assert_eq!(F32.encode(more, Env::new(Round::Down)), 0x8080_0000);
    }

    #[test]
    fn doubles_become_singles_as_the_host_makes_them() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Exponents around a single's.
            let bits = x & !(0x7FF << 52) | (870 + (x >> 52) % 290) << 52;
            let d = f64::from_bits(bits);
            let want = u64::from((d as f32).to_bits());
            assert_eq!(F32.encode(F64.decode(bits), NEAREST), want, "{d:e}");
        }
    }
}

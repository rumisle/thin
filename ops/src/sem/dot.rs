//! The units that add products: a dot instruction, or a step of one element of a
//! matrix instruction.
//!
//! Every input is exact in binary64, so is a product of two of them, and so is
//! any sum of a step on one grid. A unit is then a few multiplications by powers of
//! two and roundings to whole numbers, the same in every lane: which grids it
//! aligns to and what it drops there is an [`Adder`].

use std::ops::{Add, Mul};

use super::format::{
    odd, Format, BF16, E2M1, E2M3, E3M2, E4M3, E4M3_FNUZ, E5M2, E5M2_FNUZ, F16, F32, F64,
};

/// The exponent bits of binary64.
const EXPONENT: u64 = 0x7FF << 52;
/// Below every product of two inputs.
const LEAST: f64 = pow2(-900);

/// `2^e`, for `e` a normal binary64 has.
pub const fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// Four lanes: one vector register, if every function on them is inlined.
#[derive(Clone, Copy, Debug)]
pub struct Four(pub [f64; 4]);

impl Mul for Four {
    type Output = Four;
    #[inline(always)]
    fn mul(self, by: Four) -> Four {
        self.with(by, |a, b| a * b)
    }
}

impl Mul<f64> for Four {
    type Output = Four;
    #[inline(always)]
    fn mul(self, by: f64) -> Four {
        self * Four([by; 4])
    }
}

impl Add for Four {
    type Output = Four;
    #[inline(always)]
    fn add(self, b: Four) -> Four {
        self.with(b, |a, b| a + b)
    }
}

impl Four {
    /// `f` of every lane.
    #[inline(always)]
    pub fn each<T>(self, f: impl Fn(f64) -> T) -> [T; 4] {
        // (`array::map` is not always inlined.)
        let [a, b, c, d] = self.0;
        [f(a), f(b), f(c), f(d)]
    }

    #[inline(always)]
    fn map(self, f: impl Fn(f64) -> f64) -> Four {
        Four(self.each(f))
    }

    /// `f` of every lane of two.
    #[inline(always)]
    pub fn with(self, other: Four, f: impl Fn(f64, f64) -> f64) -> Four {
        let ([a, b, c, d], [e, g, h, i]) = (self.0, other.0);
        Four([f(a, e), f(b, g), f(c, h), f(d, i)])
    }

    /// The larger, `other` where this is a NaN.
    #[inline(always)]
    fn or_larger(self, other: Four) -> Four {
        self.with(other, |a, b| if a > b { a } else { b })
    }

    /// One over a power of two.
    #[inline(always)]
    fn inverse(self) -> Four {
        self.map(|x| f64::from_bits((0x7FE << 52) - x.to_bits()))
    }

    #[inline(always)]
    fn floor(self) -> Four {
        self.map(f64::floor)
    }
}

/// What the bits of an input are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Elem {
    /// A float.
    Float(Format),
    /// A binary32 whose last 13 bits are not read.
    Xf32,
    /// An integer of so many bits.
    Signed(u32),
    /// The same without a sign.
    Unsigned(u32),
}

/// Inputs of four lanes.
#[derive(Clone, Copy, Debug)]
pub struct Factor {
    /// Their values.
    pub value: Four,
    /// What products are aligned by: 2 to the exponent a float's bits say, a
    /// subnormal's that of the least normal one. A zero's is a zero, a NaN's a NaN.
    pub scale: Four,
}

impl Factor {
    /// Zeros.
    pub const ZERO: Factor = Factor {
        value: Four([0.0; 4]),
        scale: Four([0.0; 4]),
    };

    /// The input of one lane, in all four.
    #[inline(always)]
    pub fn spread(self, lane: usize) -> Factor {
        Factor {
            value: Four([self.value.0[lane]; 4]),
            scale: Four([self.scale.0[lane]; 4]),
        }
    }

    /// Times powers of two, or NaNs.
    #[inline(always)]
    pub fn times(self, by: Four) -> Factor {
        Factor {
            value: self.value * by,
            scale: self.scale * by,
        }
    }
}

impl Elem {
    /// How many bits it has.
    pub const fn bits(self) -> u32 {
        match self {
            Elem::Float(f) => f.bits(),
            Elem::Xf32 => 32,
            Elem::Signed(bits) | Elem::Unsigned(bits) => bits,
        }
    }

    /// `codes`, but zeros for a float's subnormals.
    #[inline(always)]
    pub fn flushed(self, codes: [u64; 4]) -> [u64; 4] {
        let Elem::Float(f) = self else { return codes };
        let sign = 1 << (f.bits() - 1);
        let subnormal = |x: u64| (x & (sign - 1)) >> f.frac == 0;
        codes.map(|x| if subnormal(x) { x & sign } else { x })
    }

    /// What `codes` stand for, whose bits above an input's are 0.
    #[inline(always)]
    pub fn decode(self, codes: [u64; 4]) -> Factor {
        let single = |x: u64| f32::from_bits(x as u32);
        let (value, least) = match self {
            Elem::Unsigned(_) => (codes.map(|x| (x as u32).into()), 0),
            Elem::Signed(bits) => {
                let up = 32 - bits;
                (codes.map(|x| ((x as i32) << up >> up).into()), 0)
            }
            Elem::Float(F64) => (codes.map(f64::from_bits), 0),
            Elem::Float(F32) => (codes.map(|x| single(x).into()), F32.least()),
            Elem::Float(f) => (widened(f, codes), f.least()),
            Elem::Xf32 => {
                let read = |x| if single(x).is_nan() { x } else { x & !0x1FFF };
                (codes.map(|x| single(read(x)).into()), F32.least())
            }
        };
        let value = Four(value);
        let nothing = |x: f64| x == 0.0 || x.is_nan();
        let scale = scale(value, pow2(least));
        let scale = scale.with(value, |scale, x| if nothing(x) { x } else { scale });
        Factor { value, scale }
    }

    /// The code of a value it has.
    #[inline(always)]
    pub fn encode(self, x: f64) -> u64 {
        match self {
            Elem::Float(F64) => x.to_bits(),
            Elem::Float(F32) | Elem::Xf32 => (x as f32).to_bits().into(),
            Elem::Float(f) if x.is_nan() => {
                // With its payload.
                let payload = x.to_bits() >> (52 - f.frac) & ((1 << f.frac) - 1);
                (x.to_bits() >> 63 << (f.bits() - 1)) | (f.max() + 1) | payload
            }
            Elem::Float(f) => f.nearest(x as f32).into(),
            Elem::Signed(_) | Elem::Unsigned(_) => (x as i32 as u32).into(),
        }
    }
}

/// The values of `codes` in `format`. Each format has a loop of its own, which can then be made
/// of vectors.
#[inline(always)]
fn widened(format: Format, codes: [u64; 4]) -> [f64; 4] {
    macro_rules! each {
        ($($known:ident)*) => {
            match format {
                $($known => codes.map(|x| $known.widen(x as u32)).map(f64::from),)*
                _ => codes.map(|x| format.widen(x as u32)).map(f64::from),
            }
        };
    }
    each!(F16 BF16 E4M3 E5M2 E4M3_FNUZ E5M2_FNUZ E2M3 E3M2 E2M1)
}

/// 2 to the exponent of the numbers `x` of a format whose least normal one is `least`;
/// an infinity's is some number.
#[inline(always)]
fn scale(x: Four, least: f64) -> Four {
    let power = x.map(|x| f64::from_bits(x.to_bits() & EXPONENT));
    let most = pow2(128);
    let power = power.map(|x| if x < most { x } else { most });
    power.or_larger(Four([least; 4]))
}

/// What a unit's result is packed into, and which NaNs it gives.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    /// Its format.
    pub format: Format,
    /// Whether the sum is rounded to binary32 and that cut to the format, not rounded to it.
    pub through_f32: bool,
    /// Whether a sum of nothing but -0 is -0, not 0.
    pub minus_zero: bool,
    /// The code of a step with a NaN among its inputs.
    pub of_nan: u64,
    /// The code of an infinity less another or times 0.
    pub invalid: u64,
    /// Whether a NaN in the accumulator stays, quieted; if not it is as invalid.
    pub keeps_nan: bool,
}

/// How a unit adds the products of a step to the accumulator.
#[derive(Clone, Copy, Debug)]
pub struct Adder {
    /// So many products are added together first: a step has one such group or two.
    pub group: usize,
    /// Each is cut to a grid so many bits below the greatest scale of its group.
    pub bits: i32,
    /// Toward zero, not down.
    pub toward_zero: bool,
    /// The accumulator is cut to a grid 24 bits below the greater of all products' scale and
    /// a quarter of its own. The groups' sums go there too, each alone; or they are added on
    /// the grid of the greatest product, and that sum keeps so many bits more.
    pub guard: Option<i32>,
    /// A negative accumulator more than so many bits under the greatest scale adds
    /// nothing, not -1.
    pub reach: i32,
    /// Whether a product past binary32's range is an infinity.
    pub narrow: bool,
    /// The accumulator.
    pub target: Target,
}

/// How products are added.
#[derive(Clone, Copy, Debug)]
pub enum Sum {
    /// Cut to a common grid.
    Aligned(&'static Adder),
    /// One after another, each step rounded once to binary32.
    Fused32,
    /// The same in binary64.
    Fused64,
    /// Exactly, then the last 32 bits, as a signed integer.
    Integer,
}

impl Sum {
    /// What the accumulator is.
    pub const fn target(&self) -> Elem {
        match self {
            Sum::Aligned(adder) => Elem::Float(adder.target.format),
            Sum::Fused32 => Elem::Float(F32),
            Sum::Fused64 => Elem::Float(F64),
            Sum::Integer => Elem::Signed(32),
        }
    }

    /// `c` and a step of `n` products, the factors of each from `pair`; integers are clamped to
    /// their range if `clamp`.
    #[inline(always)]
    pub fn add(&self, n: usize, pair: impl Pairs, c: Four, clamp: bool) -> Four {
        let single = |a, b, c| (a as f32).mul_add(b as f32, c as f32).into();
        match self {
            Sum::Aligned(adder) if adder.toward_zero => adder.add(n, pair, c, f64::trunc),
            Sum::Aligned(adder) => adder.add(n, pair, c, f64::floor),
            Sum::Fused32 => fused(n, pair, c, single),
            Sum::Fused64 => fused(n, pair, c, f64::mul_add),
            Sum::Integer => {
                let products = (0..n).map(&pair).map(|(a, b)| a.value * b.value);
                let sum = products.fold(c, Four::add);
                let (half, whole) = (pow2(31), pow2(32));
                if clamp {
                    sum.map(|x| x.clamp(-half, half - 1.0))
                } else {
                    sum.map(|x| x - ((x + half) * pow2(-32)).floor() * whole)
                }
            }
        }
    }
}

#[inline(always)]
fn fused(n: usize, pair: impl Pairs, c: Four, f: impl Fn(f64, f64, f64) -> f64) -> Four {
    (0..n).map(pair).fold(c, |c, (a, b)| {
        let (a, b, mut c) = (a.value.0, b.value.0, c.0);
        for l in 0..4 {
            let sum = f(a[l], b[l], c[l]);
            let nan = sum.is_nan().then(|| first_nan(a[l], b[l], c[l]));
            c[l] = nan.unwrap_or(sum);
        }
        Four(c)
    })
}

/// Which NaN `a * b + c` is: the first there is, the product's before `c`.
#[cold]
fn first_nan(a: f64, b: f64, c: f64) -> f64 {
    let nan = if a.is_nan() {
        a
    } else if b.is_nan() {
        b
    } else if (a * b).is_nan() || !c.is_nan() {
        return -f64::NAN;
    } else {
        c
    };
    quiet(nan)
}

fn quiet(nan: f64) -> f64 {
    f64::from_bits(nan.to_bits() | 1 << 51)
}

/// The two factors of the products of a step, by their place.
pub trait Pairs: Fn(usize) -> (Factor, Factor) {}
impl<F: Fn(usize) -> (Factor, Factor)> Pairs for F {}

impl Adder {
    #[inline(always)]
    fn add(&self, n: usize, pair: impl Pairs, c: Four, cut: impl Fn(f64) -> f64 + Copy) -> Four {
        let zero = Four([-0.0; 4]);
        let first = self.group.min(n);
        let groups = [0..first, first..n];
        // The greatest scale of each group, of all, and of all and the accumulator.
        let mut tops = [Four([LEAST; 4]); 2];
        for (top, group) in tops.iter_mut().zip(groups.clone()) {
            for (a, b) in group.map(&pair) {
                *top = (a.scale * b.scale).or_larger(*top);
            }
        }
        let products = tops[0].or_larger(tops[1]);
        let least = pow2(self.target.format.least());
        let own = scale(c, least);
        let grid = products.or_larger(own * 0.25);

        let joint = if self.guard.is_some() { products } else { grid };
        let fine = pow2(self.bits);
        let mut sum = zero;
        for (top, group) in tops.iter().zip(groups) {
            let one = top.inverse() * fine;
            let mut part = zero;
            for (a, b) in group.map(&pair) {
                let mut product = a.value * b.value;
                if self.narrow {
                    product = product.map(infinite_past_f32);
                }
                part = part + (product * one).map(cut);
            }
            sum = sum + (part * (*top * joint.inverse())).floor();
        }

        let guard = pow2(self.guard.unwrap_or(0));
        let (one, unit) = (grid.inverse(), pow2(24) * guard);
        let sum = (sum * (joint * one) * (unit / fine)).floor();
        let far = grid.with(own * pow2(self.reach), |grid, own| f64::from(grid > own));
        let own = (c * one * pow2(24)).floor();
        let own = own.with(far, |own, far| if own == -1.0 { own + far } else { own });
        let total = (sum + own * guard) * (grid * (1.0 / unit));
        let total = self.target.round(total);
        if total.0.iter().sum::<f64>().is_nan() {
            return self.nans(n, pair, c, total);
        }
        total
    }

    /// `total` with the NaNs the unit gives.
    #[cold]
    #[inline(never)]
    fn nans(&self, n: usize, pair: impl Pairs, c: Four, mut total: Four) -> Four {
        let given = |code| Elem::Float(self.target.format).decode([code; 4]).value.0[0];
        for l in 0..4 {
            if !total.0[l].is_nan() {
                continue;
            }
            let pairs = || (0..n).map(&pair);
            let input = pairs().any(|(a, b)| (a.scale.0[l] + b.scale.0[l]).is_nan());
            let products: f64 = pairs().map(|(a, b)| a.value.0[l] * b.value.0[l]).sum();
            total.0[l] = if input {
                given(self.target.of_nan)
            } else if self.target.keeps_nan && !products.is_nan() && c.0[l].is_nan() {
                quiet(c.0[l])
            } else {
                given(self.target.invalid)
            };
        }
        total
    }
}

#[inline(always)]
fn infinite_past_f32(x: f64) -> f64 {
    let infinite = f64::INFINITY.copysign(x);
    if x.abs() > f32::MAX.into() {
        infinite
    } else {
        x
    }
}

impl Target {
    /// The sums as the format has them.
    #[inline(always)]
    fn round(&self, x: Four) -> Four {
        // (x + -0 is x, and -0 + 0 is 0.)
        let zero = if self.minus_zero { -0.0 } else { 0.0 };
        if self.through_f32 {
            let kept = !0 << (F32.frac - self.format.frac);
            let singles = x.0.map(|x| x as f32).map(|x| x + zero);
            return Four(singles.map(|x| f32::from_bits(x.to_bits() & kept).into()));
        }
        x.map(|x| (self.format.widen(self.format.nearest(odd(x))) + zero).into())
    }
}

/// `c` and the products of the integers of so many bits in `a` and `b`; bit 0 of `signed` says
/// that `a`'s have a sign, bit 1 that `b`'s do.
#[inline(always)]
pub fn integers<const BITS: u32>(a: u32, b: u32, c: i64, signed: u32) -> i64 {
    let one = |x: u32, k: u32, signed: bool| {
        let (left, right) = (32 - BITS * (k + 1), 32 - BITS);
        if signed {
            i64::from((x << left) as i32 >> right)
        } else {
            i64::from(x << left >> right)
        }
    };
    let product = |k| one(a, k, signed & 1 != 0) * one(b, k, signed & 2 != 0);
    c + (0..32 / BITS).map(product).sum::<i64>()
}

/// A sum as an `i32`: the nearest there is if `clamp`, else its last bits.
#[inline(always)]
pub fn to_i32(sum: i64, clamp: u32) -> i32 {
    let near = sum.clamp(i32::MIN.into(), i32::MAX.into());
    (if clamp != 0 { near } else { sum }) as i32
}

/// The same as a `u32`.
#[inline(always)]
pub fn to_u32(sum: i64, clamp: u32) -> u32 {
    let near = sum.clamp(0, u32::MAX.into());
    (if clamp != 0 { near } else { sum }) as u32
}

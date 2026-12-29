//! The units that add products: a dot instruction, or a step of one element of a
//! matrix instruction.
//!
//! Every input is exact in binary64, so is a product of two of them, and so is
//! any sum of a step on one grid. A unit is then a few multiplications by powers of
//! two and roundings to whole numbers, the same in every lane: which grids it
//! aligns to and what it drops there is an [`Adder`].

use std::ops::{Add, Mul};

use super::format::{Format, Top, F32, F64};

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
    pub fn map(self, f: impl Fn(f64) -> f64) -> Four {
        let [a, b, c, d] = self.0;
        Four([f(a), f(b), f(c), f(d)])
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
    /// subnormal's that of the least normal one. A zero's is 0, a NaN's NaN.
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

    /// What `codes` stand for, whose bits above an input's are 0.
    #[inline(always)]
    pub fn decode(self, codes: [u64; 4]) -> Factor {
        let integers = |f: fn(u64, u32) -> f64, bits| Factor {
            value: Four(codes.map(|x| f(x, 32 - bits))),
            ..Factor::ZERO
        };
        match self {
            Elem::Float(f) => floats(f, !0, codes),
            Elem::Xf32 => floats(F32, !0x1FFF, codes),
            Elem::Unsigned(bits) => integers(|x, _| f64::from(x as u32), bits),
            Elem::Signed(bits) => integers(|x, up| f64::from((x as i32) << up >> up), bits),
        }
    }

    /// The code of a value it has.
    #[inline(always)]
    pub fn encode(self, x: f64) -> u64 {
        match self {
            Elem::Float(F64) => x.to_bits(),
            Elem::Float(F32) | Elem::Xf32 => (x as f32).to_bits().into(),
            Elem::Float(f) => f.narrowed(x),
            Elem::Signed(_) | Elem::Unsigned(_) => (x as i32 as u32).into(),
        }
    }
}

/// Floats, of whose fractions only `read` is looked at.
#[inline(always)]
fn floats(f: Format, read: u64, codes: [u64; 4]) -> Factor {
    let sign = 1 << (f.bits() - 1);
    let (fraction, up) = ((1 << f.frac) - 1, 52 - f.frac);
    let bias = (F64.bias - f.bias) as u64;
    let least = pow2(f.least());
    let nan = if f.top == Top::MinusZeroIsNan { sign } else { !0 };
    let size = |code: u64| {
        let size = code & (sign - 1);
        let special = size > f.max();
        let read = if special { size } else { size & read };
        let exp = (read >> f.frac).max(1) + bias << 52;
        let size = f64::from_bits(if special { EXPONENT } else { exp } | (read & fraction) << up);
        let size = if read <= fraction { size - least } else { size };
        (if code == nan { f64::NAN } else { size }, exp)
    };
    let value = |code: u64| {
        f64::from_bits(size(code).0.to_bits() | (code & sign) << (64 - f.bits()))
    };
    let scale = |code: u64| match size(code) {
        (0.0, _) => 0.0,
        (size, _) if size.is_nan() => size,
        (_, exp) => f64::from_bits(exp),
    };
    Factor {
        value: Four(codes.map(value)),
        scale: Four(codes.map(scale)),
    }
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
    /// The products added together first, by their place in the step.
    pub groups: &'static [&'static [usize]],
    /// Each is cut to a grid so many bits below the greatest scale of its group.
    pub bits: i32,
    /// Toward zero, not down.
    pub toward_zero: bool,
    /// Whether the groups' sums then go to the grid of the accumulator, 24 bits below
    /// the greater of all products' scale and a quarter of its own. If not, they
    /// are added on the products' grid, and that sum keeps 5 bits more than the accumulator.
    pub at_once: bool,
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
    /// Exactly, then the last 32 bits.
    Integer,
}

impl Sum {
    /// `c` and the products of the first `n` pairs; integers are clamped to their range if
    /// `clamp`.
    #[inline(always)]
    pub fn add(
        &self,
        n: usize,
        pair: impl Fn(usize) -> (Factor, Factor),
        c: Four,
        clamp: bool,
    ) -> Four {
        let single = |a, b, c| (a as f32).mul_add(b as f32, c as f32).into();
        match self {
            Sum::Aligned(adder) if adder.toward_zero => adder.add(n, pair, c, f64::trunc),
            Sum::Aligned(adder) => adder.add(n, pair, c, f64::floor),
            Sum::Fused32 => fused(n, pair, c, single),
            Sum::Fused64 => fused(n, pair, c, f64::mul_add),
            Sum::Integer => {
                let products = (0..n).map(|k| pair(k).0.value * pair(k).1.value);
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
fn fused(
    n: usize,
    pair: impl Fn(usize) -> (Factor, Factor),
    c: Four,
    f: impl Fn(f64, f64, f64) -> f64,
) -> Four {
    (0..n).fold(c, |c, k| {
        let (a, b) = pair(k);
        let (a, b, mut c) = (a.value.0, b.value.0, c.0);
        for l in 0..4 {
            let sum = f(a[l], b[l], c[l]);
            c[l] = if sum.is_nan() { first_nan(a[l], b[l], c[l]) } else { sum };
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

impl Adder {
    #[inline(always)]
    fn add(
        &self,
        n: usize,
        pair: impl Fn(usize) -> (Factor, Factor),
        c: Four,
        cut: impl Fn(f64) -> f64 + Copy,
    ) -> Four {
        let zero = Four([-0.0; 4]);
        let places = |group: &'static [usize]| group.iter().copied().take_while(|k| *k < n);
        // The greatest scale of each group, of all, and of all and the accumulator.
        let mut tops = [Four([LEAST; 4]); 2];
        for (top, group) in tops.iter_mut().zip(self.groups) {
            *top = places(group).fold(*top, |top, k| {
                let (a, b) = pair(k);
                (a.scale * b.scale).or_larger(top)
            });
        }
        let products = tops[0].or_larger(tops[1]);
        let least = pow2(self.target.format.least());
        let own = c.map(|x| f64::from_bits(x.to_bits() & EXPONENT).clamp(least, pow2(128)));
        let grid = products.or_larger(own * 0.25);

        let joint = if self.at_once { grid } else { products };
        let fine = pow2(self.bits);
        let mut sum = zero;
        for (top, group) in tops.iter().zip(self.groups) {
            let one = top.inverse() * fine;
            let part = places(group).fold(zero, |part, k| {
                let (a, b) = pair(k);
                let mut product = a.value * b.value;
                if self.narrow {
                    product = product.map(infinite_past_f32);
                }
                part + (product * one).map(cut)
            });
            sum = sum + (part * (*top * joint.inverse())).floor();
        }

        let guard = if self.at_once { 1.0 } else { 32.0 };
        let (one, unit) = (grid.inverse(), pow2(24) * guard);
        let sum = (sum * (joint * one) * (unit / fine)).floor();
        let far = grid.with(own, |grid, own| if grid > own * pow2(self.reach) { 0.0 } else { -1.0 });
        let own = (c * one * pow2(24)).floor();
        let own = own.with(far, |own, far| if own == -1.0 { far } else { own });
        let total = (sum + own * guard) * (grid * (1.0 / unit));
        let total = self.target.round(total);
        if total.0.iter().any(|x| x.is_nan()) {
            return self.nans(n, pair, c, total);
        }
        total
    }

    /// `total` with the NaNs the unit gives.
    #[cold]
    #[inline(never)]
    fn nans(
        &self,
        n: usize,
        pair: impl Fn(usize) -> (Factor, Factor),
        c: Four,
        mut total: Four,
    ) -> Four {
        let given = |code| Elem::Float(self.target.format).decode([code; 4]).value.0[0];
        for l in (0..4).filter(|l| total.0[*l].is_nan()) {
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
    if x.abs() > f32::MAX.into() {
        x * pow2(1000) * pow2(1000)
    } else {
        x
    }
}

impl Target {
    /// The sums as the format has them.
    #[inline(always)]
    fn round(&self, x: Four) -> Four {
        let Format { frac, bias, .. } = self.format;
        // (x + -0 is x, and -0 + 0 is 0.)
        let zero = if self.minus_zero { -0.0 } else { 0.0 };
        if self.through_f32 {
            let kept = !0 << (F32.frac - frac);
            return x.map(|x| {
                let single = (x as f32 + zero as f32).to_bits();
                f32::from_bits(single & kept).into()
            });
        }
        let (least, over) = (pow2(self.format.least()), pow2(bias + 1));
        let size = x.map(|x| f64::from_bits(x.to_bits() & EXPONENT).clamp(least, over));
        let unit = size * pow2(-(frac as i32));
        let near = (x * unit.inverse()).map(f64::round_ties_even) * unit;
        near.map(|x| if x.abs() >= over { x * f64::INFINITY } else { x + zero })
    }
}

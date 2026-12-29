//! The units that add products: dot instructions and one element of a matrix
//! instruction are steps of these.
//!
//! Every input is exact in binary64, so is a product of two of them, and so is
//! any sum of a step on one grid. A unit is then a few multiplications by powers of
//! two and roundings to whole numbers, the same in every lane: which grids it
//! aligns to and what it drops there is an [`Adder`].

use super::format::{Format, Top, F32, F64};

/// The exponent bits of binary64.
const EXPONENT: u64 = 0x7FF << 52;
/// Below every product of two inputs.
const LEAST: f64 = pow2(-900);

/// `2^e`, for `e` a normal binary64 has.
pub const fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// `1 / x` of a power of two.
#[inline(always)]
fn inverse(x: f64) -> f64 {
    f64::from_bits((0x7FE << 52) - x.to_bits())
}

#[inline(always)]
fn larger(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// What an input's bits are.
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

impl Elem {
    /// How many bits it has.
    pub const fn bits(self) -> u32 {
        match self {
            Elem::Float(f) => f.bits(),
            Elem::Xf32 => 32,
            Elem::Signed(bits) | Elem::Unsigned(bits) => bits,
        }
    }
}

impl Elem {
    /// The code of a value it has.
    #[inline(always)]
    pub fn encode(self, x: f64) -> u64 {
        let f = match self {
            Elem::Float(F64) => return x.to_bits(),
            Elem::Float(f) => f,
            _ => return u64::from(x as i32 as u32),
        };
        let (up, bias) = (52 - f.frac, (F64.bias - f.bias) as u64);
        let (sign, size) = (x.to_bits() >> 63, x.abs().to_bits());
        let least = pow2(f.least());
        let code = if x.abs() < least {
            // The last bits of a sum past 2^52 count whole numbers.
            (x.abs() * (pow2(f.frac as i32) / least) + pow2(52)).to_bits() & 0xFF_FFFF
        } else if size >= EXPONENT {
            f.max() + 1 | (size & !EXPONENT) >> up
        } else {
            (size >> up) - (bias << f.frac)
        };
        code | sign << (f.bits() - 1)
    }
}

/// Inputs, one a lane.
#[derive(Clone, Copy, Debug)]
pub struct Lanes<const N: usize> {
    /// Their values.
    pub value: [f64; N],
    /// 2 to the exponent a float's bits say (a subnormal's the least normal one):
    /// what its products are aligned by. A zero's is 0, a NaN's NaN.
    pub scale: [f64; N],
}

impl<const N: usize> Lanes<N> {
    /// Zeros.
    pub const ZERO: Lanes<N> = Lanes {
        value: [0.0; N],
        scale: [0.0; N],
    };

    /// The inputs `codes` hold; bits above theirs must be 0.
    #[inline(always)]
    pub fn decode(elem: Elem, codes: &[u64; N]) -> Lanes<N> {
        match elem {
            Elem::Float(f) => Lanes::floats(f, !0, codes),
            Elem::Xf32 => Lanes::floats(F32, !0x1FFF, codes),
            Elem::Unsigned(_) => Lanes {
                value: codes.map(|x| f64::from(x as u32)),
                ..Lanes::ZERO
            },
            Elem::Signed(bits) => Lanes {
                value: codes.map(|x| f64::from((x as i32) << (32 - bits) >> (32 - bits))),
                ..Lanes::ZERO
            },
        }
    }

    /// Floats, of whose fractions only `read` is looked at.
    #[inline(always)]
    fn floats(f: Format, read: u64, codes: &[u64; N]) -> Lanes<N> {
        let sign = 1 << (f.bits() - 1);
        let (frac, up) = ((1 << f.frac) - 1, 52 - f.frac);
        let bias = (F64.bias - f.bias) as u64;
        let least = pow2(f.least());
        let nan = if f.top == Top::MinusZeroIsNan { sign } else { !0 };
        let mut all = Lanes::ZERO;
        for l in 0..N {
            let whole = codes[l] & (sign - 1);
            let special = whole > f.max() || codes[l] == nan;
            let size = if special { whole } else { whole & read };
            let exp = size >> f.frac;
            let scale = (exp.max(1) + bias) << 52;
            let top = if special { EXPONENT } else { scale };
            let normal = f64::from_bits(top | (size & frac) << up);
            let size = if codes[l] == nan {
                f64::NAN
            } else if exp == 0 {
                normal - least
            } else {
                normal
            };
            let signed = size.to_bits() | (codes[l] & sign) << (64 - f.bits());
            all.value[l] = f64::from_bits(signed);
            all.scale[l] = if size == 0.0 {
                0.0
            } else if size.is_nan() {
                size
            } else {
                f64::from_bits(scale)
            };
        }
        all
    }

    /// With the other signs.
    #[inline(always)]
    pub fn negated(self) -> Lanes<N> {
        Lanes {
            value: self.value.map(|x| -x),
            ..self
        }
    }

    /// Times powers of two, or NaNs.
    #[inline(always)]
    pub fn times(mut self, by: &[f64; N]) -> Lanes<N> {
        for l in 0..N {
            self.value[l] *= by[l];
            self.scale[l] *= by[l];
        }
        self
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
    /// Whether a NaN in the accumulator stays, quieted; if not it counts as an input.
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
    /// A negative accumulator that far under the greatest scale adds nothing, not -1:
    /// so many bits.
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
    /// Adds one step's products to `c`; integers are clamped to their range if `clamp`.
    #[inline(always)]
    pub fn add<const N: usize>(
        &self,
        a: &[Lanes<N>],
        b: &[Lanes<N>],
        c: &mut [f64; N],
        clamp: bool,
    ) {
        match self {
            Sum::Aligned(adder) => adder.add(a, b, c),
            Sum::Fused32 => fused(a, b, c, |a, b, c| {
                (a as f32).mul_add(b as f32, c as f32).into()
            }),
            Sum::Fused64 => fused(a, b, c, f64::mul_add),
            Sum::Integer => {
                for (a, b) in a.iter().zip(b) {
                    for l in 0..N {
                        c[l] += a.value[l] * b.value[l];
                    }
                }
                let (half, whole) = (pow2(31), pow2(32));
                for c in c {
                    *c = if clamp {
                        c.clamp(-half, half - 1.0)
                    } else {
                        *c - ((*c + half) * pow2(-32)).floor() * whole
                    };
                }
            }
        }
    }
}

#[inline(always)]
fn fused<const N: usize>(
    a: &[Lanes<N>],
    b: &[Lanes<N>],
    c: &mut [f64; N],
    f: impl Fn(f64, f64, f64) -> f64,
) {
    for (a, b) in a.iter().zip(b) {
        for l in 0..N {
            let (a, b) = (a.value[l], b.value[l]);
            let sum = f(a, b, c[l]);
            c[l] = if sum.is_nan() { first_nan(a, b, c[l]) } else { sum };
        }
    }
}

/// Which NaN `a * b + c` is: the first there is, the product's before `c`.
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
    fn add<const N: usize>(&self, a: &[Lanes<N>], b: &[Lanes<N>], c: &mut [f64; N]) {
        if self.toward_zero {
            self.cut(a, b, c, f64::trunc);
        } else {
            self.cut(a, b, c, f64::floor);
        }
    }

    #[inline(always)]
    fn cut<const N: usize>(
        &self,
        a: &[Lanes<N>],
        b: &[Lanes<N>],
        c: &mut [f64; N],
        cut: impl Fn(f64) -> f64,
    ) {
        let pairs = |group: &'static [usize]| {
            let places = group.iter().take_while(|&&k| k < a.len());
            places.map(|&k| (&a[k], &b[k]))
        };
        // The greatest scale of each group, of all, and of all and the accumulator.
        let mut tops = [[LEAST; N]; 2];
        let mut products = [LEAST; N];
        for (top, group) in tops.iter_mut().zip(self.groups) {
            for (a, b) in pairs(group) {
                for l in 0..N {
                    top[l] = larger(a.scale[l] * b.scale[l], top[l]);
                }
            }
            for l in 0..N {
                products[l] = larger(top[l], products[l]);
            }
        }
        let least = pow2(self.target.format.least());
        let mut grid = [0.0; N];
        let mut near = [0.0; N];
        for l in 0..N {
            let own = f64::from_bits(c[l].to_bits() & EXPONENT).clamp(least, pow2(128));
            grid[l] = larger(products[l], own / 4.0);
            near[l] = own * pow2(self.reach);
        }

        let joint = if self.at_once { &grid } else { &products };
        let (fine, narrow) = (pow2(self.bits), f64::from(f32::MAX));
        let mut sum = [-0.0; N];
        for (top, group) in tops.iter().zip(self.groups) {
            let mut part = [-0.0; N];
            for (a, b) in pairs(group) {
                for l in 0..N {
                    let p = a.value[l] * b.value[l];
                    let wide = self.narrow && p.abs() > narrow;
                    let p = if wide { p * pow2(1000) * pow2(1000) } else { p };
                    part[l] += cut(p * inverse(top[l]) * fine);
                }
            }
            for l in 0..N {
                sum[l] += (part[l] * (top[l] * inverse(joint[l]))).floor();
            }
        }

        let guard = if self.at_once { 1.0 } else { 32.0 };
        let unit = pow2(24) * guard;
        let mut total = [0.0; N];
        for l in 0..N {
            let one = inverse(grid[l]);
            let sum = (sum[l] * (joint[l] * one) * (unit / fine)).floor();
            let own = (c[l] * one * pow2(24)).floor();
            let own = if own == -1.0 && grid[l] > near[l] { 0.0 } else { own };
            total[l] = self.target.round((sum + own * guard) * (grid[l] / unit));
        }
        for l in 0..N {
            if total[l].is_nan() {
                let inputs = a.iter().chain(b).any(|x| x.scale[l].is_nan());
                let products = a.iter().zip(b).map(|(a, b)| a.value[l] * b.value[l]);
                let invalid = products.sum::<f64>().is_nan();
                total[l] = self.target.nan(inputs, invalid, c[l]);
            }
        }
        *c = total;
    }
}

impl Target {
    #[inline(always)]
    fn round(&self, x: f64) -> f64 {
        let frac = self.format.frac;
        let zero = if self.minus_zero { -0.0 } else { 0.0 };
        if self.through_f32 {
            let single = x as f32 + zero as f32;
            return f32::from_bits(single.to_bits() & !0 << (F32.frac - frac)).into();
        }
        let size = f64::from_bits(x.to_bits() & EXPONENT);
        let over = pow2(self.format.bias + 1);
        let unit = size.clamp(pow2(self.format.least()), over) * pow2(-(frac as i32));
        let near = (x * inverse(unit)).round_ties_even() * unit;
        if near.abs() >= over {
            near * f64::INFINITY
        } else {
            near + zero
        }
    }

    #[cold]
    fn nan(&self, inputs: bool, invalid: bool, c: f64) -> f64 {
        let value = |code| Lanes::decode(Elem::Float(self.format), &[code]).value[0];
        match (inputs, c.is_nan()) {
            (true, _) => value(self.of_nan),
            (_, true) if self.keeps_nan && !invalid => quiet(c),
            _ => value(self.invalid),
        }
    }
}

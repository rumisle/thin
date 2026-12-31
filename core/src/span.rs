//! Sets of integers with a step, `lo + n * step` up to `hi`, and what the ops'
//! calculations make of them.
//!
//! A register holds an integer modulo 2^32.

use crate::table::{Calc, TOP};

/// `lo`, `lo + step` and so on up to `hi`; a step of 0 for one integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
    /// The least.
    pub lo: i64,
    /// The greatest.
    pub hi: i64,
    /// What they lie apart by, or a divisor of it.
    pub step: i64,
}

/// What may be any u32.
pub const ANY: Span = Span {
    lo: 0,
    hi: TOP,
    step: 1,
};
/// Past this, how far counts no more.
pub const FAR: i64 = 1 << 60;
/// It may have wrapped, as often as you like.
const LOST: Span = Span { hi: FAR, ..ANY };

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 {
        a.abs()
    } else {
        gcd(b, a % b)
    }
}

impl Span {
    /// One integer.
    pub fn at(x: i64) -> Span {
        Span {
            lo: x,
            hi: x,
            step: 0,
        }
    }

    /// Every integer from `lo` to `hi`.
    pub fn new(lo: i64, hi: i64) -> Span {
        let step = i64::from(lo < hi);
        Span { lo, hi, step }
    }

    /// The one it is, if it is one.
    pub fn one(self) -> Option<i64> {
        (self.lo == self.hi).then_some(self.lo)
    }

    /// Any of what the two hold.
    pub fn or(self, b: Span) -> Span {
        if self == b {
            return b;
        }
        let step = gcd(gcd(self.step, b.step), self.lo - b.lo);
        Span {
            lo: self.lo.min(b.lo),
            hi: self.hi.max(b.hi),
            step,
        }
    }

    /// Those from `lo` to `hi`, if there are any.
    pub fn within(self, (lo, hi): (i64, i64)) -> Option<Span> {
        let step = self.step.max(1);
        let up = (lo - self.lo).max(0) + step - 1;
        let down = (self.hi - hi).max(0) + step - 1;
        let (lo, hi) = (self.lo + up / step * step, self.hi - down / step * step);
        let step = if lo < hi { self.step } else { 0 };
        (lo <= hi).then_some(Span { lo, hi, step })
    }

    /// This and more: where an end lies past that of `before`, all up to that of `near`, if it says,
    /// or down to 0.
    pub fn widened(self, before: Span, near: [Option<i64>; 2]) -> Option<Span> {
        let step = self.step.max(1);
        let mut to = self;
        if self.lo < before.lo {
            let least = near[0].or((self.lo >= 0).then_some(0))?;
            to.lo -= (self.lo - least).max(0) / step * step;
        }
        if self.hi > before.hi {
            to.hi += (near[1]? - self.hi).max(0) / step * step;
        }
        Some(to)
    }

    /// The sum of one of each.
    pub fn plus(self, b: Span) -> Span {
        Span {
            lo: self.lo + b.lo,
            hi: self.hi + b.hi,
            step: gcd(self.step, b.step),
        }
    }

    fn times(self, b: Span) -> Span {
        let a = self;
        if let (Some(a), Some(b)) = (a.one(), b.one()) {
            return Span::at(a.saturating_mul(b).clamp(-2 * FAR, 2 * FAR));
        }
        let ends = [(a.lo, b.lo), (a.lo, b.hi), (a.hi, b.lo), (a.hi, b.hi)];
        let ends = ends.map(|(x, y)| x.saturating_mul(y).clamp(-2 * FAR, 2 * FAR));
        let (mut lo, mut hi) = (ends[0], ends[0]);
        ends.iter().for_each(|&x| (lo, hi) = (lo.min(x), hi.max(x)));
        let by = |x: i64, y: i64| x.checked_mul(y).unwrap_or(1);
        let step = gcd(by(a.lo, b.step), by(b.lo, a.step));
        let step = gcd(step, by(a.step, b.step));
        Span { lo, hi, step }
    }

    /// Those shifted right by `n`.
    fn shifted(self, n: i64) -> Span {
        let whole = self.step & ((1 << n) - 1) == 0;
        let (lo, hi) = (self.lo >> n, self.hi >> n);
        match whole {
            true => Span {
                lo,
                hi,
                step: self.step >> n,
            },
            false => Span::new(lo, hi),
        }
    }

    /// The low `n` bits.
    fn low(self, n: i64) -> Span {
        let turn = 1i64 << n;
        let from = self.lo & !(turn - 1);
        if self.hi - from < turn {
            return self.plus(Span::at(-from));
        }
        let step = gcd(self.step, turn);
        let lo = self.lo.rem_euclid(step);
        let hi = turn - step + lo;
        let step = if lo < hi { step } else { 0 };
        Span { lo, hi, step }
    }

    /// As a u32, if the register wraps none or all of it by as much.
    pub fn whole(self) -> Option<Span> {
        let low = self.low(32);
        (low.hi - low.lo == self.hi - self.lo).then_some(low)
    }

    /// The power of two that divides all of it.
    fn aligned(self) -> i64 {
        let bits = self.lo | self.step | (TOP + 1);
        bits & -bits
    }

    /// Whether some `size` bytes from here and `other_size` from `other` on meet, as
    /// far as the ends and the steps tell.
    pub fn meets(self, size: i64, other: Span, other_size: i64) -> bool {
        let near = self.lo < other.hi + other_size && other.lo < self.hi + size;
        let step = gcd(self.step, other.step);
        if step == 0 {
            return near;
        }
        let apart = (other.lo - self.lo).rem_euclid(step);
        near && (apart < size || step - apart < other_size)
    }
}

/// What `calc` makes of `a`, `b` and `c`, none if it is not followed. Where a
/// part that wraps counts, it may come to anything.
pub fn compute(calc: Calc, [a, b, c]: [Span; 3]) -> Option<Span> {
    let power = |s: Span| Some(Span::at(1 << s.one().filter(|n| (0..32).contains(n))?));
    let u32s = |s: Span| s.whole().unwrap_or(LOST);
    let made = match calc {
        Calc::Copy | Calc::First => a,
        Calc::Pick => a.or(b),
        Calc::Add => a.plus(b).plus(c),
        Calc::Sub => a.plus(b.times(Span::at(-1))),
        Calc::ShlAdd => a.times(power(b)?).plus(c),
        Calc::AddShl => a.plus(b).times(power(c)?),
        Calc::Mul => a.times(b).plus(c),
        Calc::Mul24 => u32s(a).times(u32s(b)).plus(c),
        Calc::ShlOr => compute(Calc::Or, [a.times(power(b)?), c, Span::at(0)])?,
        // Outside a mask or a field nothing of the value counts, wrapped or not.
        Calc::AndOr => or(and(a.low(32), b.low(32)), c.whole()?),
        Calc::PackedBits => {
            let field = b.one()?;
            a.low(32)
                .shifted(field & 31)
                .low((field >> 16 & 127).min(32))
        }
        Calc::Bits => match (b.one(), c.low(5)) {
            (Some(first), n) if n.one().is_some() => a.low(32).shifted(first & 31).low(n.lo),
            (_, n) => Span::new(0, a.low(32).hi.min((1 << n.hi) - 1)),
        },
        // Neither has more than a u32 holds, whatever wrapped.
        Calc::Min | Calc::Shr => {
            let [a, b] = [a, b].map(|s| s.whole().unwrap_or(ANY));
            match (calc, b.one()) {
                (Calc::Shr, Some(n)) => a.shifted(n & 31),
                (Calc::Shr, None) => Span::new(a.lo >> b.hi.min(31), a.hi >> b.lo.min(31)),
                _ => Span {
                    hi: a.hi.min(b.hi),
                    ..a.or(b)
                },
            }
        }
        _ => match (a.whole(), b.whole(), c.whole()) {
            (Some(a), Some(b), Some(c)) => match calc {
                Calc::Or => or(or(a, b), c),
                Calc::Xor => xor(a, b),
                Calc::Max => Span {
                    lo: a.lo.max(b.lo),
                    ..a.or(b)
                },
                _ => return None,
            },
            _ => LOST,
        },
    };
    let kept = made.lo >= -FAR && made.hi <= FAR;
    Some(if kept { made } else { LOST })
}

/// `a & b`, of u32s.
fn and(a: Span, b: Span) -> Span {
    match (a.one(), b.one()) {
        (Some(a), Some(b)) => Span::at(a & b),
        (Some(m), None) if m & (m + 1) == 0 => b.low(m.count_ones().into()),
        (None, Some(m)) if m & (m + 1) == 0 => a.low(m.count_ones().into()),
        _ => {
            let step = a.aligned().max(b.aligned());
            let hi = a.hi.min(b.hi);
            Span {
                lo: 0,
                hi: hi - hi % step,
                step: if hi < step { 0 } else { step },
            }
        }
    }
}

/// `a | b`, of u32s.
fn or(a: Span, b: Span) -> Span {
    let made = xor(a, b);
    let lo = made.lo.max(a.lo).max(b.lo);
    match (a.one(), b.one()) {
        (Some(a), Some(b)) => Span::at(a | b),
        _ => Span { lo, ..made },
    }
}

/// `a ^ b`, of u32s.
fn xor(a: Span, b: Span) -> Span {
    match (a.one(), b.one()) {
        (Some(a), Some(b)) => Span::at(a ^ b),
        // No bit is in both.
        _ if a.hi < b.aligned() || b.hi < a.aligned() => a.plus(b),
        _ => {
            let step = a.aligned().min(b.aligned());
            let bits = (a.hi | b.hi) as u64;
            let hi = (bits + 1).next_power_of_two() as i64 - step;
            Span { lo: 0, hi, step }
        }
    }
}

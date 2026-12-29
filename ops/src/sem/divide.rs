//! The steps of a division: LLVM scales, estimates, corrects with fused steps and repairs.

use super::float::{
    abs, fma, fma_scaled, invalid, is_nan, ldexp, neg, quiet, read, write, Float, Mode, Real,
};

/// A type divided in steps.
pub trait Scaled: Real {
    /// The exponent of the factor that keeps the steps in range.
    const BY: i32;
}

impl Scaled for f32 {
    const BY: i32 = 64;
}

impl Scaled for f64 {
    const BY: i32 = 128;
}

/// The exponent as stored.
fn stored<T: Float>(x: T) -> i32 {
    (abs(x).code() >> T::FORMAT.frac) as i32
}

fn is_zero<T: Float>(x: T) -> bool {
    abs(x).code() == 0
}

fn is_infinite<T: Float>(x: T) -> bool {
    abs(x).code() == T::FORMAT.inf(false)
}

/// `x`, which is `den` or `num`, scaled so that `num / den` can be computed in steps, and whether
/// the last step has to scale back. It looks at exponents alone. A signaling NaN stays one if it
/// `quiets` is not set.
pub fn scale<T: Scaled>(m: Mode, x: T, den: T, num: T, quiets: bool) -> (T, bool) {
    let f = T::FORMAT;
    let [x, den, num] = [x, den, num].map(|x| read(m, x));
    let is_den = x.code() == den.code();
    let far = 3 << (f.exp - 3);
    let apart = stored(num) - stored(den);
    // 1 / den is subnormal or nearly.
    let huge = stored(den) >= (1 << f.exp) - 3;
    let (by, back) = if apart >= far {
        (if is_den { T::BY } else { 0 }, true)
    } else if f.is_subnormal(den.code()) {
        (T::BY, false)
    } else if huge && apart <= -far {
        (if is_den { -T::BY } else { 0 }, true)
    } else if huge {
        (-T::BY, false)
    } else if apart <= -far {
        (if is_den { 0 } else { T::BY }, true)
    } else if stored(num) <= f.frac as i32 + 1 {
        (T::BY, false)
    } else {
        (0, false)
    };
    let scaled = if is_zero(den) || is_zero(num) {
        invalid()
    } else if is_nan(x) {
        if quiets {
            quiet(x)
        } else {
            x
        }
    } else if by < 0 && stored(x) <= -by && !is_zero(x) {
        T::of(x.code() & f.zero(true) | f.inf(false))
    } else if by == 0 {
        write(m, x)
    } else {
        ldexp(m, x, by)
    };
    (scaled, back)
}

/// The last step, `a * b + c`, scaled back if `back`: up where the quotient `c` is large.
pub fn fmas<T: Scaled>(m: Mode, a: T, b: T, c: T, back: bool) -> T {
    let finite = |x: T| !is_nan(x) && !is_infinite(x);
    if back && finite(a) && finite(b) && finite(c) {
        let large = stored(c) > T::FORMAT.bias;
        fma_scaled(m, a, b, c, if large { T::BY } else { -T::BY })
    } else {
        fma(m, a, b, c)
    }
}

/// `num / den` where a zero, an infinity or a NaN decides it.
fn special<T: Float>(den: T, num: T) -> Option<T> {
    let signed = |code: u64| {
        let sign = (den.code() ^ num.code()) & T::FORMAT.zero(true);
        Some(T::of(sign | code))
    };
    if is_nan(num) {
        Some(quiet(num))
    } else if is_nan(den) {
        Some(quiet(den))
    } else if (is_zero(den) && is_zero(num)) || (is_infinite(den) && is_infinite(num)) {
        Some(invalid())
    } else if is_zero(den) || is_infinite(num) {
        signed(T::FORMAT.inf(false))
    } else if is_infinite(den) || is_zero(num) {
        signed(0)
    } else {
        None
    }
}

/// `x` with the sign of `num / den`.
fn with_sign<T: Float>(x: T, den: T, num: T) -> T {
    let negative = (den.code() ^ num.code()) & T::FORMAT.zero(true) != 0;
    let x = abs(x);
    if negative {
        neg(x)
    } else {
        x
    }
}

/// `num / den` from the quotient the steps gave.
pub fn fixup<T: Scaled>(m: Mode, quotient: T, den: T, num: T) -> T {
    let f = T::FORMAT;
    let [quotient, den, num] = [quotient, den, num].map(|x| read(m, x));
    special(den, num).unwrap_or_else(|| {
        let size = if stored(num) - stored(den) < -(f.bias + f.frac as i32) {
            T::of(0)
        } else if is_nan(quotient) {
            // The steps were past the largest number.
            T::of(f.inf(false))
        } else {
            quotient
        };
        write(m, with_sign(size, den, num))
    })
}

/// [`fixup`] for a quotient of f16s made in f32. Whether one that is a NaN is an infinity is
/// `past`'s to say.
pub fn fixup_half<T: Float>(m: Mode, quotient: T, den: T, num: T, past: bool) -> T {
    let [quotient, den, num] = [quotient, den, num].map(|x| read(m, x));
    let size = match past && is_nan(quotient) {
        true => T::of(T::FORMAT.inf(false)),
        false => quotient,
    };
    special(den, num).unwrap_or_else(|| write(m, with_sign(size, den, num)))
}

#[cfg(test)]
mod tests {
    use super::super::float::tests::Codes;
    use super::super::trans::rcp;
    use super::*;

    /// LLVM's division of f32 comes out as the nearest.
    #[test]
    fn divisions() {
        let m = Mode::DEFAULT;
        let mut codes = Codes::new();
        for _ in 0..300_000 {
            let [num, den]: [f32; 2] = std::array::from_fn(|_| codes.one());
            let (d, _) = scale(m, den, den, num, true);
            let (n, back) = scale(m, num, den, num, true);
            let r = rcp(d);
            let e = fma(m, neg(d), r, 1.0);
            let r = fma(m, e, r, r);
            let q = n * r;
            let e = fma(m, neg(d), q, n);
            let q = fma(m, e, r, q);
            let e = fma(m, neg(d), q, n);
            let got = fixup(m, fmas(m, e, r, q, back), den, num);
            let want = num / den;
            assert!(
                got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                "{num:e} / {den:e}: {got:e}, not {want:e}"
            );
        }
    }

    #[test]
    fn what_scales_what() {
        let m = Mode::DEFAULT;
        let up = 2f32.powi(64);
        assert_eq!(scale(m, 3.0f32, 3.0, 4.0, true), (3.0, false));
        assert_eq!(scale(m, 1e-10f32, 1e-10, 1e30, true), (1e-10 * up, true));
        assert_eq!(scale(m, 1e30f32, 1e-10, 1e30, true), (1e30, true));
        assert_eq!(scale(m, 1e-20f32, 1e20, 1e-20, true), (1e-20 * up, true));
        assert!(scale(m, 1f32, 0.0, 1.0, true).0.is_nan());
    }
}

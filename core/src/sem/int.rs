//! Integers and bits, where it takes more than a line.

/// The bytes of `x`, the lowest first.
#[inline(always)]
fn bytes(x: u32) -> [u32; 4] {
    [0, 8, 16, 24].map(|at| x >> at & 0xFF)
}

/// `width` bits of `x` from bit `at` on.
#[inline(always)]
pub fn field(x: u64, at: u32, width: u32) -> u64 {
    x >> at & below(width)
}

/// [`field`] of a signed number: its top bit is its sign.
#[inline(always)]
pub fn signed_field(x: i64, at: u32, width: u32) -> i64 {
    let unused = 64 - width.min(64);
    let x = (x >> at) as u64 & below(width);
    if width == 0 {
        0
    } else {
        ((x << unused) as i64) >> unused
    }
}

/// The lowest `width` bits.
#[inline(always)]
pub fn below(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1 << width) - 1
    }
}

/// Zeros above the first one, all ones where there is none.
#[inline(always)]
pub fn leading(x: u64, bits: u32) -> u32 {
    match x {
        0 => u32::MAX,
        _ => x.leading_zeros() - (64 - bits),
    }
}

/// Zeros below the last one, all ones where there is none.
#[inline(always)]
pub fn trailing(x: u64) -> u32 {
    match x {
        0 => u32::MAX,
        _ => x.trailing_zeros(),
    }
}

/// How many of the first bits are as the sign, all ones where all are.
#[inline(always)]
pub fn leading_signs(x: i64, bits: u32) -> u32 {
    leading((x ^ (x >> 63)) as u64, bits)
}

/// A bit for each group of four, 1 if one of them is.
pub fn quads(x: u64) -> u64 {
    (0..16).fold(0, |all, n| all | u64::from(x >> (4 * n) & 15 != 0) << n)
}

/// Every bit twice, side by side.
pub fn doubled(x: u32) -> u64 {
    (0..32).fold(0, |all, n| all | (u64::from(x >> n & 1) * 3) << (2 * n))
}

/// The bits `table` has for each three bits of `a`, `b` and `c`, `a`'s the highest.
#[inline(always)]
pub fn by_table(a: u32, b: u32, c: u32, table: u32) -> u32 {
    (0..8).fold(0, |all, n: u32| {
        let same = |x: u32, bit: u32| if n >> bit & 1 == 1 { x } else { !x };
        let chosen = (table >> n & 1).wrapping_neg();
        all | same(a, 2) & same(b, 1) & same(c, 0) & chosen
    })
}

/// A byte for each of `chosen`: 0 to 7 is one of `b` and then `a`, 8 to 11 the signs of their
/// upper bytes' halves, 12 is 0 and what is above all ones.
#[inline(always)]
pub fn permuted(a: u32, b: u32, chosen: u32) -> u32 {
    let x = u64::from(a) << 32 | u64::from(b);
    let byte = |n: u32| match n {
        0..8 => (x >> (8 * n)) as u32 & 0xFF,
        8..12 => (x >> (16 * (n - 8) + 15) & 1) as u32 * 0xFF,
        12 => 0,
        _ => 0xFF,
    };
    let [p, q, r, s] = bytes(chosen).map(byte);
    p | q << 8 | r << 16 | s << 24
}

/// The sum with a carry, and whether it carries.
#[inline(always)]
pub fn add_with(a: u32, b: u32, carry: bool) -> (u32, bool) {
    let sum = u64::from(a) + u64::from(b) + u64::from(carry);
    (sum as u32, sum >> 32 != 0)
}

/// The difference less a borrow, and whether it borrows.
#[inline(always)]
pub fn sub_with(a: u32, b: u32, borrow: bool) -> (u32, bool) {
    let left = u64::from(a)
        .wrapping_sub(u64::from(b))
        .wrapping_sub(u64::from(borrow));
    (left as u32, left >> 32 != 0)
}

/// `(a << by) + b`, and whether bits are lost.
pub fn shift_add(a: u32, by: u32, b: u32) -> (u32, bool) {
    let sum = (u64::from(a) << by) + u64::from(b);
    (sum as u32, sum >> 32 != 0)
}

/// A result and whether it is not 0.
#[inline(always)]
pub fn nonzero<T: PartialEq + Default + Copy>(x: T) -> (T, bool) {
    (x, x != T::default())
}

/// A result for each of two registers.
#[inline(always)]
pub fn twice<T: Copy>(x: T) -> (T, T) {
    (x, x)
}

/// `x`, or the end of the range it is past.
#[inline(always)]
pub fn clipped(x: i32, least: i32, most: i32) -> u32 {
    x.clamp(least, most) as u32
}

/// `lo` in the low bits and `hi` above them.
#[inline(always)]
pub fn pair(lo: u32, hi: u32, bits: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << bits
}

/// The two halves of twice `bits` bits, the low one first.
#[inline(always)]
pub fn two(x: u16, bits: u32) -> [u32; 2] {
    [x, x >> bits].map(|x| u32::from(x) & below(bits) as u32)
}

/// `f` on both halves.
#[inline(always)]
pub fn zip<A: Copy, B: Copy, R>(a: [A; 2], b: [B; 2], f: impl Fn(A, B) -> R) -> [R; 2] {
    [f(a[0], b[0]), f(a[1], b[1])]
}

/// `f` on both halves.
#[inline(always)]
pub fn zip3<T: Copy, R>(a: [T; 2], b: [T; 2], c: [T; 2], f: impl Fn(T, T, T) -> R) -> [R; 2] {
    [f(a[0], b[0], c[0]), f(a[1], b[1], c[1])]
}

/// A 32-bit integer.
pub trait Word {
    /// Of 16 bits with the same sign.
    type Short;
}

impl Word for u32 {
    type Short = u16;
}

impl Word for i32 {
    type Short = i16;
}

/// How far the bytes of `a` are from those of `b`, all together; with `masked`, but for the zeros
/// of `b`.
#[inline(always)]
pub fn distance(a: u32, b: u32, masked: bool) -> u32 {
    let (a, b) = (bytes(a), bytes(b));
    (0..4).fold(0, |sum, n| {
        let counts = !(masked && b[n] == 0);
        sum + if counts { a[n].abs_diff(b[n]) } else { 0 }
    })
}

/// [`distance`] of `b` and four bytes of `a` from each of its first four on, added to a half of `c`.
pub fn distances(a: u64, b: u32, c: u64, masked: bool) -> u64 {
    (0..4).fold(0, |all, n| {
        let sum = distance((a >> (8 * n)) as u32, b, masked).wrapping_add((c >> (16 * n)) as u32);
        all | u64::from(sum & 0xFFFF) << (16 * n)
    })
}

/// The means of the bytes of `a` and `b`, rounded up where a byte of `up` is odd.
#[inline(always)]
pub fn means(a: u32, b: u32, up: u32) -> u32 {
    let (a, b, up) = (bytes(a), bytes(b), bytes(up));
    (0..4).fold(0, |all, n| {
        all | ((a[n] + b[n] + (up[n] & 1)) >> 1) << (8 * n)
    })
}

/// The low 24 bits as a signed number.
#[inline(always)]
pub fn low24(x: u32) -> i32 {
    (x << 8) as i32 >> 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields() {
        assert_eq!(field(0xABCD, 4, 8), 0xBC);
        assert_eq!(signed_field(0xABCD, 4, 8), -0x44);
        assert_eq!((field(5, 0, 0), signed_field(-1, 0, 0)), (0, 0));
        assert_eq!(
            (field(u64::MAX, 8, 64), signed_field(-5, 1, 127)),
            (u64::MAX >> 8, -3)
        );
        assert_eq!(
            (leading(0x00FF, 32), leading(0, 32), trailing(8)),
            (24, u32::MAX, 3)
        );
        // The manual's examples.
        let signs = |x: u32| leading_signs(i64::from(x as i32), 32);
        let got = [0, 0xCCCC, 0xFFFF_3333, 0x7FFF_FFFF, 0x8000_0000, !0].map(signs);
        assert_eq!(got, [!0, 16, 16, 1, 1, !0]);
    }

    #[test]
    fn masks() {
        assert_eq!(quads(0x0010_F001), 0b10_1001);
        assert_eq!(doubled(0b101), 0b11_0011);
        assert_eq!(quads(doubled(0xA5).wrapping_mul(1)), quads(0xCC33));
        let [a, b, c] = [0b1111_0000, 0b1100_1100, 0b1010_1010];
        for table in 0..256 {
            assert_eq!(by_table(a, b, c, table) & 0xFF, table);
        }
    }

    #[test]
    fn bytes_together() {
        assert_eq!(permuted(0x8765_4321, 0x0FED_CBA9, 0x0D0C_0400), 0xFF00_21A9);
        assert_eq!(permuted(0x8000_0000, 0x0000_8000, 0x0B0A_0908), 0xFF00_00FF);
        assert_eq!(distance(0x01FF_0305, 0x0200_0500, false), 1 + 255 + 2 + 5);
        assert_eq!(distance(0x01FF_0305, 0x0200_0500, true), 1 + 2);
        assert_eq!(means(0x0101_FFFF, 0x0202_FFFE, 0x0100_0100), 0x0201_FFFE);
        assert_eq!(
            distances(0x0403_0201, 0, 1 << 16, false),
            4 << 48 | 7 << 32 | 10 << 16 | 10
        );
    }
}

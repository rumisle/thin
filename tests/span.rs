//! The sets with a step, against every element of small ones.

use _core::span::{compute, Span};
use _core::table::{Calc, TOP};

const SETS: [(i64, i64, i64); 11] = [
    (0, 0, 0),
    (4, 4, 0),
    (15, 15, 0),
    (0xa, 0xa, 0),
    (1, 7, 1),
    (0, 16, 16),
    (4, 40, 12),
    (-6, 10, 4),
    (TOP - 3, TOP + 9, 4),
    (0, 3, 1),
    (3 << 30, 5 << 30, 1 << 30),
];

fn sets() -> impl Iterator<Item = Span> {
    SETS.into_iter().map(|(lo, hi, step)| Span { lo, hi, step })
}

fn all(s: Span) -> impl Iterator<Item = i64> {
    (s.lo..=s.hi).step_by(s.step.max(1) as usize)
}

#[test]
fn a_calculation_s_result_is_in_its_set() {
    type By = fn(i64, i64, i64) -> i64;
    let calcs: [(Calc, By); 13] = [
        (Calc::Add, |a, b, c| a + b + c),
        (Calc::Sub, |a, b, _| a - b),
        (Calc::Mul, |a, b, c| a.wrapping_mul(b) + c),
        (Calc::ShlAdd, |a, b, c| (a << (b & 31)) + c),
        (Calc::AddShl, |a, b, c| (a + b) << (c & 31)),
        (Calc::ShlOr, |a, b, c| (a << (b & 31)) | c),
        (Calc::Shr, |a, b, _| a >> (b & 31)),
        (Calc::AndOr, |a, b, c| a & b | c),
        (Calc::Or, |a, b, c| a | b | c),
        (Calc::Xor, |a, b, _| a ^ b),
        (Calc::Min, |a, b, _| a.min(b)),
        (Calc::Max, |a, b, _| a.max(b)),
        (Calc::Bits, |a, b, c| a >> (b & 31) & ((1 << (c & 31)) - 1)),
    ];
    for (calc, by) in calcs {
        for a in sets() {
            for b in sets() {
                for c in sets() {
                    let Some(made) = compute(calc, [a, b, c]) else {
                        continue;
                    };
                    // One that says nothing of the register is right of any.
                    let Some(made) = made.whole() else { continue };
                    for (x, y, z) in all(a)
                        .flat_map(|x| all(b).map(move |y| (x, y)))
                        .flat_map(|(x, y)| all(c).map(move |z| (x, y, z)))
                    {
                        let want = by(x & TOP, y & TOP, z & TOP) & TOP;
                        let wraps = [want, want + TOP + 1];
                        let held = wraps.iter().any(|&x| made.within((x, x)).is_some());
                        assert!(held, "{calc:?} {x} {y} {z}: {want} is not in {made:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn what_meets_is_found() {
    for (a, b) in sets().flat_map(|a| sets().map(move |b| (a, b))) {
        for (n, m) in [(1, 1), (4, 4), (2, 8), (16, 4)] {
            let touch = |x: i64| all(b).any(|y| x < y + m && y < x + n);
            assert!(
                !all(a).any(touch) || a.meets(n, b, m),
                "{a:?} {n} {b:?} {m}"
            );
        }
    }
    // 4 bytes at 16 n + 4 and at 16 n + 8 do not meet, 8 bytes do.
    let at = |lo| Span {
        lo,
        hi: lo + 64,
        step: 16,
    };
    assert!(!at(4).meets(4, at(8), 4) && at(4).meets(8, at(8), 4));
}

#[test]
fn a_step_is_carried() {
    let side = Span::new(0, 1);
    let row = compute(Calc::ShlAdd, [side, Span::at(4), Span::at(8)]);
    assert_eq!(
        row,
        Some(Span {
            lo: 8,
            hi: 24,
            step: 16
        })
    );
    // A column beside the row's bits, and the step of a product.
    let entry = compute(Calc::ShlOr, [Span::new(0, 7), Span::at(4), Span::new(0, 3)]);
    assert_eq!(entry, Some(Span::new(0, 0x73)));
    let cut = compute(
        Calc::Bits,
        [
            Span {
                lo: 8,
                hi: 1 << 40,
                step: 16,
            },
            Span::at(0),
            Span::at(6),
        ],
    );
    assert_eq!(
        cut,
        Some(Span {
            lo: 8,
            hi: 56,
            step: 16
        })
    );
    assert_eq!(
        Span {
            lo: 3,
            hi: 31,
            step: 4
        }
        .within((8, 24)),
        Some(Span {
            lo: 11,
            hi: 23,
            step: 4
        })
    );
}

//! The matrix instructions: `D = A * B + C`, spread over the lanes of a wave.
//!
//! A [`Form`] says what an instruction multiplies and where each element is. One
//! evaluator runs them all, four columns of D at once.

use super::dot::{pow2, Elem, Factor, Four, Sum};
use super::format::e8m0;
use crate::field::FieldName;

/// Products added at once, at most.
const STEP: usize = 16;
/// Rows of a block, at most.
const ROWS: usize = 32;

/// A matrix instruction.
#[derive(Clone, Copy, Debug)]
pub struct Form {
    /// The rows and columns of D, and how many products each of its elements is a sum of.
    pub shape: [usize; 3],
    /// How many such products it does at once, each on its own lanes.
    pub blocks: usize,
    /// A's elements, by `cbsz` if there are several.
    pub a: &'static [Elem],
    /// B's, by `blgp`.
    pub b: &'static [Elem],
    /// Which sixteen lanes of B each sixteen read, by `blgp`.
    pub quarters: &'static [[usize; 4]],
    /// Whether B has two elements for each one of A: of every four an index picks two.
    pub sparse: bool,
    /// How many dwords of A and of B a lane holds before the next lane goes on. One that is
    /// no multiple of it is in one piece.
    pub turns: [usize; 2],
    /// How many rows of D a lane holds before the next one goes on.
    pub rows: usize,
    /// Whether two more operands scale A's rows and B's columns.
    pub scaled: bool,
    /// The fields it has.
    pub fields: &'static [FieldName],
}

/// How a unit adds, as a type: each has its own [`Form::run`], compiled for it.
pub trait Unit {
    /// The lanes of the waves it works for.
    const LANES: usize;
    /// Whether MODE says if the subnormals of A and B are 0. It says nothing else to any unit.
    const FLUSHES: bool;
    /// How.
    const SUM: Sum;
    /// The products of a step, by their place among as many.
    const ORDER: &'static [usize];
}

/// What an instruction's fields make of a form.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    a: Elem,
    b: Elem,
    /// The signs to flip in the even and the odd elements of A and B.
    flip: [[bool; 2]; 2],
    /// Whether C's signs are dropped, and then flipped.
    abs_c: bool,
    neg_c: bool,
    /// Whether integers stay in their range after each step.
    clamp: bool,
    /// Whether subnormals of A and B are 0.
    pub flush: bool,
    /// Every block of so many reads one block of A.
    share: usize,
    /// Which one, or which index set of a sparse form.
    pick: usize,
    /// The sixteen lanes of B each sixteen read.
    quarters: [usize; 4],
}

/// Where the elements along one side of a matrix are.
struct Line {
    /// Elements a lane holds before the next one goes on.
    run: usize,
    /// The lanes that take turns, and how far they are apart.
    lanes: usize,
    stride: usize,
    /// Blocks beside each other, how far apart, and how many elements of each a lane has.
    beside: usize,
    width: usize,
    each: usize,
}

impl Line {
    /// Of `len` elements, `width` such lines beside each other in each of
    /// `beside` blocks, `turn` of them to a lane at a time.
    fn new(wave: usize, width: usize, beside: usize, len: usize, turn: usize) -> Line {
        let stride = width * beside;
        let lanes = wave / stride;
        let each = len / lanes;
        Line {
            run: if each % turn == 0 { turn } else { each },
            lanes,
            stride,
            beside,
            width,
            each,
        }
    }

    /// Element `n` of the first line of `block`: its lane, and its place there.
    #[inline(always)]
    fn at(&self, block: usize, n: usize) -> (usize, usize) {
        let (turn, last) = (n / self.run, n % self.run);
        let lane = turn % self.lanes * self.stride + block % self.beside * self.width;
        let place = turn / self.lanes * self.run + last + block / self.beside * self.each;
        (lane, place)
    }
}

/// A or B.
struct Side<'a, const W: usize> {
    rows: &'a [[u32; W]],
    elem: Elem,
    line: Line,
    /// The signs to flip, in the even and the odd elements.
    flip: [bool; 2],
    flush: bool,
    /// Which sixteen lanes are read for each sixteen.
    quarters: [usize; 4],
    /// The codes its lines are scaled by.
    scales: Option<&'a [[u32; W]]>,
}

impl<const W: usize> Side<'_, W> {
    /// Element `n` of the four lines from `line` on.
    #[inline(always)]
    fn at(&self, block: usize, line: usize, n: usize) -> Factor {
        let (lane, place) = self.line.at(block, n);
        let lane = self.quarters[(lane + line) / 16] * 16 + (lane + line) % 16;
        let codes = read(self.rows, self.elem.bits(), (lane, place));
        let mut four = self.elem.decode(if self.flush {
            self.elem.flushed(codes)
        } else {
            codes
        });
        if self.flip[n % 2] {
            four.value = four.value * -1.0;
        }
        if let Some(scales) = self.scales {
            let codes = read(scales, 8, (n / 32 * self.line.width + line, 0));
            let by = codes.map(|x| e8m0(x as u8).map_or(f64::NAN, pow2));
            four = four.times(Four(by));
        }
        four
    }
}

/// The elements at one place in four lanes.
#[inline(always)]
fn read<const W: usize>(rows: &[[u32; W]], bits: u32, (lane, place): (usize, usize)) -> [u64; 4] {
    let at = place * bits as usize;
    let (row, shift, mask) = (at / 32, at % 32, u64::MAX >> (64 - bits));
    let dwords = |row: usize| -> [u32; 4] { rows[row][lane..][..4].try_into().expect("four") };
    let low = dwords(row).map(u64::from);
    if shift + bits as usize <= 32 {
        return low.map(|x| x >> shift & mask);
    }
    let high = dwords(row + 1);
    [0, 1, 2, 3].map(|l| (u64::from(high[l]) << 32 | low[l]) >> shift & mask)
}

/// Writes them.
#[inline(always)]
fn write<const W: usize>(
    rows: &mut [[u32; W]],
    bits: u32,
    (lane, place): (usize, usize),
    codes: [u64; 4],
) {
    let at = place * bits as usize;
    let (row, shift, mask) = (at / 32, at % 32, u64::MAX >> (64 - bits));
    for (l, code) in codes.into_iter().enumerate() {
        let to = &mut rows[row][lane + l];
        *to = *to & !((mask << shift) as u32) | (code << shift) as u32;
        if bits == 64 {
            rows[row + 1][lane + l] = (code >> 32) as u32;
        }
    }
}

/// The one there is, or the one of this number.
fn choice<T: Copy>(of: &[T], by: usize) -> T {
    of[if of.len() == 1 { 0 } else { by }]
}

impl Form {
    /// Whether one of these values of its fields chooses what there is none of.
    pub fn reserved(&self, given: &[u64]) -> bool {
        let past = |name: FieldName, choices: usize| {
            let value = self.fields.iter().zip(given).find(|x| *x.0 == name);
            choices > 1 && value.is_some_and(|x| *x.1 >= choices as u64)
        };
        past(FieldName::Cbsz, self.a.len())
            || past(FieldName::Blgp, self.b.len())
            || past(FieldName::Blgp, self.quarters.len())
    }

    /// What the values of its fields, by name, make of it.
    pub fn options(&self, field: impl Fn(FieldName) -> usize) -> Options {
        let (neg_lo, neg_hi, neg) = (
            field(FieldName::NegLo),
            field(FieldName::NegHi),
            field(FieldName::Neg),
        );
        let (cbsz, blgp) = (field(FieldName::Cbsz), field(FieldName::Blgp));
        let bit = |x: usize, n: usize| x >> n & 1 == 1;
        // An integer's sign is asked for with the bits that flip a float's.
        let elem = |of: &[Elem], by: usize, n: usize| match choice(of, by) {
            Elem::Unsigned(bits) if bit(neg_lo, n) => Elem::Signed(bits),
            one => one,
        };
        // With inputs of a byte or less no sign is flipped, C's neither.
        let flips = self.a[0].bits() >= 16;
        let both = |n| [neg_lo | neg, neg_hi | neg].map(|x| flips && bit(x, n));
        // Which of B's a sparse form flips is up to the place in A it is picked for.
        let picked = [0, 1].map(|n| both(0)[n] ^ both(1)[n]);
        let share = if self.a.len() == 1 { 1 << cbsz } else { 1 };
        Options {
            a: elem(self.a, cbsz, 0),
            b: elem(self.b, blgp, 1),
            flip: if self.sparse {
                [picked, [false; 2]]
            } else {
                [both(0), both(1)]
            },
            abs_c: flips && bit(neg_hi, 2),
            neg_c: both(2)[0],
            clamp: field(FieldName::Clamp) != 0,
            flush: false,
            share: if self.sparse { 1 } else { share },
            pick: if self.sparse && share > 1 {
                0
            } else {
                field(FieldName::Abid) + field(FieldName::IndexKey)
            },
            quarters: choice(self.quarters, blgp),
        }
    }

    /// Adds `A * B` to the C that is in `d`. `index` is a sparse form's. `scales` holds
    /// the e8m0 codes of A's rows and B's columns, for 32 products at a time.
    pub fn run<U: Unit, const W: usize>(
        &self,
        o: &Options,
        [a, b]: [&[[u32; W]]; 2],
        index: Option<&[u32; W]>,
        scales: Option<[&[[u32; W]]; 2]>,
        d: &mut [[u32; W]],
    ) {
        let [m, n, k] = self.shape;
        let (blocks, elem_d) = (self.blocks, U::SUM.target());
        let bits_d = elem_d.bits();
        let per = if self.sparse { 2 } else { 1 };
        let beside = (W * self.rows / (m * n)).clamp(1, blocks);
        let line_d = Line::new(W, n, beside, m, self.rows);
        let turn = |side: usize, elem: Elem| self.turns[side] * 32 / elem.bits() as usize;
        let a = Side {
            rows: a,
            elem: o.a,
            line: Line::new(W, m, blocks, k, turn(0, o.a)),
            flip: o.flip[0],
            flush: o.flush,
            quarters: [0, 1, 2, 3],
            scales: scales.map(|s| s[0]),
        };
        let b = Side {
            rows: b,
            elem: o.b,
            line: Line::new(W, n, blocks, k * per, turn(1, o.b)),
            flip: o.flip[1],
            flush: o.flush,
            quarters: o.quarters,
            scales: scales.map(|s| s[1]),
        };

        let sign = 1 << (bits_d - 1);
        let step = U::ORDER.len();
        let mut of_a = [[Factor::ZERO; ROWS / 4]; STEP];
        let mut of_b = [[Factor::ZERO; 2 * STEP]; ROWS / 4];
        for block in 0..blocks {
            let block_a = if self.sparse {
                block
            } else {
                block / o.share * o.share + o.pick
            };
            let place = |row, column| {
                let (lane, place) = line_d.at(block, row);
                (lane + 4 * column, place)
            };
            let mut sums = [[Four([0.0; 4]); ROWS / 4]; ROWS];
            for (row, sums) in sums.iter_mut().enumerate().take(m) {
                for (column, sum) in sums.iter_mut().enumerate().take(n / 4) {
                    let codes = read(d, bits_d, place(row, column));
                    let codes = codes.map(|x| if o.abs_c { x & !sign } else { x });
                    let codes = codes.map(|x| if o.neg_c { x ^ sign } else { x });
                    *sum = elem_d.decode(codes).value;
                }
            }
            for first in (0..k).step_by(step) {
                for (q, to) in of_a.iter_mut().enumerate().take(step) {
                    for (rows, to) in to.iter_mut().enumerate().take(m / 4) {
                        *to = a.at(block_a, 4 * rows, first + U::ORDER[q]);
                    }
                }
                for (column, to) in of_b.iter_mut().enumerate().take(n / 4) {
                    for (q, to) in to.iter_mut().enumerate().take(step * per) {
                        *to = b.at(block, 4 * column, first * per + q);
                    }
                }
                for (row, sums) in sums.iter_mut().enumerate().take(m) {
                    let mut picked = [0; STEP];
                    for (to, &k) in picked.iter_mut().zip(U::ORDER) {
                        *to = k;
                        if let Some(index) = index {
                            let (lane, place) = a.line.at(block, first + k);
                            let set = index[lane + row] >> (2 * (o.pick * a.line.each + place));
                            *to = k / 2 * 4 + (set & 3) as usize;
                        }
                    }
                    for (sum, of_b) in sums.iter_mut().zip(&of_b).take(n / 4) {
                        let pair = |q: usize| (of_a[q][row / 4].spread(row % 4), of_b[picked[q]]);
                        *sum = U::SUM.add(step, pair, *sum, o.clamp);
                    }
                }
            }
            for (row, sums) in sums.iter().enumerate().take(m) {
                for (column, sum) in sums.iter().enumerate().take(n / 4) {
                    let codes = sum.each(|x| elem_d.encode(x));
                    write(d, bits_d, place(row, column), codes);
                }
            }
        }
    }
}

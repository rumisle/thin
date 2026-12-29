//! The matrix instructions: `D = A * B + C`, spread over the lanes of a wave.
//!
//! A [`Form`] says what an instruction multiplies and where each element is. One
//! evaluator runs them all, a few columns of D at once.

use super::dot::{pow2, Elem, Lanes, Sum};
use super::format::e8m0;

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
    /// D's and C's.
    pub d: Elem,
    /// How many dwords of A, B and D a lane holds before the next lane goes on. One that
    /// is no multiple of it is in one piece.
    pub turns: [usize; 3],
    /// Whether B has two elements for each one of A: of every four an index picks two.
    pub sparse: bool,
    /// How many products are added at once.
    pub step: usize,
    /// How.
    pub sum: Sum,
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
    /// Every block of so many reads one block of A.
    share: usize,
    /// Which one, or which index set of a sparse form.
    pick: usize,
    /// The sixteen lanes of B each sixteen read.
    quarters: [usize; 4],
}

/// `blgp`'s ways to spread B.
const QUARTERS: [[usize; 4]; 8] = [
    [0, 1, 2, 3],
    [0, 1, 0, 1],
    [2, 3, 2, 3],
    [1, 2, 3, 0],
    [0; 4],
    [1; 4],
    [2; 4],
    [3; 4],
];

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
    /// Of `len` elements of `bits`, `width` such lines beside each other in each of
    /// `beside` blocks.
    fn new(wave: usize, width: usize, beside: usize, len: usize, bits: u32, turn: usize) -> Line {
        let stride = width * beside;
        let lanes = wave / stride;
        let each = len / lanes;
        let turn = turn * 32 / bits as usize;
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

/// The elements at one place in `N` lanes.
#[inline(always)]
fn read<const N: usize, const W: usize>(
    rows: &[[u32; W]],
    bits: u32,
    (lane, place): (usize, usize),
) -> [u64; N] {
    let at = place * bits as usize;
    let (row, shift, mask) = (at / 32, at % 32, u64::MAX >> (64 - bits));
    let dwords = |row: usize| &rows[row][lane..lane + N];
    let low = dwords(row);
    if shift + bits as usize <= 32 {
        std::array::from_fn(|l| u64::from(low[l]) >> shift & mask)
    } else {
        let high = dwords(row + 1);
        std::array::from_fn(|l| (u64::from(high[l]) << 32 | u64::from(low[l])) >> shift & mask)
    }
}

/// Writes them.
#[inline(always)]
fn write<const N: usize, const W: usize>(
    rows: &mut [[u32; W]],
    bits: u32,
    (lane, place): (usize, usize),
    codes: &[u64; N],
) {
    let at = place * bits as usize;
    let (row, shift, mask) = (at / 32, at % 32, u64::MAX >> (64 - bits));
    for l in 0..N {
        let to = &mut rows[row][lane + l];
        *to = *to & !((mask << shift) as u32) | (codes[l] << shift) as u32;
    }
    if bits == 64 {
        (0..N).for_each(|l| rows[row + 1][lane + l] = (codes[l] >> 32) as u32);
    }
}

impl Form {
    /// The fields it reads.
    pub const FIELDS: &'static [&'static str] = &[
        "neg_lo", "neg_hi", "clamp", "index_key", "cbsz", "abid", "blgp", "neg",
    ];

    /// What the values of [`Form::FIELDS`] make of it.
    pub fn options(&self, fields: [u64; 8]) -> Options {
        let [neg_lo, neg_hi, clamp, index_key, cbsz, abid, blgp, neg] = fields.map(|x| x as usize);
        let bit = |x: usize, n: usize| x >> n & 1 == 1;
        // An integer's sign is asked for with the bits that flip a float's.
        let elem = |of: &[Elem], by: usize, n: usize| match *of {
            [Elem::Unsigned(bits)] if bit(neg_lo, n) => Elem::Signed(bits),
            [one] => one,
            _ => of[by],
        };
        // With inputs of a byte or less no sign is flipped, C's neither.
        let flips = self.a[0].bits() >= 16;
        let both = |n| [neg_lo | neg, neg_hi | neg].map(|x| flips && bit(x, n));
        let spread = |of: &[Elem], by| if of.len() == 1 { by } else { 0 };
        let share = 1 << spread(self.a, cbsz);
        Options {
            a: elem(self.a, cbsz, 0),
            b: elem(self.b, blgp, 1),
            flip: [both(0), both(1)],
            abs_c: flips && bit(neg_hi, 2),
            neg_c: both(2)[0],
            clamp: clamp != 0,
            share: if self.sparse { 1 } else { share },
            pick: if self.sparse && share > 1 { 0 } else { abid + index_key },
            quarters: QUARTERS[spread(self.b, blgp)],
        }
    }

    /// Adds `A * B` to the C that is in `d`. `index` is a sparse form's. `scales` holds
    /// the e8m0 codes of A's rows and B's columns, for 32 products at a time.
    pub fn run<const W: usize>(
        &self,
        o: &Options,
        (a, b): (&[[u32; W]], &[[u32; W]]),
        index: Option<&[u32; W]>,
        scales: Option<[&[[u32; W]]; 2]>,
        d: &mut [[u32; W]],
    ) {
        match self.shape[1] {
            4 => self.columns::<4, W>(o, a, b, index, scales, d),
            _ => self.columns::<16, W>(o, a, b, index, scales, d),
        }
    }

    /// The same, `N` columns at once.
    fn columns<const N: usize, const W: usize>(
        &self,
        o: &Options,
        a: &[[u32; W]],
        b: &[[u32; W]],
        index: Option<&[u32; W]>,
        scales: Option<[&[[u32; W]]; 2]>,
        d: &mut [[u32; W]],
    ) {
        let [m, n, k] = self.shape;
        let (blocks, [turn_a, turn_b, turn_d]) = (self.blocks, self.turns);
        let (bits_a, bits_b, bits_d) = (o.a.bits(), o.b.bits(), self.d.bits());
        let per = if self.sparse { 2 } else { 1 };
        let run_d = turn_d * 32 / bits_d as usize;
        let beside = (W * run_d / (m * n)).clamp(1, blocks);
        let line_a = Line::new(W, m, blocks, k, bits_a, turn_a);
        let line_b = Line::new(W, n, blocks, k * per, bits_b, turn_b);
        let line_d = Line::new(W, n, beside, m, bits_d, turn_d);
        let sign = |bits: u32, flip: bool| u64::from(flip) << (bits - 1);

        let step = self.step.min(k);
        let mut of_a = [Lanes::<N>::ZERO; STEP];
        let mut of_b = [Lanes::<N>::ZERO; 2 * STEP];
        let mut picked = [Lanes::<N>::ZERO; STEP];
        for part in 0..blocks * (n / N) {
            let (block, column) = (part / (n / N), part % (n / N) * N);
            let block_a = if self.sparse { block } else { block / o.share * o.share + o.pick };
            let place = |row| {
                let (lane, place) = line_d.at(block, row);
                (lane + column, place)
            };
            let mut sums = [[0.0; N]; ROWS];
            for (row, sum) in sums.iter_mut().enumerate().take(m) {
                let codes = read(d, bits_d, place(row)).map(|x| {
                    let x = if o.abs_c { x & !sign(bits_d, true) } else { x };
                    x ^ sign(bits_d, o.neg_c)
                });
                *sum = Lanes::decode(self.d, &codes).value;
            }
            for first in (0..k).step_by(step) {
                for (q, to) in of_b.iter_mut().enumerate().take(step * per) {
                    let (lane, place) = line_b.at(block, first * per + q);
                    let lane = o.quarters[(lane + column) / 16] * 16 + (lane + column) % 16;
                    let codes = read(b, bits_b, (lane, place));
                    *to = Lanes::decode(o.b, &codes);
                    if !self.sparse && o.flip[1][q % 2] {
                        *to = to.negated();
                    }
                    if let Some([_, scales]) = scales {
                        let codes = read(scales, 8, (first / 32 * n + column, 0));
                        *to = to.times(&codes.map(scale));
                    }
                }
                for (row, sum) in sums.iter_mut().enumerate().take(m) {
                    let mut codes = [0; STEP];
                    for (q, code) in codes.iter_mut().enumerate().take(step) {
                        let (lane, place) = line_a.at(block_a, first + q);
                        let flip = o.flip[0][q % 2] ^ (self.sparse && o.flip[1][q % 2]);
                        [*code] = read(a, bits_a, (lane + row, place));
                        *code ^= sign(bits_a, flip);
                        if let Some(index) = index {
                            let sets = index[lane + row] >> (2 * (o.pick * line_a.each + place));
                            picked[q] = of_b[q / 2 * 4 + (sets & 3) as usize];
                        }
                    }
                    let decoded = Lanes::decode(o.a, &codes);
                    let by = scales.map_or(1.0, |[scales, _]| {
                        let [code] = read(scales, 8, (first / 32 * m + row, 0));
                        scale(code)
                    });
                    for (q, to) in of_a.iter_mut().enumerate().take(step) {
                        to.value = [decoded.value[q] * by; N];
                        to.scale = [decoded.scale[q] * by; N];
                    }
                    let b = if index.is_some() { &picked } else { &of_b[..STEP] };
                    self.sum.add(&of_a[..step], &b[..step], sum, o.clamp);
                }
            }
            for (row, sum) in sums.iter().enumerate().take(m) {
                write(d, bits_d, place(row), &sum.map(|x| self.d.encode(x)));
            }
        }
    }
}

/// What an e8m0 code scales by.
fn scale(code: u64) -> f64 {
    e8m0(code as u8).map_or(f64::NAN, pow2)
}

#[cfg(test)]
mod shim {
    #[derive(Debug)]
    pub enum Known { Measured, Copied(&'static str), Assumed(&'static str) }
    pub struct Row { pub name: &'static str, pub targets: &'static [&'static str], pub form: super::Form, pub known: Known }
    pub const fn row(name: &'static str, targets: &'static [&'static str], form: super::Form, known: Known) -> Row { Row { name, targets, form, known } }
    macro_rules! matrix { ($x:expr) => { $x } }
    #[path = "../tables/matrix.rs"]
    pub mod table;
}
#[cfg(test)]
mod tests {
    use super::*;
    use super::shim::table::ROWS;

    fn check<const W: usize>(form: &Form, o: &Options, n: &[usize], data: &[u32]) -> usize {
        let rows: Vec<[u32; W]> = data.chunks(W).map(|c| c.try_into().unwrap()).collect();
        let (a, rest) = rows.split_at(n[0]);
        let (b, rest) = rest.split_at(n[1]);
        let (c, rest) = rest.split_at(n[2]);
        let (i, rest) = rest.split_at(n[3]);
        let (s, want) = rest.split_at(n[4]);
        let mut d = c.to_vec();
        let scales = (n[4] > 0).then(|| [&s[..1], &s[1..]]);
        form.run(o, (a, b), i.first(), scales, &mut d);
        let mut bad = 0;
        for (x, y) in d.iter().flatten().zip(want.iter().flatten()) {
            if x != y { if bad < 3 { println!("{:e} for {:e}", f32::from_bits(*x), f32::from_bits(*y)) } bad += 1; }
        }
        bad
    }

    #[test]
    fn captures() {
        let raw = std::fs::read("captures").unwrap();
        let mut at = 0;
        let mut all = std::collections::BTreeMap::<String, (usize, usize)>::new();
        while at < raw.len() {
            let end = at + raw[at..].iter().position(|x| *x == b'\n').unwrap();
            let head = std::str::from_utf8(&raw[at..end]).unwrap();
            at = end + 1;
            let h: Vec<&str> = head.split(' ').collect();
            let row = ROWS.iter().find(|r| r.name == h[1] && r.targets.contains(&h[0])).expect(head);
            let fields: Vec<u64> = h[2].split(',').map(|x| x.parse().unwrap()).collect();
            let o = row.form.options(fields.try_into().unwrap());
            let n: Vec<usize> = h[3..].iter().map(|x| x.parse().unwrap()).collect();
            let w = if h[0] == "gfx1201" { 32 } else { 64 };
            let size = w * (n[1..].iter().sum::<usize>() + n[3]);
            let e = all.entry(format!("{} {}", h[0], h[1])).or_default();
            for _ in 0..n[0] {
                let words: Vec<u32> = raw[at..at + 4 * size].chunks(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
                at += 4 * size;
                let bad = if w == 32 { check::<32>(&row.form, &o, &n[1..], &words) } else { check::<64>(&row.form, &o, &n[1..], &words) };
                if bad > 0 { println!(" {bad} {head}") }
                e.0 += bad;
                e.1 += w * n[3];
            }
        }
        for (name, (bad, of)) in all { println!("{name}: {bad} of {of}"); }
    }
}

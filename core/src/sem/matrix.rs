//! The matrix instructions: `D = A * B + C`, spread over the lanes of a wave.
//!
//! A [`Form`] says what an instruction multiplies and where each element is. One
//! evaluator runs them all, four columns of D at once.

use super::dot::{pow2, Elem, Factor, Four, Sum};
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
    /// Whether B has two elements for each one of A: of every four an index picks two.
    pub sparse: bool,
    /// How many dwords of A and of B a lane holds before the next lane goes on. One that is
    /// no multiple of it is in one piece.
    pub turns: [usize; 2],
    /// How many rows of D a lane holds before the next one goes on.
    pub rows: usize,
}

/// How a unit adds, as a type: each has its own [`Form::run`], compiled for it.
pub trait Unit {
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
        let mut four = self.elem.decode(read(self.rows, self.elem.bits(), (lane, place)));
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
fn read<const W: usize>(
    rows: &[[u32; W]],
    bits: u32,
    (lane, place): (usize, usize),
) -> [u64; 4] {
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
        // Which of B's a sparse form flips is up to the place in A it is picked for.
        let picked = [0, 1].map(|n| both(0)[n] ^ both(1)[n]);
        let spread = |of: &[Elem], by| if of.len() == 1 { by } else { 0 };
        let share = 1 << spread(self.a, cbsz);
        Options {
            a: elem(self.a, cbsz, 0),
            b: elem(self.b, blgp, 1),
            flip: if self.sparse { [picked, [false; 2]] } else { [both(0), both(1)] },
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
    pub fn run<U: Unit, const W: usize>(
        &self,
        o: &Options,
        (a, b): (&[[u32; W]], &[[u32; W]]),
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
            quarters: QUARTERS[0],
            scales: scales.map(|s| s[0]),
        };
        let b = Side {
            rows: b,
            elem: o.b,
            line: Line::new(W, n, blocks, k * per, turn(1, o.b)),
            flip: o.flip[1],
            quarters: o.quarters,
            scales: scales.map(|s| s[1]),
        };

        let sign = 1 << (bits_d - 1);
        let step = U::ORDER.len();
        let mut of_a = [[Factor::ZERO; ROWS / 4]; STEP];
        let mut of_b = [[Factor::ZERO; 2 * STEP]; ROWS / 4];
        for block in 0..blocks {
            let block_a = if self.sparse { block } else { block / o.share * o.share + o.pick };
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
                    write(d, bits_d, place(row, column), sum.0.map(|x| elem_d.encode(x)));
                }
            }
        }
    }
}

#[cfg(test)]
mod shim {
    #[derive(Debug)]
    pub enum Known { Measured, Copied(&'static str), Assumed(&'static str) }
    pub struct Row { pub name: &'static str, pub targets: &'static [&'static str], pub form: super::Form, pub run: (Run<32>, Run<64>), pub known: Known }
    pub type Run<const W: usize> = fn(&super::Form, &super::Options, (&[[u32; W]], &[[u32; W]]), Option<&[u32; W]>, Option<[&[[u32; W]]; 2]>, &mut [[u32; W]]);
    pub const fn row(name: &'static str, targets: &'static [&'static str], (form, run): (super::Form, (Run<32>, Run<64>)), known: Known) -> Row { Row { name, targets, form, run, known } }
    macro_rules! matrix { ($u:ident, $x:expr) => { ($x, (crate::sem::matrix::Form::run::<$u, 32> as super::Run<32>, crate::sem::matrix::Form::run::<$u, 64> as super::Run<64>)) } }
    #[path = "../tables/matrix.rs"]
    pub mod table;
}
#[cfg(test)]
mod tests {
    use super::*;
    use super::shim::table::ROWS;

    fn check<const W: usize>(run: super::shim::Run<W>, form: &Form, o: &Options, n: &[usize], data: &[u32]) -> usize {
        let rows: Vec<[u32; W]> = data.chunks(W).map(|c| c.try_into().unwrap()).collect();
        let (a, rest) = rows.split_at(n[0]);
        let (b, rest) = rest.split_at(n[1]);
        let (c, rest) = rest.split_at(n[2]);
        let (i, rest) = rest.split_at(n[3]);
        let (s, want) = rest.split_at(n[4]);
        let mut d = c.to_vec();
        let scales = (n[4] > 0).then(|| [&s[..1], &s[1..]]);
        run(form, o, (a, b), i.first(), scales, &mut d);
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
                let bad = if w == 32 { check::<32>(row.run.0, &row.form, &o, &n[1..], &words) } else { check::<64>(row.run.1, &row.form, &o, &n[1..], &words) };
                if bad > 0 { println!(" {bad} {head}") }
                e.0 += bad;
                e.1 += w * n[3];
            }
        }
        for (name, (bad, of)) in all { println!("{name}: {bad} of {of}"); }
    }

    fn time<const W: usize>(target: &str, name: &str, of: fn(&super::shim::Row) -> super::shim::Run<W>) {
        let row = ROWS.iter().find(|r| r.name == name && r.targets.contains(&target)).unwrap();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; 0x3C00_3C00 ^ (x as u32 & 0x83FF_83FF) };
        let regs: Vec<[u32; W]> = (0..64).map(|_| std::array::from_fn(|_| next())).collect();
        let mut d = vec![[0u32; W]; 32];
        let o = row.form.options([0; 8]);
        let macs = row.form.shape.iter().product::<usize>() * row.form.blocks;
        let n = 40_000_000 / macs;
        let t = std::time::Instant::now();
        for _ in 0..n { of(row)(&row.form, &o, (&regs[..16], &regs[16..32]), row.form.sparse.then_some(&regs[40]), None, &mut d); }
        let s = t.elapsed().as_secs_f64();
        println!("{target} {name}: {:.2} ns a MAC, {:.0} ns each, {:x}", s * 1e9 / (n * macs) as f64, s * 1e9 / n as f64, d[0][0]);
    }

    #[test]
    fn speed() {
        for name in ["v_wmma_f32_16x16x16_f16", "v_wmma_f16_16x16x16_f16", "v_wmma_f32_16x16x16_fp8_fp8", "v_wmma_i32_16x16x16_iu8", "v_wmma_i32_16x16x32_iu4", "v_swmmac_f32_16x16x32_f16"] { time::<32>("gfx1201", name, |r| r.run.0) }
        for name in ["v_mfma_f32_16x16x32_bf16", "v_mfma_f32_16x16x32_fp8_fp8", "v_mfma_f32_32x32x16_fp8_fp8", "v_mfma_i32_16x16x32_i8", "v_mfma_f32_16x16x4_f32", "v_mfma_f64_16x16x4_f64", "v_mfma_f32_4x4x4_16b_f16", "v_mfma_f32_16x16x128_f8f6f4"] { time::<64>("gfx950", name, |r| r.run.1) }
    }
}

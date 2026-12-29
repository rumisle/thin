//! The matrix instructions: `D = A * B + C`, spread over the lanes of a wave.
//!
//! A [`Form`] says what an instruction multiplies and where each element is. One
//! evaluator runs them all, sixteen columns of D at once.

use super::dot::{pow2, Elem, Lanes, Sum};

/// The products a step has at most.
const STEP: usize = 16;
/// The rows of a block at most.
const ROWS: usize = 32;

/// A matrix instruction.
#[derive(Clone, Copy, Debug)]
pub struct Form {
    /// D's rows and columns and the products of each of its elements, A's 0s that a
    /// sparse form leaves out not counted.
    pub shape: [usize; 3],
    /// How many such products it does at once, each on its own lanes.
    pub blocks: usize,
    /// A's elements.
    pub a: Elem,
    /// B's.
    pub b: Elem,
    /// D's and C's.
    pub d: Elem,
    /// Of A's rows, of B's columns and of D's columns: how many elements a lane holds
    /// before the next lane goes on.
    pub runs: [usize; 3],
    /// B has two elements for each of A's: of every four the index picks two.
    pub sparse: bool,
    /// How many products are added at once.
    pub step: usize,
    /// How.
    pub sum: Sum,
}

/// What an instruction's fields say.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// The bits to flip in elements of A and of B, the even and the odd ones.
    pub flip: [[u64; 2]; 2],
    /// Integers are clamped to their range after each step.
    pub clamp: bool,
    /// So many blocks read the same block of A, 2 to this power.
    pub share: u32,
    /// Which of them, or which of the index sets of a sparse form.
    pub pick: usize,
    /// Which sixteen lanes of B are read for each sixteen.
    pub quarters: [usize; 4],
}

/// Where a line of elements is.
struct Line {
    /// Lanes from one run of it to the next, and how many hold runs.
    stride: usize,
    groups: usize,
    run: usize,
    /// Blocks beside each other, and the elements a lane has of each.
    beside: usize,
    each: usize,
}

impl Line {
    /// Of `len` elements, `wide` such lines on lanes beside each other.
    fn new(lanes: usize, wide: usize, beside: usize, run: usize, len: usize) -> Line {
        let stride = wide * beside;
        let groups = lanes / stride;
        Line {
            stride,
            groups,
            run: run.min(len / groups),
            beside,
            each: len / groups,
        }
    }

    /// Element `n` of the first line of `block`: its lane, and which of the lane's it is.
    #[inline(always)]
    fn place(&self, block: usize, n: usize) -> (usize, usize) {
        let (turn, last) = (n / self.run, n % self.run);
        let lane = turn % self.groups * self.stride + block % self.beside * (self.stride / self.beside);
        let nth = turn / self.groups * self.run + last + block / self.beside * self.each;
        (lane, nth)
    }
}

/// Element `nth` of so many bits in `N` lanes from `lane` on.
#[inline(always)]
fn codes<const N: usize, const W: usize>(
    rows: &[[u32; W]],
    bits: u32,
    (lane, nth): (usize, usize),
) -> [u64; N] {
    let at = nth * bits as usize;
    let (row, shift) = (at / 32, at % 32);
    let dwords = |row: usize| -> &[u32; N] { rows[row][lane..][..N].try_into().unwrap() };
    let (low, mask) = (dwords(row), u64::MAX >> (64 - bits));
    if shift + bits as usize <= 32 {
        return low.map(|x| u64::from(x) >> shift & mask);
    }
    let high = dwords(row + 1);
    std::array::from_fn(|l| (u64::from(high[l]) << 32 | u64::from(low[l])) >> shift & mask)
}

impl Form {
    /// Adds `A * B` to the C that is in `d`. `index`: a sparse form's. `scales`: the codes of
    /// what A's rows and B's columns are scaled by, 32 products at a time.
    pub fn run<const W: usize>(
        &self,
        o: &Options,
        a: &[[u32; W]],
        b: &[[u32; W]],
        index: Option<&[u32; W]>,
        scales: Option<[&[u32; W]; 2]>,
        d: &mut [[u32; W]],
    ) {
        if self.shape[1] < 16 {
            self.columns::<4, W>(o, a, b, index, scales, d);
        } else {
            self.columns::<16, W>(o, a, b, index, scales, d);
        }
    }

    /// The same, `N` columns at once.
    fn columns<const N: usize, const W: usize>(
        &self,
        o: &Options,
        a: &[[u32; W]],
        b: &[[u32; W]],
        index: Option<&[u32; W]>,
        scales: Option<[&[u32; W]; 2]>,
        d: &mut [[u32; W]],
    ) {
        let [m, n, k] = self.shape;
        let per = if self.sparse { 2 } else { 1 };
        let beside = (W * self.runs[2] / (m * n)).clamp(1, self.blocks);
        let line_a = Line::new(W, m, self.blocks, self.runs[0], k);
        let line_b = Line::new(W, n, self.blocks, self.runs[1], k * per);
        let line_d = Line::new(W, n, beside, self.runs[2], m);
        let step = self.step.min(k);
        let mut splat = [Lanes::<N>::ZERO; STEP];
        let mut of_b = [Lanes::<N>::ZERO; 2 * STEP];
        let mut picked = [Lanes::<N>::ZERO; STEP];
        for at in 0..self.blocks * (n / N) {
            let (block, column) = (at / (n / N), at % (n / N) * N);
            let shared = (block >> o.share << o.share) + if self.sparse { 0 } else { o.pick };
            let mut sums = [[0.0; N]; ROWS];
            let place = |row| {
                let (lane, nth) = line_d.place(block, row);
                (lane + column, nth)
            };
            for (row, sum) in sums.iter_mut().enumerate().take(m) {
                *sum = Lanes::decode(self.d, &codes(d, self.d.bits(), place(row))).value;
            }
            for first in (0..k).step_by(step) {
                for q in 0..step * per {
                    let (lane, nth) = line_b.place(block, first * per + q);
                    let lane = o.quarters[(lane + column) / 16] * 16 + (lane + column) % 16;
                    let codes = codes(b, self.b.bits(), (lane, nth));
                    of_b[q] = Lanes::decode(self.b, &codes.map(|x| x ^ o.flip[1][nth % 2]));
                }
                for (row, sum) in sums.iter_mut().enumerate().take(m) {
                    let mut raw = [0; STEP];
                    let mut from = [0; STEP];
                    for q in 0..step {
                        let (lane, nth) = line_a.place(shared, first + q);
                        let [code] = codes(a, self.a.bits(), (lane + row, nth));
                        raw[q] = code ^ o.flip[0][nth % 2];
                        if let Some(index) = index {
                            let index = index[lane + row] >> (2 * (nth + o.pick * line_a.each));
                            from[q] = q / 2 * 4 + (index & 3) as usize;
                        }
                    }
                    let one = Lanes::decode(self.a, &raw);
                    for q in 0..step {
                        splat[q] = Lanes {
                            value: [one.value[q]; N],
                            scale: [one.scale[q]; N],
                        };
                    }
                    let b = if self.sparse {
                        (0..step).for_each(|q| picked[q] = of_b[from[q]]);
                        &picked[..step]
                    } else {
                        &of_b[..step]
                    };
                    self.sum.add(&splat[..step], b, sum, o.clamp);
                }
            }
            for (row, sum) in sums.iter().enumerate().take(m) {
                let (lane, nth) = place(row);
                let bits = self.d.bits() as usize;
                let shift = nth * bits % 32;
                for (l, x) in sum.iter().enumerate() {
                    let code = self.d.encode(*x) << shift;
                    let kept = u64::from(d[nth * bits / 32][lane + l]) & !(u64::MAX >> (64 - bits) << shift);
                    let all = kept | code;
                    d[nth * bits / 32][lane + l] = all as u32;
                    if bits == 64 {
                        d[nth * bits / 32 + 1][lane + l] = (all >> 32) as u32;
                    }
                }
            }
        }
        let _ = (pow2(0), scales);
    }
}

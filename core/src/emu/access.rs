//! Memory instructions: where each lane goes, and what it moves there.

use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;

use super::crowd::Crowd;
use super::memory::{self, Memory, Words};
use super::order::{Id, Order, Span, PAGE};
use super::wave::{pack, Compute, Wave};
use super::Fault;

/// Which memory an instruction is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// The launch's arrays.
    Global,
    /// The workgroup's.
    Lds,
    /// The lane's own.
    Scratch,
}

/// A lane's address: the sum of what is given.
#[derive(Clone, Copy, Debug, Default)]
pub struct Address {
    /// A row, and whether the next one is its high dword.
    pub row: Option<(u16, bool)>,
    /// A scalar, and whether the next one is its high dword.
    pub scalar: Option<(u8, bool)>,
    /// A constant.
    pub offset: i64,
}

impl Address {
    /// What every lane adds to its own.
    fn common(&self, scalars: &[u32; 256]) -> u64 {
        let scalar = self.scalar.map_or(0, |(cell, wide)| {
            let high = if wide { scalars[cell as usize + 1] } else { 0 };
            u64::from(high) << 32 | u64::from(scalars[cell as usize])
        });
        scalar.wrapping_add(self.offset as u64)
    }

    /// Every lane's.
    #[inline]
    fn lanes<const W: usize>(&self, wave: &Wave<W>) -> [u64; W] {
        let mut out = [self.common(&wave.scalars); W];
        if let Some((row, wide)) = self.row {
            for (x, low) in out.iter_mut().zip(&wave.vectors[row as usize]) {
                *x = x.wrapping_add(u64::from(*low));
            }
            if wide {
                for (x, high) in out.iter_mut().zip(&wave.vectors[row as usize + 1]) {
                    *x = x.wrapping_add(u64::from(*high) << 32);
                }
            }
        }
        out
    }
}

/// What a memory instruction does with a place.
#[derive(Clone, Copy, Debug)]
pub enum Does {
    /// Reads it into rows from this one on.
    Load(u16),
    /// Writes rows from this one on.
    Store(u16),
    /// Both at once: the rows of its data, and of the old value if it is asked for.
    Atomic(&'static Compute, u16, Option<u16>),
}

/// A vector memory instruction, or one of the two places of an instruction with two.
#[derive(Clone, Copy, Debug)]
pub struct Access {
    /// Where.
    pub space: Space,
    /// Each lane's address.
    pub address: Address,
    /// What it does there.
    pub does: Does,
    /// The bytes each lane moves.
    pub bytes: u32,
}

/// The memories a wave reaches.
#[derive(Clone, Copy, Debug)]
pub struct Reached<'a> {
    /// The launch's arrays.
    pub arrays: &'a Memory<'a>,
    /// Who touched them, where workgroups are apart.
    pub crowds: &'a [Crowd],
    /// Its workgroup's LDS.
    pub lds: &'a Words,
    /// Its lanes' scratch, one lane's after another's.
    pub scratch: &'a Words,
    /// Its workgroup.
    pub group: u32,
}

/// The lanes that are in one piece of memory.
struct Piece<'a, const W: usize> {
    words: &'a Words,
    /// Which memory it is, as in a [`super::order::Place`].
    ground: Option<u32>,
    /// Each lane's byte in it, and how far into `words` byte 0 is.
    at: [usize; W],
    skew: usize,
    on: u64,
}

impl Access {
    /// Runs it, as access `id` of step `step`.
    pub fn run<const W: usize>(
        &self,
        wave: &mut Wave<W>,
        reached: &Reached,
        order: &mut Order,
        (id, step): (Id, u32),
    ) -> Result<(), Fault> {
        let to = self.address.lanes(wave);
        let mut left = wave.exec();
        while left != 0 {
            let piece = self.piece(reached, &to, left)?;
            left &= !piece.on;
            let mut lanes = piece.on;
            while lanes != 0 {
                let span = self.span(&piece, &mut lanes);
                let all = span.at..span.at + span.bytes;
                let mut touch = |at, changed| match piece.ground {
                    Some(_) => order.touch(id, &span, at, changed).map_err(Fault::Race),
                    None => Ok(()),
                };
                match self.does {
                    Does::Load(row) => {
                        load(&mut wave.vectors[row as usize..], &piece, &span);
                        touch(all, false)?;
                    }
                    Does::Store(row) => {
                        let array = piece.ground.and_then(|g| (g as usize).checked_sub(1));
                        let crowd = array.and_then(|k| reached.crowds.get(k));
                        let rows = &wave.vectors[row as usize..];
                        for part in span.pages() {
                            let who = [reached.group, step];
                            let mut page = crowd.map(|c| c.open(part.start / PAGE, who));
                            store(rows, &piece, &span, part, |at, changed| {
                                if let Some(page) = &mut page {
                                    page.store(at.clone(), changed);
                                }
                                touch(at, changed)
                            })?;
                        }
                    }
                    Does::Atomic(f, data, old) => {
                        let changed = atomic(wave, &piece, &span, (f, data, old));
                        touch(all, changed)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The first lanes of `left` whose bytes are one after another, which it takes out.
    fn span<const W: usize>(&self, piece: &Piece<W>, left: &mut u64) -> Span {
        let (lane, each) = (left.trailing_zeros() as usize, self.bytes as usize);
        let first = piece.at[lane];
        let follows = |all: bool, (n, at): (usize, &usize)| all & (*at == first + n * each);
        let lanes = match self.does {
            // (Those may share a place, and one sees what the other did.)
            Does::Atomic(..) => 1,
            _ if *left == Wave::<W>::ALL && piece.at.iter().enumerate().fold(true, follows) => W,
            _ => {
                let next = |n: &usize| {
                    let l = lane + n;
                    l < W && *left >> l & 1 == 1 && piece.at[l] == first + n * each
                };
                (1..).take_while(next).count() + 1
            }
        };
        *left &= !(u64::MAX >> (64 - lanes) << lane);
        Span {
            ground: piece.ground.unwrap_or(0),
            at: first,
            bytes: lanes * each,
            lane,
            each,
        }
    }

    /// The memory the first lane of `left` is in, and all that are in it too.
    #[inline]
    fn piece<'a, const W: usize>(
        &self,
        reached: &Reached<'a>,
        to: &[u64; W],
        left: u64,
    ) -> Result<Piece<'a, W>, Fault> {
        let lane = left.trailing_zeros();
        let nowhere = || Fault::Unmapped {
            lane,
            address: to[lane as usize],
        };
        let (words, ground, base, len, skew, apart) = match self.space {
            Space::Global => {
                let found = reached.arrays.below(to[lane as usize]);
                let k = found.ok_or_else(nowhere)?;
                let b = &reached.arrays.buffers[k];
                (b.words(), Some(k as u32 + 1), b.base, b.len, b.skew, 0)
            }
            Space::Lds => (reached.lds, Some(0), 0, 4 * reached.lds.len() as u64, 0, 0),
            Space::Scratch => {
                let each = 4 * reached.scratch.len() / W;
                (reached.scratch, None, 0, each as u64, 0, each)
            }
        };
        // One more than the last offset there is room at.
        let room = (len + 1).saturating_sub(u64::from(self.bytes));
        let (mut at, mut fits) = ([0; W], [false; W]);
        for l in 0..W {
            let offset = to[l].wrapping_sub(base);
            fits[l] = offset < room;
            at[l] = offset as usize + l * apart;
        }
        let eights = fits.chunks_exact(8).enumerate();
        let on = eights.fold(0, |on, (n, eight)| on | u64::from(pack(eight)) << (8 * n)) & left;
        if on == 0 {
            return Err(nowhere());
        }
        Ok(Piece {
            words,
            ground,
            at,
            skew,
            on,
        })
    }
}

/// Reads `span` into rows.
fn load<const W: usize>(rows: &mut [[u32; W]], piece: &Piece<W>, span: &Span) {
    let first = span.at + piece.skew;
    if (first | span.each) % 4 == 0 {
        // Whole dwords, a row at once.
        let (each, words) = (span.each / 4, &piece.words[first / 4..][..span.bytes / 4]);
        for (n, row) in rows.iter_mut().enumerate().take(each) {
            let from = words[n..].iter().step_by(each);
            for (x, word) in row[span.lane..].iter_mut().zip(from) {
                *x = word.load(Relaxed);
            }
        }
        return;
    }
    for (n, row) in rows.iter_mut().enumerate().take(span.each.div_ceil(4)) {
        let mask = u32::MAX >> (32 - 8 * (span.each - 4 * n).min(4));
        for (l, x) in row[span.lane..][..span.bytes / span.each]
            .iter_mut()
            .enumerate()
        {
            *x = memory::load(piece.words, first + l * span.each + 4 * n) & mask;
        }
    }
}

/// Writes the bytes `at` of `span` from rows, and tells `done` of each run of them whether that
/// changed them.
fn store<const W: usize>(
    rows: &[[u32; W]],
    piece: &Piece<W>,
    span: &Span,
    at: Range<usize>,
    mut done: impl FnMut(Range<usize>, bool) -> Result<(), Fault>,
) -> Result<(), Fault> {
    let mut lane = span.lane + (at.start - span.at) / span.each;
    let mut into = (at.start - span.at) % span.each;
    let (mut from, mut last) = (at.start, None);
    let mut here = at.start;
    while here < at.end {
        // (A dword that is in two pages is stored in two parts.)
        let bytes = (4 - into % 4).min(span.each - into).min(at.end - here);
        let x = rows[into / 4][lane] >> (into % 4 * 8);
        let changed = memory::store(piece.words, here + piece.skew, bytes, x);
        if last.is_some_and(|last| last != changed) {
            done(from..here, !changed)?;
            from = here;
        }
        last = Some(changed);
        (here, into) = (here + bytes, into + bytes);
        if into == span.each {
            (into, lane) = (0, lane + 1);
        }
    }
    last.map_or(Ok(()), |changed| done(from..at.end, changed))
}

/// Changes the one lane of `span` at once, with the data in rows from `data` on, and gives what was
/// there to those from `old` on; whether it is something else now.
fn atomic<const W: usize>(
    wave: &mut Wave<W>,
    piece: &Piece<W>,
    span: &Span,
    (f, data, old): (&Compute, u16, Option<u16>),
) -> bool {
    let (l, at) = (span.lane, span.at + piece.skew);
    let given = |n| {
        wave.vectors
            .get(data as usize + n)
            .map_or(0, |r: &[u32; W]| r[l])
    };
    let given = std::array::from_fn(given);
    let mut was = [0; 2];
    let dwords = span.each / 4;
    (0..dwords).for_each(|n| was[n] = memory::load(piece.words, at + 4 * n));
    let new = f.change(wave.mode, was, given);
    for n in 0..dwords {
        memory::store(piece.words, at + 4 * n, 4, new[n]);
        if let Some(old) = old {
            wave.vectors[old as usize + n][l] = was[n];
        }
    }
    was != new
}

/// A scalar load.
#[derive(Clone, Copy, Debug)]
pub struct Scalar {
    /// Its address; of a row there is none.
    pub address: Address,
    /// Its first register, if it is kept.
    pub to: Option<u8>,
    /// Its dwords.
    pub dwords: u8,
}

impl Scalar {
    /// Runs it, as access `id`.
    pub fn run(
        &self,
        scalars: &mut [u32; 256],
        arrays: &Memory,
        order: &mut Order,
        id: Id,
    ) -> Result<(), Fault> {
        let to = self.address.common(scalars) & !3;
        let n = usize::from(self.dwords);
        let nowhere = || Fault::Unmapped {
            lane: 0,
            address: to,
        };
        let Some(k) = arrays.below(to) else {
            return Err(nowhere());
        };
        let b = &arrays.buffers[k];
        if to - b.base + 4 * n as u64 > b.len {
            return Err(nowhere());
        }
        let span = Span {
            ground: k as u32 + 1,
            at: (to - b.base) as usize,
            bytes: 4 * n,
            lane: 0,
            each: 4 * n,
        };
        if let Some(cell) = self.to {
            for (n, x) in scalars[cell as usize..][..n].iter_mut().enumerate() {
                *x = memory::load(b.words(), span.at + b.skew + 4 * n);
            }
        }
        let all = span.at..span.at + span.bytes;
        order.touch(id, &span, all, false).map_err(Fault::Race)
    }
}

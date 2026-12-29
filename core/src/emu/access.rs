//! Memory instructions: where each lane goes, and what it moves there.

use super::crowd::Crowd;
use super::memory::{self, Memory, Words};
use super::order::{each, Id, Lanes, Order};
use super::semantics::Rmw;
use super::wave::{pack, Wave};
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
    Atomic(Rmw, u16, Option<u16>),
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
            for n in 0..self.parts() {
                let changed = self.transfer(wave, &piece, n, reached, step);
                let Some(ground) = piece.ground else { continue };
                let lanes = Lanes {
                    ground,
                    at: &piece.at,
                    plus: 4 * n,
                    bytes: self.part(n),
                    on: piece.on,
                    changed,
                };
                order.touch(id, &lanes).map_err(Fault::Race)?;
            }
        }
        Ok(())
    }

    /// How many pieces a lane's bytes are moved in: dwords, but for an atomic.
    fn parts(&self) -> usize {
        match self.does {
            Does::Atomic(..) => 1,
            _ => self.bytes.div_ceil(4) as usize,
        }
    }

    /// The bytes of the `n`th.
    fn part(&self, n: usize) -> usize {
        match self.does {
            Does::Atomic(..) => self.bytes as usize,
            _ => (self.bytes as usize - 4 * n).min(4),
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
        let (words, ground, base, len, skew, apart) = match self.space {
            Space::Global => {
                let found = reached.arrays.below(to[lane as usize]);
                let k = found.ok_or(Fault::Unmapped(lane))?;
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
            return Err(Fault::Unmapped(lane));
        }
        Ok(Piece {
            words,
            ground,
            at,
            skew,
            on,
        })
    }

    /// Moves the `n`th part of each lane; the lanes whose store changed something.
    #[inline]
    fn transfer<const W: usize>(
        &self,
        wave: &mut Wave<W>,
        piece: &Piece<W>,
        n: usize,
        reached: &Reached,
        step: u32,
    ) -> u64 {
        let words = piece.words;
        let at = |l: usize| piece.at[l] + piece.skew + 4 * n;
        let bytes = self.part(n);
        let mut changed = 0;
        match self.does {
            Does::Load(row) => {
                let row = &mut wave.vectors[row as usize + n];
                let mask = u32::MAX >> (32 - 8 * bytes);
                each(piece.on).for_each(|l| row[l] = memory::load(words, at(l)) & mask);
            }
            // (The highest lane's stays where several write one place.)
            Does::Store(row) => {
                let row = &wave.vectors[row as usize + n];
                let array = piece.ground.and_then(|g| (g as usize).checked_sub(1));
                match array.and_then(|k| reached.crowds.get(k)) {
                    Some(crowd) => {
                        let id = crowd.visitor(reached.group, step);
                        let mut held = None;
                        for l in each(piece.on) {
                            let at = [piece.at[l] + 4 * n, piece.skew];
                            let new = crowd.store(&mut held, words, at, bytes, row[l], id);
                            changed |= u64::from(new) << l;
                        }
                    }
                    None => each(piece.on).for_each(|l| {
                        changed |= u64::from(memory::store(words, at(l), bytes, row[l])) << l;
                    }),
                }
            }
            Does::Atomic(f, data, old) => {
                let dwords = self.bytes as usize / 4;
                for l in each(piece.on) {
                    let given = |n| {
                        wave.vectors
                            .get(data as usize + n)
                            .map_or(0, |r: &[u32; W]| r[l])
                    };
                    let given = std::array::from_fn(given);
                    let mut was = [0; 2];
                    (0..dwords).for_each(|n| was[n] = memory::load(words, at(l) + 4 * n));
                    let new = f(was, given);
                    for n in 0..dwords {
                        memory::store(words, at(l) + 4 * n, 4, new[n]);
                        if let Some(old) = old {
                            wave.vectors[old as usize + n][l] = was[n];
                        }
                    }
                    changed |= u64::from(was != new) << l;
                }
            }
        }
        changed
    }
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
        let k = arrays.below(to).ok_or(Fault::Unmapped(0))?;
        let b = &arrays.buffers[k];
        if to - b.base + 4 * n as u64 > b.len {
            return Err(Fault::Unmapped(0));
        }
        let at: [usize; 16] = std::array::from_fn(|n| (to - b.base) as usize + 4 * n);
        if let Some(cell) = self.to {
            for (n, at) in at[..n].iter().enumerate() {
                scalars[cell as usize + n] = memory::load(b.words(), at + b.skew);
            }
        }
        let lanes = Lanes {
            ground: k as u32 + 1,
            at: &at,
            plus: 0,
            bytes: 4,
            on: (1 << n) - 1,
            changed: 0,
        };
        order.touch(id, &lanes).map_err(Fault::Race)
    }
}

//! Memory instructions: where each lane goes, and what it moves there.

use super::memory::{self, Memory, Words};
use super::wave::Compute;
use super::wave::Wave;
use super::Fault;
use crate::table::{By, Flag, Op, Unit};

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

impl Space {
    /// That of `op`, by what its address is made of.
    pub fn of(op: &Op) -> Space {
        let by = |f: fn(&By) -> bool| op.slots.iter().any(|slot| f(&slot.by));
        match op.unit {
            Unit::Ds => Space::Lds,
            Unit::Vmem if op.is(Flag::Flat) && !by(|b| matches!(b, By::Base(_))) => Space::Scratch,
            _ => Space::Global,
        }
    }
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
    fn lanes<const W: usize>(&self, wave: &Wave<W>, out: &mut [u64; W]) {
        let common = self.common(&wave.scalars);
        let Some((row, wide)) = self.row else {
            *out = [common; W];
            return;
        };
        let low = &wave.vectors[row as usize];
        for (x, low) in out.iter_mut().zip(low) {
            *x = common.wrapping_add(u64::from(*low));
        }
        if wide {
            for (x, high) in out.iter_mut().zip(&wave.vectors[row as usize + 1]) {
                *x = x.wrapping_add(u64::from(*high) << 32);
            }
        }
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
pub struct Reach<'a> {
    /// The launch's arrays.
    pub global: &'a Memory<'a>,
    /// Its workgroup's LDS.
    pub lds: &'a Words,
    /// Its lanes' scratch, one lane's after another's.
    pub scratch: &'a Words,
}

/// Which lanes are in one piece of memory, and where in it.
struct Piece<'a, const W: usize> {
    words: &'a Words,
    at: [usize; W],
    on: u64,
}

impl Access {
    /// Runs it.
    pub fn run<const W: usize>(&self, wave: &mut Wave<W>, reach: Reach) -> Result<(), Fault> {
        let mut to = [0; W];
        self.address.lanes(wave, &mut to);
        let mut left = wave.exec();
        while left != 0 {
            let piece = self.piece(reach, &to, left)?;
            left &= !piece.on;
            self.transfer(wave, &piece);
        }
        Ok(())
    }

    /// The memory the first lane of `left` is in, and all that are in it too.
    #[inline]
    fn piece<'a, const W: usize>(
        &self,
        reach: Reach<'a>,
        to: &[u64; W],
        left: u64,
    ) -> Result<Piece<'a, W>, Fault> {
        let first = to[left.trailing_zeros() as usize];
        let (words, base, len, skew, each) = match self.space {
            Space::Global => {
                let Some(b) = reach.global.below(first) else {
                    return Err(Fault::Unmapped(left.trailing_zeros()));
                };
                let b = &reach.global.buffers[b];
                (b.words, b.base, b.len, b.skew, 0)
            }
            Space::Lds => (reach.lds, 0, 4 * reach.lds.len() as u64, 0, 0),
            Space::Scratch => {
                let each = 4 * reach.scratch.len() / W;
                (reach.scratch, 0, each as u64, 0, each)
            }
        };
        // The greatest offset there is room at; without room for one, none.
        let room = (len + 1).saturating_sub(u64::from(self.bytes));
        let mut at = [0; W];
        let mut fits = [false; W];
        for l in 0..W {
            let offset = to[l].wrapping_sub(base);
            fits[l] = offset < room;
            at[l] = offset as usize + skew + l * each;
        }
        let mut on = 0;
        for (n, eight) in fits.chunks_exact(8).enumerate() {
            on |= u64::from(super::wave::pack(eight)) << (8 * n);
        }
        on &= left;
        if on == 0 {
            return Err(Fault::Unmapped(left.trailing_zeros()));
        }
        Ok(Piece { words, at, on })
    }

    #[inline]
    fn transfer<const W: usize>(&self, wave: &mut Wave<W>, piece: &Piece<W>) {
        let Piece { words, at, on } = piece;
        let dwords = self.bytes.div_ceil(4) as usize;
        let size = |n: usize| (self.bytes as usize - 4 * n).min(4);
        match self.does {
            Does::Load(row) => {
                for n in 0..dwords {
                    let row = &mut wave.vectors[row as usize + n];
                    let mask = u32::MAX >> (32 - 8 * size(n));
                    each(*on, |l| row[l] = memory::load(words, at[l] + 4 * n) & mask);
                }
            }
            // (The highest lane's stays where several write one place.)
            Does::Store(row) => {
                for n in 0..dwords {
                    let row = &wave.vectors[row as usize + n];
                    each(*on, |l| {
                        memory::store(words, at[l] + 4 * n, size(n), row[l])
                    });
                }
            }
            Does::Atomic(f, data, old) => each(*on, |l| {
                let data = data as usize;
                let given = std::array::from_fn(|n| wave.vectors.get(data + n).map_or(0, |r| r[l]));
                let mut was = [0; 2];
                (0..dwords).for_each(|n| was[n] = memory::load(words, at[l] + 4 * n));
                let new = f.change(wave.mode, was, given);
                for n in 0..dwords {
                    memory::store(words, at[l] + 4 * n, 4, new[n]);
                    if let Some(old) = old {
                        wave.vectors[old as usize + n][l] = was[n];
                    }
                }
            }),
        }
    }
}

/// Calls `f` for every lane in `on`.
#[inline(always)]
fn each(on: u64, mut f: impl FnMut(usize)) {
    let mut left = on;
    while left != 0 {
        f(left.trailing_zeros() as usize);
        left &= left - 1;
    }
}

/// A scalar load.
#[derive(Clone, Copy, Debug)]
pub struct Scalar {
    /// Its address; of the row there is none.
    pub address: Address,
    /// Its first register, if it is kept.
    pub to: Option<u8>,
    /// Its dwords.
    pub dwords: u8,
}

impl Scalar {
    /// Runs it.
    pub fn run(&self, scalars: &mut [u32; 256], global: &Memory) -> Result<(), Fault> {
        let to = self.address.common(scalars) & !3;
        let n = usize::from(self.dwords);
        let buffer = global.below(to).map(|b| &global.buffers[b]);
        let buffer = buffer.filter(|b| to - b.base + 4 * n as u64 <= b.len);
        let Some(b) = buffer else {
            return Err(Fault::Unmapped(0));
        };
        let at = (to - b.base) as usize + b.skew;
        for n in 0..n {
            if let Some(cell) = self.to {
                scalars[cell as usize + n] = memory::load(b.words, at + 4 * n);
            }
        }
        Ok(())
    }
}

//! Memory instructions: where each lane goes, and what it moves there.

use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;

use super::blocks::PAGE;
use super::crowd::Crowd;
use super::memory::{self, Memory, Words};
use super::order::{Id, Order, Race, Span, Wrong};
use super::semantics::{Buffer, Buffers};
use super::wave::{pack, Compute, Mode, Wave, SPARE};
use super::Fault;
use crate::ir::EXEC;
use crate::table::{PRIVATE_BASE, SHARED_BASE};

/// Which memory an instruction is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// The launch's arrays.
    Global,
    /// The workgroup's.
    Lds,
    /// The lane's own.
    Scratch,
    /// Whichever of them an address is in.
    Flat,
}

/// A lane's address: the sum of what is given.
#[derive(Clone, Copy, Debug, Default)]
pub struct Address {
    /// A row, and whether the next one is its high dword.
    pub row: Option<(u16, bool)>,
    /// A scalar, and whether the next one is its high dword.
    pub scalar: Option<(u8, bool)>,
    /// The bits of it that count, if not all.
    pub mask: Option<u32>,
    /// How far each lane is from the one before it.
    pub apart: u32,
    /// A constant.
    pub offset: i64,
}

impl Address {
    /// What every lane adds to its own.
    fn common(&self, scalars: &[u32; 256]) -> u64 {
        let scalar = self.scalar.map_or(0, |(cell, wide)| {
            let high = if wide { scalars[cell as usize + 1] } else { 0 };
            let low = scalars[cell as usize] & self.mask.unwrap_or(!0);
            u64::from(high) << 32 | u64::from(low)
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
        if self.apart > 0 {
            for (l, x) in (0..).zip(&mut out) {
                *x += l * u64::from(self.apart);
            }
        }
        out
    }
}

/// A buffer's descriptor: four scalars that say where it is and how large.
#[derive(Clone, Copy, Debug)]
pub struct Descriptor {
    /// The first.
    pub cell: u8,
    /// The row of each lane's index, if it counts in records.
    pub index: Option<u16>,
    /// What else one says.
    pub says: &'static Buffers,
}

impl Descriptor {
    /// Makes addresses of offsets into the buffer. The lanes that stay in it; the scalar `beside`
    /// the other offsets does not count inside a record.
    fn lanes<const W: usize>(
        &self,
        wave: &Wave<W>,
        bytes: u32,
        beside: Option<(u8, bool)>,
        to: &mut [u64; W],
    ) -> Result<u64, Fault> {
        let said = std::array::from_fn(|n| wave.scalars[self.cell as usize + n]);
        let buffer = Buffer::new(said);
        let endless = (self.index.is_some() && buffer.stride == 0).then_some("records of 0 bytes");
        if let Some(what) = self.says.refuses(said).or(endless) {
            return Err(Fault::Unknown(format!("its buffer is {what}")));
        }
        let mut on = 0;
        for (l, to) in to.iter_mut().enumerate() {
            let index = self.index.map(|row| wave.vectors[usize::from(row)][l]);
            let past = beside.filter(|_| index.is_some());
            let past = past.map_or(0, |(cell, _)| wave.scalars[usize::from(cell)].into());
            let end = to.wrapping_sub(past) + u64::from(bytes);
            let inside = self.says.has(said, index, end);
            *to += u64::from(buffer.stride) * u64::from(index.unwrap_or(0));
            on |= u64::from(inside) << l;
            *to = to.wrapping_add(buffer.base);
        }
        Ok(on)
    }
}

/// What a memory instruction does with a place.
#[derive(Clone, Copy, Debug)]
pub enum Does {
    /// Reads it into rows from this one on.
    Load(u16),
    /// Writes rows from this one on.
    Store(u16),
    /// Both at once: the first rows of its data and of what it compares, if it has that, and of the
    /// old value if it is asked for.
    Atomic(&'static Compute, [u16; 2], Option<u16>),
}

impl Does {
    /// It without its first `n` rows.
    fn skip(self, n: u16) -> Does {
        match self {
            Does::Load(row) => Does::Load(row + n),
            Does::Store(row) => Does::Store(row + n),
            atomic => atomic,
        }
    }

    /// It with a copy of its data, so that a result over that does not change what it stores.
    fn aside<const W: usize>(self, wave: &mut Wave<W>, dwords: usize) -> Does {
        let Does::Atomic(f, [data, more], old @ Some(_)) = self else {
            return self;
        };
        let (from, to) = (usize::from(data), wave.vectors.len() - SPARE);
        wave.vectors.copy_within(from..from + dwords, to);
        Does::Atomic(f, [to as u16, more], old)
    }
}

/// A vector memory instruction.
#[derive(Clone, Copy, Debug)]
pub struct Access {
    /// Where.
    pub space: Space,
    /// Each lane's address, or its offset in a buffer.
    pub address: Address,
    /// The buffer.
    pub descriptor: Option<Descriptor>,
    /// What it does there.
    pub does: Does,
    /// The second place of an instruction with two: how far on, and what it does there.
    pub twin: Option<(i64, Does)>,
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
        by: (Id, u32),
    ) -> Result<(), Fault> {
        let (at, on) = (self.address.lanes(wave), wave.exec());
        let dwords = self.bytes.div_ceil(4) as usize;
        let twin = (self.twin).map(|(further, does)| (further, does.aside(wave, dwords)));
        for (further, does) in [Some((0, self.does)), twin].into_iter().flatten() {
            let mut to = at.map(|x| x.wrapping_add(further as u64));
            if on & !self.inside(wave, reached, does, &mut to)? == 0 {
                self.reach(does, (&to, on), wave, reached, order, by)?;
                continue;
            }
            // Past the end a load gives 0 and a store does nothing: a dword at a time.
            let split = self.bytes > 4 && !matches!(does, Does::Atomic(..));
            let one = Access {
                bytes: if split { 4 } else { self.bytes },
                ..*self
            };
            let mut parts = Vec::new();
            for n in 0..self.bytes.div_ceil(one.bytes) as u16 {
                let mut to = at.map(|x| x.wrapping_add(further as u64 + 4 * u64::from(n)));
                let inside = one.inside(wave, reached, does, &mut to)?;
                parts.push((does.skip(n), to, inside));
            }
            for (does, to, inside) in parts {
                if let Does::Load(row) | Does::Atomic(_, _, Some(row)) = does {
                    let rows = one.bytes.div_ceil(4) as usize;
                    for row in &mut wave.vectors[usize::from(row)..][..rows] {
                        let past = (0..W).filter(|l| (on & !inside) >> l & 1 == 1);
                        past.for_each(|l| row[l] = 0);
                    }
                }
                one.reach(does, (&to, on & inside), wave, reached, order, by)?;
            }
        }
        Ok(())
    }

    /// The lanes whose bytes are not past the end of what has one: a buffer, whose offsets become
    /// addresses, and the LDS for a load. (A store past the end of the LDS is a finding.)
    fn inside<const W: usize>(
        &self,
        wave: &Wave<W>,
        reached: &Reached,
        does: Does,
        to: &mut [u64; W],
    ) -> Result<u64, Fault> {
        match (&self.descriptor, self.space, does) {
            (Some(buffer), ..) => buffer.lanes(wave, self.bytes, self.address.scalar, to),
            (_, Space::Lds, Does::Load(_)) => Ok(self.in_lds(to, reached.lds)),
            _ => Ok(!0),
        }
    }

    fn in_lds<const W: usize>(&self, to: &[u64; W], lds: &Words) -> u64 {
        let len = 4 * lds.len() as u64;
        let fits = |to: &u64| to.saturating_add(u64::from(self.bytes)) <= len;
        let lanes = (0..).zip(to);
        lanes.fold(0, |on, (l, to)| on | u64::from(fits(to)) << l)
    }

    /// Leaves on the lanes whose bytes are in the LDS.
    pub fn clip<const W: usize>(&self, wave: &mut Wave<W>, lds: &Words) {
        let on = wave.exec() & self.in_lds(&self.address.lanes(wave), lds);
        wave.set_mask(EXEC as usize, on);
    }

    fn reach<const W: usize>(
        &self,
        does: Does,
        (to, mut left): (&[u64; W], u64),
        wave: &mut Wave<W>,
        reached: &Reached,
        order: &mut Order,
        (id, step): (Id, u32),
    ) -> Result<(), Fault> {
        while left != 0 {
            let piece = self.piece(reached, to, left)?;
            left &= !piece.on;
            let mut lanes = piece.on;
            while lanes != 0 {
                let span = self.span(does, &piece, &mut lanes);
                let all = span.at..span.at + span.bytes;
                let mut touch = |at, changed| match piece.ground {
                    Some(_) => order.touch(id, &span, at, changed).map_err(Fault::Race),
                    None => Ok(()),
                };
                match does {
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
                            let done = store(rows, &piece, &span, part, |at, changed| {
                                if let Some(page) = &mut page {
                                    page.store(at.clone(), changed);
                                }
                                touch(at, changed)
                            });
                            match done {
                                Err(Fault::Race(race)) if race.what == Wrong::Lanes => {
                                    self.lanes(wave, race, (does, to)).map_or(Ok(()), Err)?;
                                }
                                done => done?,
                            }
                        }
                    }
                    Does::Atomic(f, data, old) => {
                        let address = to[span.lane];
                        if address % span.each as u64 != 0 {
                            let lane = span.lane as u32;
                            return Err(Fault::Odd { lane, address });
                        }
                        let changed = atomic(wave, &piece, &span, (f, data, old));
                        touch(all, changed)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The two lanes of this store that leave different values at one place, of which `race` found one
    /// in the half of it that `does` it `to` these addresses. None if only bytes beside it differ.
    #[cold]
    fn lanes<const W: usize>(
        &self,
        wave: &Wave<W>,
        race: Race,
        (does, to): (Does, &[u64; W]),
    ) -> Option<Fault> {
        let mut halves = vec![(does, *to)];
        if let Some((further, twin)) = self.twin {
            let at = self.address.lanes(wave);
            halves = vec![
                (self.does, at),
                (twin, at.map(|x| x.wrapping_add(further as u64))),
            ];
        }
        let byte = |does, lane: usize, n: u64| match does {
            Does::Store(row) => {
                let row = &wave.vectors[usize::from(row) + n as usize / 4];
                row[lane].to_le_bytes()[n as usize % 4]
            }
            _ => 0,
        };
        let lane = race.lane as usize;
        let all = to[lane]..to[lane] + u64::from(self.bytes);
        let on = (0..W).filter(|l| wave.exec() >> l & 1 == 1);
        let others = halves
            .iter()
            .flat_map(|half| on.clone().map(move |l| (half, l)));
        // (Of the two halves of a lane each finds the other.)
        let found = others.flat_map(|((other, at), l)| {
            let both = all
                .clone()
                .filter(move |x| x.wrapping_sub(at[l]) < u64::from(self.bytes));
            both.map(move |x| (*other, l, x - at[l], x))
        });
        let differs = |&(other, l, n, x): &(Does, usize, u64, u64)| {
            byte(other, l, n) != byte(does, lane, x - all.start)
        };
        let (other, l, n, x) = { found }.find(differs)?;
        let value = |does, lane, n: u64| {
            let first = n / 4 * 4;
            let bytes = (first..u64::from(self.bytes).min(first + 4)).rev();
            bytes.fold(0, |value, n| value << 8 | u32::from(byte(does, lane, n)))
        };
        Some(Fault::Lanes {
            place: race.place,
            lanes: [l as u32, race.lane],
            values: [value(other, l, n), value(does, lane, x - all.start)],
        })
    }

    /// The first lanes of `left` whose bytes are one after another, which it takes out.
    fn span<const W: usize>(&self, does: Does, piece: &Piece<W>, left: &mut u64) -> Span {
        let (lane, each) = (left.trailing_zeros() as usize, self.bytes as usize);
        let first = piece.at[lane];
        let follows = |all: bool, (n, at): (usize, &usize)| all & (*at == first + n * each);
        let lanes = match does {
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
        // (A flat address says by its high dword which memory it is in.)
        let (space, base) = match (self.space, to[lane as usize] >> 32 << 32) {
            (Space::Flat, SHARED_BASE) => (Space::Lds, SHARED_BASE),
            (Space::Flat, PRIVATE_BASE) => (Space::Scratch, PRIVATE_BASE),
            (space, _) => (space, 0),
        };
        let (words, ground, base, len, skew, apart) = match space {
            Space::Global | Space::Flat => {
                let found = reached.arrays.below(to[lane as usize]);
                let k = found.ok_or_else(nowhere)?;
                let b = &reached.arrays.buffers[k];
                if b.fixed && !matches!(self.does, Does::Load(..)) {
                    let address = to[lane as usize];
                    return Err(Fault::Fixed { lane, address });
                }
                (b.words(), Some(k as u32 + 1), b.base, b.len, b.skew, 0)
            }
            Space::Lds => {
                let len = 4 * reached.lds.len() as u64;
                (reached.lds, Some(0), base, len, 0, 0)
            }
            Space::Scratch => {
                let each = 4 * reached.scratch.len() / W;
                (reached.scratch, None, base, each as u64, 0, each)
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
    (f, data, old): (&Compute, [u16; 2], Option<u16>),
) -> bool {
    let (l, at) = (span.lane, span.at + piece.skew);
    let dwords = span.each / 4;
    let given = data.map(|row| {
        let dword = |n| wave.vectors.get(row as usize + n);
        std::array::from_fn(|n| dword(n).filter(|_| n < dwords).map_or(0, |r| r[l]))
    });
    let mut was = [0; 2];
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

/// A scalar memory instruction.
#[derive(Clone, Copy, Debug)]
pub struct Scalar {
    /// Its address, or its offset in a buffer; of a row there is none.
    pub address: Address,
    /// The register of an offset.
    pub more: Option<u8>,
    /// The first scalar of the buffer's descriptor.
    pub descriptor: Option<u8>,
    /// The first register of what was there, if it is kept.
    pub to: Option<u8>,
    /// What it stores: registers from this one on, or what an atomic makes of them.
    pub from: Option<(Option<&'static Compute>, u8)>,
    /// How many bytes it moves.
    pub bytes: u8,
    /// Whether what is less than a dword has a sign.
    pub signed: bool,
    /// Whether it drops the low bits of each offset, not of their sum.
    pub offsets_apart: bool,
}

impl Scalar {
    /// Runs it, as access `id`.
    pub fn run(
        &self,
        (scalars, mode): (&mut [u32; 256], Mode),
        arrays: &Memory,
        order: &mut Order,
        id: Id,
    ) -> Result<(), Fault> {
        let mut more = u64::from(self.more.map_or(0, |cell| scalars[cell as usize]));
        let mut address = self.address;
        if self.offsets_apart {
            let low = i64::from(self.bytes.min(4)) - 1;
            (more, address.offset) = (more & !low as u64, address.offset & !low);
        }
        let mut to = address.common(scalars).wrapping_add(more);
        // Past a buffer's end it gives 0.
        let mut inside = u64::from(self.bytes);
        if let Some(cell) = self.descriptor {
            let buffer = Buffer::new(std::array::from_fn(|n| scalars[cell as usize + n]));
            if buffer.stride != 0 {
                let why = "a scalar load from a buffer of records is not modelled";
                return Err(Fault::Unknown(why.into()));
            }
            inside = u64::from(buffer.records & !3)
                .saturating_sub(to)
                .min(inside);
            to = to.wrapping_add(buffer.base);
        }
        to &= !(inside.clamp(1, 4) - 1);
        let mut was = [0; 16];
        let count = usize::from(self.bytes).div_ceil(4);
        if inside > 0 {
            let nowhere = Fault::Unmapped {
                lane: 0,
                address: to,
            };
            let Some(k) = arrays.below(to) else {
                return Err(nowhere);
            };
            let b = &arrays.buffers[k];
            if to - b.base + inside > b.len {
                return Err(nowhere);
            }
            let span = Span {
                ground: k as u32 + 1,
                at: (to - b.base) as usize,
                bytes: inside as usize,
                lane: 0,
                each: inside as usize,
            };
            let at = |n: usize| span.at + b.skew + 4 * n;
            let dwords = span.bytes.div_ceil(4);
            for (n, x) in was.iter_mut().enumerate().take(dwords) {
                *x = memory::load(b.words(), at(n));
            }
            let mut changed = false;
            if let Some((f, cell)) = self.from {
                if b.fixed {
                    let (lane, address) = (0, to);
                    return Err(Fault::Fixed { lane, address });
                }
                let mut new: [u32; 4] = std::array::from_fn(|n| scalars[cell as usize + n]);
                if let Some(f) = f {
                    // What a compare-and-swap compares is after its data.
                    let two = |x: &[u32]| [x[0], if count == 2 { x[1] } else { 0 }];
                    let made = f.change(mode, two(&was), [two(&new), two(&new[count..])]);
                    new[..2].copy_from_slice(&made);
                }
                for (n, x) in new.iter().enumerate().take(dwords) {
                    memory::store(b.words(), at(n), 4, *x);
                }
                changed = new[..dwords] != was[..dwords];
            }
            let all = span.at..span.at + span.bytes;
            order.touch(id, &span, all, changed).map_err(Fault::Race)?;
        }
        if let Some(cell) = self.to {
            if self.bytes < 4 {
                let (above, x) = (32 - 8 * u32::from(self.bytes), &mut was[0]);
                *x <<= above;
                *x = match self.signed {
                    true => (*x as i32 >> above) as u32,
                    false => *x >> above,
                };
            }
            scalars[cell as usize..][..count].copy_from_slice(&was[..count]);
        }
        Ok(())
    }
}

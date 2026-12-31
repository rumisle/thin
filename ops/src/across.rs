//! What works across lanes, on more registers than two, or on the wave itself.

use crate::sem::convert;
use crate::sem::float::{Float, Mode};
use crate::sem::format::Format;
use crate::table::codes;
use crate::wave::{From, Place, Run, Shape, Size, Step, To, Wave, Work, M0};

type Row<const W: usize> = [u32; W];

/// A dword a lane.
const ONE: Shape = Shape::new(1);

/// Source `n`, a row.
fn source<const W: usize>(wave: &Wave<W>, step: &Step<W>, n: usize) -> Row<W> {
    let mut spread = [[0; W]; 2];
    *step.from[n].rows(wave, &mut spread, ONE)[0]
}

/// Source `n`, a scalar.
fn scalar<const W: usize>(wave: &Wave<W>, step: &Step<W>, n: usize) -> u32 {
    step.from[n].scalar(&wave.scalars, 1)[0]
}

/// The rows from `place` on, `None` past the last.
fn row<const W: usize>(wave: &Wave<W>, place: Place, n: usize) -> Option<&Row<W>> {
    match place {
        Place::Row(first) => wave.vectors.get(first as usize + n),
        _ => None,
    }
}

/// One lane into a scalar: that of the second source, or the first that is on.
pub fn read_lane<const W: usize>(wave: &mut Wave<W>, step: &Step<W>) {
    let lane = match step.from[1].place {
        // (With none on, the first of all.)
        Place::Nowhere if wave.exec() == 0 => 0,
        Place::Nowhere => wave.exec().trailing_zeros() as usize,
        _ => scalar(wave, step, 1) as usize,
    };
    let x = source(wave, step, 0)[lane % W];
    step.to[0].scalar(&mut wave.scalars, [x, 0], 1);
}

/// A scalar into one lane, on or off.
pub fn write_lane<const W: usize>(wave: &mut Wave<W>, step: &Step<W>) {
    let (x, lane) = (scalar(wave, step, 0), scalar(wave, step, 1) as usize);
    if let Place::Row(to) = step.to[0].place {
        wave.vectors[to as usize][lane % W] = x;
    }
}

/// The set bits below each lane of 32, from lane `first` on, and what the second source has.
pub fn count_below<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, first: usize) {
    let (x, mut to) = (source(wave, step, 0), source(wave, step, 1));
    for l in first + 1..W {
        let below = u32::MAX >> (32 - (l - first).min(32));
        to[l] = to[l].wrapping_add((x[l] & below).count_ones());
    }
    step.to[0].row(wave, &to);
}

/// How a lane reads another that is off.
#[derive(Clone, Copy)]
struct Off {
    /// As if it were on.
    fetched: bool,
    /// As 0; else it is left as it is.
    zero: bool,
}

/// `old` with each lane that of `x` that `of` says.
fn gather<const W: usize>(
    exec: u64,
    x: &Row<W>,
    old: &Row<W>,
    off: Off,
    of: impl Fn(usize) -> usize,
) -> Row<W> {
    std::array::from_fn(|l| {
        let from = of(l);
        if off.fetched || exec >> from & 1 == 1 {
            x[from]
        } else if off.zero {
            0
        } else {
            old[l]
        }
    })
}

/// Each lane reads one of a row of 16, by its four bits of a scalar pair: of its own row, or with
/// `other` 16 of the one beside. `how`: 1 reads a lane that is off, else 2 has it give 0.
pub fn permute<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, other: usize) {
    let x = source(wave, step, 0);
    let [lo, hi, how] = [1, 2, 3].map(|n| scalar(wave, step, n));
    let lanes = u64::from(hi) << 32 | u64::from(lo);
    let off = Off {
        fetched: how & 1 == 1,
        zero: how & 2 == 2,
    };
    let old = row(wave, step.to[0].place, 0).copied().unwrap_or([0; W]);
    let new = gather(wave.exec(), &x, &old, off, |l| {
        (l & !15 ^ other) + (lanes >> (4 * (l % 16)) & 15) as usize
    });
    step.to[0].row(wave, &new);
}

/// The upper `half` of each `2 * half` lanes of the first operand and the lower half of the second
/// change places.
pub fn swap_halves<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, half: usize) {
    let (upper, lower) = (source(wave, step, 0), source(wave, step, 1));
    let [fetched, zero] = [2, 3].map(|n| scalar(wave, step, n) == 1);
    let (exec, off) = (wave.exec(), Off { fetched, zero });
    let is_upper = |l: usize| l & half != 0;
    let gathered = |x: &Row<W>, old: &Row<W>| gather(exec, x, old, off, |l| (l ^ half) % W);
    let (to_upper, to_lower) = (gathered(&lower, &upper), gathered(&upper, &lower));
    let new = std::array::from_fn(|l| if is_upper(l) { to_upper[l] } else { upper[l] });
    step.to[0].row(wave, &new);
    let place = step.to[1].place;
    let old = row(wave, place, 0).copied().unwrap_or([0; W]);
    let new = std::array::from_fn(|l| if is_upper(l) { old[l] } else { to_lower[l] });
    step.to[1].row(wave, &new);
}

/// The row `place` with `by` added to its number, if the wave has the `dwords` from there on.
fn further<const W: usize>(wave: &Wave<W>, place: Place, by: u32, dwords: usize) -> Option<Place> {
    let Place::Row(n) = place else {
        return Some(place);
    };
    let last = u64::from(n) + u64::from(by) + dwords as u64;
    let rows = wave.files[0] + wave.files[2];
    (last <= rows.into()).then_some(Place::Row(n + by as u16))
}

/// Moves a row with something added to the numbers of its registers, the source's and the result's:
/// what `by` makes of M0. Past the last register a source is the first, and a result is dropped.
pub fn move_row<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, by: fn(u32) -> [u32; 2]) {
    let [from, to] = by(scalar(wave, step, 1));
    let place = further(wave, step.from[0].place, from, 1).unwrap_or(Place::Row(0));
    let from = From {
        place,
        rows: None,
        ..step.from[0]
    };
    let x = *from.rows(wave, &mut [[0; W]; 2], ONE)[0];
    let place = further(wave, step.to[0].place, to, 1).unwrap_or(Place::Nowhere);
    To {
        place,
        ..step.to[0]
    }
    .row(wave, &x);
}

/// How 32 numbers of a lane become codes of six bits.
#[derive(Clone, Copy, PartialEq)]
pub enum Into6 {
    /// From one operand, each rounded to the nearest.
    Nearest,
    /// From two, taken in turns.
    InTurns,
    /// With noise, the next for each.
    Noisy,
}

/// 32 numbers of each lane over a scale as codes of six bits, side by side in six registers.
pub fn pack_6<T: Float, const W: usize>(wave: &mut Wave<W>, step: &Step<W>, f: Format, how: Into6) {
    let mut new = [[0; W]; 6];
    let mut noise = source(wave, step, 1);
    let scale = source(wave, step, if how == Into6::Nearest { 1 } else { 2 });
    for n in 0..32 {
        let halves = T::FORMAT.bits() == 16;
        let (operand, at) = match how {
            Into6::InTurns => (n % 2, n / 2),
            _ if halves => (0, n / 2),
            _ => (0, n),
        };
        let shift = if halves { 16 * (n % 2) } else { 0 };
        let x = row(wave, step.from[operand].place, at).unwrap_or(&[0; W]);
        for l in 0..W {
            let x = T::of((x[l] >> shift).into());
            let code = if how == Into6::Noisy {
                convert::down_with_noise(wave.mode, f, x, noise[l], scale[l])
            } else {
                convert::down(wave.mode, f, x, scale[l])
            };
            let bits = u64::from(code) << (6 * n % 32);
            new[6 * n / 32][l] |= bits as u32;
            if bits >> 32 != 0 {
                new[6 * n / 32 + 1][l] |= (bits >> 32) as u32;
            }
        }
        noise = noise.map(convert::next_noise);
    }
    write_all(wave, step, &new);
}

/// The 32 numbers that [`pack_6`]'s codes stand for, times a scale.
pub fn unpack_6<T: Float, const W: usize>(wave: &mut Wave<W>, step: &Step<W>, f: Format) {
    let scale = source(wave, step, 1);
    let codes: [Row<W>; 6] =
        std::array::from_fn(|n| row(wave, step.from[0].place, n).copied().unwrap_or([0; W]));
    let halves = T::FORMAT.bits() == 16;
    let mut new = vec![[0; W]; if halves { 16 } else { 32 }];
    for n in 0..32 {
        for l in 0..W {
            let next = codes.get(6 * n / 32 + 1).map_or(0, |row| row[l]);
            let codes = u64::from(next) << 32 | u64::from(codes[6 * n / 32][l]);
            let code = (codes >> (6 * n % 32)) as u32 & 0x3F;
            let x = convert::up::<T>(wave.mode, f, code, scale[l]).code() as u32;
            let (at, shift) = if halves {
                (n / 2, 16 * (n % 2))
            } else {
                (n, 0)
            };
            new[at][l] |= x << shift;
        }
    }
    write_all(wave, step, &new);
}

/// Writes rows from the first result's on.
fn write_all<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, rows: &[Row<W>]) {
    if let Place::Row(first) = step.to[0].place {
        for (n, new) in (0..).zip(rows) {
            let place = Place::Row(first + n);
            To {
                place,
                ..step.to[0]
            }
            .row(wave, new);
        }
    }
}

/// The columns of 16 rows of 8 bytes, a row a lane: the first eight dwords of each group of lanes
/// begin a column each, the eight after go on with them, and the second register after those.
pub fn columns<const W: usize>(wave: &mut Wave<W>, step: &Step<W>) {
    let rows = [0, 1].map(|n| *row(wave, step.from[0].place, n).unwrap_or(&[0; W]));
    let mut new = [[0; W]; 2];
    for (k, new) in new.iter_mut().enumerate() {
        for (l, to) in new.iter_mut().enumerate() {
            let (first, column) = (l & !15, l % 8);
            let part = 8 * k + l % 16 / 8 * 4;
            let byte = |n: usize| rows[column / 4][first + part + n].to_le_bytes()[column % 4];
            *to = u32::from_le_bytes(std::array::from_fn(byte));
        }
    }
    write_all(wave, step, &new);
}

/// Elements of `bits` bits that rows of a matrix were read as, one row after another in lane
/// after lane, as its columns: in `group` lanes, which hold a square or, read in turns, several.
pub fn transpose<const W: usize>(
    wave: &mut Wave<W>,
    step: &Step<W>,
    dwords: usize,
    bits: usize,
    group: usize,
) {
    let rows: Vec<Row<W>> = (0..dwords)
        .map(|n| *row(wave, step.from[0].place, n).unwrap_or(&[0; W]))
        .collect();
    let (each, mask) = (32 * dwords / bits, u32::MAX >> (32 - bits));
    let element = |l: usize, n: usize| {
        let at = n * bits;
        let high = rows.get(at / 32 + 1).map_or(0, |row| row[l]);
        let both = u64::from(high) << 32 | u64::from(rows[at / 32][l]);
        (both >> (at % 32)) as u32 & mask
    };
    let mut new = vec![[0; W]; dwords];
    for l in 0..W {
        let (first, column) = (l - l % group, l % group);
        for n in 0..each {
            let x = element(first + n * (group / each) + column / each, column % each);
            let x = u64::from(x) << (n * bits % 32);
            new[n * bits / 32][l] |= x as u32;
            if x >> 32 != 0 {
                new[n * bits / 32 + 1][l] |= (x >> 32) as u32;
            }
        }
    }
    write_all(wave, step, &new);
}

/// Each lane reads the lane its address is four times of; one that is off gives 0.
pub fn fetch_lane<const W: usize>(wave: &mut Wave<W>, step: &Step<W>) {
    let (at, x) = (source(wave, step, 0), source(wave, step, 1));
    let (offset, exec) = (scalar(wave, step, 2), wave.exec());
    let of = |l: usize| at[l].wrapping_add(offset) as usize / 4 % W;
    step.to[0].row(wave, &gather(exec, &x, &[0; W], ZERO, of));
}

/// Each lane writes the lane its address is four times of, the last of several stays; one that
/// nobody writes gets 0.
pub fn send_lane<const W: usize>(wave: &mut Wave<W>, step: &Step<W>) {
    let (at, x) = (source(wave, step, 0), source(wave, step, 1));
    let (offset, exec) = (scalar(wave, step, 2), wave.exec());
    let mut new = [0; W];
    for l in (0..W).filter(|l| exec >> l & 1 == 1) {
        new[at[l].wrapping_add(offset) as usize / 4 % W] = x[l];
    }
    step.to[0].row(wave, &new);
}

/// Each lane reads another of its 32, by the pattern in the offset.
pub fn swizzle<const W: usize>(wave: &mut Wave<W>, step: &Step<W>) {
    let (x, how, exec) = (source(wave, step, 0), scalar(wave, step, 1), wave.exec());
    let of = |l: usize| l & !31 | codes::swizzled(how, l as u32 % 32) as usize;
    step.to[0].row(wave, &gather(exec, &x, &[0; W], ZERO, of));
}

const ZERO: Off = Off {
    fetched: false,
    zero: true,
};

/// Writes the bits of MODE that `hwreg(..)` means.
pub fn write_register<const W: usize>(wave: &mut Wave<W>, step: &Step<W>) {
    if let Place::Constant(code) = step.to[0].place {
        let (_, at, bits) = codes::register(code as u32);
        wave.mode.0 = wave.mode.0 & !bits | scalar(wave, step, 0) << at & bits;
    }
}

/// Writes these bits of MODE.
pub fn write_mode<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, bits: u32) {
    let x = scalar(wave, step, 0) << bits.trailing_zeros();
    wave.mode.0 = wave.mode.0 & !bits | x & bits;
}

/// Reads bits of MODE, but not of the ones this target has `not`, or a half of the clock.
pub fn read_register<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, not: u32) {
    let (register, at, bits) = codes::register(scalar(wave, step, 0));
    let x = if register == codes::MODE {
        wave.mode.0 & !not
    } else if register == codes::CYCLES[0] {
        tick(wave) as u32
    } else {
        (wave.clock >> 32) as u32
    };
    step.to[0].scalar(&mut wave.scalars, [(x & bits) >> at, 0], 1);
}

/// The clock, which goes on when it is read.
fn tick<const W: usize>(wave: &mut Wave<W>) -> u64 {
    wave.clock += 100;
    wave.clock
}

/// Reads a clock that goes on once in so many cycles.
pub fn read_clock<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, cycles: u64, dwords: usize) {
    let now = tick(wave) / cycles;
    step.to[0].scalar(&mut wave.scalars, [now as u32, (now >> 32) as u32], dwords);
}

/// Moves `dwords` scalars as [`move_row`] does a row.
pub fn move_scalar<const W: usize>(
    wave: &mut Wave<W>,
    step: &Step<W>,
    dwords: usize,
    by: fn(u32) -> [u32; 2],
) {
    let moved = |place: Place, by: u32, else_: Place| match place {
        Place::Scalar(cell) => {
            let reach = codes::REACHES.iter().find(|r| r.contains(&cell.into()));
            let last = u32::from(cell)
                .saturating_add(by)
                .saturating_add(dwords as u32 - 1);
            match reach.is_some_and(|r| r.contains(&last)) {
                true => Place::Scalar(cell + by as u8),
                false => else_,
            }
        }
        place => place,
    };
    let [from, to] = by(scalar(wave, step, 1));
    let place = moved(step.from[0].place, from, Place::Scalar(0));
    let x = From {
        place,
        ..step.from[0]
    }
    .scalar(&wave.scalars, dwords);
    let place = moved(step.to[0].place, to, Place::Nowhere);
    To {
        place,
        ..step.to[0]
    }
    .scalar(&mut wave.scalars, x, dwords);
}

/// Writes a source into these bits of M0.
fn write_m0<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, n: usize, bits: u32) {
    let x = scalar(wave, step, n) << bits.trailing_zeros();
    let m0 = &mut wave.scalars[M0 as usize];
    *m0 = *m0 & !bits | x & bits;
}

/// Has vector instructions passed over from here on, or no longer: as a bit says.
pub fn skip<const W: usize>(wave: &mut Wave<W>, step: &Step<W>) {
    let [bits, nth] = [0, 1].map(|n| scalar(wave, step, n));
    wave.mode.0 &= !Mode::SKIPS;
    wave.mode.0 |= (bits >> (nth & 31) & 1) * Mode::SKIPS;
}

/// Writes the number that is added to those of vector registers, or which ones.
pub fn write_index<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, bits: u32) {
    write_m0(wave, step, 0, bits);
}

/// Has a number added to those of vector registers from here on.
pub fn index_on<const W: usize>(wave: &mut Wave<W>, step: &Step<W>) {
    write_m0(wave, step, 0, codes::INDEX);
    write_m0(wave, step, 1, codes::INDEXED);
    wave.mode.0 |= Mode::INDEXES;
}

/// No longer.
pub fn index_off<const W: usize>(wave: &mut Wave<W>, _: &Step<W>) {
    wave.mode.0 &= !Mode::INDEXES;
}

/// Runs a step of a program that may add to the numbers of vector registers.
pub fn run_indexed<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, work: &mut Work<W>)
where
    Wave<W>: Size<Run = Run<W>>,
{
    let run = Wave::<W>::of(step.compute.kernel, step.compute.takes.len());
    if wave.mode.0 & Mode::INDEXES == 0 {
        return run(wave, step, work);
    }
    let m0 = wave.scalars[M0 as usize];
    let by = m0 & codes::INDEX;
    let indexed = |n: usize| (m0 & codes::INDEXED) >> codes::INDEXED.trailing_zeros() >> n & 1 == 1;
    let (held, mut moved) = (step.held, step.clone());
    let dwords = |shapes: &[Shape], n: usize| shapes.get(n).map_or(1, |shape| shape.dwords);
    for (n, from) in moved.from.iter_mut().enumerate() {
        // The sources have a bit each, and the result the fourth, read or written.
        let bit = if n < held {
            3
        } else if n < held + 3 {
            n - held
        } else {
            4
        };
        if let (true, Place::Row(_)) = (indexed(bit), from.place) {
            // (Past the last register it is the first.)
            let further = further(wave, from.place, by, dwords(step.compute.takes, n));
            from.place = further.unwrap_or(Place::Row(0));
            from.rows = None;
        }
    }
    let to = &mut moved.to[0];
    if let (true, Place::Row(_)) = (indexed(3), to.place) {
        let further = further(wave, to.place, by, dwords(step.compute.gives, 0));
        to.place = further.unwrap_or(Place::Nowhere);
    }
    run(wave, &moved, work);
}

/// What no program sees.
pub fn nothing<const W: usize>(_: &mut Wave<W>, _: &Step<W>) {}

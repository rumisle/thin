//! What works across lanes, on more registers than two, or on the wave itself.

use crate::sem::convert;
use crate::sem::float::{Float, Mode};
use crate::sem::format::Format;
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
pub fn read_lane<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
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
pub fn write_lane<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let (x, lane) = (scalar(wave, step, 0), scalar(wave, step, 1) as usize);
    if let Place::Row(to) = step.to[0].place {
        wave.vectors[to as usize][lane % W] = x;
    }
}

/// The set bits below each lane of 32, from lane `first` on, and what the second source has.
fn count_below<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, first: usize) {
    let (x, mut to) = (source(wave, step, 0), source(wave, step, 1));
    for l in first + 1..W {
        let below = u32::MAX >> (32 - (l - first).min(32));
        to[l] = to[l].wrapping_add((x[l] & below).count_ones());
    }
    step.to[0].row(wave, &to);
}

/// [`count_below`] of the first 32 lanes.
pub fn count_low<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    count_below(wave, step, 0);
}

/// [`count_below`] of the others.
pub fn count_high<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    count_below(wave, step, 32);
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

/// Each lane reads one of a row of 16, by its four bits of a scalar pair: its own row, or with
/// `other` its neighbour.
fn permute<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, other: usize) {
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

/// [`permute`] in a lane's own row.
pub fn permute_row<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    permute(wave, step, 0);
}

/// [`permute`] from the row beside.
pub fn permute_across<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    permute(wave, step, 16);
}

/// The upper `half` of each `2 * half` lanes of the first operand and the lower half of the second
/// change places.
fn swap_halves<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, half: usize) {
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

/// [`swap_halves`] of 32 lanes.
pub fn swap_16<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    swap_halves(wave, step, 16);
}

/// [`swap_halves`] of 64.
pub fn swap_32<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    swap_halves(wave, step, 32);
}

/// Moves with M0 added to the number of a register: the first source's by `from` of it, the
/// result's by `to`.
fn move_relative<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, by: [u32; 2]) {
    let [from, to] = by.map(|by| by as usize);
    let x = match step.from[0].place {
        // (Past the last register it is the first.)
        place @ Place::Row(_) => *row(wave, place, from).unwrap_or(&wave.vectors[0]),
        _ => source(wave, step, 0),
    };
    if let Place::Row(first) = step.to[0].place {
        if row(wave, step.to[0].place, to).is_some() {
            let place = Place::Row(first + to as u16);
            To {
                place,
                ..step.to[0]
            }
            .row(wave, &x);
        }
    }
}

/// [`move_relative`], the source.
pub fn move_from<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    move_relative(wave, step, [scalar(wave, step, 1), 0]);
}

/// [`move_relative`], the result.
pub fn move_to<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    move_relative(wave, step, [0, scalar(wave, step, 1)]);
}

/// [`move_relative`], both.
pub fn move_both<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let by = scalar(wave, step, 1);
    move_relative(wave, step, [by, by]);
}

/// [`move_relative`], each by its own ten bits.
pub fn move_apart<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let by = scalar(wave, step, 1);
    move_relative(wave, step, [by & 0x3FF, by >> 16 & 0x3FF]);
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
pub fn fetch_lane<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let (at, x) = (source(wave, step, 0), source(wave, step, 1));
    let (offset, exec) = (scalar(wave, step, 2), wave.exec());
    let of = |l: usize| at[l].wrapping_add(offset) as usize / 4 % W;
    step.to[0].row(wave, &gather(exec, &x, &[0; W], ZERO, of));
}

/// Each lane writes the lane its address is four times of, the last of several stays; one that
/// nobody writes gets 0.
pub fn send_lane<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let (at, x) = (source(wave, step, 0), source(wave, step, 1));
    let (offset, exec) = (scalar(wave, step, 2), wave.exec());
    let mut new = [0; W];
    for l in (0..W).filter(|l| exec >> l & 1 == 1) {
        new[at[l].wrapping_add(offset) as usize / 4 % W] = x[l];
    }
    step.to[0].row(wave, &new);
}

/// Each lane reads another of its 32, by the pattern in the offset.
pub fn swizzle<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let (x, how, exec) = (source(wave, step, 0), scalar(wave, step, 1), wave.exec());
    let of = |l: usize| l & !31 | swizzled(how, l as u32 % 32) as usize;
    step.to[0].row(wave, &gather(exec, &x, &[0; W], ZERO, of));
}

const ZERO: Off = Off {
    fetched: false,
    zero: true,
};

/// Which of 32 lanes lane `l` reads.
fn swizzled(how: u32, l: u32) -> u32 {
    let [low, middle, high] = [0, 5, 10].map(|at| how >> at & 31);
    match how {
        // Bits reversed, but those of the mask.
        0xE000.. => l.reverse_bits() >> 27 >> low.count_ones() | l & low,
        // Turned round, but the bits of the mask.
        0xC000.. => {
            let by = if how >> 10 & 1 == 1 {
                32 - middle
            } else {
                middle
            };
            (l + by) & 31 & !low | l & low
        }
        // In fours, two bits for each.
        0x8000.. => l & !3 | how >> (2 * (l & 3)) & 3,
        _ => (l & low | middle) ^ high,
    }
}

/// The two halves of what `hwreg(..)` is packed as, besides the register: the bits it means.
fn register_bits(code: u32) -> (u32, u32) {
    let (at, width) = (code >> 6 & 31, (code >> 11 & 31) + 1);
    (at, (u64::from(u32::MAX >> (32 - width)) << at) as u32)
}

/// Whether we know the register that `code` means bits of, to write them: MODE, and of that the
/// fields of floats, of prefetching, which no result shows, and of indexed registers.
pub fn may_write(code: u64) -> bool {
    let known = Mode::FIELDS | Mode::NANS | 1 << 24 | INDEXED;
    code & 63 == 1 && register_bits(code as u32).1 & !known == 0
}

/// The bit of MODE that adds to the numbers of vector registers.
const INDEXED: u32 = 1 << 27;

/// Writes bits of MODE.
pub fn write_mode<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let Place::Constant(code) = step.to[0].place else {
        return;
    };
    let (at, bits) = register_bits(code as u32);
    wave.mode.0 = wave.mode.0 & !bits | scalar(wave, step, 0) << at & bits;
}

/// Writes MODE's rounding.
pub fn write_rounding<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    wave.mode.0 = wave.mode.0 & !0xF | scalar(wave, step, 0) & 0xF;
}

/// Writes how MODE treats subnormals.
pub fn write_subnormals<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    wave.mode.0 = wave.mode.0 & !0xF0 | (scalar(wave, step, 0) & 0xF) << 4;
}

/// Reads bits of MODE, or a half of the clock.
pub fn read_register<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let code = scalar(wave, step, 0);
    let x = match code & 63 {
        1 if W == 32 => wave.mode.0 & !Mode::NANS, // gfx1201 has no such bits
        1 => wave.mode.0,
        30 => (wave.clock >> 32) as u32,
        _ => tick(wave) as u32,
    };
    let (at, bits) = register_bits(code);
    step.to[0].scalar(&mut wave.scalars, [(x & bits) >> at, 0], 1);
}

/// The clock, which goes on when it is read.
fn tick<const W: usize>(wave: &mut Wave<W>) -> u64 {
    wave.clock += 100;
    wave.clock
}

/// Reads the clock that counts cycles.
pub fn read_cycles<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let now = tick(wave);
    step.to[0].scalar(&mut wave.scalars, [now as u32, (now >> 32) as u32], 2);
}

/// Reads the clock that goes on at one rate, slower.
pub fn read_time<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, dwords: usize) {
    let now = tick(wave) / 20;
    step.to[0].scalar(&mut wave.scalars, [now as u32, (now >> 32) as u32], dwords);
}

/// Moves `dwords` scalars with parts of M0 added to the numbers of the registers.
fn move_scalar<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, by: [u32; 2], dwords: usize) {
    let moved = |place: Place, by: u32| match place {
        Place::Scalar(cell) => Place::Scalar(cell.wrapping_add(by as u8)),
        place => place,
    };
    let place = moved(step.from[0].place, by[0]);
    let x = From {
        place,
        ..step.from[0]
    }
    .scalar(&wave.scalars, dwords);
    let place = moved(step.to[0].place, by[1]);
    To {
        place,
        ..step.to[0]
    }
    .scalar(&mut wave.scalars, x, dwords);
}

/// [`move_scalar`], the source.
pub fn move_scalar_from<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, dwords: usize) {
    move_scalar(wave, step, [scalar(wave, step, 1), 0], dwords);
}

/// [`move_scalar`], the result.
pub fn move_scalar_to<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, dwords: usize) {
    move_scalar(wave, step, [0, scalar(wave, step, 1)], dwords);
}

/// [`move_scalar`], both, each by its own ten bits.
pub fn move_scalar_apart<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, dwords: usize) {
    let by = scalar(wave, step, 1);
    move_scalar(wave, step, [by & 0x3FF, by >> 16 & 0x3FF], dwords);
}

/// Sets bits of M0.
fn set_m0<const W: usize>(wave: &mut Wave<W>, bits: u32, x: u32) {
    let m0 = &mut wave.scalars[M0 as usize];
    *m0 = *m0 & !bits | x & bits;
}

/// From here on vector instructions do nothing, or something again: as a bit says.
pub fn skip<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let [bits, nth] = [0, 1].map(|n| scalar(wave, step, n));
    wave.mode.0 &= !Mode::SKIPS;
    wave.mode.0 |= (bits >> (nth & 31) & 1) * Mode::SKIPS;
}

/// From here on a number is added to the vector registers that a mask says.
pub fn index_on<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let [by, which] = [0, 1].map(|n| scalar(wave, step, n));
    set_m0(wave, 0xF0FF, by & 0xFF | which << 12);
    wave.mode.0 |= INDEXED;
}

/// No longer.
pub fn index_off<const W: usize>(wave: &mut Wave<W>, _: &Step<W>, _: &mut Work<W>) {
    wave.mode.0 &= !INDEXED;
}

/// The number.
pub fn index_by<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    set_m0(wave, 0xFF, scalar(wave, step, 0));
}

/// The mask.
pub fn index_which<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    set_m0(wave, 0xF000, scalar(wave, step, 0) << 12);
}

/// Runs a step of a program that may add to the numbers of vector registers.
pub fn run_indexed<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, work: &mut Work<W>)
where
    Wave<W>: Size<Run = Run<W>>,
{
    let run = Wave::<W>::of(step.compute.kernel, step.compute.takes.len());
    if wave.mode.0 & INDEXED == 0 {
        return run(wave, step, work);
    }
    let m0 = wave.scalars[M0 as usize];
    let (by, last) = ((m0 & 0xFF) as u16, wave.vectors.len() as u16 - 2);
    let (held, mut moved) = (step.held, step.clone());
    // (Past the last register it is the first.)
    let add = |row: u16| if row + by > last { 0 } else { row + by };
    for (n, from) in moved.from.iter_mut().enumerate() {
        // The sources have a bit each, and the result the fourth, read or written.
        let bit = if n < held {
            3
        } else if n < held + 3 {
            n - held
        } else {
            4
        };
        if let (true, Place::Row(row)) = (bit < 4 && m0 >> (12 + bit) & 1 == 1, from.place) {
            from.place = Place::Row(add(row));
            from.rows = from.rows.map(|rows| rows.map(add));
        }
    }
    if let (true, Place::Row(row)) = (m0 >> 15 & 1 == 1, step.to[0].place) {
        moved.to[0].place = if row + by > last {
            Place::Nowhere
        } else {
            Place::Row(row + by)
        };
    }
    run(wave, &moved, work);
}

/// What no program sees.
pub fn nothing<const W: usize>(_: &mut Wave<W>, _: &Step<W>, _: &mut Work<W>) {}

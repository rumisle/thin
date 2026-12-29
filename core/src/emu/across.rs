//! What works across lanes, or on more registers than two.

use super::wave::{Place, Shape, Step, To, Wave, Work};
use crate::sem::convert;
use crate::sem::float::Float;
use crate::sem::format::Format;

type Row<const W: usize> = [u32; W];

/// A dword a lane.
const ONE: Shape = Shape {
    dwords: 1,
    mask: false,
};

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

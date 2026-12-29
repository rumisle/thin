//! A wave's registers, and an instruction ready to run on them.
//!
//! A [`Step`] is made once from an instruction: which function computes it and where its operands
//! are. Running one looks nothing up and allocates nothing.
//!
//! What an instruction computes is written on typed values. [`lanes!`] makes a loop over 32 lanes of
//! it, [`scalar!`] one call, and [`wave!`] hands over the wave itself, for what works across lanes.
//! A function takes the operands the instruction reads in their order, then what it reads unwritten
//! (VCC, SCC, M0; not EXEC but on scalars), then the fields it asks for, and gives what it writes in
//! the same order. A mask of lanes, and SCC, are `bool`. One that depends on MODE takes it first:
//! `|m, a: f32|`.
//!
//! Of the thousand functions only their loops are made each on its own. What is around them, the
//! fetching and the writing, is made once for a number of operands.

use super::across;
use super::forms::SPARE;
use crate::encode;
use crate::ir::{Arg, Cell, Field, File, Inst, EXEC, NULL};
pub use crate::sem::float::Mode;
use crate::sem::float::{self, Bf16, Float, F16};
use crate::table::{Num, Role, Slot, Target, Unit};

/// Dwords the registers of one operand's type take at most.
const DWORDS: usize = 2;
/// Operands an instruction reads at most.
const SOURCES: usize = 9;
/// Results an instruction has at most.
const RESULTS: usize = 3;

/// The registers of a wave of `W` lanes.
pub struct Wave<const W: usize> {
    /// The SGPRs and the named scalars, by [`Cell`].
    pub scalars: [u32; 256],
    /// The VGPRs, then the AGPRs, a row each, then some that operands pass through on their way
    /// from or to them.
    pub vectors: Vec<[u32; W]>,
    /// The MODE register.
    pub mode: Mode,
    /// Its clock.
    pub clock: u64,
}

/// The rows of a value, its low dword's first.
pub type Rows<const W: usize> = [[u32; W]; DWORDS];

/// Room to run a step in, one for all waves of a thread.
pub struct Work<const W: usize> {
    /// Operands that are no row, spread out.
    from: [Rows<W>; SOURCES],
    /// Results of the first and of the other 32 lanes, before EXEC says which lanes take them.
    to: [Made; 2],
}

/// The rows of 32 lanes of every operand.
pub type Given<'a> = [[&'a [u32; 32]; DWORDS]; SOURCES];
/// Those of every result.
pub type Made = [Rows<32>; RESULTS];

/// Every operand's first and last dword.
pub type Scalars = [[u32; DWORDS]; SOURCES];
/// Every result's.
pub type ScalarResults = [[u32; DWORDS]; RESULTS];

/// What an instruction computes, apart from where its operands are.
#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    /// In 32 lanes.
    Lanes(fn(Mode, &Given, &mut Made)),
    /// Once.
    Scalar(fn(Mode, &Scalars) -> ScalarResults),
    /// Across lanes, all by itself.
    Wave(Run<32>, Run<64>),
}

/// How an operand or a result is read or written.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shape {
    /// Its dwords.
    pub dwords: usize,
    /// Whether it is one bit of a mask of lanes, or SCC.
    pub mask: bool,
}

impl<const W: usize> Default for Work<W> {
    fn default() -> Work<W> {
        Work {
            from: [[[0; W]; DWORDS]; SOURCES],
            to: [[[[0; 32]; DWORDS]; RESULTS]; 2],
        }
    }
}

/// What registers, the LDS and scratch hold before anything is written: not a number as an f32 and
/// as two f16, and a large integer.
pub const POISON: u32 = 0x7FC1_7FC1;

impl<const W: usize> Wave<W> {
    /// A wave with every lane on and `rows` VGPRs and AGPRs, all 0.
    pub fn new(rows: usize) -> Wave<W> {
        let mut wave = Wave {
            scalars: [0; 256],
            vectors: vec![[0; W]; rows + SPARE],
            mode: Mode::DEFAULT,
            clock: 0,
        };
        wave.set_mask(EXEC as usize, Wave::<W>::ALL);
        wave
    }

    /// The mask with every lane on.
    pub const ALL: u64 = u64::MAX >> (64 - W);

    /// The mask in the scalars from `cell` on, a bit a lane.
    pub fn mask(&self, cell: usize) -> u64 {
        let all = u64::from(self.scalars[cell]) | u64::from(self.scalars[cell + 1]) << 32;
        all & Wave::<W>::ALL
    }

    /// Sets the mask from `cell` on: one scalar on a wave of 32 lanes, else two.
    pub fn set_mask(&mut self, cell: usize, mask: u64) {
        self.scalars[cell] = mask as u32;
        if W > 32 {
            self.scalars[cell + 1] = (mask >> 32) as u32;
        }
    }

    /// The lanes that are on.
    pub fn exec(&self) -> u64 {
        self.mask(EXEC as usize)
    }
}

/// Eight flags as bits.
#[inline(always)]
pub fn pack(flags: &[bool]) -> u8 {
    // Bytes of 0 or 1: the product has their bits side by side on top.
    let bytes = u64::from_le_bytes(std::array::from_fn(|l| flags[l].into()));
    (bytes.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

/// Where an operand's first dword is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place {
    /// A row of [`Wave::vectors`].
    Row(u16),
    /// [`Wave::scalars`].
    Scalar(u8),
    /// A constant, as many bits as the operand has.
    Constant(u64),
    /// None: a result that is dropped.
    Nowhere,
}

/// An operand and what is done to it before a function gets it.
#[derive(Clone, Copy, Debug)]
pub struct From {
    /// Where it is.
    pub place: Place,
    /// Its first and its last row, if it can be read where it is.
    pub rows: Option<[u16; 2]>,
    /// How far up its low and its high half are, in bits; of a pair, 16 is the second dword.
    pub at: [u8; 2],
    /// The bits of its first and of its last dword that stay: all but the sign, for an absolute
    /// value.
    pub keep: [u32; 2],
    /// The bits of its first and of its last dword that are flipped, the sign of a negated value.
    pub flip: [u32; 2],
}

/// An operand there is not.
pub const NOWHERE: From = From {
    place: Place::Nowhere,
    rows: None,
    at: [0, 16],
    keep: [!0; 2],
    flip: [0; 2],
};

/// Where a result goes.
#[derive(Clone, Copy, Debug)]
pub struct To {
    /// The register.
    pub place: Place,
    /// How far up its dword it is, in bits.
    pub at: u8,
    /// The bits of the register that stay as they are.
    pub keep: u32,
    /// What is done to a float first.
    pub output: Option<(Modify, Output)>,
}

/// The output modifiers of a float.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Output {
    /// `omod`: 1 doubles it, 2 is times four, 3 halves it.
    pub scale: u8,
    /// Whether it is brought into 0 to 1, a NaN to 0.
    pub clamp: bool,
}

/// What runs a step.
pub type Run<const W: usize> = fn(&mut Wave<W>, &Step<W>, &mut Work<W>);

/// An instruction with its operands resolved.
#[derive(Clone, Debug)]
pub struct Step<const W: usize> {
    /// Runs it.
    pub run: Run<W>,
    /// What it computes.
    pub compute: Compute,
    /// What it reads: its operands in order, then what it implies.
    pub from: [From; SOURCES],
    /// How many of these, the first, are what the results held.
    pub held: usize,
    /// What it writes, in the same order.
    pub to: [To; RESULTS],
}

/// What an instruction computes, and what has to be known to run it.
#[derive(Clone, Copy, Debug)]
pub struct Compute {
    /// The function.
    pub kernel: Kernel,
    /// What it takes; nothing for one across lanes.
    pub takes: &'static [Shape],
    /// What it gives.
    pub gives: &'static [Shape],
    /// The bits of MODE that make it wrong unless they are the default's.
    pub modes: u32,
    /// Bits of MODE that nobody measured it under, and what it takes them to do.
    pub guess: (u32, &'static str),
    /// Whether it leaves the other half of its register as it is on a target that clears it.
    pub keeps: bool,
    /// The output modifiers of its first result, if that is a float.
    pub output: Option<Modify>,
    /// What it is instead if the field `clamp` is set.
    pub clamped: Option<&'static Compute>,
    /// The fields it takes as numbers, after its other operands.
    pub fields: &'static [&'static str],
    /// Which values of those it does not know, and what to say of them.
    pub refuses: Option<Refusal>,
    /// Whether it knows what the instruction's immediate stands for, if that is not a number.
    pub about: Option<fn(u64) -> bool>,
}

/// Whether an instruction with these fields is not known, and why.
pub type Refusal = (fn(&[u64]) -> bool, &'static str);

/// Applies output modifiers to a value.
pub type Modify = fn([u32; DWORDS], Output) -> [u32; DWORDS];

impl Compute {
    /// This, for one on floats that MODE does not change.
    pub const fn any_mode(self) -> Compute {
        self.only(Mode::FIELDS)
    }

    /// This, for one on floats that is right under any value of these bits of MODE and no others.
    pub const fn only(self, bits: u32) -> Compute {
        Compute {
            modes: Mode::FIELDS & !bits,
            ..self
        }
    }

    /// This, for one that goes by what we think these bits of MODE do.
    pub const fn guessing(self, bits: u32, what: &'static str) -> Compute {
        Compute {
            modes: self.modes & !bits,
            guess: (bits, what),
            ..self
        }
    }

    /// This, or on integers `other` if the result is to be clamped.
    pub const fn clamped(self, other: &'static Compute) -> Compute {
        Compute {
            clamped: Some(other),
            ..self
        }
    }

    /// This, for one that knows only some of what an immediate can stand for.
    pub const fn about(self, known: fn(u64) -> bool) -> Compute {
        Compute {
            about: Some(known),
            ..self
        }
    }

    /// What memory holds after this, from what it held and the instruction's data.
    pub fn change(
        &self,
        mode: Mode,
        old: [u32; DWORDS],
        data: [[u32; DWORDS]; 2],
    ) -> [u32; DWORDS] {
        let Kernel::Scalar(kernel) = self.kernel else {
            return old;
        };
        let mut given = [[0; DWORDS]; SOURCES];
        (given[0], given[1], given[2]) = (old, data[0], data[1]);
        kernel(mode, &given)[0]
    }

    /// This, for one that leaves the other half of its register as it is on every target.
    pub const fn keeps(self) -> Compute {
        Compute {
            keeps: true,
            ..self
        }
    }

    /// This, for one that takes the values of these fields too, as `u32` after its operands; a
    /// list's first is the lowest bit.
    pub const fn fields(self, fields: &'static [&'static str]) -> Compute {
        Compute { fields, ..self }
    }

    /// This, for one that does not know the instruction where `when` holds of its fields' values:
    /// it is refused with `why`.
    pub const fn refuses(self, when: fn(&[u64]) -> bool, why: &'static str) -> Compute {
        Compute {
            refuses: Some((when, why)),
            ..self
        }
    }
}

/// A wave size: [`Wave<32>`] or [`Wave<64>`].
pub trait Size: Sized {
    /// What runs a step of it.
    type Run;
    /// The function of this size, for so many operands.
    fn of(kernel: Kernel, sources: usize) -> Self::Run;
}

impl Size for Wave<32> {
    type Run = Run<32>;
    fn of(kernel: Kernel, sources: usize) -> Run<32> {
        match kernel {
            Kernel::Lanes(_) => run_lanes(sources),
            Kernel::Scalar(_) => run_scalar,
            Kernel::Wave(run, _) => run,
        }
    }
}

impl Size for Wave<64> {
    type Run = Run<64>;
    fn of(kernel: Kernel, sources: usize) -> Run<64> {
        match kernel {
            Kernel::Lanes(_) => run_lanes(sources),
            Kernel::Scalar(_) => run_scalar,
            Kernel::Wave(_, run) => run,
        }
    }
}

impl<const W: usize> Step<W>
where
    Wave<W>: Size<Run = Run<W>>,
{
    /// This, in a program that may add to the numbers of vector registers.
    pub fn indexed(self) -> Step<W> {
        Step {
            run: across::run_indexed,
            ..self
        }
    }
}

/// What runs a step of lanes with so many operands.
fn run_lanes<const W: usize>(sources: usize) -> Run<W> {
    match sources {
        1 => run::<W, 1>,
        2 => run::<W, 2>,
        3 => run::<W, 3>,
        4 => run::<W, 4>,
        _ => run::<W, 5>,
    }
}

fn run<const W: usize, const N: usize>(wave: &mut Wave<W>, step: &Step<W>, work: &mut Work<W>) {
    static NOTHING: [u32; 32] = [0; 32];
    let Kernel::Lanes(kernel) = step.compute.kernel else {
        return;
    };
    let mut rows = [[&[0; W]; DWORDS]; N];
    for (n, spread) in work.from.iter_mut().enumerate().take(N) {
        rows[n] = step.from[n].rows(wave, spread, step.compute.takes[n]);
    }
    for (part, made) in work.to.iter_mut().enumerate().take(W / 32) {
        let mut given = [[&NOTHING; DWORDS]; SOURCES];
        for n in 0..N {
            given[n] = rows[n].map(|row| {
                row[32 * part..]
                    .first_chunk()
                    .expect("a row has 32 or 64 lanes")
            });
        }
        kernel(wave.mode, &given, made);
    }
    for (n, shape) in step.compute.gives.iter().enumerate() {
        step.to[n].lanes(wave, &work.to, n, *shape);
    }
}

/// Runs a step on scalars.
fn run_scalar<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
    let Kernel::Scalar(kernel) = step.compute.kernel else {
        return;
    };
    let mut given = [[0; DWORDS]; SOURCES];
    for (n, shape) in step.compute.takes.iter().enumerate() {
        given[n] = step.from[n].scalar(&wave.scalars, shape.dwords);
    }
    let made = kernel(wave.mode, &given);
    for (n, shape) in step.compute.gives.iter().enumerate() {
        step.to[n].scalar(&mut wave.scalars, made[n], shape.dwords);
    }
}

/// A type an operand is read as or a result given as.
pub trait Value: Copy {
    /// How it is read and written.
    const SHAPE: Shape = Shape {
        dwords: 1,
        mask: false,
    };
    /// Whether it is a float, so that MODE may matter.
    const FLOAT: bool = false;
    /// It after the output modifiers.
    fn output(self, _: Output) -> Self {
        self
    }
    /// From its low and its high dword.
    fn from_dwords(lo: u32, hi: u32) -> Self;
    /// Its dwords; bits past its own are 0.
    fn dwords(self) -> [u32; DWORDS];
}

macro_rules! values {
    ($($t:ty, $dwords:expr, |$lo:ident, $hi:ident| $get:expr, |$x:ident| $put:expr;)*) => {$(
        impl Value for $t {
            const SHAPE: Shape = Shape { dwords: $dwords, mask: false };
            #[inline(always)]
            fn from_dwords($lo: u32, $hi: u32) -> $t { $get }
            #[inline(always)]
            fn dwords(self) -> [u32; DWORDS] { let $x = self; $put }
        }
    )*};
}

values! {
    u32, 1, |lo, _hi| lo, |x| [x, 0];
    i32, 1, |lo, _hi| lo as i32, |x| [x as u32, 0];
    u16, 1, |lo, _hi| lo as u16, |x| [x.into(), 0];
    i16, 1, |lo, _hi| lo as i16, |x| [(x as u16).into(), 0];
    u8, 1, |lo, _hi| lo as u8, |x| [x.into(), 0];
    i8, 1, |lo, _hi| lo as i8, |x| [(x as u8).into(), 0];
    u64, 2, |lo, hi| u64::from(hi) << 32 | u64::from(lo), |x| [x as u32, (x >> 32) as u32];
    i64, 2, |lo, hi| u64::from_dwords(lo, hi) as i64, |x| (x as u64).dwords();
}

macro_rules! floats {
    ($($t:ty: $dwords:expr),*) => {$(
        impl Value for $t {
            const SHAPE: Shape = Shape { dwords: $dwords, mask: false };
            const FLOAT: bool = true;
            #[inline(always)]
            fn from_dwords(lo: u32, hi: u32) -> $t { Float::of(u64::from_dwords(lo, hi)) }
            #[inline(always)]
            fn dwords(self) -> [u32; DWORDS] { self.code().dwords() }
            #[inline(always)]
            fn output(self, o: Output) -> $t {
                let by = [1.0, 2.0, 4.0, 0.5][usize::from(o.scale)];
                let x = if o.scale == 0 { self } else { Float::nearest(self.wide() * by) };
                if o.clamp { float::unit(x) } else { x }
            }
        }
    )*};
}

floats! { F16: 1, Bf16: 1, f32: 1, f64: 2 }

macro_rules! pairs {
    ($($t:ty: $dwords:expr),*) => {$(
        impl Value for [$t; 2] {
            const SHAPE: Shape = Shape { dwords: $dwords, mask: false };
            const FLOAT: bool = <$t as Value>::FLOAT;
            #[inline(always)]
            fn from_dwords(lo: u32, hi: u32) -> [$t; 2] {
                if $dwords == 1 {
                    [Value::from_dwords(lo, 0), Value::from_dwords(lo >> 16, 0)]
                } else {
                    [Value::from_dwords(lo, 0), Value::from_dwords(hi, 0)]
                }
            }
            #[inline(always)]
            fn dwords(self) -> [u32; DWORDS] {
                let [lo, hi] = self.map(|x| x.dwords()[0]);
                if $dwords == 1 { [lo | hi << 16, 0] } else { [lo, hi] }
            }
            #[inline(always)]
            fn output(self, o: Output) -> [$t; 2] { self.map(|x| x.output(o)) }
        }
    )*};
}

pairs! { u16: 1, i16: 1, F16: 1, Bf16: 1, u32: 2, f32: 2 }

impl Value for bool {
    const SHAPE: Shape = Shape {
        dwords: 1,
        mask: true,
    };
    #[inline(always)]
    fn from_dwords(lo: u32, _hi: u32) -> bool {
        lo != 0
    }
    #[inline(always)]
    fn dwords(self) -> [u32; DWORDS] {
        [self.into(), 0]
    }
}

impl From {
    /// The rows of a value here; `spread` holds those that have to be made.
    #[inline(always)]
    pub fn rows<'a, const W: usize>(
        &self,
        wave: &'a Wave<W>,
        spread: &'a mut Rows<W>,
        shape: Shape,
    ) -> [&'a [u32; W]; DWORDS] {
        if let Some(rows) = self.rows {
            return rows.map(|row| &wave.vectors[usize::from(row)]);
        }
        self.spread(wave, spread, shape);
        [&spread[0], &spread[shape.dwords - 1]]
    }

    fn is_plain(&self) -> bool {
        self.at == [0, 16] && self.keep == [!0; 2] && self.flip == [0; 2]
    }

    fn spread<const W: usize>(&self, wave: &Wave<W>, rows: &mut Rows<W>, shape: Shape) {
        let Shape { dwords, mask } = shape;
        for (n, row) in rows.iter_mut().enumerate().take(dwords) {
            match self.place {
                Place::Row(first) => *row = wave.vectors[first as usize + n],
                Place::Constant(x) => *row = [(x >> (32 * n)) as u32; W],
                Place::Nowhere => *row = [0; W],
                Place::Scalar(cell) if mask => {
                    let mask = wave.mask(cell as usize);
                    for (part, row) in row.chunks_mut(32).enumerate() {
                        let mask = (mask >> (32 * part)) as u32;
                        (0..).zip(row).for_each(|(l, x)| *x = mask >> l & 1);
                    }
                }
                Place::Scalar(cell) => *row = [wave.scalars[cell as usize + n]; W],
            }
        }
        if !self.is_plain() {
            for l in 0..W {
                let [lo, hi] = self.modified([rows[0][l], rows[dwords - 1][l]], dwords);
                rows[0][l] = lo;
                rows[dwords - 1][l] = hi;
            }
        }
    }

    /// The first and the last dword of a scalar here.
    #[inline(always)]
    pub fn scalar(&self, scalars: &[u32; 256], dwords: usize) -> [u32; DWORDS] {
        let dword = |n: usize| match self.place {
            Place::Scalar(cell) => scalars[cell as usize + n],
            Place::Constant(x) => (x >> (32 * n)) as u32,
            Place::Row(_) | Place::Nowhere => 0,
        };
        let x = [dword(0), dword(dwords - 1)];
        if self.is_plain() {
            x
        } else {
            self.modified(x, dwords)
        }
    }

    /// The first and the last of some dwords after the modifiers, twice the same if it is one.
    #[inline(always)]
    fn modified(&self, x: [u32; 2], dwords: usize) -> [u32; 2] {
        let ([lo, hi], [keep, keep_last], [flip, flip_last]) = (self.at, self.keep, self.flip);
        if dwords == 1 {
            let x = x[0] >> lo & 0xFFFF | x[0] >> hi << 16;
            return [(x & keep_last) ^ flip_last; 2];
        }
        let [lo, hi] = [lo, hi].map(|at| x[usize::from(at / 16)]);
        [(lo & keep) ^ flip, (hi & keep_last) ^ flip_last]
    }
}

impl To {
    /// Writes result `n` in the lanes that are on.
    #[inline(always)]
    fn lanes<const W: usize>(&self, wave: &mut Wave<W>, made: &[Made; 2], n: usize, shape: Shape) {
        match self.place {
            Place::Row(first)
                if self.keep == 0 && self.output.is_none() && wave.exec() == Wave::<W>::ALL =>
            {
                for d in 0..shape.dwords {
                    let row = wave.vectors[first as usize + d].chunks_exact_mut(32);
                    row.zip(made)
                        .for_each(|(row, made)| row.copy_from_slice(&made[n][d]));
                }
            }
            _ => self.write(wave, made, n, shape),
        }
    }

    fn write<const W: usize>(&self, wave: &mut Wave<W>, made: &[Made; 2], n: usize, shape: Shape) {
        let exec = wave.exec();
        let mut mask = 0;
        for (part, made) in made.iter().enumerate().take(W / 32) {
            let mut new = made[n];
            if let Some((modify, output)) = self.output {
                for l in 0..32 {
                    let x = modify([new[0][l], new[shape.dwords - 1][l]], output);
                    (0..shape.dwords).for_each(|d| new[d][l] = x[d]);
                }
            }
            if shape.mask {
                for (k, eight) in new[0].chunks_exact(8).enumerate() {
                    let eight: [bool; 8] = std::array::from_fn(|l| eight[l] != 0);
                    mask |= u64::from(pack(&eight)) << (32 * part + 8 * k);
                }
                continue;
            }
            let Place::Row(first) = self.place else {
                return;
            };
            let on = (exec >> (32 * part)) as u32;
            for (d, new) in new.iter().enumerate().take(shape.dwords) {
                let old = &mut wave.vectors[first as usize + d][32 * part..][..32];
                for (l, (old, new)) in (0..).zip(old.iter_mut().zip(new)) {
                    let write = (on >> l & 1).wrapping_neg() & !self.keep;
                    *old = *old & !write | *new << self.at & write;
                }
            }
        }
        if let (true, Place::Scalar(cell)) = (shape.mask, self.place) {
            wave.set_mask(cell as usize, mask & exec);
        }
    }

    /// Writes one row.
    pub fn row<const W: usize>(&self, wave: &mut Wave<W>, row: &[u32; W]) {
        let mut made = [[[[0; 32]; DWORDS]; RESULTS]; 2];
        for (part, row) in row.chunks_exact(32).enumerate() {
            made[part][0][0].copy_from_slice(row);
        }
        let shape = Shape {
            dwords: 1,
            mask: false,
        };
        self.lanes(wave, &made, 0, shape);
    }

    /// Writes a scalar.
    #[inline(always)]
    pub fn scalar(&self, scalars: &mut [u32; 256], x: [u32; DWORDS], dwords: usize) {
        if let Place::Scalar(cell) = self.place {
            let x = self.output.map_or(x, |(modify, output)| modify(x, output));
            scalars[cell as usize..][..dwords].copy_from_slice(&x[..dwords]);
        }
    }
}

/// What a function gives: one value, or several as a tuple.
pub trait Results: Copy {
    /// Each.
    const SHAPES: &'static [Shape];
    /// Whether the first is a float.
    const FLOAT: bool;
    /// Their dwords.
    fn put(self) -> ScalarResults;
    /// The first's dwords after output modifiers.
    fn modify(x: [u32; DWORDS], output: Output) -> [u32; DWORDS];
}

macro_rules! results {
    ($(($first:ident $($t:ident $n:tt),*))*) => {$(
        impl<$first: Value, $($t: Value),*> Results for ($first, $($t,)*) {
            const SHAPES: &'static [Shape] = &[$first::SHAPE $(, $t::SHAPE)*];
            const FLOAT: bool = $first::FLOAT;
            #[inline(always)]
            fn put(self) -> ScalarResults {
                let mut all = [[0; DWORDS]; RESULTS];
                all[0] = self.0.dwords();
                $(all[$n] = self.$n.dwords();)*
                all
            }
            fn modify(x: [u32; DWORDS], output: Output) -> [u32; DWORDS] {
                $first::from_dwords(x[0], x[1]).output(output).dwords()
            }
        }
    )*};
}

results! { (A) (A B 1) (A B 1, C 2) }

impl<T: Value> Results for T {
    const SHAPES: &'static [Shape] = <(T,)>::SHAPES;
    const FLOAT: bool = T::FLOAT;
    #[inline(always)]
    fn put(self) -> ScalarResults {
        (self,).put()
    }
    fn modify(x: [u32; DWORDS], output: Output) -> [u32; DWORDS] {
        <(T,)>::modify(x, output)
    }
}

/// A function of `Args`.
pub trait Function<Args, R> {
    /// What it takes.
    const TAKES: &'static [Shape];
    /// What it gives.
    const GIVES: &'static [Shape];
    /// Whether it takes or gives a float.
    const FLOAT: bool;
    /// The output modifiers of what it gives.
    const OUTPUT: Option<Modify>;
    /// Computes 32 lanes.
    fn lanes(self, given: &Given, made: &mut Made);
    /// Computes once.
    fn scalar(self, given: &Scalars) -> ScalarResults;
}

macro_rules! functions {
    ($(($($t:ident $lo:ident $hi:ident $n:tt),*))*) => {$(
        impl<F: Fn($($t),*) -> R, R: Results, $($t: Value),*> Function<($($t,)*), R> for F {
            const TAKES: &'static [Shape] = &[$($t::SHAPE),*];
            const GIVES: &'static [Shape] = R::SHAPES;
            const FLOAT: bool = R::FLOAT $(|| $t::FLOAT)*;
            const OUTPUT: Option<Modify> = if R::FLOAT { Some(R::modify) } else { None };
            #[inline(always)]
            fn lanes(self, given: &Given, made: &mut Made) {
                $(let [$lo, $hi] = given[$n];)*
                for l in 0..32 {
                    let given = self($($t::from_dwords($lo[l], $hi[l])),*).put();
                    for n in 0..R::SHAPES.len() {
                        for d in 0..R::SHAPES[n].dwords {
                            made[n][d][l] = given[n][d];
                        }
                    }
                }
            }
            #[inline(always)]
            fn scalar(self, given: &Scalars) -> ScalarResults {
                self($($t::from_dwords(given[$n][0], given[$n][1])),*).put()
            }
        }
    )*};
}

functions! {
    (A a a2 0)
    (A a a2 0, B b b2 1)
    (A a a2 0, B b b2 1, C c c2 2)
    (A a a2 0, B b b2 1, C c c2 2, D d d2 3)
    (A a a2 0, B b b2 1, C c c2 2, D d d2 3, E e e2 4)
}

/// An instruction that computes `f` as `kernel` does; `modes`: the bits of MODE it does not know.
pub const fn compute<Args, R, F>(_f: &F, kernel: Kernel, modes: u32) -> Compute
where
    F: Function<Args, R>,
{
    Compute {
        kernel,
        takes: F::TAKES,
        gives: F::GIVES,
        modes: if F::FLOAT { modes } else { 0 },
        guess: (0, ""),
        keeps: false,
        output: F::OUTPUT,
        clamped: None,
        fields: &[],
        refuses: None,
        about: None,
    }
}

/// What an instruction computes in each lane, on its own. With MODE its loop is made twice, once for
/// the default, a constant there.
#[macro_export]
macro_rules! lanes {
    (|$m:ident, $($x:ident: $t:ty),+| $f:expr) => {{
        use $crate::emu::wave::{compute, Function, Given, Kernel, Made, Mode};
        fn run(mode: Mode, given: &Given, made: &mut Made) {
            if mode.is_default() {
                let $m = Mode::DEFAULT;
                Function::lanes(|$($x: $t),+| $f, given, made);
            } else {
                let $m = mode;
                Function::lanes(|$($x: $t),+| $f, given, made);
            }
        }
        let $m = Mode::DEFAULT;
        compute(&|$($x: $t),+| $f, Kernel::Lanes(run), 0)
    }};
    ($f:expr) => {{
        use $crate::emu::wave::{compute, Function, Given, Kernel, Made, Mode};
        fn run(_: Mode, given: &Given, made: &mut Made) {
            Function::lanes($f, given, made);
        }
        compute(&$f, Kernel::Lanes(run), Mode::FIELDS)
    }};
}

/// What an instruction computes once for the wave, on scalars.
#[macro_export]
macro_rules! scalar {
    (|$m:ident, $($x:ident: $t:ty),+| $f:expr) => {{
        use $crate::emu::wave::{compute, Function, Kernel, Mode};
        let $m = Mode::DEFAULT;
        let kernel = Kernel::Scalar(|$m, given| Function::scalar(|$($x: $t),+| $f, given));
        compute(&|$($x: $t),+| $f, kernel, 0)
    }};
    ($f:expr) => {{
        use $crate::emu::wave::{compute, Function, Kernel, Mode};
        let kernel = Kernel::Scalar(|_, given| Function::scalar($f, given));
        compute(&$f, kernel, Mode::FIELDS)
    }};
}

/// What an instruction computes across lanes: a function of the wave, the step and
/// the thread's [`Work`], generic in the wave's size.
#[macro_export]
macro_rules! wave {
    ($($f:ident)::+) => {
        $crate::emu::wave::Compute {
            kernel: $crate::emu::wave::Kernel::Wave($($f)::+::<32>, $($f)::+::<64>),
            takes: &[],
            gives: &[],
            modes: 0,
            guess: (0, ""),
            keeps: false,
            output: None,
            clamped: None,
            fields: &[],
        refuses: None,
            about: None,
        }
    };
}

/// Resolves the operands of a decoded instruction for the function of `sem`. `agprs`: the row of
/// the first AGPR. If there is something in it that this does not know, says what.
pub fn step<const W: usize>(
    t: &Target,
    i: &Inst,
    sem: &Compute,
    agprs: usize,
) -> Result<Step<W>, String>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let mut left: Vec<&(String, Field)> = i.fields.iter().collect();
    let mut take = |name: &str| {
        let k = left.iter().position(|x| x.0 == name)?;
        let field = i.op.modifiers().iter().find(|f| f.name == name)?;
        field.code(&left.remove(k).1)
    };
    let given: Vec<u64> = sem
        .fields
        .iter()
        .map(|name| take(name).unwrap_or(0))
        .collect();
    if let Some((_, why)) = sem.refuses.filter(|(when, _)| when(&given)) {
        return Err(why.into());
    }
    let immediate = i.args.iter().find_map(|o| match o.arg {
        Arg::Int(x) => Some(x as u64),
        _ => None,
    });
    if let (Some(known), Some(x)) = (sem.about, immediate) {
        if !known(x) {
            return Err(format!("what {x:#x} stands for in it"));
        }
    }
    let sem = match sem.clamped {
        Some(clamped) if take("clamp").is_some() => clamped,
        _ => sem,
    };
    let modifiers = i.op.modifiers();
    let has = |name: &str| modifiers.iter().any(|f| f.name == name);
    let op_sel = take("op_sel").unwrap_or(0);
    // Both halves of a packed operand are chosen; where only the first of them is, the second is a
    // choice too: of an f16 or an f32.
    let packed = has("op_sel_hi");
    let mixed = packed && !has("neg_lo");
    let high = take("op_sel_hi").unwrap_or(!0);
    let [neg_lo, neg_hi] = ["neg_lo", "neg_hi"].map(|name| take(name).unwrap_or(0));
    let byte = take("byte_sel").unwrap_or(op_sel & 3) as u8;
    let mut output = None;
    if let Some(modify) = sem.output {
        let asked = Output {
            scale: take("omod").unwrap_or(0) as u8,
            clamp: take("clamp").is_some(),
        };
        output = (asked != Output::default()).then_some((modify, asked));
    }
    if let Some((name, _)) = left.first() {
        return Err(format!("its field `{name}` is not modelled"));
    }

    let sources = i.op.slots.iter().filter(|s| s.role.has(Role::R)).count();
    let bit = |list: u64, n: usize| (list >> n & 1) as u8;
    let mut from = Vec::new();
    let mut to = Vec::new();
    for (k, (o, slot)) in i.args.iter().zip(i.op.slots).enumerate() {
        let (cell, place) = match o.arg {
            Arg::Named(_, 0) => (NULL, place(NULL, agprs)),
            Arg::Named(cell, _) => (cell, place(cell, agprs)),
            _ if mixed && bit(high, from.len()) == 1 => {
                let half = Slot {
                    bits: 16,
                    num: Num::Float,
                    ..*slot
                };
                (NULL, Place::Constant(constant(&o.arg, &half)?))
            }
            _ => (NULL, Place::Constant(constant(&o.arg, slot)?)),
        };
        // Its place among the sources; the bits of a list are in their order, then the result's.
        let source = from.len();
        if slot.role.has(Role::W) {
            let at = match slot.bits {
                8 => 8 * (op_sel >> 2 & 3) as u8,
                16 if k == 0 => 16 * bit(op_sel, sources),
                _ => 0,
            };
            let clears = t.half_clears && at == 0 && slot.num != Num::Packed && !sem.keeps;
            let written = u32::MAX >> (32 - slot.bits.min(32)) << at;
            to.push(To {
                place: match o.arg {
                    Arg::Named(..) if cell == NULL => Place::Nowhere,
                    _ => place,
                },
                at,
                keep: if clears { 0 } else { !written },
                output: output.filter(|_| k == 0),
            });
        }
        if slot.role.has(Role::R) {
            let half = mixed && bit(high, source) == 1;
            let halves = mixed || slot.bits == 16 || slot.num == Num::Packed;
            if !halves && bit(neg_lo | neg_hi, source) == 1 {
                let what =
                    format!("`neg_lo` or `neg_hi` of its source {source}, which has no halves,");
                return Err(format!("{what} is not modelled"));
            }
            const SIGN: u32 = 1 << 31;
            let (at, signs) = match (slot.num, slot.bits) {
                (_, 8) => ([8 * byte, 16], [0; 2]),
                (_, 16) => ([16 * bit(op_sel, source), 16], [0, 1 << 15]),
                _ if half => ([16 * bit(op_sel, source); 2], [0, SIGN | 1 << 15]),
                _ if mixed => ([0, 16], [0, SIGN]),
                (Num::Packed, bits) => {
                    let lo = if packed { bit(op_sel, source) } else { 0 };
                    let signs = if bits == 64 {
                        [SIGN; 2]
                    } else {
                        [0, SIGN | 1 << 15]
                    };
                    ([16 * lo, 16 * bit(high, source)], signs)
                }
                _ => ([0, 16], [0, SIGN]),
            };
            let negated = |list: u64, sign: u32| u32::from(bit(list, source)) * sign;
            let flip = match slot.bits {
                64 => [negated(neg_lo, SIGN), negated(neg_hi, SIGN)],
                _ => [0, negated(neg_lo, 1 << 15) | negated(neg_hi, SIGN)],
            };
            from.push(From {
                place,
                rows: None,
                at,
                keep: signs.map(|s| if o.abs { !s } else { !0 }),
                flip: std::array::from_fn(|n| flip[n] ^ if o.neg { signs[n] } else { 0 }),
            });
        }
    }
    // A lane that is off computes nothing, so that a function of lanes needs no EXEC.
    let lanes = i.op.unit != Unit::Salu;
    let implied =
        i.op.reads
            .iter()
            .filter(|cells| !(lanes && cells.start == EXEC));
    from.extend(implied.map(|cells| From {
        place: place(cells.start, agprs),
        ..NOWHERE
    }));
    from.extend(given.iter().map(|x| From {
        place: Place::Constant(*x),
        ..NOWHERE
    }));
    to.extend(i.op.writes.iter().map(|cells| To {
        place: place(cells.start, agprs),
        at: 0,
        keep: 0,
        output: None,
    }));
    let across = matches!(sem.kernel, Kernel::Wave(..));
    let fits = |n: usize, shapes: &[Shape], most: usize| n <= most && (across || n == shapes.len());
    if !fits(from.len(), sem.takes, SOURCES) || !fits(to.len(), sem.gives, RESULTS) {
        let (from, to) = (from.len(), to.len());
        return Err(format!(
            "its row is not for {from} operands and {to} results"
        ));
    }
    let mut step = Step {
        run: Wave::<W>::of(sem.kernel, from.len()),
        compute: *sem,
        held: i.op.slots.iter().filter(|s| s.role == Role::RW).count(),
        from: [NOWHERE; SOURCES],
        to: [To {
            place: Place::Nowhere,
            at: 0,
            keep: 0,
            output: None,
        }; RESULTS],
    };
    for (k, one) in from.iter_mut().enumerate() {
        let last = sem.takes.get(k).map_or(1, |shape| shape.dwords) as u16 - 1;
        one.rows = match one.place {
            Place::Row(first) if one.is_plain() => Some([first, first + last]),
            _ => None,
        };
    }
    step.from[..from.len()].copy_from_slice(&from);
    step.to[..to.len()].copy_from_slice(&to);
    Ok(step)
}

/// A step that makes the dwords from row `to` on of those from the rows of `from` on.
pub fn between<const W: usize>(sem: &Compute, from: &[u16], to: u16) -> Step<W>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let mut step = Step {
        run: Wave::<W>::of(sem.kernel, from.len()),
        compute: *sem,
        held: 0,
        from: [NOWHERE; SOURCES],
        to: [To {
            place: Place::Row(to),
            at: 0,
            keep: 0,
            output: None,
        }; RESULTS],
    };
    for (one, row) in step.from.iter_mut().zip(from) {
        one.place = Place::Row(*row);
        one.rows = Some([*row; 2]);
    }
    step
}

/// Where the register `cell` is, or is read from.
pub fn place(cell: Cell, agprs: usize) -> Place {
    match cell {
        NULL => Place::Constant(0),
        _ if cell < File::V.base() => Place::Scalar(cell as u8),
        _ if cell < File::A.base() => Place::Row((cell - File::V.base()) as u16),
        _ => Place::Row((agprs as u32 + cell - File::A.base()) as u16),
    }
}

/// The bits a constant operand holds.
fn constant(arg: &Arg, slot: &Slot) -> Result<u64, String> {
    match *arg {
        Arg::Int(x) => Ok(x as u64),
        Arg::Float(x) => encode::round(x, slot)
            .map(|(bits, _)| bits as u64)
            .ok_or_else(|| format!("the constant {x}")),
        _ => Err("a label".into()),
    }
}

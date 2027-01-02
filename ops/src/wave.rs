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

use std::marker::PhantomData;

use crate::across;
use crate::field::FieldName;
pub use crate::sem::float::Mode;
use crate::sem::float::{self, Bf16, Float, F16};
use crate::sem::format::Format;

/// Dwords the registers of one operand's type take at most.
pub const DWORDS: usize = 2;
/// Operands an instruction reads at most.
pub const SOURCES: usize = 9;
/// Results an instruction has at most.
pub const RESULTS: usize = 3;

/// Rows a wave has beside its registers.
pub const SPARE: usize = 5;
/// Where M0 is among the scalars.
pub const M0: u32 = 125;
/// Where EXEC begins.
pub const EXEC: u32 = 126;
/// No register: where EXEC is found while a form has lanes turned off for an instruction that
/// reads it as a number.
pub const EXEC_BEFORE: u32 = 128;

/// The registers of a wave of `W` lanes.
pub struct Wave<const W: usize> {
    /// The SGPRs and the named scalars, by cell.
    pub scalars: [u32; 256],
    /// The VGPRs, then the AGPRs, a row each, then some that operands pass through on their way
    /// from or to them.
    pub vectors: Vec<[u32; W]>,
    /// How many it has: VGPRs, SGPRs, AGPRs.
    pub files: [u32; 3],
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
    /// What it or each half of it is.
    pub number: Number,
}

/// What the bits of a value are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Number {
    /// An integer, or no number.
    #[default]
    Int,
    /// An f16.
    F16,
    /// A bf16.
    Bf16,
    /// An f32.
    F32,
    /// An f64.
    F64,
}

impl Shape {
    /// `dwords` of an integer.
    pub const fn new(dwords: usize) -> Shape {
        Shape {
            dwords,
            mask: false,
            number: Number::Int,
        }
    }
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

/// What nobody wrote holds in a run with that seed: `POISON`, which a maximum drops, or a number
/// that it keeps, large in every type.
pub fn unwritten(seed: Option<u64>) -> u32 {
    seed.map_or(POISON, |_| 0x4B1D_4B1D)
}

impl<const W: usize> Wave<W> {
    /// A wave with every lane on and so many VGPRs, SGPRs and AGPRs, all 0.
    pub fn new(files: [u32; 3]) -> Wave<W> {
        let rows = (files[0] + files[2]) as usize;
        let mut wave = Wave {
            files,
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
    /// Whether that is done whatever MODE says, as the target's row has it.
    pub always: bool,
    /// Whether what is too large then is infinite whatever MODE says.
    pub nearest: bool,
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
    /// What it writes, in the same order; what is past what its function gives gets the last.
    pub to: [To; RESULTS],
    /// How many of these there are.
    pub results: usize,
    /// The bits of MODE that are off for it, whatever they are.
    pub off: u32,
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
    /// Whether its first result, of 16 bits, goes to the high half of the register.
    pub high: bool,
    /// Which lanes EXEC has it work on.
    pub exec: Exec,
    /// The output modifiers of its first result, if that is a float.
    pub output: Option<Modify>,
    /// Whether `clamp` does nothing to it.
    pub unclamped: bool,
    /// What an inline constant for a pair of 16 bits is a number of, and whether both halves are it;
    /// if nothing is said, that is the type's to say.
    pub constants: Option<(Format, bool)>,
    /// What it is instead if the field `clamp` is set.
    pub clamped: Option<&'static Compute>,
    /// The fields it takes as numbers, after its other operands.
    pub fields: &'static [FieldName],
    /// Which values of those it does not know, and what to say of them.
    pub refuses: Option<Refusal>,
    /// Whether it knows what the instruction's immediate stands for, if that is not a number.
    pub about: Option<fn(u64) -> bool>,
}

/// What EXEC is to an instruction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Exec {
    /// The lanes that take part.
    Lanes,
    /// Nothing: every lane takes part.
    Ignored,
    /// It has to have every lane on.
    Full,
}

/// Whether an instruction with these fields is not known, and why.
pub type Refusal = (fn(&[u64]) -> bool, &'static str);

/// Applies output modifiers to a value.
pub type Modify = fn([u32; DWORDS], Mode, Output) -> [u32; DWORDS];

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

    /// This, for one that treats EXEC otherwise than most.
    pub const fn exec(self, exec: Exec) -> Compute {
        Compute { exec, ..self }
    }

    /// This, for one that no `clamp` changes.
    pub const fn unclamped(self) -> Compute {
        Compute {
            unclamped: true,
            ..self
        }
    }

    /// This, for one that takes an inline constant for a pair as a number of `f`, in its low half or,
    /// if `twice`, in both.
    pub const fn constants(self, f: Format, twice: bool) -> Compute {
        Compute {
            constants: Some((f, twice)),
            ..self
        }
    }

    /// This, for one whose result goes to the high half of its register.
    pub const fn high(self) -> Compute {
        Compute { high: true, ..self }
    }

    /// This, for one that takes the values of these fields too, as `u32` after its operands; a
    /// list's first is the lowest bit.
    pub const fn fields(self, fields: &'static [FieldName]) -> Compute {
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
        kernel(Mode(wave.mode.0 & !step.off), &given, made);
    }
    let gives = step.compute.gives;
    for (k, to) in step.to.iter().enumerate().take(step.results) {
        let n = k.min(gives.len() - 1);
        to.lanes(wave, &work.to, n, gives[n]);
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
    let mut made = kernel(Mode(wave.mode.0 & !step.off), &given);
    for (n, shape) in step.compute.gives.iter().enumerate() {
        if let Some((modify, output)) = step.to[n].output {
            made[n] = modify(made[n], wave.mode, output);
        }
        step.to[n].scalar(&mut wave.scalars, made[n], shape.dwords);
    }
}

/// A type an operand is read as or a result given as.
pub trait Value: Copy {
    /// How it is read and written.
    const SHAPE: Shape;
    /// Whether it is a float, so that MODE may matter.
    const FLOAT: bool = !matches!(Self::SHAPE.number, Number::Int);
    /// It after the output modifiers.
    fn output(self, _: Mode, _: Output) -> Self {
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
            const SHAPE: Shape = Shape::new($dwords);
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
    ($($t:ty: $dwords:expr, $number:ident;)*) => {$(
        impl Value for $t {
            const SHAPE: Shape = Shape { number: Number::$number, ..Shape::new($dwords) };
            #[inline(always)]
            fn from_dwords(lo: u32, hi: u32) -> $t { Float::of(u64::from_dwords(lo, hi)) }
            #[inline(always)]
            fn dwords(self) -> [u32; DWORDS] { self.code().dwords() }
            #[inline(always)]
            fn output(self, m: Mode, o: Output) -> $t {
                let by = [0, 1, 2, -1][usize::from(o.scale)];
                let m = if o.nearest { Mode(m.0 & !Mode::ROUNDS) } else { m };
                let scales = o.scale != 0 && (o.always || m.scales(<$t as Float>::FORMAT));
                let x = if scales { float::scaled(m, self, by) } else { self };
                if o.clamp { float::unit(x) } else { x }
            }
        }
    )*};
}

floats! { F16: 1, F16; Bf16: 1, Bf16; f32: 1, F32; f64: 2, F64; }

macro_rules! pairs {
    ($($t:ty: $dwords:expr),*) => {$(
        impl Value for [$t; 2] {
            const SHAPE: Shape = Shape { dwords: $dwords, ..<$t as Value>::SHAPE };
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
            fn output(self, m: Mode, o: Output) -> [$t; 2] { self.map(|x| x.output(m, o)) }
        }
    )*};
}

pairs! { u16: 1, i16: 1, F16: 1, Bf16: 1, u32: 2, f32: 2 }

impl Value for bool {
    const SHAPE: Shape = Shape {
        mask: true,
        ..Shape::new(1)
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

    /// Whether it is what is there.
    pub fn is_plain(&self) -> bool {
        self.at == [0, 16] && self.keep == [!0; 2] && self.flip == [0; 2]
    }

    fn spread<const W: usize>(&self, wave: &Wave<W>, rows: &mut Rows<W>, shape: Shape) {
        let Shape { dwords, mask, .. } = shape;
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
                    let x = modify([new[0][l], new[shape.dwords - 1][l]], wave.mode, output);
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
        self.lanes(wave, &made, 0, Shape::new(1));
    }

    /// Writes a scalar.
    #[inline(always)]
    pub fn scalar(&self, scalars: &mut [u32; 256], x: [u32; DWORDS], dwords: usize) {
        if let Place::Scalar(cell) = self.place {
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
    fn modify(x: [u32; DWORDS], mode: Mode, output: Output) -> [u32; DWORDS];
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
            fn modify(x: [u32; DWORDS], mode: Mode, output: Output) -> [u32; DWORDS] {
                $first::from_dwords(x[0], x[1]).output(mode, output).dwords()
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
    fn modify(x: [u32; DWORDS], mode: Mode, output: Output) -> [u32; DWORDS] {
        <(T,)>::modify(x, mode, output)
    }
}

/// A function on typed values, with what the types say of it.
pub trait Function {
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

/// A function `F` from `Args` to `R`.
pub struct Typed<F, Args, R>(F, PhantomData<fn(Args) -> R>);

/// `f`, for its types.
#[inline(always)]
pub const fn typed<F, Args, R>(f: F) -> Typed<F, Args, R>
where
    Typed<F, Args, R>: Function,
{
    Typed(f, PhantomData)
}

macro_rules! functions {
    ($(($($t:ident $lo:ident $hi:ident $n:tt),*))*) => {$(
        impl<F: Fn($($t),*) -> R, R: Results, $($t: Value),*> Function
            for Typed<F, ($($t,)*), R>
        {
            const TAKES: &'static [Shape] = &[$($t::SHAPE),*];
            const GIVES: &'static [Shape] = R::SHAPES;
            const FLOAT: bool = R::FLOAT $(|| $t::FLOAT)*;
            const OUTPUT: Option<Modify> = if R::FLOAT { Some(R::modify) } else { None };
            #[inline(always)]
            fn lanes(self, given: &Given, made: &mut Made) {
                $(let [$lo, $hi] = given[$n];)*
                for l in 0..32 {
                    let given = (self.0)($($t::from_dwords($lo[l], $hi[l])),*).put();
                    for n in 0..R::SHAPES.len() {
                        for d in 0..R::SHAPES[n].dwords {
                            made[n][d][l] = given[n][d];
                        }
                    }
                }
            }
            #[inline(always)]
            fn scalar(self, given: &Scalars) -> ScalarResults {
                (self.0)($($t::from_dwords(given[$n][0], given[$n][1])),*).put()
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

/// An instruction that `kernel` computes, and nothing else is known of.
pub const fn plain(kernel: Kernel) -> Compute {
    Compute {
        kernel,
        takes: &[],
        gives: &[],
        modes: 0,
        guess: (0, ""),
        keeps: false,
        high: false,
        exec: Exec::Lanes,
        output: None,
        unclamped: false,
        constants: None,
        clamped: None,
        fields: &[],
        refuses: None,
        about: None,
    }
}

/// An instruction that computes `body` as `kernel` does; `modes`: the bits of MODE it does not know.
pub const fn compute<F: Function>(_body: fn(Mode) -> F, kernel: Kernel, modes: u32) -> Compute {
    Compute {
        takes: F::TAKES,
        gives: F::GIVES,
        modes: if F::FLOAT { modes } else { 0 },
        output: F::OUTPUT,
        ..plain(kernel)
    }
}

/// The kernel for an instruction of this name: `s_..` and `v_s_..` compute once, the others in each
/// lane.
pub const fn on(name: &str, scalar: Kernel, lanes: Kernel) -> Kernel {
    match name.as_bytes() {
        [b's', ..] | [b'v', b'_', b's', b'_', ..] => scalar,
        _ => lanes,
    }
}

/// What the instruction of a name computes. With MODE the loop of one in lanes is made twice, once
/// for the default, a constant there. (Of the two kernels only the one it takes is compiled.)
#[macro_export]
macro_rules! function {
    ($name:expr, |$m:ident, $($x:ident: $t:ty),+| $f:expr) => {{
        use $crate::wave::{compute, on, typed, Function, Given, Kernel, Made, Mode};
        #[inline(always)]
        fn body($m: Mode) -> impl Function {
            typed(move |$($x: $t),+| $f)
        }
        fn run(mode: Mode, given: &Given, made: &mut Made) {
            if mode.is_default() {
                body(Mode::DEFAULT).lanes(given, made);
            } else {
                body(mode).lanes(given, made);
            }
        }
        let once = Kernel::Scalar(|mode, given| body(mode).scalar(given));
        compute(body, on($name, once, Kernel::Lanes(run)), 0)
    }};
    ($name:expr, $f:expr) => {{
        use $crate::wave::{compute, on, typed, Function, Given, Kernel, Made, Mode};
        #[inline(always)]
        fn body(_: Mode) -> impl Function {
            typed($f)
        }
        fn run(mode: Mode, given: &Given, made: &mut Made) {
            body(mode).lanes(given, made);
        }
        let once = Kernel::Scalar(|mode, given| body(mode).scalar(given));
        compute(body, on($name, once, Kernel::Lanes(run)), Mode::FIELDS)
    }};
}

/// What is computed in each lane, on its own.
#[macro_export]
macro_rules! lanes {
    ($($f:tt)+) => { $crate::function!("v", $($f)+) };
}

/// What is computed once.
#[macro_export]
macro_rules! scalar {
    ($($f:tt)+) => { $crate::function!("s", $($f)+) };
}

/// What an instruction computes across lanes: a function of the wave, the step and
/// the thread's [`Work`], generic in the wave's size.
#[macro_export]
macro_rules! wave {
    ($($f:ident)::+) => {
        $crate::wave::plain($crate::wave::Kernel::Wave($($f)::+::<32>, $($f)::+::<64>))
    };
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
        results: 1,
        off: 0,
    };
    for (one, row) in step.from.iter_mut().zip(from) {
        one.place = Place::Row(*row);
        one.rows = Some([*row; 2]);
    }
    step
}

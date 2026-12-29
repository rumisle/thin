//! A wave's registers, and an instruction ready to run on them.
//!
//! A [`Step`] is made once from an instruction: which function computes it and
//! where its operands are. Running one looks nothing up and allocates nothing.
//!
//! What an instruction computes is written on typed values. [`lanes!`] makes the
//! whole wave's loop of it, [`scalar!`] one call, and [`wave!`] hands over the
//! wave itself, for what works across lanes. A function takes the operands the
//! instruction reads in their order, then what it reads unwritten (VCC, SCC,
//! M0; not EXEC), and gives what it writes in the same order. A mask of lanes, and
//! SCC, are `bool`. One that depends on MODE takes it first: `|m, a: f32|`.

use crate::encode;
use crate::ir::{Arg, Cell, Field, File, Inst, EXEC, NULL};
pub use crate::sem::float::Mode;
use crate::sem::float::{self, Bf16, Float, F16};
use crate::table::{Num, Role, Slot, Target, Unit};

/// Dwords the registers of one operand's type take at most.
const DWORDS: usize = 2;
/// Operands an instruction reads at most.
const SOURCES: usize = 5;
/// Results an instruction has at most.
const RESULTS: usize = 3;

/// The registers of a wave of `W` lanes.
pub struct Wave<const W: usize> {
    /// The SGPRs and the named scalars, by [`Cell`].
    pub scalars: [u32; 256],
    /// The VGPRs, then the AGPRs, a row each, then one that data smaller than a dword passes
    /// through on its way from or to memory.
    pub vectors: Vec<[u32; W]>,
    /// The MODE register.
    pub mode: Mode,
}

/// The rows of a value, its low dword's first.
pub type Rows<const W: usize> = [[u32; W]; DWORDS];

/// Room to run a step in, one for all waves of a thread.
pub struct Work<const W: usize> {
    /// Operands that are no row, spread out.
    from: [Rows<W>; SOURCES],
    /// Results, before EXEC says which lanes take them.
    to: [Rows<W>; RESULTS],
}

impl<const W: usize> Default for Work<W> {
    fn default() -> Work<W> {
        Work {
            from: [[[0; W]; DWORDS]; SOURCES],
            to: [[[0; W]; DWORDS]; RESULTS],
        }
    }
}

impl<const W: usize> Wave<W> {
    /// A wave with every lane on and `rows` VGPRs and AGPRs, all 0.
    pub fn new(rows: usize) -> Wave<W> {
        let mut wave = Wave {
            scalars: [0; 256],
            vectors: vec![[0; W]; rows + 1],
            mode: Mode::DEFAULT,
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
    /// How far up its low and its high half are, in bits; of a pair, 16 is the second dword.
    pub at: [u8; 2],
    /// The bits of its first and of its last dword that stay: all but the sign, for an absolute
    /// value.
    pub keep: [u32; 2],
    /// The bits of its first and of its last dword that are flipped, the sign of a negated value.
    pub flip: [u32; 2],
}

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
    pub output: Output,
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
    /// What it computes.
    pub run: Run<W>,
    /// The bits of MODE that make it wrong unless they are the default's.
    pub modes: u32,
    /// What it reads: its operands in order, then what it implies.
    pub from: [From; SOURCES],
    /// What it writes, in the same order.
    pub to: [To; RESULTS],
}

/// What an instruction computes, for waves of either size.
#[derive(Clone, Copy, Debug)]
pub struct Compute {
    /// On 32 lanes.
    pub w32: Run<32>,
    /// On 64.
    pub w64: Run<64>,
    /// The bits of MODE that make it wrong unless they are the default's.
    pub modes: u32,
    /// Whether it leaves the other half of its register as it is on a target that clears it.
    pub keeps: bool,
    /// Whether its first result is a float, with output modifiers.
    pub output: bool,
    /// The fields it takes as numbers, after its other operands.
    pub fields: &'static [&'static str],
}

impl Compute {
    /// This, for one on floats that MODE does not change.
    pub const fn any_mode(self) -> Compute {
        self.under(u32::MAX)
    }

    /// This, for one on floats that is right under any value of these bits of MODE.
    pub const fn under(self, bits: u32) -> Compute {
        Compute {
            modes: self.modes & !bits,
            ..self
        }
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
}

/// A wave size: [`Wave<32>`] or [`Wave<64>`].
pub trait Size: Sized {
    /// What runs a step of it.
    type Run;
    /// The function of this size.
    fn of(sem: &Compute) -> Self::Run;
}

impl Size for Wave<32> {
    type Run = Run<32>;
    fn of(sem: &Compute) -> Run<32> {
        sem.w32
    }
}

impl Size for Wave<64> {
    type Run = Run<64>;
    fn of(sem: &Compute) -> Run<64> {
        sem.w64
    }
}

/// A type an operand is read as or a result given as.
pub trait Value: Copy {
    /// Its registers.
    const DWORDS: usize = 1;
    /// Whether it is one bit of a mask of lanes, or SCC.
    const MASK: bool = false;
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
            const DWORDS: usize = $dwords;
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
            const DWORDS: usize = $dwords;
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
            const DWORDS: usize = $dwords;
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
    const MASK: bool = true;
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
    /// The rows of a `T` here; `spread` holds those it has to make.
    #[inline(always)]
    pub fn rows<'a, T: Value, const W: usize>(
        &self,
        wave: &'a Wave<W>,
        spread: &'a mut Rows<W>,
    ) -> [&'a [u32; W]; DWORDS] {
        let last = T::DWORDS - 1;
        let plain = self.at == [0, 16] && self.keep == [!0; 2] && self.flip == [0; 2];
        if let (Place::Row(first), true) = (self.place, plain) {
            let first = first as usize;
            return [&wave.vectors[first], &wave.vectors[first + last]];
        }
        for (n, row) in spread.iter_mut().enumerate().take(T::DWORDS) {
            match self.place {
                Place::Row(first) => *row = wave.vectors[first as usize + n],
                Place::Constant(x) => *row = [(x >> (32 * n)) as u32; W],
                Place::Nowhere => *row = [0; W],
                Place::Scalar(cell) if T::MASK => {
                    let mask = wave.mask(cell as usize);
                    for (part, row) in row.chunks_mut(32).enumerate() {
                        let mask = (mask >> (32 * part)) as u32;
                        (0..).zip(row).for_each(|(l, x)| *x = mask >> l & 1);
                    }
                }
                Place::Scalar(cell) => *row = [wave.scalars[cell as usize + n]; W],
            }
        }
        if !plain {
            for l in 0..W {
                let [lo, hi] = self.modified::<T>([spread[0][l], spread[last][l]]);
                spread[0][l] = lo;
                spread[last][l] = hi;
            }
        }
        [&spread[0], &spread[last]]
    }

    /// The `T` here, a scalar.
    #[inline(always)]
    pub fn scalar<T: Value>(&self, scalars: &[u32; 256]) -> T {
        let dword = |n: usize| match self.place {
            Place::Scalar(cell) => scalars[cell as usize + n],
            Place::Constant(x) => (x >> (32 * n)) as u32,
            Place::Row(_) | Place::Nowhere => 0,
        };
        let [lo, hi] = self.modified::<T>([dword(0), dword(T::DWORDS - 1)]);
        T::from_dwords(lo, hi)
    }

    /// A `T`'s first and last dword, one where it has one, after the modifiers.
    #[inline(always)]
    fn modified<T: Value>(&self, x: [u32; 2]) -> [u32; 2] {
        let ([lo, hi], [keep, keep_last], [flip, flip_last]) = (self.at, self.keep, self.flip);
        if T::DWORDS == 1 {
            let x = x[0] >> lo & 0xFFFF | x[0] >> hi << 16;
            return [(x & keep_last) ^ flip_last; 2];
        }
        let [lo, hi] = [lo, hi].map(|at| x[usize::from(at / 16)]);
        [(lo & keep) ^ flip, (hi & keep_last) ^ flip_last]
    }
}

impl To {
    /// Writes the lanes of a `T` that are on.
    #[inline(always)]
    pub fn lanes<T: Value, const W: usize>(&self, wave: &mut Wave<W>, rows: &Rows<W>) {
        let exec = wave.exec();
        let mut changed;
        let mut rows = rows;
        if self.output != Output::default() {
            changed = *rows;
            for l in 0..W {
                let x = T::from_dwords(rows[0][l], rows[T::DWORDS - 1][l]);
                let x = x.output(self.output).dwords();
                (0..T::DWORDS).for_each(|n| changed[n][l] = x[n]);
            }
            rows = &changed;
        }
        match self.place {
            Place::Row(first) => {
                for (n, new) in rows.iter().enumerate().take(T::DWORDS) {
                    let old = &mut wave.vectors[first as usize + n];
                    if exec == Wave::<W>::ALL && self.keep == 0 {
                        *old = *new;
                        continue;
                    }
                    let halves = old.chunks_mut(32).zip(new.chunks(32)).enumerate();
                    for (part, (old, new)) in halves {
                        let on = (exec >> (32 * part)) as u32;
                        for (l, (old, new)) in (0..).zip(old.iter_mut().zip(new)) {
                            let write = (on >> l & 1).wrapping_neg() & !self.keep;
                            *old = *old & !write | *new << self.at & write;
                        }
                    }
                }
            }
            Place::Scalar(cell) => {
                let mut mask = 0;
                for (n, row) in rows[0].chunks_exact(8).enumerate() {
                    let eight: [bool; 8] = std::array::from_fn(|l| row[l] != 0);
                    mask |= u64::from(pack(&eight)) << (8 * n);
                }
                wave.set_mask(cell as usize, mask & exec);
            }
            Place::Constant(_) | Place::Nowhere => {}
        }
    }

    /// Writes a `T` that is a scalar.
    #[inline(always)]
    pub fn scalar<T: Value>(&self, scalars: &mut [u32; 256], value: T) {
        if let Place::Scalar(cell) = self.place {
            let cells = &mut scalars[cell as usize..][..T::DWORDS];
            cells.copy_from_slice(&value.output(self.output).dwords()[..T::DWORDS]);
        }
    }
}

/// What a function gives: one value, or several as a tuple.
pub trait Results: Copy {
    /// The dwords of each.
    const SHAPE: [usize; RESULTS];
    /// Whether one is a float.
    const FLOAT: bool;
    /// Their dwords.
    fn put(self) -> [[u32; DWORDS]; RESULTS];
    /// Writes what each lane was given.
    fn lanes<const W: usize>(wave: &mut Wave<W>, to: &[To; RESULTS], rows: &[Rows<W>; RESULTS]);
    /// Writes them as scalars.
    fn scalars(self, scalars: &mut [u32; 256], to: &[To; RESULTS]);
}

macro_rules! results {
    ($(($($t:ident $n:tt),*))*) => {$(
        impl<$($t: Value),*> Results for ($($t,)*) {
            const SHAPE: [usize; RESULTS] = {
                let mut shape = [0; RESULTS];
                $(shape[$n] = $t::DWORDS;)*
                shape
            };
            const FLOAT: bool = false $(|| $t::FLOAT)*;
            #[inline(always)]
            fn put(self) -> [[u32; DWORDS]; RESULTS] {
                let mut all = [[0; DWORDS]; RESULTS];
                $(all[$n] = self.$n.dwords();)*
                all
            }
            #[inline(always)]
            fn lanes<const W: usize>(w: &mut Wave<W>, to: &[To; RESULTS], rows: &[Rows<W>; RESULTS]) {
                $(to[$n].lanes::<$t, W>(w, &rows[$n]);)*
            }
            #[inline(always)]
            fn scalars(self, scalars: &mut [u32; 256], to: &[To; RESULTS]) {
                $(to[$n].scalar(scalars, self.$n);)*
            }
        }
    )*};
}

results! { (A 0) (A 0, B 1) (A 0, B 1, C 2) }

impl<T: Value> Results for T {
    const SHAPE: [usize; RESULTS] = <(T,)>::SHAPE;
    const FLOAT: bool = T::FLOAT;
    #[inline(always)]
    fn put(self) -> [[u32; DWORDS]; RESULTS] {
        (self,).put()
    }
    #[inline(always)]
    fn lanes<const W: usize>(w: &mut Wave<W>, to: &[To; RESULTS], rows: &[Rows<W>; RESULTS]) {
        <(T,)>::lanes(w, to, rows);
    }
    #[inline(always)]
    fn scalars(self, scalars: &mut [u32; 256], to: &[To; RESULTS]) {
        (self,).scalars(scalars, to);
    }
}

/// A function of `Args`, on any wave.
pub trait Function<Args, R> {
    /// Whether it takes or gives a float.
    const FLOAT: bool;
    /// Whether it gives one.
    const GIVES_FLOAT: bool;
    /// Computes every lane.
    fn lanes<const W: usize>(self, wave: &mut Wave<W>, step: &Step<W>, work: &mut Work<W>);
    /// Computes once, on scalars.
    fn scalar<const W: usize>(self, wave: &mut Wave<W>, step: &Step<W>);
}

macro_rules! functions {
    ($(($($t:ident $lo:ident $hi:ident $n:tt),*))*) => {$(
        impl<F: Fn($($t),*) -> R, R: Results, $($t: Value),*> Function<($($t,)*), R> for F {
            const FLOAT: bool = R::FLOAT $(|| $t::FLOAT)*;
            const GIVES_FLOAT: bool = R::FLOAT;
            #[inline(always)]
            fn lanes<const W: usize>(self, wave: &mut Wave<W>, step: &Step<W>, work: &mut Work<W>) {
                // (Rows that are arguments of their own do not overlap, by which the loop is
                // made of vectors.)
                #[inline(always)]
                #[allow(clippy::too_many_arguments)]
                fn each<const W: usize, F: Fn($($t),*) -> R, R: Results, $($t: Value),*>(
                    f: F, to: &mut [Rows<W>; RESULTS], $($lo: &[u32; W], $hi: &[u32; W]),*
                ) {
                    for l in 0..W {
                        let given = f($($t::from_dwords($lo[l], $hi[l])),*).put();
                        for n in 0..RESULTS {
                            for d in 0..R::SHAPE[n] {
                                to[n][d][l] = given[n][d];
                            }
                        }
                    }
                }
                let [$($lo,)* ..] = &mut work.from;
                $(let [$lo, $hi] = step.from[$n].rows::<$t, W>(wave, $lo);)*
                each(self, &mut work.to, $($lo, $hi),*);
                R::lanes(wave, &step.to, &work.to);
            }
            #[inline(always)]
            fn scalar<const W: usize>(self, wave: &mut Wave<W>, step: &Step<W>) {
                let given = self($(step.from[$n].scalar::<$t>(&wave.scalars)),*);
                given.scalars(&mut wave.scalars, &step.to);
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

/// The bits of MODE that `f` does not know of, if it takes or gives a float.
pub const fn modes<Args, R, F: Function<Args, R> + Copy>(_f: &F) -> u32 {
    if F::FLOAT {
        Mode::FIELDS
    } else {
        0
    }
}

/// Whether `f` gives a float, one the output modifiers are for.
pub const fn gives_float<Args, R, F: Function<Args, R> + Copy>(_f: &F) -> bool {
    F::GIVES_FLOAT
}

/// What an instruction computes in each lane, on its own.
#[macro_export]
macro_rules! lanes {
    ($($f:tt)*) => { $crate::sem!(lanes(work) $($f)*) };
}

/// What an instruction computes once for the wave, on scalars.
#[macro_export]
macro_rules! scalar {
    ($($f:tt)*) => { $crate::sem!(scalar() $($f)*) };
}

/// [`lanes!`] and [`scalar!`]: with MODE, once for the default, a constant there, and
/// once for any other.
#[macro_export]
macro_rules! sem {
    ($how:ident($($work:ident)?) |$m:ident, $($x:ident: $t:ty),+| $f:expr) => {{
        use $crate::emu::wave::{gives_float, Compute, Function, Mode, Step, Wave, Work};
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _work: &mut Work<W>) {
            $(let $work = _work;)?
            if wave.mode.is_default() {
                let $m = Mode::DEFAULT;
                Function::$how(|$($x: $t),+| $f, wave, step $(, $work)?);
            } else {
                let $m = wave.mode;
                Function::$how(|$($x: $t),+| $f, wave, step $(, $work)?);
            }
        }
        let output = gives_float(&|$($x: $t),+| {
            let $m = Mode::DEFAULT;
            $f
        });
        Compute { w32: run::<32>, w64: run::<64>, modes: 0, keeps: false, output, fields: &[] }
    }};
    ($how:ident($($work:ident)?) $f:expr) => {{
        use $crate::emu::wave::{gives_float, modes, Compute, Function, Step, Wave, Work};
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _work: &mut Work<W>) {
            $(let $work = _work;)?
            Function::$how($f, wave, step $(, $work)?);
        }
        let (modes, output) = (modes(&$f), gives_float(&$f));
        Compute { w32: run::<32>, w64: run::<64>, modes, keeps: false, output, fields: &[] }
    }};
}

/// What an instruction computes across lanes: a function of the wave, the step and
/// the thread's [`Work`], generic in the wave's size.
#[macro_export]
macro_rules! wave {
    ($f:ident) => {
        $crate::emu::wave::Compute {
            w32: $f::<32>,
            w64: $f::<64>,
            modes: 0,
            keeps: false,
            output: false,
            fields: &[],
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
    let mut output = Output::default();
    if sem.output {
        output.scale = take("omod").unwrap_or(0) as u8;
        output.clamp = take("clamp").is_some();
    }
    if let Some((name, _)) = left.first() {
        return Err(format!("its field `{name}`"));
    }

    let nowhere = From {
        place: Place::Nowhere,
        at: [0, 16],
        keep: [!0; 2],
        flip: [0; 2],
    };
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
                place: if cell == NULL { Place::Nowhere } else { place },
                at,
                keep: if clears { 0 } else { !written },
                output: if k == 0 { output } else { Output::default() },
            });
        }
        if slot.role.has(Role::R) {
            let half = mixed && bit(high, source) == 1;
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
        ..nowhere
    }));
    from.extend(given.iter().map(|x| From {
        place: Place::Constant(*x),
        ..nowhere
    }));
    to.extend(i.op.writes.iter().map(|cells| To {
        place: place(cells.start, agprs),
        at: 0,
        keep: 0,
        output: Output::default(),
    }));
    if from.len() > SOURCES || to.len() > RESULTS {
        return Err(format!("{} operands and {} results", from.len(), to.len()));
    }
    let mut step = Step {
        run: Wave::<W>::of(sem),
        modes: sem.modes,
        from: [nowhere; SOURCES],
        to: [To {
            place: Place::Nowhere,
            at: 0,
            keep: 0,
            output: Output::default(),
        }; RESULTS],
    };
    step.from[..from.len()].copy_from_slice(&from);
    step.to[..to.len()].copy_from_slice(&to);
    Ok(step)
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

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
use crate::ir::{Arg, Cell, File, Func, Inst, EXEC, NULL};
use crate::table::{Role, Slot};

/// Dwords the registers of one operand's type take at most.
const DWORDS: usize = 2;
/// Operands an instruction reads at most.
const SOURCES: usize = 5;
/// Results an instruction has at most.
const RESULTS: usize = 2;

/// How floats are rounded and which denormals are flushed: the low byte of the
/// MODE register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mode(pub u8);

impl Mode {
    /// To the nearest or the even one, and none flushed: as Rust does.
    pub const DEFAULT: Mode = Mode(0xF0);
}

/// The registers of a wave of `W` lanes.
pub struct Wave<const W: usize> {
    /// The SGPRs and the named scalars, by [`Cell`].
    pub scalars: [u32; 256],
    /// The VGPRs, then the AGPRs, a row each.
    pub vectors: Vec<[u32; W]>,
    /// MODE, as far as it is about floats.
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
            vectors: vec![[0; W]; rows],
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

/// An operand as a function gets it: moved right by `shift`, then `keep` of the
/// bits of its last dword, `flip` of them flipped.
#[derive(Clone, Copy, Debug)]
pub struct From {
    /// Where it is.
    pub place: Place,
    /// 16 for the high half of a dword.
    pub shift: u8,
    /// All but the sign, for an absolute value.
    pub keep: u32,
    /// The sign, for a negated value.
    pub flip: u32,
}

/// Where a result goes.
#[derive(Clone, Copy, Debug)]
pub struct To {
    /// The register.
    pub place: Place,
    /// 16 for the high half of a dword.
    pub shift: u8,
    /// The bits of the register that stay as they are.
    pub keep: u32,
}

/// What runs a step.
pub type Run<const W: usize> = fn(&mut Wave<W>, &Step<W>, &mut Work<W>);

/// An instruction with its operands resolved.
#[derive(Clone, Debug)]
pub struct Step<const W: usize> {
    /// What it computes.
    pub run: Run<W>,
    /// Whether that is right under any [`Mode`].
    pub any_mode: bool,
    /// What it reads: its operands in order, then what it implies.
    pub from: [From; SOURCES],
    /// What it writes, in the same order.
    pub to: [To; RESULTS],
}

/// What an instruction computes, for waves of either size.
#[derive(Clone, Copy, Debug)]
pub struct Sem {
    /// On 32 lanes.
    pub w32: Run<32>,
    /// On 64.
    pub w64: Run<64>,
    /// Whether it is right under any [`Mode`]; if not, only under the default.
    pub any_mode: bool,
}

impl Sem {
    /// This, for one on floats that MODE does not change.
    pub const fn any_mode(self) -> Sem {
        Sem {
            any_mode: true,
            ..self
        }
    }
}

/// A wave size: [`Wave<32>`] or [`Wave<64>`].
pub trait Size: Sized {
    /// What runs a step of it.
    type Run;
    /// The function of this size.
    fn of(sem: &Sem) -> Self::Run;
}

impl Size for Wave<32> {
    type Run = Run<32>;
    fn of(sem: &Sem) -> Run<32> {
        sem.w32
    }
}

impl Size for Wave<64> {
    type Run = Run<64>;
    fn of(sem: &Sem) -> Run<64> {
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
    /// From its low and its high dword.
    fn from_dwords(lo: u32, hi: u32) -> Self;
    /// Its dwords; bits past its own are 0.
    fn dwords(self) -> [u32; DWORDS];
}

macro_rules! values {
    ($($t:ty, $float:expr, $dwords:expr, |$lo:ident, $hi:ident| $get:expr, |$x:ident| $put:expr;)*) => {$(
        impl Value for $t {
            const DWORDS: usize = $dwords;
            const FLOAT: bool = $float;
            #[inline(always)]
            fn from_dwords($lo: u32, $hi: u32) -> $t { $get }
            #[inline(always)]
            fn dwords(self) -> [u32; DWORDS] { let $x = self; $put }
        }
    )*};
}

values! {
    u32, false, 1, |lo, _hi| lo, |x| [x, 0];
    i32, false, 1, |lo, _hi| lo as i32, |x| [x as u32, 0];
    f32, true, 1, |lo, _hi| f32::from_bits(lo), |x| [x.to_bits(), 0];
    u16, false, 1, |lo, _hi| lo as u16, |x| [x.into(), 0];
    i16, false, 1, |lo, _hi| lo as i16, |x| [(x as u16).into(), 0];
    u64, false, 2, |lo, hi| u64::from(hi) << 32 | u64::from(lo), |x| [x as u32, (x >> 32) as u32];
    i64, false, 2, |lo, hi| u64::from_dwords(lo, hi) as i64, |x| (x as u64).dwords();
    f64, true, 2, |lo, hi| f64::from_bits(u64::from_dwords(lo, hi)), |x| x.to_bits().dwords();
}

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
        let plain = self.shift == 0 && self.keep == !0 && self.flip == 0;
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
            let (shift, keep, flip) = (self.shift, self.keep, self.flip);
            spread[last]
                .iter_mut()
                .for_each(|x| *x = (*x >> shift & keep) ^ flip);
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
        let last = (dword(T::DWORDS - 1) >> self.shift & self.keep) ^ self.flip;
        T::from_dwords(if T::DWORDS == 1 { last } else { dword(0) }, last)
    }
}

impl To {
    /// Writes the lanes of a `T` that are on.
    #[inline(always)]
    pub fn lanes<T: Value, const W: usize>(&self, wave: &mut Wave<W>, rows: &Rows<W>) {
        let exec = wave.exec();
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
                            *old = *old & !write | *new << self.shift & write;
                        }
                    }
                }
            }
            Place::Scalar(cell) => {
                let mut mask = 0;
                for (n, row) in rows[0].chunks_exact(8).enumerate() {
                    // Eight bytes of 0 or 1: the product has their bits side by side on top.
                    let bytes = u64::from_le_bytes(std::array::from_fn(|l| row[l] as u8));
                    let bits = bytes.wrapping_mul(0x0102_0408_1020_4080) >> 56;
                    mask |= bits << (8 * n);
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
            cells.copy_from_slice(&value.dwords()[..T::DWORDS]);
        }
    }
}

/// What a function gives: one value, or two as a tuple.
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

impl<T: Value> Results for T {
    const SHAPE: [usize; RESULTS] = [T::DWORDS, 0];
    const FLOAT: bool = T::FLOAT;
    #[inline(always)]
    fn put(self) -> [[u32; DWORDS]; RESULTS] {
        [self.dwords(), [0; DWORDS]]
    }
    #[inline(always)]
    fn lanes<const W: usize>(wave: &mut Wave<W>, to: &[To; RESULTS], rows: &[Rows<W>; RESULTS]) {
        to[0].lanes::<T, W>(wave, &rows[0]);
    }
    #[inline(always)]
    fn scalars(self, scalars: &mut [u32; 256], to: &[To; RESULTS]) {
        to[0].scalar(scalars, self);
    }
}

impl<A: Value, B: Value> Results for (A, B) {
    const SHAPE: [usize; RESULTS] = [A::DWORDS, B::DWORDS];
    const FLOAT: bool = A::FLOAT || B::FLOAT;
    #[inline(always)]
    fn put(self) -> [[u32; DWORDS]; RESULTS] {
        [self.0.dwords(), self.1.dwords()]
    }
    #[inline(always)]
    fn lanes<const W: usize>(wave: &mut Wave<W>, to: &[To; RESULTS], rows: &[Rows<W>; RESULTS]) {
        to[0].lanes::<A, W>(wave, &rows[0]);
        to[1].lanes::<B, W>(wave, &rows[1]);
    }
    #[inline(always)]
    fn scalars(self, scalars: &mut [u32; 256], to: &[To; RESULTS]) {
        to[0].scalar(scalars, self.0);
        to[1].scalar(scalars, self.1);
    }
}

/// A function of `Args`, on any wave.
pub trait Function<Args, R> {
    /// Whether it takes or gives a float.
    const FLOAT: bool;
    /// Computes every lane.
    fn lanes<const W: usize>(self, wave: &mut Wave<W>, step: &Step<W>, work: &mut Work<W>);
    /// Computes once, on scalars.
    fn scalar<const W: usize>(self, wave: &mut Wave<W>, step: &Step<W>);
}

macro_rules! functions {
    ($(($($t:ident $lo:ident $hi:ident $n:tt),*))*) => {$(
        impl<F: Fn($($t),*) -> R, R: Results, $($t: Value),*> Function<($($t,)*), R> for F {
            const FLOAT: bool = R::FLOAT $(|| $t::FLOAT)*;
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

/// Whether `f` takes or gives a float.
pub const fn on_floats<Args, R, F: Function<Args, R> + Copy>(_f: &F) -> bool {
    F::FLOAT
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
        use $crate::emu::wave::{Function, Mode, Sem, Step, Wave, Work};
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _work: &mut Work<W>) {
            $(let $work = _work;)?
            if wave.mode == Mode::DEFAULT {
                let $m = Mode::DEFAULT;
                Function::$how(|$($x: $t),+| $f, wave, step $(, $work)?);
            } else {
                let $m = wave.mode;
                Function::$how(|$($x: $t),+| $f, wave, step $(, $work)?);
            }
        }
        Sem { w32: run::<32>, w64: run::<64>, any_mode: true }
    }};
    ($how:ident($($work:ident)?) $f:expr) => {{
        use $crate::emu::wave::{on_floats, Function, Sem, Step, Wave, Work};
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _work: &mut Work<W>) {
            $(let $work = _work;)?
            Function::$how($f, wave, step $(, $work)?);
        }
        Sem { w32: run::<32>, w64: run::<64>, any_mode: !on_floats(&$f) }
    }};
}

/// What an instruction computes across lanes: a function of the wave, the step and
/// the thread's [`Work`], generic in the wave's size.
#[macro_export]
macro_rules! wave {
    ($f:ident) => {
        $crate::emu::wave::Sem {
            w32: $f::<32>,
            w64: $f::<64>,
            any_mode: false,
        }
    };
}

/// Resolves the operands of instruction `i` of the placed `f`, for the function of
/// `sem`. `agprs`: the row of the first AGPR.
pub fn step<const W: usize>(f: &Func, i: &Inst, sem: &Sem, agprs: usize) -> Step<W>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let place = |cell: Cell| match cell {
        NULL => Place::Constant(0),
        _ if cell < File::V.base() => Place::Scalar(cell as u8),
        _ if cell < File::A.base() => Place::Row((cell - File::V.base()) as u16),
        _ => Place::Row((agprs as u32 + cell - File::A.base()) as u16),
    };
    let nowhere = From {
        place: Place::Nowhere,
        shift: 0,
        keep: !0,
        flip: 0,
    };
    let mut step = Step {
        run: Wave::<W>::of(sem),
        any_mode: sem.any_mode,
        from: [nowhere; SOURCES],
        to: [To {
            place: Place::Nowhere,
            shift: 0,
            keep: 0,
        }; RESULTS],
    };
    let slots = i.args.iter().zip(i.op.slots);
    let explicit = slots
        .clone()
        .filter(|(_, slot)| slot.role.has(Role::R))
        .map(|(o, slot)| {
            let sign = if slot.bits == 16 { 1 << 15 } else { 1 << 31 };
            let place = f.cells_of(&o.arg).map_or_else(
                || Place::Constant(value(&o.arg, slot)),
                |cells| place(cells.start),
            );
            let (keep, flip) = (if o.abs { !sign } else { !0 }, if o.neg { sign } else { 0 });
            From {
                place,
                shift: 0,
                keep,
                flip,
            }
        });
    let implied = i.op.reads.iter().filter(|cells| cells.start != EXEC);
    let implied = implied.map(|cells| From {
        place: place(cells.start),
        ..nowhere
    });
    step.from
        .iter_mut()
        .zip(explicit.chain(implied))
        .for_each(|(to, from)| *to = from);

    let explicit = slots.filter(|(_, slot)| slot.role.has(Role::W));
    let explicit = explicit.filter_map(|(o, _)| Some(f.cells_of(&o.arg)?.start));
    let written = explicit.chain(i.op.writes.iter().map(|cells| cells.start));
    for (to, cell) in step.to.iter_mut().zip(written) {
        to.place = if cell == NULL {
            Place::Nowhere
        } else {
            place(cell)
        };
    }
    step
}

/// The bits a constant operand holds.
fn value(arg: &Arg, slot: &Slot) -> u64 {
    match *arg {
        Arg::Int(x) => x as u64,
        Arg::Float(x) => encode::round(x, slot).map_or(0, |(bits, _)| bits as u64),
        _ => 0,
    }
}

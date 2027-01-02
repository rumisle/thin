//! A kernel's code, bound: each instruction as the steps a wave takes.

use std::collections::BTreeMap;
use std::ops::Range;

use super::access::{Access, Address, Descriptor, Does, Scalar, Space};
use super::claims::Claimed as Checked;
use super::forms::{self, Form, Lanes, Part, Put};
use super::semantics::{find, Cache, Sem};
use super::wave::{self, Compute, Exec, From, Mode, Place, Run, Size, Step, Wave, NOWHERE};
use super::waves::{self, Kind, Registers};
use super::Fault;
use ops::TTMPS;

use crate::decode::Decoded;
use crate::encode::{self, Why};
use crate::foreign;
use crate::ir::{Arg, Cell, File, Func, Inst, Operand, EXEC, M0, NULL};
use crate::listing::{Claimed, Listing};
use crate::table::{
    lds_load_apart, By, FieldName, Flag, Op, Reach, Role, Target, Unit, APERTURES, COUNTERS,
    LDS_LOAD_FROM,
};
use crate::verify;

/// A condition on the two scalars from a cell on.
pub type When = (fn(u64) -> bool, u8);

/// What a wave does, one after another.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // most are the largest
pub enum Do<const W: usize> {
    /// Computes.
    Compute(Step<W>),
    /// Brings an operand from other lanes and turns off those that write nothing.
    Lanes(Lanes),
    /// Turns every lane on, or asks that they are.
    Whole(Exec),
    /// Has EXEC again what it was before [`Do::Lanes`] or [`Do::Whole`].
    Restore,
    /// Brings a part of an operand.
    Part(Part),
    /// Writes a result to a part of a register.
    Put(Put),
    /// Reaches memory with every lane.
    Access(Access, Option<Box<Step<W>>>),
    /// Loads scalars.
    Scalar(Scalar),
    /// Works on the caches.
    Cache(Cache),
    /// Leaves on the lanes that this access finds room for in LDS.
    Clip(Access),
    /// Puts this address in the scalars from a cell on.
    Pc(u8, u64),
    /// Goes to the address in the scalars from the first cell on, having done [`Do::Pc`].
    Jump(u8, Option<(u8, u64)>),
    /// Goes to a step, always or where the condition holds.
    Go(Option<When>, usize),
    /// Goes to this address, always or where the condition holds, but no instruction is there.
    Nowhere(Option<When>, u64),
    /// Goes to a step where MODE passes over vector instructions, as the next is.
    Skip(usize),
    /// Waits until at most so many are in flight, by counter.
    Land([u8; COUNTERS]),
    /// Signals the workgroup's barrier.
    Signal,
    /// Waits for it.
    Pass,
    /// Checks a claim.
    Claim(Checked),
    /// Takes time.
    Nothing,
    /// Ends the wave.
    End,
    /// Is not known: why.
    Unknown(String),
}

/// The code of launches, bound for waves of `W` lanes.
#[derive(Debug)]
pub struct Program<const W: usize> {
    /// Its target.
    pub target: &'static Target,
    /// Every step.
    pub steps: Vec<Do<W>>,
    /// Of each step, what the checks ask of it.
    pub kinds: Vec<Kind>,
    /// Of each step, the address of its instruction in memory.
    pub at: Vec<u64>,
}

/// A kernel's code, for what its instructions become.
struct Code<'a> {
    /// Its instructions.
    code: &'a BTreeMap<usize, Decoded>,
    /// The address its code is at in memory.
    base: u64,
    /// The registers its waves have, by [`File`].
    files: [u32; 3],
    /// A function without an instruction, as [`encode::word`] asks for one.
    none: Func,
    /// Whether a load of half a register clears the other half.
    clears: bool,
    /// Whether it may add to the numbers of vector registers.
    indexes: bool,
}

/// The steps of an instruction, or why it has none.
type Steps<const W: usize> = Result<Vec<Do<W>>, String>;

impl<const W: usize> Program<W>
where
    Wave<W>: Size<Run = Run<W>>,
{
    /// One without code.
    pub fn new(target: &'static Target) -> Program<W> {
        Program {
            target,
            steps: Vec::new(),
            kinds: Vec::new(),
            at: Vec::new(),
        }
    }

    /// Adds a kernel's code, which is at `base` in memory, after all there is. `files` are the
    /// registers it was allotted, by [`File`], `ecc` whether registers have that, and `listing`
    /// what its author claims.
    pub fn add(
        &mut self,
        code: &BTreeMap<usize, Decoded>,
        base: u64,
        files: [u32; 3],
        ecc: bool,
        listing: Option<&Listing>,
    ) {
        let claims = listing.map(Listing::claims).unwrap_or_default();
        // Whether some instruction is one of these, or writes this bit of MODE.
        let any = |flag: Flag, bit: u32| {
            let mut all = code.values().map(|d| &d.insts[0]);
            all.any(|i| i.op.is(flag) || of_mode(i).is_some_and(|bits| bits & bit != 0))
        };
        let of = Code {
            code,
            base,
            files,
            none: foreign::stream(self.target, code, std::iter::empty()),
            clears: self.target.half_clears && ecc,
            indexes: any(Flag::Indexes, Mode::INDEXES),
        };
        let skips = any(Flag::Skips, Mode::SKIPS);
        let vector = |op: &Op| !matches!(op.unit, Unit::Salu | Unit::Smem);
        let from = self.steps.len();
        let mut first = BTreeMap::new();
        for (&at, d) in code {
            let address = base + at as u64;
            let [past, here] = claims.get(&(at as u32)).cloned().unwrap_or_default();
            let claim = |(item, claim, cells): &Claimed| {
                Do::Claim(Checked::new(*item as u32, claim, cells, files[0] as usize))
            };
            self.push(address, past.iter().map(claim).collect(), None);
            first.insert(at, self.steps.len());
            self.push(address, here.iter().map(claim).collect(), None);
            let skip = self.steps.len();
            if skips && vector(d.insts[0].op) {
                self.push(address, vec![Do::Skip(skip)], None);
            }
            let clause = foreign::clause(code, at).map_err(|(_, why)| why);
            match clause.and_then(|()| self.steps(&of, d, at)) {
                Ok(steps) => self.push(address, steps, Some(d)),
                Err(why) => self.push(address, vec![Do::Unknown(why)], None),
            }
            let past = self.steps.len();
            if let Some(Do::Skip(to)) = self.steps.get_mut(skip) {
                *to = past;
            }
            // (Its bytes may be no instruction, or in the middle of one that a branch goes into.)
            let next = at + d.size;
            let after = code.range(at + 1..).next().map(|after| *after.0);
            if after != Some(next) && !d.insts[0].op.is(Flag::Always) {
                self.push(address, vec![Do::Go(None, next)], None);
            }
        }
        // A branch was given the address it goes to.
        for step in &mut self.steps[from..] {
            if let Do::Go(when, to) = step {
                *step = match first.get(to) {
                    Some(to) => Do::Go(*when, *to),
                    None => Do::Nowhere(*when, base + *to as u64),
                };
            }
        }
    }

    /// Adds steps, those of `d` if there is one, and what the checks ask of them.
    fn push(&mut self, address: u64, steps: Vec<Do<W>>, d: Option<&Decoded>) {
        let [uses, loads] = d.map(registers).unwrap_or_default();
        let mut reached = false;
        for (n, step) in steps.into_iter().enumerate() {
            let mut kind = d.map_or(Kind::default(), |d| kind(self.target, &step, &d.insts[0]));
            if let Do::Access(..) = step {
                kind.rides = std::mem::replace(&mut reached, true);
            }
            let around = matches!(step, Do::Whole(_) | Do::Restore);
            let none = Registers::default();
            kind.uses = if n == 0 { uses } else { none };
            kind.loads = if around { none } else { loads };
            self.kinds.push(kind);
            self.at.push(address);
            self.steps.push(step);
        }
    }

    /// What the registers that the instruction of step `k` uses hold in lane `lane`
    /// of `wave`.
    pub fn holds(&self, k: usize, wave: &Wave<W>, lane: u32) -> Vec<(Cell, u32)> {
        let value = |cell| match wave::place(cell, wave.files[0] as usize) {
            Place::Scalar(cell) => wave.scalars[cell as usize],
            Place::Row(row) => wave.vectors[row as usize][lane as usize],
            _ => 0,
        };
        let first = self.at.partition_point(|at| *at < self.at[k]);
        let steps = (first..).take_while(|n| self.at.get(*n) == Some(&self.at[k]));
        let mut uses = Registers::default();
        for n in steps {
            uses = std::array::from_fn(|w| uses[w] | self.kinds[n].uses[w]);
        }
        let cells = waves::cells(&uses);
        cells.map(|cell| (cell, value(cell))).collect()
    }

    /// The first step of the instruction at `address`, if there is one.
    pub fn step_at(&self, address: u64) -> Result<usize, Fault> {
        let k = self.at.partition_point(|x| *x < address);
        let there = self.at.get(k).is_some_and(|at| *at == address);
        there.then_some(k).ok_or(Fault::Nowhere(address))
    }

    /// Whether workgroups may tell each other something: an atomic or a scope reaches past one.
    pub fn talks(&self) -> bool {
        let far = |k: &Kind| k.scope >= Reach::Agent || k.load && k.store;
        let array = |step: &Do<W>| match step {
            Do::Access(access, _) => matches!(access.space, Space::Global | Space::Flat),
            _ => false,
        };
        // (What a scalar store writes, others poll.)
        let steps = self.steps.iter().zip(&self.kinds);
        steps.into_iter().any(|(s, k)| match s {
            Do::Scalar(x) => x.from.is_some(),
            _ => array(s) && far(k),
        })
    }
}

/// The registers that the instructions at one address use, but for those they load; and those.
fn registers(d: &Decoded) -> [Registers; 2] {
    let mut all = [Registers::default(); 2];
    let [uses, loads] = &mut all;
    let mark = |registers: &mut Registers, cells: Range<Cell>| {
        cells.for_each(|cell| registers[cell as usize / 64] |= 1 << (cell % 64));
    };
    for i in &d.insts {
        for (o, slot) in i.args.iter().zip(i.op.slots) {
            let cells = match o.arg {
                Arg::Named(cell, n) if cell != NULL => cell..cell + n,
                _ => continue,
            };
            let loaded = i.op.counter.is_some() && slot.role != Role::R;
            if !loaded || slot.role == Role::RW {
                mark(uses, cells.clone());
            }
            if loaded {
                mark(loads, cells);
            }
        }
        let implied = i.op.reads.iter().chain(i.op.writes);
        implied.for_each(|cells| mark(uses, cells.clone()));
    }
    all
}

/// What the checks ask of `step`, one of instruction `i`.
fn kind<const W: usize>(t: &Target, step: &Do<W>, i: &Inst) -> Kind {
    let (op, scopes) = (i.op, &t.scopes);
    let (mut code, mut shift) = (0, 0);
    for (field, width) in scopes.fields {
        code |= i.bits(*field).unwrap_or(0) << shift;
        shift += width;
    }
    let (load, store) = match step {
        Do::Access(access, _) => match access.does {
            Does::Load(_) => (true, false),
            Does::Store(_) => (false, true),
            Does::Atomic(..) => (true, true),
        },
        Do::Scalar(x) => match x.from {
            None => (true, false),
            Some((f, _)) => (f.is_some(), true),
        },
        _ => (false, false),
    };
    let vector = matches!(op.unit, Unit::Vmem | Unit::Ds);
    let bit = |c: Option<usize>| c.map_or(0, |c| 1 << c);
    Kind {
        load,
        store,
        rides: false,
        scalar: op.unit == Unit::Smem,
        in_order: vector && (t.loads_in_order || op.is(Flag::Partial)),
        unordered: op.is(Flag::Unordered),
        counters: bit(op.counter) | bit(op.also),
        bytes: op.bytes,
        scope: [scopes.plain, scopes.atomic][usize::from(load && store)][code as usize & 3],
        ..Kind::default()
    }
}

impl Code<'_> {
    /// The row of the first AGPR.
    fn agprs(&self) -> usize {
        self.files[File::V as usize] as usize
    }

    /// The first row that is no register.
    fn rows(&self) -> usize {
        self.agprs() + self.files[File::A as usize] as usize
    }

    /// Where operand `k` of `i` is, if it is a register.
    fn place(&self, i: &Inst, k: usize) -> Option<Place> {
        match i.args[k].arg {
            Arg::Named(cell, 1..) if cell != NULL => Some(wave::place(cell, self.agprs())),
            _ => None,
        }
    }

    fn scalar(&self, i: &Inst, k: usize) -> Option<u8> {
        match self.place(i, k)? {
            Place::Scalar(cell) => Some(cell),
            _ => None,
        }
    }
}

impl<const W: usize> Program<W>
where
    Wave<W>: Size<Run = Run<W>>,
{
    /// Whether `i` is as the compiler would have it, of registers the kernel was allotted, and what
    /// is in those with a name is known.
    fn known(&self, of: &Code, i: &Inst) -> Result<(), String> {
        for o in &i.args {
            let Arg::Named(cell, n @ 1..) = o.arg else {
                continue;
            };
            let name = || self.target.register_name(cell, n);
            let file = File::of(cell);
            // (The AGPRs are the end of one file, and a VGPR past their first is one of them: some
            // kernels use those, and no AGPR.)
            let more = if file == File::V {
                of.files[File::A as usize]
            } else {
                0
            };
            let all = self.target.files[file as usize];
            let room = all.min(of.files[file as usize].saturating_add(more));
            let at = cell - file.base();
            if at < all {
                if at + n <= room {
                    continue;
                }
                let which = verify::files(file, room);
                let past = format!("`{}` is past them", name());
                return Err(format!("the kernel asked for {which}, and {past}"));
            }
            let named = |c: Cell| {
                let mut all = self.target.registers.iter();
                all.any(|(name, first, _)| *first == c && !["vccz", "execz"].contains(name))
            };
            let aperture = APERTURES.iter().any(|(first, _)| *first == cell);
            let known = match aperture {
                true => matches!(i.op.unit, Unit::Salu | Unit::Valu),
                false => (cell..cell + n).all(named),
            };
            if !known {
                return Err(format!("nobody says what `{}` holds there", name()));
            }
        }
        // (LLVM, `validateMFMA`: what a unit of several passes writes, it still adds to.)
        if let (Unit::Matrix, [to, _, _, sum]) = (i.op.unit, &i.args[..]) {
            if let (Arg::Named(to, n @ 5..), Arg::Named(sum, more)) = (&to.arg, &sum.arg) {
                if to != sum && *to < sum + more && *sum < to + n {
                    return Err("its result is over a part of what it adds to".into());
                }
            }
        }
        if verify::below(self.target, i) {
            return Err("the chip faults at its offset, which is below 0".into());
        }
        // (A field that it was decoded with is one it has.)
        let faults = encode::word(&of.none, i).err().unwrap_or_default();
        let mut faults = faults.into_iter();
        let why = match faults.find(|f| !matches!(f, encode::Fault::Field(_))) {
            None => return Ok(()),
            Some(encode::Fault::At(k, Why::Align(n))) => {
                format!("its operand {k} starts at no multiple of {n}")
            }
            Some(encode::Fault::At(k, _)) => format!("its operand {k} is none that it takes"),
            Some(encode::Fault::Bus(n, _)) => {
                format!("it reads more than {n} scalars and literals")
            }
            Some(_) => "its fields do not go together".into(),
        };
        Err(why)
    }

    fn steps(&self, of: &Code, d: &Decoded, at: usize) -> Steps<W> {
        d.insts.iter().try_for_each(|i| self.known(of, i))?;
        let [i] = &d.insts[..] else {
            return self.pair(of, &d.insts);
        };
        let op = i.op;
        let one = |step| Ok(vec![step]);
        if op.is(Flag::End) {
            return one(Do::End);
        }
        if op.is(Flag::Wait) {
            let most = self.target.leaves(i);
            // (Exports, images and rays count on others, and no instruction of theirs is known.)
            return one(match most {
                [None, None, None, None] => Do::Nothing,
                _ => Do::Land(most.map(|n| n.map_or(u8::MAX, |n| n as u8))),
            });
        }
        if let (true, true, Some(to)) = (op.is(Flag::Branch), op.is(Flag::Always), d.to) {
            return one(Do::Go(None, to));
        }
        let sem = self.row(op)?;
        let mut args = i.args.iter().zip(op.slots);
        let ttmp = |cell| TTMPS.contains(&cell);
        if !matches!(sem, Sem::Compute(_))
            && args.any(|(o, s)| {
                s.role.has(Role::W) && matches!(o.arg, Arg::Named(cell, _) if ttmp(cell))
            })
        {
            return Err("only a trap handler writes these registers".into());
        }
        match sem {
            Sem::Compute(f) => self.compute(of, i, f),
            Sem::Go(when) => match (op.reads, d.to) {
                ([Range { start, .. }], Some(to)) => one(Do::Go(Some((*when, *start as u8)), to)),
                _ => Err("where does it go?".into()),
            },
            Sem::Far => {
                let cell = |role: Role| {
                    let mut args = i.args.iter().zip(op.slots);
                    args.find_map(|(o, s)| match o.arg {
                        Arg::Named(cell, _) if s.role == role => Some(cell as u8),
                        _ => None,
                    })
                };
                let next = of.base + (at + d.size) as u64;
                let keep = cell(Role::W).map(|cell| (cell, next));
                match (cell(Role::R), keep, d.to) {
                    (Some(from), keep, _) => one(Do::Jump(from, keep)),
                    (None, Some((cell, next)), to) => {
                        let go = to.map(|to| Do::Go(None, to));
                        Ok([Do::Pc(cell, next)].into_iter().chain(go).collect())
                    }
                    _ => Err("where does it go?".into()),
                }
            }
            Sem::Last(message) => {
                let next = of.code.get(&(at + d.size));
                let ends = next.is_some_and(|d| d.insts[0].op.is(Flag::End));
                match i.args[..] {
                    [Operand {
                        arg: Arg::Int(x), ..
                    }] if x as u64 & 0xFF == *message && ends => one(Do::Nothing),
                    _ => Err("only VGPRs given back as the wave ends are modelled".into()),
                }
            }
            Sem::Cache(cache) => one(Do::Cache(*cache)),
            Sem::Barrier([signals, waits]) => {
                if i.args
                    .iter()
                    .any(|o| !matches!(o.arg, Arg::Int(-1 | 0xFFFF)))
                {
                    return Err("only the workgroup's barrier is modelled".into());
                }
                let signals = signals.then_some(Do::Signal);
                Ok(signals
                    .into_iter()
                    .chain(waits.then_some(Do::Pass))
                    .collect())
            }
            Sem::Nothing => one(Do::Nothing),
            sem if op.unit == Unit::Smem => self.scalars(of, i, sem),
            sem => self.memory(of, i, sem),
        }
    }

    fn row(&self, op: &Op) -> Result<&'static Sem, String> {
        let row = find(self.target.name, op);
        Ok(&row.ok_or("it has no row in `tables/semantics/`")?.sem)
    }

    /// An instruction that computes, in whatever form.
    fn compute(&self, of: &Code, i: &Inst, f: &Compute) -> Steps<W> {
        let mut step = wave::step(self.target, &forms::plain(i, f.fields), f, of.agprs())?;
        if of.indexes {
            step = step.indexed();
        }
        Ok(match forms::form(i, &mut step, of.rows())? {
            None => vec![Do::Compute(step)],
            Some(Form::Lanes(lanes)) => {
                let exec = i.op.writes.iter().any(|cells| cells.start == EXEC);
                let restore = (!exec).then_some(Do::Restore);
                let steps = [Do::Lanes(lanes), Do::Compute(step)];
                steps.into_iter().chain(restore).collect()
            }
            Some(Form::Parts(parts, put)) => {
                let parts = parts.into_iter().map(Do::Part);
                let steps = parts.chain([Do::Compute(step)]);
                steps.chain(put.map(Do::Put)).collect()
            }
        })
    }

    /// Two instructions of which both read before either writes: the first one's result goes where
    /// it belongs once the second one ran.
    fn pair(&self, of: &Code, insts: &[Inst]) -> Steps<W> {
        if let (Some(rules), [x, y]) = (&self.target.pairs, insts) {
            if let Some(diag) = foreign::unpaired(rules, [x, y]) {
                return Err(diag.message);
            }
        }
        let mut steps = Vec::new();
        for i in insts {
            let Sem::Compute(f) = self.row(i.op)? else {
                return Err("its row does not fit it".into());
            };
            steps.append(&mut self.compute(of, i, f)?);
        }
        if let Do::Compute(step) = &mut steps[0] {
            let put = forms::later(step, of.rows()).ok_or("its result is no vector register")?;
            steps.push(Do::Put(put));
        }
        Ok(steps)
    }

    /// An instruction that moves scalars.
    fn scalars(&self, of: &Code, i: &Inst, sem: &'static Sem) -> Steps<W> {
        let first = of.scalar(i, 0);
        let (to, from) = match (sem, i.args.len(), first) {
            (Sem::Copy | Sem::Load(_), 3, _) if i.op.is(Flag::Load) => (first, None),
            (Sem::Copy, 3, Some(cell)) if i.op.is(Flag::Store) => (None, Some((None, cell))),
            (Sem::Atomic(f), 3, Some(cell)) if i.bits(FieldName::Glc) != Some(1) => {
                (None, Some((Some(f), cell)))
            }
            _ => return Err("its operands are not modelled".into()),
        };
        fields(i)?;
        let table = i.op.slots[1].bits == 128;
        let base = of.scalar(i, 1);
        Ok(vec![Do::Scalar(Scalar {
            address: Address {
                scalar: base.filter(|_| !table).map(|cell| (cell, true)),
                offset: i.field(FieldName::Offset) + constant(i, 2),
                ..Address::default()
            },
            more: of.scalar(i, 2),
            descriptor: base.filter(|_| table),
            to,
            from,
            bytes: i.op.bytes as u8,
            signed: matches!(sem, Sem::Load(_)),
            offsets_apart: self.target.offsets_apart,
        })])
    }

    /// An instruction that reaches memory with every lane.
    fn memory(&self, of: &Code, i: &Inst, sem: &'static Sem) -> Steps<W> {
        fields(i)?;
        let op = i.op;
        let row = |k: usize| match of.place(i, k) {
            Some(Place::Row(row)) => Ok(row),
            _ => Err(format!("its operand {k} is no vector register")),
        };
        // Its operands: the result, where it goes, and what is left of those that it reads.
        let result = op.slots.iter().position(|s| s.role != Role::R);
        let reads = || (0..op.slots.len()).filter(|k| op.slots[*k].role != Role::W);
        let wide = reads().find(|k| op.slots[*k].by != By::Nothing);
        let at = wide.or(reads().next()).ok_or("it has no address")?;
        let mut data: Vec<usize> = reads().filter(|k| *k != at).collect();
        let mut address = Address {
            offset: i.field(FieldName::Offset),
            ..Address::default()
        };
        let mut descriptor = None;
        let space = match (op.unit, op.slots[at].by) {
            (Unit::Vmem, By::Base(base)) => {
                data.retain(|k| *k != base);
                address.scalar = of.scalar(i, base).map(|cell| (cell, true));
                address.row = Some((row(at)?, address.scalar.is_none()));
                Space::Global
            }
            (Unit::Vmem, By::Fields(..)) => {
                let [index, offset] =
                    [FieldName::Idxen, FieldName::Offen].map(|f| i.bits(f) == Some(1));
                let first = if index || offset { row(at)? } else { 0 };
                let (table, base) = (at + 1, at + 2);
                data.retain(|k| ![table, base].contains(k));
                address.row = offset.then_some((first + u16::from(index), false));
                address.scalar = of.scalar(i, base).map(|cell| (cell, false));
                address.offset += constant(i, base);
                descriptor = Some(Descriptor {
                    cell: of.scalar(i, table).ok_or("its descriptor is no register")?,
                    index: index.then_some(first),
                    says: self.target.buffers,
                });
                Space::Global
            }
            (Unit::Ds, _) => {
                address.row = Some((row(at)?, false));
                Space::Lds
            }
            (Unit::Vmem, _) if op.also.is_some() => {
                address.row = Some((row(at)?, true));
                Space::Flat
            }
            (Unit::Vmem, _) if op.is(Flag::Flat) => {
                let base = data.pop().ok_or("it has no base")?;
                address.scalar = of.scalar(i, base).map(|cell| (cell, false));
                if of.place(i, at).is_some() {
                    address.row = Some((row(at)?, false));
                }
                Space::Scratch
            }
            _ => return Err("the way its address is made is not modelled".into()),
        };
        let into_lds = op.unit == Unit::Vmem && op.is(Flag::Lds);
        // What is smaller than a dword, or on its way into LDS, passes through rows of its own.
        let through = of.rows() as u16;
        let (dwords, made) = (op.bytes.div_ceil(4) as u16, |f, from: &[u16], to| {
            let mut step = wave::between(f, from, to);
            if from.len() > 1 && of.clears {
                step.from[1] = From {
                    place: Place::Constant(0),
                    ..NOWHERE
                };
            }
            Some(Box::new(step))
        });
        // What it does at the `n`th of its places, and what makes its result or its data.
        let does = |n: u16| -> Result<_, String> {
            let given = |more: usize| data.get(usize::from(n) + more).map(|k| row(*k));
            let to = match result {
                Some(k) => Some(row(k)? + n * dwords),
                None => into_lds.then_some(through),
            };
            Ok(match (sem, given(0).transpose()?, to) {
                (Sem::Copy, None, Some(to)) => (Does::Load(to), None),
                (Sem::Copy, Some(from), None) => (Does::Store(from), None),
                (Sem::Load(f), None, Some(to)) => {
                    let from = if op.bytes < 4 { through } else { to };
                    let takes = f.takes.len().max(1);
                    (Does::Load(from), made(f, &[from, to][..takes], to))
                }
                (Sem::Store(f), Some(from), None) => {
                    (Does::Store(through), made(f, &[from], through))
                }
                (Sem::Atomic(f), Some(from), to) if op.bytes >= 4 => {
                    let other = given(1).transpose()?.unwrap_or(from + dwords);
                    (Does::Atomic(f, [from, other], to), None)
                }
                _ => return Err("its operands are not modelled".into()),
            })
        };
        let mut twin = None;
        if op
            .modifiers()
            .iter()
            .any(|f| f.name == Some(FieldName::Offset1))
        {
            let each = i64::from(op.bytes) * if op.is(Flag::Stride64) { 64 } else { 1 };
            let [first, second] =
                [FieldName::Offset0, FieldName::Offset1].map(|name| i.field(name) * each);
            address.offset += first;
            twin = Some((second - first, does(1)?.0));
        }
        let (does, makes) = does(0)?;
        let access = Access {
            space,
            address,
            descriptor,
            does,
            twin,
            bytes: op.bytes,
        };
        if !into_lds {
            let exec = makes.as_ref().map_or(Exec::Lanes, |step| step.compute.exec);
            let access = Do::Access(access, makes);
            return Ok(match exec {
                Exec::Lanes => vec![access],
                _ => vec![Do::Whole(exec), access, Do::Restore],
            });
        }
        // Each lane's bytes go to a place of its own from M0 on, as far as the offset says for both
        // memories. A lane that would be past the end of LDS moves nothing.
        let to = Access {
            space: Space::Lds,
            address: Address {
                row: None,
                scalar: Some((M0 as u8, false)),
                mask: Some(LDS_LOAD_FROM[usize::from(descriptor.is_some())]),
                apart: lds_load_apart(op.bytes),
                offset: i.field(FieldName::Offset),
            },
            descriptor: None,
            does: Does::Store(through),
            twin: None,
            bytes: op.bytes.max(4),
        };
        Ok(vec![
            Do::Clip(to),
            Do::Access(access, makes),
            Do::Access(to, None),
            Do::Restore,
        ])
    }
}

/// The bits of MODE that an instruction writes by the number of the register.
fn of_mode(i: &Inst) -> Option<u32> {
    let mut args = i.args.iter().zip(i.op.slots);
    args.find_map(|(o, slot)| match o.arg {
        Arg::Int(code) if slot.role == Role::W => ops::of_mode(code as u64),
        _ => None,
    })
}

/// Whether every field of an instruction that reaches memory is known.
fn fields(i: &Inst) -> Result<(), String> {
    use FieldName::*;
    let known = [
        Offset, Offset0, Offset1, Offen, Idxen, Lds, Scope, Th, Sc0, Sc1, Nt, Glc,
    ];
    match i.fields.iter().find(|x| !known.contains(&x.0)) {
        Some(x) => Err(format!("its field `{}` is not modelled", x.0)),
        None => Ok(()),
    }
}

/// What operand `k` adds to an address, if it is a constant.
fn constant(i: &Inst, k: usize) -> i64 {
    match i.args[k].arg {
        Arg::Int(n) => n,
        _ => 0,
    }
}

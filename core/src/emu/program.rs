//! A kernel's code, bound: each instruction as the steps a wave takes.

use std::collections::BTreeMap;
use std::ops::Range;

use super::access::{Access, Address, Descriptor, Does, Scalar, Space};
use super::claims::Claimed;
use super::forms::{self, Form, Lanes, Part, Put};
use super::order::{self, Kind, Registers};
use super::semantics::{find, Cache, Sem};
use super::wave::{self, Compute, Exec, Place, Run, Size, Step, Wave};
use crate::decode::Decoded;
use crate::ir::{Arg, Cell, File, Inst, EXEC, M0, NULL, VCC, VIRTUAL};
use crate::listing::Listing;
use crate::table::{
    lds_load_apart, By, Flag, Op, Reach, Role, Target, Unit, APERTURES, COUNTERS, LDS_LOAD_FROM,
};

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
    /// Goes to a step where MODE passes over vector instructions, as the next is.
    Skip(usize),
    /// Waits until at most so many are in flight, by counter.
    Land([u8; COUNTERS]),
    /// Signals the workgroup's barrier.
    Signal,
    /// Waits for it.
    Pass,
    /// Checks a claim.
    Claim(Claimed),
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
    /// Of an instruction's first step, the registers it uses but for those it loads; and of each,
    /// those.
    pub uses: Vec<[Registers; 2]>,
    /// Of each step, the address of its instruction in memory.
    pub at: Vec<u64>,
}

/// Binds one kernel's code.
struct Bind<'a, const W: usize> {
    to: &'a mut Program<W>,
    /// The address its code is at in memory.
    base: u64,
    /// Rows of its waves: VGPRs, then AGPRs; and the row of the first of those.
    rows: usize,
    agprs: usize,
    /// Whether it may add to the numbers of vector registers.
    indexes: bool,
}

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
            uses: Vec::new(),
            at: Vec::new(),
        }
    }

    /// Adds a kernel's code, which is at `base` in memory, after all there is. `rows` are its VGPRs
    /// and AGPRs, and `listing` what its author claims.
    pub fn add(
        &mut self,
        code: &BTreeMap<usize, Decoded>,
        base: u64,
        rows: [usize; 2],
        listing: Option<&Listing>,
    ) {
        let claims = listing.map(Listing::claims).unwrap_or_default();
        let mut bind = Bind {
            to: self,
            base,
            rows: rows[0] + rows[1],
            agprs: rows[0],
            indexes: code.values().any(|d| d.insts[0].op.is(Flag::Indexes)),
        };
        let skips = code.values().any(|d| d.insts[0].op.is(Flag::Skips));
        let vector = |op: &Op| !matches!(op.unit, Unit::Salu | Unit::Smem);
        let (mut first, mut end) = (BTreeMap::new(), base);
        let from = bind.to.steps.len();
        for (&at, d) in code {
            for (n, claims) in claims.get(&(at as u32)).into_iter().flatten().enumerate() {
                for (item, claim, cells) in claims {
                    let claim = Claimed::new(*item as u32, claim, cells, rows[0]);
                    bind.to.steps.push(Do::Claim(claim));
                    bind.to.kinds.push(Kind::default());
                    bind.to.uses.push(Default::default());
                }
                if n == 0 {
                    first.insert(at, bind.to.steps.len());
                }
            }
            first.entry(at).or_insert(bind.to.steps.len());
            if skips && vector(d.insts[0].op) {
                bind.to.steps.push(Do::Skip(at + d.size));
                bind.to.kinds.push(Kind::default());
                bind.to.uses.push(Default::default());
            }
            let k = bind.to.steps.len();
            if let Err(why) = bind.bind(d, at) {
                bind.to.steps.push(Do::Unknown(why));
            }
            bind.to.at.resize(bind.to.steps.len(), base + at as u64);
            bind.check(k, d);
            end = base + (at + d.size) as u64;
        }
        // A branch was given the address it goes to.
        let nowhere = self.steps.len();
        for step in &mut self.steps[from..] {
            if let Do::Go(_, to) | Do::Skip(to) = step {
                *to = first.get(to).copied().unwrap_or(nowhere);
            }
        }
        self.steps
            .push(Do::Unknown("there is no instruction".into()));
        self.at.push(end);
        self.kinds.push(Kind::default());
        self.uses.push([Registers::default(); 2]);
    }

    /// What the registers that step `k` uses hold in lane `lane` of `wave`, whose AGPRs start at row
    /// `agprs`.
    pub fn holds(&self, k: usize, wave: &Wave<W>, agprs: usize, lane: u32) -> Vec<(Cell, u32)> {
        let value = |cell| match wave::place(cell, agprs) {
            Place::Scalar(cell) => wave.scalars[cell as usize],
            Place::Row(row) => wave.vectors[row as usize][lane as usize],
            _ => 0,
        };
        let cells = order::cells(&self.uses[k][0]);
        cells.map(|cell| (cell, value(cell))).collect()
    }

    /// The first step of the instruction at `address`; the last of all, which is none, if there is
    /// no instruction.
    pub fn step_at(&self, address: u64) -> usize {
        let k = self.at.partition_point(|x| *x < address);
        match self.at.get(k) {
            Some(at) if *at == address => k,
            _ => self.steps.len() - 1,
        }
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

impl<const W: usize> Bind<'_, W>
where
    Wave<W>: Size<Run = Run<W>>,
{
    /// Notes what the checks ask of the steps from `k` on, which are those of `d`.
    fn check(&mut self, k: usize, d: &Decoded) {
        let mut all = [Registers::default(); 2];
        for i in &d.insts {
            for (o, slot) in i.args.iter().zip(i.op.slots) {
                let Arg::Named(cell, n) = o.arg else { continue };
                let loaded = i.op.counter.is_some() && slot.role != Role::R;
                for cell in (cell..cell + n).filter(|_| cell != NULL) {
                    let bit = 1 << (cell % 64);
                    if loaded {
                        all[1][cell as usize / 64] |= bit;
                    }
                    if !loaded || slot.role == Role::RW {
                        all[0][cell as usize / 64] |= bit;
                    }
                }
            }
            for cell in i.op.reads.iter().chain(i.op.writes).cloned().flatten() {
                all[0][cell as usize / 64] |= 1 << (cell % 64);
            }
        }
        let [uses, loads] = all;
        for n in k..self.to.steps.len() {
            let step = &self.to.steps[n];
            let mut kind = self.kind(step, d.insts[0].op, &d.insts[0]);
            let access = |step: &Do<W>| matches!(step, Do::Access(..));
            kind.rides = access(step) && self.to.steps[k..n].iter().any(access);
            self.to.kinds.push(kind);
            let uses = if n == k { uses } else { Registers::default() };
            let around = matches!(step, Do::Whole(_) | Do::Restore);
            let loads = if around { Registers::default() } else { loads };
            self.to.uses.push([uses, loads]);
        }
    }

    fn kind(&self, step: &Do<W>, op: &Op, i: &Inst) -> Kind {
        let bit = |c: Option<usize>| c.map_or(0, |c| 1 << c);
        let scopes = &self.to.target.scopes;
        let (mut code, mut shift) = (0, 0);
        for (field, width) in scopes.fields {
            code |= i.bits(field).unwrap_or(0) << shift;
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
        let reach = match load && store {
            true => scopes.atomic,
            false => scopes.plain,
        };
        Kind {
            load,
            store,
            rides: false,
            scalar: op.unit == Unit::Smem,
            in_order: matches!(op.unit, Unit::Vmem | Unit::Ds)
                && (self.to.target.loads_in_order || op.is(Flag::Partial)),
            unordered: op.is(Flag::Unordered),
            counters: bit(op.counter) | bit(op.also),
            bytes: op.bytes,
            scope: reach[code as usize & 3],
        }
    }

    /// Whether what is in every register that `i` names is known.
    fn registers(&self, i: &Inst) -> Result<(), String> {
        for o in &i.args {
            let Arg::Named(cell, n @ 1..) = o.arg else {
                continue;
            };
            let named = |c: Cell| {
                let mut all = self.to.target.registers.iter();
                all.any(|(name, first, _)| *first == c && !["vccz", "execz"].contains(name))
            };
            let aperture = APERTURES.iter().any(|(first, _)| *first == cell);
            let plain = |c: Cell| c < VCC + 2 || (File::V.base()..VIRTUAL).contains(&c);
            let known = match aperture {
                true => matches!(i.op.unit, Unit::Salu | Unit::Valu),
                false => (cell..cell + n).all(|c| plain(c) || named(c)),
            };
            if !known {
                let name = self.to.target.register_name(cell, n);
                return Err(format!("nobody says what `{name}` holds there"));
            }
        }
        Ok(())
    }

    fn bind(&mut self, d: &Decoded, at: usize) -> Result<(), String> {
        d.insts.iter().try_for_each(|i| self.registers(i))?;
        let [i] = &d.insts[..] else {
            return self.pair(&d.insts);
        };
        let op = i.op;
        if op.is(Flag::End) {
            self.to.steps.push(Do::End);
        } else if op.is(Flag::Wait) {
            let most = self.to.target.leaves(i);
            let most = most.map(|n| n.map_or(u8::MAX, |n| n as u8));
            // (Exports, images and rays count on others, and no instruction of theirs is known.)
            self.to.steps.push(match most {
                [u8::MAX, u8::MAX, u8::MAX, u8::MAX] => Do::Nothing,
                _ => Do::Land(most),
            });
        } else if let (true, true, Some(to)) = (op.is(Flag::Branch), op.is(Flag::Always), d.to) {
            self.to.steps.push(Do::Go(None, to));
        } else {
            let row = find(self.to.target.name, op);
            let row = row.ok_or("it has no row in `tables/semantics/`")?;
            match (&row.sem, op.reads) {
                (Sem::Compute(f), _) => self.compute(i, f)?,
                (Sem::Go(when), [Range { start, .. }]) => {
                    let to = d.to.ok_or("where does it go?")?;
                    self.to.steps.push(Do::Go(Some((*when, *start as u8)), to));
                }
                (Sem::Far, _) => {
                    let args = || i.args.iter().zip(op.slots);
                    let cell = |role: Role| {
                        args().find_map(|(o, s)| match o.arg {
                            Arg::Named(cell, _) if s.role == role => Some(cell as u8),
                            _ => None,
                        })
                    };
                    let next = self.base + (at + d.size) as u64;
                    let keep = cell(Role::W).map(|cell| (cell, next));
                    match (cell(Role::R), keep, d.to) {
                        (Some(from), keep, _) => self.to.steps.push(Do::Jump(from, keep)),
                        (None, Some((cell, next)), to) => {
                            self.to.steps.push(Do::Pc(cell, next));
                            self.to.steps.extend(to.map(|to| Do::Go(None, to)));
                        }
                        _ => return Err("where does it go?".into()),
                    }
                }
                (Sem::Cache(cache), _) => self.to.steps.push(Do::Cache(*cache)),
                (Sem::Barrier([signals, waits]), _) => {
                    let whole = |o: &crate::ir::Operand| matches!(o.arg, Arg::Int(-1 | 0xFFFF));
                    if !i.args.iter().all(whole) {
                        return Err("only the workgroup's barrier is modelled".into());
                    }
                    self.to.steps.extend(signals.then_some(Do::Signal));
                    self.to.steps.extend(waits.then_some(Do::Pass));
                }
                (Sem::Nothing, _) => self.to.steps.push(Do::Nothing),
                (Sem::Copy | Sem::Load(_) | Sem::Store(_) | Sem::Atomic(_), _) => {
                    self.memory(i, &row.sem)?
                }
                _ => return Err("its row does not fit it".into()),
            }
        }
        Ok(())
    }

    /// Binds an instruction that computes, in whatever form.
    fn compute(&mut self, i: &Inst, f: &Compute) -> Result<(), String> {
        let mut step = wave::step(self.to.target, &forms::plain(i, f.fields), f, self.agprs)?;
        if self.indexes {
            step = step.indexed();
        }
        match forms::form(i, &mut step, self.rows)? {
            None => self.to.steps.push(Do::Compute(step)),
            Some(Form::Lanes(lanes)) => {
                self.to.steps.extend([Do::Lanes(lanes), Do::Compute(step)]);
                if !i.op.writes.iter().any(|cells| cells.start == EXEC) {
                    self.to.steps.push(Do::Restore);
                }
            }
            Some(Form::Parts(parts, put)) => {
                self.to.steps.extend(parts.into_iter().map(Do::Part));
                self.to.steps.push(Do::Compute(step));
                self.to.steps.extend(put.map(Do::Put));
            }
        }
        Ok(())
    }

    /// Binds two instructions of which both read before either writes: the first one's result goes
    /// where it belongs once the second one ran.
    fn pair(&mut self, insts: &[Inst]) -> Result<(), String> {
        let first = self.to.steps.len();
        for i in insts {
            let row =
                find(self.to.target.name, i.op).ok_or("it has no row in `tables/semantics/`")?;
            let Sem::Compute(f) = &row.sem else {
                return Err("its row does not fit it".into());
            };
            self.compute(i, f)?;
        }
        if let Do::Compute(step) = &mut self.to.steps[first] {
            let put = forms::later(step, self.rows).ok_or("its result is no vector register")?;
            self.to.steps.push(Do::Put(put));
        }
        Ok(())
    }

    /// Binds an instruction that reaches memory.
    fn memory(&mut self, i: &Inst, sem: &'static Sem) -> Result<(), String> {
        let op = i.op;
        let known = "offset offset0 offset1 offen idxen lds scope th sc0 sc1 nt glc";
        let known: Vec<&str> = known.split(' ').collect();
        if let Some(x) = i.fields.iter().find(|x| !known.contains(&x.0.as_str())) {
            return Err(format!("its field `{}` is not modelled", x.0));
        }
        let mut address = Address {
            offset: i.field("offset"),
            ..Address::default()
        };
        let place = |k: usize| match i.args[k].arg {
            Arg::Named(_, 0) | Arg::Named(NULL, _) => None,
            Arg::Named(cell, _) => Some(wave::place(cell, self.agprs)),
            _ => None,
        };
        let row = |k: usize| match place(k) {
            Some(Place::Row(row)) => Ok(row),
            _ => Err(format!("its operand {k} is no vector register")),
        };
        let scalar = |k: usize| match place(k) {
            Some(Place::Scalar(cell)) => Some(cell),
            _ => None,
        };
        if op.unit == Unit::Smem {
            let first = scalar(0);
            let (to, from) = match (sem, op.slots.len(), first) {
                (Sem::Copy | Sem::Load(_), 3, _) if op.is(Flag::Load) => (first, None),
                (Sem::Copy, 3, Some(cell)) if op.is(Flag::Store) => (None, Some((None, cell))),
                (Sem::Atomic(f), 3, Some(cell)) => (
                    first.filter(|_| i.bits("glc") == Some(1)),
                    Some((Some(f), cell)),
                ),
                _ => return Err("its operands are not modelled".into()),
            };
            if let Arg::Int(n) = i.args[2].arg {
                address.offset += n;
            }
            let table = op.slots[1].bits == 128;
            address.scalar = scalar(1).filter(|_| !table).map(|cell| (cell, true));
            self.to.steps.push(Do::Scalar(Scalar {
                address,
                more: scalar(2),
                descriptor: scalar(1).filter(|_| table),
                to,
                from,
                bytes: op.bytes as u8,
                signed: matches!(sem, Sem::Load(_)),
            }));
            return Ok(());
        }
        let slots = || op.slots.iter().enumerate();
        let result = slots().find(|(_, s)| s.role != Role::R).map(|(k, _)| k);
        let reads = || slots().filter(|(_, s)| s.role != Role::W);
        let wide = reads().find(|(_, s)| s.by != By::Nothing);
        let (at, _) = wide.or(reads().next()).ok_or("it has no address")?;
        let reads = reads().map(|(k, _)| k).filter(|k| *k != at);
        let mut descriptor = None;
        let (space, data): (Space, Vec<usize>) = match (op.unit, op.slots[at].by) {
            (Unit::Vmem, By::Base(base)) => {
                address.scalar = scalar(base).map(|cell| (cell, true));
                address.row = Some((row(at)?, address.scalar.is_none()));
                (Space::Global, reads.filter(|k| *k != base).collect())
            }
            (Unit::Vmem, By::Fields(..)) => {
                let [index, offset] = ["idxen", "offen"].map(|f| i.bits(f) == Some(1));
                let first = if index || offset { row(at)? } else { 0 };
                address.row = offset.then_some((first + u16::from(index), false));
                let (table, base) = (at + 1, at + 2);
                address.scalar = scalar(base).map(|cell| (cell, false));
                if let Arg::Int(n) = i.args[base].arg {
                    address.offset += n;
                }
                descriptor = Some(Descriptor {
                    cell: scalar(table).ok_or("its descriptor is no register")?,
                    index: index.then_some(first),
                });
                let data = reads.filter(|k| ![table, base].contains(k));
                (Space::Global, data.collect())
            }
            (Unit::Ds, _) => {
                address.row = Some((row(at)?, false));
                (Space::Lds, reads.collect())
            }
            (Unit::Vmem, _) if op.also.is_some() => {
                address.row = Some((row(at)?, true));
                (Space::Flat, reads.collect())
            }
            (Unit::Vmem, _) if op.is(Flag::Flat) => {
                let from: Vec<usize> = reads.collect();
                let (base, data) = from.split_last().ok_or("it has no base")?;
                address.scalar = scalar(*base).map(|cell| (cell, false));
                address.row = place(at)
                    .is_some()
                    .then(|| row(at))
                    .transpose()?
                    .map(|r| (r, false));
                (Space::Scratch, data.to_vec())
            }
            _ => return Err("the way its address is made is not modelled".into()),
        };
        let mut twin = None;
        if op.modifiers().iter().any(|f| f.name == "offset1") {
            let each = i64::from(op.bytes) * if op.is(Flag::Stride64) { 64 } else { 1 };
            let [first, second] = ["offset0", "offset1"].map(|name| i.field(name) * each);
            address.offset += first;
            let does = match (&data[..], result) {
                ([], Some(to)) => Does::Load(row(to)? + op.bytes.div_ceil(4) as u16),
                ([_, from], None) => Does::Store(row(*from)?),
                ([_, from], Some(to)) => {
                    let Sem::Atomic(f) = sem else {
                        return Err("its operands are not modelled".into());
                    };
                    let to = row(to)? + op.bytes.div_ceil(4) as u16;
                    Does::Atomic(f, [row(*from)?; 2], Some(to))
                }
                _ => return Err("its operands are not modelled".into()),
            };
            twin = Some((second - first, does));
        }
        let lds = op.unit == Unit::Vmem && op.is(Flag::Lds);
        // What is smaller than a dword passes through a row of its own.
        let through = self.rows as u16;
        let mut makes = None;
        let does = match (sem, &data[..], result) {
            (Sem::Copy, [], Some(to)) => Does::Load(row(to)?),
            // Into LDS, by way of rows of its own.
            (Sem::Copy, [], None) if lds => Does::Load(through),
            (Sem::Load(f), [], None) if lds => {
                makes = Some(Box::new(wave::between(f, &[through], through)));
                Does::Load(through)
            }
            (Sem::Copy, [from, ..], None) => Does::Store(row(*from)?),
            (Sem::Load(f), [], Some(to)) => {
                let to = row(to)?;
                let from = if op.bytes < 4 { through } else { to };
                makes = Some(Box::new(wave::between(
                    f,
                    &[from, to][..f.takes.len().max(1)],
                    to,
                )));
                Does::Load(from)
            }
            (Sem::Store(f), [from], None) => {
                makes = Some(Box::new(wave::between(f, &[row(*from)?], through)));
                Does::Store(through)
            }
            (Sem::Atomic(f), [from, ..], to) if op.bytes >= 4 => {
                let from = row(*from)?;
                let other = match data.get(1) {
                    Some(k) => row(*k)?,
                    None => from + op.bytes.div_ceil(4) as u16,
                };
                Does::Atomic(f, [from, other], to.map(row).transpose()?)
            }
            _ => return Err("its operands are not modelled".into()),
        };
        let access = Access {
            space,
            address,
            descriptor,
            does,
            twin,
            bytes: op.bytes,
        };
        if !lds {
            let exec = makes.as_ref().map_or(Exec::Lanes, |step| step.compute.exec);
            let own = exec != Exec::Lanes;
            self.to.steps.extend(own.then_some(Do::Whole(exec)));
            self.to.steps.push(Do::Access(access, makes));
            self.to.steps.extend(own.then_some(Do::Restore));
            return Ok(());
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
                offset: i.field("offset"),
            },
            descriptor: None,
            does: Does::Store(through),
            twin: None,
            bytes: op.bytes.max(4),
        };
        self.to.steps.extend([
            Do::Clip(to),
            Do::Access(access, makes),
            Do::Access(to, None),
            Do::Restore,
        ]);
        Ok(())
    }
}

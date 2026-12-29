//! A kernel's code, bound: each instruction as the steps a wave takes.

use std::collections::BTreeMap;
use std::ops::Range;

use super::access::{Access, Address, Does, Scalar, Space};
use super::order::{Kind, Registers};
use super::semantics::{find, Cache, Sem};
use super::wave::{self, Place, Run, Size, Step, Wave};
use crate::decode::Decoded;
use crate::ir::{Arg, Inst, NULL};
use crate::table::{By, Flag, Op, Reach, Role, Target, Unit, COUNTERS};

/// A condition on the two scalars from a cell on.
pub type When = (fn(u64) -> bool, u8);

/// What a wave does, one after another.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // most are the largest
pub enum Do<const W: usize> {
    /// Computes.
    Compute(Step<W>),
    /// Reaches memory with every lane.
    Access(Access, Option<Box<Step<W>>>),
    /// Loads scalars.
    Scalar(Scalar),
    /// Works on the caches.
    Cache(Cache),
    /// Goes to a step, always or where the condition holds.
    Go(Option<When>, usize),
    /// Waits until at most so many are in flight, by counter.
    Land([u8; COUNTERS]),
    /// Signals the workgroup's barrier.
    Signal,
    /// Waits for it.
    Pass,
    /// Takes time.
    Nothing,
    /// Ends the wave.
    End,
    /// Is not known: why.
    Unknown(String),
}

/// A kernel bound for waves of `W` lanes.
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
    /// Of each step, the address of its instruction in the code.
    pub at: Vec<u32>,
    /// Rows of its waves: VGPRs, then AGPRs.
    pub rows: usize,
    /// The row of the first AGPR.
    pub agprs: usize,
    /// Whether it may add to the numbers of vector registers.
    pub indexes: bool,
}

impl<const W: usize> Program<W>
where
    Wave<W>: Size<Run = Run<W>>,
{
    /// Binds `code`. `rows` are the VGPRs and the AGPRs.
    pub fn new(
        target: &'static Target,
        code: &BTreeMap<usize, Decoded>,
        rows: [usize; 2],
    ) -> Program<W> {
        let mut p = Program {
            target,
            steps: Vec::new(),
            kinds: Vec::new(),
            uses: Vec::new(),
            at: Vec::new(),
            rows: rows[0] + rows[1],
            agprs: rows[0],
            indexes: code
                .values()
                .any(|d| d.insts[0].op.base == "s_set_gpr_idx_on"),
        };
        let mut first = BTreeMap::new();
        for (&at, d) in code {
            let k = p.steps.len();
            first.insert(at, k);
            p.bind(d)
                .unwrap_or_else(|why| p.steps.push(Do::Unknown(why)));
            p.at.resize(p.steps.len(), at as u32);
            p.check(k, d);
        }
        // A branch was given the address it goes to.
        let nowhere = p.steps.len();
        for step in &mut p.steps {
            if let Do::Go(_, to) = step {
                *to = first.get(to).copied().unwrap_or(nowhere);
            }
        }
        p.steps.push(Do::Unknown("there is no instruction".into()));
        p.at.push(u32::MAX);
        p.kinds.push(Kind::default());
        p.uses.push([Registers::default(); 2]);
        p
    }

    /// The step at the code's address `at`.
    pub fn step_at(&self, at: usize) -> usize {
        self.at.partition_point(|x| (*x as usize) < at)
    }

    /// Whether workgroups may tell each other something: an atomic or a scope reaches past one.
    pub fn talks(&self) -> bool {
        let far = |k: &Kind| k.scope >= Reach::Agent || k.load && k.store;
        let array = |step: &Do<W>| match step {
            Do::Access(access, _) => access.space == Space::Global,
            _ => false,
        };
        self.steps
            .iter()
            .zip(&self.kinds)
            .any(|(s, k)| array(s) && far(k))
    }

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
        for (n, step) in self.steps[k..].iter().enumerate() {
            let kind = self.kind(step, d.insts[0].op, &d.insts[0]);
            self.kinds.push(kind);
            let uses = if n == 0 { uses } else { Registers::default() };
            self.uses.push([uses, loads]);
        }
    }

    fn kind(&self, step: &Do<W>, op: &Op, i: &Inst) -> Kind {
        let bit = |c: Option<usize>| c.map_or(0, |c| 1 << c);
        let scopes = &self.target.scopes;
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
            Do::Scalar(_) => (true, false),
            _ => (false, false),
        };
        let reach = match load && store {
            true => scopes.atomic,
            false => scopes.plain,
        };
        Kind {
            load,
            store,
            scalar: op.unit == Unit::Smem,
            in_order: op.unit == Unit::Vmem && (self.target.loads_in_order || op.is(Flag::Partial)),
            unordered: op.is(Flag::Unordered),
            counters: bit(op.counter) | bit(op.also),
            bytes: op.bytes,
            scope: reach[code as usize & 3],
        }
    }

    fn bind(&mut self, d: &Decoded) -> Result<(), String> {
        let [i] = &d.insts[..] else {
            return Err("a pair is not modelled".into());
        };
        let op = i.op;
        if op.is(Flag::End) {
            self.steps.push(Do::End);
        } else if op.is(Flag::Wait) {
            let most = self.target.leaves(i);
            if most == [None; COUNTERS] {
                return Err("which counters does it wait for?".into());
            }
            let most = most.map(|n| n.map_or(u8::MAX, |n| n as u8));
            self.steps.push(Do::Land(most));
        } else if op.is(Flag::Branch) && op.is(Flag::Always) {
            self.steps
                .push(Do::Go(None, d.to.ok_or("where does it go?")?));
        } else {
            let row = find(self.target.name, op);
            let row = row.ok_or("it has no row in `tables/semantics.rs`")?;
            match (&row.sem, op.reads) {
                (Sem::Compute(f), _) => {
                    let step = wave::step(self.target, i, f, self.agprs)?;
                    let step = if self.indexes { step.indexed() } else { step };
                    self.steps.push(Do::Compute(step));
                }
                (Sem::Go(when), [Range { start, .. }]) => {
                    let to = d.to.ok_or("where does it go?")?;
                    self.steps.push(Do::Go(Some((*when, *start as u8)), to));
                }
                (Sem::Cache(cache), _) => self.steps.push(Do::Cache(*cache)),
                (Sem::Barrier([signals, waits]), _) => {
                    let whole = |o: &crate::ir::Operand| matches!(o.arg, Arg::Int(-1 | 0xFFFF));
                    if !i.args.iter().all(whole) {
                        return Err("only the workgroup's barrier is modelled".into());
                    }
                    self.steps.extend(signals.then_some(Do::Signal));
                    self.steps.extend(waits.then_some(Do::Pass));
                }
                (Sem::Nothing, _) => self.steps.push(Do::Nothing),
                (Sem::Copy | Sem::Load(_) | Sem::Store(_) | Sem::Atomic(_), _) => {
                    self.memory(i, &row.sem)?
                }
                _ => return Err("its row does not fit it".into()),
            }
        }
        Ok(())
    }

    /// Binds an instruction that reaches memory.
    fn memory(&mut self, i: &Inst, sem: &'static Sem) -> Result<(), String> {
        let op = i.op;
        let known = [
            "offset", "offset0", "offset1", "scope", "th", "sc0", "sc1", "nt",
        ];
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
            if op.slots.len() != 3 || op.slots[1].bits != 64 {
                return Err("the way its address is made is not modelled".into());
            }
            address.scalar = scalar(1).map(|cell| (cell, true));
            address.offset += match i.args[2].arg {
                Arg::Int(n) => n,
                _ if place(2).is_none() => 0,
                _ => return Err("an offset in a register is not modelled".into()),
            };
            let (to, dwords) = (scalar(0), (op.bytes / 4) as u8);
            self.steps.push(Do::Scalar(Scalar {
                address,
                to,
                dwords,
            }));
            return Ok(());
        }
        let slots = || op.slots.iter().enumerate();
        let result = slots().find(|(_, s)| s.role != Role::R).map(|(k, _)| k);
        let mut reads = slots().filter(|(_, s)| s.role != Role::W).map(|(k, _)| k);
        let at = reads.next().ok_or("it has no address")?;
        let (space, data): (Space, Vec<usize>) = match (op.unit, op.slots[at].by) {
            (Unit::Vmem, By::Base(base)) => {
                address.scalar = scalar(base).map(|cell| (cell, true));
                address.row = Some((row(at)?, address.scalar.is_none()));
                (Space::Global, reads.filter(|k| *k != base).collect())
            }
            (Unit::Ds, _) => {
                address.row = Some((row(at)?, false));
                (Space::Lds, reads.collect())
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
                _ => return Err("its operands are not modelled".into()),
            };
            twin = Some((second - first, does));
        }
        // What is smaller than a dword passes through a row of its own.
        let through = self.rows as u16;
        let mut makes = None;
        let does = match (sem, &data[..], result) {
            (Sem::Copy, [], Some(to)) => Does::Load(row(to)?),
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
            (Sem::Atomic(f), [from, ..], to) => {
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
            does,
            twin,
            bytes: op.bytes,
        };
        self.steps.push(Do::Access(access, makes));
        Ok(())
    }
}

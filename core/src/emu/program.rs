//! A kernel's code, bound: each instruction as the steps a wave takes.

use std::collections::BTreeMap;

use super::access::{Access, Address, Does, Scalar, Space};
use super::semantics::{find, Sem};
use super::wave::{self, Place, Run, Size, Step, Wave};
use crate::decode::{self, Decoded};
use crate::ir::{Arg, Inst, NULL};
use crate::table::{By, Flag, Role, Target, Unit};

/// A condition on the two scalars from a cell on.
pub type When = (fn(u64) -> bool, u8);

/// What a wave does, one after another.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // most are the largest
pub enum Do<const W: usize> {
    /// Computes.
    Compute(Step<W>),
    /// Reaches memory with every lane.
    Access(Access),
    /// Loads scalars.
    Scalar(Scalar),
    /// Goes to a step, always or where the condition holds.
    Go(Option<When>, usize),
    /// Waits until at most so many are in flight, by counter.
    Wait([u8; COUNTERS]),
    /// Takes time.
    Nothing,
    /// Ends the wave.
    End,
    /// Is not known: why.
    Unknown(String),
}

/// Counters a target has at most.
pub const COUNTERS: usize = 4;
/// A wait that a counter's ops need not heed.
pub const ANY: u8 = u8::MAX;

/// A kernel bound for waves of `W` lanes.
#[derive(Debug)]
pub struct Program<const W: usize> {
    /// Its target.
    pub target: &'static Target,
    /// Every step.
    pub steps: Vec<Do<W>>,
    /// Per step, the address of its instruction in the code; that of the first step comes first.
    pub at: Vec<u32>,
    /// Its instructions, by address.
    pub code: BTreeMap<usize, Decoded>,
    /// Rows of its waves: VGPRs, then AGPRs.
    pub rows: usize,
    /// The row of the first AGPR.
    pub agprs: usize,
}

impl<const W: usize> Program<W>
where
    Wave<W>: Size<Run = Run<W>>,
{
    /// Binds what is reached from `entry` in `code`. `rows` are the VGPRs and the AGPRs.
    pub fn new(target: &'static Target, code: &[u8], entry: usize, rows: [usize; 2]) -> Program<W> {
        let code = decode::program(target, code, std::iter::once(entry..code.len()));
        let mut p = Program {
            target,
            steps: Vec::new(),
            at: Vec::new(),
            code: BTreeMap::new(),
            rows: rows[0] + rows[1],
            agprs: rows[0],
        };
        let mut first = BTreeMap::new();
        for (&at, d) in &code {
            first.insert(at, p.steps.len());
            p.bind(d)
                .unwrap_or_else(|why| p.steps.push(Do::Unknown(why)));
            p.at.resize(p.steps.len(), at as u32);
        }
        // A branch was given the address it goes to.
        let nowhere = p.steps.len();
        for step in &mut p.steps {
            if let Do::Go(_, to) = step {
                *to = first.get(to).copied().unwrap_or(nowhere);
            }
        }
        p.steps.push(Do::Unknown("no instruction".into()));
        p.at.push(u32::MAX);
        p.code = code;
        p
    }

    /// The step at the code's address `at`.
    pub fn step_at(&self, at: usize) -> usize {
        self.at.partition_point(|x| (*x as usize) < at)
    }

    fn bind(&mut self, d: &Decoded) -> Result<(), String> {
        let [i] = &d.insts[..] else {
            return Err("a pair".into());
        };
        let op = i.op;
        let sem = find(self.target.name, op).map(|row| &row.sem);
        let row = || sem.ok_or_else(|| "no row in `tables/semantics.rs`".to_owned());
        if op.is(Flag::End) {
            self.steps.push(Do::End);
        } else if op.is(Flag::Branch) {
            let to = d.to.ok_or("where it goes")?;
            let when = match (op.reads.first(), op.is(Flag::Always)) {
                (_, true) => None,
                (Some(cells), _) => match row()? {
                    Sem::Go(when) => Some((*when, cells.start as u8)),
                    _ => return Err("its row".into()),
                },
                _ => return Err("its condition".into()),
            };
            self.steps.push(Do::Go(when, to));
        } else if op.is(Flag::Wait) {
            self.steps.push(Do::Wait(self.limits(i)));
        } else if op.is(Flag::Load) || op.is(Flag::Store) || op.is(Flag::Atomic) {
            self.memory(i, row()?)?;
        } else {
            match row()? {
                Sem::Nothing => self.steps.push(Do::Nothing),
                Sem::Compute(f) => {
                    let step = wave::step(self.target, i, f, self.agprs)?;
                    self.steps.push(Do::Compute(step));
                }
                _ => return Err("its row".into()),
            }
        }
        Ok(())
    }

    /// What a wait instruction leaves in flight.
    fn limits(&self, i: &Inst) -> [u8; COUNTERS] {
        let mut limits = [ANY; COUNTERS];
        let number = i.args.first().and_then(|o| match o.arg {
            Arg::Int(n) => Some(n),
            _ => None,
        });
        for (limit, c) in limits.iter_mut().zip(self.target.counters) {
            let given = |name| i.fields.iter().any(|x| x.0 == name).then(|| i.field(name));
            let n = c.field.map_or(number, given);
            if let Some(n) = n.filter(|_| c.wait == i.op.name) {
                *limit = n as u8;
            }
        }
        limits
    }

    /// Binds an instruction that reaches memory.
    fn memory(&mut self, i: &Inst, sem: &'static Sem) -> Result<(), String> {
        let op = i.op;
        let known = ["offset", "scope", "th", "sc0", "sc1", "nt"];
        if let Some(x) = i.fields.iter().find(|x| !known.contains(&x.0.as_str())) {
            return Err(format!("its field `{}`", x.0));
        }
        let place = |k: usize| match i.args[k].arg {
            Arg::Named(_, 0) | Arg::Named(NULL, _) => None,
            Arg::Named(cell, _) => Some(wave::place(cell, self.agprs)),
            _ => None,
        };
        let row = |k: usize| match place(k) {
            Some(Place::Row(row)) => Ok(row),
            _ => Err(format!("its operand {k}")),
        };
        let mut address = Address {
            offset: i.field("offset"),
            ..Address::default()
        };
        if op.unit == Unit::Smem {
            let [to, base, offset] = &i.args[..] else {
                return Err("its operands".into());
            };
            let Arg::Named(base, 2) = base.arg else {
                return Err("its base".into());
            };
            match offset.arg {
                Arg::Int(n) => address.offset += n,
                Arg::Named(_, 0) | Arg::Named(NULL, _) => {}
                _ => return Err("its offset".into()),
            }
            address.scalar = Some((base as u8, true));
            let to = match to.arg {
                Arg::Named(NULL, _) => None,
                Arg::Named(cell, _) => Some(cell as u8),
                _ => return Err("its result".into()),
            };
            let dwords = (op.bytes / 4) as u8;
            self.steps.push(Do::Scalar(Scalar {
                address,
                to,
                dwords,
            }));
            return Ok(());
        }
        let space = Space::of(op);
        let slots = || op.slots.iter().enumerate();
        let result = slots().find(|(_, s)| s.role != Role::R).map(|(k, _)| k);
        let mut reads = slots().filter(|(_, s)| s.role != Role::W).map(|(k, _)| k);
        let at = reads.next().ok_or("its address")?;
        let data: Vec<usize> = match (space, op.slots[at].by) {
            (Space::Global, By::Base(base)) => {
                let wide = place(base).is_none();
                if let Some(Place::Scalar(cell)) = place(base) {
                    address.scalar = Some((cell, true));
                }
                address.row = Some((row(at)?, wide));
                reads.filter(|k| *k != base).collect()
            }
            (Space::Lds, _) => {
                address.row = Some((row(at)?, false));
                reads.collect()
            }
            _ => return Err("the way its address is made".into()),
        };
        let mut access = |does, bytes| {
            self.steps.push(Do::Access(Access {
                space,
                address,
                does,
                bytes,
            }))
        };
        match (sem, &data[..], result) {
            (Sem::Copy, [], Some(to)) => access(Does::Load(row(to)?), op.bytes),
            (Sem::Copy, [from], None) => access(Does::Store(row(*from)?), op.bytes),
            (Sem::Atomic(f), [from], to) => {
                let old = to.map(row).transpose()?;
                access(Does::Atomic(f, row(*from)?, old), op.bytes);
            }
            _ => return Err("its operands".into()),
        }
        Ok(())
    }
}

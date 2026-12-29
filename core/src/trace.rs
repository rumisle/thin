//! Where the clocks of a kernel's waves went, by a thread trace of them.
//!
//! A trace says when each wave issued something, not what. So a wave is followed through the
//! listing: each token is its next instruction, and a branch's says whether it was taken. The
//! clocks since the one before are the instruction's: so long it could not issue. Those of a wait
//! are of the load, or the store, that it waited for.

use std::collections::{BTreeMap, HashMap};

use pyo3::prelude::*;

use crate::diag::{Diag, Kind, Loc};
use crate::emu::py::PyKernel;
use crate::ir::{Arg, Inst, What as Of};
use crate::listing::Listing;
use crate::print;
use crate::profile::{Profile, Token, What};
use crate::py::refused;
use crate::table::{Flag, COUNTERS};

/// What an instruction cost the traced waves.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cost {
    /// How often they issued it.
    pub times: u64,
    /// The clocks before it did.
    pub clocks: u64,
    /// Those of a wait, by the instruction it waited for.
    pub waits: BTreeMap<usize, u64>,
}

/// An instruction as a trace has it.
struct Step {
    /// Its item in the listing, and its address.
    item: usize,
    at: u32,
    /// It has no token.
    silent: bool,
    /// It is part of a barrier.
    barrier: bool,
    ends: bool,
    branch: bool,
    /// Where a branch goes.
    to: Option<usize>,
    /// How many operations it leaves in flight, by counter.
    leaves: [Option<u32>; COUNTERS],
    /// The counters it is on.
    on: [Option<usize>; 2],
}

/// A wave on its way.
struct Wave {
    next: usize,
    clock: u64,
    /// What it issued, by counter.
    issued: [Vec<usize>; COUNTERS],
    /// The steps it did, the clocks of each, and what it waited for.
    did: Vec<(usize, u64, Option<usize>)>,
}

/// What the traced waves cost.
#[derive(Debug, Default)]
pub struct Costs {
    /// How many there are from their start to their end.
    pub waves: u64,
    /// The clocks before their first instruction, and those after the last.
    pub around: [u64; 2],
    /// The cost of each instruction, by its item in the listing.
    pub each: BTreeMap<usize, Cost>,
}

/// Follows the waves of `traces` through `listing`; with each trace comes the number of its WGP.
pub fn follow(
    listing: &Listing,
    profile: &Profile,
    traces: &[(u32, &[u8])],
) -> Result<Costs, Diag> {
    let steps = steps(listing, profile);
    let mut costs = Costs {
        each: steps.iter().map(|s| (s.item, Cost::default())).collect(),
        ..Costs::default()
    };
    for (wgp, data) in traces {
        engine(&steps, profile, u64::from(*wgp), data, &mut costs)
            .map_err(|why| Diag::new(Kind::Launch, "profile", 0, format!("the trace {why}")))?;
    }
    Ok(costs)
}

/// Adds what the waves of one shader engine cost.
fn engine(
    steps: &[Step],
    profile: &Profile,
    wgp: u64,
    data: &[u8],
    costs: &mut Costs,
) -> Result<(), String> {
    let mut waves: BTreeMap<u64, Wave> = BTreeMap::new();
    let mut simd = 0;
    let (mut at, mut clock) = (0, 0);
    while at + 2 <= 2 * data.len() {
        let near = &data[at / 2..data.len().min(at / 2 + 9)];
        let bits = near.iter().rev().fold(0, |v, b| v << 8 | u128::from(*b));
        let bits = (bits >> (4 * (at % 2))) as u64;
        let token = profile.token(bits).ok_or("has a token of no known kind")?;
        at += token.nibbles as usize;
        if at > 2 * data.len() {
            break;
        }
        let part = |from: u32, width: u32| bits >> from & ((1 << width) - 1);
        let field = |from: u32, width: u32| part(token.at + from, width);
        clock += match token.what {
            // (A mark that has no time.)
            What::Mark if field(0, 2) == 1 => 0,
            What::Later(more) => part(token.delta.0, token.delta.1) + more,
            _ => part(token.delta.0, token.delta.1),
        };
        // (A trace has the starts and ends of other units' waves too: array, SIMD and WGP.)
        let here = field(0, 1) == 0 && field(1, 2) == simd && field(3, 4) == wgp;
        match token.what {
            What::Layout if field(0, 6) != profile.layout => {
                return Err(format!(
                    "has layout {}, not {}",
                    field(0, 6),
                    profile.layout
                ));
            }
            What::Layout => simd = field(6, 2),
            What::Start if here => {
                waves.insert(part(profile.slot, 5), Wave::new(clock));
            }
            What::End if here => {
                if let Some(mut wave) = waves.remove(&part(profile.slot, 5)) {
                    wave.issue(steps, clock, None, true)?;
                    costs.add(steps, wave);
                }
            }
            What::Issue | What::IssueOp => {
                let op = field(5, 8);
                let known = token.what == What::IssueOp;
                let elsewhere = known && profile.others.iter().any(|o| o.contains(&op));
                let jumps = known && [profile.jump, profile.no_jump].contains(&op);
                // (A wave that ran before the trace did is none of ours.)
                if let Some(wave) = waves.get_mut(&field(0, 5)).filter(|_| !elsewhere) {
                    wave.issue(steps, clock, jumps.then_some(op == profile.jump), false)?;
                }
            }
            What::IssueEach => {
                for (_, wave) in waves.range_mut(..16).filter(|w| field(*w.0 as u32, 1) == 1) {
                    wave.issue(steps, clock, None, false)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

impl Profile {
    /// The kind of the token that starts with `bits`.
    fn token(&self, bits: u64) -> Option<&Token> {
        let has = |t: &&Token| {
            let code = u64::from_str_radix(t.code, 2).expect("bits");
            bits & ((1 << t.code.len()) - 1) == code
        };
        self.tokens.iter().find(has)
    }
}

impl Wave {
    fn new(clock: u64) -> Wave {
        Wave {
            next: 0,
            clock,
            issued: Default::default(),
            did: Vec::new(),
        }
    }

    /// It issues what comes next: a branch, if it is known whether it was `taken`, or its end.
    fn issue(
        &mut self,
        steps: &[Step],
        clock: u64,
        taken: Option<bool>,
        ends: bool,
    ) -> Result<(), String> {
        let mut barrier = None;
        while let Some(step) = steps.get(self.next).filter(|s| s.silent) {
            self.did.push((self.next, 0, None));
            barrier = step.barrier.then_some(self.did.len() - 1).or(barrier);
            self.next += 1;
        }
        let Some(step) = steps.get(self.next) else {
            return Err("goes on after the kernel's last instruction".into());
        };
        if step.ends != ends || step.branch != taken.is_some() {
            return Err(format!("does not fit the kernel at {:#x}", step.at));
        }
        let left = step.leaves.iter().zip(&self.issued);
        let mut waited = left.filter_map(|(n, all)| all.iter().rev().nth((*n)? as usize));
        let waited = waited.next().copied();
        for counter in step.on.into_iter().flatten() {
            self.issued[counter].push(step.item);
        }
        let clocks = clock - std::mem::replace(&mut self.clock, clock);
        self.did.push((self.next, clocks, waited));
        // (A barrier has no token: the wave stood there until it issued this.)
        if let Some(n) = barrier {
            let last = self.did.len() - 1;
            self.did[n].1 = std::mem::take(&mut self.did[last].1);
        }
        self.next = match step.to.filter(|_| taken == Some(true)) {
            Some(to) => to,
            None => self.next + 1,
        };
        Ok(())
    }
}

impl Costs {
    fn add(&mut self, steps: &[Step], wave: Wave) {
        self.waves += 1;
        let (first, last) = (0, wave.did.len() - 1);
        for (k, (step, mut clocks, waited)) in wave.did.into_iter().enumerate() {
            for (at, n) in [first, last].into_iter().zip(&mut self.around) {
                *n += if k == at {
                    std::mem::take(&mut clocks)
                } else {
                    0
                };
            }
            let cost = self.each.entry(steps[step].item).or_default();
            cost.times += 1;
            cost.clocks += clocks;
            if let Some(item) = waited {
                *cost.waits.entry(item).or_default() += clocks;
            }
        }
    }
}

/// The instructions of `listing`, by address.
fn steps(listing: &Listing, profile: &Profile) -> Vec<Step> {
    let f = &listing.f;
    let mut insts: Vec<_> = f.insts().collect();
    // (Two of a pair issue as one.)
    insts.dedup_by_key(|(k, _)| listing.at[*k]);
    let labels = f.items.iter().zip(&listing.at);
    let labels = labels.filter_map(|(item, at)| match &item.what {
        Of::Label { name, .. } => {
            Some((name, insts.partition_point(|(k, _)| listing.at[*k] < *at)))
        }
        _ => None,
    });
    let labels: HashMap<_, _> = labels.collect();
    let step = |(item, i): &(usize, &Inst)| Step {
        item: *item,
        at: listing.at[*item],
        silent: profile.silent.contains(&i.op.name),
        barrier: i.op.is(Flag::Barrier),
        ends: i.op.is(Flag::End),
        branch: i.op.is(Flag::Branch),
        to: i.args.iter().find_map(|o| match &o.arg {
            Arg::Label(name) => labels.get(name).copied(),
            _ => None,
        }),
        leaves: f.target.leaves(i),
        on: [i.op.counter, i.op.also],
    };
    insts.iter().map(step).collect()
}

/// An instruction as Python has it: its place, its address, its text, how often the traced waves
/// issued it, the clocks before it, and of those of a wait the row of what it waited for.
type Row = (Loc, u32, String, u64, u64, Vec<(usize, u64)>);

/// Of the waves of `kernel` that `traces` have: how many they are, their clocks before the first
/// instruction and after the last, and a row for each instruction.
#[pyfunction]
pub fn costs(
    kernel: &PyKernel,
    traces: Vec<(u32, Vec<u8>)>,
) -> PyResult<(u64, [u64; 2], Vec<Row>)> {
    let listing = &*kernel.listing;
    let profile = listing.f.target.profile.expect("a target that is profiled");
    let traces: Vec<_> = traces.iter().map(|(wgp, data)| (*wgp, &**data)).collect();
    let costs = follow(listing, profile, &traces).map_err(|d| refused(vec![d]))?;
    let place = |item: &usize| costs.each.range(..item).count();
    let row = |(item, cost): (&usize, &Cost)| {
        let i = listing.f.inst(*item).expect("an instruction");
        let waits = cost.waits.iter().map(|(on, clocks)| (place(on), *clocks));
        let text = print::inst(&listing.f, i);
        let at = listing.at[*item];
        (i.loc, at, text, cost.times, cost.clocks, waits.collect())
    };
    let rows = costs.each.iter().map(row).collect();
    Ok((costs.waves, costs.around, rows))
}

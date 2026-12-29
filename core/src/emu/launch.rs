//! From a kernel in a code object, arrays and numbers to a run of it.

use std::collections::BTreeMap;

use super::entry::{Addresses, Given, Launch};
use super::memory::Memory;
use super::program::Program;
use super::report::{Found, Seen};
use super::run::{self, Outcome};
use super::semantics::{known, Known};
use super::wave::{Mode, Run, Size, Wave};
use crate::diag::Diag;
use crate::image::{Image, Kernel};
use crate::listing::Listing;

/// A launch as its caller says it.
#[derive(Clone)]
pub struct Call<'a> {
    /// Whose it is. The calls of a rank run one after another, and the ranks at once.
    pub rank: u32,
    /// The code object.
    pub image: &'a Image,
    /// The kernel.
    pub kernel: &'a Kernel,
    /// What stands where in its code.
    pub listing: &'a Listing,
    /// Its arguments, but for the hidden ones.
    pub args: &'a [Given],
    /// Workgroups, x first.
    pub groups: [u32; 3],
    /// Lanes of a workgroup, x first.
    pub lanes: [u32; 3],
    /// Bytes of LDS beside the kernel's own and its arguments'.
    pub lds: u32,
    /// The workgroups that run, in the order in which they start; all if it says nothing.
    pub only: Option<&'a [u64]>,
}

/// A run.
#[derive(Debug)]
pub struct Ran {
    /// What the machine says.
    pub outcome: Outcome,
    /// The same for who wrote the kernels, one of each cause.
    pub found: Vec<Found>,
    /// What each launch did.
    pub did: Vec<Did>,
}

/// What a launch did.
#[derive(Debug)]
pub struct Did {
    /// How often each instruction ran, by address.
    pub counts: Vec<(u32, u64)>,
    /// The instructions it ran that nobody compared with this chip and no manual gives, and what
    /// is taken for them.
    pub unverified: Vec<(&'static str, String)>,
}

/// Runs `calls`, a rank's after one another in the list, on the arrays of `memory`, or says why the chip
/// would not. See [`run::run`].
pub fn run(
    calls: &[Call],
    memory: Memory,
    threads: usize,
    seed: Option<u64>,
) -> Result<Ran, Vec<Diag>> {
    match calls[0].image.target.wave {
        32 => on::<32>(calls, memory, threads, seed),
        _ => on::<64>(calls, memory, threads, seed),
    }
}

fn on<const W: usize>(
    calls: &[Call],
    mut memory: Memory,
    threads: usize,
    seed: Option<u64>,
) -> Result<Ran, Vec<Diag>>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let target = calls[0].image.target;
    let mut program = Program::<W>::new(target);
    let mut launches = Vec::new();
    for (n, call) in calls.iter().enumerate() {
        let added = call.args.iter().map(|given| match given {
            Given::Lds { bytes } => *bytes,
            _ => 0,
        });
        let mut launch = Launch {
            target,
            kernel: call.kernel,
            groups: call.groups,
            lanes: call.lanes,
            lds: call.lds + added.sum::<u32>(),
            number: calls[..n].iter().filter(|x| x.rank == call.rank).count() as u64,
            at: Addresses::default(),
        };
        let found = launch.check();
        if !found.is_empty() {
            return Err(found);
        }
        // (The runtime allots the argument block in units of 16 bytes.)
        let size = call.kernel.kernarg.next_multiple_of(16);
        let guards: Vec<_> = launch.guards().collect();
        launch.at = Addresses {
            image: memory.own("the code object", call.image.at(0).len()),
            kernarg: memory.own("the argument block", size as usize),
            packet: memory.own("the dispatch packet", 64),
            guards: guards
                .into_iter()
                .map(|name| (name, memory.own(name, 0)))
                .collect(),
        };
        let block = launch.arguments(call.args).map_err(|d| vec![d])?;
        memory.write(launch.at.image, &call.image.at(launch.at.image));
        memory.write(launch.at.kernarg, &block);
        memory.write(launch.at.packet, &launch.packet());
        let code = call.image.program(call.kernel);
        let (at, rows) = (launch.at.image, launch.rows());
        program.add(&code, at, rows, call.image.ecc, Some(call.listing));
        launches.push((launch, block));
    }
    let queued = calls.iter().zip(&launches);
    let queued = queued.map(|(call, (launch, block))| run::Queued {
        rank: call.rank,
        entry: launch.entry(block),
        only: call.only,
    });
    let queued: Vec<_> = queued.collect();
    let outcome = run::run(&program, &queued, &memory, threads, seed);
    let first = |k: usize| match launches.get(k) {
        Some((launch, _)) => program.at.partition_point(|at| *at < launch.at.image),
        None => program.at.len(),
    };
    let did = calls.iter().zip(&launches).enumerate();
    let did = did.map(|(k, (call, (launch, _)))| {
        let mut counts: Vec<(u32, u64)> = Vec::new();
        let steps = (first(k)..first(k + 1)).filter(|k| outcome.counts[*k] > 0);
        for (at, n) in steps.map(|k| (program.at[k], outcome.counts[k])) {
            let at = (at - launch.at.image) as u32;
            match counts.last_mut() {
                // (An instruction may take several steps, and a branch go past the first.)
                Some(last) if last.0 == at => last.1 = last.1.max(n),
                _ => counts.push((at, n)),
            }
        }
        let ran = counts.iter().flat_map(|c| call.listing.insts(c.0));
        let mut unverified = BTreeMap::new();
        let mode = Mode(Mode::DEFAULT.0 ^ outcome.modes);
        for op in ran.filter_map(|k| Some(call.listing.f.inst(k)?.op)) {
            let why = match known(target.name, op, mode) {
                Some(Known::Copied(chip)) => format!("as {chip} does it"),
                Some(Known::Assumed(what)) => what.to_owned(),
                _ => continue,
            };
            unverified.insert(op.base, why);
        }
        Did {
            counts,
            unverified: unverified.into_iter().collect(),
        }
    });
    let did = did.collect();
    let seen = Seen {
        launches: &queued,
        listings: calls.iter().map(|call| call.listing).collect(),
        program: &program,
        memory: &memory,
    };
    Ok(Ran {
        found: seen.report(&outcome),
        outcome,
        did,
    })
}

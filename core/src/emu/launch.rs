//! From a kernel in a code object, arrays and numbers to a run of it.

use std::collections::BTreeMap;

use super::entry::{Addresses, Given, Launch};
use super::memory::{Array, Memory};
use super::program::{Do, Program};
use super::report::{Found, Seen, Shown};
use super::run::{self, Nth, Outcome};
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
    pub args: &'a [Given<'a>],
    /// Workgroups, x first.
    pub groups: [u32; 3],
    /// Lanes of a workgroup, x first.
    pub lanes: [u32; 3],
    /// Bytes of LDS beside the kernel's own and its arguments'.
    pub lds: u32,
    /// How many workgroups run: all, but for a look at some.
    pub count: u64,
    /// Which workgroup is the nth to start.
    pub nth: Nth<'a>,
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

/// Runs `calls`, a rank's after one another in the list, on the same arrays, or says why the chip
/// would not. See [`run::run`].
pub fn run(
    calls: &[Call],
    arrays: &[Array],
    threads: usize,
    seed: Option<u64>,
) -> Result<Ran, Vec<Diag>> {
    match calls[0].image.target.wave {
        32 => on::<32>(calls, arrays, threads, seed),
        _ => on::<64>(calls, arrays, threads, seed),
    }
}

fn on<const W: usize>(
    calls: &[Call],
    arrays: &[Array],
    threads: usize,
    seed: Option<u64>,
) -> Result<Ran, Vec<Diag>>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let mut memory = Memory::default();
    for (n, a) in arrays.iter().enumerate() {
        let name = match a.name {
            "" => format!("array {n}"),
            name => format!("`{name}`"),
        };
        memory.add(a, name);
    }
    let target = calls[0].image.target;
    let mut program = Program::<W>::new(target);
    let mut launches = Vec::new();
    for (n, call) in calls.iter().enumerate() {
        let added = call.args.iter().map(|given| match given {
            Given::Lds(n) => *n,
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
        let rows = [launch.split(), launch.vectors() - launch.split()].map(|n| n as usize);
        let first = program.steps.len();
        program.add(
            &call.image.program(call.kernel),
            launch.at.image,
            rows,
            Some(call.listing),
        );
        launches.push((launch, block, rows, first));
    }
    let entries: Vec<_> = launches
        .iter()
        .map(|(l, block, ..)| l.entry(block))
        .collect();
    let mut runs = Vec::new();
    let mut shown = Vec::new();
    for ((call, entry), (launch, _, rows, first)) in calls.iter().zip(&entries).zip(&launches) {
        let (chip, says) = (&target.chip, |name| call.kernel.says(name));
        let lds = says("group_segment_fixed_size") + launch.lds;
        runs.push(run::Launch {
            rank: call.rank,
            start: program.step_at(launch.at.image + launch.start() as u64),
            entry,
            groups: call.groups,
            waves: launch.waves(),
            rows: *rows,
            lds,
            scratch: says("private_segment_fixed_size"),
            one_unit: W == 32 && says("workgroup_processor_mode") == 0,
            resident: chip.cus * chip.holds(launch.waves(), launch.vectors(), lds).0.max(1),
            count: call.count,
            nth: call.nth,
        });
        shown.push(Shown {
            listing: call.listing,
            base: launch.at.image,
            first: *first as u32,
            rank: call.rank,
            number: launch.number,
            groups: call.groups,
            lds,
        });
    }
    let outcome = run::run(&program, &runs, &memory, threads, seed);
    let ends = launches
        .iter()
        .skip(1)
        .map(|l| l.3)
        .chain([program.steps.len()]);
    let did = calls.iter().zip(&launches).zip(ends);
    let did = did.map(|((call, (launch, _, _, first)), end)| {
        let mut counts: Vec<(u32, u64)> = Vec::new();
        let steps = program.at[*first..end]
            .iter()
            .zip(&outcome.counts[*first..end]);
        for ((at, n), step) in steps
            .zip(&program.steps[*first..end])
            .filter(|c| *c.0 .1 > 0)
        {
            if matches!(step, Do::Claim(_)) {
                continue;
            }
            let at = (at - launch.at.image) as u32;
            // (An instruction may take several steps.)
            if counts.last().is_none_or(|last| last.0 != at) {
                counts.push((at, *n));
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
        launches: shown,
        program: &program,
        memory: &memory,
    };
    Ok(Ran {
        found: seen.report(&outcome),
        outcome,
        did,
    })
}

//! From a kernel in a code object, arrays and numbers to a run of it.

use std::collections::BTreeMap;

use super::entry::{Addresses, Given, Launch};
use super::memory::{Memory, Words};
use super::program::Program;
use super::report::Seen;
use super::run::{self, Nth, Outcome};
use super::semantics::{known, Known};
use super::wave::{Run, Size, Wave};
use crate::diag::Diag;
use crate::image::{Image, Kernel};
use crate::listing::Listing;

/// An array of the caller's.
#[derive(Clone, Copy, Debug)]
pub struct Array<'a> {
    /// What messages call it, if it has a name.
    pub name: &'a str,
    /// Its made-up address: [`super::memory::place`] after the one before it.
    pub at: u64,
    /// The dwords it lies in.
    pub words: &'a Words,
    /// How far into them it starts, less than a dword.
    pub skew: usize,
    /// Its bytes.
    pub len: u64,
}

/// A launch as its caller says it.
#[derive(Clone)]
pub struct Call<'a> {
    /// The code object.
    pub image: &'a Image,
    /// The kernel.
    pub kernel: &'a Kernel,
    /// What stands where in its code.
    pub listing: &'a Listing,
    /// The arrays.
    pub arrays: &'a [Array<'a>],
    /// Its arguments, but for the hidden ones.
    pub args: &'a [Given<'a>],
    /// Workgroups, x first.
    pub groups: [u32; 3],
    /// Lanes of a workgroup, x first.
    pub lanes: [u32; 3],
    /// Threads to run on.
    pub threads: usize,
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
    /// The same for who wrote the kernel, one of each cause.
    pub found: Vec<Diag>,
    /// How often each instruction ran, by address.
    pub counts: Vec<(u32, u64)>,
    /// The instructions it ran that nobody compared with this chip and no manual gives, and what
    /// is taken for them.
    pub unverified: Vec<(&'static str, String)>,
}

impl Call<'_> {
    /// Runs it, or says why the chip would not.
    pub fn run(&self) -> Result<Ran, Vec<Diag>> {
        match self.image.target.wave {
            32 => self.on::<32>(),
            _ => self.on::<64>(),
        }
    }

    fn on<const W: usize>(&self) -> Result<Ran, Vec<Diag>>
    where
        Wave<W>: Size<Run = Run<W>>,
    {
        let kernel = self.kernel;
        let mut memory = Memory::default();
        for (n, a) in self.arrays.iter().enumerate() {
            let name = match a.name {
                "" => format!("array {n}"),
                name => format!("`{name}`"),
            };
            memory.add(&name, a.at, a.words, a.skew, a.len);
        }
        let added = self.args.iter().map(|given| match given {
            Given::Lds(n) => *n,
            _ => 0,
        });
        let mut launch = Launch {
            target: self.image.target,
            kernel,
            groups: self.groups,
            lanes: self.lanes,
            lds: self.lds + added.sum::<u32>(),
            number: 0,
            at: Addresses::default(),
        };
        let found = launch.check();
        if !found.is_empty() {
            return Err(found);
        }
        // (The runtime allots the argument block in units of 16 bytes.)
        let size = kernel.kernarg.next_multiple_of(16);
        let guards: Vec<_> = launch.guards().collect();
        launch.at = Addresses {
            image: memory.own("the code object", self.image.at(0).len()),
            kernarg: memory.own("the argument block", size as usize),
            packet: memory.own("the dispatch packet", 64),
            guards: guards
                .into_iter()
                .map(|name| (name, memory.own(name, 0)))
                .collect(),
        };
        let block = launch.arguments(self.args).map_err(|d| vec![d])?;
        memory.write(launch.at.image, &self.image.at(launch.at.image));
        memory.write(launch.at.kernarg, &block);
        memory.write(launch.at.packet, &launch.packet());

        let entry = launch.entry(&block);
        let rows = [launch.split(), launch.vectors() - launch.split()];
        let code = self.image.program(kernel);
        let mut program = Program::<W>::new(launch.target, &code, rows.map(|n| n as usize));
        program.base = launch.at.image;
        let chip = &launch.target.chip;
        let lds = kernel.says("group_segment_fixed_size") + launch.lds;
        let run = run::Launch {
            program: &program,
            start: program.step_at(launch.start()),
            entry: &entry,
            groups: self.groups,
            waves: launch.waves(),
            lds,
            scratch: kernel.says("private_segment_fixed_size"),
            one_unit: W == 32 && kernel.says("workgroup_processor_mode") == 0,
            resident: chip.cus * chip.holds(launch.waves(), launch.vectors(), lds).0.max(1),
            threads: self.threads,
            count: self.count,
            nth: self.nth,
        };
        let outcome = run.run(&memory);
        let mut counts: Vec<(u32, u64)> = Vec::new();
        for (at, n) in program.at.iter().zip(&outcome.counts).filter(|c| *c.1 > 0) {
            // (An instruction may take several steps.)
            if counts.last().is_none_or(|last| last.0 != *at) {
                counts.push((*at, *n));
            }
        }
        let ran = counts.iter().flat_map(|c| self.listing.insts(c.0));
        let mut unverified = BTreeMap::new();
        for op in ran.filter_map(|k| Some(self.listing.f.inst(k)?.op)) {
            let why = match known(launch.target.name, op, entry.mode) {
                Some(Known::Copied(chip)) => format!("as {chip} does it"),
                Some(Known::Assumed(what)) => what.to_owned(),
                _ => continue,
            };
            unverified.insert(op.base, why);
        }
        let seen = Seen {
            listing: self.listing,
            program: &program,
            memory: &memory,
            groups: self.groups,
            lds,
        };
        Ok(Ran {
            found: seen.report(&outcome),
            outcome,
            counts,
            unverified: unverified.into_iter().collect(),
        })
    }
}

//! From a kernel in a code object, arrays and numbers to a run of it.

use super::entry::{Addresses, Given, Launch};
use super::memory::{Memory, Words};
use super::program::Program;
use super::run::{self, Nth, Outcome};
use super::wave::{Run, Size, Wave};
use crate::diag::Diag;
use crate::image::Image;

/// An array of the caller's.
#[derive(Clone, Copy, Debug)]
pub struct Array<'a> {
    /// What messages call it.
    pub name: &'a str,
    /// The dwords it lies in.
    pub words: &'a Words,
    /// How far into them it starts, less than a dword.
    pub skew: usize,
    /// Its bytes.
    pub len: u64,
}

/// An argument.
#[derive(Clone, Debug)]
pub enum Value {
    /// The address of an array, by its place among them.
    Array(usize),
    /// Bytes, with the addresses of arrays in them: at which byte, and which.
    Bytes(Vec<u8>, Vec<(usize, usize)>),
    /// So many bytes of the launch's LDS.
    Lds(u32),
}

/// A launch as its caller says it.
#[derive(Clone)]
pub struct Call<'a> {
    /// The code object.
    pub image: &'a Image,
    /// The kernel, if there are several.
    pub kernel: Option<&'a str>,
    /// The arrays.
    pub arrays: &'a [Array<'a>],
    /// Its arguments, but for the hidden ones.
    pub args: Vec<Value>,
    /// Bytes of LDS beside what the kernel and its arguments take.
    pub lds: u32,
    /// Workgroups, x first.
    pub groups: [u32; 3],
    /// Lanes of a workgroup, x first.
    pub lanes: [u32; 3],
    /// Threads to run on.
    pub threads: usize,
    /// Which workgroup is the nth to start.
    pub nth: Nth<'a>,
}

impl Call<'_> {
    /// Runs it.
    pub fn run(&self) -> Result<Outcome, Vec<Diag>> {
        match self.image.target.wave {
            32 => self.on::<32>(),
            _ => self.on::<64>(),
        }
    }

    fn on<const W: usize>(&self) -> Result<Outcome, Vec<Diag>>
    where
        Wave<W>: Size<Run = Run<W>>,
    {
        let one = |d: Diag| vec![d];
        let kernel = self.image.kernel(self.kernel).map_err(one)?;
        let mut memory = Memory::default();
        let mut arrays = Vec::new();
        for a in self.arrays {
            arrays.push(memory.add(a.name, a.words, a.skew, a.len));
        }
        let mut args = self.args.clone();
        for value in &mut args {
            if let Value::Bytes(bytes, places) = value {
                for &mut (at, k) in places {
                    bytes[at..at + 8].copy_from_slice(&arrays[k].to_le_bytes());
                }
            }
        }
        let given = args.iter().map(|value| match value {
            Value::Array(k) => Given::Address(arrays[*k]),
            Value::Bytes(bytes, _) => Given::Bytes(bytes),
            Value::Lds(n) => Given::Lds(*n),
        });
        let given: Vec<Given> = given.collect();
        let added = |value: &Value| if let Value::Lds(n) = value { *n } else { 0 };
        let mut launch = Launch {
            target: self.image.target,
            kernel: &kernel,
            groups: self.groups,
            lanes: self.lanes,
            lds: self.lds + args.iter().map(added).sum::<u32>(),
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
        let block = launch.arguments(&given).map_err(one)?;
        memory.write(launch.at.image, &self.image.at(launch.at.image));
        memory.write(launch.at.kernarg, &block);
        memory.write(launch.at.packet, &launch.packet());

        let entry = launch.entry(&block);
        let rows = [launch.split(), launch.vectors() - launch.split()];
        let code = self.image.program(&kernel);
        let program = Program::<W>::new(launch.target, &code, rows.map(|n| n as usize));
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
            nth: self.nth,
        };
        Ok(run.run(&memory))
    }
}

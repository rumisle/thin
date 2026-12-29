//! The emulator: runs a code object on the CPU and says where it is wrong.
//!
//! `docs/emu.md` is its design.

#[macro_use]
pub mod wave;
#[macro_use]
pub mod matrix;
pub mod access;
pub mod across;
pub mod crowd;
pub mod entry;
pub mod launch;
pub mod memory;
pub mod order;
pub mod program;
pub(crate) mod py;
pub mod report;
pub mod run;
pub mod semantics;

/// What stops a wave.
#[derive(Clone, Debug, PartialEq)]
pub enum Fault {
    /// A lane's address is in no array, or not all of its bytes are.
    Unmapped {
        /// The lane.
        lane: u32,
        /// Its address; in LDS and in scratch, the byte.
        address: u64,
    },
    /// It uses a register that the load of this step has not landed in.
    InFlight(u32),
    /// Nothing orders it and an earlier access.
    Race(order::Race),
    /// It waits, and nobody will wake it.
    Stuck,
    /// The instruction, or something in it, is not modelled.
    Unknown(String),
}

impl Fault {
    /// The lane it is about.
    fn lane(&self) -> u32 {
        match self {
            Fault::Unmapped { lane, .. } => *lane,
            Fault::Race(race) => race.lane,
            _ => 0,
        }
    }
}

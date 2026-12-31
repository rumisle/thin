//! The emulator: runs a code object on the CPU and says where it is wrong.
//!
//! `docs/emu.md` says how it is made.

pub mod access;
mod blocks;
pub mod claims;
pub mod crowd;
pub mod entry;
pub mod forms;
mod known;
pub mod launch;
pub mod memory;
pub mod order;
pub mod program;
pub(crate) mod py;
pub mod report;
pub mod run;
pub mod semantics;
pub mod wave;
mod waves;

/// Waves that wait for one thing at one place.
#[derive(Clone, Debug, PartialEq)]
pub struct Waiting {
    /// The thing.
    pub what: Awaited,
    /// The step they are at.
    pub step: u32,
    /// How many they are.
    pub waves: u32,
    /// The workgroup and the place there of the first.
    pub first: [u32; 2],
}

/// What a wave waits for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Awaited {
    /// That the others of its workgroup signal the barrier too.
    Barrier,
    /// Another value in memory: nothing else changes as it goes round its loop.
    Memory,
    /// Nobody knows: it goes round a loop, and nobody has changed memory for very long.
    Unknown,
}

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
    /// A lane writes an array that nobody may.
    Fixed {
        /// The lane.
        lane: u32,
        /// Its address.
        address: u64,
    },
    /// The address of an atomic is no multiple of its bytes.
    Odd {
        /// The lane.
        lane: u32,
        /// Its address.
        address: u64,
    },
    /// The code goes on at this address, where no instruction is that we know.
    Nowhere(u64),
    /// It uses a register that the load of this step has not landed in.
    InFlight(u32),
    /// Nothing orders it and an earlier access.
    Race(order::Race),
    /// Two lanes of one store leave different values at one place.
    Lanes {
        /// Where.
        place: order::Place,
        /// The lanes.
        lanes: [u32; 2],
        /// The dword of each that differs, or less if a lane stores less.
        values: [u32; 2],
    },
    /// It waits for a barrier that it did not signal.
    Unsignalled,
    /// No wave gets any further: what they wait for, each kind once.
    Stuck(Vec<Waiting>),
    /// The author's claim is false.
    False(claims::False),
    /// The instruction, or something in it, is not modelled.
    Unknown(String),
}

impl Fault {
    /// The lane it is about.
    fn lane(&self) -> u32 {
        match self {
            Fault::Unmapped { lane, .. } | Fault::Fixed { lane, .. } | Fault::Odd { lane, .. } => {
                *lane
            }
            Fault::Race(race) => race.lane,
            Fault::Lanes { lanes, .. } => lanes[1],
            Fault::False(claim) => claim.lane,
            _ => 0,
        }
    }
}

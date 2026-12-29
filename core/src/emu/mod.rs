//! The emulator: runs a code object on the CPU and says where it is wrong.
//!
//! `docs/emu.md` is its design.

pub mod entry;
#[macro_use]
pub mod wave;
#[macro_use]
pub mod matrix;
pub mod access;
pub mod across;
pub mod memory;
pub mod program;
pub mod run;
pub mod semantics;

/// What stops a wave.
#[derive(Clone, Debug, PartialEq)]
pub enum Fault {
    /// This lane's address is in no array.
    Unmapped(u32),
    /// The instruction, or something in it, is not modelled.
    Unknown(String),
}

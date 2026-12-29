//! The emulator: runs a code object on the CPU and says where it is wrong.
//!
//! `docs/emu.md` is its design.

pub mod entry;
#[macro_use]
pub mod wave;
pub mod semantics;

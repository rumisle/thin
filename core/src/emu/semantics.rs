//! What each instruction computes and how we know it: the rows of
//! `tables/semantics.rs`, by name and target.

use super::wave::Compute;
use crate::table::Op;

#[path = "../../../tables/semantics.rs"]
#[rustfmt::skip]
mod rows;

/// How we know what an instruction computes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Known {
    /// Compared with that chip.
    Measured,
    /// AMD's guide says so.
    Manual,
    /// As another chip does, unchecked on this one.
    Copied(&'static str),
    /// Nobody says.
    Assumed(&'static str),
}

/// A dword or two of memory and the data an instruction has for it: what is there afterwards.
pub type Rmw = fn([u32; 2], [u32; 4]) -> [u32; 2];

/// What an instruction does to the caches.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cache {
    /// Writes back.
    pub back: bool,
    /// Drops what the vector cache holds.
    pub vector: bool,
    /// Drops what the scalar cache holds.
    pub scalar: bool,
}

/// What an instruction does.
#[derive(Clone, Copy, Debug)]
pub enum Sem {
    /// Computes.
    Compute(Compute),
    /// Moves dwords between memory and registers, or a store its low bytes, as they are.
    Copy,
    /// Changes memory at once.
    Atomic(Rmw),
    /// Works on the caches as far as its scope says.
    Cache(Cache),
    /// Signals the workgroup's barrier, then waits for it: one of the two, or both.
    Barrier([bool; 2]),
    /// Goes on elsewhere if this holds of what it reads.
    Go(fn(u64) -> bool),
    /// Nothing a program can see.
    Nothing,
}

/// An instruction on some targets.
#[derive(Debug)]
pub struct Row {
    /// Its name, without the suffix of an encoding, or dotted the one that several share.
    pub name: &'static str,
    /// The targets.
    pub targets: &'static [&'static str],
    /// What it computes.
    pub sem: Sem,
    /// How we know.
    pub known: Known,
}

const fn row(
    name: &'static str,
    targets: &'static [&'static str],
    sem: Compute,
    known: Known,
) -> Row {
    does(name, targets, Sem::Compute(sem), known)
}

const fn does(name: &'static str, targets: &'static [&'static str], sem: Sem, known: Known) -> Row {
    Row {
        name,
        targets,
        sem,
        known,
    }
}

/// What `op` does on `target`.
pub fn find(target: &str, op: &Op) -> Option<&'static Row> {
    let named = |r: &&Row| r.name == op.base || r.name == op.canon;
    rows::ROWS
        .iter()
        .find(|r| named(r) && r.targets.contains(&target))
}

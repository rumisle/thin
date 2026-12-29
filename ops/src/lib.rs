//! What each instruction computes: a row a function, on typed values.
//!
//! A crate of its own because the rows are a thousand loops, most of what there is to compile, and
//! seldom change. The compiler does not need it; the emulator finds an instruction's row by name.

#[macro_use]
pub mod wave;
#[macro_use]
pub mod matrix;
pub mod across;
pub mod sem;

use wave::Compute;

#[path = "../../tables/semantics/mod.rs"]
#[rustfmt::skip]
#[allow(clippy::double_comparisons, clippy::neg_cmp_op_on_partial_ord)] // `!(a < b)` of a NaN
mod table;
#[path = "../../tables/matrix.rs"]
#[rustfmt::skip]
mod matrix_table;

pub use table::{lane_of, part_of};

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

/// What an instruction does to the caches.
#[derive(Clone, Copy, Debug)]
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
    /// Loads, and makes the result of what was loaded and, if it takes that, what the register held.
    Load(Compute),
    /// Stores what this makes of the data.
    Store(Compute),
    /// Changes memory at once, by a function of what it held and the instruction's data.
    Atomic(Compute),
    /// Works on the caches, as far as its scope says.
    Cache(Cache),
    /// Signals the workgroup's barrier, waits for it, or does both.
    Barrier([bool; 2]),
    /// Keeps the address of what follows it, if it has a result, and goes to the address or the
    /// label it is given, if it is.
    Far,
    /// Goes on elsewhere if this holds of what it reads.
    Go(fn(u64) -> bool),
    /// Nothing a program can see.
    Nothing,
}

impl Sem {
    /// The function in it.
    pub fn compute(&self) -> Option<&Compute> {
        match self {
            Sem::Compute(f) | Sem::Load(f) | Sem::Store(f) | Sem::Atomic(f) => Some(f),
            _ => None,
        }
    }
}

/// An instruction on some targets.
#[derive(Debug)]
pub struct Row {
    /// Its names, without the suffixes of encodings, or dotted those that several share.
    pub name: &'static str,
    /// The targets.
    pub targets: &'static [&'static str],
    /// What it computes.
    pub sem: Sem,
    /// How we know, where it was not measured.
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

/// The instructions of a target that were compared with the chip.
pub const MEASURED: &[(&str, &str)] = table::MEASURED;

/// Every row.
pub fn rows() -> impl Iterator<Item = &'static Row> {
    let all = table::ROWS.iter().copied().flatten().copied().flatten();
    all.chain(matrix_table::ROWS)
}

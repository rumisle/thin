//! What each instruction computes and how we know it: the rows of
//! `tables/semantics.rs`, by name and target.

use super::across;
use super::wave::{self, Compute, Mode};
use crate::table::{Flag, Op};

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

#[path = "../../../tables/semantics.rs"]
#[rustfmt::skip]
#[allow(clippy::double_comparisons, clippy::neg_cmp_op_on_partial_ord)] // `!(a < b)` of a NaN
mod table;
#[path = "../../../tables/matrix.rs"]
#[rustfmt::skip]
mod matrix;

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

/// How we know what `op` does on `target` under `mode`.
pub fn known(target: &str, op: &Op, mode: Mode) -> Option<Known> {
    static MEASURED: LazyLock<HashSet<(&str, &str)>> = LazyLock::new(|| {
        let names = |t: &(&'static str, &'static str)| {
            let target = t.0;
            t.1.split_whitespace().map(move |name| (target, name))
        };
        table::MEASURED.iter().flat_map(names).collect()
    });
    let row = find(target, op)?;
    if let Sem::Compute(Compute { guess, .. }) = row.sem {
        if (mode.0 ^ Mode::DEFAULT.0) & guess.0 != 0 {
            return Some(Known::Assumed(guess.1));
        }
    }
    let measured = MEASURED.contains(&(target, op.base));
    Some(if measured { Known::Measured } else { row.known })
}

/// Every row.
pub fn rows() -> impl Iterator<Item = &'static Row> {
    let all = table::ROWS.iter().copied().flatten();
    all.chain(matrix::ROWS)
}

/// What `op` does on `target`.
pub fn find(target: &str, op: &Op) -> Option<&'static Row> {
    static BY_NAME: LazyLock<HashMap<&str, Vec<&Row>>> = LazyLock::new(|| {
        let mut all = HashMap::<_, Vec<_>>::new();
        for row in rows() {
            let names = row.name.split_whitespace();
            names.for_each(|name| all.entry(name).or_default().push(row));
        }
        all
    });
    let reaches_memory = [Flag::Load, Flag::Store, Flag::Atomic].map(|f| op.is(f));
    let name = match op.canon.split_once('.') {
        // (`global.load.b32` is `load.b32`.)
        Some((_, name)) if reaches_memory.contains(&true) => name,
        _ => op.base,
    };
    let mut found = BY_NAME.get(name).into_iter().flatten();
    found.find(|row| row.targets.contains(&target)).copied()
}

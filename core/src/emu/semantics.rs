//! Which row of `tables/semantics/` says what an instruction computes, and how we know it.

pub use ops::{lane_of, part_of, rows, Buffer, Buffers, Cache, Known, Row, Sem};

use super::wave::{Compute, Mode};
use crate::table::{Flag, Op};

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

/// How we know what `op` does on `target` under `mode`.
pub fn known(target: &str, op: &Op, mode: Mode) -> Option<Known> {
    static MEASURED: LazyLock<HashSet<(&str, &str)>> = LazyLock::new(|| {
        let names = |t: &(&'static str, &'static str)| {
            let target = t.0;
            t.1.split_whitespace().map(move |name| (target, name))
        };
        ops::MEASURED.iter().flat_map(names).collect()
    });
    let row = find(target, op)?;
    if let Some(Compute { guess, .. }) = row.sem.compute() {
        if (mode.0 ^ Mode::DEFAULT.0) & guess.0 != 0 {
            return Some(Known::Assumed(guess.1));
        }
    }
    Some(match row.known {
        _ if MEASURED.contains(&(target, op.base.key())) => Known::Measured,
        Known::Copied(chip) if chip == target => Known::Assumed("as others of its kind do here"),
        known => known,
    })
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
    let name = match op.canon.key().split_once('.') {
        // (`global.load.b32` is `load.b32`.)
        Some((_, name)) if reaches_memory.contains(&true) => name,
        _ => op.base.key(),
    };
    let mut found = BY_NAME.get(name).into_iter().flatten();
    found.find(|row| row.targets.contains(&target)).copied()
}

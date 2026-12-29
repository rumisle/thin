//! What each instruction computes and how we know it: the rows of
//! `tables/semantics.rs`, by name and target.

use super::wave::Sem;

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

/// An instruction on some targets.
#[derive(Debug)]
pub struct Row {
    /// Its name, without the suffix of an encoding.
    pub name: &'static str,
    /// The targets.
    pub targets: &'static [&'static str],
    /// What it computes.
    pub sem: Sem,
    /// How we know.
    pub known: Known,
}

const fn row(name: &'static str, targets: &'static [&'static str], sem: Sem, known: Known) -> Row {
    Row {
        name,
        targets,
        sem,
        known,
    }
}

/// What `name` computes on `target`.
pub fn find(target: &str, name: &str) -> Option<&'static Row> {
    let name = name.trim_end_matches("_e32").trim_end_matches("_e64");
    rows::ROWS
        .iter()
        .find(|r| r.name == name && r.targets.contains(&target))
}

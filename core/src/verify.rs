//! Whether each instruction exists in the form it was written, and if not,
//! what to write instead.

use crate::diag::{Diag, Kind};
use crate::encode::{word, Fault};
use crate::ir::{Func, Inst};

/// The instructions no encoding takes.
pub fn check(f: &Func) -> Vec<Diag> {
    let faults = |i| word(f, i).err().map(|faults| explain(f, i, &faults));
    f.insts().filter_map(|(_, i)| faults(i)).flatten().collect()
}

/// A finding for each fault of `i`.
pub fn explain(_f: &Func, i: &Inst, faults: &[Fault]) -> Vec<Diag> {
    let one = |fault: &Fault| {
        Diag::new(
            Kind::Form,
            "no-encoding",
            i.loc,
            format!("`{}`: {fault:?}", i.op.name),
        )
    };
    faults.iter().map(one).collect()
}

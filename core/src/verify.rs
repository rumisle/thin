//! Whether each instruction exists in the form it was written, and if not,
//! what to write instead.

use crate::diag::{Diag, Kind};
use crate::encode::{word, Fault};
use crate::ir::{Func, Inst};
use crate::table::{NoOp, Target};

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

/// Why the target has no `name` of `n` operands.
pub fn no_op(t: &Target, name: &str, n: usize, loc: u32, why: NoOp) -> Diag {
    match why {
        NoOp::Name(nearest) => {
            let what = format!("{} has no `{name}`", t.name);
            let help = format!("the nearest name is `{nearest}`");
            Diag::new(Kind::Form, "unknown-op", loc, what).help(help)
        }
        NoOp::Count(mut takes) => {
            takes.sort_unstable();
            takes.dedup();
            let takes: Vec<String> = takes.iter().map(usize::to_string).collect();
            let what = format!("`{name}` takes {} operands, not {n}", takes.join(" or "));
            Diag::new(Kind::Form, "operand-count", loc, what)
        }
    }
}

/// Why a wait has no counter `name`.
pub fn no_counter(t: &Target, name: &str, loc: u32) -> Diag {
    let names: Vec<_> = t.groups.iter().map(|g| format!("`{}`", g.0)).collect();
    let what = format!("{} has no counter `{name}`", t.name);
    Diag::new(Kind::Schedule, "unknown-counter", loc, what)
        .help(format!("it has {}", names.join(", ")))
}

//! Instruction prefetches: code that runs once, read ahead of its waves.
//!
//! A wave that comes to a line of code no wave has run waits for it from memory. Each prefetch reads
//! lines ahead, so that they are there when the wave comes. It writes nothing, so waits and hazards
//! stand.

use crate::diag::{Diag, Kind};
use crate::encode;
use crate::ir::{Arg, Func, Item, NULL};

/// The instructions to insert: one that turns prefetching on, then a prefetch after each `every`
/// bytes of code, of as many bytes from there on.
pub fn place(f: &Func, every: usize) -> Result<Vec<(usize, Item)>, Diag> {
    let refuse = |what: String| Diag::new(Kind::Form, "inst-prefetch", 0, what);
    let t = f.target;
    let p = (t.prefetch.as_ref())
        .ok_or_else(|| refuse(format!("{} has no instruction prefetch", t.name)))?;
    if every < p.margin {
        let least = format!("at least {} bytes between prefetches", p.margin);
        return Err(refuse(format!("inst_prefetch={every}: {least}")));
    }
    let new = |name, args: Vec<Arg>| {
        let op = t.op(name, args.len(), &[]).expect("the target has it");
        Item::inst(op, args, 0, "")
    };
    let (enable, args) = p.enable;
    let mut out = vec![(0, new(enable, args.map(Arg::Int).to_vec()))];
    let (mut end, mut due, mut places) = (0, every, Vec::new());
    for (k, i) in f.insts() {
        if end >= due {
            places.push((k, end));
            due = end + every;
        }
        end += encode::word(f, i).expect("verified").size();
    }
    for (k, at) in places {
        let lines = end.saturating_sub(at + every + p.margin) / p.line;
        if lines > 0 {
            let more = lines.min(p.lines) as i64 - 1;
            let args = vec![Arg::Int(every as i64), Arg::Named(NULL, 1), Arg::Int(more)];
            out.push((k, new(p.op, args)));
        }
    }
    Ok(out)
}

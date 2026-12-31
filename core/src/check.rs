//! What the author must have meant otherwise: a condition read from the wrong
//! instruction, a mask changed behind the lane regions, a value read before it
//! is written or written and never read.

use std::collections::{BTreeMap, HashMap};

use crate::diag::{Diag, Kind};
use crate::flow::{visit, Bits, Cfg, Last};
use crate::ir::{meet, Arg, Cell, Cells, Claim, Func, Inst, What, EXEC, SCC, VIRTUAL};
use crate::live::{effects, Effect, Live, Written};
use crate::table::Flag;

/// The findings, by item.
type Found = BTreeMap<(usize, Cell), Diag>;

/// Checks the unplaced kernel `f`.
pub fn check(f: &Func, graphs: &[Cfg]) -> Vec<Diag> {
    let mut found = Found::new();
    let effects = effects(f);
    for g in graphs {
        conditions(f, g, &mut found);
        unwritten(f, g, &effects, &mut found);
    }
    masks(f, &mut found);
    crossed(f, &mut found);
    saved(f, &effects, &mut found);
    ignored(f, &effects, &mut found);
    if !f.launch.ablated {
        // On one graph of every wave: what one class loses another may read.
        match Cfg::new(f, None) {
            Ok(g) => unread(f, &g, &effects, &mut found),
            Err(diags) => return diags,
        }
    }
    found.into_values().collect()
}

/// The items that may have written `cell` last.
fn writers(f: &Func, cell: Cell) -> Last<impl Fn(usize) -> bool + '_> {
    Last {
        is: move |k| f.inst(k).is_some_and(|i| writes(f, i, cell)),
    }
}

fn writes(f: &Func, i: &Inst, cell: Cell) -> bool {
    f.defs(i).any(|t| t.cells.contains(&cell))
}

fn reads(f: &Func, i: &Inst, cell: Cell) -> bool {
    f.uses(i).any(|t| t.cells.contains(&cell))
}

/// A select or a branch reads a compare's SCC, a carry in an add's.
fn conditions(f: &Func, g: &Cfg, found: &mut Found) {
    visit(g, &writers(f, SCC), |k, last| {
        let Some(i) = f.inst(k) else { return };
        let (flag, meant) = match () {
            _ if !reads(f, i, SCC) => return,
            _ if i.op.is(Flag::SccCarryIn) => (Flag::SccCarry, "add or subtract"),
            _ => (Flag::SccCompare, "compare"),
        };
        let right = |w: &Option<usize>| w.and_then(|w| f.inst(w)).is_some_and(|w| w.op.is(flag));
        let Some(wrong) = last.iter().find(|w| !right(w)) else {
            return;
        };
        let name = i.op.name;
        let new = |message| Diag::new(Kind::Schedule, "wrong-scc", i.loc, message);
        let diag = match wrong.and_then(|w| f.inst(w)) {
            Some(w) => new(format!(
                "`{name}` reads the SCC of `{}`, not of a {meant}",
                w.op.name
            ))
            .here("needs its condition or carry")
            .label(w.loc, "writes SCC over")
            .help(format!(
                "move it before the {meant}, or `{name}` to right after that"
            )),
            None => new(format!(
                "`{name}` reads SCC where nothing may have written it"
            ))
            .here(format!("needs a {meant} before it on every path")),
        };
        found.entry((k, SCC)).or_insert(diag);
    });
}

/// EXEC is the lane regions' to write.
fn masks(f: &Func, found: &mut Found) {
    let depths = f.depths();
    let enters = |k: usize| matches!(f.items.get(k + 1), Some(i) if matches!(i.what, What::Enter));
    let leaves = |k: usize| k > 0 && matches!(f.items[k - 1].what, What::Leave);
    let fills = |i: &Inst| i.args.last().is_some_and(|a| a.arg == Arg::Int(-1));
    for (k, i) in f.insts().filter(|(_, i)| writes(f, i, EXEC)) {
        if !enters(k) && !leaves(k) && !(depths[k] == 0 && fills(i)) {
            let message = format!("`{}` writes EXEC, which is the lane regions'", i.op.name);
            let diag = Diag::new(Kind::Schedule, "exec-write", i.loc, message)
                .here("turns lanes on or off behind them")
                .help("narrow the lanes with a region: with b.lanes(condition):");
            found.entry((k, EXEC)).or_insert(diag);
        }
    }
}

/// A branch stays in the lane regions it is in: only at its end does one turn its lanes on again.
fn crossed(f: &Func, found: &mut Found) {
    let (mut open, mut labels, mut branches) = (Vec::new(), HashMap::new(), Vec::new());
    for (k, item) in f.items.iter().enumerate() {
        match &item.what {
            What::Enter => open.push(k),
            What::Leave => _ = open.pop(),
            What::Label { name, .. } => _ = labels.insert(name, open.clone()),
            What::Inst(i) if i.op.is(Flag::Branch) => branches.push((k, i, open.clone())),
            _ => {}
        }
    }
    for (k, i, from) in branches {
        let to = i.args.iter().find_map(|o| match &o.arg {
            Arg::Label(name) => labels.get(name),
            _ => None,
        });
        // With no lane on, narrowing them does nothing.
        let none = i.op.is(Flag::IfZero) && reads(f, i, EXEC);
        let Some(to) = to.filter(|to| **to != from && !(none && to.starts_with(&from))) else {
            continue;
        };
        let left = from.iter().find(|region| !to.contains(region));
        let (how, why, region) = match left {
            Some(region) => ("out of", "its lanes stay off there", region),
            None => {
                let mut inner = to.iter().filter(|region| !from.contains(region));
                let region = inner.next().expect("one of the two has a region more");
                ("into", "lanes are on there that it turned off", region)
            }
        };
        let message = format!("`{}` goes {how} a lane region", i.op.name);
        let diag = Diag::new(Kind::Schedule, "region-crossed", i.loc, message)
            .here(why)
            .label(f.items[*region].loc, "the region")
            .help("branch before the region or after it");
        found.entry((k, EXEC)).or_insert(diag);
    }
}

/// A lane region keeps the mask from before it until it closes.
fn saved(f: &Func, effects: &[Effect], found: &mut Found) {
    let mut open: Vec<Option<(usize, &Cells)>> = Vec::new();
    let mut last = None;
    for (k, item) in f.items.iter().enumerate() {
        let writes = &effects[k].writes;
        match &item.what {
            What::Enter => open.push(last),
            What::Leave => _ = open.pop(),
            What::Inst(i) => {
                let mut kept = open.iter().flatten();
                if let Some((by, mask)) = kept.find(|x| writes.iter().any(|c| meet(c, x.1))) {
                    let name = f.name(*by, mask);
                    let message = format!(
                        "`{}` writes `{name}`, where a region keeps its mask",
                        i.op.name
                    );
                    let diag = Diag::new(Kind::Schedule, "saved-mask", i.loc, message)
                        .here("the lanes that were on before are lost")
                        .label(f.items[*by].loc, "kept here for the region's end")
                        .help("write another register, or let the region keep its own: save=True");
                    found.entry((k, mask.start)).or_insert(diag);
                }
                last = writes.iter().find(|c| c.start >= VIRTUAL).map(|c| (k, c));
            }
            _ => {}
        }
    }
}

/// The values read where some path has not written them.
fn unwritten(f: &Func, g: &Cfg, effects: &[Effect], found: &mut Found) {
    let mut told = Bits::new(f.ncells());
    let written = Written {
        f,
        effects,
        always: true,
    };
    visit(g, &written, |k, written| {
        let Some(i) = f.inst(k) else { return };
        for cells in effects[k].reads.iter().filter(|c| c.start >= VIRTUAL) {
            let missing: Vec<Cell> = cells.clone().filter(|&c| !written.has(c)).collect();
            if missing.is_empty() || missing.iter().any(|&c| told.has(c)) {
                continue;
            }
            told.add(cells.clone());
            let name = f.name(k, &run(&missing));
            let writes = |e: &Effect| e.writes.iter().any(|c| c.contains(&missing[0]));
            let message = format!("`{}` reads `{name}`, which may hold nothing yet", i.op.name);
            let diag = Diag::new(Kind::Assign, "unwritten", i.loc, message);
            let diag = match effects.iter().position(writes) {
                Some(w) => diag
                    .here("a path from the entry comes here without the write")
                    .label(f.items[w].loc, format!("`{name}` is first written here"))
                    .help("write it on every path, a default before the branch"),
                None => diag
                    .here("nothing writes it")
                    .help("write it first, or give its register at the entry: at="),
            };
            found.entry((k, missing[0])).or_insert(diag);
        }
    });
}

/// What nothing reads that must be read.
fn ignored(f: &Func, effects: &[Effect], found: &mut Found) {
    for (k, item) in f.items.iter().enumerate() {
        let What::Claim(Claim::MustRead, regs) = &item.what else {
            continue;
        };
        for cells in regs.iter().map(|r| f.cells(*r)) {
            let reads = |e: &Effect| e.reads.iter().any(|c| meet(c, &cells));
            if !effects[k + 1..].iter().any(reads) {
                let message = format!("nothing looks at `{}`", f.name(k, &cells));
                let diag = Diag::new(Kind::Schedule, "ignored", item.loc, message);
                found
                    .entry((k, cells.start))
                    .or_insert(diag.here(item.text.clone()));
            }
        }
    }
}

/// The vector registers written again on every path before a read.
fn unread(f: &Func, g: &Cfg, effects: &[Effect], found: &mut Found) {
    let live = Live::new(f, effects, true);
    visit(g, &live, |k, state| {
        let asked = |i: &&Inst| !i.droppable && !i.op.is(Flag::Atomic);
        let Some(i) = f.inst(k).filter(asked) else {
            return;
        };
        let dead = live.dead(k, state);
        let Some(&first) = dead.first() else { return };
        let name = f.name(k, &run(&dead));
        let again = |w: &usize| effects[*w].writes.iter().any(|c| c.contains(&first));
        let again = (k + 1..f.items.len()).chain(0..k).find(again).unwrap_or(k);
        let message = format!("`{name}` is written again before anything reads it");
        let diag = Diag::new(Kind::Schedule, "dead-write", i.loc, message)
            .here("this write is lost")
            .label(f.items[again].loc, "written again here")
            .help("drop the write")
            .help(format!("or say why it stays: b.discard({name}, why)"));
        found.entry((k, first)).or_insert(diag);
    });
}

/// The first cells of `all` that follow one another.
fn run(all: &[Cell]) -> Cells {
    let n = all
        .iter()
        .zip(all[0]..)
        .take_while(|(&c, at)| c == *at)
        .count();
    all[0]..all[0] + n as u32
}

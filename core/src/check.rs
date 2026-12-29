//! What the author must have meant otherwise: a condition read from the wrong
//! instruction, a mask changed behind the lane regions, a value read before it
//! is written or written and never read.

use std::collections::BTreeMap;
use std::ops::Range;

use crate::diag::{Diag, Kind};
use crate::flow::{visit, Bits, Cfg, Flow, Way};
use crate::ir::{Arg, Cell, Func, Inst, Reg, What, EXEC, SCC, VIRTUAL};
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
        masks(f, g, &mut found);
        if !f.launch.ablated {
            unwritten(f, g, &effects, &mut found);
        }
    }
    saved(f, &mut found);
    if !f.launch.ablated {
        // On one graph of every wave: what one class loses another may read.
        match Cfg::new(f, None) {
            Ok(g) => unread(f, &g, &effects, &mut found),
            Err(diags) => return diags,
        }
    }
    found.into_values().collect()
}

/// The items that may have written a cell last; none where nothing has.
struct Writers<'a> {
    f: &'a Func,
    cell: Cell,
}

impl Flow for Writers<'_> {
    type State = Vec<Option<usize>>;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Self::State {
        vec![None]
    }

    fn join(&self, into: &mut Self::State, from: &Self::State, _: bool) -> bool {
        let had = into.len();
        for w in from {
            if !into.contains(w) {
                into.push(*w);
            }
        }
        into.len() > had
    }

    fn step(&self, k: usize, state: &mut Self::State) {
        if self.f.inst(k).is_some_and(|i| writes(self.f, i, self.cell)) {
            *state = vec![Some(k)];
        }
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
    visit(g, &Writers { f, cell: SCC }, |k, last| {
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

/// EXEC is the lane regions' to write, or `b.raw_exec`'s, and a region that
/// replaces it needs every lane on before.
fn masks(f: &Func, g: &Cfg, found: &mut Found) {
    let depths = f.depths();
    let real = |k: &usize| !matches!(f.items[*k].what, What::Comment(_) | What::Claim(..));
    let enters = |k: usize| {
        let next = (k + 1..f.items.len()).find(real);
        next.is_some_and(|n| matches!(f.items[n].what, What::Enter))
    };
    let leaves = |k: usize| {
        let before = (0..k).rev().find(real);
        before.is_some_and(|p| matches!(f.items[p].what, What::Leave))
    };
    let fills = |i: &Inst| i.args.last().is_some_and(|a| a.arg == Arg::Int(-1));
    visit(g, &Writers { f, cell: EXEC }, |k, last| {
        let Some(i) = f.inst(k).filter(|i| writes(f, i, EXEC)) else {
            return;
        };
        let name = i.op.name;
        if !enters(k) && !leaves(k) && !i.raw && !(depths[k] == 0 && fills(i)) {
            let message = format!("`{name}` writes EXEC outside `b.raw_exec`");
            let diag = Diag::new(Kind::Schedule, "exec-write", i.loc, message)
                .here("turns lanes on or off behind the lane regions")
                .help("narrow the lanes with a region: with b.lanes(condition):")
                .help("or take the mask over: with b.raw_exec(why):");
            found.entry((k, EXEC)).or_insert(diag);
        }
        if !enters(k) || reads(f, i, EXEC) {
            return;
        }
        let partial = last
            .iter()
            .flatten()
            .find(|&&w| f.inst(w).is_some_and(|w| w.raw && !fills(w)));
        if let Some(&w) = partial {
            let message = "a lane region starts where some lanes may be off already";
            let diag = Diag::new(Kind::Schedule, "partial-exec", i.loc, message)
                .here("turns them on again")
                .label(f.items[w].loc, "EXEC is written here")
                .help("keep the mask from before: b.lanes(..., save=True)");
            found.entry((k, EXEC)).or_insert(diag);
        }
    });
}

/// A lane region keeps the mask from before it until it closes.
fn saved(f: &Func, found: &mut Found) {
    let mut open: Vec<Option<(usize, Range<Cell>)>> = Vec::new();
    let mut last = None;
    for (k, item) in f.items.iter().enumerate() {
        match &item.what {
            What::Enter => open.push(last.take()),
            What::Leave => _ = open.pop(),
            What::Inst(i) => {
                let kept = open.iter().flatten().find(|(_, mask)| {
                    f.defs(i)
                        .any(|t| t.cells.start < mask.end && mask.start < t.cells.end)
                });
                if let Some((by, mask)) = kept {
                    let name = part(f, *by, &[mask.start]);
                    let message = format!(
                        "`{}` writes `{name}` in the region that keeps its mask there",
                        i.op.name
                    );
                    let diag = Diag::new(Kind::Schedule, "saved-mask", i.loc, message)
                        .here("the lanes that were on before are lost")
                        .label(f.items[*by].loc, "kept here for the region's end")
                        .help("write another register, or let the region keep its own: save=True");
                    found.entry((k, mask.start)).or_insert(diag);
                }
                let mask = f.defs(i).find(|t| t.cells.start >= VIRTUAL);
                last = mask.map(|t| (k, t.cells));
            }
            _ => {}
        }
    }
}

/// The values read where some path has not written them.
fn unwritten(f: &Func, g: &Cfg, effects: &[Effect], found: &mut Found) {
    let mut told = Bits::new(f.ncells());
    visit(
        g,
        &Written {
            f,
            effects,
            always: true,
        },
        |k, written| {
            let Some(i) = f.inst(k) else { return };
            for t in f.uses(i).filter(|t| t.cells.start >= VIRTUAL) {
                let missing: Vec<Cell> = t.cells.clone().filter(|&c| !written.has(c)).collect();
                if missing.is_empty() || missing.iter().any(|&c| told.has(c)) {
                    continue;
                }
                told.add(t.cells.clone());
                let name = part(f, k, &missing);
                let writer = (0..f.items.len())
                    .find(|&w| effects[w].writes.iter().any(|c| c.contains(&missing[0])));
                let message = format!("`{}` reads `{name}`, which may hold nothing yet", i.op.name);
                let diag = Diag::new(Kind::Assign, "unwritten", i.loc, message);
                let diag = match writer {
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
        },
    );
}

/// The vector registers written again on every path before a read.
fn unread(f: &Func, g: &Cfg, effects: &[Effect], found: &mut Found) {
    let live = Live::new(f, effects, true);
    visit(g, &live, |k, state| {
        let Some(i) = f
            .inst(k)
            .filter(|i| !i.droppable && !i.raw && !i.op.is(Flag::Atomic))
        else {
            return;
        };
        let dead = live.dead(k, state);
        if dead.is_empty() {
            return;
        }
        let name = part(f, k, &dead);
        let again = |w: &usize| effects[*w].writes.iter().any(|c| c.contains(&dead[0]));
        let again = (k + 1..f.items.len()).chain(0..k).find(again);
        let message = format!("`{name}` is written again before anything reads it");
        let diag = Diag::new(Kind::Schedule, "dead-write", i.loc, message)
            .here("this write is lost")
            .label(
                again.map_or(i.loc, |w| f.items[w].loc),
                "written again here",
            )
            .help("drop the write")
            .help(format!("or say why it stays: b.discard({name}, why)"));
        found.entry((k, dead[0])).or_insert(diag);
    });
}

/// The name of the first run of `cells` among what item `k` touches.
fn part(f: &Func, k: usize, cells: &[Cell]) -> String {
    let i = f.inst(k).expect("an instruction");
    let first = cells[0];
    let n = cells
        .iter()
        .zip(first..)
        .take_while(|(&c, at)| c == *at)
        .count() as u32;
    let touched = i.args.iter().find_map(|a| match a.arg {
        Arg::Reg(r) if f.cells(r).contains(&first) => Some((r, f.cells(r))),
        _ => None,
    });
    touched.map_or(String::new(), |(r, cells)| {
        let lo = r.lo + first - cells.start;
        f.reg_name(Reg {
            val: r.val,
            lo,
            n: n.min(cells.end - first),
        })
    })
}

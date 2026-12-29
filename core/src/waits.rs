//! Waits: how many operations each may leave in flight, and whether every
//! register has landed where it is touched.
//!
//! The hardware counts the operations in flight, on a few counters. To land one,
//! a wait may leave at most the operations of its counter issued after it:
//! its age. Counts and states depend on each other around loops, so they are
//! solved again until the counts stand.

use std::collections::BTreeMap;
use std::ops::Range;

use crate::diag::{Diag, Kind};
use crate::flow::{visit, Cfg, Flow, Loop, Way};
use crate::ir::{Arg, Cell, Field, Func, Inst, Item, Reg, Touch, Wait, What};
use crate::table::{Flag, Unit};

/// No target has more counters.
const COUNTERS: usize = 4;

/// Per counter, how many operations a wait leaves and the operation that
/// forbids more. [`FREE`]: any number.
type Counts = [(u32, usize); COUNTERS];

const FREE: (u32, usize) = (u32::MAX, usize::MAX);

fn tighten(a: &mut Counts, b: &Counts) {
    a.iter_mut().zip(b).for_each(|(a, b)| *a = (*a).min(*b));
}

/// An operation in flight, by its item, and the fewest operations of its
/// counter issued since, on any path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flying {
    /// Its item.
    pub op: usize,
    age: u32,
}

/// What an operation does to its counter.
struct Issue {
    counter: usize,
    /// It lands before those issued after it.
    ordered: bool,
    /// The registers it writes as it lands.
    writes: Vec<Touch>,
    /// A wait can name it, or a finding.
    named: bool,
}

/// The operations in flight in a kernel.
pub struct Flight<'a> {
    f: &'a Func,
    issues: Vec<Option<Issue>>,
    /// Per item, what it reads and writes.
    touches: Vec<Vec<Touch>>,
    /// Per item, the operations the Builder needs landed before it.
    asks: Vec<Vec<usize>>,
    /// Per item, what is waited for before it.
    plan: Vec<Counts>,
}

/// Replaces the waits of `f` by instructions that wait no longer than each
/// must, and finds the instructions that come before their data. `graphs` are
/// `f`'s, and no longer once this returns nothing.
pub fn place(f: &mut Func, graphs: &[Cfg]) -> Vec<Diag> {
    let mut flight = Flight::new(f);
    flight.hoist(graphs);
    flight.settle(graphs);
    let mut found = BTreeMap::new();
    for g in graphs {
        flight.late(g, &mut found);
        flight.tickets(g, &mut found);
        flight.uneven(g, &mut found);
    }
    let mut diags = flight.idle();
    diags.extend(found.into_values());
    if diags.is_empty() {
        let plan = flight.plan;
        write(f, &plan);
    }
    diags
}

impl<'a> Flight<'a> {
    /// The operations of a kernel. Before [`place`] their waits are not known.
    pub fn new(f: &'a Func) -> Flight<'a> {
        let issue = |k| {
            let i = f.inst(k)?;
            let writes: Vec<Touch> = f.defs(i).collect();
            Some(Issue {
                counter: i.op.counter?,
                ordered: !i.op.is(Flag::Unordered),
                named: !writes.is_empty()
                    || i.access.is_some()
                    || i.tag.is_some()
                    || i.op.is(Flag::FloatAtomic),
                writes,
            })
        };
        let touches = |k| f.inst(k).map(|i| f.uses(i).chain(f.defs(i)).collect());
        let n = f.items.len();
        Flight {
            f,
            issues: (0..n).map(issue).collect(),
            touches: (0..n).map(|k| touches(k).unwrap_or_default()).collect(),
            asks: vec![Vec::new(); n],
            plan: (0..n).map(|k| written(f, k)).collect(),
        }
    }

    fn issue(&self, op: usize) -> &Issue {
        self.issues[op].as_ref().expect("an operation in flight")
    }

    /// Whether item `k` touches a register that lands with `op`.
    fn touches(&self, k: usize, op: usize) -> bool {
        let writes = &self.issue(op).writes;
        (self.touches[k].iter()).any(|t| writes.iter().any(|w| w.meets(t)))
    }

    /// Whether a wait names `op`.
    fn names(&self, w: &Wait, op: usize) -> bool {
        let issue = self.issue(op);
        let i = self.f.inst(op).expect("an instruction");
        let lands = |&r: &Reg| {
            let cells = self.f.cells(r);
            (issue.writes.iter()).any(|t| meet(&t.cells, &cells))
        };
        let all = w.regs.is_empty() && w.regions.is_empty() && w.tags.is_empty();
        (w.counters.is_empty() || w.counters.contains(&issue.counter))
            && (all
                || w.regs.iter().any(lands)
                || (i.access.as_ref())
                    .is_some_and(|a| w.regions.iter().any(|&r| self.f.within(a.region, r)))
                || i.tag.as_ref().is_some_and(|t| w.tags.contains(t)))
    }

    /// What must be waited for before item `k`: what its wait names, or the
    /// Builder's own loads it touches.
    fn need(&self, k: usize, state: &[Flying]) -> Counts {
        let mut counts = [FREE; COUNTERS];
        for o in state {
            let (asked, left) = match &self.f.items[k].what {
                What::Wait(w) => (self.names(w, o.op), w.left),
                What::Inst(_) => (self.auto(o.op) && self.touches(k, o.op), None),
                _ => (false, None),
            };
            if asked || self.asks[k].contains(&o.op) {
                let issue = self.issue(o.op);
                let age = if issue.ordered { o.age } else { 0 };
                let most = self.f.target.counters[issue.counter].max;
                let count = (left.unwrap_or(age).min(most), o.op);
                counts[issue.counter] = count.min(counts[issue.counter]);
            }
        }
        counts
    }

    /// Whether the Builder made `op` itself and lands it where it is touched.
    fn auto(&self, op: usize) -> bool {
        self.f.inst(op).is_some_and(|i| i.auto)
    }

    /// Whether waiting to `counts` lands `o`.
    fn lands(&self, o: &Flying, counts: &Counts) -> bool {
        let issue = self.issue(o.op);
        let left = counts[issue.counter].0;
        left == 0 || issue.ordered && o.age >= left
    }

    /// Finds the counts that are each just enough under one another. Should
    /// they swing, from the fourth round on they only fall.
    fn settle(&mut self, graphs: &[Cfg]) {
        let given: Vec<Counts> = (0..self.plan.len()).map(|k| written(self.f, k)).collect();
        for round in 0.. {
            let mut plan = given.clone();
            for g in graphs {
                visit(g, self, |k, state| {
                    tighten(&mut plan[k], &self.need(k, state))
                });
            }
            if round >= 4 {
                plan.iter_mut()
                    .zip(&self.plan)
                    .for_each(|(a, b)| tighten(a, b));
            }
            if plan == self.plan {
                return;
            }
            self.plan = plan;
        }
    }

    /// Has the Builder's loads that a loop touches land before it, not in it.
    fn hoist(&mut self, graphs: &[Cfg]) {
        for l in graphs.iter().flat_map(Cfg::loops) {
            let before =
                (0..l.items.start).filter(|&op| self.issues[op].is_some() && self.auto(op));
            let touched = before.filter(|&op| l.items.clone().any(|k| self.touches(k, op)));
            let touched: Vec<usize> = touched.collect();
            self.asks[l.items.start].extend(touched);
        }
    }
}

fn meet(a: &Range<Cell>, b: &Range<Cell>) -> bool {
    a.start < b.end && b.start < a.end
}

/// The counts an instruction itself waits to.
fn written(f: &Func, k: usize) -> Counts {
    let mut counts = [FREE; COUNTERS];
    let Some(i) = f.inst(k).filter(|i| i.op.is(Flag::Wait)) else {
        return counts;
    };
    for (c, counter) in f.target.counters.iter().enumerate() {
        let packed = i
            .fields
            .iter()
            .find(|x| Some(x.0.as_str()) == counter.field);
        let count = match (packed, i.args.first().map(|a| &a.arg)) {
            (Some((_, Field::Int(n))), _) | (None, Some(Arg::Int(n))) => *n as u32,
            _ => continue,
        };
        if counter.wait == i.op.name {
            counts[c].0 = count;
        }
    }
    counts
}

impl Flow for Flight<'_> {
    type State = Vec<Flying>;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Vec<Flying> {
        Vec::new()
    }

    fn join(&self, into: &mut Vec<Flying>, from: &Vec<Flying>, _: bool) -> bool {
        let mut changed = false;
        for o in from {
            match into.binary_search_by_key(&o.op, |x| x.op) {
                Ok(j) if into[j].age <= o.age => continue,
                Ok(j) => into[j].age = o.age,
                Err(j) => into.insert(j, *o),
            }
            changed = true;
        }
        changed
    }

    fn step(&self, k: usize, state: &mut Vec<Flying>) {
        let mut counts = self.need(k, state);
        tighten(&mut counts, &self.plan[k]);
        if counts != [FREE; COUNTERS] {
            state.retain(|o| !self.lands(o, &counts));
        }
        let Some(new) = &self.issues[k] else { return };
        // Of those nothing names, the last one stands for all.
        state.retain(|o| {
            let old = self.issue(o.op);
            o.op != k && (new.named || old.named || old.counter != new.counter)
        });
        if new.ordered {
            let same = state
                .iter_mut()
                .filter(|o| self.issue(o.op).counter == new.counter);
            same.for_each(|o| o.age += 1);
        }
        let at = state.partition_point(|o| o.op < k);
        state.insert(at, Flying { op: k, age: 0 });
    }
}

/// Findings, one for each cause.
type Found = BTreeMap<(usize, usize), Diag>;

impl Flight<'_> {
    /// The name of what `op` writes, at the cells of `at`.
    fn name(&self, op: usize, at: &Touch) -> String {
        let made = self.issue(op).writes.iter().find(|w| w.meets(at));
        self.f.name_of(op, made.unwrap_or(at))
    }

    /// The instructions that touch a register whose load may be in flight.
    fn late(&self, g: &Cfg, found: &mut Found) {
        let f = self.f;
        visit(g, self, |k, state| {
            let Some(i) = f.inst(k).filter(|_| !f.launch.ablated) else {
                return;
            };
            let flying = state.iter().filter(|o| !self.lands(o, &self.plan[k]));
            for o in flying.filter(|o| !self.auto(o.op)) {
                let writes = &self.issue(o.op).writes;
                let touched = self.touches[k]
                    .iter()
                    .find(|t| writes.iter().any(|w| w.meets(t)));
                let Some(touched) = touched else { continue };
                let load = f.inst(o.op).expect("an operation");
                let (name, loaded) = (f.name_of(k, touched), self.name(o.op, touched));
                let reads = f.uses(i).any(|t| t == *touched);
                let (verb, done) = if reads {
                    ("reads", "read")
                } else {
                    ("writes", "written")
                };
                let when = if o.op >= k { ", a trip earlier" } else { "" };
                let message = format!(
                    "`{}` {verb} `{name}` while its load is in flight",
                    i.op.name
                );
                found.entry((o.op, 0)).or_insert_with(|| {
                    Diag::new(Kind::Schedule, "missing-wait", i.loc, message)
                        .here(format!("{done} here"))
                        .label(load.loc, format!("`{loaded}` is loaded here{when}"))
                        .help(format!("wait before it: b.wait({loaded})"))
                });
            }
        });
    }

    /// The integer atomics that may tell other workgroups of float ones that have
    /// not landed: memory takes the two in any order.
    fn tickets(&self, g: &Cfg, found: &mut Found) {
        let f = self.f;
        let sums = |i: &Inst| i.op.is(Flag::FloatAtomic);
        visit(g, self, |k, state| {
            let global = |i: &&Inst| i.op.unit == Unit::Vmem && i.op.is(Flag::Atomic);
            let Some(ticket) = f.inst(k).filter(|i| global(i) && !sums(i)) else {
                return;
            };
            let mut flying = state.iter().filter(|o| !self.lands(o, &self.plan[k]));
            let sum = flying.find_map(|o| f.inst(o.op).filter(|i| sums(i)));
            let Some(sum) = sum.filter(|_| !f.launch.ablated) else {
                return;
            };
            let counter = f.target.counters[sum.op.counter.unwrap_or(0)].name;
            let message = format!("`{}` may be seen before the sums it counts", ticket.op.name);
            let diag = Diag::new(Kind::Schedule, "early-ticket", ticket.loc, message)
                .here("another workgroup may read them from here on")
                .label(sum.loc, format!("`{}` may be in flight", sum.op.name))
                .help(format!("wait before it: b.wait(\"{counter}\")"));
            found.entry((k, 2)).or_insert(diag);
        });
    }

    /// The waits that every trip of a loop makes longer than it needs, for
    /// the sake of the first: for an operation from before the loop, which no
    /// later trip has in flight.
    fn uneven(&self, g: &Cfg, found: &mut Found) {
        let f = self.f;
        let mut loops = g.loops();
        loops.retain(|l| {
            let head = &f.items[l.items.start].what;
            !matches!(head, What::Label { conservative, .. } if *conservative)
        });
        let mut lasting = vec![Vec::new(); loops.len()];
        visit(g, self, |k, state| {
            for (l, lasting) in loops.iter().zip(&mut lasting) {
                if l.back.contains(&k) {
                    lasting.extend(state.iter().map(|o| o.op));
                }
            }
        });
        visit(g, self, |k, state| {
            let around = |l: &(&Loop, &Vec<usize>)| l.0.items.contains(&k);
            let What::Wait(_) = f.items[k].what else {
                return;
            };
            for (l, lasting) in loops.iter().zip(&lasting).filter(around) {
                let later = |o: &&Flying| l.items.contains(&o.op) || lasting.contains(&o.op);
                let later: Vec<Flying> = state.iter().filter(later).copied().collect();
                let (first, later) = (self.need(k, state), self.need(k, &later));
                for (c, counter) in f.target.counters.iter().enumerate() {
                    let ((count, op), (then, _)) = (first[c], later[c]);
                    if count >= then {
                        continue;
                    }
                    let name = &counter.name;
                    let then = match then {
                        u32::MAX => format!("none has a `{name}` operation to wait for here"),
                        n => format!("they may leave {n} `{name}` operations in flight"),
                    };
                    let what = self.issue(op).writes.first();
                    let what = what.map_or("...".into(), |t| self.name(op, t));
                    let message = "every trip of a loop waits for what only its first one needs";
                    let diag = Diag::new(Kind::Schedule, "uneven-wait", f.items[k].loc, message)
                        .here(format!("leaves {count} `{name}` operations in flight"))
                        .label(f.items[op].loc, "for this one, from before the loop")
                        .label(f.items[l.items.start].loc, "the loop")
                        .note(format!("on later trips: {then}"))
                        .help(format!("wait before the loop: b.wait({what})"))
                        .help("or give the first trip its own copy: b.loop(..., peel=1)")
                        .help("or keep the longer wait: b.loop(..., conservative=True)");
                    found.entry((k, 1)).or_insert(diag);
                }
            }
        });
    }

    /// The waits for something no operation of the kernel does.
    fn idle(&self) -> Vec<Diag> {
        let f = self.f;
        let mut diags = Vec::new();
        for item in &f.items {
            let What::Wait(w) = &item.what else { continue };
            let done =
                |w: Wait| (0..f.items.len()).any(|k| self.issues[k].is_some() && self.names(&w, k));
            let regs = w.regs.iter().map(|&r| {
                let one = Wait {
                    regs: vec![r],
                    ..Wait::default()
                };
                (one, format!("`{}`, which no load writes", f.reg_name(r)))
            });
            let tags = w.tags.iter().map(|t| {
                let one = Wait {
                    tags: vec![t.clone()],
                    ..Wait::default()
                };
                (one, format!("the tag `{t}`, which no operation has"))
            });
            let regions = w.regions.iter().map(|&r| {
                let one = Wait {
                    regions: vec![r],
                    ..Wait::default()
                };
                let name = &f.launch.regions[r].name;
                (one, format!("`{name}`, which no LDS operation touches"))
            });
            for (_, what) in regs
                .chain(tags)
                .chain(regions)
                .filter(|(one, _)| !f.launch.ablated && !done(one.clone()))
            {
                let message = format!("a wait for {what}");
                diags.push(Diag::new(Kind::Schedule, "idle-wait", item.loc, message));
            }
        }
        diags
    }
}

/// Puts the planned waits in place of the author's, neighbours merged.
fn write(f: &mut Func, plan: &[Counts]) {
    let mut new = Vec::new();
    let mut counts = [FREE; COUNTERS];
    let mut texts: Vec<&str> = Vec::new();
    for (k, item) in f.items.iter().enumerate() {
        let given = written(f, k) != [FREE; COUNTERS];
        let text = match &item.what {
            What::Wait(_) => Some(item.text.as_str()),
            // The Builder's: what it loaded.
            _ => plan[k]
                .iter()
                .filter_map(|c| f.inst(c.1))
                .map(|i| i.comment.as_str())
                .next(),
        };
        if plan[k] != [FREE; COUNTERS] && !given {
            tighten(&mut counts, &plan[k]);
            texts.extend(text.filter(|t| !t.is_empty() && !texts.contains(t)));
        }
        if matches!(item.what, What::Inst(_) | What::Label { .. }) {
            let text = std::mem::take(&mut texts).join(", ");
            new.extend(
                instructions(f, &counts, item.loc, &text)
                    .into_iter()
                    .map(|w| (k, w)),
            );
            counts = [FREE; COUNTERS];
        }
    }
    f.insert(new);
    f.items.retain(|i| !matches!(i.what, What::Wait(_)));
}

/// The instructions that wait to `counts`: one for each counter, or one for
/// those that share it.
fn instructions(f: &Func, counts: &Counts, loc: u32, text: &str) -> Vec<Item> {
    let mut out: Vec<Item> = Vec::new();
    for (counter, &(count, _)) in f.target.counters.iter().zip(counts) {
        if count == FREE.0 {
            continue;
        }
        let field = counter
            .field
            .map(|n| (n.to_owned(), Field::Int(count.into())));
        if let (Some(field), Some(What::Inst(i))) = (&field, out.last_mut().map(|i| &mut i.what)) {
            i.fields.push(field.clone());
            continue;
        }
        let args = if field.is_some() {
            vec![]
        } else {
            vec![Arg::Int(count.into())]
        };
        let op = f
            .target
            .op(counter.wait, args.len(), &[])
            .expect("the target has it");
        let mut item = Item::inst(op, args, loc, text);
        if let What::Inst(i) = &mut item.what {
            i.fields.extend(field);
        }
        out.push(item);
    }
    out
}

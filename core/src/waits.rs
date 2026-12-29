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
use crate::flow::{sooner, visit, Cfg, Flow, Loop, Since, Way};
use crate::ir::{meet, Arg, Cells, Field, Func, Inst, Item, Reg, Wait, What};
use crate::table::{Flag, Unit, COUNTERS};

/// Per counter, how many operations a wait leaves and the operation that
/// forbids more. [`FREE`]: any number.
type Counts = [(u32, usize); COUNTERS];

const FREE: Counts = [(u32::MAX, usize::MAX); COUNTERS];

fn tighten(a: &mut Counts, b: &Counts) {
    a.iter_mut().zip(b).for_each(|(a, b)| *a = (*a).min(*b));
}

/// What an operation does to a counter.
struct Issue {
    /// Its item.
    item: usize,
    counter: usize,
    /// It lands before those issued after it.
    ordered: bool,
    /// The registers it writes as it lands.
    writes: Vec<Cells>,
    /// A wait can name it, or a finding.
    named: bool,
}

/// The operations in flight in a kernel, by their place in `issues`, and the
/// fewest of its counter issued since each, on any path: its age. One that
/// counts on two is there twice.
pub struct Flight<'a> {
    f: &'a Func,
    issues: Vec<Issue>,
    /// Per item, its place there.
    of: Vec<Range<usize>>,
    /// Per item, what it reads and writes.
    touches: Vec<Vec<Cells>>,
    /// Per item, the operations the Builder needs landed before it.
    asks: Vec<Vec<usize>>,
    /// The loops, by their labels.
    loops: BTreeMap<usize, Range<usize>>,
    /// Per item, what is waited for before it.
    plan: Vec<Counts>,
}

/// Replaces the waits of `f` by instructions that wait no longer than each
/// must, and finds the instructions that come before their data. `graphs` are
/// `f`'s, and no longer once this returns nothing.
pub fn place(f: &mut Func, graphs: &[Cfg]) -> Vec<Diag> {
    let mut flight = Flight::new(f);
    flight.ask(graphs);
    flight.settle(graphs);
    let mut found = Found::new();
    for g in graphs {
        visit(g, &flight, |k, state| {
            if let Some(i) = flight.f.inst(k).filter(|_| !flight.f.launch.ablated) {
                flight.late(k, i, state, &mut found);
                flight.ticket(k, i, state, &mut found);
            }
        });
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
        let (mut issues, mut of) = (Vec::new(), Vec::new());
        for k in 0..f.items.len() {
            let first = issues.len();
            if let Some(i) = f.inst(k) {
                let writes: Vec<Cells> = f.defs(i).map(|t| t.cells).collect();
                let named = i.access.is_some() || i.tag.is_some() || i.op.is(Flag::FloatAtomic);
                let counters = i.op.counter.into_iter().chain(i.op.also);
                issues.extend(counters.map(|counter| Issue {
                    item: k,
                    counter,
                    ordered: !i.op.is(Flag::Unordered),
                    named: named || !writes.is_empty(),
                    writes: writes.clone(),
                }));
            }
            of.push(first..issues.len());
        }
        let touches = |k| {
            let i = f.inst(k).into_iter();
            i.flat_map(|i| f.uses(i).chain(f.defs(i)))
                .map(|t| t.cells)
                .collect()
        };
        let n = f.items.len();
        Flight {
            f,
            issues,
            of,
            touches: (0..n).map(touches).collect(),
            asks: vec![Vec::new(); n],
            loops: BTreeMap::new(),
            plan: (0..n).map(|k| written(f, k)).collect(),
        }
    }

    /// The instruction of `op`.
    fn inst(&self, op: usize) -> &Inst {
        let i = self.f.inst(self.issues[op].item);
        i.expect("an operation is an instruction")
    }

    /// The item of `op`, as a state has it.
    pub fn item(&self, op: usize) -> usize {
        self.issues[op].item
    }

    /// What of item `k`'s registers lands with `op`.
    fn touched(&self, k: usize, op: usize) -> Option<&Cells> {
        let writes = &self.issues[op].writes;
        self.touches[k]
            .iter()
            .find(|t| writes.iter().any(|w| meet(w, t)))
    }

    /// Whether `op` writes a register as it lands.
    fn writes(&self, op: usize, r: Reg) -> bool {
        self.issues[op]
            .writes
            .iter()
            .any(|w| meet(w, &self.f.cells(r)))
    }

    /// Whether `op` is on an LDS region.
    fn on(&self, op: usize, region: usize) -> bool {
        let access = self.inst(op).access.as_ref();
        access.is_some_and(|a| self.f.within(a.region, region))
    }

    fn tagged(&self, op: usize, tag: &str) -> bool {
        self.inst(op).tag.as_deref() == Some(tag)
    }

    /// What must be waited for before item `k`: what its wait names, and what the
    /// Builder needs.
    fn need(&self, k: usize, state: &Since) -> Counts {
        let mut counts = FREE;
        let wait = match &self.f.items[k].what {
            What::Wait(w) => Some(w),
            _ if self.asks[k].is_empty() => return counts,
            _ => None,
        };
        for (&op, &age) in state {
            let issue = &self.issues[op];
            let named = |w: &Wait| {
                w.regs.iter().any(|&r| self.writes(op, r))
                    || w.regions.iter().any(|&r| self.on(op, r))
                    || w.tags.iter().any(|t| self.tagged(op, t))
            };
            let age = if issue.ordered { age } else { 0 };
            let count = match wait {
                _ if self.asks[k].contains(&op) || wait.is_some_and(named) => age,
                Some(w) if w.counts(self.f.target, issue.counter) => w.left.unwrap_or(age),
                _ => continue,
            };
            let most = self.f.target.counters[issue.counter].max;
            counts[issue.counter] = counts[issue.counter].min((count.min(most), issue.item));
        }
        counts
    }

    /// Whether the Builder made `op` itself and lands it where it is touched.
    fn auto(&self, op: usize) -> bool {
        self.inst(op).auto
    }

    /// Whether waiting to `counts` lands `op`. One too many for its counter would have waited for
    /// it to land.
    fn lands(&self, op: usize, age: u32, counts: &Counts) -> bool {
        let issue = &self.issues[op];
        let most = self.f.target.counters[issue.counter].max;
        let left = counts[issue.counter].0.min(most);
        left == 0 || issue.ordered && age >= left
    }

    /// The operations still in flight at item `k`, its waits done.
    fn flying<'s>(&'s self, k: usize, state: &'s Since) -> impl Iterator<Item = usize> + 's {
        let left = state
            .iter()
            .filter(move |(&op, &age)| !self.lands(op, age, &self.plan[k]));
        left.map(|(&op, _)| op)
    }

    /// Finds the counts that are each just enough under one another. Should
    /// they swing, from the fourth round on they only fall.
    fn settle(&mut self, graphs: &[Cfg]) {
        let given = self.plan.clone();
        for round in 0.. {
            let mut plan = if round < 4 {
                given.clone()
            } else {
                self.plan.clone()
            };
            for g in graphs {
                visit(g, self, |k, state| {
                    tighten(&mut plan[k], &self.need(k, state))
                });
            }
            if plan == self.plan {
                return;
            }
            self.plan = plan;
        }
    }

    /// Has the Builder's loads land where they are first touched, but before a
    /// loop that touches them, not in it.
    fn ask(&mut self, graphs: &[Cfg]) {
        let n = self.f.items.len();
        let all = 0..self.issues.len();
        let autos: Vec<usize> = all.filter(|&op| self.auto(op)).collect();
        for k in 0..n {
            let touched = autos.iter().filter(|&&op| self.touched(k, op).is_some());
            self.asks[k] = touched.copied().collect();
        }
        for l in graphs.iter().flat_map(Cfg::loops) {
            let touched = self.asks[l.items.clone()].iter().flatten();
            let before: Vec<usize> = touched
                .filter(|&&op| self.issues[op].item < l.items.start)
                .copied()
                .collect();
            self.asks[l.items.start].extend(before);
            self.loops.insert(l.items.start, l.items);
        }
    }
}

/// The counts an instruction itself waits to.
fn written(f: &Func, k: usize) -> Counts {
    let mut counts = FREE;
    if let Some(i) = f.inst(k).filter(|i| i.op.is(Flag::Wait)) {
        let given = counts.iter_mut().zip(f.target.leaves(i));
        given.for_each(|(count, n)| count.0 = n.unwrap_or(count.0));
    }
    counts
}

impl Flow for Flight<'_> {
    type State = Since;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Since {
        Since::new()
    }

    fn join(&self, into: &mut Since, from: &Since, _: bool) -> bool {
        sooner(into, from)
    }

    fn step(&self, k: usize, state: &mut Since) {
        let mut counts = self.need(k, state);
        tighten(&mut counts, &self.plan[k]);
        // A wait at a loop's label is before it: its trips do not come by.
        let own = |op| {
            self.loops
                .get(&k)
                .is_some_and(|l| l.contains(&self.item(op)))
        };
        state.retain(|&op, age| own(op) || !self.lands(op, *age, &counts));
        for n in self.of[k].clone() {
            let new = &self.issues[n];
            // Of those nothing names, the last one stands for all.
            state.retain(|&op, age| {
                let old = &self.issues[op];
                let same = old.counter == new.counter;
                *age += u32::from(same && new.ordered);
                new.named || old.named || !same
            });
            state.insert(n, 0);
        }
    }
}

/// Findings, one for each cause.
type Found = BTreeMap<(usize, usize), Diag>;

impl Flight<'_> {
    /// The registers item `k` touches while their load may be in flight, and that load's item.
    fn early<'s>(&'s self, k: usize, state: &'s Since) -> impl Iterator<Item = (usize, &'s Cells)> {
        let flying = self.flying(k, state).filter(|&op| !self.auto(op));
        flying.filter_map(move |op| Some((self.issues[op].item, self.touched(k, op)?)))
    }

    /// For code whose waits are instructions, each touch of a register that may be before its load
    /// has landed: the item, the load's, and the register's cells.
    pub fn missing(&self, g: &Cfg) -> Vec<(usize, usize, Cells)> {
        let mut found = BTreeMap::new();
        visit(g, self, |k, state| {
            for (op, cells) in self.early(k, state).filter(|e| !self.follows(k, e.0, e.1)) {
                found.entry(op).or_insert((k, op, cells.clone()));
            }
        });
        found.into_values().collect()
    }

    /// Whether item `k` only loads `cells` as the load at item `op` does, and lands after it or in
    /// the other half of them.
    fn follows(&self, k: usize, op: usize, cells: &Cells) -> bool {
        let [new, old] = [k, op].map(|k| self.f.inst(k).expect("an instruction"));
        let loads = matches!(new.op.unit, Unit::Vmem | Unit::Ds) && new.op.unit == old.op.unit;
        let halves = new.op.is(Flag::Partial) && old.op.is(Flag::Partial);
        let after = self.f.target.loads_in_order || halves;
        loads && after && !self.f.uses(new).any(|t| meet(&t.cells, cells))
    }

    /// The registers `i`, item `k`, touches while their load may be in flight.
    fn late(&self, k: usize, i: &Inst, state: &Since, found: &mut Found) {
        let f = self.f;
        for (op, touched) in self.early(k, state) {
            let (name, loaded) = (f.name(k, touched), f.name(op, touched));
            let (verb, done) = match f.uses(i).any(|t| t.cells == *touched) {
                true => ("reads", "read"),
                false => ("writes", "written"),
            };
            let when = if op >= k { ", a trip earlier" } else { "" };
            let message = format!(
                "`{}` {verb} `{name}` while its load is in flight",
                i.op.name
            );
            let diag = Diag::new(Kind::Schedule, "missing-wait", i.loc, message)
                .here(format!("{done} here"))
                .label(f.items[op].loc, format!("`{loaded}` is loaded here{when}"))
                .help(format!("wait before it: b.wait({loaded})"));
            found.entry((op, 0)).or_insert(diag);
        }
    }

    /// The float atomics not landed when `i`, an integer one, may tell other
    /// workgroups of them: memory takes the two in any order.
    fn ticket(&self, k: usize, i: &Inst, state: &Since, found: &mut Found) {
        let sums = |i: &Inst| i.op.is(Flag::FloatAtomic);
        if i.op.unit != Unit::Vmem || !i.op.is(Flag::Atomic) || sums(i) {
            return;
        }
        let mut flying = self.flying(k, state).map(|op| self.inst(op));
        let sum = flying.find(|i| sums(i));
        let Some(sum) = sum else { return };
        let counter = self.f.target.counters[sum.op.counter.unwrap_or(0)].name;
        let message = format!("`{}` may be seen before the sums it counts", i.op.name);
        let diag = Diag::new(Kind::Schedule, "early-ticket", i.loc, message)
            .here("another workgroup may read them from here on")
            .label(sum.loc, format!("`{}` may be in flight", sum.op.name))
            .help(format!("wait before it: b.wait(\"{counter}\")"));
        found.entry((k, 2)).or_insert(diag);
    }

    /// The waits that every trip of a loop makes longer than it needs, for
    /// the sake of the first: for an operation from before the loop, which no
    /// later trip has in flight.
    fn uneven(&self, g: &Cfg, found: &mut Found) {
        let f = self.f;
        let kept = |l: &Loop| {
            let head = &f.items[l.items.start].what;
            matches!(head, What::Label { conservative, .. } if *conservative)
        };
        // Each loop, and what its trips leave in flight.
        let loops = g.loops().into_iter().filter(|l| !kept(l));
        let mut loops: Vec<(Loop, Vec<usize>)> = loops.map(|l| (l, Vec::new())).collect();
        visit(g, self, |k, state| {
            for (_, lasting) in loops.iter_mut().filter(|l| l.0.back.contains(&k)) {
                lasting.extend(state.keys());
            }
        });
        visit(g, self, |k, state| {
            let What::Wait(_) = f.items[k].what else {
                return;
            };
            for (l, lasting) in loops.iter().filter(|l| l.0.items.contains(&k)) {
                let mut later = state.clone();
                later.retain(|op, _| {
                    l.items.contains(&self.issues[*op].item) || lasting.contains(op)
                });
                let counts = self.need(k, state).into_iter().zip(self.need(k, &later));
                let mut counts = counts.zip(f.target.counters);
                let Some((((count, op), (then, _)), counter)) =
                    counts.find(|((first, later), _)| first.0 < later.0)
                else {
                    continue;
                };
                let name = counter.name;
                let then = match then {
                    u32::MAX => format!("none has a `{name}` operation to wait for here"),
                    n => format!("they may leave {n} `{name}` operations in flight"),
                };
                let writes = f.inst(op).and_then(|i| f.defs(i).next());
                let what = writes.map(|w| f.name(op, &w.cells));
                let what = what.unwrap_or("...".into());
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
        });
    }

    /// What the waits name that no operation of the kernel is.
    fn idle(&self) -> Vec<Diag> {
        let f = self.f;
        let ops = 0..self.issues.len();
        let mut diags = Vec::new();
        for item in f.items.iter().filter(|_| !f.launch.ablated) {
            let What::Wait(w) = &item.what else { continue };
            let regs = w
                .regs
                .iter()
                .filter(|&&r| !ops.clone().any(|op| self.writes(op, r)));
            let regs = regs.map(|&r| format!("`{}`, which no load writes", f.reg_name(r)));
            let regions = w
                .regions
                .iter()
                .filter(|&&r| !ops.clone().any(|op| self.on(op, r)));
            let regions = regions.map(|&r| &f.launch.regions[r].name);
            let regions = regions.map(|r| format!("`{r}`, which no LDS operation touches"));
            let tags = w
                .tags
                .iter()
                .filter(|t| !ops.clone().any(|op| self.tagged(op, t)));
            let tags = tags.map(|t| format!("the tag `{t}`, which no operation has"));
            diags.extend(regs.chain(regions).chain(tags).map(|what| {
                let message = format!("a wait for {what}");
                Diag::new(Kind::Schedule, "idle-wait", item.loc, message)
            }));
        }
        diags
    }
}

/// Puts the planned waits in place of the author's, neighbours merged.
fn write(f: &mut Func, plan: &[Counts]) {
    let mut new = Vec::new();
    let mut counts = FREE;
    let mut texts: Vec<&str> = Vec::new();
    for (k, item) in f.items.iter().enumerate() {
        if plan[k] != FREE && written(f, k) == FREE {
            tighten(&mut counts, &plan[k]);
            let text = match &item.what {
                What::Wait(_) => item.text.as_str(),
                // The Builder's: what it loaded.
                _ => plan[k]
                    .iter()
                    .find_map(|c| f.inst(c.1))
                    .map_or("", |i| &i.comment),
            };
            texts.extend(Some(text).filter(|t| !t.is_empty() && !texts.contains(t)));
        }
        if matches!(item.what, What::Inst(_) | What::Label { .. }) {
            let waits = instructions(f, &counts, item.loc, &texts.join(", "));
            new.extend(waits.into_iter().map(|w| (k, w)));
            (counts, texts) = (FREE, Vec::new());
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
        let (n, wait) = (i64::from(count), counter.wait);
        match (counter.field, out.last_mut().map(|i| &mut i.what)) {
            _ if count == FREE[0].0 => {}
            (Some(field), Some(What::Inst(i))) => i.fields.push((field.into(), Field::Int(n))),
            (Some(field), _) => {
                let mut item = Item::new(f.target, wait, Vec::new(), loc, text);
                if let What::Inst(i) = &mut item.what {
                    i.fields.push((field.into(), Field::Int(n)));
                }
                out.push(item);
            }
            (None, _) => out.push(Item::new(f.target, wait, vec![Arg::Int(n)], loc, text)),
        }
    }
    out
}

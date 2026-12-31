//! Control flow and the one dataflow solver every analysis uses.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use crate::diag::{Diag, Kind};
use crate::ir::{Arg, Func, What};
use crate::table::Flag;

/// A kernel's basic blocks, in stream order.
#[derive(Debug)]
pub struct Cfg {
    /// Each block's items.
    pub blocks: Vec<Range<usize>>,
    /// Each block's successors.
    pub succ: Vec<Vec<usize>>,
    /// Each block's predecessors, of those reached from the entry.
    pub pred: Vec<Vec<usize>>,
    /// The blocks reached from the entry, in reverse postorder.
    pub order: Vec<usize>,
}

impl Cfg {
    /// The blocks of `f`, on the paths of one wave of the workgroup or, with
    /// none, of any.
    pub fn new(f: &Func, wave: Option<u32>) -> Result<Cfg, Vec<Diag>> {
        let n = f.items.len();
        let mut starts = BTreeSet::from([0]);
        let mut labels = HashMap::new();
        let mut errors = Vec::new();
        for (k, item) in f.items.iter().enumerate() {
            match &item.what {
                What::Label { name, .. } => {
                    starts.insert(k);
                    if let Some(first) = labels.insert(name.as_str(), k) {
                        let message = format!("label `{name}` is placed twice");
                        let diag = Diag::new(Kind::Schedule, "duplicate-label", item.loc, message);
                        errors.push(diag.label(f.items[first].loc, "first placed here"));
                    }
                }
                What::Inst(i) if i.op.is(Flag::Branch) || i.op.is(Flag::End) => {
                    starts.insert(k + 1);
                }
                _ => {}
            }
        }
        let starts: Vec<usize> = starts.into_iter().filter(|&s| s < n).collect();
        let ends = starts.iter().skip(1).copied().chain([n]);
        let blocks: Vec<Range<usize>> = starts.iter().zip(ends).map(|(&a, z)| a..z).collect();
        let mut succ = vec![Vec::new(); blocks.len()];
        for (b, items) in blocks.iter().enumerate() {
            let last = f.inst(items.end - 1);
            let branch = last.filter(|i| i.op.is(Flag::Branch));
            let leaves = branch.or(last.filter(|i| i.op.is(Flag::End)));
            let forced = leaves.and_then(|i| Some(i.waves? >> wave? & 1 == 1));
            let falls = leaves.is_none_or(|i| !i.op.is(Flag::Always)) && forced != Some(true);
            if falls && b + 1 < blocks.len() {
                succ[b].push(b + 1);
            }
            let Some(i) = branch.filter(|_| forced != Some(false)) else {
                continue;
            };
            for to in i.args.iter().filter_map(|o| {
                if let Arg::Label(to) = &o.arg {
                    Some(to)
                } else {
                    None
                }
            }) {
                match labels.get(to.as_str()) {
                    Some(k) => succ[b].push(starts.partition_point(|s| s <= k) - 1),
                    None => {
                        let message = format!("no label `{to}` in this kernel");
                        errors.push(Diag::new(Kind::Schedule, "unknown-label", i.loc, message));
                    }
                }
            }
        }
        if !errors.is_empty() {
            return Err(errors);
        }
        let order = reverse_postorder(&succ);
        let mut pred = vec![Vec::new(); blocks.len()];
        for &b in &order {
            succ[b].iter().for_each(|&s| pred[s].push(b));
        }
        Ok(Cfg {
            blocks,
            succ,
            pred,
            order,
        })
    }

    /// The loops.
    pub fn loops(&self) -> Vec<Loop> {
        let of = |&head: &usize| {
            let back = self.pred[head].iter();
            let back = back.filter(|&&p| self.closes(p, head));
            let back: Vec<usize> = back.map(|&p| self.blocks[p].end - 1).collect();
            let items = self.blocks[head].start..*back.iter().max()? + 1;
            Some(Loop { items, back })
        };
        self.order.iter().filter_map(of).collect()
    }

    /// The block of item `k`.
    pub fn block(&self, k: usize) -> usize {
        self.blocks.partition_point(|b| b.start <= k) - 1
    }

    /// The blocks reached from `from`, itself included, not going into `stop`.
    pub fn reach(&self, from: impl IntoIterator<Item = usize>, stop: &Bits) -> Vec<usize> {
        let (mut seen, mut next) = (stop.clone(), Vec::from_iter(from));
        let mut all = Vec::new();
        while let Some(b) = next.pop() {
            if !seen.has(b as u32) {
                seen.add(b as u32..b as u32 + 1);
                next.extend(&self.succ[b]);
                all.push(b);
            }
        }
        all
    }

    /// Whether the edge `from -> to` closes a loop.
    pub fn closes(&self, from: usize, to: usize) -> bool {
        to <= from
    }
}

/// A loop.
#[derive(Clone, Debug)]
pub struct Loop {
    /// Its items, from its head to its last branch back.
    pub items: Range<usize>,
    /// The items that go back to its head.
    pub back: Vec<usize>,
}

/// The graphs to analyze `f` on: one per class of waves that takes its own
/// path through the wave blocks, or one for every wave at once.
pub fn graphs(f: &Func) -> Result<Vec<Cfg>, Vec<Diag>> {
    match f.launch.by_wave {
        true => Ok(paths(f)?.into_iter().map(|p| p.1).collect()),
        false => Ok(vec![Cfg::new(f, None)?]),
    }
}

/// The waves that take the same path through the wave blocks, a bit each, and
/// the graph of their path, for each such class.
pub fn paths(f: &Func) -> Result<Vec<(u64, Cfg)>, Vec<Diag>> {
    let skips: Vec<u64> = f.insts().filter_map(|(_, i)| i.waves).collect();
    let mut classes = BTreeMap::<Vec<u64>, u64>::new();
    for w in 0..f.launch.wgsize.div_ceil(f.target.wave).max(1) {
        let path = skips.iter().map(|s| s >> w & 1).collect();
        *classes.entry(path).or_default() |= 1 << w;
    }
    let path = |waves: u64| Ok((waves, Cfg::new(f, Some(waves.trailing_zeros()))?));
    classes.into_values().map(path).collect()
}

fn reverse_postorder(succ: &[Vec<usize>]) -> Vec<usize> {
    let mut order = Vec::new();
    let mut seen = vec![false; succ.len()];
    let mut stack = Vec::new();
    if !succ.is_empty() {
        seen[0] = true;
        stack.push((0, 0));
    }
    while let Some((b, next)) = stack.pop() {
        match succ[b].get(next) {
            Some(&s) => {
                stack.push((b, next + 1));
                if !std::mem::replace(&mut seen[s], true) {
                    stack.push((s, 0));
                }
            }
            None => order.push(b),
        }
    }
    order.reverse();
    order
}

/// Which way facts flow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// From the entry.
    Forward,
    /// From the ends.
    Backward,
}

/// A dataflow problem. A state is a point of a lattice of finite height (or
/// `join` widens): `join` only ever moves it one way.
pub trait Flow {
    /// What is known at a point.
    type State: Clone;
    /// Which way it flows.
    const WAY: Way;
    /// What is known at the entry (forward) or at an end (backward).
    fn boundary(&self) -> Self::State;
    /// Joins `from` into `into`; whether that changed it. `closes`: over a
    /// loop's back edge.
    fn join(&self, into: &mut Self::State, from: &Self::State, closes: bool) -> bool;
    /// Item `k`'s effect.
    fn step(&self, k: usize, state: &mut Self::State);
    /// What goes along the edge from block `from` to `to`, of what is known at its end; none if
    /// nothing does.
    fn along<'s>(
        &self,
        _g: &Cfg,
        _edge: (usize, usize),
        state: &'s Self::State,
    ) -> Option<Cow<'s, Self::State>> {
        Some(Cow::Borrowed(state))
    }
}

/// Per block, what is known where the flow enters it (its start going
/// forward, its end going backward); none for a block it never reaches.
pub fn solve<F: Flow>(g: &Cfg, flow: &F) -> Vec<Option<F::State>> {
    let mut states: Vec<Option<F::State>> = vec![None; g.blocks.len()];
    let mut dirty = vec![false; g.blocks.len()];
    let mut order = g.order.clone();
    let (next, last) = match F::WAY {
        Way::Forward => (&g.succ, &g.pred),
        Way::Backward => {
            order.reverse();
            (&g.pred, &g.succ)
        }
    };
    let (ends, rest): (Vec<usize>, Vec<usize>) = order.iter().partition(|&&b| match F::WAY {
        Way::Forward => b == 0,
        Way::Backward => last[b].is_empty(),
    });
    // Going backward, a loop that no end is reached from is one itself. (Going forward, no edge that
    // is taken leads to the rest.)
    let rest = rest.into_iter().filter(|_| F::WAY == Way::Backward);
    for start in ends.into_iter().chain(rest) {
        if states[start].is_none() {
            states[start] = Some(flow.boundary());
            dirty[start] = true;
        }
        while dirty.contains(&true) {
            for &b in &order {
                if !std::mem::take(&mut dirty[b]) || next[b].is_empty() {
                    continue;
                }
                let mut out = states[b].clone().expect("a dirty block has a state");
                walk(g, flow, b, &mut out, |_, _| {});
                for &t in &next[b] {
                    let (from, to) = if F::WAY == Way::Forward {
                        (b, t)
                    } else {
                        (t, b)
                    };
                    let closes = g.closes(from, to);
                    let Some(state) = flow.along(g, (from, to), &out) else {
                        continue;
                    };
                    dirty[t] |= match &mut states[t] {
                        Some(s) => flow.join(s, &state, closes),
                        none => none.replace(state.into_owned()).is_none(),
                    };
                }
            }
        }
    }
    states
}

/// Runs `state` through block `b`, showing `see` the state each item is met
/// in, before its effect.
pub fn walk<F: Flow>(
    g: &Cfg,
    flow: &F,
    b: usize,
    state: &mut F::State,
    mut see: impl FnMut(usize, &F::State),
) {
    let mut item = |k: usize| {
        see(k, state);
        flow.step(k, state);
    };
    match F::WAY {
        Way::Forward => g.blocks[b].clone().for_each(&mut item),
        Way::Backward => g.blocks[b].clone().rev().for_each(&mut item),
    }
}

/// Solves `flow` and shows `see` the state each item is met in.
pub fn visit<F: Flow>(g: &Cfg, flow: &F, see: impl FnMut(usize, &F::State)) {
    show(g, flow, solve(g, flow), see);
}

/// Shows `see` the state each item is met in, by what [`solve`] found.
pub fn show<F: Flow>(
    g: &Cfg,
    flow: &F,
    states: Vec<Option<F::State>>,
    mut see: impl FnMut(usize, &F::State),
) {
    for (b, state) in states.into_iter().enumerate() {
        if let Some(mut state) = state {
            walk(g, flow, b, &mut state, &mut see);
        }
    }
}

/// How long ago some items came, on the shortest path from each: in their order.
#[derive(Clone, Debug, Default)]
pub struct Since {
    now: i64,
    /// The items, and when each came.
    came: Vec<(usize, i64)>,
    /// None came before it.
    first: i64,
}

impl Since {
    /// The items, and how long ago each came.
    pub fn iter(&self) -> impl Iterator<Item = (usize, u32)> + '_ {
        let age = |&(k, at): &(usize, i64)| (k, (self.now - at) as u32);
        self.came.iter().map(age)
    }

    /// So much later.
    pub fn pass(&mut self, time: u32) {
        self.now += i64::from(time);
    }

    /// Item `k` came just now.
    pub fn insert(&mut self, k: usize) {
        match self.came.binary_search_by_key(&k, |x| x.0) {
            Ok(at) => self.came[at].1 = self.now,
            Err(at) => self.came.insert(at, (k, self.now)),
        }
    }

    /// Lets go of the items that `keep`, told how long ago each came, does not want.
    pub fn retain(&mut self, mut keep: impl FnMut(usize, u32) -> bool) {
        let now = self.now;
        self.came.retain(|&(k, at)| keep(k, (now - at) as u32));
        self.first = self.came.iter().map(|x| x.1).min().unwrap_or(now);
    }

    /// Whether some may have come `age` or longer ago.
    pub fn reaches(&self, age: u32) -> bool {
        !self.came.is_empty() && self.now - self.first >= i64::from(age)
    }

    /// Joins `from` into it; whether that changed it.
    pub fn sooner(&mut self, from: &Since) -> bool {
        let (mut changed, mut at) = (false, 0);
        let mut new = Vec::new();
        for &(k, when) in &from.came {
            let when = when - from.now + self.now;
            at += self.came[at..].iter().take_while(|x| x.0 < k).count();
            match self.came.get_mut(at) {
                Some(known) if known.0 == k => {
                    changed |= known.1 < when;
                    known.1 = known.1.max(when);
                }
                _ => new.push((k, when)),
            }
        }
        if new.is_empty() {
            return changed;
        }
        self.came.append(&mut new);
        self.came.sort_unstable_by_key(|x| x.0); // (two runs, each in order)
        self.first = self.came.iter().map(|x| x.1).min().unwrap_or(self.now);
        true
    }
}

/// The items that came last of those `is` picks, none where none came yet.
pub struct Last<P: Fn(usize) -> bool> {
    /// Whether it is one.
    pub is: P,
}

impl<P: Fn(usize) -> bool> Flow for Last<P> {
    type State = BTreeSet<Option<usize>>;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Self::State {
        BTreeSet::from([None])
    }

    fn join(&self, into: &mut Self::State, from: &Self::State, _: bool) -> bool {
        let had = into.len();
        into.extend(from);
        into.len() > had
    }

    fn step(&self, k: usize, state: &mut Self::State) {
        if (self.is)(k) {
            *state = BTreeSet::from([Some(k)]);
        }
    }
}

/// A range as words of a [`Bits`] and the bits it has of each.
fn spread(ks: Range<u32>) -> impl Iterator<Item = (usize, u64)> {
    let words = ks.start / 64..ks.end.div_ceil(64).max(ks.start / 64);
    words.map(move |w| {
        let from = ks.start.max(w * 64) % 64;
        let to = ks.end.min(w * 64 + 64) - w * 64;
        (w as usize, u64::MAX << from & u64::MAX >> (64 - to))
    })
}

/// A set of small numbers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bits(Vec<u64>);

impl Bits {
    /// An empty set of numbers below `n`.
    pub fn new(n: usize) -> Bits {
        Bits(vec![0; n.div_ceil(64)])
    }

    /// Whether `k` is in it.
    pub fn has(&self, k: u32) -> bool {
        self.0[k as usize / 64] >> (k % 64) & 1 == 1
    }

    /// Adds `ks`.
    pub fn add(&mut self, ks: Range<u32>) {
        spread(ks).for_each(|(w, m)| self.0[w] |= m);
    }

    /// Takes `ks` out.
    pub fn cut(&mut self, ks: Range<u32>) {
        spread(ks).for_each(|(w, m)| self.0[w] &= !m);
    }

    /// Whether any of `ks` is in it.
    pub fn any(&self, ks: Range<u32>) -> bool {
        spread(ks).any(|(w, m)| self.0[w] & m != 0)
    }

    /// Adds `other`; whether that changed it.
    pub fn or(&mut self, other: &Bits) -> bool {
        self.merge(other, |a, b| a | b)
    }

    /// Keeps what `other` has too; whether that changed it.
    pub fn and(&mut self, other: &Bits) -> bool {
        self.merge(other, |a, b| a & b)
    }

    /// Takes out what `other` has.
    pub fn without(&mut self, other: &Bits) {
        self.merge(other, |a, b| a & !b);
    }

    /// Whether the two have one in common.
    pub fn meets(&self, other: &Bits) -> bool {
        self.0.iter().zip(&other.0).any(|(a, b)| a & b != 0)
    }

    fn merge(&mut self, other: &Bits, f: impl Fn(u64, u64) -> u64) -> bool {
        let mut changed = false;
        for (a, &b) in self.0.iter_mut().zip(&other.0) {
            let new = f(*a, b);
            changed |= new != *a;
            *a = new;
        }
        changed
    }

    /// Its words, 64 numbers each.
    pub fn words(&self) -> &[u64] {
        &self.0
    }

    /// Its numbers, ascending.
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().enumerate().flat_map(|(w, &bits)| {
            let some = |b: u64| Some(b).filter(|&b| b != 0);
            std::iter::successors(some(bits), move |b| some(b & (b - 1)))
                .map(move |b| w as u32 * 64 + b.trailing_zeros())
        })
    }
}

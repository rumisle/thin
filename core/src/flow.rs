//! Control flow and the one dataflow solver every analysis uses.

use std::collections::{BTreeSet, HashMap, HashSet};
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
    /// Each block's predecessors.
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
                        errors.push(
                            Diag::new(
                                Kind::Schedule,
                                "duplicate-label",
                                item.loc,
                                format!("label `{name}` is placed twice"),
                            )
                            .label(f.items[first].loc, "first placed here"),
                        );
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
        let block_of = |k: usize| starts.partition_point(|&s| s <= k) - 1;
        let mut succ = vec![Vec::new(); blocks.len()];
        for (b, items) in blocks.iter().enumerate() {
            let last = items.end - 1;
            let i = f
                .inst(last)
                .filter(|i| i.op.is(Flag::Branch) || i.op.is(Flag::End));
            let forced = i.and_then(|i| Some(i.waves? >> wave? & 1 == 1));
            let falls = i.is_none_or(|i| !i.op.is(Flag::Always)) && forced != Some(true);
            if falls && b + 1 < blocks.len() {
                succ[b].push(b + 1);
            }
            let Some(i) = i.filter(|i| i.op.is(Flag::Branch) && forced != Some(false)) else {
                continue;
            };
            let target = i.args.iter().find_map(|o| match &o.arg {
                Arg::Label(name) => Some(name),
                _ => None,
            });
            match target.and_then(|t| labels.get(t.as_str())) {
                Some(&k) => succ[b].push(block_of(k)),
                None => errors.push(Diag::new(
                    Kind::Schedule,
                    "unknown-label",
                    i.loc,
                    format!(
                        "no label `{}` in this kernel",
                        target.map_or("", String::as_str)
                    ),
                )),
            }
        }
        if !errors.is_empty() {
            return Err(errors);
        }
        let mut pred = vec![Vec::new(); blocks.len()];
        for (b, ss) in succ.iter().enumerate() {
            ss.iter().for_each(|&s| pred[s].push(b));
        }
        let order = reverse_postorder(&succ);
        Ok(Cfg {
            blocks,
            succ,
            pred,
            order,
        })
    }

    /// Whether the edge `from -> to` closes a loop.
    pub fn closes(&self, from: usize, to: usize) -> bool {
        to <= from
    }
}

/// The graphs to analyze `f` on: one per class of waves that takes its own
/// path through the wave blocks, or one for every wave at once.
pub fn graphs(f: &Func) -> Result<Vec<Cfg>, Vec<Diag>> {
    let skips: Vec<u64> = f.insts().filter_map(|(_, i)| i.waves).collect();
    if !f.by_wave || skips.is_empty() {
        return Ok(vec![Cfg::new(f, None)?]);
    }
    let path = |w: u32| skips.iter().map(|s| s >> w & 1).collect::<Vec<u64>>();
    let mut seen = HashSet::new();
    (0..f.wgsize.div_ceil(f.target.wave))
        .filter(|&w| seen.insert(path(w)))
        .map(|w| Cfg::new(f, Some(w)))
        .collect()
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
}

/// Per block, what is known where the flow enters it (its start going
/// forward, its end going backward); none for a block it never reaches.
pub fn solve<F: Flow>(g: &Cfg, flow: &F) -> Vec<Option<F::State>> {
    let edge = |&&b: &&usize| match F::WAY {
        Way::Forward => b == 0,
        // A loop no end is reached from still has facts going backward.
        Way::Backward => g.succ[b].is_empty() || Some(&b) == g.order.last(),
    };
    let seeds = g.order.iter().filter(edge).map(|&b| (b, flow.boundary()));
    solve_from(g, flow, seeds.collect(), 0..g.blocks.len())
}

/// [`solve`] from given states, inside `within` only and never back into a
/// seed: one trip through a loop's blocks, from its head.
pub fn solve_from<F: Flow>(
    g: &Cfg,
    flow: &F,
    seeds: Vec<(usize, F::State)>,
    within: Range<usize>,
) -> Vec<Option<F::State>> {
    let whole = within.len() == g.blocks.len();
    let forward = F::WAY == Way::Forward;
    let (order, next): (Vec<usize>, _) = match forward {
        true => (g.order.clone(), &g.succ),
        false => (g.order.iter().rev().copied().collect(), &g.pred),
    };
    let mut states: Vec<Option<F::State>> = vec![None; g.blocks.len()];
    let mut dirty = vec![false; g.blocks.len()];
    let heads: Vec<usize> = seeds.iter().map(|s| s.0).collect();
    for (b, state) in seeds {
        states[b] = Some(state);
        dirty[b] = true;
    }
    while dirty.iter().any(|&d| d) {
        for &b in &order {
            if !std::mem::take(&mut dirty[b]) {
                continue;
            }
            let mut out = states[b].clone().expect("a dirty block has a state");
            walk(g, flow, b, &mut out, |_, _| {});
            for &t in &next[b] {
                if !whole && (heads.contains(&t) || !within.contains(&t)) {
                    continue;
                }
                let closes = if forward {
                    g.closes(b, t)
                } else {
                    g.closes(t, b)
                };
                dirty[t] |= match &mut states[t] {
                    Some(s) => flow.join(s, &out, closes),
                    none => {
                        *none = Some(out.clone());
                        true
                    }
                };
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
pub fn visit<F: Flow>(g: &Cfg, flow: &F, mut see: impl FnMut(usize, &F::State)) {
    for (b, state) in solve(g, flow).into_iter().enumerate() {
        if let Some(mut state) = state {
            walk(g, flow, b, &mut state, &mut see);
        }
    }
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
        ks.for_each(|k| self.0[k as usize / 64] |= 1 << (k % 64));
    }

    /// Takes `ks` out.
    pub fn cut(&mut self, ks: Range<u32>) {
        ks.for_each(|k| self.0[k as usize / 64] &= !(1 << (k % 64)));
    }

    /// Adds `other`; whether that changed it.
    pub fn or(&mut self, other: &Bits) -> bool {
        self.merge(other, |a, b| a | b)
    }

    /// Keeps what `other` has too; whether that changed it.
    pub fn and(&mut self, other: &Bits) -> bool {
        self.merge(other, |a, b| a & b)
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
            std::iter::successors(Some(bits), |b| Some(b & (b - 1)))
                .take_while(|&b| b != 0)
                .map(move |b| w as u32 * 64 + b.trailing_zeros())
        })
    }
}

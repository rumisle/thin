//! What waves do to each other through the LDS: races, barriers that come too
//! early or not to all, and regions that lose their bytes to others.
//!
//! The code between two barriers is an epoch: nothing orders the waves in it.
//! Every wave comes to the same barriers, so two ops of two waves run at once
//! only if some barrier, or the entry, leads to both with no other between.

use std::collections::{BTreeMap, BTreeSet};

use pyo3::IntoPyObject;

use crate::diag::{Diag, Kind};
use crate::flow::{paths, solve, visit, Bits, Cfg, Flow, Last, Way};
use crate::ir::{Access, Claim, Func, Inst, Region, What};
use crate::live::vectors;
use crate::ranges::{Bytes, Proof};
use crate::table::{Flag, Unit};
use crate::waits::Flight;

/// The findings, by item.
type Found = BTreeMap<usize, Diag>;

/// The code between two barriers and why no two waves race in it, for a prover
/// of the kernel. An op is its place among the kernel's DS instructions, -1 for a
/// load from memory into the LDS.
#[derive(Clone, Debug, IntoPyObject)]
pub struct Epoch {
    /// Where it starts.
    pub name: String,
    /// Its LDS ops, and whether each writes.
    pub accesses: Vec<(i64, bool)>,
    /// The pairs of them with a write where not all that is known of the bytes
    /// keeps any two waves apart: what does, the author's claim where it is that,
    /// and the access it is about.
    pub pairs: Vec<(i64, i64, &'static str, String, String)>,
}

/// Checks the LDS of the unplaced kernel `f`, whose waits are placed: what is
/// wrong, and its epochs.
pub fn check(
    f: &Func,
    graphs: &[Cfg],
    proof: &Proof,
) -> Result<(Vec<Diag>, Vec<Epoch>), Vec<Diag>> {
    let mut found = Found::new();
    let every = Cfg::new(f, None)?;
    together(f, &every, &mut found);
    let lds = Lds::new(f, proof)?;
    lds.bare(&mut found);
    lds.overwritten(&every, &mut found);
    if !f.launch.ablated {
        lds.races(&mut found);
        lds.early(graphs, &mut found);
    }
    let several = f.launch.wgsize > f.target.wave && !f.launch.ablated;
    let epochs = if several { lds.told() } else { Vec::new() };
    Ok((found.into_values().collect(), epochs))
}

/// Finds the barriers that some waves may not come to when the others do. A
/// branch that they may take apart leads each to where they meet again: a barrier
/// on the way is in step only if none waits for the rest there or later. (A wave
/// that has ended is not waited for.)
fn together(f: &Func, g: &Cfg, found: &mut Found) {
    let barrier = |b: &usize| {
        let mut items = g.blocks[*b].clone();
        items.find(|&k| f.inst(k).is_some_and(|i| i.op.is(Flag::Barrier)))
    };
    if !g.order.iter().any(|b| barrier(b).is_some()) {
        return;
    }
    let ahead = solve(g, &Ahead { g });
    let mut varying = Varying::new(f);
    loop {
        let before = varying.apart.clone();
        let mut branches = Vec::new();
        visit(g, &varying, |k, state| {
            let i = f.inst(k).filter(|i| i.op.is(Flag::Branch));
            if i.is_some_and(|i| varying.reads(i, state)) {
                branches.push(k);
            }
        });
        for k in branches {
            let from = &g.succ[g.block(k)];
            let meet = ahead[g.block(k)].as_ref().expect("a block that is reached");
            let after = g.reach(meet.iter().map(|b| b as usize), &Bits::new(g.blocks.len()));
            let sides = from.iter().map(|&b| g.reach([b], meet));
            let sides: Vec<Vec<usize>> = sides.collect();
            for b in sides.iter().flatten() {
                let items = &g.blocks[*b];
                varying.apart.add(items.start as u32..items.end as u32);
            }
            let mut on_side = sides.iter().filter_map(|s| s.iter().find_map(barrier));
            let Some(first) = on_side.next() else {
                continue;
            };
            if on_side.next().is_some() || after.iter().any(|b| barrier(b).is_some()) {
                let message = "some waves may not come to this barrier when the others do";
                let at = f.items[first].loc;
                let diag = Diag::new(Kind::Schedule, "uneven-barrier", at, message)
                    .here("waits for every wave of the workgroup")
                    .label(f.items[k].loc, "the waves may part here")
                    .help("take the barrier out of the branch")
                    .help(
                        "or, if every wave has the same condition, say so: b.uniform(.., why=..)",
                    );
                found.entry(k).or_insert(diag);
            }
        }
        if varying.apart == before {
            return;
        }
    }
}

/// The blocks that every path from a point comes to.
struct Ahead<'a> {
    g: &'a Cfg,
}

impl Flow for Ahead<'_> {
    type State = Bits;
    const WAY: Way = Way::Backward;

    fn boundary(&self) -> Bits {
        Bits::new(self.g.blocks.len())
    }

    fn join(&self, into: &mut Bits, from: &Bits, _: bool) -> bool {
        into.and(from)
    }

    fn step(&self, k: usize, state: &mut Bits) {
        let b = self.g.block(k) as u32;
        state.add(b..b + 1);
    }
}

/// The cells that may differ between waves.
struct Varying<'a> {
    f: &'a Func,
    /// The vector cells, which always may.
    vectors: Bits,
    /// The items that some waves run while others do not.
    apart: Bits,
}

impl<'a> Varying<'a> {
    fn new(f: &'a Func) -> Varying<'a> {
        let apart = Bits::new(f.items.len());
        Varying {
            f,
            vectors: vectors(f),
            apart,
        }
    }

    fn reads(&self, i: &Inst, state: &Bits) -> bool {
        self.f.uses(i).any(|t| state.any(t.cells))
    }
}

impl Flow for Varying<'_> {
    type State = Bits;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Bits {
        let mut state = self.vectors.clone();
        (self.f.launch.wave_reg).inspect(|&r| state.add(self.f.cells(r)));
        state
    }

    fn join(&self, into: &mut Bits, from: &Bits, _: bool) -> bool {
        into.or(from)
    }

    fn step(&self, k: usize, state: &mut Bits) {
        match &self.f.items[k].what {
            What::Inst(i) => {
                let own = i.op.is(Flag::PerWave) || self.apart.has(k as u32);
                let varies = own || self.reads(i, state);
                for t in self.f.defs(i) {
                    match varies || self.vectors.any(t.cells.clone()) {
                        true => state.add(t.cells),
                        false => state.cut(t.cells),
                    }
                }
            }
            What::Claim(Claim::Uniform, regs) => {
                regs.iter().for_each(|&r| state.cut(self.f.cells(r)));
            }
            _ => {}
        }
    }
}

/// An op on the LDS.
struct Op<'a> {
    k: usize,
    i: &'a Inst,
    access: &'a Access,
    region: &'a Region,
    /// The waves that run it, a bit each.
    waves: u64,
    /// Its bytes, wave by wave, where they are known.
    bytes: Option<&'a Vec<Vec<Bytes>>>,
    /// From the first to the last that any wave may touch.
    whole: [Bytes; 1],
}

impl Op<'_> {
    fn writes(&self) -> bool {
        let flag = |f| self.i.op.is(f);
        flag(Flag::Store) || flag(Flag::Atomic) || self.i.op.unit == Unit::Vmem
    }

    fn reads(&self) -> bool {
        self.i.op.unit == Unit::Ds && !self.i.op.is(Flag::Store)
    }

    fn text(&self) -> String {
        format!("{} {}", self.i.op.name, self.access.what)
    }

    fn bytes(&self, wave: u32) -> &[Bytes] {
        self.bytes.map_or(&self.whole, |b| &b[wave as usize])
    }

    /// The bytes that one wave's run of this and one of `other` may both touch.
    fn meets<'s>(&'s self, other: &'s Op) -> impl Iterator<Item = (u32, u32, (i64, i64))> + 's {
        let waves = |on: u64| (0..64).filter(move |w| on >> w & 1 == 1);
        let all = waves(self.waves).flat_map(move |x| waves(other.waves).map(move |y| (x, y)));
        let near = shared(&self.whole, &other.whole).map(|_| all);
        near.into_iter()
            .flatten()
            .filter_map(|(x, y)| Some((x, y, shared(self.bytes(x), other.bytes(y))?)))
    }

    /// Why this and `other` do not race, by a word: the bytes of any two waves are
    /// `apart`, or each in its own `region`, unless their order is settled. The
    /// LDS runs two atomics one after the other.
    fn order(&self, other: &Op) -> &'static str {
        let ordered = !self.access.ordered.is_empty() || !other.access.ordered.is_empty();
        let atomic = self.i.op.is(Flag::Atomic) && other.i.op.is(Flag::Atomic);
        match self.bytes.is_some() && other.bytes.is_some() {
            true if ordered => "ordered",
            false if ordered => "loaded",
            _ if atomic => "commute",
            true => "apart",
            false => "region",
        }
    }

    /// Two waves that may run this and `other` in either order, though it
    /// counts, and the bytes.
    fn clash(&self, other: &Op) -> Option<(u32, u32, (i64, i64))> {
        let counts =
            (self.writes() || other.writes()) && matches!(self.order(other), "apart" | "region");
        let mut both = counts.then(|| self.meets(other)).into_iter().flatten();
        both.find(|(x, y, _)| x != y)
    }
}

/// The ops on the LDS and when they run.
struct Lds<'a> {
    f: &'a Func,
    ops: Vec<Op<'a>>,
    /// Per item, the op it is.
    of: Vec<Option<usize>>,
    /// The ops of each epoch, by the barrier that starts it.
    epochs: BTreeMap<Option<usize>, BTreeSet<usize>>,
}

impl<'a> Lds<'a> {
    fn new(f: &'a Func, proof: &'a Proof) -> Result<Lds<'a>, Vec<Diag>> {
        let mut of = vec![None; f.items.len()];
        let mut ops = Vec::new();
        for (k, i) in f.insts() {
            let Some(access) = &i.access else { continue };
            let region = &f.launch.regions[access.region];
            let bytes = proof.bytes.get(&k);
            let known = bytes.into_iter().flatten().flatten().copied();
            let whole = known.reduce(|a, b| Bytes {
                from: a.from.or(b.from),
                ..a
            });
            let base = i64::from(region.base);
            let whole = [whole.unwrap_or(Bytes::all(base, base + i64::from(region.size)))];
            let waves = 0;
            of[k] = Some(ops.len());
            ops.push(Op {
                k,
                i,
                access,
                region,
                waves,
                bytes,
                whole,
            });
        }
        let mut epochs = BTreeMap::<Option<usize>, BTreeSet<usize>>::new();
        let barriers = Last {
            is: |k| f.inst(k).is_some_and(|i| i.op.is(Flag::Barrier)),
        };
        for (waves, g) in paths(f)? {
            visit(&g, &barriers, |k, starts| {
                let Some(n) = of[k] else { return };
                ops[n].waves |= waves;
                starts
                    .iter()
                    .for_each(|&s| _ = epochs.entry(s).or_default().insert(n));
            });
        }
        Ok(Lds { f, ops, of, epochs })
    }

    /// The pairs of an epoch's ops that may be out of order: with a write.
    fn pairs<'s>(
        &'s self,
        ops: &'s BTreeSet<usize>,
    ) -> impl Iterator<Item = (&'s Op<'a>, &'s Op<'a>)> {
        let all = ops
            .iter()
            .flat_map(move |&a| ops.range(a..).map(move |&b| (a, b)));
        let all = all.map(|(a, b)| (&self.ops[a], &self.ops[b]));
        all.filter(|(a, b)| a.writes() || b.writes())
    }

    /// The epochs, for a prover.
    fn told(&self) -> Vec<Epoch> {
        let ds = self.f.insts().filter(|(_, i)| i.op.unit == Unit::Ds);
        let ds: Vec<usize> = ds.map(|(k, _)| k).collect();
        let place = |op: &Op| ds.binary_search(&op.k).map_or(-1, |n| n as i64);
        let pair = |(a, b): (&Op, &Op)| {
            let mut claims = [a, b]
                .into_iter()
                .filter(|op| !op.access.ordered.is_empty());
            let claim = claims
                .next()
                .map(|op| (op.access.ordered.clone(), op.text()));
            let (why, what) = claim.unwrap_or_default();
            (place(a), place(b), a.order(b), why, what)
        };
        let epoch = |(n, ops): (usize, &BTreeSet<usize>)| Epoch {
            name: format!("epoch {n}"),
            accesses: ops
                .iter()
                .map(|&n| (place(&self.ops[n]), self.ops[n].writes()))
                .collect(),
            pairs: self
                .pairs(ops)
                .map(pair)
                .filter(|p| p.2 != "apart")
                .collect(),
        };
        self.epochs.values().enumerate().map(epoch).collect()
    }

    /// The accesses that name no region.
    fn bare(&self, found: &mut Found) {
        let bare = |i: &Inst| i.op.is(Flag::Lds) && i.access.is_none();
        let known = !self.f.launch.regions.is_empty();
        for (k, i) in self.f.insts().filter(|(_, i)| known && bare(i)) {
            let message = format!("`{}` names no region of the kernel's LDS", i.op.name);
            let diag = Diag::new(Kind::Mem, "bare-address", i.loc, message)
                .here("what it touches is not known")
                .help("address a region: R.at(..), or R + bytes");
            found.insert(k, diag);
        }
    }

    /// Two ops of an epoch that two waves may run in either order.
    fn races(&self, found: &mut Found) {
        for (a, b) in self.epochs.values().flat_map(|ops| self.pairs(ops)) {
            let Some((x, y, bytes)) = a.clash(b) else {
                continue;
            };
            let what = |op: &Op, wave| {
                let verb = if op.writes() { "writes" } else { "reads" };
                format!("wave {wave} {verb} `{}`", op.access.what)
            };
            let (name, base) = (&a.region.name, i64::from(a.region.base));
            let message = format!(
                "waves {x} and {y} may touch the same bytes of `{name}` with no barrier between"
            );
            let mut diag = Diag::new(Kind::Mem, "lds-race", b.i.loc, message).here(what(b, y));
            if a.k != b.k {
                diag = diag.label(a.i.loc, what(a, x));
            }
            let diag = diag
                .note(format!(
                    "bytes {} to {} of it",
                    bytes.0 - base,
                    bytes.1 - base
                ))
                .help(format!("order them: b.wait({name}), then b.barrier()"))
                .help("or give each wave its own bytes, or the block its waves: b.waves([..])")
                .help("or say why the order holds: ordered=..");
            found.entry(b.k).or_insert(diag);
        }
    }

    /// The ops in flight at a barrier that other waves count on after it.
    fn early(&self, graphs: &[Cfg], found: &mut Found) {
        let flight = Flight::new(self.f);
        for g in graphs {
            visit(g, &flight, |k, flying| {
                let after = self
                    .epochs
                    .get(&Some(k))
                    .into_iter()
                    .flatten()
                    .map(|&b| &self.ops[b]);
                let flying = flying
                    .keys()
                    .filter_map(|&k| Some(&self.ops[self.of[flight.item(k)]?]));
                let clash = |a: &&Op| after.clone().find(|b| a.clash(b).is_some());
                let mut clashes = flying.filter_map(|a| Some((a, clash(&a)?)));
                let Some((a, b)) = clashes.next() else { return };
                let at = self.f.items[k].loc;
                let message = format!("`{}` may be in flight at this barrier", a.access.what);
                let next = format!(
                    "another wave may touch its bytes first, by `{}`",
                    b.access.what
                );
                let diag = Diag::new(Kind::Mem, "early-barrier", at, message)
                    .here("lets the other waves go on")
                    .label(a.i.loc, "issued here")
                    .label(b.i.loc, next)
                    .help(format!(
                        "wait before the barrier: b.wait({})",
                        a.region.name
                    ));
                found.entry(k).or_insert(diag);
            });
        }
    }

    /// The reads of a region whose bytes hold what a store to another left, of
    /// the same union.
    fn overwritten(&self, g: &Cfg, found: &mut Found) {
        let regions = &self.f.launch.regions;
        if !regions.iter().any(|a| regions.iter().any(|b| a.rivals(b))) {
            return;
        }
        visit(g, &Holds(self), |k, stores| {
            let Some(read) = self.of[k].map(|n| &self.ops[n]).filter(|op| op.reads()) else {
                return;
            };
            let stores = stores.iter().map(|n| &self.ops[n as usize]);
            let (rivals, own): (Vec<&Op>, Vec<&Op>) =
                stores.partition(|s| s.region.rivals(read.region));
            // One of its own that reaches it on some path may be all it reads.
            if own.iter().any(|s| s.region.meets(read.region)) {
                return;
            }
            let Some(store) = rivals.iter().find(|s| s.meets(read).next().is_some()) else {
                return;
            };
            let (of, by) = (&read.region.name, &store.region.name);
            let message = format!("`{of}` is read where its bytes may hold `{by}`");
            let diag = Diag::new(Kind::Mem, "union-overwritten", read.i.loc, message)
                .here(format!("reads `{}`", read.access.what))
                .label(
                    store.i.loc,
                    format!("`{}` is stored over it", store.access.what),
                )
                .note(format!("`{of}` and `{by}` share bytes"))
                .help(format!(
                    "read `{of}` before that, store it again, or take it out of the union"
                ));
            found.entry(k).or_insert(diag);
        });
    }
}

/// The first bytes that two lists may share, each in order by its starts and so
/// by its ends.
fn shared(a: &[Bytes], b: &[Bytes]) -> Option<(i64, i64)> {
    let mut from = 0;
    for x in a {
        from += b[from..]
            .iter()
            .take_while(|y| y.end() <= x.from.lo)
            .count();
        let near = b[from..].iter().take_while(|y| y.from.lo < x.end());
        let both = near
            .into_iter()
            .find(|y| x.from.meets(x.size, y.from, y.size));
        if let Some(y) = both {
            return Some((x.from.lo.max(y.from.lo), x.end().min(y.end())));
        }
    }
    None
}

/// The stores the LDS may still hold something of. One to a region takes the
/// bytes of its rivals: whether it stores all it later reads is not looked at.
struct Holds<'a>(&'a Lds<'a>);

impl Flow for Holds<'_> {
    type State = Bits;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Bits {
        Bits::new(self.0.ops.len())
    }

    fn join(&self, into: &mut Bits, from: &Bits, _: bool) -> bool {
        into.or(from)
    }

    fn step(&self, k: usize, state: &mut Bits) {
        let Some(n) = self.0.of[k].filter(|&n| self.0.ops[n].writes()) else {
            return;
        };
        for (old, op) in self.0.ops.iter().enumerate() {
            if op.region.rivals(self.0.ops[n].region) {
                state.cut(old as u32..old as u32 + 1);
            }
        }
        state.add(n as u32..n as u32 + 1);
    }
}

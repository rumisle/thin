//! What waves do to each other through the LDS: races, barriers that come too
//! early or not to all, and regions that lose their bytes to others. And what one
//! does to itself: nothing orders its ops on two counters but its waits.
//!
//! The code between two barriers is an epoch: nothing orders the waves in it.
//! Every wave comes to the same barriers, so two ops of two waves run at once
//! only if some barrier, or the entry, leads to both with no other between.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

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

/// The kernel's LDS ops and the epochs each is in: what [`Epochs::told`] makes the
/// pairs of, as many as the square of an epoch's ops, for who asks.
#[derive(Clone, Debug, Default)]
pub struct Epochs {
    ops: Vec<Does>,
    each: Vec<Vec<usize>>,
}

/// What an LDS op does, as far as its order with others goes.
#[derive(Clone, Debug)]
struct Does {
    /// Its place among the DS instructions.
    place: i64,
    writes: bool,
    atomic: bool,
    /// All bytes it may touch are known.
    known: bool,
    /// Why its order with those that say the same holds, if its author says so.
    ordered: String,
    text: String,
}

impl Does {
    /// Why this and `other` do not race, by a word: the bytes of any two waves are
    /// `apart`, or each in its own `region`, unless their order is settled: the
    /// author claims it of both in the same words, or both are atomics, which the
    /// LDS runs one after the other.
    fn order(&self, other: &Does) -> &'static str {
        let ordered = !self.ordered.is_empty() && self.ordered == other.ordered;
        match self.known && other.known {
            true if ordered => "ordered",
            false if ordered => "loaded",
            _ if self.atomic && other.atomic => "commute",
            true => "apart",
            false => "region",
        }
    }
}

impl Epochs {
    /// Every epoch.
    pub fn told(&self) -> Vec<Epoch> {
        let pair = |a: &Does, b: &Does| {
            let order = a.order(b);
            let claimed = matches!(order, "ordered" | "loaded");
            let claim = claimed.then(|| (a.ordered.clone(), a.text.clone()));
            let (why, what) = claim.unwrap_or_default();
            (a.place, b.place, order, why, what)
        };
        let epoch = |(n, ops): (usize, &Vec<usize>)| {
            let ops: Vec<&Does> = ops.iter().map(|&n| &self.ops[n]).collect();
            let from = |(k, a): (usize, &&Does)| {
                let others = ops[k..].iter().filter(|b| a.writes || b.writes);
                others.map(|b| pair(a, b)).collect::<Vec<_>>()
            };
            let pairs = ops.iter().enumerate().flat_map(from);
            Epoch {
                name: format!("epoch {n}"),
                accesses: ops.iter().map(|op| (op.place, op.writes)).collect(),
                pairs: pairs.filter(|p| p.2 != "apart").collect(),
            }
        };
        self.each.iter().enumerate().map(epoch).collect()
    }
}

/// Checks the LDS of the unplaced kernel `f`, whose waits are placed: what is
/// wrong, and its epochs.
pub fn check(f: &Func, graphs: &[Cfg], proof: &Proof) -> Result<(Vec<Diag>, Epochs), Vec<Diag>> {
    let mut found = Found::new();
    let every = Cfg::new(f, None)?;
    together(f, &every, &mut found);
    let lds = Lds::new(f, proof)?;
    lds.bare(&mut found);
    lds.overwritten(&every, &mut found);
    lds.races(&mut found);
    lds.in_flight(graphs, &mut found);
    let several = f.launch.wgsize > f.target.wave;
    let ops = lds.ops.into_iter().map(|op| op.does).collect();
    let each = lds.epochs.into_values().filter(|_| several);
    let each = each.map(|ops| ops.into_iter().collect()).collect();
    Ok((found.into_values().collect(), Epochs { ops, each }))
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
    // The blocks that a barrier can come after.
    let mut leads = Bits::new(g.blocks.len());
    let mut next: Vec<usize> = Vec::from_iter(g.order.iter().copied());
    next.retain(|b| barrier(b).is_some());
    while let Some(b) = next.pop() {
        if !leads.has(b as u32) {
            leads.add(b as u32..b as u32 + 1);
            next.extend(&g.pred[b]);
        }
    }
    let varying = Varying::new(f, g);
    // A branch is met before its sides are; only what goes around a loop takes another round.
    let mut parted = 0;
    loop {
        solve(g, &varying);
        let now = varying.parted.borrow().len();
        if now == std::mem::replace(&mut parted, now) {
            break;
        }
    }
    for &k in &*varying.parted.borrow() {
        let sides = varying.sides(k);
        let mut on_side = sides.iter().filter_map(|s| s.iter().find_map(barrier));
        let Some(first) = on_side.next() else {
            continue;
        };
        if on_side.next().is_some() || leads.meets(varying.meet(k)) {
            let message = "some waves may not come to this barrier when the others do";
            let at = f.items[first].loc;
            let diag = Diag::new(Kind::Schedule, "uneven-barrier", at, message)
                .here("waits for every wave of the workgroup")
                .label(f.items[k].loc, "the waves may part here")
                .help("take the barrier out of the branch")
                .help("or, if every wave has the same condition, say so: b.uniform(.., why=..)");
            found.entry(k).or_insert(diag);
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
    g: &'a Cfg,
    /// Per block, those that every path from its end comes to.
    ahead: Vec<Option<Bits>>,
    /// The vector cells, which always may.
    vectors: Bits,
    /// The branches seen that some waves take while others do not, and the items they run apart.
    parted: RefCell<BTreeSet<usize>>,
    apart: RefCell<Bits>,
}

impl<'a> Varying<'a> {
    fn new(f: &'a Func, g: &'a Cfg) -> Varying<'a> {
        Varying {
            f,
            g,
            ahead: solve(g, &Ahead { g }),
            vectors: vectors(f),
            parted: RefCell::default(),
            apart: RefCell::new(Bits::new(f.items.len())),
        }
    }

    /// The blocks where the waves that part at branch `k` are together again.
    fn meet(&self, k: usize) -> &Bits {
        let ahead = self.ahead[self.g.block(k)].as_ref();
        ahead.expect("a block that is reached")
    }

    /// The blocks before that, each way.
    fn sides(&self, k: usize) -> Vec<Vec<usize>> {
        let from = self.g.succ[self.g.block(k)].iter();
        from.map(|&b| self.g.reach([b], self.meet(k))).collect()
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
                let own = i.op.is(Flag::PerWave) || self.apart.borrow().has(k as u32);
                let varies = own || self.reads(i, state);
                if i.op.is(Flag::Branch)
                    && self.reads(i, state)
                    && self.parted.borrow_mut().insert(k)
                {
                    for b in self.sides(k).into_iter().flatten() {
                        let items = &self.g.blocks[b];
                        let items = items.start as u32..items.end as u32;
                        self.apart.borrow_mut().add(items);
                    }
                }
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
    does: Does,
    /// The waves that run it, a bit each.
    waves: u64,
    /// Its bytes, wave by wave, where they are known.
    bytes: Option<&'a Vec<Vec<Bytes>>>,
    /// From the first to the last that any wave may touch.
    whole: [Bytes; 1],
}

impl Op<'_> {
    fn reads(&self) -> bool {
        self.i.op.unit == Unit::Ds && !self.i.op.is(Flag::Store)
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

    /// Whether the order of this and `other` counts where they share bytes.
    fn counts(&self, other: &Op) -> bool {
        let (a, b) = (&self.does, &other.does);
        (a.writes || b.writes) && matches!(a.order(b), "apart" | "region")
    }

    /// Two waves that may run this and `other` in either order, though it
    /// counts, and the bytes.
    fn clash(&self, other: &Op) -> Option<(u32, u32, (i64, i64))> {
        let counts = self.counts(other);
        let mut both = counts.then(|| self.meets(other)).into_iter().flatten();
        both.find(|(x, y, _)| x != y)
    }

    /// The bytes that one wave may touch by this and by `other`, if their order counts and only a
    /// wait gives it: what is on one counter is done in order, and else nothing is. (CDNA 3 and 4
    /// guides, 4.4.)
    fn crosses(&self, other: &Op) -> Option<(i64, i64)> {
        if self.i.op.counter == other.i.op.counter || !self.counts(other) {
            return None;
        }
        shared(&self.whole, &other.whole)?;
        let mut both = (0..64).filter(|w| (self.waves & other.waves) >> w & 1 == 1);
        both.find_map(|w| shared(self.bytes(w), other.bytes(w)))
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
        let mut places = 0..;
        for (k, i) in f.insts() {
            let ds = i.op.unit == Unit::Ds;
            let place = if ds { places.next().unwrap_or(-1) } else { -1 };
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
            let flag = |f| i.op.is(f);
            let does = Does {
                place,
                writes: flag(Flag::Store) || flag(Flag::Atomic) || i.op.unit == Unit::Vmem,
                atomic: flag(Flag::Atomic),
                known: bytes.is_some(),
                ordered: access.ordered.clone(),
                text: format!("{} {}", i.op.name, access.what),
            };
            ops.push(Op {
                does,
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

    /// For each of an epoch's ops the first, itself or one before it, that two waves may run
    /// after it, though it counts.
    fn clashes(&self, ops: &BTreeSet<usize>) -> Vec<(usize, usize)> {
        // Those that are alike clash with the same others.
        let mut alike: HashMap<_, Vec<Vec<usize>>> = HashMap::new();
        for &n in ops {
            let op = &self.ops[n];
            let does = (op.does.writes, op.does.atomic, &op.does.ordered);
            let near = alike.entry((op.access.region, op.waves, op.whole, does));
            let near = near.or_default();
            match near.iter_mut().find(|k| self.ops[k[0]].bytes == op.bytes) {
                Some(kind) => kind.push(n),
                None => near.push(vec![n]),
            }
        }
        let mut kinds: Vec<Vec<usize>> = alike.into_values().flatten().collect();
        let whole = |kind: &[usize]| self.ops[kind[0]].whole[0];
        kinds.sort_by_key(|kind| (whole(kind).from.lo, kind[0]));
        let mut first = vec![usize::MAX; kinds.len()];
        let mut near: Vec<usize> = Vec::new();
        for (b, kind) in kinds.iter().enumerate() {
            near.retain(|&a| whole(&kinds[a]).end() > whole(kind).from.lo);
            near.push(b);
            for &a in &near {
                let (one, other) = (kinds[a][0], kind[0]);
                let earlier = other < first[a] || one < first[b];
                if earlier && self.ops[one].clash(&self.ops[other]).is_some() {
                    (first[a], first[b]) = (first[a].min(other), first[b].min(one));
                }
            }
        }
        let each = kinds.iter().zip(first);
        let each = each.flat_map(|(kind, a)| kind.iter().map(move |&b| (a, b)));
        each.filter(|(a, b)| a <= b).collect()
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
        for (a, b) in self.epochs.values().flat_map(|ops| self.clashes(ops)) {
            let (a, b) = (&self.ops[a], &self.ops[b]);
            let Some((x, y, bytes)) = a.clash(b) else {
                continue;
            };
            let what = |op: &Op, wave| {
                let verb = if op.does.writes { "writes" } else { "reads" };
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
                .help("or say why the order holds, at both in the same words: ordered=..");
            found.entry(b.k).or_insert(diag);
        }
    }

    /// What comes too early for an op in flight: a barrier that lets other waves at its bytes, or an
    /// op of its own wave on them.
    fn in_flight(&self, graphs: &[Cfg], found: &mut Found) {
        let mut counters = self.ops.iter().map(|op| op.i.op.counter);
        let first = counters.next();
        let one = counters.all(|c| Some(c) == first);
        if one && self.epochs.keys().all(Option::is_none) {
            return;
        }
        let flight = Flight::new(self.f);
        let mut told = BTreeSet::new();
        for g in graphs {
            visit(g, &flight, |k, state| {
                let flying = || {
                    let flying = flight.flying(k, state);
                    flying.filter_map(|op| self.of[flight.item(op)]).collect()
                };
                let diag = match (self.of[k], self.epochs.get(&Some(k))) {
                    (Some(n), _) if !one => self.unlanded(n, flying(), &mut told),
                    (_, Some(after)) => self.early(k, flying(), after),
                    _ => None,
                };
                if let Some(diag) = diag {
                    found.entry(k).or_insert(diag);
                }
            });
        }
    }

    /// The first op in `flying` at barrier `k` that other waves count on `after` it.
    fn early(&self, k: usize, flying: Vec<usize>, after: &BTreeSet<usize>) -> Option<Diag> {
        let clash = |a: usize| {
            let mut after = after.iter().map(|&b| &self.ops[b]);
            Some((a, after.find(|b| self.ops[a].clash(b).is_some())?))
        };
        let (a, b) = flying.into_iter().filter_map(clash).min_by_key(|c| c.0)?;
        let a = &self.ops[a];
        let at = self.f.items[k].loc;
        let message = format!("`{}` may be in flight at this barrier", a.access.what);
        let next = format!(
            "another wave may touch its bytes first, by `{}`",
            b.access.what
        );
        let diag = Diag::new(Kind::Mem, "early-barrier", at, message)
            .here("lets the other waves go on")
            .label(a.i.loc, "issued here")
            .label(b.i.loc, next);
        Some(diag.help(format!(
            "wait before the barrier: b.wait({})",
            a.region.name
        )))
    }

    /// The first op in `flying` that op `n` of the same wave may overtake on bytes that they share.
    /// One wait lands all those of a region: they are `told` of once.
    fn unlanded(
        &self,
        n: usize,
        mut flying: Vec<usize>,
        told: &mut BTreeSet<usize>,
    ) -> Option<Diag> {
        let b = &self.ops[n];
        flying.retain(|a| !told.contains(a));
        let crosses = |&a: &usize| Some((a, self.ops[a].crosses(b)?));
        let (a, bytes) = flying.iter().filter_map(crosses).min_by_key(|c| c.0)?;
        let a = &self.ops[a];
        let same = |n: &usize| self.f.within(self.ops[*n].access.region, a.access.region);
        told.extend(flying.into_iter().filter(same));

        let does = |op: &Op| if op.does.writes { "writes" } else { "reads" };
        let still = if a.does.writes { "writing" } else { "reading" };
        let (name, base) = (&b.region.name, i64::from(b.region.base));
        let it = match a.access.region == b.access.region {
            true => "it".into(),
            false => format!("`{}`", a.region.name),
        };
        let message = format!(
            "`{}` {} `{name}` while this wave may still be {still} {it}",
            b.i.op.name,
            does(b)
        );
        let when = if a.k >= b.k { ", a trip earlier" } else { "" };
        let counter = |op: &Op| self.f.target.counters[op.i.op.counter.unwrap_or(0)].name;
        let diag = Diag::new(Kind::Schedule, "missing-wait", b.i.loc, message)
            .here(format!("{} `{}`", does(b), b.access.what))
            .label(
                a.i.loc,
                format!("{} `{}`{when}", does(a), a.access.what),
            )
            .note(format!(
                "bytes {} to {} of `{name}`: one is counted on `{}`, the other on `{}`, and only a wait orders them",
                bytes.0 - base,
                bytes.1 - base,
                counter(a),
                counter(b)
            ));
        Some(diag.help(format!("wait before it: b.wait({})", a.region.name)))
    }

    /// The reads of a region whose bytes hold what a store to another left, of
    /// the same union.
    fn overwritten(&self, g: &Cfg, found: &mut Found) {
        let regions = &self.f.launch.regions;
        if !regions.iter().any(|a| regions.iter().any(|b| a.rivals(b))) {
            return;
        }
        let holds = Holds::new(self);
        visit(g, &holds, |k, stores| {
            let Some(read) = self.of[k].map(|n| &self.ops[n]).filter(|op| op.reads()) else {
                return;
            };
            // One of its own that reaches it on some path may be all it reads.
            let [rivals, own] = &holds.shares[read.access.region];
            if stores.meets(own) {
                return;
            }
            let rivals = stores.iter().filter(|&n| rivals.has(n));
            let mut rivals = rivals.map(|n| &self.ops[n as usize]);
            let Some(store) = rivals.find(|s| s.meets(read).next().is_some()) else {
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
    // Most have the one wholly before the other.
    let past = |a: &[Bytes], b: &[Bytes]| Some(a.last()?.end() <= b.first()?.from.lo);
    if past(a, b)? || past(b, a)? {
        return None;
    }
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
struct Holds<'a> {
    lds: &'a Lds<'a>,
    /// Per region, the stores to its rivals, and those to what shares its bytes otherwise.
    shares: Vec<[Bits; 2]>,
}

impl<'a> Holds<'a> {
    fn new(lds: &'a Lds<'a>) -> Holds<'a> {
        let n = lds.ops.len();
        let of = |a: &Region| {
            let mut both = [Bits::new(n), Bits::new(n)];
            for (at, b) in lds.ops.iter().enumerate().filter(|(_, op)| op.does.writes) {
                if a.meets(b.region) {
                    both[usize::from(!a.rivals(b.region))].add(at as u32..at as u32 + 1);
                }
            }
            both
        };
        let shares = lds.f.launch.regions.iter().map(of).collect();
        Holds { lds, shares }
    }
}

impl Flow for Holds<'_> {
    type State = Bits;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Bits {
        Bits::new(self.lds.ops.len())
    }

    fn join(&self, into: &mut Bits, from: &Bits, _: bool) -> bool {
        into.or(from)
    }

    fn step(&self, k: usize, state: &mut Bits) {
        let Some(n) = self.lds.of[k].filter(|&n| self.lds.ops[n].does.writes) else {
            return;
        };
        state.without(&self.shares[self.lds.ops[n].access.region][0]);
        state.add(n as u32..n as u32 + 1);
    }
}

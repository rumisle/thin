//! What each dword may hold: addresses that stay inside 32 bits and inside
//! their LDS region, and factors that fit in 24 bits.
//!
//! A value is an integer, which the register holds modulo 2^32: exact for each
//! lane of the workgroup as far as it comes from the lane's number, plus one of
//! a [`Span`] for what is not known. So the waves need no run of their own.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::diag::{Diag, Kind};
use crate::flow::{visit, Bits, Cfg, Flow, Way};
use crate::ir::{Arg, Cell, Claim, File, Func, Inst, What, EXEC, M0, SCC};
use crate::live::vectors;
use crate::span::{compute, Span, ANY, FAR};
use crate::table::{By, Calc, Flag, Role, Source, Unit, TOP};

/// What a dword holds in each lane: `lanes`, if they differ, plus something in
/// `span`.
#[derive(Clone, Debug, PartialEq)]
struct Value {
    /// [`OFF`] in a lane that is off wherever it is read.
    lanes: Option<Rc<[i64]>>,
    span: Span,
    /// The item that made it, or that first made it more than a u32 holds.
    made: Option<usize>,
    /// How often a loop's trips have widened it.
    trips: u8,
    /// Where a comparison kept it, moved as it was since: a loop widens it to there.
    near: [Option<i64>; 2],
}

const OFF: i64 = i64::MIN;

impl From<Span> for Value {
    fn from(span: Span) -> Value {
        let (lanes, made, trips, near) = (None, None, 0, [None; 2]);
        Value {
            lanes,
            span,
            made,
            trips,
            near,
        }
    }
}

impl Value {
    /// From what each lane holds, none where it is off.
    fn of(spans: impl Iterator<Item = Option<Span>>) -> Value {
        // What is added to the lanes.
        let (mut rest, mut ends) = (Span::at(0), None::<(i64, i64)>);
        let lane = |s: Option<Span>| match s {
            Some(s) => {
                rest = rest.or(s.plus(Span::at(-s.lo)));
                ends = Some(ends.map_or((s.lo, s.hi), |e| (e.0.min(s.lo), e.1.max(s.hi))));
                s.lo
            }
            None => OFF,
        };
        let lanes: Rc<[i64]> = spans.map(lane).collect();
        // (Lanes that end together but do not start so are as good as any of what they hold.)
        let most = lanes.iter().max().map_or(0, |l| l + rest.hi);
        let on = lanes.iter().all(|&l| l != OFF);
        match ends.filter(|e| on && (most > e.1 || lanes.iter().all(|l| *l == e.0))) {
            Some((lo, hi)) => Value::from(Span {
                hi,
                ..lanes
                    .iter()
                    .fold(rest.plus(Span::at(lo)), |all, l| all.or(Span::at(*l)))
            }),
            None => Value {
                lanes: Some(lanes),
                ..Value::from(rest)
            },
        }
    }

    /// What lane `l` holds, none if it is off.
    fn lane(&self, l: usize) -> Option<Span> {
        let base = self.lanes.as_ref().map_or(0, |lanes| lanes[l]);
        (base != OFF).then(|| self.span.plus(Span::at(base)))
    }

    /// What the lanes that are on hold, none if all are off.
    fn hull(&self) -> Option<Span> {
        let Some(lanes) = &self.lanes else {
            return Some(self.span);
        };
        let on = || lanes.iter().filter(|&&l| l != OFF);
        Some(self.span.plus(Span::new(*on().min()?, *on().max()?)))
    }

    /// Whether it may be more than a u32 holds, by no one multiple of 2^32.
    fn wraps(&self) -> bool {
        self.span.hi - self.span.lo > TOP
    }

    /// Any of what this and `other` hold.
    fn or(&self, other: &Value) -> Value {
        let joined = if self.lanes == other.lanes {
            Value {
                span: self.span.or(other.span),
                ..self.clone()
            }
        } else {
            let n = self
                .lanes
                .as_ref()
                .or(other.lanes.as_ref())
                .map_or(0, |l| l.len());
            Value::of((0..n).map(|l| match (self.lane(l), other.lane(l)) {
                (Some(a), Some(b)) => Some(a.or(b)),
                (a, b) => a.or(b),
            }))
        };
        let made = match (self.wraps(), other.wraps()) {
            (true, _) => self.made,
            (_, true) => other.made,
            _ => self.made.filter(|_| self.made == other.made),
        };
        let trips = self.trips.max(other.trips);
        let [(a, b), (c, d)] = [0, 1].map(|n| (self.near[n], other.near[n]));
        let near = [a.min(b).or(a).or(b), c.max(d)];
        Value {
            made,
            trips,
            near,
            ..joined
        }
    }

    /// Off in the lanes, of `n`, where it is not from the one to the other.
    fn within(&self, keep: (i64, i64), n: usize) -> Value {
        let cut = match (&self.lanes, self.span.within(keep)) {
            (None, Some(span)) => Value::from(span),
            _ => Value::of((0..n).map(|l| self.lane(l)?.within(keep))),
        };
        Value {
            made: self.made,
            trips: self.trips,
            near: [
                Some(keep.0).filter(|&lo| lo > 0),
                Some(keep.1).filter(|&hi| hi < TOP),
            ],
            ..cut
        }
    }
}

/// `x` is from the one of `keep` to the other in every lane a mask has on, or where SCC is as
/// `set` says.
#[derive(Clone, Debug, PartialEq)]
struct Fact {
    mask: Cell,
    set: bool,
    x: Cell,
    keep: (i64, i64),
}

type Values = BTreeMap<Cell, Value>;

/// What is known at a point.
#[derive(Clone, Default)]
struct Known {
    values: Values,
    facts: Vec<Fact>,
    /// Where each open lane region starts, and the values there.
    outside: Vec<(usize, Rc<Values>)>,
}

impl Known {
    /// Keeps to the facts of `mask`, on or off; whether some lane can.
    fn heed(&mut self, mask: Cell, set: bool, lanes: usize) -> bool {
        let mut some = true;
        for fact in self.facts.iter().filter(|x| (x.mask, x.set) == (mask, set)) {
            // (That it is not less than something says little of what is not known.)
            if fact.keep.1 == TOP && !self.values.contains_key(&fact.x) {
                continue;
            }
            let x = self.values.entry(fact.x).or_insert(Value::from(ANY));
            *x = x.within(fact.keep, lanes);
            some &= x.hull().is_some();
        }
        some
    }
}

/// The analysis of a kernel.
struct Ranges<'a> {
    f: &'a Func,
    lanes: usize,
    /// The registers of the argument block's address, if nothing writes them.
    block: Option<Cell>,
    /// Per cell, one past the last item that may still read it.
    last: Vec<usize>,
    /// Per cell, whether each lane has its own.
    vectors: Bits,
    /// Per cell, the first and the last item that write it.
    writers: Vec<Option<(usize, usize)>>,
}

impl<'a> Ranges<'a> {
    fn new(f: &'a Func, g: &Cfg) -> Ranges<'a> {
        // What a loop reads it may read again until its end.
        let mut until: Vec<usize> = (1..=f.items.len()).collect();
        for l in g.loops() {
            let ks = until[l.items.clone()].iter_mut();
            ks.for_each(|u| *u = l.items.end.max(*u));
        }
        let mut last = vec![0; f.ncells()];
        for (k, i) in f.insts() {
            for c in f.uses(i).flat_map(|t| t.cells) {
                last[c as usize] = until[k].max(last[c as usize]);
            }
        }
        let at_entry = |v: &&crate::ir::Value| v.file == File::S && v.pin == Some(0) && v.n == 2;
        let block = f.values.iter().find(at_entry).map(|v| v.cell);
        let written = |c| {
            f.insts()
                .any(|(_, i)| f.defs(i).any(|t| t.cells.contains(&c)))
        };
        let block = block.filter(|&c| !written(c) && !written(c + 1));
        let vectors = vectors(f);
        let lanes = f.launch.wgsize as usize;
        let mut writers = vec![None; f.ncells()];
        for v in f.values.iter().filter(|v| v.pin.is_some()) {
            writers[v.cell as usize..][..v.n as usize].fill(Some((0, 0)));
        }
        for (k, i) in f.insts() {
            for c in f.defs(i).flat_map(|t| t.cells) {
                let first = writers[c as usize].map_or(k, |w| w.0);
                writers[c as usize] = Some((first, k));
            }
        }
        Ranges {
            f,
            lanes,
            block,
            last,
            vectors,
            writers,
        }
    }

    /// The argument dword at byte `at` of the block.
    fn argument(&self, at: i64) -> Option<Value> {
        let mut args = self.f.launch.args.iter();
        let span = args.find_map(|p| match at - i64::from(p.offset) {
            0 if p.kind == "u32" => Some(Span::new(p.lo?, p.hi?)),
            // A divisor: the number, its inverse and that one's shift.
            8 if p.divisor => Some(Span::new(0, 31)),
            _ => None,
        });
        span.map(Value::from)
    }

    /// The cell operand `n` of `i` is, if it is one.
    fn cell(&self, i: &Inst, n: usize) -> Option<Cell> {
        let cells = self.f.cells_of(&i.args.get(n)?.arg)?;
        (cells.len() == 1).then_some(cells.start)
    }

    /// What operand `n` of `i` holds.
    fn operand(&self, known: &Known, i: &Inst, n: usize) -> Option<Value> {
        match i.args.get(n).filter(|o| !o.neg && !o.abs)?.arg {
            Arg::Int(v) => Some(Value::from(Span::at(v))),
            _ => known.values.get(&self.cell(i, n)?).cloned(),
        }
    }

    /// The arguments a scalar load brings, by cell.
    fn loaded(&self, i: &Inst) -> Vec<(Cell, Value)> {
        let mut args = i.args.iter().map(|o| &o.arg);
        match (args.next(), args.next(), args.next()) {
            (Some(&Arg::Reg(to)), Some(&Arg::Reg(base)), Some(&Arg::Int(at)))
                if i.op.unit == Unit::Smem && self.block == Some(self.f.cells(base).start) =>
            {
                let dwords = self.f.cells(to).zip((at..).step_by(4));
                dwords
                    .filter_map(|(c, at)| Some((c, self.argument(at)?)))
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    /// What item `k` makes in its first destination.
    fn result(&self, known: &Known, k: usize, i: &Inst) -> Option<Value> {
        let (calc, from) = i.op.calc.filter(|_| i.field("clamp") == 0)?;
        let mut v = from.map(|from| match from {
            Source::At(n) => self.operand(known, i, n),
            Source::Just(n) => Some(Value::from(Span::at(n))),
        });
        let bounded = match calc {
            Calc::AndOr | Calc::Min => v[0].is_some() || v[1].is_some(),
            Calc::Bits | Calc::PackedBits => v[1].is_some() && v[2].is_some(),
            _ => false,
        };
        if bounded {
            v.iter_mut()
                .for_each(|v| _ = v.get_or_insert(Value::from(ANY)));
        }
        let [Some(a), Some(b), Some(c)] = v else {
            return None;
        };
        let made = [&a, &b, &c]
            .into_iter()
            .find(|v| v.wraps())
            .map_or(Some(k), |v| v.made);
        // A term the others are added to keeps its lanes.
        let term = match (calc, &a.lanes, &b.lanes, &c.lanes) {
            (Calc::Copy | Calc::Add | Calc::Sub, lanes, None, None)
            | (Calc::Add, None, lanes, None)
            | (Calc::Add | Calc::ShlAdd | Calc::Mul | Calc::Mul24, None, None, lanes) => {
                Some(lanes)
            }
            (Calc::First, ..) => return self.first(a),
            (_, None, None, None) => Some(&None),
            _ => None,
        };
        if let Some(lanes) = term {
            let span = compute(calc, [a.span, b.span, c.span])?;
            // By how much the one of the two moves that a comparison kept somewhere.
            let by = match calc {
                Calc::Copy | Calc::Add | Calc::Sub if a.near != [None; 2] => {
                    compute(calc, [Span::at(0), b.span, c.span])
                }
                Calc::Add => a.span.plus(c.span).into(),
                _ => None,
            };
            let by = by.and_then(Span::one);
            let near = if a.near == [None; 2] { b.near } else { a.near };
            return Some(Value {
                lanes: lanes.clone(),
                made,
                near: near.map(|end| Some(end? + by?)),
                ..Value::from(span)
            });
        }
        // A multiple of one and another: the lanes follow without their spans.
        let sum = match (
            calc,
            a.span.one(),
            b.span.one(),
            &a.lanes,
            &b.lanes,
            &c.lanes,
        ) {
            (Calc::Add, _, _, _, _, None) => Some((&a, 1, &b.lanes)),
            (Calc::ShlAdd, _, Some(n @ 0..32), _, None, _) => Some((&a, 1 << n, &c.lanes)),
            (Calc::Mul, _, Some(n), _, None, _) => Some((&a, n, &c.lanes)),
            (Calc::Mul, Some(n), _, None, _, _) => Some((&b, n, &c.lanes)),
            _ => None,
        };
        if let Some((x, by, y)) = sum {
            let at = |lanes: &Option<Rc<[i64]>>, l| lanes.as_ref().map_or(0, |all| all[l]);
            let lane = |l| match (at(&x.lanes, l), at(y, l)) {
                (OFF, _) | (_, OFF) => OFF,
                (x, y) => x.saturating_mul(by).saturating_add(y),
            };
            let lanes: Rc<[i64]> = (0..self.lanes).map(lane).collect();
            let span = compute(calc, [a.span, b.span, c.span])?;
            if lanes.iter().all(|&l| l == OFF || l.abs() <= FAR) {
                return Some(Value {
                    lanes: Some(lanes),
                    made,
                    ..Value::from(span)
                });
            }
        }
        let mut followed = true;
        let value = Value::of((0..self.lanes).map(|l| {
            let made = compute(calc, [a.lane(l)?, b.lane(l)?, c.lane(l)?]);
            followed &= made.is_some();
            made
        }));
        followed.then_some(Value { made, ..value })
    }

    /// `v` in the first lane that is on of each wave.
    fn first(&self, v: Value) -> Option<Value> {
        let wave = self.f.target.wave as usize;
        let of = |l: usize| {
            let from = l / wave * wave;
            let all = (from..self.lanes.min(from + wave)).filter_map(|l| v.lane(l));
            all.reduce(Span::or)
        };
        let all: Option<Vec<_>> = (0..self.lanes).map(|l| of(l).map(Some)).collect();
        Some(Value {
            made: v.made,
            ..Value::of(all?.into_iter())
        })
    }

    /// What is so in the lanes that are on in the mask that `i` writes, or where SCC says so.
    fn facts(&self, known: &Known, i: &Inst) -> Option<Vec<Fact>> {
        let (calc, from) = i.op.calc?;
        let mask = match i.op.is(Flag::WritesExec) {
            true => EXEC,
            false => self.f.defs(i).next()?.cells.start,
        };
        let (most, strict) = match calc {
            Calc::Less(most) => (most, 1),
            Calc::LessEqual(most) | Calc::Equal(most) | Calc::Unequal(most) => (most, 0),
            Calc::Copy | Calc::AndOr | Calc::Masks => {
                let from: Vec<Cell> = self.f.uses(i).map(|t| t.cells.start).collect();
                let of = known
                    .facts
                    .iter()
                    .filter(|x| from.contains(&x.mask) && x.set);
                return Some(of.map(|x| Fact { mask, ..x.clone() }).collect());
            }
            _ => return None,
        };
        // An operand, and what is known of it: nothing says more than that it is a u32.
        let side = |from| match from {
            Source::At(n) => match self.operand(known, i, n) {
                Some(v) => {
                    let span = v.hull()?;
                    (span.lo >= 0 && span.hi <= most).then(|| (self.cell(i, n), Some(span)))
                }
                None => (most == TOP).then(|| (self.cell(i, n), None)),
            },
            Source::Just(_) => None,
        };
        let ((a, of_a), (b, of_b)) = (side(from[0])?, side(from[1])?);
        let fact =
            |set, x: Option<Cell>, other: Option<Span>, keep: &dyn Fn(Span) -> (i64, i64)| {
                let (x, keep) = (x?, keep(other?));
                // (Of a scalar a mask says nothing where no lane is on.)
                let holds = mask == SCC || set && self.vectors.has(x);
                holds.then_some(Fact { mask, set, x, keep })
            };
        let all = match calc {
            Calc::Equal(_) | Calc::Unequal(_) => {
                let set = calc == Calc::Equal(most);
                let same = |s: Span| (s.lo, s.hi);
                vec![fact(set, a, of_b, &same), fact(set, b, of_a, &same)]
            }
            _ => vec![
                fact(true, a, of_b, &|b| (0, b.hi - strict)),
                fact(true, b, of_a, &|a| (a.lo + strict, TOP)),
                fact(false, a, of_b, &|b| (b.lo + 1 - strict, TOP)),
                fact(false, b, of_a, &|a| (0, a.hi - 1 + strict)),
            ],
        };
        Some(all.into_iter().flatten().collect())
    }
}

impl Flow for Ranges<'_> {
    type State = Known;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Known {
        let (f, l) = (self.f, &self.f.launch);
        let grid = |d: usize| {
            let most = *l.max_grid.get(d).filter(|_| d < l.wg as usize)?;
            Some(Value::from(Span::new(0, most as i64 - 1)))
        };
        let ids = f.target.wgids.iter().enumerate();
        let ids = ids.filter_map(|(d, id)| Some((f.target.register(id)?.0, grid(d)?)));
        let arguments = 2..2 + l.preload;
        let at_entry = |v: &crate::ir::Value| match (v.file, v.pin?) {
            (File::V, 0) => Some(Value::of((0..l.wgsize.into()).map(|l| Some(Span::at(l))))),
            (File::S, p) if arguments.contains(&p) => self.argument(4 * i64::from(p - 2)),
            (File::S, p) if p >= arguments.end && f.target.wgids.is_empty() => {
                grid((p - arguments.end) as usize)
            }
            _ => None,
        };
        let values = f.values.iter().filter(|v| v.n == 1);
        let values = values.filter_map(|v| Some((v.cell, at_entry(v)?)));
        Known {
            values: ids.chain(values).collect(),
            ..Known::default()
        }
    }

    fn join(&self, into: &mut Known, from: &Known, closes: bool) -> bool {
        let facts = into.facts.len();
        into.facts.retain(|x| from.facts.contains(x));
        let mut changed = into.facts.len() != facts;
        // (A branch past the rest of a region skips where that is narrowed again.)
        for (n, (enter, b)) in from.outside.iter().enumerate() {
            if n == into.outside.len() {
                let here = Rc::new(into.values.clone());
                into.outside.push((*enter, here));
                changed = true;
            }
            let a = &mut into.outside[n].1;
            if !Rc::ptr_eq(a, b) {
                changed |= join(Rc::make_mut(a), b, closes);
            }
        }
        for (_, a) in into.outside.iter_mut().skip(from.outside.len()) {
            changed |= join(Rc::make_mut(a), &from.values, closes);
        }
        join(&mut into.values, &from.values, closes) | changed
    }

    fn step(&self, k: usize, known: &mut Known) {
        let f = self.f;
        match &f.items[k].what {
            What::Label { .. } => known.values.retain(|&c, _| self.last[c as usize] > k),
            What::Claim(Claim::Assume(lo, hi), regs) => {
                for c in regs.iter().flat_map(|&r| f.cells(r)) {
                    let before = known.values.get(&c).filter(|v| !v.wraps());
                    let both = before.map(|v| v.within((*lo, *hi), self.lanes));
                    let both = both.filter(|v| v.hull().is_some());
                    let claimed = || Value::from(Span::new(*lo, *hi));
                    known.values.insert(c, both.unwrap_or_else(claimed));
                }
            }
            What::Enter => {
                known.outside.push((k, Rc::new(known.values.clone())));
                known.heed(EXEC, true, self.lanes);
            }
            // Where a lane was off, its vector registers are as they were: not known, unless only
            // the region writes them.
            What::Leave => {
                // (None on a path that skipped where the region was narrowed again.)
                let Some((enter, outside)) = known.outside.pop() else {
                    return;
                };
                let inside = |w: &Option<(usize, usize)>| w.is_some_and(|w| enter < w.0 && w.1 < k);
                known.values.retain(|c, v| {
                    match outside.get(c).filter(|_| self.vectors.has(*c)) {
                        Some(before) => *v = v.or(before),
                        None => {
                            return !self.vectors.has(*c) || inside(&self.writers[*c as usize]);
                        }
                    }
                    true
                });
            }
            What::Inst(i) => {
                let facts = self.facts(known, i);
                let result = self.cell(i, 0).zip(self.result(known, k, i));
                for c in f.defs(i).flat_map(|t| t.cells) {
                    known.values.remove(&c);
                    known.facts.retain(|x| x.mask != c && x.x != c);
                }
                known
                    .values
                    .extend(result.into_iter().chain(self.loaded(i)));
                known.facts.extend(facts.into_iter().flatten());
            }
            _ => {}
        }
    }

    fn along<'s>(
        &self,
        g: &Cfg,
        (from, to): (usize, usize),
        known: &'s Known,
    ) -> Option<Cow<'s, Known>> {
        let last = self.f.inst(g.blocks[from].end - 1);
        let reads_scc = |i: &&Inst| self.f.uses(i).any(|t| t.cells.contains(&SCC));
        let branch = last.filter(|i| i.op.is(Flag::Branch) && reads_scc(i));
        let Some(branch) = branch.filter(|_| g.succ[from] != [from + 1; 2]) else {
            return Some(Cow::Borrowed(known));
        };
        let set = (to != from + 1) != branch.op.is(Flag::IfZero);
        if !known.facts.iter().any(|x| (x.mask, x.set) == (SCC, set)) {
            return Some(Cow::Borrowed(known));
        }
        let mut known = known.clone();
        let some = known.heed(SCC, set, self.lanes);
        some.then_some(Cow::Owned(known))
    }
}

/// Keeps what is known on both sides, each value either one. One that still changes on the second trip
/// through a loop goes as far as comparisons let it, and is not known if it goes on.
fn join(into: &mut Values, from: &Values, closes: bool) -> bool {
    let mut changed = false;
    into.retain(|c, v| {
        let joined = from.get(c).map(|other| v.or(other));
        let same = |j: &Value| (&j.lanes, j.span) == (&v.lanes, v.span);
        if joined.as_ref().is_some_and(same) {
            return true;
        }
        changed = true;
        let Some(joined) = joined else { return false };
        let before = v.clone();
        let trips = joined.trips + u8::from(closes);
        *v = Value { trips, ..joined };
        if trips >= 2 {
            let all = v.hull().zip(before.hull());
            let Some(span) = all.and_then(|(all, had)| all.widened(had, v.near)) else {
                return false;
            };
            (v.lanes, v.span) = (None, span);
        }
        trips < 5
    });
    changed
}

/// So many bytes from one of these on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bytes {
    /// The first.
    pub from: Span,
    /// How many.
    pub size: i64,
}

impl Bytes {
    /// One past the last.
    pub fn end(&self) -> i64 {
        self.from.hi + self.size
    }

    /// Every byte from `lo` to `end`.
    pub fn all(lo: i64, end: i64) -> Bytes {
        let from = Span::new(lo, end - 1);
        Bytes { from, size: 1 }
    }
}

/// What the ranges prove.
#[derive(Debug, Default)]
pub struct Proof {
    /// What is wrong.
    pub found: Vec<Diag>,
    /// The bytes each LDS access may touch, wave by wave and in order, where they
    /// are known. They are in its region.
    pub bytes: HashMap<usize, Vec<Vec<Bytes>>>,
    /// How many addresses stay in 32 bits.
    pub bounded: usize,
    /// The others: nothing says that they do. The item, and what its offset is.
    pub unknown: Vec<(usize, String)>,
}

/// Bounds the addresses and the 24-bit factors of `f`.
pub fn check(f: &Func, g: &Cfg) -> Proof {
    let ranges = Ranges::new(f, g);
    let mut proof = Proof::default();
    // What no lane comes to touches nothing.
    let waves = ranges.lanes.div_ceil(f.target.wave as usize);
    let accesses = f.insts().filter(|(_, i)| i.access.is_some());
    proof
        .bytes
        .extend(accesses.map(|(k, _)| (k, vec![Vec::new(); waves])));
    visit(g, &ranges, |k, known| {
        if let Some(i) = f.inst(k) {
            proof.found.extend(ranges.factors(known, k, i));
            ranges.address(known, k, i, &mut proof);
            if std::env::var("TR").is_ok() {
                let ops: Vec<String> = (0..i.args.len())
                    .map(|n| match ranges.operand(known, i, n) {
                        Some(v) if n > 0 || i.op.is(Flag::SccCompare) => format!(
                            "{}={:?}~{:?}",
                            ranges.name(k, n),
                            v.hull().map(|s| (s.lo, s.hi, s.step)),
                            v.near
                        ),
                        _ => ranges.name(k, n),
                    })
                    .collect();
                eprintln!("{k} {} {}", i.op.base, ops.join("  "));
            }
        }
    });
    proof
}

impl Ranges<'_> {
    /// The factors of a 24-bit multiply that may be larger.
    fn factors(&self, known: &Known, k: usize, i: &Inst) -> Vec<Diag> {
        let wide = |n: usize| {
            let value = self.operand(known, i, n)?;
            if value.hull()?.whole().is_some_and(|s| s.hi < 1 << 24) {
                return None;
            }
            let name = self.name(k, n);
            let message = format!("`{name}` may pass 24 bits, all that `{}` reads", i.op.name);
            let diag = Diag::new(Kind::Range, "past-24-bits", i.loc, message);
            let diag = self.told(diag, &value);
            Some(diag.help("or multiply in 32 bits: a * b"))
        };
        let multiplies = matches!(i.op.calc, Some((Calc::Mul24, _)));
        (1..3).filter(|_| multiplies).filter_map(wide).collect()
    }

    /// The offsets of a memory access, and the LDS bytes it comes to.
    fn address(&self, known: &Known, k: usize, i: &Inst, proof: &mut Proof) {
        let dma = i.op.unit == Unit::Vmem && i.op.is(Flag::Lds);
        let offset = offset(i).map(|n| (self.name(k, n), self.operand(known, i, n)));
        let m0 = dma.then(|| ("m0".into(), known.values.get(&M0).cloned()));
        for (name, value) in offset.into_iter().chain(m0) {
            let Some(value) = value else {
                let what = format!("`{}` at `{name}`", i.op.name);
                proof.unknown.push((k, what));
                proof.bytes.remove(&k);
                continue;
            };
            let Some(hull) = value.hull() else {
                continue;
            };
            if value.wraps() || hull.lo < 0 || hull.hi > TOP {
                let message = format!("the address of `{}` may pass 32 bits", i.op.name);
                let diag = Diag::new(Kind::Range, "address-wrap", i.loc, message);
                proof
                    .found
                    .push(self.told(diag.here(format!("`{name}` is its offset")), &value));
                proof.bytes.remove(&k);
                continue;
            }
            proof.bounded += 1;
            if i.access.is_some() && (!dma || name == "m0") {
                match self.bytes(i, &value, dma) {
                    Ok(bytes) => _ = proof.bytes.insert(k, bytes),
                    Err(diag) => proof.found.push(self.told(*diag, &value)),
                }
            }
        }
    }

    /// The bytes an LDS access touches from offset `start`, wave by wave.
    fn bytes(&self, i: &Inst, start: &Value, dma: bool) -> Result<Vec<Vec<Bytes>>, Box<Diag>> {
        let access = i.access.as_ref().expect("an LDS access");
        let region = &self.f.launch.regions[access.region];
        let base = i64::from(region.base);
        let size = i64::from(i.op.bytes);
        let apart = if i.op.is(Flag::Stride64) {
            64 * size
        } else {
            size
        };
        // The op's second place, if it has two, and each lane's after the lane
        // before it, where one offset serves them all.
        let second = (i.field("offset1") - i.field("offset0")) * apart;
        let each = if !dma {
            0
        } else if size > 4 {
            16
        } else {
            4
        };
        let shift = i.field("offset") + i.field("offset0") * apart;
        let wave = self.f.target.wave as usize;
        let mut waves = vec![Vec::new(); self.lanes.div_ceil(wave)];
        for l in 0..self.lanes {
            let Some(from) = start.lane(l) else { continue };
            for by in [0, second] {
                let from = from.plus(Span::at(shift + by + (l % wave) as i64 * each));
                let (a, z) = (from.lo - base, from.hi + size - base);
                if a < 0 || z > i64::from(region.size) {
                    let message = format!("`{}` may leave `{}`", access.what, region.name);
                    let here =
                        format!("lane {l} may touch bytes {a} to {z} of its {}", region.size);
                    let diag = Diag::new(Kind::Range, "outside-region", i.loc, message);
                    return Err(Box::new(diag.here(here)));
                }
                // With no gaps between, bytes like any others.
                waves[l / wave].push(match from.step <= size {
                    true => Bytes::all(from.lo, from.hi + size),
                    false => Bytes { from, size },
                });
            }
        }
        for all in &mut waves {
            all.sort_unstable();
            all.dedup_by(|next, b| {
                let joins = b.from.step <= b.size && next.from.lo <= b.end();
                if joins {
                    *b = Bytes::all(b.from.lo, b.end().max(next.end()));
                }
                joins || next == b
            });
        }
        Ok(waves)
    }

    /// Adds where a value comes from, and how to bound it.
    fn told(&self, diag: Diag, value: &Value) -> Diag {
        let Some((k, i)) = value.made.and_then(|k| Some((k, self.f.inst(k)?))) else {
            return diag;
        };
        let (name, hull) = (self.name(k, 0), value.hull().unwrap_or(ANY));
        let most = if hull.hi >= FAR {
            "anything".into()
        } else {
            hull.hi.to_string()
        };
        let source = (1..i.args.len()).find(|&n| matches!(i.args[n].arg, Arg::Reg(_)));
        let source = source.map_or(name.clone(), |n| self.name(k, n));
        diag.label(i.loc, format!("`{name}` may come to {most} here"))
            .help("bound what it comes from: a smaller max_grid, or a range of an argument")
            .help(format!("or keep it in bounds: min({source}, ..)"))
            .help(format!("or claim it: b.assume({source}, hi=.., why=..)"))
    }

    fn name(&self, k: usize, n: usize) -> String {
        let arg = self.f.inst(k).and_then(|i| i.args.get(n));
        let cells = arg.and_then(|o| self.f.cells_of(&o.arg));
        cells.map_or("...".into(), |c| self.f.name(k, &c))
    }
}

/// The operand that is a 32-bit offset in memory.
fn offset(i: &Inst) -> Option<usize> {
    let of = |s: &crate::table::Slot| match (i.op.unit, s.by) {
        (Unit::Ds, _) => i.op.is(Flag::Lds) && s.role != Role::W,
        (Unit::Vmem, By::Base(k)) => !i.args[k].arg.is_off(),
        (Unit::Vmem, By::Fields(..)) => i.field("offen") != 0,
        _ => false,
    };
    i.op.slots.iter().position(of)
}

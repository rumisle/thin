//! What each dword may hold: addresses that stay inside 32 bits and inside
//! their LDS region, and factors that fit in 24 bits.
//!
//! A value is an integer, which the register holds modulo 2^32: exact for each
//! lane of the workgroup as far as it comes from the lane's number, plus an
//! interval for what is not known. So the waves need no run of their own.

use std::collections::HashMap;
use std::rc::Rc;

use crate::diag::{Diag, Kind};
use crate::flow::{visit, Cfg, Flow, Way};
use crate::ir::{Arg, Cell, Claim, File, Func, Inst, Touch, What, EXEC, M0};
use crate::table::{By, Calc, Flag, Role, Source, Unit, TOP};

/// The least and the greatest of a set of integers.
pub type Span = (i64, i64);

/// What may be any u32.
const ANY: Span = (0, TOP);
/// Past this, how far counts no more.
const FAR: i64 = 1 << 60;

fn plus(a: Span, b: Span) -> Span {
    (a.0 + b.0, a.1 + b.1)
}

fn hull(a: Span, b: Span) -> Span {
    (a.0.min(b.0), a.1.max(b.1))
}

fn times(a: Span, b: Span) -> Span {
    let by = |x: i64| (x.saturating_mul(b.0), x.saturating_mul(b.1));
    let by = |x| hull((by(x).0, by(x).0), (by(x).1, by(x).1));
    hull(by(a.0), by(a.1))
}

/// As a u32, if the register wraps none or all of it by as much.
fn low(s: Span) -> Option<Span> {
    let turn = s.0 & !TOP;
    (s.1 - turn <= TOP).then_some((s.0 - turn, s.1 - turn))
}

/// What `calc` makes of `v`, none if it is not followed. Where a part that
/// wraps counts, it may come to anything.
fn compute(calc: Calc, [a, b, c]: [Span; 3]) -> Option<Span> {
    let power = |s: Span| (s.0 == s.1 && (0..32).contains(&s.0)).then_some((1 << s.0, 1 << s.0));
    let lost = (0, FAR);
    let whole = |s| low(s).unwrap_or(lost);
    let (lo, hi) = match calc {
        Calc::Copy | Calc::First => a,
        Calc::Pick => hull(a, b),
        Calc::Add => plus(plus(a, b), c),
        Calc::Sub => (a.0 - b.1, a.1 - b.0),
        Calc::ShlAdd => plus(times(a, power(b)?), c),
        Calc::AddShl => times(plus(a, b), power(c)?),
        Calc::Mul => plus(times(a, b), c),
        Calc::Mul24 => plus(times(whole(a), whole(b)), c),
        Calc::ShlOr => compute(Calc::Or, [times(a, power(b)?), (0, 0), c])?,
        Calc::PackedBits => {
            let n = (b.0 >> 16 & 127).min(32);
            let first = b.0 & 31;
            compute(Calc::Bits, [a, (first, first), (n, n)]).filter(|_| b.0 == b.1)?
        }
        // Above a mask nothing of the other counts, known or not.
        Calc::AndOr => {
            let mask = |s| low(s).unwrap_or(ANY);
            bits(calc, mask(a), mask(b), low(c)?)
        }
        _ => match (low(a), low(b), low(c)) {
            (Some(a), Some(b), Some(c)) => bits(calc, a, b, c),
            _ => lost,
        },
    };
    Some((lo.clamp(-FAR, FAR), hi.clamp(-FAR, FAR)))
}

/// What a calculation that is no sum makes of u32s.
fn bits(calc: Calc, a: Span, b: Span, c: Span) -> Span {
    let field = |n: i64| (1i64 << n.clamp(0, 32)) - 1;
    let below = |s: i64| field(64 - i64::from(s.leading_zeros()));
    let exact = a.0 == a.1 && b.0 == b.1 && c.0 == c.1;
    let (x, y, z) = (a.0, b.0, c.0);
    let one = |x| (x, x);
    match calc {
        Calc::Min => (a.0.min(b.0), a.1.min(b.1)),
        Calc::Max => (a.0.max(b.0), a.1.max(b.1)),
        Calc::Shr => (a.0 >> b.1.min(31), a.1 >> b.0.min(31)),
        Calc::AndOr if exact => one(x & y | z),
        Calc::Or if exact => one(x | y | z),
        Calc::Xor if exact => one(x ^ y),
        Calc::Bits if exact => one(x >> (y & 31) & field(z)),
        Calc::AndOr if c == (0, 0) => (0, a.1.min(b.1)),
        Calc::AndOr => (c.0, below(a.1.min(b.1) | c.1)),
        Calc::Or => (a.0.max(b.0).max(c.0), below(a.1 | b.1 | c.1)),
        Calc::Xor => (0, below(a.1 | b.1)),
        Calc::Bits if b.0 == b.1 => (0, (a.1 >> (y & 31)).min(field(c.1))),
        Calc::Bits => (0, a.1.min(field(c.1))),
        _ => ANY,
    }
}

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
}

const OFF: i64 = i64::MIN;

impl From<Span> for Value {
    fn from(span: Span) -> Value {
        let (lanes, made, trips) = (None, None, 0);
        Value {
            lanes,
            span,
            made,
            trips,
        }
    }
}

impl Value {
    /// From what each lane holds, none where it is off.
    fn of(spans: impl Iterator<Item = Option<Span>>) -> Value {
        let mut width = 0;
        let lane = |s: Option<Span>| match s {
            Some(s) => {
                width = width.max(s.1 - s.0);
                s.0
            }
            None => OFF,
        };
        let lanes: Rc<[i64]> = spans.map(lane).collect();
        match lanes.iter().all(|&l| l == lanes[0]) && lanes[0] != OFF {
            true => Value::from((lanes[0], lanes[0] + width)),
            false => Value {
                lanes: Some(lanes),
                ..Value::from((0, width))
            },
        }
    }

    /// What lane `l` holds, none if it is off.
    fn lane(&self, l: usize) -> Option<Span> {
        let base = self.lanes.as_ref().map_or(0, |lanes| lanes[l]);
        (base != OFF).then(|| (base + self.span.0, base + self.span.1))
    }

    /// What the lanes that are on hold, none if all are off.
    fn hull(&self) -> Option<Span> {
        let Some(lanes) = &self.lanes else {
            return Some(self.span);
        };
        let on = || lanes.iter().filter(|&&l| l != OFF);
        Some(plus((*on().min()?, *on().max()?), self.span))
    }

    /// Whether it may be more than a u32 holds, by no one multiple of 2^32.
    fn wraps(&self) -> bool {
        self.span.1 - self.span.0 > TOP
    }

    /// Any of what this and `other` hold.
    fn or(&self, other: &Value) -> Value {
        let joined = if self.lanes == other.lanes {
            Value {
                span: hull(self.span, other.span),
                ..self.clone()
            }
        } else {
            let n = self
                .lanes
                .as_ref()
                .or(other.lanes.as_ref())
                .map_or(0, |l| l.len());
            Value::of((0..n).map(|l| match (self.lane(l), other.lane(l)) {
                (Some(a), Some(b)) => Some(hull(a, b)),
                (a, b) => a.or(b),
            }))
        };
        let made = match (self.wraps(), other.wraps()) {
            (true, _) => self.made,
            (_, true) => other.made,
            _ => self.made.filter(|_| self.made == other.made),
        };
        let trips = self.trips.max(other.trips);
        Value {
            made,
            trips,
            ..joined
        }
    }

    /// Off in the lanes, of `n`, where it is not in `keep`.
    fn within(&self, keep: Span, n: usize) -> Value {
        let cut = |s: Span| Some((s.0.max(keep.0), s.1.min(keep.1))).filter(|s| s.0 <= s.1);
        let cut = Value::of((0..n).map(|l| self.lane(l).and_then(cut)));
        Value {
            made: self.made,
            trips: self.trips,
            ..cut
        }
    }
}

/// `x` is in `keep` in every lane a mask has on.
#[derive(Clone, Debug, PartialEq)]
struct Fact {
    mask: Cell,
    x: Cell,
    keep: Span,
}

type Values = Vec<(Cell, Value)>;

/// What is known at a point, ordered by cell.
#[derive(Clone, Debug, Default)]
struct Known {
    values: Values,
    facts: Vec<Fact>,
    /// The values where each open lane region starts.
    outside: Vec<Rc<Values>>,
}

impl Known {
    fn get(&self, c: Cell) -> Option<&Value> {
        let at = self.values.binary_search_by_key(&c, |v| v.0).ok()?;
        Some(&self.values[at].1)
    }

    fn set(&mut self, c: Cell, value: Option<Value>) {
        match (self.values.binary_search_by_key(&c, |v| v.0), value) {
            (Ok(at), Some(value)) => self.values[at].1 = value,
            (Ok(at), None) => _ = self.values.remove(at),
            (Err(at), Some(value)) => self.values.insert(at, (c, value)),
            (Err(_), None) => {}
        }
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
    vector: Vec<bool>,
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
        let mut vector = vec![false; f.ncells()];
        for v in f.values.iter().filter(|v| v.file != File::S) {
            vector[v.cell as usize..(v.cell + v.n) as usize].fill(true);
        }
        let lanes = f.launch.wgsize as usize;
        Ranges {
            f,
            lanes,
            block,
            last,
            vector,
        }
    }

    /// The argument dword at byte `at` of the block.
    fn argument(&self, at: i64) -> Option<Value> {
        let mut args = self.f.launch.args.iter();
        let span = args.find_map(|p| match at - i64::from(p.offset) {
            0 if p.kind == "u32" => Some((p.lo?, p.hi?)),
            // A divisor: the number, its inverse and that one's shift.
            8 if p.divisor => Some((0, 31)),
            _ => None,
        });
        span.map(Value::from)
    }

    fn cell(&self, i: &Inst, n: usize) -> Option<Cell> {
        match i.args.get(n)?.arg {
            Arg::Reg(r) if r.n == 1 => Some(self.f.cells(r).start),
            Arg::Named(c, 1) => Some(c),
            _ => None,
        }
    }

    /// What operand `n` of `i` holds.
    fn operand(&self, known: &Known, i: &Inst, n: usize) -> Option<Value> {
        match i.args.get(n).filter(|o| !o.neg && !o.abs)?.arg {
            Arg::Int(v) => Some(Value::from((v, v))),
            _ => known.get(self.cell(i, n)?).cloned(),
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
            Source::Just(n) => Some(Value::from((n, n))),
        });
        if calc == Calc::AndOr && v[0].is_some() | v[1].is_some() {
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
            return Some(Value {
                lanes: lanes.clone(),
                made,
                ..Value::from(span)
            });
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
            all.reduce(hull)
        };
        let all: Option<Vec<_>> = (0..self.lanes).map(|l| of(l).map(Some)).collect();
        Some(Value {
            made: v.made,
            ..Value::of(all?.into_iter())
        })
    }

    /// What the lanes of the mask that `i` writes have in common.
    fn facts(&self, known: &Known, i: &Inst) -> Option<Vec<Fact>> {
        let (calc, from) = i.op.calc?;
        let mask = match i.op.is(Flag::WritesExec) {
            true => EXEC,
            false => self.f.defs(i).next()?.cells.start,
        };
        let (most, strict) = match calc {
            Calc::Less(most) => (most, 1),
            Calc::LessEqual(most) | Calc::Equal(most) => (most, 0),
            Calc::Copy | Calc::AndOr | Calc::Masks => {
                let from: Vec<Cell> = self.f.uses(i).map(|t| t.cells.start).collect();
                let of = known.facts.iter().filter(|x| from.contains(&x.mask));
                return Some(of.map(|x| Fact { mask, ..x.clone() }).collect());
            }
            _ => return None,
        };
        let side = |from| match from {
            Source::At(n) => {
                let span = self.operand(known, i, n)?.hull()?;
                Some((self.cell(i, n), span)).filter(|_| span.0 >= 0 && span.1 <= most)
            }
            Source::Just(_) => None,
        };
        let ((a, of_a), (b, of_b)) = (side(from[0])?, side(from[1])?);
        let (mut keep_a, mut keep_b) = ((0, of_b.1 - strict), (of_a.0 + strict, TOP));
        if let Calc::Equal(_) = calc {
            (keep_a, keep_b) = (of_b, of_a);
        }
        let fact = |x: Option<Cell>, keep| x.map(|x| Fact { mask, x, keep });
        Some(
            [fact(a, keep_a), fact(b, keep_b)]
                .into_iter()
                .flatten()
                .collect(),
        )
    }
}

impl Flow for Ranges<'_> {
    type State = Known;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Known {
        let (f, l) = (self.f, &self.f.launch);
        let mut known = Known::default();
        let grid = |d: usize| {
            let most = *l.max_grid.get(d).filter(|_| d < l.wg as usize)?;
            Some(Value::from((0, most as i64 - 1)))
        };
        for (d, id) in f.target.wgids.iter().enumerate() {
            if let Some((c, _)) = f.target.register(id) {
                known.set(c, grid(d));
            }
        }
        let arguments = 2..2 + l.preload;
        for v in f.values.iter().filter(|v| v.n == 1) {
            let value = match (v.file, v.pin) {
                (File::V, Some(0)) => Some(Value::of((0..l.wgsize.into()).map(|l| Some((l, l))))),
                (File::S, Some(p)) if arguments.contains(&p) => self.argument(4 * i64::from(p - 2)),
                (File::S, Some(p)) if p >= arguments.end && f.target.wgids.is_empty() => {
                    grid((p - arguments.end) as usize)
                }
                _ => None,
            };
            known.set(v.cell, value);
        }
        known
    }

    fn join(&self, into: &mut Known, from: &Known, closes: bool) -> bool {
        let facts = into.facts.len();
        into.facts.retain(|x| from.facts.contains(x));
        let outside = into.outside.iter_mut().zip(&from.outside);
        for (a, b) in outside.filter(|(a, b)| !Rc::ptr_eq(a, b)) {
            meet(Rc::make_mut(a), b, closes);
        }
        meet(&mut into.values, &from.values, closes) | (into.facts.len() != facts)
    }

    fn step(&self, k: usize, known: &mut Known) {
        let f = self.f;
        match &f.items[k].what {
            What::Label { .. } => known.values.retain(|v| self.last[v.0 as usize] > k),
            What::Claim(Claim::Assume(lo, hi), regs) => {
                for c in regs.iter().flat_map(|&r| f.cells(r)) {
                    let before = known.get(c).filter(|v| !v.wraps());
                    let both = before.map(|v| v.within((*lo, *hi), self.lanes));
                    known.set(c, Some(both.unwrap_or(Value::from((*lo, *hi)))));
                }
            }
            What::Enter => {
                known.outside.push(Rc::new(known.values.clone()));
                for fact in known.facts.clone().iter().filter(|x| x.mask == EXEC) {
                    let narrow = known.get(fact.x).map(|v| v.within(fact.keep, self.lanes));
                    known.set(fact.x, narrow);
                }
            }
            // Where a lane was off, its vector registers are as they were.
            What::Leave => {
                let outside = known.outside.pop().unwrap_or_default();
                let before = |c| outside.binary_search_by_key(&c, |v| v.0).ok();
                for (c, v) in known
                    .values
                    .iter_mut()
                    .filter(|v| self.vector[v.0 as usize])
                {
                    *v = before(*c).map_or(v.clone(), |at| v.or(&outside[at].1));
                }
            }
            What::Inst(i) => {
                let facts = self.facts(known, i);
                let result = self.result(known, k, i);
                for c in f.defs(i).flat_map(|t| t.cells) {
                    known.set(c, None);
                    known.facts.retain(|x| x.mask != c && x.x != c);
                }
                if let Some(c) = self.cell(i, 0).filter(|_| result.is_some()) {
                    known.set(c, result);
                }
                let loaded = self.loaded(i).into_iter();
                loaded.for_each(|(c, v)| known.set(c, Some(v)));
                known.facts.extend(facts.into_iter().flatten());
            }
            _ => {}
        }
    }
}

/// Keeps what is known on both sides, each value either one. One that changes on
/// a third trip through a loop is not known.
fn meet(into: &mut Values, from: &Values, closes: bool) -> bool {
    let mut changed = false;
    let mut from = from.iter().peekable();
    into.retain_mut(|(c, v)| {
        while from.next_if(|x| x.0 < *c).is_some() {}
        let joined = from.next_if(|x| x.0 == *c).map(|x| v.or(&x.1));
        if joined
            .as_ref()
            .is_some_and(|j| (&j.lanes, j.span) == (&v.lanes, v.span))
        {
            return true;
        }
        changed = true;
        let Some(joined) = joined else { return false };
        let trips = joined.trips + u8::from(closes);
        *v = Value { trips, ..joined };
        trips < 3
    });
    changed
}

/// What the ranges prove.
#[derive(Debug, Default)]
pub struct Proof {
    /// What is wrong.
    pub found: Vec<Diag>,
    /// The bytes `[from, to)` that each LDS access may touch, wave by wave and
    /// in order, where they are known. They are in its region.
    pub bytes: HashMap<usize, Vec<Vec<Span>>>,
    /// How many addresses stay in 32 bits, and how many may not for all that is
    /// known.
    pub addresses: [usize; 2],
}

/// Bounds the addresses and the 24-bit factors of `f`.
pub fn check(f: &Func, g: &Cfg) -> Proof {
    let ranges = Ranges::new(f, g);
    let mut proof = Proof::default();
    visit(g, &ranges, |k, known| {
        if let Some(i) = f.inst(k) {
            proof.found.extend(ranges.factors(known, k, i));
            ranges.address(known, k, i, &mut proof);
        }
    });
    proof
}

impl Ranges<'_> {
    /// The factors of a 24-bit multiply that may be larger.
    fn factors(&self, known: &Known, k: usize, i: &Inst) -> Vec<Diag> {
        let wide = |n: usize| {
            let value = self.operand(known, i, n);
            let span = value.as_ref().and_then(|v| v.hull());
            if span.and_then(low).is_some_and(|s| s.1 < 1 << 24) {
                return None;
            }
            let name = self.name(k, n);
            let message = format!("`{name}` may pass 24 bits, all that `{}` reads", i.op.name);
            let diag = Diag::new(Kind::Range, "past-24-bits", i.loc, message);
            let diag = match value {
                Some(v) => self.told(diag, &v),
                None => diag.here("not bounded").help(assume(&name)),
            };
            Some(diag.help("or multiply in 32 bits: a * b"))
        };
        let multiplies = matches!(i.op.calc, Some((Calc::Mul24, _)));
        (1..3).filter(|_| multiplies).filter_map(wide).collect()
    }

    /// The offsets of a memory access, and the LDS bytes it comes to.
    fn address(&self, known: &Known, k: usize, i: &Inst, proof: &mut Proof) {
        let dma = i.op.unit == Unit::Vmem && i.op.is(Flag::Lds);
        let offset = offset(i).map(|n| (self.name(k, n), self.operand(known, i, n)));
        let m0 = dma.then(|| ("m0".into(), known.get(M0).cloned()));
        for (name, value) in offset.into_iter().chain(m0) {
            let Some(value) = value else {
                proof.addresses[1] += 1;
                continue;
            };
            let Some((lo, hi)) = value.hull() else {
                continue;
            };
            if value.wraps() || lo < 0 || hi > TOP {
                let message = format!("the address of `{}` may pass 32 bits", i.op.name);
                let diag = Diag::new(Kind::Range, "address-wrap", i.loc, message);
                proof
                    .found
                    .push(self.told(diag.here(format!("`{name}` is its offset")), &value));
                continue;
            }
            proof.addresses[0] += 1;
            if i.access.is_some() && (!dma || name == "m0") {
                match self.bytes(i, &value, dma) {
                    Ok(bytes) => _ = proof.bytes.insert(k, bytes),
                    Err(diag) => proof.found.push(self.told(*diag, &value)),
                }
            }
        }
    }

    /// The bytes an LDS access touches from offset `start`, wave by wave.
    fn bytes(&self, i: &Inst, start: &Value, dma: bool) -> Result<Vec<Vec<Span>>, Box<Diag>> {
        let access = i.access.as_ref().expect("an LDS access");
        let region = &self.f.launch.regions[access.region];
        let (base, end) = (i64::from(region.base), i64::from(region.base + region.size));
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
            let from = plus(from, (shift, shift + size));
            for by in [0, second] {
                let by = by + (l % wave) as i64 * each;
                let (a, z) = plus(from, (by, by));
                if a < base || z > end {
                    let message = format!("`{}` may leave `{}`", access.what, region.name);
                    let (a, z) = (a - base, z - base);
                    let here =
                        format!("lane {l} may touch bytes {a} to {z} of its {}", region.size);
                    let diag = Diag::new(Kind::Range, "outside-region", i.loc, message);
                    return Err(Box::new(diag.here(here)));
                }
                waves[l / wave].push((a, z));
            }
        }
        for spans in &mut waves {
            spans.sort_unstable();
            spans.dedup_by(|next, s| {
                let joins = next.0 <= s.1;
                s.1 = if joins { s.1.max(next.1) } else { s.1 };
                joins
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
        let most = if hull.1 >= FAR {
            "anything".into()
        } else {
            hull.1.to_string()
        };
        let source = (1..i.args.len()).find(|&n| matches!(i.args[n].arg, Arg::Reg(_)));
        let source = source.map_or(name.clone(), |n| self.name(k, n));
        diag.label(i.loc, format!("`{name}` may come to {most} here"))
            .help("bound what it comes from: a smaller max_grid, or a range of an argument")
            .help(assume(&source))
    }

    fn name(&self, k: usize, n: usize) -> String {
        let (cells, arg) = (0..0, Some(n));
        self.f.name_of(k, &Touch { cells, arg })
    }
}

fn assume(name: &str) -> String {
    format!("say what is known of it: b.assume({name}, hi=.., why=..)")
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

//! What each scalar dword may hold: addresses that stay inside 32 bits and
//! inside their LDS region, and factors that fit in 24 bits.
//!
//! A value is exact for each lane of the workgroup as far as it comes from the
//! lane's number, plus an interval for what is not known. So the lanes of a wave,
//! and the bytes they touch, need no run of their own.

use std::rc::Rc;

use crate::diag::{Diag, Kind};
use crate::flow::{visit, Cfg, Flow, Way};
use crate::ir::{Arg, Cell, Claim, Field, File, Func, Inst, Touch, What, EXEC, M0};
use crate::table::{Flag, Role, Unit};

/// How an op makes its result from the values `a`, `b` and `c` given it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Calc {
    /// `a`.
    Copy,
    /// `a` or `b`.
    Either,
    /// `a + b + c`.
    Add,
    /// `a - b`.
    Sub,
    /// `(a << b) + c`.
    ShlAdd,
    /// `(a + b) << c`.
    AddShl,
    /// `a * b + c`.
    Mul,
    /// `a * b + c`, of factors of 24 bits.
    Mul24,
    /// `a >> b`.
    Shr,
    /// `a & b | c`.
    AndOr,
    /// `(a << b) | c`.
    ShlOr,
    /// `a | b | c`.
    Or,
    /// `a ^ b`.
    Xor,
    Min,
    Max,
    /// `c` bits of `a` from bit `b`.
    Bits,
    /// The same, `b` holding both.
    PackedBits,
    /// No number: a mask of the lanes other masks have on.
    Masks,
    /// A mask of the lanes where `a < b`, or the like; whether signed.
    Compare(Order, bool),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Order {
    Less,
    LessEqual,
    Equal,
    GreaterEqual,
    Greater,
}

/// Where a calculation takes a value from.
#[derive(Clone, Copy, Debug)]
enum From {
    /// An operand of the instruction.
    At(usize),
    Just(i64),
}
use From::{At, Just};

/// What a canonical op calculates, if it is followed.
fn calc(canon: &str) -> Option<(Calc, [From; 3])> {
    let two = |calc| Some((calc, [At(1), At(2), Just(0)]));
    let turned = |calc| Some((calc, [At(2), At(1), Just(0)]));
    let three = |calc| Some((calc, [At(1), At(2), At(3)]));
    let shifted = |n| Some((Calc::ShlAdd, [At(1), Just(n), At(2)]));
    match canon {
        "s.mov.b32" | "v.mov.b32" | "v.readfirstlane.b32" => {
            Some((Calc::Copy, [At(1), Just(0), Just(0)]))
        }
        "s.mov.b64" | "s.and.b64" | "s.and.saveexec.b32" | "s.and.saveexec.b64" => {
            Some((Calc::Masks, [Just(0); 3]))
        }
        "s.cselect.b32" | "v.cndmask.b32" => two(Calc::Either),
        "s.add.u32" | "s.add.i32" | "v.add.u32" => two(Calc::Add),
        "v.add3.u32" => three(Calc::Add),
        "s.sub.u32" | "s.sub.i32" | "v.sub.u32" => two(Calc::Sub),
        "v.subrev.u32" => turned(Calc::Sub),
        "s.lshl.b32" => two(Calc::ShlAdd),
        "v.lshlrev.b32" => turned(Calc::ShlAdd),
        "s.lshl1.add.u32" => shifted(1),
        "s.lshl2.add.u32" => shifted(2),
        "s.lshl3.add.u32" => shifted(3),
        "s.lshl4.add.u32" => shifted(4),
        "v.lshl.add.u32" => three(Calc::ShlAdd),
        "v.add.lshl.u32" => three(Calc::AddShl),
        "s.mul.i32" | "v.mul.lo.u32" => two(Calc::Mul),
        "v.mul.u32.u24" => two(Calc::Mul24),
        "v.mad.u32.u24" => three(Calc::Mul24),
        "s.lshr.b32" => two(Calc::Shr),
        "v.lshrrev.b32" => turned(Calc::Shr),
        "s.and.b32" | "v.and.b32" => two(Calc::AndOr),
        "v.and.or.b32" => three(Calc::AndOr),
        "v.lshl.or.b32" => three(Calc::ShlOr),
        "s.or.b32" | "v.or.b32" => two(Calc::Or),
        "v.or3.b32" => three(Calc::Or),
        "s.xor.b32" | "v.xor.b32" => two(Calc::Xor),
        "s.min.u32" | "v.min.u32" => two(Calc::Min),
        "s.max.u32" | "v.max.u32" => two(Calc::Max),
        "v.bfe.u32" => three(Calc::Bits),
        "s.bfe.u32" => two(Calc::PackedBits),
        _ => {
            let (order, kind) = canon.strip_prefix("v.cmp.")?.split_once('.')?;
            let order = match order {
                "lt" => Order::Less,
                "le" => Order::LessEqual,
                "eq" => Order::Equal,
                "ge" => Order::GreaterEqual,
                "gt" => Order::Greater,
                _ => return None,
            };
            let signed = kind == "i32";
            (signed || kind == "u32").then_some((
                Calc::Compare(order, signed),
                [At(1), At(2), Just(0)],
            ))
        }
    }
}

/// The least and the greatest of a set of integers.
type Span = (i64, i64);

const TOP: i64 = u32::MAX as i64;

/// The interval's values as a u32, if one multiple of 2^32 off all of them.
fn wrapped((lo, hi): Span) -> Option<Span> {
    let turn = lo.div_euclid(TOP + 1) * (TOP + 1);
    (hi - turn <= TOP).then_some((lo - turn, hi - turn))
}

/// The result on integers, which the register holds modulo 2^32. `Err`: what it
/// comes to where that says nothing of the u32, or none where it is not
/// followed.
fn compute(calc: Calc, a: Span, b: Span, c: Span) -> Result<Span, Option<Span>> {
    let single = |s: Span| (s.0 == s.1).then_some(s.0);
    let shift = |s: Span| single(s).filter(|n| (0..32).contains(n)).ok_or(None);
    let sum = |a: Span, b: Span| (a.0 + b.0, a.1 + b.1);
    let u32s = |s: Span| wrapped(s).ok_or(Some((0, TOP)));
    let filled = |s: i64| (1i64 << (64 - s.leading_zeros())) - 1;
    let bits = |a: Span, first: Option<i64>, n: Span| {
        let a = wrapped(a).unwrap_or((0, TOP));
        let mask = |n: i64| (1i64 << n) - 1;
        match (single(a), first, single(n)) {
            (Some(a), Some(first), Some(n)) => (a >> first & mask(n), a >> first & mask(n)),
            _ => (0, (a.1 >> first.unwrap_or(0)).min(mask(n.1))),
        }
    };
    let times = |a: Span, b: Span| {
        let at = |x: i64, y: i64| x.checked_mul(y).unwrap_or(i64::MAX / 2);
        let ends = [at(a.0, b.0), at(a.0, b.1), at(a.1, b.0), at(a.1, b.1)];
        let far = |x: &i64| *x > i64::MAX / 4 || *x < i64::MIN / 4;
        match ends.iter().any(far) {
            true => Err(Some((0, i64::MAX / 2))),
            false => Ok((*ends.iter().min().unwrap_or(&0), *ends.iter().max().unwrap_or(&0))),
        }
    };
    let out = match calc {
        Calc::Copy => a,
        Calc::Either => (a.0.min(b.0), a.1.max(b.1)),
        Calc::Add => sum(sum(a, b), c),
        Calc::Sub => (a.0 - b.1, a.1 - b.0),
        Calc::ShlAdd => sum(times(a, (1 << shift(b)?, 1 << shift(b)?))?, c),
        Calc::AddShl => times(sum(a, b), (1 << shift(c)?, 1 << shift(c)?))?,
        Calc::Mul => sum(times(a, b)?, c),
        Calc::Mul24 => sum(times(u32s(a)?, u32s(b)?)?, c),
        Calc::Shr => {
            let (a, b) = (u32s(a)?, u32s(b)?);
            (a.0 >> b.1.min(31), a.1 >> b.0.min(31))
        }
        Calc::AndOr | Calc::ShlOr | Calc::Or | Calc::Xor => {
            let (b, c) = (u32s(b)?, u32s(c)?);
            // Above a mask nothing of `a` counts, known or not.
            let a = wrapped(a).or((calc == Calc::AndOr).then_some((0, TOP)));
            let a = a.ok_or(Some((0, TOP)))?;
            match (calc, single(a), single(b), single(c)) {
                (Calc::AndOr, Some(a), Some(b), Some(c)) => (a & b | c, a & b | c),
                (Calc::Or, Some(a), Some(b), Some(c)) => (a | b | c, a | b | c),
                (Calc::Xor, Some(a), Some(b), _) => (a ^ b, a ^ b),
                (Calc::AndOr, ..) if c == (0, 0) => (0, a.1.min(b.1)),
                (Calc::AndOr, ..) => (c.0, filled(a.1.min(b.1) | c.1)),
                (Calc::ShlOr, ..) => {
                    let a = times(a, (1 << shift(b)?, 1 << shift(b)?))?;
                    if a.1 > TOP {
                        return Err(None);
                    }
                    match (single(a), single(c)) {
                        (Some(a), Some(c)) => (a | c, a | c),
                        _ => (a.0.max(c.0), filled(a.1 | c.1)),
                    }
                }
                (Calc::Or, ..) => (a.0.max(b.0).max(c.0), filled(a.1 | b.1 | c.1)),
                _ => (0, filled(a.1 | b.1)),
            }
        }
        Calc::Min | Calc::Max => {
            let (a, b) = (u32s(a)?, u32s(b)?);
            match calc {
                Calc::Min => (a.0.min(b.0), a.1.min(b.1)),
                _ => (a.0.max(b.0), a.1.max(b.1)),
            }
        }
        Calc::Bits => bits(a, shift(b).ok(), (c.0.clamp(0, 31), c.1.clamp(0, 31))),
        Calc::PackedBits => {
            let b = single(b).ok_or(None)?;
            let n = (b >> 16 & 127).min(32);
            bits(a, Some(b & 31), (n, n))
        }
        Calc::Masks | Calc::Compare(..) => return Err(None),
    };
    match out.1 - out.0 <= TOP {
        true => Ok(out),
        false => Err(Some(out)),
    }
}

/// Where a value may have passed 32 bits, and what it came to there.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Lost {
    item: usize,
    span: Span,
}

/// What a dword holds in each lane: `lanes`, if the lanes differ, plus
/// something in `lo..=hi`.
#[derive(Clone, Debug, PartialEq)]
struct Value {
    /// [`OFF`] in a lane that is off wherever it is read.
    lanes: Option<Rc<[i64]>>,
    span: Span,
    lost: Option<Lost>,
    /// The item that calculated it, if one did.
    made: Option<usize>,
    /// How often a loop's trips have widened it.
    trips: u8,
}

const OFF: i64 = i64::MIN;

impl Value {
    fn new(lo: i64, hi: i64) -> Value {
        let (lanes, lost, made) = (None, None, None);
        Value { lanes, span: (lo, hi), lost, made, trips: 0 }
    }

    /// From what each lane holds, none where the lane is off. None if all are.
    fn of(spans: &[Option<Span>]) -> Option<Value> {
        let on = || spans.iter().flatten();
        let width = on().map(|s| s.1 - s.0).max()?;
        let first = on().next()?.0;
        if spans.iter().all(|s| s.is_some_and(|s| s.0 == first)) {
            return Some(Value::new(first, first + width));
        }
        let lanes = spans.iter().map(|s| s.map_or(OFF, |s| s.0)).collect();
        Some(Value { lanes: Some(lanes), ..Value::new(0, width) })
    }

    /// What lane `l` holds, none if it is off.
    fn lane(&self, l: usize) -> Option<Span> {
        let base = self.lanes.as_ref().map_or(0, |lanes| lanes[l]);
        (base != OFF).then(|| (base + self.span.0, base + self.span.1))
    }

    /// What these lanes hold.
    fn within(&self, lanes: std::ops::Range<usize>) -> Option<Span> {
        let Some(all) = &self.lanes else {
            return Some(self.span);
        };
        let on = || all[lanes.clone()].iter().filter(|&&l| l != OFF);
        Some((on().min()? + self.span.0, on().max()? + self.span.1))
    }

    fn hull(&self) -> Span {
        let n = self.lanes.as_ref().map_or(0, |l| l.len());
        self.within(0..n).unwrap_or(self.span)
    }

    /// What it holds where this or `other` may be there.
    fn or(&self, other: &Value) -> Value {
        let lost = self.lost.or(other.lost);
        let made = self.made.filter(|_| self.made == other.made);
        let trips = self.trips.max(other.trips);
        if lost.is_some() {
            return Value { lost, made, trips, ..Value::new(0, TOP) };
        }
        let join = |a: Span, b: Span| (a.0.min(b.0), a.1.max(b.1));
        if self.lanes == other.lanes {
            let (lanes, span) = (self.lanes.clone(), join(self.span, other.span));
            return Value { lanes, span, lost, made, trips };
        }
        let n = [self, other].iter().find_map(|v| v.lanes.as_ref()).map_or(0, |l| l.len());
        let both = |l| match (self.lane(l), other.lane(l)) {
            (Some(a), Some(b)) => Some(join(a, b)),
            (a, b) => a.or(b),
        };
        let joined = Value::of(&(0..n).map(both).collect::<Vec<_>>());
        Value { made, trips, ..joined.unwrap_or_else(|| self.clone()) }
    }

    /// What it holds in the lanes where it is in `keep`; the others are off.
    fn narrowed(&self, keep: Span, lanes: usize) -> Value {
        let cut = |s: Span| Some((s.0.max(keep.0), s.1.min(keep.1))).filter(|s| s.0 <= s.1);
        let cut = |l| self.lane(l).and_then(cut);
        let n = if self.lanes.is_some() { lanes } else { 1 };
        let narrow = Value::of(&(0..n).map(cut).collect::<Vec<_>>());
        Value { made: self.made, trips: self.trips, ..narrow.unwrap_or_else(|| self.clone()) }
    }
}

/// `x` is in `keep` in every lane a mask has on. (`signed`: if it is below
/// 2^31.)
#[derive(Clone, Debug, PartialEq)]
struct Fact {
    mask: Cell,
    x: Cell,
    keep: Span,
    signed: bool,
}

/// What is known at a point, by cell.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Known {
    values: Vec<(Cell, Value)>,
    facts: Vec<Fact>,
    /// The values where each open lane region starts.
    outside: Vec<Rc<Vec<(Cell, Value)>>>,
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
    calcs: Vec<Option<(Calc, [From; 3])>>,
    /// The registers of the argument block's address, if nothing writes them.
    block: Option<Cell>,
    /// Per cell, one past the last item that may still read it.
    last: Vec<usize>,
    /// Per cell, whether it has a value for each lane.
    per_lane: Vec<bool>,
}

impl<'a> Ranges<'a> {
    fn new(f: &'a Func, g: &Cfg) -> Ranges<'a> {
        // What a loop reads it may read again until its end.
        let mut until: Vec<usize> = (1..=f.items.len()).collect();
        for l in g.loops() {
            until[l.items.clone()].iter_mut().for_each(|u| *u = l.items.end.max(*u));
        }
        let mut last = vec![0; f.ncells()];
        for (k, i) in f.insts() {
            for c in f.uses(i).flat_map(|t| t.cells) {
                last[c as usize] = until[k].max(last[c as usize]);
            }
        }
        let written = |c: Cell| f.insts().any(|(_, i)| f.defs(i).any(|t| t.cells.contains(&c)));
        let block = f.values.iter().find(|v| v.file == File::S && v.pin == Some(0) && v.n == 2);
        let block = block.map(|v| v.cell).filter(|&c| !written(c) && !written(c + 1));
        let calcs = |k| calc(f.inst(k)?.op.canon);
        let calcs = (0..f.items.len()).map(calcs).collect();
        let mut per_lane = vec![false; f.ncells()];
        for v in f.values.iter().filter(|v| v.file != File::S) {
            per_lane[v.cell as usize..(v.cell + v.n) as usize].fill(true);
        }
        Ranges { f, calcs, block, last, per_lane }
    }

    /// The argument dword at byte `at` of the block.
    fn argument(&self, at: i64) -> Option<Value> {
        self.f.params.iter().find_map(|p| match at - i64::from(p.offset) {
            0 if p.kind == "u32" => Some(Value::new(p.lo?, p.hi?)),
            // A divisor: the number, its inverse and that one's shift.
            8 if p.divisor => Some(Value::new(0, 31)),
            _ => None,
        })
    }

    fn cell(&self, arg: &Arg) -> Option<Cell> {
        match *arg {
            Arg::Reg(r) if r.n == 1 => Some(self.f.cells(r).start),
            Arg::Named(c, 1) => Some(c),
            _ => None,
        }
    }

    /// What operand `n` of `i` holds.
    fn operand(&self, known: &Known, i: &Inst, n: usize) -> Option<Value> {
        let o = i.args.get(n).filter(|o| !o.neg && !o.abs)?;
        match o.arg {
            Arg::Int(v) => Some(Value::new(v, v)),
            _ => known.get(self.cell(&o.arg)?).cloned(),
        }
    }

    /// The arguments a scalar load brings, by cell.
    fn loaded<'s>(&'s self, i: &'s Inst) -> impl Iterator<Item = (Cell, Value)> + 's {
        let arg = |n: usize| i.args.get(n).map(|o| &o.arg);
        let place = match (arg(0), arg(1), arg(2)) {
            (Some(&Arg::Reg(to)), Some(&Arg::Reg(base)), Some(&Arg::Int(at)))
                if i.op.unit == Unit::Smem && self.block == Some(self.f.cells(base).start) =>
            {
                Some((self.f.cells(to), at))
            }
            _ => None,
        };
        let each = |(to, at): (std::ops::Range<Cell>, i64)| {
            to.zip((at..).step_by(4)).filter_map(|(c, at)| Some((c, self.argument(at)?)))
        };
        place.into_iter().flat_map(each)
    }

    /// What `calc` makes of `from`.
    fn result(&self, known: &Known, k: usize, calc: Calc, from: [From; 3]) -> Option<Value> {
        let i = self.f.inst(k)?;
        // Above a mask nothing of the other factor counts, known or not.
        let masks = calc == Calc::AndOr;
        let any = || masks.then(|| Value::new(0, TOP));
        let mut v = Vec::with_capacity(3);
        for from in from {
            v.push(match from {
                At(n) => self.operand(known, i, n).or_else(any)?,
                Just(n) => Value::new(n, n),
            });
        }
        let lost = v.iter().find_map(|v| v.lost).filter(|_| !masks);
        let uniform = v.iter().all(|v| v.lanes.is_none());
        let mut past = lost.map(|l| (l.item, l.span));
        let mut one = |a: Option<Span>, b: Option<Span>, c: Option<Span>| {
            let made = compute(calc, a?, b?, c?);
            if let Err(Some(span)) = made {
                past.get_or_insert((k, span));
            }
            Some(made)
        };
        let made = if past.is_some() {
            None
        } else if uniform {
            let span = one(Some(v[0].span), Some(v[1].span), Some(v[2].span))?;
            span.ok().map(|s| Value::new(s.0, s.1))
        } else {
            let mut spans = Vec::with_capacity(self.f.wgsize as usize);
            for l in 0..self.f.wgsize as usize {
                spans.push(match one(v[0].lane(l), v[1].lane(l), v[2].lane(l)) {
                    Some(Ok(span)) => Some(span),
                    Some(Err(_)) => break,
                    None => None,
                });
            }
            let whole = spans.len() == self.f.wgsize as usize;
            whole.then(|| Value::of(&spans)).flatten()
        };
        let lost = past.map(|(item, span)| Lost { item, span });
        let made = made.or(lost.map(|_| Value::new(0, TOP)))?;
        Some(Value { lost, made: Some(k), ..made })
    }

    /// What the lanes of the masks that item `k` writes have in common.
    fn facts(&self, known: &Known, k: usize) -> Vec<Fact> {
        let Some((i, (calc, _))) = self.f.inst(k).zip(self.calcs[k]) else {
            return Vec::new();
        };
        let mask = match i.op.is(Flag::WritesExec) {
            true => EXEC,
            false => self.f.defs(i).next().map_or(EXEC, |t| t.cells.start),
        };
        let Calc::Compare(order, signed) = calc else {
            let from: Vec<Cell> = self.f.uses(i).map(|t| t.cells.start).collect();
            let and = matches!(calc, Calc::Copy | Calc::AndOr | Calc::Masks);
            let facts = known.facts.iter().filter(|x| and && from.contains(&x.mask));
            return facts.map(|x| Fact { mask, ..x.clone() }).collect();
        };
        let turned = match order {
            Order::Less => Order::Greater,
            Order::LessEqual => Order::GreaterEqual,
            Order::Equal => Order::Equal,
            Order::GreaterEqual => Order::LessEqual,
            Order::Greater => Order::Less,
        };
        let one = |(x, y, order): (usize, usize, Order)| {
            let x = self.cell(&i.args.get(x)?.arg)?;
            let y = self.operand(known, i, y).filter(|y| y.lost.is_none())?;
            let (lo, hi) = y.hull();
            let (keep, below) = match order {
                Order::Less => ((0, hi - 1), true),
                Order::LessEqual => ((0, hi), true),
                Order::Equal => ((lo, hi), false),
                Order::GreaterEqual => ((lo, TOP), false),
                Order::Greater => ((lo + 1, TOP), false),
            };
            let signed = signed && below;
            (lo >= 0 && hi <= TOP).then_some(Fact { mask, x, keep, signed })
        };
        [(1, 2, order), (2, 1, turned)].into_iter().filter_map(one).collect()
    }
}

impl Flow for Ranges<'_> {
    type State = Known;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Known {
        let f = self.f;
        let mut known = Known::default();
        let grid = |d: usize| Some(Value::new(0, *f.max_grid.get(d)? as i64 - 1));
        for (d, &c) in f.target.wgids.iter().enumerate().take(f.wg as usize) {
            known.set(c, grid(d));
        }
        for v in &f.values {
            let value = match (v.file, v.pin) {
                (File::V, Some(0)) => {
                    let lanes = (f.wgsize > 1).then(|| (0..i64::from(f.wgsize)).collect());
                    Some(Value { lanes, ..Value::new(0, 0) })
                }
                (File::S, Some(p)) if (2..2 + f.preload).contains(&p) => {
                    self.argument(4 * i64::from(p - 2))
                }
                (File::S, Some(p)) if f.target.wgids.is_empty() && p >= 2 + f.preload => {
                    let d = (p - 2 - f.preload) as usize;
                    grid(d).filter(|_| d < f.wg as usize)
                }
                _ => None,
            };
            known.set(v.cell, value.filter(|_| v.n == 1));
        }
        known
    }

    fn join(&self, into: &mut Known, from: &Known, closes: bool) -> bool {
        let old = into.facts.len();
        into.facts.retain(|x| from.facts.contains(x));
        let outside = into.outside.iter_mut().zip(&from.outside);
        for (a, b) in outside.filter(|(a, b)| !Rc::ptr_eq(a, b)) {
            let mut joined = (**a).clone();
            meet(&mut joined, b, closes);
            *a = Rc::new(joined);
        }
        meet(&mut into.values, &from.values, closes) | (into.facts.len() != old)
    }

    fn step(&self, k: usize, known: &mut Known) {
        let f = self.f;
        match &f.items[k].what {
            What::Label { .. } => known.values.retain(|v| self.last[v.0 as usize] > k),
            What::Claim(Claim::Assume(lo, hi), regs) => {
                for c in regs.iter().flat_map(|&r| f.cells(r)) {
                    let said = Value { made: Some(k), ..Value::new(*lo, *hi) };
                    let before = known.get(c).filter(|v| v.lost.is_none());
                    let both = before.map(|v| v.narrowed((*lo, *hi), f.wgsize as usize));
                    known.set(c, both.or(Some(said)));
                }
            }
            What::Enter => {
                known.outside.push(Rc::new(known.values.clone()));
                for fact in known.facts.clone().iter().filter(|x| x.mask == EXEC) {
                    let Some(v) = known.get(fact.x).filter(|v| v.lost.is_none()) else {
                        continue;
                    };
                    if !fact.signed || v.hull().1 <= TOP / 2 {
                        let narrow = v.narrowed(fact.keep, f.wgsize as usize);
                        known.set(fact.x, Some(narrow));
                    }
                }
            }
            // Where a lane was off, its vector registers are as they were.
            What::Leave => {
                let outside = known.outside.pop().unwrap_or_default();
                for (c, v) in known.values.iter_mut().filter(|v| self.per_lane[v.0 as usize]) {
                    if let Ok(at) = outside.binary_search_by_key(c, |v| v.0) {
                        *v = v.or(&outside[at].1);
                    }
                }
            }
            What::Inst(i) => {
                let facts = self.facts(known, k);
                let mut made = Vec::new();
                let first = i.args.first().and_then(|o| self.cell(&o.arg));
                if let (Some((calc, from)), Some(c)) = (self.calcs[k], first) {
                    made.extend(self.result(known, k, calc, from).map(|v| (c, v)));
                }
                made.extend(self.loaded(i));
                for c in f.defs(i).flat_map(|t| t.cells) {
                    known.set(c, None);
                    known.facts.retain(|x| x.mask != c && x.x != c);
                }
                made.into_iter().for_each(|(c, v)| known.set(c, Some(v)));
                known.facts.extend(facts);
            }
            _ => {}
        }
    }
}

/// Keeps what is known on both sides, each value either one. One that changes on
/// a third trip through a loop is not known.
fn meet(into: &mut Vec<(Cell, Value)>, from: &[(Cell, Value)], closes: bool) -> bool {
    let mut changed = false;
    let mut from = from.iter().peekable();
    into.retain_mut(|(c, v)| {
        while from.next_if(|x| x.0 < *c).is_some() {}
        let Some((_, other)) = from.next_if(|x| x.0 == *c) else {
            changed = true;
            return false;
        };
        let joined = v.or(other);
        if (&joined.lanes, joined.span, joined.lost) == (&v.lanes, v.span, v.lost) {
            return true;
        }
        changed = true;
        *v = Value { trips: joined.trips + u8::from(closes), ..joined };
        v.trips < 3
    });
    changed
}

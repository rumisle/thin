//! What each scalar dword may hold: addresses that stay inside 32 bits and
//! inside their LDS region, and factors that fit in 24 bits.
//!
//! A value is exact for each lane of the workgroup as far as it comes from the
//! lane's number, plus an interval for what is not known. So the lanes of a wave,
//! and the bytes they touch, need no run of their own.

use std::collections::HashMap;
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
enum Source {
    /// An operand of the instruction.
    At(usize),
    Just(i64),
}
use Source::{At, Just};

/// What a canonical op calculates, if it is followed.
fn calc(canon: &str) -> Option<(Calc, [Source; 3])> {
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
            (signed || kind == "u32")
                .then_some((Calc::Compare(order, signed), [At(1), At(2), Just(0)]))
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
            false => Ok((
                *ends.iter().min().unwrap_or(&0),
                *ends.iter().max().unwrap_or(&0),
            )),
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
        Value {
            lanes,
            span: (lo, hi),
            lost,
            made,
            trips: 0,
        }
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
        Some(Value {
            lanes: Some(lanes),
            ..Value::new(0, width)
        })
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
            return Value {
                lost,
                made,
                trips,
                ..Value::new(0, TOP)
            };
        }
        let join = |a: Span, b: Span| (a.0.min(b.0), a.1.max(b.1));
        if self.lanes == other.lanes {
            let (lanes, span) = (self.lanes.clone(), join(self.span, other.span));
            return Value {
                lanes,
                span,
                lost,
                made,
                trips,
            };
        }
        let n = [self, other]
            .iter()
            .find_map(|v| v.lanes.as_ref())
            .map_or(0, |l| l.len());
        let both = |l| match (self.lane(l), other.lane(l)) {
            (Some(a), Some(b)) => Some(join(a, b)),
            (a, b) => a.or(b),
        };
        let joined = Value::of(&(0..n).map(both).collect::<Vec<_>>());
        Value {
            made,
            trips,
            ..joined.unwrap_or_else(|| self.clone())
        }
    }

    /// What it holds in the lanes where it is in `keep`; the others are off.
    fn narrowed(&self, keep: Span, lanes: usize) -> Value {
        let cut = |s: Span| Some((s.0.max(keep.0), s.1.min(keep.1))).filter(|s| s.0 <= s.1);
        let cut = |l| self.lane(l).and_then(cut);
        let n = if self.lanes.is_some() { lanes } else { 1 };
        let narrow = Value::of(&(0..n).map(cut).collect::<Vec<_>>());
        Value {
            made: self.made,
            trips: self.trips,
            ..narrow.unwrap_or_else(|| self.clone())
        }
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
    calcs: Vec<Option<(Calc, [Source; 3])>>,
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
            until[l.items.clone()]
                .iter_mut()
                .for_each(|u| *u = l.items.end.max(*u));
        }
        let mut last = vec![0; f.ncells()];
        for (k, i) in f.insts() {
            for c in f.uses(i).flat_map(|t| t.cells) {
                last[c as usize] = until[k].max(last[c as usize]);
            }
        }
        let written = |c: Cell| {
            f.insts()
                .any(|(_, i)| f.defs(i).any(|t| t.cells.contains(&c)))
        };
        let block = f
            .values
            .iter()
            .find(|v| v.file == File::S && v.pin == Some(0) && v.n == 2);
        let block = block
            .map(|v| v.cell)
            .filter(|&c| !written(c) && !written(c + 1));
        let calcs = |k| calc(f.inst(k)?.op.canon);
        let calcs = (0..f.items.len()).map(calcs).collect();
        let mut per_lane = vec![false; f.ncells()];
        for v in f.values.iter().filter(|v| v.file != File::S) {
            per_lane[v.cell as usize..(v.cell + v.n) as usize].fill(true);
        }
        Ranges {
            f,
            calcs,
            block,
            last,
            per_lane,
        }
    }

    /// The argument dword at byte `at` of the block.
    fn argument(&self, at: i64) -> Option<Value> {
        self.f
            .launch
            .args
            .iter()
            .find_map(|p| match at - i64::from(p.offset) {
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
            to.zip((at..).step_by(4))
                .filter_map(|(c, at)| Some((c, self.argument(at)?)))
        };
        place.into_iter().flat_map(each)
    }

    /// What `calc` makes of `from`.
    fn result(&self, known: &Known, k: usize, calc: Calc, from: [Source; 3]) -> Option<Value> {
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
        let lost = |lost| {
            Some(Value {
                lost: Some(lost),
                made: Some(k),
                ..Value::new(0, TOP)
            })
        };
        if let Some(l) = v.iter().find_map(|v| v.lost).filter(|_| !masks) {
            return lost(l);
        }
        let made = if v.iter().all(|v| v.lanes.is_none()) {
            compute(calc, v[0].span, v[1].span, v[2].span).map(|s| Some(Value::new(s.0, s.1)))
        } else {
            let one = |l| match (v[0].lane(l), v[1].lane(l), v[2].lane(l)) {
                (Some(a), Some(b), Some(c)) => compute(calc, a, b, c).map(Some),
                _ => Ok(None),
            };
            let all: Result<Vec<_>, _> = (0..self.f.launch.wgsize as usize).map(one).collect();
            all.map(|all| Value::of(&all))
        };
        match made {
            Ok(made) => made.map(|made| Value {
                made: Some(k),
                ..made
            }),
            Err(span) => lost(Lost {
                item: k,
                span: span?,
            }),
        }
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
            (lo >= 0 && hi <= TOP).then_some(Fact {
                mask,
                x,
                keep,
                signed,
            })
        };
        [(1, 2, order), (2, 1, turned)]
            .into_iter()
            .filter_map(one)
            .collect()
    }
}

impl Flow for Ranges<'_> {
    type State = Known;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Known {
        let f = self.f;
        let mut known = Known::default();
        let grid = |d: usize| Some(Value::new(0, *f.launch.max_grid.get(d)? as i64 - 1));
        for (d, id) in f.target.wgids.iter().enumerate().take(f.launch.wg as usize) {
            if let Some((c, _)) = f.target.register(id) {
                known.set(c, grid(d));
            }
        }
        for v in &f.values {
            let value = match (v.file, v.pin) {
                (File::V, Some(0)) => {
                    let lanes =
                        (f.launch.wgsize > 1).then(|| (0..i64::from(f.launch.wgsize)).collect());
                    Some(Value {
                        lanes,
                        ..Value::new(0, 0)
                    })
                }
                (File::S, Some(p)) if (2..2 + f.launch.preload).contains(&p) => {
                    self.argument(4 * i64::from(p - 2))
                }
                (File::S, Some(p)) if f.target.wgids.is_empty() && p >= 2 + f.launch.preload => {
                    let d = (p - 2 - f.launch.preload) as usize;
                    grid(d).filter(|_| d < f.launch.wg as usize)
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
                    let said = Value {
                        made: Some(k),
                        ..Value::new(*lo, *hi)
                    };
                    let before = known.get(c).filter(|v| v.lost.is_none());
                    let both = before.map(|v| v.narrowed((*lo, *hi), f.launch.wgsize as usize));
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
                        let narrow = v.narrowed(fact.keep, f.launch.wgsize as usize);
                        known.set(fact.x, Some(narrow));
                    }
                }
            }
            // Where a lane was off, its vector registers are as they were.
            What::Leave => {
                let outside = known.outside.pop().unwrap_or_default();
                for (c, v) in known
                    .values
                    .iter_mut()
                    .filter(|v| self.per_lane[v.0 as usize])
                {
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
        *v = Value {
            trips: joined.trips + u8::from(closes),
            ..joined
        };
        v.trips < 3
    });
    changed
}

/// The LDS bytes an access may touch.
#[derive(Clone, Debug)]
pub struct Bytes {
    start: Value,
    /// Bytes from the first to the second place of an op of two.
    second: i64,
    size: i64,
}

impl Bytes {
    /// Those lane `l` touches first, `[from, to)`, and how far on it touches as
    /// many again; none if it is off.
    pub fn lane(&self, l: usize) -> Option<(Span, i64)> {
        let (lo, hi) = self.start.lane(l)?;
        Some(((lo, hi + self.size), self.second))
    }

    /// From the first to the last that these lanes touch.
    pub fn within(&self, lanes: std::ops::Range<usize>) -> Option<Span> {
        let (lo, hi) = self.start.within(lanes)?;
        Some((lo + self.second.min(0), hi + self.size + self.second.max(0)))
    }
}

/// What the ranges prove.
#[derive(Debug, Default)]
pub struct Proof {
    /// What is wrong.
    pub found: Vec<Diag>,
    /// The bytes of each LDS access that is known to stay in its region.
    pub bytes: HashMap<usize, Bytes>,
    /// Addresses that are known not to pass 32 bits, and those that are not.
    pub addresses: [usize; 2],
    /// LDS accesses that are not known to stay in their region.
    pub loose: usize,
}

impl Proof {
    /// What is proved, for a person.
    pub fn summary(&self) -> String {
        let [bound, free] = self.addresses;
        let mut out = format!("\n  addresses: {bound} stay in 32 bits, {free} are not bounded");
        if self.loose + self.bytes.len() > 0 {
            let (kept, loose) = (self.bytes.len(), self.loose);
            out +=
                &format!("\n  lds: {kept} accesses stay in their region, {loose} are not bounded");
        }
        out
    }
}

/// Bounds the addresses and the 24-bit factors of `f`.
pub fn check(f: &Func, g: &Cfg) -> Proof {
    let ranges = Ranges::new(f, g);
    let mut proof = Proof::default();
    visit(g, &ranges, |k, known| {
        if let Some(i) = f.inst(k) {
            ranges.factors(known, k, i, &mut proof);
            ranges.address(known, k, i, &mut proof);
        }
    });
    proof
}

impl Ranges<'_> {
    /// The factors of a 24-bit multiply.
    fn factors(&self, known: &Known, k: usize, i: &Inst, proof: &mut Proof) {
        let Some((Calc::Mul24, _)) = self.calcs[k] else {
            return;
        };
        for n in 1..=2 {
            let value = self.operand(known, i, n);
            let span = value
                .as_ref()
                .filter(|v| v.lost.is_none())
                .and_then(|v| wrapped(v.hull()));
            if span.is_some_and(|s| s.1 < 1 << 24) {
                continue;
            }
            let name = self.name(k, n);
            let message = format!("`{name}` may pass 24 bits, all that `{}` reads", i.op.name);
            let mut diag = Diag::new(Kind::Range, "past-24-bits", i.loc, message);
            diag = match span {
                Some(s) => diag.here(format!("up to {} here", s.1)),
                None => diag.here("not bounded here"),
            };
            diag = match value {
                Some(v) => self.told(diag, &v),
                None => diag.help(format!(
                    "say what is known of it: b.assume({name}, hi=.., why=..)"
                )),
            };
            proof.found.push(diag.help("or multiply in 32 bits: a * b"));
        }
    }

    /// The offset of a memory access, and the LDS bytes it comes to.
    fn address(&self, known: &Known, k: usize, i: &Inst, proof: &mut Proof) {
        let dma = i.op.unit == Unit::Vmem && i.op.is(Flag::Lds);
        let place = self.place(i);
        let given = match (dma, place) {
            (true, _) => known.get(M0).cloned(),
            (_, Some(n)) => self.operand(known, i, n),
            _ => return,
        };
        let region = i.access.as_ref().map(|a| &self.f.launch.regions[a.region]);
        let Some(value) = given else {
            proof.addresses[1] += 1;
            proof.loose += usize::from(region.is_some());
            return;
        };
        let name = place.map_or("m0".into(), |n| self.name(k, n));
        let (lo, hi) = value.hull();
        if value.lost.is_some() || lo < 0 || hi > TOP {
            let message = format!("the address of `{}` may pass 32 bits", i.op.name);
            let mut diag = Diag::new(Kind::Range, "address-wrap", i.loc, message)
                .here(format!("`{name}` is its offset"));
            if value.lost.is_none() {
                diag = diag.note(format!("`{name}` is in {lo} .. {hi}"));
            }
            proof.found.push(self.told(diag, &value));
            return;
        }
        proof.addresses[0] += 1;
        let Some(region) = region else { return };
        let bytes = self.bytes(i, value, dma);
        let (from, to) = bytes
            .within(0..self.f.launch.wgsize as usize)
            .unwrap_or((lo, hi));
        let (base, end) = (i64::from(region.base), i64::from(region.base + region.size));
        if base <= from && to <= end {
            proof.bytes.insert(k, bytes);
            return;
        }
        let out = |l: &usize| {
            let lane = bytes.within(*l..l + 1);
            lane.is_some_and(|b| b.0 < base || b.1 > end)
        };
        let lane = (0..self.f.launch.wgsize as usize).find(out);
        let lane = lane.filter(|_| bytes.start.lanes.is_some());
        let what = i.access.as_ref().map_or("", |a| &a.what);
        let message = format!("`{what}` may leave `{}`", region.name);
        let mut diag = Diag::new(Kind::Range, "outside-region", i.loc, message);
        diag = match lane.and_then(|l| Some((l, bytes.within(l..l + 1)?))) {
            Some((l, (a, z))) => {
                let (a, z) = (a - base, z - base);
                diag.here(format!("lane {l} touches bytes {a} to {z} of it"))
            }
            None => diag.here(format!(
                "touches bytes {} to {} of it",
                from - base,
                to - base
            )),
        };
        diag = diag.note(format!("`{}` has {} bytes", region.name, region.size));
        proof.found.push(self.told(diag, &bytes.start));
    }

    /// The operand that is a 32-bit offset.
    fn place(&self, i: &Inst) -> Option<usize> {
        let first = usize::from(i.op.slots.first().is_some_and(|s| s.role == Role::W));
        let set = |name: &str| i.fields.iter().any(|x| x.0 == name && x.1 != Field::Int(0));
        match i.op.unit {
            Unit::Ds if !i.op.is(Flag::CrossLane) && !i.op.is(Flag::Nop) => Some(first),
            // Beside a scalar base.
            Unit::Vmem if i.op.is(Flag::Flat) => {
                let scalar = |a: &Arg| match a {
                    Arg::Reg(r) => r.n == 2 && self.f.values[r.val as usize].file == File::S,
                    _ => false,
                };
                i.args.iter().any(|o| scalar(&o.arg)).then_some(first)
            }
            Unit::Vmem => set("offen").then_some(usize::from(!i.op.is(Flag::Lds))),
            _ => None,
        }
    }

    /// The bytes an access from offset `start` touches.
    fn bytes(&self, i: &Inst, start: Value, dma: bool) -> Bytes {
        let field = |name: &str| match i.fields.iter().find(|x| x.0 == name) {
            Some((_, Field::Int(n))) => *n,
            _ => 0,
        };
        let size = i64::from(i.op.bytes);
        let (class, _) = i.op.encodings[0];
        let pair = class.modifiers.iter().any(|m| m.name == "offset1");
        let apart = if i.op.is(Flag::Stride64) {
            64 * size
        } else {
            size
        };
        let (first, second) = (field("offset0") * apart, field("offset1") * apart);
        let shift = field("offset") + first;
        let mut start = Value {
            span: (start.span.0 + shift, start.span.1 + shift),
            ..start
        };
        if dma {
            // Each lane's data follows the lane's before it.
            let each = if size > 4 { 16 } else { 4 };
            let wave = i64::from(self.f.target.wave);
            let lanes = (0..i64::from(self.f.launch.wgsize)).map(|l| l % wave * each);
            start.lanes = Some(lanes.collect());
        }
        let second = if pair { second - first } else { 0 };
        Bytes {
            start,
            second,
            size,
        }
    }

    /// Adds where a value comes from.
    fn told(&self, diag: Diag, value: &Value) -> Diag {
        let item = value.lost.map(|l| l.item).or(value.made);
        let Some((k, i)) = item.and_then(|k| Some((k, self.f.inst(k)?))) else {
            return diag;
        };
        let name = self.name(k, 0);
        let diag = match value.lost {
            Some(l) if l.span.1 > TOP => {
                diag.label(i.loc, format!("`{name}` may come to {} here", l.span.1))
            }
            Some(_) => diag.label(i.loc, format!("`{name}` may wrap here")),
            None => diag.label(i.loc, format!("`{name}` is calculated here")),
        };
        let from = (1..i.args.len()).find(|&n| matches!(i.args[n].arg, Arg::Reg(_)));
        let from = from.map_or(name, |n| self.name(k, n));
        diag.help(format!("bound what it comes from: a smaller max_grid, a range of an argument, or b.assume({from}, hi=.., why=..)"))
    }

    fn name(&self, k: usize, n: usize) -> String {
        let cells = 0..0;
        self.f.name_of(
            k,
            &Touch {
                cells,
                arg: Some(n),
            },
        )
    }
}

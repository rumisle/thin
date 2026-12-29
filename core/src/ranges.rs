//! What each dword may hold: addresses that stay inside 32 bits and inside
//! their LDS region, and factors that fit in 24 bits.
//!
//! A value is an integer, which the register holds modulo 2^32: exact for each
//! lane of the workgroup as far as it comes from the lane's number, plus one of
//! a [`Span`] for what is not known. So the waves need no run of their own.

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::diag::{Diag, Kind};
use crate::flow::{visit, Bits, Cfg, Flow, Way};
use crate::ir::{Arg, Cell, Claim, File, Func, Inst, What, EXEC, M0};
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
        // What is added to the lanes.
        let mut rest = Span::at(0);
        let lane = |s: Option<Span>| match s {
            Some(s) => {
                rest = rest.or(s.plus(Span::at(-s.lo)));
                s.lo
            }
            None => OFF,
        };
        let lanes: Rc<[i64]> = spans.map(lane).collect();
        match lanes.iter().all(|&l| l == lanes[0]) && lanes[0] != OFF {
            true => Value::from(rest.plus(Span::at(lanes[0]))),
            false => Value {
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
        Value {
            made,
            trips,
            ..joined
        }
    }

    /// Off in the lanes, of `n`, where it is not from the one to the other.
    fn within(&self, keep: (i64, i64), n: usize) -> Value {
        let cut = Value::of((0..n).map(|l| self.lane(l)?.within(keep)));
        Value {
            made: self.made,
            trips: self.trips,
            ..cut
        }
    }
}

/// `x` is from the one of `keep` to the other in every lane a mask has on.
#[derive(Clone, Debug, PartialEq)]
struct Fact {
    mask: Cell,
    x: Cell,
    keep: (i64, i64),
}

type Values = BTreeMap<Cell, Value>;

/// What is known at a point.
#[derive(Clone, Default)]
struct Known {
    values: Values,
    facts: Vec<Fact>,
    /// The values where each open lane region starts.
    outside: Vec<Rc<Values>>,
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
        Ranges {
            f,
            lanes,
            block,
            last,
            vectors,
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
            all.reduce(Span::or)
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
                (span.lo >= 0 && span.hi <= most).then(|| (self.cell(i, n), span))
            }
            Source::Just(_) => None,
        };
        let ((a, of_a), (b, of_b)) = (side(from[0])?, side(from[1])?);
        let (mut keep_a, mut keep_b) = ((0, of_b.hi - strict), (of_a.lo + strict, TOP));
        if let Calc::Equal(_) = calc {
            (keep_a, keep_b) = ((of_b.lo, of_b.hi), (of_a.lo, of_a.hi));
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
        for (a, b) in into.outside.iter_mut().zip(&from.outside) {
            if !Rc::ptr_eq(a, b) {
                changed |= join(Rc::make_mut(a), b, closes);
            }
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
                    known
                        .values
                        .insert(c, both.unwrap_or(Value::from(Span::new(*lo, *hi))));
                }
            }
            What::Enter => {
                known.outside.push(Rc::new(known.values.clone()));
                for fact in known.facts.iter().filter(|x| x.mask == EXEC) {
                    if let Some(v) = known.values.get_mut(&fact.x) {
                        *v = v.within(fact.keep, self.lanes);
                    }
                }
            }
            // Where a lane was off, its vector registers are as they were.
            What::Leave => {
                let outside = known.outside.pop().unwrap_or_default();
                for (c, v) in known.values.iter_mut().filter(|v| self.vectors.has(*v.0)) {
                    *v = outside.get(c).map_or(v.clone(), |before| v.or(before));
                }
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
}

/// Keeps what is known on both sides, each value either one. One that changes on
/// a third trip through a loop is not known.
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
        let trips = joined.trips + u8::from(closes);
        *v = Value { trips, ..joined };
        trips < 3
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
                proof.addresses[1] += 1;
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
            .help(assume(&source))
    }

    fn name(&self, k: usize, n: usize) -> String {
        let arg = self.f.inst(k).and_then(|i| i.args.get(n));
        let cells = arg.and_then(|o| self.f.cells_of(&o.arg));
        cells.map_or("...".into(), |c| self.f.name(k, &c))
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

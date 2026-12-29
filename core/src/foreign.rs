//! Code we did not compile, checked as our own is: made a stream of physical
//! registers, it goes through the waits and the hazards the compiler places,
//! which say what is missing. A place in the code is its address.

use std::collections::{BTreeMap, BTreeSet};

use crate::decode::Decoded;
use crate::diag::{Diag, Kind};
use crate::encode::constant;
use crate::flow::Cfg;
use crate::hazards;
use crate::image::{Image, Kernel};
use crate::ir::{meet, Arg, Cells, File, Func, Inst, Item, Launch, Operand, What};
use crate::table::{Flag, Op, Pairs, Role, Target, Unit};
use crate::verify::offset;
use crate::waits::Flight;

/// What is wrong with the code of kernel `k`: waits and wait states missing on some path, and pairs,
/// clauses and offsets the hardware does not run. A place is an address in the image.
pub fn check(image: &Image, k: &Kernel) -> Vec<Diag> {
    let program = image.program(k);
    // What a register jumps to is checked on its own, as if nothing were in flight.
    let functions = image.functions().map(|s| s.at.start);
    let starts = functions.chain([k.code.start]);
    let found = starts.flat_map(|start| from(image.target, &program, start));
    let mut found: Vec<Diag> = found.collect();
    found.sort_by_key(|d| d.labels[0].loc);
    found.dedup();
    found
}

/// What is wrong with the code reached from `start`.
pub fn from(t: &'static Target, program: &BTreeMap<usize, Decoded>, start: usize) -> Vec<Diag> {
    let f = func(t, program, start);
    let g = Cfg::new(&f, None).expect("every branch has its label");
    let mut found = missing(&f, &g);
    let pairs = program.iter().filter_map(|(at, d)| match &d.insts[..] {
        [x, y] if f.items.iter().any(|i| i.loc == *at as u32) => Some([x, y]),
        _ => None,
    });
    found.extend(pairs.filter_map(|pair| unpaired(t.pairs.as_ref()?, pair)));
    let stops = program.iter().flat_map(|(at, d)| {
        let clause = clause(program, *at).err().map(|(end, why)| {
            let diag = Diag::new(Kind::Schedule, "bad-clause", *at as u32, why);
            diag.label(end as u32, "here it ends")
        });
        let offsets = d.insts.iter().filter_map(|i| offset(t, i));
        offsets.chain(clause).map(|diag| (*at as u32, diag))
    });
    let reached = stops.filter(|(at, _)| f.items.iter().any(|i| i.loc == *at));
    found.extend(reached.map(|(_, diag)| diag));
    found
}

/// What may be in any clause, but not first, beside the waits.
const PASSES: [&str; 5] = [
    "s_nop",
    "s_delay_alu",
    "s_setprio",
    "s_version",
    "s_icache_inv",
];

/// What the instructions of one clause have in common, if `op` can be in one: its unit, and of
/// vector memory whether it is flat and what it does.
fn sort(op: &Op) -> Option<(Unit, bool, [bool; 2])> {
    let name = op.name;
    let vector = op.unit == Unit::Vmem;
    match op.unit {
        Unit::Salu => None,
        Unit::Smem if name.starts_with("s_dcache") => None,
        Unit::Valu if name.contains("_f64") => None,
        Unit::Valu | Unit::Matrix => Some((Unit::Valu, false, [false; 2])),
        unit => {
            let does = [Flag::Load, Flag::Store].map(|flag| vector && op.is(flag));
            Some((unit, vector && op.also.is_some(), does))
        }
    }
}

/// Whether the instructions after an `s_clause` at `at` are one: if not, the first that is none of
/// it, and why. The chip stops there. (RDNA4 guide, 5.3 and `S_CLAUSE`.)
pub fn clause(program: &BTreeMap<usize, Decoded>, at: usize) -> Result<(), (usize, String)> {
    let first = &program[&at].insts[0];
    let says = match first.args[..] {
        [Operand {
            arg: Arg::Int(says),
            ..
        }] if first.op.name == "s_clause" => says,
        _ => return Ok(()),
    };
    let count = (says & 0x3F) + 1;
    // (The guide wants two at least, and a gfx1201 ran one.)
    if count > 63 {
        let why = format!("a clause of {count} instructions: it has 63 at most");
        return Err((at, why));
    }
    let (mut next, mut all) = (at + program[&at].size, None);
    for n in 1..=count {
        let Some(d) = program.get(&next) else {
            return Err((
                next,
                format!("a clause of {count} instructions ends after {}", n - 1),
            ));
        };
        let op = d.insts[0].op;
        let passes = PASSES.contains(&op.name) || op.name.starts_with("s_wait_");
        let sort = sort(op);
        if !(passes && n > 1) && (sort.is_none() || all.is_some_and(|all| all != sort)) {
            let of = format!("a clause of {count} instructions of one sort");
            return Err((next, format!("{of} has `{}` for its number {n}", op.name)));
        }
        if !passes {
            all = Some(sort);
        }
        next += d.size;
    }
    Ok(())
}

/// Where a wave goes on after the instruction at `at`, if it does not always jump.
fn next(at: usize, d: &Decoded) -> Option<usize> {
    let falls = !d.insts[0].op.is(Flag::Always);
    falls.then_some(at + d.size)
}

/// The code reached from `start` as a stream, that first.
pub fn func(target: &'static Target, program: &BTreeMap<usize, Decoded>, start: usize) -> Func {
    let (mut reached, mut todo) = (BTreeSet::new(), vec![start]);
    while let Some(at) = todo.pop() {
        if let Some(d) = program.get(&at).filter(|_| reached.insert(at)) {
            todo.extend(d.to.into_iter().chain(next(at, d)));
        }
    }
    let order = reached.range(start..).chain(reached.range(..start));
    stream(target, program, order.copied())
}

/// The instructions at `order` as a stream of physical registers.
pub fn stream(
    target: &'static Target,
    program: &BTreeMap<usize, Decoded>,
    order: impl Iterator<Item = usize> + Clone,
) -> Func {
    let reached: BTreeSet<usize> = order.clone().collect();
    let targets: BTreeSet<usize> = reached.iter().filter_map(|at| program[at].to).collect();
    let mut items = Vec::new();
    let label = |at: usize| What::Label {
        name: format!("L{at:x}"),
        conservative: false,
    };
    let mut push = |at: usize, what| {
        items.push(Item {
            loc: at as u32,
            ..Item::from(what)
        });
    };
    for at in order {
        if targets.contains(&at) {
            push(at, label(at));
        }
        for i in &program[&at].insts {
            push(at, What::Inst(Box::new(i.clone())));
        }
        // No instruction follows: as far as we can say, the wave ends.
        if next(at, &program[&at]).is_some_and(|at| !reached.contains(&at)) {
            let end = Item::new(target, "s_endpgm", Vec::new(), at as u32, "");
            push(at, end.what);
        }
    }
    for at in targets.difference(&reached) {
        push(*at, label(*at));
    }
    Func {
        target,
        symbol: String::new(),
        values: Vec::new(),
        items,
        launch: Launch::default(),
    }
}

/// That item `k` uses `cells` before item `load` has written them.
pub fn in_flight(f: &Func, k: usize, load: usize, cells: &Cells) -> Diag {
    let name = |k: usize| f.inst(k).map_or("", |i| i.op.name);
    let reads = f.inst(k).into_iter().flat_map(|i| f.uses(i));
    let (verb, done) = match reads.map(|t| t.cells).any(|c| meet(&c, cells)) {
        true => ("reads", "read"),
        false => ("writes", "written"),
    };
    let what = format!(
        "`{}` {verb} `{}` while its load is in flight",
        name(k),
        f.name(k, cells)
    );
    let load_op = f.inst(load).into_iter().map(|i| i.op);
    let counters = load_op.flat_map(|op| op.counter.into_iter().chain(op.also));
    let waits = counters.map(|c| match &f.target.counters[c] {
        c if c.field.is_some() => format!("`{} {}(0)`", c.wait, c.field.unwrap_or_default()),
        c => format!("`{} 0`", c.wait),
    });
    Diag::new(Kind::Schedule, "missing-wait", f.items[k].loc, what)
        .here(format!("{done} here"))
        .label(f.items[load].loc, format!("`{}` loads it here", name(load)))
        .help(format!(
            "wait before it: {}",
            waits.collect::<Vec<_>>().join(", ")
        ))
}

/// The waits and wait states missing in a stream that has its own.
fn missing(f: &Func, g: &Cfg) -> Vec<Diag> {
    let name = |k: usize| f.inst(k).map_or("", |i| i.op.name);
    let loc = |k: usize| f.items[k].loc;
    let waits = Flight::new(f).missing(g).into_iter();
    let waits = waits.map(|(k, load, cells)| in_flight(f, k, load, &cells));
    let hazards = hazards::missing(f, g).into_iter().map(|early| {
        let what = format!(
            "`{}` comes too early: it needs {} before it",
            name(early.item),
            early.needs
        );
        let diag = Diag::new(Kind::Schedule, "hazard", loc(early.item), what);
        match early.after {
            Some(k) => diag.label(loc(k), format!("after this `{}`", name(k))),
            None => diag,
        }
    });
    waits.chain(hazards).collect()
}

/// The VGPR each of the three source ports of half of a pair reads. What an op adds into is its
/// third source, and so is that of the second of two with one source each.
fn ports(i: &Inst, second_move: bool) -> [Option<u32>; 3] {
    let mut ports = [None; 3];
    for (k, (o, slot)) in i.args.iter().zip(i.op.slots).enumerate() {
        let port = if k == 0 || second_move { 2 } else { k - 1 };
        match o.arg {
            Arg::Named(cell, _) if slot.role.has(Role::R) && File::of(cell) == File::V => {
                ports[port] = Some(cell - File::V.base());
            }
            _ => {}
        }
    }
    ports
}

/// Why the hardware does not run a pair, if it does not.
pub fn unpaired(rules: &Pairs, [x, y]: [&Inst; 2]) -> Option<Diag> {
    let moves = x.args.len() == 2 && y.args.len() == 2;
    let (mut wrong, mut shared) = (Vec::new(), false);
    let both = ports(x, false).into_iter().zip(ports(y, moves));
    for (n, (a, b)) in both.enumerate() {
        let (Some(a), Some(b)) = (a, b) else { continue };
        let banks = rules.banks[n];
        shared |= a == b;
        if a % banks == b % banks && (a != b || n == 2) {
            wrong.push(format!(
                "`v{a}` and `v{b}`, source {n} of each, are in one bank of {banks}"
            ));
        }
    }
    let reads = |i: &Inst| {
        let all = i.args.iter().zip(i.op.slots);
        let all = all.filter(|(_, slot)| slot.role.has(Role::R));
        all.map(|(o, slot)| (o.arg.clone(), *slot))
            .collect::<Vec<_>>()
    };
    let takes = |i: &Inst, from: &Inst| reads(i).iter().any(|r| r.0 == from.args[0].arg);
    if shared && takes(y, x) {
        // Two issues, so not both read before either writes.
        wrong.push(
            "both read one register as the same source, and the second the first's result".into(),
        );
    }
    let mut scalars: Vec<Arg> = Vec::new();
    for (arg, slot) in reads(x).into_iter().chain(reads(y)) {
        let scalar = match &arg {
            Arg::Named(cell, _) => File::of(*cell) == File::S,
            other => constant(other, &slot).0.is_none(),
        };
        if scalar && !scalars.contains(&arg) {
            scalars.push(arg);
        }
    }
    if scalars.len() > rules.scalars {
        let (n, most) = (scalars.len(), rules.scalars);
        wrong.push(format!(
            "they read {n} scalars and literals, {most} at most"
        ));
    }
    let what = format!("`{}` and `{}` make no pair", x.op.base, y.op.base);
    let diag = Diag::new(Kind::Schedule, "bad-pair", x.loc, what);
    (!wrong.is_empty()).then(|| wrong.into_iter().fold(diag, Diag::note))
}

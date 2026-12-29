//! Registers: each value gets the lowest that are free wherever it is
//! occupied.
//!
//! A value is occupied from its first write to its last read, and a load's
//! while it is in flight. An item has two rows, for what it reads and for what
//! it writes, so an ALU op may write over a source it is the last to read.

use std::collections::HashMap;
use std::ops::Range;

use crate::diag::{Diag, Kind};
use crate::flow::{solve, visit, walk, Bits, Cfg, Flow};
use crate::ir::{Cell, File, Func, VIRTUAL};
use crate::live::{effects, Effect, Live, Written};
use crate::table::{Flag, Unit};
use crate::waits::Flight;

/// Gives each value of `f` its hardware registers, and drops the Builder's
/// moves nothing reads.
pub fn place(f: &mut Func, graphs: &[Cfg]) -> Result<(), Vec<Diag>> {
    let rows = Rows::new(f, graphs);
    let mut order: Vec<Storage> = storages(f, &rows);
    order.sort_by_key(|s| (s.pin.is_none(), s.first));
    let mut taken = vec![Bits::new(rows.len as usize); 768];
    let mut placed = HashMap::new();
    for s in &order {
        let limit = f.limit(s.file);
        let mut bases = match s.pin {
            Some(p) => p..p + 1,
            None => 0..limit,
        };
        let base = s.file.base();
        let fits = |&at: &u32| {
            at + s.n <= limit
                && (0..s.n).all(|j| {
                    let taken = &taken[(base + at + j) as usize];
                    !rows.of(s.cell + j).iter().any(|r| taken.any(r.clone()))
                })
        };
        let step = if s.pin.is_some() { 1 } else { s.align as usize };
        let Some(at) = bases.by_ref().step_by(step).find(fits) else {
            return Err(vec![no_room(f, &rows, &order, s)]);
        };
        for j in 0..s.n {
            let taken = &mut taken[(base + at + j) as usize];
            rows.of(s.cell + j)
                .iter()
                .for_each(|r| taken.add(r.clone()));
        }
        placed.insert(s.cell, base + at);
    }
    f.values.iter_mut().for_each(|v| v.cell = placed[&v.cell]);
    f.remove(&rows.dropped);
    Ok(())
}

/// The registers one value, or several that share them, need.
struct Storage {
    cell: Cell,
    file: File,
    n: u32,
    align: u32,
    pin: Option<u32>,
    /// The value it is named after.
    value: usize,
    /// The first row it is occupied in.
    first: u32,
}

fn storages(f: &Func, rows: &Rows) -> Vec<Storage> {
    let mut all: Vec<Storage> = Vec::new();
    for (value, v) in f.values.iter().enumerate() {
        let hardware = match (v.file, v.n) {
            (_, 1) => 1,
            (File::S, 2) => 2,
            (File::S, _) => 4,
            _ => f.target.vector_align,
        };
        let align = v.align.max(hardware);
        if let Some(s) = all.iter_mut().find(|s| s.cell == v.cell) {
            (s.align, s.pin) = (s.align.max(align), s.pin.or(v.pin));
            continue;
        }
        let runs = (v.cell..v.cell + v.n).flat_map(|c| rows.of(c));
        all.push(Storage {
            cell: v.cell,
            file: v.file,
            n: v.n,
            align,
            pin: v.pin,
            value,
            first: runs.map(|r| r.start).min().unwrap_or(rows.len),
        });
    }
    all
}

/// Where each cell is occupied: row `2 k` is what item `k` reads, `2 k + 1` what
/// it writes. The classes of waves follow one another.
struct Rows {
    runs: Vec<Vec<Range<u32>>>,
    len: u32,
    dropped: Vec<bool>,
}

impl Rows {
    fn new(f: &Func, graphs: &[Cfg]) -> Rows {
        let effects = effects(f);
        let n = f.items.len();
        let mut rows = Rows {
            runs: vec![Vec::new(); f.ncells() - VIRTUAL as usize],
            len: (2 * n * graphs.len()) as u32,
            dropped: (0..n)
                .map(|k| f.inst(k).is_some_and(|i| i.droppable))
                .collect(),
        };
        for (class, g) in graphs.iter().enumerate() {
            let from = (2 * n * class) as u32;
            rows.live(f, g, &effects, from);
            rows.flying(f, g, &effects, from);
        }
        rows
    }

    fn of(&self, c: Cell) -> &[Range<u32>] {
        &self.runs[(c - VIRTUAL) as usize]
    }

    fn occupy(&mut self, cells: &Range<Cell>, rows: Range<u32>) {
        for c in cells.clone().filter(|&c| c >= VIRTUAL) {
            self.runs[(c - VIRTUAL) as usize].push(rows.clone());
        }
    }

    /// The rows where a written value is still read.
    fn live(&mut self, f: &Func, g: &Cfg, effects: &[Effect], from: u32) {
        let live = Live::new(f, effects, false);
        let written = Written {
            f,
            effects,
            always: false,
        };
        let entered = solve(g, &written);
        for (b, state) in solve(g, &live).into_iter().enumerate() {
            let (Some(mut state), Some(entry)) = (state, &entered[b]) else {
                continue;
            };
            let items = g.blocks[b].clone();
            // The cells each item is the first to write.
            let mut have = entry.clone();
            let mut fresh = vec![Vec::new(); items.len()];
            for k in items.clone() {
                let cells = effects[k].writes.iter().flat_map(|c| c.clone());
                fresh[k - items.start] = cells.filter(|&c| !have.has(c)).collect();
                written.step(k, &mut have);
            }
            let mut open = Open::new(f.ncells(), from + 2 * items.end as u32);
            walk(g, &live, b, &mut state, |k, state| {
                let row = from + 2 * k as u32 + 1;
                open.close(self, row, state, &have);
                fresh[k - items.start]
                    .iter()
                    .for_each(|&c| have.cut(c..c + 1));
                if live.drops(k, state) {
                    return;
                }
                self.dropped[k] = false;
                let e = &effects[k];
                e.writes.iter().for_each(|c| self.occupy(c, row..row + 1));
                if !overwrites_sources(f, k) {
                    e.reads.iter().for_each(|c| self.occupy(c, row..row + 1));
                }
            });
            open.close(self, from + 2 * items.start as u32, &state, &have);
            open.close(self, 0, &[], &have);
        }
    }

    /// The rows where a load may still write its registers.
    fn flying(&mut self, f: &Func, g: &Cfg, effects: &[Effect], from: u32) {
        let mut runs: HashMap<usize, Vec<Range<u32>>> = HashMap::new();
        visit(g, &Flight::new(f), |k, state| {
            let row = from + 2 * k as u32;
            for o in state.iter().filter(|o| !effects[o.op].writes.is_empty()) {
                let runs = runs.entry(o.op).or_default();
                match runs.last_mut() {
                    Some(r) if r.end == row => r.end = row + 2,
                    _ => runs.push(row..row + 2),
                }
            }
        });
        for (op, runs) in runs {
            for c in &effects[op].writes {
                runs.iter().for_each(|r| self.occupy(c, r.clone()));
            }
        }
    }
}

/// Whether item `k` has read its sources before it writes.
fn overwrites_sources(f: &Func, k: usize) -> bool {
    f.inst(k)
        .is_none_or(|i| matches!(i.op.unit, Unit::Salu | Unit::Valu) && !i.op.is(Flag::CrossLane))
}

/// The runs a walk back through a block has open.
struct Open {
    now: Vec<u64>,
    /// Per open cell, one past its run's last row.
    end: Vec<u32>,
    /// One past the last row looked at.
    row: u32,
}

impl Open {
    fn new(ncells: usize, end: u32) -> Open {
        Open {
            now: vec![0; ncells.div_ceil(64)],
            end: vec![0; ncells],
            row: end,
        }
    }

    /// From `row` on, up to what was looked at before, the cells of `state`
    /// that `have` a value are occupied.
    fn close(&mut self, rows: &mut Rows, row: u32, state: &[Bits], have: &Bits) {
        for (w, have) in have.words().iter().enumerate() {
            let live = state.iter().fold(0, |m, ring| m | ring.words()[w]) & have;
            let mut changed = live ^ std::mem::replace(&mut self.now[w], live);
            while changed != 0 {
                let bit = changed.trailing_zeros();
                changed &= changed - 1;
                let c = w as u32 * 64 + bit;
                if live >> bit & 1 == 1 {
                    self.end[c as usize] = self.row;
                } else {
                    rows.occupy(&(c..c + 1), self.row..self.end[c as usize]);
                }
            }
        }
        self.row = row;
    }
}

/// The finding that `s` has no room, with what is live where most is.
fn no_room(f: &Func, rows: &Rows, order: &[Storage], s: &Storage) -> Diag {
    let mine = || order.iter().filter(|o| o.file == s.file);
    let mut load = vec![0i64; rows.len as usize + 1];
    for c in mine().flat_map(|o| o.cell..o.cell + o.n) {
        for r in merged(rows.of(c)) {
            load[r.start as usize] += 1;
            load[r.end as usize] -= 1;
        }
    }
    let mut now = 0;
    let loads = load.iter().enumerate().map(|(row, d)| {
        now += d;
        (now, std::cmp::Reverse(row))
    });
    let (peak, std::cmp::Reverse(row)) = loads.max().expect("a row");
    let there = |o: &&Storage| {
        let mut runs = (o.cell..o.cell + o.n).flat_map(|c| rows.of(c));
        runs.any(|r| r.contains(&(row as u32)))
    };
    let mut live: Vec<&Storage> = mine().filter(there).collect();
    live.sort_by_key(|o| std::cmp::Reverse(o.n));
    let loc = |row: u32| f.items[(row as usize / 2) % f.items.len()].loc;
    let kind = match s.file {
        File::V => "VGPR",
        File::S => "SGPR",
        File::A => "AGPR",
    };
    let (limit, name) = (f.limit(s.file), f.values[s.value].name());
    let message = match s.pin {
        Some(p) => format!("`{name}` is pinned to {kind} {p}, which another value holds"),
        None => format!("`{name}` does not fit in the {limit} {kind}s"),
    };
    let mut diag = Diag::new(Kind::Assign, "no-room", loc(s.first), message)
        .here("it is first written here")
        .label(
            loc(row as u32),
            format!("the most are live here: {peak} {kind}s"),
        );
    for o in live.iter().take(8) {
        let takes = format!("`{}` takes {}", f.values[o.value].name(), o.n);
        diag = match o.pin {
            Some(_) => diag.note(format!("{takes} from the entry on")),
            None => diag.label(loc(o.first), takes),
        };
    }
    let rest: u32 = live.iter().skip(8).map(|o| o.n).sum();
    if rest > 0 {
        diag = diag.note(format!(
            "{} smaller values take the other {rest}",
            live.len() - 8
        ));
    }
    diag
}

fn merged(runs: &[Range<u32>]) -> Vec<Range<u32>> {
    let mut runs = runs.to_vec();
    runs.sort_by_key(|r| r.start);
    let mut out: Vec<Range<u32>> = Vec::new();
    for r in runs {
        match out.last_mut() {
            Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

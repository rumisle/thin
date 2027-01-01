//! Registers: each value gets the lowest that are free wherever it is
//! occupied.
//!
//! A value is occupied from its first write to its last read, and a load's
//! while it is in flight. An item has two rows, for what it reads and for what
//! it writes, so an ALU op may write over a source it is the last to read.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::ops::Range;

use crate::diag::{Diag, Kind};
use crate::flow::{solve, visit, walk, Bits, Cfg, Flow};
use crate::ir::{Cell, Cells, File, Func, Inst, What, VIRTUAL};
use crate::live::{effects, Effect, Live, Written};
use crate::table::{Flag, Unit};
use crate::waits::{each, Flight};

/// Gives each value of `f` its hardware registers, and drops the Builder's
/// moves nothing reads.
pub fn place(f: &mut Func, graphs: &[Cfg]) -> Result<(), Vec<Diag>> {
    let rows = Rows::new(f, graphs);
    let all = storages(f, &rows);
    let mut placed = HashMap::new();
    for file in [File::V, File::S, File::A] {
        let mut order: Vec<&Storage> = all.iter().filter(|s| s.file == file).collect();
        // Neither order is the better one for every kernel: single registers fit in the gaps wide
        // ones leave, but a wide one placed early may part the room of those after it.
        order.sort_by_key(|s| (s.pin.is_none(), Reverse(s.n), s.first));
        let widest = fit(&rows, &order, f.limit(file));
        order.sort_by_key(|s| (s.pin.is_none(), s.first));
        let earliest = fit(&rows, &order, f.limit(file));
        let best = match (widest, earliest) {
            (Ok(a), Ok(b)) if b.takes < a.takes => b,
            (Ok(a), _) | (_, Ok(a)) => a,
            (Err(s), _) => return Err(vec![no_room(f, &rows, &all, s)]),
        };
        placed.extend(best.at);
    }
    f.values.iter_mut().for_each(|v| v.cell = placed[&v.cell]);
    f.remove(&rows.dropped);
    Ok(())
}

/// Where the values of one file are.
struct Fit {
    /// How many registers they take.
    takes: u32,
    /// The hardware register of each storage's first cell.
    at: Vec<(Cell, Cell)>,
}

/// Places each of `order`, of one file, at the lowest registers that are free. An error is the one
/// that has no room.
fn fit<'a>(rows: &Rows, order: &[&'a Storage], limit: u32) -> Result<Fit, &'a Storage> {
    let mut taken = vec![Bits::new(rows.len as usize); limit as usize];
    let mut fit = Fit {
        takes: 0,
        at: Vec::with_capacity(order.len()),
    };
    for &s in order {
        let cells = |at: u32| (s.cell..s.cell + s.n).zip(at as usize..);
        let free = |(c, at): (Cell, usize)| !rows.of(c).iter().any(|r| taken[at].any(r.clone()));
        let fits = |&at: &u32| at + s.n <= limit && cells(at).all(free);
        let at = match s.pin {
            Some(pin) => Some(pin).filter(fits),
            None => (0..limit).step_by(s.align as usize).find(fits),
        };
        let at = at.ok_or(s)?;
        for (c, at) in cells(at) {
            rows.of(c).iter().for_each(|r| taken[at].add(r.clone()));
        }
        fit.takes = fit.takes.max(at + s.n);
        fit.at.push((s.cell, s.file.base() + at));
    }
    Ok(fit)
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
    let mut known: HashMap<Cell, usize> = HashMap::new();
    for (value, v) in f.values.iter().enumerate() {
        let hardware = match (v.file, v.n) {
            (_, 1) => 1,
            (File::S, 2) => 2,
            (File::S, _) => 4,
            _ => f.target.vector_align,
        };
        let align = v.align.max(hardware);
        if let Some(s) = known.get(&v.cell).map(|&n| &mut all[n]) {
            (s.align, s.pin) = (s.align.max(align), s.pin.or(v.pin));
            continue;
        }
        let (cell, file, n, pin) = (v.cell, v.file, v.n, v.pin);
        let runs = (cell..cell + n).flat_map(|c| rows.of(c));
        let first = runs.map(|r| r.start).min().unwrap_or(rows.len);
        known.insert(cell, all.len());
        all.push(Storage {
            cell,
            file,
            n,
            align,
            pin,
            value,
            first,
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
        let (effects, n) = (effects(f), f.items.len());
        let droppable = |k| f.inst(k).is_some_and(|i| i.droppable);
        let mut rows = Rows {
            runs: vec![Vec::new(); f.ncells() - VIRTUAL as usize],
            len: (2 * n * graphs.len()) as u32,
            dropped: (0..n).map(droppable).collect(),
        };
        for (class, g) in graphs.iter().enumerate() {
            rows.live(f, g, &effects, (2 * n * class) as u32);
            rows.flying(f, g, &effects, (2 * n * class) as u32);
        }
        rows
    }

    fn of(&self, c: Cell) -> &[Range<u32>] {
        &self.runs[(c - VIRTUAL) as usize]
    }

    fn occupy(&mut self, cells: &Cells, rows: Range<u32>) {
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
        let mut open = Open::new(f.ncells());
        let all: Vec<usize> = (0..open.now.len()).collect();
        for (b, state) in solve(g, &live).into_iter().enumerate() {
            let (Some(mut state), Some(entry)) = (state, &entered[b]) else {
                continue;
            };
            let items = g.blocks[b].clone();
            // The cells each item is the first to write.
            let mut have = entry.clone();
            let mut fresh = Vec::new();
            for k in items.clone() {
                let cells = effects[k].writes.iter().cloned().flatten();
                fresh.push(cells.filter(|&c| !have.has(c)).collect::<Vec<Cell>>());
                written.step(k, &mut have);
            }
            open.row = from + 2 * items.end as u32;
            // The words of the sets that may have changed since the last look.
            let mut words = all.clone();
            walk(g, &live, b, &mut state, |k, state| {
                let row = from + 2 * k as u32 + 1;
                open.close(self, row, state, &have, &words);
                words.clear();
                match f.items[k].what {
                    What::Enter | What::Leave => words.extend(&all),
                    _ => {
                        let cells = effects[k].reads.iter().chain(&effects[k].writes);
                        words.extend(
                            cells.flat_map(|c| c.start as usize / 64..=c.end as usize / 64),
                        );
                    }
                }
                fresh
                    .pop()
                    .into_iter()
                    .flatten()
                    .for_each(|c| have.cut(c..c + 1));
                if live.drops(k, state) {
                    return;
                }
                self.dropped[k] = false;
                // Of what writes only when it has read its sources, not those.
                let after = |i: &Inst| {
                    matches!(i.op.unit, Unit::Salu | Unit::Valu) && !i.op.is(Flag::CrossLane)
                };
                let reads = effects[k]
                    .reads
                    .iter()
                    .filter(|_| f.inst(k).is_some_and(|i| !after(i)));
                effects[k]
                    .writes
                    .iter()
                    .chain(reads)
                    .for_each(|c| self.occupy(c, row..row + 1));
            });
            open.close(self, from + 2 * items.start as u32, &state, &have, &words);
            open.close(self, 0, &[], &have, &all);
        }
    }

    /// The rows where a load may still write its registers.
    fn flying(&mut self, f: &Func, g: &Cfg, effects: &[Effect], from: u32) {
        let flight = Flight::new(f);
        let mut runs: Vec<Vec<Range<u32>>> = vec![Vec::new(); f.items.len()];
        visit(g, &flight, |k, state| {
            let row = from + 2 * k as u32;
            for op in each(state).map(|(op, _)| flight.item(op)) {
                match runs[op].last_mut() {
                    // (One that counts on two is there twice.)
                    Some(r) if r.end >= row => r.end = row + 2,
                    _ => runs[op].push(row..row + 2),
                }
            }
        });
        for (op, runs) in runs.iter().enumerate() {
            for c in &effects[op].writes {
                runs.iter().for_each(|r| self.occupy(c, r.clone()));
            }
        }
    }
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
    fn new(ncells: usize) -> Open {
        Open {
            now: vec![0; ncells.div_ceil(64)],
            end: vec![0; ncells],
            row: 0,
        }
    }

    /// From `row` on, up to what was looked at before, the cells of `state`
    /// that `have` a value are occupied. Only `words` of them may have changed.
    fn close(&mut self, rows: &mut Rows, row: u32, state: &[Bits], have: &Bits, words: &[usize]) {
        for &w in words.iter().filter(|&&w| w < have.words().len()) {
            let have = have.words()[w];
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
    // Per row, how many registers more are occupied than in the one before.
    let mut more = vec![0i64; rows.len as usize + 1];
    for c in mine().flat_map(|o| o.cell..o.cell + o.n) {
        for r in merged(rows.of(c)) {
            more[r.start as usize] += 1;
            more[r.end as usize] -= 1;
        }
    }
    let sums = more.iter().scan(0, |now, d| {
        *now += d;
        Some(*now)
    });
    let (peak, Reverse(row)) = sums.zip((0..).map(Reverse)).max().expect("a row");
    let there = |o: &&Storage| {
        let mut runs = (o.cell..o.cell + o.n).flat_map(|c| rows.of(c));
        runs.any(|r| r.contains(&row))
    };
    let mut live: Vec<&Storage> = mine().filter(there).collect();
    live.sort_by_key(|o| Reverse(o.n));
    let loc = |row: u32| f.items[(row as usize / 2) % f.items.len()].loc;
    let kind = format!("{}GPR", s.file.letter().to_ascii_uppercase());
    let (limit, name) = (f.limit(s.file), f.values[s.value].name());
    let message = match s.pin {
        Some(p) => format!("`{name}` is pinned to {kind} {p}, which another value holds"),
        None => format!("`{name}` does not fit in the {limit} {kind}s"),
    };
    let mut diag = Diag::new(Kind::Assign, "no-room", loc(s.first), message)
        .here("it is first written here")
        .label(loc(row), format!("the most are live here: {peak} {kind}s"));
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

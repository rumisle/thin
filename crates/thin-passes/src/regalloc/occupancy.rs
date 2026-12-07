//! Occupancy: the plain fixpoint that defines where each
//! key is occupied, on facts given as lists.
//!
//! [`solve`] gives a set per instruction: the definition, for tests. The
//! allocator walks the rows instead ([`walk`]): sets per block, and per
//! row only the words its own keys touch, so its cost follows the
//! program's length, not the length times the count of keys.

use thin_ir::cfg::Cfg;
use thin_ir::live::{self, Rows};
use thin_ir::sets::Bits;
use thin_ir::solve::solve_forward_all;

/// The facts the occupancy solver reads, per instruction, keys as
/// small ints: the liveness's rows and the writes and holds around them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Facts {
    /// The liveness's rows; no key is live at an exit.
    pub live: Rows,
    /// The keys written.
    pub writes: Vec<Vec<usize>>,
    /// The keys written at entry.
    pub pinned: Vec<usize>,
    /// The keys held at it.
    pub held: Vec<Vec<usize>>,
    /// Whether it ends a dead write's window (a label or a branch).
    pub window_ends: Vec<bool>,
}

/// The occupancy solve's result.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Occupancy {
    /// Per instruction, the keys occupied there.
    pub occupied: Vec<Bits>,
    /// The keys read where no path wrote them.
    pub unwritten: Bits,
    /// Per instruction, the keys written on some path to it.
    pub written: Vec<Bits>,
}

/// The keys written on some path to the start of each block of g.
fn written_entries(f: &Facts, g: &Cfg) -> Vec<Bits> {
    let mut pinned = Bits::new();
    pinned.add(f.pinned.iter().copied());
    let through = |d: &Bits, j: usize| {
        let mut d = d.clone();
        g.block(j).for_each(|k| d.add(f.writes[k].iter().copied()));
        d
    };
    let merge = |a: &Bits, b: &Bits| {
        let mut m = a.clone();
        m.or(b);
        m
    };
    solve_forward_all(g, Bits::new(), vec![(0, pinned)], through, merge)
}

/// The keys written on some path to each instruction (din).
fn written(f: &Facts) -> Vec<Bits> {
    let g = Cfg::from_succ_only(f.live.succ.clone());
    let entry = written_entries(f, &g);
    let mut din = vec![Bits::new(); f.live.succ.len()];
    for (j, mut d) in entry.into_iter().enumerate() {
        for k in g.block(j) {
            din[k].clone_from(&d);
            d.add(f.writes[k].iter().copied());
        }
    }
    din
}

/// Where each key is occupied, and the keys read before any write.
pub fn solve(f: &Facts) -> Occupancy {
    let n = f.live.succ.len();
    let live = live::solve(&f.live);
    let written = written(f);
    let mut unwritten = Bits::new();
    // A dead write holds its keys up to its window's end: `dead` carries
    // the dead writes of the rows since the last end.
    let mut dead = Bits::new();
    let mut occupied = Vec::with_capacity(n);
    for (k, din) in written.iter().enumerate() {
        let mut read = Bits::new();
        read.add(f.live.reads[k].iter().copied());
        read.add(f.live.every[k].iter().copied());
        read.and_not(din);
        unwritten.or(&read);
        let mut occ = live.live_in[k].and(din);
        occ.add(f.writes[k].iter().copied());
        occ.add(f.held[k].iter().copied());
        occ.or(&dead);
        occupied.push(occ);
        if f.window_ends[k] {
            dead.clear();
        }
        let gone = f.writes[k]
            .iter()
            .copied()
            .filter(|&w| !live.live_out(k).has(w));
        dead.add(gone);
    }
    Occupancy {
        occupied,
        unwritten,
        written,
    }
}

/// Whether a set of words has a key.
pub fn has(words: &[u64], key: usize) -> bool {
    words
        .get(key / 64)
        .is_some_and(|w| w >> (key % 64) & 1 == 1)
}

/// Adds a key to a set of words, grown on demand.
fn set(words: &mut Vec<u64>, key: usize) {
    if words.len() <= key / 64 {
        words.resize(key / 64 + 1, 0);
    }
    words[key / 64] |= 1 << (key % 64);
}

/// A row of a block walked back: the words its step changes with their
/// values after it, and its dead writes.
type Back = (Vec<(usize, u64)>, Vec<usize>);

/// Walks the rows in order with what [`solve`] gives at each: `row(k,
/// occupied, changed, written)`, the keys occupied at k as words, the
/// words that may differ from row k - 1's (none: any word may), and the
/// keys written on some path to k. Per block of the liveness a set; per
/// row only the words its keys, its writes and holds, and the dead writes
/// touch.
pub fn walk(f: &Facts, mut row: impl FnMut(usize, &[u64], Option<&[usize]>, &[u64])) {
    let n = f.live.succ.len();
    if n == 0 {
        return;
    }
    let g = Cfg::from_succ_only(f.live.succ.clone());
    let entry = written_entries(f, &g);
    let mut cfg_block = vec![None; n];
    (0..g.nblocks()).for_each(|j| cfg_block[g.starts[j]] = Some(j));
    // Only a written key is occupied, and a key written on some path to a
    // row stays so onward: the liveness need not carry a key back past
    // the start of a block no write of it reaches. Without that, a key
    // read under a lane class no write ends is live back to the entry.
    let starts = f.live.starts();
    let mut within = Vec::with_capacity(starts.len());
    let mut din = Bits::new();
    let mut next = starts.iter().peekable();
    for k in 0..n {
        if let Some(c) = cfg_block[k] {
            din.clone_from(&entry[c]);
        }
        if next.next_if(|&&a| a == k).is_some() {
            within.push(din.clone());
        }
        din.add(f.writes[k].iter().copied());
    }
    let blocks = live::blocks(&f.live, Some(&within));
    let keys = (f.writes.iter().chain(&f.held))
        .flatten()
        .chain(&f.pinned)
        .copied();
    let width = keys.max().map_or(0, |k| k / 64 + 1).max(blocks.width());
    // The state at the current row: live-in, written, dead, occupied.
    let (mut live, mut din) = (Vec::new(), vec![0u64; width]);
    let (mut dead, mut dead_keys) = (vec![0u64; width], Vec::<usize>::new());
    let mut occ = vec![0u64; width];
    // The words to look at again at the next row, and the row's own.
    let (mut dirty, mut changed, mut own) = (Vec::new(), Vec::new(), Vec::<(usize, u64)>::new());
    let mut back: Vec<Back> = Vec::new();
    for (j, rows) in blocks.ranges().enumerate() {
        back.clear();
        back.resize(rows.len(), (Vec::new(), Vec::new()));
        let a = rows.start;
        blocks.walk(j, &mut live, |k, after, step| {
            let gone = f.writes[k].iter().copied().filter(|&w| !has(after, w));
            back[k - a] = (
                step.iter().map(|&(w, _)| (w, after[w])).collect(),
                gone.collect(),
            );
        });
        live.resize(width, 0);
        let mut all = true;
        for k in rows {
            if let Some(c) = cfg_block[k] {
                din.fill(0);
                (din.iter_mut().zip(entry[c].words())).for_each(|(a, b)| *a = *b);
                all = true;
            }
            own.clear();
            for &key in f.writes[k].iter().chain(&f.held[k]) {
                match own.iter_mut().find(|e| e.0 == key / 64) {
                    Some(e) => e.1 |= 1 << (key % 64),
                    None => own.push((key / 64, 1 << (key % 64))),
                }
            }
            let at = |w: usize, own: &[(usize, u64)]| {
                let mine = own.iter().find(|e| e.0 == w).map_or(0, |e| e.1);
                live[w] & din[w] | mine | dead[w]
            };
            changed.clear();
            if all {
                (0..width).for_each(|w| occ[w] = at(w, &own));
            } else {
                dirty.extend(own.iter().map(|e| e.0));
                dirty.sort_unstable();
                dirty.dedup();
                for &w in &dirty {
                    let now = at(w, &own);
                    if now != occ[w] {
                        occ[w] = now;
                        changed.push(w);
                    }
                }
            }
            row(k, &occ, (!all).then_some(&changed[..]), &din);
            // The next row's state: what this row's own words, its writes,
            // its window and its step change.
            all = false;
            dirty.clear();
            dirty.extend(own.iter().map(|e| e.0));
            if f.window_ends[k] {
                for key in dead_keys.drain(..) {
                    dead[key / 64] &= !(1u64 << (key % 64));
                    dirty.push(key / 64);
                }
            }
            for &key in &back[k - a].1 {
                set(&mut dead, key);
                dead_keys.push(key);
                dirty.push(key / 64);
            }
            for &key in &f.writes[k] {
                set(&mut din, key);
            }
            for &(w, v) in &back[k - a].0 {
                live[w] = v;
                dirty.push(w);
            }
        }
    }
}

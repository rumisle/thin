//! The occupancy solver on hand-made facts.

use thin_ir::control::Flow;
use thin_ir::live::{Exec, Lane, Rows};
use thin_ir::sets::Bits;
use thin_passes::regalloc::{self, walk, Facts, Occupancy};

/// The occupancy per instruction, checked against the allocator's walk.
fn solve(f: &Facts) -> Occupancy {
    let occ = regalloc::solve(f);
    let mut walked = Vec::new();
    let mut last: Vec<u64> = Vec::new();
    walk(f, |k, now, changed, written| {
        if let Some(ws) = changed {
            // Only the words named may change.
            let same = |w: usize| ws.contains(&w) || last.get(w) == now.get(w);
            assert!(
                (0..now.len()).all(same),
                "row {k}: a change outside the words named"
            );
        }
        assert_eq!(
            Bits::from_words(written.to_vec()),
            occ.written[k],
            "row {k}: written"
        );
        last = now.to_vec();
        walked.push(Bits::from_words(last.clone()));
    });
    assert_eq!(walked, occ.occupied, "the walk's occupancy");
    occ
}

/// A straight line of n instructions with nothing on them.
fn line(n: usize) -> Facts {
    let succ = (0..n)
        .map(|k| if k + 1 == n { vec![] } else { vec![k + 1] })
        .collect();
    Facts {
        live: Rows::new(succ, Vec::new()),
        writes: vec![Vec::new(); n],
        pinned: Vec::new(),
        held: vec![Vec::new(); n],
        window_ends: vec![false; n],
    }
}

#[test]
fn a_partial_write_keeps_the_other_lanes_live() {
    let mut f = line(5);
    f.writes[0] = vec![0];
    f.live.kills[0] = vec![0];
    f.window_ends[1] = true;
    f.writes[3] = vec![0];
    f.live.lane_kills[3] = vec![0];
    f.live.exec_in[3] = Exec::Mask(1);
    f.live.reads[4] = vec![0];
    f.live.read_lanes[4] = Lane::Mask(3);
    assert!(solve(&f).occupied[2].has(0), "lane 1 needs the first write");
    f.live.read_lanes[4] = Lane::Mask(1);
    let occ = solve(&f);
    assert!(!occ.occupied[2].has(0), "the second covers the lane read");
    assert_eq!(solve(&f), occ, "deterministic");
}

/// 0 writes k0; 1 calls 6; 2 (continuation 1) reads k0; 3 writes k1;
/// 4 calls 6; 5 (continuation 2) ends; 6 returns to 2 or 5.
fn two_calls() -> Facts {
    let mut f = line(7);
    f.live.succ = vec![
        vec![1],
        vec![6],
        vec![3],
        vec![4],
        vec![6],
        vec![],
        vec![2, 5],
    ];
    f.writes[0] = vec![0];
    f.live.kills[0] = vec![0];
    f.live.reads[2] = vec![0];
    f.writes[3] = vec![1];
    f.live.kills[3] = vec![1];
    f
}

#[test]
fn a_value_is_live_before_a_call_only_for_its_own_continuation() {
    let mut f = two_calls();
    let occupied = |f: &Facts, k: usize| solve(f).occupied[k].has(0);
    assert!(
        occupied(&f, 4),
        "without flows: live through the other call"
    );
    f.live.flows = vec![
        vec![Flow::Plain],
        vec![Flow::Call],
        vec![Flow::Plain],
        vec![Flow::Plain],
        vec![Flow::Call],
        vec![],
        vec![Flow::Return { caller: 1 }, Flow::Return { caller: 4 }],
    ];
    assert!(occupied(&f, 1) && occupied(&f, 6), "across its own call");
    assert!(
        !occupied(&f, 3) && !occupied(&f, 4),
        "not before the second call"
    );
}

#[test]
fn a_dead_write_holds_to_the_window_end() {
    let mut f = line(4);
    f.writes[0] = vec![5];
    f.window_ends[2] = true;
    let occ = solve(&f);
    let held: Vec<bool> = occ.occupied.iter().map(|o| o.has(5)).collect();
    assert_eq!(held, [true, true, true, false]);
}

#[test]
fn every_claim_on_an_edge_ends_its_keys() {
    let mut f = line(3);
    f.pinned = vec![0, 1];
    f.live.reads[2] = vec![0, 1];
    f.live.edge_kills[0] = vec![(1, vec![0]), (1, vec![1])];
    let occ = solve(&f);
    assert!(occ.occupied[1].has(0) && occ.occupied[1].has(1));
    assert!(
        !occ.occupied[0].has(0) && !occ.occupied[0].has(1),
        "both claims end their keys on the edge"
    );
}

/// A small xorshift generator.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    /// A few keys, some past the first word.
    fn keys(&mut self) -> Vec<usize> {
        const KEYS: [usize; 7] = [0, 1, 2, 63, 64, 65, 130];
        (0..self.below(3))
            .map(|_| KEYS[self.below(KEYS.len())])
            .collect()
    }
}

#[test]
fn the_walk_gives_the_solvers_occupancy() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..300 {
        let n = 4 + rng.below(30);
        let mut f = line(n);
        for k in 0..n {
            match rng.below(6) {
                0 if k + 1 < n => f.live.succ[k] = vec![rng.below(n), k + 1],
                1 => f.live.succ[k] = vec![rng.below(n)],
                _ => {}
            }
            f.live.succ[k].dedup();
            f.live.exec_in[k] = match rng.below(3) {
                0 => Exec::Mask(1 + rng.below(3) as u64),
                _ => Exec::Unknown,
            };
            match rng.below(5) {
                0 => f.live.reads[k] = rng.keys(),
                1 => {
                    f.live.reads[k] = rng.keys();
                    f.live.read_lanes[k] = Lane::Mask(1 + rng.below(3) as u64);
                }
                2 => f.live.every[k] = rng.keys(),
                3 => f.live.lane_kills[k] = rng.keys(),
                _ => {}
            }
            if rng.below(3) == 0 {
                f.writes[k] = rng.keys();
                f.live.kills[k].clone_from(&f.writes[k]);
            }
            if rng.below(4) == 0 {
                f.held[k] = rng.keys();
            }
            f.window_ends[k] = rng.below(4) == 0;
        }
        f.pinned = rng.keys();
        solve(&f);
    }
}

/// Facts of n stages: each writes a key of its own, writes it again in
/// part under a lane region of its own reading the entry's key 0, holds
/// it, and loops back once over a read of it.
fn stages(n: usize) -> Facts {
    let mut f = line(5 * n + 1);
    f.pinned = vec![0];
    for i in 0..n {
        let (k, key) = (5 * i, 1 + i);
        f.live.exec_in[k..k + 5].fill(Exec::Mask(u64::MAX));
        f.writes[k] = vec![key];
        f.live.kills[k] = vec![key];
        f.live.exec_in[k + 1] = Exec::Region(i as i128);
        f.live.reads[k + 1] = vec![0];
        f.live.read_lanes[k + 1] = Lane::Region(i as i128);
        f.writes[k + 1] = vec![key];
        f.live.lane_kills[k + 1] = vec![key];
        f.held[k + 2] = vec![key];
        f.live.reads[k + 3] = vec![key];
        f.live.succ[k + 4] = vec![k + 2, k + 5];
        f.window_ends[k + 4] = true;
    }
    f.live.reads[5 * n] = vec![0];
    f
}

#[test]
fn the_walk_looks_at_the_words_rows_touch() {
    // The words the walk hands on per row: a set of every key per row
    // would make twice the stages four times the words. Only a block's
    // first row may differ anywhere (a set per block).
    let words = |n: usize| {
        let (mut words, mut whole) = (0, 0);
        walk(&stages(n), |_, _, changed, _| match changed {
            Some(ws) => words += ws.len(),
            None => whole += 1,
        });
        assert!(
            whole <= 2 * n + 2,
            "{whole} rows of a whole set on {n} stages"
        );
        words
    };
    let (one, two) = (words(300), words(600));
    assert!(
        10 * two <= 23 * one,
        "{one} words on 300 stages, {two} on 600"
    );
}

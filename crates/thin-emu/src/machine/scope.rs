//! The scope model: stores below agent scope held in one L2,
//! kept lines that go stale, write-back and invalidate.

use crate::fastmap::HashMap;

use super::paged::{Implicit, Paged};

use crate::{Cause, EmuError};

/// An access's scope: the target crate's.
pub use thin_target::Scope as Level;

/// The bits of a byte's state holding its write count; the bits above
/// hold its L2 plus one (0: none), or with [`SET`] set the set of L2s
/// (ids below 15) that stored the same bytes below agent scope.
const CLOCK_BITS: u32 = 48;
const CLOCK: u64 = (1 << CLOCK_BITS) - 1;
/// The holder field's flag for a set of L2s (bits 0..15).
const SET: u64 = 0x8000;

/// One cached buffer's state.
#[derive(Clone, Debug, Default)]
struct BufState {
    /// Per byte, in one word (paged: a page exists only where a store
    /// landed): the L2 holding a store below agent scope, or none, and the
    /// memory's write count at its last write.
    bytes: Paged<u64>,
    /// Per L2: per 128-byte line, the write count when it was read in, or
    /// −1 (not kept).
    kept: HashMap<usize, Vec<i64>>,
}

/// The scope model of one memory (on in a cluster).
#[derive(Clone, Debug, Default)]
pub struct Scope {
    bufs: HashMap<usize, BufState>,
    writes: u64,
    /// L2s per rank.
    pub per_rank: usize,
}

#[cfg(test)]
fn held_of(v: u64) -> i32 {
    let t = v >> CLOCK_BITS;
    if t & SET != 0 {
        (t & !SET).trailing_zeros() as i32
    } else {
        t as i32 - 1
    }
}

/// Of a byte's holders: one other than `me`, if any, and whether `me` is one.
fn holders_of(v: u64, me: usize) -> (Option<usize>, bool) {
    let t = v >> CLOCK_BITS;
    if t == 0 {
        (None, false)
    } else if t & SET != 0 {
        let mask = t & !SET;
        let mine = me < 15 && mask >> me & 1 == 1;
        let others = if me < 15 { mask & !(1 << me) } else { mask };
        (
            (others != 0).then(|| others.trailing_zeros() as usize),
            mine,
        )
    } else {
        let id = (t - 1) as usize;
        ((id != me).then_some(id), id == me)
    }
}

impl BufState {
    /// A byte's holding L2, or −1.
    #[cfg(test)]
    fn held(&self, b: u64) -> i32 {
        held_of(self.bytes.get(b))
    }

    /// A byte's write count at its last write.
    #[cfg(test)]
    fn clock(&self, b: u64) -> u64 {
        self.bytes.get(b) & CLOCK
    }

    fn set(&mut self, b: u64, held: i32, clock: u64) {
        self.bytes
            .set(b, ((held + 1) as u64) << CLOCK_BITS | (clock & CLOCK));
    }

    /// A store below agent scope by L2 `me`: the bytes it holds now. A
    /// store of the bytes memory already holds (`same`) joins the L2s that
    /// hold them: every holder has the same bytes, so a read through any of
    /// them, or after any write-back, gets them.
    fn hold(&mut self, b: u64, me: usize, same: bool, clock: u64) {
        let t = self.bytes.get(b) >> CLOCK_BITS;
        let mask = if !same || t == 0 || me >= 15 {
            None
        } else if t & SET != 0 {
            Some(t | 1 << me)
        } else if (t - 1) as usize == me {
            None
        } else if t - 1 < 15 {
            Some(SET | 1 << (t - 1) | 1 << me)
        } else {
            None
        };
        match mask {
            Some(m) => self.bytes.set(b, m << CLOCK_BITS | (clock & CLOCK)),
            None => self.set(b, me as i32, clock),
        }
    }
}

fn scope_error(message: String) -> EmuError {
    EmuError::new(Some(Cause::Scope), message)
}

/// Where an access comes from, for messages: (rank, L2 index on the rank).
#[derive(Clone, Copy, Debug)]
pub struct Site {
    /// The rank.
    pub rank: usize,
    /// The L2's index on its rank.
    pub l2: usize,
}

impl Scope {
    /// A scope model with `per_rank` L2s on each rank.
    pub fn new(per_rank: usize) -> Scope {
        Scope {
            per_rank,
            ..Scope::default()
        }
    }

    fn l2(&self, s: Site) -> usize {
        s.rank * self.per_rank.max(1) + s.l2
    }

    fn site_of(&self, id: usize) -> (usize, usize) {
        let l = self.per_rank.max(1);
        (id / l, id % l)
    }

    fn state(&mut self, buf: usize, size: usize) -> &mut BufState {
        let st = self.bufs.entry(buf).or_default();
        if (st.bytes.len() as usize) < size {
            st.bytes = Paged::new(size as u64, Implicit::Const(0));
        }
        st
    }

    /// A store's rule.
    /// `same`: the store writes the bytes memory already holds.
    pub fn store(
        &mut self,
        buf: usize,
        size: usize,
        bytes: &[u64],
        level: Level,
        at: Site,
        same: bool,
    ) {
        self.writes += 1;
        let now = self.writes;
        let me = self.l2(at);
        let st = self.state(buf, size);
        let below = level < Level::Agent;
        for &b in bytes {
            if below {
                st.hold(b, me, same, now);
            } else {
                st.set(b, -1, now);
            }
        }
        if let Some(lines) = st.kept.get_mut(&me) {
            for &b in bytes {
                if let Some(x) = lines.get_mut(b as usize / 128) {
                    if *x >= 0 {
                        *x = now as i64;
                    }
                }
            }
        }
    }

    /// A load's rule: refusals, then the lines kept.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        &mut self,
        buf: usize,
        size: usize,
        name: &str,
        bytes: &[u64],
        level: Level,
        at: Site,
        text: &str,
    ) -> Result<(), EmuError> {
        let me = self.l2(at);
        let now = self.writes;
        let per_rank = self.per_rank;
        let st = self.state(buf, size);
        for &b in bytes {
            let (other, mine) = holders_of(st.bytes.get(b), me);
            if let (Some(h), false) = (other, mine) {
                let l = per_rank.max(1);
                let (r2, x2) = (h / l, h % l);
                return Err(scope_error(format!(
                    "{text}: rank {} L2 {} reads bytes of {name} that rank {r2} L2 {x2} stored below agent scope in this launch: they are in its L2, not in memory (a peer sees them after an agent-scope store, a write-back or the launch's end)",
                    at.rank, at.l2
                )));
            }
        }
        let lines = st
            .kept
            .entry(me)
            .or_insert_with(|| vec![-1; size.div_ceil(128)]);
        if level < Level::Agent {
            for &b in bytes {
                let line = lines[b as usize / 128];
                if line >= 0 && (st.bytes.get(b) & CLOCK) as i64 > line {
                    return Err(scope_error(format!(
                        "{text}: rank {} L2 {} reads byte {b} of {name} below agent scope from the line its L2 kept since an earlier read in this launch - another L2 wrote it since: the read is stale (an acquire at agent scope: an agent-scope load, or an invalidate before it)",
                        at.rank, at.l2
                    )));
                }
            }
        }
        for &b in bytes {
            let x = &mut lines[b as usize / 128];
            if *x < 0 || level >= Level::Agent {
                *x = now as i64;
            }
        }
        Ok(())
    }

    /// An atomic's rule (performed at the L2 or beyond).
    pub fn atomic(
        &mut self,
        buf: usize,
        size: usize,
        name: &str,
        bytes: &[u64],
        at: Site,
        text: &str,
    ) -> Result<(), EmuError> {
        let me = self.l2(at);
        let per_rank = self.per_rank;
        self.writes += 1;
        let now = self.writes;
        let st = self.state(buf, size);
        for &b in bytes {
            if let (Some(h), _) = holders_of(st.bytes.get(b), me) {
                let l = per_rank.max(1);
                let (r2, x2) = (h / l, h % l);
                return Err(scope_error(format!(
                    "{text}: an atomic of rank {} L2 {} on bytes of {name} that rank {r2} L2 {x2} stored below agent scope in this launch: they are in its L2, not in memory, and the atomic misses them (store at agent scope, or write back after the store)",
                    at.rank, at.l2
                )));
            }
        }
        for &b in bytes {
            st.set(b, -1, now);
        }
        Ok(())
    }

    /// A scalar store or atomic: held none, write clock recorded.
    pub fn scalar_write(&mut self, buf: usize, size: usize, bytes: &[u64]) {
        self.writes += 1;
        let now = self.writes;
        let st = self.state(buf, size);
        for &b in bytes {
            st.set(b, -1, now);
        }
    }

    /// Writes back an L2: its held bytes go to memory.
    pub fn writeback(&mut self, at: Site) {
        let me = self.l2(at) as i32;
        for st in self.bufs.values_mut() {
            st.bytes.map_stored(|v| {
                if holders_of(*v, me as usize).1 {
                    *v &= CLOCK;
                }
            });
        }
    }

    /// Invalidates an L2: its kept lines are dropped.
    pub fn invalidate(&mut self, at: Site) {
        let me = self.l2(at);
        for st in self.bufs.values_mut() {
            st.kept.remove(&me);
        }
    }

    /// The end of a rank's launch: write back and invalidate its L2s.
    pub fn launch_ended(&mut self, rank: usize) {
        for l2 in 0..self.per_rank.max(1) {
            let at = Site { rank, l2 };
            self.writeback(at);
            self.invalidate(at);
        }
        let _ = self.site_of(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_huge_buffer_costs_pages_only_where_stores_land() {
        let mut s = Scope::new(1);
        let at = Site { rank: 0, l2: 0 };
        let size = 1usize << 30;
        s.store(
            0,
            size,
            &[0, 1, 2, 3, (size - 1) as u64],
            Level::Workgroup,
            at,
            false,
        );
        let st = &s.bufs[&0];
        assert_eq!(st.bytes.stored_pages(), 2);
        assert_eq!((st.held(1), st.clock(1)), (0, 1));
        assert_eq!((st.held(4096 * 7), st.clock(4096 * 7)), (-1, 0));
        s.writeback(at);
        assert_eq!((s.bufs[&0].held(1), s.bufs[&0].clock(1)), (-1, 1));
    }

    #[test]
    fn the_same_bytes_stored_by_two_l2s_read_through_either() {
        let (a, b, c) = (
            Site { rank: 0, l2: 0 },
            Site { rank: 0, l2: 5 },
            Site { rank: 0, l2: 3 },
        );
        let mut s = Scope::new(8);
        s.store(0, 64, &[8], Level::Workgroup, a, false);
        s.store(0, 64, &[8], Level::Workgroup, b, true);
        assert!(s.load(0, 64, "x", &[8], Level::Workgroup, a, "ld").is_ok());
        assert!(s.load(0, 64, "x", &[8], Level::Workgroup, b, "ld").is_ok());
        assert!(s.load(0, 64, "x", &[8], Level::Workgroup, c, "ld").is_err());
        // other bytes: the later store's L2 alone holds them
        let mut s = Scope::new(8);
        s.store(0, 64, &[8], Level::Workgroup, a, false);
        s.store(0, 64, &[8], Level::Workgroup, b, false);
        assert!(s.load(0, 64, "x", &[8], Level::Workgroup, a, "ld").is_err());
        // a write-back by either holder puts the bytes in memory
        let mut s = Scope::new(8);
        s.store(0, 64, &[8], Level::Workgroup, a, false);
        s.store(0, 64, &[8], Level::Workgroup, b, true);
        s.writeback(b);
        assert!(s.load(0, 64, "x", &[8], Level::Workgroup, c, "ld").is_ok());
    }
}

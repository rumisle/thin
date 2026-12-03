//! Global-memory races, base mode (docs/dev/emu-code-objects.md 12.1).
//!
//! Every executed memory instruction of a wave is an access (wave, launch,
//! barrier epoch, instruction, write / atomic / scalar, the wave's count of
//! synchronising operations so far); a wait that retires it records the
//! epoch in which it completed. Per global byte a lazily paged shadow holds
//! the last writer and the last reader (plus a "more than one reader" bit).
//!
//! Two accesses of different waves to one byte, at least one a write and
//! not both atomic, are ordered when they are of different launches of one
//! rank, or of one workgroup with the earlier one completed (its counter
//! waited) before a barrier the later one follows — and, for a read after
//! a write, the reader invalidated its cache after that barrier: the scalar
//! cache for a scalar load (`s_dcache_inv`: it is not coherent with vector
//! memory), and on a target with workgroup processors in WGP mode the L0
//! (`global_inv` of scope SE or wider) for a vector load, since the waves of
//! one workgroup may sit on the WGP's two CUs.
//!
//! Anything else is a conflict. It is a **definite race** (fatal
//! `global_race`) when neither access is an atomic (which may itself
//! release or acquire) and the earlier side's wave issued no synchronising
//! operation (an atomic or a cache write-back / invalidate) after its
//! access: a happens-before edge from it needs a release by that wave, so
//! none can exist. Otherwise it is undecided without happens-before: a
//! non-fatal `global_race_unverified`, once per instruction pair. A write of
//! the value a byte already holds passes. Only the most recent reader is
//! kept: a write may miss a race with an older reader.

use std::collections::{HashMap, HashSet};

use super::paged::{Implicit, Paged};

/// A wave: (rank, workgroup serial, wave in the workgroup).
pub type WaveKey = (usize, usize, usize);

/// One executed memory instruction of a wave.
#[derive(Clone, Debug)]
pub struct Access {
    /// Its wave.
    pub key: WaveKey,
    /// Its launch on its rank.
    pub launch: u32,
    /// Its workgroup's barrier epoch at issue.
    pub epoch: i64,
    /// Its instruction.
    pub pc: usize,
    /// A store or atomic.
    pub write: bool,
    /// An atomic.
    pub atomic: bool,
    /// A scalar load.
    pub scalar: bool,
    /// Its wave's synchronising operations before it.
    pub sync_at: u32,
    /// Its wave's last vector-cache invalidate (scope SE or wider) epoch,
    /// and last scalar-cache invalidate epoch, at issue (−1: none).
    pub inv: (i64, i64),
    /// The epoch in which a wait retired it (`i64::MAX`: not yet).
    pub done: i64,
}

/// How two accesses relate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Ordered.
    Ordered,
    /// Unordered, and no synchronisation could order them.
    Definite,
    /// Unordered in base mode; happens-before would decide.
    Unverified,
}

/// A conflict found: (earlier access, later access, certainty, buffer, offset).
pub type Conflict = (u32, u32, Order, usize, u64);

/// The race shadow of one memory.
#[derive(Debug, Default)]
pub struct Races {
    accesses: Vec<Access>,
    shadow: HashMap<usize, Paged<u64>>,
    sync: HashMap<WaveKey, u32>,
    launch: HashMap<usize, u32>,
    /// The waves of one workgroup may sit on two CUs with their own L0 (a
    /// workgroup processor in WGP mode).
    pub split_l0: bool,
    reported: HashSet<(usize, usize)>,
}

const WRITER: u64 = 0xFFFF_FFFF;
const MANY: u64 = 1 << 63;

impl Races {
    /// The shadow of `split_l0` waves.
    pub fn new(split_l0: bool) -> Races {
        Races {
            split_l0,
            ..Races::default()
        }
    }

    /// The access `id` (from 1).
    pub fn get(&self, id: u32) -> &Access {
        &self.accesses[id as usize - 1]
    }

    /// A wave's synchronising operations so far.
    pub fn synced(&self, key: WaveKey) -> u32 {
        self.sync.get(&key).copied().unwrap_or(0)
    }

    /// A wave issued a synchronising operation.
    pub fn sync_event(&mut self, key: WaveKey) {
        *self.sync.entry(key).or_default() += 1;
    }

    /// A rank's next launch begins: its accesses so far are ordered before
    /// the new launch's.
    pub fn next_launch(&mut self, rank: usize) {
        *self.launch.entry(rank).or_default() += 1;
    }

    /// The current launch of a rank.
    pub fn launch_of(&self, rank: usize) -> u32 {
        self.launch.get(&rank).copied().unwrap_or(0)
    }

    /// Records an access; its id.
    pub fn begin(&mut self, a: Access) -> u32 {
        self.accesses.push(a);
        self.accesses.len() as u32
    }

    /// A wait retired access `id` in `epoch`.
    pub fn done(&mut self, id: u32, epoch: i64) {
        if let Some(a) = self.accesses.get_mut(id as usize - 1) {
            a.done = a.done.min(epoch);
        }
    }

    /// How the earlier access `a` and the later `b` relate (`raw`: `a`
    /// writes what `b` reads).
    pub fn order(&self, a: u32, b: u32, raw: bool) -> Order {
        let (x, y) = (self.get(a), self.get(b));
        if x.key == y.key || (x.atomic && y.atomic) {
            return Order::Ordered;
        }
        if x.key.0 == y.key.0 && x.launch != y.launch {
            return Order::Ordered;
        }
        if x.key.0 == y.key.0 && x.key.1 == y.key.1 && x.done < y.epoch {
            // A barrier lies between them and the earlier one completed
            // before it; a read must also see past its caches.
            let seen = !raw
                || y.atomic
                || if y.scalar {
                    y.inv.1 > x.done
                } else {
                    !self.split_l0 || y.inv.0 > x.done
                };
            if seen {
                return Order::Ordered;
            }
        }
        // Happens-before from x to y needs x's wave to release after x (a
        // barrier aside); an atomic may itself release or acquire.
        if !x.atomic && !y.atomic && self.synced(x.key) == x.sync_at {
            Order::Definite
        } else {
            Order::Unverified
        }
    }

    /// Access `id` touches bytes `offs` of buffer `buf` (`same(k)`: a write
    /// leaves byte `k` as it was). Updates the shadow; the conflicts, at
    /// most one per earlier access.
    pub fn access(
        &mut self,
        id: u32,
        buf: usize,
        size: u64,
        offs: &[u64],
        same: impl Fn(usize) -> bool,
    ) -> Vec<Conflict> {
        let write = self.get(id).write;
        let key = self.get(id).key;
        let mut out: Vec<Conflict> = Vec::new();
        let mut seen: HashSet<u32> = HashSet::new();
        let page = self
            .shadow
            .entry(buf)
            .or_insert_with(|| Paged::new(size, Implicit::Const(0)));
        let mut checks: Vec<(u32, bool, u64)> = Vec::new();
        for (k, &o) in offs.iter().enumerate() {
            let v = page.get(o);
            let (w, r) = ((v & WRITER) as u32, ((v >> 32) & 0x7FFF_FFFF) as u32);
            if w != 0 && w != id && !(write && same(k)) {
                checks.push((w, !write, o));
            }
            if write && r != 0 && r != id {
                checks.push((r, false, o));
            }
            let nv = if write {
                u64::from(id)
            } else {
                let many = (v & MANY != 0) || (r != 0 && r != id);
                (v & WRITER) | u64::from(id) << 32 | if many { MANY } else { 0 }
            };
            page.set(o, nv);
        }
        let _ = key;
        for (other, raw, o) in checks {
            if !seen.insert(other) {
                continue;
            }
            let ord = self.order(other, id, raw);
            if ord != Order::Ordered {
                out.push((other, id, ord, buf, o));
            }
        }
        out
    }

    /// Whether an undecided pair of instructions is new (reported once).
    pub fn first_report(&mut self, a: usize, b: usize) -> bool {
        self.reported.insert((a, b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn acc(key: WaveKey, epoch: i64, write: bool) -> Access {
        Access {
            key,
            launch: 0,
            epoch,
            pc: key.2,
            write,
            atomic: false,
            scalar: false,
            sync_at: 0,
            inv: (-1, -1),
            done: i64::MAX,
        }
    }

    #[test]
    fn a_barrier_after_a_completed_write_orders_a_read_with_an_invalidate() {
        let mut r = Races::new(true);
        let w = r.begin(acc((0, 0, 0), 0, true));
        assert!(r.access(w, 0, 64, &[0, 1], |_| false).is_empty());
        r.done(w, 0);
        // Epoch 1 (after the barrier), no L0 invalidate: unordered.
        let x = r.begin(acc((0, 0, 1), 1, false));
        let c = r.access(x, 0, 64, &[0], |_| false);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].2, Order::Definite);
        // With a global_inv after the barrier: ordered.
        let mut a = acc((0, 0, 1), 1, false);
        a.inv = (1, -1);
        let y = r.begin(a);
        assert!(r.access(y, 0, 64, &[0], |_| false).is_empty());
        // CU mode needs none.
        let mut cu = Races::new(false);
        let w = cu.begin(acc((0, 0, 0), 0, true));
        cu.access(w, 0, 64, &[0], |_| false);
        cu.done(w, 0);
        let x = cu.begin(acc((0, 0, 1), 1, false));
        assert!(cu.access(x, 0, 64, &[0], |_| false).is_empty());
    }

    #[test]
    fn across_workgroups_a_sync_operation_makes_it_unverified() {
        let mut r = Races::new(false);
        let w = r.begin(acc((0, 0, 0), 0, true));
        r.access(w, 0, 64, &[8], |_| false);
        let x = r.begin(acc((0, 1, 0), 0, true));
        assert_eq!(r.access(x, 0, 64, &[8], |_| false)[0].2, Order::Definite);
        // The writer releases after its write: undecided (a later acquire
        // alone would not do).
        r.sync_event((0, 1, 0));
        let y = r.begin(acc((0, 2, 0), 0, true));
        assert_eq!(r.access(y, 0, 64, &[8], |_| false)[0].2, Order::Unverified);
        // An equal-value write passes; atomics among themselves too.
        let z = r.begin(acc((0, 3, 0), 0, true));
        assert!(r.access(z, 0, 64, &[8], |_| true).is_empty());
        // Another launch of the rank is ordered.
        r.next_launch(0);
        let mut a = acc((0, 4, 0), 0, true);
        a.launch = 1;
        let n = r.begin(a);
        assert!(r.access(n, 0, 64, &[8], |_| false).is_empty());
    }
}

//! Global-memory races: base mode (docs/dev/emu-code-objects.md 12.1) and
//! scoped happens-before (12.2, `Races::with_hb`, described at `Hb`).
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
use super::position::ordered;
pub use thin_target::Scope as Level;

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
    /// Happens-before mode: its wave's own clock component at issue.
    pub clock: u32,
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
    /// Scoped happens-before (design 12.2) on top of the base rules.
    pub hb: bool,
    hbs: Hb,
}

/// Happens-before state: vector clocks per wave; per byte the releases a
/// read of it may acquire; per wave the acquires waiting for their read to
/// retire and, unless the waves share an L0, a cache invalidate.
#[derive(Debug, Default)]
struct Hb {
    ids: HashMap<WaveKey, usize>,
    /// Per wave its clock: its own component is the clock of its next
    /// access (each access advances it).
    vc: Vec<Vec<u32>>,
    /// Per buffer, per byte the releases heading it (a release sequence:
    /// atomics keep them): (the releaser's clock, scope, releaser).
    released: HashMap<usize, HashMap<u64, Vec<Release>>>,
    /// Per wave: (read access, release, the invalidate scope it still
    /// needs: none when the waves share an L0).
    pending: HashMap<WaveKey, Vec<(u32, Release, Option<Level>)>>,
    /// Per wave the highest own clock a release of it covered.
    covered: HashMap<WaveKey, u32>,
    /// Per wave its clock at its split barrier's signal.
    signals: HashMap<WaveKey, Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq)]
struct Release {
    clock: Vec<u32>,
    scope: Level,
    by: WaveKey,
}

/// Whether a synchronisation of scope `s` between waves `a` and `b` covers
/// both: one workgroup, one rank (agent), or any (system).
fn reaches(s: Level, a: WaveKey, b: WaveKey) -> bool {
    match s {
        Level::System => true,
        Level::Agent => a.0 == b.0,
        Level::Workgroup => a.0 == b.0 && a.1 == b.1,
        Level::Wave => a == b,
    }
}

impl Hb {
    fn wave(&mut self, key: WaveKey) -> usize {
        let n = self.ids.len();
        let i = *self.ids.entry(key).or_insert(n);
        if i == self.vc.len() {
            self.vc.push(Vec::new());
        }
        let v = &mut self.vc[i];
        if v.len() <= i {
            v.resize(i + 1, 0);
        }
        if v[i] == 0 {
            v[i] = 1;
        }
        i
    }

    fn join(&mut self, key: WaveKey, c: &[u32]) {
        let i = self.wave(key);
        let v = &mut self.vc[i];
        if v.len() < c.len() {
            v.resize(c.len(), 0);
        }
        for (k, &x) in c.iter().enumerate() {
            if k != i {
                v[k] = v[k].max(x);
            }
        }
    }
}

impl Races {
    /// Happens-before mode on.
    pub fn with_hb(mut self) -> Races {
        self.hb = true;
        self
    }

    /// The clock of wave `key`'s next access; advances it.
    pub fn tick(&mut self, key: WaveKey) -> u32 {
        let h = &mut self.hbs;
        let i = h.wave(key);
        let c = h.vc[i][i];
        h.vc[i][i] += 1;
        c
    }

    /// Wave `key`'s clock covering its completed accesses only (`pending`:
    /// its accesses not yet retired).
    fn snapshot(&mut self, key: WaveKey, pending: &[u32]) -> Vec<u32> {
        let low = pending
            .iter()
            .filter(|&&a| a != 0)
            .map(|&a| self.get(a).clock)
            .min();
        let h = &mut self.hbs;
        let i = h.wave(key);
        let mut c = h.vc[i].clone();
        c[i] = low.unwrap_or(c[i]).saturating_sub(1).min(c[i] - 1);
        c
    }

    /// Whether access `a` happens before wave `key`'s present.
    fn hb_before(&mut self, a: u32, key: WaveKey) -> bool {
        let x = self.get(a).clone();
        let h = &mut self.hbs;
        let i = h.wave(x.key);
        let j = h.wave(key);
        h.vc[j].get(i).copied().unwrap_or(0) >= x.clock
    }

    /// A write by wave `key` to bytes `offs`: a release of scope `s`
    /// (`Some`) covering its accesses retired so far (`pending`: those not
    /// yet), or an atomic that keeps the releases (`atomic`), or a plain
    /// store that ends them.
    pub fn write_sync(
        &mut self,
        key: WaveKey,
        buf: usize,
        offs: &[u64],
        release: Option<Level>,
        atomic: bool,
        pending: &[u32],
    ) {
        let rel = release.map(|scope| Release {
            clock: self.snapshot(key, pending),
            scope,
            by: key,
        });
        if let Some(r) = &rel {
            let i = self.hbs.wave(key);
            let c = self.hbs.covered.entry(key).or_default();
            *c = (*c).max(r.clock[i]);
        }
        if rel.is_none() && atomic {
            return;
        }
        let m = self.hbs.released.entry(buf).or_default();
        for &o in offs {
            match &rel {
                None => {
                    m.remove(&o);
                }
                Some(r) => {
                    let list = m.entry(o).or_default();
                    if !atomic {
                        list.clear();
                    }
                    list.retain(|x| x.by != key);
                    list.push(r.clone());
                }
            }
        }
    }

    /// An acquire-capable read (access `id`, scope `s`) by wave `key` of
    /// bytes `offs`: each release it reads whose scope and its own cover
    /// both waves joins once the read retires and, unless the waves share
    /// an L0, the reader invalidated its cache at a scope covering both.
    pub fn acquire_read(&mut self, key: WaveKey, id: u32, buf: usize, offs: &[u64], s: Level) {
        let split = self.split_l0;
        let h = &mut self.hbs;
        let Some(m) = h.released.get(&buf) else {
            return;
        };
        let mut found: Vec<Release> = Vec::new();
        for o in offs {
            for r in m.get(o).into_iter().flatten() {
                if reaches(r.scope.min(s), r.by, key) && !found.contains(r) {
                    found.push(r.clone());
                }
            }
        }
        for r in found {
            let need = if (r.by.0, r.by.1) == (key.0, key.1) {
                split.then_some(Level::Workgroup)
            } else if r.by.0 == key.0 {
                Some(Level::Agent)
            } else {
                Some(Level::System)
            };
            h.pending.entry(key).or_default().push((id, r, need));
        }
    }

    /// Wave `key`'s pending acquires whose read retired and whose
    /// invalidate need `inv` (a cache invalidate's scope) meets join.
    fn settle(&mut self, key: WaveKey, inv: Option<Level>) {
        let Some(list) = self.hbs.pending.remove(&key) else {
            return;
        };
        let mut keep = Vec::new();
        for (id, r, need) in list {
            let retired = self.get(id).done != i64::MAX;
            let met = match need {
                None => true,
                Some(n) => inv.is_some_and(|s| s >= n),
            };
            if retired && met {
                self.hbs.join(key, &r.clock);
            } else {
                keep.push((id, r, need));
            }
        }
        if !keep.is_empty() {
            self.hbs.pending.insert(key, keep);
        }
    }

    /// Wave `key` invalidated its vector caches at scope `s`.
    pub fn invalidate(&mut self, key: WaveKey, s: Level) {
        self.settle(key, Some(s));
    }

    /// Wave `key` signalled a split barrier (`pending`: its accesses not
    /// yet retired): the barrier passes on what it completed by then.
    pub fn signal(&mut self, key: WaveKey, pending: &[u32]) {
        let s = self.snapshot(key, pending);
        self.hbs.signals.insert(key, s);
    }

    /// A workgroup's barrier: each wave (key, accesses not yet retired)
    /// joins every member's completed accesses (at its signal, for a split
    /// barrier).
    pub fn barrier(&mut self, waves: &[(WaveKey, Vec<u32>)]) {
        let snaps: Vec<Vec<u32>> = waves
            .iter()
            .map(|(k, p)| match self.hbs.signals.remove(k) {
                Some(s) => s,
                None => self.snapshot(*k, p),
            })
            .collect();
        for (k, _) in waves {
            for s in &snaps {
                self.hbs.join(*k, s);
            }
        }
    }

    /// Why the earlier access `a` does not happen before the later `b`:
    /// the edge a happens-before chain lacks.
    pub fn missing_edge(&mut self, a: u32, b: u32) -> String {
        let (x, y) = (self.get(a).clone(), self.get(b).clone());
        let key = y.key;
        if (x.key.0, x.key.1, x.launch) == (y.key.0, y.key.1, y.launch) && ordered(x.done, y.epoch)
        {
            return "a barrier lies between them, but the reader did not invalidate its cache after it (s_dcache_inv for a scalar load; global_inv of scope SE or wider in WGP mode)".into();
        }
        if self.hbs.covered.get(&x.key).copied().unwrap_or(0) < x.clock {
            return "the earlier wave made no release after it (a scoped store or atomic issued once a wait retired it)".into();
        }
        if self.hbs.pending.get(&key).is_some_and(|p| !p.is_empty()) {
            return "the later wave read a release but did not complete the acquire (a wait for that read, then a cache invalidate of a scope covering both waves)".into();
        }
        "no release after it was acquired by the later wave at a scope covering both".into()
    }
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
            let key = a.key;
            if self.hb {
                self.settle(key, None);
            }
        }
    }

    /// How the earlier access `a` and the later `b` relate (`raw`: `a`
    /// writes what `b` reads).
    pub fn order(&mut self, a: u32, b: u32, raw: bool) -> Order {
        let (x, y) = (self.get(a).clone(), self.get(b).clone());
        if x.key == y.key || (x.atomic && y.atomic) || (self.hb && (x.atomic || y.atomic)) {
            // In happens-before mode atomics synchronise, outside the data.
            return Order::Ordered;
        }
        if x.key.0 == y.key.0 && x.launch != y.launch {
            return Order::Ordered;
        }
        if x.key.0 == y.key.0 && x.key.1 == y.key.1 && ordered(x.done, y.epoch) {
            // A barrier lies between them and the earlier one completed
            // before it (its wave's signal); a read must also see past its
            // caches after the barrier.
            let seen = !raw
                || y.atomic
                || if y.scalar {
                    ordered(x.done, y.inv.1)
                } else {
                    !self.split_l0 || ordered(x.done, y.inv.0)
                };
            if seen {
                return Order::Ordered;
            }
            if self.hb {
                // A barrier's happens-before needs the invalidate too.
                return Order::Definite;
            }
        }
        if self.hb {
            return if self.hb_before(a, y.key) {
                Order::Ordered
            } else {
                Order::Definite
            };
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
            clock: 1,
        }
    }

    #[test]
    fn a_barrier_after_a_completed_write_orders_a_read_with_an_invalidate() {
        let mut r = Races::new(true);
        let w = r.begin(acc((0, 0, 0), 0, true));
        assert!(r.access(w, 0, 64, &[0, 1], |_| false).is_empty());
        r.done(w, 0);
        // Position 2 (epoch 1: after the barrier), no L0 invalidate: unordered.
        let x = r.begin(acc((0, 0, 1), 2, false));
        let c = r.access(x, 0, 64, &[0], |_| false);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].2, Order::Definite);
        // With a global_inv after the barrier: ordered.
        let mut a = acc((0, 0, 1), 2, false);
        a.inv = (2, -1);
        let y = r.begin(a);
        assert!(r.access(y, 0, 64, &[0], |_| false).is_empty());
        // CU mode needs none.
        let mut cu = Races::new(false);
        let w = cu.begin(acc((0, 0, 0), 0, true));
        cu.access(w, 0, 64, &[0], |_| false);
        cu.done(w, 0);
        let x = cu.begin(acc((0, 0, 1), 2, false));
        assert!(cu.access(x, 0, 64, &[0], |_| false).is_empty());
    }

    #[test]
    fn an_access_completed_after_its_waves_signal_is_not_before_the_barrier() {
        // Positions: 0 before the signal, 1 between signal and wait, 2
        // after the wait.
        let mut r = Races::new(false);
        let w = r.begin(acc((0, 0, 0), 0, true));
        r.access(w, 0, 64, &[0], |_| false);
        r.done(w, 1);
        let x = r.begin(acc((0, 0, 1), 2, false));
        assert_eq!(r.access(x, 0, 64, &[0], |_| false)[0].2, Order::Definite);
        // Retired before the signal: ordered; a reader between its own
        // signal and wait is not after the barrier.
        let mut r = Races::new(false);
        let w = r.begin(acc((0, 0, 0), 0, true));
        r.access(w, 0, 64, &[0], |_| false);
        r.done(w, 0);
        let y = r.begin(acc((0, 0, 1), 1, false));
        assert_eq!(r.access(y, 0, 64, &[0], |_| false).len(), 1);
        let x = r.begin(acc((0, 0, 2), 2, false));
        assert!(r.access(x, 0, 64, &[0], |_| false).is_empty());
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

#[cfg(test)]
mod hb_tests {
    use super::*;

    fn acc(r: &mut Races, key: WaveKey, write: bool, atomic: bool) -> u32 {
        let clock = r.tick(key);
        r.begin(Access {
            key,
            launch: 0,
            epoch: 0,
            pc: key.1,
            write,
            atomic,
            scalar: false,
            sync_at: 0,
            inv: (-1, -1),
            done: i64::MAX,
            clock,
        })
    }

    fn flag(r: &mut Races, scope: Level, inv: Level) -> (WaveKey, WaveKey) {
        let (a, b) = ((0, 0, 0), (0, 1, 0));
        let d = acc(r, a, true, false);
        r.access(d, 0, 64, &[0], |_| false);
        r.done(d, 0);
        let f = acc(r, a, true, true);
        r.access(f, 0, 64, &[8], |_| false);
        r.write_sync(a, 0, &[8], Some(scope), true, &[]);
        let g = acc(r, b, false, true);
        r.access(g, 0, 64, &[8], |_| false);
        r.acquire_read(b, g, 0, &[8], Level::Agent);
        // Before the read retires and the invalidate, a data read races.
        let early = acc(r, b, false, false);
        assert_eq!(
            r.access(early, 0, 64, &[0], |_| false)[0].2,
            Order::Definite
        );
        r.done(g, 0);
        r.invalidate(b, inv);
        (a, b)
    }

    #[test]
    fn a_release_read_by_an_acquire_orders_the_data() {
        let mut r = Races::new(false).with_hb();
        let (_, b) = flag(&mut r, Level::Agent, Level::Agent);
        let late = acc(&mut r, b, false, false);
        assert!(r.access(late, 0, 64, &[0], |_| false).is_empty());
    }

    #[test]
    fn a_workgroup_release_or_invalidate_does_not_reach_another_workgroup() {
        for (s, inv) in [
            (Level::Workgroup, Level::Agent),
            (Level::Agent, Level::Workgroup),
        ] {
            let mut r = Races::new(false).with_hb();
            let (_, b) = flag(&mut r, s, inv);
            let x = acc(&mut r, b, false, false);
            assert_eq!(r.access(x, 0, 64, &[0], |_| false)[0].2, Order::Definite);
        }
    }

    #[test]
    fn a_release_does_not_cover_a_pending_access() {
        let mut r = Races::new(false).with_hb();
        let (a, b) = ((0, 0, 0), (0, 1, 0));
        let d = acc(&mut r, a, true, false);
        r.access(d, 0, 64, &[0], |_| false);
        r.write_sync(a, 0, &[8], Some(Level::Agent), true, &[d]);
        let g = acc(&mut r, b, false, true);
        r.acquire_read(b, g, 0, &[8], Level::Agent);
        r.done(g, 0);
        r.invalidate(b, Level::Agent);
        let x = acc(&mut r, b, false, false);
        assert_eq!(r.access(x, 0, 64, &[0], |_| false)[0].2, Order::Definite);
        assert!(r.missing_edge(d, x).contains("no release"));
    }
}

//! Global-memory races: base mode (docs/dev/emu-code-objects.md 12.1) and
//! scoped happens-before (12.2, `Races::with_hb`).
//!
//! Every executed memory instruction of a wave is an access; a wait that
//! retires it records the barrier position (`super::position`) at which it
//! completed. Per global byte a lazily paged shadow holds the set of writes
//! and the set of reads (at most one per wave) not yet known to be ordered
//! before a later write: an unordered predecessor is never dropped, so a
//! write exempted from a report (an equal value, a possible atomic) keeps
//! its predecessors visible to later accesses.
//!
//! **Atomicity.** An atomic read-modify-write instruction is atomic. A
//! plain load or store is *possibly* atomic when it could be an atomic load
//! or store (a vector access of at most 8 bytes a lane): the ISA bits do not
//! say (LLVM lowers atomic loads and stores to plain instructions, and uses
//! the same scopes for some non-atomic ones), unless the launch declares
//! plain accesses data. Two RMWs of one width on the same bytes never race
//! within an agent (they execute in the L2's atomic units, whatever their
//! scope), across ranks only at system scope. A conflict whose two sides could both be
//! atomic at such scopes, unordered, is `unverified`, never definite.
//!
//! **Order.** Two accesses of different waves are ordered when they are of
//! sequential launches of one rank; or of one workgroup with a barrier after
//! the earlier one's completion (its wave's signal) and before the later
//! one (its wave's wait), and, for a read after a write, the reader's cache
//! seen past: the scalar cache invalidated (`s_dcache_inv`) after that for
//! a scalar load; in WGP mode the CU's L0 invalidated (`global_inv` of scope
//! SE or wider) after it, or the load itself of scope SE or wider, for a
//! vector load. In happens-before mode also by vector clocks (see
//! `Races::release`, `Races::acquire`).
//!
//! **Definite.** Base mode: neither side atomic or possibly atomic at a
//! covering scope, and no wave of the earlier side's workgroup issued a
//! synchronising operation after it (any edge from it needs a release by
//! one of them, directly or after a barrier). Happens-before mode: every
//! unordered conflict whose sides are not both possibly atomic, unless
//! synchronisation through LDS (not modelled) could connect them.

use crate::fastmap::{HashMap, HashSet};

use super::paged::{Implicit, Paged};
use super::position::ordered;
pub use thin_target::Scope as Level;

/// A wave: (rank, workgroup serial, wave in the workgroup).
pub type WaveKey = (usize, usize, usize);

/// One executed memory instruction of a wave (or a cache write-back).
#[derive(Clone, Debug)]
pub struct Access {
    /// Its wave.
    pub key: WaveKey,
    /// Its launch on its rank.
    pub launch: u32,
    /// Its wave's barrier position at issue.
    pub epoch: i64,
    /// Its instruction.
    pub pc: usize,
    /// A store or RMW.
    pub write: bool,
    /// An atomic read-modify-write.
    pub rmw: bool,
    /// A plain load or store that could be an atomic one.
    pub maybe_atomic: bool,
    /// A scalar load.
    pub scalar: bool,
    /// Bytes a lane.
    pub width: u8,
    /// The scope its encoding names, as a synchronisation scope.
    pub scope: Level,
    /// A vector load that reads past the CU's L0 (scope SE or wider).
    pub bypass_l0: bool,
    /// Its workgroup's synchronising operations before it.
    pub sync_at: u32,
    /// Its wave's synchronising operations before it.
    pub wsync_at: u32,
    /// Its wave's last vector-cache invalidate (scope SE or wider) and
    /// scalar-cache invalidate positions at issue (−1: none).
    pub inv: (i64, i64),
    /// The position at which a wait retired it (`i64::MAX`: not yet).
    pub done: i64,
    /// Happens-before: its wave's clock at issue.
    pub clock: u32,
    /// Happens-before: a scalar load after an `s_dcache_inv` that follows
    /// its wave's last acquire.
    pub sfresh: bool,
    /// Its wave's LDS operations before it.
    pub ds_at: u32,
}

impl Access {
    /// A blank access of wave `key` (fields to fill).
    pub fn new(key: WaveKey, launch: u32, epoch: i64, pc: usize) -> Access {
        Access {
            key,
            launch,
            epoch,
            pc,
            write: false,
            rmw: false,
            maybe_atomic: false,
            scalar: false,
            width: 4,
            scope: Level::Wave,
            bypass_l0: false,
            sync_at: 0,
            wsync_at: 0,
            inv: (-1, -1),
            done: i64::MAX,
            clock: 0,
            sfresh: true,
            ds_at: 0,
        }
    }
}

/// How two accesses relate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Ordered.
    Ordered,
    /// Unordered: a race.
    Definite,
    /// Unordered, but what is not modelled (atomicity of plain accesses,
    /// synchronisation the mode does not track) could order them.
    Unverified,
}

/// A conflict: (earlier access, later access, certainty, buffer, offset,
/// why).
pub type Conflict = (u32, u32, Order, usize, u64, String);

/// One component of a vector clock: a wave's accesses of clock `<= c`
/// except `holes` (accesses not retired at the snapshot).
#[derive(Clone, Debug, Default, PartialEq)]
struct Comp {
    c: u32,
    holes: Vec<u32>,
}

impl Comp {
    fn covers(&self, clock: u32) -> bool {
        clock <= self.c && !self.holes.contains(&clock)
    }
}

/// A vector clock over the waves (by index), sparse: the components that
/// are not the default (`c` 0: no access), in index order. A wave's clock
/// names the few waves it synchronised with, not every wave of the launch
/// before it (dense, a launch's clocks cost waves²).
#[derive(Clone, Debug, Default, PartialEq)]
struct Clock(Vec<(usize, Comp)>);

impl Clock {
    fn get(&self, i: usize) -> Option<&Comp> {
        self.0
            .binary_search_by_key(&i, |e| e.0)
            .ok()
            .map(|k| &self.0[k].1)
    }

    fn set(&mut self, i: usize, c: Comp) {
        match self.0.binary_search_by_key(&i, |e| e.0) {
            Ok(k) => self.0[k].1 = c,
            Err(k) => self.0.insert(k, (i, c)),
        }
    }
}

fn join_into(dst: &mut Clock, src: &Clock, skip: usize) {
    // A later snapshot of one wave covers all an earlier one does.
    let join = |d: &mut Comp, s: &Comp| {
        if s.c > d.c {
            *d = s.clone();
        } else if s.c == d.c {
            d.holes.retain(|h| s.holes.contains(h));
        }
    };
    let mut out = Vec::with_capacity(dst.0.len().max(src.0.len()));
    let mut a = std::mem::take(&mut dst.0).into_iter().peekable();
    let mut b = src.0.iter().filter(|e| e.0 != skip).peekable();
    loop {
        match (a.peek(), b.peek()) {
            (Some(x), Some(y)) if x.0 == y.0 => {
                let (i, mut d) = a.next().unwrap();
                join(&mut d, &b.next().unwrap().1);
                out.push((i, d));
            }
            (Some(x), Some(y)) if x.0 < y.0 => out.push(a.next().unwrap()),
            (Some(_), None) => out.push(a.next().unwrap()),
            (_, Some(_)) => {
                let (i, s) = b.next().unwrap();
                let mut d = Comp::default();
                join(&mut d, s);
                if d != Comp::default() {
                    out.push((*i, d));
                }
            }
            (None, None) => break,
        }
    }
    dst.0 = out;
}

/// A release: the clock it hands on (shared: every chunk of the write and
/// every RMW continuing its sequence carries the one clock, a vector over
/// the launch's waves), its scope and its wave.
#[derive(Clone, Debug, PartialEq)]
struct Release {
    clock: std::sync::Arc<Clock>,
    scope: Level,
    by: WaveKey,
    idx: usize,
}

/// The releases a chunk of bytes carries: the write that wrote it last
/// (all its bytes), its width, the release sequence it heads.
#[derive(Clone, Debug)]
struct Entry {
    writer: u32,
    width: u8,
    list: Vec<Release>,
}

/// Interned sets of access ids (0: the empty set), newest first.
/// The interned access sets the shadow's bytes hold, counted: a set no
/// byte holds any more is freed (a chunk read by k waves passes through
/// sets of 1 .. k readers; kept, they cost k² per chunk).
#[derive(Debug)]
struct Sets {
    list: Vec<Vec<u32>>,
    index: HashMap<Vec<u32>, u32>,
    /// Per set, the shadow bytes holding it (set 0, the empty one, is the
    /// implicit value and never counted or freed).
    refs: Vec<u64>,
    /// Freed ids, for reuse.
    free: Vec<u32>,
    /// Sets whose count fell to 0 during an update: freed at its end if
    /// still unheld.
    dead: Vec<u32>,
}

impl Default for Sets {
    fn default() -> Sets {
        let mut s = Sets {
            list: Vec::new(),
            index: HashMap::default(),
            refs: Vec::new(),
            free: Vec::new(),
            dead: Vec::new(),
        };
        s.intern(Vec::new());
        s
    }
}

impl Sets {
    fn intern(&mut self, v: Vec<u32>) -> u32 {
        if let Some(&i) = self.index.get(&v) {
            return i;
        }
        let i = match self.free.pop() {
            Some(i) => {
                self.list[i as usize] = v.clone();
                i
            }
            None => {
                self.list.push(v.clone());
                self.refs.push(0);
                (self.list.len() - 1) as u32
            }
        };
        self.index.insert(v, i);
        i
    }

    fn hold(&mut self, i: u32) {
        if i != 0 {
            self.refs[i as usize] += 1;
        }
    }

    fn release(&mut self, i: u32) {
        if i != 0 {
            let r = &mut self.refs[i as usize];
            *r -= 1;
            if *r == 0 {
                self.dead.push(i);
            }
        }
    }

    /// Frees the sets released to 0 and not held again since (after an
    /// update, so ids it cached stay valid while it runs).
    fn sweep(&mut self) {
        for i in std::mem::take(&mut self.dead) {
            if self.refs[i as usize] == 0 && !self.list[i as usize].is_empty() {
                let v = std::mem::take(&mut self.list[i as usize]);
                self.index.remove(&v);
                self.free.push(i);
            }
        }
    }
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

/// Happens-before state.
#[derive(Debug, Default)]
struct Hb {
    /// (wave, launch) to its index.
    ids: HashMap<(WaveKey, u32), usize>,
    keys: Vec<(WaveKey, u32)>,
    /// Per wave the clock of its next access.
    next: Vec<u32>,
    /// Per wave what it knows of the others.
    vc: Vec<Clock>,
    /// Per rank what its earlier launches did (all of it).
    frontier: HashMap<usize, Clock>,
    /// Per rank what the waves of its current launch that ended did (their
    /// clocks are freed at their end; the next launch starts after them).
    ended: HashMap<usize, Clock>,
    /// Per buffer, per chunk offset, the releases it carries.
    released: HashMap<usize, HashMap<u64, Entry>>,
    /// Per wave its acquires not yet joined: (read, release, invalidate
    /// scope still needed).
    pending: HashMap<usize, Vec<(u32, Release, Option<Level>)>>,
    /// Per wave the own components of its latest releases.
    covered: HashMap<usize, Vec<Comp>>,
    /// Per wave its cache write-backs: (access, scope).
    wbs: HashMap<usize, Vec<(u32, Level)>>,
    /// Per wave its clock at its split barrier's signal.
    signals: HashMap<usize, Clock>,
    /// Per wave a completed barrier's join, taken at its wait.
    deferred: HashMap<usize, Clock>,
    /// Per wave its acquires joined, and that count at its last scalar
    /// cache invalidate.
    joins: HashMap<usize, (u32, u32)>,
}

/// The race shadow of one memory.
#[derive(Debug, Default)]
pub struct Races {
    accesses: Vec<Access>,
    shadow: HashMap<usize, Paged<u64>>,
    sets: Sets,
    /// Synchronising operations per (rank, launch, workgroup).
    wgsync: HashMap<(usize, u32, usize), u32>,
    wsync: HashMap<(WaveKey, u32), u32>,
    ds_ops: HashMap<WaveKey, u32>,
    launch: HashMap<usize, u32>,
    /// The waves of one workgroup may sit on two CUs with their own L0 (a
    /// workgroup processor in WGP mode).
    pub split_l0: bool,
    /// The scope from which a release needs a cache write-back (gfx12:
    /// system; CDNA: agent).
    pub wb_from: Option<Level>,
    /// Plain loads and stores are data, never atomic.
    pub plain_data: bool,
    reported: HashSet<(usize, usize)>,
    /// (earlier write, later write) pairs a byte's equal value exempted.
    equal: HashMap<u32, HashSet<u32>>,
    /// Scoped happens-before (design 12.2) on top of the base rules.
    pub hb: bool,
    hbs: Hb,
}

const LO: u64 = 0xFFFF_FFFF;

impl Races {
    /// The shadow of `split_l0` waves; releases from `wb_from` need a
    /// write-back.
    pub fn new(split_l0: bool, wb_from: Level) -> Races {
        Races {
            split_l0,
            wb_from: Some(wb_from),
            ..Races::default()
        }
    }

    /// Happens-before mode on.
    pub fn with_hb(mut self) -> Races {
        self.hb = true;
        self
    }

    /// The access `id` (from 1).
    pub fn get(&self, id: u32) -> &Access {
        &self.accesses[id as usize - 1]
    }

    /// Records an access; its id.
    pub fn begin(&mut self, a: Access) -> u32 {
        self.accesses.push(a);
        self.accesses.len() as u32
    }

    /// The current launch of a rank.
    pub fn launch_of(&self, rank: usize) -> u32 {
        self.launch.get(&rank).copied().unwrap_or(0)
    }

    fn wg(&self, key: WaveKey) -> (usize, u32, usize) {
        (key.0, self.launch_of(key.0), key.1)
    }

    /// Wave `key`'s workgroup's synchronising operations so far.
    pub fn synced(&self, key: WaveKey) -> u32 {
        self.wgsync.get(&self.wg(key)).copied().unwrap_or(0)
    }

    /// A wave issued a synchronising operation (base mode's definite
    /// criterion counts its workgroup's).
    pub fn sync_event(&mut self, key: WaveKey) {
        *self.wgsync.entry(self.wg(key)).or_default() += 1;
        *self.wsync.entry((key, self.launch_of(key.0))).or_default() += 1;
    }

    /// Wave `key`'s own synchronising operations so far.
    pub fn wave_synced(&self, key: WaveKey) -> u32 {
        self.wsync
            .get(&(key, self.launch_of(key.0)))
            .copied()
            .unwrap_or(0)
    }

    /// A wave issued an LDS operation.
    pub fn ds_op(&mut self, key: WaveKey) {
        *self.ds_ops.entry(key).or_default() += 1;
    }

    /// Wave `key`'s LDS operations so far.
    pub fn ds_count(&self, key: WaveKey) -> u32 {
        self.ds_ops.get(&key).copied().unwrap_or(0)
    }

    /// A rank's next launch begins: everything its earlier launches did
    /// happens before it.
    pub fn next_launch(&mut self, rank: usize) {
        if self.hb {
            let launch = self.launch_of(rank);
            let mut f = self.hbs.frontier.get(&rank).cloned().unwrap_or_default();
            for i in 0..self.hbs.keys.len() {
                let (k, l) = self.hbs.keys[i];
                if k.0 == rank && l == launch {
                    let mut full = self.hbs.vc[i].clone();
                    full.set(
                        i,
                        Comp {
                            c: self.hbs.next[i] - 1,
                            holes: Vec::new(),
                        },
                    );
                    join_into(&mut f, &full, usize::MAX);
                }
            }
            if let Some(e) = self.hbs.ended.remove(&rank) {
                join_into(&mut f, &e, usize::MAX);
            }
            self.hbs.frontier.insert(rank, f);
        }
        *self.launch.entry(rank).or_default() += 1;
    }

    /// Wave `key` ended: what it did and knew joins its rank's launch
    /// frontier, and its own clock and acquire state are freed. Nothing
    /// reads them after its end (barriers take the waves still running;
    /// its accesses and releases carry their own clocks), and a clock is a
    /// vector over every wave of the launch: kept, they cost waves².
    pub fn wave_end(&mut self, key: WaveKey) {
        if !self.hb {
            return;
        }
        let launch = self.launch_of(key.0);
        let Some(&i) = self.hbs.ids.get(&(key, launch)) else {
            return;
        };
        let mut full = std::mem::take(&mut self.hbs.vc[i]);
        full.set(
            i,
            Comp {
                c: self.hbs.next[i] - 1,
                holes: Vec::new(),
            },
        );
        join_into(self.hbs.ended.entry(key.0).or_default(), &full, usize::MAX);
        self.hbs.signals.remove(&i);
        self.hbs.deferred.remove(&i);
        self.hbs.pending.remove(&i);
        self.hbs.wbs.remove(&i);
    }

    fn idx(&mut self, key: WaveKey) -> usize {
        let launch = self.launch_of(key.0);
        if let Some(&i) = self.hbs.ids.get(&(key, launch)) {
            return i;
        }
        let i = self.hbs.keys.len();
        self.hbs.ids.insert((key, launch), i);
        self.hbs.keys.push((key, launch));
        self.hbs.next.push(1);
        let start = self.hbs.frontier.get(&key.0).cloned().unwrap_or_default();
        self.hbs.vc.push(start);
        i
    }

    /// Wave `key`'s clock for its next access; advances it.
    pub fn tick(&mut self, key: WaveKey) -> u32 {
        let i = self.idx(key);
        let c = self.hbs.next[i];
        self.hbs.next[i] += 1;
        c
    }

    /// Whether wave `key`'s next scalar load sees past its scalar cache
    /// (an `s_dcache_inv` after its last acquire).
    pub fn scalar_fresh(&mut self, key: WaveKey) -> bool {
        let i = self.idx(key);
        let (j, s) = self.hbs.joins.get(&i).copied().unwrap_or((0, 0));
        j == s
    }

    /// Wave `key` invalidated its scalar cache.
    pub fn scalar_invalidate(&mut self, key: WaveKey) {
        let i = self.idx(key);
        let e = self.hbs.joins.entry(i).or_default();
        e.1 = e.0;
    }

    /// Wave `i`'s clock over its accesses up to `limit` retired by now
    /// (`pending`: those not yet).
    fn snapshot(&mut self, i: usize, pending: &[u32], limit: u32) -> Clock {
        let c = limit.min(self.hbs.next[i] - 1);
        let holes: Vec<u32> = pending
            .iter()
            .filter(|&&a| a != 0)
            .map(|&a| self.get(a).clock)
            .filter(|&h| h <= c)
            .collect();
        let mut v = self.hbs.vc[i].clone();
        v.set(i, Comp { c, holes });
        v
    }

    fn join(&mut self, i: usize, c: &Clock) {
        join_into(&mut self.hbs.vc[i], c, i);
    }

    /// Whether access `a` happens before wave `key`'s present.
    fn hb_before(&mut self, a: u32, key: WaveKey) -> bool {
        let x = self.get(a).clone();
        let Some(&i) = self.hbs.ids.get(&(x.key, x.launch)) else {
            return false;
        };
        let j = self.idx(key);
        self.hbs.vc[j].get(i).is_some_and(|c| c.covers(x.clock))
    }

    /// A cache write-back by wave `key` (access `id`, its own clock) at
    /// scope `s`: once retired it lets a release of scope up to `s` cover
    /// the accesses before it.
    pub fn writeback(&mut self, key: WaveKey, id: u32, s: Level) {
        let i = self.idx(key);
        self.hbs.wbs.entry(i).or_default().push((id, s));
    }

    /// The release a write of scope `s` by wave `key` makes (`pending`:
    /// its accesses not retired): its retired accesses and, from
    /// `wb_from`, only those a retired write-back of scope `s` or wider
    /// issued after them covered.
    fn release_clock(&mut self, key: WaveKey, s: Level, pending: &[u32]) -> Release {
        let i = self.idx(key);
        let from = self.wb_from.unwrap_or(Level::System);
        // Without a write-back of its scope a release reaches only the
        // widest scope below it that needs none... or that one it had.
        let mut scope = s;
        let mut limit = u32::MAX;
        if s >= from {
            let wbs = self.hbs.wbs.get(&i).cloned().unwrap_or_default();
            let mut best: Option<u32> = None;
            for (id, ws) in wbs {
                let a = self.get(id);
                if ws >= s && a.done != i64::MAX {
                    best = Some(best.unwrap_or(0).max(a.clock - 1));
                }
            }
            if let Some(b) = best {
                limit = b;
            } else {
                scope = match from {
                    Level::System => Level::Agent,
                    _ => Level::Workgroup,
                };
            }
        }
        let clock = self.snapshot(i, pending, limit);
        let c = self.hbs.covered.entry(i).or_default();
        c.push(clock.get(i).cloned().unwrap_or_default());
        if c.len() > 16 {
            c.remove(0);
        }
        Release {
            clock: std::sync::Arc::new(clock),
            scope,
            by: key,
            idx: i,
        }
    }

    fn last_writer(&mut self, buf: usize, size: u64, offs: &[u64]) -> Option<u32> {
        let page = self
            .shadow
            .entry(buf)
            .or_insert_with(|| Paged::new(size, Implicit::Const(0)));
        let mut w = None;
        for &o in offs {
            let ws = (page.get(o) & LO) as u32;
            let first = self.sets.list[ws as usize].first().copied();
            match (w, first) {
                (_, None) => return None,
                (None, Some(f)) => w = Some(f),
                (Some(a), Some(f)) if a != f => return None,
                _ => {}
            }
        }
        w
    }

    /// Happens-before bookkeeping of access `id` before the shadow takes it
    /// (bytes `offs` of buffer `buf`, `pending`: its wave's accesses not
    /// retired). A synchronising read (a possibly atomic load, an RMW) of a
    /// chunk whose bytes all hold the write that heads releases acquires
    /// them: each whose scope and its own both cover the two waves joins
    /// once the read retired and, unless the waves share an L0, a cache
    /// invalidate covering both followed. A write records the releases its
    /// chunks carry: an RMW continues the release sequence of the chunk it
    /// overwrites whole (same width), a release (a possibly atomic store or
    /// an RMW of workgroup scope or wider) adds its own.
    pub fn sync(&mut self, id: u32, buf: usize, size: u64, offs: &[u64], pending: &[u32]) {
        if !self.hb {
            return;
        }
        let me = self.get(id).clone();
        let wd = usize::from(me.width.max(1));
        let sync_access = me.rmw || me.maybe_atomic;
        let release = (me.write && sync_access && me.scope >= Level::Workgroup)
            .then(|| self.release_clock(me.key, me.scope, pending));
        let mut chunks: Vec<(u64, Option<u32>)> = Vec::new();
        for c in offs.chunks(wd) {
            if c.len() != wd || c.windows(2).any(|p| p[1] != p[0] + 1) {
                continue;
            }
            let lw = self.last_writer(buf, size, c);
            chunks.push((c[0], lw));
        }
        let me_idx = self.idx(me.key);
        let same_l0 = !self.split_l0;
        for &(o, lw) in &chunks {
            let entry = self
                .hbs
                .released
                .get(&buf)
                .and_then(|m| m.get(&o))
                .filter(|e| usize::from(e.width) == wd && Some(e.writer) == lw)
                .cloned();
            // The read side.
            if sync_access && (!me.write || me.rmw) {
                for r in entry.iter().flat_map(|e| e.list.iter()) {
                    if r.idx == me_idx || !reaches(r.scope.min(me.scope), r.by, me.key) {
                        continue;
                    }
                    let need = if (r.by.0, r.by.1) == (me.key.0, me.key.1) {
                        (!same_l0).then_some(Level::Workgroup)
                    } else if r.by.0 == me.key.0 {
                        Some(Level::Agent)
                    } else {
                        Some(Level::System)
                    };
                    let list = self.hbs.pending.entry(me_idx).or_default();
                    if !list.iter().any(|(a, x, _)| *a == id && x == r) {
                        list.push((id, r.clone(), need));
                    }
                }
            }
            // The write side.
            if me.write {
                let mut list = if me.rmw {
                    entry.map(|e| e.list).unwrap_or_default()
                } else {
                    Vec::new()
                };
                if let Some(r) = &release {
                    list.retain(|x| x.idx != r.idx);
                    list.push(r.clone());
                }
                let m = self.hbs.released.entry(buf).or_default();
                // Overlapped chunks of other widths or offsets end.
                for d in 1..16u64 {
                    if let Some(e) = m.get(&o.wrapping_sub(d)) {
                        if u64::from(e.width) > d {
                            m.remove(&o.wrapping_sub(d));
                        }
                    }
                    if d < wd as u64 {
                        m.remove(&(o + d));
                    }
                }
                if list.is_empty() {
                    m.remove(&o);
                } else {
                    m.insert(
                        o,
                        Entry {
                            writer: id,
                            width: me.width,
                            list,
                        },
                    );
                }
            }
        }
    }

    /// Wave `key`'s acquires whose read retired and whose invalidate need
    /// `inv` (an invalidate's scope) meets join.
    fn settle(&mut self, i: usize, inv: Option<Level>) {
        let Some(list) = self.hbs.pending.remove(&i) else {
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
                self.join(i, &r.clock);
                self.hbs.joins.entry(i).or_default().0 += 1;
            } else {
                keep.push((id, r, need));
            }
        }
        if !keep.is_empty() {
            self.hbs.pending.insert(i, keep);
        }
    }

    /// A wait retired access `id` at position `epoch`.
    pub fn done(&mut self, id: u32, epoch: i64) {
        let Some(a) = self.accesses.get_mut(id as usize - 1) else {
            return;
        };
        a.done = a.done.min(epoch);
        let (key, launch) = (a.key, a.launch);
        if self.hb {
            if let Some(&i) = self.hbs.ids.get(&(key, launch)) {
                self.settle(i, None);
            }
        }
    }

    /// Wave `key` invalidated its vector caches at scope `s`.
    pub fn invalidate(&mut self, key: WaveKey, s: Level) {
        if self.hb {
            let i = self.idx(key);
            self.settle(i, Some(s));
        }
    }

    /// Wave `key` signalled a split barrier (`pending`: its accesses not
    /// yet retired): the barrier passes on what it completed by then.
    pub fn signal(&mut self, key: WaveKey, pending: &[u32]) {
        if self.hb {
            let i = self.idx(key);
            let s = self.snapshot(i, pending, u32::MAX);
            self.hbs.signals.insert(i, s);
        }
    }

    /// A workgroup's barrier completes: the members' (key, accesses not
    /// retired) completed accesses (at their signals, for a split barrier)
    /// join each member when it passes its wait (`pass`).
    pub fn barrier(&mut self, waves: &[(WaveKey, Vec<u32>)]) {
        if !self.hb {
            return;
        }
        let mut all = Clock::default();
        for (k, p) in waves {
            let i = self.idx(*k);
            let s = match self.hbs.signals.remove(&i) {
                Some(s) => s,
                None => self.snapshot(i, p, u32::MAX),
            };
            join_into(&mut all, &s, usize::MAX);
        }
        for (k, _) in waves {
            let i = self.idx(*k);
            self.hbs.deferred.insert(i, all.clone());
        }
    }

    /// Wave `key` passes its barrier wait: it joins the barrier's clock.
    pub fn pass(&mut self, key: WaveKey) {
        if self.hb {
            let i = self.idx(key);
            if let Some(c) = self.hbs.deferred.remove(&i) {
                self.join(i, &c);
            }
        }
    }

    /// How the earlier access `a` and the later `b` relate (`raw`: `a`
    /// writes what `b` reads), and why when unordered.
    pub fn order(&mut self, a: u32, b: u32, raw: bool) -> (Order, String) {
        let (x, y) = (self.get(a).clone(), self.get(b).clone());
        let ok = (Order::Ordered, String::new());
        if x.key == y.key && x.launch == y.launch {
            return ok;
        }
        if x.key.0 == y.key.0 && x.launch != y.launch {
            return ok;
        }
        let covering = |p: &Access| reaches(p.scope, x.key, y.key);
        // RMWs execute in the L2's atomic units: atomic with each other
        // across the agent whatever their scope (which bounds only what
        // other memory they order); across ranks at system scope.
        let atomically = |p: &Access| reaches(p.scope.max(Level::Agent), x.key, y.key);
        if x.rmw && y.rmw && x.width == y.width && atomically(&x) && atomically(&y) {
            return ok;
        }
        let atomic_like = |p: &Access| (p.maybe_atomic || p.rmw) && covering(p);
        let both_atomic = atomic_like(&x) && atomic_like(&y);
        let same_wg = (x.key.0, x.key.1, x.launch) == (y.key.0, y.key.1, y.launch);
        let barrier = same_wg && ordered(x.done, y.epoch);
        if barrier {
            let seen = !raw
                || y.rmw
                || if y.scalar {
                    ordered(x.done, y.inv.1)
                } else {
                    !self.split_l0 || y.bypass_l0 || ordered(x.done, y.inv.0)
                };
            if seen {
                return ok;
            }
            if !both_atomic {
                return (Order::Definite, "a barrier lies between them, but the reader did not see past its cache after it (s_dcache_inv for a scalar load; in WGP mode global_inv of scope SE or wider, or a load of scope SE or wider)".into());
            }
        } else if self.hb && self.hb_before(a, y.key) {
            if raw && y.scalar && !y.sfresh {
                return (Order::Unverified, "ordered by an acquire, but the scalar load follows no s_dcache_inv after it (the scalar cache is not coherent)".into());
            }
            return ok;
        }
        if both_atomic {
            return (Order::Unverified, "both could be atomic accesses at scopes covering both waves (a plain load or store does not say; checks plain_accesses=\"data\" treats them as data)".into());
        }
        if self.hb {
            if same_wg && self.ds_count(x.key) > x.ds_at && y.ds_at > 0 {
                return (Order::Unverified, "no modelled edge, but both waves used LDS since, and synchronisation through LDS is not modelled".into());
            }
            return (
                Order::Definite,
                format!("no happens-before edge: {}", self.missing_edge(&x, &y)),
            );
        }
        // A hand-off from the earlier access needs a release after it: by
        // its own wave within the workgroup (a barrier could not hand it
        // on, it did not order it), by any wave of its workgroup otherwise.
        let quiet = if same_wg {
            self.wave_synced(x.key) == x.wsync_at
        } else {
            self.synced(x.key) == x.sync_at
        };
        if !x.rmw && !y.rmw && quiet {
            (Order::Definite, "no barrier after a completed access orders them, and no wave of the earlier side's workgroup issued an atomic, a cache write-back / invalidate or a scoped store since that could hand it on".into())
        } else {
            (Order::Unverified, "unordered by barriers; synchronisation by atomics may order them (happens-before mode would decide)".into())
        }
    }

    fn missing_edge(&mut self, x: &Access, y: &Access) -> String {
        let xi = self.hbs.ids.get(&(x.key, x.launch)).copied();
        let covered = xi
            .and_then(|i| self.hbs.covered.get(&i))
            .is_some_and(|l| l.iter().any(|c| c.covers(x.clock)));
        if !covered {
            return "the earlier wave made no release covering it (a scoped store or RMW of workgroup scope or wider after a wait retired it, and a cache write-back where the scope needs one)".into();
        }
        let yi = self.idx(y.key);
        if self.hbs.pending.get(&yi).is_some_and(|p| !p.is_empty()) {
            return "the later wave read a release but did not complete the acquire (a wait for that read, then a cache invalidate of a scope covering both waves)".into();
        }
        "no release covering it was acquired by the later wave at a scope covering both".into()
    }

    /// Access `id` touches bytes `offs` of buffer `buf` (`same(k)`: a write
    /// leaves byte `k` as it was, not reported against). Updates the
    /// shadow; the conflicts, at most one per earlier access.
    pub fn access(
        &mut self,
        id: u32,
        buf: usize,
        size: u64,
        offs: &[u64],
        same: impl Fn(usize) -> bool,
    ) -> Vec<Conflict> {
        let me = self.get(id).clone();
        let write = me.write;
        let mut orders: HashMap<(u32, bool), (Order, String)> = HashMap::default();
        let mut found: HashMap<u32, (Order, u64, String)> = HashMap::default();
        let mut moved: HashMap<(u32, u32), (u32, u32)> = HashMap::default();
        let mut page = self
            .shadow
            .remove(&buf)
            .unwrap_or_else(|| Paged::new(size, Implicit::Const(0)));
        for (k, &o) in offs.iter().enumerate() {
            let v = page.get(o);
            let (ws, rs) = ((v & LO) as u32, (v >> 32) as u32);
            let mut check = |s: &mut Self, other: u32, raw: bool, report: bool| -> Order {
                let r = orders
                    .entry((other, raw))
                    .or_insert_with(|| s.order(other, id, raw))
                    .clone();
                if report && r.0 != Order::Ordered {
                    let e = found.entry(other).or_insert((r.0, o, r.1.clone()));
                    if r.0 == Order::Definite {
                        e.0 = Order::Definite;
                    }
                }
                r.0
            };
            let writers = self.sets.list[ws as usize].clone();
            for &w in &writers {
                if w != id {
                    let equal = write && same(k);
                    if equal {
                        self.equal.entry(w).or_default().insert(id);
                    }
                    check(self, w, !write, !equal);
                }
            }
            if write {
                let readers = self.sets.list[rs as usize].clone();
                for &r in &readers {
                    if r != id {
                        check(self, r, false, true);
                    }
                }
            }
            let (nw, nr) = if let Some(&n) = moved.get(&(ws, rs)) {
                n
            } else {
                let n = if write {
                    let keep = |s: &Self, other: u32, raw: bool| {
                        other != id
                            && orders
                                .get(&(other, raw))
                                .is_none_or(|r| r.0 != Order::Ordered)
                            && s.get(other).key != me.key
                    };
                    let mut w2 = vec![id];
                    w2.extend(writers.iter().copied().filter(|&w| keep(self, w, false)));
                    let readers = self.sets.list[rs as usize].clone();
                    let r2: Vec<u32> = readers
                        .into_iter()
                        .filter(|&r| keep(self, r, false))
                        .collect();
                    (self.sets.intern(w2), self.sets.intern(r2))
                } else {
                    let readers = self.sets.list[rs as usize].clone();
                    let mut r2 = vec![id];
                    r2.extend(
                        readers
                            .into_iter()
                            .filter(|&r| r != id && self.get(r).key != me.key),
                    );
                    (ws, self.sets.intern(r2))
                };
                moved.insert((ws, rs), n);
                n
            };
            if (nw, nr) != (ws, rs) {
                self.sets.hold(nw);
                self.sets.hold(nr);
                self.sets.release(ws);
                self.sets.release(rs);
                page.set(o, u64::from(nw) | u64::from(nr) << 32);
            }
        }
        self.sets.sweep();
        self.shadow.insert(buf, page);
        if !write {
            // A read of a byte two writes gave the same value: if either one
            // happens before the read, it reads that value either way (the
            // later one repeating the earlier's bytes, or the earlier one, the
            // reader's own say, ordered before it while the repeat is not).
            for (other, f) in found.iter_mut() {
                let mut later: Vec<u32> = self
                    .equal
                    .get(other)
                    .map(|s| s.iter().copied().collect())
                    .unwrap_or_default();
                later.extend(
                    self.equal
                        .iter()
                        .filter(|(_, s)| s.contains(other))
                        .map(|(w0, _)| *w0),
                );
                let covered = later
                    .into_iter()
                    .any(|w2| w2 != id && self.order(w2, id, true).0 == Order::Ordered);
                if covered && f.0 == Order::Definite {
                    f.0 = Order::Unverified;
                    f.2 = "another write of the same value, ordered before the read, makes it read that value either way (an equal-value pair of writes, itself unordered)".into();
                }
            }
        }
        let mut out: Vec<Conflict> = found
            .into_iter()
            .map(|(other, (ord, off, why))| (other, id, ord, buf, off, why))
            .collect();
        out.sort_by_key(|c| (c.2 != Order::Definite, c.0));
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

    fn acc(r: &mut Races, key: WaveKey, epoch: i64, write: bool) -> u32 {
        let mut a = Access::new(key, 0, epoch, key.1 * 10 + key.2);
        a.write = write;
        a.clock = r.tick(key);
        a.sync_at = r.synced(key);
        a.wsync_at = r.wave_synced(key);
        r.begin(a)
    }

    #[test]
    fn sets_no_byte_holds_are_freed() {
        // 300 waves read one chunk: its reader set passes through 1 .. 300
        // readers; only the last stays.
        let mut r = Races::new(false, Level::System);
        for k in 0..300 {
            let x = acc(&mut r, (0, k, 0), 0, false);
            assert!(r.access(x, 0, 64, &[0, 1, 2, 3], |_| false).is_empty());
        }
        let live: Vec<usize> = r
            .sets
            .list
            .iter()
            .map(Vec::len)
            .filter(|&n| n > 0)
            .collect();
        assert_eq!(live, vec![300]);
        assert_eq!(r.sets.index.len(), 2);
        // A write after them still races with every reader.
        let w = acc(&mut r, (0, 999, 0), 0, true);
        assert_eq!(r.access(w, 0, 64, &[2], |_| false).len(), 300);
    }

    #[test]
    fn a_barrier_after_a_completed_write_orders_a_read_with_an_invalidate() {
        let mut r = Races::new(true, Level::System);
        let w = acc(&mut r, (0, 0, 0), 0, true);
        assert!(r.access(w, 0, 64, &[0, 1], |_| false).is_empty());
        r.done(w, 0);
        // Position 2 (after the barrier), no L0 invalidate: unordered.
        let x = acc(&mut r, (0, 0, 1), 2, false);
        let c = r.access(x, 0, 64, &[0], |_| false);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].2, Order::Definite);
        let y = {
            let mut a = Access::new((0, 0, 1), 0, 2, 1);
            a.inv = (2, -1);
            a.clock = r.tick((0, 0, 1));
            r.begin(a)
        };
        assert!(r.access(y, 0, 64, &[0], |_| false).is_empty());
        let mut cu = Races::new(false, Level::System);
        let w = acc(&mut cu, (0, 0, 0), 0, true);
        cu.access(w, 0, 64, &[0], |_| false);
        cu.done(w, 0);
        let x = acc(&mut cu, (0, 0, 1), 2, false);
        assert!(cu.access(x, 0, 64, &[0], |_| false).is_empty());
    }

    #[test]
    fn an_access_completed_after_its_waves_signal_is_not_before_the_barrier() {
        let mut r = Races::new(false, Level::System);
        let w = acc(&mut r, (0, 0, 0), 0, true);
        r.access(w, 0, 64, &[0], |_| false);
        r.done(w, 1);
        let x = acc(&mut r, (0, 0, 1), 2, false);
        assert_eq!(r.access(x, 0, 64, &[0], |_| false)[0].2, Order::Definite);
    }

    #[test]
    fn an_older_unordered_reader_is_kept_and_races_with_a_later_write() {
        // A R(x); B R(x); B W(x): A's read races with B's write.
        let mut r = Races::new(false, Level::System);
        let a = acc(&mut r, (0, 0, 0), 0, false);
        r.access(a, 0, 64, &[0], |_| false);
        let b = acc(&mut r, (0, 1, 0), 0, false);
        r.access(b, 0, 64, &[0], |_| false);
        let w = acc(&mut r, (0, 1, 0), 0, true);
        let c = r.access(w, 0, 64, &[0], |_| false);
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].0, c[0].2), (a, Order::Definite));
    }

    #[test]
    fn an_equal_value_write_keeps_the_earlier_writer_for_later_reads() {
        // A W(x,1); B W(x,1) (equal: not reported); B R(x): unordered with
        // A's write, but it reads 1 either way: undecided.
        let mut r = Races::new(false, Level::System);
        let a = acc(&mut r, (0, 0, 0), 0, true);
        r.access(a, 0, 64, &[0], |_| false);
        let b = acc(&mut r, (0, 1, 0), 0, true);
        assert!(r.access(b, 0, 64, &[0], |_| true).is_empty());
        let rd = acc(&mut r, (0, 1, 0), 0, false);
        let c = r.access(rd, 0, 64, &[0], |_| false);
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].0, c[0].2), (a, Order::Unverified));
        // A read by a third wave ordered after neither: definite.
        let rc = acc(&mut r, (0, 2, 0), 0, false);
        let c = r.access(rc, 0, 64, &[0], |_| false);
        assert!(c.iter().any(|x| x.0 == a && x.2 == Order::Definite));
    }

    #[test]
    fn a_read_after_its_own_write_repeated_unordered_by_another_is_not_definite() {
        // A W(x,1); B W(x,1) (equal); A R(x): unordered with B's write, but
        // A's own write, ordered before the read, gave the same value.
        let mut r = Races::new(false, Level::System);
        let a = acc(&mut r, (0, 0, 0), 0, true);
        r.access(a, 0, 64, &[0], |_| false);
        let b = acc(&mut r, (0, 1, 0), 0, true);
        assert!(r.access(b, 0, 64, &[0], |_| true).is_empty());
        let rd = acc(&mut r, (0, 0, 0), 0, false);
        let c = r.access(rd, 0, 64, &[0], |_| false);
        assert!(c.iter().all(|x| x.2 != Order::Definite), "{c:?}");
    }

    #[test]
    fn base_mode_is_not_definite_after_a_relay_by_another_wave_of_the_workgroup() {
        let mut r = Races::new(false, Level::System);
        let w = acc(&mut r, (0, 0, 0), 0, true);
        r.access(w, 0, 64, &[0], |_| false);
        // Wave 1 of the same workgroup releases (an atomic, say).
        r.sync_event((0, 0, 1));
        let x = acc(&mut r, (0, 1, 0), 0, false);
        assert_eq!(r.access(x, 0, 64, &[0], |_| false)[0].2, Order::Unverified);
    }

    fn hb_acc(r: &mut Races, key: WaveKey, write: bool, rmw: bool, scope: Level) -> u32 {
        let mut a = Access::new(key, r.launch_of(key.0), 0, key.1);
        a.write = write;
        a.rmw = rmw;
        a.scope = scope;
        a.clock = r.tick(key);
        r.begin(a)
    }

    /// x at byte 0 by `a`; `a` releases flag byte 8 (`release`); `b`
    /// acquires it at agent scope or wider and reads x: the order found.
    fn mp(r: &mut Races, a: WaveKey, b: WaveKey, wb: bool, s: Level) -> Order {
        let d = hb_acc(r, a, true, false, Level::Wave);
        r.access(d, 0, 64, &[0, 1, 2, 3], |_| false);
        r.done(d, 0);
        if wb {
            let w = hb_acc(r, a, false, false, Level::System);
            r.writeback(a, w, Level::System);
            r.done(w, 0);
        }
        let f = hb_acc(r, a, true, true, s);
        r.sync(f, 0, 64, &[8, 9, 10, 11], &[]);
        r.access(f, 0, 64, &[8, 9, 10, 11], |_| false);
        let g = hb_acc(r, b, true, true, s);
        r.sync(g, 0, 64, &[8, 9, 10, 11], &[]);
        r.access(g, 0, 64, &[8, 9, 10, 11], |_| false);
        r.done(g, 0);
        r.invalidate(b, Level::System);
        let x = hb_acc(r, b, false, false, Level::Wave);
        r.access(x, 0, 64, &[0, 1, 2, 3], |_| false)
            .first()
            .map_or(Order::Ordered, |c| c.2)
    }

    #[test]
    fn a_system_release_without_its_write_back_reaches_the_agent_only() {
        let (a, other_rank, same_rank) = ((0, 0, 0), (1, 0, 0), (0, 1, 0));
        let mut r = Races::new(false, Level::System).with_hb();
        assert_eq!(
            mp(&mut r, a, other_rank, false, Level::System),
            Order::Definite
        );
        let mut r = Races::new(false, Level::System).with_hb();
        assert_eq!(
            mp(&mut r, a, same_rank, false, Level::System),
            Order::Ordered
        );
        let mut r = Races::new(false, Level::System).with_hb();
        assert_eq!(
            mp(&mut r, a, other_rank, true, Level::System),
            Order::Ordered
        );
        // CDNA: an agent release needs its write-back too.
        let mut r = Races::new(false, Level::Agent).with_hb();
        assert_eq!(
            mp(&mut r, a, same_rank, false, Level::Agent),
            Order::Definite
        );
    }

    #[test]
    fn a_ranks_earlier_launch_happens_before_its_later_launchs_release() {
        let mut r = Races::new(false, Level::System).with_hb();
        let d = hb_acc(&mut r, (0, 0, 0), true, false, Level::Wave);
        r.access(d, 0, 64, &[0, 1, 2, 3], |_| false);
        r.done(d, 0);
        r.next_launch(0);
        // Launch 1 of rank 0 releases at system scope (written back);
        // rank 1 acquires and reads x.
        assert_eq!(mp_from_launch(&mut r), Order::Ordered);
    }

    #[test]
    fn an_ended_waves_launch_still_happens_before_the_next_and_its_clock_is_freed() {
        let mut r = Races::new(false, Level::System).with_hb();
        let d = hb_acc(&mut r, (0, 0, 0), true, false, Level::Wave);
        r.access(d, 0, 64, &[0, 1, 2, 3], |_| false);
        r.done(d, 0);
        r.wave_end((0, 0, 0));
        assert_eq!(r.hbs.vc[0], Clock::default());
        r.next_launch(0);
        assert_eq!(mp_from_launch(&mut r), Order::Ordered);
    }

    #[test]
    fn a_waves_clock_names_only_the_waves_it_synchronised_with() {
        // 1000 workgroups of 2 waves, each pair through a barrier: every
        // wave's clock has the other wave's component (its own is its
        // next clock), not one per earlier wave.
        let mut r = Races::new(false, Level::System).with_hb();
        for g in 0..1000 {
            let (a, b) = ((0, g, 0), (0, g, 1));
            for k in [a, b] {
                let x = hb_acc(&mut r, k, true, false, Level::Wave);
                r.done(x, 0);
            }
            r.barrier(&[(a, vec![]), (b, vec![])]);
            r.pass(a);
            r.pass(b);
        }
        let most = r.hbs.vc.iter().map(|c| c.0.len()).max().unwrap();
        assert_eq!(most, 1);
    }

    fn mp_from_launch(r: &mut Races) -> Order {
        let (a, b) = ((0, 0, 0), (1, 0, 0));
        let w = hb_acc(r, a, false, false, Level::System);
        r.writeback(a, w, Level::System);
        r.done(w, 0);
        let f = hb_acc(r, a, true, true, Level::System);
        r.sync(f, 0, 64, &[8, 9, 10, 11], &[]);
        r.access(f, 0, 64, &[8, 9, 10, 11], |_| false);
        let g = hb_acc(r, b, true, true, Level::System);
        r.sync(g, 0, 64, &[8, 9, 10, 11], &[]);
        r.access(g, 0, 64, &[8, 9, 10, 11], |_| false);
        r.done(g, 0);
        r.invalidate(b, Level::System);
        let x = hb_acc(r, b, false, false, Level::Wave);
        r.access(x, 0, 64, &[0, 1, 2, 3], |_| false)
            .first()
            .map_or(Order::Ordered, |c| c.2)
    }
}

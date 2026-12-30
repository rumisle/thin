//! How far waves have got with their memory instructions, and what each knows of the others.
//!
//! A memory instruction that a wave runs is an *access*, a number that grows within its wave. It is
//! in flight until the wave waits for its counters. A wave's [`Clock`] says which of its accesses
//! have landed and which are written back; what it *knows* is a clock of each other wave, which a
//! barrier or a flag gave it.

use super::known::{Clock, Known, View};
use crate::ir::Cell;
use crate::table::{Counter, Reach, Scopes, COUNTERS};

/// An access; 0 is none.
pub type Id = u32;
/// How many numbers a wave is given at once.
const CHUNK: usize = 16;

/// Registers, a bit each: scalars, VGPRs and AGPRs by their cells.
pub type Registers = [u64; 12];

/// The cells in it.
pub fn cells(all: &Registers) -> impl Iterator<Item = Cell> + '_ {
    let on = |cell: &usize| all[cell / 64] >> (cell % 64) & 1 == 1;
    (0..64 * all.len()).filter(on).map(|cell| cell as Cell)
}

fn meet(a: &Registers, b: &Registers) -> bool {
    a.iter().zip(b).fold(0, |all, (a, b)| all | a & b) != 0
}

/// What the checks ask of a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kind {
    /// The registers its instruction uses.
    pub uses: Registers,
    /// Those that memory writes for it.
    pub loads: Registers,
    /// Reads memory.
    pub load: bool,
    /// Writes memory.
    pub store: bool,
    /// Lands with the one before it.
    pub rides: bool,
    /// Goes through the scalar cache.
    pub scalar: bool,
    /// Writes its registers after older ones of its kind, or other halves of them.
    pub in_order: bool,
    /// May land before older ones on its counter.
    pub unordered: bool,
    /// The counters it is on, a bit each.
    pub counters: u8,
    /// The bytes each lane moves.
    pub bytes: u32,
    /// How far it reaches past the caches: no further than its wave if it names no scope.
    pub scope: Reach,
}

impl Kind {
    /// Whether it reads and writes a place at once.
    pub fn atomic(&self) -> bool {
        self.load && self.store
    }
}

/// An access that its wave has not waited for.
#[derive(Clone, Debug)]
struct Flight {
    id: Id,
    /// The counters it is still on.
    on: u8,
    /// A write-back: how far, and what the wave knew at its issue.
    back: Option<(Reach, Known)>,
}

#[derive(Debug, Default)]
struct Wave {
    /// Its workgroup's number in the launch, and its place there.
    number: u32,
    at: u32,
    rank: u32,
    /// The number of its workgroup's LDS among those in use.
    lds: u32,
    clock: Clock,
    view: View,
    /// What of it the cache is cleared of that is the wave's own, if there is one.
    own: Known,
    flights: Vec<Flight>,
    /// The registers they load.
    flying: Registers,
    /// The next number it gives, and the end of those it was given.
    next: Id,
    end: Id,
    /// Its clock and what it knew, from this store of its on that others may learn from.
    moments: Vec<(Id, Clock, View)>,
    /// What it learns when these loads land.
    hears: Vec<(Id, View)>,
}

/// The waves that may talk to each other, and all their accesses.
#[derive(Debug)]
pub struct Waves<'a> {
    kinds: &'a [Kind],
    /// What the target's caches and scopes are.
    pub scopes: Scopes,
    counters: &'a [Counter],
    /// Those that entered, then some to use again.
    waves: Vec<Wave>,
    entered: usize,
    /// The step of each access, and the wave of each chunk of them.
    steps: Vec<u32>,
    owners: Vec<u32>,
    /// By workgroup, what those that signalled know, and what the last barrier gave.
    barriers: Vec<[View; 2]>,
    /// By rank, what waves that enter know: its launches that ended.
    ranks: Vec<Known>,
}

impl<'a> Waves<'a> {
    /// None yet, of code whose steps are of these `kinds`.
    pub fn new(kinds: &'a [Kind], scopes: Scopes, counters: &'a [Counter]) -> Waves<'a> {
        Waves {
            kinds,
            scopes,
            counters,
            waves: Vec::new(),
            entered: 0,
            // (Access 0 is nobody's.)
            steps: vec![u32::MAX; CHUNK],
            owners: vec![u32::MAX],
            barriers: Vec::new(),
            ranks: Vec::new(),
        }
    }

    /// Forgets them.
    pub fn clear(&mut self) {
        self.entered = 0;
        self.steps.truncate(CHUNK);
        self.owners.truncate(1);
        self.barriers.clear();
    }

    /// Workgroup `number` of `rank`'s launch enters: the first of its waves.
    pub fn enter(&mut self, rank: u32, number: u32, waves: usize, lds: u32) -> u32 {
        let ranks = self.ranks.len().max(rank as usize + 1);
        self.ranks.resize(ranks, Known::default());
        let known = &self.ranks[rank as usize];
        let view = View::new(self.barriers.len() as u32, known);
        let gathers = View::new(view.group, &Known::default());
        self.barriers.push([gathers.clone(), gathers]);
        let first = self.entered;
        self.entered += waves;
        if self.waves.len() < self.entered {
            self.waves.resize_with(self.entered, Wave::default);
        }
        for (at, w) in (0..).zip(&mut self.waves[first..self.entered]) {
            let mut old = std::mem::take(w);
            old.flights.clear();
            old.moments.clear();
            old.hears.clear();
            *w = Wave {
                number,
                at,
                rank,
                lds,
                view: view.clone(),
                own: known.clone(),
                flights: old.flights,
                moments: old.moments,
                hears: old.hears,
                ..Wave::default()
            };
        }
        first as u32
    }

    /// `wave` ends. Only what its stores told stays.
    pub fn end(&mut self, wave: u32) {
        self.land(wave, &[0; COUNTERS]);
        let nobody = Known::default();
        let w = &mut self.waves[wave as usize];
        // (A rank's next launch knows what its waves learned of others.)
        let knows = [&nobody, &w.view.knows][usize::from(self.ranks.len() > 1)];
        let view = View {
            knows: knows.clone(),
            ..View::new(w.view.group, &nobody)
        };
        (w.view, w.own) = (view, nobody);
    }

    /// A launch of `rank` ended: its next one starts after all that was done, with empty caches.
    pub fn ended(&mut self, rank: u32) {
        let mut known = Known::default();
        for (n, w) in (0..).zip(&self.waves[..self.entered]) {
            if w.rank == rank {
                known.join(&w.view.knows);
                known.join(&Known::of(n, Clock::all_below(w.next)));
            }
        }
        self.ranks[rank as usize] = known;
    }

    /// `wave` issues the memory instruction of `step`.
    pub fn issue(&mut self, wave: u32, step: usize) -> Id {
        let kind = &self.kinds[step];
        // One whose counter is full waits.
        for (c, counter) in self.counters.iter().enumerate() {
            let flights = self.waves[wave as usize].flights.len();
            if !kind.rides && kind.counters >> c & 1 == 1 && flights >= counter.max as usize {
                let mut most = [u8::MAX; COUNTERS];
                most[c] = counter.max as u8 - 1;
                self.land(wave, &most);
            }
        }
        let w = &mut self.waves[wave as usize];
        if w.next == w.end {
            w.next = (self.owners.len() * CHUNK) as Id;
            w.end = w.next + CHUNK as Id;
            self.owners.push(wave);
            self.steps.resize(w.end as usize, u32::MAX);
        }
        let id = w.next;
        w.next += 1;
        self.steps[id as usize] = step as u32;
        let tells = kind.atomic() || kind.store && kind.scope >= Reach::Group;
        let same = |m: &(Id, Clock, View)| m.1 == w.clock && m.2.is(&w.view);
        if tells && !w.moments.last().is_some_and(same) {
            w.moments.push((id, w.clock, w.view.clone()));
        }
        if !kind.rides {
            w.flights.push(Flight {
                id,
                on: kind.counters,
                back: None,
            });
        }
        let loads = w.flying.iter_mut().zip(kind.loads);
        loads.for_each(|(all, more)| *all |= more);
        id
    }

    /// The step whose load into a register that step `step` of `wave` uses has not landed.
    pub fn in_flight(&self, wave: u32, step: usize) -> Option<u32> {
        let (w, kind) = (&self.waves[wave as usize], &self.kinds[step]);
        if w.flights.is_empty() || !meet(&w.flying, &kind.uses) && !meet(&w.flying, &kind.loads) {
            return None;
        }
        let early = |old: &u32| {
            let old = &self.kinds[*old as usize];
            let after = kind.in_order && old.in_order && old.counters == kind.counters;
            meet(&old.loads, &kind.uses) || !after && meet(&old.loads, &kind.loads)
        };
        let mut steps = w.flights.iter().map(|f| self.steps[f.id as usize]);
        steps.find(early)
    }

    /// `wave` waits until at most `most` are in flight, by counter.
    pub fn land(&mut self, wave: u32, most: &[u8; COUNTERS]) {
        let (kinds, steps) = (self.kinds, &self.steps);
        let kind = |f: &Flight| &kinds[steps[f.id as usize] as usize];
        let w = &mut self.waves[wave as usize];
        for (c, most) in most.iter().enumerate() {
            let flights = || w.flights.iter().filter(|f| f.on >> c & 1 == 1);
            let mut over = flights().count().saturating_sub(usize::from(*most));
            for f in w.flights.iter_mut().filter(|f| f.on >> c & 1 == 1) {
                if over > 0 && (*most == 0 || !kind(f).unordered) {
                    f.on &= !(1 << c);
                    over -= 1;
                }
            }
            let first = w.flights.iter().find(|f| f.on >> c & 1 == 1);
            w.clock.landed[c] = first.map_or(w.next, |f| f.id);
        }
        for f in w.flights.iter().filter(|f| f.on == 0) {
            if let Some((reach, knew)) = &f.back {
                // Of the others, those that share the cache which is written back.
                w.clock.write_back(*reach, f.id);
                let back = |_, mut clock: Clock| {
                    let landed = clock.landed.into_iter().max();
                    clock.write_back(*reach, landed.expect("a counter"));
                    clock
                };
                w.view.knows.join(&knew.map(back));
            }
        }
        w.flights.retain(|f| f.on != 0);
        w.flying = Registers::default();
        for f in &w.flights {
            let loads = w.flying.iter_mut().zip(kind(f).loads);
            loads.for_each(|(all, more)| *all |= more);
        }
        let flights = &w.flights;
        w.hears.retain(|(load, told)| {
            let flies = flights.iter().any(|f| f.id == *load);
            if !flies {
                w.view.join(told);
            }
            flies
        });
    }

    /// `wave` learns this when its access `id` lands.
    pub fn hears(&mut self, id: Id, told: View) {
        let wave = self.owner(id) as usize;
        self.waves[wave].hears.push((id, told));
    }

    /// What the wave of store `id` knew then, and that it stored it.
    pub fn told(&self, id: Id) -> View {
        let owner = self.owner(id);
        let moments = &self.waves[owner as usize].moments;
        let k = moments.partition_point(|m| m.0 <= id) - 1;
        let (_, clock, mut view) = moments[k].clone();
        view.knows
            .join(&Known::of(owner, Clock { flag: id, ..clock }));
        view
    }

    /// Whether a store of the wave of `id` told that it landed.
    #[inline]
    pub fn is_told(&self, id: Id) -> bool {
        let last = self.waves[self.owner(id) as usize].moments.last();
        last.is_some_and(|(store, clock, _)| *store > id && clock.has(id, self.kind(id).counters))
    }

    /// Clears the caches between `wave` and those within `reach`, its scalar cache or the others, of
    /// what it knows landed.
    pub fn invalidate(&mut self, wave: u32, scalar: bool, reach: Reach) {
        let w = &self.waves[wave as usize];
        let mut knows = w.view.knows.clone();
        knows.join(&Known::of(wave, w.clock));
        let within = |reach| {
            knows.map(|other, clock| match self.apart(other, wave) <= reach {
                true => clock,
                false => Clock::default(),
            })
        };
        let [group, all] = [Reach::Group, reach].map(within);
        let w = &mut self.waves[wave as usize];
        let clean = &mut w.view.clean[usize::from(scalar)];
        clean.join(&all);
        if !scalar {
            w.own.join(&group);
            w.own.join(clean);
        }
    }

    /// `wave` writes the stores before the access that it just issued back.
    pub fn write_back(&mut self, wave: u32, reach: Reach) {
        let w = &mut self.waves[wave as usize];
        let last = w.flights.last_mut().expect("it was just issued");
        last.back = Some((reach, w.view.knows.clone()));
    }

    /// `wave` signals its workgroup's barrier.
    pub fn signal(&mut self, wave: u32) {
        let w = &self.waves[wave as usize];
        let [gathered, _] = &mut self.barriers[w.view.group as usize];
        gathered.join(&w.view);
        gathered.knows.join(&Known::of(wave, w.clock));
    }

    /// The waves of the workgroup of `wave` have all signalled.
    pub fn complete(&mut self, wave: u32) {
        let group = self.waves[wave as usize].view.group;
        let [gathered, given] = &mut self.barriers[group as usize];
        let next = View::new(group, &Known::default());
        *given = std::mem::replace(gathered, next);
    }

    /// `wave` passes the barrier that was completed last.
    pub fn pass(&mut self, wave: u32) {
        let w = &mut self.waves[wave as usize];
        w.view.join(&self.barriers[w.view.group as usize][1]);
    }

    /// What an access does.
    #[inline]
    pub fn kind(&self, id: Id) -> &'a Kind {
        &self.kinds[self.steps[id as usize] as usize]
    }

    /// The wave of an access.
    #[inline]
    pub fn owner(&self, id: Id) -> u32 {
        self.owners[id as usize / CHUNK]
    }

    /// The step of an access, its workgroup's number and its wave's there.
    pub fn who(&self, id: Id) -> [u32; 3] {
        let w = &self.waves[self.owner(id) as usize];
        [self.steps[id as usize], w.number, w.at]
    }

    /// Which of the LDS in use an access's wave has.
    pub fn lds(&self, id: Id) -> u32 {
        self.waves[self.owner(id) as usize].lds
    }

    /// How far apart two waves are.
    #[inline]
    pub fn apart(&self, a: u32, b: u32) -> Reach {
        let (x, y) = (&self.waves[a as usize], &self.waves[b as usize]);
        if a == b {
            Reach::Wave
        } else if x.rank != y.rank {
            Reach::System
        } else if x.view.group != y.view.group {
            Reach::Agent
        } else {
            Reach::Group
        }
    }

    /// A number for the cache that `id` goes through, from 1 up; the scalar caches are the last.
    #[inline]
    pub fn cache(&self, id: Id) -> u32 {
        if self.kind(id).scalar {
            return u32::MAX;
        }
        let wave = self.owner(id);
        match self.scopes.near {
            Reach::Wave => wave + 1,
            _ => self.waves[wave as usize].view.group + 1,
        }
    }

    /// Whether `known` has it that `a` landed and got as far as a wave so far `apart` from its own.
    #[inline]
    fn covers(&self, known: &Known, a: Id, apart: Reach) -> bool {
        let (kind, clock) = (self.kind(a), known.get(self.owner(a)));
        let through = self.scopes.through && !kind.load && kind.scope >= apart;
        let far = kind.store && apart > self.scopes.shared && !through;
        clock.is_some_and(|clock| {
            let back = !far || a < clock.written[usize::from(apart == Reach::System)];
            back && clock.has(a, kind.counters) || a == clock.flag
        })
    }

    /// Whether the wave of `id` knows that `a`, of whichever wave, landed.
    #[inline]
    pub fn knows(&self, id: Id, a: Id) -> bool {
        let w = &self.waves[self.owner(id) as usize];
        match self.apart(self.owner(a), self.owner(id)) {
            Reach::Wave => w.clock.has(a, self.kind(a).counters),
            apart => self.covers(&w.view.knows, a, apart),
        }
    }

    /// Whether `a` is ordered before `id`. A wave's own accesses reach a place in their order, but in
    /// LDS those that are counted elsewhere, and everywhere a scalar store.
    #[inline]
    pub fn before(&self, a: Id, id: Id, lds: bool) -> bool {
        let [first, then] = [a, id].map(|a| self.kind(a));
        let loose = [first, then].iter().any(|k| k.scalar && k.store);
        let alike = first.counters & then.counters != 0;
        self.owner(a) == self.owner(id) && !loose && (!lds || alike) || self.knows(id, a)
    }

    /// Whether whoever comes after `id` comes after `a` too, an access of its kind.
    #[inline]
    pub fn hides(&self, id: Id, a: Id) -> bool {
        let [first, then] = [a, id].map(|a| self.kind(a));
        let alike = first.counters == then.counters && !first.unordered;
        let follows = self.owner(a) == self.owner(id) && alike || self.knows(id, a);
        follows && first.store == then.store
    }

    /// Whether load `id` sees store `a` if that is ordered before it: the caches on its way were
    /// cleared since.
    #[inline]
    pub fn sees(&self, id: Id, a: Id, lds: bool) -> bool {
        let (kind, w) = (self.kind(id), &self.waves[self.owner(id) as usize]);
        let apart = self.apart(self.owner(a), self.owner(id));
        let near = self.scopes.near.max(kind.scope);
        let clean = match kind.scalar {
            true if apart == Reach::Wave && self.kind(a).scalar => return true,
            true => &w.view.clean[1],
            false if lds || apart <= near => return true,
            // (What reaches past the wave's own cache has the shared ones to ask.)
            false if near >= Reach::Group => &w.view.clean[0],
            false => &w.own,
        };
        self.covers(clean, a, apart)
    }
}

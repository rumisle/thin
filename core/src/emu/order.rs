//! What is ordered before what: every race and missing wait among waves that may talk to each other.
//!
//! A memory instruction that a wave runs is an *access*, a number that grows within its wave. A
//! wave's [`Clock`] says which of its accesses have landed, and which stores are written back past
//! which caches: those below a number, by counter and by scope. What a wave *knows* is a clock of
//! each other wave: a barrier hands it on, and so does a flag that one wave stores and another
//! reads. An access is ordered before another if the other's wave knows that it landed.
//!
//! A place in memory remembers the last access that changed it, and those that read it since. A
//! store that changes nothing counts as a read, and is checked against nothing: who sees memory
//! cannot tell whether it was there.

use std::collections::HashMap;
use std::rc::Rc;

use super::program::COUNTERS;
use crate::table::{Counter, Reach, Scopes};

/// An access; 0 is none.
pub type Id = u32;
/// The bit of a number that is no access but a set of them.
const SET: Id = 1 << 31;
/// How many numbers a wave is given at once.
const CHUNK: usize = 16;

/// What the checks ask of a memory instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kind {
    /// Reads memory.
    pub load: bool,
    /// Writes memory.
    pub store: bool,
    /// Goes through the scalar cache.
    pub scalar: bool,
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
    fn atomic(self) -> bool {
        self.load && self.store
    }
}

/// How far a wave has got.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Clock {
    /// By counter: its accesses below this one have landed.
    landed: [Id; COUNTERS],
    /// Its stores below this one are written back, as far as the agent and as far as the system.
    written: [Id; 2],
    /// The store of its that another wave learned this by.
    flag: Id,
}

impl Clock {
    fn join(&mut self, other: &Clock) {
        let most = |a: &mut Id, b: Id| *a = (*a).max(b);
        (0..COUNTERS).for_each(|c| most(&mut self.landed[c], other.landed[c]));
        (0..2).for_each(|n| most(&mut self.written[n], other.written[n]));
        most(&mut self.flag, other.flag);
    }
}

/// Clocks of waves, in the order of the waves.
type Known = Rc<Vec<(u32, Clock)>>;

/// Adds to `into` what `from` has of the waves that `which` holds for.
fn join(into: &mut Known, from: &Known, which: impl Fn(u32) -> bool) {
    if Rc::ptr_eq(into, from) {
        return;
    }
    let mut new = Vec::with_capacity(into.len() + from.len());
    let mut mine = into.iter().copied().peekable();
    for &(wave, mut clock) in from.iter().filter(|x| which(x.0)) {
        new.extend(std::iter::from_fn(|| mine.next_if(|x| x.0 < wave)));
        if let Some(x) = mine.next_if(|x| x.0 == wave) {
            clock.join(&x.1);
        }
        new.push((wave, clock));
    }
    new.extend(mine);
    *into = Rc::new(new);
}

/// Registers, a bit each: scalars, VGPRs and AGPRs by their cells.
pub type Registers = [u64; 12];

/// A memory instruction not yet waited for.
#[derive(Clone, Debug)]
struct Flight {
    id: Id,
    /// The counters it is still on.
    on: u8,
    lands: Registers,
    /// A write-back: how far, and what the wave knew at its issue.
    back: Option<(Reach, Known)>,
}

/// A wave's side of the model.
#[derive(Debug, Default)]
struct Wave {
    group: u32,
    rank: u32,
    clock: Clock,
    /// What it knows of others, and what of it its vector and its scalar loads see.
    knows: Known,
    sees: [Known; 2],
    flights: Vec<Flight>,
    /// The registers its flights load.
    flying: Registers,
    /// The next number it gives, and the end of those it was given.
    next: Id,
    end: Id,
    /// Its clock and what it knew, from this store of its on.
    moments: Vec<(Id, Clock, Known)>,
    /// The flags its loads found: the load, the place, and the store.
    flags: Vec<(Id, Place, Id)>,
}

/// A byte: which memory, 0 for the LDS and then the launch's arrays, and where in it.
pub type Place = (u32, u64);

/// Two accesses that nothing orders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Race {
    /// The lane that found it.
    pub lane: u32,
    /// Where.
    pub place: Place,
    /// The step and the wave of the earlier access.
    pub other: (u32, u32),
    /// Whether the earlier one is ordered, but a cache of this wave may still hold what was
    /// before it.
    pub stale: bool,
}

/// Where the lanes of an access go in one memory.
#[derive(Clone, Copy, Debug)]
pub struct Lanes<'a> {
    /// Which memory, as in a [`Place`].
    pub ground: u32,
    /// Each lane's byte, but for `plus`.
    pub at: &'a [usize],
    /// What to add to each.
    pub plus: usize,
    /// How many bytes, 4 at most but for an atomic.
    pub bytes: usize,
    /// The lanes.
    pub on: u64,
    /// Those whose store changed something.
    pub changed: u64,
}

/// What two accesses to one place are to each other when nothing orders them.
enum Meeting {
    /// A race.
    Race,
    /// Both atomic; and whether the later one learns what the earlier one's wave knew.
    Atomic(bool),
}

/// The accesses and the waves.
#[derive(Debug)]
struct Book<'a> {
    kinds: &'a [Kind],
    scopes: Scopes,
    counters: &'a [Counter],
    waves: Vec<Wave>,
    /// The step of each access, and the wave of each chunk of them.
    steps: Vec<u32>,
    owners: Vec<u32>,
    /// Sets of accesses: the rest and the latest; and the number of each.
    sets: Vec<[Id; 2]>,
    numbers: HashMap<[Id; 2], Id>,
    /// The flag an atomic replaced, by its place.
    replaced: HashMap<(Place, Id), Id>,
    /// By workgroup, what those that signalled know, and what the last barrier gave.
    barriers: Vec<[Known; 2]>,
}

impl Book<'_> {
    fn kind(&self, id: Id) -> Kind {
        self.kinds[self.steps[id as usize] as usize]
    }

    fn owner(&self, id: Id) -> u32 {
        self.owners[id as usize / CHUNK]
    }

    /// How far apart two waves are.
    fn apart(&self, a: u32, b: u32) -> Reach {
        let (x, y) = (&self.waves[a as usize], &self.waves[b as usize]);
        if a == b {
            Reach::Wave
        } else if x.rank != y.rank {
            Reach::System
        } else if x.group != y.group {
            Reach::Agent
        } else {
            Reach::Group
        }
    }

    /// The accesses of a set, the latest first.
    fn members(&self, mut set: Id) -> impl Iterator<Item = Id> + '_ {
        std::iter::from_fn(move || {
            let [rest, id] = match set {
                0 => return None,
                _ if set & SET != 0 => self.sets[(set & !SET) as usize],
                _ => [0, set],
            };
            set = rest;
            Some(id)
        })
    }

    fn set(&mut self, rest: Id, id: Id) -> Id {
        if rest == 0 {
            return id;
        }
        let sets = &mut self.sets;
        *self.numbers.entry([rest, id]).or_insert_with(|| {
            sets.push([rest, id]);
            SET | (sets.len() - 1) as Id
        })
    }

    /// Whether `known` has it that `a`, of a wave so far `apart`, landed and got that far.
    fn covers(&self, known: &Known, a: Id, apart: Reach) -> bool {
        let wave = self.owner(a);
        let Ok(k) = known.binary_search_by_key(&wave, |x| x.0) else {
            return false;
        };
        let (clock, kind) = (&known[k].1, self.kind(a));
        let landed = (0..COUNTERS).all(|c| kind.counters >> c & 1 == 0 || a < clock.landed[c]);
        let level = usize::from(apart == Reach::System);
        let back = !kind.store || apart <= self.scopes.shared || a < clock.written[level];
        landed && back || a == clock.flag
    }

    fn meet(&self, ground: u32, a: Id, b: Id, apart: Reach) -> Meeting {
        let (a, b) = (self.kind(a), self.kind(b));
        let (atomics, alike) = (a.atomic() && b.atomic(), a.bytes == b.bytes);
        let far = |k: Kind| k.bytes <= 8 && k.scope >= apart;
        match ground {
            // (There are no scopes on the LDS: what meets an atomic is taken for one.)
            0 if a.atomic() || b.atomic() => Meeting::Atomic(alike),
            0 => Meeting::Race,
            _ if apart == Reach::Wave => Meeting::Race,
            _ if far(a) && far(b) => Meeting::Atomic(alike),
            _ if atomics && alike && apart <= Reach::Agent => Meeting::Atomic(false),
            _ => Meeting::Race,
        }
    }

    /// Whether load `id` may read what `store` left, `readers` having read it since; the flag it
    /// found if it is one.
    fn reads(&self, place: Place, id: Id, store: Id, readers: Id) -> Result<Option<Id>, bool> {
        let (me, kind) = (self.owner(id), self.kind(id));
        let wave = &self.waves[me as usize];
        let apart = self.apart(self.owner(store), me);
        let sees = match kind.scalar {
            true => &wave.sees[1],
            false if place.0 == 0 || apart <= self.scopes.near.max(kind.scope) => &wave.knows,
            false => &wave.sees[0],
        };
        if apart == Reach::Wave && !kind.scalar || self.covers(sees, store, apart) {
            return Ok(None);
        }
        if let Meeting::Atomic(flag) = self.meet(place.0, store, id, apart) {
            return Ok(Some(store).filter(|_| flag));
        }
        // It stored the same value itself.
        let mine = |a: Id| self.owner(a) == me && self.kind(a).store;
        if self.members(readers).any(mine) {
            return Ok(None);
        }
        Err(apart == Reach::Wave || self.covers(&wave.knows, store, apart))
    }

    /// Whether store `id` may come after `a`; whether it takes a flag's place.
    fn follows(&self, place: Place, id: Id, a: Id) -> Result<bool, ()> {
        let me = self.owner(id);
        let apart = self.apart(self.owner(a), me);
        if apart == Reach::Wave || self.covers(&self.waves[me as usize].knows, a, apart) {
            return Ok(false);
        }
        match self.meet(place.0, a, id, apart) {
            Meeting::Atomic(flag) => Ok(flag),
            Meeting::Race => Err(()),
        }
    }

    /// `readers` and `id`, without those that a later store follows if it follows `id`.
    fn reader(&mut self, readers: Id, id: Id) -> Id {
        let (me, kind) = (self.owner(id), self.kind(id));
        let knows = &self.waves[me as usize].knows;
        let gone = |a: &Id| {
            let (owner, before) = (self.owner(*a), self.kind(*a));
            let first = match owner == me {
                true => before.counters == kind.counters && !before.unordered,
                false => self.covers(knows, *a, self.apart(owner, me)),
            };
            first && before.store == kind.store
        };
        let mut left: Vec<Id> = self.members(readers).filter(|a| !gone(a)).collect();
        left.insert(0, id);
        left.iter().rev().fold(0, |set, a| self.set(set, *a))
    }

    /// Lets `wave` know what the wave of the flag `store` at `place` knew then, and of those
    /// before it that atomics handed on.
    fn learn(&mut self, wave: u32, place: Place, mut store: Id) {
        loop {
            let owner = self.owner(store);
            let from = &self.waves[owner as usize];
            let k = from.moments.partition_point(|m| m.0 <= store) - 1;
            let (_, mut clock, knew) = from.moments[k].clone();
            clock.flag = store;
            let to = &mut self.waves[wave as usize].knows;
            join(to, &knew, |w| w != wave);
            join(to, &Rc::new(vec![(owner, clock)]), |w| w != wave);
            match self.replaced.get(&(place, store)) {
                Some(before) => store = *before,
                None => break,
            }
        }
    }
}

/// How many bytes a page of memory has.
pub const PAGE: usize = 4096;

/// A page's places.
#[derive(Debug, Default)]
struct Page {
    ground: u32,
    page: u32,
    /// A place has `1 << shift` bytes: 4, or fewer once a smaller access came.
    shift: u32,
    /// The last access that changed it, and the set of those that read it since.
    places: Vec<[Id; 2]>,
    /// The places in use are among these.
    used: [usize; 2],
}

impl Page {
    /// Splits the places until none is larger than `1 << shift` bytes.
    fn split(&mut self, shift: u32) {
        while self.shift > shift {
            self.places = self.places.iter().flat_map(|p| [*p; 2]).collect();
            self.used = self.used.map(|x| 2 * x);
            self.shift -= 1;
        }
    }
}

/// What is remembered of memory, where it was touched.
#[derive(Debug, Default)]
struct Pages {
    /// By memory and page, its place in `pages`, from 1 up.
    tables: Vec<Vec<u32>>,
    /// Those in use, then some to use again.
    pages: Vec<Page>,
    used: usize,
    /// Places read before a store of the same workgroup changed them: their bytes and the step.
    early: Vec<(Place, usize, u32)>,
}

impl Pages {
    /// The place in `pages` of a page of a memory.
    fn find(&mut self, ground: u32, page: usize) -> usize {
        let table = &mut self.tables[ground as usize];
        if table.len() <= page {
            table.resize(page + 1, 0);
        }
        if table[page] == 0 {
            if self.used == self.pages.len() {
                self.pages.push(Page::default());
            }
            let new = &mut self.pages[self.used];
            if new.shift != 2 {
                new.shift = 2;
                new.places = vec![[0; 2]; PAGE / 4];
            }
            (new.ground, new.page) = (ground, page as u32);
            new.used = [usize::MAX, 0];
            self.used += 1;
            table[page] = self.used as u32;
        }
        table[page] as usize - 1
    }
}

/// The model of a workgroup's waves, or of all that may talk to each other.
#[derive(Debug)]
pub struct Order<'a> {
    book: Book<'a>,
    pages: Pages,
    /// How often memory was changed.
    pub news: u64,
}

impl<'a> Order<'a> {
    /// One for code whose steps are of these `kinds`, on `arrays` arrays.
    pub fn new(
        kinds: &'a [Kind],
        scopes: Scopes,
        counters: &'a [Counter],
        arrays: usize,
    ) -> Order<'a> {
        let mut order = Order {
            book: Book {
                kinds,
                scopes,
                counters,
                waves: Vec::new(),
                steps: Vec::new(),
                owners: Vec::new(),
                sets: Vec::new(),
                numbers: HashMap::new(),
                replaced: HashMap::new(),
                barriers: Vec::new(),
            },
            pages: Pages {
                tables: vec![Vec::new(); arrays + 1],
                ..Pages::default()
            },
            news: 0,
        };
        order.clear();
        order
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        let b = &mut self.book;
        b.waves.clear();
        b.steps.clear();
        b.steps.resize(CHUNK, u32::MAX);
        b.owners.clear();
        b.owners.push(u32::MAX);
        b.sets.clear();
        b.numbers.clear();
        b.replaced.clear();
        b.barriers.clear();
        let Pages {
            tables,
            pages,
            used,
            early,
        } = &mut self.pages;
        early.clear();
        for page in &mut pages[..*used] {
            tables[page.ground as usize][page.page as usize] = 0;
            let [from, to] = page.used;
            page.places[from..to].fill([0; 2]);
        }
        *used = 0;
    }

    /// A workgroup of `rank` enters: the number of the first of its waves.
    pub fn enter(&mut self, rank: u32, waves: usize) -> u32 {
        let group = self.book.barriers.len() as u32;
        let first = self.book.waves.len();
        self.book.barriers.push(Default::default());
        self.book.waves.resize_with(first + waves, || Wave {
            group,
            rank,
            ..Wave::default()
        });
        first as u32
    }

    /// `wave` issues the memory instruction of `step`, which loads the registers `lands`.
    pub fn issue(&mut self, wave: u32, step: usize, lands: Registers) -> Id {
        let kind = self.book.kinds[step];
        // One whose counter is full waits.
        for (c, counter) in self.book.counters.iter().enumerate() {
            let flights = &self.book.waves[wave as usize].flights;
            if kind.counters >> c & 1 == 1 && flights.len() >= counter.max as usize {
                let mut most = [u8::MAX; COUNTERS];
                most[c] = counter.max as u8 - 1;
                self.land(wave, &most);
            }
        }
        let book = &mut self.book;
        let w = &mut book.waves[wave as usize];
        if w.next == w.end {
            w.next = (book.owners.len() * CHUNK) as Id;
            w.end = w.next + CHUNK as Id;
            book.owners.push(wave);
            book.steps.resize(w.end as usize, u32::MAX);
        }
        let id = w.next;
        w.next += 1;
        book.steps[id as usize] = step as u32;
        let same = |m: &(Id, Clock, Known)| m.1 == w.clock && Rc::ptr_eq(&m.2, &w.knows);
        if kind.store && !w.moments.last().is_some_and(same) {
            w.moments.push((id, w.clock, w.knows.clone()));
        }
        w.flying
            .iter_mut()
            .zip(lands)
            .for_each(|(all, new)| *all |= new);
        w.flights.push(Flight {
            id,
            on: kind.counters,
            lands,
            back: None,
        });
        id
    }

    /// The step whose load into one of `registers` has not landed.
    pub fn in_flight(&self, wave: u32, registers: &Registers) -> Option<u32> {
        let meet = |a: &Registers| a.iter().zip(registers).any(|(a, b)| a & b != 0);
        let w = &self.book.waves[wave as usize];
        if w.flights.is_empty() || !meet(&w.flying) {
            return None;
        }
        let flight = w.flights.iter().find(|f| meet(&f.lands))?;
        Some(self.book.steps[flight.id as usize])
    }

    /// Waits until at most `most` are in flight, by counter.
    pub fn land(&mut self, wave: u32, most: &[u8; COUNTERS]) {
        let book = &mut self.book;
        let w = &mut book.waves[wave as usize];
        for (c, most) in most.iter().enumerate() {
            let on = w.flights.iter().filter(|f| f.on >> c & 1 == 1).count();
            let mut over = on.saturating_sub(usize::from(*most));
            for f in w.flights.iter_mut().filter(|f| f.on >> c & 1 == 1) {
                let kind = book.kinds[book.steps[f.id as usize] as usize];
                if over > 0 && (*most == 0 || !kind.unordered) {
                    f.on &= !(1 << c);
                    over -= 1;
                }
            }
        }
        w.flying = Registers::default();
        let mut backs = Vec::new();
        w.flights.retain_mut(|f| {
            if f.on == 0 {
                backs.extend(f.back.take().map(|back| (f.id, back)));
                return false;
            }
            w.flying
                .iter_mut()
                .zip(f.lands)
                .for_each(|(all, new)| *all |= new);
            true
        });
        for (c, landed) in w.clock.landed.iter_mut().enumerate() {
            let first = w.flights.iter().find(|f| f.on >> c & 1 == 1);
            *landed = first.map_or(w.next, |f| f.id);
        }
        for (id, (reach, knew)) in backs {
            // Of the others, those that share the cache which is written back.
            let levels = 0..=usize::from(reach == Reach::System);
            levels.clone().for_each(|n| w.clock.written[n] = id);
            let mut all = (*knew).clone();
            for (_, clock) in &mut all {
                let landed = clock.landed.into_iter().max().expect("a counter");
                levels.clone().for_each(|n| clock.written[n] = landed);
            }
            join(&mut w.knows, &Rc::new(all), |_| true);
        }
        let flying: Vec<Id> = w.flights.iter().map(|f| f.id).collect();
        let (left, found) = w.flags.drain(..).partition(|f| flying.contains(&f.0));
        w.flags = left;
        let found: Vec<(Id, Place, Id)> = found;
        for (_, place, store) in found {
            book.learn(wave, place, store);
        }
    }

    /// What `wave` knows of the waves within `reach`, its loads now see: its scalar loads or the
    /// others.
    pub fn invalidate(&mut self, wave: u32, scalar: bool, reach: Reach) {
        let book = &self.book;
        let w = &book.waves[wave as usize];
        let mut sees = w.sees[usize::from(scalar)].clone();
        join(&mut sees, &w.knows, |other| {
            book.apart(other, wave) <= reach
        });
        join(&mut sees, &Rc::new(vec![(wave, w.clock)]), |_| true);
        self.book.waves[wave as usize].sees[usize::from(scalar)] = sees;
    }

    /// Access `id`, just issued, writes the stores before it back.
    pub fn write_back(&mut self, wave: u32, reach: Reach) {
        let w = &mut self.book.waves[wave as usize];
        let knew = w.knows.clone();
        if let Some(last) = w.flights.last_mut() {
            last.back = Some((reach, knew));
        }
    }

    /// `wave` signals its workgroup's barrier.
    pub fn signal(&mut self, wave: u32) {
        let w = &self.book.waves[wave as usize];
        let [gathered, _] = &mut self.book.barriers[w.group as usize];
        join(gathered, &w.knows, |_| true);
        join(gathered, &Rc::new(vec![(wave, w.clock)]), |_| true);
    }

    /// The waves of the workgroup of `wave` have all signalled.
    pub fn complete(&mut self, wave: u32) {
        let group = self.book.waves[wave as usize].group;
        let [gathered, given] = &mut self.book.barriers[group as usize];
        *given = std::mem::take(gathered);
    }

    /// `wave` passes the barrier that was completed last.
    pub fn pass(&mut self, wave: u32) {
        let w = &mut self.book.waves[wave as usize];
        join(
            &mut w.knows,
            &self.book.barriers[w.group as usize][1],
            |_| true,
        );
    }

    /// Checks and remembers what access `id` does in one memory.
    pub fn touch(&mut self, id: Id, lanes: &Lanes) -> Result<(), Race> {
        let Order { book, pages, news } = self;
        *news += u64::from(lanes.changed != 0);
        let kind = book.kind(id);
        let all = each(lanes.on).fold(lanes.bytes | lanes.plus, |all, l| all | lanes.at[l]);
        let shift = all.trailing_zeros().min(2);
        // The last store that was fine, and what the last readers became.
        let (mut fine, mut readers) = (0, [0, id]);
        let mut here = usize::MAX;
        let mut k = 0;
        for l in each(lanes.on) {
            let changed = lanes.changed >> l & 1 == 1;
            let from = lanes.at[l] + lanes.plus;
            for at in (from..from + lanes.bytes).step_by(1 << shift) {
                if at / PAGE != here {
                    here = at / PAGE;
                    k = pages.find(lanes.ground, here);
                    pages.pages[k].split(shift);
                }
                let page = &mut pages.pages[k];
                let first = at % PAGE >> page.shift;
                let last = first + (1 << (shift - page.shift));
                page.used = [page.used[0].min(first), page.used[1].max(last)];
                for k in first..last {
                    let place = (lanes.ground, at as u64);
                    let [store, before] = page.places[k];
                    if kind.load && store != fine {
                        match book.reads(place, id, store, before) {
                            Ok(None) => fine = store,
                            Ok(Some(flag)) => {
                                // A flag that something else is written over in part is none.
                                let all = from % PAGE..from % PAGE + lanes.bytes;
                                let all = all.step_by(1 << page.shift).map(|x| x >> page.shift);
                                if all.clone().all(|k| page.places[k][0] == flag) {
                                    book.found(id, (lanes.ground, from as u64), flag);
                                }
                            }
                            Err(stale) => return Err(book.race(l, place, store, stale)),
                        }
                    }
                    if !changed {
                        if before != readers[0] {
                            readers = [before, book.reader(before, id)];
                        }
                        page.places[k][1] = readers[1];
                        continue;
                    }
                    if store != 0 && store != fine {
                        match book.follows(place, id, store) {
                            Ok(true) if kind.load => {
                                book.replaced
                                    .insert(((lanes.ground, from as u64), id), store);
                            }
                            Ok(_) => {}
                            Err(()) => return Err(book.race(l, place, store, false)),
                        }
                    }
                    if before != 0 {
                        let after = |a: &Id| book.follows(place, id, *a).is_err();
                        if let Some(other) = book.members(before).find(after) {
                            return Err(book.race(l, place, other, false));
                        }
                        if let Some(step) = book.outside([store, before]) {
                            pages.early.push((place, 1 << page.shift, step));
                        }
                    }
                    page.places[k] = [id, 0];
                }
            }
        }
        Ok(())
    }

    /// Calls `f` for every place whose first access was a load: the place, its bytes, the step.
    pub fn outside(&self, mut f: impl FnMut(Place, usize, u32)) {
        let pages = &self.pages;
        pages
            .early
            .iter()
            .for_each(|&(place, bytes, step)| f(place, bytes, step));
        for page in &pages.pages[..pages.used] {
            let (mut last, mut step) = ([0; 2], None);
            for k in page.used[0]..page.used[1] {
                if page.places[k] != last {
                    last = page.places[k];
                    step = self.book.outside(last);
                }
                if let Some(step) = step {
                    let at = page.page as usize * PAGE + (k << page.shift);
                    f((page.ground, at as u64), 1 << page.shift, step);
                }
            }
        }
    }
}

impl Book<'_> {
    fn race(&self, lane: usize, place: Place, other: Id, stale: bool) -> Race {
        Race {
            lane: lane as u32,
            place,
            other: (self.steps[other as usize], self.owner(other)),
            stale,
        }
    }

    /// Load `id` found a flag, from which its wave learns once it lands.
    fn found(&mut self, id: Id, place: Place, flag: Id) {
        let me = self.owner(id) as usize;
        self.waves[me].flags.push((id, place, flag));
    }

    /// The step that first read a place, if it was not stored to before.
    fn outside(&self, [store, readers]: [Id; 2]) -> Option<u32> {
        let first = self.members(readers).last().filter(|_| store == 0)?;
        let load = !self.kind(first).store;
        load.then(|| self.steps[first as usize])
    }
}

/// The lanes in `on`.
#[inline(always)]
pub fn each(on: u64) -> impl Iterator<Item = usize> {
    let mut left = on;
    std::iter::from_fn(move || {
        let l = left.trailing_zeros() as usize;
        left &= left.wrapping_sub(1);
        (l < 64).then_some(l)
    })
}

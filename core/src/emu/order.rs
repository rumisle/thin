//! What is ordered before what: every race and missing wait among waves that may talk to each other.
//!
//! A memory instruction that a wave runs is an *access*, a number that grows within its wave. A
//! wave's [`Clock`] says which of its accesses have landed, and which stores are written back past
//! which caches: those below a number, by counter and by scope. What a wave *knows* is a clock of
//! each other wave: a barrier hands it on, and so does a flag that one wave stores and another
//! reads. An access is ordered before another if the other's wave knows that it landed.
//!
//! A place in memory remembers the last access that changed it, and a few of those that read it since. A
//! store that changes nothing counts as a read, and is checked against nothing: who sees memory
//! cannot tell whether it was there.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::rc::Rc;

use super::blocks::{Blocks, BLOCK, PAGE};
use crate::ir::Cell;
use crate::table::{Counter, Reach, Scopes, COUNTERS};

/// An access; 0 is none.
pub type Id = u32;
/// How many numbers a wave is given at once.
const CHUNK: usize = 16;

/// What the checks ask of a memory instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kind {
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

/// What a wave knows of others, and what of it the caches it shares with its workgroup were cleared
/// of since: the vector caches past its own, and the scalar cache.
#[derive(Clone, Debug, Default)]
struct View {
    knows: Known,
    clean: [Known; 2],
}

impl View {
    /// Learns what `other` has but of the wave itself; of the caches, if they are the same ones.
    fn join(&mut self, other: &View, wave: u32, shares: bool) {
        join(&mut self.knows, &other.knows, |w| w != wave);
        for (mine, clean) in self.clean.iter_mut().zip(&other.clean).filter(|_| shares) {
            join(mine, clean, |_| true);
        }
    }

    fn is(&self, other: &View) -> bool {
        let same = |a, b| Rc::ptr_eq(a, b);
        same(&self.knows, &other.knows) && (0..2).all(|n| same(&self.clean[n], &other.clean[n]))
    }
}

/// Registers, a bit each: scalars, VGPRs and AGPRs by their cells.
pub type Registers = [u64; 12];

/// The cells in it.
pub fn cells(all: &Registers) -> impl Iterator<Item = Cell> + '_ {
    let bits = all.iter().map(|x| x.to_le_bytes()).enumerate();
    let on = |(n, bytes): (usize, [u8; 8])| {
        let on = move |k: &usize| bytes[k / 8] >> (k % 8) & 1 == 1;
        (0..64).filter(on).map(move |k| (64 * n + k) as Cell)
    };
    bits.flat_map(on)
}

fn meet(a: &Registers, b: &Registers) -> bool {
    a.iter().zip(b).fold(0, |all, (a, b)| all | a & b) != 0
}

fn add(all: &mut Registers, more: &Registers) {
    all.iter_mut()
        .zip(more)
        .for_each(|(all, more)| *all |= more);
}

/// A memory instruction not yet waited for.
#[derive(Clone, Debug)]
struct Flight {
    id: Id,
    /// The counters it is still on.
    on: u8,
    /// A write-back: how far, and what the wave knew at its issue.
    back: Option<(Reach, Known)>,
}

/// A wave's side of the model.
#[derive(Debug, Default)]
struct Wave {
    /// Its workgroup as it entered, that one's number in its launch, and its place there.
    group: u32,
    number: u32,
    at: u32,
    rank: u32,
    clock: Clock,
    view: View,
    /// What of it the cache is cleared of that is the wave's own, if there is one.
    own: Known,
    /// The number of its workgroup's LDS among those in use.
    lds: u32,
    flights: Vec<Flight>,
    /// The registers its flights load.
    flying: Registers,
    /// The next number it gives, and the end of those it was given.
    next: Id,
    end: Id,
    /// Its clock and what it knew, from this store of its on.
    moments: Vec<(Id, Clock, View)>,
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
    /// The step of the earlier access, its workgroup and its wave there.
    pub other: [u32; 3],
    /// Whether the earlier one is ordered, but a cache of this wave may still hold what was
    /// before it.
    pub stale: bool,
}

/// Bytes that lanes one after another move, each lane's after the last one's.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    /// Which memory, as in a [`Place`].
    pub ground: u32,
    /// The first byte.
    pub at: usize,
    /// How many.
    pub bytes: usize,
    /// The first lane.
    pub lane: usize,
    /// The bytes of a lane.
    pub each: usize,
}

impl Span {
    /// Its bytes, a page's at once.
    pub fn pages(&self) -> impl Iterator<Item = Range<usize>> {
        pages(self.at..self.at + self.bytes)
    }

    /// The lane byte `at` is of, and the first of that lane's.
    fn lane(&self, at: usize) -> (usize, usize) {
        let n = (at - self.at) / self.each;
        (self.lane + n, self.at + n * self.each)
    }
}

/// Bytes, a page's at once.
fn pages(all: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let (mut at, end) = (all.start, all.end);
    std::iter::from_fn(move || {
        let part = at..end.min((at / PAGE + 1) * PAGE);
        at = part.end;
        (!part.is_empty()).then_some(part)
    })
}

/// What two accesses to one place are to each other when nothing orders them.
enum Meeting {
    /// A race.
    Race,
    /// Both atomic; and whether the later one learns what the earlier one's wave knew.
    Atomic(bool),
}

/// A map by small numbers.
type Quick<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

/// Mixes numbers by multiplication.
#[derive(Default)]
struct Mix(u64);

impl Hasher for Mix {
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|x| self.write_u64((*x).into()));
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x.into());
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(26) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }
}

/// The accesses and the waves.
#[derive(Debug)]
struct Book<'a> {
    kinds: &'a [Kind],
    /// Of each step, the registers its instruction uses, and those of them that it loads.
    uses: &'a [[Registers; 2]],
    scopes: Scopes,
    counters: &'a [Counter],
    /// Those that entered, then some to use again.
    waves: Vec<Wave>,
    entered: usize,
    /// The step of each access, and the wave of each chunk of them.
    steps: Vec<u32>,
    owners: Vec<u32>,
    /// The flag an atomic replaced, by its place.
    replaced: Quick<(Place, Id), Id>,
    /// By workgroup, what those that signalled know, and what the last barrier gave.
    barriers: Vec<[View; 2]>,
    /// By rank, what waves that enter know: its launches that ended.
    ranks: Vec<Known>,
}

impl Book<'_> {
    fn kind(&self, id: Id) -> Kind {
        self.kinds[self.steps[id as usize] as usize]
    }

    /// Notes what the caches may hold of a line that `id` loads, or changes.
    fn cached(&self, id: Id, page: &mut Page, line: usize, changed: bool) {
        let (kind, cache) = (self.kind(id), self.cache(id));
        let other = |by: u32| by != 0 && by != cache;
        if changed {
            for lines in &mut page.lines {
                lines.old |= u32::from(other(lines.loaded[line])) << line;
            }
            page.stored[line] = id;
        } else if !kind.store {
            let lines = &mut page.lines[usize::from(kind.scalar)];
            // (It may as well have been loaded before a store that is not known to be earlier.)
            let store = page.stored[line];
            let early =
                store != 0 && other(self.cache(store)) && !self.knows(self.owner(id), store);
            lines.old |= u32::from(early) << line;
            let by = &mut lines.loaded[line];
            *by = if other(*by) { MANY } else { cache };
        }
    }

    /// Whether wave `me` knows that `a` landed and got as far as it.
    fn knows(&self, me: u32, a: Id) -> bool {
        let wave = &self.waves[me as usize];
        match self.apart(self.owner(a), me) {
            Reach::Wave => self.landed(&wave.clock, a),
            apart => self.covers(&wave.view.knows, a, apart),
        }
    }

    /// A number for the cache that `id` goes through: no store goes through a scalar cache.
    fn cache(&self, id: Id) -> u32 {
        if self.kind(id).scalar {
            return MANY;
        }
        let wave = self.owner(id);
        match self.scopes.near {
            Reach::Wave => wave + 1,
            _ => self.waves[wave as usize].group + 1,
        }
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

    /// Whether `known` has it that `a`, of a wave so far `apart`, landed and got that far.
    fn covers(&self, known: &Known, a: Id, apart: Reach) -> bool {
        let wave = self.owner(a);
        let Ok(k) = known.binary_search_by_key(&wave, |x| x.0) else {
            return false;
        };
        let (clock, kind) = (&known[k].1, self.kind(a));
        let landed = self.landed(clock, a);
        let level = usize::from(apart == Reach::System);
        let back = !kind.store || apart <= self.scopes.shared || a < clock.written[level];
        landed && back || a == clock.flag
    }

    fn landed(&self, clock: &Clock, a: Id) -> bool {
        let on = self.kind(a).counters;
        (0..COUNTERS).all(|c| on >> c & 1 == 0 || a < clock.landed[c])
    }

    /// Whether access `id` of a wave comes after its own `a`. (In LDS, what is counted elsewhere got
    /// there another way.)
    fn follows_own(&self, id: Id, a: Id, ground: u32) -> bool {
        let alike = self.kind(a).counters & self.kind(id).counters != 0;
        let clock = &self.waves[self.owner(id) as usize].clock;
        ground != 0 || alike || self.landed(clock, a)
    }

    fn meet(&self, span: &Span, a: Id, b: Id, apart: Reach) -> Meeting {
        let (a, b) = (self.kind(a), self.kind(b));
        let (atomics, alike) = (a.atomic() && b.atomic(), a.bytes == b.bytes);
        let far = |k: Kind| k.bytes <= self.scopes.whole && k.scope >= apart;
        let aligned = span.at % span.each.next_power_of_two() == 0;
        let whole = alike && aligned && far(a) && far(b);
        match span.ground {
            _ if apart == Reach::Wave => Meeting::Race,
            // (There are no scopes on the LDS.)
            0 if atomics => Meeting::Atomic(alike),
            0 => Meeting::Race,
            _ if whole => Meeting::Atomic(true),
            _ if atomics && alike && apart <= Reach::Agent => Meeting::Atomic(false),
            _ => Meeting::Race,
        }
    }

    /// Whether load `id` may read the bytes `at` of `span`, which are places that remember `was`;
    /// whether that is all to know of others like them.
    fn reads(&mut self, id: Id, span: &Span, at: Range<usize>, was: Past) -> Result<bool, Race> {
        let store = was.store;
        let (me, kind) = (self.owner(id), self.kind(id));
        let wave = &self.waves[me as usize];
        let apart = self.apart(self.owner(store), me);
        let cached = span.ground != 0 && apart > self.scopes.near.max(kind.scope);
        // (What reaches past the wave's own cache has the shared ones to ask.)
        let shared = self.scopes.near.max(kind.scope) >= Reach::Group;
        let sees = match (kind.scalar, cached) {
            (true, _) => &wave.view.clean[1],
            (_, true) if shared => &wave.view.clean[0],
            (_, true) => &wave.own,
            _ => &wave.view.knows,
        };
        let own = apart == Reach::Wave;
        if own && !kind.scalar && self.follows_own(id, store, span.ground)
            || self.covers(sees, store, apart)
        {
            return Ok(true);
        }
        if let Meeting::Atomic(flag) = self.meet(span, store, id, apart) {
            // (To see a part of a flag is to see it.)
            let (_, first) = span.lane(at.start);
            let lanes = (first..at.end).step_by(span.each).filter(|_| flag);
            let flags = lanes.map(|x| (id, (span.ground, x as u64), store));
            self.waves[me as usize].flags.extend(flags);
            return Ok(false);
        }
        // It may have stored the same value itself, and that may be forgotten if others did too.
        let full = was.reads[READS - 1] != 0;
        let mine = |a: Id| self.kind(a).store && (full || self.owner(a) == me);
        if !self.kind(store).atomic() && was.reads().any(mine) {
            return Ok(true);
        }
        let stale = own && kind.scalar || self.covers(&wave.view.knows, store, apart);
        Err(self.race(span, at.start, store, stale))
    }

    /// Whether store `id` may come after all that is remembered of byte `at` of `span`.
    fn follows(&mut self, id: Id, span: &Span, at: usize, was: Past) -> Result<(), Race> {
        let store = was.store;
        match self.after(span, id, store) {
            Some(true) if self.kind(id).load => {
                let place = (span.ground, span.lane(at).1 as u64);
                self.replaced.insert((place, id), store);
            }
            Some(_) => {}
            None => return Err(self.race(span, at, store, false)),
        }
        let before = |a: &Id| self.after(span, id, *a).is_none();
        match was.reads().find(before) {
            Some(a) => Err(self.race(span, at, a, false)),
            None => Ok(()),
        }
    }

    /// Whether store `id` of wave `me` may come after `a`; and whether it takes a flag's place.
    fn after(&self, span: &Span, id: Id, a: Id) -> Option<bool> {
        if a == 0 {
            return Some(false);
        }
        let me = self.owner(id);
        let apart = self.apart(self.owner(a), me);
        let knows = &self.waves[me as usize].view.knows;
        let own = apart == Reach::Wave && self.follows_own(id, a, span.ground);
        if own || self.covers(knows, a, apart) {
            return Some(false);
        }
        match self.meet(span, a, id, apart) {
            Meeting::Atomic(flag) => Some(flag),
            Meeting::Race => None,
        }
    }

    /// `was` once `id` read it, without the reads that a later store follows if it follows `id`.
    fn read(&self, was: Past, id: Id) -> Past {
        let (me, kind) = (self.owner(id), self.kind(id));
        let knows = &self.waves[me as usize].view.knows;
        let stays = |a: &Id| {
            let (owner, before) = (self.owner(*a), self.kind(*a));
            let first = match owner == me {
                true => before.counters == kind.counters && !before.unordered,
                false => self.covers(knows, *a, self.apart(owner, me)),
            };
            !first || before.store != kind.store
        };
        Past {
            store: was.store,
            reads: few(was.reads().filter(stays).chain([id])),
        }
    }

    /// What atomic `id` leaves for others to follow: another atomic need not follow it.
    fn swapped(&self, was: Past, id: Id) -> Past {
        let all = std::iter::once(was.store).chain(was.reads());
        let plain = |a: &Id| *a != 0 && !self.kind(*a).atomic();
        Past {
            store: id,
            reads: few(all.filter(plain)),
        }
    }

    /// Lets `wave` know what the wave of the flag `store` at `place` knew then, and of those
    /// before it that atomics handed on.
    fn learn(&mut self, wave: u32, place: Place, mut store: Id) {
        loop {
            let owner = self.owner(store);
            let from = &self.waves[owner as usize];
            let k = from.moments.partition_point(|m| m.0 <= store) - 1;
            let shares = self.apart(owner, wave) <= Reach::Group;
            let (_, mut clock, knew) = from.moments[k].clone();
            clock.flag = store;
            let to = &mut self.waves[wave as usize].view;
            to.join(&knew, wave, shares);
            join(&mut to.knows, &Rc::new(vec![(owner, clock)]), |w| w != wave);
            match self.replaced.get(&(place, store)) {
                Some(before) => store = *before,
                None => break,
            }
        }
    }
}

/// How many bytes a line of any cache has: whole blocks.
const LINE: usize = 128;
const _: () = assert!(LINE % BLOCK == 0);
/// How many reads a place remembers.
const READS: usize = 3;

/// What a place remembers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Past {
    /// The last access that changed it.
    store: Id,
    /// Some that read it since, the oldest first; if that one was atomic, of those before it too
    /// that were not.
    reads: [Id; READS],
}

impl Past {
    fn reads(&self) -> impl Iterator<Item = Id> + '_ {
        self.reads.iter().copied().take_while(|a| *a != 0)
    }
}

/// As many of `all` as a place remembers: the first, whose wave may have told nobody of it since,
/// and the last ones.
fn few(all: impl Iterator<Item = Id>) -> [Id; READS] {
    let (mut few, mut n) = ([0; READS], 0);
    for id in all {
        if n == READS {
            few.copy_within(2.., 1);
            n -= 1;
        }
        few[n] = id;
        n += 1;
    }
    few
}

/// A page's places.
#[derive(Debug, Default)]
struct Page {
    /// Which of the tables it is in, and which page there.
    table: usize,
    page: u32,
    past: Blocks<Past>,
    /// Its lines, in the vector caches and in the scalar cache.
    lines: [Lines; 2],
    /// By line, the last store that changed something in it.
    stored: [Id; PAGE / LINE],
}

/// What the vector caches, or the scalar cache, may hold of a page's lines.
#[derive(Clone, Copy, Debug, Default)]
struct Lines {
    /// By line, the cache that loaded it, by a number: 0 is none, and [`MANY`] more than one.
    loaded: [u32; PAGE / LINE],
    /// The lines that a cache may hold as they were before a store that went another way, a bit
    /// each.
    old: u32,
}

const MANY: u32 = u32::MAX;

impl Page {
    /// Forgets everything.
    fn wipe(&mut self) {
        self.past.clear();
        (self.lines, self.stored) = Default::default();
    }
}

/// Bytes of a page, and the step that read them first.
pub type Run = (Range<usize>, u32);

/// What is remembered of memory, where it was touched.
#[derive(Debug, Default)]
struct Pages {
    /// By memory and page, its place in `pages`, from 1 up: the arrays, then the LDS of each
    /// workgroup.
    tables: Vec<Vec<u32>>,
    /// Those in use, then some to use again.
    pages: Vec<Page>,
    used: usize,
    /// Bytes read before a store of the same workgroup changed them, by memory and page.
    early: Vec<([usize; 2], Run)>,
}

impl Pages {
    /// Forgets the pages of a memory, which there may not have been.
    fn renew(&mut self, table: usize) {
        if self.tables.len() <= table {
            self.tables.resize(table + 1, Vec::new());
        }
        for page in self.tables[table].iter().filter(|n| **n != 0) {
            self.pages[*page as usize - 1].wipe();
        }
    }

    /// The place in `pages` of a page of a memory.
    fn find(&mut self, table: usize, page: usize) -> usize {
        let pages = &mut self.tables[table];
        if pages.len() <= page {
            pages.resize(page + 1, 0);
        }
        if pages[page] == 0 {
            if self.used == self.pages.len() {
                self.pages.push(Page::default());
            }
            let new = &mut self.pages[self.used];
            (new.table, new.page) = (table, page as u32);
            self.used += 1;
            pages[page] = self.used as u32;
        }
        pages[page] as usize - 1
    }
}

/// The model of a workgroup's waves, or of all that may talk to each other.
#[derive(Debug)]
pub struct Order<'a> {
    book: Book<'a>,
    pages: Pages,
    arrays: usize,
    /// How often memory was changed.
    pub news: u64,
    /// What the last access did last: to places that remembered what, and what they do now.
    memo: ((Id, bool, Past), Past),
}

impl<'a> Order<'a> {
    /// One for code whose steps are of these `kinds` and use these registers, on `arrays` arrays.
    pub fn new(
        kinds: &'a [Kind],
        uses: &'a [[Registers; 2]],
        scopes: Scopes,
        counters: &'a [Counter],
        arrays: usize,
    ) -> Order<'a> {
        let mut order = Order {
            book: Book {
                kinds,
                uses,
                scopes,
                counters,
                waves: Vec::new(),
                entered: 0,
                steps: Vec::new(),
                owners: Vec::new(),
                replaced: Quick::default(),
                barriers: Vec::new(),
                ranks: Vec::new(),
            },
            pages: Pages {
                tables: vec![Vec::new(); arrays],
                ..Pages::default()
            },
            arrays,
            news: 0,
            memo: Default::default(),
        };
        order.clear();
        order
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.memo = Default::default();
        let b = &mut self.book;
        b.entered = 0;
        b.steps.clear();
        b.steps.resize(CHUNK, u32::MAX);
        b.owners.clear();
        b.owners.push(u32::MAX);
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
            tables[page.table][page.page as usize] = 0;
            page.wipe();
        }
        *used = 0;
    }

    /// Workgroup `number` of `rank`'s launch enters: the number of the first of its waves. Its LDS is
    /// the one that is `lds`th of those in use at once.
    pub fn enter(&mut self, rank: u32, number: u32, waves: usize, lds: u32) -> u32 {
        self.pages.renew(self.arrays + lds as usize);
        let group = self.book.barriers.len() as u32;
        self.book.barriers.push(Default::default());
        let book = &mut self.book;
        if book.ranks.len() <= rank as usize {
            book.ranks.resize_with(rank as usize + 1, Known::default);
        }
        let known = book.ranks[rank as usize].clone();
        let first = book.entered;
        book.entered += waves;
        if book.waves.len() < book.entered {
            book.waves.resize_with(book.entered, Wave::default);
        }
        for (at, w) in (0..).zip(&mut book.waves[first..book.entered]) {
            w.flights.clear();
            w.moments.clear();
            w.flags.clear();
            *w = Wave {
                group,
                number,
                at,
                rank,
                clock: Clock::default(),
                view: View {
                    knows: known.clone(),
                    clean: [known.clone(), known.clone()],
                },
                own: known.clone(),
                lds,
                flights: std::mem::take(&mut w.flights),
                flying: Registers::default(),
                next: 0,
                end: 0,
                moments: std::mem::take(&mut w.moments),
                flags: std::mem::take(&mut w.flags),
            };
        }
        first as u32
    }

    /// A launch of `rank` ended: its next one starts after all that was done, with empty caches.
    pub fn ended(&mut self, rank: u32) {
        let book = &mut self.book;
        let mut known = Known::default();
        for (n, w) in (0..).zip(&book.waves[..book.entered]) {
            if w.rank == rank {
                let clock = Clock {
                    landed: [w.next; COUNTERS],
                    written: [w.next; 2],
                    ..w.clock
                };
                join(&mut known, &w.view.knows, |_| true);
                join(&mut known, &Rc::new(vec![(n, clock)]), |_| true);
            }
        }
        book.ranks[rank as usize] = known;
    }

    /// `wave` issues the memory instruction of `step`.
    pub fn issue(&mut self, wave: u32, step: usize) -> Id {
        let kind = self.book.kinds[step];
        // One whose counter is full waits.
        for (c, counter) in self.book.counters.iter().enumerate() {
            let flights = &self.book.waves[wave as usize].flights;
            if !kind.rides && kind.counters >> c & 1 == 1 && flights.len() >= counter.max as usize {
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
        let same = |m: &(Id, Clock, View)| m.1 == w.clock && m.2.is(&w.view);
        if kind.store && !w.moments.last().is_some_and(same) {
            w.moments.push((id, w.clock, w.view.clone()));
        }
        add(&mut w.flying, &book.uses[step][1]);
        if !kind.rides {
            w.flights.push(Flight {
                id,
                on: kind.counters,
                back: None,
            });
        }
        id
    }

    /// The step whose load into a register that step `step` uses has not landed.
    pub fn in_flight(&self, wave: u32, step: usize) -> Option<u32> {
        let (book, w) = (&self.book, &self.book.waves[wave as usize]);
        let [uses, loads] = &book.uses[step];
        if w.flights.is_empty() || !meet(&w.flying, uses) && !meet(&w.flying, loads) {
            return None;
        }
        let in_order = book.kinds[step].in_order;
        let early = |old: &u32| {
            let to = &book.uses[*old as usize][1];
            let before = &book.kinds[*old as usize];
            let after = in_order && before.in_order && before.counters == book.kinds[step].counters;
            meet(to, uses) || !after && meet(to, loads)
        };
        let mut steps = w.flights.iter().map(|f| book.steps[f.id as usize]);
        steps.find(early)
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
            add(
                &mut w.flying,
                &book.uses[book.steps[f.id as usize] as usize][1],
            );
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
            join(&mut w.view.knows, &Rc::new(all), |_| true);
        }
        if w.flags.is_empty() {
            return;
        }
        let flying: Vec<Id> = w.flights.iter().map(|f| f.id).collect();
        let (left, found) = w.flags.drain(..).partition(|f| flying.contains(&f.0));
        w.flags = left;
        let found: Vec<(Id, Place, Id)> = found;
        for (_, place, store) in found {
            book.learn(wave, place, store);
        }
    }

    /// Clears the caches between `wave` and those within `reach`, its scalar cache or the others, of
    /// what it knows landed.
    pub fn invalidate(&mut self, wave: u32, scalar: bool, reach: Reach) {
        let book = &self.book;
        let w = &book.waves[wave as usize];
        let (mut clean, mut own) = (w.view.clean[usize::from(scalar)].clone(), w.own.clone());
        let mine = Rc::new(vec![(wave, w.clock)]);
        join(&mut clean, &w.view.knows, |other| {
            book.apart(other, wave) <= reach
        });
        join(&mut clean, &mine, |_| true);
        if !scalar {
            join(&mut own, &w.view.knows, |other| {
                book.apart(other, wave) <= Reach::Group
            });
            join(&mut own, &clean, |_| true);
        }
        let w = &mut self.book.waves[wave as usize];
        (w.view.clean[usize::from(scalar)], w.own) = (clean, own);
    }

    /// Access `id`, just issued, writes the stores before it back.
    pub fn write_back(&mut self, wave: u32, reach: Reach) {
        let w = &mut self.book.waves[wave as usize];
        let knew = w.view.knows.clone();
        if let Some(last) = w.flights.last_mut() {
            last.back = Some((reach, knew));
        }
    }

    /// `wave` signals its workgroup's barrier.
    pub fn signal(&mut self, wave: u32) {
        let w = &self.book.waves[wave as usize];
        let [gathered, _] = &mut self.book.barriers[w.group as usize];
        gathered.join(&w.view, u32::MAX, true);
        join(&mut gathered.knows, &Rc::new(vec![(wave, w.clock)]), |_| {
            true
        });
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
        w.view
            .join(&self.book.barriers[w.group as usize][1], wave, true);
    }

    /// Checks and remembers what access `id` does to the bytes `at` of `span`; `changed`: whether it
    /// stored something else than there was.
    pub fn touch(
        &mut self,
        id: Id,
        span: &Span,
        at: Range<usize>,
        changed: bool,
    ) -> Result<(), Race> {
        self.news += u64::from(changed);
        let lds = || self.arrays + self.book.waves[self.book.owner(id) as usize].lds as usize;
        let table = (span.ground as usize).checked_sub(1).unwrap_or_else(lds);
        for part in pages(at) {
            let here = part.start / PAGE;
            let n = self.pages.find(table, here);
            let Order { book, memo, .. } = self;
            let Pages { pages, early, .. } = &mut self.pages;
            let page = &mut pages[n];
            let kind = book.kind(id);
            let first = part.start % PAGE;
            let part = first..first + part.len();
            let lines = part.start / LINE..part.end.div_ceil(LINE);
            lines.for_each(|line| book.cached(id, page, line, changed));
            let old = page.lines[usize::from(kind.scalar)].old;
            page.past.change(part, |run, was| {
                if memo.0 == (id, changed, was) {
                    return Ok(memo.1);
                }
                let at = here * PAGE + run.start..here * PAGE + run.end;
                let mut again = true;
                if was.store != 0 && kind.load {
                    again = match book.reads(id, span, at.clone(), was) {
                        // Nobody can hold what was before, if nobody loaded it.
                        Err(race) if race.stale && old >> (run.start / LINE) & 1 == 0 => false,
                        other => other?,
                    };
                }
                let now = if !changed {
                    book.read(was, id)
                } else {
                    if was != Past::default() {
                        book.follows(id, span, at.start, was)?;
                    }
                    if let Some(step) = book.outside(was) {
                        early.push(([table, here], (run, step)));
                        again = false;
                    }
                    again &= !kind.load;
                    match kind.load {
                        true => book.swapped(was, id),
                        false => Past {
                            store: id,
                            ..Past::default()
                        },
                    }
                };
                if again {
                    *memo = ((id, changed, was), now);
                }
                Ok(now)
            })?;
        }
        Ok(())
    }

    /// Calls `f` for the bytes whose first access was a load, a page of an array at once: those read
    /// first by one step together.
    pub fn outside(&self, mut f: impl FnMut(usize, usize, &[Run])) {
        for ([table, page], run) in &self.pages.early {
            f(*table, *page, std::slice::from_ref(run));
        }
        let mut runs: Vec<Run> = Vec::new();
        for page in &self.pages.pages[..self.pages.used] {
            runs.clear();
            for (at, past) in page.past.runs() {
                let Some(step) = self.book.outside(*past) else {
                    continue;
                };
                match runs.last_mut() {
                    Some(last) if last.0.end == at.start && last.1 == step => last.0.end = at.end,
                    _ => runs.push((at, step)),
                }
            }
            f(page.table, page.page as usize, &runs);
        }
    }
}

impl Book<'_> {
    fn race(&self, span: &Span, at: usize, other: Id, stale: bool) -> Race {
        let wave = &self.waves[self.owner(other) as usize];
        Race {
            lane: span.lane(at).0 as u32,
            place: (span.ground, at as u64),
            other: [self.steps[other as usize], wave.number, wave.at],
            stale,
        }
    }

    /// The step that first read a place, if it was not stored to before.
    fn outside(&self, was: Past) -> Option<u32> {
        let first = was.reads().next().filter(|_| was.store == 0)?;
        let load = !self.kind(first).store;
        load.then(|| self.steps[first as usize])
    }
}

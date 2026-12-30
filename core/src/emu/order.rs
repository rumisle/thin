//! What is ordered before what: every race and stale read among waves that may talk to each other.
//!
//! [`Waves`] says which accesses each wave knows to have landed. Here is what places in memory
//! remember, and what an access has to do with that:
//!
//! - A load reads what the last store left. That store is ordered before it, or both are atomic; and
//!   no cache on its way still holds what was there before.
//! - A store comes after the last one and after all that read it, or is atomic as they are.
//! - A flag is a store that others see as a whole and far enough, and may read at any time. Who
//!   does learns what its wave knew.
//!
//! A store that changes nothing counts as a load, and is checked against nothing: who sees memory
//! cannot tell whether it was there. Of the loads since the last store a place remembers three.

use std::collections::HashMap;
use std::ops::Range;

use super::blocks::{Blocks, BLOCK, PAGE};
use super::known::View;
pub use super::waves::Id;
use super::waves::{Kind, Waves};
use crate::table::{Counter, Reach, Scopes};

/// A byte: which memory, 0 for the LDS and then the launch's arrays, and where in it.
pub type Place = (u32, u64);

/// The most bytes that a load or store moves as one: LLVM compiles atomic ones of 64 bits to it, and
/// refuses more.
const WHOLE: u32 = 8;

/// Two accesses that nothing orders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Race {
    /// The lane that found it.
    pub lane: u32,
    /// Where.
    pub place: Place,
    /// The step of the earlier access, its workgroup and its wave there.
    pub other: [u32; 3],
    /// What is wrong between them.
    pub what: Wrong,
}

/// What is wrong between two accesses to a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrong {
    /// Nothing orders them.
    Unordered,
    /// The earlier one is ordered, but a cache of this wave may still hold what was before it.
    Stale,
    /// They are of two lanes of one store, which leave different values.
    Lanes,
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

/// How many loads a place remembers.
const LOADS: usize = 3;

/// What a place remembers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Past {
    /// The last access that changed it.
    store: Id,
    /// Some that read it since, the oldest first; if that one was atomic, of those before it too
    /// that were not.
    loads: [Id; LOADS],
    /// Whether one that stored the same value since is forgotten.
    lost: bool,
}

impl Past {
    fn loads(&self) -> impl Iterator<Item = Id> {
        self.loads.into_iter().take_while(|a| *a != 0)
    }

    /// The step that loaded the place first, if nobody stored to it before.
    fn outside(&self, waves: &Waves) -> Option<u32> {
        let first = self.loads().next().filter(|_| self.store == 0)?;
        (!waves.kind(first).store).then(|| waves.who(first)[0])
    }
}

/// What two accesses to one place are to each other when nothing orders them.
enum Meeting {
    /// A race.
    Race,
    /// Both atomic.
    Atomic,
    /// Both atomic, and the earlier one is a flag.
    Flag,
}

/// How many bytes a line of any cache has: a block.
const LINE: usize = 128;
const _: () = assert!(LINE == BLOCK);

/// A page's places.
#[derive(Debug, Default)]
struct Page {
    /// Which of the tables it is in, and which page there.
    table: usize,
    page: usize,
    past: Blocks<Past>,
    lines: [Line; PAGE / LINE],
}

/// What caches may hold of a line.
#[derive(Clone, Copy, Debug, Default)]
struct Line {
    /// The last store that changed something in it.
    store: Id,
    /// Which vector cache loaded it, and which scalar cache, by its number: 0 is none.
    loaded: [u32; 2],
    /// Whether one of those may hold it as it was before a store that went another way.
    old: [bool; 2],
}

/// More than one cache.
const MANY: u32 = u32::MAX;

impl Line {
    /// Notes that `id` loads something in it, or changed it.
    fn touch(&mut self, waves: &Waves, id: Id, changed: bool) {
        let (kind, cache) = (waves.kind(id), waves.cache(id));
        let other = |by: u32| by != 0 && by != cache;
        if changed {
            let loaded = self.loaded.map(other);
            (0..2).for_each(|n| self.old[n] |= loaded[n]);
            self.store = id;
        } else if !kind.store {
            let n = usize::from(kind.scalar);
            // (It may as well have been loaded before a store that is not known to be earlier.)
            self.old[n] |=
                self.store != 0 && other(waves.cache(self.store)) && !waves.knows(id, self.store);
            let by = &mut self.loaded[n];
            *by = if other(*by) { MANY } else { cache };
        }
    }
}

/// Bytes of a page, and the step that loaded them first.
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
}

impl Pages {
    /// A page of a memory.
    fn find(&mut self, table: usize, page: usize) -> &mut Page {
        let pages = &mut self.tables[table];
        if pages.len() <= page {
            pages.resize(page + 1, 0);
        }
        if pages[page] == 0 {
            if self.used == self.pages.len() {
                self.pages.push(Page::default());
            }
            let new = &mut self.pages[self.used];
            (new.table, new.page) = (table, page);
            self.used += 1;
            pages[page] = self.used as u32;
        }
        &mut self.pages[pages[page] as usize - 1]
    }

    /// Forgets a memory.
    fn forget(&mut self, table: usize) {
        let pages = self.tables[table].iter().filter(|n| **n != 0);
        pages.for_each(|n| self.pages[*n as usize - 1].forget());
    }

    fn clear(&mut self) {
        for page in &mut self.pages[..self.used] {
            self.tables[page.table][page.page] = 0;
            page.forget();
        }
        self.used = 0;
    }
}

impl Page {
    fn forget(&mut self) {
        self.lines[self.past.touched()].fill(Line::default());
        self.past.clear();
    }
}

/// What the flags tell that atomics stored, by their table and byte: also what those before them
/// told.
type Flags = HashMap<(usize, usize), (Id, View)>;
/// What is asked of an [`Access`]: whether it changed the place, whether a cache may hold what was
/// there before, and what the place remembers.
type Question = (Id, bool, bool, Past);
/// What the place remembers then, and the step that loaded it first if a store ends that.
type Answer = (Past, Option<u32>);

/// The model of a workgroup's waves, or of all that may talk to each other.
#[derive(Debug)]
pub struct Order<'a> {
    /// The waves.
    pub waves: Waves<'a>,
    /// How often memory was changed.
    pub news: u64,
    pages: Pages,
    /// How many of the pages' tables are of arrays.
    arrays: usize,
    flags: Flags,
    /// Bytes loaded before a store of the same workgroup changed them, by table and page.
    early: Vec<([usize; 2], Run)>,
    /// The last question and its answer: a row of places often asks the same.
    last: (Question, Answer),
}

impl<'a> Order<'a> {
    /// One for code whose steps are of these `kinds`, on `arrays` arrays.
    pub fn new(
        kinds: &'a [Kind],
        scopes: Scopes,
        counters: &'a [Counter],
        arrays: usize,
    ) -> Order<'a> {
        Order {
            waves: Waves::new(kinds, scopes, counters),
            news: 0,
            pages: Pages {
                tables: vec![Vec::new(); arrays],
                ..Pages::default()
            },
            arrays,
            flags: HashMap::new(),
            early: Vec::new(),
            last: Default::default(),
        }
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.waves.clear();
        self.pages.clear();
        self.flags.clear();
        self.early.clear();
        self.last = Default::default();
    }

    /// Workgroup `number` of `rank`'s launch enters: the number of the first of its waves. Its LDS is
    /// the one that is `lds`th of those in use at once.
    pub fn enter(&mut self, rank: u32, number: u32, waves: usize, lds: u32) -> u32 {
        let table = self.arrays + lds as usize;
        let tables = self.pages.tables.len().max(table + 1);
        self.pages.tables.resize(tables, Vec::new());
        self.pages.forget(table);
        self.waves.enter(rank, number, waves, lds)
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
        let table = match span.ground {
            0 => self.arrays + self.waves.lds(id) as usize,
            array => array as usize - 1,
        };
        let kind = self.waves.kind(id);
        // (What is told is told again for each place.)
        let tells = kind.atomic() || kind.scope >= Reach::Group;
        for part in pages(at) {
            let (n, first) = (part.start / PAGE, part.start % PAGE);
            let part = first..first + part.len();
            let Page { past, lines, .. } = self.pages.find(table, n);
            for line in &mut lines[part.start / LINE..part.end.div_ceil(LINE)] {
                line.touch(&self.waves, id, changed);
            }
            let mut access = Access {
                waves: &mut self.waves,
                flags: &mut self.flags,
                id,
                kind,
                span,
                table,
            };
            past.change(part, |run, was| {
                let old = lines[run.start / LINE].old[usize::from(kind.scalar)];
                let this = (id, changed, old, was);
                if tells || self.last.0 != this {
                    let at = n * PAGE + run.start..n * PAGE + run.end;
                    self.last = (this, access.run(at, this)?);
                }
                let (now, first) = self.last.1;
                self.early
                    .extend(first.map(|step| ([table, n], (run, step))));
                Ok(now)
            })?;
        }
        Ok(())
    }

    /// Calls `f` for the bytes whose first access was a load, a page of an array at once: those
    /// loaded first by one step together.
    pub fn outside(&self, mut f: impl FnMut(usize, usize, &[Run])) {
        for ([table, page], run) in &self.early {
            f(*table, *page, std::slice::from_ref(run));
        }
        let mut runs: Vec<Run> = Vec::new();
        for page in &self.pages.pages[..self.pages.used] {
            runs.clear();
            for (at, past) in page.past.runs() {
                let Some(step) = past.outside(&self.waves) else {
                    continue;
                };
                match runs.last_mut() {
                    Some(last) if last.0.end == at.start && last.1 == step => last.0.end = at.end,
                    _ => runs.push((at, step)),
                }
            }
            f(page.table, page.page, &runs);
        }
    }
}

/// An access on its way to places in one memory.
struct Access<'b, 'a> {
    waves: &'b mut Waves<'a>,
    flags: &'b mut Flags,
    id: Id,
    kind: &'a Kind,
    span: &'b Span,
    table: usize,
}

impl Access<'_, '_> {
    /// Checks it against places that remember the same, the bytes `at`.
    fn run(&mut self, at: Range<usize>, (_, changed, old, was): Question) -> Result<Answer, Race> {
        if self.kind.load && was.store != 0 {
            self.load(&at, was, old)?;
        }
        if !changed {
            let hidden = |a: &Id| self.waves.hides(self.id, *a);
            let loads = was.loads().filter(|a| !hidden(a)).chain([self.id]);
            let (loads, lost) = self.few(loads);
            let lost = lost || was.lost;
            return Ok((Past { loads, lost, ..was }, None));
        }
        self.store(at.start, was)?;
        // An atomic need not follow another one, but what that one followed.
        let plain = |a: &Id| self.kind.load && *a != 0 && !self.waves.kind(*a).atomic();
        let (loads, _) = self.few([was.store].into_iter().chain(was.loads()).filter(plain));
        let now = Past {
            store: self.id,
            loads,
            lost: false,
        };
        Ok((now, was.outside(self.waves)))
    }

    /// Whether it may load what `was.store` left. `old`: whether a cache may hold what was before.
    fn load(&mut self, at: &Range<usize>, was: Past, old: bool) -> Result<(), Race> {
        let (store, lds) = (was.store, self.span.ground == 0);
        let before = self.waves.before(store, self.id, lds);
        if before && self.waves.sees(self.id, store, lds) {
            return Ok(());
        }
        match self.meet(store) {
            Meeting::Race => {}
            Meeting::Atomic => return Ok(()),
            Meeting::Flag => {
                // (To see a part of a flag is to see it.)
                let (_, first) = self.span.lane(at.start);
                for byte in (first..at.end).step_by(self.span.each) {
                    let told = self.told(byte, store);
                    self.waves.hears(self.id, told);
                }
                return Ok(());
            }
        }
        // It, or one that it knows of, may have stored the same value.
        let known = |a| self.waves.before(a, self.id, lds) && self.waves.sees(self.id, a, lds);
        let mine = |a: Id| self.waves.kind(a).store && known(a);
        let mine = !self.waves.kind(store).atomic() && (was.lost || was.loads().any(mine));
        if mine || before && !old {
            return Ok(());
        }
        let what = if before {
            Wrong::Stale
        } else {
            Wrong::Unordered
        };
        Err(self.race(at.start, store, what))
    }

    /// Whether it may store to a place that remembers `was`.
    fn store(&mut self, at: usize, was: Past) -> Result<(), Race> {
        for a in [was.store].into_iter().chain(was.loads()) {
            // (Its own load is a lane's store of the value that was there.)
            if a == self.id && !self.kind.atomic() {
                return Err(self.race(at, a, Wrong::Lanes));
            }
            if a == 0 || self.waves.before(a, self.id, self.span.ground == 0) {
                continue;
            }
            match self.meet(a) {
                Meeting::Race => return Err(self.race(at, a, Wrong::Unordered)),
                Meeting::Flag if a == was.store && self.kind.load => {
                    let (_, byte) = self.span.lane(at);
                    let told = self.told(byte, a);
                    self.flags.insert((self.table, byte), (self.id, told));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// What the flag `store` at `byte` tells: what its wave knew, and what the flag told that it
    /// took the place of.
    fn told(&self, byte: usize, store: Id) -> View {
        let mut told = self.waves.told(store);
        match self.flags.get(&(self.table, byte)) {
            Some((by, before)) if *by == store => told.join(before),
            _ => {}
        }
        told
    }

    /// What `a` and this are to each other, which nothing orders.
    fn meet(&self, a: Id) -> Meeting {
        let (waves, span) = (&self.waves, self.span);
        let apart = waves.apart(waves.owner(a), waves.owner(self.id));
        let (a, b) = (waves.kind(a), self.kind);
        let (atomics, alike) = (a.atomic() && b.atomic(), a.bytes == b.bytes);
        let far = |k: &Kind| k.bytes <= WHOLE && k.scope >= apart;
        let aligned = span.at % span.each.next_power_of_two() == 0;
        match span.ground {
            _ if apart == Reach::Wave => Meeting::Race,
            // (There are no scopes on the LDS.)
            0 if atomics && alike => Meeting::Flag,
            0 if atomics => Meeting::Atomic,
            0 => Meeting::Race,
            _ if alike && aligned && far(a) && far(b) => Meeting::Flag,
            _ if atomics && alike && apart <= Reach::Agent => Meeting::Atomic,
            _ => Meeting::Race,
        }
    }

    /// As many of `all` as a place remembers. The first to be forgotten is one whose wave told others
    /// that it landed: whoever stores next may know. Else it is the second: the first is of a wave
    /// that told nobody for the longest.
    ///
    /// And whether one that is forgotten stored.
    fn few(&self, all: impl Iterator<Item = Id>) -> ([Id; LOADS], bool) {
        let (mut few, mut n, mut lost) = ([0; LOADS], 0, false);
        for id in all {
            if n == LOADS {
                let told = few.iter().position(|a| self.waves.is_told(*a));
                few[told.unwrap_or(1)..].rotate_left(1);
                n -= 1;
                lost |= self.waves.kind(few[n]).store;
            }
            few[n] = id;
            n += 1;
        }
        (few, lost)
    }

    fn race(&self, at: usize, other: Id, what: Wrong) -> Race {
        Race {
            lane: self.span.lane(at).0 as u32,
            place: (self.span.ground, at as u64),
            other: self.waves.who(other),
            what,
        }
    }
}

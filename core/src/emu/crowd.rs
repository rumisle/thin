//! Races between workgroups that nothing can order, whichever ran first.
//!
//! A place remembers the lowest and the highest workgroup that stored it, and that read it; whether
//! a store changed it; and whether one changed what had been stored. All of this is the same in
//! every order of the workgroups, and so is what it says at the end: two of them race where a
//! store changed the place and one of them read it, or where they stored different values.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::order::{Order, PAGE};

/// Nobody.
const NONE: u32 = 0;

/// Who touched one array.
#[derive(Debug)]
pub struct Crowd {
    pages: Vec<Mutex<Page>>,
    /// How many instructions a workgroup is told apart by: a visitor is its workgroup, from 1 up,
    /// times this, plus the instruction.
    each: u32,
}

/// The lowest and the highest visitor of a byte; the highest only once there are two workgroups.
type Visitors = [u32; 2];

/// What a byte remembers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Place {
    stores: Visitors,
    reads: Visitors,
    /// A store changed it.
    changed: bool,
    /// A store changed what had been stored there.
    differs: bool,
}

/// The bytes of a block.
const BLOCK: usize = 128;

/// What the places of a block remember. (Most blocks are one workgroup's.)
#[derive(Clone, Debug)]
enum Block {
    /// All the same.
    Alike(Place),
    /// These, of 4 bytes or of 1.
    Places(Box<[Place]>),
}

impl Block {
    fn places(&self) -> &[Place] {
        match self {
            Block::Alike(place) => std::slice::from_ref(place),
            Block::Places(places) => places,
        }
    }

    /// Changes the bytes `at` of it.
    fn change(&mut self, at: Range<usize>, f: impl Fn(&mut Place)) {
        if let (Block::Alike(place), BLOCK) = (&mut *self, at.len()) {
            return f(place);
        }
        let old = self.places();
        let whole = (at.start | at.end) % 4 == 0;
        let count = old.len().max(if whole { BLOCK / 4 } else { BLOCK });
        if old.len() < count {
            let spread = |place: &Place| std::iter::repeat_n(*place, count / old.len());
            *self = Block::Places(old.iter().flat_map(spread).collect());
        }
        if let Block::Places(places) = self {
            let bytes = BLOCK / count;
            places[at.start / bytes..at.end / bytes]
                .iter_mut()
                .for_each(f);
            let first = places[0];
            if places.iter().all(|place| *place == first) {
                *self = Block::Alike(first);
            }
        }
    }
}

/// The blocks of a page; none where nobody was.
#[derive(Debug, Default)]
struct Page(Vec<Block>);

impl Page {
    /// Changes the bytes `at`.
    fn change(&mut self, at: Range<usize>, f: impl Fn(&mut Place)) {
        if self.0.is_empty() {
            self.0 = vec![Block::Alike(Place::default()); PAGE / BLOCK];
        }
        let blocks = at.start / BLOCK..at.end.div_ceil(BLOCK);
        for (n, block) in blocks.clone().zip(&mut self.0[blocks]) {
            let first = n * BLOCK;
            let part = at.start.max(first) - first..at.end.min(first + BLOCK) - first;
            block.change(part, &f);
        }
    }
}

/// A page open for the stores of one instruction.
pub struct Open<'a> {
    page: MutexGuard<'a, Page>,
    id: u32,
    each: u32,
}

impl Open<'_> {
    /// Notes a store to the bytes `at` of the array, which are in the page.
    pub fn store(&mut self, at: Range<usize>, changed: bool) {
        let first = at.start % PAGE;
        self.page.change(first..first + at.len(), |place| {
            place.changed |= changed;
            place.differs |= changed && place.stores[0] != NONE;
            add(&mut place.stores, self.id, self.each);
        });
    }
}

/// Adds visitor `id`.
fn add([low, high]: &mut Visitors, id: u32, each: u32) {
    let old = *low;
    if old == NONE {
        *low = id;
        return;
    }
    *low = old.min(id);
    if id / each == old / each {
        return;
    }
    // Without a highest the lowest is that too.
    *high = match *high {
        last if last == NONE || last / each == old / each => old.max(id),
        last if id / each == last / each => last.min(id),
        last => last.max(id),
    };
}

/// Workgroups that race at a pair of instructions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clash {
    /// The array.
    pub array: usize,
    /// The first byte.
    pub offset: u64,
    /// How many bytes.
    pub bytes: u64,
    /// The steps of the store and of the other access.
    pub steps: [u32; 2],
    /// The workgroups there.
    pub groups: [u32; 2],
}

impl Crowd {
    /// One for an array of `bytes` bytes, for `groups` workgroups of a program of `steps` steps.
    pub fn new(bytes: u64, groups: u64, steps: usize) -> Crowd {
        // (With too many of both, the last instructions go under one number.)
        let each = (steps as u64)
            .min(u64::from(u32::MAX) / (groups + 1))
            .max(1);
        let pages = bytes.div_ceil(PAGE as u64);
        Crowd {
            pages: (0..pages).map(|_| Mutex::default()).collect(),
            each: each as u32,
        }
    }

    /// The number of an instruction of a workgroup.
    fn visitor(&self, group: u32, step: u32) -> u32 {
        (group + 1) * self.each + step.min(self.each - 1)
    }

    fn lock(&self, page: usize) -> MutexGuard<'_, Page> {
        self.pages[page]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The page `page`, for stores of step `step` of workgroup `group`. What is stored and who stored
    /// it stay together: a page is one thread's at a time.
    pub fn open(&self, page: usize, [group, step]: [u32; 2]) -> Open<'_> {
        Open {
            page: self.lock(page),
            id: self.visitor(group, step),
            each: self.each,
        }
    }

    /// The races in array `array`.
    pub fn clashes(&self, array: usize) -> Vec<Clash> {
        let mut found = BTreeMap::new();
        let apart = |a: u32, b: u32| a / self.each != b / self.each;
        for n in 0..self.pages.len() {
            let page = self.lock(n);
            let places = page.0.iter().enumerate().flat_map(|(n, block)| {
                let bytes = BLOCK / block.places().len();
                let at = (n * BLOCK..).step_by(bytes);
                at.zip(block.places()).map(move |x| (x, bytes))
            });
            for ((from, place), bytes) in places.filter(|x| x.0 .1.changed) {
                let some = |all: Visitors| all.into_iter().filter(|id| *id != NONE);
                let pairs = some(place.stores).flat_map(|store| {
                    let stores = some(place.stores).filter(|_| place.differs);
                    let others = some(place.reads).chain(stores);
                    others.map(move |other| [store, other])
                });
                let Some(pair) = pairs.filter(|[a, b]| apart(*a, *b)).min() else {
                    continue;
                };
                let steps = pair.map(|x| x % self.each);
                let clash = found.entry(steps).or_insert(Clash {
                    array,
                    offset: (n * PAGE + from) as u64,
                    bytes: 0,
                    steps,
                    groups: pair.map(|x| x / self.each - 1),
                });
                clash.bytes += bytes as u64;
            }
        }
        found.into_values().collect()
    }
}

/// Adds what workgroup `group` read to the arrays' visitors, but for what it had stored before.
pub fn gather(crowds: &[Crowd], order: &Order, group: u32) {
    order.outside(|ground, page, shift, runs| {
        let Some(crowd) = (ground as usize).checked_sub(1).map(|k| &crowds[k]) else {
            return;
        };
        if runs.is_empty() {
            return;
        }
        let mut page = crowd.lock(page);
        for (run, step) in runs {
            let id = crowd.visitor(group, *step);
            page.change(run.start << shift..run.end << shift, |place| {
                add(&mut place.reads, id, crowd.each);
            });
        }
    });
}

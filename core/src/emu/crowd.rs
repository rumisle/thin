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
const NONE: u32 = u32::MAX;
/// A store changed the place.
const CHANGED: u8 = 1;
/// A store changed what had been stored there.
const DIFFERS: u8 = 2;

/// Who touched one array.
#[derive(Debug)]
pub struct Crowd {
    pages: Vec<Mutex<Page>>,
    /// How many instructions a workgroup is told apart by: a visitor is its workgroup times this,
    /// plus the instruction.
    each: u32,
}

/// The lowest and the highest visitor of each place; the highest only once there are two
/// workgroups.
#[derive(Debug, Default)]
struct Visitors([Vec<u32>; 2]);

#[derive(Debug, Default)]
struct Page {
    /// How often places of 4 bytes were split in half.
    halved: u32,
    stores: Visitors,
    reads: Visitors,
    flags: Vec<u8>,
}

impl Visitors {
    #[inline(always)]
    fn add(&mut self, places: Range<usize>, id: u32, each: u32) {
        let [low, high] = &mut self.0;
        let some = &mut low[places.clone()];
        if some.iter().fold(true, |all, x| all & (*x == NONE)) {
            return some.fill(id);
        }
        for place in places {
            let old = low[place];
            if old == NONE {
                low[place] = id;
            } else if old != id {
                Visitors::another(low, high, place, id, each);
            }
        }
    }

    /// Adds one to a place that has some.
    fn another(low: &mut [u32], high: &mut Vec<u32>, place: usize, id: u32, each: u32) {
        let old = low[place];
        if id / each == old / each {
            low[place] = old.min(id);
            return;
        }
        if high.is_empty() {
            high.resize(low.len(), NONE);
        }
        // Without a highest the lowest is that too.
        let last = Some(high[place]).filter(|last| *last != NONE && last / each != old / each);
        high[place] = match last {
            None => old.max(id),
            Some(last) if id / each == last / each => last.min(id),
            Some(last) => last.max(id),
        };
        low[place] = old.min(id);
    }

    fn halve(&mut self) {
        for all in &mut self.0 {
            *all = all.iter().flat_map(|x| [*x; 2]).collect();
        }
    }

    /// Those of a place: two at most.
    fn at(&self, place: usize) -> impl Iterator<Item = u32> + '_ {
        let known = self.0.iter().filter_map(move |all| all.get(place));
        known.copied().filter(|id| *id != NONE)
    }
}

impl Page {
    /// Splits the places until none has more than `1 << shift` bytes.
    fn split(&mut self, shift: u32) {
        while 2 - self.halved > shift {
            self.stores.halve();
            self.reads.halve();
            self.flags = self.flags.iter().flat_map(|x| [*x; 2]).collect();
            self.halved += 1;
        }
    }

    fn places(&self) -> usize {
        (PAGE / 4) << self.halved
    }
}

/// A page open for the stores of one instruction.
pub struct Open<'a> {
    page: MutexGuard<'a, Page>,
    id: u32,
    each: u32,
}

impl Open<'_> {
    /// Notes a store to the bytes `at` of the array, which are whole places of the page.
    pub fn store(&mut self, at: Range<usize>, changed: bool) {
        let (page, first) = (&mut *self.page, at.start % PAGE);
        let shift = 2 - page.halved;
        let places = first >> shift..(first + at.len()) >> shift;
        if changed {
            let before = &page.stores.0[0][places.clone()];
            for (flags, before) in page.flags[places.clone()].iter_mut().zip(before) {
                *flags |= CHANGED | (DIFFERS * u8::from(*before != NONE));
            }
        }
        page.stores.add(places, self.id, self.each);
    }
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
            .min(u64::from(u32::MAX) / groups.max(1))
            .max(1);
        let pages = bytes.div_ceil(PAGE as u64);
        Crowd {
            pages: (0..pages).map(|_| Mutex::default()).collect(),
            each: each as u32,
        }
    }

    /// The number of an instruction of a workgroup.
    fn visitor(&self, group: u32, step: u32) -> u32 {
        group * self.each + step.min(self.each - 1)
    }

    fn lock(&self, page: usize) -> MutexGuard<'_, Page> {
        self.pages[page]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The page `page`, for stores of step `step` of workgroup `group` to places of `1 << shift`
    /// bytes. What is stored and who stored it stay together: a page is one thread's at a time.
    pub fn open(&self, page: usize, shift: u32, [group, step]: [u32; 2]) -> Open<'_> {
        let mut page = self.lock(page);
        page.split(shift);
        if page.flags.is_empty() {
            page.flags = vec![0; page.places()];
            page.stores.0[0] = vec![NONE; page.places()];
        }
        Open {
            page,
            id: self.visitor(group, step),
            each: self.each,
        }
    }

    /// The races in array `array`.
    pub fn clashes(&self, array: usize) -> Vec<Clash> {
        let mut found = BTreeMap::new();
        for (n, page) in self.pages.iter().enumerate() {
            let page = page.lock().unwrap_or_else(PoisonError::into_inner);
            let one = page.stores.0[1].is_empty() && page.reads.0[0].is_empty();
            if page.flags.is_empty() || one {
                continue;
            }
            let bytes = 4 >> page.halved;
            for (place, flags) in page.flags.iter().enumerate().filter(|x| *x.1 != 0) {
                let apart = |a: u32, b: u32| a / self.each != b / self.each;
                let pairs = page.stores.at(place).flat_map(|store| {
                    let stores = page.stores.at(place).filter(|_| flags & DIFFERS != 0);
                    let others = page.reads.at(place).chain(stores);
                    others.map(move |other| [store, other])
                });
                let Some(pair) = pairs.filter(|[a, b]| apart(*a, *b)).min() else {
                    continue;
                };
                let steps = pair.map(|x| x % self.each);
                let clash = found.entry(steps).or_insert(Clash {
                    array,
                    offset: (n * PAGE + place * bytes) as u64,
                    bytes: 0,
                    steps,
                    groups: pair.map(|x| x / self.each),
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
        page.split(shift);
        if page.reads.0[0].is_empty() {
            page.reads.0[0] = vec![NONE; page.places()];
        }
        let finer = shift - (2 - page.halved);
        for (run, step) in runs {
            let id = crowd.visitor(group, *step);
            page.reads
                .add(run.start << finer..run.end << finer, id, crowd.each);
        }
    });
}

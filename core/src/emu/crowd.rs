//! Races between workgroups that nothing can order, whichever ran first.
//!
//! A place remembers the lowest and the highest workgroup that stored it, and that read it; whether
//! a store changed it; and whether one changed what another had stored. All of this is the same in
//! every order of the workgroups, and so is what it says at the end: two of them race where a
//! store changed the place and one of them read it, or where they stored different values.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::memory::{self, Words};
use super::order::{Order, PAGE};

/// Nobody.
const NONE: u32 = u32::MAX;
/// The place was changed.
const CHANGED: u8 = 1;
/// It was changed after a store.
const DIFFERS: u8 = 2;

/// Who touched one array.
#[derive(Debug)]
pub struct Crowd {
    pages: Vec<Mutex<Page>>,
    /// How many instructions a workgroup is told apart by: a visitor is its workgroup times this,
    /// plus the instruction.
    each: u32,
}

/// The lowest and the highest visitor of each place. The highest are kept only once there are two
/// workgroups.
#[derive(Debug, Default)]
pub struct Visitors([Vec<u32>; 2]);

/// Who touched the places of a page.
#[derive(Debug, Default)]
pub struct Page {
    /// How far places of 4 bytes were split in half.
    halved: u32,
    stores: Visitors,
    reads: Visitors,
    flags: Vec<u8>,
}

impl Visitors {
    fn add(&mut self, place: usize, places: usize, id: u32, each: u32) {
        let [low, high] = &mut self.0;
        if low.is_empty() {
            *low = vec![NONE; places];
        }
        let old = low[place];
        let (group, first) = (id / each, old / each);
        if old == NONE || group == first {
            low[place] = old.min(id);
            return;
        }
        if high.is_empty() {
            *high = low.clone();
        }
        // The lowest is the highest too where nobody else came.
        let last = match high[place] {
            NONE => first,
            last => last / each,
        };
        if last == first {
            high[place] = old.max(id);
        } else if group > last {
            high[place] = id;
        } else if group == last {
            high[place] = high[place].min(id);
        }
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
    fn halve(&mut self, halved: u32) {
        while self.halved < halved {
            self.stores.halve();
            self.reads.halve();
            self.flags = self.flags.iter().flat_map(|x| [*x; 2]).collect();
            self.halved += 1;
        }
    }

    /// The places of the bytes `at..at + bytes`, both in this page.
    fn places(&mut self, at: usize, bytes: usize) -> std::ops::Range<usize> {
        self.halve(2 - (at | bytes).trailing_zeros().min(2));
        let shift = 2 - self.halved;
        at >> shift..(at + bytes) >> shift
    }

    fn store(&mut self, at: usize, bytes: usize, id: u32, each: u32, changed: bool) {
        let range = self.places(at, bytes);
        let n = (PAGE / 4) << self.halved;
        self.flags.resize(n, 0);
        for place in range {
            if changed {
                let before = self.stores.at(place).next().is_some();
                self.flags[place] |= if before { CHANGED | DIFFERS } else { CHANGED };
            }
            self.stores.add(place, n, id, each);
        }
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

/// The page a wave's stores are in, held from one lane to the next.
pub type Held<'a> = Option<(usize, MutexGuard<'a, Page>)>;

impl Crowd {
    /// One for an array of `bytes` bytes, for `groups` workgroups of a program of `steps` steps.
    pub fn new(bytes: u64, groups: u64, steps: usize) -> Crowd {
        // (With too many of both, the last instructions go under one number.)
        let each = (steps as u64)
            .min(u64::from(u32::MAX) / groups.max(1))
            .max(1);
        Crowd {
            pages: (0..bytes.div_ceil(PAGE as u64))
                .map(|_| Mutex::default())
                .collect(),
            each: each as u32,
        }
    }

    /// The number of an instruction of a workgroup.
    pub fn visitor(&self, group: u32, step: u32) -> u32 {
        group * self.each + step.min(self.each - 1)
    }

    fn lock(&self, page: usize) -> MutexGuard<'_, Page> {
        self.pages[page]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Stores as [`memory::store`] does, at byte `at` of the array and `at + skew` of `words`.
    pub fn store<'a>(
        &'a self,
        held: &mut Held<'a>,
        words: &Words,
        [at, skew]: [usize; 2],
        bytes: usize,
        x: u32,
        id: u32,
    ) -> bool {
        let page = at / PAGE;
        if held.as_ref().is_none_or(|h| h.0 != page) {
            *held = None; // (one lock at a time)
            *held = Some((page, self.lock(page)));
        }
        let changed = memory::store(words, at + skew, bytes, x);
        let here = bytes.min(PAGE - at % PAGE); // the rest is in the next page
        if let Some((_, page)) = held {
            page.store(at % PAGE, here, id, self.each, changed);
        }
        if here < bytes {
            self.lock(page + 1)
                .store(0, bytes - here, id, self.each, changed);
        }
        changed
    }
}

/// Adds what `group` read to the arrays' visitors, but for what it had stored itself.
pub fn gather(crowds: &[Crowd], order: &Order, group: u32) {
    let mut held: Held = None;
    let mut last = usize::MAX;
    order.outside(|(ground, at), bytes, step| {
        let Some(crowd) = (ground as usize).checked_sub(1).map(|k| &crowds[k]) else {
            return;
        };
        let (at, key) = (at as usize, at as usize / PAGE + ((ground as usize) << 48));
        if key != last {
            held = None;
            held = Some((at / PAGE, crowd.lock(at / PAGE)));
            last = key;
        }
        let Some((_, page)) = &mut held else { return };
        let n = |page: &Page| (PAGE / 4) << page.halved;
        for place in page.places(at % PAGE, bytes) {
            let places = n(page);
            page.reads
                .add(place, places, crowd.visitor(group, step), crowd.each);
        }
    });
}

impl Crowd {
    /// The races in array `array`.
    pub fn clashes(&self, array: usize) -> Vec<Clash> {
        let mut found = BTreeMap::new();
        for (n, page) in self.pages.iter().enumerate() {
            let page = page.lock().unwrap_or_else(PoisonError::into_inner);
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

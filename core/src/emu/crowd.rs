//! Races between workgroups that nothing can order, whichever ran first.
//!
//! A place remembers the lowest and the highest workgroup that stored it, and that read it; whether
//! a store changed it; and whether one changed what had been stored. All of this is the same in
//! every order of the workgroups, and so is what it says at the end: two of them race where a
//! store changed the place and one of them read it, or where they stored different values.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::ops::Range;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::blocks::{Blocks, PAGE};
use super::order::{self, Order};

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

/// Who touched the bytes of a page: those stored and those read apart, as most are only one of them.
#[derive(Debug, Default)]
struct Page {
    stores: Blocks<Stores>,
    reads: Blocks<Visitors>,
}

/// The stores of a byte.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Stores {
    who: Visitors,
    /// A store changed it.
    changed: bool,
    /// A store changed what had been stored there.
    differs: bool,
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
        let stores = &mut self.page.stores;
        let Ok(()) = stores.change(first..first + at.len(), |_, mut stores| {
            stores.changed |= changed;
            stores.differs |= changed && stores.who[0] != NONE;
            add(&mut stores.who, self.id, self.each);
            Ok::<_, Infallible>(stores)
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

    /// A store of a byte and what it races with.
    fn pair(&self, stores: Stores, reads: Visitors) -> Option<[u32; 2]> {
        if !stores.changed {
            return None;
        }
        let apart = |a: u32, b: u32| a / self.each != b / self.each;
        let some = |all: Visitors| all.into_iter().filter(|id| *id != NONE);
        let pairs = some(stores.who).flat_map(|store| {
            let others = some(reads).chain(some(stores.who).filter(|_| stores.differs));
            others.map(move |other| [store, other])
        });
        pairs.filter(|[a, b]| apart(*a, *b)).min()
    }

    /// The races in array `array`.
    pub fn clashes(&self, array: usize) -> Vec<Clash> {
        let mut found = BTreeMap::new();
        for n in 0..self.pages.len() {
            let page = self.lock(n);
            for (run, stores) in page.stores.runs().filter(|x| x.1.changed) {
                let mut to = run.start;
                while to < run.end {
                    let at = to;
                    let (end, reads) = page.reads.from(at);
                    to = end.min(run.end);
                    let Some(pair) = self.pair(*stores, reads) else {
                        continue;
                    };
                    let steps = pair.map(|x| x % self.each);
                    let clash = found.entry(steps).or_insert(Clash {
                        array,
                        offset: (n * PAGE + at) as u64,
                        bytes: 0,
                        steps,
                        groups: pair.map(|x| x / self.each - 1),
                    });
                    clash.bytes += (to - at) as u64;
                }
            }
        }
        found.into_values().collect()
    }
}

/// Whether workgroups race at `place`.
pub fn clash(crowds: &[Crowd], (ground, byte): order::Place) -> bool {
    let array = (ground as usize).checked_sub(1);
    let Some(crowd) = array.and_then(|k| crowds.get(k)) else {
        return false;
    };
    let (page, byte) = (byte as usize / PAGE, byte as usize % PAGE);
    let page = crowd.lock(page);
    let (stores, reads) = (page.stores.from(byte).1, page.reads.from(byte).1);
    crowd.pair(stores, reads).is_some()
}

/// Adds what workgroup `group` read to the arrays' visitors, but for what it had stored before.
pub fn gather(crowds: &[Crowd], order: &Order, group: u32) {
    order.outside(|array, page, runs| {
        let Some(crowd) = crowds.get(array) else {
            return;
        };
        if runs.is_empty() {
            return;
        }
        let mut page = crowd.lock(page);
        for (at, step) in runs {
            let id = crowd.visitor(group, *step);
            let Ok(()) = page.reads.change(at.clone(), |_, mut reads| {
                add(&mut reads, id, crowd.each);
                Ok::<_, Infallible>(reads)
            });
        }
    });
}

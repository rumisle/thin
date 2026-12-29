//! What waves know of each other: how far each of them has got.

use std::rc::Rc;

use super::order::Id;
use crate::table::COUNTERS;

/// How far a wave has got.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Clock {
    /// By counter: its accesses below this one have landed.
    pub landed: [Id; COUNTERS],
    /// Its stores below this one are written back, as far as the agent and as far as the system.
    pub written: [Id; 2],
    /// The store of its that another wave learned this by.
    pub flag: Id,
}

impl Clock {
    fn join(&mut self, other: &Clock) {
        let most = |a: &mut Id, b: Id| *a = (*a).max(b);
        (0..COUNTERS).for_each(|c| most(&mut self.landed[c], other.landed[c]));
        (0..2).for_each(|n| most(&mut self.written[n], other.written[n]));
        most(&mut self.flag, other.flag);
    }

    fn has(&self, other: &Clock) -> bool {
        let mut both = *self;
        both.join(other);
        both == *self
    }
}

/// A clock of each wave. Those who know the same share it.
#[derive(Clone, Debug, Default)]
pub struct Known(Rc<Clocks>);

/// The clocks of the waves from `first` on: of one that nobody told of, zeros.
#[derive(Clone, Debug, Default)]
struct Clocks {
    first: usize,
    all: Vec<Clock>,
}

impl Clocks {
    fn end(&self) -> usize {
        self.first + self.all.len()
    }

    /// Whether `other` adds nothing to this.
    fn has(&self, other: &Clocks) -> bool {
        if other.all.is_empty() {
            return true;
        }
        self.first <= other.first
            && other.end() <= self.end()
            && (self.all[other.first - self.first..].iter().zip(&other.all)).all(|(a, b)| a.has(b))
    }
}

impl Known {
    /// The clock of one wave.
    pub fn of(wave: u32, clock: Clock) -> Known {
        Known(Rc::new(Clocks {
            first: wave as usize,
            all: vec![clock],
        }))
    }

    /// What is known of `wave`.
    pub fn get(&self, wave: u32) -> Option<&Clock> {
        let n = (wave as usize).checked_sub(self.0.first)?;
        self.0
            .all
            .get(n)
            .filter(|clock| **clock != Clock::default())
    }

    /// Whether nobody learned anything between them.
    pub fn is(&self, other: &Known) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// Learns what `other` has.
    pub fn join(&mut self, other: &Known) {
        if self.is(other) || self.0.has(&other.0) {
            return;
        }
        if other.0.has(&self.0) {
            *self = other.clone();
            return;
        }
        let (mine, other) = (Rc::make_mut(&mut self.0), &*other.0);
        let before = mine.first.saturating_sub(other.first);
        mine.all
            .splice(..0, std::iter::repeat_n(Clock::default(), before));
        mine.first -= before;
        let end = mine.end().max(other.end());
        mine.all.resize(end - mine.first, Clock::default());
        let from = &mut mine.all[other.first - mine.first..];
        from.iter_mut().zip(&other.all).for_each(|(a, b)| a.join(b));
    }

    /// This, each wave's clock changed by `f`.
    pub fn map(&self, mut f: impl FnMut(u32, Clock) -> Clock) -> Known {
        let waves = (self.0.first as u32..).zip(&self.0.all);
        Known(Rc::new(Clocks {
            first: self.0.first,
            all: waves.map(|(wave, clock)| f(wave, *clock)).collect(),
        }))
    }
}

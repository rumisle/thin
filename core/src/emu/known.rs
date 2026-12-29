//! What waves know of each other: how far each of them has got.

use std::ops::Range;
use std::rc::Rc;

use super::waves::Id;
use crate::table::{Reach, COUNTERS};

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
    /// Of a wave whose accesses below `id` are all done.
    pub fn all_below(id: Id) -> Clock {
        Clock {
            landed: [id; COUNTERS],
            written: [id; 2],
            flag: 0,
        }
    }

    /// Whether access `id`, which is on these counters, has landed.
    #[inline]
    pub fn has(&self, id: Id, counters: u8) -> bool {
        (0..COUNTERS).all(|c| counters >> c & 1 == 0 || id < self.landed[c])
    }

    /// The stores below `id` are written back as far as `reach`.
    pub fn write_back(&mut self, reach: Reach, id: Id) {
        self.written[0] = id;
        if reach == Reach::System {
            self.written[1] = id;
        }
    }

    fn join(&mut self, other: &Clock) {
        let most = |a: &mut Id, b: Id| *a = (*a).max(b);
        (0..COUNTERS).for_each(|c| most(&mut self.landed[c], other.landed[c]));
        (0..2).for_each(|n| most(&mut self.written[n], other.written[n]));
        most(&mut self.flag, other.flag);
    }
}

/// How many waves' clocks are kept in one piece.
const FEW: usize = 64;
/// The clocks of waves one after another: of one that nobody told of, zeros.
type Few = [Clock; FEW];

/// A clock of each wave. Those who know the same of some waves share that.
#[derive(Clone, Debug, Default)]
pub struct Known(Rc<Clocks>);

/// The clocks from `first` on, by the size of [`FEW`].
#[derive(Clone, Debug, Default)]
struct Clocks {
    first: usize,
    all: Vec<Rc<Few>>,
}

/// What `a` and `b` have together: one of them, if it has it all.
fn join(a: &Rc<Few>, b: &Rc<Few>) -> Rc<Few> {
    if Rc::ptr_eq(a, b) {
        return a.clone();
    }
    let mut both = **a;
    both.iter_mut().zip(&**b).for_each(|(a, b)| a.join(b));
    match both {
        _ if both == **b => b.clone(),
        _ if both == **a => a.clone(),
        _ => Rc::new(both),
    }
}

impl Clocks {
    /// Those of the waves around `n * FEW`.
    fn few(&self, n: usize) -> Option<&Rc<Few>> {
        self.all.get(n.checked_sub(self.first)?)
    }

    fn range(&self) -> Range<usize> {
        self.first..self.first + self.all.len()
    }
}

impl Known {
    /// The clock of one wave.
    pub fn of(wave: u32, clock: Clock) -> Known {
        let mut some = [Clock::default(); FEW];
        some[wave as usize % FEW] = clock;
        Known(Rc::new(Clocks {
            first: wave as usize / FEW,
            all: vec![Rc::new(some)],
        }))
    }

    /// What is known of `wave`.
    #[inline]
    pub fn get(&self, wave: u32) -> Option<&Clock> {
        let clock = &self.0.few(wave as usize / FEW)?[wave as usize % FEW];
        (*clock != Clock::default()).then_some(clock)
    }

    /// Whether nobody learned anything between them.
    pub fn is(&self, other: &Known) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// Learns what `other` has. What is alike then is one, so that it need not be compared again.
    pub fn join(&mut self, other: &Known) {
        let (mine, theirs) = (&self.0, &other.0);
        let same = |n| {
            let pair = mine.few(n).zip(theirs.few(n));
            pair.is_some_and(|(a, b)| Rc::ptr_eq(a, b))
        };
        if self.is(other) || theirs.range().all(same) {
            return;
        }
        if mine.range().all(same) {
            *self = other.clone();
            return;
        }
        let nobody = Rc::new([Clock::default(); FEW]);
        let first = mine.first.min(theirs.first);
        let all = (first..mine.range().end.max(theirs.range().end)).map(|n| {
            match (mine.few(n), theirs.few(n)) {
                (Some(a), Some(b)) => join(a, b),
                (a, b) => a.or(b).unwrap_or(&nobody).clone(),
            }
        });
        self.0 = Rc::new(Clocks {
            first,
            all: all.collect(),
        });
    }

    /// This, the clock of each wave that is known changed by `f`.
    pub fn map(&self, f: impl Fn(u32, Clock) -> Clock) -> Known {
        let mut new = (*self.0).clone();
        for (n, few) in self.0.range().zip(&mut new.all) {
            let mut changed = **few;
            let known = (0..).zip(&mut changed);
            for (k, clock) in known.filter(|x| *x.1 != Clock::default()) {
                *clock = f((n * FEW) as u32 + k, *clock);
            }
            if changed != **few {
                *few = Rc::new(changed);
            }
        }
        Known(Rc::new(new))
    }
}

/// What a wave knows of others, and what of it the caches that it shares with its workgroup were
/// cleared of since: the vector caches past its own, and the scalar cache.
#[derive(Clone, Debug, Default)]
pub struct View {
    /// What it knows.
    pub knows: Known,
    /// And its caches.
    pub clean: [Known; 2],
    /// Its workgroup, in the order that they entered.
    pub group: u32,
}

impl View {
    /// That of a workgroup whose waves know this and have clean caches.
    pub fn new(group: u32, known: &Known) -> View {
        View {
            knows: known.clone(),
            clean: [known.clone(), known.clone()],
            group,
        }
    }

    /// Learns what `other` has; of the caches, if they are the same ones.
    pub fn join(&mut self, other: &View) {
        self.knows.join(&other.knows);
        let caches = self.clean.iter_mut().zip(&other.clean);
        let same = self.group == other.group;
        caches.filter(|_| same).for_each(|(a, b)| a.join(b));
    }

    /// Whether nobody learned anything between them.
    pub fn is(&self, other: &View) -> bool {
        self.knows.is(&other.knows) && (0..2).all(|n| self.clean[n].is(&other.clean[n]))
    }
}

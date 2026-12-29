//! What the places of a page of memory remember, in as little room as says it.

use std::ops::Range;

/// How many bytes a page has.
pub const PAGE: usize = 4096;
/// And a block of it.
pub const BLOCK: usize = 128;

/// What each byte of a page remembers.
#[derive(Debug, Default)]
pub struct Blocks<T> {
    blocks: Vec<Block<T>>,
    /// The bytes that anybody touched are among these.
    used: Range<usize>,
    /// The places of the blocks that have some of their own.
    places: Vec<T>,
}

/// A block, and what it remembers. (Most were touched as a whole.)
#[derive(Clone, Copy, Debug, Default)]
struct Block<T> {
    /// What all its bytes do; else its places do, of 16 bytes, 4 or 1.
    alike: Option<T>,
    /// Where those are, and how many; they stay its own when it has no use for them.
    from: usize,
    count: usize,
}

impl<T: Copy + Default + PartialEq> Block<T> {
    /// What its places remember: one if they are alike.
    fn places<'a>(&'a self, all: &'a [T]) -> &'a [T] {
        match &self.alike {
            Some(one) => std::slice::from_ref(one),
            None => &all[self.from..][..self.count],
        }
    }

    /// Gives it `count` places of its own at least.
    fn split(&mut self, count: usize, all: &mut Vec<T>) {
        let had = self.places(all).len();
        if had >= count {
            return;
        }
        let old = *self;
        if self.count < count {
            (self.from, self.count) = (all.len(), count);
            all.resize(all.len() + count, T::default());
        }
        match old.alike {
            Some(one) => all[self.from..][..self.count].fill(one),
            None => (0..count).for_each(|n| all[self.from + n] = all[old.from + n * had / count]),
        }
        self.alike = None;
    }
}

impl<T: Copy + Default + PartialEq> Blocks<T> {
    /// Changes what the bytes `at` remember: `f` is given bytes of a block that remember the same,
    /// and what.
    pub fn change<E>(
        &mut self,
        at: Range<usize>,
        mut f: impl FnMut(Range<usize>, T) -> Result<T, E>,
    ) -> Result<(), E> {
        if self.blocks.is_empty() {
            let new = Block {
                alike: Some(T::default()),
                ..Block::default()
            };
            self.blocks = vec![new; PAGE / BLOCK];
        }
        let touched = at.start / BLOCK..at.end.div_ceil(BLOCK);
        self.used = match self.used.is_empty() {
            true => at.clone(),
            false => self.used.start.min(at.start)..self.used.end.max(at.end),
        };
        let ends = at.start | at.end;
        let bytes = [16, 4, 1].into_iter().find(|bytes| ends % bytes == 0);
        let count = BLOCK / bytes.unwrap_or(1);
        for n in touched {
            let (block, first) = (&mut self.blocks[n], n * BLOCK);
            let part = at.start.max(first)..at.end.min(first + BLOCK);
            if let (Some(one), BLOCK) = (&mut block.alike, part.len()) {
                *one = f(part, *one)?;
                continue;
            }
            block.split(count, &mut self.places);
            let places = &mut self.places[block.from..][..block.count];
            let bytes = BLOCK / places.len();
            let mut from = part.start;
            let some = (part.start - first) / bytes..(part.end - first) / bytes;
            let changed = some.start;
            for alike in places[some].chunk_by_mut(|a, b| a == b) {
                let to = from + alike.len() * bytes;
                alike.fill(f(from..to, alike[0])?);
                from = to;
            }
            let one = places[0];
            if places[changed] == one && places.iter().all(|place| *place == one) {
                block.alike = Some(one);
            }
        }
        Ok(())
    }

    /// What byte `at` remembers, and up to where those after it do too.
    pub fn from(&self, at: usize) -> (usize, T) {
        if !self.used.contains(&at) {
            let to = if at < self.used.start {
                self.used.start
            } else {
                PAGE
            };
            return (to, T::default());
        }
        let places = self.blocks[at / BLOCK].places(&self.places);
        let bytes = BLOCK / places.len();
        let rest = &places[at % BLOCK / bytes..];
        let alike = rest.iter().take_while(|place| **place == rest[0]).count();
        ((at / bytes + alike) * bytes, rest[0])
    }

    /// The bytes that anybody touched, and some others, and what they remember, in runs.
    pub fn runs(&self) -> impl Iterator<Item = (Range<usize>, &T)> {
        self.touched().flat_map(|n| {
            let places = self.blocks[n].places(&self.places);
            let bytes = BLOCK / places.len();
            // (To look at a block for one place takes longer than all else about that.)
            let first = n * BLOCK;
            let from = self.used.start.saturating_sub(first) / bytes;
            let to = places.len().min((self.used.end - first).div_ceil(bytes));
            let mut at = first + from * bytes;
            places[from..to].chunk_by(|a, b| a == b).map(move |alike| {
                let from = at;
                at += alike.len() * bytes;
                (from..at, &alike[0])
            })
        })
    }

    /// The blocks that anybody touched, and some between.
    pub fn touched(&self) -> Range<usize> {
        self.used.start / BLOCK..self.used.end.div_ceil(BLOCK)
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        let touched = self.touched();
        for block in &mut self.blocks[touched] {
            *block = Block {
                alike: Some(T::default()),
                ..Block::default()
            };
        }
        self.used = 0..0;
        self.places.clear();
    }
}

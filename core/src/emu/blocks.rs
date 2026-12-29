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
    /// Those that anybody touched are among these.
    used: Range<usize>,
    /// The places of the blocks that have some of their own.
    places: Vec<T>,
}

/// A block, and what it remembers. (Most were touched as a whole.)
#[derive(Clone, Copy, Debug, Default)]
struct Block<T> {
    /// What all its bytes do; else its places do, of 4 bytes or of 1.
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
        for n in 0..self.count {
            all[self.from + n] = old
                .alike
                .unwrap_or_else(|| all[old.from + n * had / self.count]);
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
            true => touched.clone(),
            false => self.used.start.min(touched.start)..self.used.end.max(touched.end),
        };
        let whole = (at.start | at.end) % 4 == 0;
        for n in touched {
            let (block, first) = (&mut self.blocks[n], n * BLOCK);
            let part = at.start.max(first)..at.end.min(first + BLOCK);
            if let (Some(one), BLOCK) = (&mut block.alike, part.len()) {
                *one = f(part, *one)?;
                continue;
            }
            block.split(if whole { BLOCK / 4 } else { BLOCK }, &mut self.places);
            let places = &mut self.places[block.from..][..block.count];
            let bytes = BLOCK / places.len();
            let mut from = part.start;
            let some = (part.start - first) / bytes..(part.end - first) / bytes;
            for alike in places[some].chunk_by_mut(|a, b| a == b) {
                let to = from + alike.len() * bytes;
                alike.fill(f(from..to, alike[0])?);
                from = to;
            }
            let one = places[0];
            if places.iter().all(|place| *place == one) {
                block.alike = Some(one);
            }
        }
        Ok(())
    }

    /// The bytes that anybody touched, and some others, and what they remember, in runs.
    pub fn runs(&self) -> impl Iterator<Item = (Range<usize>, &T)> {
        self.used.clone().flat_map(|n| {
            let places = self.blocks[n].places(&self.places);
            let mut to = n * BLOCK;
            places.chunk_by(|a, b| a == b).map(move |alike| {
                let from = to;
                to += alike.len() * BLOCK / places.len();
                (from..to, &alike[0])
            })
        })
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        for block in &mut self.blocks[std::mem::take(&mut self.used)] {
            *block = Block {
                alike: Some(T::default()),
                ..Block::default()
            };
        }
        self.places.clear();
    }
}

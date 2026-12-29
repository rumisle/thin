//! What the places of a page of memory remember, in as little room as says it.

use std::ops::Range;

/// How many bytes a page has.
pub const PAGE: usize = 4096;
/// And a block of it.
pub const BLOCK: usize = 128;

/// What each byte of a page remembers.
#[derive(Debug, Default)]
pub struct Blocks<T>(Vec<Block<T>>);

/// What the places of a block remember. (Most blocks were touched as a whole.)
#[derive(Clone, Debug)]
enum Block<T> {
    /// All the same.
    Alike(T),
    /// These, of 4 bytes or of 1.
    Places(Box<[T]>),
}

impl<T: Copy + Default + PartialEq> Block<T> {
    fn places(&self) -> &[T] {
        match self {
            Block::Alike(place) => std::slice::from_ref(place),
            Block::Places(places) => places,
        }
    }

    /// Splits it until bytes `at` are whole places.
    fn split(&mut self, at: &Range<usize>) {
        let old = self.places();
        let count = match (at.start | at.end) % 4 {
            _ if at.len() == BLOCK => 1,
            0 => BLOCK / 4,
            _ => BLOCK,
        };
        if old.len() < count {
            let spread = |place: &T| std::iter::repeat_n(*place, count / old.len());
            *self = Block::Places(old.iter().flat_map(spread).collect());
        }
    }

    /// See [`Blocks::change`]; the bytes `at` are of the block, which starts at `first`.
    fn change<E>(
        &mut self,
        first: usize,
        at: Range<usize>,
        f: &mut impl FnMut(Range<usize>, T) -> Result<T, E>,
    ) -> Result<(), E> {
        self.split(&at);
        let places = match self {
            Block::Alike(place) => {
                *place = f(first..first + BLOCK, *place)?;
                return Ok(());
            }
            Block::Places(places) => places,
        };
        let bytes = BLOCK / places.len();
        let mut from = at.start / bytes;
        for alike in places[from..at.end / bytes].chunk_by_mut(|a, b| a == b) {
            let to = from + alike.len();
            alike.fill(f(first + from * bytes..first + to * bytes, alike[0])?);
            from = to;
        }
        let one = places[0];
        if places.iter().all(|place| *place == one) {
            *self = Block::Alike(one);
        }
        Ok(())
    }
}

impl<T: Copy + Default + PartialEq> Blocks<T> {
    /// Changes what the bytes `at` remember: `f` is given bytes that remember the same, and what.
    pub fn change<E>(
        &mut self,
        at: Range<usize>,
        mut f: impl FnMut(Range<usize>, T) -> Result<T, E>,
    ) -> Result<(), E> {
        if self.0.is_empty() {
            self.0 = vec![Block::Alike(T::default()); PAGE / BLOCK];
        }
        let blocks = at.start / BLOCK..at.end.div_ceil(BLOCK);
        for (n, block) in blocks.clone().zip(&mut self.0[blocks]) {
            let first = n * BLOCK;
            let part = at.start.max(first) - first..at.end.min(first + BLOCK) - first;
            block.change(first, part, &mut f)?;
        }
        Ok(())
    }

    /// Every byte and what it remembers, in runs; none if nobody touched any.
    pub fn runs(&self) -> impl Iterator<Item = (Range<usize>, &T)> {
        self.0.iter().enumerate().flat_map(|(n, block)| {
            let bytes = BLOCK / block.places().len();
            let mut to = n * BLOCK;
            block.places().chunk_by(|a, b| a == b).map(move |alike| {
                let from = to;
                to += alike.len() * bytes;
                (from..to, &alike[0])
            })
        })
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        self.0.fill(Block::Alike(T::default()));
    }
}

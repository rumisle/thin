//! Per-byte side arrays stored in pages, created only where a value differs
//! from the array's implicit one. A buffer's provenance tags are the main
//! user: most bytes keep the tag they started with, so a buffer costs its
//! data plus the pages actually overwritten.

use crate::tags::{mem_tag, Tag};

/// Bytes a page covers.
pub const PAGE: u64 = 4096;

/// What an absent entry holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Implicit<T> {
    /// The same value everywhere.
    Const(T),
    /// A buffer's own memory tags, `mem_tag(buffer, offset)`.
    MemTag(usize),
}

/// A lazily paged array of `len` entries.
#[derive(Clone, Debug)]
pub struct Paged<T: Copy> {
    len: u64,
    implicit: Implicit<T>,
    pages: Vec<Option<Box<[T]>>>,
}

/// The implicit value of an entry.
pub trait Value: Copy + PartialEq {
    /// `implicit` at offset `o`.
    fn implicit(implicit: Implicit<Self>, o: u64) -> Self;
}

impl Value for Tag {
    fn implicit(implicit: Implicit<Tag>, o: u64) -> Tag {
        match implicit {
            Implicit::Const(t) => t,
            Implicit::MemTag(b) => mem_tag(b, o),
        }
    }
}

impl Value for u32 {
    fn implicit(implicit: Implicit<u32>, _o: u64) -> u32 {
        match implicit {
            Implicit::Const(t) => t,
            Implicit::MemTag(_) => unreachable!("memory tags are i64"),
        }
    }
}

/// No entries; an `i32` / `u64` array's implicit value is 0 until made.
impl<T: Value + Default> Default for Paged<T> {
    fn default() -> Paged<T> {
        Paged::new(0, Implicit::Const(T::default()))
    }
}

impl Value for i32 {
    fn implicit(implicit: Implicit<i32>, _o: u64) -> i32 {
        match implicit {
            Implicit::Const(t) => t,
            Implicit::MemTag(_) => unreachable!("memory tags are i64"),
        }
    }
}

impl Value for u8 {
    fn implicit(implicit: Implicit<u8>, _o: u64) -> u8 {
        match implicit {
            Implicit::Const(t) => t,
            Implicit::MemTag(_) => unreachable!("memory tags are i64"),
        }
    }
}

impl Value for u64 {
    fn implicit(implicit: Implicit<u64>, _o: u64) -> u64 {
        match implicit {
            Implicit::Const(t) => t,
            Implicit::MemTag(_) => unreachable!("memory tags are i64"),
        }
    }
}

impl<T: Value> Paged<T> {
    /// `len` entries, every one implicit.
    pub fn new(len: u64, implicit: Implicit<T>) -> Paged<T> {
        Paged {
            len,
            implicit,
            pages: vec![None; len.div_ceil(PAGE) as usize],
        }
    }

    /// The entry count.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether there are no entries.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Entry `o`; the implicit value past the end.
    pub fn get(&self, o: u64) -> T {
        match self.pages.get((o / PAGE) as usize) {
            Some(Some(p)) => p[(o % PAGE) as usize],
            _ => T::implicit(self.implicit, o),
        }
    }

    /// Entry `o` if it is in range.
    pub fn at(&self, o: u64) -> Option<T> {
        (o < self.len).then(|| self.get(o))
    }

    /// Sets entry `o` (ignored past the end). A page is created only for a
    /// value other than the implicit one.
    pub fn set(&mut self, o: u64, v: T) {
        if o >= self.len {
            return;
        }
        let k = (o / PAGE) as usize;
        if self.pages[k].is_none() {
            if v == T::implicit(self.implicit, o) {
                return;
            }
            let first = k as u64 * PAGE;
            let n = PAGE.min(self.len - first);
            let page: Box<[T]> = (0..n)
                .map(|i| T::implicit(self.implicit, first + i))
                .collect();
            self.pages[k] = Some(page);
        }
        if let Some(p) = &mut self.pages[k] {
            p[(o % PAGE) as usize] = v;
        }
    }

    /// Entries `[o, o + n)` as a vector.
    pub fn slice(&self, o: u64, n: u64) -> Vec<T> {
        (o..(o + n).min(self.len)).map(|i| self.get(i)).collect()
    }

    /// Every entry, as a vector.
    pub fn to_vec(&self) -> Vec<T> {
        self.slice(0, self.len)
    }

    /// Changes every stored entry with `f`; absent pages stay implicit.
    pub fn map_stored(&mut self, mut f: impl FnMut(&mut T)) {
        for p in self.pages.iter_mut().flatten() {
            p.iter_mut().for_each(&mut f);
        }
    }

    /// Pages stored (for budgets).
    pub fn stored_pages(&self) -> usize {
        self.pages.iter().filter(|p| p.is_some()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_implicit_value_stores_no_page() {
        let mut t: Paged<Tag> = Paged::new(3 * PAGE + 5, Implicit::MemTag(2));
        t.set(10, mem_tag(2, 10));
        assert_eq!(t.stored_pages(), 0);
        t.set(PAGE + 1, 7);
        assert_eq!(t.stored_pages(), 1);
        assert_eq!(t.get(PAGE + 1), 7);
        assert_eq!(t.get(PAGE + 2), mem_tag(2, PAGE + 2));
        assert_eq!(t.get(3 * PAGE + 4), mem_tag(2, 3 * PAGE + 4));
        t.set(3 * PAGE + 4, 9);
        assert_eq!(t.get(3 * PAGE + 4), 9);
        assert_eq!(t.at(3 * PAGE + 5), None);
        t.set(3 * PAGE + 5, 1);
        assert_eq!(t.stored_pages(), 2);
    }
}

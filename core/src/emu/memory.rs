//! Global memory: the caller's arrays, used in place, at made-up addresses.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Memory that any thread may read and write, a dword at a time.
pub type Words = [AtomicU32];

/// The dword at byte `at`, wherever that is.
#[inline(always)]
pub fn load(words: &Words, at: usize) -> u32 {
    let (k, shift) = (at / 4, at % 4 * 8);
    let low = words[k].load(Relaxed);
    if shift == 0 {
        return low;
    }
    let high = words.get(k + 1).map_or(0, |w| w.load(Relaxed));
    low >> shift | high << (32 - shift)
}

/// Writes the low `bytes` of `x`, up to four, at byte `at`.
#[inline(always)]
pub fn store(words: &Words, at: usize, bytes: usize, x: u32) {
    let (k, shift) = (at / 4, at % 4 * 8);
    if bytes == 4 && shift == 0 {
        return words[k].store(x, Relaxed);
    }
    let mask = (u32::MAX >> (32 - 8 * bytes)) as u64;
    let (mask, x) = (mask << shift, (u64::from(x) & mask) << shift);
    for (n, word) in words[k..].iter().enumerate().take(2) {
        let (mask, x) = ((mask >> (32 * n)) as u32, (x >> (32 * n)) as u32);
        if mask != 0 {
            word.store(word.load(Relaxed) & !mask | x, Relaxed);
        }
    }
}

/// An array of the launch.
#[derive(Debug)]
pub struct Buffer<'a> {
    /// Its name, as an argument has it.
    pub name: String,
    /// Its made-up address.
    pub base: u64,
    /// Its bytes.
    pub len: u64,
    /// How far into `words` it starts, less than a dword.
    pub skew: usize,
    /// The dwords it lies in.
    pub words: &'a Words,
}

/// Every array of a launch.
#[derive(Debug, Default)]
pub struct Memory<'a> {
    /// In the order of their addresses.
    pub buffers: Vec<Buffer<'a>>,
}

/// Where the first buffer's 4 GiB boundary is.
const FIRST: u64 = 1 << 44;

impl<'a> Memory<'a> {
    /// Adds an array and returns its address. A 4 GiB boundary is in its middle, so that an
    /// address made in 32 bits is wrong for half of it, and unmapped space is around it.
    pub fn add(&mut self, name: &str, words: &'a Words, skew: usize, len: u64) -> u64 {
        let end = self.buffers.last().map_or(FIRST, |b| b.base + b.len);
        let boundary = ((end >> 32) + 2) << 32;
        let base = boundary - (len / 2).next_multiple_of(4096).min(1 << 31);
        self.buffers.push(Buffer {
            name: name.to_owned(),
            base,
            len,
            skew,
            words,
        });
        base
    }

    /// The buffer that `address` is in, or the last one below it.
    pub fn below(&self, address: u64) -> Option<usize> {
        self.buffers
            .partition_point(|b| b.base <= address)
            .checked_sub(1)
    }
}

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

/// Writes the low `bytes` of `x`, up to four, at byte `at`; whether that changed anything.
#[inline(always)]
pub fn store(words: &Words, at: usize, bytes: usize, x: u32) -> bool {
    let (k, shift) = (at / 4, at % 4 * 8);
    if bytes == 4 && shift == 0 {
        let changed = words[k].load(Relaxed) != x;
        if changed {
            words[k].store(x, Relaxed);
        }
        return changed;
    }
    let mask = u64::from(u32::MAX >> (32 - 8 * bytes));
    let (mask, x) = (mask << shift, (u64::from(x) & mask) << shift);
    let mut changed = false;
    for (word, half) in words[k..].iter().zip([0, 32]) {
        let (mask, x) = ((mask >> half) as u32, (x >> half) as u32);
        if mask == 0 {
            continue;
        }
        // Another thread may be writing the bytes beside these.
        let mut old = word.load(Relaxed);
        let put = |old: u32| old & !mask | x;
        while let Err(now) = word.compare_exchange_weak(old, put(old), Relaxed, Relaxed) {
            old = now;
        }
        changed |= old & mask != x;
    }
    changed
}

/// An array of the caller's.
#[derive(Clone, Copy, Debug)]
pub struct Array<'a> {
    /// What messages call it, if it has a name.
    pub name: &'a str,
    /// Its made-up address: [`place`] after the one before it.
    pub at: u64,
    /// The dwords it lies in.
    pub words: &'a Words,
    /// How far into them it starts, less than a dword.
    pub skew: usize,
    /// Its bytes.
    pub len: u64,
    /// Whether nobody may write it.
    pub fixed: bool,
}

/// An array of the launch.
#[derive(Debug)]
pub struct Buffer<'a> {
    /// What messages call it.
    pub name: String,
    /// Its made-up address.
    pub base: u64,
    /// Its bytes.
    pub len: u64,
    /// How far into its words it starts, less than a dword.
    pub skew: usize,
    /// Whether nobody may write it.
    pub fixed: bool,
    words: Held<'a>,
}

/// The dwords a buffer lies in.
#[derive(Debug)]
enum Held<'a> {
    /// The caller's.
    Theirs(&'a Words),
    /// The emulator's own.
    Ours(Vec<AtomicU32>),
}

impl Buffer<'_> {
    /// The dwords it lies in.
    #[inline(always)]
    pub fn words(&self) -> &Words {
        match &self.words {
            Held::Theirs(words) => words,
            Held::Ours(words) => words,
        }
    }
}

/// Every array of a launch.
#[derive(Debug, Default)]
pub struct Memory<'a> {
    /// In the order of their addresses.
    pub buffers: Vec<Buffer<'a>>,
}

/// Where an array of `len` bytes goes, after what ends at `end`. A 4 GiB boundary is in the middle
/// of each, so that an address made in 32 bits is wrong for half of it, and nothing is around it.
pub fn place(end: u64, len: u64) -> u64 {
    let boundary = ((end.max(1 << 44) >> 32) + 2) << 32;
    // As aligned as half of it allows: to a page as the runtime's are, or 16 bytes at least.
    let half = (len / 2).clamp(16, 1 << 31);
    let align = (1 << half.ilog2()).min(4096);
    boundary - half / align * align
}

impl<'a> Memory<'a> {
    /// Adds an array of the caller's, which is after those there are.
    pub fn add(&mut self, a: &Array<'a>, name: String) {
        self.buffers.push(Buffer {
            name,
            base: a.at,
            len: a.len,
            skew: a.skew,
            fixed: a.fixed,
            words: Held::Theirs(a.words),
        });
    }

    /// Adds an array of `len` bytes of 0 and returns its address.
    pub fn own(&mut self, name: &str, len: usize) -> u64 {
        let words = (0..len.div_ceil(4)).map(|_| AtomicU32::new(0));
        let end = self.buffers.last().map_or(0, |b| b.base + b.len);
        let base = place(end, len as u64);
        self.buffers.push(Buffer {
            name: name.to_owned(),
            base,
            len: len as u64,
            skew: 0,
            fixed: false,
            words: Held::Ours(words.collect()),
        });
        base
    }

    /// The buffer that `address` is in, or the last one below it.
    pub fn below(&self, address: u64) -> Option<usize> {
        let after = self.buffers.partition_point(|b| b.base <= address);
        after.checked_sub(1)
    }

    /// Writes `bytes` at `address`, which is in a buffer.
    pub fn write(&self, address: u64, bytes: &[u8]) {
        let b = &self.buffers[self.below(address).expect("a buffer")];
        let at = (address - b.base) as usize + b.skew;
        for (n, byte) in bytes.iter().enumerate() {
            store(b.words(), at + n, 1, u32::from(*byte));
        }
    }
}

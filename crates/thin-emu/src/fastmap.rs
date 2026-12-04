//! Hash maps for the emulator's own tables (addresses, lanes, waves): a
//! multiply-xor hasher with a final 64-bit mix, in place of std's SipHash,
//! whose resistance to chosen keys these tables do not need. The mix spreads
//! aligned addresses over the low bits, which pick the bucket.

use std::hash::{BuildHasherDefault, Hasher};

/// The hasher: each word xored in and multiplied by an odd constant.
#[derive(Clone, Copy, Default)]
pub struct Fast(u64);

const K: u64 = 0x9E37_79B9_7F4A_7C15;

impl Hasher for Fast {
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(w));
        }
    }
    fn write_u8(&mut self, x: u8) {
        self.write_u64(u64::from(x));
    }
    fn write_u16(&mut self, x: u16) {
        self.write_u64(u64::from(x));
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(K);
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
    fn finish(&self) -> u64 {
        // murmur3's fmix64
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^ (h >> 33)
    }
}

/// The builder of [`Fast`] hashers.
pub type Build = BuildHasherDefault<Fast>;
/// A hash map on [`Fast`].
pub type HashMap<K, V> = std::collections::HashMap<K, V, Build>;
/// A hash set on [`Fast`].
pub type HashSet<K> = std::collections::HashSet<K, Build>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_keys_spread_over_the_low_bits() {
        use std::hash::BuildHasher;
        let b = Build::default();
        let mut seen = std::collections::HashSet::new();
        for a in 0..1024u64 {
            seen.insert(b.hash_one(a * 64) & 1023);
        }
        assert!(seen.len() > 600, "{}", seen.len());
    }
}

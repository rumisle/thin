//! What the bits of MODE, of M0 and of some fields stand for.

use std::ops::Range;

use crate::sem::format::{self, Env, Format, Round};

/// The MODE register: how f32 is rounded and its subnormals treated (and bf16's), and how f16 and
/// f64.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mode(pub u32);

impl Mode {
    /// To the nearest even, subnormals kept, and NaNs as IEEE 754 has them.
    pub const DEFAULT: Mode = Mode(0xF0 | Mode::NANS);
    /// The fields arithmetic reads: rounding, subnormals, and the one that keeps an f16 finite.
    pub const FIELDS: u32 = Mode::SATURATE | 0xFF;
    /// The fields of rounding.
    pub const ROUNDS: u32 = 0xF;
    /// The fields of subnormals.
    pub const SUBNORMALS: u32 = 0xF0;
    /// Those of them that keep subnormal results.
    pub const RESULTS: u32 = 0xA0;
    /// CDNA's two of NaNs; other chips do as if they were set.
    pub const NANS: u32 = Mode::CLAMPS | Mode::SIGNALS;
    /// A clamp makes 0 of a NaN.
    pub const CLAMPS: u32 = 1 << 8;
    /// `max` and `min` give a NaN that signals, not the other operand.
    pub const SIGNALS: u32 = 1 << 9;
    /// An f16 that would be infinite, but of an infinity, is the largest number.
    pub const SATURATE: u32 = 1 << 23;
    /// Scalar prefetching is on, which no result shows.
    pub const PREFETCHES: u32 = 1 << 24;
    /// CDNA's that adds [`INDEX`] of M0 to the numbers of the vector registers that [`INDEXED`] says.
    pub const INDEXES: u32 = 1 << 27;
    /// CDNA's that has vector instructions passed over.
    pub const SKIPS: u32 = 1 << 28;

    /// What a kernel's descriptor says of it before the first instruction, by its fields.
    pub const DESCRIBED: &[(&str, u32)] = &[
        ("float_round_mode_32", 0x3),
        ("float_round_mode_16_64", 0xC),
        ("float_denorm_mode_32", 0x30),
        ("float_denorm_mode_16_64", 0xC0),
        ("dx10_clamp", Mode::CLAMPS),
        ("ieee_mode", Mode::SIGNALS),
        ("fp16_overflow", Mode::SATURATE),
    ];

    /// This, with subnormal operands kept.
    pub const fn kept(self) -> Mode {
        Mode(self.0 | 0x50)
    }

    /// Whether arithmetic is as the host does it.
    #[inline(always)]
    pub const fn is_default(self) -> bool {
        self.0 & (Mode::FIELDS | Mode::NANS) == Mode::DEFAULT.0
    }

    /// What of this an atomic in LDS sees: the subnormals.
    pub const fn in_lds(self) -> Mode {
        Mode(self.0 & Mode::SUBNORMALS | Mode::NANS)
    }

    /// This with the subnormals of f32s and bf16s as those of f16s: a sum of bf16s in LDS.
    pub const fn as_halves(self) -> Mode {
        Mode(self.0 & !0x30 | self.0 >> 2 & 0x30)
    }

    /// Whether `omod` scales a result of `f` on CDNA: where subnormals are flushed and it is not IEEE
    /// mode. Compute kernels have it otherwise, so there it does nothing in nearly all code.
    pub fn scales(self, f: Format) -> bool {
        self.0 & Mode::SIGNALS == 0 && self.env(f).flush_out
    }

    /// What it asks of an op on numbers of `f`.
    pub fn env(self, f: Format) -> Env {
        let by = if f == format::F16 || f == format::F64 {
            2
        } else {
            0
        };
        let (round, kept) = (self.0 >> by & 3, self.0 >> (4 + by));
        Env {
            round: [Round::Nearest, Round::Up, Round::Down, Round::ToZero][round as usize],
            flush_in: kept & 1 == 0,
            flush_out: kept & 2 == 0,
            saturate: f == format::F16 && self.0 & Mode::SATURATE != 0,
        }
    }
}

/// The scalars that only a trap handler writes: from others a write is ignored, and SCC stays.
pub const TTMPS: Range<u32> = 108..124;
/// Those that a move by M0 may reach from one of them: the SGPRs with VCC, or these.
pub const REACHES: [Range<u32>; 2] = [0..108, TTMPS];

/// The bits of M0 that hold the number to add.
pub const INDEX: u32 = 0xFF;
/// Those that say to which: a bit each for the first three sources, then one for the result.
pub const INDEXED: u32 = 0xF000;

/// What the four dwords of a buffer's descriptor say.
#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    /// Its address.
    pub base: u64,
    /// The bytes of a record; 0 if it has none.
    pub stride: u32,
    /// Its records, or its bytes if it has none.
    pub records: u32,
}

/// What else a target's descriptors say.
#[derive(Debug)]
pub struct Buffers {
    /// Which bits of which dword are not modelled, and what the buffer is if one of them is set.
    pub not: &'static [(usize, u32, &'static str)],
    /// The bits of the last dword that are its format: without one there is no buffer.
    pub format: u32,
    /// Whether two bits of the last dword say how a place past the end is told, as [`Buffers::has`]
    /// has them. Without, the index alone counts if there is one, and the offset if not.
    pub says_end: bool,
}

/// What a descriptor of the RDNA4 guide's table 57 may say. (Not here: the two bits that allow
/// compression, and what only formatted and swizzled accesses look at.)
pub const RDNA4_BUFFERS: Buffers = Buffers {
    not: &[
        (1, 3 << 30, "swizzled"),
        (3, 3 << 18, "one whose stride has a scale"),
        (3, 1 << 23, "one that adds the lane to the index"),
        (3, 3 << 26, "compressed"),
        (3, 3 << 30, "no buffer"),
    ],
    format: 0x3F << 12,
    says_end: true,
};
/// The same of the CDNA4 guide's table 48. (Not here: how a cache lays it out, and non-volatile.)
pub const CDNA_BUFFERS: Buffers = Buffers {
    not: &[
        (1, 1 << 31, "swizzled"),
        (3, 3 << 19, "one of a tiled heap"),
        (3, 1 << 23, "one that adds the lane to the index"),
        (3, 0x37 << 24, "one with reserved bits"),
        (3, 3 << 30, "no buffer"),
    ],
    format: 0xF << 15,
    says_end: false,
};

impl Buffers {
    /// What the buffer of a descriptor is, if it is not one that is modelled.
    pub fn refuses(&self, d: [u32; 4]) -> Option<&'static str> {
        let not = self.not.iter().find(|(n, bits, _)| d[*n] & bits != 0);
        let formless = (d[3] & self.format == 0).then_some("one without a format");
        not.map(|row| row.2).or(formless)
    }

    /// Whether the buffer of a descriptor has the byte before offset `end` of a record. What a
    /// scalar adds to that, `beside`, counts only where all of the buffer is measured.
    pub fn has(&self, d: [u32; 4], index: Option<u32>, end: u64, beside: u64) -> bool {
        let Buffer { stride, records, .. } = Buffer::new(d);
        let check = match index {
            _ if self.says_end => d[3] >> 28 & 3,
            Some(_) => 1,
            None => 3,
        };
        let index = index.unwrap_or(0);
        match check {
            0 => index < records && end - beside <= stride.into(),
            1 => index < records,
            2 => records > 0,
            _ => end <= records.into(),
        }
    }
}

impl Buffer {
    /// Reads them.
    pub fn new([a, b, records, _]: [u32; 4]) -> Buffer {
        Buffer {
            base: (b as u64 & 0xFFFF) << 32 | a as u64,
            stride: b >> 16 & 0x3FFF,
            records,
        }
    }
}

/// The lane that lane `l` of `lanes` reads under DPP's `control`, by the codes of `DPP_RDNA4` and
/// `DPP_CDNA`; inside, none where it would be past the row or the wave. A row is 16 lanes.
/// (`row_bcast` measured on gfx942: the lanes with no row before them read themselves.)
pub fn lane_of(control: u64, l: usize, lanes: usize) -> Option<Option<usize>> {
    let (row, at, by) = (l & !15, l & 15, control as usize & 15);
    Some(match control {
        0..=0xFF => Some((l & !3) + (control as usize >> (2 * (l & 3)) & 3)),
        0x101..=0x10F => (at + by < 16).then_some(l + by),
        0x111..=0x11F => (at >= by).then(|| l - by),
        0x121..=0x12F => Some(row + (at + 16 - by) % 16),
        0x130 => (l + 1 < lanes).then_some(l + 1),
        0x134 => Some((l + 1) % lanes),
        0x138 => l.checked_sub(1),
        0x13C => Some((l + lanes - 1) % lanes),
        0x140 => Some(row + 15 - at),
        0x141 => Some((l & !7) + 7 - (l & 7)),
        0x142 => Some(if l < 16 { l } else { row - 1 }),
        0x143 => Some(if l < 32 { l } else { 31 }),
        0x150..=0x15F => Some(row + by),
        0x160..=0x16F => Some(row + (at ^ by)),
        _ => return None,
    })
}

/// The controls of DPP that an instruction on 64 bits may have: one lane for the whole row (LLVM,
/// `isLegalDPALU_DPPControl`).
pub const WIDE_DPP: Range<u64> = 0x150..0x160;

/// The lowest bit and the width of the part of a dword that an SDWA select is, by the codes of
/// `SEL`. (The guide calls the bytes reserved; LLVM emits them.)
pub fn part_of(select: u64) -> (u32, u32) {
    match select {
        0..=3 => (8 * select as u32, 8),
        4 | 5 => (16 * (select as u32 - 4), 16),
        _ => (0, 32),
    }
}

/// The lane of 32 that lane `l` reads by the offset of `ds_swizzle_b32`.
pub fn swizzled(how: u32, l: u32) -> u32 {
    let [low, middle, high] = [0, 5, 10].map(|at| how >> at & 31);
    match how {
        // Bits reversed, but those of the mask.
        0xE000.. => l.reverse_bits() >> 27 >> low.count_ones() | l & low,
        // Turned round, but the bits of the mask.
        0xC000.. => {
            let by = if how >> 10 & 1 == 1 {
                32 - middle
            } else {
                middle
            };
            (l + by) & 31 & !low | l & low
        }
        // In fours, two bits for each.
        0x8000.. => l & !3 | how >> (2 * (l & 3)) & 3,
        _ => (l & low | middle) ^ high,
    }
}

/// The register that `hwreg(..)` means, the lowest bit of it and the mask of its bits.
pub fn register(code: u32) -> (u32, u32, u32) {
    let (at, width) = (code >> 6 & 31, (code >> 11 & 31) + 1);
    (code & 63, at, (u64::from(u32::MAX >> (32 - width)) << at) as u32)
}

/// The number of MODE among these registers.
pub const MODE: u32 = 1;
/// Those of the low and the high half of gfx1201's count of cycles.
pub const CYCLES: [u32; 2] = [29, 30];

/// The bits of MODE among those that `hwreg(..)` means.
pub fn of_mode(code: u64) -> Option<u32> {
    let (register, _, bits) = register(code as u32);
    (register == MODE).then_some(bits)
}

/// The message that gives the time.
pub const GET_REALTIME: u64 = 0x83;
/// The one that frees the wave's vector registers, before it ends.
pub const DEALLOC_VGPRS: u64 = 3;

//! The matrix and dot units: what they multiply, how they add, and how we know it.
//!
//! CDNA adds 128 bits of A's products at once. Of sixteen bytes the even ones, k 0, 2, .. 14, are cut
//! to the grid of their own greatest product and added, and so are the odd ones; the two sums meet
//! on the greater of the two grids. Halves of a dword are one group of eight.
//!
//! gfx1201: 2.3 million dwords of its 22 matrix instructions, no bit differs. gfx942: 1.9 million of
//! 15 forms on an MI300X, none of them sparse; one differs, of `bf8_fp8`, by the last bit. gfx950: the layouts of 26 forms
//! on an MI355X, and 4,096 sums of `v_mfma_f32_16x16x128_f8f6f4` that round: 27 differ, by a last
//! bit of the partial sums, and nobody knows why. How `cbsz`, `abid` and `blgp` spread blocks is as
//! AMD's `matrix_calculator.py` has it. What MODE does is the word of the CDNA 3 guide (6.4, 7.3) and
//! the CDNA 4 guide (6.4, 7.4). They also say that `v_dot2` takes subnormals for 0: on the MI300X it does
//! not those of its f16 inputs, and nobody tried the sum. All of that is in `tests/data/matrix.gz`.

use crate::field::FieldName as F;
use crate::sem::dot::{integers, to_i32, to_u32, Adder, Elem::{self, *}, Sum::{self, *}, Target};
use crate::sem::format::{self, Format};
use crate::sem::matrix::{Form, Unit};
use super::{Known::{self, *}, Row, Sem};
use crate::wave::Compute;

const F64: Elem = Float(format::F64);
const F32: Elem = Float(format::F32);
const F16: Elem = Float(format::F16);
const BF16: Elem = Float(format::BF16);
const FP8: Elem = Float(format::E4M3);
const BF8: Elem = Float(format::E5M2);
const FP8_FNUZ: Elem = Float(format::E4M3_FNUZ);
const BF8_FNUZ: Elem = Float(format::E5M2_FNUZ);
const FP6: Elem = Float(format::E2M3);
const BF6: Elem = Float(format::E3M2);
const FP4: Elem = Float(format::E2M1);
const I8: Elem = Signed(8);
/// Unsigned unless `neg_lo` asks for a sign.
const IU8: Elem = Unsigned(8);
const IU4: Elem = Unsigned(4);

/// What `cbsz` and `blgp` choose from in `f8f6f4`.
const SMALL: &[Elem] = &[FP8, BF8, FP6, BF6, FP4];

const GFX1201: &[&str] = &["gfx1201"];
const GFX942: &[&str] = &["gfx942"];
const GFX950: &[&str] = &["gfx950"];
const CDNA: &[&str] = &["gfx942", "gfx950"];
const ALL: &[&str] = &["gfx1201", "gfx942", "gfx950"];

const fn row(name: &'static str, targets: &'static [&'static str], sem: Compute, known: Known) -> Row {
    Row { name, targets, sem: Sem::Compute(sem), known }
}

/// gfx1201's unit: four products of 16-bit inputs in two pairs, or eight of 8-bit ones in two fours.
const fn rdna(group: usize, format: Format, through_f32: bool, of_nan: u64, invalid: u64) -> Adder {
    let target = Target { format, through_f32, minus_zero: false, of_nan, invalid, keeps_nan: true };
    Adder { group, bits: 24, toward_zero: false, guard: None, reach: 24, narrow: false, target }
}
pub const RDNA_F32: Adder = rdna(2, format::F32, true, 0xFFC0_0A3D, 0xFFC0_0000);
const RDNA_F16: Adder = rdna(2, format::F16, false, 0xFE3D, 0xFE00);
/// A bf16 is the high half of the binary32.
const RDNA_BF16: Adder = rdna(2, format::BF16, true, 0xFFFD, 0xFFC0);
pub const RDNA_BYTES: Adder = rdna(4, format::F32, true, 0xFFC0_0A3D, 0xFFC0_0A3D);

/// CDNA's: the products of 128 bits of A.
const fn cdna(group: usize, bits: i32, reach: i32) -> Adder {
    let target = Target { format: format::F32, through_f32: true, minus_zero: true, of_nan: 0xFFC0_0000, invalid: 0xFFC0_0000, keeps_nan: false };
    Adder { group, bits, toward_zero: true, guard: Some(5), reach, narrow: true, target }
}
/// Past every accumulator.
const FAR: i32 = 800;
pub const CDNA_WORDS: Adder = cdna(8, 24, FAR);
const CDNA_BYTES: Adder = cdna(8, 24, 25);
/// gfx950's unit for `f8f6f4`: eight products, of fewer bits.
const CDNA_SMALL: Adder = cdna(8, 13, FAR);

/// A unit, and the products of its step: a group's one after another.
macro_rules! unit {
    ($name:ident, $lanes:expr, $flushes:expr, $sum:expr, $order:expr) => {
        pub struct $name;
        impl Unit for $name {
            const LANES: usize = $lanes;
            const FLUSHES: bool = $flushes;
            const SUM: Sum = $sum;
            const ORDER: &'static [usize] = &$order;
        }
    };
}
unit!(RdnaF32, 32, false, Aligned(&RDNA_F32), [0, 1, 2, 3]);
unit!(RdnaF16, 32, false, Aligned(&RDNA_F16), [0, 1, 2, 3]);
unit!(RdnaBf16, 32, false, Aligned(&RDNA_BF16), [0, 1, 2, 3]);
unit!(RdnaBytes, 32, false, Aligned(&RDNA_BYTES), [0, 1, 2, 3, 4, 5, 6, 7]);
unit!(Words, 64, false, Aligned(&CDNA_WORDS), [0, 1, 2, 3, 4, 5, 6, 7]);
// xf32, and forms that have no more products.
unit!(FourWords, 64, false, Aligned(&CDNA_WORDS), [0, 1, 2, 3]);
// The even bytes and the odd ones.
unit!(Bytes, 64, false, Aligned(&CDNA_BYTES), [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]);
unit!(Small, 64, false, Aligned(&CDNA_SMALL), [0, 1, 2, 3, 4, 5, 6, 7]);
unit!(Single, 64, true, Fused32, [0]);
unit!(Double, 64, false, Fused64, [0]);
unit!(Integers, 64, false, Integer, [0, 1, 2, 3]);
// These clamp after each step.
unit!(Integers8, 32, false, Integer, [0, 1, 2, 3, 4, 5, 6, 7]);
unit!(Integers16, 32, false, Integer, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);

/// `v_wmma`: rows of D eight to a lane; A and B two dwords at a time.
const fn wmma(k: usize, a: &'static [Elem], b: &'static [Elem]) -> Form {
    Form { shape: [16, 16, k], blocks: 1, a, b, quarters: &[[0, 1, 2, 3]], sparse: false, turns: [2, 2], rows: 8, scaled: false, fields: &[F::NegLo, F::NegHi, F::Clamp] }
}

/// `v_swmmac`: `k` counts what A holds, half of what its name says.
const fn swmmac(k: usize, a: &'static [Elem], b: &'static [Elem]) -> Form {
    Form { sparse: true, turns: [2, 4], fields: &[F::NegLo, F::NegHi, F::Clamp, F::IndexKey], ..wmma(k, a, b) }
}

/// What `blgp` makes of B.
const QUARTERS: &[[usize; 4]] = &[[0, 1, 2, 3], [0, 1, 0, 1], [2, 3, 2, 3], [1, 2, 3, 0], [0; 4], [1; 4], [2; 4], [3; 4]];

/// `v_mfma`: rows of D four to a lane; A and B four dwords at a time.
const fn mfma(shape: [usize; 3], blocks: usize, a: &'static [Elem], b: &'static [Elem]) -> Form {
    Form { shape, blocks, a, b, quarters: QUARTERS, sparse: false, turns: [4, 4], rows: 4, scaled: false, fields: &[F::Cbsz, F::Abid, F::Blgp] }
}

/// Its `f8f6f4` forms, where `cbsz` and `blgp` say what A and B hold.
const fn small(m: usize, k: usize) -> Form {
    Form { quarters: &[[0, 1, 2, 3]], fields: &[F::Cbsz, F::Blgp], ..mfma([m, m, k], 1, SMALL, SMALL) }
}

/// `v_mfma_scale`: `op_sel` and `op_sel_hi` are the bytes that hold the scales.
const fn scaled(m: usize, k: usize) -> Form {
    Form { scaled: true, fields: &[F::Cbsz, F::Blgp, F::OpSel, F::OpSelHi], ..small(m, k) }
}

/// Its f64 forms: one row to a lane.
const fn dgemm(m: usize, blocks: usize) -> Form {
    Form { rows: 1, fields: &[F::Neg], ..mfma([m, m, 4], blocks, &[F64], &[F64]) }
}

/// `v_smfmac`: `k` as `swmmac`'s.
const fn smfmac(m: usize, k: usize, a: &'static [Elem], b: &'static [Elem]) -> Form {
    Form { sparse: true, fields: &[F::Cbsz, F::Abid], ..mfma([m, m, k], 1, a, b) }
}

pub static ROWS: &[Row] = &[
    row("v_wmma_f32_16x16x16_f16", GFX1201, matrix!(RdnaF32, wmma(16, &[F16], &[F16])), Measured),
    row("v_wmma_f32_16x16x16_bf16", GFX1201, matrix!(RdnaF32, wmma(16, &[BF16], &[BF16])), Measured),
    row("v_wmma_f16_16x16x16_f16", GFX1201, matrix!(RdnaF16, wmma(16, &[F16], &[F16])), Measured),
    row("v_wmma_bf16_16x16x16_bf16", GFX1201, matrix!(RdnaBf16, wmma(16, &[BF16], &[BF16])), Measured),
    row("v_wmma_f32_16x16x16_fp8_fp8", GFX1201, matrix!(RdnaBytes, wmma(16, &[FP8], &[FP8])), Measured),
    row("v_wmma_f32_16x16x16_fp8_bf8", GFX1201, matrix!(RdnaBytes, wmma(16, &[FP8], &[BF8])), Measured),
    row("v_wmma_f32_16x16x16_bf8_fp8", GFX1201, matrix!(RdnaBytes, wmma(16, &[BF8], &[FP8])), Measured),
    row("v_wmma_f32_16x16x16_bf8_bf8", GFX1201, matrix!(RdnaBytes, wmma(16, &[BF8], &[BF8])), Measured),
    row("v_wmma_i32_16x16x16_iu8", GFX1201, matrix!(Integers8, wmma(16, &[IU8], &[IU8])), Measured),
    row("v_wmma_i32_16x16x16_iu4", GFX1201, matrix!(Integers8, wmma(16, &[IU4], &[IU4])), Measured),
    row("v_wmma_i32_16x16x32_iu4", GFX1201, matrix!(Integers16, wmma(32, &[IU4], &[IU4])), Measured),
    row("v_swmmac_f32_16x16x32_f16", GFX1201, matrix!(RdnaF32, swmmac(16, &[F16], &[F16])), Measured),
    row("v_swmmac_f32_16x16x32_bf16", GFX1201, matrix!(RdnaF32, swmmac(16, &[BF16], &[BF16])), Measured),
    row("v_swmmac_f16_16x16x32_f16", GFX1201, matrix!(RdnaF16, swmmac(16, &[F16], &[F16])), Measured),
    row("v_swmmac_bf16_16x16x32_bf16", GFX1201, matrix!(RdnaBf16, swmmac(16, &[BF16], &[BF16])), Measured),
    row("v_swmmac_f32_16x16x32_fp8_fp8", GFX1201, matrix!(RdnaBytes, swmmac(16, &[FP8], &[FP8])), Measured),
    row("v_swmmac_f32_16x16x32_fp8_bf8", GFX1201, matrix!(RdnaBytes, swmmac(16, &[FP8], &[BF8])), Measured),
    row("v_swmmac_f32_16x16x32_bf8_fp8", GFX1201, matrix!(RdnaBytes, swmmac(16, &[BF8], &[FP8])), Measured),
    row("v_swmmac_f32_16x16x32_bf8_bf8", GFX1201, matrix!(RdnaBytes, swmmac(16, &[BF8], &[BF8])), Measured),
    row("v_swmmac_i32_16x16x32_iu8", GFX1201, matrix!(Integers8, swmmac(16, &[IU8], &[IU8])), Measured),
    row("v_swmmac_i32_16x16x32_iu4", GFX1201, matrix!(Integers8, swmmac(16, &[IU4], &[IU4])), Measured),
    row("v_swmmac_i32_16x16x64_iu4", GFX1201, matrix!(Integers16, swmmac(32, &[IU4], &[IU4])), Measured),

    row("v_mfma_f32_16x16x16_f16", GFX942, matrix!(Words, mfma([16, 16, 16], 1, &[F16], &[F16])), Measured),
    row("v_mfma_f32_16x16x16_f16", GFX950, matrix!(Words, mfma([16, 16, 16], 1, &[F16], &[F16])), Copied("gfx942")),
    row("v_mfma_f32_32x32x8_f16", GFX942, matrix!(Words, mfma([32, 32, 8], 1, &[F16], &[F16])), Measured),
    row("v_mfma_f32_32x32x8_f16", GFX950, matrix!(Words, mfma([32, 32, 8], 1, &[F16], &[F16])), Copied("gfx942")),
    row("v_mfma_f32_4x4x4_16b_f16", GFX942, matrix!(FourWords, mfma([4, 4, 4], 16, &[F16], &[F16])), Measured),
    row("v_mfma_f32_4x4x4_16b_f16", GFX950, matrix!(FourWords, mfma([4, 4, 4], 16, &[F16], &[F16])), Copied("gfx942")),
    row("v_mfma_f32_16x16x4_4b_f16", GFX942, matrix!(FourWords, mfma([16, 16, 4], 4, &[F16], &[F16])), Copied("other shapes")),
    row("v_mfma_f32_16x16x4_4b_f16", GFX950, matrix!(FourWords, mfma([16, 16, 4], 4, &[F16], &[F16])), Copied("gfx942")),
    row("v_mfma_f32_32x32x4_2b_f16", GFX942, matrix!(FourWords, mfma([32, 32, 4], 2, &[F16], &[F16])), Copied("other shapes")),
    row("v_mfma_f32_32x32x4_2b_f16", GFX950, matrix!(FourWords, mfma([32, 32, 4], 2, &[F16], &[F16])), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_f16", GFX950, matrix!(Words, mfma([16, 16, 32], 1, &[F16], &[F16])), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_f16", GFX950, matrix!(Words, mfma([32, 32, 16], 1, &[F16], &[F16])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x32_f16", GFX942, matrix!(Words, smfmac(16, 16, &[F16], &[F16])), Copied("other shapes")),
    row("v_smfmac_f32_16x16x32_f16", GFX950, matrix!(Words, smfmac(16, 16, &[F16], &[F16])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x16_f16", GFX942, matrix!(Words, smfmac(32, 8, &[F16], &[F16])), Copied("other shapes")),
    row("v_smfmac_f32_32x32x16_f16", GFX950, matrix!(Words, smfmac(32, 8, &[F16], &[F16])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_f16", GFX950, matrix!(Words, smfmac(16, 32, &[F16], &[F16])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_f16", GFX950, matrix!(Words, smfmac(32, 16, &[F16], &[F16])), Copied("gfx942")),
    row("v_mfma_f32_16x16x16_bf16", GFX942, matrix!(Words, mfma([16, 16, 16], 1, &[BF16], &[BF16])), Measured),
    row("v_mfma_f32_16x16x16_bf16", GFX950, matrix!(Words, mfma([16, 16, 16], 1, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_mfma_f32_32x32x8_bf16", GFX942, matrix!(Words, mfma([32, 32, 8], 1, &[BF16], &[BF16])), Measured),
    row("v_mfma_f32_32x32x8_bf16", GFX950, matrix!(Words, mfma([32, 32, 8], 1, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_mfma_f32_4x4x4_16b_bf16", GFX942, matrix!(FourWords, mfma([4, 4, 4], 16, &[BF16], &[BF16])), Copied("other shapes")),
    row("v_mfma_f32_4x4x4_16b_bf16", GFX950, matrix!(FourWords, mfma([4, 4, 4], 16, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_mfma_f32_16x16x4_4b_bf16", GFX942, matrix!(FourWords, mfma([16, 16, 4], 4, &[BF16], &[BF16])), Copied("other shapes")),
    row("v_mfma_f32_16x16x4_4b_bf16", GFX950, matrix!(FourWords, mfma([16, 16, 4], 4, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_mfma_f32_32x32x4_2b_bf16", GFX942, matrix!(FourWords, mfma([32, 32, 4], 2, &[BF16], &[BF16])), Copied("other shapes")),
    row("v_mfma_f32_32x32x4_2b_bf16", GFX950, matrix!(FourWords, mfma([32, 32, 4], 2, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_bf16", GFX950, matrix!(Words, mfma([16, 16, 32], 1, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_bf16", GFX950, matrix!(Words, mfma([32, 32, 16], 1, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x32_bf16", GFX942, matrix!(Words, smfmac(16, 16, &[BF16], &[BF16])), Copied("other shapes")),
    row("v_smfmac_f32_16x16x32_bf16", GFX950, matrix!(Words, smfmac(16, 16, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x16_bf16", GFX942, matrix!(Words, smfmac(32, 8, &[BF16], &[BF16])), Copied("other shapes")),
    row("v_smfmac_f32_32x32x16_bf16", GFX950, matrix!(Words, smfmac(32, 8, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_bf16", GFX950, matrix!(Words, smfmac(16, 32, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_bf16", GFX950, matrix!(Words, smfmac(32, 16, &[BF16], &[BF16])), Copied("gfx942")),
    row("v_mfma_f32_16x16x8_xf32", GFX942, matrix!(FourWords, mfma([16, 16, 8], 1, &[Xf32], &[Xf32])), Measured),
    row("v_mfma_f32_32x32x4_xf32", GFX942, matrix!(FourWords, mfma([32, 32, 4], 1, &[Xf32], &[Xf32])), Copied("other shapes")),

    row("v_mfma_f32_16x16x32_fp8_fp8", GFX942, matrix!(Bytes, mfma([16, 16, 32], 1, &[FP8_FNUZ], &[FP8_FNUZ])), Measured),
    row("v_mfma_f32_16x16x32_fp8_fp8", GFX950, matrix!(Bytes, mfma([16, 16, 32], 1, &[FP8], &[FP8])), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_fp8_fp8", GFX942, matrix!(Bytes, mfma([32, 32, 16], 1, &[FP8_FNUZ], &[FP8_FNUZ])), Measured),
    row("v_mfma_f32_32x32x16_fp8_fp8", GFX950, matrix!(Bytes, mfma([32, 32, 16], 1, &[FP8], &[FP8])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_fp8_fp8", GFX942, matrix!(Bytes, smfmac(16, 32, &[FP8_FNUZ], &[FP8_FNUZ])), Copied("other shapes")),
    row("v_smfmac_f32_16x16x64_fp8_fp8", GFX950, matrix!(Bytes, smfmac(16, 32, &[FP8], &[FP8])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_fp8_fp8", GFX942, matrix!(Bytes, smfmac(32, 16, &[FP8_FNUZ], &[FP8_FNUZ])), Copied("other shapes")),
    row("v_smfmac_f32_32x32x32_fp8_fp8", GFX950, matrix!(Bytes, smfmac(32, 16, &[FP8], &[FP8])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x128_fp8_fp8", GFX950, matrix!(Bytes, smfmac(16, 64, &[FP8], &[FP8])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x64_fp8_fp8", GFX950, matrix!(Bytes, smfmac(32, 32, &[FP8], &[FP8])), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_fp8_bf8", GFX942, matrix!(Bytes, mfma([16, 16, 32], 1, &[FP8_FNUZ], &[BF8_FNUZ])), Copied("other shapes")),
    row("v_mfma_f32_16x16x32_fp8_bf8", GFX950, matrix!(Bytes, mfma([16, 16, 32], 1, &[FP8], &[BF8])), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_fp8_bf8", GFX942, matrix!(Bytes, mfma([32, 32, 16], 1, &[FP8_FNUZ], &[BF8_FNUZ])), Copied("other shapes")),
    row("v_mfma_f32_32x32x16_fp8_bf8", GFX950, matrix!(Bytes, mfma([32, 32, 16], 1, &[FP8], &[BF8])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_fp8_bf8", GFX942, matrix!(Bytes, smfmac(16, 32, &[FP8_FNUZ], &[BF8_FNUZ])), Copied("other shapes")),
    row("v_smfmac_f32_16x16x64_fp8_bf8", GFX950, matrix!(Bytes, smfmac(16, 32, &[FP8], &[BF8])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_fp8_bf8", GFX942, matrix!(Bytes, smfmac(32, 16, &[FP8_FNUZ], &[BF8_FNUZ])), Copied("other shapes")),
    row("v_smfmac_f32_32x32x32_fp8_bf8", GFX950, matrix!(Bytes, smfmac(32, 16, &[FP8], &[BF8])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x128_fp8_bf8", GFX950, matrix!(Bytes, smfmac(16, 64, &[FP8], &[BF8])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x64_fp8_bf8", GFX950, matrix!(Bytes, smfmac(32, 32, &[FP8], &[BF8])), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_bf8_fp8", GFX942, matrix!(Bytes, mfma([16, 16, 32], 1, &[BF8_FNUZ], &[FP8_FNUZ])), Measured),
    row("v_mfma_f32_16x16x32_bf8_fp8", GFX950, matrix!(Bytes, mfma([16, 16, 32], 1, &[BF8], &[FP8])), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_bf8_fp8", GFX942, matrix!(Bytes, mfma([32, 32, 16], 1, &[BF8_FNUZ], &[FP8_FNUZ])), Copied("other shapes")),
    row("v_mfma_f32_32x32x16_bf8_fp8", GFX950, matrix!(Bytes, mfma([32, 32, 16], 1, &[BF8], &[FP8])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_bf8_fp8", GFX942, matrix!(Bytes, smfmac(16, 32, &[BF8_FNUZ], &[FP8_FNUZ])), Copied("other shapes")),
    row("v_smfmac_f32_16x16x64_bf8_fp8", GFX950, matrix!(Bytes, smfmac(16, 32, &[BF8], &[FP8])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_bf8_fp8", GFX942, matrix!(Bytes, smfmac(32, 16, &[BF8_FNUZ], &[FP8_FNUZ])), Copied("other shapes")),
    row("v_smfmac_f32_32x32x32_bf8_fp8", GFX950, matrix!(Bytes, smfmac(32, 16, &[BF8], &[FP8])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x128_bf8_fp8", GFX950, matrix!(Bytes, smfmac(16, 64, &[BF8], &[FP8])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x64_bf8_fp8", GFX950, matrix!(Bytes, smfmac(32, 32, &[BF8], &[FP8])), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_bf8_bf8", GFX942, matrix!(Bytes, mfma([16, 16, 32], 1, &[BF8_FNUZ], &[BF8_FNUZ])), Copied("other shapes")),
    row("v_mfma_f32_16x16x32_bf8_bf8", GFX950, matrix!(Bytes, mfma([16, 16, 32], 1, &[BF8], &[BF8])), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_bf8_bf8", GFX942, matrix!(Bytes, mfma([32, 32, 16], 1, &[BF8_FNUZ], &[BF8_FNUZ])), Copied("other shapes")),
    row("v_mfma_f32_32x32x16_bf8_bf8", GFX950, matrix!(Bytes, mfma([32, 32, 16], 1, &[BF8], &[BF8])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_bf8_bf8", GFX942, matrix!(Bytes, smfmac(16, 32, &[BF8_FNUZ], &[BF8_FNUZ])), Copied("other shapes")),
    row("v_smfmac_f32_16x16x64_bf8_bf8", GFX950, matrix!(Bytes, smfmac(16, 32, &[BF8], &[BF8])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_bf8_bf8", GFX942, matrix!(Bytes, smfmac(32, 16, &[BF8_FNUZ], &[BF8_FNUZ])), Copied("other shapes")),
    row("v_smfmac_f32_32x32x32_bf8_bf8", GFX950, matrix!(Bytes, smfmac(32, 16, &[BF8], &[BF8])), Copied("gfx942")),
    row("v_smfmac_f32_16x16x128_bf8_bf8", GFX950, matrix!(Bytes, smfmac(16, 64, &[BF8], &[BF8])), Copied("gfx942")),
    row("v_smfmac_f32_32x32x64_bf8_bf8", GFX950, matrix!(Bytes, smfmac(32, 32, &[BF8], &[BF8])), Copied("gfx942")),

    row("v_mfma_f32_16x16x128_f8f6f4", GFX950, matrix!(Small, small(16, 128)), Assumed("27 of 4,096 sums differ")),
    row("v_mfma_scale_f32_16x16x128_f8f6f4", GFX950, matrix!(Small, scaled(16, 128)), Assumed("27 of 4,096 sums differ")),
    row("v_mfma_f32_32x32x64_f8f6f4", GFX950, matrix!(Small, small(32, 64)), Assumed("27 of 4,096 sums differ")),
    row("v_mfma_scale_f32_32x32x64_f8f6f4", GFX950, matrix!(Small, scaled(32, 64)), Assumed("27 of 4,096 sums differ")),

    row("v_mfma_f32_4x4x1_16b_f32", GFX942, matrix!(Single, mfma([4, 4, 1], 16, &[F32], &[F32])), Measured),
    row("v_mfma_f32_4x4x1_16b_f32", GFX950, matrix!(Single, mfma([4, 4, 1], 16, &[F32], &[F32])), Copied("gfx942")),
    row("v_mfma_f32_16x16x1_4b_f32", GFX942, matrix!(Single, mfma([16, 16, 1], 4, &[F32], &[F32])), Copied("other shapes")),
    row("v_mfma_f32_16x16x1_4b_f32", GFX950, matrix!(Single, mfma([16, 16, 1], 4, &[F32], &[F32])), Copied("gfx942")),
    row("v_mfma_f32_32x32x1_2b_f32", GFX942, matrix!(Single, mfma([32, 32, 1], 2, &[F32], &[F32])), Copied("other shapes")),
    row("v_mfma_f32_32x32x1_2b_f32", GFX950, matrix!(Single, mfma([32, 32, 1], 2, &[F32], &[F32])), Copied("gfx942")),
    row("v_mfma_f32_16x16x4_f32", GFX942, matrix!(Single, mfma([16, 16, 4], 1, &[F32], &[F32])), Measured),
    row("v_mfma_f32_16x16x4_f32", GFX950, matrix!(Single, mfma([16, 16, 4], 1, &[F32], &[F32])), Copied("gfx942")),
    row("v_mfma_f32_32x32x2_f32", GFX942, matrix!(Single, mfma([32, 32, 2], 1, &[F32], &[F32])), Measured),
    row("v_mfma_f32_32x32x2_f32", GFX950, matrix!(Single, mfma([32, 32, 2], 1, &[F32], &[F32])), Copied("gfx942")),
    row("v_mfma_f64_16x16x4_f64", GFX942, matrix!(Double, dgemm(16, 1)), Measured),
    row("v_mfma_f64_16x16x4_f64", GFX950, matrix!(Double, dgemm(16, 1)), Copied("gfx942")),
    row("v_mfma_f64_4x4x4_4b_f64", GFX942, matrix!(Double, dgemm(4, 4)), Measured),
    row("v_mfma_f64_4x4x4_4b_f64", GFX950, matrix!(Double, dgemm(4, 4)), Copied("gfx942")),
    row("v_mfma_i32_4x4x4_16b_i8", GFX942, matrix!(Integers, mfma([4, 4, 4], 16, &[I8], &[I8])), Copied("other shapes")),
    row("v_mfma_i32_4x4x4_16b_i8", GFX950, matrix!(Integers, mfma([4, 4, 4], 16, &[I8], &[I8])), Copied("gfx942")),
    row("v_mfma_i32_16x16x4_4b_i8", GFX942, matrix!(Integers, mfma([16, 16, 4], 4, &[I8], &[I8])), Copied("other shapes")),
    row("v_mfma_i32_16x16x4_4b_i8", GFX950, matrix!(Integers, mfma([16, 16, 4], 4, &[I8], &[I8])), Copied("gfx942")),
    row("v_mfma_i32_32x32x4_2b_i8", GFX942, matrix!(Integers, mfma([32, 32, 4], 2, &[I8], &[I8])), Copied("other shapes")),
    row("v_mfma_i32_32x32x4_2b_i8", GFX950, matrix!(Integers, mfma([32, 32, 4], 2, &[I8], &[I8])), Copied("gfx942")),
    row("v_mfma_i32_16x16x32_i8", GFX942, matrix!(Integers, mfma([16, 16, 32], 1, &[I8], &[I8])), Measured),
    row("v_mfma_i32_16x16x32_i8", GFX950, matrix!(Integers, mfma([16, 16, 32], 1, &[I8], &[I8])), Copied("gfx942")),
    row("v_mfma_i32_32x32x16_i8", GFX942, matrix!(Integers, mfma([32, 32, 16], 1, &[I8], &[I8])), Copied("other shapes")),
    row("v_mfma_i32_32x32x16_i8", GFX950, matrix!(Integers, mfma([32, 32, 16], 1, &[I8], &[I8])), Copied("gfx942")),
    row("v_mfma_i32_16x16x64_i8", GFX950, matrix!(Integers, mfma([16, 16, 64], 1, &[I8], &[I8])), Copied("gfx942")),
    row("v_mfma_i32_32x32x32_i8", GFX950, matrix!(Integers, mfma([32, 32, 32], 1, &[I8], &[I8])), Copied("gfx942")),
    row("v_smfmac_i32_16x16x64_i8", GFX942, matrix!(Integers, smfmac(16, 32, &[I8], &[I8])), Copied("other shapes")),
    row("v_smfmac_i32_16x16x64_i8", GFX950, matrix!(Integers, smfmac(16, 32, &[I8], &[I8])), Copied("gfx942")),
    row("v_smfmac_i32_32x32x32_i8", GFX942, matrix!(Integers, smfmac(32, 16, &[I8], &[I8])), Copied("other shapes")),
    row("v_smfmac_i32_32x32x32_i8", GFX950, matrix!(Integers, smfmac(32, 16, &[I8], &[I8])), Copied("gfx942")),
    row("v_smfmac_i32_16x16x128_i8", GFX950, matrix!(Integers, smfmac(16, 64, &[I8], &[I8])), Copied("gfx942")),
    row("v_smfmac_i32_32x32x64_i8", GFX950, matrix!(Integers, smfmac(32, 32, &[I8], &[I8])), Copied("gfx942")),

    row("v_dot2_f32_f16", GFX1201, dot!(RdnaF32, F16, F16, [0, 1, 2]).unclamped().constants(format::F16, false), Measured),
    row("v_dot2_f32_bf16", GFX1201, dot!(RdnaF32, BF16, BF16, [0, 1, 2]).unclamped().constants(format::BF16, true), Measured),
    row("v_dot2acc_f32_f16", GFX1201, dot!(RdnaF32, F16, F16, [1, 2, 0]).constants(format::F16, true), Copied("v_dot2_f32_f16")),
    row("v_dot2acc_f32_bf16", GFX1201, dot!(RdnaF32, BF16, BF16, [1, 2, 0]).constants(format::BF16, true), Copied("v_dot2_f32_bf16")),
    row("v_dot4_f32_fp8_fp8", GFX1201, dot!(RdnaBytes, FP8, FP8, [0, 1, 2]), Copied("v_wmma")),
    row("v_dot4_f32_fp8_bf8", GFX1201, dot!(RdnaBytes, FP8, BF8, [0, 1, 2]), Copied("v_wmma")),
    row("v_dot4_f32_bf8_fp8", GFX1201, dot!(RdnaBytes, BF8, FP8, [0, 1, 2]), Copied("v_wmma")),
    row("v_dot4_f32_bf8_bf8", GFX1201, dot!(RdnaBytes, BF8, BF8, [0, 1, 2]), Copied("v_wmma")),
    row("v_dot2_f32_f16", GFX942, dot!(Words, F16, F16, [0, 1, 2]), Measured),
    row("v_dot2c_f32_f16", GFX942, dot!(Words, F16, F16, [1, 2, 0]), Measured),
    row("v_dot2_f32_f16", GFX950, dot!(Words, F16, F16, [0, 1, 2]), Copied("gfx942")),
    row("v_dot2c_f32_f16", GFX950, dot!(Words, F16, F16, [1, 2, 0]), Copied("gfx942")),
    row("v_dot2_f32_bf16", GFX950, dot!(Words, BF16, BF16, [0, 1, 2]), Copied("gfx942, of f16")),
    row("v_dot2c_f32_bf16", GFX950, dot!(Words, BF16, BF16, [1, 2, 0]), Copied("gfx942, of f16")),

    row("v_dot4_i32_iu8", GFX1201, lanes!(|a: u32, b: u32, c: i32, signed: u32, clamp: u32| to_i32(integers::<8>(a, b, c.into(), signed), clamp)).fields(&[F::NegLo, F::Clamp]), Manual),
    row("v_dot8_i32_iu4", GFX1201, lanes!(|a: u32, b: u32, c: i32, signed: u32, clamp: u32| to_i32(integers::<4>(a, b, c.into(), signed), clamp)).fields(&[F::NegLo, F::Clamp]), Manual),
    row("v_dot4_u32_u8", ALL, lanes!(|a: u32, b: u32, c: u32, clamp: u32| to_u32(integers::<8>(a, b, c.into(), 0), clamp)).fields(&[F::Clamp]), Manual),
    row("v_dot8_u32_u4", ALL, lanes!(|a: u32, b: u32, c: u32, clamp: u32| to_u32(integers::<4>(a, b, c.into(), 0), clamp)).fields(&[F::Clamp]), Manual),
    row("v_dot2_u32_u16", CDNA, lanes!(|a: u32, b: u32, c: u32, clamp: u32| to_u32(integers::<16>(a, b, c.into(), 0), clamp)).fields(&[F::Clamp]), Manual),
    row("v_dot2_i32_i16", CDNA, lanes!(|a: u32, b: u32, c: i32, clamp: u32| to_i32(integers::<16>(a, b, c.into(), 3), clamp)).fields(&[F::Clamp]), Manual),
    row("v_dot4_i32_i8", CDNA, lanes!(|a: u32, b: u32, c: i32, clamp: u32| to_i32(integers::<8>(a, b, c.into(), 3), clamp)).fields(&[F::Clamp]), Manual),
    row("v_dot8_i32_i4", CDNA, lanes!(|a: u32, b: u32, c: i32, clamp: u32| to_i32(integers::<4>(a, b, c.into(), 3), clamp)).fields(&[F::Clamp]), Manual),
    row("v_dot2c_i32_i16", CDNA, lanes!(|c: i32, a: u32, b: u32, clamp: u32| to_i32(integers::<16>(a, b, c.into(), 3), clamp)).fields(&[F::Clamp]), Manual),
    row("v_dot4c_i32_i8", CDNA, lanes!(|c: i32, a: u32, b: u32, clamp: u32| to_i32(integers::<8>(a, b, c.into(), 3), clamp)).fields(&[F::Clamp]), Manual),
    row("v_dot8c_i32_i4", CDNA, lanes!(|c: i32, a: u32, b: u32, clamp: u32| to_i32(integers::<4>(a, b, c.into(), 3), clamp)).fields(&[F::Clamp]), Manual),
];

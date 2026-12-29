//! The matrix and dot units: what they multiply, how they add, and how we know it.
//!
//! gfx1201: 2.5 million elements of its 22 matrix instructions, no bit differs
//! (`amdgpu-matrix-model`). gfx942: 1.2 million elements of 17 forms on an MI300X; one differs, of
//! the bf8 ones, by a unit in the last place. gfx950: the layouts of 26 forms on an MI355X, and
//! 4,096 sums of `v_mfma_f32_16x16x128_f8f6f4` that round: 27 differ by one, the reason unknown.

use crate::sem::dot::{Adder, Elem::{self, *}, Sum::{self, *}, Target};
use crate::sem::format::{self, Format};
use crate::sem::matrix::Form;
use super::{row, Known::*, Row};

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
const I32: Elem = Signed(32);
const I8: Elem = Signed(8);
/// Unsigned unless `neg_lo` asks for a sign.
const IU8: Elem = Unsigned(8);
const IU4: Elem = Unsigned(4);

/// What `cbsz` and `blgp` choose from in `f8f6f4`.
const SMALL: &[Elem] = &[FP8, BF8, FP6, BF6, FP4];

const GFX1201: &[&str] = &["gfx1201"];
const GFX942: &[&str] = &["gfx942"];
const GFX950: &[&str] = &["gfx950"];

/// gfx1201's unit: four products of 16-bit inputs in two pairs, or eight of 8-bit ones in two fours.
const fn rdna(group: usize, format: Format, through_f32: bool, of_nan: u64, invalid: u64) -> Adder {
    let target = Target { format, through_f32, minus_zero: false, of_nan, invalid, keeps_nan: true };
    Adder { group, bits: 24, toward_zero: false, at_once: true, reach: 24, narrow: false, target }
}
pub const RDNA_F32: Adder = rdna(2, format::F32, true, 0xFFC0_0A3D, 0xFFC0_0000);
const RDNA_F16: Adder = rdna(2, format::F16, false, 0xFE3D, 0xFE00);
/// A bf16 is the high half of the binary32.
const RDNA_BF16: Adder = rdna(2, format::BF16, true, 0xFFFD, 0xFFC0);
pub const RDNA_BYTES: Adder = rdna(4, format::F32, true, 0xFFC0_0A3D, 0xFFC0_0A3D);

/// CDNA's: the products of 128 bits of A.
const fn cdna(group: usize, bits: i32, reach: i32) -> Adder {
    let target = Target { format: format::F32, through_f32: true, minus_zero: true, of_nan: 0xFFC0_0000, invalid: 0xFFC0_0000, keeps_nan: false };
    Adder { group, bits, toward_zero: true, at_once: false, reach, narrow: true, target }
}
/// Past every accumulator.
const FAR: i32 = 800;
pub const CDNA_WORDS: Adder = cdna(8, 24, FAR);
const CDNA_BYTES: Adder = cdna(8, 24, 25);
/// gfx950's unit for `f8f6f4`: eight products, of fewer bits.
const CDNA_SMALL: Adder = cdna(8, 13, FAR);

/// The first products of a sum.
const fn first(n: usize) -> &'static [usize] {
    match n { 4 => &[0, 1, 2, 3], 8 => &[0, 1, 2, 3, 4, 5, 6, 7], _ => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] }
}
/// Of sixteen bytes the even ones and the odd ones.
const EVEN_ODD: &[usize] = &[0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15];

/// `v_wmma`: rows of D eight to a lane; A and B two dwords at a time.
const fn wmma(k: usize, a: &'static [Elem], b: &'static [Elem], d: Elem, sum: Sum) -> Form {
    let order = first(if a[0].bits() == 16 { 4 } else { k / 2 });
    Form { shape: [16, 16, k], blocks: 1, a, b, d, turns: [2, 2, d.bits() as usize / 4], sparse: false, order, sum }
}

/// `v_swmmac`: `k` counts what A holds, half of what its name says.
const fn swmmac(k: usize, a: &'static [Elem], b: &'static [Elem], d: Elem, sum: Sum) -> Form {
    let dense = wmma(k, a, b, d, sum);
    Form { turns: [2, 4, dense.turns[2]], sparse: true, ..dense }
}

/// `v_mfma`: rows of D four to a lane; A and B four dwords at a time.
const fn mfma(shape: [usize; 3], blocks: usize, a: &'static [Elem], b: &'static [Elem], sum: Sum) -> Form {
    let order = match (sum, a) {
        (_, [_, _, ..]) => first(8),
        (Aligned(_), [Float(format::E4M3 | format::E5M2 | format::E4M3_FNUZ | format::E5M2_FNUZ)]) => EVEN_ODD,
        _ => first(128 / a[0].bits() as usize),
    };
    let d = match sum { Integer => I32, Fused64 => F64, _ => F32 };
    Form { shape, blocks, a, b, d, turns: [4, 4, if d.bits() == 64 { 2 } else { 4 }], sparse: false, order, sum }
}

/// `v_smfmac`: `k` as `swmmac`'s.
const fn smfmac(m: usize, k: usize, a: &'static [Elem], b: &'static [Elem], sum: Sum) -> Form {
    Form { sparse: true, ..mfma([m, m, k], 1, a, b, sum) }
}

pub static ROWS: &[Row] = &[
    row("v_wmma_f32_16x16x16_f16", GFX1201, matrix!(wmma(16, &[F16], &[F16], F32, Aligned(&RDNA_F32))), Measured),
    row("v_wmma_f32_16x16x16_bf16", GFX1201, matrix!(wmma(16, &[BF16], &[BF16], F32, Aligned(&RDNA_F32))), Measured),
    row("v_wmma_f16_16x16x16_f16", GFX1201, matrix!(wmma(16, &[F16], &[F16], F16, Aligned(&RDNA_F16))), Measured),
    row("v_wmma_bf16_16x16x16_bf16", GFX1201, matrix!(wmma(16, &[BF16], &[BF16], BF16, Aligned(&RDNA_BF16))), Measured),
    row("v_wmma_f32_16x16x16_fp8_fp8", GFX1201, matrix!(wmma(16, &[FP8], &[FP8], F32, Aligned(&RDNA_BYTES))), Measured),
    row("v_wmma_f32_16x16x16_fp8_bf8", GFX1201, matrix!(wmma(16, &[FP8], &[BF8], F32, Aligned(&RDNA_BYTES))), Measured),
    row("v_wmma_f32_16x16x16_bf8_fp8", GFX1201, matrix!(wmma(16, &[BF8], &[FP8], F32, Aligned(&RDNA_BYTES))), Measured),
    row("v_wmma_f32_16x16x16_bf8_bf8", GFX1201, matrix!(wmma(16, &[BF8], &[BF8], F32, Aligned(&RDNA_BYTES))), Measured),
    row("v_wmma_i32_16x16x16_iu8", GFX1201, matrix!(wmma(16, &[IU8], &[IU8], I32, Integer)), Measured),
    row("v_wmma_i32_16x16x16_iu4", GFX1201, matrix!(wmma(16, &[IU4], &[IU4], I32, Integer)), Measured),
    row("v_wmma_i32_16x16x32_iu4", GFX1201, matrix!(wmma(32, &[IU4], &[IU4], I32, Integer)), Measured),
    row("v_swmmac_f32_16x16x32_f16", GFX1201, matrix!(swmmac(16, &[F16], &[F16], F32, Aligned(&RDNA_F32))), Measured),
    row("v_swmmac_f32_16x16x32_bf16", GFX1201, matrix!(swmmac(16, &[BF16], &[BF16], F32, Aligned(&RDNA_F32))), Measured),
    row("v_swmmac_f16_16x16x32_f16", GFX1201, matrix!(swmmac(16, &[F16], &[F16], F16, Aligned(&RDNA_F16))), Measured),
    row("v_swmmac_bf16_16x16x32_bf16", GFX1201, matrix!(swmmac(16, &[BF16], &[BF16], BF16, Aligned(&RDNA_BF16))), Measured),
    row("v_swmmac_f32_16x16x32_fp8_fp8", GFX1201, matrix!(swmmac(16, &[FP8], &[FP8], F32, Aligned(&RDNA_BYTES))), Measured),
    row("v_swmmac_f32_16x16x32_fp8_bf8", GFX1201, matrix!(swmmac(16, &[FP8], &[BF8], F32, Aligned(&RDNA_BYTES))), Measured),
    row("v_swmmac_f32_16x16x32_bf8_fp8", GFX1201, matrix!(swmmac(16, &[BF8], &[FP8], F32, Aligned(&RDNA_BYTES))), Measured),
    row("v_swmmac_f32_16x16x32_bf8_bf8", GFX1201, matrix!(swmmac(16, &[BF8], &[BF8], F32, Aligned(&RDNA_BYTES))), Measured),
    row("v_swmmac_i32_16x16x32_iu8", GFX1201, matrix!(swmmac(16, &[IU8], &[IU8], I32, Integer)), Measured),
    row("v_swmmac_i32_16x16x32_iu4", GFX1201, matrix!(swmmac(16, &[IU4], &[IU4], I32, Integer)), Measured),
    row("v_swmmac_i32_16x16x64_iu4", GFX1201, matrix!(swmmac(32, &[IU4], &[IU4], I32, Integer)), Measured),

    row("v_mfma_f32_16x16x16_f16", GFX942, matrix!(mfma([16, 16, 16], 1, &[F16], &[F16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_16x16x16_f16", GFX950, matrix!(mfma([16, 16, 16], 1, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_32x32x8_f16", GFX942, matrix!(mfma([32, 32, 8], 1, &[F16], &[F16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_32x32x8_f16", GFX950, matrix!(mfma([32, 32, 8], 1, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_4x4x4_16b_f16", GFX942, matrix!(mfma([4, 4, 4], 16, &[F16], &[F16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_4x4x4_16b_f16", GFX950, matrix!(mfma([4, 4, 4], 16, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_16x16x4_4b_f16", GFX942, matrix!(mfma([16, 16, 4], 4, &[F16], &[F16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_16x16x4_4b_f16", GFX950, matrix!(mfma([16, 16, 4], 4, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_32x32x4_2b_f16", GFX942, matrix!(mfma([32, 32, 4], 2, &[F16], &[F16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_32x32x4_2b_f16", GFX950, matrix!(mfma([32, 32, 4], 2, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_f16", GFX950, matrix!(mfma([16, 16, 32], 1, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_f16", GFX950, matrix!(mfma([32, 32, 16], 1, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x32_f16", GFX942, matrix!(smfmac(16, 16, &[F16], &[F16], Aligned(&CDNA_WORDS))), Measured),
    row("v_smfmac_f32_16x16x32_f16", GFX950, matrix!(smfmac(16, 16, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x16_f16", GFX942, matrix!(smfmac(32, 8, &[F16], &[F16], Aligned(&CDNA_WORDS))), Measured),
    row("v_smfmac_f32_32x32x16_f16", GFX950, matrix!(smfmac(32, 8, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_f16", GFX950, matrix!(smfmac(16, 32, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_f16", GFX950, matrix!(smfmac(32, 16, &[F16], &[F16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_16x16x16_bf16", GFX942, matrix!(mfma([16, 16, 16], 1, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_16x16x16_bf16", GFX950, matrix!(mfma([16, 16, 16], 1, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_32x32x8_bf16", GFX942, matrix!(mfma([32, 32, 8], 1, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_32x32x8_bf16", GFX950, matrix!(mfma([32, 32, 8], 1, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_4x4x4_16b_bf16", GFX942, matrix!(mfma([4, 4, 4], 16, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_4x4x4_16b_bf16", GFX950, matrix!(mfma([4, 4, 4], 16, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_16x16x4_4b_bf16", GFX942, matrix!(mfma([16, 16, 4], 4, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_16x16x4_4b_bf16", GFX950, matrix!(mfma([16, 16, 4], 4, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_32x32x4_2b_bf16", GFX942, matrix!(mfma([32, 32, 4], 2, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_32x32x4_2b_bf16", GFX950, matrix!(mfma([32, 32, 4], 2, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_bf16", GFX950, matrix!(mfma([16, 16, 32], 1, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_bf16", GFX950, matrix!(mfma([32, 32, 16], 1, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x32_bf16", GFX942, matrix!(smfmac(16, 16, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Measured),
    row("v_smfmac_f32_16x16x32_bf16", GFX950, matrix!(smfmac(16, 16, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x16_bf16", GFX942, matrix!(smfmac(32, 8, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Measured),
    row("v_smfmac_f32_32x32x16_bf16", GFX950, matrix!(smfmac(32, 8, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_bf16", GFX950, matrix!(smfmac(16, 32, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_bf16", GFX950, matrix!(smfmac(32, 16, &[BF16], &[BF16], Aligned(&CDNA_WORDS))), Copied("gfx942")),
    row("v_mfma_f32_16x16x8_xf32", GFX942, matrix!(mfma([16, 16, 8], 1, &[Xf32], &[Xf32], Aligned(&CDNA_WORDS))), Measured),
    row("v_mfma_f32_32x32x4_xf32", GFX942, matrix!(mfma([32, 32, 4], 1, &[Xf32], &[Xf32], Aligned(&CDNA_WORDS))), Measured),

    row("v_mfma_f32_16x16x32_fp8_fp8", GFX942, matrix!(mfma([16, 16, 32], 1, &[FP8_FNUZ], &[FP8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_mfma_f32_16x16x32_fp8_fp8", GFX950, matrix!(mfma([16, 16, 32], 1, &[FP8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_fp8_fp8", GFX942, matrix!(mfma([32, 32, 16], 1, &[FP8_FNUZ], &[FP8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_mfma_f32_32x32x16_fp8_fp8", GFX950, matrix!(mfma([32, 32, 16], 1, &[FP8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_fp8_fp8", GFX942, matrix!(smfmac(16, 32, &[FP8_FNUZ], &[FP8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_smfmac_f32_16x16x64_fp8_fp8", GFX950, matrix!(smfmac(16, 32, &[FP8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_fp8_fp8", GFX942, matrix!(smfmac(32, 16, &[FP8_FNUZ], &[FP8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_smfmac_f32_32x32x32_fp8_fp8", GFX950, matrix!(smfmac(32, 16, &[FP8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x128_fp8_fp8", GFX950, matrix!(smfmac(16, 64, &[FP8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x64_fp8_fp8", GFX950, matrix!(smfmac(32, 32, &[FP8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_fp8_bf8", GFX942, matrix!(mfma([16, 16, 32], 1, &[FP8_FNUZ], &[BF8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_mfma_f32_16x16x32_fp8_bf8", GFX950, matrix!(mfma([16, 16, 32], 1, &[FP8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_fp8_bf8", GFX942, matrix!(mfma([32, 32, 16], 1, &[FP8_FNUZ], &[BF8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_mfma_f32_32x32x16_fp8_bf8", GFX950, matrix!(mfma([32, 32, 16], 1, &[FP8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_fp8_bf8", GFX942, matrix!(smfmac(16, 32, &[FP8_FNUZ], &[BF8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_smfmac_f32_16x16x64_fp8_bf8", GFX950, matrix!(smfmac(16, 32, &[FP8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_fp8_bf8", GFX942, matrix!(smfmac(32, 16, &[FP8_FNUZ], &[BF8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_smfmac_f32_32x32x32_fp8_bf8", GFX950, matrix!(smfmac(32, 16, &[FP8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x128_fp8_bf8", GFX950, matrix!(smfmac(16, 64, &[FP8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x64_fp8_bf8", GFX950, matrix!(smfmac(32, 32, &[FP8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_bf8_fp8", GFX942, matrix!(mfma([16, 16, 32], 1, &[BF8_FNUZ], &[FP8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_mfma_f32_16x16x32_bf8_fp8", GFX950, matrix!(mfma([16, 16, 32], 1, &[BF8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_bf8_fp8", GFX942, matrix!(mfma([32, 32, 16], 1, &[BF8_FNUZ], &[FP8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_mfma_f32_32x32x16_bf8_fp8", GFX950, matrix!(mfma([32, 32, 16], 1, &[BF8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_bf8_fp8", GFX942, matrix!(smfmac(16, 32, &[BF8_FNUZ], &[FP8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_smfmac_f32_16x16x64_bf8_fp8", GFX950, matrix!(smfmac(16, 32, &[BF8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_bf8_fp8", GFX942, matrix!(smfmac(32, 16, &[BF8_FNUZ], &[FP8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_smfmac_f32_32x32x32_bf8_fp8", GFX950, matrix!(smfmac(32, 16, &[BF8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x128_bf8_fp8", GFX950, matrix!(smfmac(16, 64, &[BF8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x64_bf8_fp8", GFX950, matrix!(smfmac(32, 32, &[BF8], &[FP8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_mfma_f32_16x16x32_bf8_bf8", GFX942, matrix!(mfma([16, 16, 32], 1, &[BF8_FNUZ], &[BF8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_mfma_f32_16x16x32_bf8_bf8", GFX950, matrix!(mfma([16, 16, 32], 1, &[BF8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_mfma_f32_32x32x16_bf8_bf8", GFX942, matrix!(mfma([32, 32, 16], 1, &[BF8_FNUZ], &[BF8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_mfma_f32_32x32x16_bf8_bf8", GFX950, matrix!(mfma([32, 32, 16], 1, &[BF8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x64_bf8_bf8", GFX942, matrix!(smfmac(16, 32, &[BF8_FNUZ], &[BF8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_smfmac_f32_16x16x64_bf8_bf8", GFX950, matrix!(smfmac(16, 32, &[BF8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x32_bf8_bf8", GFX942, matrix!(smfmac(32, 16, &[BF8_FNUZ], &[BF8_FNUZ], Aligned(&CDNA_BYTES))), Measured),
    row("v_smfmac_f32_32x32x32_bf8_bf8", GFX950, matrix!(smfmac(32, 16, &[BF8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_16x16x128_bf8_bf8", GFX950, matrix!(smfmac(16, 64, &[BF8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),
    row("v_smfmac_f32_32x32x64_bf8_bf8", GFX950, matrix!(smfmac(32, 32, &[BF8], &[BF8], Aligned(&CDNA_BYTES))), Copied("gfx942")),

    row("v_mfma_f32_16x16x128_f8f6f4", GFX950, matrix!(mfma([16, 16, 128], 1, SMALL, SMALL, Aligned(&CDNA_SMALL))), Assumed("27 of 4,096 sums differ")),
    row("v_mfma_scale_f32_16x16x128_f8f6f4", GFX950, matrix!(mfma([16, 16, 128], 1, SMALL, SMALL, Aligned(&CDNA_SMALL))), Assumed("27 of 4,096 sums differ")),
    row("v_mfma_f32_32x32x64_f8f6f4", GFX950, matrix!(mfma([32, 32, 64], 1, SMALL, SMALL, Aligned(&CDNA_SMALL))), Assumed("27 of 4,096 sums differ")),
    row("v_mfma_scale_f32_32x32x64_f8f6f4", GFX950, matrix!(mfma([32, 32, 64], 1, SMALL, SMALL, Aligned(&CDNA_SMALL))), Assumed("27 of 4,096 sums differ")),

    row("v_mfma_f32_4x4x1_16b_f32", GFX942, matrix!(mfma([4, 4, 1], 16, &[F32], &[F32], Fused32)), Measured),
    row("v_mfma_f32_4x4x1_16b_f32", GFX950, matrix!(mfma([4, 4, 1], 16, &[F32], &[F32], Fused32)), Copied("gfx942")),
    row("v_mfma_f32_16x16x1_4b_f32", GFX942, matrix!(mfma([16, 16, 1], 4, &[F32], &[F32], Fused32)), Measured),
    row("v_mfma_f32_16x16x1_4b_f32", GFX950, matrix!(mfma([16, 16, 1], 4, &[F32], &[F32], Fused32)), Copied("gfx942")),
    row("v_mfma_f32_32x32x1_2b_f32", GFX942, matrix!(mfma([32, 32, 1], 2, &[F32], &[F32], Fused32)), Measured),
    row("v_mfma_f32_32x32x1_2b_f32", GFX950, matrix!(mfma([32, 32, 1], 2, &[F32], &[F32], Fused32)), Copied("gfx942")),
    row("v_mfma_f32_16x16x4_f32", GFX942, matrix!(mfma([16, 16, 4], 1, &[F32], &[F32], Fused32)), Measured),
    row("v_mfma_f32_16x16x4_f32", GFX950, matrix!(mfma([16, 16, 4], 1, &[F32], &[F32], Fused32)), Copied("gfx942")),
    row("v_mfma_f32_32x32x2_f32", GFX942, matrix!(mfma([32, 32, 2], 1, &[F32], &[F32], Fused32)), Measured),
    row("v_mfma_f32_32x32x2_f32", GFX950, matrix!(mfma([32, 32, 2], 1, &[F32], &[F32], Fused32)), Copied("gfx942")),
    row("v_mfma_f64_16x16x4_f64", GFX942, matrix!(mfma([16, 16, 4], 1, &[F64], &[F64], Fused64)), Measured),
    row("v_mfma_f64_16x16x4_f64", GFX950, matrix!(mfma([16, 16, 4], 1, &[F64], &[F64], Fused64)), Copied("gfx942")),
    row("v_mfma_f64_4x4x4_4b_f64", GFX942, matrix!(mfma([4, 4, 4], 4, &[F64], &[F64], Fused64)), Measured),
    row("v_mfma_f64_4x4x4_4b_f64", GFX950, matrix!(mfma([4, 4, 4], 4, &[F64], &[F64], Fused64)), Copied("gfx942")),
    row("v_mfma_i32_4x4x4_16b_i8", GFX942, matrix!(mfma([4, 4, 4], 16, &[I8], &[I8], Integer)), Measured),
    row("v_mfma_i32_4x4x4_16b_i8", GFX950, matrix!(mfma([4, 4, 4], 16, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_mfma_i32_16x16x4_4b_i8", GFX942, matrix!(mfma([16, 16, 4], 4, &[I8], &[I8], Integer)), Measured),
    row("v_mfma_i32_16x16x4_4b_i8", GFX950, matrix!(mfma([16, 16, 4], 4, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_mfma_i32_32x32x4_2b_i8", GFX942, matrix!(mfma([32, 32, 4], 2, &[I8], &[I8], Integer)), Measured),
    row("v_mfma_i32_32x32x4_2b_i8", GFX950, matrix!(mfma([32, 32, 4], 2, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_mfma_i32_16x16x32_i8", GFX942, matrix!(mfma([16, 16, 32], 1, &[I8], &[I8], Integer)), Measured),
    row("v_mfma_i32_16x16x32_i8", GFX950, matrix!(mfma([16, 16, 32], 1, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_mfma_i32_32x32x16_i8", GFX942, matrix!(mfma([32, 32, 16], 1, &[I8], &[I8], Integer)), Measured),
    row("v_mfma_i32_32x32x16_i8", GFX950, matrix!(mfma([32, 32, 16], 1, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_mfma_i32_16x16x64_i8", GFX950, matrix!(mfma([16, 16, 64], 1, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_mfma_i32_32x32x32_i8", GFX950, matrix!(mfma([32, 32, 32], 1, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_smfmac_i32_16x16x64_i8", GFX942, matrix!(smfmac(16, 32, &[I8], &[I8], Integer)), Measured),
    row("v_smfmac_i32_16x16x64_i8", GFX950, matrix!(smfmac(16, 32, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_smfmac_i32_32x32x32_i8", GFX942, matrix!(smfmac(32, 16, &[I8], &[I8], Integer)), Measured),
    row("v_smfmac_i32_32x32x32_i8", GFX950, matrix!(smfmac(32, 16, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_smfmac_i32_16x16x128_i8", GFX950, matrix!(smfmac(16, 64, &[I8], &[I8], Integer)), Copied("gfx942")),
    row("v_smfmac_i32_32x32x64_i8", GFX950, matrix!(smfmac(32, 32, &[I8], &[I8], Integer)), Copied("gfx942")),
];

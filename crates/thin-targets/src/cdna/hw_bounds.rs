//! The hardware bounds of the CDNA wait-state rules ([`HwBounds`]): what
//! the hardware needs, where measured, for the emulator's model of a read
//! inside a hazard window (it gets the register's value from before the
//! write) and the static check's "inside the hardware bound" column.
//!
//! gfx942 (MI300X): measured. Each probe a writer, exactly N wait states
//! (N `s_nop 0`), the reader; 256 iterations over 311,296 work-items at 1 and
//! at 4 waves per SIMD, every value read compared with the true one; the
//! bound is the smallest N from which none of about 160 M reads was stale
//! (docs/dev/hazard-rules.md, "Hardware bounds"). gfx950: none measured,
//! every bound the rule's own (LLVM's reading), marked unmeasured.

use thin_ir::{Instr, Operand, Snapshot};
use thin_passes::hazards::{Bound, HwBounds, Rule, Timing, UNIT};
use thin_target::{phys_named, Flags, Kind};

use super::hazards::MatClass;

/// gfx942's measured bounds.
pub struct Gfx942;

/// Whether `i` is a packed-f32 VALU op (`v_pk_{fma,mul,add}_f32`).
fn packed_f32(i: &Instr) -> bool {
    matches!(
        i.form().op.as_str(),
        "v_pk_fma_f32" | "v_pk_mul_f32" | "v_pk_add_f32"
    )
}

/// An XDL result register's bound to a VALU read, by its index `d` among
/// the `n` registers of the destination; None where not measured. Results
/// land in register pairs, progressively: 2-pass (4 registers) 4, 4, 5, 5;
/// 4-pass (4) 5, 5, 7, 7; 8-pass (16) 4 + d / 2. Measured on
/// `v_mfma_f32_4x4x4_16b_f16`, `_16x16x16_{f16,bf16}`, `_16x16x32_fp8_fp8`,
/// `_16x16x8_xf32`, `v_mfma_i32_16x16x32_i8`, `_32x32x8_f16`,
/// `_32x32x16_fp8_fp8`, `_32x32x4_xf32`, `v_mfma_i32_32x32x16_i8`.
fn xdl(p: u32, n: u32, d: u32) -> Option<u32> {
    match (p, n) {
        (2, 4) => Some([4, 4, 5, 5][d as usize]),
        (4, 4) => Some([5, 5, 7, 7][d as usize]),
        (8, 16) => Some(4 + d / 2),
        _ => None,
    }
}

/// The f32-input (SMFMA) results' bound: only the last register pair is
/// late (4x4 4, 16x16 10, 32x32 17); the others read correctly with no
/// wait. Measured on `v_mfma_f32_4x4x1_16b_f32`, `_16x16x4_f32`,
/// `_32x32x2_f32`.
fn smfma(p: u32, n: u32, d: u32) -> Option<u32> {
    let last = d + 2 >= n;
    match (p, n) {
        (2, 4) => Some(if last { 4 } else { 0 }),
        (8, 4) => Some(if last { 10 } else { 0 }),
        (16, 16) => Some(if last { 17 } else { 0 }),
        _ => None,
    }
}

/// The f64 (DGEMM) results' bound: 4x4x4 6; 16x16x4 by f64 result
/// 0, 10, 0, 11 (`v_mfma_f64_4x4x4_4b_f64`, `_16x16x4_f64`).
fn dgemm(p: u32, n: u32, d: u32) -> Option<u32> {
    match (p, n) {
        (4, 2) => Some(6),
        (8, 8) => Some([0, 10, 0, 11][(d / 2) as usize]),
        _ => None,
    }
}

impl HwBounds for Gfx942 {
    /// Measured with N fillers of one kind between an MFMA and the read of
    /// its first / last result register (4-pass: 5 / 7 states needed;
    /// 8-pass: 4 / 11), at 1 and 4 waves per SIMD:
    ///
    /// - a 4-byte instruction (SALU, `s_waitcnt`, VOP1 / VOP2) covers one
    ///   wait state, an 8-byte one (VOP3, `v_perm_b32`, buffer / DS / SMEM
    ///   loads) 7/6 (6 of them cover 7, 10 cover 11, 5 not 7);
    /// - `v_pk_{fma,mul,add}_f32` 6 (one covers 5 but not 7, two cover 11);
    /// - a transcendental (`v_exp_f32`) 4;
    /// - a matrix op issues once the matrix pipe is free: the producer's
    ///   passes, then each one's own (a 2-pass filler after a 4-pass
    ///   producer covers 4, two 6, three 8; after an 8-pass one, three
    ///   needed for 11).
    ///
    /// Longer encodings (a VOP3 literal) are taken as 8-byte ones.
    fn timing(&self, s: &Snapshot, i: &Instr, bytes: Option<u32>) -> Option<Timing> {
        if i.form().op == "s_nop" {
            return None;
        }
        let by_size = if bytes.unwrap_or(4) > 4 { 7 } else { UNIT };
        let passes = MatClass::of(s, i).map_or(0, |(c, _)| c.passes());
        let cost = if packed_f32(i) {
            6 * UNIT
        } else if i.form().flags.has(Flags::TRANS) {
            4 * UNIT
        } else {
            by_size
        };
        Some(Timing { cost, passes })
    }

    fn bound(
        &self,
        s: &Snapshot,
        rule: &Rule,
        prev: &Instr,
        cur: &Instr,
        range: Option<((char, u32, u32), u32)>,
        states: u32,
    ) -> Bound {
        let un = Bound::Unmeasured(states);
        let cur_op = cur.form().op.as_str();
        match rule.name {
            // A matrix result read by a VALU op (not a WAW): by register.
            "matrix_valu" => {
                let (Some(((f, _, n), d)), Some((cls, false))) = (range, MatClass::of(s, prev))
                else {
                    return un;
                };
                if f != 'v' && f != 'a' {
                    return un;
                }
                let b = match cls {
                    MatClass::Xdl(p) => xdl(p, n, d),
                    MatClass::Smfma(p) => smfma(p, n, d),
                    MatClass::Dgemm(p) => dgemm(p, n, d),
                };
                b.map_or(un, Bound::Measured)
            }
            // A VALU SGPR / VCC write read by a VALU op: as a lane select
            // (v_readlane / v_writelane) 4; as a constant (v_cndmask,
            // v_addc, an SGPR source) never stale (0). v_div_fmas's VCC, an
            // explicit EXEC and a matrix reader: not measured.
            "valu_sgpr_read" => {
                let Some(((f, first, _), d)) = range else {
                    return un;
                };
                if cur.form().kind != Kind::Valu || cur_op.starts_with("v_div_fmas") {
                    return un;
                }
                let vcc = phys_named("vcc").map(|p| p.number as u32);
                let lane_select = matches!(cur_op, "v_readlane_b32" | "v_writelane_b32")
                    && match cur.ops().get(2) {
                        Some(Operand::Reg(r)) => {
                            f == 's' && r.file == 's' && {
                                let p = s.phys(r);
                                p <= first + d && first + d < p + r.n
                            }
                        }
                        _ => false,
                    };
                if lane_select {
                    Bound::Measured(4)
                } else if f == 's' || (f == 'p' && Some(first + d) == vcc) {
                    Bound::Measured(0)
                } else {
                    un
                }
            }
            // A VALU SGPR write read by a VMEM op: 4 (measured on soffset;
            // the descriptor and saddr operands taken the same).
            "valu_sgpr_mem" => match (range, cur.form().kind) {
                (Some((('s', _, _), _)), Kind::Vmem) => Bound::Measured(4),
                _ => un,
            },
            // A VALU VGPR write read by v_readlane / v_readfirstlane: 1.
            "valu_vgpr_readlane" => Bound::Measured(1),
            // A VALU VGPR write read by a DPP op: never stale.
            "valu_dpp" => Bound::Measured(0),
            // An SALU M0 write read by an LDS DMA (its LDS address): never
            // stale; other M0 readers not measured.
            "m0_read" => {
                let dma = cur_op.starts_with("global_load_lds")
                    || (cur.form().kind == Kind::Vmem && cur.field_named("lds").is_some());
                if dma {
                    Bound::Measured(0)
                } else {
                    un
                }
            }
            // An XDL op's late SrcC read overwritten by a VALU op: 4-pass
            // never (0); 8-pass first register 0, last 5 (the registers
            // between take the last one's bound).
            "srcc_war" => match (range, MatClass::of(s, prev)) {
                (Some(_), Some((MatClass::Xdl(4), false))) => Bound::Measured(0),
                (Some((_, d)), Some((MatClass::Xdl(8), false))) => {
                    Bound::Measured(if d == 0 { 0 } else { 5 })
                }
                _ => un,
            },
            _ => un,
        }
    }
}

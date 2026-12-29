//! What works on scalars, on registers by number, and on MODE. Floats are in `floats.rs`.
//!
//! Where SCC is written and nothing else is said, it is whether the result is not 0.

use super::*;

/// What `_saveexec` gives of EXEC before and after: that is its register, EXEC and SCC.
fn saved<T: PartialEq + Default + Copy>(old: T, new: T) -> (T, T, bool) {
    (old, new, new != T::default())
}

/// Whether `hwreg(..)` means bits of MODE that we know: those of all targets and `more`.
fn may_write(code: u64, more: u32) -> bool {
    codes::of_mode(code).is_some_and(|bits| bits & !(Mode::FIELDS | more) == 0)
}

/// How often a clock goes on that no result should rest on.
const RATE: &str = "how often its clock goes on is a guess";

pub static ROWS: &[&[Row]] = &[
    op!("s_mov_b32" u32, "s_mov_b64" u64 => |a: T| a),
    op!("s_movk_i32" => |a: i16| i32::from(a)),
    op!("s_cmov_b32" u32, "s_cmov_b64" u64 => |d: T, a: T, scc: bool| if scc { a } else { d }),
    op!("s_cmovk_i32" => |d: i32, a: i16, scc: bool| if scc { a.into() } else { d }),
    op!("s_cselect_b32" u32, "s_cselect_b64" u64 => |a: T, b: T, scc: bool| if scc { a } else { b }),

    op!("s_not_b32" u32, "s_not_b64" u64 => |a: T| nonzero(!a)),
    op!("s_and_b32" u32, "s_and_b64" u64 => |a: T, b: T| nonzero(a & b)),
    op!("s_or_b32" u32, "s_or_b64" u64 => |a: T, b: T| nonzero(a | b)),
    op!("s_xor_b32" u32, "s_xor_b64" u64 => |a: T, b: T| nonzero(a ^ b)),
    op!("s_nand_b32" u32, "s_nand_b64" u64 => |a: T, b: T| nonzero(!(a & b))),
    op!("s_nor_b32" u32, "s_nor_b64" u64 => |a: T, b: T| nonzero(!(a | b))),
    op!("s_xnor_b32" u32, "s_xnor_b64" u64 => |a: T, b: T| nonzero(!(a ^ b))),
    op!("s_and_not1_b32 s_andn2_b32" u32, "s_and_not1_b64 s_andn2_b64" u64 => |a: T, b: T| nonzero(a & !b)),
    op!("s_or_not1_b32 s_orn2_b32" u32, "s_or_not1_b64 s_orn2_b64" u64 => |a: T, b: T| nonzero(a | !b)),
    op!("s_and_saveexec_b32" u32, "s_and_saveexec_b64" u64 => |a: T, exec: T| saved(exec, a & exec)),
    op!("s_or_saveexec_b32" u32, "s_or_saveexec_b64" u64 => |a: T, exec: T| saved(exec, a | exec)),
    op!("s_xor_saveexec_b32" u32, "s_xor_saveexec_b64" u64 => |a: T, exec: T| saved(exec, a ^ exec)),
    op!("s_nand_saveexec_b32" u32, "s_nand_saveexec_b64" u64 => |a: T, exec: T| saved(exec, !(a & exec))),
    op!("s_nor_saveexec_b32" u32, "s_nor_saveexec_b64" u64 => |a: T, exec: T| saved(exec, !(a | exec))),
    op!("s_xnor_saveexec_b32" u32, "s_xnor_saveexec_b64" u64 => |a: T, exec: T| saved(exec, !(a ^ exec))),
    op!("s_and_not0_saveexec_b32" u32, "s_and_not0_saveexec_b64 s_andn1_saveexec_b64" u64 => |a: T, exec: T| saved(exec, !a & exec)),
    op!("s_and_not1_saveexec_b32" u32, "s_and_not1_saveexec_b64 s_andn2_saveexec_b64" u64 => |a: T, exec: T| saved(exec, a & !exec)),
    op!("s_or_not0_saveexec_b32" u32, "s_or_not0_saveexec_b64 s_orn1_saveexec_b64" u64 => |a: T, exec: T| saved(exec, !a | exec)),
    op!("s_or_not1_saveexec_b32" u32, "s_or_not1_saveexec_b64 s_orn2_saveexec_b64" u64 => |a: T, exec: T| saved(exec, a | !exec)),
    // (`_wrexec`: the register gets the new one too.)
    op!("s_and_not0_wrexec_b32" u32, "s_and_not0_wrexec_b64 s_andn1_wrexec_b64" u64 => |a: T, exec: T| saved(!a & exec, !a & exec)),
    op!("s_and_not1_wrexec_b32" u32, "s_and_not1_wrexec_b64 s_andn2_wrexec_b64" u64 => |a: T, exec: T| saved(a & !exec, a & !exec)),

    op!("s_wqm_b32" u32, "s_wqm_b64" u64 => |a: T| nonzero(doubled(doubled(quads(a.into()) as u32) as u32) as T)),
    op!("s_quadmask_b32" u32, "s_quadmask_b64" u64 => |a: T| nonzero(quads(a.into()) as T)),
    op!("s_bitreplicate_b64_b32" => |a: u32| doubled(a)),
    op!("s_brev_b32" u32, "s_brev_b64" u64 => |a: T| a.reverse_bits()),
    op!("s_bcnt0_i32_b32" u32, "s_bcnt0_i32_b64" u64 => |a: T| nonzero(a.count_zeros())),
    op!("s_bcnt1_i32_b32" u32, "s_bcnt1_i32_b64" u64 => |a: T| nonzero(a.count_ones())),
    op!("s_ctz_i32_b32 s_ff1_i32_b32" u32, "s_ctz_i32_b64 s_ff1_i32_b64" u64 => |a: T| trailing(a.into())),
    op!("s_ff0_i32_b32" u32, "s_ff0_i32_b64" u64 => |a: T| trailing((!a).into())),
    op!("s_clz_i32_u32 s_flbit_i32_b32" u32, "s_clz_i32_u64 s_flbit_i32_b64" u64 => |a: T| leading(a.into(), T::BITS)),
    op!("s_cls_i32 s_flbit_i32" i32, "s_cls_i32_i64 s_flbit_i32_i64" i64 => |a: T| leading_signs(a.into(), T::BITS)),
    op!("s_sext_i32_i8" i8, "s_sext_i32_i16" i16 => |a: T| i32::from(a)),
    op!("s_bitcmp0_b32" u32, "s_bitcmp0_b64" u64 => |a: T, n: u32| a >> (n % T::BITS) & 1 == 0),
    op!("s_bitcmp1_b32" u32, "s_bitcmp1_b64" u64 => |a: T, n: u32| a >> (n % T::BITS) & 1 == 1),
    op!("s_bitset0_b32" u32, "s_bitset0_b64" u64 => |d: T, n: u32| d & !(1 << (n % T::BITS))),
    op!("s_bitset1_b32" u32, "s_bitset1_b64" u64 => |d: T, n: u32| d | 1 << (n % T::BITS)),
    op!("s_bfm_b32" u32, "s_bfm_b64" u64 => |width: u32, at: u32| (below(width % T::BITS) as T) << (at % T::BITS)),
    op!("s_bfe_u32" u32, "s_bfe_u64" u64 => |a: T, how: u32| nonzero(field(a.into(), how % T::BITS, how >> 16 & 127) as T)),
    op!("s_bfe_i32" i32, "s_bfe_i64" i64 => |a: T, how: u32| nonzero(signed_field(a.into(), how % T::BITS, how >> 16 & 127) as T)),
    op!("s_lshl_b32" u32, "s_lshl_b64" u64 => |a: T, by: u32| nonzero(a << (by % T::BITS))),
    op!("s_lshr_b32" u32, "s_lshr_b64" u64, "s_ashr_i32" i32, "s_ashr_i64" i64 => |a: T, by: u32| nonzero(a >> (by % T::BITS))),
    op!("s_pack_ll_b32_b16" => |a: u16, b: u16| [a, b]),
    op!("s_pack_lh_b32_b16" => |a: u16, b: u32| [a, (b >> 16) as u16]),
    op!("s_pack_hl_b32_b16" => |a: u32, b: u16| [(a >> 16) as u16, b]),
    op!("s_pack_hh_b32_b16" => |a: u32, b: u32| [(a >> 16) as u16, (b >> 16) as u16]),

    // SCC is a carry, a borrow, or that the result is past the end of its type.
    op!("s_add_co_u32 s_add_u32" u32, "s_add_co_i32 s_add_i32" i32 => |a: T, b: T| a.overflowing_add(b)),
    op!("s_sub_co_u32 s_sub_u32" u32, "s_sub_co_i32 s_sub_i32" i32 => |a: T, b: T| a.overflowing_sub(b)),
    op!("s_addk_co_i32 s_addk_i32" => |d: i32, a: i16| d.overflowing_add(a.into())),
    op!("s_add_co_ci_u32 s_addc_u32" => |a: u32, b: u32, scc: bool| add_with(a, b, scc)),
    op!("s_sub_co_ci_u32 s_subb_u32" => |a: u32, b: u32, scc: bool| sub_with(a, b, scc)),
    op!("s_lshl1_add_u32" => |a: u32, b: u32| shift_add(a, 1, b)),
    op!("s_lshl2_add_u32" => |a: u32, b: u32| shift_add(a, 2, b)),
    op!("s_lshl3_add_u32" => |a: u32, b: u32| shift_add(a, 3, b)),
    op!("s_lshl4_add_u32" => |a: u32, b: u32| shift_add(a, 4, b)),
    // SCC: the first is chosen; of two equal ones the second is, where the guide has the first
    // (measured on gfx1201).
    op!("s_min_u32" u32, "s_min_i32" i32 => |a: T, b: T| (a.min(b), a < b); copied("gfx1201")),
    op!("s_max_u32" u32, "s_max_i32" i32 => |a: T, b: T| (a.max(b), a > b); copied("gfx1201")),
    op!("s_abs_i32" => |a: i32| nonzero(a.wrapping_abs())),
    op!("s_absdiff_i32" => |a: i32, b: i32| nonzero(a.wrapping_sub(b).wrapping_abs())),
    // These do not write it.
    op!("s_add_nc_u64" => |a: u64, b: u64| a.wrapping_add(b)),
    op!("s_sub_nc_u64" => |a: u64, b: u64| a.wrapping_sub(b)),
    op!("s_mul_i32" u32, "s_mul_u64" u64 => |a: T, b: T| a.wrapping_mul(b)),
    op!("s_mulk_i32" => |d: i32, a: i16| d.wrapping_mul(a.into())),

    // M0 is added to the number of the source's register, of the result's, or ten bits to each. Past the
    // last the source is s0, and a result is not written.
    op!("s_movrels_b32" => across move_scalar(1, |m0| [m0, 0])),
    op!("s_movrels_b64" => across move_scalar(2, |m0| [m0, 0])),
    op!("s_movreld_b32" => across move_scalar(1, |m0| [0, m0])),
    op!("s_movreld_b64" => across move_scalar(2, |m0| [0, m0])),
    op!("s_movrelsd_2_b32" => across move_scalar(1, |m0| [m0 & 0x3FF, m0 >> 16 & 0x3FF])),
    op!("s_setvskip" => across skip),
    op!("s_set_gpr_idx_on" => across index_on),
    op!("s_set_gpr_idx_off" => across index_off),
    op!("s_set_gpr_idx_idx" => across write_index(codes::INDEX)),
    op!("s_set_gpr_idx_mode" => across write_index(codes::INDEXED)),
    op!("s_setreg_b32 s_setreg_imm32_b32" => across write_register; about(|x| may_write(x, Mode::PREFETCHES)).on(GFX1201)),
    op!("s_setreg_b32 s_setreg_imm32_b32" => across write_register; about(|x| may_write(x, Mode::NANS | Mode::INDEXES | Mode::SKIPS)).on(CDNA)),
    op!("s_round_mode" => across write_mode(Mode::ROUNDS)),
    op!("s_denorm_mode" => across write_mode(Mode::SUBNORMALS)),
    op!("s_getreg_b32" => across read_register(Mode::NANS); about(|x| [codes::MODE, codes::CYCLES[0], codes::CYCLES[1]].contains(&(x as u32 & 63))).on(GFX1201)),
    op!("s_getreg_b32" => across read_register(0); about(|x| x as u32 & 63 == codes::MODE).on(CDNA)),
    op!("s_memtime" => across read_clock(1, 2); assumed(RATE)),
    op!("s_memrealtime" => across read_clock(20, 2); assumed(RATE)),
    op!("s_sendmsg_rtn_b32" => across read_clock(20, 1); about(|x| x == codes::GET_REALTIME).assumed(RATE)),
    op!("s_sendmsg_rtn_b64" => across read_clock(20, 2); about(|x| x == codes::GET_REALTIME).assumed(RATE)),
    op!("s_sendmsg" => across nothing; about(|x| x & 0xFF == codes::DEALLOC_VGPRS)),
];

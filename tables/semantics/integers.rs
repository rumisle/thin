//! Vector moves, bits and integers, and what works across lanes.

use super::*;

pub static ROWS: &[&[Row]] = &[
    op!("v_mov_b32 v_accvgpr_read_b32 v_accvgpr_write_b32 v_accvgpr_mov_b32" u32, "v_mov_b16" u16, "v_mov_b64" u64 => |a: T| a),
    op!("v_pk_mov_b32" => |a: [u32; 2], b: [u32; 2]| [a[0], b[0]]),
    op!("v_swap_b32" u32, "v_swap_b16" u16 => |a: T, b: T| (b, a)),
    op!("v_cndmask_b32" u32, "v_cndmask_b16" u16 => |a: T, b: T, second: bool| if second { b } else { a }),

    op!("v_not_b32" u32, "v_not_b16" u16 => |a: T| !a),
    op!("v_and_b32" u32, "v_and_b16" u16 => |a: T, b: T| a & b),
    op!("v_or_b32" u32, "v_or_b16" u16 => |a: T, b: T| a | b),
    op!("v_xor_b32" u32, "v_xor_b16" u16 => |a: T, b: T| a ^ b),
    op!("v_xnor_b32" => |a: u32, b: u32| !(a ^ b)),
    op!("v_or3_b32" => |a: u32, b: u32, c: u32| a | b | c),
    op!("v_xor3_b32" => |a: u32, b: u32, c: u32| a ^ b ^ c),
    op!("v_and_or_b32" => |a: u32, b: u32, c: u32| a & b | c),
    op!("v_bfi_b32" => |mask: u32, a: u32, b: u32| mask & a | !mask & b),
    op!("v_bitop3_b32" => |a: u32, b: u32, c: u32, table: u32| by_table(a, b, c, table); fields(&[F::Bitop3])),
    op!("v_bitop3_b16" => |a: u16, b: u16, c: u16, table: u32| by_table(a.into(), b.into(), c.into(), table) as u16; fields(&[F::Bitop3]).keeps()),

    op!("v_lshlrev_b32" u32, "v_lshlrev_b64" u64 => |by: u32, a: T| a << (by % T::BITS)),
    op!("v_lshrrev_b32" u32, "v_lshrrev_b64" u64, "v_ashrrev_i32" i32, "v_ashrrev_i64" i64 => |by: u32, a: T| a >> (by % T::BITS)),
    op!("v_lshlrev_b16" => |by: u16, a: u16| a << (by % 16)),
    op!("v_lshrrev_b16" u16, "v_ashrrev_i16" i16 => |by: u16, a: T| a >> (by % 16)),
    op!("v_pk_lshlrev_b16" => |by: [u16; 2], a: [u16; 2]| zip(by, a, |by, a| a << (by % 16))),
    op!("v_pk_lshrrev_b16" u16, "v_pk_ashrrev_i16" i16 => |by: [u16; 2], a: [T; 2]| zip(by, a, |by, a| a >> (by % 16))),
    op!("v_lshl_or_b32" => |a: u32, by: u32, b: u32| a << (by % 32) | b),
    op!("v_alignbit_b32" => |a: u32, b: u32, by: u32| (pair(b, a, 32) >> (by % 32)) as u32),
    op!("v_alignbyte_b32" => |a: u32, b: u32, by: u32| (pair(b, a, 32) >> (8 * (by % 4))) as u32),
    op!("v_perm_b32" => |a: u32, b: u32, chosen: u32| permuted(a, b, chosen)),
    op!("v_bfe_u32" => |a: u32, at: u32, width: u32| field(a.into(), at % 32, width % 32) as u32),
    op!("v_bfe_i32" => |a: i32, at: u32, width: u32| signed_field(a.into(), at % 32, width % 32) as i32),
    op!("v_bfm_b32" => |width: u32, at: u32| (below(width % 32) as u32) << (at % 32)),
    op!("v_bfrev_b32" => |a: u32| a.reverse_bits()),
    op!("v_bcnt_u32_b32" => |a: u32, b: u32| a.count_ones().wrapping_add(b)),
    op!("v_clz_i32_u32 v_ffbh_u32" => |a: u32| leading(a.into(), 32)),
    op!("v_ctz_i32_b32 v_ffbl_b32" => |a: u32| trailing(a.into())),
    op!("v_cls_i32 v_ffbh_i32" => |a: i32| leading_signs(a.into(), 32)),
    op!("v_prng_b32" => |a: u32| next_noise(a)),

    // The last operand may be a scalar that says the lane; the first that is on where there is none.
    op!("v_readfirstlane_b32 v_readlane_b32" => across read_lane),
    op!("v_writelane_b32" => across write_lane),
    // Counts from this lane on.
    op!("v_mbcnt_lo_u32_b32" => across count_below(0)),
    op!("v_mbcnt_hi_u32_b32" => across count_below(32)),
    op!("v_permlane16_b32" => across permute(0); fields(&[F::OpSel])),
    op!("v_permlanex16_b32" => across permute(16); fields(&[F::OpSel])),
    op!("v_permlane16_swap_b32" => across swap_halves(16); fields(&[F::Fi, F::BoundCtrl])),
    op!("v_permlane32_swap_b32" => across swap_halves(32); fields(&[F::Fi, F::BoundCtrl])),
    op!("ds_bpermute_b32" => across fetch_lane; fields(&[F::Offset])),
    op!("ds_permute_b32" => across send_lane; fields(&[F::Offset])),
    op!("ds_swizzle_b32" => across swizzle; fields(&[F::Offset])),
    // M0 is added to the number of the source's register, of the result's, of both, or ten bits to each.
    op!("v_movrels_b32" => across move_row(|m0| [m0, 0])),
    op!("v_movreld_b32" => across move_row(|m0| [0, m0])),
    op!("v_movrelsd_b32" => across move_row(|m0| [m0, m0])),
    op!("v_movrelsd_2_b32" => across move_row(|m0| [m0 & 0x3FF, m0 >> 16 & 0x3FF])),

    op!("v_add_nc_u32 v_add_u32" u32, "v_add_nc_i32 v_add_i32" i32, "v_add_nc_u16 v_add_u16" u16, "v_add_nc_i16 v_add_i16" i16 =>
        |a: T, b: T| a.wrapping_add(b); clamped(&const { lanes!(|a: T, b: T| a.saturating_add(b)) })),
    op!("v_sub_nc_u32 v_sub_u32" u32, "v_sub_nc_i32 v_sub_i32" i32, "v_sub_nc_u16 v_sub_u16" u16, "v_sub_nc_i16 v_sub_i16" i16 =>
        |a: T, b: T| a.wrapping_sub(b); clamped(&const { lanes!(|a: T, b: T| a.saturating_sub(b)) })),
    op!("v_subrev_nc_u32 v_subrev_u32" u32, "v_subrev_u16" u16 =>
        |a: T, b: T| b.wrapping_sub(a); clamped(&const { lanes!(|a: T, b: T| b.saturating_sub(a)) })),
    op!("v_pk_add_u16" u16, "v_pk_add_i16" i16 =>
        |a: [T; 2], b: [T; 2]| zip(a, b, T::wrapping_add); clamped(&const { lanes!(|a: [T; 2], b: [T; 2]| zip(a, b, T::saturating_add)) })),
    op!("v_pk_sub_u16" u16, "v_pk_sub_i16" i16 =>
        |a: [T; 2], b: [T; 2]| zip(a, b, T::wrapping_sub); clamped(&const { lanes!(|a: [T; 2], b: [T; 2]| zip(a, b, T::saturating_sub)) })),
    op!("v_add_co_u32" => |a: u32, b: u32| a.overflowing_add(b)),
    op!("v_sub_co_u32" => |a: u32, b: u32| a.overflowing_sub(b)),
    op!("v_subrev_co_u32" => |a: u32, b: u32| b.overflowing_sub(a)),
    op!("v_add_co_ci_u32 v_addc_co_u32" => |a: u32, b: u32, c: bool| add_with(a, b, c)),
    op!("v_sub_co_ci_u32 v_subb_co_u32" => |a: u32, b: u32, c: bool| sub_with(a, b, c)),
    op!("v_subrev_co_ci_u32 v_subbrev_co_u32" => |a: u32, b: u32, c: bool| sub_with(b, a, c)),
    op!("v_add3_u32" => |a: u32, b: u32, c: u32| a.wrapping_add(b).wrapping_add(c)),
    op!("v_add_lshl_u32" => |a: u32, b: u32, by: u32| a.wrapping_add(b) << (by % 32)),
    op!("v_lshl_add_u32" => |a: u32, by: u32, b: u32| (a << (by % 32)).wrapping_add(b)),
    // Shifts by 5 to 7 do not shift.
    op!("v_lshl_add_u64" => |a: u64, by: u32, b: u64| (a << if by % 8 > 4 { 0 } else { by % 8 }).wrapping_add(b)),
    op!("v_xad_u32" => |a: u32, b: u32, c: u32| (a ^ b).wrapping_add(c)),
    op!("v_mul_lo_u32" u32, "v_mul_lo_u16" u16 => |a: T, b: T| a.wrapping_mul(b)),
    op!("v_mul_hi_u32" u32, "s_mul_hi_u32" u32 => |a: T, b: T| ((u64::from(a) * u64::from(b)) >> 32) as u32),
    op!("v_mul_hi_i32" i32, "s_mul_hi_i32" i32 => |a: T, b: T| ((i64::from(a) * i64::from(b)) >> 32) as i32),
    op!("v_mul_u32_u24" => |a: u32, b: u32| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF)),
    op!("v_mul_i32_i24" => |a: u32, b: u32| low24(a).wrapping_mul(low24(b))),
    op!("v_mul_hi_u32_u24" => |a: u32, b: u32| ((u64::from(a & 0xFF_FFFF) * u64::from(b & 0xFF_FFFF)) >> 32) as u32),
    op!("v_mul_hi_i32_i24" => |a: u32, b: u32| ((i64::from(low24(a)) * i64::from(low24(b))) >> 32) as i32),
    op!("v_mad_u32_u24" => |a: u32, b: u32, c: u32| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF).wrapping_add(c)),
    op!("v_mad_i32_i24" => |a: u32, b: u32, c: i32| low24(a).wrapping_mul(low24(b)).wrapping_add(c)),
    op!("v_mad_u32_u16" => |a: u16, b: u16, c: u32| (u32::from(a) * u32::from(b)).wrapping_add(c)),
    op!("v_mad_i32_i16" => |a: i16, b: i16, c: i32| (i32::from(a) * i32::from(b)).wrapping_add(c)),
    op!("v_mad_u16" u16, "v_mad_i16" i16 => |a: T, b: T, c: T| a.wrapping_mul(b).wrapping_add(c)),
    op!("v_mad_co_u64_u32 v_mad_u64_u32" => |a: u32, b: u32, c: u64| (u64::from(a) * u64::from(b)).overflowing_add(c)),
    // The mask has the 65th bit of the sum.
    op!("v_mad_co_i64_i32 v_mad_i64_i32" => |a: i32, b: i32, c: i64| {
        let (sum, over) = (i64::from(a) * i64::from(b)).overflowing_add(c);
        (sum, over != (sum < 0))
    }),
    op!("v_pk_mul_lo_u16" => |a: [u16; 2], b: [u16; 2]| zip(a, b, u16::wrapping_mul)),
    op!("v_pk_mad_u16 v_pk_mad_i16" => |a: [u16; 2], b: [u16; 2], c: [u16; 2]| zip3(a, b, c, |a, b, c| a.wrapping_mul(b).wrapping_add(c))),

    op!("v_min_u32" u32, "v_min_i32" i32, "v_min_u16" u16, "v_min_i16" i16 => |a: T, b: T| a.min(b)),
    op!("v_max_u32" u32, "v_max_i32" i32, "v_max_u16" u16, "v_max_i16" i16 => |a: T, b: T| a.max(b)),
    op!("v_pk_min_u16" u16, "v_pk_min_i16" i16 => |a: [T; 2], b: [T; 2]| zip(a, b, T::min)),
    op!("v_pk_max_u16" u16, "v_pk_max_i16" i16 => |a: [T; 2], b: [T; 2]| zip(a, b, T::max)),
    op!("v_min3_u32" u32, "v_min3_i32" i32, "v_min3_u16" u16, "v_min3_i16" i16 => |a: T, b: T, c: T| a.min(b).min(c)),
    op!("v_max3_u32" u32, "v_max3_i32" i32, "v_max3_u16" u16, "v_max3_i16" i16 => |a: T, b: T, c: T| a.max(b).max(c)),
    op!("v_med3_u32" u32, "v_med3_i32" i32, "v_med3_u16" u16, "v_med3_i16" i16 => |a: T, b: T, c: T| a.min(b).max(a.max(b).min(c))),
    op!("v_minmax_u32" u32, "v_minmax_i32" i32 => |a: T, b: T, c: T| a.min(b).max(c)),
    op!("v_maxmin_u32" u32, "v_maxmin_i32" i32 => |a: T, b: T, c: T| a.max(b).min(c)),

    // On bytes: how far apart they are, added up; `msad` leaves out those that are 0 in the second.
    op!("v_sad_u32" => |a: u32, b: u32, c: u32| a.abs_diff(b).wrapping_add(c)),
    op!("v_sad_u16" => |a: u32, b: u32, c: u32| (a & 0xFFFF).abs_diff(b & 0xFFFF).wrapping_add((a >> 16).abs_diff(b >> 16)).wrapping_add(c)),
    op!("v_sad_u8" => |a: u32, b: u32, c: u32| distance(a, b, false).wrapping_add(c)),
    op!("v_sad_hi_u8" => |a: u32, b: u32, c: u32| (distance(a, b, false) << 16).wrapping_add(c)),
    op!("v_msad_u8" => |a: u32, b: u32, c: u32| distance(a, b, true).wrapping_add(c)),
    op!("v_qsad_pk_u16_u8" => |a: u64, b: u32, c: u64| distances(a, b, c, false)),
    op!("v_mqsad_pk_u16_u8" => |a: u64, b: u32, c: u64| distances(a, b, c, true)),
    op!("v_lerp_u8" => |a: u32, b: u32, up: u32| means(a, b, up)),
    op!("v_ashr_pk_i8_i32" => |a: i32, b: i32, by: u32| pair(clipped(a >> (by % 32), -128, 127) & 0xFF, clipped(b >> (by % 32), -128, 127) & 0xFF, 8) as u32),
    op!("v_ashr_pk_u8_i32" => |a: i32, b: i32, by: u32| pair(clipped(a >> (by % 32), 0, 255), clipped(b >> (by % 32), 0, 255), 8) as u32),
    op!("v_sat_pk_u8_i16" => |a: [i16; 2]| {
        let [a, b] = a.map(|x| clipped(x.into(), 0, 255));
        pair(a, b, 8) as u32
    }),
];

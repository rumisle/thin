//! The hardware bounds of the CDNA wait-state rules (`thin_targets::hw_bounds`)
//! and the rule matches they judge (`thin_passes::hazards::hw_pairs`).

use thin_passes::hazards::{hw_pairs, Bound, Effect, HwPair, UNIT};

/// The rule matches of `lines` on `target` by the foreign-code model,
/// judged by the target's hardware bounds, every instruction `bytes` long.
fn pairs_sized(target: &str, lines: &[&str], bytes: Option<u32>) -> Vec<HwPair> {
    let t = thin_targets::get(target).unwrap();
    let s = thin_test_support::asm::snapshot(t, thin_test_support::asm::read(t, lines).unwrap());
    let model = thin_targets::hazards_foreign(target).unwrap();
    let bounds = thin_targets::hw_bounds(target).unwrap();
    hw_pairs(&s, model, bounds, &|_| bytes)
}

/// [`pairs_sized`] with 4-byte instructions.
fn pairs(target: &str, lines: &[&str]) -> Vec<HwPair> {
    pairs_sized(target, lines, None)
}

/// The match of `rule` ending at `cur`.
fn of<'p>(ps: &'p [HwPair], rule: &str, cur: usize) -> &'p HwPair {
    (ps.iter())
        .find(|p| p.rule == rule && p.pair.cur == cur)
        .unwrap_or_else(|| panic!("no {rule} match at {cur}: {ps:#?}"))
}

const MFMA: &str = "v_mfma_f32_16x16x16_f16 v[10:13], v[2:3], v[2:3], 0";

#[test]
fn an_xdl_result_read_is_bounded_by_register_on_gfx942() {
    // 4-pass XDL: registers 0-1 land after 5 states, 2-3 after 7 (the rule's).
    let ps = pairs("gfx942", &[MFMA, "s_nop 1", "v_add_f32 v20, v10, v13"]);
    let p = of(&ps, "matrix_valu", 2);
    assert_eq!(
        (p.pair.states, p.pair.dist, p.pair.hw_dist),
        (7, 2, 2 * UNIT)
    );
    assert_eq!(p.effect, Effect::Read);
    assert_eq!(
        p.dwords,
        [
            (('v', 10), Bound::Measured(5)),
            (('v', 13), Bound::Measured(7))
        ]
    );
    assert_eq!(p.inside(), Some(true));
    // 5 states: register 0 is there, the rule still asks 7.
    let ps = pairs("gfx942", &[MFMA, "s_nop 4", "v_mov_b32 v20, v10"]);
    let p = of(&ps, "matrix_valu", 2);
    assert_eq!((p.pair.states, p.pair.dist), (7, 5));
    assert_eq!(p.inside(), Some(false));
}

#[test]
fn a_packed_f32_op_covers_six_states_on_gfx942() {
    let pk = "v_pk_fma_f32 v[4:5], v[4:5], v[4:5], v[4:5]";
    let ps = pairs("gfx942", &[MFMA, pk, "v_mov_b32 v20, v13"]);
    let p = of(&ps, "matrix_valu", 2);
    assert_eq!(
        (p.pair.dist, p.pair.hw_dist, p.inside()),
        (1, 6 * UNIT, Some(true))
    );
    let ps = pairs("gfx942", &[MFMA, pk, pk, "v_mov_b32 v20, v13"]);
    let p = of(&ps, "matrix_valu", 3);
    assert_eq!(
        (p.pair.dist, p.pair.hw_dist, p.inside()),
        (2, 12 * UNIT, Some(false))
    );
}

#[test]
fn eight_byte_fillers_cover_seven_sixths_and_matrix_fillers_wait_for_the_pipe() {
    // Six 8-byte VOP3 fillers cover the 7 states of a 4-pass result's last register.
    let fma = "v_fma_f32 v6, v6, v6, v6";
    let mut lines = vec![MFMA];
    lines.extend([fma; 6]);
    lines.push("v_mov_b32 v20, v13");
    let p = of(&pairs_sized("gfx942", &lines, Some(8)), "matrix_valu", 7).clone();
    assert_eq!((p.pair.hw_dist, p.inside()), (42, Some(false)));
    lines.remove(1);
    let p = of(&pairs_sized("gfx942", &lines, Some(8)), "matrix_valu", 6).clone();
    assert_eq!((p.pair.hw_dist, p.inside()), (35, Some(true)));
    // Two independent 2-pass MFMAs after a 4-pass one: the first issues once
    // the producer's 4 passes are done, the second after the first's 2:
    // 6 1/6 states, short of 7.
    let small = "v_mfma_f32_4x4x4_16b_f16 v[88:91], v[2:3], v[4:5], 0";
    let lines = [MFMA, small, small, "v_mov_b32 v20, v13"];
    let p = of(&pairs_sized("gfx942", &lines, Some(8)), "matrix_valu", 3).clone();
    assert_eq!((p.pair.hw_dist, p.inside()), (37, Some(true)));
}

#[test]
fn sgpr_constant_reads_are_never_stale_and_lane_selects_need_four_on_gfx942() {
    let ps = pairs(
        "gfx942",
        &[
            "v_readfirstlane_b32 s8, v0",
            "v_add_u32 v20, s8, v0",
            "v_readlane_b32 s9, v0, s8",
        ],
    );
    let constant = of(&ps, "valu_sgpr_read", 1);
    assert_eq!(constant.dwords, [(('s', 8), Bound::Measured(0))]);
    assert_eq!(constant.inside(), Some(false));
    let select = of(&ps, "valu_sgpr_read", 2);
    assert_eq!(select.dwords, [(('s', 8), Bound::Measured(4))]);
    assert_eq!(select.inside(), Some(true));
}

#[test]
fn a_late_srcc_read_overwritten_is_bounded_on_gfx942() {
    // 8-pass XDL: its first SrcC register 0, the others the last one's 5.
    let ps = pairs(
        "gfx942",
        &[
            "v_mfma_f32_32x32x8_f16 v[40:55], v[2:3], v[2:3], v[40:55]",
            "v_mov_b32 v40, 0",
            "v_mov_b32 v55, 0",
        ],
    );
    let first = of(&ps, "srcc_war", 1);
    assert_eq!(first.effect, Effect::LateRead);
    assert_eq!(first.dwords, [(('v', 40), Bound::Measured(0))]);
    assert_eq!(first.inside(), Some(false));
    let last = of(&ps, "srcc_war", 2);
    assert_eq!(last.dwords, [(('v', 55), Bound::Measured(5))]);
    assert_eq!(last.inside(), Some(true));
}

#[test]
fn gfx950_keeps_the_rules_own_states_unmeasured() {
    let ps = pairs("gfx950", &[MFMA, "s_nop 1", "v_mov_b32 v20, v13"]);
    let p = of(&ps, "matrix_valu", 2);
    assert_eq!(p.dwords, [(('v', 13), Bound::Unmeasured(p.pair.states))]);
    assert_eq!(p.inside(), None);
}

#[test]
fn a_match_across_a_back_edge_is_found() {
    // The read at the loop head sees the MFMA at its end through the branch.
    let ps = pairs(
        "gfx942",
        &[
            ".Lloop:",
            "v_mov_b32 v20, v13",
            MFMA,
            "s_cbranch_scc1 .Lloop",
        ],
    );
    let p = of(&ps, "matrix_valu", 1);
    assert_eq!((p.pair.prev, p.pair.dist), (2, 1));
    assert_eq!(p.inside(), Some(true));
}

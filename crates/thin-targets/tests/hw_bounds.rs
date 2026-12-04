//! The hardware bounds of the CDNA wait-state rules (`thin_targets::hw_bounds`)
//! and the rule matches they judge (`thin_passes::hazards::hw_pairs`).

use thin_passes::hazards::{hw_pairs, Bound, Effect, HwPair};

/// The rule matches of `lines` on `target` by the foreign-code model,
/// judged by the target's hardware bounds.
fn pairs(target: &str, lines: &[&str]) -> Vec<HwPair> {
    let t = thin_targets::get(target).unwrap();
    let s = thin_test_support::asm::snapshot(t, thin_test_support::asm::read(t, lines).unwrap());
    let model = thin_targets::hazards_foreign(target).unwrap();
    let bounds = thin_targets::hw_bounds(target).unwrap();
    hw_pairs(&s, model, bounds)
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
    assert_eq!((p.pair.states, p.pair.dist, p.pair.hw_dist), (7, 2, 2));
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
        (1, 6, Some(true))
    );
    let ps = pairs("gfx942", &[MFMA, pk, pk, "v_mov_b32 v20, v13"]);
    let p = of(&ps, "matrix_valu", 3);
    assert_eq!(
        (p.pair.dist, p.pair.hw_dist, p.inside()),
        (2, 12, Some(false))
    );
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

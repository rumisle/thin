//! What is inserted for the hardware's hazards. A `+` line is one the pass
//! must insert, so each program is checked with and without its waits.

mod common;
#[path = "common/target.rs"]
mod target;

use _core::flow::Cfg;
use _core::hazards;

fn check(name: &str, listing: &str) {
    let lines = listing.lines().map(str::trim).filter(|l| !l.is_empty());
    let (want, source): (Vec<&str>, Vec<&str>) = (
        lines.clone().collect(),
        lines.filter(|l| !l.starts_with('+')).collect(),
    );
    let mut f = common::read(target::target(name), &source.join("\n"));
    let g = Cfg::new(&f, None).expect("labels");
    let mut new: Vec<(usize, String)> = hazards::place(&f, &g)
        .into_iter()
        .map(|(k, item)| (k, format!("+ {}", common::show(&f, &item))))
        .collect();
    new.sort_by_key(|n| n.0);
    let mut new = new.into_iter().peekable();
    let mut got = Vec::new();
    for (k, item) in std::mem::take(&mut f.items).iter().enumerate() {
        while let Some((_, line)) = new.next_if(|n| n.0 == k) {
            got.push(line);
        }
        got.push(common::show(&f, item));
    }
    assert_eq!(got, want);
}

#[test]
fn a_write_of_a_pair_a_valu_op_read_is_waited_for() {
    check(
        "gfx1201",
        "
        v_cndmask_b32_e64 v1, v2, v3, s8
        s_mov_b32 s9, 1
        s_mov_b32 s20, 1
        + s_wait_alu depctr_sa_sdst:0
        s_add_co_u32 s0, s9, s20
        s_add_co_u32 s0, s9, s20
        s_endpgm",
    );
}

#[test]
fn a_valu_write_is_waited_for_by_a_valu_read_and_ended_by_an_salu_read() {
    let body = |between: &str, wait: &str| {
        format!(
            "
            v_add_f32 v9, s2, v0
            v_readfirstlane_b32 s2, v1
            {between}
            {wait}
            v_add_f32 v3, s2, v4
            s_endpgm"
        )
    };
    let wait = "+ s_wait_alu depctr_va_sdst:0\n + s_delay_alu 1";
    check("gfx1201", &body("", wait));
    // LLVM lets memory ops commit SGPR writes. No hardware test has shown it.
    let load = "global_load_b32 v20, v21, s[4:5]";
    check("gfx1201", &body(load, wait));
    check("gfx1201", &body("s_mov_b32 s40, s2", "+ s_delay_alu 1"));
}

#[test]
fn vcc_has_its_own_counter_and_its_last_writer_counts() {
    check(
        "gfx1201",
        "
        v_cndmask_b32_e64 v1, v2, v3, vcc
        s_cbranch_scc1 .L1
        v_cmp_gt_f32_e64 vcc, v4, v5
        s_branch .L2
        .L1:
        v_cmp_gt_f32_e64 vcc, v4, v5
        s_mov_b32 vcc, 1
        .L2:
        + s_wait_alu depctr_sa_sdst:0 depctr_va_vcc:0
        v_cndmask_b32_e64 v6, v7, v8, vcc
        s_endpgm",
    );
}

#[test]
fn a_loop_brings_a_later_read_back_to_an_earlier_write() {
    check(
        "gfx1201",
        "
        .L1:
        s_mov_b32 s8, 1
        + s_wait_alu depctr_sa_sdst:0
        s_add_co_u32 s0, s8, 1
        v_cndmask_b32_e64 v1, v2, v3, s8
        s_cbranch_scc1 .L1
        s_endpgm",
    );
}

#[test]
fn a_permlane_after_a_cmpx_gets_a_copy_between() {
    let body = |between: &str, copy: &str| {
        format!(
            "
            v_cmpx_gt_f32 v1, v2
            {between}
            {copy}
            v_permlane16_b32 v3, v4, s5, s6
            s_endpgm"
        )
    };
    let copy = "+ v_mov_b32 v4, v4\n + s_delay_alu 1";
    check("gfx1201", &body("", copy));
    check("gfx1201", &body("s_mov_b32 s9, 1", copy));
    check("gfx1201", &body("v_nop", copy));
    check("gfx1201", &body("v_mov_b32 v7, v8", ""));
}

#[test]
fn a_wmma_result_goes_straight_to_the_next_c_only() {
    check(
        "gfx1201",
        "
        v_wmma_f32_16x16x16_f16 v[16:23], v[0:3], v[4:7], v[16:23]
        v_wmma_f32_16x16x16_f16 v[16:23], v[0:3], v[4:7], v[16:23]
        + v_nop
        v_wmma_f32_16x16x16_f16 v[24:31], v[0:3], v[16:19], v[24:31]
        v_mov_b32 v50, v51
        v_wmma_f32_16x16x16_f16 v[32:39], v[24:27], v[4:7], v[32:39]
        v_swmmac_f32_16x16x32_f16 v[32:39], v[0:3], v[4:11], v12
        + v_nop
        v_swmmac_f32_16x16x32_f16 v[40:47], v[0:3], v[4:11], v32
        s_endpgm",
    );
}

#[test]
fn a_hint_counts_back_to_the_nearest_producer_of_each_kind() {
    check(
        "gfx1201",
        "
        v_exp_f32 v1, v2
        v_add_f32 v3, v4, v5
        s_mov_b32 s0, 1
        + s_delay_alu 641
        v_add_f32 v6, v1, v3
        v_mov_b32 v1, v9
        + s_delay_alu 1
        v_add_f32 v7, v1, v8
        v_mov_b32 v8, v9
        + s_delay_alu 4
        v_mov_b32 v10, v6
        v_mov_b32 v11, v6
        s_endpgm",
    );
}

#[test]
fn a_load_or_a_memory_wait_leaves_nothing_to_hint_at() {
    check(
        "gfx1201",
        "
        v_mov_b32 v1, v2
        global_load_b32 v1, v3, s[0:1]
        v_mov_b32 v4, v1
        s_wait_loadcnt 0
        v_mov_b32 v5, v4
        s_endpgm",
    );
}

//! What is inserted for the hardware's hazards. A `+` line is one the pass
//! must insert, so each program is checked with and without its waits.

mod common;

use _core::flow::Cfg;
use _core::hazards;

fn check(name: &str, listing: &str) {
    let (want, given) = common::listing(listing);
    let mut f = common::read(_core::table::target(name).expect("a target"), &given);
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
fn a_scalar_read_waits_for_the_valu_only_where_a_valu_op_read_the_pair_too() {
    // Without the branch the read of s8 waits for the write of s10.
    let text = |branch: &str, wait: &str| {
        format!(
            "
        v_cndmask_b32_e64 v1, v2, v3, s10
        v_cmp_lt_u32_e64 s10, v2, v3
        {branch}
        v_cndmask_b32_e64 v4, v5, v6, s8
        .L:
        s_mov_b32 s0, s8
        {wait}
        v_cndmask_b32_e64 v7, v5, v6, s10
        s_endpgm"
        )
    };
    check(
        "gfx1201",
        &text("s_cbranch_scc0 .L", "+ s_wait_alu depctr_va_sdst:0"),
    );
    check("gfx1201", &text("", ""));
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
fn a_matrix_op_after_a_write_of_exec_needs_a_valu_op_before_it() {
    let text = |between: &str, c: &str| {
        format!(
            "
        v_wmma_f32_16x16x16_f16 v[16:23], v[0:3], v[4:7], v[8:15]
        s_mov_b32 exec, -1
        {between}
        v_wmma_f32_16x16x16_f16 v[24:31], v[0:3], v[4:7], {c}
        s_endpgm"
        )
    };
    check("gfx1201", &text("+ v_nop", "v[8:15]"));
    check("gfx1201", &text("v_mov_b32 v40, 0", "v[8:15]"));
    // The chip is right without where C is another.
    check("gfx1201", &text("s_nop 0", "v[32:39]"));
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

/// On both CDNA targets, the wait states before the second instruction.
fn states(first: &str, second: &str) -> [u32; 2] {
    ["gfx942", "gfx950"].map(|name| {
        let text = format!("{first}\n{second}\ns_endpgm");
        let f = common::read(_core::table::target(name).expect("a target"), &text);
        let g = Cfg::new(&f, None).expect("labels");
        let nops = hazards::place(&f, &g).into_iter().map(|(k, item)| {
            assert_eq!(k, 1);
            let nop = common::show(&f, &item);
            nop["s_nop ".len()..].parse::<u32>().expect("a count") + 1
        });
        nops.sum()
    })
}

#[test]
fn a_matrix_result_takes_its_passes() {
    let read = "v_accvgpr_read_b32 v20, a0";
    let store = "global_store_dwordx2 v20, a[0:1], s[0:1]";
    for (op, inputs, n, by_valu, by_memory) in [
        (
            "v_mfma_f32_4x4x4_16b_f16",
            "v[2:3], v[4:5]",
            4,
            [5, 5],
            [5, 5],
        ),
        (
            "v_mfma_f32_16x16x16_f16",
            "v[2:3], v[4:5]",
            4,
            [7, 8],
            [7, 8],
        ),
        (
            "v_mfma_f32_32x32x8_f16",
            "v[2:3], v[4:5]",
            16,
            [11, 12],
            [11, 12],
        ),
        (
            "v_mfma_f32_32x32x4_2b_f16",
            "v[2:3], v[4:5]",
            32,
            [19, 20],
            [19, 20],
        ),
        ("v_mfma_f32_4x4x1_16b_f32", "v2, v3", 4, [4, 4], [4, 4]),
        ("v_mfma_f32_16x16x4_f32", "v2, v3", 8, [10, 10], [10, 10]),
        (
            "v_mfma_f64_4x4x4_4b_f64",
            "v[2:3], v[4:5]",
            2,
            [6, 6],
            [9, 9],
        ),
        (
            "v_mfma_f64_16x16x4_f64",
            "v[2:3], v[4:5]",
            8,
            [11, 19],
            [18, 18],
        ),
    ] {
        let top = if op.contains("16x16x4_f32") { 3 } else { n - 1 };
        let first = format!("{op} a[0:{top}], {inputs}, a[0:{top}]");
        assert_eq!(states(&first, read), by_valu, "{op}, then a VALU op");
        assert_eq!(states(&first, store), by_memory, "{op}, then a store");
    }
}

#[test]
fn a_matrix_result_reaches_the_same_op_sooner() {
    let xdl =
        |op: &str, d: &str, a: &str, c: &str| format!("v_mfma_f32_{op} {d}, {a}, v[4:5], {c}");
    let first = xdl("16x16x16_f16", "v[8:11]", "v[2:3]", "v[8:11]");
    for (second, want) in [
        (xdl("16x16x16_f16", "v[8:11]", "v[6:7]", "v[8:11]"), [0, 0]),
        (xdl("16x16x16_bf16", "v[8:11]", "v[6:7]", "v[8:11]"), [5, 6]),
        (xdl("16x16x16_f16", "v[8:11]", "v[6:7]", "v[10:13]"), [5, 6]),
        // The same register as C and as A: A needs it landed.
        (xdl("16x16x16_f16", "v[8:11]", "v[8:9]", "v[8:11]"), [7, 8]),
        (
            "v_smfmac_f32_16x16x32_f16 a[0:3], v[2:3], v[4:7], v8".into(),
            [7, 8],
        ),
    ] {
        assert_eq!(states(&first, &second), want, "{second}");
    }
    let short = "v_mfma_f32_4x4x4_16b_f16 a[0:3], v[2:3], v[4:5], a[0:3]";
    assert_eq!(states(short, short), [2, 2]);
    let double = "v_mfma_f64_4x4x4_4b_f64 a[0:1], v[2:3], v[4:5], a[0:1]";
    assert_eq!(states(double, double), [4, 4]);
    assert_eq!(
        states(double, "v_fma_f64 v[8:9], v[10:11], v[12:13], v[14:15]"),
        [2, 2]
    );
}

#[test]
fn what_an_earlier_op_still_reads_is_not_written_over() {
    let matrix = "v_mfma_f32_16x16x16_f16 a[0:3], v[2:3], v[4:5], a[8:11]";
    assert_eq!(states(matrix, "v_accvgpr_write_b32 a8, v0"), [3, 3]);
    let store = "global_store_dwordx4 v0, v[4:7], s[0:1]";
    assert_eq!(states(store, "v_mov_b32 v5, 1"), [2, 2]);
    let by_sgpr =
        |offset: &str| format!("buffer_store_dwordx4 v[4:7], v0, s[8:11], {offset} offen");
    assert_eq!(states(&by_sgpr("0"), "v_mov_b32 v5, 1"), [2, 2]);
    assert_eq!(states(&by_sgpr("s4"), "v_mov_b32 v5, 1"), [0, 0]);
}

#[test]
fn a_scalar_a_valu_op_writes_is_late_by_how_it_is_read() {
    let write = "v_readfirstlane_b32 s4, v0";
    for (second, want) in [
        ("v_add_u32 v1, s4, v2", 2),
        ("s_add_u32 s5, s4, 1", 0),
        ("v_readlane_b32 s5, v1, s4", 4),
        ("v_writelane_b32 v1, s4, s7", 2),
        ("global_load_dword v2, v3, s[4:5]", 5),
        ("s_load_dword s6, s[4:5], 0", 5),
    ] {
        assert_eq!(states(write, second), [want; 2], "{second}");
    }
    let vcc = "v_cmp_gt_f32_e64 vcc, v0, v1";
    assert_eq!(states(vcc, "v_div_fmas_f32 v2, v3, v4, v5"), [4, 4]);
    assert_eq!(
        states("s_mov_b32 m0, 0", "global_load_lds_dword v0, s[0:1]"),
        [1, 1]
    );
}

#[test]
fn a_valu_result_is_late_where_it_does_not_forward() {
    let write = "v_mov_b32 v1, 1";
    for (first, second, want) in [
        (write, "v_add_u32 v2, v1, v3", 0),
        (
            write,
            "v_mfma_f32_4x4x4_16b_f16 a[0:3], v[0:1], v[4:5], a[0:3]",
            2,
        ),
        (write, "v_readfirstlane_b32 s0, v1", 1),
        (write, "v_mov_b32_dpp v2, v1 row_shr:1", 2),
        (write, "v_mov_b32_dpp v1, v2 row_shr:1", 2),
        ("v_exp_f32 v1, v2", "v_add_u32 v3, v1, v4", 1),
        ("v_fma_mixlo_f16 v1, v2, v3, v4", "v_mov_b32 v1, 1", 1),
        (
            "v_cmpx_gt_f32_e64 s[0:1], v0, v1",
            "v_mov_b32_dpp v2, v3 row_shr:1",
            5,
        ),
        (
            "v_cmpx_gt_f32_e64 s[0:1], v0, v1",
            "v_readfirstlane_b32 s4, v5",
            4,
        ),
    ] {
        assert_eq!(states(first, second), [want; 2], "{first}, {second}");
    }
}

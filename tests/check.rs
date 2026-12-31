//! What is refused as surely a mistake.

mod common;

use _core::flow::graphs;
use _core::{check, table};

fn report(text: &str) -> String {
    let mut f = common::read(
        table::target("gfx1201").expect("a target"),
        text.trim_start(),
    );
    common::unplaced(&mut f);
    let graphs = graphs(&f).expect("labels");
    common::report(&check::check(&f, &graphs))
}

fn refuse(text: &str, want: &str) {
    let want: Vec<&str> = want.trim().lines().map(str::trim).collect();
    assert_eq!(report(text), want.join("\n"));
}

fn accept(text: &str) {
    assert_eq!(report(text), "");
}

#[test]
fn a_select_reads_a_compare() {
    refuse(
        "
        let x r: s
        s_cmp_eq_u32 s1, 2
        s_add_co_u32 x, s1, 1
        s_cselect_b32 r, 1, x
        s_endpgm",
        "
        wrong-scc: `s_cselect_b32` reads the SCC of `s_add_co_u32`, not of a compare
        4: needs its condition or carry
        3: writes SCC over
        help: move it before the compare, or `s_cselect_b32` to right after that",
    );
    refuse(
        "
        s_cbranch_scc1 .L1
        .L1:
        s_endpgm",
        "
        wrong-scc: `s_cbranch_scc1` reads SCC where nothing may have written it
        1: needs a compare before it on every path",
    );
}

#[test]
fn a_carry_reads_an_add() {
    let pair = |between: &str| {
        format!(
            "
            let lo hi: s
            s_add_co_u32 lo, s1, s2
            {between}
            s_add_co_ci_u32 hi, s3, 0
            s_endpgm"
        )
    };
    accept(&pair("v_mov_b32 v1, 1"));
    assert!(report(&pair("s_cmp_eq_u32 s1, 2")).starts_with("wrong-scc"));
}

#[test]
fn a_value_is_written_before_it_is_read_on_every_path() {
    refuse(
        "
        let r out: s
        s_cmp_eq_u32 s1, 2
        s_cbranch_scc1 .L1
        s_mov_b32 r, 5
        .L1:
        s_mov_b32 out, r
        s_endpgm",
        "
        unwritten: `s_mov_b32` reads `r`, which may hold nothing yet
        6: a path from the entry comes here without the write
        4: `r` is first written here
        help: write it on every path, a default before the branch",
    );
    refuse(
        "
        let q: v[4]
        v_mov_b32 q[1], 1
        global_store_b64 v0, q[1:2], s[0:1]
        s_endpgm",
        "
        unwritten: `global_store_b64` reads `q[2]`, which may hold nothing yet
        3: nothing writes it
        help: write it first, or give its register at the entry: at=",
    );
}

#[test]
fn what_must_be_read_is() {
    let kernel = |then: &str| {
        format!(
            "
        let there: s
        s_mov_b32 there, 1
        must_read there
        {then}
        s_endpgm"
        )
    };
    refuse(
        &kernel("s_nop 0"),
        "
        ignored: nothing looks at `there`
        3: ",
    );
    accept(&kernel("s_cmp_eq_u32 there, 0"));
}

#[test]
fn a_value_is_read_before_it_is_written_again() {
    refuse(
        "
        let w: v
        v_mov_b32 w, 1
        v_mov_b32 w, 2
        global_store_b32 v0, w, s[0:1]
        s_endpgm",
        "
        dead-write: `w` is written again before anything reads it
        2: this write is lost
        3: written again here
        help: drop the write
        help: or say why it stays: b.discard(w, why)",
    );
    accept(
        "
        let w: v
        v_mov_b32 w, 1
        discard w
        v_mov_b32 w, 2
        global_store_b32 v0, w, s[0:1]
        s_endpgm",
    );
}

#[test]
fn a_write_in_a_region_leaves_the_other_lanes_to_read() {
    accept(
        "
        let w: v
        let m: s
        v_mov_b32 w, 1
        v_cmp_gt_f32_e64 m, v0, 1.0
        s_mov_b32 exec, m
        enter
        v_mov_b32 w, 2
        leave
        s_mov_b32 exec, -1
        global_store_b32 v0, w, s[0:1]
        s_endpgm",
    );
}

#[test]
fn exec_is_the_lane_regions_to_write() {
    refuse(
        "
        s_mov_b32 exec, 255
        s_mov_b32 exec, -1
        s_endpgm",
        "
        exec-write: `s_mov_b32` writes EXEC, which is the lane regions'
        1: turns lanes on or off behind them
        help: narrow the lanes with a region: with b.lanes(condition):",
    );
}

#[test]
fn a_branch_stays_in_its_lane_regions() {
    let kernel = |to: &str, inside: &str| {
        format!(
            "
        let m: s
        v_cmp_gt_f32_e64 m, v0, 1.0
        .Lbefore:
        s_cmp_eq_u32 s4, 0
        s_mov_b32 exec, m
        enter
        {inside} {to}
        enter
        v_mov_b32 v1, 2
        .Lsame:
        leave
        leave
        s_mov_b32 exec, -1
        .Lafter:
        global_store_b32 v0, v1, s[0:1]
        s_endpgm"
        )
    };
    let refused = "
        region-crossed: `s_cbranch_scc1` goes out of a lane region
        7: its lanes stay off there
        6: the region
        help: branch before the region or after it";
    for to in [".Lbefore", ".Lafter"] {
        refuse(&kernel(to, "s_cbranch_scc1"), refused);
    }
    let into = refused.replace("out of", "into");
    let into = into.replace(
        "its lanes stay off there",
        "lanes are on there that it turned off",
    );
    refuse(
        &kernel(".Lsame", "s_cbranch_scc1"),
        &into.replace("6: the", "8: the"),
    );
    // With no lane on, a narrower region is as good.
    accept(&kernel(".Lsame", "s_cbranch_execz"));
}

#[test]
fn a_block_no_path_reaches_stops_nothing() {
    accept(
        "
        let n x: s
        s_mov_b32 n, 1
        s_cmp_eq_u32 n, 0
        s_cbranch_scc0 .L
        s_endpgm
        s_branch .L
        .L:
        s_mov_b32 x, n
        s_cmp_eq_u32 x, 1",
    );
}

#[test]
fn a_lane_region_keeps_its_mask() {
    let text = |inside: &str| {
        format!(
            "
        let n m: s
        let x: v
        s_mov_b32 n, 1
        v_cmp_gt_u32 vcc_lo, 4, v0
        s_and_saveexec_b32 m, vcc_lo
        enter
        {inside}
        v_mov_b32 x, n
        leave
        s_mov_b32 exec_lo, m
        s_cmp_eq_u32 n, 0
        global_store_b32 v0, x, s[4:5]"
        )
    };
    accept(&text("s_mov_b32 n, 2"));
    refuse(
        &text("s_mov_b32 m, n"),
        "
        saved-mask: `s_mov_b32` writes `m`, where a region keeps its mask
        7: the lanes that were on before are lost
        5: kept here for the region's end
        help: write another register, or let the region keep its own: save=True",
    );
}

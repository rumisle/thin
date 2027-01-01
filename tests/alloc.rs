//! Registers: what shares them, what may not, and what is said when they run
//! out.

mod common;

use _core::flow::graphs;
use _core::ir::Func;
use _core::{alloc, table};

fn place(limits: [u32; 2], text: &str) -> Result<Func, String> {
    let mut f = common::read(
        table::target("gfx1201").expect("a target"),
        text.trim_start(),
    );
    f.launch.limits = limits;
    common::unplaced(&mut f);
    let graphs = graphs(&f).expect("labels");
    alloc::place(&mut f, &graphs).map_err(|d| common::report(&d))?;
    Ok(f)
}

/// Whether two values share a register.
fn share(f: &Func, a: &str, b: &str) -> bool {
    let cells = |name| {
        let v = f.values.iter().find(|v| v.name() == name).expect("a value");
        v.cell..v.cell + v.n
    };
    let (a, b) = (cells(a), cells(b));
    a.start < b.end && b.start < a.end
}

fn check(text: &str, shared: &[(&str, &str)], apart: &[(&str, &str)]) {
    let f = place([256, 102], text).unwrap_or_else(|e| panic!("{e}"));
    shared
        .iter()
        .for_each(|(a, b)| assert!(share(&f, a, b), "{a} and {b} do not share"));
    apart
        .iter()
        .for_each(|(a, b)| assert!(!share(&f, a, b), "{a} and {b} share"));
}

#[test]
fn an_alu_op_may_write_over_a_source_it_is_the_last_to_read() {
    check(
        "
        let a b c: v
        v_mov_b32 a, 1
        v_add_f32 b, a, 1.0
        v_add_f32 c, b, b
        global_store_b32 v0, c, s[0:1]
        s_endpgm",
        &[("a", "b"), ("b", "c")],
        &[],
    );
}

#[test]
fn a_load_keeps_its_address_and_holds_its_register_until_it_lands() {
    check(
        "
        let addr x y z: v
        v_mov_b32 addr, 1
        global_load_b32 x, addr, s[0:1]
        v_mov_b32 y, 1
        global_store_b32 v0, y, s[0:1]
        s_wait_loadcnt 0
        v_mov_b32 z, 1
        global_store_b32 v0, z, s[0:1]
        s_endpgm",
        &[("addr", "z")],
        &[("addr", "x"), ("x", "y")],
    );
}

#[test]
fn a_matrix_op_does_not_write_over_its_inputs() {
    check(
        "
        let a b: v[4]
        let c d: v[8]
        v_wmma_f32_16x16x16_f16 d, a, b, c
        global_store_b32 v0, d[0], s[0:1]
        s_endpgm",
        &[],
        &[("d", "a"), ("d", "b"), ("d", "c")],
    );
}

#[test]
fn a_value_lives_around_the_loop_that_reads_it() {
    check(
        "
        let x t: v
        v_mov_b32 x, 1
        .L1:
        v_add_f32 t, x, 1.0
        global_store_b32 v0, t, s[0:1]
        s_cbranch_scc1 .L1
        s_endpgm",
        &[],
        &[("x", "t")],
    );
}

#[test]
fn a_write_in_a_lane_region_does_not_end_the_value_in_the_other_lanes() {
    let body = |region: [&str; 2]| {
        format!(
            "
            let x t: v
            let m: s
            v_mov_b32 x, 5
            v_cmp_gt_f32_e64 m, v0, 1.0
            {}
            v_mov_b32 t, 1
            global_store_b32 v0, t, s[0:1]
            v_mov_b32 x, 6
            {}
            global_store_b32 v0, x, s[0:1]
            s_endpgm",
            region[0], region[1]
        )
    };
    let region = body(["s_mov_b32 exec, m\n enter", "leave\n s_mov_b32 exec, -1"]);
    check(&region, &[], &[("x", "t")]);
    check(&body(["", ""]), &[("x", "t")], &[]);
}

#[test]
fn a_value_of_a_region_shares_with_one_that_ends_before_it() {
    check(
        "
        let x t: v
        let m: s
        v_mov_b32 x, 5
        global_store_b32 v0, x, s[0:1]
        v_cmp_gt_f32_e64 m, v0, 1.0
        s_mov_b32 exec, m
        enter
        v_mov_b32 t, 1
        global_store_b32 v0, t, s[0:1]
        leave
        s_mov_b32 exec, -1
        s_endpgm",
        &[("x", "t")],
        &[],
    );
}

#[test]
fn a_pinned_value_is_there_from_the_entry() {
    let mut f = place(
        [256, 102],
        "
        let t: v
        v_mov_b32 t, 1
        v_add_f32 v0, t, v1
        global_store_b32 v0, t, s[2:3]
        s_endpgm",
    )
    .expect("room");
    let t = f.values.remove(0).cell;
    assert_eq!(t, 256 + 2);
}

#[test]
fn the_builders_moves_go_when_nothing_reads_them() {
    let text = "
        let a b: s
        drop s_mov_b32 a, ttmp9
        drop s_mov_b32 b, ttmp7
        s_add_co_u32 s0, a, 1
        s_endpgm";
    let f = place([256, 102], text).expect("room");
    let left: Vec<String> = f.items.iter().map(|i| common::show(&f, i)).collect();
    assert_eq!(left.len(), 3, "{left:?}");
}

#[test]
fn no_room_names_what_is_live_where_the_most_is() {
    let error = place(
        [6, 102],
        "
        let big: v[4]
        let x y: v
        global_load_b128 big, v0, s[0:1]
        s_wait_loadcnt 0
        v_mov_b32 x, 1
        v_mov_b32 y, 2
        v_add_f32 y, y, v0
        global_store_b32 x, y, s[0:1]
        global_store_b128 x, big, s[0:1]
        s_endpgm",
    );
    let want = "
        no-room: `y` does not fit in the 6 VGPRs
        6: it is first written here
        6: the most are live here: 7 VGPRs
        3: `big` takes 4
        5: `x` takes 1
        6: `y` takes 1
        note: `v0` takes 1 from the entry on";
    let want: Vec<&str> = want.trim().lines().map(str::trim).collect();
    assert_eq!(error.err().unwrap_or_default(), want.join("\n"));
}

#[test]
fn a_single_register_leaves_room_for_a_wide_value() {
    // `b`, beside `a`, would part the registers `w` needs.
    let text = "
        let a b: v
        let w: v[4]
        v_mov_b32 a, 1
        v_mov_b32 b, 2
        global_store_b32 a, a, s[0:1]
        global_load_b128 w, b, s[0:1]
        s_wait_loadcnt 0
        global_store_b128 b, w, s[0:1]
        s_endpgm";
    let placed = place([5, 102], text);
    assert!(placed.is_ok(), "{:?}", placed.err());
}

#[test]
fn a_wide_value_does_not_part_the_room_of_the_others() {
    // `q`, were it placed before `a` and `b`, would take the registers that `b` has to go to.
    let text = "
        let p q: v[2]
        let a b: v
        v_mov_b32 p[0], 1
        v_mov_b32 p[1], 1
        v_mov_b32 a, 1
        global_store_b64 a, p, s[0:1]
        v_mov_b32 b, 1
        global_store_b32 a, b, s[0:1]
        v_mov_b32 q[0], 1
        v_mov_b32 q[1], 1
        global_store_b64 b, q, s[0:1]
        s_endpgm";
    let placed = place([3, 102], text);
    assert!(placed.is_ok(), "{:?}", placed.err());
}

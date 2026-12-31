//! The waits placed for the author's, and what is refused. A `+` line is one
//! the pass must insert.

mod common;

use _core::flow::graphs;
use _core::waits;

fn check(name: &str, listing: &str) {
    let (want, given) = common::listing(listing);
    let mut f = common::read(_core::table::target(name).expect("a target"), &given);
    let graphs = graphs(&f).expect("labels");
    let diags = waits::place(&mut f, &graphs);
    assert_eq!(common::report(&diags), "");
    let got: Vec<String> = f.items.iter().map(|i| common::show(&f, i)).collect();
    let plain = |l: &&str| {
        let l = l.split(" @").next().unwrap_or(l);
        l.trim_start_matches(['+', ' '])
            .trim_start_matches("auto ")
            .to_owned()
    };
    let want: Vec<String> = want
        .iter()
        .map(plain)
        .filter(|l| !l.starts_with("wait") && !l.starts_with("region"))
        .collect();
    assert_eq!(got, want);
}

fn report(text: &str) -> String {
    let mut f = common::read(
        _core::table::target("gfx1201").expect("a target"),
        text.trim_start(),
    );
    let graphs = graphs(&f).expect("labels");
    common::report(&waits::place(&mut f, &graphs))
}

fn refuse(text: &str, want: &str) {
    let want: Vec<&str> = want.trim().lines().map(str::trim).collect();
    assert_eq!(report(text), want.join("\n"));
}

#[test]
fn a_wait_leaves_the_loads_issued_after_what_it_names() {
    check(
        "gfx1201",
        "
        global_load_b32 v1, v0, s[2:3]
        global_load_b32 v2, v0, s[2:3]
        global_store_b32 v0, v9, s[2:3]
        wait v1
        + s_wait_loadcnt 1
        v_mov_b32 v3, v1
        wait v2
        + s_wait_loadcnt 0
        v_mov_b32 v3, v2
        wait v1
        s_endpgm",
    );
}

#[test]
fn scalar_loads_land_in_any_order() {
    check(
        "gfx1201",
        "
        s_load_b32 s8, s[0:1], 0
        s_load_b32 s9, s[0:1], 4
        wait s8
        + s_wait_kmcnt 0
        s_mov_b32 s10, s9
        s_endpgm",
    );
}

#[test]
fn counters_of_one_instruction_share_it_and_scalar_loads_do_not_age_lds() {
    check(
        "gfx942",
        "
        ds_read_b32 v1, v0
        ds_read_b32 v2, v0
        s_load_dword s8, s[0:1], 0
        global_load_dword v3, v0, s[2:3]
        wait v3
        wait v1
        + s_waitcnt vmcnt:0 lgkmcnt:1
        v_mov_b32 v4, v1
        s_endpgm",
    );
}

#[test]
fn a_loop_counts_over_its_back_edge() {
    check(
        "gfx1201",
        "
        global_load_b32 v1, v0, s[2:3]
        global_load_b32 v2, v0, s[2:3]
        .L1:
        wait v1
        + s_wait_loadcnt 1
        v_mov_b32 v3, v1
        global_load_b32 v1, v0, s[2:3]
        wait v2
        + s_wait_loadcnt 1
        v_mov_b32 v3, v2
        global_load_b32 v2, v0, s[2:3]
        s_cbranch_scc1 .L1
        s_endpgm",
    );
}

#[test]
fn the_builders_loads_land_where_they_are_read_or_before_the_loop() {
    check(
        "gfx1201",
        "
        auto s_load_b32 s8, s[0:1], 0
        auto s_load_b32 s9, s[0:1], 4
        s_mov_b32 s10, 1
        + s_wait_kmcnt 0
        s_mov_b32 s10, s8
        auto s_load_b32 s11, s[0:1], 8
        + s_wait_kmcnt 0
        .L1:
        s_mov_b32 s10, s11
        s_cbranch_scc1 .L1
        s_endpgm",
    );
}

#[test]
fn a_register_whose_load_is_in_flight_is_not_touched() {
    refuse(
        "
        let a b: v
        .L1:
        v_mov_b32 b, a
        global_load_b32 a, v0, s[2:3]
        global_load_b32 b, v0, s[2:3]
        s_cbranch_scc1 .L1
        s_endpgm",
        "
        missing-wait: `v_mov_b32` reads `a` while its load is in flight
        3: read here
        4: `a` is loaded here, a trip earlier
        help: wait before it: b.wait(a)
        missing-wait: `v_mov_b32` writes `b` while its load is in flight
        3: written here
        5: `b` is loaded here, a trip earlier
        help: wait before it: b.wait(b)",
    );
}

#[test]
fn a_loop_does_not_wait_on_every_trip_for_its_first() {
    let body = |label: &str| {
        format!(
            "
            let x y: v
            global_load_b32 x, v0, s[2:3]
            {label}
            wait x
            v_mov_b32 v1, x
            global_load_b32 x, v0, s[2:3]
            global_load_b32 y, v0, s[2:3]
            s_cbranch_scc1 .L1
            s_endpgm"
        )
    };
    refuse(
        &body(".L1:"),
        "
        uneven-wait: every trip of a loop waits for what only its first one needs
        4: leaves 0 `load` operations in flight
        2: for this one, from before the loop
        3: the loop
        note: on later trips: they may leave 1 `load` operations in flight
        help: wait before the loop: b.wait(x)
        help: or give the first trip its own copy: b.loop(..., peel=1)
        help: or keep the longer wait: b.loop(..., conservative=True)",
    );
    let mut f = common::read(
        _core::table::target("gfx1201").expect("a target"),
        &body(".L1: conservative"),
    );
    let graphs = graphs(&f).expect("labels");
    assert_eq!(common::report(&waits::place(&mut f, &graphs)), "");
}

#[test]
fn a_wait_names_something_a_load_writes() {
    refuse(
        "
        let t: v[2]
        v_mov_b32 t[1], 5
        wait t[1]
        s_endpgm",
        "
        idle-wait: a wait for `t[1]`, which no load writes
        3:",
    );
}

#[test]
fn a_wait_names_a_region_something_touches() {
    let text = |region: &str| {
        format!(
            "
        region R 0 256
        region S 256 256
        let t: v
        ds_load_b32 t, v0 @R
        wait {region}
        wait t
        s_endpgm"
        )
    };
    refuse(&text("R"), "");
    refuse(
        &text("S"),
        "
        idle-wait: a wait for `S`, which no LDS operation touches
        5:",
    );
}

#[test]
fn a_ticket_waits_for_the_sums_it_counts() {
    let text = |wait: &str| {
        format!(
            "
        global_atomic_add_f32 v0, v1, s[2:3]
        {wait}
        global_atomic_add_u32 v0, v2, s[4:5]
        s_endpgm"
        )
    };
    refuse(&text("s_wait_storecnt 0"), "");
    assert!(report(&text("global_store_b32 v0, v2, s[6:7]")).starts_with("early-ticket"));
    refuse(
        &text(""),
        "
        early-ticket: `global_atomic_add_u32` may be seen before the sums it counts
        3: another workgroup may read them from here on
        1: `global_atomic_add_f32` may be in flight
        help: wait before it: b.wait(\"store\")",
    );
}

#[test]
fn a_wait_lands_all_that_any_of_its_names_does() {
    check(
        "gfx1201",
        "
        region R 0 256
        ds_store_b32 v0, v1 @R
        global_store_b32 v0, v1, s[2:3]
        global_load_b32 v2, v0, s[2:3]
        global_load_b32 v3, v0, s[2:3]
        wait R store v2
        +s_wait_loadcnt 1
        +s_wait_storecnt 0
        +s_wait_dscnt 0
        v_mov_b32 v2, v2
        s_endpgm",
    );
}

#[test]
fn a_wait_before_a_loop_is_none_of_its_trips() {
    check(
        "gfx1201",
        "
        auto ds_bpermute_b32 v3, v0, v2
        + s_wait_dscnt 0
        .Lloop:
        + s_wait_dscnt 0
        auto ds_bpermute_b32 v4, v0, v3
        s_cbranch_scc1 .Lloop
        s_endpgm",
    );
}

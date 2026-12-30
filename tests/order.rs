//! What the emulator says of waves that nothing orders, on small kernels, each right and broken.

mod common;

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use _core::emu::run::Outcome;
use _core::emu::Fault;
use _core::table::target;

/// Each lane's `4 * id` in v1, 7 in v3, the wave's index in s6.
const LDS: &str = "
    v_lshlrev_b32 v1, 2, v0
    v_mov_b32 v3, 7
    v_mov_b32 v6, 0
    v_readfirstlane_b32 s6, v0
    s_lshr_b32 s6, s6, 5
    v_xor_b32 v4, 0x80, v1
    v_and_b32 v5, 0x7c, v1
    ";
const BARRIER: &str = "
    s_barrier_signal -1
    s_barrier_wait 0xffff
    ";

/// The first thing a run found.
fn first(outcome: Outcome) -> Option<Fault> {
    outcome.stopped.into_iter().next().map(|s| s.why)
}

/// Runs two waves of one workgroup.
fn lds(text: &str) -> Option<Fault> {
    let t = target("gfx1201").expect("a target");
    let text = text.replace("BARRIER", BARRIER);
    let text = format!("{LDS}{text}\n s_wait_dscnt 0");
    first(common::emulate(t, &text, &[], [1, 64], None))
}

/// Whether it is a race.
fn races(found: Option<Fault>) -> bool {
    match found {
        None => false,
        Some(Fault::Race(_)) => true,
        Some(other) => panic!("{other:?}"),
    }
}

#[test]
fn a_barrier_orders_the_lds_accesses_that_landed_before_it() {
    // A read of the other wave's slot, then a write of the own.
    let read = "ds_load_b32 v2, v4";
    assert!(races(lds(&format!(
        "{read}\n BARRIER\n ds_store_b32 v1, v3"
    ))));
    assert!(!races(lds(&format!(
        "{read}\n s_wait_dscnt 0\n BARRIER\n ds_store_b32 v1, v3"
    ))));
    // It stores what is there: who reads it cannot tell.
    assert!(!races(lds(&format!(
        "{read}\n BARRIER\n v_mov_b32 v6, 0x7fc17fc1\n ds_store_b32 v1, v6"
    ))));
    // A write, then the other wave's read of it.
    let write = "ds_store_b32 v1, v3\n s_wait_dscnt 0";
    assert!(races(lds(&format!("{write}\n {read}"))));
    assert!(!races(lds(&format!("{write}\n BARRIER\n {read}"))));
}

#[test]
fn two_waves_that_store_one_place_agree_or_race() {
    assert!(races(lds("ds_store_b32 v5, v0")));
    assert!(!races(lds("ds_store_b32 v5, v3")));
    assert!(!races(lds("ds_store_b32 v1, v3\n ds_store_b32 v1, v0")));
}

#[test]
fn what_is_between_signal_and_wait_is_not_ordered() {
    let kernel = |before: &str, between: &str| {
        lds(&format!(
            "{before}\n s_barrier_signal -1\n {between}\n s_barrier_wait 0xffff
             ds_load_b32 v2, v4"
        ))
    };
    let (store, wait) = ("ds_store_b32 v1, v3", "s_wait_dscnt 0");
    assert!(!races(kernel(&format!("{store}\n {wait}"), "")));
    assert!(races(kernel("", &format!("{store}\n {wait}"))));
    assert!(races(kernel(store, wait)));
}

#[test]
fn a_loaded_register_is_waited_for() {
    let found = lds("ds_load_b32 v2, v1\n v_mov_b32 v3, v2");
    assert!(matches!(found, Some(Fault::InFlight(_))), "{found:?}");
    let found = lds("ds_load_b32 v2, v1\n v_mov_b32 v2, 1");
    assert!(matches!(found, Some(Fault::InFlight(_))), "{found:?}");
    assert_eq!(
        lds("ds_load_b32 v2, v1\n s_wait_dscnt 0\n v_mov_b32 v3, v2"),
        None
    );
}

/// One array of four dwords: x, what was read of it, a flag. One lane is on.
const HEAD: &str = "
    s_load_b64 s[4:5], s[0:1], 0
    s_wait_kmcnt 0
    v_readfirstlane_b32 s6, v0
    s_mov_b32 exec_lo, 1
    v_mov_b32 v1, 0
    v_mov_b32 v2, 9
    v_mov_b32 v4, 1
    v_mov_b32 v5, 0
    v_mov_b32 v6, ttmp9
    ";

/// Runs `one` in the first and `two` in the other of two waves, of a workgroup each or of one.
/// What was read of x, and what was found.
fn two(apart: bool, one: &str, two: &str) -> (u32, Option<Fault>) {
    // Their caches hold what is around x before.
    let before = "global_load_b32 v7, v1, s[4:5] offset:16
        s_load_b32 s9, s[4:5], 16
        s_wait_loadcnt 0
        s_wait_kmcnt 0";
    let barrier = if apart { "" } else { BARRIER };
    after(&format!("{before}\n {barrier}"), apart, one, two)
}

/// The same, where both do `before` first. The second workgroup starts first.
fn after(before: &str, apart: bool, one: &str, two: &str) -> (u32, Option<Fault>) {
    let t = target("gfx1201").expect("a target");
    let which = if apart { "ttmp9" } else { "s6" };
    let text = format!(
        "{HEAD}
        {before}
        s_cmp_eq_u32 {which}, 0
        s_cbranch_scc0 .Lsecond
        {one}
        s_branch .Lend
        .Lsecond:
        {two}
        .Lend:"
    );
    let out: Vec<AtomicU32> = (0..5).map(|_| AtomicU32::new(0)).collect();
    let shape = if apart { [2, 32] } else { [1, 64] };
    let order: &[u64] = if apart { &[1, 0] } else { &[0] };
    let outcome = common::emulate(t, &text, &[&out], shape, Some(order));
    (out[1].load(Relaxed), first(outcome))
}

const STORE: &str = "global_store_b32 v1, v2, s[4:5]\n s_wait_storecnt 0\n";
const READ: &str = "global_load_b32 v3, v1, s[4:5]\n s_wait_loadcnt 0\n
                    global_store_b32 v1, v3, s[4:5] offset:4\n";

#[test]
fn a_barrier_orders_a_stored_value_and_an_invalidate_shows_it() {
    let run = |store: &str, inv: &str, read: &str| {
        let (value, found) = two(
            false,
            &format!("{store}{BARRIER}"),
            &format!("{BARRIER}{inv}\n{read}"),
        );
        let races = races(found);
        assert!(races || value == 9);
        races
    };
    let inv = "global_inv scope:SCOPE_SE";
    assert!(!run(STORE, inv, READ));
    // The two waves may be on the two units of a WGP, with a cache each.
    assert!(run(STORE, "", READ));
    assert!(run("global_store_b32 v1, v2, s[4:5]\n", inv, READ));
    let scalar = "s_load_b32 s7, s[4:5], 0\n s_wait_kmcnt 0\n v_mov_b32 v3, s7
                  global_store_b32 v1, v3, s[4:5] offset:4\n";
    assert!(run(STORE, inv, scalar));
    assert!(!run(STORE, "s_dcache_inv", scalar));
}

#[test]
fn a_scalar_load_does_not_see_the_stores_of_its_own_wave() {
    let load = "s_load_b32 s7, s[4:5], 0\n s_wait_kmcnt 0\n";
    let x = two(true, &format!("{STORE}{load}"), "");
    assert!(races(x.1.clone()), "{x:?}");
    assert!(!races(
        two(true, &format!("{STORE}s_dcache_inv\n{load}"), "").1
    ));
    let early = "global_store_b32 v1, v2, s[4:5]\n s_dcache_inv\n";
    assert!(races(two(true, &format!("{early}{load}"), "").1));
}

/// Workgroup 0 stores x and raises a flag in the way of `release`; workgroup 1 polls it with
/// `poll`, then does `acquire` and reads x.
fn flag(wait: &str, release: &str, poll: &str, acquire: &str) -> (u32, Option<Fault>) {
    let raise = format!("global_store_b32 v1, v2, s[4:5]\n {wait}\n {release}");
    let read = format!(
        ".Lpoll:
        {poll}
        s_wait_loadcnt 0
        v_readfirstlane_b32 s7, v3
        s_cmp_eq_u32 s7, 0
        s_cbranch_scc1 .Lpoll
        {acquire}
        {READ}"
    );
    two(true, &raise, &read)
}

/// Workgroup 0 stores x and raises a flag. In workgroup 1 wave 0 polls it and clears the caches,
/// and after a barrier wave 1 does `own` and reads x.
fn cleared(name: &str, clear: &str, own: &str) -> Option<Fault> {
    let raise = match name {
        "gfx1201" => format!("{STORE}{ADD}"),
        _ => raise("", "buffer_wbl2 sc1:1\n s_waitcnt vmcnt(0)"),
    };
    told(name, &raise, clear, own)
}

/// On CDNA: stores x with the scope `bits`, does `release` and raises a flag.
fn raise(bits: &str, release: &str) -> String {
    format!(
        "global_store_dword v1, v2, s[4:5] {bits}
        {release}
        global_atomic_add v1, v4, s[4:5] offset:8 sc1:1"
    )
}

/// The same, where workgroup 0 does `raise`.
fn told(name: &str, raise: &str, clear: &str, own: &str) -> Option<Fault> {
    let poll = match name {
        "gfx1201" => format!("{POLL}\n s_wait_loadcnt 0"),
        _ => "global_atomic_add v3, v1, v5, s[4:5] offset:8 sc0:1 sc1:1\n s_waitcnt 0".into(),
    };
    let (load, wait, barrier, read, group, exec) = match name {
        "gfx1201" => (
            "s_load_b64",
            "s_wait_kmcnt 0",
            BARRIER,
            READ,
            "ttmp9",
            "exec_lo",
        ),
        _ => (
            "s_load_dwordx2",
            "s_waitcnt lgkmcnt(0)",
            "s_barrier",
            "global_load_dword v3, v1, s[4:5]\n s_waitcnt vmcnt(0)
             global_store_dword v1, v3, s[4:5] offset:4",
            "s2",
            "exec",
        ),
    };
    let wave = if name == "gfx1201" { 5 } else { 6 };
    let mov = if name == "gfx1201" {
        "s_mov_b32"
    } else {
        "s_mov_b64"
    };
    let around = read.lines().next().expect("a load");
    let around = around.replace("v3", "v7") + " offset:12";
    let text = format!(
        "{load} s[4:5], s[0:1], 0
        {wait}
        s_mov_b32 s8, {group}
        v_and_b32 v0, 0x3ff, v0
        v_readfirstlane_b32 s6, v0
        s_lshr_b32 s6, s6, {wave}
        {mov} {exec}, 1
        v_mov_b32 v1, 0
        v_mov_b32 v2, 9
        v_mov_b32 v4, 1
        v_mov_b32 v5, 0
        {around}
        s_cmp_eq_u32 s8, 0
        s_cbranch_scc0 .Lother
        s_cmp_eq_u32 s6, 0
        s_cbranch_scc0 .Lend
        {raise}
        s_branch .Lend
        .Lother:
        s_cmp_eq_u32 s6, 0
        s_cbranch_scc0 .Lbarrier
        .Lpoll:
        {poll}
        v_readfirstlane_b32 s7, v3
        s_cmp_eq_u32 s7, 0
        s_cbranch_scc1 .Lpoll
        {clear}
        .Lbarrier:
        {barrier}
        s_cmp_eq_u32 s6, 1
        s_cbranch_scc0 .Lend
        {own}
        {read}
        .Lend:"
    );
    let out: Vec<AtomicU32> = (0..4).map(|_| AtomicU32::new(0)).collect();
    let t = target(name).expect("a target");
    let found = first(common::emulate(
        t,
        &text,
        &[&out],
        [2, 2 * t.wave],
        Some(&[1, 0]),
    ));
    assert!(found.is_some() || out[1].load(Relaxed) == 9);
    found
}

#[test]
fn a_shared_cache_is_cleared_for_all_who_share_it() {
    let own = "global_inv scope:SCOPE_SE";
    assert_eq!(cleared("gfx1201", INV, own), None);
    assert!(races(cleared("gfx1201", INV, "")));
    assert!(races(cleared("gfx1201", own, own)));
    for name in ["gfx942", "gfx950"] {
        assert_eq!(cleared(name, "buffer_inv sc1:1", ""), None);
        assert!(races(cleared(name, "", "")));
        assert!(races(cleared(name, "buffer_inv sc0:1", "")));
    }
}

#[test]
fn a_store_of_wide_scope_needs_no_write_back() {
    let wait = "s_waitcnt vmcnt(0)";
    for name in ["gfx942", "gfx950"] {
        let found = |bits, release| told(name, &raise(bits, release), "buffer_inv sc1:1", "");
        assert_eq!(found("sc1:1", wait), None);
        assert_eq!(found("sc0:1 sc1:1", wait), None);
        assert!(races(found("", wait)));
        assert!(races(found("sc0:1", wait)));
        assert!(races(found("sc1:1", "")));
    }
}

#[test]
fn a_cache_that_never_held_a_line_holds_nothing_stale() {
    let apart = |acquire: &str| {
        let raise = format!("{STORE}{ADD}");
        let poll = ".Lpoll:\n POLL\n s_wait_loadcnt 0\n v_readfirstlane_b32 s7, v3
            s_cmp_eq_u32 s7, 0\n s_cbranch_scc1 .Lpoll";
        let read = format!("{}\n {acquire}\n {READ}", poll.replace("POLL", POLL));
        after("", true, &raise, &read)
    };
    assert_eq!(apart(""), (9, None));
    let store = format!("{STORE}{BARRIER}");
    assert_eq!(
        after("", false, &store, &format!("{BARRIER}{READ}")),
        (9, None)
    );
    // What the storing wave loaded is in its own cache.
    let load = "global_load_b32 v7, v1, s[4:5]\n s_wait_loadcnt 0\n";
    let both = after(
        "",
        false,
        &format!("{load}{store}"),
        &format!("{BARRIER}{READ}"),
    );
    assert_eq!(both, (9, None));
}

#[test]
fn eight_bytes_are_seen_whole() {
    let store = "v_mov_b32 v8, 1\n v_mov_b32 v9, 1\n v_mov_b32 v10, 1\n v_mov_b32 v11, 1
        global_store_b64 v1, v[8:9], s[4:5] scope:SCOPE_DEV";
    let load = "global_load_b64 v[8:9], v1, s[4:5] scope:SCOPE_DEV";
    let found = |change: &dyn Fn(&str) -> String| {
        let loads = format!("{ADD}\n {}", change(load));
        after("", true, &change(store), &loads).1
    };
    assert_eq!(found(&|x| x.to_string()), None);
    assert!(races(found(&|x| x.replace("SCOPE_DEV", "SCOPE_SE"))));
    let twice = |x: &str| x.replace("b64", "b128").replace("8:9", "8:11");
    assert!(races(found(&twice)));
}

#[test]
fn workgroups_that_run_at_once_have_an_lds_each() {
    // The atomic makes them run at once; each writes the same place of its LDS and reads it.
    let text = format!(
        "{HEAD}
        {ADD}
        s_wait_storecnt 0
        ds_store_b32 v1, v6
        {ADD}
        s_wait_dscnt 0
        ds_load_b32 v3, v1
        s_wait_dscnt 0
        v_lshlrev_b32 v7, 2, v6
        global_store_b32 v7, v3, s[4:5] offset:16"
    );
    let out: Vec<AtomicU32> = (0..36).map(|_| AtomicU32::new(0)).collect();
    let t = target("gfx1201").expect("a target");
    let found = first(common::emulate(t, &text, &[&out], [32, 32], None));
    assert_eq!(found, None);
    assert!((0..32).all(|n| out[4 + n].load(Relaxed) == n as u32));
}

#[test]
fn a_plain_access_to_the_lds_races_with_an_atomic() {
    let count = |between: &str| {
        lds(&format!(
            "ds_add_u32 v6, v3\n s_wait_dscnt 0\n {between}\n ds_load_b32 v2, v6"
        ))
    };
    assert!(races(count("")));
    assert_eq!(count("BARRIER"), None);
    assert_eq!(lds("ds_add_u32 v6, v3\n ds_add_u32 v6, v3"), None);
}

#[test]
fn what_nobody_wrote_spoils_what_is_made_of_it() {
    let t = target("gfx1201").expect("a target");
    let store = |value: &str| {
        let text = format!("{HEAD}\n {value}\n global_store_b32 v1, v3, s[4:5]");
        let x = [AtomicU32::new(0)];
        let found = first(common::emulate(t, &text, &[&x], [1, 1], None));
        assert_eq!(found, None);
        x[0].load(Relaxed)
    };
    assert!(f32::from_bits(store("v_add_f32 v3, 1.0, v9")).is_nan());
    assert_eq!(store("ds_load_b32 v3, v1\n s_wait_dscnt 0"), 0x7FC1_7FC1);
    assert_eq!(store("v_mov_b32 v3, s14"), 0x7FC1_7FC1);
}

const WAIT: &str = "s_wait_storecnt 0";
const ADD: &str = "global_atomic_add_u32 v1, v4, s[4:5] offset:8 scope:SCOPE_DEV";
const POLL: &str =
    "global_atomic_add_u32 v3, v1, v5, s[4:5] offset:8 th:TH_ATOMIC_RETURN scope:SCOPE_DEV";
const INV: &str = "global_inv scope:SCOPE_DEV";

#[test]
fn a_flag_orders_what_was_stored_before_it() {
    assert_eq!(flag(WAIT, ADD, POLL, INV), (9, None));
    let store = "global_store_b32 v1, v4, s[4:5] offset:8 scope:SCOPE_DEV";
    let load = "global_load_b32 v3, v1, s[4:5] offset:8 scope:SCOPE_DEV";
    assert_eq!(flag(WAIT, store, load, INV), (9, None));
    // Each part of it is needed.
    assert!(races(flag("", ADD, POLL, INV).1));
    assert!(races(flag(WAIT, ADD, POLL, "").1));
    assert!(races(flag(WAIT, ADD, POLL, "global_inv scope:SCOPE_SE").1));
    let near = |x: &str| x.replace("SCOPE_DEV", "SCOPE_SE");
    assert!(races(flag(WAIT, &near(ADD), &near(POLL), INV).1));
    assert!(races(flag(WAIT, &near(store), load, INV).1));
}

#[test]
fn a_flag_may_be_wide_but_not_of_two_widths() {
    // One of its dwords was there before.
    let raise = "v_mov_b32 v8, 0\n v_mov_b32 v9, 1
        global_store_b64 v1, v[8:9], s[4:5] offset:8 scope:SCOPE_DEV";
    let poll = "global_load_b64 v[2:3], v1, s[4:5] offset:8 scope:SCOPE_DEV";
    assert_eq!(flag(WAIT, raise, poll, INV), (9, None));
    let poll = "global_load_b32 v3, v1, s[4:5] offset:12 scope:SCOPE_DEV";
    assert!(races(flag(WAIT, raise, poll, INV).1));
}

#[test]
fn an_atomic_that_gives_nothing_back_lands_as_a_store() {
    let run = |wait: &str| {
        let add = "global_atomic_add_u32 v1, v5, s[4:5] offset:8 scope:SCOPE_DEV";
        let raise = format!("{STORE}{ADD}");
        two(true, &format!("{add}\n {wait}\n {INV}\n {READ}"), &raise)
    };
    assert_eq!(run(WAIT), (9, None));
    assert!(races(run("").1));
}

#[test]
fn a_plain_store_and_an_atomic_race() {
    let atomic = "global_atomic_add_u32 v1, v4, s[4:5] scope:SCOPE_DEV";
    let store = "global_store_b32 v1, v2, s[4:5]";
    assert!(races(two(true, store, atomic).1));
    assert!(!races(
        two(true, &format!("{store} scope:SCOPE_DEV"), atomic).1
    ));
}

#[test]
fn workgroups_race_or_not_whichever_is_first() {
    // 1 is in v4, 9 in v2 and 0 in v5. What each does to x, what x is before, whether they race.
    let store = |v: &str| format!("global_store_b32 v1, {v}, s[4:5]\n");
    let read = || String::from("global_load_b32 v3, v1, s[4:5]\n s_wait_loadcnt 0\n");
    let (one, nine, zero) = (|| store("v4"), || store("v2"), || store("v5"));
    let nothing = String::new;
    let cases: [([String; 3], u32, bool); 12] = [
        ([one(), one(), one()], 0, false),
        ([one(), one(), one()], 1, false),
        ([one(), one(), nine()], 0, true),
        ([zero(), one(), nothing()], 0, true),
        ([zero(), zero(), nothing()], 0, false),
        ([read(), read(), read()], 0, false),
        ([read(), one(), nothing()], 0, true),
        ([read(), one(), nothing()], 1, false),
        ([read() + &one(), one(), nothing()], 0, true),
        ([one() + &read(), one(), one()], 0, false),
        ([one() + &nine(), nine(), nothing()], 0, true),
        ([one() + &nine() + &read(), nothing(), nothing()], 0, false),
    ];
    let t = target("gfx1201").expect("a target");
    for (does, before, race) in cases {
        let [a, b, c] = &does;
        let text = format!(
            "{HEAD}
            s_cmp_eq_u32 ttmp9, 0
            s_cbranch_scc0 .Lb
            {a}
            s_branch .Lend
            .Lb:
            s_cmp_eq_u32 ttmp9, 1
            s_cbranch_scc0 .Lc
            {b}
            s_branch .Lend
            .Lc:
            {c}
            .Lend:"
        );
        let mut said = Vec::new();
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let x = [AtomicU32::new(before)];
            let outcome = common::emulate(t, &text, &[&x], [3, 32], Some(&order));
            assert!(outcome.stopped.is_empty(), "{:?}", outcome.stopped);
            assert_eq!(!outcome.clashes.is_empty(), race, "{does:?} {order:?}");
            said.push(outcome.clashes);
        }
        assert!(said.iter().all(|x| *x == said[0]), "{does:?} {said:?}");
    }
}

#[test]
fn a_race_of_workgroups_is_none_of_their_waves() {
    // Both waves of a workgroup store its number, again and again.
    let t = target("gfx1201").expect("a target");
    let text = format!(
        "{HEAD}
        v_mov_b32 v4, ttmp9
        s_mov_b32 s9, 100
        .Lagain:
        global_store_b32 v1, v4, s[4:5]
        s_wait_storecnt 0
        s_add_co_u32 s9, s9, -1
        s_cmp_lg_u32 s9, 0
        s_cbranch_scc1 .Lagain"
    );
    let x = [AtomicU32::new(0)];
    let outcome = common::emulate_on(t, &text, &[&x], [64, 64], None, 4);
    assert!(outcome.stopped.is_empty(), "{:?}", outcome.stopped);
    assert_eq!(outcome.clashes.len(), 1);
}

/// Workgroup 0's second wave stores x, a barrier, its first wave raises the flag; workgroup 1
/// polls it and reads x.
fn relay(wait: &str) -> (u32, Option<Fault>) {
    let text = format!(
        "{HEAD}
        s_cmp_eq_u32 ttmp9, 0
        s_cbranch_scc0 .Lother
        s_cmp_eq_u32 s6, 0
        s_cbranch_scc1 .Lbarrier
        global_load_b32 v7, v1, s[4:5] offset:12
        global_store_b32 v1, v2, s[4:5]
        {wait}
        .Lbarrier:
        {BARRIER}
        s_cmp_eq_u32 s6, 0
        s_cbranch_scc0 .Lend
        {ADD}
        s_branch .Lend
        .Lother:
        s_cmp_eq_u32 s6, 0
        s_cbranch_scc0 .Lend
        .Lpoll:
        {POLL}
        s_wait_loadcnt 0
        v_readfirstlane_b32 s7, v3
        s_cmp_eq_u32 s7, 0
        s_cbranch_scc1 .Lpoll
        {INV}
        {READ}
        .Lend:"
    );
    let out: Vec<AtomicU32> = (0..4).map(|_| AtomicU32::new(0)).collect();
    let t = target("gfx1201").expect("a target");
    let outcome = common::emulate(t, &text, &[&out], [2, 64], None);
    (out[1].load(Relaxed), first(outcome))
}

#[test]
fn a_barrier_and_a_flag_hand_on_what_another_wave_stored() {
    // An older load of that wave is still out, which is no reason to doubt the store.
    assert_eq!(relay(WAIT), (9, None));
    assert!(races(relay("").1));
}

/// What a wave of CDNA that stores through the scalar cache leaves in the first dwords, and finds.
fn scalar(text: &str) -> (Vec<u32>, Option<Fault>) {
    let out: Vec<AtomicU32> = [5, 6, 7, 8].map(AtomicU32::new).into();
    let t = target("gfx942").expect("a target");
    let text = format!(
        "s_load_dwordx2 s[4:5], s[0:1], 0
        s_mov_b32 s8, 3
        s_mov_b32 s9, 6
        s_waitcnt 0
        {text}
        s_waitcnt 0"
    );
    let outcome = common::emulate(t, &text, &[&out], [1, 64], None);
    (
        out.iter().map(|x| x.load(Relaxed)).collect(),
        first(outcome),
    )
}

#[test]
fn a_scalar_store_and_a_scalar_atomic() {
    let read = "s_load_dword s10, s[4:5], 0\n s_waitcnt lgkmcnt(0)\n s_store_dword s10, s[4:5], 4";
    let store = "s_store_dword s8, s[4:5], 0";
    assert_eq!(scalar(store), (vec![3, 6, 7, 8], None));
    let wait = "s_waitcnt lgkmcnt(0)";
    let right = scalar(&format!("{store}\n {wait}\n {read}"));
    assert_eq!(right, (vec![3, 3, 7, 8], None));
    assert!(races(scalar(&format!("{store}\n {read}")).1));
    // Two of the same register are fine: nothing comes back to it.
    let down = "s_atomic_dec s8, s[4:5], 0";
    assert_eq!(scalar(&format!("{down}\n {wait}\n {down}")).0, [2, 6, 7, 8]);
    assert_eq!(
        scalar(&format!("{down}\n s_atomic_dec s8, s[4:5], 4")),
        (vec![3, 3, 7, 8], None)
    );
    assert!(matches!(
        scalar(&format!("{down} glc")).1,
        Some(Fault::Unknown(_))
    ));
    // What it compares is after what it puts there.
    let swap = "s_atomic_cmpswap s[8:9], s[4:5], 4";
    assert_eq!(scalar(swap), (vec![5, 3, 7, 8], None));
}

#[test]
fn vector_instructions_passed_over() {
    let skip = |bit: u32| {
        scalar(&format!(
            "v_mov_b32 v2, 1
            s_setvskip s9, {bit}
            v_mov_b32 v2, 2
            s_setvskip 0, 0
            v_readfirstlane_b32 s10, v2
            s_store_dword s10, s[4:5], 0"
        ))
    };
    assert_eq!(skip(0), (vec![2, 6, 7, 8], None));
    assert_eq!(skip(1), (vec![1, 6, 7, 8], None));
}

#[test]
fn a_wait_without_an_end_is_found() {
    use _core::emu::Awaited::{Barrier, Memory, Unknown};
    let what = |found: Option<Fault>| match found {
        Some(Fault::Stuck(all)) => all.iter().map(|w| (w.what, w.waves)).collect::<Vec<_>>(),
        other => panic!("{other:?}"),
    };
    // One wave ends its loop never, the other waits for it at a barrier.
    let poll = |count: &str| {
        format!(
            ".Lpoll:
            {count}
            global_load_b32 v3, v1, s[4:5] scope:SCOPE_DEV
            s_wait_loadcnt 0
            v_readfirstlane_b32 s7, v3
            s_cmp_eq_u32 s7, 0
            s_cbranch_scc1 .Lpoll"
        )
    };
    let found = what(two(false, &poll(""), BARRIER).1);
    assert_eq!(found, [(Memory, 1), (Barrier, 1)]);
    let found = what(two(false, &poll("s_add_co_u32 s8, s8, 1"), BARRIER).1);
    assert_eq!(found, [(Unknown, 1), (Barrier, 1)]);
    // A wave that ended signals no barrier, and is not waited for.
    assert_eq!(two(false, "", BARRIER).1, None);
    let unsignalled = two(false, "s_barrier_wait 0xffff", "").1;
    assert_eq!(unsignalled, Some(Fault::Unsignalled));
}

/// Runs the kernels of each rank, of one lane, on four dwords: them, and what was found.
fn ranks(texts: &[&[&str]], seed: Option<u64>) -> ([u32; 4], Option<Fault>) {
    let t = target("gfx1201").expect("a target");
    let out: Vec<AtomicU32> = (0..4).map(|_| AtomicU32::new(0)).collect();
    let texts: Vec<Vec<String>> = texts
        .iter()
        .map(|all| all.iter().map(|x| format!("{HEAD}\n{x}")).collect())
        .collect();
    let texts: Vec<Vec<&str>> = texts
        .iter()
        .map(|all| all.iter().map(|x| &**x).collect())
        .collect();
    let texts: Vec<&[&str]> = texts.iter().map(|all| &**all).collect();
    let ran = common::ranks(t, &texts, &[&out], [1, 1], None, (1, seed));
    (
        std::array::from_fn(|n| out[n].load(Relaxed)),
        first(ran.outcome),
    )
}

#[test]
fn a_rank_s_launches_follow_each_other() {
    let stored = "global_store_b32 v1, v2, s[4:5]";
    let copied = "global_load_b32 v3, v1, s[4:5]\n s_wait_loadcnt 0
        global_store_b32 v1, v3, s[4:5] offset:4";
    let idle = "v_mov_b32 v3, 0";
    // What ended is written back, and what starts has empty caches.
    let read = format!("{copied}\n global_load_b32 v3, v1, s[4:5]");
    let (out, found) = ranks(&[&[stored, &read], &[idle]], None);
    assert_eq!((out[1], found), (9, None));
    // Nothing orders two ranks.
    assert!(races(ranks(&[&[stored], &[copied]], None).1));
    assert!(races(
        ranks(&[&[idle, stored], &[idle, idle, copied]], None).1
    ));
}

#[test]
fn a_flag_reaches_another_rank_at_system_scope() {
    let raise = "global_store_b32 v1, v2, s[4:5]
        s_wait_storecnt 0
        global_wb scope:SCOPE_SYS
        s_wait_storecnt 0
        global_atomic_add_u32 v1, v4, s[4:5] offset:8 scope:SCOPE_SYS";
    let poll = format!(
        ".Lpoll:
        global_atomic_add_u32 v3, v1, v5, s[4:5] offset:8 th:TH_ATOMIC_RETURN scope:SCOPE_SYS
        s_wait_loadcnt 0
        v_readfirstlane_b32 s7, v3
        s_cmp_eq_u32 s7, 0
        s_cbranch_scc1 .Lpoll
        global_inv scope:SCOPE_SYS
        {READ}"
    );
    for seed in [None, Some(1), Some(2)] {
        let (out, found) = ranks(&[&[&poll, raise], &[raise]], seed);
        assert_eq!((out[1], found), (9, None), "{seed:?}");
    }
    let near = raise.replace("SCOPE_SYS", "SCOPE_DEV");
    assert!(races(ranks(&[&[&poll], &[&near]], None).1));
    // One that waits for its own next launch waits for ever.
    let found = ranks(&[&[&poll, raise], &["v_mov_b32 v3, 0"]], None).1;
    assert!(matches!(found, Some(Fault::Stuck(_))), "{found:?}");
}

#[test]
fn turns_by_chance_are_the_same_from_one_seed() {
    // Each wave takes a number and stores it at its place.
    let text = format!(
        "{HEAD}
        global_atomic_add_u32 v3, v1, v4, s[4:5] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0
        s_lshr_b32 s6, s6, 5
        v_mul_u32_u24 v7, 16, v6
        v_mad_u32_u24 v7, 4, s6, v7
        global_store_b32 v7, v3, s[4:5] offset:4"
    );
    let t = target("gfx1201").expect("a target");
    let run = |seed| {
        let out: Vec<AtomicU32> = (0..18).map(|_| AtomicU32::new(0)).collect();
        let ran = common::ranks(t, &[&[&text]], &[&out], [4, 128], None, (4, seed));
        assert_eq!(first(ran.outcome), None);
        let out: Vec<u32> = out.iter().map(|x| x.load(Relaxed)).collect();
        out
    };
    let some: Vec<_> = (0..8).map(|seed| run(Some(seed))).collect();
    assert!(some
        .iter()
        .enumerate()
        .all(|(n, x)| *x == run(Some(n as u64))));
    assert!(some.iter().any(|x| *x != run(None)) && some[1..].iter().any(|x| *x != some[0]));
}

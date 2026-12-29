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
    first(common::emulate(t, &text, &[], [1, 64], &|n| n))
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
        "{read}\n BARRIER\n ds_store_b32 v1, v6"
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
    let t = target("gfx1201").expect("a target");
    let which = if apart { "ttmp9" } else { "s6" };
    let text = format!(
        "{HEAD}
        s_cmp_eq_u32 {which}, 0
        s_cbranch_scc0 .Lsecond
        {one}
        s_branch .Lend
        .Lsecond:
        {two}
        .Lend:"
    );
    let out: Vec<AtomicU32> = (0..4).map(|_| AtomicU32::new(0)).collect();
    let shape = if apart { [2, 32] } else { [1, 64] };
    let outcome = common::emulate(t, &text, &[&out], shape, &|n| n);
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
    assert!(races(two(true, &format!("{STORE}{load}"), "").1));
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
fn a_flag_half_overwritten_says_nothing() {
    let half = format!("{ADD}\n global_store_b16 v1, v4, s[4:5] offset:10 scope:SCOPE_DEV");
    let load = "global_load_b32 v3, v1, s[4:5] offset:8 scope:SCOPE_DEV";
    assert!(races(flag(WAIT, &half, load, INV).1));
}

#[test]
fn an_atomic_that_gives_nothing_back_lands_as_a_store() {
    let run = |wait: &str| {
        let add = "global_atomic_add_u32 v1, v5, s[4:5] offset:8 scope:SCOPE_DEV";
        let raise = format!("{STORE}{ADD}");
        two(true, &raise, &format!("{add}\n {wait}\n {INV}\n {READ}"))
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
            let outcome = common::emulate(t, &text, &[&x], [3, 32], &|n| order[n as usize]);
            assert!(outcome.stopped.is_empty(), "{:?}", outcome.stopped);
            assert_eq!(!outcome.clashes.is_empty(), race, "{does:?} {order:?}");
            said.push(outcome.clashes);
        }
        assert!(said.iter().all(|x| *x == said[0]), "{does:?} {said:?}");
    }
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
    let outcome = common::emulate(t, &text, &[&out], [2, 64], &|n| n);
    (out[1].load(Relaxed), first(outcome))
}

#[test]
fn a_barrier_and_a_flag_hand_on_what_another_wave_stored() {
    // An older load of that wave is still out, which is no reason to doubt the store.
    assert_eq!(relay(WAIT), (9, None));
    assert!(races(relay("").1));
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

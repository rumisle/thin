//! What a run's findings say, of assembly: a place is an address.

mod common;

use std::sync::atomic::AtomicU32;

use _core::table::target;

/// What is said of a kernel's run on an array of 16 dwords, two waves in each of `groups`
/// workgroups, `x` its address and each lane's number times 4 in v1.
fn said(groups: u32, text: &str) -> String {
    let t = target("gfx1201").expect("a target");
    let head = "
        s_load_b64 s[4:5], s[0:1], 0
        s_wait_kmcnt 0
        v_and_b32 v1, 0x3ff, v0
        v_lshlrev_b32 v1, 2, v1
        v_mov_b32 v2, 7";
    let x: Vec<AtomicU32> = (0..16).map(|_| AtomicU32::new(0)).collect();
    let text = format!("{head}\n{text}");
    let ran = common::ran(t, &text, &[&x], [groups, 64], None, 1);
    common::said(&ran)
}

#[track_caller]
fn check(groups: u32, text: &str, expected: &str) {
    let found = said(groups, text);
    let lines = |s: &str| -> Vec<String> {
        s.lines()
            .map(|l| l.trim().to_owned())
            .filter(|l| !l.is_empty())
            .collect()
    };
    assert_eq!(lines(&found), lines(expected), "\n{found}");
}

#[test]
fn an_address_outside_its_array() {
    check(
        3,
        "global_store_b32 v1, v2, s[4:5]",
        "out-of-bounds: `global_store_b32` writes past the end of `x`, which has 64 bytes
         5404: `x` + 64: 4 bytes
         note: lane 16 of wave 0, workgroup (0, 0, 0): `s[4:5]` is `x`, `v1` is 64
         note: the same in 2 more workgroups",
    );
    check(
        1,
        "global_load_b32 v3, v1, s[4:5] offset:-8",
        "out-of-bounds: `global_load_b32` reads before the start of `x`
         5404: `x` - 8: 4 bytes
         note: lane 0 of wave 0, workgroup (0, 0, 0): `s[4:5]` is `x`, `v1` is 0",
    );
    check(
        1,
        "s_mov_b32 s5, 0\n global_load_b32 v3, v1, s[4:5]",
        "out-of-bounds: `global_load_b32` reads where no array is
         5408: 0xffffffe0: 4 bytes
         note: lane 0 of wave 0, workgroup (0, 0, 0): `s[4:5]` is 0xffffffe0, `v1` is 0",
    );
    // The low dword alone is added to: the carry is lost.
    check(
        1,
        "v_mov_b32 v5, s5
         v_add_nc_u32 v4, 0x20, s4
         global_load_b32 v3, v[4:5], off",
        "out-of-bounds: `global_load_b32` reads 4 GiB below `x` + 32
         5416: 0x100100000000: 4 bytes
         note: lane 0 of wave 0, workgroup (0, 0, 0): `v[4:5]` is 0x100100000000
         help: its address was made in 32 bits: the high dword needs the carry",
    );
    check(
        1,
        "v_mov_b32 v1, 0x1000\n ds_store_b32 v1, v0",
        "out-of-bounds: `ds_store_b32` writes past the end of the LDS, which has 1024 bytes
         5412: byte 4096: 4 bytes
         note: lane 0 of wave 0, workgroup (0, 0, 0): `v1` is 4096",
    );
}

#[test]
fn what_two_waves_do_at_one_place() {
    check(
        1,
        "v_lshrrev_b32 v3, 7, v1\n v_mov_b32 v1, 4\n ds_store_b32 v1, v3",
        "lds-race: nothing orders two waves of a workgroup at byte 4 of the LDS
         5412: wave 1, workgroup (0, 0, 0) writes it here
         5412: wave 0, workgroup (0, 0, 0) writes it here
         note: lane 0 of wave 1, workgroup (0, 0, 0): `v1` is 4
         help: order them: the first waits for its access to land, then both pass a barrier",
    );
    check(
        1,
        "v_lshrrev_b32 v3, 7, v1\n v_mov_b32 v1, 4\n global_store_b32 v1, v3, s[4:5]",
        "global-race: nothing orders two waves of a workgroup at `x` + 4
         5412: wave 1, workgroup (0, 0, 0) writes it here
         5412: wave 0, workgroup (0, 0, 0) writes it here
         note: lane 0 of wave 1, workgroup (0, 0, 0): `s[4:5]` is `x`, `v1` is 4
         help: order them: the first waits for its access to land, then both pass a barrier",
    );
    check(
        2,
        "v_mov_b32 v1, 4\n v_mov_b32 v3, ttmp9\n global_store_b32 v1, v3, s[4:5]",
        "global-race: nothing orders two workgroups at `x` + 4
         5412: workgroup (1, 0, 0) writes it here
         5412: workgroup (0, 0, 0) writes it here
         note: 4 bytes in all, the first at `x` + 4
         help: a barrier does not reach another workgroup: give each its own bytes, or let one \
         tell the other by an atomic that is released and acquired",
    );
}

#[test]
fn what_two_lanes_store_at_one_place() {
    check(
        1,
        "v_and_b32 v1, 4, v1\n v_and_b32 v0, 31, v0\n v_lshlrev_b32 v0, 8, v0
         global_store_b16 v1, v0, s[4:5]",
        "lane-race: two lanes of `global_store_b16` store different values at `x` + 0
         5416: lane 0 stores 0, lane 2 stores 512
         note: lane 2 of wave 0, workgroup (0, 0, 0): `s[4:5]` is `x`, `v1` is 0
         help: no lane is sure to be the last: give each its own bytes, or let one store",
    );
    // The first half of lane 1 and the second of lane 0.
    check(
        1,
        "ds_store_2addr_b32 v1, v2, v1 offset1:1",
        "lane-race: two lanes of `ds_store_2addr_b32` store different values at byte 4 of the LDS
         5404: lane 1 stores 7, lane 0 stores 0
         note: lane 0 of wave 0, workgroup (0, 0, 0): `v1` is 0
         help: no lane is sure to be the last: give each its own bytes, or let one store",
    );
}

#[test]
fn what_stops_a_wave() {
    check(
        1,
        "ds_load_b64 v[4:5], v1\n v_mov_b32 v3, v5",
        "missing-wait: `v_mov_b32_e32` reads `v5` while its load is in flight
         5412: read here
         5404: `ds_load_b64` loads it here
         note: wave 0, workgroup (0, 0, 0)
         help: wait before it: `s_wait_dscnt 0`",
    );
    check(
        1,
        "s_barrier_wait 0xffff",
        "deadlock: `s_barrier_wait` waits for a barrier that this wave did not signal
         5404:
         note: wave 0, workgroup (0, 0, 0)",
    );
    check(
        1,
        "v_cmp_lt_u32 vcc_lo, 31, v0
         s_cbranch_vccnz .Lpoll
         s_barrier_signal -1
         s_barrier_wait 0xffff
         s_branch .Lend
         .Lpoll:
         v_mov_b32 v1, 0
         global_load_b32 v3, v1, s[4:5]
         s_wait_loadcnt 0
         v_cmp_ne_u32 vcc_lo, 0, v3
         s_cbranch_vccz .Lpoll
         .Lend:",
        "deadlock: no wave gets any further
         5416: wave 0, workgroup (0, 0, 0) waits here, until the others of its workgroup signal \
         the barrier
         5424: wave 1, workgroup (0, 0, 0) waits here, going round its loop until memory changes",
    );
}

#[test]
fn an_address_is_told_of_an_instruction_of_several_steps() {
    let x: Vec<AtomicU32> = (0..16).map(|_| AtomicU32::new(0)).collect();
    let text = "s_load_dwordx2 s[4:5], s[0:1], 0
        s_waitcnt lgkmcnt(0)
        s_mov_b32 m0, 0
        v_mov_b32 v1, 64
        global_load_lds_dword v1, s[4:5]";
    let t = target("gfx950").expect("a target");
    let said = common::said(&common::ran(t, text, &[&x], [1, 64], None, 1));
    let note = "note: lane 0 of wave 0, workgroup (0, 0, 0): `s[4:5]` is `x`, `v1` is 64";
    assert!(said.contains(note), "{said}");
}

/// What is said of one wave that runs `text`.
fn one_wave(name: &str, text: &str) -> String {
    let x: Vec<AtomicU32> = (0..64).map(|_| AtomicU32::new(0)).collect();
    let t = target(name).expect("a target");
    common::said(&common::ran(t, text, &[&x], [1, t.wave], None, 1))
}

#[test]
fn one_wave_that_does_not_wait_for_its_own_copy_is_told_so() {
    let head = "s_load_dwordx2 s[4:5], s[0:1], 0
        s_waitcnt lgkmcnt(0)
        s_mov_b32 m0, 0
        v_lshlrev_b32 v1, 2, v0";
    let (copy, read) = ("global_load_lds_dword v1, s[4:5]", "ds_read_b32 v2, v1");
    let store = "v_mov_b32 v3, 5\n ds_write_b32 v1, v3";
    let said = |text: String| one_wave("gfx950", &format!("{head}\n{text}"));
    let what = "lds-race: nothing orders two accesses of one wave at byte 0 of the LDS";
    for [first, then, counter] in [
        [copy, read, "vmcnt"],
        [copy, store, "vmcnt"],
        [read, copy, "lgkmcnt"],
        [store, copy, "lgkmcnt"],
    ] {
        let wrong = said(format!("{first}\n{then}"));
        assert!(wrong.contains(what), "{wrong}");
        let way = "they are on different counters: wait for the first before the second";
        assert!(wrong.contains(way), "{wrong}");
        assert_eq!(
            said(format!("{first}\n s_waitcnt {counter}(0)\n{then}")),
            ""
        );
    }
}

#[test]
fn the_bytes_that_are_no_instruction_are_shown() {
    let text = "s_getpc_b64 s[8:9]
        s_add_co_u32 s8, s8, 0x7c
        s_setpc_b64 s[8:9]";
    let said = one_wave("gfx1201", text);
    let what = "not-modelled: the code goes on at 0x1580, where no instruction is that we know";
    assert!(said.contains(what), "{said}");
    assert!(said.contains("there: 0xbf9f0000 0xbf9f0000"), "{said}");
}

#[test]
fn an_atomic_at_an_odd_address_is_told() {
    let text = "s_load_b64 s[4:5], s[0:1], 0
        s_wait_kmcnt 0
        v_mov_b32 v1, 6
        global_atomic_add_u32 v1, v1, s[4:5]";
    let said = one_wave("gfx1201", text);
    let what = "misaligned: `global_atomic_add_u32` is atomic, and its address no multiple of 4";
    assert!(said.contains(what), "{said}");
}

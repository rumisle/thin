//! What the ranges bound, and what they refuse.

mod common;

use _core::flow::Cfg;
use _core::{ranges, table};

fn prove(target: &str, text: &str) -> ranges::Proof {
    let mut f = common::read(table::target(target).expect("a target"), text.trim_start());
    common::unplaced(&mut f);
    ranges::check(&f, &Cfg::new(&f, None).expect("labels"))
}

/// How many addresses are bounded, and how many are not.
fn addresses(text: &str) -> [usize; 2] {
    let proof = prove("gfx1201", text);
    [proof.bounded, proof.unknown.len()]
}

fn refuse(text: &str, want: &str) {
    let want: Vec<&str> = want.trim().lines().map(str::trim).collect();
    let found = common::report(&prove("gfx1201", text).found);
    assert_eq!(found.replace(": \n", ":\n"), want.join("\n"));
}

/// The bytes of the LDS access on the last line, wave by wave.
fn bytes(target: &str, text: &str) -> Vec<Vec<(i64, i64)>> {
    let proof = prove(target, text);
    assert_eq!(common::report(&proof.found), "");
    let last = proof.bytes.keys().max().expect("known bytes");
    let ends = |w: &Vec<ranges::Bytes>| w.iter().map(|b| (b.from.lo, b.end())).collect();
    proof.bytes[last].iter().map(ends).collect()
}

#[test]
fn an_offset_may_wrap() {
    let text = "
        lanes 64
        let i o: v
        let g: s
        s_mov_b32 g, ttmp9
        v_lshl_add_u32 i, g, 6, v0
        v_lshlrev_b32 o, 2, i
        global_store_b32 o, i, s[4:5]";
    refuse(
        &format!("grid 67108864\n{}", text.trim_start()),
        "
        address-wrap: the address of `global_store_b32` may pass 32 bits
        8: `o` is its offset
        7: `o` may come to 17179869180 here
        help: bound what it comes from: a smaller max_grid, or a range of an argument
        help: or keep it in bounds: min(i, ..)
        help: or claim it: b.assume(i, hi=.., why=..)",
    );
    let small = format!("grid 1024\n{}", text.trim_start());
    assert_eq!(addresses(&small), [1, 0]);
    // Nothing bounds it: counted, not refused.
    assert_eq!(addresses(text), [0, 1]);
}

#[test]
fn a_factor_may_pass_24_bits() {
    refuse(
        "
        let x y: v
        v_lshlrev_b32 x, 20, v0
        v_mul_u32_u24 y, x, 3",
        "
        past-24-bits: `x` may pass 24 bits, all that `v_mul_u32_u24` reads
        3:
        2: `x` may come to 32505856 here
        help: bound what it comes from: a smaller max_grid, or a range of an argument
        help: or keep it in bounds: min(v0, ..)
        help: or claim it: b.assume(v0, hi=.., why=..)
        help: or multiply in 32 bits: a * b",
    );
}

#[test]
fn a_mask_or_a_field_bounds_what_may_have_wrapped() {
    let text = |field: &str| {
        format!(
            "
        grid 64
        region R 0 256
        let a d: v
        v_subrev_nc_u32 a, 5, ttmp9
        {field}
        v_lshlrev_b32 a, 4, a
        ds_store_b32 a, d @R"
        )
    };
    // The first workgroups' number less 5 wraps: a field of it is known.
    for field in [
        "v_bfe_u32 a, a, 5, 4",
        "v_and_b32 a, 15, a",
        "v_bfe_u32 a, d, 5, 4",
    ] {
        let bytes = bytes("gfx1201", &text(field));
        assert!(bytes[0].iter().all(|b| b.1 <= 244), "{field}: {bytes:?}");
    }
}

#[test]
fn the_bytes_of_each_wave() {
    let text = "
        lanes 64
        region R 256 512
        let a d: v
        v_lshlrev_b32 a, 3, v0
        ds_store_b32 a, d offset:256 @R";
    // Stride 8, 4 bytes each.
    let wave = |w: i64| (0..32).map(move |l| (256 + (w * 32 + l) * 8, 260 + (w * 32 + l) * 8));
    let want: Vec<Vec<_>> = (0..2).map(|w| wave(w).collect()).collect();
    assert_eq!(bytes("gfx1201", text), want);
    refuse(
        &text.replace("256 512", "256 500"),
        "
        outside-region: `R` may leave `R`
        5: lane 63 may touch bytes 504 to 508 of its 500
        4: `a` may come to 504 here
        help: bound what it comes from: a smaller max_grid, or a range of an argument
        help: or keep it in bounds: min(v0, ..)
        help: or claim it: b.assume(v0, hi=.., why=..)",
    );
}

#[test]
fn a_lane_region_bounds_what_its_condition_does() {
    let text = "
        region R 0 32
        let a d: v
        v_lshlrev_b32 a, 2, v0
        v_cmp_gt_u32 vcc_lo, 32, a
        s_and_saveexec_b32 s4, vcc_lo
        enter
        ds_store_b32 a, d @R";
    assert_eq!(bytes("gfx1201", text), [[(0, 32)]]);
    let after = format!("{text}\n leave\n s_mov_b32 exec_lo, s4\n ds_store_b32 a, d @R");
    assert_eq!(prove("gfx1201", &after).found.len(), 1);
}

#[test]
fn a_least_is_at_most_what_is_known_of_either() {
    let text = "
        region R 0 32
        let a d: v
        v_min_u32 a, d, 28
        ds_store_b32 a, d @R";
    assert_eq!(bytes("gfx1201", text), [[(0, 32)]]);
}

#[test]
fn an_assumption_bounds_what_nothing_else_does() {
    let loaded = |claim: &str| {
        format!(
            "
            let p: v[1]
            global_load_b32 p, v0, s[2:3]
            {claim}
            v_lshlrev_b32 p, 4, p
            global_store_b32 p, v0, s[2:3]
            s_endpgm"
        )
    };
    assert_eq!(addresses(&loaded("")), [1, 1]);
    assert_eq!(addresses(&loaded("assume p 0 1023")), [2, 0]);
    refuse(
        &loaded("assume p 0 268435456"),
        "
        address-wrap: the address of `global_store_b32` may pass 32 bits
        5: `p` is its offset
        4: `p` may come to 4294967296 here
        help: bound what it comes from: a smaller max_grid, or a range of an argument
        help: or keep it in bounds: min(p, ..)
        help: or claim it: b.assume(p, hi=.., why=..)",
    );
}

#[test]
fn a_loop_s_counter_stays_below_what_it_is_compared_with() {
    let text = "
        region R 0 32768
        let a d: v
        let i: s
        s_mov_b32 i, 0
        .L:
        s_lshl_b32 m0, i, 8
        v_lshl_add_u32 a, v0, 2, m0
        ds_store_b32 a, d @R
        s_add_co_u32 i, i, 1
        s_cmp_lt_u32 i, 100
        s_cbranch_scc1 .L";
    // Lane l at 4 l and every 256 bytes on, up to 99 times.
    let lanes: Vec<_> = (0..32).map(|l| (l * 4, l * 4 + 99 * 256 + 4)).collect();
    assert_eq!(bytes("gfx1201", text), [lanes]);
    // The test comes first, and the way back is a branch of its own.
    let first = text
        .replace(".L:", ".L:\n s_cmp_ge_u32 i, 100\n s_cbranch_scc1 .E")
        .replace(
            "s_cmp_lt_u32 i, 100\n        s_cbranch_scc1 .L",
            "s_branch .L\n .E:",
        );
    assert_eq!(bytes("gfx1201", &first), bytes("gfx1201", text));
    // Of what is not known the loop says nothing.
    let loaded = prove("gfx1201", &text.replace("i, 100", "i, d"));
    assert_eq!((loaded.found.len(), loaded.unknown.len()), (0, 1));
    let once = text.replace("i, 100", "i, 1");
    assert_eq!(bytes("gfx1201", &once), [[(0, 128)]]);
}

#[test]
fn what_a_region_says_ends_with_it() {
    let text = "
        region R 0 32
        let a d: v
        let n: s
        s_load_b32 n, s[0:1], 0
        v_cmp_gt_u32 vcc_lo, 8, v0
        s_mov_b32 exec_lo, vcc_lo
        enter
        v_mov_b32 a, 4
        leave
        s_mov_b32 exec_lo, -1
        ds_store_b32 a, d @R";
    // Only the region writes it, so no other lane reads it.
    assert_eq!(bytes("gfx1201", text), [[(4, 8)]]);
    // The other lanes keep what was loaded.
    let loaded = text.replace("s_load_b32 n,", "ds_load_b32 a, d @R\n s_load_b32 n,");
    assert_eq!(addresses(&loaded)[1], 2);
    // A scalar is what it is where no lane is on.
    let scalar = text
        .replace("vcc_lo, 8, v0", "vcc_lo, n, v0")
        .replace("cmp_gt", "cmp_eq")
        .replace("v_mov_b32 a, 4", "v_mov_b32 a, n");
    assert_eq!(addresses(&scalar), [0, 1]);
}

#[test]
fn a_branch_past_a_region_skips_where_it_is_narrowed() {
    let text = "
        region R 0 128
        let a d: v
        let i: s
        v_cmp_gt_u32 vcc_lo, 8, d
        s_mov_b32 exec_lo, vcc_lo
        enter
        s_cbranch_execz .E
        s_and_b32 exec_lo, exec_lo, vcc_lo
        enter
        s_mov_b32 i, 0
        .L:
        s_add_co_u32 i, i, 1
        s_cmp_lt_u32 i, 3
        s_cbranch_scc1 .L
        .E:
        leave
        leave
        s_mov_b32 exec_lo, -1
        .M:
        v_lshlrev_b32 a, 2, v0
        ds_store_b32 a, d @R";
    assert_eq!(bytes("gfx1201", text), [[(0, 128)]]);
}

#[test]
fn a_loop_s_counter_is_not_known_but_its_phase_is() {
    let text = "
        region R 0 256
        let a d: v
        let phase i: s
        s_mov_b32 phase, 0
        s_mov_b32 i, 0
        .L:
        v_lshlrev_b32 a, 2, v0
        v_add_nc_u32 a, a, phase
        ds_store_b32 a, d @R
        s_sub_co_u32 phase, 128, phase
        s_add_co_u32 i, i, 4
        s_cmp_lt_u32 i, d
        s_cbranch_scc1 .L";
    // Lane l at 4 l or 128 on, and nowhere between.
    let lanes: Vec<_> = (0..32).map(|l| (l * 4, l * 4 + 132)).collect();
    assert_eq!(bytes("gfx1201", text), [lanes]);
    let grows = text.replace("v0\n", "i\n");
    assert!(prove("gfx1201", &grows).bytes.is_empty());
}

#[test]
fn a_dma_lands_from_m0_on() {
    let text = "
        lanes 128
        region R 0 512
        let o: v
        let m: s
        v_lshlrev_b32 o, 2, v0
        v_and_b32 v1, 64, v0
        v_readfirstlane_b32 m, v1
        s_lshl_b32 m0, m, 2
        global_load_lds_dword o, s[4:5] @R";
    assert_eq!(bytes("gfx942", text), [[(0, 256)], [(256, 512)]]);
}

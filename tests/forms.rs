//! Pairs, DPP, SDWA, and the ways an address is made.

mod common;

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use _core::emu::Fault;
use _core::table::target;

/// Runs a workgroup of one wave that has its lane in v0 and the array's address in s[4:5], and
/// stores v1 to it at the end, a dword a lane.
fn lanes(t: &str, body: &str) -> Vec<u32> {
    let (out, found) = run(t, body);
    assert_eq!(found, None);
    out
}

fn run(name: &str, body: &str) -> (Vec<u32>, Option<Fault>) {
    let t = target(name).expect("a target");
    let (load, store, wait) = match name {
        "gfx1201" => ("s_load_b64", "global_store_b32", "s_wait_kmcnt 0"),
        _ => (
            "s_load_dwordx2",
            "global_store_dword",
            "s_waitcnt lgkmcnt(0)",
        ),
    };
    let text = format!(
        "{load} s[4:5], s[0:1], 0
        {wait}
        {body}
        v_lshlrev_b32 v0, 2, v0
        {store} v0, v1, s[4:5]"
    );
    let out: Vec<AtomicU32> = (0..t.wave).map(|_| AtomicU32::new(0)).collect();
    let outcome = common::emulate(t, &text, &[&out], [1, t.wave], None);
    let found = outcome.stopped.into_iter().next().map(|s| s.why);
    (out.iter().map(|x| x.load(Relaxed)).collect(), found)
}

#[test]
fn dpp_brings_the_first_operand_from_another_lane() {
    let mov = |control: &str| {
        lanes(
            "gfx1201",
            &format!("v_mov_b32 v1, -1\n v_mov_b32_dpp v1, v0 {control}"),
        )
    };
    let by = |f: fn(u32) -> u32| (0..32).map(f).collect::<Vec<_>>();
    let all = "row_mask:0xf bank_mask:0xf";
    assert_eq!(
        mov(&format!("dpp:row_mirror {all}")),
        by(|l| (l & 16) + 15 - (l & 15))
    );
    assert_eq!(
        mov(&format!("dpp:quad_perm:[3,2,1,0] {all}")),
        by(|l| l ^ 3)
    );
    // A lane with no source does nothing, or reads 0.
    assert_eq!(
        mov(&format!("dpp:row_shl:1 {all}")),
        by(|l| if l & 15 == 15 { !0 } else { l + 1 })
    );
    let bound = mov(&format!("dpp:row_shl:1 {all} bound_ctrl:1"));
    assert_eq!(bound, by(|l| if l & 15 == 15 { 0 } else { l + 1 }));
    // The masks leave lanes as they were.
    let some = mov("dpp:row_mirror row_mask:0x1 bank_mask:0x2");
    assert_eq!(some, by(|l| if (4..8).contains(&l) { 15 - l } else { !0 }));
}

#[test]
fn dpp8_brings_it_from_any_of_eight() {
    let eights = "dpp8:[1,1,3,3,5,5,7,0]";
    let from = |l: u32| (l & !7) + [1, 1, 3, 3, 5, 5, 7, 0][l as usize % 8];
    let mov = |more: &str| {
        let text = format!(
            "v_mov_b32 v1, -1
            s_mov_b32 exec_lo, 0xfffffffd
            v_mov_b32_dpp v1, v0 {eights}{more}
            s_mov_b32 exec_lo, -1"
        );
        lanes("gfx1201", &text)
    };
    // Lane 1 is off: lane 0, which reads it, gets 0 unless it is told that such a one counts.
    let with = |first: u32| {
        let by = |l| [first, !0].get(l as usize).copied().unwrap_or(from(l));
        (0..32).map(by).collect::<Vec<_>>()
    };
    assert_eq!(mov(""), with(0));
    assert_eq!(mov(" fi:1"), with(1));
}

#[test]
fn a_dpp_source_that_is_off_is_none() {
    let text = "v_mov_b32 v1, -1
        s_mov_b32 exec_lo, 0xfffffffe
        v_mov_b32_dpp v1, v0 dpp:row_share:0 row_mask:0xf bank_mask:0xf
        s_mov_b32 exec_lo, -1";
    let row = |l: usize| if l < 16 { !0 } else { 16 };
    assert_eq!(
        lanes("gfx1201", text),
        std::array::from_fn::<u32, 32, _>(row)
    );
}

#[test]
fn sdwa_reads_and_writes_parts() {
    let before = "v_mov_b32 v1, 0x11223344\n v_mov_b32 v2, 0x8090a0b0\n v_mov_b32 v3, 1\n";
    let one = |text: &str| lanes("gfx950", &format!("{before}{text}"))[5];
    let add = "v_add_u32_sdwa v1, v2, v3 src1_sel:DWORD";
    assert_eq!(
        one(&format!(
            "{add} src0_sel:BYTE_1 dst_sel:DWORD dst_unused:UNUSED_PAD"
        )),
        0xa1
    );
    let signed = format!("{add} sext:[1,0] src0_sel:BYTE_3 dst_sel:DWORD dst_unused:UNUSED_PAD");
    assert_eq!(one(&signed), 0xffffff81);
    let into = |unused: &str| {
        one(&format!(
            "{add} src0_sel:BYTE_1 dst_sel:BYTE_1 dst_unused:{unused}"
        ))
    };
    assert_eq!(into("UNUSED_PRESERVE"), 0x1122a144);
    assert_eq!(into("UNUSED_PAD"), 0xa100);
    assert_eq!(into("UNUSED_SEXT"), 0xffffa100);
}

#[test]
fn a_buffer_gives_0_past_its_end() {
    let load = |before: &str, how: &str| {
        let text = format!(
            "s_mov_b32 s8, s4
            s_mov_b32 s9, s5
            s_mov_b32 s10, 64
            s_mov_b32 s11, 0x30004000
            v_lshlrev_b32 v2, 2, v0
            global_store_b32 v2, v0, s[4:5]
            s_wait_storecnt 0
            v_mov_b32 v1, -1
            {before}
            buffer_load_b32 v1, {how}
            s_wait_loadcnt 0"
        );
        lanes("gfx1201", &text)
    };
    let by = |f: fn(u32) -> u32| (0..32).map(f).collect::<Vec<_>>();
    let offset = load("", "v2, s[8:11], null offen:1");
    assert_eq!(offset, by(|l| if l < 16 { l } else { 0 }));
    // By records of 8 bytes, 8 of them.
    let records =
        "s_mov_b32 s12, 0x80000\n s_or_b32 s9, s9, s12\n s_mov_b32 s10, 8\n s_mov_b32 s11, 0x4000";
    let index = load(records, "v0, s[8:11], null idxen:1 offset:4");
    assert_eq!(index, by(|l| if l < 8 { 2 * l + 1 } else { 0 }));
    // A load over its own address: v4 is the second dword.
    let own = "v_mov_b32 v3, v2
        buffer_load_b64 v[3:4], v3, s[8:11], null offen:1
        s_wait_loadcnt 0
        v_lshlrev_b32 v4, 2, v4";
    let own = load(own, "v4, s[8:11], null offen:1");
    assert_eq!(own, by(|l| if l < 15 { l + 1 } else { 0 }));
}

/// v1 of each lane after `text`, on a CDNA target. An array has 8 n in dword n: its address is in
/// s[4:5]. v2 is 4 times the lane.
fn loaded(name: &str, text: &str) -> (Vec<u32>, Option<Fault>) {
    let t = target(name).expect("a target");
    let given: Vec<AtomicU32> = (0..256).map(|n| AtomicU32::new(8 * n)).collect();
    let out: Vec<AtomicU32> = (0..t.wave).map(|_| AtomicU32::new(0)).collect();
    let text = format!(
        "s_load_dwordx4 s[4:7], s[0:1], 0
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v1, -1
        v_lshlrev_b32 v2, 2, v0
        {text}
        global_store_dword v2, v1, s[6:7]"
    );
    let outcome = common::emulate(t, &text, &[&given, &out], [1, t.wave], None);
    let found = outcome.stopped.into_iter().next().map(|s| s.why);
    (out.iter().map(|x| x.load(Relaxed)).collect(), found)
}

#[test]
fn a_load_can_write_lds() {
    let read = |offset: u32| {
        format!(
            "s_waitcnt vmcnt(0)
            ds_read_b32 v1, v2 offset:{offset}
            s_waitcnt lgkmcnt(0)"
        )
    };
    let by = |f: fn(u32) -> u32| (0..64).map(f).collect::<Vec<_>>();
    // A dword a lane, from M0 and the offset on, which is for both memories.
    let (out, found) = loaded(
        "gfx950",
        &format!(
            "s_mov_b32 m0, 64
            ds_write_b32 v2, v1
            s_waitcnt lgkmcnt(0)
            global_load_lds_dword v2, s[4:5] offset:16
            {}",
            read(0)
        ),
    );
    assert_eq!(found, None);
    assert_eq!(out, by(|l| if l < 20 { !0 } else { 8 * (l - 20 + 4) }));
    // Four dwords a lane, 16 bytes apart; lanes past the end of LDS load nothing.
    let (out, found) = loaded(
        "gfx950",
        &format!(
            "s_mov_b32 m0, 960
            ds_write_b32 v2, v1 offset:768
            s_waitcnt lgkmcnt(0)
            v_lshlrev_b32 v3, 4, v0
            global_load_lds_dwordx4 v3, s[4:5]
            {}",
            read(768)
        ),
    );
    assert_eq!(found, None);
    assert_eq!(out, by(|l| if l < 48 { !0 } else { 8 * (l - 48) }));
    // From a buffer, a byte a lane, with 0 past its end.
    let (out, found) = loaded(
        "gfx950",
        &format!(
            "s_mov_b32 s8, s4
            s_mov_b32 s9, s5
            s_mov_b32 s10, 32
            s_mov_b32 s11, 0x20000
            s_mov_b32 m0, 0
            buffer_load_ubyte v2, s[8:11], 0 offen:1 lds:1
            {}",
            read(0)
        ),
    );
    assert_eq!(found, None);
    assert_eq!(out, by(|l| if l < 8 { 8 * l } else { 0 }));
}

#[test]
fn what_a_load_writes_to_lds_is_there_once_it_was_waited_for() {
    let text = "s_mov_b32 m0, 0
        global_load_lds_dword v2, s[4:5]
        ds_read_b32 v1, v2
        s_waitcnt 0";
    let found = loaded("gfx950", text).1;
    assert!(matches!(found, Some(Fault::Race(_))), "{found:?}");
}

#[test]
fn a_scalar_load_takes_a_buffer_and_an_offset_in_a_register() {
    let text = "s_mov_b32 s8, s4
        s_mov_b32 s9, s5
        s_mov_b32 s10, 24
        s_mov_b32 s11, 0
        s_mov_b32 s12, 8
        s_buffer_load_dwordx4 s[8:11], s[8:11], s12
        s_load_dword s13, s[4:5], s12 offset:4
        s_waitcnt lgkmcnt(0)
        s_add_u32 s8, s8, s9
        s_add_u32 s8, s8, s10
        s_add_u32 s8, s8, s11
        s_lshl_b32 s13, s13, 16
        s_add_u32 s8, s8, s13
        v_mov_b32 v1, s8";
    let (out, found) = loaded("gfx950", text);
    // Dwords 2 to 5 are in the buffer, whose end cuts none; dword 3 comes by itself.
    assert_eq!((found, out[0]), (None, 8 * (2 + 3 + 4 + 5) + (24 << 16)));
    let (out, found) = loaded("gfx942", &text.replace("s10, 24", "s10, 19"));
    assert_eq!((found, out[0]), (None, 8 * (2 + 3) + (24 << 16)));
}

#[test]
fn a_kernel_can_call_a_function_it_has_the_address_of() {
    let text = "s_getpc_b64 s[8:9]
        s_add_u32 s8, s8, 20
        s_addc_u32 s9, s9, 0
        v_mov_b32 v1, 3
        s_swappc_b64 s[10:11], s[8:9]
        s_branch .Lend
        v_add_u32 v1, v1, v1
        s_setpc_b64 s[10:11]
        .Lend:";
    let (out, found) = loaded("gfx950", text);
    assert_eq!((found, out[5]), (None, 6));
}

#[test]
fn a_load_past_the_end_of_lds_gives_0() {
    let text = "v_mov_b32 v1, 1000
        v_mad_u32_u24 v2, 4, v0, v1
        s_mov_b32 exec_lo, 0x3f
        ds_store_b32 v2, v0
        s_mov_b32 exec_lo, -1
        ds_load_b64 v[2:3], v2
        s_wait_dscnt 0
        v_lshlrev_b32 v3, 8, v3
        v_or_b32 v1, v2, v3";
    let want = |l| match l {
        0..5 => l | (l + 1) << 8,
        5 => 5, // the dword that is inside
        _ => 0,
    };
    assert_eq!(
        lanes("gfx1201", text),
        (0..32).map(want).collect::<Vec<_>>()
    );
    let past = run("gfx1201", "ds_store_b32 v0, v0 offset:1024").1;
    assert!(matches!(past, Some(Fault::Unmapped { .. })), "{past:?}");
}

#[test]
fn scratch_is_each_lanes_own() {
    let text = "s_mov_b32 s7, 8
        v_mov_b32 v2, 4
        scratch_store_b32 off, v0, s7
        scratch_load_b32 v1, v2, off offset:4
        s_wait_loadcnt 0";
    assert_eq!(lanes("gfx1201", text), (0..32).collect::<Vec<_>>());
    let past = run("gfx1201", "scratch_store_b32 off, v0, off offset:64").1;
    let lane_0 = Fault::Unmapped {
        lane: 0,
        address: 64,
    };
    assert_eq!(past, Some(lane_0));
}

#[test]
fn a_flat_address_says_which_memory_it_is_in() {
    // Lanes 0 to 15 store to LDS, the others to scratch, at one offset each.
    let text = "v_lshlrev_b32 v2, 2, v0
        v_and_b32 v2, 60, v2
        s_mov_b32 s8, 0x10000
        s_mov_b32 s9, 0x20000
        v_cmp_gt_u32 vcc_lo, 16, v0
        v_mov_b32 v4, s8
        v_mov_b32 v5, s9
        v_cndmask_b32 v3, v5, v4, vcc_lo
        flat_store_b32 v[2:3], v0
        s_wait_storecnt_dscnt 0
        ds_load_b32 v1, v2
        scratch_load_b32 v6, v2, off
        s_wait_loadcnt_dscnt 0
        v_lshlrev_b32 v6, 8, v6
        v_or_b32 v1, v1, v6";
    // Lane 16 + l reads what lane l put in LDS, and its own from scratch, which lanes 0 to 15 did
    // not write.
    let want = |l: u32| {
        if l < 16 {
            l | 0x7FC1_7FC1 << 8
        } else {
            (l - 16) | (l << 8)
        }
    };
    assert_eq!(
        lanes("gfx1201", text),
        (0..32).map(want).collect::<Vec<_>>()
    );
}

/// The first dword of each of v0 to v3 after `code`, where they hold 1.0 to 4.0 before.
fn pair(code: &[u8]) -> [f32; 4] {
    use _core::emu::program::{Do, Program};
    use _core::emu::wave::{Wave, Work};
    let t = target("gfx1201").expect("a target");
    let code = _core::decode::program(t, code, std::iter::once(0..code.len()));
    let mut program = Program::<32>::new(t);
    program.add(&code, 0, [6, 102, 0], true, None);
    let (mut wave, mut work) = (Wave::new([6, 102, 0]), Work::default());
    (0..4).for_each(|n| wave.vectors[n] = [(n as f32 + 1.0).to_bits(); 32]);
    for step in &program.steps[..3] {
        match step {
            Do::Compute(step) => (step.run)(&mut wave, step, &mut work),
            Do::Put(put) => put.run(&mut wave),
            other => panic!("{other:?}"),
        }
    }
    std::array::from_fn(|n| f32::from_bits(wave.vectors[n][7]))
}

#[test]
fn both_of_a_pair_read_before_either_writes() {
    // v_dual_mov_b32 v1, v2 :: v_dual_add_f32 v2, v1, v3 each read the other's result.
    let both = [0x02, 0x01, 0x08, 0xca, 0x01, 0x07, 0x02, 0x01];
    assert_eq!(pair(&both), [1.0, 3.0, 6.0, 4.0]);
    // v_dual_add_f32 v0, v1, v2 :: v_dual_mul_f32 v3, v0, v5: the second reads v0 as it was.
    let second = [0x01, 0x05, 0x06, 0xc9, 0x00, 0x07, 0x02, 0x00];
    assert_eq!(pair(&second), [5.0, 2.0, 3.0, 4.0]);
}

#[test]
fn a_buffer_atomic_gives_back_what_was_there() {
    let text = "s_mov_b32 s8, s4
        s_mov_b32 s9, s5
        s_mov_b32 s10, 256
        s_mov_b32 s11, 0x20000
        v_mov_b32 v1, 0x3f803f80
        OP v1, v2, s[8:11], 0 offen:1 sc0:1
        s_waitcnt vmcnt(0)";
    let of = |op: &str| loaded("gfx950", &text.replace("OP", op)).0;
    let first: Vec<u32> = (0..64).map(|l| 8 * l).collect();
    assert_eq!(of("buffer_atomic_add"), first);
    assert_eq!(of("buffer_atomic_pk_add_bf16"), first);
}

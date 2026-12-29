//! Code of other compilers: what is missing in it is found, and nothing in what LLVM made.
//!
//! `OBJECTS=dir` counts what is found in all code objects below a directory.

mod common;

use std::collections::BTreeMap;

use _core::foreign::{check, from};
use _core::image::Image;
use _core::{decode, table};

/// The findings in a program, its instructions as llvm-mc encodes them, without the end.
fn found(target: &str, code: &[&str]) -> String {
    let t = table::target(target).expect("a target");
    let end = if target == "gfx1201" {
        "0000b0bf"
    } else {
        "000081bf"
    };
    let hex: String = code.concat() + end;
    let byte = |k: usize| u8::from_str_radix(&hex[k..k + 2], 16).expect("hex");
    let code: Vec<u8> = (0..hex.len()).step_by(2).map(byte).collect();
    let program = decode::program(t, &code, std::iter::once(0..code.len()));
    common::report(&from(t, &program, 0))
}

#[test]
fn what_is_missing_is_found_and_what_is_there_counts() {
    let load = "020005ee0100000000000000"; // global_load_b32 v1, v0, s[2:3]
    let lds = "0000d8d800000002"; // ds_load_b32 v2, v0
    let add = "01050606"; // v_add_f32_e32 v3, v1, v2
    let flat = "7c0005ec0100000002000000"; // flat_load_b32 v1, v[2:3]
    let read = "0103067e"; // v_mov_b32_e32 v3, v1
    let (loadcnt, dscnt) = ("0000c0bf", "0000c6bf"); // s_wait_loadcnt 0, s_wait_dscnt 0
    let v4 = "0402087e"; // v_mov_b32_e32 v4, s4
    let s4 = "800084be"; // s_mov_b32 s4, 0
    let late = "missing-wait: `v_mov_b32_e32` reads `v1` while its load is in flight\n";
    let sgpr = "hazard: `v_mov_b32_e32` comes too early: it needs `s_wait_alu depctr_sa_sdst(0)` \
                before it";
    for (code, expected) in [
        (vec![load, read], late),
        (vec![load, loadcnt, read], ""),
        // A flat load is on two counters, whichever comes first.
        (vec![flat, loadcnt, read], late),
        (vec![flat, dscnt, loadcnt, read], ""),
        // s_wait_loadcnt_dscnt: 63 and 0, then 0 and 0.
        (
            vec![load, lds, "003fc8bf", add],
            "missing-wait: `v_add_f32_e32` reads `v1`",
        ),
        (vec![load, lds, "0000c8bf", add], ""),
        // global_load_d16_b16 v1 and global_load_d16_hi_b16 v1, which land in order.
        (
            vec![
                "020008ee0100000000000000",
                "02c008ee0100000000020000",
                loadcnt,
                read,
            ],
            "",
        ),
        // s_wait_alu depctr_va_vcc(0), depctr_sa_sdst(0), and s_load_b32 s8, s[2:3], 0.
        (vec![v4, s4, v4], sgpr),
        (vec![v4, s4, "9dff88bf", v4], sgpr),
        (vec![v4, s4, "9eff88bf", v4], ""),
        (vec![v4, s4, "010200f4000000f8", v4], ""),
        // The same as a number, with bits that mean nothing: s_wait_alu 0xf1fe.
        (vec![v4, s4, "fef188bf", v4], ""),
        // v_dual_mul_f32 v0, v2, v3 :: v_dual_add_f32 v1, v6, v4, and the same of s2 and s3.
        (
            vec!["0207c8c806090000"],
            "bad-pair: `v_mul_f32` and `v_add_f32` make no pair\n0: \n\
             note: `v2` and `v6`, source 0 of each, are in one bank of 4",
        ),
        (vec!["0206c8c803080000"], ""),
    ] {
        let found = found("gfx1201", &code);
        assert!(found.starts_with(expected), "{code:?}: {found}");
        assert_eq!(found.is_empty(), expected.is_empty(), "{code:?}: {found}");
    }
}

#[test]
fn wait_states_are_counted() {
    let m0 = "0400fcbe"; // s_mov_b32 m0, s4
    let dma = "00105de003000280"; // buffer_load_dwordx4 v3, s[8:11], 0 offen lds
    let (nop, read) = ("000080bf", "0003047e"); // s_nop 0, v_mov_b32_e32 v2, v0
    let part = "f900002801060606"; // v_or_b32_sdwa v0, v1, v0 dst_sel:DWORD
    let byte = "f900002801010606"; // the same, dst_sel:BYTE_1
    for (code, needs) in [
        (
            vec![m0, dma],
            "`buffer_load_dwordx4` comes too early: it needs 1 more wait states",
        ),
        (vec![m0, nop, dma], ""),
        (
            vec![byte, read],
            "`v_mov_b32_e32` comes too early: it needs 1 more wait states",
        ),
        (vec![byte, nop, read], ""),
        (vec![part, read], ""),
    ] {
        let found = found("gfx950", &code);
        let found = found.strip_prefix("hazard: ").unwrap_or(&found);
        assert!(found.starts_with(needs), "{code:?}: {found}");
        assert_eq!(found.is_empty(), needs.is_empty(), "{code:?}: {found}");
    }
}

#[test]
fn what_the_chip_stops_at_is_said() {
    let (two, three) = ("010085bf", "020085bf"); // s_clause 1, s_clause 2
    let first = "010100f4000000f8"; // s_load_b32 s4, s[2:3], 0
    let second = "410100f4040000f8"; // s_load_b32 s5, s[2:3], 4
    let (nop, v3) = ("000080bf", "0103067e"); // s_nop 0, v_mov_b32_e32 v3, v1
    let load = "020005ee0100000000000000"; // global_load_b32 v1, v0, s[2:3]
    let store = "028006ee0000800000000000"; // global_store_b32 v0, v1, s[2:3]
    let below = "010100f4fcfffff8"; // s_load_b32 s4, s[2:3], -4
    let beside = "010100f4fcffff0a"; // s_load_b32 s4, s[2:3], s5 offset:-4
    let buffer = "020102f4fcfffff8"; // s_buffer_load_b32 s4, s[4:7], -4
    let clause = "bad-clause: a clause of ";
    for (code, expected) in [
        (vec![two, first, second], String::new()),
        (vec![three, first, nop, second], String::new()),
        (
            vec![two, first, v3],
            format!("{clause}2 instructions of one sort has `v_mov_b32_e32`"),
        ),
        (
            vec![two, store, load],
            format!("{clause}2 instructions of one sort has `global_load_b32`"),
        ),
        (
            vec![two, nop, first],
            format!("{clause}2 instructions of one sort has `s_nop`"),
        ),
        (
            vec!["3f0085bf", first],
            format!("{clause}64 instructions: it has 63 at most"),
        ),
        (vec![below], String::new()),
        (
            vec![beside],
            "negative-offset: the chip faults at `s_load_b32`".into(),
        ),
        (
            vec![buffer],
            "negative-offset: the chip faults at `s_buffer_load_b32`".into(),
        ),
    ] {
        let found = found("gfx1201", &code);
        assert!(found.starts_with(&expected), "{code:?}: {found}");
        assert_eq!(found.is_empty(), expected.is_empty(), "{code:?}: {found}");
    }
}

#[test]
fn code_of_other_compilers() {
    let dir = std::env::var("OBJECTS").unwrap_or("tests/data/emu".into());
    let mut found: BTreeMap<String, (usize, usize, String)> = BTreeMap::new();
    let (mut kernels, mut clean) = (0, 0);
    for path in common::files(dir.as_ref()) {
        let file = std::fs::read(&path).expect("the file");
        let Ok(image) = Image::read(&file, None) else {
            continue;
        };
        for name in image.kernels() {
            let Ok(kernel) = image.kernel(Some(name)) else {
                continue;
            };
            kernels += 1;
            let all = check(&image, &kernel);
            clean += usize::from(all.is_empty());
            let mut seen = Vec::new();
            for d in all {
                let what = format!("{} {}: {}", image.target.name, d.code, d.message);
                let entry = found.entry(what.clone()).or_insert((0, 0, String::new()));
                entry.0 += 1;
                if !seen.contains(&what) {
                    entry.1 += 1;
                    let at = d.labels.iter().map(|l| format!("{:#x} {}", l.loc, l.text));
                    let at = at.collect::<Vec<_>>().join("; ");
                    entry.2 = format!("{} {name} {at} {:?}", path.display(), d.notes);
                    seen.push(what);
                }
            }
        }
    }
    if dir == "tests/data/emu" {
        assert_eq!(clean, kernels);
    }
    println!("{clean} of {kernels} kernels have nothing");
    for (what, (n, kernels, example)) in found {
        println!("{n:5} in {kernels:4} {what}\n      {example}");
    }
}

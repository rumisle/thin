//! The decoder's law: `encode(decode(b)) == b` byte for byte, and
//! `parse(print(decode(b)))` is the decoded line, on the encoder's own test
//! lines, on whole programs with branches, and on random words (where the
//! decoder may refuse, but never accept what does not re-encode).

use std::io::Read;

use thin_target::{assemble, parse_line, read_s, Encoded};
use thin_targets::decode::Why;
use thin_targets::{decode, decoder, encode, encode_one, get, Instruction};

const T: &str = "gfx1201";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

/// Every law for one decoded instruction of `bytes` (its own bytes).
fn laws(i: &Instruction, bytes: &[u8]) -> Result<(), String> {
    let text = i.to_string();
    let parsed = parse_line(get(T).unwrap().hooks(), &text)?;
    if parsed != i.line() {
        return Err(format!("`{text}` parses to {parsed:?}, not {:?}", i.line()));
    }
    let again = encode_one(T, i)?;
    if again != bytes {
        return Err(format!(
            "`{text}` encodes to {}, not {}",
            hex(&again),
            hex(bytes)
        ));
    }
    Ok(())
}

fn encoder_lines() -> Vec<(String, Vec<u8>)> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/target/encoder_lines.json.gz"
    );
    let mut text = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(path).expect("the vectors"))
        .read_to_string(&mut text)
        .expect("gzip");
    let doc: serde_json::Value = serde_json::from_str(&text).expect("json");
    let rows = doc["rows"].as_array().expect("rows");
    rows.iter()
        .filter_map(|r| Some((r[0].as_str()?.to_owned(), unhex(r[1].as_str()?))))
        .collect()
}

/// Every line the encoder's vectors encode decodes, re-encodes to its
/// bytes and prints a line that parses back to the decoded one.
#[test]
fn every_encoder_line_round_trips() {
    let lines = encoder_lines();
    assert!(lines.len() > 20_000);
    let mut failures = Vec::new();
    let mut same_text = 0;
    for (line, bytes) in &lines {
        let got = decode(T, bytes)
            .map_err(|e| e.to_string())
            .and_then(|is| match is.as_slice() {
                [i] => laws(i, bytes).map(|()| i.to_string()),
                _ => Err(format!("{} instructions", is.len())),
            });
        match got {
            Ok(text) => same_text += usize::from(&text == line),
            Err(e) => failures.push(format!("{line}: {e}")),
        }
    }
    eprintln!(
        "encoder lines: {} decoded and re-encoded, {} printed as written",
        lines.len() - failures.len(),
        same_text
    );
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures[..failures.len().min(40)].join("\n")
    );
}

/// A program with branches both ways decodes whole and assembles back.
#[test]
fn a_program_with_branches_round_trips() {
    let text = "\
        .text\n\
        s_mov_b32 s2, 0\n\
        .L_loop:\n\
        s_add_co_u32 s2, s2, 1\n\
        v_add_f32 v1, 0x41200000, v2\n\
        s_cmp_lt_u32 s2, 10\n\
        s_cbranch_scc1 .L_loop\n\
        s_branch .L_end\n\
        s_nop 0\n\
        .L_end:\n\
        s_endpgm\n";
    let file = read_s(text, false).expect("reads");
    let bytes = assemble(&file.code, get(T).unwrap().hooks()).expect("assembles");
    let is = decode(T, &bytes).expect("decodes");
    assert_eq!(is.len(), 8);
    assert_eq!(is[4].to_string(), "s_cbranch_scc1 .L4");
    assert_eq!(is[5].to_string(), "s_branch .L32");
    assert_eq!(encode(T, &is).expect("encodes"), bytes);
    let mut short = bytes.clone();
    short.truncate(bytes.len() - 8);
    let e = decode(T, &short).expect_err("the branch to the end lands past it now");
    assert_eq!(e.why, Why::Branch);
}

/// A refusal says where, the bits and why.
#[test]
fn refusals_are_precise() {
    // v_add_nc_u32_e64 v1, |v2|, v3: no abs on an integer input.
    let e = decode(T, &unhex("010125d502070200")).expect_err("abs");
    assert_eq!((e.offset, e.why, e.field), (0, Why::Field, Some("abs")));
    assert_eq!(
        e.to_string(),
        "0x0: 010125d502070200: v_add_nc_u32_e64: abs on src0: v_add_nc_u32_e64 takes none there"
    );
    let e = decode(T, &unhex("0000b0bf0000")).expect_err("truncated");
    assert_eq!((e.offset, e.why), (4, Why::Truncated));
    // global_load_b32 v1, v0, s[4:5] cut short.
    let e = decode(T, &unhex("040005ee01000000")).expect_err("truncated");
    assert_eq!((e.why, e.size), (Why::Truncated, Some(12)));
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Random words and bit flips of the encoder's lines: whatever the
/// decoder accepts re-encodes to exactly its bytes.
#[test]
fn whatever_decodes_re_encodes() {
    let d = decoder(T).unwrap();
    let lines = encoder_lines();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut accepted, mut tried) = (0, 0);
    let mut failures = Vec::new();
    // THIN_DECODE_FUZZ sets the rounds (a release run takes millions).
    let rounds = std::env::var("THIN_DECODE_FUZZ")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(400_000);
    for round in 0..rounds {
        let mut b = [0u8; 16];
        for chunk in b.chunks_mut(8) {
            chunk.copy_from_slice(&rng.next().to_le_bytes()[..chunk.len()]);
        }
        if round % 4 != 0 {
            let (_, bytes) = &lines[(rng.next() % lines.len() as u64) as usize];
            b[..bytes.len()].copy_from_slice(bytes);
            for _ in 0..1 + rng.next() % 3 {
                let bit = rng.next() % (8 * bytes.len() as u64);
                b[(bit / 8) as usize] ^= 1 << (bit % 8);
            }
        }
        tried += 1;
        let Ok(i) = d.decode_at(&b, 0) else { continue };
        accepted += 1;
        if let Err(e) = laws(&i, &b[..usize::from(i.size)]) {
            failures.push(format!("{}: {e}", hex(&b[..usize::from(i.size)])));
        }
    }
    eprintln!("random: {accepted} of {tried} decoded, all re-encoded");
    assert!(accepted > 50_000);
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures[..failures.len().min(40)].join("\n")
    );
}

/// The encoder's own branch words decode to their label.
#[test]
fn branches_decode_to_labels() {
    let Ok(Encoded::Branch { raw, .. }) = get(T).unwrap().hooks().encode("s_branch .L0") else {
        panic!("a branch");
    };
    let word = (raw | 0xFFFF).to_le_bytes(); // a branch to itself
    let is = decode(T, &word).expect("decodes");
    assert_eq!(is[0].to_string(), "s_branch .L0");
}

/// Lines as llvm-mc encodes them (`-triple=amdgcn -mcpu=gfx1201
/// -show-encoding`): thin encodes each to llvm-mc's bytes, and those bytes
/// decode to a line that parses back and re-encodes to them.
fn agree_with_llvm_mc(lines: &[(&str, &str)]) {
    let hooks = get(T).unwrap().hooks();
    for (line, want) in lines {
        let Ok(Encoded::Bytes(bytes)) = hooks.encode(line) else {
            panic!("{line}: {:?}", hooks.encode(line));
        };
        assert_eq!(hex(&bytes), *want, "{line}");
        let is = decode(T, &bytes).unwrap_or_else(|e| panic!("{line}: {e}"));
        laws(&is[0], &bytes).unwrap_or_else(|e| panic!("{line}: {e}"));
    }
}

/// Buffer loads, stores and atomics.
#[test]
fn buffer_ops_round_trip() {
    agree_with_llvm_mc(&[
        (
            "buffer_load_b32 v1, v2, s[4:7], null offen",
            "7c0005c40108804002000000",
        ),
        (
            "buffer_load_b32 v1, off, s[4:7], s2 offset:16",
            "020005c40108800000100000",
        ),
        (
            "buffer_load_b128 v[8:11], v4, s[0:3], s3 offen offset:4095",
            "03c005c40800804004ff0f00",
        ),
        (
            "buffer_load_b64 v[1:2], v[2:3], s[4:7], null idxen offen",
            "7c4005c4010880c002000000",
        ),
        (
            "buffer_load_b32 v1, v2, s[4:7], m0 idxen",
            "7d0005c40108808002000000",
        ),
        (
            "buffer_load_b32 v1, v2, s[4:7], vcc_lo offen",
            "6a0005c40108804002000000",
        ),
        (
            "buffer_store_b32 v1, v2, s[4:7], null offen th:TH_STORE_NT scope:SCOPE_SYS",
            "7c8006c401089c4002000000",
        ),
        (
            "buffer_store_b128 v[4:7], v2, s[8:11], s9 offen offset:8388607",
            "094007c40410804002ffff7f",
        ),
        (
            "buffer_load_d16_hi_b16 v1, v2, s[4:7], s70 offen offset:2",
            "46c008c40108804002020000",
        ),
        (
            "buffer_atomic_add_u32 v1, v2, s[4:7], m0 idxen th:TH_ATOMIC_RETURN",
            "7d400dc40108908002000000",
        ),
        (
            "buffer_atomic_add_u32 v1, v2, s[4:7], null offen",
            "7c400dc40108804002000000",
        ),
        (
            "buffer_atomic_cmpswap_b64 v[0:3], v4, s[4:7], null offen th:TH_ATOMIC_RETURN",
            "7c8010c40008904004000000",
        ),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "buffer_load_b32 v1, v2, s[4:7], 0 offen",
        "buffer_load_b32 v1, v2, s[5:8], null offen",
        "buffer_load_b32 v1, v2, s[4:7], null offen offset:8388608",
        "buffer_load_b32 v1, v2, s[4:7], null",
        "buffer_load_b32 v1, off, s[4:7], null offen",
        "buffer_load_b32 v1, v2, s[4:7], exec_lo offen",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
}

/// VOP3 op_sel on the fp8 and bf8 packs and unpacks, only the bit each
/// reads.
#[test]
fn fp8_op_sel_round_trips() {
    agree_with_llvm_mc(&[
        (
            "v_cvt_pk_fp8_f32 v1, v2, v3 op_sel:[0,0,1]",
            "014069d702070200",
        ),
        (
            "v_cvt_pk_bf8_f32 v1, v2, v3 op_sel:[0,0,1]",
            "01406ad702070200",
        ),
        (
            "v_cvt_pk_fp8_f32 v1, v2, 1.0 op_sel:[0,0,1]",
            "014069d702e50100",
        ),
        (
            "v_cvt_pk_f32_fp8_e64 v[1:2], v3 op_sel:[1,0]",
            "0108eed503010000",
        ),
        (
            "v_cvt_pk_f32_bf8_e64 v[1:2], v3 op_sel:[1,0]",
            "0108efd503010000",
        ),
        (
            "v_cvt_pk_f32_fp8_e64 v[1:2], s3 op_sel:[1,0]",
            "0108eed503000000",
        ),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "v_cvt_pk_fp8_f32 v1, v2, v3 op_sel:[1,0,0]",
        "v_cvt_pk_f32_fp8_e64 v[1:2], v3 op_sel:[0,1]",
        "v_add_f32_e64 v1, v2, v3 op_sel:[0,0,1]",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
}

/// Flat ops: the global layout with SADDR null and no SADDR operand.
#[test]
fn flat_ops_round_trip() {
    agree_with_llvm_mc(&[
        (
            "flat_store_b32 v[2:3], v4 scope:SCOPE_SYS",
            "7c8006ec00000c0202000000",
        ),
        (
            "flat_load_b32 v1, v[2:3] offset:-16",
            "7c0005ec0100000002f0ffff",
        ),
        ("flat_load_b64 v[4:5], v[2:3]", "7c4005ec0400000002000000"),
        (
            "flat_atomic_add_u32 v1, v[2:3], v5 th:TH_ATOMIC_RETURN",
            "7c400dec0100900202000000",
        ),
        ("flat_atomic_add_u32 v[2:3], v5", "7c400dec0000800202000000"),
        (
            "flat_store_b128 v[2:3], v[4:7] offset:64",
            "7c4007ec0000000202400000",
        ),
    ]);
}

/// 16-bit sources: a binary16 source's inline floats are binary16 values,
/// written as their bits; a literal holds the half zero-extended.
#[test]
fn sixteen_bit_constants_round_trip() {
    agree_with_llvm_mc(&[
        ("v_fma_f16 v4, v2, v2, 0x3800", "040048d60205c203"),
        (
            "v_div_fixup_f16 v2, v3, 0xc200, v2",
            "020054d603ff090400c20000",
        ),
        ("v_add_f16_e32 v1, 0x3c00, v2", "f2040264"),
        ("v_add_f16_e32 v1, 0x1234, v2", "ff04026434120000"),
        ("v_add_f16_e64 v1, v3, 0xc400", "010032d503ef0100"),
        ("v_max_num_f16_e32 v1, 0x3118, v2", "f8040262"),
        ("v_add_nc_u16 v1, 0x1234, v2", "010003d7ff04020034120000"),
    ]);
    let hooks = get(T).unwrap().hooks();
    // A float written as a float in a 16-bit source is refused: its bits
    // would be read as binary32's.
    assert!(hooks.encode("v_fma_f16 v4, v2, v2, 0.5").is_err());
}

/// A short form's 16-bit VGPR operand selects its high half with bit 7:
/// `vN.h` (llvm-mc -mattr=+real-true16 writes `vN.l` for the low half,
/// plain `vN` here).
#[test]
fn sixteen_bit_halves_round_trip() {
    agree_with_llvm_mc(&[
        ("v_mov_b16_e32 v9.h, v9", "0939127f"),
        ("v_mov_b16_e32 v9, 0", "8038127e"),
        ("v_mov_b16_e32 v1, v2.h", "8239027e"),
        ("v_add_f16_e32 v1.h, v2, v3.h", "02070365"),
        ("v_cvt_f32_f16_e32 v1, v2.h", "8217027e"),
        ("v_mov_b16_e32 v1.h, 0x1234", "ff38027f34120000"),
        ("v_mov_b16_e32 v1, s3", "0338027e"),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "v_add_f32_e32 v1.h, v2, v3",
        "v_fma_f16 v1.h, v2, v3, v4",
        "v_mov_b16_e32 v130.h, v1",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
}

/// FMAAK / FMAMK: K in the class's own literal dword.
#[test]
fn fma_literal_ops_round_trip() {
    agree_with_llvm_mc(&[
        ("v_fmaak_f32_e32 v8, v2, v3, 0x3fc00000", "0207105a0000c03f"),
        ("v_fmamk_f32_e32 v8, v2, 0x3fc00000, v3", "020710580000c03f"),
        ("s_fmaak_f32 s12, s13, s12, 0x3fc00000", "0d0c8ca20000c03f"),
        ("s_fmamk_f32 s12, s13, 0x3fc00000, s12", "0d0c0ca30000c03f"),
        ("v_fmaak_f16_e32 v8, v2, v3, 0x3e00", "02071070003e0000"),
    ]);
}

/// The aperture operands are 64-bit scalar sources.
#[test]
fn aperture_operands_round_trip() {
    agree_with_llvm_mc(&[
        ("s_mov_b64 s[2:3], src_private_base", "ed0182be"),
        ("s_mov_b64 s[4:5], src_shared_limit", "ec0184be"),
    ]);
}

/// permlane's OPSEL is two flags, `op_sel:[fi, bound_ctrl]`.
#[test]
fn permlane_op_sel_round_trips() {
    agree_with_llvm_mc(&[
        (
            "v_permlanex16_b32 v3, v3, s5, s6 op_sel:[1,0]",
            "03085cd6030b1800",
        ),
        (
            "v_permlane16_b32 v3, v4, s5, s6 op_sel:[0,1]",
            "03105bd6040b1800",
        ),
        (
            "v_permlane16_b32 v3, v4, s5, s6 op_sel:[1,1]",
            "03185bd6040b1800",
        ),
    ]);
    let hooks = get(T).unwrap().hooks();
    assert!(hooks
        .encode("v_permlane16_b32 v3, v4, s5, s6 op_sel:[1,0,0,0]")
        .is_err());
}

/// An unused VOP3 source field holding 128 (the inline constant 0, as
/// LLVM's code generator writes it): the decoder refuses it (it would not
/// re-encode as it was); `as_written` gives the bytes thin writes.
#[test]
fn an_unused_vop3_source_of_128_is_written_0() {
    let ours = [0x00, 0x00, 0x44, 0xd4, 0x08, 0x05, 0x02, 0x00];
    let theirs = [0x00, 0x00, 0x44, 0xd4, 0x08, 0x05, 0x02, 0x02];
    let e = decode(T, &theirs).unwrap_err();
    let fixed = thin_targets::as_written(T, &e).expect("only src2 differs");
    assert_eq!(fixed, ours);
    // A used source keeps its value: 128 there is the constant 0.
    let used = decode(T, &[0x01, 0x00, 0x13, 0xd6, 0x02, 0x07, 0x02, 0x02]).unwrap();
    assert!(used[0].to_string().ends_with(", 0"), "{}", used[0]);
    // A field other than an unused source is not touched.
    let other = [0x00, 0x00, 0x44, 0xd4, 0x08, 0x05, 0x02, 0x04];
    let e = decode(T, &other).unwrap_err();
    assert_eq!(thin_targets::as_written(T, &e), None);
}

/// A literal holding an inline constant's value (a linker's resolved
/// `rel32@hi` of 0): thin writes the inline constant, four bytes shorter.
#[test]
fn a_literal_with_an_inline_value_is_written_inline() {
    // s_add_co_ci_u32 s5, s5, 0x0 with the 0 as a literal (ld.lld's output
    // for `table@rel32@hi+12`), then as thin writes it.
    let theirs = [0x05, 0xff, 0x05, 0x82, 0x00, 0x00, 0x00, 0x00];
    let e = decode(T, &theirs).unwrap_err();
    let fixed = thin_targets::as_written(T, &e).expect("an inline value");
    let line = |l: &str| match get(T).unwrap().hooks().encode(l) {
        Ok(Encoded::Bytes(b)) => b,
        other => panic!("{l}: {other:?}"),
    };
    assert_eq!(fixed, line("s_add_co_ci_u32 s5, s5, 0"));
    // 1.0 as a literal of a VALU op.
    let theirs = [0xff, 0x04, 0x02, 0x10, 0x00, 0x00, 0x80, 0x3f];
    let e = decode(T, &theirs).unwrap_err();
    let fixed = thin_targets::as_written(T, &e).expect("an inline float");
    assert_eq!(fixed, line("v_mul_f32_e32 v1, 1.0, v2"));
}

/// Sign modifiers on VOP3 float sources, the moves and the select (RDNA4
/// ISA guide).
#[test]
fn vop3_signs_round_trip() {
    agree_with_llvm_mc(&[
        ("v_add_f32_e64 v1, -v2, |v3|", "010203d502070220"),
        ("v_max_num_f16_e64 v1, |v2|, v3", "010131d502070200"),
        ("v_max_num_f32_e64 v1, |v2|, |v3|", "010316d502070200"),
        ("v_fma_f32 v1, -|v2|, v3, -v4", "010113d6020712a4"),
        ("v_cmp_lt_f32_e64 s0, -v1, |v2|", "000211d401050220"),
        ("v_cndmask_b32_e64 v1, -v2, |v3|, s0", "010201d502070220"),
        ("v_add_f32 v1, -v2, v3", "010003d502070220"),
        (
            "v_div_scale_f32 v1, vcc_lo, -v2, v3, v4",
            "016afcd602071224",
        ),
        ("v_add_f32_e64 v1, |-1|, v2", "010103d5c1040200"),
        ("v_add_f32_e64 v1, -|0.5|, v2", "010103d5f0040220"),
        ("v_add_f32_e64 v1, -s2, v3", "010003d502060220"),
        (
            "v_add_f32_e64 v1, -|0x41200000|, v3",
            "010103d5ff06022000002041",
        ),
        (
            "v_fma_f64 v[0:1], -v[2:3], |v[4:5]|, v[6:7]",
            "000214d602091a24",
        ),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "v_add_nc_u32_e64 v1, -v2, v3",
        "v_cvt_pk_fp8_f32 v1, -v2, v3",
        "v_ldexp_f32 v1, -v2, -v3",
        "v_add_f32_e64 -v1, v2, v3",
        "v_div_scale_f32 v1, vcc_lo, |v2|, v3, v4",
        "v_add_f32_e32 v1, -v2, v3",
        "v_cndmask_b32_e64 v1, v2, v3, -s0",
        "v_add_f32_dpp v1, -v2, v3 quad_perm:[0,1,2,3]",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
    // A negated constant is `neg(c)` (`-5` is the constant -5), as LLVM
    // writes it.
    agree_with_llvm_mc(&[
        ("v_add_f32_e64 v1, neg(5), v2", "010003d585040220"),
        ("v_fma_mix_f32 v8, v2, v3, neg(0)", "080020cc02070282"),
        ("v_fma_f32 v1, v2, v3, neg(1.0)", "010013d60207ca83"),
        ("v_mul_f32_e64 v1, v2, neg(-2.0)", "010008d502eb0140"),
    ]);
    let is = decode(T, &unhex("010003d585040220")).unwrap();
    assert_eq!(is[0].to_string(), "v_add_f32_e64 v1, neg(5), v2");
    assert!(hooks.encode("v_add_f32_e64 v1, neg(v2), v3").is_err());
}

/// `s_setreg_imm32_b32 hwreg(...), imm32`.
#[test]
fn setreg_imm32_round_trips() {
    agree_with_llvm_mc(&[
        (
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 0, 4), 2",
            "011880b902000000",
        ),
        (
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE), 0x12345678",
            "01f880b978563412",
        ),
        (
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_EXCP_FLAG_USER, 3, 5), 0",
            "d22080b900000000",
        ),
        (
            "s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 0, 4), -1",
            "011880b9ffffffff",
        ),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "s_setreg_imm32_b32 0x10",
        "s_setreg_imm32_b32 hwreg(64), 0",
        "s_setreg_imm32_b32 hwreg(0x1a), 0",
        "s_setreg_imm32_b32 hwreg(26, 30, 4), 0",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
}

/// `s_getreg_b32` / `s_setreg_b32` with hwreg(...) (the hardware register
/// first in s_setreg_b32), and messages by their ids.
#[test]
fn hardware_registers_and_messages_round_trip() {
    agree_with_llvm_mc(&[
        (
            "s_getreg_b32 s2, hwreg(HW_REG_SHADER_CYCLES_LO)",
            "1df882b8",
        ),
        (
            "s_getreg_b32 s5, hwreg(HW_REG_WAVE_HW_ID1, 8, 4)",
            "171a85b8",
        ),
        ("s_setreg_b32 hwreg(HW_REG_WAVE_MODE), s2", "01f802b9"),
        ("s_setreg_b32 hwreg(HW_REG_WAVE_MODE, 0, 4), s7", "011807b9"),
        ("s_sendmsg_rtn_b64 s[0:1], 131", "834d80be"),
        ("s_sendmsg_rtn_b32 s4, 128", "804c84be"),
        ("s_sendmsg 3", "0300b6bf"),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "s_setreg_b32 s2, hwreg(HW_REG_WAVE_MODE)",
        "s_sendmsg_rtn_b64 s[0:1], 256",
        "s_sendmsg_rtn_b64 s[0:1], s4",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
}

/// Constants as llvm-mc reads them: +0.0 and 1/(2π) are inline codes, and
/// a sign before a number is the number's (`-.5` is the inline -0.5).
#[test]
fn float_constants_are_inline_where_llvm_has_them() {
    agree_with_llvm_mc(&[
        ("v_mov_b32 v0, 0.0", "8002007e"),
        ("v_mov_b32 v0, -.5", "f102007e"),
        ("v_mov_b32 v0, 0.15915494", "f802007e"),
        ("s_add_co_u32 s0, s1, 0.0", "01800080"),
    ]);
    // -0.0 is no inline constant: its bits are a literal.
    agree_with_llvm_mc(&[("v_mov_b32 v0, -0.0", "ff02007e00000080")]);
}

/// Every temporal hint LLVM names for GFX12, BYPASS only at SCOPE_SYS
/// and LU or WB only below it; atomics with and without a return.
#[test]
fn cache_hints_round_trip() {
    agree_with_llvm_mc(&[
        (
            "global_atomic_add_u32 v1, v0, s[0:1]",
            "00400dee0000000001000000",
        ),
        (
            "global_atomic_add_u32 v1, v0, s[0:1] th:TH_ATOMIC_NT",
            "00400dee0000200001000000",
        ),
        (
            "global_atomic_add_u32 v2, v1, v0, s[0:1] th:TH_ATOMIC_NT_RETURN",
            "00400dee0200300001000000",
        ),
        (
            "global_atomic_add_u32 v1, v0, s[0:1] th:TH_ATOMIC_CASCADE_NT scope:SCOPE_DEV",
            "00400dee0000680001000000",
        ),
        (
            "global_load_b32 v0, v1, s[0:1] th:TH_LOAD_BYPASS scope:SCOPE_SYS",
            "000005ee00003c0001000000",
        ),
        (
            "global_load_b32 v0, v1, s[0:1] th:TH_LOAD_NT_RT",
            "000005ee0000400001000000",
        ),
        (
            "global_load_b32 v0, v1, s[0:1] th:TH_LOAD_LU",
            "000005ee0000300001000000",
        ),
        (
            "global_store_b32 v1, v0, s[0:1] th:TH_STORE_WB",
            "008006ee0000300001000000",
        ),
        (
            "global_store_b32 v1, v0, s[0:1] th:TH_STORE_BYPASS scope:SCOPE_SYS",
            "008006ee00003c0001000000",
        ),
        (
            "global_store_b32 v1, v0, s[0:1] th:TH_STORE_NT_RT",
            "008006ee0000400001000000",
        ),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "global_load_b32 v0, v1, s[0:1] th:TH_LOAD_BYPASS",
        "global_load_b32 v0, v1, s[0:1] th:TH_LOAD_LU scope:SCOPE_SYS",
        "global_store_b32 v1, v0, s[0:1] th:TH_STORE_WB scope:SCOPE_SYS",
        "global_load_b32 v0, v1, s[0:1] th:TH_LOAD_RT_WB",
        "global_store_b32 v1, v0, s[0:1] th:TH_STORE_LU",
        "global_load_b32 v0, v1, s[0:1] th:263",
        "global_atomic_add_u32 v1, v0, s[0:1] th:TH_ATOMIC_RETURN",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
}

/// Scalar ranges are aligned as sources too, as llvm-mc requires; labels
/// take no sign; ops LLVM spells otherwise are neither spelled nor encoded.
#[test]
fn malformed_operands_are_refused() {
    let t = get(T).unwrap();
    let hooks = t.hooks();
    for refused in [
        "s_mov_b64 s[0:1], s[1:2]",
        "s_load_b32 s0, s[1:2], 0x0",
        "s_and_b64 s[0:1], s[2:3], s[5:6]",
        "s_branch -.L1",
        "s_waitcnt 0",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
    assert_eq!(t.spell("s.waitcnt"), None);
    assert_eq!(t.spell("s.wait.loadcnt").as_deref(), Some("s_wait_loadcnt"));
}

/// A lane select takes an SGPR, M0 or an inline constant, never a literal.
#[test]
fn lane_selects_round_trip() {
    agree_with_llvm_mc(&[
        ("v_readlane_b32 s0, v2, 15", "000060d7021f0100"),
        ("v_readlane_b32 s0, v2, s5", "000060d7020b0000"),
        ("v_writelane_b32 v1, s0, 3", "010061d700060100"),
    ]);
    let hooks = get(T).unwrap().hooks();
    assert!(hooks.encode("v_readlane_b32 s0, v2, 100").is_err());
}

/// The MIX ops' source signs: neg in NEG, abs in NEG_HI.
#[test]
fn fma_mix_signs_round_trip() {
    agree_with_llvm_mc(&[
        ("v_fma_mix_f32 v8, -v2, |v3|, v4", "080220cc02071224"),
        ("v_fma_mixlo_f16 v8, -|v2|, v3, -v4", "080121cc020712a4"),
        (
            "v_fma_mixhi_f16 v8, v2, -|v3|, |v4| op_sel:[0,1,0] op_sel_hi:[0,1,1]",
            "085622cc02071254",
        ),
        ("v_fma_mix_f32 v8, -|2.0|, v3, v4", "080120ccf4061224"),
    ]);
}

/// VOP3 CLMP, on the ops that take it.
#[test]
fn vop3_clamp_round_trips() {
    agree_with_llvm_mc(&[("v_sub_nc_u32_e64 v8, v2, v3 clamp", "088026d502070200")]);
    let hooks = get(T).unwrap().hooks();
    assert!(hooks.encode("v_and_b32_e64 v8, v2, v3 clamp").is_err());
}

/// 64-bit sources: an f64 takes the inline floats as doubles, a 64-bit
/// integer a literal in 65..2^31.
#[test]
fn sixty_four_bit_constants_round_trip() {
    agree_with_llvm_mc(&[
        ("v_fma_f64 v[8:9], -v[2:3], v[4:5], 1.0", "080014d60209ca23"),
        ("v_add_f64 v[10:11], v[24:25], -4.0", "0a0002d518ef0100"),
        (
            "v_mad_co_u64_u32 v[8:9], null, v2, v3, 0x80",
            "087cfed60207fe0380000000",
        ),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "v_add_f64 v[10:11], v[24:25], 0x1234",
        "v_mad_co_u64_u32 v[8:9], null, v2, v3, 0x80000000",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
}

/// The fp8 / bf8 to f32 conversions' `byte_sel:N`.
#[test]
fn fp8_byte_sel_round_trips() {
    agree_with_llvm_mc(&[
        ("v_cvt_f32_fp8_e64 v8, v2 byte_sel:1", "0810ecd502010000"),
        ("v_cvt_f32_bf8_e64 v8, v2 byte_sel:2", "0808edd502010000"),
        ("v_cvt_f32_bf8_e64 v8, v2 byte_sel:3", "0818edd502010000"),
    ]);
}

/// Scratch ops: a VGPR offset (SVE set) or `off`, an SGPR offset or `off`.
#[test]
fn scratch_ops_round_trip() {
    agree_with_llvm_mc(&[
        (
            "scratch_store_b32 off, v2, off offset:16",
            "7c8006ed0000000100100000",
        ),
        (
            "scratch_store_b64 v1, v[2:3], off",
            "7cc006ed0000020101000000",
        ),
        (
            "scratch_load_b128 v[8:11], off, s2 offset:32",
            "02c005ed0800000000200000",
        ),
        (
            "scratch_load_b32 v8, v1, s2 offset:-4",
            "020005ed0800020001fcffff",
        ),
        (
            "scratch_load_b32 v8, off, off offset:16 th:TH_LOAD_LU",
            "7c0005ed0800300000100000",
        ),
        (
            "scratch_load_i16 v8, v1, off offset:2",
            "7cc004ed0800020001020000",
        ),
        (
            "scratch_store_b8 v1, v2, m0 offset:8388607",
            "7d0006ed0000020101ffff7f",
        ),
    ]);
}

/// thin's VOPD rules against llvm-mc's (tools/vopd_llvm.py): an encoding
/// llvm-mc disassembles is legal to thin exactly when llvm-mc's assembler
/// accepts its text.
#[test]
fn vopd_legality_agrees_with_llvm_mc() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/target/vopd_llvm.json"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("the cases")).expect("json");
    let mut differ = Vec::new();
    let (mut n, mut unmodelled, mut shared) = (0, 0, 0);
    for c in doc["cases"].as_array().expect("cases") {
        let Some(text) = c["text"].as_str() else {
            continue;
        };
        n += 1;
        let bytes = unhex(c["hex"].as_str().expect("hex"));
        let llvm_ok = c["llvm_error"].is_null();
        let thin = thin_targets::dual(T, &bytes, 0).expect("a VOPD");
        // A pair whose halves each read the other's destination has no
        // order to run in as two operations: thin refuses it as not
        // modelled, which says nothing of its legality.
        if thin
            .as_ref()
            .is_err_and(|e| e.contains("each read the other's destination"))
        {
            unmodelled += 1;
            continue;
        }
        let thin_ok = thin.as_ref().is_ok_and(|v| v.illegal.is_empty());
        // One VGPR both halves read on a port: legal by RDNA4 ISA 7.8 ("or
        // be the same VGPR"), emitted by LLVM's code generator and run on
        // gfx1201; llvm-mc 22's assembler refuses it.
        if thin_ok && !llvm_ok && thin.as_ref().is_ok_and(|v| v.shared_port) {
            shared += 1;
            continue;
        }
        if thin_ok != llvm_ok {
            differ.push(format!(
                "{text}: llvm-mc {:?}; thin {:?}",
                c["llvm_error"].as_str(),
                thin.map(|v| v.illegal)
            ));
        }
    }
    assert!(
        n > 2000 && unmodelled < n / 20 && shared < n / 5,
        "{n} cases, {unmodelled} not modelled, {shared} sharing a port"
    );
    assert!(
        differ.is_empty(),
        "{} of {n} differ:\n{}",
        differ.len(),
        differ[..differ.len().min(30)].join("\n")
    );
}

/// S_DCACHE_INV: no operands.
#[test]
fn scalar_cache_invalidate_round_trips() {
    agree_with_llvm_mc(&[("s_dcache_inv", "002004f400000000")]);
}

/// CDNA: a literal holding an inline constant's value (as code thin did
/// not write may have it): the decoder refuses it, `as_written` gives the
/// inline form, four bytes shorter.
#[test]
fn cdna_a_literal_with_an_inline_value_is_written_inline() {
    for t in ["gfx942", "gfx950"] {
        let line = |l: &str| match get(t).unwrap().hooks().encode(l) {
            Ok(Encoded::Bytes(b)) => b,
            other => panic!("{t} {l}: {other:?}"),
        };
        for (with_literal, inline_value, inline) in [
            (
                "s_addc_u32 s5, s5, 0x12345678",
                0xFFFF_FFFFu32,
                "s_addc_u32 s5, s5, -1",
            ),
            (
                "v_mul_f32_e32 v1, 0x3f800001, v2",
                0x3F80_0000,
                "v_mul_f32_e32 v1, 1.0, v2",
            ),
            ("s_add_u32 s5, s5, 0x12345678", 0, "s_add_u32 s5, s5, 0"),
        ] {
            let mut theirs = line(with_literal);
            let n = theirs.len();
            theirs[n - 4..].copy_from_slice(&inline_value.to_le_bytes());
            let e = decode(t, &theirs).unwrap_err();
            let fixed = thin_targets::as_written(t, &e).expect("an inline value");
            assert_eq!(fixed, line(inline), "{t} {inline}");
        }
    }
}

/// CDNA: S_SET_GPR_IDX_ON's operand enable mask, the readlane / readfirstlane
/// destination VCC and an fp8 source's literal decode and encode as llvm-mc
/// writes them.
#[test]
fn cdna_gpr_idx_vcc_readlane_and_fp8_literal_round_trip() {
    for t in ["gfx942", "gfx950"] {
        let hooks = get(t).unwrap().hooks();
        for l in [
            "s_set_gpr_idx_on s2, gpr_idx(SRC0,DST)",
            "v_readfirstlane_b32 vcc_lo, v1",
            "v_readlane_b32 vcc_hi, v1, s2",
            "v_cvt_f32_fp8_e32 v5, 0x7e",
        ] {
            let b = match hooks.encode(l) {
                Ok(Encoded::Bytes(b)) => b,
                other => panic!("{t} {l}: {other:?}"),
            };
            let d = decode(t, &b).unwrap_or_else(|e| panic!("{t} {l}: {e}"));
            let Ok(Encoded::Bytes(again)) = hooks.encode(&d[0].to_string()) else {
                panic!("{t} {}: does not encode", d[0]);
            };
            assert_eq!(again, b, "{t} {l} -> {}", d[0]);
        }
    }
}

/// A data prefetch: its base, offset, length SGPR (0: none, llvm-mc's `null`) and chunks, as
/// llvm-mc encodes `s_prefetch_data s[16:17], 0x0, null, 31` and the rest.
#[test]
fn data_prefetches_round_trip() {
    agree_with_llvm_mc(&[
        ("s_prefetch_data s[16:17], 0, 0, 31", "c8c704f4000000f8"),
        ("s_prefetch_data s[16:17], 4096, 0, 7", "c8c104f4001000f8"),
        ("s_prefetch_data s[16:17], 0, s4, 0", "08c004f400000008"),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "s_prefetch_data s[16:17], 0, 0, 32",
        "s_prefetch_data s[17:18], 0, 0, 1",
        "s_prefetch_data s[16:17], 0, 5, 1",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
}

/// An instruction prefetch, by a base or at the program counter (no base: the bytes from the
/// instruction's own address + the offset), as llvm-mc encodes
/// `s_prefetch_inst_pc_rel 0x0, null, 31` and the rest.
#[test]
fn instruction_prefetches_round_trip() {
    agree_with_llvm_mc(&[
        ("s_prefetch_inst s[2:3], 0, 0, 31", "c18704f4000000f8"),
        ("s_prefetch_inst s[2:3], 128, s5, 3", "c18004f48000000a"),
        ("s_prefetch_inst_pc_rel 0, 0, 31", "c0a704f4000000f8"),
        ("s_prefetch_inst_pc_rel 4096, 0, 7", "c0a104f4001000f8"),
        ("s_prefetch_inst_pc_rel -16, s4, 0", "00a004f4f0ffff08"),
        ("s_prefetch_data_pc_rel 0, 0, 31", "c00705f4000000f8"),
    ]);
    let hooks = get(T).unwrap().hooks();
    for refused in [
        "s_prefetch_inst_pc_rel 0, 0, 32",
        "s_prefetch_inst_pc_rel 0, 5, 1",
        "s_prefetch_inst_pc_rel 8388608, 0, 1",
        "s_prefetch_inst_pc_rel s[2:3], 0, 0, 1",
    ] {
        assert!(hooks.encode(refused).is_err(), "{refused}");
    }
}

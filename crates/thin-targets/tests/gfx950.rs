//! Comprehensive CDNA 4 (`gfx950`, MI350X/MI355X) target, encoder/decoder parity
//! against `llvm-mc`, 128-bit `VOP3PX2` & `f8f6f4` variable tuple widths, negative
//! refusals, code-object `e_flags = 0x54F`, 160 KiB / 64-bank LDS, and full-table
//! round-trip tests.

use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::Value;
use thin_target::{assemble, descriptor, read_s, CodeItem, Elem, Encoded, Flags, Footer};

const ARCH: &str = "gfx950";

/// Fails unless `tool` (LLVM 22, which knows this target) is on PATH: the LLVM
/// parity checks must fail, never pass, when their reference is missing.
fn require(tool: &str) {
    let found = Command::new(tool)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    assert!(
        found,
        "`{tool}` from LLVM 22 must be on PATH for the LLVM parity checks"
    );
}

fn llvm_mc_bytes(lines: &[String]) -> Vec<Vec<u8>> {
    let mut child = Command::new("llvm-mc")
        .args([
            "-triple=amdgcn-amd-amdhsa",
            "-mcpu=gfx950",
            "--show-encoding",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llvm-mc");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for line in lines {
            writeln!(stdin, "\t{line}").expect("write line");
        }
    }
    let out = child.wait_with_output().expect("wait llvm-mc");
    assert!(
        out.status.success(),
        "llvm-mc failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    let mut encoded = Vec::new();
    for line in stdout.lines() {
        if let Some((_, hex_list)) = line.rsplit_once("encoding: [") {
            let inner = hex_list.trim_end_matches(']');
            let bytes: Vec<u8> = inner
                .split(',')
                .map(|tok| {
                    let h = tok.trim().strip_prefix("0x").expect("0x prefix");
                    u8::from_str_radix(h, 16).expect("hex byte")
                })
                .collect();
            encoded.push(bytes);
        }
    }
    assert_eq!(encoded.len(), lines.len(), "encoding count mismatch");
    encoded
}

#[test]
fn target_facts_and_resources_match_cdna4() {
    let t = thin_targets::get(ARCH).expect("gfx950 builds");
    let def = t.definition();
    assert_eq!(def.wave, 64);
    assert_eq!(def.lds_max, 163_840);
    assert_eq!(def.chip.lds, 163_840);
    assert_eq!(def.chip.xcds, 8);
    assert_eq!(def.chip.cus, 256);
    assert_eq!(def.chip.simds, 4);
    assert!(!def.operands.vop3_literal);
    assert_eq!(def.operands.constant_bus, 1);
    assert_eq!(def.operands.smem_offset_bits, 21);
    assert!(!t.hooks().fnuz_fp8());
    assert_eq!(t.hooks().e_flags(), 0x54F);
    assert!(thin_targets::MACHINES
        .iter()
        .any(|m| m.number == 0x4F && m.target == ARCH));

    let v = t.file('v').expect("v file");
    let s = t.file('s').expect("s file");
    let a = t.file('a').expect("a file");
    assert_eq!((v.size, v.granule, v.align64), (256, 8, 2));
    assert_eq!((s.size, s.granule, s.align64), (102, 8, 1));
    assert_eq!((a.size, a.granule, a.align64), (256, 4, 2));

    assert_eq!(t.allocated_vgprs(8, 0), 8);
    assert_eq!(t.allocated_vgprs(8, 4), 16);
    assert!(t.hooks().special("null").is_none());
    assert_eq!(t.hooks().special("m0"), Some((124, 1)));
    assert_eq!(t.hooks().special("vcc"), Some((106, 2)));
    assert_eq!(t.hooks().special("exec"), Some((126, 2)));

    // Common MFMA forms on gfx950 use OCP FP8/BF8 (`Elem::Fp8` / `Elem::Bf8`) and `provisional = true`.
    let mf = t
        .hooks()
        .matrix_form("v_mfma_f32_16x16x32_fp8_bf8")
        .expect("fp8_bf8 mfma");
    assert_eq!((mf.a, mf.b), (Elem::Fp8, Elem::Bf8));
    assert!(mf.provisional);

    // Variable widths on f8f6f4 MFMA and scaled MFMA forms.
    for (op, arity) in [
        ("v_mfma_f32_16x16x128_f8f6f4", 4),
        ("v_mfma_f32_32x32x64_f8f6f4", 4),
        ("v_mfma_scale_f32_16x16x128_f8f6f4", 6),
        ("v_mfma_scale_f32_32x32x64_f8f6f4", 6),
    ] {
        let f = t.form(op, arity, false).expect(op);
        assert!(f.flags.has(Flags::MATRIX), "{op} MATRIX");
        assert_eq!(f.slots[1].widths, vec![4, 6, 8], "{op} src0 widths");
        assert_eq!(f.slots[2].widths, vec![4, 6, 8], "{op} src1 widths");
    }

    // Transpose LDS reads carry transfer bytes per lane (8 for b64_tr_*, 12 for b96_tr_b6).
    for op in [
        "ds_read_b64_tr_b4",
        "ds_read_b64_tr_b8",
        "ds_read_b64_tr_b16",
    ] {
        let f = t.form(op, 2, false).expect(op);
        assert_eq!(f.mem_bytes, 8, "{op} mem_bytes");
        assert!(f.flags.has(Flags::DS | Flags::LOAD | Flags::LDS_MEM));
    }
    let f96 = t.form("ds_read_b96_tr_b6", 2, false).expect("b96_tr_b6");
    assert_eq!(f96.mem_bytes, 12);

    assert_eq!(def.hazards.window, 20);
    assert_eq!(def.hazards.rules, 24);
}

#[test]
fn cdna4_new_instructions_and_vop3px2_match_llvm_mc_byte_for_byte() {
    let mut lines: Vec<String> = [
        // 128-bit VOP3PX2 MX-scaled MFMA across cbsz/blgp/op_sel/op_sel_hi combinations
        "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], v16, v17",
        "v_mfma_scale_f32_16x16x128_f8f6f4 v[0:3], a[0:5], v[8:11], 0, v16, v17 op_sel:[1,0,0] op_sel_hi:[0,1,0] cbsz:2 blgp:4",
        "v_mfma_scale_f32_16x16x128_f8f6f4 a[4:7], v[0:3], a[8:13], 1.0, v18, v19 op_sel:[0,1,0] op_sel_hi:[1,1,0] cbsz:4 blgp:3",
        "v_mfma_scale_f32_32x32x64_f8f6f4 a[0:15], v[0:7], v[8:15], a[0:15], v20, v21 cbsz:1 blgp:1",
        "v_mfma_scale_f32_32x32x64_f8f6f4 v[0:15], a[16:21], a[24:27], v[0:15], v22, v23 op_sel:[1,1,0] op_sel_hi:[1,0,0] cbsz:3 blgp:4",
        // Unscaled F8F6F4 MFMA across 8/6/4-dword tuple combinations
        "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3]",
        "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:5], v[6:11], a[0:3] cbsz:2 blgp:3",
        "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:3], v[4:7], 0 cbsz:4 blgp:4",
        "v_mfma_f32_32x32x64_f8f6f4 a[0:15], v[0:5], v[6:9], a[0:15] cbsz:3 blgp:4",
        // New dense MFMA & sparse SMFMAC
        "v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]",
        "v_mfma_f32_16x16x32_f16 a[0:3], v[0:3], v[4:7], a[0:3]",
        "v_mfma_f32_32x32x16_bf16 a[0:15], v[0:3], v[4:7], a[0:15]",
        "v_mfma_f32_32x32x16_f16 a[0:15], v[0:3], v[4:7], a[0:15]",
        "v_mfma_i32_16x16x64_i8 a[0:3], v[0:3], v[4:7], a[0:3]",
        "v_mfma_i32_32x32x32_i8 a[0:15], v[0:3], v[4:7], a[0:15]",
        "v_smfmac_f32_16x16x64_bf16 a[0:3], v[0:3], v[4:11], v12",
        "v_smfmac_f32_32x32x32_f16 a[0:15], v[0:3], v[4:11], v12 cbsz:1 abid:2",
        "v_smfmac_f32_16x16x128_fp8_bf8 a[0:3], v[0:3], v[4:11], v12",
        "v_smfmac_f32_32x32x64_bf8_fp8 a[0:15], v[0:3], v[4:11], v12",
        "v_smfmac_i32_16x16x128_i8 a[0:3], v[0:3], v[4:11], v12",
        "v_smfmac_i32_32x32x64_i8 a[0:15], v[0:3], v[4:11], v12",
        // 32-bit literals of 64-bit operands (CDNA4 6.2.1.1), as compilers emit them
        "s_mov_b64 s[20:21], 0x200",
        "s_and_b64 s[4:5], s[6:7], 0xffff0000",
        "v_mov_b64_e32 v[2:3], 0x7fffffff",
        "v_cvt_f32_f64_e32 v1, 0x7ff80000",
        "s_ashr_i64 s[0:1], -256, 1",
        // New VALU: bitop3, permlane_swap, scalef32, cvt, dot2_bf16, min/max3, prng, ashr_pk
        "v_bitop3_b32 v0, v1, v2, s4 bitop3:0xa8",
        "v_bitop3_b32 v0, v1, v2, v3 bitop3:17",
        "v_bitop3_b16 v0, v1, v2, v3 bitop3:0xff op_sel:[1,0,1,1]",
        "v_permlane16_swap_b32_e32 v0, v1",
        "v_permlane32_swap_b32_e32 v2, v3",
        "v_permlane16_swap_b32_e64 v0, v1 bound_ctrl:1",
        "v_permlane16_swap_b32_e64 v0, v1 fi:1",
        "v_permlane32_swap_b32_e64 v2, v3 bound_ctrl:1 fi:1",
        "v_cvt_f32_bf16_e32 v0, v1",
        "v_cvt_f32_bf16_e64 v0, -|v1| clamp mul:2",
        "v_cvt_pk_bf16_f32 v0, -v1, |v2| clamp",
        "v_cvt_pk_f16_f32 v0, v1, 1.0 div:2",
        "v_cvt_sr_bf16_f32 v0, -v1, v2 op_sel:[1,0,1]",
        "v_cvt_sr_f16_f32 v0, v1, s4 op_sel:[0,1,1]",
        "v_cvt_scalef32_f32_fp8 v0, v1, -v2 op_sel:[1,0,0]",
        "v_cvt_scalef32_f16_bf8 v0, v1, |v2| op_sel:[0,0,1]",
        "v_cvt_scalef32_pk_fp8_f32 v0, -v1, |v2|, v3 op_sel:[0,0,0,1]",
        "v_cvt_scalef32_pk_fp4_f16 v0, -v1, v2 op_sel:[1,0,0,1]",
        "v_cvt_scalef32_pk_fp4_bf16 v0, |v1|, v2 op_sel:[0,1,0,0]",
        "v_cvt_scalef32_sr_fp8_f32 v0, -v1, v2, v3 op_sel:[0,0,1,0]",
        "v_cvt_scalef32_sr_pk_fp4_f32 v0, -v[2:3], v4, v5 op_sel:[0,0,0,1]",
        "v_cvt_scalef32_pk32_fp6_f16 v[0:5], v[6:21], v22",
        "v_cvt_scalef32_pk32_f32_bf6 v[0:31], v[32:37], v38",
        "v_cvt_scalef32_2xpk16_fp6_f32 v[0:5], v[6:21], v[22:37], v38",
        "v_cvt_scalef32_sr_pk32_bf6_f32 v[0:5], v[8:39], v40, v41",
        "v_dot2_f32_bf16 v0, v1, v2, v3 neg_lo:[1,0] neg_hi:[0,1] clamp",
        "v_dot2c_f32_bf16_e32 v0, v1, v2",
        "v_dot2c_f32_bf16_e64 v0, -v1, |v2| clamp",
        "v_dot2c_f32_bf16_dpp v0, -v1, |v2| quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "v_minimum3_f32 v0, -v1, |v2|, 0.5 clamp",
        "v_maximum3_f32 v0, v1, v2, v3 mul:4",
        "v_pk_minimum3_f16 v0, v1, v2, v3 op_sel:[1,0,1] op_sel_hi:[0,1,0]",
        "v_pk_maximum3_f16 v0, v1, v2, v3 neg_lo:[1,0,0] clamp",
        "v_ashr_pk_i8_i32 v0, v1, v2, v3 op_sel:[0,0,0,1]",
        "v_ashr_pk_u8_i32 v0, v1, v2, 4 op_sel:[1,0,0,0]",
        "v_prng_b32_e32 v0, v1",
        "v_prng_b32_e64 v0, s4",
        "v_exp_legacy_f32_e32 v0, v1",
        "v_log_legacy_f32_e64 v0, |v1| clamp",
        // New memory ops: transpose LDS reads, 96/128-bit LDS DMA, buffer_atomic_pk_add_bf16
        "ds_read_b64_tr_b4 v[0:1], v2 offset:32",
        "ds_read_b64_tr_b8 a[2:3], v4 offset:64",
        "ds_read_b64_tr_b16 v[4:5], v6 offset:128",
        "ds_read_b96_tr_b6 v[0:2], v7 offset:192",
        "ds_read_b96_tr_b6 v[1:3], v7 offset:256",
        "ds_read_b96_tr_b6 a[1:3], v7",
        "global_load_lds_dwordx3 v0, s[4:5] offset:16",
        "global_load_lds_dwordx4 v[0:1], off offset:-64 sc0",
        "buffer_load_dwordx3 v0, s[8:11], 0 offen offset:16 lds",
        "buffer_load_dwordx4 off, s[8:11], s12 offset:32 lds",
        "buffer_atomic_pk_add_bf16 v0, v1, s[8:11], 0 offen",
        "buffer_atomic_pk_add_bf16 v0, v1, s[8:11], 0 offen sc0",
        // Regression check for FMT_NUM_U8 on v_alignbit_b32 / v_alignbyte_b32
        "v_alignbit_b32 v0, v1, v2, v3",
        "v_alignbit_b32 v0, v1, v2, 12",
        "v_alignbyte_b32 v0, v1, v2, s4",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    // Also include one synthesized canonical line for every encodable op in gfx950/isa_tables.json!
    let isa: Value =
        serde_json::from_str(include_str!("../data/gfx950/isa_tables.json")).expect("json");
    for op in isa["ops"].as_array().expect("ops") {
        let class = op["class"].as_str().unwrap();
        let m = op["mnemonic"].as_str().unwrap();
        let special_syntax = op["operands"].as_array().unwrap().iter().any(|o| {
            matches!(
                o["type"].as_str().unwrap(),
                "OPR_LABEL"
                    | "OPR_SIMM4"
                    | "OPR_SIMM5"
                    | "OPR_TGT"
                    | "OPR_ATTR"
                    | "OPR_SENDMSG_RTN"
            )
        });
        if class == "MTBUF"
            || special_syntax
            || class.ends_with("_SDWA")
            || class.ends_with("_SDWA_SDST")
            || class.ends_with("_DPP16")
            || (class.ends_with("_LIT") && m != "s_setreg_imm32_b32")
            || m == "s_cbranch_i_fork"
            || m == "s_rfe_restore_b64"
        {
            continue;
        }
        lines.push(sample_line_for_op(op));
    }

    let t = thin_targets::get(ARCH).unwrap();
    let mut our_bytes = Vec::with_capacity(lines.len());
    for line in &lines {
        match t.hooks().encode(line) {
            Ok(Encoded::Bytes(bytes)) => {
                let decoded = thin_targets::decode(ARCH, &bytes)
                    .unwrap_or_else(|e| panic!("decode failed for `{line}` ({bytes:02x?}): {e}"));
                assert_eq!(decoded.len(), 1, "expected 1 instruction for `{line}`");
                let reencoded = thin_targets::encode_one(ARCH, &decoded[0]).unwrap_or_else(|e| {
                    panic!("re-encode failed for `{line}` -> `{}`: {e}", decoded[0])
                });
                assert_eq!(
                    reencoded, bytes,
                    "round-trip mismatch for `{line}` (decoded `{}`)",
                    decoded[0]
                );
                thin_targets::physical_form(ARCH, &decoded[0]).unwrap_or_else(|e| {
                    panic!("physical_form failed for `{line}` -> `{}`: {e}", decoded[0])
                });
                our_bytes.push(bytes);
            }
            Ok(Encoded::Branch { .. }) => unreachable!("branches use assemble()"),
            Err(e) => panic!("encode failed for `{line}`: {e}"),
        }
    }

    require("llvm-mc");
    let mc_bytes = llvm_mc_bytes(&lines);
    for ((line, ours), mc) in lines.iter().zip(&our_bytes).zip(&mc_bytes) {
        assert_eq!(
            ours, mc,
            "llvm-mc byte mismatch for `{line}`:\n  ours: {ours:02x?}\n  mc:   {mc:02x?}"
        );
    }
}

fn reg_str(prefix: char, start: u32, dwords: u32) -> String {
    if dwords <= 1 {
        format!("{prefix}{start}")
    } else {
        format!("{prefix}[{start}:{}]", start + dwords - 1)
    }
}

fn sample_line_for_op(op: &Value) -> String {
    let m = op["mnemonic"].as_str().unwrap();
    let cls = op["class"].as_str().unwrap();
    let op_map: std::collections::HashMap<&str, &Value> = op["operands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| (o["field"].as_str().unwrap(), o))
        .collect();
    let dw = |f: &str| -> u32 {
        if op_map[f]["format"].as_str() == Some("FMT_NUM_M64") {
            2
        } else {
            ((op_map[f]["bits"].as_u64().unwrap() as u32) / 32).max(1)
        }
    };

    if m == "s_waitcnt" {
        return "s_waitcnt vmcnt(0)".into();
    }
    if m == "s_setreg_imm32_b32" {
        return "s_setreg_imm32_b32 hwreg(HW_REG_MODE, 0, 32), 0x12345678".into();
    }
    if m == "s_setreg_b32" {
        return "s_setreg_b32 hwreg(HW_REG_MODE, 0, 32), s0".into();
    }
    match cls {
        "SOPP" => {
            if let Some(simm) = op_map.get("simm16") {
                if simm["type"].as_str().unwrap() == "OPR_LABEL" {
                    // Test non-branch SOPP here; branches tested in `branches_and_vop3px2_offsets`.
                    return "s_nop 0".into();
                }
                return format!("{m} 1");
            }
            m.into()
        }
        "SOP1" | "SOP2" | "SOPC" | "SOPK" => {
            let mut parts = Vec::new();
            let mut s_next = 0u32;
            for f in ["sdst", "ssrc0", "ssrc1", "simm16"] {
                let Some(o) = op_map.get(f) else { continue };
                if f == "simm16" {
                    let t = o["type"].as_str().unwrap();
                    parts.push(if t == "OPR_HWREG" {
                        "hwreg(HW_REG_MODE, 0, 32)".into()
                    } else {
                        "1".into()
                    });
                } else if o["type"].as_str().unwrap() == "OPR_SREG_M0" {
                    parts.push("m0".into());
                } else {
                    let w = dw(f);
                    let align = if w > 2 { 4 } else { w };
                    s_next = s_next.div_ceil(align) * align;
                    parts.push(reg_str('s', s_next, w));
                    s_next += w;
                }
            }
            format!("{m} {}", parts.join(", "))
        }
        "SMEM" => {
            let hd = op_map.contains_key("sdata");
            let hb = op_map.contains_key("sbase");
            let ho = op_map.contains_key("offset") || op_map.contains_key("soffset");
            match (hd, hb, ho) {
                (false, false, false) => m.into(),
                (true, false, false) => format!("{m} {}", reg_str('s', 0, dw("sdata"))),
                (false, true, true) => format!("{m} {}, 0x0", reg_str('s', 0, dw("sbase"))),
                (true, true, true) => {
                    let d = if op_map["sdata"]["type"].as_str().unwrap() == "OPR_SIMM8" {
                        "1".into()
                    } else {
                        reg_str('s', 0, dw("sdata"))
                    };
                    format!("{m} {d}, {}, 0x0", reg_str('s', 16, dw("sbase")))
                }
                _ => unreachable!("{m}"),
            }
        }
        "VOP1" | "VOP1_SDST" | "VOP2" | "VOPC" => {
            if op_map.is_empty() {
                return m.into();
            }
            let base = m.strip_suffix("_e32").unwrap_or(m);
            match cls {
                "VOPC" if base.starts_with("v_cmpx") => format!(
                    "{m} {}, {}",
                    reg_str('v', 0, dw("src0")),
                    reg_str('v', 4, dw("vsrc1"))
                ),
                "VOPC" => format!(
                    "{m} vcc, {}, {}",
                    reg_str('v', 0, dw("src0")),
                    reg_str('v', 4, dw("vsrc1"))
                ),
                "VOP1_SDST" => format!(
                    "{m} {}, {}",
                    reg_str('s', 0, dw("vdst")),
                    reg_str('v', 0, dw("src0"))
                ),
                "VOP1" if base == "v_accvgpr_mov_b32" => format!("{m} a0, a2"),
                "VOP1" => format!(
                    "{m} {}, {}",
                    reg_str('v', 0, dw("vdst")),
                    reg_str('v', 4, dw("src0"))
                ),
                _ if matches!(base, "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32") => {
                    format!("{m} v0, vcc, v2, v4, vcc")
                }
                _ if matches!(base, "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32") => {
                    format!("{m} v0, vcc, v2, v4")
                }
                _ if base.starts_with("v_cndmask") => format!("{m} v0, v2, v4, vcc"),
                _ => format!(
                    "{m} {}, {}, {}",
                    reg_str('v', 0, dw("vdst")),
                    reg_str('v', 4, dw("src0")),
                    reg_str('v', 8, dw("vsrc1"))
                ),
            }
        }
        "VOP3" | "VOP3_SDST" | "VOP3SD" | "VOP3P" => {
            let print_m = if cls == "VOP3SD"
                && matches!(
                    m,
                    "v_add_co_u32"
                        | "v_sub_co_u32"
                        | "v_subrev_co_u32"
                        | "v_addc_co_u32"
                        | "v_subb_co_u32"
                        | "v_subbrev_co_u32"
                ) {
                format!("{m}_e64")
            } else {
                m.to_owned()
            };
            let mut parts = Vec::new();
            let mut v_next = 0u32;
            let mut s_next = 0u32;
            for f in ["vdst", "sdst", "src0", "src1", "src2"] {
                let Some(o) = op_map.get(f) else { continue };
                let t = o["type"].as_str().unwrap();
                if t == "OPR_EXEC" {
                    continue;
                }
                if m == "v_writelane_b32" && f == "src1" {
                    parts.push("0".into());
                    continue;
                }
                if t == "OPR_SREG_M0" {
                    parts.push("m0".into());
                    continue;
                }
                let w = dw(f);
                if matches!(
                    t,
                    "OPR_SREG"
                        | "OPR_SREG_NOVCC"
                        | "OPR_SDST"
                        | "OPR_SSRC"
                        | "OPR_SSRC_NOLIT"
                        | "OPR_SSRC_LANESEL"
                ) || (f == "sdst")
                {
                    let align = if w > 2 { 4 } else { w };
                    s_next = s_next.div_ceil(align) * align;
                    parts.push(reg_str('s', s_next, w));
                    s_next += w;
                } else if t.contains("ACCVGPR") && !t.contains("VGPR_OR") {
                    v_next = v_next.div_ceil(2) * 2;
                    parts.push(reg_str('a', v_next, w));
                    v_next += w.max(2);
                } else {
                    if w > 1 {
                        v_next = v_next.div_ceil(2) * 2;
                    }
                    parts.push(reg_str('v', v_next, w));
                    v_next += w.max(2);
                }
            }
            if parts.is_empty() {
                print_m
            } else {
                format!("{print_m} {}", parts.join(", "))
            }
        }
        "VOP3P_MFMA" => {
            let mut parts = Vec::new();
            let mut v_next = 0u32;
            for f in ["vdst", "src0", "src1", "src2"] {
                let w = dw(f);
                v_next = v_next.div_ceil(2) * 2;
                let file = if f == "vdst" || (f == "src2" && !m.starts_with("v_smfmac_")) {
                    'a'
                } else {
                    'v'
                };
                parts.push(reg_str(file, v_next, w));
                v_next += w.max(2);
            }
            format!("{m} {}", parts.join(", "))
        }
        "VOP3PX2" => {
            let wd = dw("vdst");
            format!(
                "{m} {}, v[0:7], v[8:15], {}, v16, v17",
                reg_str('a', 0, wd),
                reg_str('a', 0, wd)
            )
        }
        "DS" => {
            let mut parts = Vec::new();
            let mut v_next = 0u32;
            for f in ["vdst", "addr", "data0", "data1"] {
                if op_map.contains_key(f) {
                    let w = dw(f);
                    v_next = v_next.div_ceil(2) * 2;
                    parts.push(reg_str('v', v_next, w));
                    v_next += w.max(2);
                }
            }
            if parts.is_empty() {
                m.into()
            } else {
                format!("{m} {}", parts.join(", "))
            }
        }
        "FLAT" => {
            let hd = op_map.contains_key("vdst");
            let hdata = op_map.contains_key("data");
            let ha = op_map.contains_key("addr");
            match (hd, ha, hdata) {
                (false, false, false) => m.into(),
                (true, true, false) => format!("{m} {}, v[0:1]", reg_str('v', 4, dw("vdst"))),
                (false, true, true) => format!("{m} v[0:1], {}", reg_str('v', 4, dw("data"))),
                (true, true, true) => format!(
                    "{m} {}, v[0:1], {} sc0",
                    reg_str('v', 4, dw("vdst")),
                    reg_str('v', 8, dw("data"))
                ),
                _ => unreachable!("{m}"),
            }
        }
        "GLOBAL" | "SCRATCH" => {
            let hd = op_map.contains_key("vdst");
            let hdata = op_map.contains_key("data");
            let ha = op_map.contains_key("addr");
            let sref = if cls == "GLOBAL" { "s[0:1]" } else { "off" };
            if m.contains("_load_lds_") {
                return format!("{m} v0, {sref}");
            }
            match (hd, ha, hdata) {
                (false, false, false) => m.into(),
                (false, true, false) => format!("{m} v0, {sref}"),
                (true, true, false) => format!("{m} {}, v0, {sref}", reg_str('v', 4, dw("vdst"))),
                (false, true, true) => format!("{m} v0, {}, {sref}", reg_str('v', 4, dw("data"))),
                (true, true, true) => format!(
                    "{m} {}, v0, {}, {sref} sc0",
                    reg_str('v', 4, dw("vdst")),
                    reg_str('v', 8, dw("data"))
                ),
                _ => unreachable!("{m}"),
            }
        }
        "MUBUF" => {
            if op_map.is_empty() {
                m.into()
            } else {
                format!("{m} {}, v0, s[0:3], 0 offen", reg_str('v', 4, dw("vdata")))
            }
        }
        other => panic!("unexpected class {other}"),
    }
}

#[test]
fn branches_and_vop3px2_offsets_assemble_decode_and_reencode() {
    let t = thin_targets::get(ARCH).unwrap();
    let items = vec![
        CodeItem::Label {
            name: ".Ltop".into(),
            line: 1,
        },
        CodeItem::Ins {
            text: "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], v16, v17"
                .into(),
            comment: String::new(),
            line: 2,
        },
        CodeItem::Ins {
            text: "s_sub_u32 s0, s0, 1".into(),
            comment: String::new(),
            line: 3,
        },
        CodeItem::Ins {
            text: "s_cbranch_scc1 .Ltop".into(),
            comment: String::new(),
            line: 4,
        },
        CodeItem::Ins {
            text: "s_endpgm".into(),
            comment: String::new(),
            line: 5,
        },
    ];
    let bytes = assemble(&items, t.hooks()).expect("assemble loop with 16-byte VOP3PX2");
    assert_eq!(bytes.len(), 16 + 4 + 4 + 4);
    let decoded = thin_targets::decode(ARCH, &bytes).expect("decode loop");
    assert_eq!(decoded.len(), 4);
    assert_eq!(decoded[0].size, 16);
    assert_eq!(decoded[1].offset, 16);
    assert_eq!(decoded[2].offset, 20);
    assert_eq!(decoded[2].branch_target(), Some(0));
    let reencoded = thin_targets::encode(ARCH, &decoded).expect("reencode loop");
    assert_eq!(reencoded, bytes);
}

#[test]
fn cdna4_negative_refusals_enforce_isa_and_encoding_constraints() {
    let t = thin_targets::get(ARCH).unwrap();
    let bad_lines = [
        // Removed CDNA 3 instructions
        "ds_gws_barrier v0 gds",
        "v_mfma_f32_16x16x8_xf32 a[0:3], v[0:1], v[2:3], a[0:3]",
        "v_mfma_f32_32x32x4_xf32 a[0:15], v[0:1], v[2:3], a[0:15]",
        // VOP3PX2 refusals
        "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], v16, v17 abid:1",
        "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], s0, v17",
        "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], 0, v17",
        "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], a0, v17",
        "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], v16, v17 op_sel:[0,0,2]",
        "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], v16, v17 op_sel_hi:[0,0]",
        // F8F6F4 tuple size mismatches, abid refusal & odd alignment
        "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3] abid:1",
        "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3] cbsz:2",
        "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3] blgp:4",
        "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[1:6], v[8:15], a[0:3] cbsz:2",
        "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], v16, v17 cbsz:4",
        // bitop3 / permlane_swap / scalef32 modifier refusals
        "v_bitop3_b32 v0, -v1, v2, v3",
        "v_bitop3_b32 v0, v1, v2, v3 clamp",
        "v_bitop3_b32 v0, v1, v2, v3 mul:2",
        "v_bitop3_b32 v0, v1, v2, v3 bitop3:256",
        "v_permlane16_swap_b32_e64 v0, v1 clamp",
        "v_permlane16_swap_b32_e64 v0, v1 bound_ctrl:2",
        "v_permlane16_swap_b32_e64 v0, v1 fi:2",
        "v_cvt_scalef32_pk_fp8_f32 v0, v1, v2, v3 clamp",
        "v_cvt_scalef32_pk_fp8_f32 v0, v1, v2, v3 mul:2",
        "v_cvt_scalef32_2xpk16_fp6_f32 v[0:5], -v[6:21], v[22:37], v38",
        // A 32-bit literal a 64-bit operand would read as another value: zero-extended
        // for an unsigned or binary one, sign-extended for a signed one (6.2.1.1)
        "s_and_b64 s[0:1], s[2:3], -256",
        "s_mov_b64 s[0:1], -17",
        "s_ashr_i64 s[0:1], 0x80000000, 1",
        // MUBUF lds still rejects dwordx2
        "buffer_load_dwordx2 v0, s[8:11], 0 offen lds",
        // ds_read_b96 (non-tr) still requires even VGPR alignment
        "ds_read_b96 v[1:3], v4",
    ];
    for line in bad_lines {
        assert!(
            t.hooks().encode(line).is_err(),
            "expected `{line}` to be rejected on gfx950"
        );
    }

    // Decoder refusals on VOP3PX2: truncated <16 bytes, abid != 1
    let Encoded::Bytes(valid) = t
        .hooks()
        .encode("v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3], v16, v17")
        .unwrap()
    else {
        unreachable!()
    };
    assert_eq!(valid.len(), 16);
    assert_eq!(
        thin_targets::decode(ARCH, &valid[..12]).unwrap_err().why,
        thin_targets::decode::Why::Truncated
    );
    let mut bad_abid = valid.clone();
    bad_abid[9] &= !0x78; // clear abid [78:75] from 1 to 0
    assert_eq!(
        thin_targets::decode(ARCH, &bad_abid).unwrap_err().why,
        thin_targets::decode::Why::Field
    );
}

#[test]
fn cdna4_descriptor_and_160kb_lds_match_llvm_mc_and_elf_0x54f() {
    let t = thin_targets::get(ARCH).unwrap();
    for (vgpr, agpr, lds) in [(8, 0, 0), (32, 32, 65_536), (64, 128, 163_840)] {
        let footer = Footer {
            name: "kern950".into(),
            target_name: ARCH.into(),
            lds,
            kernarg: 32,
            vgpr,
            agpr,
            sgpr: 24,
            wgsize: 256,
            wgy: 1,
            preload: 0,
            ends: true,
        };
        let asm = format!(
            "\t.amdgcn_target \"amdgcn-amd-amdhsa--gfx950\"\n\
             \t.text\n\
             \t.globl kern950\n\
             \t.p2align 8\n\
             \t.type kern950,@function\n\
             kern950:\n\
             \ts_endpgm\n\
             {}",
            t.hooks().footer(&footer).unwrap()
        );
        let parsed = read_s(&asm, true).expect("read_s");
        let desc = descriptor(&parsed, t).expect("descriptor");
        require("llvm-mc");
        let tmp = std::env::temp_dir().join(format!(
            "thin_gfx950_desc_{}_{}_{}.s",
            std::process::id(),
            vgpr,
            lds
        ));
        let obj = tmp.with_extension("o");
        let rod = tmp.with_extension("rodata");
        std::fs::write(&tmp, &asm).unwrap();
        assert!(Command::new("llvm-mc")
            .args(["-filetype=obj", "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx950"])
            .arg(&tmp)
            .arg("-o")
            .arg(&obj)
            .status()
            .unwrap()
            .success());
        let elf_bytes = std::fs::read(&obj).unwrap();
        // ELF64 header e_flags is at bytes [48..52] little-endian (`0x54F`).
        let e_flags = u32::from_le_bytes(elf_bytes[48..52].try_into().unwrap());
        assert_eq!(e_flags, t.hooks().e_flags());
        assert!(Command::new("llvm-objcopy")
            .arg("--dump-section")
            .arg(format!(".rodata={}", rod.display()))
            .arg(&obj)
            .status()
            .unwrap()
            .success());
        let mut mc_desc = std::fs::read(&rod).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&obj);
        let _ = std::fs::remove_file(&rod);
        mc_desc[16..24].fill(0);
        let mut ours = desc.to_vec();
        ours[16..24].fill(0);
        assert_eq!(ours, mc_desc, "descriptor mismatch for lds={lds}");
    }
}

#[test]
fn cdna4_lds_banks_hook_models_64_banks() {
    let t = thin_targets::get(ARCH).unwrap();
    let h = t.hooks();
    assert!(h.lds_banks(true, 0).is_none());
    assert!(h.lds_banks(true, 32).is_none());

    for &b in &[1u32, 2, 4] {
        for read in [false, true] {
            let (banks, phase) = h.lds_banks(read, b).unwrap();
            assert_eq!(banks, 64);
            assert_eq!(phase, vec![0; 64]);
        }
    }
    for read in [false, true] {
        let (banks, phase) = h.lds_banks(read, 8).unwrap();
        assert_eq!(banks, 64);
        assert!(phase[..32].iter().all(|&p| p == 0));
        assert!(phase[32..].iter().all(|&p| p == 1));
    }
    for &b in &[12u32, 16] {
        for read in [false, true] {
            let (banks, phase) = h.lds_banks(read, b).unwrap();
            assert_eq!(banks, 64);
            for q in 0..4usize {
                assert!(phase[q * 16..(q + 1) * 16].iter().all(|&p| p == q as u32));
            }
        }
    }
}

/// Runs `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx950 -x mir -run-pass=post-RA-hazard-rec`
/// on a list of independent `(prev_mir, cur_mir)` pairs separated by `S_NOP 15 ; S_NOP 15`
/// barriers and returns the total wait states (`sum(imm + 1)`) inserted between each pair.
fn llc_mir_pair_wait_states(pairs: &[(&str, &str)]) -> Vec<u32> {
    let mut body = String::from("---\nname: cdna4_hazards\nbody: |\n  bb.0:\n");
    for (idx, (prev, cur)) in pairs.iter().enumerate() {
        if idx > 0 {
            body.push_str("    S_NOP 15\n    S_NOP 15\n");
        }
        body.push_str("    ");
        body.push_str(prev);
        body.push('\n');
        body.push_str("    ");
        body.push_str(cur);
        body.push('\n');
    }
    body.push_str("    S_ENDPGM 0\n...\n");

    let mut child = Command::new("llc")
        .args([
            "-mtriple=amdgcn-amd-amdhsa",
            "-mcpu=gfx950",
            "-x",
            "mir",
            "-run-pass=post-RA-hazard-rec",
            "-o",
            "-",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llc");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(body.as_bytes())
        .expect("write mir");
    let out = child.wait_with_output().expect("wait llc");
    assert!(
        out.status.success(),
        "llc MIR hazard pass failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8");
    let mut in_bb = false;
    let mut insns: Vec<String> = Vec::new();
    for raw in stdout.lines() {
        let line = raw.trim();
        if line == "bb.0:" {
            in_bb = true;
            continue;
        }
        if in_bb {
            if line == "..." || line.starts_with("S_ENDPGM") {
                break;
            }
            if !line.is_empty() {
                insns.push(line.to_owned());
            }
        }
    }
    // Walk pairs separated by our two `S_NOP 15` barrier instructions:
    let mut cursor = 0usize;
    let mut waits = Vec::with_capacity(pairs.len());
    for idx in 0..pairs.len() {
        if idx > 0 {
            assert_eq!(insns[cursor], "S_NOP 15", "barrier 0 before pair {idx}");
            assert_eq!(insns[cursor + 1], "S_NOP 15", "barrier 1 before pair {idx}");
            cursor += 2;
        }
        // `insns[cursor]` is `prev` (possibly prefixed with `early-clobber ` by MIR printer).
        cursor += 1;
        let mut total = 0u32;
        while let Some(imm) = insns[cursor].strip_prefix("S_NOP ") {
            total += imm.trim().parse::<u32>().expect("s_nop imm") + 1;
            cursor += 1;
        }
        // `insns[cursor]` is `cur`.
        cursor += 1;
        waits.push(total);
    }
    waits
}

#[test]
fn cdna4_hazard_rules_match_llvm_gfx950_wait_states() {
    let t950 = thin_targets::get(ARCH).unwrap();
    let m950 = thin_targets::hazards(ARCH).unwrap();
    let t942 = thin_targets::get("gfx942").unwrap();
    let m942 = thin_targets::hazards("gfx942").unwrap();

    let states_of = |t, m, lines: &[&str]| -> Vec<u32> {
        let snap =
            thin_test_support::asm::snapshot(t, thin_test_support::asm::read(t, lines).unwrap());
        thin_passes::hazards::needs(&snap, m)
            .into_iter()
            .map(|n| n.states)
            .collect()
    };

    // 1. XDL +1 wait state on gfx950 when `NumPasses != 2` (5, 8, 12, 20 vs gfx942's 5, 7, 11, 19),
    //    doubled-K dense/sparse MFMA, `f8f6f4` dynamic `cbsz`/`blgp` pass counts, MX-scaled `VOP3PX2`,
    //    and `DMFMA 16x16` (`19` on VALU/SrcAB, `17` on non-XDL OverlappedSrcC, `18` on VMEM/DS).
    let raw_cases: &[(&str, &str, u32)] = &[
        // 2-pass XDL stays 5:
        (
            "v_mfma_f32_4x4x4_16b_f16 a[0:3], v[2:3], v[4:5], a[0:3]",
            "v_accvgpr_read_b32 v6, a0",
            5,
        ),
        // 4-pass XDL -> 8 (both legacy `16x16x16` and new doubled-K `16x16x32` / `i8_16x16x64`):
        (
            "v_mfma_f32_16x16x16_f16 a[0:3], v[2:3], v[4:5], a[0:3]",
            "v_accvgpr_read_b32 v6, a0",
            8,
        ),
        (
            "v_mfma_f32_16x16x32_bf16 a[0:3], v[2:3], v[6:9], a[0:3]",
            "v_accvgpr_read_b32 v10, a0",
            8,
        ),
        (
            "v_mfma_i32_16x16x64_i8 a[0:3], v[2:5], v[6:9], a[0:3]",
            "global_store_dword v0, a0, s[0:1]",
            8,
        ),
        // 8-pass XDL -> 12 (`32x32x16_bf16` and `v_smfmac_f32_32x32x64_fp8_fp8`):
        (
            "v_mfma_f32_32x32x16_bf16 a[0:15], v[2:5], v[6:9], a[0:15]",
            "v_accvgpr_read_b32 v10, a0",
            12,
        ),
        (
            "v_smfmac_f32_32x32x64_fp8_fp8 a[0:15], v[2:5], v[6:13], v14",
            "v_accvgpr_read_b32 v15, a0",
            12,
        ),
        // 16-pass XDL -> 20 (`32x32x4_2b_f16`):
        (
            "v_mfma_f32_32x32x4_2b_f16 a[0:31], v[2:3], v[4:5], a[0:31]",
            "v_accvgpr_read_b32 v6, a0",
            20,
        ),
        // `f8f6f4` & `v_mfma_scale_*` pass count selected by `PredIsF8_MFMA_SCALE`:
        // - Either A or B is FP8/BF8 (`cbsz <= 1 || blgp <= 1`): 8 / 16 passes -> 12 / 20 states.
        // - Both A and B are FP6/BF6/FP4 (`cbsz >= 2 && blgp >= 2`): 4 / 8 passes -> 8 / 12 states.
        (
            "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3] cbsz:0 blgp:0",
            "v_accvgpr_read_b32 v16, a0",
            12,
        ),
        (
            "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:11], a[0:3] cbsz:1 blgp:4",
            "v_accvgpr_read_b32 v16, a0",
            12,
        ),
        (
            "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:5], v[8:13], a[0:3] cbsz:2 blgp:3",
            "v_accvgpr_read_b32 v16, a0",
            8,
        ),
        (
            "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:3], v[4:7], a[0:3], v8, v9 cbsz:4 blgp:4",
            "v_accvgpr_read_b32 v16, a0",
            8,
        ),
        (
            "v_mfma_scale_f32_32x32x64_f8f6f4 a[0:15], v[0:7], v[8:15], a[0:15], v18, v19 cbsz:0 blgp:4",
            "v_accvgpr_read_b32 v16, a0",
            20,
        ),
        (
            "v_mfma_scale_f32_32x32x64_f8f6f4 a[0:15], v[0:3], v[4:7], a[0:15], v18, v19 cbsz:4 blgp:4",
            "v_accvgpr_read_b32 v16, a0",
            12,
        ),
        // VALU / Matrix -> `v_mfma_scale_*` VGPR scale sources (`ops[4]`, `ops[5]`):
        (
            "v_mov_b32 v8, 0x7f7f7f7f",
            "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:3], v[4:7], a[0:3], v8, v9 cbsz:4 blgp:4",
            2,
        ),
        (
            "v_mov_b32 v9, 0x7f7f7f7f",
            "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:3], v[4:7], a[0:3], v8, v9 cbsz:4 blgp:4",
            2,
        ),
        (
            "v_mfma_f32_16x16x32_bf16 v[16:19], v[0:3], v[4:7], v[16:19]",
            "v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:3], v[4:7], a[0:3], v16, v17 cbsz:4 blgp:4",
            8,
        ),
        // DGEMM `16x16x4_f64`: 19 on VALU RAW/WAW & Matrix SrcAB, 18 on VMEM, 17 on non-XDL SrcC, 0 on XDL SrcC:
        (
            "v_mfma_f64_16x16x4_f64 a[0:7], v[2:3], v[4:5], a[0:7]",
            "v_accvgpr_read_b32 v6, a0",
            19,
        ),
        (
            "v_mfma_f64_16x16x4_f64 a[0:7], v[2:3], v[4:5], a[0:7]",
            "v_mfma_f32_16x16x32_bf16 a[8:11], a[0:3], v[4:7], a[8:11]",
            19,
        ),
        (
            "v_mfma_f64_16x16x4_f64 a[0:7], v[2:3], v[4:5], a[0:7]",
            "global_store_dwordx4 v0, a[0:3], s[0:1]",
            18,
        ),
        (
            "v_mfma_f64_16x16x4_f64 a[0:7], v[2:3], v[4:5], a[0:7]",
            "v_mfma_f32_16x16x4_f32 a[0:3], v2, v3, a[0:3]",
            17,
        ),
        (
            "v_mfma_f64_16x16x4_f64 a[0:7], v[2:3], v[4:5], a[0:7]",
            "v_mfma_f32_16x16x32_bf16 a[0:3], v[2:5], v[6:9], a[0:3]",
            0,
        ),
        // Overlapped / cross-opcode XDL SrcC:
        // - 2-pass XDL -> XDL is 4 on gfx950 (vs 3 on gfx942); 2-pass XDL -> SMFMA stays 3!
        // - 4/8/16-pass XDL -> XDL/SMFMA/DGEMM is 6 / 10 / 18!
        (
            "v_mfma_f32_4x4x4_16b_f16 a[0:3], v[2:3], v[4:5], a[0:3]",
            "v_mfma_f32_4x4x4_16b_bf16 a[0:3], v[6:7], v[8:9], a[0:3]",
            4,
        ),
        (
            "v_mfma_f32_4x4x4_16b_f16 a[0:3], v[2:3], v[4:5], a[0:3]",
            "v_mfma_f32_16x16x4_f32 a[0:3], v6, v7, a[0:3]",
            3,
        ),
        (
            "v_mfma_f32_16x16x32_f16 a[0:3], v[2:5], v[6:9], a[0:3]",
            "v_mfma_f32_16x16x32_bf16 a[0:3], v[10:13], v[14:17], a[0:3]",
            6,
        ),
        // Same-op `f8f6f4` full SrcC: 0 states when pass count matches, 10 when 8-pass -> 4-pass:
        (
            "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3] cbsz:0 blgp:0",
            "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3] cbsz:1 blgp:1",
            0,
        ),
        (
            "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3] cbsz:0 blgp:0",
            "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:3], v[4:7], a[0:3] cbsz:4 blgp:4",
            10,
        ),
        // Late `SrcC` WAR on `f8f6f4` tracks dynamic pass count (`8 - 1 = 7` vs `4 - 1 = 3`):
        (
            "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[4:7] cbsz:0 blgp:4",
            "v_accvgpr_write_b32 a4, v0",
            7,
        ),
        (
            "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:3], v[4:7], a[4:7] cbsz:4 blgp:4",
            "v_accvgpr_write_b32 a4, v0",
            3,
        ),
        // CDNA 4 PERMLANE hazards (`VALU -> PERMLANE` = 2, `V_CMPX -> PERMLANE` = 4):
        ("v_mov_b32 v2, 1", "v_permlane16_swap_b32 v2, v3", 2),
        ("v_mov_b32 v3, 1", "v_permlane32_swap_b32 v2, v3", 2),
        ("v_mov_b32 v2, 1", "v_permlane16_swap_b32_e64 v2, v3", 2),
        (
            "v_cmpx_eq_u32 vcc, v0, v1",
            "v_permlane16_swap_b32 v2, v3",
            4,
        ),
        (
            "v_cmpx_eq_u32 vcc, v0, v1",
            "v_permlane32_swap_b32_e64 v2, v3",
            4,
        ),
        // `v_cvt_scalef32_sr_pk_fp4_*` (`HasFP4DstByteSel`) requires 1 state even for `op_sel:[0,0,0,0]`:
        (
            "v_cvt_scalef32_sr_pk_fp4_f32 v4, v[0:1], v2, s0 op_sel:[0,0,0,0]",
            "v_add_u32 v5, v4, 1",
            1,
        ),
        // `v_cvt_sr_fp8_f32` requires 0 on byte 0 and 1 on non-zero byte select:
        (
            "v_cvt_sr_fp8_f32 v4, v0, v1 op_sel:[0,0,0,0]",
            "v_add_u32 v5, v4, 1",
            0,
        ),
        (
            "v_cvt_sr_fp8_f32 v4, v0, v1 op_sel:[0,0,1,0]",
            "v_add_u32 v5, v4, 1",
            1,
        ),
        // Legacy transcendentals (`Table 12`) and wide LDS DMA `M0` hazard:
        ("v_exp_legacy_f32 v4, v0", "v_add_f32 v5, v4, 1.0", 1),
        ("v_log_legacy_f32 v4, v0", "v_add_f32 v5, v4, 1.0", 1),
        (
            "s_mov_b32 m0, 0",
            "global_load_lds_dwordx4 v0, s[0:1]",
            1,
        ),
    ];

    for &(prod, cons, expected) in raw_cases {
        assert_eq!(
            states_of(t950, m950, &[prod, cons]),
            [0, expected],
            "gfx950 {prod} -> {cons}"
        );
    }

    // Verify gfx942 (CDNA 3) was NOT altered by CDNA 4 rules:
    assert_eq!(
        states_of(
            t942,
            m942,
            &[
                "v_mfma_f32_16x16x16_f16 a[0:3], v[2:3], v[4:5], a[0:3]",
                "v_accvgpr_read_b32 v6, a0",
            ],
        ),
        [0, 7]
    );
    assert_eq!(
        states_of(
            t942,
            m942,
            &[
                "v_mfma_f64_16x16x4_f64 a[0:7], v[2:3], v[4:5], a[0:7]",
                "v_accvgpr_read_b32 v6, a0",
            ],
        ),
        [0, 11]
    );
    assert_eq!(
        states_of(
            t942,
            m942,
            &[
                "v_mfma_f32_4x4x4_16b_f16 a[0:3], v[2:3], v[4:5], a[0:3]",
                "v_mfma_f32_4x4x4_16b_bf16 a[0:3], v[6:7], v[8:9], a[0:3]",
            ],
        ),
        [0, 3]
    );

    // 2. Verify `apply` chunks 20 wait states into `s_nop 15` + `s_nop 3` (`16 + 4 = 20`) and clears cleanly.
    let snap20 = thin_test_support::asm::snapshot(
        t950,
        thin_test_support::asm::read(
            t950,
            &[
                "v_mfma_f32_32x32x64_f8f6f4 a[0:15], v[0:7], v[8:15], a[0:15] cbsz:0 blgp:0",
                "v_accvgpr_read_b32 v16, a0",
                "s_endpgm",
            ],
        )
        .unwrap(),
    );
    let placed: Vec<_> =
        thin_passes::hazards::apply(&snap20, &thin_passes::hazards::needs(&snap20, m950))
            .into_iter()
            .map(|p| p.0)
            .collect();
    let spelled: Vec<_> = placed
        .iter()
        .map(|i| thin_test_support::asm::spell(&snap20, i))
        .collect();
    assert_eq!(
        spelled,
        [
            "v_mfma_f32_32x32x64_f8f6f4 a[0:15], v[0:7], v[8:15], a[0:15] cbsz:0 blgp:0",
            "s_nop 15",
            "s_nop 3",
            "v_accvgpr_read_b32 v16, a0",
            "s_endpgm",
        ]
    );
    let placed_snap = thin_test_support::asm::snapshot(t950, placed);
    assert!(thin_passes::hazards::clear(&placed_snap, m950).is_ok());

    // 3. Direct oracle comparison against LLVM 22 `llc -mcpu=gfx950 -x mir -run-pass=post-RA-hazard-rec`.
    require("llc");
    let mir_oracle_cases: &[(&str, &str, &str, &str)] = &[
            (
                "v_mfma_f32_4x4x4_16b_f16 a[0:3], v[0:1], v[2:3], a[0:3]",
                "v_accvgpr_read_b32 v8, a0",
                "$agpr0_agpr1_agpr2_agpr3 = V_MFMA_F32_4X4X4F16_e64 $vgpr0_vgpr1, $vgpr2_vgpr3, $agpr0_agpr1_agpr2_agpr3, 0, 0, 0, implicit $mode, implicit $exec",
                "$vgpr8 = V_ACCVGPR_READ_B32_e64 $agpr0, implicit $exec",
            ),
            (
                "v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]",
                "v_accvgpr_read_b32 v8, a0",
                "$agpr0_agpr1_agpr2_agpr3 = V_MFMA_F32_16X16X32_BF16_e64 $vgpr0_vgpr1_vgpr2_vgpr3, $vgpr4_vgpr5_vgpr6_vgpr7, $agpr0_agpr1_agpr2_agpr3, 0, 0, 0, implicit $mode, implicit $exec",
                "$vgpr8 = V_ACCVGPR_READ_B32_e64 $agpr0, implicit $exec",
            ),
            (
                "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:7], v[8:15], a[0:3] cbsz:0 blgp:0",
                "v_accvgpr_read_b32 v16, a0",
                "$agpr0_agpr1_agpr2_agpr3 = V_MFMA_F32_16X16X128_F8F6F4_f8_f8_e64 $vgpr0_vgpr1_vgpr2_vgpr3_vgpr4_vgpr5_vgpr6_vgpr7, $vgpr8_vgpr9_vgpr10_vgpr11_vgpr12_vgpr13_vgpr14_vgpr15, $agpr0_agpr1_agpr2_agpr3, 0, 0, implicit $mode, implicit $exec",
                "$vgpr16 = V_ACCVGPR_READ_B32_e64 $agpr0, implicit $exec",
            ),
            (
                "v_mfma_f32_16x16x128_f8f6f4 a[0:3], v[0:3], v[4:7], a[0:3] cbsz:4 blgp:4",
                "v_accvgpr_read_b32 v16, a0",
                "$agpr0_agpr1_agpr2_agpr3 = V_MFMA_F32_16X16X128_F8F6F4_f4_f4_e64 $vgpr0_vgpr1_vgpr2_vgpr3, $vgpr4_vgpr5_vgpr6_vgpr7, $agpr0_agpr1_agpr2_agpr3, 4, 4, implicit $mode, implicit $exec",
                "$vgpr16 = V_ACCVGPR_READ_B32_e64 $agpr0, implicit $exec",
            ),
            (
                "v_mfma_f32_32x32x64_f8f6f4 a[0:15], v[0:7], v[8:15], a[0:15] cbsz:0 blgp:0",
                "v_accvgpr_read_b32 v16, a0",
                "early-clobber $agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7_agpr8_agpr9_agpr10_agpr11_agpr12_agpr13_agpr14_agpr15 = V_MFMA_F32_32X32X64_F8F6F4_f8_f8_e64 $vgpr0_vgpr1_vgpr2_vgpr3_vgpr4_vgpr5_vgpr6_vgpr7, $vgpr8_vgpr9_vgpr10_vgpr11_vgpr12_vgpr13_vgpr14_vgpr15, $agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7_agpr8_agpr9_agpr10_agpr11_agpr12_agpr13_agpr14_agpr15, 0, 0, implicit $mode, implicit $exec",
                "$vgpr16 = V_ACCVGPR_READ_B32_e64 $agpr0, implicit $exec",
            ),
            (
                "v_mfma_f32_32x32x64_f8f6f4 a[0:15], v[0:3], v[4:7], a[0:15] cbsz:4 blgp:4",
                "v_accvgpr_read_b32 v16, a0",
                "early-clobber $agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7_agpr8_agpr9_agpr10_agpr11_agpr12_agpr13_agpr14_agpr15 = V_MFMA_F32_32X32X64_F8F6F4_f4_f4_e64 $vgpr0_vgpr1_vgpr2_vgpr3, $vgpr4_vgpr5_vgpr6_vgpr7, $agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7_agpr8_agpr9_agpr10_agpr11_agpr12_agpr13_agpr14_agpr15, 4, 4, implicit $mode, implicit $exec",
                "$vgpr16 = V_ACCVGPR_READ_B32_e64 $agpr0, implicit $exec",
            ),
            (
                "v_mfma_f64_16x16x4_f64 a[0:7], v[0:1], v[2:3], a[0:7]",
                "v_accvgpr_read_b32 v16, a0",
                "early-clobber $agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7 = V_MFMA_F64_16X16X4F64_e64 $vgpr0_vgpr1, $vgpr2_vgpr3, $agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7, 0, 0, 0, implicit $mode, implicit $exec",
                "$vgpr16 = V_ACCVGPR_READ_B32_e64 $agpr0, implicit $exec",
            ),
            (
                "v_mfma_f64_16x16x4_f64 a[0:7], v[0:1], v[2:3], a[0:7]",
                "v_mfma_f32_16x16x4_f32 a[0:3], v0, v1, a[0:3]",
                "early-clobber $agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7 = V_MFMA_F64_16X16X4F64_e64 $vgpr0_vgpr1, $vgpr2_vgpr3, $agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7, 0, 0, 0, implicit $mode, implicit $exec",
                "$agpr0_agpr1_agpr2_agpr3 = V_MFMA_F32_16X16X4F32_e64 $vgpr0, $vgpr1, $agpr0_agpr1_agpr2_agpr3, 0, 0, 0, implicit $mode, implicit $exec",
            ),
            (
                "v_mfma_f32_32x32x16_bf16 a[0:15], v[0:3], v[4:7], a[0:15]",
                "v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]",
                "$agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7_agpr8_agpr9_agpr10_agpr11_agpr12_agpr13_agpr14_agpr15 = V_MFMA_F32_32X32X16_BF16_e64 $vgpr0_vgpr1_vgpr2_vgpr3, $vgpr4_vgpr5_vgpr6_vgpr7, $agpr0_agpr1_agpr2_agpr3_agpr4_agpr5_agpr6_agpr7_agpr8_agpr9_agpr10_agpr11_agpr12_agpr13_agpr14_agpr15, 0, 0, 0, implicit $mode, implicit $exec",
                "$agpr0_agpr1_agpr2_agpr3 = V_MFMA_F32_16X16X32_BF16_e64 $vgpr0_vgpr1_vgpr2_vgpr3, $vgpr4_vgpr5_vgpr6_vgpr7, $agpr0_agpr1_agpr2_agpr3, 0, 0, 0, implicit $mode, implicit $exec",
            ),
            (
                "v_mov_b32 v12, 1",
                "v_permlane16_swap_b32 v12, v13",
                "$vgpr12 = V_MOV_B32_e32 1, implicit $exec",
                "$vgpr12, $vgpr13 = V_PERMLANE16_SWAP_B32_e32 $vgpr12(tied-def 0), $vgpr13(tied-def 1), implicit $exec",
            ),
            (
                "v_cmpx_eq_u32 vcc, v0, v1",
                "v_permlane32_swap_b32 v14, v15",
                "V_CMPX_EQ_U32_nosdst_e32 $vgpr0, $vgpr1, implicit-def $exec, implicit $exec",
                "$vgpr14, $vgpr15 = V_PERMLANE32_SWAP_B32_e32 $vgpr14(tied-def 0), $vgpr15(tied-def 1), implicit $exec",
            ),
            (
                "v_cvt_scalef32_sr_pk_fp4_f32 v16, v[0:1], v2, s0 op_sel:[0,0,0,0]",
                "v_add_u32 v17, 1, v16",
                "early-clobber $vgpr16 = V_CVT_SCALEF32_SR_PK_FP4_F32_e64 0, $vgpr0_vgpr1, 0, $vgpr2, 0, $sgpr0, $vgpr16, 0, implicit $mode, implicit $exec",
                "$vgpr17 = V_ADD_U32_e32 1, $vgpr16, implicit $exec",
            ),
        ];

    let mir_pairs: Vec<(&str, &str)> = mir_oracle_cases
        .iter()
        .map(|&(_, _, pm, cm)| (pm, cm))
        .collect();
    let llc_waits = llc_mir_pair_wait_states(&mir_pairs);
    for (i, &(pa, ca, _, _)) in mir_oracle_cases.iter().enumerate() {
        let ours = states_of(t950, m950, &[pa, ca])[1];
        assert_eq!(
            ours, llc_waits[i],
            "LLVM GCNHazardRecognizer mismatch on `{pa}` -> `{ca}`: thin={ours}, llc={}",
            llc_waits[i]
        );
    }
}

/// The wait states of each line on gfx950 by `model`.
fn states950(model: &dyn thin_passes::hazards::HazardModel, lines: &[&str]) -> Vec<u32> {
    let t = thin_targets::get(ARCH).unwrap();
    let snap = thin_test_support::asm::snapshot(t, thin_test_support::asm::read(t, lines).unwrap());
    thin_passes::hazards::needs(&snap, model)
        .into_iter()
        .map(|n| n.states)
        .collect()
}

/// The stream thin's placement makes of `lines` on `target` (its own,
/// conservative model).
pub fn placed(target: &str, lines: &[&str]) -> Vec<String> {
    let t = thin_targets::get(target).unwrap();
    let m = thin_targets::hazards(target).unwrap();
    let s = thin_test_support::asm::snapshot(t, thin_test_support::asm::read(t, lines).unwrap());
    thin_passes::hazards::apply(&s, &thin_passes::hazards::needs(&s, m))
        .into_iter()
        .map(|p| thin_test_support::asm::spell(&s, &p.0))
        .collect()
}

const DOT_C: [&str; 2] = [
    "v_dot2c_f32_bf16 v2, v14, v14",
    "v_dot2c_f32_bf16 v2, v13, v13",
];
const DS_STORE: [&str; 2] = ["ds_write_b128 v2, v[4:7]", "v_and_b32 v6, 15, v0"];

#[test]
fn thin_places_conservatively_after_dot_c_and_wide_ds_stores() {
    // Pinned: thin's own code keeps these waits until hardware evidence
    // (docs/dev/hazard-rules.md); gfx942 and gfx950 alike.
    for target in ["gfx942", ARCH] {
        let dot: Vec<String> = DOT_C.iter().map(|l| l.replace("bf16", "f16")).collect();
        let dot: Vec<&str> = dot.iter().map(String::as_str).collect();
        assert_eq!(
            placed(target, &dot),
            [dot[0], "s_nop 2", dot[1]],
            "{target}"
        );
        assert_eq!(
            placed(target, &DS_STORE),
            [DS_STORE[0], "s_nop 1", DS_STORE[1]],
            "{target}"
        );
    }
    assert_eq!(placed(ARCH, &DOT_C), [DOT_C[0], "s_nop 2", DOT_C[1]]);
}

#[test]
fn the_foreign_code_checker_reads_dot_c_and_ds_stores_as_llvm_does() {
    let foreign = thin_targets::hazards_foreign(ARCH).unwrap();
    // `v_dot2c` accumulates into its destination: the same op reading it
    // as SrcC needs nothing (LLVM: the use is SrcC); as SrcA it does.
    assert_eq!(states950(foreign, &DOT_C), [0, 0]);
    assert_eq!(
        states950(
            foreign,
            &[
                "v_dot2c_f32_bf16 v2, v14, v14",
                "v_dot2c_f32_bf16 v3, v2, v13"
            ]
        ),
        [0, 3]
    );
    // CDNA 4 ISA Table 11 lists buffer and FLAT stores, not DS ones.
    assert_eq!(states950(foreign, &DS_STORE), [0, 0]);
    assert_eq!(
        states950(
            foreign,
            &[
                "global_store_dwordx4 v2, v[4:7], off",
                "v_and_b32 v6, 15, v0"
            ]
        )[1],
        2
    );
}

const WRITELANE: [&str; 2] = ["v_lshlrev_b32 v1, 2, v1", "v_writelane_b32 v1, 56, 7"];

#[test]
fn a_valu_write_then_v_writelane_of_it_waits_in_thin_code_only() {
    // CDNA Table 11 and LLVM (VALUWriteVGPRReadlaneRead) name v_readlane /
    // v_readfirstlane src0 only; thin's own code waits before v_writelane too.
    for target in ["gfx942", ARCH] {
        assert_eq!(
            placed(target, &WRITELANE),
            [WRITELANE[0], "s_nop 0", WRITELANE[1]],
            "{target}"
        );
        let foreign = thin_targets::hazards_foreign(target).unwrap();
        let t = thin_targets::get(target).unwrap();
        let snap = thin_test_support::asm::snapshot(
            t,
            thin_test_support::asm::read(t, &WRITELANE).unwrap(),
        );
        let states: Vec<u32> = thin_passes::hazards::needs(&snap, foreign)
            .into_iter()
            .map(|n| n.states)
            .collect();
        assert!(states.iter().all(|&s| s == 0), "{target}: {states:?}");
    }
    let foreign = thin_targets::hazards_foreign(ARCH).unwrap();
    assert_eq!(
        states950(
            foreign,
            &["v_lshlrev_b32 v1, 2, v1", "v_readlane_b32 s4, v1, 7"]
        ),
        [0, 1]
    );
}

const SMEM_AFTER_VALU_SGPR: [&str; 2] = [
    "v_readfirstlane_b32 s1, v251",
    "s_load_dword s42, s[0:1], 160",
];

#[test]
fn a_valu_sgpr_write_then_smem_read_of_it_waits_in_thin_code_only() {
    // CDNA Table 11 lists VMEM reads only; LLVM's SMRD hazard is SI's.
    for target in ["gfx942", ARCH] {
        assert_eq!(
            placed(target, &SMEM_AFTER_VALU_SGPR),
            [SMEM_AFTER_VALU_SGPR[0], "s_nop 4", SMEM_AFTER_VALU_SGPR[1]],
            "{target}"
        );
    }
    let foreign = thin_targets::hazards_foreign(ARCH).unwrap();
    assert_eq!(states950(foreign, &SMEM_AFTER_VALU_SGPR), [0, 0]);
    assert_eq!(
        states950(
            foreign,
            &[
                "v_readfirstlane_b32 s1, v251",
                "global_load_dword v0, v1, s[0:1]"
            ]
        ),
        [0, 5]
    );
}

/// `lines` encode to llvm-mc's bytes, and those decode and re-encode to them.
fn agree_with_llvm_mc(lines: &[&str]) {
    require("llvm-mc");
    let owned: Vec<String> = lines.iter().map(|l| (*l).to_owned()).collect();
    let mc = llvm_mc_bytes(&owned);
    let t = thin_targets::get(ARCH).unwrap();
    for (line, want) in lines.iter().zip(&mc) {
        let Ok(Encoded::Bytes(bytes)) = t.hooks().encode(line) else {
            panic!("{line}: {:?}", t.hooks().encode(line));
        };
        assert_eq!(&bytes, want, "{line}");
        let d = thin_targets::decode(ARCH, &bytes).unwrap_or_else(|e| panic!("{line}: {e}"));
        let again = thin_targets::encode_one(ARCH, &d[0]).unwrap();
        assert_eq!(again, bytes, "{line} -> {}", d[0]);
    }
}

#[test]
fn fma_literal_ops_match_llvm_mc_and_round_trip() {
    agree_with_llvm_mc(&[
        "v_fmamk_f32 v1, v2, 0x40490fdb, v3",
        "v_fmaak_f32 v1, v2, v3, 0x40490fdb",
        "v_fmamk_f32 v1, -1, 0x3f800001, v3",
        "v_fmaak_f32 v1, 1.0, v3, 0xbf800000",
    ]);
    // The f16 forms are refused, not misread; K uses the constant bus, so
    // no SGPR beside it (llvm-mc refuses it too).
    let t = thin_targets::get(ARCH).unwrap();
    assert!(t
        .hooks()
        .encode("v_fmamk_f32 v1, s2, 0x3f800001, v3")
        .is_err());
    assert!(t.hooks().encode("v_madak_f16 v1, v2, v3, 0x3c00").is_err());
}

#[test]
fn sixteen_bit_literals_match_llvm_mc_and_round_trip() {
    // A 16-bit operand's literal: its low half, the rest zero.
    agree_with_llvm_mc(&[
        "v_mul_lo_u16_e32 v0, 0xab, v1",
        "v_add_u16_e32 v0, 0x1234, v1",
        "v_add_f16_e32 v0, 0x3e00, v1",
        "v_add_u16_e32 v0, -17, v1",
    ]);
}

#[test]
fn a_64_bit_operand_literal_with_its_top_bit_set_round_trips() {
    // 0xfffffff0..0xffffffff on a 64-bit operand are literals (zero-
    // extended), not the inline -16..-1.
    agree_with_llvm_mc(&[
        "s_mov_b64 exec, 0xffffffff",
        "s_and_b64 s[0:1], s[2:3], 0xfffffff0",
        "s_mov_b64 exec, -1",
    ]);
}

#[test]
fn sdwa_matches_llvm_mc_and_round_trips() {
    agree_with_llvm_mc(&[
        "v_or_b32_sdwa v1, v2, v3 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0 src1_sel:DWORD",
        "v_and_b32_sdwa v4, v5, v6 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:BYTE_3",
        "v_lshlrev_b32_sdwa v1, v2, v3 dst_sel:BYTE_2 dst_unused:UNUSED_SEXT src0_sel:BYTE_1 src1_sel:WORD_0",
        "v_mul_lo_u16_sdwa v1, sext(v2), s3 dst_sel:BYTE_1 dst_unused:UNUSED_SEXT src0_sel:WORD_1 src1_sel:BYTE_2",
        "v_mul_u32_u24_sdwa v1, v2, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:WORD_0",
        "v_xor_b32_sdwa v1, 7, v3 dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:DWORD src1_sel:BYTE_1",
        "v_add_f32_sdwa v1, -v2, |v3| clamp dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:DWORD",
        "v_mov_b32_sdwa v1, v2 dst_sel:WORD_0 dst_unused:UNUSED_PAD src0_sel:BYTE_3",
        "v_or_b32_sdwa v1, v2, v3",
        "v_cmp_ne_u32_sdwa vcc, v2, v3 src0_sel:WORD_1 src1_sel:DWORD",
        "v_cmp_ne_u32_sdwa s[8:9], v4, s33 src0_sel:WORD_1 src1_sel:DWORD",
        "v_cmp_ne_u16_sdwa s[4:5], v4, v6 src0_sel:BYTE_1 src1_sel:WORD_0",
        "v_cndmask_b32_sdwa v1, v2, v3, vcc dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:DWORD src1_sel:BYTE_0",
    ]);
    let t = thin_targets::get(ARCH).unwrap();
    for refused in [
        "v_or_b32_sdwa v1, 0x1234, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD",
        "v_or_b32_sdwa v1, -v2, v3 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD",
    ] {
        assert!(t.hooks().encode(refused).is_err(), "{refused}");
    }
}

#[test]
fn scalar_cache_maintenance_matches_llvm_mc() {
    agree_with_llvm_mc(&["s_dcache_inv", "s_dcache_wb"]);
}

/// op_sel[2] and op_sel_hi[2] of the load-scale word select nothing, and an assembler drops
/// them, but code built by hand sets them: such words decode, print the third bit and
/// encode back as they were.
#[test]
fn mfma_scale_unused_select_bits_round_trip() {
    let t = thin_targets::get(ARCH).unwrap();
    for (bytes, text) in [
        (
            [
                0x00u8, 0x60, 0xac, 0xd3, 0x19, 0x2f, 0x02, 0x00, 0x40, 0x0c, 0xad, 0xd3, 0x00,
                0x81, 0x03, 0x8d,
            ],
            "op_sel:[0,0,1] op_sel_hi:[0,0,1]",
        ),
        (
            [
                0x00, 0x70, 0xac, 0xd3, 0x15, 0x27, 0x02, 0x00, 0x3c, 0x0c, 0xad, 0xd3, 0x00, 0xe9,
                0xf2, 0x8c,
            ],
            "op_sel:[0,1,1] op_sel_hi:[0,0,1]",
        ),
    ] {
        let decoded = thin_targets::decode(ARCH, &bytes).expect("decodes");
        assert_eq!(decoded.len(), 1);
        let shown = decoded[0].to_string();
        assert!(shown.contains(text), "`{shown}`");
        assert_eq!(thin_targets::encode_one(ARCH, &decoded[0]).unwrap(), bytes);
        match t.hooks().encode(&shown) {
            Ok(Encoded::Bytes(b)) => assert_eq!(b, bytes, "`{shown}`"),
            other => panic!("`{shown}`: {other:?}"),
        }
    }
}

#[test]
fn a_negated_constant_is_written_neg_and_round_trips() {
    // `-1` is the constant -1; the neg modifier on a constant is `neg(c)`, as
    // LLVM writes it.
    agree_with_llvm_mc(&[
        "v_fma_mix_f32 v12, v23, v2, neg(0)",
        "v_fma_mix_f32 v12, v23, v2, neg(0) op_sel_hi:[1,0,0]",
        "v_fma_f32 v1, v2, v3, neg(0)",
        "v_add_f32_e64 v1, neg(1.0), v2",
        "v_mul_f32_e64 v1, v2, neg(-2.0)",
        "v_fma_f32 v1, -v2, v3, -1",
    ]);
    // Compiled code: v_fma_mix_f32 with the neg bit on an inline 0 (src2).
    // (bytes in memory order: dwords 0xd3a0000c, 0x8a020517)
    let bytes = 0x0c00_a0d3_1705_028a_u64.to_be_bytes().to_vec();
    let d = thin_targets::decode(ARCH, &bytes).unwrap();
    assert_eq!(
        d[0].to_string(),
        "v_fma_mix_f32 v12, v23, v2, neg(0) op_sel_hi:[1,0,0]"
    );
    assert_eq!(thin_targets::encode_one(ARCH, &d[0]).unwrap(), bytes);
    let t = thin_targets::get(ARCH).unwrap();
    for bad in [
        "v_add_f32_e64 v1, neg(v2), v3",
        "v_add_f32_e64 v1, neg(-|1.0|), v3",
    ] {
        assert!(t.hooks().encode(bad).is_err(), "{bad}");
    }
}

#[test]
fn glc_is_refused_on_vector_memory_as_llvm_refuses_it() {
    // gfx940+ spells the vector cache bits sc0 / sc1 / nt; `glc` stays SMEM's.
    let t = thin_targets::get(ARCH).unwrap();
    for bad in [
        "global_atomic_cmpswap_x2 v[10:11], v20, v[4:7], s[8:9] glc",
        "global_load_dword v1, v2, s[0:1] glc",
        "buffer_load_dword v1, v2, s[0:3], 0 offen glc",
        "flat_load_dword v1, v[2:3] glc",
    ] {
        assert!(t.hooks().encode(bad).is_err(), "{bad}");
    }
    agree_with_llvm_mc(&["s_load_dword s0, s[0:1], 0x0 glc"]);
}

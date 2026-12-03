//! gfx1201's dual-issue VALU (VOPD, RDNA4 ISA 7.8 and 15.3.7): one 64-bit
//! instruction (96 with a literal) holding two operations, X and Y. Decoded
//! here into its two operations as ordinary VALU lines, which the emulator
//! runs one after the other in an order that reads each one's sources
//! before the other writes them (as the hardware does), and checked
//! against the ISA's hard rules.

/// A decoded VOPD.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vopd {
    /// The X operation as a VALU line (`v_mul_f32 v1, v2, v3`).
    pub x: String,
    /// The Y operation as a VALU line.
    pub y: String,
    /// The LLVM spelling of the pair (`v_dual_mul_f32 ... :: v_dual_...`).
    pub text: String,
    /// The instruction's size in bytes (8, or 12 with a literal).
    pub size: usize,
    /// Each hard rule the pair breaks, as the ISA states it.
    pub illegal: Vec<String>,
    /// Y reads X's destination: both read their sources before either
    /// writes, so run as two operations Y must go first.
    pub y_first: bool,
    /// Both halves read one VGPR on the SRC0 or the SRC1 port (legal).
    pub shared_port: bool,
}

/// Whether the dword at `at` starts a VOPD (encoding bits 31:26 = 0b110010).
pub fn is_vopd(bytes: &[u8], at: usize) -> bool {
    bytes
        .get(at..at + 4)
        .is_some_and(|w| u32::from_le_bytes(w.try_into().expect("4 bytes")) >> 26 == 0b11_0010)
}

const X_OPS: [&str; 14] = [
    "fmac_f32",
    "fmaak_f32",
    "fmamk_f32",
    "mul_f32",
    "add_f32",
    "sub_f32",
    "subrev_f32",
    "mul_dx9_zero_f32",
    "mov_b32",
    "cndmask_b32",
    "max_num_f32",
    "min_num_f32",
    "dot2acc_f32_f16",
    "dot2acc_f32_bf16",
];

fn y_op(op: u32) -> Option<&'static str> {
    match op {
        0..=13 => Some(X_OPS[op as usize]),
        16 => Some("add_nc_u32"),
        17 => Some("lshlrev_b32"),
        18 => Some("and_b32"),
        _ => None,
    }
}

/// A 9-bit source operand's spelling (VGPR, SGPR, constant), with the
/// literal when it is 255; and (is a VGPR, register) for the rules.
fn src(code: u32, literal: Option<u32>) -> Result<(String, Option<u32>, bool), String> {
    let inline_floats = [
        "0.5",
        "-0.5",
        "1.0",
        "-1.0",
        "2.0",
        "-2.0",
        "4.0",
        "-4.0",
        "0.15915494",
    ];
    Ok(match code {
        0..=105 => (format!("s{code}"), None, true),
        106 => ("vcc_lo".into(), None, true),
        107 => ("vcc_hi".into(), None, true),
        124 => ("null".into(), None, true),
        125 => ("m0".into(), None, true),
        126 => ("exec_lo".into(), None, true),
        127 => ("exec_hi".into(), None, true),
        128..=192 => ((code - 128).to_string(), None, false),
        193..=208 => (format!("-{}", code - 192), None, false),
        240..=248 => (inline_floats[(code - 240) as usize].into(), None, false),
        253 => ("scc".into(), None, true),
        255 => (
            format!(
                "{:#x}",
                literal.ok_or("a literal source without its dword")?
            ),
            None,
            false,
        ),
        256..=511 => (format!("v{}", code - 256), Some(code - 256), false),
        _ => return Err(format!("source code {code} is not an operand here")),
    })
}

struct Half {
    op: &'static str,
    src0: String,
    src0_v: Option<u32>,
    src0_s: bool,
    vsrc1: u32,
    vdst: u32,
}

impl Half {
    /// The operation as a VALU line, and the LLVM dual spelling.
    fn lines(&self, k: Option<u32>) -> (String, String) {
        let (d, s0, s1) = (
            format!("v{}", self.vdst),
            &self.src0,
            format!("v{}", self.vsrc1),
        );
        let k = k.map(|k| format!("{k:#x}")).unwrap_or_default();
        let operands = match self.op {
            "mov_b32" => format!("{d}, {s0}"),
            "fmaak_f32" => format!("{d}, {s0}, {s1}, {k}"),
            "fmamk_f32" => format!("{d}, {s0}, {k}, {s1}"),
            "cndmask_b32" => format!("{d}, {s0}, {s1}, vcc_lo"),
            // DOT2ACC: D = S0.lo·S1.lo + S0.hi·S1.hi + D, V_DOT2 with S2 = D.
            "dot2acc_f32_f16" | "dot2acc_f32_bf16" => format!("{d}, {s0}, {s1}, {d}"),
            _ => format!("{d}, {s0}, {s1}"),
        };
        let dual_operands = if self.op == "cndmask_b32" {
            format!("{d}, {s0}, {s1}, vcc_lo")
        } else {
            operands.clone()
        };
        let op = match self.op {
            "dot2acc_f32_f16" => "dot2_f32_f16",
            "dot2acc_f32_bf16" => "dot2_f32_bf16",
            op => op,
        };
        let dual_operands = match self.op {
            "dot2acc_f32_f16" | "dot2acc_f32_bf16" => format!("{d}, {s0}, {s1}"),
            _ => dual_operands,
        };
        (
            format!("v_{op} {operands}"),
            format!("v_dual_{} {dual_operands}", self.op),
        )
    }

    /// The VGPRs it reads, with the port each uses: (reg, port), port 0
    /// SRC0, 1 SRC1, 2 SRC2.
    fn reads(&self, other_is_mov: bool, is_y: bool) -> Vec<(u32, u8)> {
        let mut out = Vec::new();
        let mov_on_src2 = is_y && self.op == "mov_b32" && other_is_mov;
        if let Some(v) = self.src0_v {
            out.push((v, if mov_on_src2 { 2 } else { 0 }));
        }
        match self.op {
            "mov_b32" => {}
            // FMAMK's S1 uses the SRC2 port.
            "fmamk_f32" => out.push((self.vsrc1, 2)),
            _ => out.push((self.vsrc1, 1)),
        }
        // FMAC and DOT2ACC read their destination through SRC2.
        if matches!(self.op, "fmac_f32" | "dot2acc_f32_f16" | "dot2acc_f32_bf16") {
            out.push((self.vdst, 2));
        }
        out
    }

    /// The scalar registers it reads (VCC_LO, code 106, for a cndmask).
    fn sgprs(&self, code: u32) -> Vec<u32> {
        let mut out = Vec::new();
        if self.src0_s {
            out.push(code);
        }
        if self.op == "cndmask_b32" {
            out.push(106);
        }
        out
    }
}

/// Decodes the VOPD at `at`.
pub fn decode(bytes: &[u8], at: usize) -> Result<Vopd, String> {
    let qword = bytes
        .get(at..at + 8)
        .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
        .ok_or("a VOPD truncated")?;
    let f = |lo: u32, n: u32| ((qword >> lo) & ((1 << n) - 1)) as u32;
    let (srcx0, vsrcx1, opy, opx) = (f(0, 9), f(9, 8), f(17, 5), f(22, 4));
    let (srcy0, vsrcy1, vdsty_hi, vdstx) = (f(32, 9), f(41, 8), f(49, 7), f(56, 8));
    let xop = *X_OPS
        .get(opx as usize)
        .ok_or(format!("OPX {opx} is no operation"))?;
    let yop = y_op(opy).ok_or(format!("OPY {opy} is no operation"))?;
    let vdsty = vdsty_hi << 1 | (!vdstx & 1);
    let needs_literal = srcx0 == 255
        || srcy0 == 255
        || matches!(xop, "fmaak_f32" | "fmamk_f32")
        || matches!(yop, "fmaak_f32" | "fmamk_f32");
    let literal = if needs_literal {
        Some(
            bytes
                .get(at + 8..at + 12)
                .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
                .ok_or("a VOPD's literal truncated")?,
        )
    } else {
        None
    };
    let (sx, svx, ssx) = src(srcx0, literal)?;
    let (sy, svy, ssy) = src(srcy0, literal)?;
    let x = Half {
        op: xop,
        src0: sx,
        src0_v: svx,
        src0_s: ssx,
        vsrc1: vsrcx1,
        vdst: vdstx,
    };
    let y = Half {
        op: yop,
        src0: sy,
        src0_v: svy,
        src0_s: ssy,
        vsrc1: vsrcy1,
        vdst: vdsty,
    };
    let (xl, xd) = x.lines(literal);
    let (yl, yd) = y.lines(literal);
    let mut illegal = Vec::new();
    let rx = x.reads(yop == "mov_b32", false);
    let ry = y.reads(xop == "mov_b32", true);
    // RDNA4 ISA 7.8 says OPX must not overwrite OPY's sources, but LLVM
    // emits such pairs and gfx1201 reads both operations' sources before
    // either writes (measured: a kernel whose OPY reads OPX's destination
    // gives the read-first results). Run as two operations, Y goes first;
    // a pair that also has X read Y's destination has no such order.
    let y_reads_x = ry.iter().any(|&(r, _)| r == x.vdst);
    let x_reads_y = rx.iter().any(|&(r, _)| r == y.vdst);
    if y_reads_x && x_reads_y {
        return Err(format!(
            "OPX and OPY each read the other's destination (v{}, v{}): not run as two operations",
            x.vdst, y.vdst
        ));
    }
    if (x.vdst ^ y.vdst) & 1 == 0 {
        illegal.push("both destinations even or both odd (RDNA4 ISA 7.8)".into());
    }
    let mut shared_port = false;
    for port in 0..3u8 {
        let a: Vec<u32> = rx.iter().filter(|r| r.1 == port).map(|r| r.0).collect();
        let b: Vec<u32> = ry.iter().filter(|r| r.1 == port).map(|r| r.0).collect();
        for &ra in &a {
            for &rb in &b {
                // RDNA4 ISA 7.8: "different VGPR banks ... or be the same
                // VGPR and same sized operand". LLVM allows such pairs on
                // GFX12 from May 2026 (code generator and assembler);
                // llvm-mc 22.1 predates that and refuses them.
                let clash = if port == 2 {
                    (ra ^ rb) & 1 == 0
                } else {
                    shared_port |= ra == rb;
                    ra != rb && ra % 4 == rb % 4
                };
                if clash {
                    let rule = if port == 2 {
                        "SRC2 inputs: one even, one odd"
                    } else {
                        "same-port VGPRs in different banks (VGPR % 4) unless the same VGPR"
                    };
                    illegal.push(format!(
                        "v{ra} (X) and v{rb} (Y) on the SRC{port} port: {rule} (RDNA4 ISA 7.8)"
                    ));
                }
            }
        }
    }
    // One VGPR on one port of both halves makes the pair issue over more
    // than one cycle; LLVM (`df10cc9b0566`) then refuses an OPY that reads
    // OPX's destination (the halves' sources are no longer all read before
    // either writes).
    if shared_port && y_reads_x {
        illegal.push(format!(
            "one VGPR on a source port of both halves, and OPY reads OPX's destination v{}: \
             such a pair issues over more than one cycle, so OPX may write before OPY reads \
             (LLVM df10cc9b0566)",
            x.vdst
        ));
    }
    // Distinct registers: one both halves read counts once (as LLVM's
    // constant-bus check counts them).
    let mut regs = x.sgprs(srcx0);
    regs.extend(y.sgprs(srcy0));
    regs.sort_unstable();
    regs.dedup();
    let sgprs = regs.len();
    if sgprs > 2 || (sgprs == 2 && literal.is_some()) {
        illegal.push(
            "more than two SGPRs, or an SGPR and a literal beside another SGPR (RDNA4 ISA 7.8)"
                .into(),
        );
    }
    Ok(Vopd {
        x: xl,
        y: yl,
        text: format!("{xd} :: {yd}"),
        size: if literal.is_some() { 12 } else { 8 },
        illegal,
        y_first: y_reads_x,
        shared_port,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A VOPD of X = (opcode, src0, vsrc1, vdst) and Y the same.
    fn enc(x: (u32, u32, u32, u32), y: (u32, u32, u32, u32)) -> Vec<u8> {
        let (opx, srcx0, vsrcx1, vdstx) = x;
        let (opy, srcy0, vsrcy1, vdsty) = y;
        let q = u64::from(srcx0)
            | u64::from(vsrcx1) << 9
            | u64::from(opy) << 17
            | u64::from(opx) << 22
            | 0b11_0010u64 << 26
            | u64::from(srcy0) << 32
            | u64::from(vsrcy1) << 41
            | u64::from(vdsty >> 1) << 49
            | u64::from(vdstx) << 56;
        q.to_le_bytes().to_vec()
    }

    #[test]
    fn a_legal_pair_decodes_into_two_lines() {
        // v_dual_mul_f32 v0, v1, v2 :: v_dual_add_f32 v3, v6, v7
        let b = enc((3, 257, 2, 0), (4, 262, 7, 3));
        assert!(is_vopd(&b, 0));
        let d = decode(&b, 0).unwrap();
        assert_eq!(d.x, "v_mul_f32 v0, v1, v2");
        assert_eq!(d.y, "v_add_f32 v3, v6, v7");
        assert_eq!(d.size, 8);
        assert!(d.illegal.is_empty(), "{:?}", d.illegal);
    }

    #[test]
    fn opy_reading_opxs_destination_runs_first() {
        // X writes v0, Y reads v0: Y must read it before X writes it.
        let b = enc((3, 257, 2, 0), (4, 256, 7, 3));
        let d = decode(&b, 0).unwrap();
        assert!(d.y_first);
        assert!(d.illegal.is_empty(), "{:?}", d.illegal);
        // X also reads Y's destination v3: no order runs it.
        let b = enc((3, 257, 3, 0), (4, 256, 7, 3));
        assert!(decode(&b, 0).is_err());
    }

    #[test]
    fn a_shared_vgpr_with_opy_reading_opxs_destination_is_illegal() {
        // X: v_mul v0, v1, v2; Y: v_add v3, v0, v2 (v2 on SRC1 of both).
        let d = decode(&enc((3, 257, 2, 0), (4, 256, 2, 3)), 0).unwrap();
        assert!(
            d.illegal.iter().any(|m| m.contains("df10cc9b0566")),
            "{:?}",
            d.illegal
        );
        // The shared VGPR alone, or the read alone, is legal.
        let d = decode(&enc((3, 257, 2, 0), (4, 262, 2, 3)), 0).unwrap();
        assert!(d.illegal.is_empty(), "{:?}", d.illegal);
        let d = decode(&enc((3, 257, 2, 0), (4, 256, 7, 3)), 0).unwrap();
        assert!(d.illegal.is_empty(), "{:?}", d.illegal);
    }

    #[test]
    fn src0_in_one_bank_is_illegal() {
        // src0 v1 (X) and v5 (Y): bank 1 both.
        let b = enc((3, 257, 2, 0), (4, 261, 7, 3));
        let d = decode(&b, 0).unwrap();
        assert!(
            d.illegal.iter().any(|m| m.contains("SRC0")),
            "{:?}",
            d.illegal
        );
    }

    #[test]
    fn fmaak_takes_the_literal() {
        let mut b = enc((1, 257, 2, 0), (4, 262, 7, 3));
        b.extend(0x4000_0000u32.to_le_bytes());
        let d = decode(&b, 0).unwrap();
        assert_eq!(d.x, "v_fmaak_f32 v0, v1, v2, 0x40000000");
        assert_eq!(d.size, 12);
    }
}

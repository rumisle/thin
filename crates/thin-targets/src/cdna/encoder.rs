//! CDNA line encoder: encodes .s lines as `llvm-mc` does;
//! any other line is refused.

use thin_target::{
    dpp16_control, parse_line, Encoded, Line, ModValue, Operand, OperandKind, Value,
};

use super::{CdnaTarget, WAITCNT_NONE};
use crate::tables::{Encoding, Op, OpOperand};

type Refusal = Result<(), String>;

/// The f32 values with inline codes 240..247, in code order.
pub(super) const INLINE_FLOATS: [f32; 8] = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];

/// The bits of 1/(2π) as an f32, the inline constant 248.
pub(super) const INV_2PI: u32 = 0x3E22_F983;

/// The f64 high-word bits for inline float codes 240..247 (`(f as f64).to_bits()`),
/// and 1/(2π) in f64 (`0x3FC4_5F30_6DC9_C882`).
pub(super) const INV_2PI_F64: u64 = 0x3FC4_5F30_6DC9_C882;

/// Numbered SGPR count (`s0..s101`), followed by `flat_scratch` (102), `xnack_mask` (104), `vcc_lo` (106).
pub(super) const SGPR_COUNT: u32 = 102;
pub(super) const VCC_LO: u32 = 106;
pub(super) const M0_CODE: u32 = 124;
pub(super) const EXEC_LO_CODE: u32 = 126;
pub(super) const SADDR_OFF: u32 = 0x7F;

/// An instruction word being built in one encoding class.
struct Word<'a> {
    target: &'a str,
    class: &'a str,
    encoding: &'a Encoding,
    bits: u128,
    literal: Option<u32>,
    scalar_bus: Option<(u32, u32)>,
}

impl<'a> Word<'a> {
    fn new(
        target: &'a str,
        class: &'a str,
        encoding: &'a Encoding,
        opcode: u64,
    ) -> Result<Word<'a>, String> {
        let mut word = Word {
            target,
            class,
            encoding,
            bits: 0,
            literal: None,
            scalar_bus: None,
        };
        for f in &encoding.fields {
            let value = match f.kind.as_str() {
                "op" => opcode,
                _ => f.value,
            };
            if value != 0 {
                word.put(&f.name, value)?;
            }
        }
        Ok(word)
    }

    fn put(&mut self, name: &str, value: u64) -> Refusal {
        let field = (self.encoding.field(name))
            .ok_or_else(|| format!("{}: no field {name}", self.class))?;
        let bits = field.bits();
        if bits < 64 && value >> bits != 0 {
            return Err(format!("{name} {value}: does not fit its {bits} bits"));
        }
        let mask = ((1u128 << bits) - 1) << field.lo;
        self.bits = (self.bits & !mask) | (u128::from(value) << field.lo);
        Ok(())
    }

    fn literal(&mut self, value: u32) -> Refusal {
        match self.literal {
            Some(v) if v != value => Err("a second, different literal".into()),
            _ => {
                self.literal = Some(value);
                Ok(())
            }
        }
    }

    fn use_scalar(&mut self, code: u32, width: u32) -> Refusal {
        if !self.class.starts_with("VOP") || code >= 128 {
            return Ok(());
        }
        match self.scalar_bus {
            Some((prev, pw)) if (prev, pw) != (code, width) => Err(format!(
                "constant bus limit (1 scalar source on {}) exceeded",
                self.target
            )),
            _ => {
                self.scalar_bus = Some((code, width));
                Ok(())
            }
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = self.bits.to_le_bytes()[..self.encoding.bytes].to_vec();
        if let Some(literal) = self.literal {
            out.extend(literal.to_le_bytes());
        }
        out
    }
}

/// The dwords of an operand field on wave64 (`FMT_NUM_M64` is 2 dwords = 64 bits).
pub(super) fn dwords(o: &OpOperand) -> u32 {
    (o.bits / 32).max(1)
}

/// Where a scalar range of `width` dwords may start: a pair at an even SGPR,
/// three dwords or more at a multiple of 4.
pub(crate) fn scalar_align(width: u32) -> u32 {
    if width > 2 {
        4
    } else {
        width.max(1)
    }
}

/// CDNA3 requires multi-dword VGPR and AGPR tuples to start at an even register.
pub(crate) fn vector_align(width: u32) -> u32 {
    if width > 1 {
        2
    } else {
        1
    }
}

fn aligned(o: &Operand) -> Refusal {
    match o.kind {
        OperandKind::S if o.count > 1 && o.n < SGPR_COUNT => {
            let align = scalar_align(o.count);
            if o.n % align != 0 {
                return Err(format!(
                    "`{}`: a scalar range starts at a multiple of {align}",
                    o.text
                ));
            }
        }
        OperandKind::V | OperandKind::A if o.count > 1 => {
            let align = vector_align(o.count);
            if o.n % align != 0 {
                return Err(format!(
                    "`{}`: a multi-dword {} range starts at an even register",
                    o.text,
                    o.kind.name()
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

/// A register operand of a fixed file and width.
fn register(o: &Operand, file: OperandKind, width: u32) -> Result<u32, String> {
    if o.kind != file || o.count != width {
        return Err(format!(
            "`{}`: a {}-register {} operand",
            o.text,
            width,
            file.name()
        ));
    }
    if file == OperandKind::S && o.n == 125 {
        return Err("`null` is not supported on CDNA".into());
    }
    aligned(o)?;
    Ok(o.n)
}

/// A VGPR-or-AGPR operand of `width` dwords, returning `(reg, is_acc)`.
fn av_register(o: &Operand, width: u32) -> Result<(u32, bool), String> {
    match o.kind {
        OperandKind::V if o.count == width => {
            aligned(o)?;
            Ok((o.n, false))
        }
        OperandKind::A if o.count == width => {
            aligned(o)?;
            Ok((o.n, true))
        }
        _ => Err(format!(
            "`{}`: a {width}-dword VGPR or AGPR operand",
            o.text
        )),
    }
}

/// Source code for an operand field (`OPR_SRC*`, `OPR_SSRC*`, `OPR_SREG*`, `OPR_VGPR*`, `OPR_ACCVGPR*`).
fn source(word: &mut Word<'_>, field: &OpOperand, o: &Operand) -> Result<u32, String> {
    let t = field.xml_type.as_str();
    if t == "OPR_SIMM4" {
        // S_SET_GPR_IDX_ON's operand enable mask, raw in its field.
        return match &o.value {
            Some(Value::Int(v)) if (0..16).contains(v) => Ok(*v as u32),
            _ => Err(format!("`{}`: a 4-bit operand mask (0..15) here", o.text)),
        };
    }
    let (vgprs, agprs, sgprs, constants, no_lit) = match t {
        "OPR_SRC" | "OPR_SRC_NOLDS" => (true, false, true, true, false),
        "OPR_SRC_NOLIT" | "OPR_SRC_SIMPLE" => (true, false, true, true, true),
        "OPR_SRC_VGPR_OR_INLINE" => (true, false, false, true, true),
        "OPR_SRC_VGPR_OR_ACCVGPR_OR_CONST" => (true, true, false, true, true),
        "OPR_VGPR_OR_ACCVGPR" | "OPR_SRC_VGPR_OR_ACCVGPR" => (true, true, false, false, true),
        "OPR_SSRC" => (false, false, true, true, false),
        "OPR_SSRC_NOLIT" => (false, false, true, true, true),
        "OPR_SSRC_LANESEL" => (false, false, true, true, true),
        "OPR_SREG" | "OPR_SREG_NOVCC" | "OPR_SREG_M0" => (false, false, true, false, true),
        "OPR_VGPR" | "OPR_SRC_VGPR" | "OPR_VGPR_OR_LDS" => (true, false, false, false, true),
        "OPR_ACCVGPR" | "OPR_SRC_ACCVGPR" => (false, true, false, false, true),
        other => return Err(format!("`{}`: operand type {other} is not taken", o.text)),
    };
    let width = dwords(field);
    let text = &o.text;
    let code = match o.kind {
        OperandKind::V if vgprs && o.count == width => {
            aligned(o)?;
            256 + o.n
        }
        OperandKind::V if !vgprs => return Err(format!("`{text}`: no VGPR here")),
        OperandKind::A if agprs && o.count == width => {
            aligned(o)?;
            256 + o.n
        }
        OperandKind::A if !agprs => return Err(format!("`{text}`: no AGPR here")),
        OperandKind::S if sgprs && o.count == width => {
            if o.n == 125 {
                return Err(format!("`null` is not supported on {}", word.target));
            }
            if t == "OPR_SREG_M0" && o.n != M0_CODE {
                return Err(format!("`{text}`: m0 expected"));
            }
            aligned(o)?;
            if !(t == "OPR_SSRC_LANESEL" && o.n == M0_CODE) {
                word.use_scalar(o.n, width)?;
            }
            o.n
        }
        OperandKind::S if !sgprs => return Err(format!("`{text}`: no scalar register here")),
        OperandKind::V | OperandKind::A | OperandKind::S => {
            return Err(format!("`{text}`: a {width}-dword operand"))
        }
        _ if !constants => return Err(format!("`{text}`: no constant here")),
        _ => constant(word, field, o, width, !no_lit)?,
    };
    Ok(code)
}

pub(super) fn is_f64_fmt(fmt: &str) -> bool {
    matches!(fmt, "FMT_NUM_F64" | "FMT_NUM_PK4_F64" | "FMT_NUM_PK16_F64")
}

pub(super) fn is_b64_fmt(fmt: &str) -> bool {
    matches!(
        fmt,
        "FMT_NUM_B64"
            | "FMT_NUM_U64"
            | "FMT_NUM_I64"
            | "FMT_NUM_M64"
            | "FMT_NUM_PK2_B32"
            | "FMT_NUM_PK2_B64"
    )
}

pub(super) fn is_wide_fmt(fmt: &str) -> bool {
    matches!(
        fmt,
        "FMT_NUM_F32" | "FMT_NUM_B32" | "FMT_NUM_U32" | "FMT_NUM_I32"
    ) || (fmt.starts_with("FMT_NUM_PK") && !is_f64_fmt(fmt) && !is_b64_fmt(fmt))
}

pub(super) fn is_float_fmt(fmt: &str) -> bool {
    matches!(
        fmt,
        "FMT_NUM_F16"
            | "FMT_NUM_BF16"
            | "FMT_NUM_F32"
            | "FMT_NUM_F64"
            | "FMT_NUM_PK2_F16"
            | "FMT_NUM_PK2_BF16"
            | "FMT_NUM_PK2_F32"
    )
}

fn constant(
    word: &mut Word<'_>,
    field: &OpOperand,
    o: &Operand,
    width: u32,
    allow_literal: bool,
) -> Result<u32, String> {
    let text = &o.text;
    let wide = is_wide_fmt(&field.format);
    let f64_fmt = is_f64_fmt(&field.format);
    let b64_fmt = is_b64_fmt(&field.format);
    match (o.kind, &o.value) {
        (OperandKind::Int, Some(Value::Int(v))) => {
            if (0..=64).contains(v) {
                return Ok(128 + *v as u32);
            }
            if (-16..0).contains(v) {
                return Ok((192 - v) as u32);
            }
            if b64_fmt && width == 2 {
                // 64-bit inline floats in hex or 32-bit zero-extended literal if allowed
                let u = *v as u64;
                if let Some(i) = INLINE_FLOATS
                    .iter()
                    .position(|f| f64::from(*f).to_bits() == u)
                {
                    return Ok(240 + i as u32);
                }
                if u == INV_2PI_F64 {
                    return Ok(248);
                }
            }
            let wide64 = (b64_fmt || f64_fmt) && width == 2;
            let sixteen = !wide && !wide64 && width == 1 && field.bits == 16;
            if sixteen && allow_literal {
                // A 16-bit operand (as llvm-mc writes it): its value as a
                // signed half may be inline; else a literal, a negative one
                // sign-extended; an f16 inline float's bits are not written.
                if !(-(1i128 << 15)..1i128 << 16).contains(v) {
                    return Err(format!("`{text}`: does not fit 16 bits"));
                }
                let s16 = if *v >= 0x8000 { *v - 0x10000 } else { *v };
                if (-16..0).contains(&s16) {
                    return Ok((192 - s16) as u32);
                }
                if field.format == "FMT_NUM_F16" && F16_INLINE.contains(&((*v as u32) & 0xFFFF)) {
                    return Err(format!("`{text}`: an f16 inline float, not written"));
                }
                word.literal(*v as i32 as u32)?;
                return Ok(255);
            }
            if allow_literal && !wide && width == 1 && field.bits == 8 {
                // An fp8 / bf8 source (as llvm-mc writes it): the literal
                // word as given, its low byte the value.
                if !(0..(1i128 << 32)).contains(v) {
                    return Err(format!("`{text}`: does not fit 32 bits"));
                }
                word.literal(*v as u32)?;
                return Ok(255);
            }
            if !allow_literal || !(wide && width == 1 || wide64) {
                return Err(format!("`{text}`: only an inline constant here"));
            }
            if !(-(1i128 << 31)..(1i128 << 32)).contains(v) {
                return Err(format!("`{text}`: does not fit 32 bits"));
            }
            // A 64-bit integer operand reads its 32-bit literal zero-extended,
            // a signed one sign-extended (CDNA4 6.2.1.1): a value the operand
            // would read differently is refused, not written as its low dword.
            if wide64 && !f64_fmt {
                let signed = field.format == "FMT_NUM_I64";
                let reads = if signed {
                    (*v as u32 as i32).into()
                } else {
                    i128::from(*v as u32)
                };
                if reads != *v {
                    return Err(format!(
                        "`{text}`: a 64-bit {} operand reads its 32-bit literal {} as {reads:#x}",
                        if signed { "signed" } else { "unsigned" },
                        if signed {
                            "sign-extended"
                        } else {
                            "zero-extended"
                        },
                    ));
                }
            }
            let bits = *v as u32;
            // A 64-bit operand's literal is 32 bits too (CDNA4 6.2.1.1: an
            // f64's high dword, an integer zero- or sign-extended); inline
            // f32 constants are no f64 constants, so only width 1 maps them.
            if width == 1 {
                if let Some(i) = INLINE_FLOATS.iter().position(|f| f.to_bits() == bits) {
                    return Ok(240 + i as u32);
                }
                if bits == INV_2PI {
                    return Ok(248);
                }
            }
            word.literal(bits)?;
            Ok(255)
        }
        (OperandKind::Float, Some(Value::Float(f))) if wide || f64_fmt => {
            if *f == 0.0 && f.is_sign_positive() {
                return Ok(128);
            }
            if f64_fmt {
                if f.to_bits() == INV_2PI_F64 || (*f as f32).to_bits() == INV_2PI {
                    return Ok(248);
                }
                if let Some(i) = INLINE_FLOATS.iter().position(|x| f64::from(*x) == *f) {
                    return Ok(240 + i as u32);
                }
                return Err(format!("`{text}`: only inline f64 constants here"));
            }
            if (*f as f32).to_bits() == INV_2PI {
                return Ok(248);
            }
            if let Some(i) = INLINE_FLOATS.iter().position(|x| f64::from(*x) == *f) {
                return Ok(240 + i as u32);
            }
            let single = *f as f32;
            if allow_literal && width == 1 && f64::from(single) == *f {
                word.literal(single.to_bits())?;
                return Ok(255);
            }
            Err(format!("`{text}`: not an encodable f32 constant here"))
        }
        _ => Err(format!("`{text}`: operand not taken")),
    }
}

/// The f16 inline float constants' bits (±0.5, ±1, ±2, ±4, 1/(2π)).
pub(super) const F16_INLINE: [u32; 9] = [
    0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
];

fn fields<'a>(op: &'a Op, names: &[&str]) -> Vec<&'a OpOperand> {
    names.iter().filter_map(|n| op.operand(n)).collect()
}

fn count(line: &Line, n: usize) -> Refusal {
    if line.operands.len() != n {
        return Err(format!("{} operands, not {n}", line.operands.len()));
    }
    Ok(())
}

fn int_modifier(line: &Line, key: &str) -> Result<Option<i128>, String> {
    match line.modifiers.take(key) {
        None => Ok(None),
        Some(ModValue::Int(v)) => Ok(Some(*v)),
        Some(ModValue::List(_)) => Err(format!("{key}: an integer")),
    }
}

fn flag_modifier(line: &Line, key: &str) -> Result<u64, String> {
    Ok(u64::from(int_modifier(line, key)?.is_some_and(|v| v != 0)))
}

/// Scalar ALU ops (`SOP1`, `SOP2`, `SOPC`, `SOPK`).
fn salu(word: &mut Word<'_>, op: &Op, line: &Line) -> Refusal {
    let order: &[&str] = if line.mnemonic == "s_setreg_b32" {
        &["simm16", "sdst"]
    } else {
        &["sdst", "ssrc0", "ssrc1", "simm16"]
    };
    let present = fields(op, order);
    count(line, present.len())?;
    for (f, o) in present.into_iter().zip(&line.operands) {
        let value = match f.field.as_str() {
            "sdst" => register(o, OperandKind::S, dwords(f))?,
            "simm16" => {
                let taken = match f.xml_type.as_str() {
                    "OPR_SIMM16" | "OPR_VERSION" => !o.text.starts_with("hwreg("),
                    "OPR_HWREG" => true,
                    _ => false,
                };
                let v = o.int().filter(|_| taken);
                match v {
                    Some(v) if (-32768..65536).contains(&v) => (v & 0xFFFF) as u32,
                    _ => return Err(format!("`{}`: not a 16-bit immediate here", o.text)),
                }
            }
            _ => source(word, f, o)?,
        };
        word.put(&f.field, u64::from(value))?;
    }
    Ok(())
}

/// `s_setreg_imm32_b32 hwreg(...), imm32` (`SOPK_LIT`).
/// V_FMAAK_F32 / V_FMAMK_F32 (VOP2_LIT): `d, s0, s1, K` or `d, s0, K, s1`,
/// K in the class's own literal dword (an integer, its bits, or a float
/// exactly an f32). The f16 forms (V_MADAK / V_MADMK_F16) are not written.
fn fma_lit(word: &mut Word<'_>, op: &Op, mnemonic: &str, line: &Line) -> Refusal {
    count(line, 4)?;
    if op.operand("src0").is_some_and(|f| f.bits != 32) {
        return Err(format!(
            "{mnemonic}: thin writes the f32 FMAAK / FMAMK only"
        ));
    }
    let ops = &line.operands;
    let (d, a, k, b) = if mnemonic.contains("fmamk") {
        (&ops[0], &ops[1], &ops[2], &ops[3])
    } else {
        (&ops[0], &ops[1], &ops[3], &ops[2])
    };
    let kv = match (k.kind, &k.value) {
        (OperandKind::Int, Some(Value::Int(v))) if (-(1i128 << 31)..1i128 << 32).contains(v) => {
            *v as u32
        }
        (OperandKind::Float, Some(Value::Float(f))) if f64::from(*f as f32) == *f => {
            (*f as f32).to_bits()
        }
        _ => return Err(format!("`{}`: K, a 32-bit constant", k.text)),
    };
    let field = |n: &str| op.operand(n).ok_or_else(|| format!("no operand {n}"));
    word.put("vdst", u64::from(register(d, OperandKind::V, 1)?))?;
    let c0 = source(word, field("src0")?, a)?;
    let c1 = register(b, OperandKind::V, 1)?;
    if word.literal.is_some() || c0 == 255 {
        return Err(format!("{mnemonic}: a literal source beside K"));
    }
    // K takes the one constant bus read (gfx9): no scalar source beside it.
    if !(c0 >= 256 || (128..=208).contains(&c0) || (240..=248).contains(&c0)) {
        return Err(format!(
            "`{}`: a scalar source beside K exceeds the constant bus",
            a.text
        ));
    }
    word.put("src0", u64::from(c0))?;
    word.put("vsrc1", u64::from(c1))?;
    word.put("literal", u64::from(kv))
}

fn setreg_imm32(word: &mut Word<'_>, line: &Line) -> Refusal {
    count(line, 2)?;
    let (reg, imm) = (&line.operands[0], &line.operands[1]);
    let Some(code) = reg.int().filter(|_| reg.text.starts_with("hwreg(")) else {
        return Err(format!("`{}`: a hwreg(...) operand", reg.text));
    };
    word.put("simm16", code as u64)?;
    match imm.int().filter(|_| imm.kind == OperandKind::Int) {
        Some(v) if (-(1i128 << 31)..1i128 << 32).contains(&v) => {
            word.put("literal", u64::from(v as u32))
        }
        _ => Err(format!("`{}`: a 32-bit integer", imm.text)),
    }
}

/// Packs `vmcnt`, `expcnt`, `lgkmcnt` into `s_waitcnt`'s 16-bit `simm16`.
/// GFX9 layout: `vmcnt[3:0]` at `[3:0]`, `expcnt[2:0]` at `[6:4]`,
/// `lgkmcnt[3:0]` at `[11:8]`, `vmcnt[5:4]` at `[15:14]`.
pub(super) fn pack_waitcnt(vm: u32, exp: u32, lgkm: u32) -> u32 {
    (vm & 0xF) | ((exp & 0x7) << 4) | ((lgkm & 0xF) << 8) | (((vm >> 4) & 0x3) << 14)
}

pub(super) fn unpack_waitcnt(simm16: u32) -> (u32, u32, u32) {
    let vm = (simm16 & 0xF) | (((simm16 >> 14) & 0x3) << 4);
    let exp = (simm16 >> 4) & 0x7;
    let lgkm = (simm16 >> 8) & 0xF;
    (vm, exp, lgkm)
}

fn waitcnt(line: &Line) -> Result<u32, String> {
    if let Some(&ModValue::Int(v)) = line.modifiers.take("simm16") {
        if (0..65536).contains(&v) && (v as u32) & !WAITCNT_NONE == 0 {
            return Ok(v as u32);
        }
        return Err(format!("`{v}`: not a canonical s_waitcnt mask"));
    }
    let mut vm = 63u32;
    let mut exp = 7u32;
    let mut lgkm = 15u32;
    let mut any = false;
    for (name, max, dst) in [
        ("vmcnt", 63i128, &mut vm),
        ("expcnt", 7i128, &mut exp),
        ("lgkmcnt", 15i128, &mut lgkm),
    ] {
        if let Some(given) = line.modifiers.take(name) {
            let ModValue::Int(v) = given else {
                return Err(format!("{name}: a count"));
            };
            if !(0..=max).contains(v) {
                return Err(format!("{name}({v}): 0..{max}"));
            }
            *dst = *v as u32;
            any = true;
        }
    }
    if !any {
        return Err("s_waitcnt: no count".into());
    }
    Ok(pack_waitcnt(vm, exp, lgkm))
}

/// Program control (`SOPP`).
fn sopp(word: &mut Word<'_>, op: &Op, line: &Line) -> Result<Option<Encoded>, String> {
    let simm = op.operand("simm16");
    let kind = simm.map(|s| s.xml_type.as_str());
    match (kind, line.operands.as_slice()) {
        (Some("OPR_WAITCNT"), []) => {
            word.put("simm16", u64::from(waitcnt(line)?))?;
        }
        (Some("OPR_WAITCNT"), [o]) => match o.int().filter(|_| o.kind == OperandKind::Int) {
            Some(v) if (0..65536).contains(&v) && (v as u32) & !WAITCNT_NONE == 0 => {
                word.put("simm16", v as u64)?;
            }
            _ => return Err(format!("`{}`: not a canonical s_waitcnt mask", o.text)),
        },
        (None, []) => {}
        (Some(kind), [o]) => match (kind, o.kind, &o.value) {
            ("OPR_LABEL", OperandKind::Label, Some(Value::Label(label))) => {
                return Ok(Some(Encoded::Branch {
                    raw: word.bits as u32,
                    label: label.clone(),
                }))
            }
            (
                "OPR_SIMM16" | "OPR_SENDMSG" | "OPR_CLAUSE" | "OPR_SLEEP",
                OperandKind::Int,
                Some(Value::Int(v)),
            ) if (-32768..65536).contains(v) => {
                word.put("simm16", (*v & 0xFFFF) as u64)?;
            }
            _ => return Err(format!("`{}`: not taken here", o.text)),
        },
        _ => return Err(format!("{} operands", line.operands.len())),
    }
    Ok(None)
}

/// Signed 21-bit offset for GFX9 SMEM.
fn offset21(v: i128) -> Result<u64, String> {
    if !(-(1 << 20)..(1 << 20)).contains(&v) {
        return Err(format!("offset {v}: does not fit 21 bits signed"));
    }
    Ok((v & 0x1F_FFFF) as u64)
}

/// Scalar memory (`SMEM`):
/// - 0-operand (`s_dcache_inv`, `s_dcache_wb`, `s_gl1_inv`, ...),
/// - 1-operand (`s_memtime s[0:1]`, `s_memrealtime s[0:1]`, `s_dcache_discard_x2 ...`? No, discard takes base+off),
/// - 2-operand (`s_dcache_discard`, `s_atc_probe*`: `[sdata|imm, sbase, off]` or `[sbase, off]`),
/// - 3-operand (`s_load_*`, `s_store_*`, `s_buffer_*`, `s_atomic_*`).
fn smem(word: &mut Word<'_>, op: &Op, line: &Line) -> Refusal {
    let glc = flag_modifier(line, "glc")?;
    if glc != 0 {
        word.put("glc", 1)?;
    }
    let modifier = int_modifier(line, "offset")?;
    let has_data = op.operand("sdata").is_some();
    let has_base = op.operand("sbase").is_some();
    let has_off = op.operand("offset").is_some() || op.operand("soffset").is_some();
    let ops = &line.operands;

    match (has_data, has_base, has_off) {
        (false, false, false) => {
            count(line, 0)?;
            if modifier.is_some() {
                return Err("offset: not taken here".into());
            }
            Ok(())
        }
        (true, false, false) => {
            count(line, 1)?;
            if modifier.is_some() {
                return Err("offset: not taken here".into());
            }
            let d = op.operand("sdata").expect("sdata");
            word.put(
                "sdata",
                u64::from(register(&ops[0], OperandKind::S, dwords(d))?),
            )
        }
        (false, true, true) => {
            count(line, 2)?;
            let b = op.operand("sbase").expect("sbase");
            let breg = register(&ops[0], OperandKind::S, dwords(b))?;
            word.put("sbase", u64::from(breg / 2))?;
            smem_offset(word, &ops[1], modifier)
        }
        (true, true, true) => {
            count(line, 3)?;
            let d = op.operand("sdata").expect("sdata");
            let b = op.operand("sbase").expect("sbase");
            let data_val = if d.xml_type == "OPR_SIMM8" || d.format == "FMT_NUM_U8" {
                match ops[0].int().filter(|_| ops[0].kind == OperandKind::Int) {
                    Some(v) if (0..128).contains(&v) => v as u32,
                    _ => return Err(format!("`{}`: 0..127 expected", ops[0].text)),
                }
            } else {
                register(&ops[0], OperandKind::S, dwords(d))?
            };
            word.put("sdata", u64::from(data_val))?;
            let breg = register(&ops[1], OperandKind::S, dwords(b))?;
            word.put("sbase", u64::from(breg / 2))?;
            smem_offset(word, &ops[2], modifier)
        }
        _ => Err(format!("{}: unsupported SMEM shape", line.mnemonic)),
    }
}

fn smem_offset(word: &mut Word<'_>, off_op: &Operand, modifier: Option<i128>) -> Refusal {
    match (off_op, modifier) {
        (o, None) if o.kind == OperandKind::S && o.count == 1 && o.n <= M0_CODE => {
            // Register offset only: imm=0, soffset_en=0, register number in `offset[6:0]`.
            word.put("offset", u64::from(o.n))
        }
        (o, Some(m)) if o.kind == OperandKind::S && o.count == 1 && o.n <= M0_CODE => {
            // Register + immediate offset: imm=1, soffset_en=1, reg in `soffset`, imm in `offset`.
            word.put("imm", 1)?;
            word.put("soffset_en", 1)?;
            word.put("soffset", u64::from(o.n))?;
            word.put("offset", offset21(m)?)
        }
        (o, None) if o.kind == OperandKind::Int => {
            word.put("imm", 1)?;
            word.put("offset", offset21(o.int().unwrap_or(0))?)
        }
        _ => Err(format!("`{}`: not a valid SMEM offset", off_op.text)),
    }
}

/// Whether an operand is wave64 `vcc` (`s[106:107]`, 2 dwords).
fn is_vcc64(o: &Operand) -> bool {
    o.kind == OperandKind::S && o.n == VCC_LO && o.count == 2
}

fn is_vgpr(o: &Operand, width: u32) -> bool {
    o.kind == OperandKind::V && o.count == width && (width == 1 || o.n % 2 == 0)
}

pub(super) fn is_carry_vop2(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "v_add_co_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_addc_co_u32"
            | "v_subb_co_u32"
            | "v_subbrev_co_u32"
    )
}

pub(super) fn is_carry_in_vop2(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32"
    )
}

fn fits_short(op: &Op, mnemonic: &str, ops: &[Operand]) -> bool {
    let unsigned = ops.iter().all(|o| !o.neg && !o.abs);
    unsigned && short_operands(&op.class, mnemonic, ops).is_ok() && fits_shape(op, mnemonic, ops)
}

fn fits_shape(op: &Op, mnemonic: &str, ops: &[Operand]) -> bool {
    let v1 = op.operand("vsrc1").map_or(1, dwords);
    let vd = op.operand("vdst").map_or(1, dwords);
    match op.class.as_str() {
        "VOPC" => match ops {
            [d, _, b] => is_vcc64(d) && is_vgpr(b, v1),
            [_, b] if mnemonic.starts_with("v_cmpx") => is_vgpr(b, v1),
            _ => false,
        },
        "VOP2" if mnemonic.starts_with("v_cndmask") => {
            matches!(ops, [d, _, b, c] if is_vgpr(d, vd) && is_vgpr(b, v1) && is_vcc64(c))
        }
        "VOP2" if is_carry_in_vop2(mnemonic) => {
            matches!(ops, [d, c, _, b, ci] if is_vgpr(d, vd) && is_vcc64(c) && is_vgpr(b, v1) && is_vcc64(ci))
        }
        "VOP2" if is_carry_vop2(mnemonic) => {
            matches!(ops, [d, c, _, b] if is_vgpr(d, vd) && is_vcc64(c) && is_vgpr(b, v1))
        }
        "VOP2" => matches!(ops, [d, _, b] if is_vgpr(d, vd) && is_vgpr(b, v1)),
        "VOP1" if mnemonic == "v_accvgpr_mov_b32" => {
            matches!(ops, [d, a] if d.kind == OperandKind::A && d.count == 1 && a.kind == OperandKind::A && a.count == 1)
        }
        "VOP1" => match ops {
            [] => op.operands.is_empty(),
            [d, _] => is_vgpr(d, vd),
            _ => false,
        },
        _ => true,
    }
}

fn short_operands<'o>(
    class: &str,
    mnemonic: &str,
    ops: &'o [Operand],
) -> Result<Vec<(&'static str, &'o Operand)>, String> {
    let base = mnemonic.strip_suffix("_e32").unwrap_or(mnemonic);
    Ok(match (class, ops) {
        ("VOPC", [_, a, b]) | ("VOPC", [a, b]) => vec![("src0", a), ("vsrc1", b)],
        ("VOP2", [d, _, a, b, _]) if is_carry_in_vop2(base) => {
            vec![("vdst", d), ("src0", a), ("vsrc1", b)]
        }
        ("VOP2", [d, _, a, b]) if is_carry_vop2(base) => {
            vec![("vdst", d), ("src0", a), ("vsrc1", b)]
        }
        ("VOP2", [d, a, b, _]) if base.starts_with("v_cndmask") => {
            vec![("vdst", d), ("src0", a), ("vsrc1", b)]
        }
        ("VOP2", [d, a, b]) => vec![("vdst", d), ("src0", a), ("vsrc1", b)],
        ("VOP1" | "VOP1_SDST", [d, a]) => vec![("vdst", d), ("src0", a)],
        ("VOP1" | "VOP1_SDST", []) => vec![],
        _ => return Err(format!("{} operands", ops.len())),
    })
}

fn short(word: &mut Word<'_>, op: &Op, mnemonic: &str, line: &Line) -> Refusal {
    let class = op.class.as_str();
    if op.operands.is_empty() {
        return count(line, 0);
    }
    let base = mnemonic.strip_suffix("_e32").unwrap_or(mnemonic);
    if class != "VOP1_SDST" && !fits_shape(op, base, &line.operands) {
        return Err("the operands do not fit the short form".into());
    }
    if class == "VOP2" && (is_carry_in_vop2(base) || base.starts_with("v_cndmask")) {
        word.use_scalar(VCC_LO, 2)?;
    }
    let by_field = short_operands(class, base, &line.operands)?;
    if by_field.len() != op.operands.len() {
        return Err(format!("{} operands", line.operands.len()));
    }
    for (name, o) in by_field {
        let f = op
            .operand(name)
            .ok_or_else(|| format!("no operand {name}"))?;
        let value = match name {
            "vdst" if class == "VOP1_SDST" => register(o, OperandKind::S, dwords(f))?,
            "vdst" if f.xml_type == "OPR_ACCVGPR" => register(o, OperandKind::A, dwords(f))?,
            "vdst" | "vsrc1" => register(o, OperandKind::V, dwords(f))?,
            _ => source(word, f, o)?,
        };
        word.put(name, u64::from(value))?;
    }
    Ok(())
}

/// VOP3, VOP3_SDST, VOP3SD, and VOP3P operands.
fn vop3(word: &mut Word<'_>, op: &Op, line: &Line) -> Refusal {
    let mut present = fields(op, &["vdst", "sdst", "src0", "src1", "src2"]);
    if let Some(at) = present.iter().position(|f| f.xml_type == "OPR_EXEC") {
        if line.operands.len() + 1 == present.len() {
            word.put(&present[at].field, u64::from(EXEC_LO_CODE))?;
            present.remove(at);
        }
    }
    if line.operands.len() != present.len() {
        return Err(format!(
            "{} operands, not {}",
            line.operands.len(),
            present.len()
        ));
    }
    for (f, o) in present.iter().zip(&line.operands) {
        let value = match f.field.as_str() {
            "vdst" if f.xml_type == "OPR_VGPR" => register(o, OperandKind::V, dwords(f))?,
            "vdst" if f.xml_type == "OPR_ACCVGPR" => register(o, OperandKind::A, dwords(f))?,
            "vdst" | "sdst" => register(o, OperandKind::S, dwords(f))?,
            _ => source(word, f, o)?,
        };
        word.put(&f.field, u64::from(value))?;
    }
    Ok(())
}

/// VOP3 ops accepting `op_sel` across CDNA 3 and CDNA 4 (verified against `llvm-mc`).
pub(super) const OPSEL_OPS: [(&str, u32); 64] = [
    ("v_add_i16", 0b1011),
    ("v_alignbit_b32", 0b1111),
    ("v_alignbyte_b32", 0b1111),
    ("v_ashr_pk_i8_i32", 0b1111),
    ("v_ashr_pk_u8_i32", 0b1111),
    ("v_bitop3_b16", 0b1111),
    ("v_cvt_pk_bf8_f32", 0b1011),
    ("v_cvt_pk_fp8_f32", 0b1011),
    ("v_cvt_pknorm_i16_f16", 0b1011),
    ("v_cvt_pknorm_u16_f16", 0b1011),
    ("v_cvt_scalef32_f16_bf8", 0b1011),
    ("v_cvt_scalef32_f16_fp8", 0b1011),
    ("v_cvt_scalef32_f32_bf8", 0b1011),
    ("v_cvt_scalef32_f32_fp8", 0b1011),
    ("v_cvt_scalef32_pk_bf16_bf8", 0b1011),
    ("v_cvt_scalef32_pk_bf16_fp4", 0b1011),
    ("v_cvt_scalef32_pk_bf16_fp8", 0b1011),
    ("v_cvt_scalef32_pk_bf8_bf16", 0b1011),
    ("v_cvt_scalef32_pk_bf8_f16", 0b1011),
    ("v_cvt_scalef32_pk_bf8_f32", 0b1111),
    ("v_cvt_scalef32_pk_f16_bf8", 0b1011),
    ("v_cvt_scalef32_pk_f16_fp4", 0b1011),
    ("v_cvt_scalef32_pk_f16_fp8", 0b1011),
    ("v_cvt_scalef32_pk_f32_bf8", 0b1011),
    ("v_cvt_scalef32_pk_f32_fp4", 0b1011),
    ("v_cvt_scalef32_pk_f32_fp8", 0b1011),
    ("v_cvt_scalef32_pk_fp4_bf16", 0b1111),
    ("v_cvt_scalef32_pk_fp4_f16", 0b1111),
    ("v_cvt_scalef32_pk_fp4_f32", 0b1111),
    ("v_cvt_scalef32_pk_fp8_bf16", 0b1011),
    ("v_cvt_scalef32_pk_fp8_f16", 0b1011),
    ("v_cvt_scalef32_pk_fp8_f32", 0b1111),
    ("v_cvt_scalef32_sr_bf8_bf16", 0b1111),
    ("v_cvt_scalef32_sr_bf8_f16", 0b1111),
    ("v_cvt_scalef32_sr_bf8_f32", 0b1111),
    ("v_cvt_scalef32_sr_fp8_bf16", 0b1111),
    ("v_cvt_scalef32_sr_fp8_f16", 0b1111),
    ("v_cvt_scalef32_sr_fp8_f32", 0b1111),
    ("v_cvt_scalef32_sr_pk_fp4_bf16", 0b1111),
    ("v_cvt_scalef32_sr_pk_fp4_f16", 0b1111),
    ("v_cvt_scalef32_sr_pk_fp4_f32", 0b1111),
    ("v_cvt_sr_bf16_f32", 0b1011),
    ("v_cvt_sr_bf8_f32", 0b1111),
    ("v_cvt_sr_f16_f32", 0b1011),
    ("v_cvt_sr_fp8_f32", 0b1111),
    ("v_div_fixup_f16", 0b1111),
    ("v_fma_f16", 0b1111),
    ("v_mad_f16", 0b1111),
    ("v_mad_i16", 0b1111),
    ("v_mad_i32_i16", 0b1111),
    ("v_mad_u16", 0b1111),
    ("v_mad_u32_u16", 0b1111),
    ("v_max3_f16", 0b1111),
    ("v_max3_i16", 0b1111),
    ("v_max3_u16", 0b1111),
    ("v_med3_f16", 0b1111),
    ("v_med3_i16", 0b1111),
    ("v_med3_u16", 0b1111),
    ("v_min3_f16", 0b1111),
    ("v_min3_i16", 0b1111),
    ("v_min3_u16", 0b1111),
    ("v_pack_b32_f16", 0b1011),
    ("v_pk_fmac_f16_e64", 0b1011),
    ("v_sub_i16", 0b1011),
];

pub(super) fn opsel_bits(name: &str) -> u32 {
    OPSEL_OPS
        .iter()
        .find(|(m, _)| *m == name)
        .map_or(0, |o| o.1)
}

pub(super) fn opsel_len(name: &str, nsrc: usize) -> usize {
    if matches!(
        name,
        "v_cvt_sr_fp8_f32"
            | "v_cvt_sr_bf8_f32"
            | "v_cvt_scalef32_pk_fp4_bf16"
            | "v_cvt_scalef32_pk_fp4_f16"
    ) {
        4
    } else {
        nsrc + 1
    }
}

pub(super) fn vop3_takes_clamp_omod(name: &str) -> bool {
    !name.starts_with("v_cvt_scalef32_")
        && !matches!(
            name,
            "v_cvt_sr_bf16_f32"
                | "v_cvt_sr_f16_f32"
                | "v_ashr_pk_i8_i32"
                | "v_ashr_pk_u8_i32"
                | "v_bitop3_b16"
                | "v_bitop3_b32"
                | "v_permlane16_swap_b32"
                | "v_permlane16_swap_b32_e64"
                | "v_permlane32_swap_b32"
                | "v_permlane32_swap_b32_e64"
                | "v_prng_b32"
                | "v_prng_b32_e64"
        )
}

fn vop3_opsel(word: &mut Word<'_>, op: &Op, name: &str, line: &Line) -> Refusal {
    let allowed = opsel_bits(name);
    if allowed == 0 {
        return Ok(());
    }
    let Some(given) = line.modifiers.take("op_sel") else {
        return Ok(());
    };
    let nsrc = fields(op, &["src0", "src1", "src2"]).len();
    let len = opsel_len(name, nsrc);
    let ModValue::List(bits) = given else {
        return Err(format!("op_sel: a list of {len} bits"));
    };
    if bits.len() != len || bits.iter().any(|b| !(0..=1).contains(b)) {
        return Err(format!("op_sel: a list of {len} bits"));
    }
    let value = bits.iter().enumerate().fold(0u32, |v, (j, b)| {
        let bit = if j + 1 == len && len < 4 { 3 } else { j };
        v | (*b as u32) << bit
    });
    if value & !allowed != 0 {
        return Err(format!(
            "op_sel: {name} reads OPSEL bits 0x{allowed:x} only"
        ));
    }
    word.put("opsel", u64::from(value))
}

/// Sign modifiers `(neg, abs)` for VOP3/VOP3_SDST/VOP3SD/DPP16 across CDNA 3 and CDNA 4.
pub(super) fn signs_of(name: &str, class: &str, field: &OpOperand) -> (bool, bool) {
    if name.contains("_pk32_") || name.contains("_2xpk16_") {
        return (false, false);
    }
    if matches!(
        name,
        "v_cmp_class_f16_e64" | "v_cmpx_class_f16_e64" | "v_ldexp_f16_e64"
    ) && field.field != "src0"
    {
        return (false, false);
    }
    let float = is_float_fmt(&field.format);
    let cndmask = name == "v_cndmask_b32_e64" && (field.field == "src0" || field.field == "src1");
    let neg = float || cndmask;
    let abs = neg && class != "VOP3SD";
    (neg, abs)
}

fn bit_modifier(line: &Line, key: &str) -> Result<u64, String> {
    match int_modifier(line, key)? {
        None | Some(0) => Ok(0),
        Some(1) => Ok(1),
        Some(v) => Err(format!("{key}:{v}: expected 0 or 1")),
    }
}

fn vop3_permlane_swap(word: &mut Word<'_>, line: &Line) -> Refusal {
    if let Some(o) = line.operands.iter().find(|o| o.neg || o.abs) {
        return Err(format!("`{}`: no neg or abs here", o.text));
    }
    let bc = bit_modifier(line, "bound_ctrl")?;
    let fi = bit_modifier(line, "fi")?;
    let opsel = fi | (bc << 1);
    if opsel != 0 {
        word.put("opsel", opsel)?;
    }
    Ok(())
}

fn vop3_bitop3(word: &mut Word<'_>, op: &Op, name: &str, line: &Line) -> Refusal {
    if let Some(o) = line.operands.iter().find(|o| o.neg || o.abs) {
        return Err(format!("`{}`: no neg or abs on {name}", o.text));
    }
    let b = int_modifier(line, "bitop3")?.unwrap_or(0);
    if !(0..=255).contains(&b) {
        return Err(format!("bitop3 {b}: 0..255"));
    }
    let neg = (b & 7) as u64;
    let abs = ((b >> 3) & 7) as u64;
    let omod = ((b >> 6) & 3) as u64;
    if neg != 0 {
        word.put("neg", neg)?;
    }
    if abs != 0 {
        word.put("abs", abs)?;
    }
    if omod != 0 {
        word.put("omod", omod)?;
    }
    vop3_opsel(word, op, name, line)
}

fn vop3_signs_and_clamp(word: &mut Word<'_>, op: &Op, name: &str, line: &Line) -> Refusal {
    let mut present = fields(op, &["vdst", "sdst", "src0", "src1", "src2"]);
    if let Some(at) = present.iter().position(|f| f.xml_type == "OPR_EXEC") {
        if line.operands.len() + 1 == present.len() {
            present.remove(at);
        }
    }
    let (mut neg, mut abs) = (0u64, 0u64);
    for (f, o) in present.into_iter().zip(&line.operands) {
        if !o.neg && !o.abs {
            continue;
        }
        let (takes_neg, takes_abs) = signs_of(name, &op.class, f);
        let i = match f.field.as_str() {
            "src0" => 0,
            "src1" => 1,
            "src2" => 2,
            _ => return Err(format!("`{}`: no neg or abs on a destination", o.text)),
        };
        if (o.neg && !takes_neg) || (o.abs && !takes_abs) {
            let what = if o.abs && !takes_abs { "abs" } else { "neg" };
            return Err(format!(
                "`{}`: {name} takes no {what} on {}",
                o.text, f.field
            ));
        }
        neg |= u64::from(o.neg) << i;
        abs |= u64::from(o.abs) << i;
    }
    if neg != 0 {
        word.put("neg", neg)?;
    }
    if abs != 0 {
        word.put("abs", abs)?;
    }
    if !vop3_takes_clamp_omod(name) {
        return Ok(());
    }
    if flag_modifier(line, "clamp")? != 0 {
        word.put("clmp", 1)?;
    }
    if word.encoding.field("omod").is_some() {
        let mul = int_modifier(line, "mul")?;
        let div = int_modifier(line, "div")?;
        let omod = match (mul, div) {
            (None, None) => 0,
            (Some(2), None) => 1,
            (Some(4), None) => 2,
            (None, Some(2)) => 3,
            (Some(_), Some(_)) => return Err("cannot combine mul and div".into()),
            (Some(v), None) => return Err(format!("mul:{v}: expected mul:2 or mul:4")),
            (None, Some(v)) => return Err(format!("div:{v}: expected div:2")),
        };
        if omod != 0 {
            word.put("omod", omod)?;
        }
    }
    Ok(())
}

/// VOP3P packed rules on gfx942: `(masks[op_sel, op_sel_hi, neg_lo, neg_hi], clamp, hi_default, signs)`.
pub(super) fn packed_rules(m: &str, nsrc: usize) -> ([u64; 4], bool, u64, bool) {
    let src_mask = (1u64 << nsrc) - 1;
    if m.starts_with("v_accvgpr_") {
        ([0, 0, 0, 0], false, 7, false)
    } else if m.starts_with("v_fma_mix") {
        ([7, 7, 0, 0], true, 0, true)
    } else if m.starts_with("v_dot") {
        ([0, 0, 7, 7], true, 7, false)
    } else {
        // v_pk_* (2-src -> mask 3, 3-src -> mask 7)
        ([src_mask, src_mask, src_mask, src_mask], true, 7, false)
    }
}

fn packed(word: &mut Word<'_>, op: &Op, mnemonic: &str, line: &Line) -> Refusal {
    let nsrc = fields(op, &["src0", "src1", "src2"]).len();
    let (masks, clamp, hi_default, takes_signs) = packed_rules(mnemonic, nsrc);
    if word.literal.is_some() {
        return Err(format!("no literal in VOP3P on {}", word.target));
    }
    let mut sign_neg = 0u64;
    let mut sign_abs = 0u64;
    let present = fields(op, &["vdst", "src0", "src1", "src2"]);
    for (f, o) in present.into_iter().zip(&line.operands) {
        if !o.neg && !o.abs {
            continue;
        }
        if !takes_signs {
            return Err(format!("`{}`: no neg or abs here", o.text));
        }
        let i = match f.field.as_str() {
            "src0" => 0,
            "src1" => 1,
            "src2" => 2,
            _ => return Err(format!("`{}`: no neg or abs on a destination", o.text)),
        };
        sign_neg |= u64::from(o.neg) << i;
        sign_abs |= u64::from(o.abs) << i;
    }

    let mut values = [None; 4];
    for (k, key) in ["op_sel", "op_sel_hi", "neg_lo", "neg_hi"]
        .iter()
        .enumerate()
    {
        let Some(given) = line.modifiers.take(key) else {
            continue;
        };
        let ModValue::List(bits) = given else {
            return Err(format!("{key}: a list of {nsrc} bits"));
        };
        let past = bits.iter().skip(nsrc).any(|b| *b != 0);
        let shape = (1..=4).contains(&bits.len()) && bits.iter().all(|b| (0..=1).contains(b));
        if masks[k] == 0 || !shape || past {
            return Err(format!("{key}: not taken as given"));
        }
        let v = bits
            .iter()
            .enumerate()
            .fold(0u64, |v, (j, b)| v | (*b as u64) << j);
        if v & !masks[k] != 0 {
            return Err(format!("{key}: a bit this op does not take"));
        }
        values[k] = Some(v);
    }
    let hi = values[1].unwrap_or(hi_default);
    let hi2 = if nsrc == 3 {
        (hi >> 2) & 1
    } else {
        (hi_default >> 2) & 1
    };
    word.put("opsel_hi", hi & 3)?;
    word.put("opsel_hi2", hi2)?;
    if let Some(v) = values[0] {
        word.put("opsel", v)?;
    }
    let neg = values[2].unwrap_or(0) | sign_neg;
    let neg_hi = values[3].unwrap_or(0) | sign_abs;
    if neg != 0 {
        word.put("neg", neg)?;
    }
    if neg_hi != 0 {
        word.put("neg_hi", neg_hi)?;
    }
    if flag_modifier(line, "clamp")? != 0 {
        if !clamp {
            return Err("clamp: not taken".into());
        }
        word.put("clmp", 1)?;
    }
    Ok(())
}

/// Register count in dwords for an `f8f6f4` MFMA `src0` (`cbsz`) or `src1` (`blgp`) tuple:
/// `2 | 3` (FP6 / BF6) -> 6 dwords, `4` (FP4) -> 4 dwords, `0 | 1 | 5..7` (FP8 / BF8) -> 8 dwords.
pub(super) fn f8f6f4_dwords(sel: u64) -> u32 {
    match sel {
        2 | 3 => 6,
        4 => 4,
        _ => 8,
    }
}

/// Matrix ops (`VOP3P_MFMA`): `v_mfma_*` and `v_smfmac_*`.
fn mfma(word: &mut Word<'_>, op: &Op, mnemonic: &str, line: &Line) -> Refusal {
    let present = fields(op, &["vdst", "src0", "src1", "src2"]);
    count(line, present.len())?;
    let smfmac = mnemonic.starts_with("v_smfmac_");
    let f8f6f4 = mnemonic.ends_with("_f8f6f4");

    let cbsz_opt = int_modifier(line, "cbsz")?;
    if let Some(cbsz) = cbsz_opt {
        if !(0..8).contains(&cbsz) {
            return Err(format!("cbsz {cbsz}: 0..7"));
        }
        word.put("cbsz", cbsz as u64)?;
    }
    if !f8f6f4 {
        if let Some(abid) = int_modifier(line, "abid")? {
            if !(0..16).contains(&abid) {
                return Err(format!("abid {abid}: 0..15"));
            }
            word.put("abid", abid as u64)?;
        }
    }
    let mut blgp_val = 0u64;
    if mnemonic.starts_with("v_mfma_f64_") {
        if int_modifier(line, "blgp")?.is_some() {
            return Err("blgp: not valid on f64 MFMA (use neg:[s0,s1,s2])".into());
        }
        if let Some(given) = line.modifiers.take("neg") {
            let ModValue::List(bits) = given else {
                return Err("neg: expected a list of 3 bits".into());
            };
            if bits.is_empty() || bits.len() > 3 || bits.iter().any(|b| !(0..=1).contains(b)) {
                return Err("neg: expected 1..3 binary bits".into());
            }
            let mask = bits
                .iter()
                .enumerate()
                .fold(0u64, |v, (j, b)| v | (*b as u64) << j);
            word.put("blgp", mask)?;
        }
    } else if let Some(blgp) = int_modifier(line, "blgp")? {
        if smfmac || !(0..8).contains(&blgp) {
            return Err(format!("blgp {blgp}: not valid here"));
        }
        blgp_val = blgp as u64;
        word.put("blgp", blgp_val)?;
    }

    let (vdst, cd_acc) = av_register(&line.operands[0], dwords(present[0]))?;
    word.put("vdst", u64::from(vdst))?;
    word.put("acc_cd", u64::from(cd_acc))?;

    let mut acc_ab = 0u64;
    let ab_sels = [cbsz_opt.unwrap_or(0) as u64, blgp_val];
    for (idx, (&f, o)) in present[1..3].iter().zip(&line.operands[1..3]).enumerate() {
        let w = if f8f6f4 {
            f8f6f4_dwords(ab_sels[idx])
        } else {
            dwords(f)
        };
        let (reg, is_acc) = av_register(o, w)?;
        word.put(&f.field, 256 + u64::from(reg))?;
        acc_ab |= u64::from(is_acc) << idx;
    }
    word.put("acc", acc_ab)?;

    let f2 = present[3];
    let o2 = &line.operands[3];
    let w2 = dwords(f2);
    let src2_code = if smfmac {
        // v_smfmac_* src2 is always a VGPR index vector (OPR_SRC_VGPR).
        256 + register(o2, OperandKind::V, w2)?
    } else {
        match o2.kind {
            OperandKind::V | OperandKind::A => {
                let (reg, is_acc) = av_register(o2, w2)?;
                if is_acc != cd_acc {
                    return Err(format!(
                        "`{}`: MFMA src2 register file must match vdst",
                        o2.text
                    ));
                }
                256 + reg
            }
            OperandKind::Int | OperandKind::Float => constant(word, f2, o2, w2, false)?,
            _ => return Err(format!("`{}`: invalid MFMA src2 operand", o2.text)),
        }
    };
    word.put("src2", u64::from(src2_code))
}

/// 128-bit MX-scaled matrix ops (`VOP3PX2`): `v_mfma_scale_f32_{16x16x128,32x32x64}_f8f6f4`.
fn mfma_scale(word: &mut Word<'_>, op: &Op, line: &Line) -> Refusal {
    let present = fields(
        op,
        &["vdst", "src0", "src1", "src2", "scale_src0", "scale_src1"],
    );
    count(line, present.len())?;

    let cbsz = int_modifier(line, "cbsz")?.unwrap_or(0);
    if !(0..8).contains(&cbsz) {
        return Err(format!("cbsz {cbsz}: 0..7"));
    }
    if cbsz != 0 {
        word.put("cbsz", cbsz as u64)?;
    }
    let blgp = int_modifier(line, "blgp")?.unwrap_or(0);
    if !(0..8).contains(&blgp) {
        return Err(format!("blgp {blgp}: 0..7"));
    }
    if blgp != 0 {
        word.put("blgp", blgp as u64)?;
    }

    for (key, field_name) in [("op_sel", "opsel"), ("op_sel_hi", "opsel_hi")] {
        let Some(given) = line.modifiers.take(key) else {
            continue;
        };
        let ModValue::List(bits) = given else {
            return Err(format!("{key}: a list of 3 bits"));
        };
        if bits.len() != 3 || bits.iter().any(|b| !(0..=1).contains(b)) {
            return Err(format!("{key}: a list of 3 bits"));
        }
        // the third bit selects nothing (only the two scales have selects); it is kept
        // where code sets it: op_sel's in opsel bit 2, op_sel_hi's in opsel_hi2
        let v = (bits[0] as u64) | ((bits[1] as u64) << 1);
        let (v, third) = match field_name {
            "opsel" => (v | ((bits[2] as u64) << 2), 0),
            _ => (v, bits[2] as u64),
        };
        if v != 0 {
            word.put(field_name, v)?;
        }
        if third != 0 {
            word.put("opsel_hi2", third)?;
        }
    }

    let (vdst, cd_acc) = av_register(&line.operands[0], dwords(present[0]))?;
    word.put("vdst", u64::from(vdst))?;
    word.put("acc_cd", u64::from(cd_acc))?;

    let mut acc_ab = 0u64;
    let ab_sels = [cbsz as u64, blgp as u64];
    for (idx, (&f, o)) in present[1..3].iter().zip(&line.operands[1..3]).enumerate() {
        let (reg, is_acc) = av_register(o, f8f6f4_dwords(ab_sels[idx]))?;
        word.put(&f.field, 256 + u64::from(reg))?;
        acc_ab |= u64::from(is_acc) << idx;
    }
    word.put("acc", acc_ab)?;

    let f2 = present[3];
    let o2 = &line.operands[3];
    let w2 = dwords(f2);
    let src2_code = match o2.kind {
        OperandKind::V | OperandKind::A => {
            let (reg, is_acc) = av_register(o2, w2)?;
            if is_acc != cd_acc {
                return Err(format!(
                    "`{}`: MFMA src2 register file must match vdst",
                    o2.text
                ));
            }
            256 + reg
        }
        OperandKind::Int | OperandKind::Float => constant(word, f2, o2, w2, false)?,
        _ => return Err(format!("`{}`: invalid MFMA src2 operand", o2.text)),
    };
    word.put("src2", u64::from(src2_code))?;

    for (&f, o) in present[4..6].iter().zip(&line.operands[4..6]) {
        let reg = register(o, OperandKind::V, 1)?;
        word.put(&f.field, 256 + u64::from(reg))?;
    }
    Ok(())
}

/// DPP16 (`VOP1_DPP16`, `VOP2_DPP16`).
fn dpp(t: &CdnaTarget, mnemonic: &str, line: &Line) -> Result<Vec<u8>, String> {
    let base = mnemonic.strip_suffix("_dpp").expect("a _dpp mnemonic");
    if !t.rows.contains(mnemonic) {
        return Err(format!("{mnemonic}: not a DPP form"));
    }
    let short_name = format!("{base}_e32");
    let op = (t.isa.ops.get(&short_name))
        .filter(|op| matches!(op.class.as_str(), "VOP1" | "VOP2"))
        .ok_or_else(|| format!("{mnemonic}: DPP is VOP1 and VOP2 only"))?;
    let by_field = short_operands(&op.class, base, &line.operands)?;
    // Verify shape ignoring neg/abs on sources
    let unsigned_ops: Vec<Operand> = line
        .operands
        .iter()
        .cloned()
        .map(|mut o| {
            o.neg = false;
            o.abs = false;
            o
        })
        .collect();
    if !fits_shape(op, base, &unsigned_ops) {
        return Err("the operands do not fit the DPP form".into());
    }
    let class = format!("{}_DPP16", op.class);
    let encoding = t
        .isa
        .encodings
        .get(&class)
        .ok_or_else(|| format!("no class {class}"))?;
    let mut word = Word::new(t.spec.name, &class, encoding, op.opcode)?;
    word.put("src0", 0xFA)?;
    for (name, o) in by_field {
        let f = op.operand(name).ok_or_else(|| format!("no field {name}"))?;
        let field = if name == "src0" { "vsrc0" } else { name };
        let file = if f.xml_type.contains("ACCVGPR") {
            OperandKind::A
        } else {
            OperandKind::V
        };
        if (o.neg || o.abs) && name == "vdst" {
            return Err(format!("`{}`: no neg or abs on vdst", o.text));
        }
        if o.neg || o.abs {
            let e64 = format!("{base}_e64");
            let sign_ok = if let Some(wop) = t.isa.ops.get(&e64) {
                let sname = if name == "vsrc1" { "src1" } else { "src0" };
                wop.operand(sname)
                    .map_or((false, false), |sf| signs_of(&e64, &wop.class, sf))
            } else {
                let float = is_float_fmt(&f.format);
                (float, float)
            };
            if (o.neg && !sign_ok.0) || (o.abs && !sign_ok.1) {
                return Err(format!("`{}`: no neg or abs here", o.text));
            }
            let prefix = if name == "vsrc1" { "src1" } else { "src0" };
            if o.neg {
                word.put(&format!("{prefix}_neg"), 1)?;
            }
            if o.abs {
                word.put(&format!("{prefix}_abs"), 1)?;
            }
        }
        word.put(field, u64::from(register(o, file, dwords(f))?))?;
    }
    word.put("dpp", u64::from(dpp_code(line)?))?;
    let mask = |key| -> Result<u64, String> {
        let v = int_modifier(line, key)?.unwrap_or(0xF);
        if !(0..16).contains(&v) {
            return Err(format!("{key} {v}: 0..15"));
        }
        Ok(v as u64)
    };
    word.put("row_mask", mask("row_mask")?)?;
    word.put("bank_mask", mask("bank_mask")?)?;
    word.put("bc", flag_modifier(line, "bound_ctrl")?)?;
    Ok(word.bytes())
}

/// SDWA (`VOP1_SDWA`, `VOP2_SDWA`) of the plain shapes `d, s0` and
/// `d, s0, s1` (CDNA4 13.3.7): a source is a VGPR, or (its S bit set) a
/// scalar register or inline constant, no literal; neg / abs on a float
/// source, `sext(...)` on an integer one; clamp; the selections by name,
/// absent ones DWORD and dst_unused UNUSED_PRESERVE as llvm-mc takes them.
fn sdwa(t: &CdnaTarget, mnemonic: &str, line: &Line) -> Result<Vec<u8>, String> {
    let base = mnemonic.strip_suffix("_sdwa").expect("an _sdwa mnemonic");
    if !t.rows.contains(mnemonic) {
        return Err(format!("{mnemonic}: not an SDWA form"));
    }
    let short_name = format!("{base}_e32");
    let op = (t.isa.ops.get(&short_name))
        .filter(|op| matches!(op.class.as_str(), "VOP1" | "VOP2" | "VOPC"))
        .ok_or_else(|| format!("{mnemonic}: thin writes SDWA for VOP1, VOP2 and VOPC only"))?;
    let vopc = op.class == "VOPC";
    let two = op.operand("vsrc1").is_some();
    let carry = base == "v_cndmask_b32";
    let plain = vopc
        || carry
        || (op.operand("vdst").is_some_and(|f| f.bits <= 32)
            && op.operand("src0").is_some_and(|f| f.bits <= 32)
            && op.operands.len() == 2 + usize::from(two));
    if !plain {
        return Err(format!(
            "{mnemonic}: thin writes SDWA for plain VOP1 / VOP2 shapes only"
        ));
    }
    count(line, 2 + usize::from(two) + usize::from(carry))?;
    if carry && !matches!(line.operands[3].name.as_deref(), Some("vcc")) {
        return Err(format!(
            "`{}`: v_cndmask's mask is vcc",
            line.operands[3].text
        ));
    }
    let class = if vopc {
        "VOPC_SDWA_SDST".to_owned()
    } else {
        format!("{}_SDWA", op.class)
    };
    let encoding = (t.isa.encodings.get(&class)).ok_or_else(|| format!("no class {class}"))?;
    let mut word = Word::new(t.spec.name, &class, encoding, op.opcode)?;
    word.put("src0", 0xF9)?;
    let d = &line.operands[0];
    if d.neg || d.abs || d.sext {
        return Err(format!("`{}`: no modifier on the destination", d.text));
    }
    if !vopc {
        word.put("vdst", u64::from(register(d, OperandKind::V, 1)?))?;
    } else if matches!(d.name.as_deref(), Some("vcc")) {
    } else {
        word.put("sdst", u64::from(register(d, OperandKind::S, 2)?))?;
        word.put("sd", 1)?;
    }
    let src0 = op.operand("src0").ok_or("no src0")?;
    for (k, (field, prefix, s)) in [("vsrc0", "src0", "s0"), ("vsrc1", "src1", "s1")]
        .into_iter()
        .take(1 + usize::from(two))
        .enumerate()
    {
        let o = &line.operands[k + 1];
        let fmt = op
            .operand(if k == 0 { "src0" } else { "vsrc1" })
            .map_or("", |f| f.format.as_str());
        let float = is_float_fmt(fmt);
        if ((o.neg || o.abs) && !float) || (o.sext && float) {
            return Err(format!(
                "`{}`: neg / abs on a float source, sext on an integer one",
                o.text
            ));
        }
        let mut plain = o.clone();
        (plain.neg, plain.abs, plain.sext) = (false, false, false);
        let code = source(&mut word, src0, &plain)?;
        if code == 255 || word.literal.is_some() {
            return Err(format!("`{}`: no literal in SDWA", o.text));
        }
        if code >= 256 {
            word.put(field, u64::from(code - 256))?;
        } else {
            word.put(field, u64::from(code))?;
            word.put(s, 1)?;
        }
        for (on, f) in [(o.neg, "neg"), (o.abs, "abs"), (o.sext, "sext")] {
            if on {
                word.put(&format!("{prefix}_{f}"), 1)?;
            }
        }
    }
    let sel = |key: &str, default: i128, max: i128| -> Result<u64, String> {
        let v = int_modifier(line, key)?.unwrap_or(default);
        if !(0..=max).contains(&v) {
            return Err(format!("{key} {v}: out of range"));
        }
        Ok(v as u64)
    };
    if !vopc {
        word.put("dst_sel", sel("dst_sel", 6, 6)?)?;
        word.put("dst_unused", sel("dst_unused", 2, 2)?)?;
        word.put("clmp", flag_modifier(line, "clamp")?)?;
    }
    word.put("src0_sel", sel("src0_sel", 6, 6)?)?;
    if two {
        word.put("src1_sel", sel("src1_sel", 6, 6)?)?;
    }
    Ok(word.bytes())
}

fn dpp_code(line: &Line) -> Result<u32, String> {
    let mut controls = Vec::new();
    if let Some(given) = line.modifiers.take("quad_perm") {
        match given {
            ModValue::List(l) if l.len() == 4 && l.iter().all(|x| (0..4).contains(x)) => {
                controls.push(
                    l.iter()
                        .enumerate()
                        .fold(0u32, |v, (i, x)| v | (*x as u32) << (2 * i)),
                );
            }
            _ => return Err("quad_perm: four selectors 0..3".into()),
        }
    }
    for key in [
        "row_shl",
        "row_shr",
        "row_ror",
        "row_newbcast",
        "row_bcast",
        "wave_shl",
        "wave_rol",
        "wave_shr",
        "wave_ror",
    ] {
        if let Some(given) = line.modifiers.take(key) {
            let ModValue::Int(v) = given else {
                return Err(format!("{key}: an integer"));
            };
            let code = u32::from(dpp16_control(&format!("{key}:{v}"))?);
            controls.push(code);
        }
    }
    for (key, code) in [("row_mirror", 0x140u32), ("row_half_mirror", 0x141u32)] {
        if line.modifiers.take(key).is_some() {
            controls.push(code);
        }
    }
    match controls.as_slice() {
        [one] => Ok(*one),
        _ => Err("exactly one DPP control".into()),
    }
}

fn cache_flags(word: &mut Word<'_>, line: &Line) -> Refusal {
    for key in ["sc0", "sc1", "nt"] {
        if flag_modifier(line, key)? != 0 {
            word.put(key, 1)?;
        }
    }
    Ok(())
}

/// `FLAT`, `GLOBAL`, and `SCRATCH` memory ops.
fn flat_family(word: &mut Word<'_>, op: &Op, mnemonic: &str, line: &Line) -> Refusal {
    let class = op.class.as_str();
    let (dst, data) = (op.operand("vdst"), op.operand("data"));
    let ops = &line.operands;

    let mut acc_seen: Option<bool> = None;
    let mut check_acc = |is_acc: bool| -> Refusal {
        if let Some(prev) = acc_seen {
            if prev != is_acc {
                return Err("vdst and data must use the same register file (v or a)".into());
            }
        }
        acc_seen = Some(is_acc);
        Ok(())
    };

    if class == "FLAT" {
        let (d, addr, v) = match (dst, data, ops.as_slice()) {
            (Some(_), Some(_), [d, a, v]) => (Some(d), Some(a), Some(v)),
            (Some(_), Some(_), [a, v]) if mnemonic.contains("atomic") => (None, Some(a), Some(v)),
            (Some(_), None, [d, a]) => (Some(d), Some(a), None),
            (None, Some(_), [a, v]) => (None, Some(a), Some(v)),
            (None, None, []) => (None, None, None),
            _ => return Err(format!("{} operands", ops.len())),
        };
        let has_sc0 = line.modifiers.iter().any(|(k, _)| k == "sc0");
        if d.is_some() && mnemonic.contains("atomic") && !has_sc0 {
            return Err("returning flat atomic requires sc0".into());
        }
        if d.is_none() && mnemonic.contains("atomic") && has_sc0 {
            return Err("non-returning flat atomic cannot set sc0".into());
        }
        if let (Some(d), Some(f)) = (d, dst) {
            let (r, is_acc) = av_register(d, dwords(f))?;
            check_acc(is_acc)?;
            word.put("vdst", u64::from(r))?;
        }
        if let (Some(v), Some(f)) = (v, data) {
            let (r, is_acc) = av_register(v, dwords(f))?;
            check_acc(is_acc)?;
            word.put("data", u64::from(r))?;
        }
        if let Some(a) = addr {
            word.put("addr", u64::from(register(a, OperandKind::V, 2)?))?;
        }
        if acc_seen == Some(true) {
            word.put("acc", 1)?;
        }
        let off = int_modifier(line, "offset")?.unwrap_or(0);
        if !(0..4096).contains(&off) {
            return Err(format!("offset {off}: 0..4095 for flat"));
        }
        word.put("offset", off as u64)?;
        return cache_flags(word, line);
    }

    // GLOBAL and SCRATCH
    let (d, addr, v, saddr) = match (dst, data, ops.as_slice()) {
        (Some(_), Some(_), [d, a, v, s]) => (Some(d), Some(a), Some(v), Some(s)),
        (Some(_), Some(_), [a, v, s]) if mnemonic.contains("atomic") => {
            (None, Some(a), Some(v), Some(s))
        }
        (Some(_), None, [d, a, s]) => (Some(d), Some(a), None, Some(s)),
        (None, Some(_), [a, v, s]) => (None, Some(a), Some(v), Some(s)),
        // global_load_lds_* / scratch_load_lds_* (2 operands: addr, saddr)
        (None, None, [a, s]) => (None, Some(a), None, Some(s)),
        // global_wb* / global_inv* (0 operands)
        (None, None, []) => (None, None, None, None),
        _ => return Err(format!("{} operands", ops.len())),
    };
    let has_sc0 = line.modifiers.iter().any(|(k, _)| k == "sc0");
    if d.is_some() && mnemonic.contains("atomic") && !has_sc0 {
        return Err(format!("returning {mnemonic} requires sc0"));
    }
    if d.is_none() && mnemonic.contains("atomic") && has_sc0 {
        return Err(format!("non-returning {mnemonic} cannot set sc0"));
    }
    if let (Some(d), Some(f)) = (d, dst) {
        let (r, is_acc) = av_register(d, dwords(f))?;
        check_acc(is_acc)?;
        word.put("vdst", u64::from(r))?;
    }
    if let (Some(v), Some(f)) = (v, data) {
        let (r, is_acc) = av_register(v, dwords(f))?;
        check_acc(is_acc)?;
        word.put("data", u64::from(r))?;
    }
    if acc_seen == Some(true) {
        word.put("acc", 1)?;
    }
    if let (Some(addr), Some(saddr)) = (addr, saddr) {
        if class == "GLOBAL" {
            if saddr.kind == OperandKind::Off {
                word.put("saddr", u64::from(SADDR_OFF))?;
                word.put("addr", u64::from(register(addr, OperandKind::V, 2)?))?;
            } else {
                let s = register(saddr, OperandKind::S, 2)?;
                if s >= SADDR_OFF {
                    return Err(format!("`{}`: invalid global saddr", saddr.text));
                }
                word.put("saddr", u64::from(s))?;
                word.put("addr", u64::from(register(addr, OperandKind::V, 1)?))?;
            }
        } else {
            // SCRATCH: vaddr is `off` (sve=0) or 1-dword VGPR (sve=1); saddr is `off` (0x7f) or 1-dword SGPR.
            if addr.kind == OperandKind::Off {
                word.put("sve", 0)?;
                word.put("addr", 0)?;
            } else {
                word.put("sve", 1)?;
                word.put("addr", u64::from(register(addr, OperandKind::V, 1)?))?;
            }
            if saddr.kind == OperandKind::Off {
                word.put("saddr", u64::from(SADDR_OFF))?;
            } else {
                let s = register(saddr, OperandKind::S, 1)?;
                if s >= SADDR_OFF {
                    return Err(format!("`{}`: invalid scratch saddr", saddr.text));
                }
                word.put("saddr", u64::from(s))?;
            }
        }
    } else if saddr.is_none() {
        word.put("saddr", 0)?;
    }
    let off = int_modifier(line, "offset")?.unwrap_or(0);
    if !(-4096..4096).contains(&off) {
        return Err(format!("offset {off}: -4096..4095"));
    }
    word.put("offset", (off & 0x1FFF) as u64)?;
    cache_flags(word, line)
}

pub(super) fn is_mubuf_lds_op(wide_lds_dma: bool, mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "buffer_load_ubyte"
            | "buffer_load_sbyte"
            | "buffer_load_ushort"
            | "buffer_load_sshort"
            | "buffer_load_dword"
            | "buffer_load_format_x"
    ) || (wide_lds_dma && matches!(mnemonic, "buffer_load_dwordx3" | "buffer_load_dwordx4"))
}

/// `MUBUF` buffer loads, stores, atomics, LDS DMA, and cache maintenance (`buffer_wbl2`, `buffer_inv`).
fn mubuf(word: &mut Word<'_>, op: &Op, mnemonic: &str, wide_lds_dma: bool, line: &Line) -> Refusal {
    let ops = &line.operands;
    if op.operands.is_empty() {
        // buffer_wbl2 / buffer_inv
        count(line, 0)?;
        word.put("soffset", 0)?;
        return cache_flags(word, line);
    }
    let Some(data_f) = op.operand("vdata") else {
        return Err(format!("{mnemonic}: buffer op without vdata"));
    };
    let lds = flag_modifier(line, "lds")?;
    let idxen = flag_modifier(line, "idxen")?;
    let offen = flag_modifier(line, "offen")?;
    let lds_ok = is_mubuf_lds_op(wide_lds_dma, mnemonic);
    let (vdata_opt, vaddr_op, rsrc_op, soff_op) = match (lds != 0, ops.as_slice()) {
        (true, [va, rs, so]) if lds_ok => (None, va, rs, so),
        (true, _) if !lds_ok => {
            return Err(format!(
                "{mnemonic}: lds is not supported on {}",
                word.target
            ));
        }
        (false, [vd, va, rs, so]) => (Some(vd), va, rs, so),
        _ => return Err(format!("{} operands", ops.len())),
    };
    if let Some(vd) = vdata_opt {
        let (reg, is_acc) = av_register(vd, dwords(data_f))?;
        word.put("vdata", u64::from(reg))?;
        if is_acc {
            word.put("acc", 1)?;
        }
    } else {
        word.put("lds", 1)?;
    }
    match (idxen + offen, vaddr_op.kind) {
        (0, OperandKind::Off) => {}
        (0, _) => return Err(format!("`{}`: `off` without idxen or offen", vaddr_op.text)),
        (n, _) => {
            word.put(
                "vaddr",
                u64::from(register(vaddr_op, OperandKind::V, n as u32)?),
            )?;
        }
    }
    word.put("idxen", idxen)?;
    word.put("offen", offen)?;
    let rsrc = register(rsrc_op, OperandKind::S, 4)?;
    word.put("srsrc", u64::from(rsrc / 4))?;

    let soff_dummy = OpOperand {
        field: "soffset".into(),
        xml_type: "OPR_SSRC_NOLIT".into(),
        format: "FMT_NUM_U32".into(),
        bits: 32,
    };
    let soff = source(word, &soff_dummy, soff_op)?;
    if soff >= 256 || soff == 255 {
        return Err(format!(
            "`{}`: invalid buffer soffset on {}",
            soff_op.text, word.target
        ));
    }
    word.put("soffset", u64::from(soff))?;
    let offset = int_modifier(line, "offset")?.unwrap_or(0);
    if !(0..4096).contains(&offset) {
        return Err(format!("offset {offset}: 0..4095"));
    }
    word.put("offset", offset as u64)?;
    cache_flags(word, line)
}

pub(super) fn is_ds_two_offset(mnemonic: &str) -> bool {
    mnemonic.starts_with("ds_read2")
        || mnemonic.starts_with("ds_write2")
        || mnemonic.contains("2addr")
}

/// `DS` (LDS and GDS).
fn ds(word: &mut Word<'_>, op: &Op, mnemonic: &str, line: &Line) -> Refusal {
    let present = fields(op, &["vdst", "addr", "data0", "data1"]);
    count(line, present.len())?;
    let mut acc_seen: Option<bool> = None;
    for (f, o) in present.into_iter().zip(&line.operands) {
        if f.field == "addr" || f.xml_type == "OPR_VGPR" {
            word.put(&f.field, u64::from(register(o, OperandKind::V, dwords(f))?))?;
        } else {
            let width = dwords(f);
            let (reg, is_acc) = if mnemonic == "ds_read_b96_tr_b6" && f.field == "vdst" {
                match o.kind {
                    OperandKind::V if o.count == width => (o.n, false),
                    OperandKind::A if o.count == width => (o.n, true),
                    _ => {
                        return Err(format!(
                            "`{}`: a {width}-dword VGPR or AGPR operand",
                            o.text
                        ))
                    }
                }
            } else {
                av_register(o, width)?
            };
            if let Some(prev) = acc_seen {
                if prev != is_acc {
                    return Err("DS data/vdst operands must share register file (v or a)".into());
                }
            }
            acc_seen = Some(is_acc);
            word.put(&f.field, u64::from(reg))?;
        }
    }
    if acc_seen == Some(true) {
        word.put("acc", 1)?;
    }
    let gds = flag_modifier(line, "gds")?;
    if mnemonic.starts_with("ds_gws_") && gds == 0 {
        return Err(format!("{mnemonic} requires gds"));
    }
    if gds != 0 {
        word.put("gds", 1)?;
    }
    if is_ds_two_offset(mnemonic) {
        for key in ["offset0", "offset1"] {
            let v = int_modifier(line, key)?.unwrap_or(0);
            if !(0..256).contains(&v) {
                return Err(format!("{key} {v}: 0..255"));
            }
            word.put(key, v as u64)?;
        }
        return Ok(());
    }
    let offset = int_modifier(line, "offset")?.unwrap_or(0);
    if !(0..65536).contains(&offset) {
        return Err(format!("offset {offset}: 0..65535"));
    }
    word.put("offset0", (offset & 0xFF) as u64)?;
    word.put("offset1", (offset >> 8) as u64)
}

fn select<'t>(t: &'t CdnaTarget, line: &Line) -> Result<(String, &'t Op), String> {
    let m = line.mnemonic.as_str();
    let ops = &t.isa.ops;
    let pick = |name: &str| ops.get(name).map(|op| (name.to_owned(), op));
    let found = if let Some(base) = m.strip_suffix("_e64") {
        pick(m).or_else(|| pick(base).filter(|(_, op)| op.class == "VOP3SD"))
    } else if m.ends_with("_e32") {
        pick(m)
    } else if let Some((short_name, short_op)) = pick(&format!("{m}_e32")) {
        if line.modifiers.is_empty() && fits_short(short_op, m, &line.operands) {
            Some((short_name, short_op))
        } else if let Some(long) = pick(&format!("{m}_e64")) {
            Some(long)
        } else if let Some(bare) = pick(m).filter(|(_, op)| op.class.starts_with("VOP3")) {
            Some(bare)
        } else {
            Some((short_name, short_op))
        }
    } else {
        pick(m)
    };
    found.ok_or_else(|| format!("{m}: not a {} mnemonic", t.spec.name))
}

/// Classes on CDNA that allow a 32-bit literal constant (`VOP3*` does NOT).
pub(super) const LITERAL_CLASSES: [&str; 7] =
    ["SOP1", "SOP2", "SOPC", "VOP1", "VOP1_SDST", "VOP2", "VOPC"];

/// Encodes one line.
pub(crate) fn encode(t: &CdnaTarget, text: &str) -> Result<Encoded, String> {
    let line = parse_line(t, text)?;
    let signed = line.operands.iter().find(|o| o.neg || o.abs);
    let no_signs = |o: &Operand| Err(format!("`{}`: no neg or abs here", o.text));
    let bytes = if line.mnemonic.ends_with("_dpp") {
        dpp(t, &line.mnemonic, &line)?
    } else if line.mnemonic.ends_with("_sdwa") {
        sdwa(t, &line.mnemonic, &line)?
    } else {
        let (name, op) = select(t, &line)?;
        if op.class.ends_with("_LIT") && name != "s_setreg_imm32_b32" && op.class != "VOP2_LIT" {
            return Err(format!(
                "{name}: its class {} takes a literal of its own",
                op.class
            ));
        }
        if let Some(o) = signed
            .filter(|_| !matches!(op.class.as_str(), "VOP3" | "VOP3_SDST" | "VOP3SD" | "VOP3P"))
        {
            return no_signs(o);
        }
        let encoding = (t.isa.encodings.get(&op.class))
            .ok_or_else(|| format!("{name}: no class {}", op.class))?;
        let mut word = Word::new(t.spec.name, &op.class, encoding, op.opcode)?;
        let m = line.mnemonic.as_str();
        match op.class.as_str() {
            // S_CALL_B64 SDST, label: SDST encoded, SIMM16 the branch offset.
            "SOPK"
                if line
                    .operands
                    .get(1)
                    .is_some_and(|o| o.kind == OperandKind::Label) =>
            {
                let (dst, target) = (&line.operands[0], &line.operands[1]);
                let f = fields(op, &["sdst"]);
                let sdst = f.first().ok_or_else(|| format!("{name}: no sdst"))?;
                let value = register(dst, OperandKind::S, dwords(sdst))?;
                word.put("sdst", u64::from(value))?;
                let Some(Value::Label(label)) = &target.value else {
                    return Err(format!("`{}`: not a label", target.text));
                };
                let branch = Encoded::Branch {
                    raw: word.bits as u32,
                    label: label.clone(),
                };
                return unread(&line).map(|()| branch);
            }
            "SOP1" | "SOP2" | "SOPC" | "SOPK" => salu(&mut word, op, &line)?,
            "SOPK_LIT" => setreg_imm32(&mut word, &line)?,
            "VOP2_LIT" => fma_lit(&mut word, op, m, &line)?,
            "SOPP" => {
                if let Some(branch) = sopp(&mut word, op, &line)? {
                    return unread(&line).map(|()| branch);
                }
            }
            "SMEM" => smem(&mut word, op, &line)?,
            "VOP1" | "VOP1_SDST" | "VOP2" | "VOPC" => short(&mut word, op, m, &line)?,
            "VOP3" | "VOP3_SDST" | "VOP3SD" => {
                vop3(&mut word, op, &line)?;
                if name.starts_with("v_permlane") && name.contains("_swap_") {
                    vop3_permlane_swap(&mut word, &line)?;
                } else if name.starts_with("v_bitop3_") {
                    vop3_bitop3(&mut word, op, &name, &line)?;
                } else {
                    vop3_opsel(&mut word, op, &name, &line)?;
                    vop3_signs_and_clamp(&mut word, op, &name, &line)?;
                }
            }
            "VOP3P" => {
                vop3(&mut word, op, &line)?;
                packed(&mut word, op, m, &line)?;
            }
            "VOP3P_MFMA" => mfma(&mut word, op, m, &line)?,
            "VOP3PX2" => mfma_scale(&mut word, op, &line)?,
            "FLAT" | "GLOBAL" | "SCRATCH" => flat_family(&mut word, op, m, &line)?,
            "MUBUF" => mubuf(&mut word, op, m, t.spec.wide_lds_dma, &line)?,
            "DS" => ds(&mut word, op, m, &line)?,
            other => return Err(format!("{name}: class {other} is not encoded")),
        }
        if word.literal.is_some() && !LITERAL_CLASSES.contains(&word.class) {
            return Err(format!("{name}: no literal in class {}", word.class));
        }
        word.bytes()
    };
    unread(&line)?;
    Ok(Encoded::Bytes(bytes))
}

fn unread(line: &Line) -> Refusal {
    match line.modifiers.unread() {
        Some(key) => Err(format!("modifier {key} is not taken")),
        None => Ok(()),
    }
}

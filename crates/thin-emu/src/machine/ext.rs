//! Scalar and vector ALU instructions that compiled kernels use beyond
//! thin's own code: LLVM's output for gfx950 (CDNA 4) and gfx942. Each op
//! follows its pseudocode in the AMD Instinct CDNA4 ISA reference guide
//! (section 12, by encoding: SOP2 12.1, SOPK 12.2, SOP1 12.3, SOPC 12.4,
//! VOP2 12.7, VOP1 12.8, VOPC 12.9, VOP3A/VOP3B 12.11), cited per op as
//! "CDNA4 <NAME>". gfx950 has not been run on hardware: where the guide
//! leaves a result open, the choice is noted and is provisional.

use super::numbers as num;
use super::wave::{Src, Wave, MAX_W};
use super::Exec;
use crate::{Base, Cause, EmuError, Field, Ins, Operand};

fn fault(message: String) -> EmuError {
    EmuError::new(Some(Cause::Fault), message)
}

fn limit(message: String) -> EmuError {
    EmuError::new(Some(Cause::Emulator), message)
}

fn arg(ins: &Ins, k: usize) -> Result<&Operand, EmuError> {
    ins.operands
        .get(k)
        .ok_or_else(|| fault(format!("{}: operand {k} missing", ins.text)))
}

/// The low 16 bits sign-extended (a SOPK SIMM16, `signext(S0.i16)`).
fn sext16(v: u32) -> u32 {
    i32::from(v as u16 as i16) as u32
}

/// `(1 << w) - 1` in 64 bits, all ones from 64 on.
fn mask64(w: u32) -> u64 {
    if w >= 64 {
        u64::MAX
    } else {
        (1u64 << w) - 1
    }
}

/// `signext_from_bit(v, w)`: v's low w bits sign-extended (w 0: 0; 64
/// and up: v).
fn signext_from_bit(v: u64, w: u32) -> u64 {
    match w {
        0 => 0,
        w if w >= 64 => v,
        w => ((v << (64 - w)) as i64 >> (64 - w)) as u64,
    }
}

/// Whether a VOP3 output modifier the op does not model is set.
fn refuse_mods(ins: &Ins, mods: &[&str]) -> Result<(), EmuError> {
    for m in mods {
        let set = match ins.field(m) {
            None => false,
            Some(Field::Int(0)) => false,
            Some(Field::List(l)) => l.iter().any(|v| *v != 0),
            Some(_) => true,
        };
        if set {
            return Err(limit(format!("{}: {m} not modelled", ins.text)));
        }
    }
    Ok(())
}

// --------------------------------------------------------------- scalar

/// The SALU ops of this module; `false` for any other canon.
#[allow(clippy::too_many_lines)]
pub fn salu(wv: &mut Wave, ins: &Ins, canon: &str) -> Result<bool, EmuError> {
    let ops = &ins.operands;
    let r32 = |wv: &Wave, k: usize| -> Result<u32, EmuError> { Ok(wv.sread(arg(ins, k)?)? as u32) };
    let r64 = |wv: &Wave, k: usize| -> Result<u64, EmuError> { wv.sread64(arg(ins, k)?) };
    match canon {
        // RDNA4 S_ADD_NC_U64 / S_SUB_NC_U64 / S_MUL_U64: D.u64 = S0 op S1,
        // SCC unchanged.
        "s.add.nc.u64" | "s.sub.nc.u64" | "s.mul.u64" => {
            let (x, y) = (r64(wv, 1)?, r64(wv, 2)?);
            let v = match canon {
                "s.add.nc.u64" => x.wrapping_add(y),
                "s.sub.nc.u64" => x.wrapping_sub(y),
                _ => x.wrapping_mul(y),
            };
            wv.swrite64(&ops[0], v)?;
        }
        // RDNA4 SALU float ops (16.1-16.5): the VALU ops' arithmetic on one
        // value, SCC unchanged.
        "s.add.f32" | "s.sub.f32" | "s.mul.f32" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)?);
            let (op, _, _) =
                super::alu::float2(&format!("v{}", &canon[1..])).expect("a float op the VALU has");
            wv.swrite(&ops[0], u64::from(op(x, y)))?;
        }
        "s.max.num.f32" | "s.min.num.f32" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)?);
            let v = if canon.starts_with("s.max") {
                super::alu::fmax(x, y)
            } else {
                super::alu::fmin(x, y)
            };
            wv.swrite(&ops[0], u64::from(v))?;
        }
        "s.fmac.f32" => {
            let (x, y, d) = (r32(wv, 1)?, r32(wv, 2)?, r32(wv, 0)?);
            wv.swrite(&ops[0], u64::from(super::alu::fma(x, y, d)))?;
        }
        "s.fmaak.f32" | "s.fmamk.f32" => {
            let (a, b, c) = (r32(wv, 1)?, r32(wv, 2)?, r32(wv, 3)?);
            // FMAAK `D, S0, S1, K`: S0 * S1 + K; FMAMK `D, S0, K, S1`:
            // S0 * K + S1. Both the product of the first two operands.
            wv.swrite(&ops[0], u64::from(super::alu::fma(a, b, c)))?;
        }
        "s.cvt.f32.i32" | "s.cvt.f32.u32" | "s.cvt.i32.f32" | "s.cvt.u32.f32" | "s.cvt.f16.f32"
        | "s.cvt.f32.f16" | "s.cvt.hi.f32.f16" => {
            let x = r32(wv, 1)?;
            let v = match canon {
                "s.cvt.f32.i32" => ((x as i32) as f32).to_bits(),
                "s.cvt.f32.u32" => (x as f32).to_bits(),
                "s.cvt.i32.f32" => num::i32_of_f32(x),
                "s.cvt.u32.f32" => num::u32_of_f32(x),
                "s.cvt.f16.f32" => num::f16_of_f32(x),
                "s.cvt.f32.f16" => num::f32_of_f16(x & 0xFFFF),
                _ => num::f32_of_f16(x >> 16),
            };
            wv.swrite(&ops[0], u64::from(v))?;
        }
        c @ ("s.ceil.f32" | "s.floor.f32" | "s.trunc.f32" | "s.rndne.f32") => {
            let x = r32(wv, 1)?;
            let v = super::alu::unary_f32(&c[2..c.len() - 4], x).expect("a rounding op");
            wv.swrite(&ops[0], u64::from(v))?;
        }
        // CDNA4 S_ADD_I32: tmp = S0 + S1; SCC = signed overflow
        // (S0[31] == S1[31] && S0[31] != tmp[31]). gfx1201 spells it
        // s_add_co_i32.
        "s.add.i32" | "s.add.co.i32" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)?);
            let v = x.wrapping_add(y);
            wv.swrite(&ops[0], u64::from(v))?;
            wv.scc = (x >> 31 == y >> 31) && (x >> 31 != v >> 31);
        }
        // CDNA4 S_SUB_I32: SCC = (S0[31] != S1[31] && S0[31] != tmp[31]).
        "s.sub.i32" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)?);
            let v = x.wrapping_sub(y);
            wv.swrite(&ops[0], u64::from(v))?;
            wv.scc = (x >> 31 != y >> 31) && (x >> 31 != v >> 31);
        }
        // CDNA4 S_ADDK_I32: D = D + signext(SIMM16); SCC = signed
        // overflow (tmp[31] == SIMM16[15] && tmp[31] != D[31]).
        "s.addk.i32" | "s.addk.co.i32" => {
            let (d, k) = (r32(wv, 0)?, sext16(r32(wv, 1)?));
            let v = d.wrapping_add(k);
            wv.swrite(&ops[0], u64::from(v))?;
            wv.scc = (d >> 31 == k >> 31) && (d >> 31 != v >> 31);
        }
        // CDNA4 S_MULK_I32: D = D * signext(SIMM16); SCC unchanged.
        "s.mulk.i32" => {
            let v = r32(wv, 0)?.wrapping_mul(sext16(r32(wv, 1)?));
            wv.swrite(&ops[0], u64::from(v))?;
        }
        // CDNA4 S_CMPK_*_I32: S0.i32 op signext(SIMM16); S_CMPK_*_U32:
        // S0.u32 op 32'U(SIMM16.u16).
        c if c.starts_with("s.cmpk.") => {
            let parts: Vec<&str> = c.split('.').collect();
            let (kind, ty) = (
                parts.get(2).copied().unwrap_or(""),
                parts.get(3).copied().unwrap_or(""),
            );
            let (s, k) = (r32(wv, 0)?, r32(wv, 1)? & 0xFFFF);
            let (a, b) = match ty {
                "i32" => (i64::from(s as i32), i64::from(sext16(k) as i32)),
                "u32" => (i64::from(s), i64::from(k)),
                _ => return Ok(false),
            };
            wv.scc = match kind {
                "eq" => a == b,
                "lg" | "ne" => a != b,
                "gt" => a > b,
                "ge" => a >= b,
                "lt" => a < b,
                "le" => a <= b,
                _ => return Ok(false),
            };
        }
        // CDNA4 S_BFE_I32: tmp = (S0.i32 >> S1[4:0]) & ((1 << S1[22:16])
        // - 1); D = signext_from_bit(tmp, S1[22:16]); SCC = D != 0. A
        // width of 32 or more keeps every bit (the mask's shift taken in
        // more than 32 bits, as s_bfe_u32 here).
        "s.bfe.i32" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)?);
            let (off, width) = (y & 31, (y >> 16) & 0x7F);
            let tmp = ((x as i32 >> off) as u32 as u64) & mask64(width) & 0xFFFF_FFFF;
            let d = signext_from_bit(tmp, width.min(32)) as u32;
            wv.swrite(&ops[0], u64::from(d))?;
            wv.scc = d != 0;
        }
        // CDNA4 S_BFE_U64 / S_BFE_I64: offset S1[5:0], width S1[22:16].
        "s.bfe.u64" | "s.bfe.i64" => {
            let x = if canon == "s.bfe.i64" {
                wv.sread64_signed(&ops[1])?
            } else {
                r64(wv, 1)?
            };
            let y = r32(wv, 2)?;
            let (off, width) = (y & 63, (y >> 16) & 0x7F);
            let d = if canon == "s.bfe.u64" {
                (x >> off) & mask64(width)
            } else {
                signext_from_bit(((x as i64) >> off) as u64 & mask64(width), width)
            };
            wv.swrite64(&ops[0], d)?;
            wv.scc = d != 0;
        }
        // CDNA4 S_ASHR_I64: D = S0.i64 >> S1[5:0]; SCC = D != 0.
        "s.ashr.i64" => {
            let d = ((wv.sread64_signed(&ops[1])? as i64) >> (r32(wv, 2)? & 63)) as u64;
            wv.swrite64(&ops[0], d)?;
            wv.scc = d != 0;
        }
        // CDNA4 S_BITCMP0_B64 / S_BITCMP1_B64: S0.u64[S1[5:0]].
        "s.bitcmp0.b64" | "s.bitcmp1.b64" => {
            let bit = r64(wv, 0)? >> (r32(wv, 1)? & 63) & 1 != 0;
            wv.scc = if canon == "s.bitcmp1.b64" { bit } else { !bit };
        }
        // CDNA4 S_BREV_B32 / S_BREV_B64: the bits reversed; SCC unchanged.
        "s.brev.b32" => {
            let d = r32(wv, 1)?.reverse_bits();
            wv.swrite(&ops[0], u64::from(d))?;
        }
        "s.brev.b64" => {
            let d = r64(wv, 1)?.reverse_bits();
            wv.swrite64(&ops[0], d)?;
        }
        // CDNA4 S_NAND_B64 / S_NOR_B64 / S_XNOR_B64: SCC = D != 0.
        "s.nand.b64" | "s.nor.b64" | "s.xnor.b64" => {
            let (x, y) = (r64(wv, 1)?, r64(wv, 2)?);
            let d = match canon {
                "s.nand.b64" => !(x & y),
                "s.nor.b64" => !(x | y),
                _ => !(x ^ y),
            };
            wv.swrite64(&ops[0], d)?;
            wv.scc = d != 0;
        }
        // CDNA4 S_<op>_SAVEEXEC_B64: saveexec = EXEC; EXEC = op(S0, EXEC)
        // (ANDN1: ~S0 & EXEC, ANDN2: S0 & ~EXEC, ORN1: ~S0 | EXEC, ORN2:
        // S0 | ~EXEC, NAND / NOR / XNOR / XOR); D = saveexec; SCC = EXEC !=
        // 0. S_ANDN1_WREXEC_B64 / S_ANDN2_WREXEC_B64: D = the new EXEC.
        // RDNA4 S_<op>_SAVEEXEC / _WREXEC with the NOT0 / NOT1 spellings
        // (NOT1 inverts EXEC, the second operand: AND_NOT1 = S0 & ~EXEC,
        // CDNA's ANDN2), either width.
        c if (c.contains(".not0.") || c.contains(".not1."))
            && (c.contains(".saveexec.") || c.contains(".wrexec.")) =>
        {
            let x = if c.ends_with("b64") {
                r64(wv, 1)?
            } else {
                r32(wv, 1)? as u64
            };
            let old = wv.exec64();
            let new = match c
                .split(".saveexec")
                .next()
                .unwrap_or("")
                .split(".wrexec")
                .next()
            {
                Some("s.and.not0") => !x & old,
                Some("s.and.not1") => x & !old,
                Some("s.or.not0") => !x | old,
                Some("s.or.not1") => x | !old,
                _ => return Ok(false),
            };
            let new = if c.ends_with("b32") {
                new & 0xFFFF_FFFF
            } else {
                new
            };
            if c.ends_with("b32") {
                wv.exec = new & wv.all();
            } else {
                wv.set_exec64(new);
            }
            let now = wv.exec64();
            let now = if c.ends_with("b32") {
                now & 0xFFFF_FFFF
            } else {
                now
            };
            let d = if c.contains(".wrexec.") { now } else { old };
            if c.ends_with("b32") {
                wv.swrite(&ops[0], d & 0xFFFF_FFFF)?;
            } else {
                wv.swrite64(&ops[0], d)?;
            }
            wv.scc = now != 0;
        }
        c if c.ends_with(".saveexec.b64") || c.ends_with(".wrexec.b64") => {
            let op = c
                .trim_start_matches("s.")
                .split('.')
                .next()
                .unwrap_or_default();
            let x = r64(wv, 1)?;
            let old = wv.exec64();
            let new = match op {
                "andn1" => !x & old,
                "andn2" => x & !old,
                "orn1" => !x | old,
                "orn2" => x | !old,
                "nand" => !(x & old),
                "nor" => !(x | old),
                "xnor" => !(x ^ old),
                "xor" => x ^ old,
                _ => return Ok(false),
            };
            wv.set_exec64(new);
            let now = wv.exec64();
            let d = if c.ends_with(".wrexec.b64") { now } else { old };
            wv.swrite64(&ops[0], d)?;
            wv.scc = now != 0;
        }
        // S_SETREG(_IMM32)_B32 into HW_REG_MODE: on a target whose MODE is
        // modelled (fmode), a code-object launch takes FP_ROUND and
        // FP_DENORM as written. Otherwise the machine models round
        // to nearest even with denormals kept. The value lands in the
        // wave's MODE (S_GETREG reads it back). A write of FP_DENORM
        // (MODE[7:4]) has no effect on the arithmetic: kernels compiled with
        // f32 denormal flushing toggle it around divisions, and that
        // flushing is not modelled (results keep denormals); in a
        // code-object launch such a write is refused instead. FP_ROUND
        // (MODE[3:0]) may be written with round to nearest even (0) only;
        // any other field, or another register, is refused.
        // RDNA4 S_ROUND_MODE / S_DENORM_MODE: MODE[3:0] / MODE[7:4] =
        // SIMM16[3:0], taken where MODE is modelled (fmode); elsewhere only
        // a write that changes nothing.
        "s.round.mode" | "s.denorm.mode" => {
            let v = r32(wv, 0)? & 0xF;
            let new = if canon == "s.round.mode" {
                (wv.mode & !0xF) | v
            } else {
                (wv.mode & !0xF0) | v << 4
            };
            if !wv.float_mode && new != wv.mode {
                return Err(limit(format!(
                    "{}: only round to nearest even with denormals kept is modelled on this target",
                    ins.text
                )));
            }
            wv.mode = new;
        }
        "s.setreg.imm32.b32" | "s.setreg.b32" => {
            let code = r32(wv, 0)?;
            let value = r32(wv, 1)?;
            let (id, off, size) = (code & 63, (code >> 6) & 31, ((code >> 11) & 31) + 1);
            let field = (mask64(size) << off) as u32;
            let new = (wv.mode & !field) | ((value << off) & field);
            const MODE: u32 = 1;
            // FP16_OVFL (MODE[23]): taken as written; fp8/bf8 conversions
            // clamp by it, and an op writing an f16 result while it is set
            // is refused (that clamp is not modelled).
            const FP16_OVFL: u32 = 1 << 23;
            // SCALAR_PREFETCH_EN (MODE[24]): whether prefetches fill caches; no result depends on
            // it.
            const SCALAR_PREFETCH_EN: u32 = 1 << 24;
            if id != MODE || field & !(0xFF | FP16_OVFL | SCALAR_PREFETCH_EN) != 0 {
                return Err(limit(format!(
                    "{}: only the MODE register's FP_ROUND, FP_DENORM, FP16_OVFL and \
                     SCALAR_PREFETCH_EN fields are modelled",
                    ins.text
                )));
            }
            if field & 0xFF == 0 {
                wv.mode = new;
                return Ok(true);
            }
            if wv.float_mode {
                // Every round and denormal mode (fmode).
                wv.mode = new;
                return Ok(true);
            }
            if wv.mode_strict && new & 0xF0 != 0xF0 {
                return Err(limit(format!(
                    "{}: FP_DENORM {:#x}: denormal flushing is not modelled yet",
                    ins.text,
                    (new >> 4) & 0xF
                )));
            }
            if new & 0xF != 0 {
                return Err(limit(format!(
                    "{}: FP_ROUND {:#x}: only round to nearest even is modelled",
                    ins.text,
                    new & 0xF
                )));
            }
            wv.mode = new;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

// --------------------------------------------------------------- vector

/// How a 64-bit source extends a 32-bit literal (CDNA4 6.2.1.1: an f64
/// takes it as its high dword, an unsigned integer zero-extends it, a
/// signed one sign-extends it).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wide {
    F64,
    U64,
    I64,
}

/// The f64 bits of an inline float constant written `text` whose f32
/// bits are `bits` (CDNA4 Table 23: the same constants at double
/// precision, 1/(2π) as 0x3fc45f306dc9c882), or none.
pub fn inline_f64(bits: u32, text: &str) -> Option<u64> {
    let t = text.trim_start_matches('-');
    if !t.contains('.') || t.starts_with("0x") {
        return None;
    }
    if bits & 0x7FFF_FFFF == 0x3E22_F983 {
        return Some(0x3FC4_5F30_6DC9_C882 | u64::from(bits >> 31) << 63);
    }
    let v = f64::from(f32::from_bits(bits));
    matches!(v.abs(), 0.5 | 1.0 | 2.0 | 4.0).then(|| v.to_bits())
}

/// Per lane the 64-bit value of a source, then abs and neg on bit 63
/// (floating-point modifiers on an f64; an integer source takes none).
fn rd64(wv: &Wave, o: &Operand, kind: Wide, text: &str) -> Result<[u64; MAX_W], EmuError> {
    let w = wv.w;
    let mut v = [0u64; MAX_W];
    match &o.base {
        Base::Literal(c, s) => {
            let inline_int = s.parse::<i64>().is_ok_and(|k| (-16..=64).contains(&k));
            let x = if inline_int {
                i64::from(*c as i32) as u64
            } else if let Some(f) = inline_f64(*c, s) {
                if kind != Wide::F64 {
                    return Err(limit(format!(
                        "{text}: an inline float as a 64-bit integer source is not modelled"
                    )));
                }
                f
            } else {
                match kind {
                    Wide::F64 => u64::from(*c) << 32,
                    Wide::U64 => u64::from(*c),
                    Wide::I64 => i64::from(*c as i32) as u64,
                }
            };
            v[..w].fill(x);
        }
        base => {
            let plain = Operand {
                base: base.clone(),
                neg: false,
                abs: false,
            };
            let (lo, hi) = (wv.vread(&plain, 0)?, wv.vread(&plain, 1)?);
            for l in 0..w {
                v[l] = u64::from(lo.v[l]) | u64::from(hi.v[l]) << 32;
            }
        }
    }
    if (o.abs || o.neg) && kind != Wide::F64 {
        return Err(fault(format!("{text}: neg or abs on an integer source")));
    }
    for x in &mut v[..w] {
        if o.abs {
            *x &= !(1 << 63);
        }
        if o.neg {
            *x ^= 1 << 63;
        }
    }
    Ok(v)
}

fn write64(wv: &mut Wave, o: &Operand, v: &[u64; MAX_W], exec: u64) -> Result<(), EmuError> {
    let (mut lo, mut hi) = ([0u32; MAX_W], [0u32; MAX_W]);
    for l in 0..wv.w {
        (lo[l], hi[l]) = (v[l] as u32, (v[l] >> 32) as u32);
    }
    wv.vwrite(o, 0, &lo, None, exec)?;
    wv.vwrite(o, 1, &hi, None, exec)
}

fn f64_of(u: u64) -> f64 {
    f64::from_bits(u)
}

fn is_snan64(u: u64) -> bool {
    num::is_nan64(u) && u >> 51 & 1 == 0
}

fn quiet64(u: u64) -> u64 {
    u | 1 << 51
}

fn quiet32(u: u32) -> u32 {
    u | 1 << 22
}

/// f64 → f32 (CDNA4 V_CVT_F32_F64, `f64_to_f32`, 0.5 ULP with
/// denormals): one RNE rounding; a NaN keeps its sign and the top of its
/// payload, quieted (the payload's place is provisional).
fn f32_of_f64(u: u64) -> u32 {
    if num::is_nan64(u) {
        let sign = (u >> 63) as u32;
        return sign << 31 | 0x7FC0_0000 | ((u >> 29) as u32 & 0x3F_FFFF);
    }
    (f64_of(u) as f32).to_bits()
}

/// f32 → f64 (CDNA4 V_CVT_F64_F32: exact); a NaN quieted, its payload
/// moved to the top of the wider one.
fn f64_of_f32(u: u32) -> u64 {
    if num::is_nan32(u) {
        let sign = u64::from(u >> 31);
        return sign << 63 | 0x7FF8_0000_0000_0000 | u64::from(u & 0x3F_FFFF) << 29;
    }
    f64::from(f32::from_bits(u)).to_bits()
}

/// CDNA4 V_MAX_F64 / V_MIN_F64 with WAVE_MODE.IEEE set (every compiled
/// kernel's `.amdhsa_ieee_mode 1`): a signaling NaN gives itself quieted,
/// else a NaN the other operand; +0 above −0; the max's IEEE case
/// `S0 >= S1 ? S0 : S1`, the min's `S0 < S1 ? S0 : S1`.
fn minmax64(x: u64, y: u64, max: bool) -> u64 {
    if is_snan64(x) {
        return quiet64(x);
    }
    if is_snan64(y) {
        return quiet64(y);
    }
    if num::is_nan64(x) {
        return y;
    }
    if num::is_nan64(y) {
        return x;
    }
    const POS0: u64 = 0;
    const NEG0: u64 = 1 << 63;
    match (x, y, max) {
        (POS0, NEG0, true) | (NEG0, POS0, false) => return x,
        (NEG0, POS0, true) | (POS0, NEG0, false) => return y,
        _ => {}
    }
    let (a, b) = (f64_of(x), f64_of(y));
    if max {
        if a >= b {
            x
        } else {
            y
        }
    } else if a < b {
        x
    } else {
        y
    }
}

/// The biased exponent field of f32 bits (`exponent()`).
fn exp32(u: u32) -> i32 {
    ((u >> 23) & 0xFF) as i32
}

fn is_denorm32(u: u32) -> bool {
    exp32(u) == 0 && u & 0x7F_FFFF != 0
}

/// `ldexp(x, n)` of f32 bits, one RNE rounding (a NaN quieted): exact in
/// binary64 for the |n| <= 64 used here, then rounded once to f32.
fn ldexp32(x: u32, n: i32) -> u32 {
    let v = f32::from_bits(x);
    if v.is_nan() {
        return quiet32(x);
    }
    ((f64::from(v) * 2f64.powi(n)) as f32).to_bits()
}

/// V_DIV_SCALE_F32 as gfx1201 runs it (fitted to 9528 measured cases,
/// every one matched: random, S0 = S1 and S0 = S2 forms, specials): the
/// guide's branches decided by exponents rather than exact quotients.
/// With E the biased exponent and d = E(S2) - E(S1):
///
/// - d >= 96: VCC; S0 = S1 scaled by 2^64;
/// - else S1 denormal: S0 scaled by 2^64;
/// - else E(S1) >= 253 (1/S1 near f32's denormals) and d <= -96: VCC;
///   S0 = S1 scaled by 2^-64;
/// - else E(S1) >= 253: S0 scaled by 2^-64;
/// - else d <= -96 (the quotient near the denormals): VCC; S0 != S1
///   scaled by 2^64;
/// - else E(S2) <= 24: S0 scaled by 2^64;
///
/// a scaling by 2^-64 that leaves the normal range gives ±∞ (S0's sign); a
/// NaN S0 comes out quieted whatever the branch; a zero S1 or S2 gives the
/// default NaN 0xFFC00000, VCC as the branches say.
pub fn div_scale32_measured(s0: u32, s1: u32, s2: u32) -> (u32, bool) {
    let e = |u: u32| ((u >> 23) & 0xFF) as i32;
    let nan = |u: u32| u & 0x7FFF_FFFF > 0x7F80_0000;
    let scale = |u: u32, k: i32| -> u32 {
        if nan(u) {
            return u | 0x0040_0000;
        }
        if k < 0 && e(u) <= -k && u & 0x7FFF_FFFF != 0 {
            return (u & 0x8000_0000) | 0x7F80_0000;
        }
        ldexp32(u, k)
    };
    let d = e(s2) - e(s1);
    let (mut out, vcc) = if d >= 96 {
        (if s0 == s1 { scale(s0, 64) } else { s0 }, true)
    } else if is_denorm32(s1) {
        (scale(s0, 64), false)
    } else if e(s1) >= 253 && d <= -96 {
        (if s0 == s1 { scale(s0, -64) } else { s0 }, true)
    } else if e(s1) >= 253 {
        (scale(s0, -64), false)
    } else if d <= -96 {
        (if s0 == s1 { s0 } else { scale(s0, 64) }, true)
    } else if e(s2) <= 24 {
        (scale(s0, 64), false)
    } else {
        (s0, false)
    };
    if nan(s0) {
        out = s0 | 0x0040_0000;
    }
    if s1 & 0x7FFF_FFFF == 0 || s2 & 0x7FFF_FFFF == 0 {
        out = 0xFFC0_0000;
    }
    (out, vcc)
}

/// The biased exponent field of f64 bits.
fn exp64(u: u64) -> i32 {
    ((u >> 52) & 0x7FF) as i32
}

/// `ldexp(x, n)` of f64 bits, one RNE rounding (a NaN quieted).
fn ldexp64(x: u64, n: i32) -> u64 {
    let v = f64::from_bits(x);
    if v.is_nan() {
        return quiet64(x);
    }
    (v * 2f64.powi(n)).to_bits()
}

/// V_DIV_SCALE_F64 on gfx1201: [`div_scale32_measured`]'s branches at
/// binary64's sizes (scale 2^128; d >= 768, E(S1) >= 2045, d <= -768,
/// E(S2) <= 53), checked against hardware captures.
pub fn div_scale64_measured(s0: u64, s1: u64, s2: u64) -> (u64, bool) {
    let e = exp64;
    let mag = |u: u64| u & !(1 << 63);
    let nan = |u: u64| mag(u) > 0x7FF0_0000_0000_0000;
    let scale = |u: u64, k: i32| -> u64 {
        if nan(u) {
            return quiet64(u);
        }
        if k < 0 && e(u) <= -k && mag(u) != 0 {
            return (u & 1 << 63) | 0x7FF0_0000_0000_0000;
        }
        ldexp64(u, k)
    };
    let denorm = |u: u64| e(u) == 0 && mag(u) != 0;
    let d = e(s2) - e(s1);
    let (mut out, vcc) = if d >= 768 {
        (if s0 == s1 { scale(s0, 128) } else { s0 }, true)
    } else if denorm(s1) {
        (scale(s0, 128), false)
    } else if e(s1) >= 2045 && d <= -768 {
        (if s0 == s1 { scale(s0, -128) } else { s0 }, true)
    } else if e(s1) >= 2045 {
        (scale(s0, -128), false)
    } else if d <= -768 {
        (if s0 == s1 { s0 } else { scale(s0, 128) }, true)
    } else if e(s2) <= 53 {
        (scale(s0, 128), false)
    } else {
        (s0, false)
    };
    if nan(s0) {
        out = quiet64(s0);
    }
    if mag(s1) == 0 || mag(s2) == 0 {
        out = 0xFFF8_0000_0000_0000;
    }
    (out, vcc)
}

/// V_DIV_FMAS_F64: the fma, scaled where VCC is set by 2^128 when S2 (the
/// scaled quotient) has a biased exponent above 1023, else 2^-128 (as
/// [`div_fmas32`]), scaled before its one rounding (measured on gfx1201: an
/// fma past f64's range comes back in range).
pub fn div_fmas64(x: u64, y: u64, z: u64, vcc: bool) -> u64 {
    let (a, b, c) = (f64::from_bits(x), f64::from_bits(y), f64::from_bits(z));
    let r = num::fma_nan64(a.mul_add(b, c), x, y, z);
    if !vcc || !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return r;
    }
    let k = if exp64(z) > 1023 { 128 } else { -128 };
    fma_scaled64(x, y, z, k).unwrap_or_else(|| ldexp64(r, k))
}

/// `(x · y + z) · 2^k` of finite f64 bits, rounded once to nearest even
/// (denormals kept, past the range ±∞); `None` for an exactly zero sum,
/// whose sign the plain fma gives.
fn fma_scaled64(x: u64, y: u64, z: u64, k: i32) -> Option<u64> {
    // A finite value as (negative, m, e): m · 2^e.
    let parts = |u: u64| -> (bool, u128, i32) {
        let (be, f) = (exp64(u), u128::from(u & ((1 << 52) - 1)));
        let (m, e) = if be == 0 {
            (f, -1074)
        } else {
            (f | 1 << 52, be - 1075)
        };
        (u >> 63 == 1, m, e)
    };
    let ((na, ma, ea), (nb, mb, eb), (nc, mc, ec)) = (parts(x), parts(y), parts(z));
    let (np, mp, ep) = (na != nb, ma * mb, ea + eb);
    let len = |m: u128| 128 - m.leading_zeros() as i32;
    // Both on one exponent E, the larger's top bit at 125 (the product
    // has at most 106 bits, so the smaller loses bits only far below).
    let top = |m: u128, e: i32| if m == 0 { i32::MIN } else { e + len(m) };
    let t = top(mp, ep).max(top(mc, ec));
    if t == i32::MIN {
        return None;
    }
    let big_e = t - 125;
    let align = |m: u128, e: i32| -> (u128, bool) {
        let sh = e - big_e;
        if m == 0 {
            (0, false)
        } else if sh >= 0 {
            (m << sh, false)
        } else if -sh >= 128 {
            (0, true)
        } else {
            (m >> -sh, m & ((1u128 << -sh) - 1) != 0)
        }
    };
    let ((p, sp), (q, sq)) = (align(mp, ep), align(mc, ec));
    let (neg, sum, sticky) = if np == nc {
        (np, p + q, sp || sq)
    } else {
        // The truncated one is the smaller: big − (small + δ) =
        // (big − small − 1) + (1 − δ).
        let (bn, bm, sm) = if p >= q { (np, p, q) } else { (nc, q, p) };
        let ls = sp || sq;
        (bn, bm - sm - u128::from(ls), ls)
    };
    if sum == 0 && !sticky {
        return None;
    }
    // sum · 2^(E + k), rounded: the result's lowest bit at lsb.
    let e0 = big_e + k;
    let hi = e0 + len(sum) - 1;
    let lsb = (hi - 52).max(-1074);
    let drop = lsb - e0;
    let mut m = if drop <= 0 {
        sum << -drop
    } else if drop >= 127 {
        // The sum has at most 127 bits: below half the lowest bit, 0.
        0
    } else {
        let q = sum >> drop;
        let rem = sum & ((1u128 << drop) - 1);
        let half = 1u128 << (drop - 1);
        let up = rem > half || (rem == half && (sticky || q & 1 == 1));
        q + u128::from(up)
    };
    let mut lsb = lsb;
    if m >> 53 != 0 {
        m >>= 1;
        lsb += 1;
    }
    let sign = u64::from(neg) << 63;
    if m < 1 << 52 {
        return Some(sign | m as u64);
    }
    let be = lsb + 1075;
    if be > 2046 {
        return Some(sign | 0x7FF0_0000_0000_0000);
    }
    Some(sign | (be as u64) << 52 | (m as u64 & ((1 << 52) - 1)))
}

/// V_DIV_FIXUP_F64 (the guide's, as [`div_fixup32`]).
pub fn div_fixup64(s0: u64, s1: u64, s2: u64) -> u64 {
    let sign = (s1 ^ s2) & 1 << 63;
    let (d, n) = (f64::from_bits(s1), f64::from_bits(s2));
    let inf = 0x7FF0_0000_0000_0000;
    if n.is_nan() {
        return quiet64(s2);
    }
    if d.is_nan() {
        return quiet64(s1);
    }
    if (d == 0.0 && n == 0.0) || (d.is_infinite() && n.is_infinite()) {
        return 0xFFF8_0000_0000_0000;
    }
    if d == 0.0 || n.is_infinite() {
        return sign | inf;
    }
    if d.is_infinite() || n == 0.0 {
        return sign;
    }
    if exp64(s2) - exp64(s1) < -1075 {
        return sign;
    }
    if exp64(s1) == 2047 {
        return sign | inf;
    }
    if f64::from_bits(s0).is_nan() {
        return sign | inf;
    }
    sign | (s0 & !(1 << 63))
}

/// CDNA4 V_DIV_SCALE_F32 for one lane: (D, VCC bit). The guide's
/// pseudocode assigns D only in some branches; elsewhere D is S0 (the
/// value to scale passes through), the reading LLVM's division expansion
/// relies on. `NAN.f32` is taken as the quiet NaN 0x7FC00000 (v_div_fixup
/// replaces it whenever a source is zero), and the
/// comparisons `1.0 / S1 == DENORM.f64` and `S2 / S1 == DENORM.f32` as the
/// IEEE quotient (f64, f32) being a denormal: both provisional.
pub fn div_scale32(s0: u32, s1: u32, s2: u32) -> (u32, bool) {
    let (d, n) = (f32::from_bits(s1), f32::from_bits(s2));
    if n == 0.0 || d == 0.0 {
        return (num::QNAN, false);
    }
    if exp32(s2) - exp32(s1) >= 96 {
        return (if s0 == s1 { ldexp32(s0, 64) } else { s0 }, true);
    }
    if is_denorm32(s1) {
        return (ldexp32(s0, 64), false);
    }
    // `1.0 / 64'F(S1) == DENORM.f64` is never true of a finite f32 S1 if
    // DENORM.f64 means binary64's denormal range; read as the reciprocal
    // lying below f32's normal range (|S1| > 2^126), where v_rcp_f32
    // flushes to zero and the macro needs the scaling.
    let rcp_denorm = (1.0 / f64::from(d)).abs() < f64::from(f32::MIN_POSITIVE);
    let quot_denorm = is_denorm32((n / d).to_bits());
    if rcp_denorm && quot_denorm {
        // The guide scales the denominator by 2^64 here, which overflows
        // it (|S1| > 2^126); 2^-64 is what the post-scale undoes.
        return (if s0 == s1 { ldexp32(s0, -64) } else { s0 }, true);
    }
    if rcp_denorm {
        return (ldexp32(s0, -64), false);
    }
    if quot_denorm {
        return (if s0 == s2 { ldexp32(s0, 64) } else { s0 }, true);
    }
    if exp32(s2) <= 23 {
        return (ldexp32(s0, 64), false);
    }
    (s0, false)
}

/// V_DIV_FMAS_F32: the fma, scaled where VCC is set. The CDNA4 guide
/// (12.11) writes the scale as a fixed `2.0F ** 32`, which cannot undo
/// V_DIV_SCALE_F32's 2^64: LLVM's division of 1e33 by -1 would come out
/// 2^32 too small. Taken instead as the correction the tinygrad project
/// measured on RDNA3 hardware: 2^64 where S2 (the scaled quotient) has a
/// biased exponent above 127, else 2^-64. The scaled fma is rounded once
/// (a quotient in f32's denormal range then comes out correctly rounded,
/// which two roundings miss by an ulp). Provisional for gfx950: the scale
/// is the one the division macro needs, the single rounding is inferred
/// from LLVM's division being exact, not measured.
pub fn div_fmas32(x: u32, y: u32, z: u32, vcc: bool) -> u32 {
    let r = super::alu::fma(x, y, z);
    let finite = |u: u32| f32::from_bits(u).is_finite();
    if !vcc || !(finite(x) && finite(y) && finite(z)) {
        return r;
    }
    // Finite sources: the product exact in binary64 and the sum s + e exact
    // (TwoSum); scaled before the one rounding, so an fma that overflows
    // f32 before the scale comes back in range (measured on gfx1201).
    let p = f64::from(f32::from_bits(x)) * f64::from(f32::from_bits(y));
    let c = f64::from(f32::from_bits(z));
    let s = p + c;
    let bb = s - p;
    let e = (p - (s - bb)) + (c - bb);
    if s == 0.0 && e == 0.0 {
        return r;
    }
    let k = 2f64.powi(if exp32(z) > 127 { 64 } else { -64 });
    round_pair32(s * k, e * k)
}

/// The f32 bits of `hi + lo` rounded once to nearest even, where `hi` is
/// that sum rounded to binary64 (so |lo| is at most half an ulp of hi).
fn round_pair32(hi: f64, lo: f64) -> u32 {
    if hi == 0.0 || !hi.is_finite() {
        return (hi as f32).to_bits();
    }
    let e = ((hi.to_bits() >> 52) & 0x7FF) as i32 - 1023;
    // The spacing of f32 values at hi's magnitude (2^-149 below the
    // normal range); hi / ulp and lo / ulp are exact.
    let ulp = 2f64.powi((e - 23).max(-149));
    let (w, l) = (hi / ulp, lo / ulp);
    let mut n = w.round_ties_even();
    // w has a granularity far below 1/2, so only an exact tie can be
    // moved by l.
    let d = w - n;
    if d == 0.5 && l > 0.0 {
        n += 1.0;
    } else if d == -0.5 && l < 0.0 {
        n -= 1.0;
    }
    ((n * ulp) as f32).to_bits()
}

/// CDNA4 V_DIV_FIXUP_F32 for one lane (S0 the quotient, S1 the
/// denominator, S2 the numerator). UNDERFLOW_F32 is taken as ±0 and
/// OVERFLOW_F32 as ±∞ (the guide names them only); the overflow branch
/// (S1's exponent 255) is reached by no finite S1, the NaN and infinity
/// cases coming first.
pub fn div_fixup32(s0: u32, s1: u32, s2: u32) -> u32 {
    let sign = (s1 ^ s2) & 0x8000_0000;
    let (d, n) = (f32::from_bits(s1), f32::from_bits(s2));
    if n.is_nan() {
        return quiet32(s2);
    }
    if d.is_nan() {
        return quiet32(s1);
    }
    if d == 0.0 && n == 0.0 {
        return 0xFFC0_0000;
    }
    if d.is_infinite() && n.is_infinite() {
        return 0xFFC0_0000;
    }
    if d == 0.0 || n.is_infinite() {
        return sign | 0x7F80_0000;
    }
    if d.is_infinite() || n == 0.0 {
        return sign;
    }
    if exp32(s2) - exp32(s1) < -150 {
        return sign;
    }
    if exp32(s1) == 255 {
        return sign | 0x7F80_0000;
    }
    // A NaN quotient (the macro's overflowed when |S2 / S1| is past
    // f32's range even after scaling) gives the signed infinity: the
    // guide's last branch keeps it as NaN, the tinygrad project measured
    // the infinity on RDNA3 hardware, and only the infinity makes LLVM's
    // division exact (provisional for gfx950).
    if num::is_nan32(s0) {
        return sign | 0x7F80_0000;
    }
    sign | (s0 & 0x7FFF_FFFF)
}

/// One 16-bit result written to the low half: the high half zeroed where
/// the target zeroes it (gfx9: CDNA), else kept.
fn write16(
    e: &Exec<'_>,
    wv: &mut Wave,
    o: &Operand,
    v: &[u32; MAX_W],
    exec: u64,
) -> Result<(), EmuError> {
    let mut out = [0u32; MAX_W];
    let keep = if e.facts.zeroes_high16 {
        None
    } else {
        Some(wv.vread(o, 0)?)
    };
    for l in 0..wv.w {
        out[l] = v[l] & 0xFFFF | keep.as_ref().map_or(0, |k| k.v[l] & 0xFFFF_0000);
    }
    wv.vwrite(o, 0, &out, None, exec)
}

/// The bits a source select picks (CDNA4 13.3.7 SDWA: BYTE_0-3, WORD_0-1,
/// DWORD; the guide marks the byte selects reserved, LLVM emits them for
/// gfx9 with these meanings: provisional), zero- or sign-extended.
fn sel(v: u32, s: i128, sext: bool) -> u32 {
    let (off, bits) = match s {
        0..=3 => (8 * s as u32, 8),
        4 | 5 => (16 * (s as u32 - 4), 16),
        _ => return v,
    };
    let x = (v >> off) & ((1 << bits) - 1);
    if sext {
        ((x << (32 - bits)) as i32 >> (32 - bits)) as u32
    } else {
        x
    }
}

fn sdwa_int(ins: &Ins, name: &str, default: i128) -> i128 {
    match ins.field(name) {
        Some(Field::Int(v)) => *v,
        _ => default,
    }
}

fn sdwa_sext(ins: &Ins, src: usize) -> bool {
    match ins.field("sdwa_sext") {
        Some(Field::List(l)) => l.contains(&(src as i128)),
        _ => false,
    }
}

/// An SDWA form `v_<op>_sdwa` (VOP1, VOP2, VOPC with SDWAB): sources
/// selected and extended, the op, then the destination select with
/// DST_UNUSED (pad with zeros, sign-extend the upper bits, or preserve).
fn sdwa(e: &mut Exec<'_>, wv: &mut Wave, ins: &Ins, base: &str) -> Result<bool, EmuError> {
    let w = wv.w;
    let exec = wv.exec;
    // CLAMP on an unsigned add / sub saturates ("for integer operations, it
    // clamps the result to the largest and smallest representable value",
    // CDNA 4 ISA 6.5); elsewhere not modelled.
    const SATURATING: [&str; 4] = ["v.add.u16", "v.sub.u16", "v.add.u32", "v.sub.u32"];
    let saturate = ins.field("clamp").is_some() && SATURATING.contains(&base);
    if saturate {
        refuse_mods(ins, &["omod"])?;
    } else {
        refuse_mods(ins, &["clamp", "omod"])?;
    }
    let ops = &ins.operands;
    if matches!(base, "v.cvt.f32.fp8" | "v.cvt.f32.bf8") {
        // src0_sel BYTE_n converts byte n (WORD_1: byte 2; WORD_0 / DWORD:
        // byte 0); only a whole-dword destination is modelled.
        if sdwa_int(ins, "dst_sel", 6) != 6 {
            return Err(EmuError::new(
                Some(crate::Cause::Emulator),
                format!("{}: a dst_sel other than DWORD is not modelled", ins.text),
            ));
        }
        let byte = match sdwa_int(ins, "src0_sel", 6) {
            s @ 0..=3 => s as u32,
            5 => 2,
            _ => 0,
        };
        let x = wv.vread(&ops[1], 0)?;
        let mut out = [0u32; MAX_W];
        for l in 0..w {
            out[l] = super::cvt::f32_of_small_byte(
                x.v[l] >> (8 * byte),
                base.ends_with("bf8"),
                e.facts.fnuz_fp8,
            );
        }
        wv.vwrite(&ops[0], 0, &out, None, exec)?;
        return Ok(true);
    }
    if matches!(base, "v.cvt.pk.f32.fp8" | "v.cvt.pk.f32.bf8") {
        // src0_sel WORD_1 (5) converts bytes 2-3, WORD_0 / DWORD bytes 0-1.
        let word = usize::from(sdwa_int(ins, "src0_sel", 6) == 5);
        let name = base.trim_start_matches("v.cvt.");
        super::cvt::pk_f32_small(wv, ins, name, e.facts.fnuz_fp8, word)?;
        return Ok(true);
    }
    let vopc = base.starts_with("v.cmp.");
    let unary = matches!(
        base,
        "v.cvt.f32.f16"
            | "v.cvt.f16.f32"
            | "v.mov.b32"
            | "v.not.b32"
            | "v.cvt.i32.f32"
            | "v.cvt.u32.f32"
            | "v.cvt.f32.i32"
            | "v.cvt.f32.u32"
    );
    let first = 1;
    let n_src = if unary { 1 } else { 2 };
    let mut srcs: Vec<Src> = Vec::new();
    for k in 0..n_src {
        let o = arg(ins, first + k)?;
        let mut s = wv.vread(o, 0)?;
        let selk = sdwa_int(ins, &format!("src{k}_sel"), 6);
        for l in 0..w {
            s.v[l] = sel(s.v[l], selk, sdwa_sext(ins, first + k));
        }
        s.tagged = false;
        srcs.push(s);
    }
    let mut out = [0u32; MAX_W];
    if vopc {
        let mut m = 0u64;
        let parts: Vec<&str> = base.split('.').collect();
        let (kind, ty) = (parts[2], parts[3]);
        for l in 0..w {
            if exec >> l & 1 == 0 {
                continue;
            }
            let (a, b) = (srcs[0].v[l], srcs[1].v[l]);
            let r = match ty {
                "u32" | "i32" | "u16" | "i16" => {
                    // A 16-bit compare reads the low half of each selected source.
                    let (a, b) = match ty {
                        "i32" => (i64::from(a as i32), i64::from(b as i32)),
                        "i16" => (i64::from(a as u16 as i16), i64::from(b as u16 as i16)),
                        "u16" => (i64::from(a as u16), i64::from(b as u16)),
                        _ => (i64::from(a), i64::from(b)),
                    };
                    match kind {
                        "eq" => a == b,
                        "ne" | "lg" => a != b,
                        "lt" => a < b,
                        "le" => a <= b,
                        "gt" => a > b,
                        "ge" => a >= b,
                        _ => return Ok(false),
                    }
                }
                _ => return Ok(false),
            };
            if r {
                m |= 1 << l;
            }
        }
        // VOPC SDWAB: the destination is VCC unless an SGPR pair is named.
        wv.swrite64(&ops[0], m)?;
        return Ok(true);
    }
    let vcc = if base == "v.cndmask.b32" {
        Some(wv.sread64(arg(ins, 3)?)?)
    } else {
        None
    };
    for l in 0..w {
        let a = srcs[0].v[l];
        let b = srcs.get(1).map_or(0, |s| s.v[l]);
        out[l] = match base {
            "v.and.b32" => a & b,
            "v.or.b32" => a | b,
            "v.xor.b32" => a ^ b,
            "v.lshlrev.b32" => b << (a & 31),
            "v.lshrrev.b32" => b >> (a & 31),
            "v.ashrrev.i32" => ((b as i32) >> (a & 31)) as u32,
            "v.add.u32" if saturate => a.saturating_add(b),
            "v.sub.u32" if saturate => a.saturating_sub(b),
            "v.add.u32" => a.wrapping_add(b),
            "v.sub.u32" => a.wrapping_sub(b),
            "v.mul.u32.u24" => (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF),
            // V_MUL_I32_I24 / V_MUL_HI_I32_I24: the low 24 bits of each, signed.
            "v.mul.i32.i24" => (((a << 8) as i32 >> 8).wrapping_mul((b << 8) as i32 >> 8)) as u32,
            "v.mul.hi.i32.i24" => {
                ((i64::from((a << 8) as i32 >> 8) * i64::from((b << 8) as i32 >> 8)) >> 32) as u32
            }
            "v.mul.hi.u32.u24" => {
                ((u64::from(a & 0xFF_FFFF) * u64::from(b & 0xFF_FFFF)) >> 32) as u32
            }
            // CDNA4's 16-bit integer ops: the low half of the result on
            // the selected (extended) sources, the high half zero.
            "v.mul.lo.u16" => a.wrapping_mul(b) & 0xFFFF,
            // the selected (and extended) operands compared whole
            "v.max.u32" => a.max(b),
            "v.min.u32" => a.min(b),
            "v.max.i32" => (a as i32).max(b as i32) as u32,
            "v.min.i32" => (a as i32).min(b as i32) as u32,
            "v.max.u16" => (a & 0xFFFF).max(b & 0xFFFF),
            "v.min.u16" => (a & 0xFFFF).min(b & 0xFFFF),
            "v.max.i16" => (a as u16 as i16).max(b as u16 as i16) as u16 as u32,
            "v.min.i16" => (a as u16 as i16).min(b as u16 as i16) as u16 as u32,
            "v.add.u16" if saturate => (a & 0xFFFF) + (b & 0xFFFF).min(0xFFFF - (a & 0xFFFF)),
            "v.sub.u16" if saturate => (a & 0xFFFF).saturating_sub(b & 0xFFFF),
            "v.add.u16" => a.wrapping_add(b) & 0xFFFF,
            "v.sub.u16" => a.wrapping_sub(b) & 0xFFFF,
            "v.lshlrev.b16" => (b << (a & 15)) & 0xFFFF,
            "v.lshrrev.b16" => (b & 0xFFFF) >> (a & 15),
            "v.ashrrev.i16" => ((b as u16 as i16) >> (a & 15)) as u16 as u32,
            "v.cndmask.b32" => {
                if vcc.unwrap_or(0) >> l & 1 != 0 {
                    b
                } else {
                    a
                }
            }
            "v.mov.b32" => a,
            "v.not.b32" => !a,
            "v.cvt.f32.f16" => num::f32_of_f16(a),
            "v.cvt.f16.f32" => num::f16_of_f32_ovfl(a, wv.mode >> 23 & 1 == 1),
            "v.cvt.i32.f32" => num::i32_of_f32(a),
            "v.cvt.u32.f32" => num::u32_of_f32(a),
            "v.cvt.f32.i32" => (a as i32 as f32).to_bits(),
            "v.cvt.f32.u32" => (a as f32).to_bits(),
            _ => return Ok(false),
        };
    }
    let dsel = sdwa_int(ins, "dst_sel", 6);
    let unused = sdwa_int(ins, "dst_unused", 0);
    let old = if unused == 2 && dsel != 6 {
        Some(wv.vread(&ops[0], 0)?)
    } else {
        None
    };
    for l in 0..w {
        let (off, bits) = match dsel {
            0..=3 => (8 * dsel as u32, 8u32),
            4 | 5 => (16 * (dsel as u32 - 4), 16),
            _ => continue,
        };
        let fieldm = ((1u64 << bits) - 1) as u32;
        let v = (out[l] & fieldm) << off;
        let placed = fieldm << off;
        out[l] = match unused {
            2 => old.as_ref().map_or(0, |o| o.v[l]) & !placed | v,
            1 => {
                // Sign-extend the upper bits, zero the lower ones.
                let top = v >> (off + bits - 1) & 1 != 0;
                let upper = if off + bits >= 32 {
                    0
                } else {
                    u32::MAX << (off + bits)
                };
                v | if top { upper } else { 0 }
            }
            _ => v,
        };
    }
    let _ = e;
    wv.vwrite(&ops[0], 0, &out, None, exec)?;
    Ok(true)
}

/// The VALU ops of this module: `None` for any other canon.
#[allow(clippy::too_many_lines)]
pub fn valu(
    e: &mut Exec<'_>,
    wv: &mut Wave,
    ins: &Ins,
    canon: &str,
) -> Result<Option<bool>, EmuError> {
    let w = wv.w;
    let exec = wv.exec;
    let ops = &ins.operands;
    let mut out = [0u32; MAX_W];
    let rd = |wv: &Wave, k: usize| -> Result<Src, EmuError> { wv.vread(arg(ins, k)?, 0) };
    // RDNA4 V_S_{EXP,LOG,RCP,RSQ,SQRT}_{F32,F16}: the VALU transcendental
    // of one scalar value into an SGPR (the vector op's result; an F16
    // result to the low half, the rest 0).
    if let Some(rest) = canon.strip_prefix("v.s.") {
        refuse_mods(ins, &["clamp", "omod", "op_sel"])?;
        let x = wv.sread(arg(ins, 1)?)? as u32;
        let v = if let Some(op) = rest.strip_suffix(".f32") {
            super::alu::unary_f32(op, x)
        } else {
            rest.strip_suffix(".f16")
                .map(|op| super::alu::trans16_value(op, x & 0xFFFF))
        };
        let Some(v) = v else {
            return Ok(Some(false));
        };
        wv.swrite(&ops[0], u64::from(v))?;
        return Ok(Some(true));
    }
    if let Some(base) = canon.strip_suffix(".sdwa") {
        return sdwa(e, wv, ins, base).map(Some);
    }
    // Three-source integer ops: (x, y, z) per lane.
    let tri: Option<fn(u32, u32, u32) -> u32> = match canon {
        // CDNA4 V_OR3_B32: S0 | S1 | S2.
        "v.or3.b32" => Some(|x, y, z| x | y | z),
        // V_SAD_U32: |S0 - S1| + S2 (wrapping); V_MSAD_U8: the byte SAD
        // over the bytes where S1's is not 0, + S2; V_LERP_U8: per byte
        // (S0 + S1 + bit 0 of S2's byte) >> 1 (measured on gfx942).
        "v.sad.u32" => Some(|x, y, z| x.abs_diff(y).wrapping_add(z)),
        "v.msad.u8" => Some(|x, y, z| {
            (0..4).fold(z, |s, k| {
                let (a, b) = ((x >> (8 * k)) & 0xFF, (y >> (8 * k)) & 0xFF);
                if b == 0 {
                    s
                } else {
                    s.wrapping_add(a.abs_diff(b))
                }
            })
        }),
        "v.lerp.u8" => Some(|x, y, z| {
            (0..4).fold(0, |r, k| {
                let b = |v: u32| (v >> (8 * k)) & 0xFF;
                r | (((b(x) + b(y) + (b(z) & 1)) >> 1) & 0xFF) << (8 * k)
            })
        }),
        // RDNA4 V_MINMAX_* = max(min(S0, S1), S2), V_MAXMIN_* =
        // min(max(S0, S1), S2) (measured on gfx1201: the min first).
        "v.minmax.i32" => Some(|x, y, z| (x as i32).min(y as i32).max(z as i32) as u32),
        "v.maxmin.i32" => Some(|x, y, z| (x as i32).max(y as i32).min(z as i32) as u32),
        "v.minmax.u32" => Some(|x, y, z| x.min(y).max(z)),
        "v.maxmin.u32" => Some(|x, y, z| x.max(y).min(z)),
        // RDNA4 V_XOR3_B32: S0 ^ S1 ^ S2.
        "v.xor3.b32" => Some(|x, y, z| x ^ y ^ z),
        // CDNA4 V_XAD_U32: (S0 ^ S1) + S2.
        "v.xad.u32" => Some(|x, y, z| (x ^ y).wrapping_add(z)),
        // CDNA4 V_BFI_B32: (S0 & S1) | (~S0 & S2).
        "v.bfi.b32" => Some(|x, y, z| (x & y) | (!x & z)),
        // CDNA4 V_ALIGNBIT_B32: ({S0, S1} >> S2[4:0])[31:0].
        "v.alignbit.b32" => {
            Some(|x, y, z| ((u64::from(x) << 32 | u64::from(y)) >> (z & 31)) as u32)
        }
        // CDNA4 V_ALIGNBYTE_B32: ({S0, S1} >> 8·S2[1:0])[31:0].
        "v.alignbyte.b32" => {
            Some(|x, y, z| ((u64::from(x) << 32 | u64::from(y)) >> (8 * (z & 3))) as u32)
        }
        // CDNA4 V_MAX3_U32 / V_MIN3_U32 / V_MED3_U32 (the median by the
        // guide's max3 cases, the same as the middle value).
        "v.max3.u32" => Some(|x, y, z| x.max(y).max(z)),
        "v.min3.u32" => Some(|x, y, z| x.min(y).min(z)),
        "v.med3.u32" => Some(|x, y, z| {
            let m = x.max(y).max(z);
            if m == x {
                y.max(z)
            } else if m == y {
                x.max(z)
            } else {
                x.max(y)
            }
        }),
        // CDNA4 V_MAD_I32_I24: 32'I(S0.i24) * 32'I(S1.i24) + S2.i32.
        "v.mad.i32.i24" => Some(|x, y, z| {
            let i24 = |v: u32| (v << 8) as i32 >> 8;
            i24(x).wrapping_mul(i24(y)).wrapping_add(z as i32) as u32
        }),
        _ => None,
    };
    if let Some(op) = tri {
        refuse_mods(ins, &["clamp", "op_sel"])?;
        let (x, y, z) = (rd(wv, 1)?, rd(wv, 2)?, rd(wv, 3)?);
        for l in 0..w {
            out[l] = op(x.v[l], y.v[l], z.v[l]);
        }
        wv.vwrite(&ops[0], 0, &out, None, exec)?;
        return Ok(Some(true));
    }
    // Two-source integer ops.
    let duo: Option<fn(u32, u32) -> u32> = match canon {
        // CDNA4 V_MUL_HI_I32: (64'I(S0.i32) * 64'I(S1.i32)) >> 32.
        "v.mul.hi.i32" => Some(|x, y| ((i64::from(x as i32) * i64::from(y as i32)) >> 32) as u32),
        // CDNA4 V_MUL_HI_I32_I24 / V_MUL_HI_U32_U24: the 48-bit product's
        // bits 63:32 (the 24-bit sources sign- / zero-extended).
        "v.mul.hi.i32.i24" => Some(|x, y| {
            let i24 = |v: u32| i64::from((v << 8) as i32 >> 8);
            ((i24(x) * i24(y)) >> 32) as u32
        }),
        "v.mul.hi.u32.u24" => {
            Some(|x, y| ((u64::from(x & 0xFF_FFFF) * u64::from(y & 0xFF_FFFF)) >> 32) as u32)
        }
        _ => None,
    };
    if let Some(op) = duo {
        refuse_mods(ins, &["clamp"])?;
        let (x, y) = (rd(wv, 1)?, rd(wv, 2)?);
        for l in 0..w {
            out[l] = op(x.v[l], y.v[l]);
        }
        wv.vwrite(&ops[0], 0, &out, None, exec)?;
        return Ok(Some(true));
    }
    // 16-bit VOP2 ops (CDNA4 V_ADD_U16 `D0.u16 = S0.u16 + S1.u16`,
    // V_SUB_U16, V_SUBREV_U16, V_LSHLREV_B16 / V_LSHRREV_B16 /
    // V_ASHRREV_I16 `S1 shifted by S0[3:0]`).
    let half: Option<fn(u32, u32) -> u32> = match canon {
        "v.add.u16" => Some(|x, y| x.wrapping_add(y)),
        "v.sub.u16" => Some(|x, y| x.wrapping_sub(y)),
        "v.subrev.u16" => Some(|x, y| y.wrapping_sub(x)),
        "v.lshrrev.b16" => Some(|x, y| (y & 0xFFFF) >> (x & 15)),
        "v.ashrrev.i16" => Some(|x, y| (i32::from(y as u16 as i16) >> (x & 15)) as u32),
        "v.lshlrev.b16" if e.facts.zeroes_high16 => Some(|x, y| y << (x & 15)),
        _ => None,
    };
    if let Some(op) = half {
        refuse_mods(ins, &["clamp", "op_sel"])?;
        let (x, y) = (rd(wv, 1)?, rd(wv, 2)?);
        for l in 0..w {
            out[l] = op(x.v[l], y.v[l]);
        }
        let d = ops[0].clone();
        write16(e, wv, &d, &out, exec)?;
        return Ok(Some(true));
    }
    match canon {
        // CDNA4 V_LSHL_ADD_U64: (S0.u64 << S1[2:0]) + S2.u64; "the shift
        // count must be between 0 and 4 ... the design treats unsupported
        // shift counts as a shift of zero".
        "v.lshl.add.u64" => {
            let x = rd64(wv, arg(ins, 1)?, Wide::U64, &ins.text)?;
            let s = rd(wv, 2)?;
            let z = rd64(wv, arg(ins, 3)?, Wide::U64, &ins.text)?;
            let mut r = [0u64; MAX_W];
            for l in 0..w {
                let sh = s.v[l] & 7;
                let sh = if sh > 4 { 0 } else { sh };
                r[l] = (x[l] << sh).wrapping_add(z[l]);
            }
            write64(wv, &ops[0], &r, exec)?;
        }
        // CDNA4 V_MOV_B64: D0.b64 = S0.b64 (a literal zero-extended, as an
        // unsigned source: provisional for the untyped b64; floating-point
        // modifiers apply on bit 63). The tags move with the bytes.
        "v.mov.b64" => {
            let o = arg(ins, 1)?;
            let r = if o.neg || o.abs {
                rd64(wv, o, Wide::F64, &ins.text)?
            } else {
                rd64(wv, o, Wide::U64, &ins.text)?
            };
            let tags = match &o.base {
                Base::Reg(f, _, _) if (f == "v" || f == "a") && !o.neg && !o.abs => {
                    Some((wv.vread(o, 0)?, wv.vread(o, 1)?))
                }
                _ => None,
            };
            let (mut lo, mut hi) = ([0u32; MAX_W], [0u32; MAX_W]);
            for l in 0..w {
                (lo[l], hi[l]) = (r[l] as u32, (r[l] >> 32) as u32);
            }
            let (tl, th) = match &tags {
                Some((a, b)) => (
                    a.tagged.then(|| a.tags(w).to_vec()),
                    b.tagged.then(|| b.tags(w).to_vec()),
                ),
                None => (None, None),
            };
            wv.vwrite(&ops[0], 0, &lo, tl.as_deref(), exec)?;
            wv.vwrite(&ops[0], 1, &hi, th.as_deref(), exec)?;
        }
        // CDNA4 V_MAD_U64_U32: {D1.u1, D0.u64} = 65'U(S0.u32) * 65'U(S1.u32)
        // + 65'U(S2.u64); V_MAD_I64_I32 the same signed. D1 is a lane mask
        // (the VOP3B SDST), 0 in inactive lanes.
        // RDNA4 spells them V_MAD_CO_U64_U32 / V_MAD_CO_I64_I32, the same.
        "v.mad.u64.u32" | "v.mad.i64.i32" | "v.mad.co.u64.u32" | "v.mad.co.i64.i32" => {
            refuse_mods(ins, &["clamp"])?;
            let signed = canon.contains("i64");
            let (x, y) = (rd(wv, 2)?, rd(wv, 3)?);
            let kind = if signed { Wide::I64 } else { Wide::U64 };
            let z = rd64(wv, arg(ins, 4)?, kind, &ins.text)?;
            let mut r = [0u64; MAX_W];
            let mut carry = 0u64;
            for l in 0..w {
                let full: i128 = if signed {
                    i128::from(x.v[l] as i32) * i128::from(y.v[l] as i32) + i128::from(z[l] as i64)
                } else {
                    i128::from(x.v[l]) * i128::from(y.v[l]) + i128::from(z[l])
                };
                r[l] = full as u64;
                if (full >> 64) & 1 != 0 && exec >> l & 1 != 0 {
                    carry |= 1 << l;
                }
            }
            write64(wv, &ops[0], &r, exec)?;
            wv.swrite64(&ops[1], carry)?;
        }
        // CDNA4 V_BFREV_B32: S0's bits reversed.
        "v.bfrev.b32" => {
            let x = rd(wv, 1)?;
            for l in 0..w {
                out[l] = x.v[l].reverse_bits();
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        // V_FFBL_B32: the index of the lowest set bit; V_FFBH_U32: the
        // count of zeros above the highest set bit; -1 (all ones) for 0.
        "v.ffbl.b32" | "v.ffbh.u32" => {
            let x = rd(wv, 1)?;
            for l in 0..w {
                out[l] = match (x.v[l], canon) {
                    (0, _) => u32::MAX,
                    (v, "v.ffbl.b32") => v.trailing_zeros(),
                    (v, _) => v.leading_zeros(),
                };
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        // CDNA4 V_CVT_F32_UBYTE0..3: u32_to_f32 of byte n (exact).
        c if c.starts_with("v.cvt.f32.ubyte") => {
            let n = u32::from(c.as_bytes()[c.len() - 1] - b'0');
            refuse_mods(ins, &["clamp", "omod"])?;
            let x = rd(wv, 1)?;
            for l in 0..w {
                out[l] = ((x.v[l] >> (8 * n) & 0xFF) as f32).to_bits();
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        // CDNA4 V_CVT_OFF_F32_I4: S0[3:0] as a signed 4-bit integer, / 16.
        "v.cvt.off.f32.i4" => {
            refuse_mods(ins, &["clamp", "omod"])?;
            let x = rd(wv, 1)?;
            for l in 0..w {
                let k = ((x.v[l] << 28) as i32) >> 28;
                out[l] = (k as f32 / 16.0).to_bits();
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        // CDNA4 V_FMAAK_F32 fma(S0, S1, K) and V_FMAMK_F32 fma(S0, K,
        // S1): v_fma_f32's rounding and NaNs.
        "v.fmaak.f32" | "v.fmamk.f32" => {
            let (a, b, c) = (rd(wv, 1)?, rd(wv, 2)?, rd(wv, 3)?);
            for l in 0..w {
                out[l] = super::alu::fma(a.v[l], b.v[l], c.v[l]);
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        // CDNA4 V_DIV_SCALE_F32 (VOP3B: D, the VCC-like SDST mask, S0, S1,
        // S2); the mask is 0 in inactive lanes.
        "v.div.scale.f32" => {
            refuse_mods(ins, &["clamp", "omod"])?;
            let (a, b, c) = (rd(wv, 2)?, rd(wv, 3)?, rd(wv, 4)?);
            let mut m = 0u64;
            for l in 0..w {
                let (d, v) = if e.facts.div_scale_keeps_snan {
                    let (d, v) = div_scale32_measured(a.v[l], b.v[l], c.v[l]);
                    let snan = a.v[l] & 0x7FFF_FFFF > 0x7F80_0000 && a.v[l] & 0x0040_0000 == 0;
                    (if snan && d != 0xFFC0_0000 { a.v[l] } else { d }, v)
                } else if e.facts.div_scale_by_exponents {
                    div_scale32_measured(a.v[l], b.v[l], c.v[l])
                } else {
                    div_scale32(a.v[l], b.v[l], c.v[l])
                };
                out[l] = d;
                if v && exec >> l & 1 != 0 {
                    m |= 1 << l;
                }
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
            wv.swrite64(&ops[1], m)?;
        }
        "v.div.scale.f64" | "v.div.fmas.f64" | "v.div.fixup.f64"
            if e.facts.div_scale_by_exponents =>
        {
            refuse_mods(ins, &["clamp", "omod"])?;
            let k0 = usize::from(canon == "v.div.scale.f64") + 1;
            let x = rd64(wv, arg(ins, k0)?, Wide::F64, &ins.text)?;
            let y = rd64(wv, arg(ins, k0 + 1)?, Wide::F64, &ins.text)?;
            let z = rd64(wv, arg(ins, k0 + 2)?, Wide::F64, &ins.text)?;
            let (vcc, mut m) = (wv.vcc, 0u64);
            let mut r = [0u64; MAX_W];
            for l in 0..w {
                r[l] = match canon {
                    "v.div.scale.f64" => {
                        let (d, v) = div_scale64_measured(x[l], y[l], z[l]);
                        if v && exec >> l & 1 != 0 {
                            m |= 1 << l;
                        }
                        d
                    }
                    "v.div.fmas.f64" => div_fmas64(x[l], y[l], z[l], vcc >> l & 1 != 0),
                    _ => div_fixup64(x[l], y[l], z[l]),
                };
            }
            write64(wv, &ops[0], &r, exec)?;
            if canon == "v.div.scale.f64" {
                wv.swrite64(&ops[1], m)?;
            }
        }
        "v.div.fmas.f32" => {
            refuse_mods(ins, &["clamp", "omod"])?;
            let (a, b, c) = (rd(wv, 1)?, rd(wv, 2)?, rd(wv, 3)?);
            let vcc = wv.vcc;
            for l in 0..w {
                out[l] = div_fmas32(a.v[l], b.v[l], c.v[l], vcc >> l & 1 != 0);
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        "v.div.fixup.f32" => {
            refuse_mods(ins, &["clamp", "omod"])?;
            let (a, b, c) = (rd(wv, 1)?, rd(wv, 2)?, rd(wv, 3)?);
            for l in 0..w {
                out[l] = div_fixup32(a.v[l], b.v[l], c.v[l]);
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        // CDNA4 V_CVT_F64_F32 (exact), V_CVT_F64_I32 / V_CVT_F64_U32
        // (exact).
        "v.cvt.f64.f32" | "v.cvt.f64.i32" | "v.cvt.f64.u32" => {
            refuse_mods(ins, &["clamp", "omod"])?;
            let x = rd(wv, 1)?;
            let mut r = [0u64; MAX_W];
            for l in 0..w {
                r[l] = match canon {
                    "v.cvt.f64.f32" => f64_of_f32(x.v[l]),
                    "v.cvt.f64.i32" => f64::from(x.v[l] as i32).to_bits(),
                    _ => f64::from(x.v[l]).to_bits(),
                };
            }
            write64(wv, &ops[0], &r, exec)?;
        }
        // CDNA4 V_CVT_F32_F64; V_CVT_I32_F64 / V_CVT_U32_F64: toward zero,
        // out-of-range values (infinities included) saturate, NaN → 0 (the
        // CLAMP bit only enables the INEXACT exception, not modelled).
        "v.cvt.f32.f64" | "v.cvt.i32.f64" | "v.cvt.u32.f64" => {
            refuse_mods(ins, &["omod"])?;
            if canon == "v.cvt.f32.f64" {
                refuse_mods(ins, &["clamp"])?;
            }
            let x = rd64(wv, arg(ins, 1)?, Wide::F64, &ins.text)?;
            for l in 0..w {
                let v = f64_of(x[l]);
                out[l] = match canon {
                    "v.cvt.f32.f64" => f32_of_f64(x[l]),
                    _ if v.is_nan() => 0,
                    "v.cvt.i32.f64" => {
                        v.trunc().clamp(-2_147_483_648.0, 2_147_483_647.0) as i32 as u32
                    }
                    _ => v.trunc().clamp(0.0, 4_294_967_295.0) as u32,
                };
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        // CDNA4 V_ADD_F64 (0.5 ULP, denormals): binary64 with one RNE
        // rounding, NaNs as thin's v_mul_f64 (the first NaN operand quieted,
        // else the default NaN).
        "v.add.f64" => {
            refuse_mods(ins, &["clamp", "omod"])?;
            let x = rd64(wv, arg(ins, 1)?, Wide::F64, &ins.text)?;
            let y = rd64(wv, arg(ins, 2)?, Wide::F64, &ins.text)?;
            let z = if canon == "v.fma.f64" {
                Some(rd64(wv, arg(ins, 3)?, Wide::F64, &ins.text)?)
            } else {
                None
            };
            let mut r = [0u64; MAX_W];
            for l in 0..w {
                let (a, b) = (f64_of(x[l]), f64_of(y[l]));
                r[l] = match (canon, &z) {
                    ("v.add.f64", _) => num::nan64(a + b, &[x[l], y[l]]),
                    ("v.mul.f64", _) => num::nan64(a * b, &[x[l], y[l]]),
                    (_, Some(z)) => num::fma_nan64(a.mul_add(b, f64_of(z[l])), x[l], y[l], z[l]),
                    _ => 0,
                };
            }
            write64(wv, &ops[0], &r, exec)?;
        }
        // RDNA4 spells them V_MAX_NUM_F64 / V_MIN_NUM_F64.
        "v.max.f64" | "v.min.f64" | "v.max.num.f64" | "v.min.num.f64" => {
            refuse_mods(ins, &["clamp", "omod"])?;
            let x = rd64(wv, arg(ins, 1)?, Wide::F64, &ins.text)?;
            let y = rd64(wv, arg(ins, 2)?, Wide::F64, &ins.text)?;
            let mut r = [0u64; MAX_W];
            for l in 0..w {
                let max = canon.starts_with("v.max");
                r[l] = if canon.contains(".num.") {
                    // maximumNumber / minimumNumber: a NaN operand, quiet
                    // or signaling, gives the other (measured on gfx1201).
                    match (num::is_nan64(x[l]), num::is_nan64(y[l])) {
                        (true, false) => y[l],
                        (false, true) => x[l],
                        _ => minmax64(x[l], y[l], max),
                    }
                } else {
                    minmax64(x[l], y[l], max)
                };
            }
            write64(wv, &ops[0], &r, exec)?;
        }
        // CDNA4 V_RCP_F64 / V_RSQ_F64 / V_SQRT_F64: "(2**29) ULP accuracy",
        // so the hardware's bits are not the guide's to give. rcp and sqrt
        // return the correctly rounded value, rsq 1 / sqrt(x) with two RNE
        // roundings (within that bound, not the hardware's approximation:
        // provisional until measured); a NaN is
        // the operand quieted, 1/±0 ±∞, rsq and sqrt of a negative number
        // the default NaN, sqrt(−0) −0.
        "v.rcp.f64" | "v.rsq.f64" | "v.sqrt.f64" => {
            refuse_mods(ins, &["clamp", "omod"])?;
            if e.facts.f64_trans_approximate {
                return Err(limit(format!(
                    "{}: the hardware's f64 approximation is not modelled (it differs from the \
                     correctly rounded value)",
                    ins.text
                )));
            }
            let x = rd64(wv, arg(ins, 1)?, Wide::F64, &ins.text)?;
            let mut r = [0u64; MAX_W];
            for l in 0..w {
                let v = f64_of(x[l]);
                let y = match canon {
                    "v.rcp.f64" => 1.0 / v,
                    "v.rsq.f64" => 1.0 / v.sqrt(),
                    _ => v.sqrt(),
                };
                r[l] = num::nan64(y, &[x[l]]);
            }
            write64(wv, &ops[0], &r, exec)?;
        }
        c if (c.starts_with("v.cmp.") || c.starts_with("v.cmpx.")) && c.ends_with(".f64") => {
            let cmpx = c.starts_with("v.cmpx.");
            let parts: Vec<&str> = c.split('.').collect();
            let kind = parts[2];
            let first = ops.len() - 2;
            let x = rd64(wv, arg(ins, first)?, Wide::F64, &ins.text)?;
            let y = rd64(wv, arg(ins, first + 1)?, Wide::F64, &ins.text)?;
            let mut m = 0u64;
            for l in 0..w {
                if exec >> l & 1 == 0 {
                    continue;
                }
                let r = if kind == "class" {
                    // CDNA4 V_CMP_CLASS_F64: S1's bit for S0's class.
                    let mask = y[l] as u32;
                    mask >> class64(x[l]) & 1 != 0
                } else {
                    super::alu::float_compare(kind, f64_of(x[l]), f64_of(y[l]))
                        .ok_or_else(|| limit(format!("instruction not emulated: {}", ins.text)))?
                };
                if r {
                    m |= 1 << l;
                }
            }
            if cmpx {
                // CDNA4: V_CMPX writes the result to EXEC (and to the SDST of
                // its VOP3 form).
                if first == 1 {
                    wv.swrite64(&ops[0], m)?;
                }
                wv.exec = m & wv.all();
            } else {
                wv.swrite64(&ops[0], m)?;
            }
        }
        _ => return Ok(None),
    }
    Ok(Some(true))
}

/// The class bit of f64 bits (CDNA4 V_CMP_CLASS_F64: 0 signaling NaN, 1
/// quiet NaN, −∞, −normal, −denormal, −0, +0, +denormal, +normal, +∞).
fn class64(x: u64) -> u32 {
    let (neg, exp, man) = (x >> 63 != 0, (x >> 52) & 0x7FF, x & 0xF_FFFF_FFFF_FFFF);
    if exp == 0x7FF && man != 0 {
        return if man >> 51 & 1 != 0 { 1 } else { 0 };
    }
    let k = if exp == 0x7FF {
        0
    } else if exp != 0 {
        1
    } else if man != 0 {
        2
    } else {
        3
    };
    if neg {
        2 + k
    } else {
        9 - k
    }
}

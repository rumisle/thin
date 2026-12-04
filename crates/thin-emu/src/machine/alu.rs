//! The ALU semantics with their tag rules
//!

use super::numbers::{self as num, f32_of};
use super::wave::{Src, Wave, MAX_W};
use super::Exec;
use crate::tags::rules::{self, Ctx as TagCtx};
use crate::tags::{src as dword_src, Lane, TagError};
use crate::{Base, Cause, EmuError, Field, Ins, Operand};

fn fault(message: String) -> EmuError {
    EmuError::new(Some(Cause::Fault), message)
}

fn limit(message: String) -> EmuError {
    EmuError::new(Some(Cause::Emulator), message)
}

/// A tag rule's failure as an emulator error.
pub fn tag_error(e: TagError) -> EmuError {
    EmuError::new(
        Some(if e.limit {
            Cause::Emulator
        } else {
            Cause::Fault
        }),
        e.message,
    )
}

/// A list field's entry `i`, or `default`.
pub fn list_at(ins: &Ins, name: &str, i: usize, default: i128) -> i128 {
    match ins.field(name) {
        Some(Field::List(l)) => l.get(i).copied().unwrap_or(default),
        Some(Field::Int(v)) => *v,
        Some(Field::True) => 1,
        None => default,
    }
}

/// An integer field, or `default`.
pub fn int_field(ins: &Ins, name: &str, default: i128) -> i128 {
    match ins.field(name) {
        Some(Field::Int(v)) => *v,
        Some(Field::True) => 1,
        Some(Field::List(l)) => l.first().copied().unwrap_or(default),
        None => default,
    }
}

// ---------------------------------------------------------------- floats

fn f(u: u32) -> f32 {
    f32_of(u)
}

/// maximumNumber / minimumNumber's NaN cases: both NaN gives x quieted
/// (RDNA4 ISA guide V_MAX_NUM_F32: `cvtToQuietNAN(S0)`); one NaN,
/// the other operand.
fn num_nans(x: u32, y: u32) -> Option<u32> {
    match (num::is_nan32(x), num::is_nan32(y)) {
        (true, true) => Some(num::nan32(f32::NAN, &[x, y])),
        (true, false) => Some(y),
        (false, true) => Some(x),
        _ => None,
    }
}

/// `max(x, y)`: IEEE maximumNumber, +0 above −0 (RDNA4 ISA guide
/// V_MAX_NUM_F32); every f32 max is this one, three-operand and DPP forms
/// included.
pub fn fmax(x: u32, y: u32) -> u32 {
    if let Some(r) = num_nans(x, y) {
        return r;
    }
    let (a, b) = (f(x), f(y));
    if a > b || (a == b && a == 0.0 && !a.is_sign_negative()) {
        x
    } else {
        y
    }
}

/// `min(x, y)`: IEEE minimumNumber, −0 below +0.
pub fn fmin(x: u32, y: u32) -> u32 {
    if let Some(r) = num_nans(x, y) {
        return r;
    }
    let (a, b) = (f(x), f(y));
    if a < b || (a == b && a == 0.0 && a.is_sign_negative()) {
        x
    } else {
        y
    }
}

/// A float compare by its mnemonic's kind: the
/// ordered ones are false for a NaN operand (lg too: less or greater),
/// their `n` negations and `neq` true; `o` / `u` ordered / unordered.
/// None for an unknown kind.
pub fn float_compare(kind: &str, a: f64, b: f64) -> Option<bool> {
    let ordered = |k: &str| match k {
        "eq" => Some(a == b),
        "lg" => Some(a < b || b < a),
        "lt" => Some(a < b),
        "le" => Some(a <= b),
        "gt" => Some(a > b),
        "ge" => Some(a >= b),
        _ => None,
    };
    Some(match kind {
        "o" => !a.is_nan() && !b.is_nan(),
        "u" => a.is_nan() || b.is_nan(),
        "neq" => !ordered("eq")?,
        k => match k.strip_prefix('n') {
            Some(rest) if !rest.is_empty() => !ordered(rest)?,
            _ => ordered(k)?,
        },
    })
}

/// `v_med3_num_f32`, in the guide's order: any
/// NaN → min3_num; else with m = max3_num: m == x → max_num(y, z), m == y
/// → max_num(x, z), else max_num(x, y). The equalities compare bits, so −0
/// is not +0 (measured on gfx1201: med3(−4, −0, +0) = −0).
fn med3_num(x: u32, y: u32, z: u32) -> u32 {
    if [x, y, z].iter().any(|v| num::is_nan32(*v)) {
        return fmin(fmin(x, y), z);
    }
    let m = fmax(fmax(x, y), z);
    if m == x {
        fmax(y, z)
    } else if m == y {
        fmax(x, z)
    } else {
        fmax(x, y)
    }
}

/// `v_max_f32` with the wave's IEEE mode set (CDNA4 ISA guide 12.7
/// V_MAX_F32): a signaling NaN gives itself quieted (S0's first), else a NaN
/// gives the other operand; +0 above −0; else `S0 >= S1 ? S0 : S1`.
pub fn fmax_ieee(x: u32, y: u32) -> u32 {
    if let Some(r) = ieee_nans(x, y) {
        return r;
    }
    let (a, b) = (f(x), f(y));
    if a == 0.0 && b == 0.0 && a.is_sign_negative() != b.is_sign_negative() {
        return if a.is_sign_negative() { y } else { x };
    }
    if a >= b {
        x
    } else {
        y
    }
}

/// `v_min_f32` with the wave's IEEE mode set (CDNA4 ISA guide 12.7
/// V_MIN_F32): as [`fmax_ieee`], −0 below +0, else `S0 < S1 ? S0 : S1`.
pub fn fmin_ieee(x: u32, y: u32) -> u32 {
    if let Some(r) = ieee_nans(x, y) {
        return r;
    }
    let (a, b) = (f(x), f(y));
    if a == 0.0 && b == 0.0 && a.is_sign_negative() != b.is_sign_negative() {
        return if a.is_sign_negative() { x } else { y };
    }
    if a < b {
        x
    } else {
        y
    }
}

/// The NaN cases of the IEEE-mode min / max: a signaling S0, then S1,
/// quieted; two quiet NaNs give S0; else a NaN gives the other operand
/// (measured on gfx942 over every pairing of two quiet and two signaling
/// NaNs with numbers, and through min3 / max3 / med3).
fn ieee_nans(x: u32, y: u32) -> Option<u32> {
    let snan = |u: u32| num::is_nan32(u) && u & 0x0040_0000 == 0;
    if snan(x) {
        Some(x | 0x0040_0000)
    } else if snan(y) {
        Some(y | 0x0040_0000)
    } else if num::is_nan32(x) && num::is_nan32(y) {
        Some(x)
    } else if num::is_nan32(x) {
        Some(y)
    } else if num::is_nan32(y) {
        Some(x)
    } else {
        None
    }
}

/// `v_med3_f32` with the wave's IEEE mode set (CDNA4 ISA guide 12.11
/// V_MED3_F32): any NaN → min3; else with m = max3: m == S0 → max(S1, S2),
/// m == S1 → max(S0, S2), else max(S0, S1); the equalities compare bits, so
/// −0 and +0 differ (measured on gfx942: med3(−2, −0, +0) = −0).
fn med3_ieee(x: u32, y: u32, z: u32) -> u32 {
    if [x, y, z].iter().any(|v| num::is_nan32(*v)) {
        return fmin_ieee(fmin_ieee(x, y), z);
    }
    let m = fmax_ieee(fmax_ieee(x, y), z);
    if m == x {
        fmax_ieee(y, z)
    } else if m == y {
        fmax_ieee(x, z)
    } else {
        fmax_ieee(x, y)
    }
}

/// The target's f32 max, min and med3.
type MinMaxOps = (
    fn(u32, u32) -> u32,
    fn(u32, u32) -> u32,
    fn(u32, u32, u32) -> u32,
);

/// The f32 max, min and med3 of a target's [`MinMax`] reading.
pub fn min_max_ops(mm: thin_target::MinMax) -> MinMaxOps {
    match mm {
        thin_target::MinMax::Number => (fmax, fmin, med3_num),
        thin_target::MinMax::IeeeMode => (fmax_ieee, fmin_ieee, med3_ieee),
    }
}

/// IEEE minimum (`max`: maximum) (RDNA4 ISA guide
/// V_MINIMUM3_F32): NaN-propagating, the first NaN of x, y quieted whether
/// signaling or not (measured on gfx1201); −0 < +0; a tie gives y.
fn minimum(x: u32, y: u32, max: bool) -> u32 {
    let (a, b) = (f(x), f(y));
    if a.is_nan() || b.is_nan() {
        return num::nan32(f32::NAN, &[x, y]);
    }
    let less = a < b || (a == 0.0 && b == 0.0 && a.is_sign_negative() && !b.is_sign_negative());
    let more = a > b || (a == 0.0 && b == 0.0 && !a.is_sign_negative() && b.is_sign_negative());
    if (!max && less) || (max && more) {
        x
    } else {
        y
    }
}

/// fma(x, y, z): one RNE rounding of the exact x·y + z (RDNA4 ISA guide
/// V_FMA_F32 "fused"; measured on gfx1201 over binary32 midpoints,
/// tests/hw/test_emu_ops.py `test_a_fused_op_rounds_as_the_gpu_does`), its
/// NaN by [`num::fma_nan32`].
pub fn fma(x: u32, y: u32, z: u32) -> u32 {
    num::fma_nan32(f(x).mul_add(f(y), f(z)), x, y, z)
}

/// `v_dot2_f32_bf16`: D = S0.lo · S1.lo + S0.hi · S1.hi + S2; one step of
/// gfx1201's dot unit ([`super::dot::step`]).
fn dot2_bf16(x: u32, y: u32, z: u32) -> u32 {
    use super::dot::{Step, BF16, F32};
    super::dot::step(&[x, x >> 16], &[y, y >> 16], z, Step::new(BF16, BF16, F32))
}

/// `v_dot2_f32_f16`: as [`dot2_bf16`] with binary16 inputs, one step of
/// the dot unit the f16 WMMAs use (agrees with gfx1201 on 256 lanes of
/// special and random inputs; a wider sweep is to come).
fn dot2_f16(x: u32, y: u32, z: u32) -> u32 {
    use super::dot::{Step, F16, F32};
    super::dot::step(&[x, x >> 16], &[y, y >> 16], z, Step::new(F16, F16, F32))
}

/// `v_dot2_f32_f16` as gfx942 computes it (fitted to 356,874 captured
/// finite lanes of `v_dot2_f32_f16`, its `neg_lo` form and
/// `v_dot2c_f32_f16`, every one matched): a fixed-point adder. With e the
/// unbiased exponent field (a denormal's the format's minimum), each
/// nonzero product's alignment exponent is e(a) + e(b) + 1 and Ep the
/// largest; E = max(Ep, e(c) - 1). The products, exact, are truncated
/// toward zero at 2^(Ep - 25) and summed; the sum is floored at 2^(E - 30)
/// and S2 floored at 2^(E - 25) (two's complement); the exact total is
/// rounded once to nearest even (denormals kept). A NaN source gives the
/// default NaN 0xFFC00000 (measured on 23,749 lanes), infinities the IEEE
/// result (423 lanes), an invalid product or sum (∞ · 0, ∞ − ∞) the default
/// NaN.
pub fn dot2_f16_aligned(x: u32, y: u32, z: u32) -> Option<u32> {
    if let Some(r) = dot2_f16_special(x, y, z) {
        return Some(r);
    }
    // (sign, significand, exponent of its unit bit) of a finite binary16 / binary32
    let h = |u: u32| -> Option<(bool, i128, i32)> {
        let (e, m) = ((u >> 10) & 0x1F, i128::from(u & 0x3FF));
        match e {
            0x1F => None,
            0 => Some((u & 0x8000 != 0, m, -14)),
            _ => Some((u & 0x8000 != 0, m | 0x400, e as i32 - 15)),
        }
    };
    let (ze, zm) = ((z >> 23) & 0xFF, i128::from(z & 0x7F_FFFF));
    let c = match ze {
        0xFF => return None,
        0 => (z >> 31 != 0, zm, -126),
        _ => (z >> 31 != 0, zm | 0x80_0000, ze as i32 - 127),
    };
    let mut prods = Vec::with_capacity(2);
    for k in 0..2 {
        let (a, b) = (h(x >> (16 * k) & 0xFFFF)?, h(y >> (16 * k) & 0xFFFF)?);
        // value: (ma mb) 2^(ea + eb - 20)
        prods.push((a.0 != b.0, a.1 * b.1, a.2 + b.2));
    }
    let nonzero: Vec<_> = prods.iter().filter(|p| p.1 != 0).collect();
    let ep = nonzero.iter().map(|p| p.2 + 1).max();
    let e_ = ep.map_or(c.2 - 1, |ep| ep.max(c.2 - 1));
    // m 2^q floored (or truncated toward zero) to a multiple of 2^lsb, in units of 2^lsb
    let quant = |neg: bool, m: i128, q: i32, lsb: i32, floor: bool| -> i128 {
        let v = if neg { -m } else { m };
        let sh = q - lsb;
        // (a right shift past the width: the floor's 0 or -1, the truncation's 0)
        let r = (-sh).min(127) as u32;
        if sh >= 0 {
            v << sh
        } else if floor || !neg {
            v >> r
        } else {
            -((-v) >> r)
        }
    };
    // the products' sum at 2^(Ep - 25), then floored at 2^(E - 30)
    let (mut p, mut ps) = (0i128, e_ - 30);
    if let Some(ep) = ep {
        ps = ep - 25;
        p = nonzero
            .iter()
            .map(|q| quant(q.0, q.1, q.2 - 20, ps, false))
            .sum();
        if e_ - 30 > ps {
            p >>= ((e_ - 30) - ps).min(127);
            ps = e_ - 30;
        }
    }
    let cv = quant(c.0, c.1, c.2 - 23, e_ - 25, true);
    let total = p + (cv << ((e_ - 25) - ps));
    if total == 0 {
        // an exact zero: -0 only when every addend is a negative zero
        let neg_zero = prods.iter().all(|q| q.1 == 0 && q.0) && c.1 == 0 && c.0;
        return Some(if neg_zero { 0x8000_0000 } else { 0 });
    }
    Some(round_i128_f32(total, ps))
}

/// [`dot2_f16_aligned`]'s result when a source is not finite.
fn dot2_f16_special(x: u32, y: u32, z: u32) -> Option<u32> {
    const NAN: u32 = 0xFFC0_0000;
    let hs = [x & 0xFFFF, x >> 16, y & 0xFFFF, y >> 16];
    let h_nan = |u: u32| u & 0x7FFF > 0x7C00;
    let h_inf = |u: u32| u & 0x7FFF == 0x7C00;
    let h_zero = |u: u32| u & 0x7FFF == 0;
    let z_nan = z & 0x7FFF_FFFF > 0x7F80_0000;
    let z_inf = z & 0x7FFF_FFFF == 0x7F80_0000;
    if !(hs.iter().any(|&u| h_nan(u) || h_inf(u)) || z_nan || z_inf) {
        return None;
    }
    if hs.iter().any(|&u| h_nan(u)) || z_nan {
        return Some(NAN);
    }
    // the infinite addends' signs (true: negative)
    let mut infs = Vec::new();
    for k in 0..2 {
        let (a, b) = (hs[k], hs[k + 2]);
        if h_inf(a) || h_inf(b) {
            if h_zero(a) || h_zero(b) {
                return Some(NAN);
            }
            infs.push((a ^ b) & 0x8000 != 0);
        }
    }
    if z_inf {
        infs.push(z >> 31 != 0);
    }
    let neg = infs[0];
    if infs.iter().any(|&s| s != neg) {
        return Some(NAN);
    }
    Some(if neg { 0xFF80_0000 } else { 0x7F80_0000 })
}

/// The f32 bits of the integer `v` times 2^k rounded once to nearest even
/// (denormals kept, past the largest finite ±∞).
fn round_i128_f32(v: i128, k: i32) -> u32 {
    let sign = if v < 0 { 0x8000_0000 } else { 0 };
    let mag = v.unsigned_abs();
    let msb = 127 - mag.leading_zeros() as i32;
    // the result's unit: 2^(e - 23) for a normal of exponent e, 2^-149 below
    let unit = (msb + k - 23).max(-149);
    let sh = unit - k;
    let mut q = if sh <= 0 {
        mag << -sh
    } else {
        let q = mag >> sh;
        let rem = mag & ((1u128 << sh) - 1);
        let half = 1u128 << (sh - 1);
        if rem > half || (rem == half && q & 1 == 1) {
            q + 1
        } else {
            q
        }
    };
    let mut unit = unit;
    if q >= 1 << 24 {
        q >>= 1;
        unit += 1;
    }
    let e = unit + 23;
    if e > 127 {
        return sign | 0x7F80_0000;
    }
    if q < 1 << 23 {
        return sign | q as u32;
    }
    sign | ((e + 127) as u32) << 23 | (q as u32 & 0x7F_FFFF)
}

fn ldexp(x: u32, e: u32) -> u32 {
    let e = (e as i32).clamp(-400, 400);
    let v = f64::from(f(x)) * 2f64.powi(e);
    num::nan32(v as f32, &[x])
}

fn frexp(x: u32) -> (u32, u32) {
    let a = f(x);
    if a.is_nan() {
        return (num::nan32(a, &[x]), 0);
    }
    if a == 0.0 || a.is_infinite() {
        return (x, 0);
    }
    let d = f64::from(a);
    let bits = d.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1022;
    let m = d / 2f64.powi(exp);
    ((m as f32).to_bits(), exp as u32)
}

fn rint_even(a: f32) -> f32 {
    a.round_ties_even()
}

/// A unary f32 op: a NaN source propagates quieted, an invalid one the
/// default NaN ([`num::nan32`]). exp, log, rcp, sqrt and rsq are gfx1201's
/// transcendental unit, bit for bit ([`super::trans32`]).
pub(super) fn unary_f32(name: &str, x: u32) -> Option<u32> {
    use super::trans32 as t;
    let a = f(x);
    let r = match name {
        "exp" | "exp.legacy" => return Some(t::exp(x)),
        "log" => return Some(t::log(x)),
        "log.legacy" => {
            return Some(if (x & 0x7FFF_FFFF) < 0x0080_0000 {
                0xFF7F_FFFF
            } else {
                t::log(x)
            });
        }
        "rcp" => return Some(t::rcp(x)),
        "sqrt" => return Some(t::sqrt(x)),
        "rsq" => return Some(t::rsq(x)),
        "ceil" => a.ceil(),
        "floor" => a.floor(),
        "rndne" => rint_even(a),
        "trunc" => a.trunc(),
        // V_FRACT_F32: x - floor(x) (an IEEE subtraction: -0 gives +0),
        // below 1 (0x3F7FFFFF at most); ±inf the default NaN (measured on
        // gfx942, 65,536 inputs).
        "fract" => {
            if a.is_infinite() {
                return Some(num::DNAN32);
            }
            if a.is_nan() {
                return Some(num::nan32(a, &[x]));
            }
            return Some((a - a.floor()).min(f32::from_bits(0x3F7F_FFFF)).to_bits());
        }
        "frexp.mant" => return Some(frexp(x).0),
        "frexp.exp" => return Some(frexp(x).1),
        _ => return None,
    };
    Some(num::nan32(r, &[x]))
}

/// Bitwise 3-input LUT (`D[i] = ttbl[{s0[i], s1[i], s2[i]}]`).
fn bitop3_u32(s0: u32, s1: u32, s2: u32, ttbl: u8) -> u32 {
    let mut r = 0u32;
    for m in 0..8u32 {
        if (ttbl >> m) & 1 != 0 {
            let p0 = if (m & 4) != 0 { s0 } else { !s0 };
            let p1 = if (m & 2) != 0 { s1 } else { !s1 };
            let p2 = if (m & 1) != 0 { s2 } else { !s2 };
            r |= p0 & p1 & p2;
        }
    }
    r
}

/// IEEE `minimum` / `maximum` at binary16: NaN-propagating (first NaN quieted),
/// `-0 < +0`, tie gives `y`.
fn minimum16(x: u32, y: u32, max: bool) -> u32 {
    let (x, y) = (x & 0xFFFF, y & 0xFFFF);
    if num::is_nan16(x) || num::is_nan16(y) {
        return num::nan16(num::DNAN16, &[x, y]);
    }
    let (a, b) = (num::f16_value(x), num::f16_value(y));
    let less = a < b || (a == 0.0 && b == 0.0 && (x & 0x8000 != 0) && (y & 0x8000 == 0));
    let more = a > b || (a == 0.0 && b == 0.0 && (x & 0x8000 == 0) && (y & 0x8000 != 0));
    if (!max && less) || (max && more) {
        x
    } else {
        y
    }
}

/// Reads a `v_dot2c_f32_bf16` operand where `NEG` negates `[15:0]` and `ABS` is
/// translated by hardware to `NEG_HI` (`[31:16]`).
fn dot2c_src(wv: &Wave, o: &Operand) -> Result<Src, EmuError> {
    let plain = Operand {
        base: o.base.clone(),
        neg: false,
        abs: false,
    };
    let mut s = wv.vread(&plain, 0)?;
    let mask = (if o.neg { 0x0000_8000 } else { 0 }) | (if o.abs { 0x8000_0000 } else { 0 });
    if mask != 0 {
        for v in &mut s.v[..wv.w] {
            *v ^= mask;
        }
    }
    Ok(s)
}

// ---------------------------------------------------------------- helpers

/// The tag context of a rule.
fn tctx<'a>(e: &'a mut Exec<'_>) -> TagCtx<'a> {
    TagCtx {
        tables: e.tables,
        sum_mode: e.sum_mode,
    }
}

fn zeros(w: usize) -> Vec<Lane> {
    vec![[0; 4]; w]
}

/// The integer rule of two sources, with a byte rule's
/// result when there is one.
fn int_rule(
    e: &mut Exec<'_>,
    w: usize,
    x: &Src,
    y: &Src,
    bytes: Option<Vec<Lane>>,
    shift: bool,
) -> Result<Option<Vec<Lane>>, EmuError> {
    if !x.tagged && !y.tagged {
        return Ok(None);
    }
    if !rules::has_records(x.tags(w)) && !rules::has_records(y.tags(w)) {
        return Ok(bytes);
    }
    let mut c = tctx(e);
    rules::integer(&mut c, x.tags(w), y.tags(w), bytes, shift)
        .map(Some)
        .map_err(tag_error)
}

/// The float rule of two sources.
fn float_rule(
    e: &mut Exec<'_>,
    w: usize,
    x: &[Lane],
    y: &[Lane],
    stat: bool,
    add: bool,
) -> Result<Option<Vec<Lane>>, EmuError> {
    let none = |t: &[Lane]| t.iter().all(|l| *l == [0; 4]);
    if none(x) && none(y) {
        return Ok(None);
    }
    if !e.sum_mode {
        let below = |t: &[Lane]| t.iter().any(|l| l.iter().any(|b| *b < -1));
        if !below(x) && !below(y) {
            return Ok(None);
        }
    }
    let _ = w;
    let mut c = tctx(e);
    rules::float(&mut c, x, y, stat, add)
        .map(Some)
        .map_err(tag_error)
}

/// A register operand moved by an M0 index (the movrel ops); an index
/// past the wave's file is the program's fault.
fn relative(wv: &Wave, o: &Operand, by: u32) -> Result<Operand, EmuError> {
    match &o.base {
        Base::Reg(f, r, n) if f == "v" || f == "s" => {
            let size = if f == "v" { wv.vt.len() } else { wv.s.len() };
            let at = r.checked_add(by).filter(|&at| (at + n) as usize <= size);
            let at = at.ok_or_else(|| {
                fault(format!(
                    "{}: relative index {by} is past the {size}-register file",
                    o.spelling()
                ))
            })?;
            Ok(Operand {
                base: Base::Reg(f.clone(), at, *n),
                neg: o.neg,
                abs: o.abs,
            })
        }
        _ => Err(fault(format!(
            "{}: relative indexing needs a numbered register",
            o.spelling()
        ))),
    }
}

fn copy_tags(x: &Src, w: usize) -> Option<Vec<Lane>> {
    x.tagged.then(|| x.tags(w).to_vec())
}

fn widen16(t: &Lane, half: usize) -> Lane {
    let (a, b) = (t[2 * half], t[2 * half + 1]);
    [a, b, a, b]
}

fn mask_bit(m: u64, l: usize) -> bool {
    m >> l & 1 != 0
}

// ------------------------------------------------------------ the ALU ops

/// Runs a VALU op whose canon is `canon` (no memory); `None` when the
/// canon is not an ALU op of this module.
pub fn valu(
    e: &mut Exec<'_>,
    wv: &mut Wave,
    ins: &Ins,
    canon: &str,
) -> Option<Result<(), EmuError>> {
    if wv.mode >> 23 & 1 == 1 && !wv.float_mode && f16_result(canon) && !CLAMPED.contains(&canon) {
        return Some(Err(limit(format!(
            "{}: MODE.FP16_OVFL is set: clamping f16 results to +/-MAX_FP16 is not modelled",
            ins.text
        ))));
    }
    let r = valu_inner(e, wv, ins, canon);
    match r {
        Ok(true) => Some(Ok(())),
        Ok(false) => None,
        // A mask read or write of vcc_hi or exec_hi: "TEXT:...".
        Err(mut err)
            if err.message == super::wave::NOT_MASK
                || err.message == super::wave::NOT_MASK_EXEC =>
        {
            err.message = format!("{}: {}", ins.text, err.message);
            Some(Err(err))
        }
        Err(err) => Some(Err(err)),
    }
}

/// The conversions to f16 that clamp under MODE.FP16_OVFL themselves (cvt.rs;
/// RTZ never overflows); on a target whose MODE is modelled, fmode clamps the
/// other f16 results it models and refuses the rest.
pub(super) const CLAMPED: [&str; 8] = [
    "v.cvt.scalef32.pk.f16.fp8",
    "v.cvt.scalef32.pk.f16.bf8",
    "v.cvt.scalef32.f16.fp8",
    "v.cvt.scalef32.f16.bf8",
    "v.cvt.f16.f32",
    "v.cvt.pk.f16.f32",
    "v.cvt.pk.rtz.f16.f32",
    "v.cvt.pkrtz.f16.f32",
];

/// Whether a vector op writes an f16 result (its first type is `f16`), the
/// results MODE.FP16_OVFL clamps; compares write masks.
pub(super) fn f16_result(canon: &str) -> bool {
    const TYPES: [&str; 16] = [
        "f16", "bf16", "f32", "f64", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "b16",
        "b32", "b64", "fp8",
    ];
    if canon.starts_with("v.cmp") {
        return false;
    }
    canon.split('.').find(|t| TYPES.contains(t) || *t == "bf8") == Some("f16")
}

/// Vector operations used by shipped kernels (see docs/dev/lift.md): untagged
/// results; None for any other canon.
fn shipped_valu(
    wv: &mut Wave,
    ins: &Ins,
    canon: &str,
    exec: u64,
) -> Result<Option<bool>, EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    let arg = |k: usize| {
        ops.get(k)
            .ok_or_else(|| fault(format!("{}: operand {k} missing", ins.text)))
    };
    let mut out = vec![0u32; w];
    match canon {
        // opcode 583: D = (x + y) << z[4:0].
        "v.add.lshl.u32" => {
            let (x, y, z) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
            );
            for l in 0..w {
                out[l] = x.v[l].wrapping_add(y.v[l]) << (z.v[l] & 31);
            }
        }
        // opcode 806: D = x + y as i32, no carry.
        "v.add.nc.i32" => {
            if ins.field("clamp").is_some() {
                return Err(limit(format!("{}: clamp not modeled", ins.text)));
            }
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            for l in 0..w {
                out[l] = x.v[l].wrapping_add(y.v[l]);
            }
        }
        // VOP1 opcode 43, VOP3 427: the value of v.rcp.f32.
        "v.rcp.iflag.f32" => {
            let x = wv.vread(arg(1)?, 0)?;
            for l in 0..w {
                out[l] = unary_f32("rcp", x.v[l]).expect("rcp is a unary f32 op");
            }
        }
        _ => return Ok(None),
    }
    wv.vwrite(&ops[0], 0, &out, None, exec)?;
    Ok(Some(true))
}

/// Scalar operations used by shipped kernels; false for any other canon.
fn shipped_salu(wv: &mut Wave, ins: &Ins, canon: &str) -> Result<bool, EmuError> {
    let ops = &ins.operands;
    let r = |wv: &Wave, k: usize| -> Result<u32, EmuError> {
        let o = ops
            .get(k)
            .ok_or_else(|| fault(format!("{}: operand {k} missing", ins.text)))?;
        Ok(wv.sread(o)? as u32)
    };
    let d = match canon {
        // SOP1 opcode 2: if SCC, D = x; SCC unchanged.
        "s.cmov.b32" => {
            if wv.scc {
                let x = r(wv, 1)?;
                wv.swrite(&ops[0], u64::from(x))?;
            }
            return Ok(true);
        }
        // SOP2 opcode 46: the high half of the signed 64-bit product.
        "s.mul.hi.i32" => {
            let p = i64::from(r(wv, 1)? as i32) * i64::from(r(wv, 2)? as i32);
            (p >> 32) as u32
        }
        // SOP1 opcode 21: |x| as i32; SCC = D != 0.
        "s.abs.i32" => {
            let v = (r(wv, 1)? as i32).wrapping_abs() as u32;
            wv.scc = v != 0;
            v
        }
        // SOP2 opcode 3: D = x - y; SCC = signed overflow.
        "s.sub.co.i32" => {
            let (x, y) = (r(wv, 1)?, r(wv, 2)?);
            let v = x.wrapping_sub(y);
            wv.scc = (x >> 31 != y >> 31) && (x >> 31 != v >> 31);
            v
        }
        // SOP2 opcode 42: ((1 << x[4:0]) - 1) << y[4:0].
        "s.bfm.b32" => {
            let (x, y) = (r(wv, 1)?, r(wv, 2)?);
            ((1u32 << (x & 31)).wrapping_sub(1)) << (y & 31)
        }
        // SOP1 opcode 15: x's low 16 bits sign-extended.
        "s.sext.i32.i16" => i32::from(r(wv, 1)? as u16 as i16) as u32,
        "s.sext.i32.i8" => i32::from(r(wv, 1)? as u8 as i8) as u32,
        // SOP2 S_PACK_{LL,LH,HH}_B32_B16: D = {S1 half, S0 half}; SCC unchanged.
        "s.pack.ll.b32.b16" => (r(wv, 1)? & 0xFFFF) | (r(wv, 2)? << 16),
        "s.pack.lh.b32.b16" => (r(wv, 1)? & 0xFFFF) | (r(wv, 2)? & 0xFFFF_0000),
        "s.pack.hh.b32.b16" => (r(wv, 1)? >> 16) | (r(wv, 2)? & 0xFFFF_0000),
        _ => return Ok(false),
    };
    wv.swrite(&ops[0], u64::from(d))?;
    Ok(true)
}

/// The 32-bit integer adds and subtracts under VOP3 CLMP: the result
/// saturated to the type's range (RDNA4 ISA guide "clamp"; measured on
/// gfx1201 for V_SUB_NC_U32: an unsigned borrow gives 0).
fn clamped_int(name: &str) -> Option<fn(u32, u32) -> u32> {
    Some(match name {
        "v.add.u32" => |x, y| x.saturating_add(y),
        "v.sub.u32" => |x, y| x.saturating_sub(y),
        "v.subrev.u32" => |x, y| y.saturating_sub(x),
        "v.add.nc.i32" => |x, y| (x as i32).saturating_add(y as i32) as u32,
        "v.sub.nc.i32" => |x, y| (x as i32).saturating_sub(y as i32) as u32,
        // CDNA4 V_ADD_I32 / V_SUB_I32 (VOP3): saturation in the signed domain.
        "v.add.i32" => |x, y| (x as i32).saturating_add(y as i32) as u32,
        "v.sub.i32" => |x, y| (x as i32).saturating_sub(y as i32) as u32,
        _ => return None,
    })
}

fn binop_int(name: &str) -> Option<fn(u32, u32) -> u32> {
    Some(match name {
        "v.add.u32" => |x, y| x.wrapping_add(y),
        "v.sub.u32" => |x, y| x.wrapping_sub(y),
        "v.subrev.u32" => |x, y| y.wrapping_sub(x),
        // CDNA4 V_ADD_I32 / V_SUB_I32: D0.i32 = S0.i32 +/- S1.i32 (no carry).
        "v.add.i32" => |x, y| x.wrapping_add(y),
        "v.sub.i32" => |x, y| x.wrapping_sub(y),
        "v.xor.b32" => |x, y| x ^ y,
        "v.mul.lo.u32" => |x, y| x.wrapping_mul(y),
        "v.min.i32" => |x, y| (x as i32).min(y as i32) as u32,
        "v.max.i32" => |x, y| (x as i32).max(y as i32) as u32,
        "v.min.u32" => |x, y| x.min(y),
        "v.max.u32" => |x, y| x.max(y),
        "v.ashrrev.i32" => |x, y| ((y as i32) >> (x & 31)) as u32,
        _ => return None,
    })
}

fn untagged_int2(name: &str) -> Option<fn(u32, u32, usize) -> u32> {
    Some(match name {
        "v.mul.hi.u32" => |x, y, _| ((u64::from(x) * u64::from(y)) >> 32) as u32,
        "v.bfm.b32" => |x, y, _| ((1u64 << (x & 31)) - 1).wrapping_shl(y & 31) as u32,
        "v.bcnt.u32.b32" => |x, y, _| x.count_ones().wrapping_add(y),
        "v.mbcnt.lo.u32.b32" => |x, y, l| {
            let n = l.min(32) as u32;
            let m = if n == 0 {
                0
            } else {
                x & (u32::MAX >> (32 - n))
            };
            m.count_ones().wrapping_add(y)
        },
        "v.mbcnt.hi.u32.b32" => |x, y, l| {
            let n = l.saturating_sub(32).min(32) as u32;
            let m = if n == 0 {
                0
            } else {
                x & (u32::MAX >> (32 - n))
            };
            m.count_ones().wrapping_add(y)
        },
        _ => return None,
    })
}

/// A float op with its rule's (stat, add).
type FloatOp = (fn(u32, u32) -> u32, bool, bool);

/// The two-source f32 arithmetic. A NaN by [`num::nan32`] with the operands
/// in source order, a subtraction's negated one negated (measured: v_sub's
/// NaN subtrahend and v_subrev's NaN src0 come out sign-flipped).
/// RDNA4's 16-bit integer VALU ops on the sources' low halves (the
/// result to the low half, the high half kept): add / sub (no carry),
/// mul_lo, min / max, and the reversed shifts (amount S0[3:0]).
fn int16_op(name: &str) -> Option<fn(u32, u32) -> u32> {
    Some(match name {
        "v.add.nc.u16" | "v.add.nc.i16" => |x, y| x.wrapping_add(y),
        "v.sub.nc.u16" | "v.sub.nc.i16" => |x, y| x.wrapping_sub(y),
        "v.mul.lo.u16" => |x, y| x.wrapping_mul(y),
        "v.max.u16" => |x, y| x.max(y),
        "v.min.u16" => |x, y| x.min(y),
        "v.max.i16" => |x, y| (x as u16 as i16).max(y as u16 as i16) as u16 as u32,
        "v.min.i16" => |x, y| (x as u16 as i16).min(y as u16 as i16) as u16 as u32,
        "v.lshrrev.b16" => |x, y| y >> (x & 15),
        "v.ashrrev.i16" => |x, y| ((y as u16 as i16) >> (x & 15)) as u16 as u32,
        _ => return None,
    })
}

pub(super) fn float2(name: &str) -> Option<FloatOp> {
    const S: u32 = 0x8000_0000;
    Some(match name {
        "v.add.f32" => (|x, y| num::nan32(f(x) + f(y), &[x, y]), false, true),
        "v.sub.f32" => (|x, y| num::nan32(f(x) - f(y), &[x, y ^ S]), false, true),
        "v.subrev.f32" => (|x, y| num::nan32(f(y) - f(x), &[x ^ S, y]), false, true),
        "v.mul.f32" => (|x, y| num::nan32(f(x) * f(y), &[x, y]), false, false),
        // RDNA4 V_MUL_DX9_ZERO_F32: +0 when either source is ±0 (the
        // other ∞ or NaN included), else the product.
        "v.mul.dx9.zero.f32" => (
            |x, y| {
                if x & 0x7FFF_FFFF == 0 || y & 0x7FFF_FFFF == 0 {
                    0
                } else {
                    num::nan32(f(x) * f(y), &[x, y])
                }
            },
            false,
            false,
        ),
        _ => return None,
    })
}

#[allow(clippy::too_many_lines)]
fn valu_inner(e: &mut Exec<'_>, wv: &mut Wave, ins: &Ins, canon: &str) -> Result<bool, EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    let exec = wv.exec;
    let mut out = [0u32; MAX_W];
    let arg = |k: usize| {
        ops.get(k)
            .ok_or_else(|| fault(format!("{}: operand {k} missing", ins.text)))
    };

    if let Some(done) = super::ext::valu(e, wv, ins, canon)? {
        return Ok(done);
    }
    if let Some(op) = int16_op(canon) {
        if ins.field("op_sel").is_some() || ins.field("clamp").is_some() {
            return Err(limit(format!(
                "{}: op_sel and clamp are not modelled",
                ins.text
            )));
        }
        let (x, y) = (
            low16(wv, arg(1)?, &ins.text)?,
            low16(wv, arg(2)?, &ins.text)?,
        );
        let old = wv.vread(&ops[0], 0)?;
        let low = int_rule(e, w, &x, &y, None, false)?;
        let mut t = zeros(w);
        for l in 0..w {
            out[l] = (old.v[l] & 0xFFFF_0000) | (op(x.v[l], y.v[l]) & 0xFFFF);
            let (r, o) = (low.as_ref().map_or([0; 4], |r| r[l]), old.tag(l));
            t[l] = [r[0], r[1], o[2], o[3]];
        }
        let tagged = low.is_some() || old.tagged;
        wv.vwrite(&ops[0], 0, &out, tagged.then_some(t.as_slice()), exec)?;
        return Ok(true);
    }
    if let Some(op) = clamped_int(canon).filter(|_| ins.field("clamp").is_some()) {
        let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
        for l in 0..w {
            out[l] = op(x.v[l], y.v[l]);
        }
        let t = int_rule(e, w, &x, &y, None, false)?;
        wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        return Ok(true);
    }
    if let Some(op) = binop_int(canon) {
        let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
        for l in 0..w {
            out[l] = op(x.v[l], y.v[l]);
        }
        let t = int_rule(e, w, &x, &y, None, false)?;
        wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        return Ok(true);
    }
    if let Some(done) = shipped_valu(wv, ins, canon, exec)? {
        return Ok(done);
    }
    if let Some(op) = untagged_int2(canon) {
        let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
        for l in 0..w {
            out[l] = op(x.v[l], y.v[l], l);
        }
        wv.vwrite(&ops[0], 0, &out, None, exec)?;
        return Ok(true);
    }
    if let Some((op, stat, add)) = float2(canon) {
        let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
        for l in 0..w {
            out[l] = op(x.v[l], y.v[l]);
        }
        let t = float_rule(e, w, x.tags(w), y.tags(w), stat, add)?;
        wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        return Ok(true);
    }
    match canon {
        "v.max.f32" | "v.min.f32" | "v.max.num.f32" | "v.min.num.f32" => {
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            let max = canon.starts_with("v.max");
            let (fmax, fmin, _) = min_max_ops(e.facts.min_max);
            for l in 0..w {
                out[l] = if max {
                    fmax(x.v[l], y.v[l])
                } else {
                    fmin(x.v[l], y.v[l])
                };
            }
            let t = float_rule(e, w, x.tags(w), y.tags(w), true, false)?;
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        "v.and.b32" | "v.or.b32" | "v.lshlrev.b32" | "v.lshrrev.b32" => {
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            let mut bytes = zeros(w);
            for l in 0..w {
                let (a, b) = (x.v[l], y.v[l]);
                match canon {
                    "v.and.b32" => {
                        out[l] = a & b;
                        bytes[l] = rules::and_lane(a, &x.tag(l), b, &y.tag(l));
                    }
                    "v.or.b32" => {
                        out[l] = a | b;
                        bytes[l] = rules::or_lane(a, &x.tag(l), b, &y.tag(l));
                    }
                    "v.lshlrev.b32" => {
                        out[l] = b << (a & 31);
                        bytes[l] = rules::shift_lane(&y.tag(l), a, true);
                    }
                    _ => {
                        out[l] = b >> (a & 31);
                        bytes[l] = rules::shift_lane(&y.tag(l), a, false);
                    }
                }
            }
            let shift = canon.contains("sh");
            let t = if !x.tagged && !y.tagged {
                None
            } else if shift {
                // For shifts only the shifted value counts.
                let amount = Src::splat(0);
                int_rule(e, w, &y, &amount, Some(bytes), true)?
            } else {
                int_rule(e, w, &x, &y, Some(bytes), false)?
            };
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        // RDNA4 ISA guide V_MUL_U32_U24 / V_MAD_U32_U24: the
        // sources' low 24 bits, the high byte ignored (measured on gfx1201:
        // 2048 of 2048 lanes with high bytes set, tests/hw/test_emu_ops.py).
        "v.mul.u32.u24" | "v.mad.u32.u24" => {
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            let mad = canon.starts_with("v.mad");
            let z = if mad {
                Some(wv.vread(arg(3)?, 0)?)
            } else {
                None
            };
            for l in 0..w {
                out[l] = (x.v[l] & 0xFF_FFFF).wrapping_mul(y.v[l] & 0xFF_FFFF);
                if let Some(z) = &z {
                    out[l] = out[l].wrapping_add(z.v[l]);
                }
            }
            let t = match &z {
                Some(_) => None,
                None => int_rule(e, w, &x, &y, None, false)?,
            };
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        // RDNA4 ISA guide V_AND_OR_B32: D = (S0 & S1) | S2. The
        // tags are and of x and y, then or of that with z.
        "v.and.or.b32" => {
            let (x, y, z) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
            );
            let mut m = Src::splat(0);
            let mut bytes = zeros(w);
            for l in 0..w {
                m.v[l] = x.v[l] & y.v[l];
                bytes[l] = rules::and_lane(x.v[l], &x.tag(l), y.v[l], &y.tag(l));
            }
            if let Some(t) = int_rule(e, w, &x, &y, Some(bytes), false)? {
                m.t = t;
                m.tagged = true;
            }
            let mut bytes = zeros(w);
            for l in 0..w {
                out[l] = m.v[l] | z.v[l];
                bytes[l] = rules::or_lane(m.v[l], &m.tag(l), z.v[l], &z.tag(l));
            }
            let t = int_rule(e, w, &m, &z, Some(bytes), false)?;
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        // RDNA4 ISA guide V_MUL_I32_I24: D = 32'I(S0.i24) *
        // 32'I(S1.i24), the sources' low 24 bits sign-extended; the product's
        // low 32 bits. Tags as v_mul_u32_u24's.
        "v.mul.i32.i24" => {
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            let i24 = |v: u32| (v << 8) as i32 >> 8;
            for l in 0..w {
                out[l] = i24(x.v[l]).wrapping_mul(i24(y.v[l])) as u32;
            }
            let t = int_rule(e, w, &x, &y, None, false)?;
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        "v.lshl.add.u32" | "v.lshl.or.b32" | "v.add3.u32" => {
            let (x, y, z) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
            );
            for l in 0..w {
                out[l] = match canon {
                    "v.lshl.add.u32" => (x.v[l] << (y.v[l] & 31)).wrapping_add(z.v[l]),
                    "v.lshl.or.b32" => (x.v[l] << (y.v[l] & 31)) | z.v[l],
                    _ => x.v[l].wrapping_add(y.v[l]).wrapping_add(z.v[l]),
                };
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        "v.med3.i32" | "v.max3.i32" | "v.min3.i32" => {
            let (x, y, z) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
            );
            for l in 0..w {
                let mut v = [x.v[l] as i32, y.v[l] as i32, z.v[l] as i32];
                out[l] = match canon {
                    "v.max3.i32" => v[0].max(v[1]).max(v[2]) as u32,
                    "v.min3.i32" => v[0].min(v[1]).min(v[2]) as u32,
                    _ => {
                        v.sort_unstable();
                        v[1] as u32
                    }
                };
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        // v.bfe.i32: RDNA4 ISA guide V_BFE_I32, tmp = (S0.i32 >>
        // S1[4:0]) & ((1 << S2[4:0]) - 1), D = signext_from_bit(tmp,
        // S2[4:0]) (width 0: 0); the field's bytes take the unsigned
        // extract's tags, the sign bytes above it none.
        "v.bfe.u32" | "v.bfe.i32" => {
            let (x, y, z) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
            );
            let signed = canon == "v.bfe.i32";
            let mut t = zeros(w);
            for l in 0..w {
                let (off, width) = (y.v[l] & 31, z.v[l] & 31);
                let shifted = if signed {
                    ((x.v[l] as i32) >> off) as u32
                } else {
                    x.v[l] >> off
                };
                out[l] = if width == 0 {
                    0
                } else if signed {
                    ((shifted << (32 - width)) as i32 >> (32 - width)) as u32
                } else {
                    shifted & ((1u64 << width) - 1) as u32
                };
                t[l] = rules::bfe_lane(&x.tag(l), y.v[l], z.v[l]);
            }
            let t = x.tagged.then_some(t);
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        // RDNA4 ISA guide Table 40 and V_MOVREL*: the raw
        // register number plus M0 (unsigned; MOVRELSD_2 takes M0[9:0] for
        // the source and M0[25:16] for the destination). Past the file is
        // a fault, as any register past it is.
        "v.movrels.b32" | "v.movreld.b32" | "v.movrelsd.b32" | "v.movrelsd.2.b32" => {
            let m0 = wv.m0;
            let (by_src, by_dst) = match canon {
                "v.movrels.b32" => (Some(m0), 0),
                "v.movreld.b32" => (None, m0),
                "v.movrelsd.b32" => (Some(m0), m0),
                _ => (Some(m0 & 0x3ff), m0 >> 16 & 0x3ff),
            };
            let src = match by_src {
                Some(by) => relative(wv, arg(1)?, by)?,
                None => arg(1)?.clone(),
            };
            let x = wv.vread(&src, 0)?;
            out[..w].copy_from_slice(&x.v[..w]);
            let dst = relative(wv, &ops[0], by_dst)?;
            wv.vwrite(&dst, 0, &out, copy_tags(&x, w).as_deref(), exec)?;
        }
        "v.mov.b32"
        | "v.accvgpr.read.b32"
        | "v.accvgpr.write.b32"
        | "v.accvgpr.mov.b32"
        | "v.not.b32" => {
            let x = wv.vread(arg(1)?, 0)?;
            for l in 0..w {
                out[l] = if canon == "v.not.b32" {
                    !x.v[l]
                } else {
                    x.v[l]
                };
            }
            wv.vwrite(&ops[0], 0, &out, copy_tags(&x, w).as_deref(), exec)?;
        }
        "v.cndmask.b32" => {
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            let m = wv.sread64(arg(3)?)?;
            let mut t = zeros(w);
            for l in 0..w {
                let pick = mask_bit(m, l);
                out[l] = if pick { y.v[l] } else { x.v[l] };
                t[l] = if pick { y.tag(l) } else { x.tag(l) };
            }
            let t = (x.tagged || y.tagged).then_some(t);
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        "v.perm.b32" => {
            let (x, y, s) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
            );
            let mut t = zeros(w);
            for l in 0..w {
                let bytes: [u8; 8] = {
                    let (yb, xb) = (y.v[l].to_le_bytes(), x.v[l].to_le_bytes());
                    [yb[0], yb[1], yb[2], yb[3], xb[0], xb[1], xb[2], xb[3]]
                };
                let mut r = 0u32;
                for k in 0..4 {
                    let sel = (s.v[l] >> (8 * k)) & 0xFF;
                    let b = match sel {
                        0..=7 => u32::from(bytes[sel as usize]),
                        8..=11 => {
                            let src = bytes[(2 * (sel - 8) + 1) as usize];
                            if src & 0x80 != 0 {
                                0xFF
                            } else {
                                0
                            }
                        }
                        12 => 0,
                        _ => 0xFF,
                    };
                    r |= b << (8 * k);
                }
                out[l] = r;
                t[l] = rules::perm_lane(&x.tag(l), &y.tag(l), s.v[l]);
            }
            let t = (x.tagged || y.tagged).then_some(t);
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        "v.pk.add.u16" | "v.pk.add.i16" | "v.pk.sub.u16" | "v.pk.sub.i16" | "v.pk.max.i16"
        | "v.pk.min.i16" | "v.pk.max.u16" | "v.pk.min.u16" | "v.pk.mul.lo.u16" => {
            if ins.field("clamp").is_some() {
                return Err(limit(format!("{}: clamp not modelled", ins.text)));
            }
            // VOP3P: the low result half takes source i's half op_sel[i], the
            // high one its half op_sel_hi[i] (0: low, 1: high).
            let sel = |h: usize, i: usize| -> u32 {
                let (field, default) = if h == 0 {
                    ("op_sel", 0)
                } else {
                    ("op_sel_hi", 1)
                };
                16 * list_at(ins, field, i, default) as u32
            };
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            for l in 0..w {
                let mut r = 0u32;
                for h in 0..2 {
                    let (a, b) = ((x.v[l] >> sel(h, 0)) as u16, (y.v[l] >> sel(h, 1)) as u16);
                    let v = match canon {
                        "v.pk.mul.lo.u16" => a.wrapping_mul(b),
                        "v.pk.max.i16" => (a as i16).max(b as i16) as u16,
                        "v.pk.min.i16" => (a as i16).min(b as i16) as u16,
                        "v.pk.max.u16" => a.max(b),
                        "v.pk.min.u16" => a.min(b),
                        "v.pk.sub.u16" | "v.pk.sub.i16" => a.wrapping_sub(b),
                        _ => a.wrapping_add(b),
                    };
                    r |= u32::from(v) << (16 * h);
                }
                out[l] = r;
            }
            let t = if rules::has_records(x.tags(w)) || rules::has_records(y.tags(w)) {
                float_rule(e, w, x.tags(w), y.tags(w), false, false)?
            } else {
                None
            };
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        // a * b + c per half, the low 16 bits (signedness only matters to clamp)
        "v.pk.mad.u16" | "v.pk.mad.i16" => {
            if ins.field("clamp").is_some() {
                return Err(limit(format!("{}: clamp not modelled", ins.text)));
            }
            let sel = |h: usize, i: usize| -> u32 {
                let (field, default) = if h == 0 {
                    ("op_sel", 0)
                } else {
                    ("op_sel_hi", 1)
                };
                16 * list_at(ins, field, i, default) as u32
            };
            let (x, y, z) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
            );
            for l in 0..w {
                let mut r = 0u32;
                for h in 0..2 {
                    let (a, b, c) = (
                        (x.v[l] >> sel(h, 0)) as u16,
                        (y.v[l] >> sel(h, 1)) as u16,
                        (z.v[l] >> sel(h, 2)) as u16,
                    );
                    r |= u32::from(a.wrapping_mul(b).wrapping_add(c)) << (16 * h);
                }
                out[l] = r;
            }
            if [&x, &y, &z].iter().any(|s| rules::has_records(s.tags(w))) {
                return Err(limit(format!("{}: tagged sources not modelled", ins.text)));
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        "v.add.co.u32" | "v.addc.co.u32" | "v.subbrev.co.u32" => {
            let (x, y) = (wv.vread(arg(2)?, 0)?, wv.vread(arg(3)?, 0)?);
            let cin = if canon == "v.add.co.u32" {
                0
            } else {
                wv.sread64(arg(4)?)?
            };
            let mut carry = 0u64;
            for l in 0..w {
                let c = u64::from(mask_bit(cin, l));
                let (r, wrapped) = if canon == "v.subbrev.co.u32" {
                    let r = i64::from(y.v[l]) - i64::from(x.v[l]) - c as i64;
                    (r as u32, r < 0)
                } else {
                    let r = u64::from(x.v[l]) + u64::from(y.v[l]) + c;
                    (r as u32, r >= 1 << 32)
                };
                out[l] = r;
                // The carry / borrow-out is a lane mask: 0 in inactive lanes.
                if wrapped && mask_bit(exec, l) {
                    carry |= 1 << l;
                }
            }
            let t = if canon == "v.subbrev.co.u32" {
                copy_tags(&y, w)
            } else {
                None
            };
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
            wv.swrite64(&ops[1], carry)?;
        }
        "v.sub.co.u32" | "v.subrev.co.u32" | "v.subb.co.u32" => {
            // gfx1201's vector borrow chain: the
            // borrow-out a full mask, 0 in inactive lanes, untagged.
            let (x, y) = (wv.vread(arg(2)?, 0)?, wv.vread(arg(3)?, 0)?);
            let bin = if canon == "v.subb.co.u32" {
                wv.sread64(arg(4)?)?
            } else {
                0
            };
            let mut borrow = 0u64;
            for l in 0..w {
                let b = u64::from(mask_bit(bin, l));
                let (a, c) = if canon == "v.subrev.co.u32" {
                    (y.v[l], x.v[l])
                } else {
                    (x.v[l], y.v[l])
                };
                out[l] = a.wrapping_sub(c).wrapping_sub(b as u32);
                if u64::from(c) + b > u64::from(a) && mask_bit(exec, l) {
                    borrow |= 1 << l;
                }
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
            wv.swrite64(&ops[1], borrow)?;
        }
        "v.lshlrev.b64" | "v.lshrrev.b64" | "v.ashrrev.i64" => {
            let x = wv.vread(arg(1)?, 0)?;
            let (lo, hi) = (wv.vread(arg(2)?, 0)?, wv.vread(arg(2)?, 1)?);
            let mut out2 = [0u32; MAX_W];
            for l in 0..w {
                let v = u64::from(lo.v[l]) | u64::from(hi.v[l]) << 32;
                let s = x.v[l] & 63;
                let r = match canon {
                    "v.lshlrev.b64" => v << s,
                    "v.lshrrev.b64" => v >> s,
                    _ => ((v as i64) >> s) as u64,
                };
                out[l] = r as u32;
                out2[l] = (r >> 32) as u32;
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
            wv.vwrite(&ops[0], 1, &out2, None, exec)?;
        }
        "v.readfirstlane.b32" | "v.readlane.b32" => {
            let x = wv.vread(arg(1)?, 0)?;
            let lane = if canon == "v.readfirstlane.b32" {
                if exec == 0 {
                    0
                } else {
                    exec.trailing_zeros() as usize
                }
            } else {
                (wv.sread(arg(2)?)? as usize) & (w - 1)
            };
            wv.swrite(&ops[0], u64::from(x.v[lane]))?;
        }
        "v.writelane.b32" => {
            let s = wv.vread(arg(1)?, 0)?;
            let lane = (wv.sread(arg(2)?)? as usize) & (w - 1);
            wv.vwrite(&ops[0], 0, &s.v, None, 1 << lane)?;
        }
        // V_SWAP_B32: the two registers exchange values (and tags) in the active lanes.
        "v.swap.b32" => {
            let (a, b) = (wv.vread(&ops[0], 0)?, wv.vread(arg(1)?, 0)?);
            let (ta, tb): (Vec<_>, Vec<_>) = (0..w).map(|l| (a.tag(l), b.tag(l))).unzip();
            wv.vwrite(&ops[0], 0, &b.v, b.tagged.then_some(tb.as_slice()), exec)?;
            wv.vwrite(arg(1)?, 0, &a.v, a.tagged.then_some(ta.as_slice()), exec)?;
        }
        "v.permlane16.b32" => permlane16(wv, ins, false)?,
        "v.permlanex16.b32" => permlane16(wv, ins, true)?,
        "v.permlane16.swap.b32" => permlane_swap(wv, ins, false)?,
        "v.permlane32.swap.b32" => permlane_swap(wv, ins, true)?,
        "v.prng.b32" => {
            let x = wv.vread(arg(1)?, 0)?;
            for l in 0..w {
                out[l] = num::prng_b32(x.v[l]);
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        "v.bitop3.b32" | "v.bitop3.b16" => {
            let ttbl = int_field(ins, "bitop3", 0) as u8;
            let (x, y, z) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
            );
            if canon == "v.bitop3.b32" {
                for l in 0..w {
                    out[l] = bitop3_u32(x.v[l], y.v[l], z.v[l], ttbl);
                }
                wv.vwrite(&ops[0], 0, &out, None, exec)?;
            } else {
                let hw = super::cvt::hw_opsel(ins);
                let (sh0, sh1, sh2, dh) = (
                    (hw & 1) as usize,
                    ((hw >> 1) & 1) as usize,
                    ((hw >> 2) & 1) as usize,
                    ((hw >> 3) & 1) as usize,
                );
                let old = wv.vread(&ops[0], 0)?;
                let mut t: Vec<Lane> = old.tags(w).to_vec();
                for l in 0..w {
                    let s0 = (x.v[l] >> (16 * sh0)) & 0xFFFF;
                    let s1 = (y.v[l] >> (16 * sh1)) & 0xFFFF;
                    let s2 = (z.v[l] >> (16 * sh2)) & 0xFFFF;
                    let v16 = bitop3_u32(s0, s1, s2, ttbl) & 0xFFFF;
                    out[l] = super::cvt::put_half(old.v[l], dh, v16);
                    t[l][2 * dh] = 0;
                    t[l][2 * dh + 1] = 0;
                }
                wv.vwrite(&ops[0], 0, &out, old.tagged.then_some(t.as_slice()), exec)?;
            }
        }
        "v.ashr.pk.i8.i32" | "v.ashr.pk.u8.i32" => {
            let signed = canon == "v.ashr.pk.i8.i32";
            let dh = ((super::cvt::hw_opsel(ins) >> 3) & 1) as usize;
            let (x, y, z, old) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
                wv.vread(&ops[0], 0)?,
            );
            let mut t: Vec<Lane> = old.tags(w).to_vec();
            let sat8 = |n: i32| -> u32 {
                if signed {
                    u32::from(n.clamp(-128, 127) as i8 as u8)
                } else {
                    u32::from(n.clamp(0, 255) as u8)
                }
            };
            for l in 0..w {
                let sh = z.v[l] & 31;
                let b0 = sat8((x.v[l] as i32) >> sh);
                let b1 = sat8((y.v[l] as i32) >> sh);
                out[l] = super::cvt::put_half(old.v[l], dh, b0 | (b1 << 8));
                t[l][2 * dh] = 0;
                t[l][2 * dh + 1] = 0;
            }
            wv.vwrite(&ops[0], 0, &out, old.tagged.then_some(t.as_slice()), exec)?;
        }
        // V_MOV_B16: D.b16 = S0.b16, the destination's other half kept
        // (a `vN.h` operand is a high half).
        "v.mov.b16" => {
            if ops.len() != 2 || ins.field("op_sel").is_some() {
                return Err(fault(format!("{}: two operands, no op_sel", ins.text)));
            }
            let x = low16(wv, &ops[1], &ins.text)?;
            let old = wv.vread(&ops[0], 0)?;
            let mut t = zeros(w);
            for l in 0..w {
                out[l] = (old.v[l] & 0xFFFF_0000) | x.v[l];
                let (a, o) = (x.tag(l), old.tag(l));
                t[l] = [a[0], a[1], o[2], o[3]];
            }
            let tagged = x.tagged || old.tagged;
            wv.vwrite(&ops[0], 0, &out, tagged.then_some(t.as_slice()), exec)?;
        }
        "v.lshlrev.b16" | "v.max.num.f16" | "v.max.f16" | "v.min.f16" | "v.pack.b32.f16"
        | "v.add.f16" | "v.sub.f16" | "v.subrev.f16" | "v.mul.f16" | "v.fma.f16"
        | "v.div.fixup.f16" => half16(e, wv, ins, canon)?,
        "v.exp.f16" | "v.log.f16" | "v.rcp.f16" | "v.sqrt.f16" | "v.rsq.f16" => {
            trans16(e, wv, ins, canon)?;
        }
        "v.fma.mix.f32" => fma_mix(e, wv, ins, None)?,
        "v.fma.mixlo.f16" => fma_mix(e, wv, ins, Some(0))?,
        "v.fma.mixhi.f16" => fma_mix(e, wv, ins, Some(1))?,
        "v.mul.f64" | "v.fma.f64" | "v.fmac.f64" => f64_op(e, wv, ins, canon)?,
        "v.pk.fma.f32" | "v.pk.mul.f32" | "v.pk.add.f32" | "v.pk.mov.b32" => {
            pk_f32_op(e, wv, ins, canon)?;
        }
        "v.pk.minimum3.f16" | "v.pk.maximum3.f16" => {
            pk_minmax3_f16(e, wv, ins, canon == "v.pk.maximum3.f16")?;
        }
        c if c.ends_with(".dpp") => {
            if !dpp(e, wv, ins, c)? {
                return Ok(false);
            }
        }
        "v.fma.f32" | "v.fmac.f32" | "v.dot2.f32.bf16" | "v.dot2c.f32.bf16" | "v.dot2.f32.f16"
        | "v.dot2c.f32.f16" => {
            let is_dot2c = canon.starts_with("v.dot2c.");
            let (x, y) = if is_dot2c {
                (dot2c_src(wv, arg(1)?)?, dot2c_src(wv, arg(2)?)?)
            } else {
                (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?)
            };
            let z = if matches!(canon, "v.fma.f32" | "v.dot2.f32.bf16" | "v.dot2.f32.f16") {
                wv.vread(arg(3)?, 0)?
            } else {
                wv.vread(&ops[0], 0)?
            };
            let (xm, ym, clamp) = if matches!(canon, "v.dot2.f32.bf16" | "v.dot2.f32.f16") {
                let m = |i: usize| {
                    (if list_at(ins, "neg_lo", i, 0) & 1 != 0 {
                        0x0000_8000
                    } else {
                        0
                    }) | (if list_at(ins, "neg_hi", i, 0) & 1 != 0 {
                        0x8000_0000
                    } else {
                        0
                    })
                };
                (
                    m(0),
                    m(1),
                    ins.field("clamp").is_some_and(|f| field_int(f) != 0),
                )
            } else {
                (0, 0, false)
            };
            for l in 0..w {
                let mut r = if canon == "v.dot2.f32.f16" || canon == "v.dot2c.f32.f16" {
                    let (a, b) = (x.v[l] ^ xm, y.v[l] ^ ym);
                    (e.facts.dot2_f16_aligned)
                        .then(|| dot2_f16_aligned(a, b, z.v[l]))
                        .flatten()
                        .unwrap_or_else(|| dot2_f16(a, b, z.v[l]))
                } else if canon.contains("dot2") {
                    dot2_bf16(x.v[l] ^ xm, y.v[l] ^ ym, z.v[l])
                } else {
                    fma(x.v[l], y.v[l], z.v[l])
                };
                if clamp {
                    let fv = f(r);
                    r = if fv.is_nan() || fv <= 0.0 {
                        0
                    } else if fv >= 1.0 {
                        1.0f32.to_bits()
                    } else {
                        r
                    };
                }
                out[l] = r;
            }
            let t = match float_rule(e, w, x.tags(w), y.tags(w), false, false)? {
                Some(p) => float_rule(e, w, &p, z.tags(w), false, true)?,
                None => float_rule(e, w, &zeros(w), z.tags(w), false, true)?,
            };
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        "v.max3.f32" | "v.min3.f32" | "v.med3.f32" | "v.max3.num.f32" | "v.min3.num.f32"
        | "v.med3.num.f32" | "v.minimum3.f32" | "v.maximum3.f32" | "v.minmax.num.f32"
        | "v.maxmin.num.f32" => {
            let (x, y, z) = (
                wv.vread(arg(1)?, 0)?,
                wv.vread(arg(2)?, 0)?,
                wv.vread(arg(3)?, 0)?,
            );
            let (fmax, fmin, med3) = min_max_ops(e.facts.min_max);
            for l in 0..w {
                let (a, b, c) = (x.v[l], y.v[l], z.v[l]);
                out[l] = match canon {
                    "v.minimum3.f32" => minimum(minimum(a, b, false), c, false),
                    "v.maximum3.f32" => minimum(minimum(a, b, true), c, true),
                    // Measured on gfx1201: MINMAX takes the min first.
                    "v.minmax.num.f32" => fmax(fmin(a, b), c),
                    "v.maxmin.num.f32" => fmin(fmax(a, b), c),
                    c3 if c3.starts_with("v.max3") => fmax(fmax(a, b), c),
                    c3 if c3.starts_with("v.min3") => fmin(fmin(a, b), c),
                    _ => med3(a, b, c),
                };
            }
            let t = match float_rule(e, w, x.tags(w), y.tags(w), true, false)? {
                Some(p) => float_rule(e, w, &p, z.tags(w), true, false)?,
                None => float_rule(e, w, &zeros(w), z.tags(w), true, false)?,
            };
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        // V_PK_MUL_F16 / V_PK_ADD_F16 / V_PK_FMA_F16: each half by the
        // scalar f16 op ([`arith16`], [`fma16`]) on the halves op_sel
        // (low result) and op_sel_hi (high result) pick.
        // V_PK_{LSHLREV,LSHRREV}_B16 / V_PK_ASHRREV_I16: each half of S1
        // shifted by S0's half's [3:0], the halves picked by op_sel (low
        // result) and op_sel_hi (high result).
        "v.pk.lshlrev.b16" | "v.pk.lshrrev.b16" | "v.pk.ashrrev.i16" => {
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            for half in 0..2 {
                let pick = |k: usize| {
                    let s = if half == 0 {
                        list_at(ins, "op_sel", k, 0)
                    } else {
                        list_at(ins, "op_sel_hi", k, 1)
                    };
                    (s as u32 & 1) * 16
                };
                let (sx, sy) = (pick(0), pick(1));
                for l in 0..w {
                    let (a, b) = ((x.v[l] >> sx) & 15, (y.v[l] >> sy) & 0xFFFF);
                    let h = match canon {
                        "v.pk.lshlrev.b16" => (b << a) & 0xFFFF,
                        "v.pk.lshrrev.b16" => b >> a,
                        _ => ((b as u16 as i16) >> a) as u16 as u32,
                    };
                    out[l] = super::cvt::put_half(out[l], half, h);
                }
            }
            wv.vwrite(&ops[0], 0, &out, None, exec)?;
        }
        "v.pk.mul.f16" | "v.pk.add.f16" | "v.pk.fma.f16" | "v.pk.max.f16" | "v.pk.min.f16" => {
            if ins.field("clamp").is_some() {
                return Err(limit(format!("{}: clamp not modelled", ins.text)));
            }
            let fma = canon == "v.pk.fma.f16";
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            let z = if fma {
                Some(wv.vread(arg(3)?, 0)?)
            } else {
                None
            };
            let mut t = zeros(w);
            let mut any = false;
            for half in 0..2 {
                let pick = |k: usize| {
                    let s = if half == 0 {
                        list_at(ins, "op_sel", k, 0)
                    } else {
                        list_at(ins, "op_sel_hi", k, 1)
                    };
                    s as usize & 1
                };
                let (sx, sy, sz) = (pick(0), pick(1), pick(2));
                // NEG_LO / NEG_HI negate the source half that goes into this
                // result half (measured on gfx942 for v_pk_fma_f16)
                let neg = |k: usize| {
                    let field = if half == 0 { "neg_lo" } else { "neg_hi" };
                    (list_at(ins, field, k, 0) as u32 & 1) << 15
                };
                let (nx, ny, nz) = (neg(0), neg(1), neg(2));
                for l in 0..w {
                    let xh = (x.v[l] >> (16 * sx) & 0xFFFF) ^ nx;
                    let yh = (y.v[l] >> (16 * sy) & 0xFFFF) ^ ny;
                    let h = match &z {
                        Some(z) => fma16(xh, yh, (z.v[l] >> (16 * sz) & 0xFFFF) ^ nz),
                        None if canon == "v.pk.add.f16" => arith16("v.add.f16", xh, yh),
                        None if canon == "v.pk.max.f16" => minmax16_ieee(xh, yh, true),
                        None if canon == "v.pk.min.f16" => minmax16_ieee(xh, yh, false),
                        None => arith16("v.mul.f16", xh, yh),
                    };
                    out[l] = (out[l] & !(0xFFFF << (16 * half))) | (h << (16 * half));
                }
                let xt: Vec<Lane> = (0..w).map(|l| widen16(&x.tag(l), sx)).collect();
                let yt: Vec<Lane> = (0..w).map(|l| widen16(&y.tag(l), sy)).collect();
                let add = canon == "v.pk.add.f16";
                let mut r = float_rule(e, w, &xt, &yt, false, add)?;
                if let Some(z) = &z {
                    let zt: Vec<Lane> = (0..w).map(|l| widen16(&z.tag(l), sz)).collect();
                    r = float_rule(e, w, &r.unwrap_or_else(|| zeros(w)), &zt, false, true)?;
                }
                if let Some(r) = r {
                    any = true;
                    for l in 0..w {
                        t[l][2 * half] = r[l][0];
                        t[l][2 * half + 1] = r[l][1];
                    }
                }
            }
            wv.vwrite(&ops[0], 0, &out, any.then_some(t.as_slice()), exec)?;
        }
        "v.ldexp.f32" => {
            let (x, y) = (wv.vread(arg(1)?, 0)?, wv.vread(arg(2)?, 0)?);
            for l in 0..w {
                out[l] = ldexp(x.v[l], y.v[l]);
            }
            let t = copy_tags(&x, w);
            wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)?;
        }
        c if c.starts_with("v.cmp.") => {
            cmp(wv, ins, c)?;
        }
        c if c.starts_with("v.cmpx.") => {
            cmpx(wv, ins, c)?;
        }
        c if c.starts_with("v.cvt.") => {
            return super::cvt::cvt(wv, ins, c, e.facts.fnuz_fp8, e.facts.zeroes_high16);
        }
        c => {
            let Some(name) = c.strip_prefix("v.").and_then(|r| r.strip_suffix(".f32")) else {
                return Ok(false);
            };
            let name = match name {
                "frexp.exp.i32" => "frexp.exp",
                n => n,
            };
            let x = wv.vread(arg(1)?, 0)?;
            for l in 0..w {
                match unary_f32(name, x.v[l]) {
                    Some(v) => out[l] = v,
                    None => return Ok(false),
                }
            }
            wv.vwrite(&ops[0], 0, &out, copy_tags(&x, w).as_deref(), exec)?;
        }
    }
    Ok(true)
}

fn is_nan16(h: u32) -> bool {
    num::is_nan16(h)
}

/// The low half of a 16-bit op's source (RDNA4 ISA guide: VOP3
/// OPSEL 0 reads bits 15:0), with abs and neg on its sign, bit 15
/// its tags with the half's two bytes in bytes 0–1. A float
/// constant has no f16 value here: gfx1201's encoder takes integer
/// constants only for 16-bit sources, their 32-bit pattern's low half.
fn low16(wv: &Wave, o: &Operand, text: &str) -> Result<Src, EmuError> {
    if let Base::Literal(_, t) = &o.base {
        let int = t.parse::<i64>().is_ok() || t.trim_start_matches('-').starts_with("0x");
        if !int && !t.is_empty() {
            return Err(limit(format!(
                "{text}: the float constant {t} of a 16-bit source is not modelled"
            )));
        }
    }
    let plain = Operand {
        base: o.base.clone(),
        neg: false,
        abs: false,
    };
    let mut x = wv.vread(&plain, 0)?;
    for v in &mut x.v[..wv.w] {
        *v &= 0xFFFF;
        if o.abs {
            *v &= 0x7FFF;
        }
        if o.neg {
            *v ^= 0x8000;
        }
    }
    if x.tagged {
        for t in x.tags_mut().iter_mut() {
            *t = [t[0], t[1], 0, 0];
        }
    }
    Ok(x)
}

/// `max_num` at binary16: IEEE
/// maximumNumber, +0 above −0; both NaN: `cvtToQuietNAN(S0)`.
/// CDNA V_MAX_F16 / V_MIN_F16 (IEEE mode), as [`fmax_ieee`] / [`fmin_ieee`]
/// in binary16: a signaling S0, then S1, quieted; two quiet NaNs give S0;
/// one NaN gives the other operand; −0 below +0 (measured on gfx942, plain,
/// packed and op_sel forms).
fn minmax16_ieee(x: u32, y: u32, max: bool) -> u32 {
    let snan = |u: u32| is_nan16(u) && u & 0x0200 == 0;
    if snan(x) {
        return x | 0x0200;
    }
    if snan(y) {
        return y | 0x0200;
    }
    match (is_nan16(x), is_nan16(y)) {
        (true, true) => return x,
        (true, false) => return y,
        (false, true) => return x,
        _ => {}
    }
    let (a, b) = (num::f16_value(x), num::f16_value(y));
    if a == 0.0 && b == 0.0 && (x ^ y) & 0x8000 != 0 {
        let x_neg = x & 0x8000 != 0;
        return if x_neg == max { y } else { x };
    }
    if max == (a >= b) {
        x
    } else {
        y
    }
}

fn fmax16(x: u32, y: u32) -> u32 {
    match (is_nan16(x), is_nan16(y)) {
        (true, true) => num::nan16(x, &[x, y]),
        (true, false) => y,
        (false, true) => x,
        _ => {
            let (a, b) = (num::f16_value(x), num::f16_value(y));
            let pos_zero = a == 0.0 && b == 0.0 && x & 0x8000 == 0 && y & 0x8000 != 0;
            if a > b || pos_zero {
                x
            } else {
                y
            }
        }
    }
}

/// RDNA4 V_ADD_F16 / V_SUB_F16 / V_SUBREV_F16 / V_MUL_F16 on binary16
/// values: the exact result (exact in binary64: sums and products of two
/// binary16 values fit its significand) rounded once to binary16 with
/// round to nearest even, denormals kept; a NaN source quieted
/// (`cvtToQuietNAN`), an invalid operation the default NaN.
fn arith16(canon: &str, x: u32, y: u32) -> u32 {
    let (a, b) = (num::f16_value(x), num::f16_value(y));
    let (r, ops) = match canon {
        "v.add.f16" => (a + b, [x, y]),
        "v.sub.f16" => (a - b, [x, y ^ 0x8000]),
        "v.subrev.f16" => (b - a, [x ^ 0x8000, y]),
        _ => (a * b, [x, y]),
    };
    num::nan16(num::f16_one(r), &ops)
}

/// RDNA4 V_DIV_FIXUP_F16 (S0 the quotient, S1 the denominator, S2 the
/// numerator), as the guide's pseudocode.
fn div_fixup16(s0: u32, s1: u32, s2: u32) -> u32 {
    let sign = (s1 ^ s2) & 0x8000;
    let (d, n) = (num::f16_value(s1), num::f16_value(s2));
    if n.is_nan() {
        return s2 | 0x200;
    }
    if d.is_nan() {
        return s1 | 0x200;
    }
    if (d == 0.0 && n == 0.0) || (d.is_infinite() && n.is_infinite()) {
        return 0xFE00;
    }
    if d == 0.0 || n.is_infinite() {
        return sign | 0x7C00;
    }
    if d.is_infinite() || n == 0.0 {
        return sign;
    }
    sign | (s0 & 0x7FFF)
}

/// RDNA4 V_FMA_F16: `S0 * S1 + S2` with one rounding to binary16 (round
/// to nearest even, denormals kept). The product is exact in binary64;
/// the sum is exact there unless the product is far below an ulp of S2,
/// and then rounding it in binary64 cannot reach a binary16 tie, so the
/// binary16 rounding of the binary64 sum is the single rounding.
fn fma16(x: u32, y: u32, z: u32) -> u32 {
    let r = num::f16_value(x) * num::f16_value(y) + num::f16_value(z);
    num::nan16(num::f16_one(r), &[x, y, z])
}

/// The 16-bit ops of shipped kernels: RDNA4 ISA guide V_LSHLREV_B16
/// (`D0.u16 = S1.u16 << S0[3:0]`), V_MAX_NUM_F16 ([`fmax16`]) and
/// V_PACK_B32_F16 (`D0[31:16] = S1.f16; D0[15:0] = S0.f16`). The
/// sources are their low halves (OPSEL 0; gfx1201's forms take no op_sel,
/// one given is a limit). A 16-bit result goes to the low half and the high
/// half keeps the register's value and tags (VOP3 OPSEL, dest 0:
/// `{prev_dst_vgpr[31:16], result[15:0]}`). pack's halves are f16 values:
/// a NaN is quieted (measured on gfx1201: each half its own), anything else its
/// bits. Tags: the shift's
/// byte rule within the half, max's float rule on the halves, and
/// pack's byte move.
fn half16(e: &mut Exec<'_>, wv: &mut Wave, ins: &Ins, canon: &str) -> Result<(), EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    if ins.field("op_sel").is_some() {
        return Err(limit(format!(
            "{}: op_sel is not modelled (no {} form of {canon} takes it)",
            ins.text, e.facts.name
        )));
    }
    let fma = matches!(canon, "v.fma.f16" | "v.div.fixup.f16");
    if ops.len() != 3 + usize::from(fma) {
        return Err(fault(format!(
            "{}: {} operands",
            ins.text,
            3 + usize::from(fma)
        )));
    }
    if ins.field("clamp").is_some() || ins.field("omod").is_some() {
        return Err(limit(format!(
            "{}: clamp and omod are not modelled",
            ins.text
        )));
    }
    let (x, y) = (
        low16(wv, &ops[1], &ins.text)?,
        low16(wv, &ops[2], &ins.text)?,
    );
    let z = if fma {
        Some(low16(wv, &ops[3], &ins.text)?)
    } else {
        None
    };
    let exec = wv.exec;
    let mut out = [0u32; MAX_W];
    if canon == "v.pack.b32.f16" {
        let one = |h: u32| num::nan16(h, &[h]);
        let mut t = zeros(w);
        for l in 0..w {
            out[l] = one(x.v[l]) | one(y.v[l]) << 16;
            let (a, b) = (x.tag(l), y.tag(l));
            t[l] = [a[0], a[1], b[0], b[1]];
        }
        let tagged = x.tagged || y.tagged;
        return wv.vwrite(&ops[0], 0, &out, tagged.then_some(t.as_slice()), exec);
    }
    let old = wv.vread(&ops[0], 0)?;
    let low = if canon == "v.lshlrev.b16" {
        let mut bytes = zeros(w);
        for l in 0..w {
            let a = x.v[l] & 15;
            out[l] = (y.v[l] << a) & 0xFFFF;
            bytes[l] = rules::shift_lane(&y.tag(l), a, true);
            bytes[l][2..].fill(0);
        }
        let amount = Src::splat(0);
        int_rule(e, w, &y, &amount, Some(bytes), true)?
    } else {
        for l in 0..w {
            let (a, b) = (x.v[l], y.v[l]);
            out[l] = match canon {
                "v.max.num.f16" => fmax16(a, b),
                "v.max.f16" => minmax16_ieee(a, b, true),
                "v.min.f16" => minmax16_ieee(a, b, false),
                "v.fma.f16" => {
                    let c = z.as_ref().map_or(0, |z| z.v[l]);
                    fma16(a, b, c)
                }
                "v.div.fixup.f16" => {
                    let c = z.as_ref().map_or(0, |z| z.v[l]);
                    div_fixup16(a, b, c)
                }
                _ => arith16(canon, a, b),
            };
        }
        let wide = |s: &Src| -> Vec<Lane> { (0..w).map(|l| widen16(&s.tag(l), 0)).collect() };
        let (stat, add) = match canon {
            "v.max.num.f16" | "v.max.f16" | "v.min.f16" => (true, false),
            "v.mul.f16" | "v.fma.f16" => (false, false),
            _ => (false, true),
        };
        let xy = float_rule(e, w, &wide(&x), &wide(&y), stat, add)?;
        match &z {
            Some(z) => {
                let p = xy.unwrap_or_else(|| zeros(w));
                float_rule(e, w, &p, &wide(z), false, true)?
            }
            None => xy,
        }
    };
    // The high half kept, or zeroed where the target zeroes 16-bit results.
    let keep = !e.facts.zeroes_high16;
    let mut t = zeros(w);
    for l in 0..w {
        let (r, o) = (low.as_ref().map_or([0; 4], |r| r[l]), old.tag(l));
        if keep {
            out[l] |= old.v[l] & 0xFFFF_0000;
            t[l] = [r[0], r[1], o[2], o[3]];
        } else {
            t[l] = [r[0], r[1], 0, 0];
        }
    }
    let tagged = low.is_some() || (keep && old.tagged);
    wv.vwrite(&ops[0], 0, &out, tagged.then_some(t.as_slice()), exec)
}

/// An f16 transcendental of a binary16 value (`name`: exp, log, rcp, sqrt,
/// rsq; 2^x, log2 x, 1/x, √x, 1/√x): one RNE rounding of the exact result
/// to binary16, denormals kept in and out; a NaN source quieted, an invalid
/// one (log, √, 1/√ of a negative) the default NaN 0xFE00 (measured on
/// gfx1201 over all 65 536 inputs of each, tests/hw/test_emu_ops.py
/// `test_an_f16_transcendental_is_the_gpus`). The binary64 value rounded is
/// within 2^-52 relatively of the exact one, far closer than binary16's
/// midpoints come to an exact result of these functions (the same 65 536
/// inputs agree).
pub fn trans16_value(name: &str, h: u32) -> u32 {
    let h = h & 0xFFFF;
    if num::is_nan16(h) {
        return h | 0x200;
    }
    let x = num::f16_value(h);
    let r = match name {
        "exp" => x.exp2(),
        "log" => x.log2(),
        "rcp" => 1.0 / x,
        "sqrt" => x.sqrt(),
        _ => 1.0 / x.sqrt(),
    };
    if r.is_nan() {
        return num::DNAN16;
    }
    num::f16_one(r)
}

/// `v_exp_f16` … `v_rsq_f16 d, s`: the low half of s by [`trans16_value`]
/// into d's low half, the high half kept (OPSEL destination 0). Tags: the
/// source's low bytes, the old high bytes.
fn trans16(e: &mut Exec<'_>, wv: &mut Wave, ins: &Ins, canon: &str) -> Result<(), EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    if ins.field("op_sel").is_some() || ins.field("clamp").is_some() {
        return Err(limit(format!(
            "{}: op_sel and clamp are not modelled on {}",
            ins.text, e.facts.name
        )));
    }
    if ops.len() != 2 {
        return Err(fault(format!("{}: two operands", ins.text)));
    }
    let name = canon.trim_start_matches("v.").trim_end_matches(".f16");
    let x = low16(wv, &ops[1], &ins.text)?;
    let old = wv.vread(&ops[0], 0)?;
    let mut out = [0u32; MAX_W];
    let mut t = zeros(w);
    // The high half kept, or zeroed where the target zeroes 16-bit results.
    let keep = !e.facts.zeroes_high16;
    for l in 0..w {
        let (a, o) = (x.tag(l), old.tag(l));
        if keep {
            out[l] = trans16_value(name, x.v[l]) | old.v[l] & 0xFFFF_0000;
            t[l] = [a[0], a[1], o[2], o[3]];
        } else {
            out[l] = trans16_value(name, x.v[l]);
            t[l] = [a[0], a[1], 0, 0];
        }
    }
    let tagged = x.tagged || (keep && old.tagged);
    wv.vwrite(&ops[0], 0, &out, tagged.then_some(t.as_slice()), wv.exec)
}

/// `v_fma_mix_f32 d, s0, s1, s2` (RDNA4 ISA guide V_FMA_MIX_F32,
/// "OPSEL for MIX instructions"): source i is S[i].f32 when op_sel_hi[i] is
/// 0, else f16_to_f32 of S[i]'s half op_sel[i] (exact, [`num::f32_of_f16`]);
/// the operand's abs (the NEG_HI field, an absolute value for MIX ops) and
/// neg act on that f32 value (an f16 NaN keeps its payload, quieted);
/// D = fma(in0, in1, in2) rounded once ([`fma`]; measured on gfx1201 over
/// binary32 midpoints), its NaN by [`num::fma_nan32`]. Tags: the fused
/// rule, a source's tags those of the bytes it reads (an f16 half's two
/// bytes widened).
///
/// V_FMA_MIXLO_F16 / V_FMA_MIXHI_F16 (`half` Some(0) / Some(1)): the same
/// fma rounded once to binary16 into the low / high half, the other half
/// kept ([`f16_of_fma`]: the exact sum, a far smaller addend still breaking
/// a binary16 tie, measured on gfx942); a NaN result is the f32 one's binary16.
/// `a * b + c` rounded once to binary16 (bits): the product is exact in f64
/// (two binary32 values), the sum's rounding error kept by a two-sum, and a
/// nonzero error moves the f64 sum one ulp its way before the binary16
/// rounding, so an addend below the f64 sum's precision still decides a tie.
fn f16_of_fma(a: f32, b: f32, c: f32) -> u32 {
    let p = f64::from(a) * f64::from(b);
    let c = f64::from(c);
    let s = p + c;
    if !s.is_finite() {
        return num::f16_one(s);
    }
    let bb = s - p;
    let err = (p - (s - bb)) + (c - bb);
    let s = if err > 0.0 {
        s.next_up()
    } else if err < 0.0 {
        s.next_down()
    } else {
        s
    };
    num::f16_one(s)
}

fn fma_mix(
    e: &mut Exec<'_>,
    wv: &mut Wave,
    ins: &Ins,
    half: Option<usize>,
) -> Result<(), EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    if ops.len() != 4 {
        return Err(fault(format!("{}: four operands", ins.text)));
    }
    let mut ins_f32 = Vec::with_capacity(3);
    let mut tags = Vec::with_capacity(3);
    for i in 0..3 {
        let o = &ops[1 + i];
        let (half, sel) = (
            list_at(ins, "op_sel_hi", i, 0) != 0,
            list_at(ins, "op_sel", i, 0) as usize & 1,
        );
        // A float inline constant read as an f16 source is that value in
        // binary16 (LLVM's mix operands: "the inline immediate values are
        // really f16 converted to f32"); ±0.5, ±1, ±2, ±4 are exact there.
        // 1/(2*pi) and a high-half select of a constant are not modelled.
        let mut constant = None;
        if let (true, Base::Literal(_, t)) = (half, &o.base) {
            if t.contains('.') {
                let exact = t
                    .parse::<f32>()
                    .ok()
                    .filter(|c| [0.5, 1.0, 2.0, 4.0].contains(&c.abs()) && sel == 0);
                let Some(c) = exact else {
                    return Err(limit(format!(
                        "{}: the float constant {t} as an f16 mix source is not modelled",
                        ins.text
                    )));
                };
                constant = Some(c.to_bits());
            }
        }
        let plain = Operand {
            base: o.base.clone(),
            neg: false,
            abs: false,
        };
        let mut x = wv.vread(&plain, 0)?;
        if let Some(bits) = constant {
            // as the f16 bits the conversion below reads
            x.v = [num::f16_of_f32(bits); MAX_W];
        }
        let mut v = [0u32; MAX_W];
        for l in 0..w {
            v[l] = if half {
                num::f32_of_f16(x.v[l] >> (16 * sel) & 0xFFFF)
            } else {
                x.v[l]
            };
            if o.abs {
                v[l] &= 0x7FFF_FFFF;
            }
            if o.neg {
                v[l] ^= 0x8000_0000;
            }
        }
        ins_f32.push(v);
        tags.push(if half {
            (0..w).map(|l| widen16(&x.tag(l), sel)).collect()
        } else {
            x.tags(w).to_vec()
        });
    }
    let mut out = [0u32; MAX_W];
    let old = match half {
        Some(_) => Some(wv.vread(&ops[0], 0)?),
        None => None,
    };
    for l in 0..w {
        let [a, b, c] = [ins_f32[0][l], ins_f32[1][l], ins_f32[2][l]];
        let r = fma(a, b, c);
        out[l] = match (half, &old) {
            (Some(h), Some(old)) => {
                let v = if num::is_nan32(r) {
                    num::f16_of_f32(r)
                } else {
                    f16_of_fma(f(a), f(b), f(c))
                };
                super::cvt::put_half(old.v[l], h, v)
            }
            _ => r,
        };
    }
    let t = match float_rule(e, w, &tags[0], &tags[1], false, false)? {
        Some(p) => float_rule(e, w, &p, &tags[2], false, true)?,
        None => float_rule(e, w, &zeros(w), &tags[2], false, true)?,
    };
    let t = match (half, &old) {
        (Some(h), Some(old)) => {
            let any = t.is_some();
            let r = t.unwrap_or_else(|| zeros(w));
            (old.tagged || any).then(|| {
                (0..w)
                    .map(|l| {
                        let mut o = old.tag(l);
                        o[2 * h] = r[l][0];
                        o[2 * h + 1] = r[l][1];
                        o
                    })
                    .collect::<Vec<Lane>>()
            })
        }
        _ => t,
    };
    let exec = wv.exec;
    wv.vwrite(&ops[0], 0, &out, t.as_deref(), exec)
}

/// A 64-bit float source (RDNA4 ISA guide "Integer constants are
/// sign-extended for 64-bit sources"; gfx1201's encoder takes no other
/// constant for one): per lane its value, with abs and neg on bit 63
/// and its tags, the source of its eight bytes on each byte.
fn src64(wv: &Wave, o: &Operand, text: &str) -> Result<([u64; MAX_W], Vec<Lane>), EmuError> {
    let w = wv.w;
    let mut v = [0u64; MAX_W];
    let mut t = zeros(w);
    match &o.base {
        Base::Literal(c, s) if super::ext::inline_f64(*c, s).is_some() => {
            // CDNA4 / RDNA4 inline float constants at double precision.
            v[..w].fill(super::ext::inline_f64(*c, s).unwrap_or(0));
        }
        Base::Literal(c, s) => {
            let hex = s.trim_start_matches('-').starts_with("0x");
            let inline = s.parse::<i64>().is_ok_and(|k| (-16..=64).contains(&k));
            if !(s.is_empty() || hex || s.parse::<i64>().is_ok()) {
                return Err(limit(format!(
                    "{text}: the constant {s} of a 64-bit float source is not modelled"
                )));
            }
            // An inline integer is its 64-bit value; a 32-bit literal is an
            // f64's high dword, the low one zero (CDNA4 6.2.1.1, RDNA4 the
            // same).
            v[..w].fill(if inline || s.is_empty() {
                *c as i32 as i64 as u64
            } else {
                u64::from(*c) << 32
            });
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
                let (a, b) = (lo.tag(l), hi.tag(l));
                t[l] = [dword_src(&[a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]); 4];
            }
        }
    }
    for x in &mut v[..w] {
        if o.abs {
            *x &= !(1 << 63);
        }
        if o.neg {
            *x ^= 1 << 63;
        }
    }
    Ok((v, t))
}

/// `v_mul_f64 d, x, y` and `v_fma_f64 d, x, y, z` (RDNA4 ISA guide
/// V_MUL_F64: `D0.f64 = S0.f64 * S1.f64`; V_FMA_F64: `fma(S0.f64, S1.f64,
/// S2.f64)`, both 0.5 ULP with denormals): binary64 with one RNE rounding
/// (the fma fused), a NaN by [`num::nan64`] and [`num::fma_nan64`]. Tags: the float rule (the
/// fused rule for fma) on each source's eight bytes, on both dwords.
fn f64_op(e: &mut Exec<'_>, wv: &mut Wave, ins: &Ins, canon: &str) -> Result<(), EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    // V_FMAC_F64: fma(S0, S1, D), the destination the addend.
    let fmac = canon == "v.fmac.f64";
    let fma = canon == "v.fma.f64" || fmac;
    if ops.len() != if canon == "v.fma.f64" { 4 } else { 3 } {
        return Err(fault(format!("{}: operand count", ins.text)));
    }
    let (x, xt) = src64(wv, &ops[1], &ins.text)?;
    let (y, yt) = src64(wv, &ops[2], &ins.text)?;
    let z = if fma {
        Some(src64(wv, &ops[if fmac { 0 } else { 3 }], &ins.text)?)
    } else {
        None
    };
    let (mut lo, mut hi) = ([0u32; MAX_W], [0u32; MAX_W]);
    for l in 0..w {
        let (a, b) = (f64::from_bits(x[l]), f64::from_bits(y[l]));
        let r = match &z {
            Some((z, _)) => num::fma_nan64(a.mul_add(b, f64::from_bits(z[l])), x[l], y[l], z[l]),
            None => num::nan64(a * b, &[x[l], y[l]]),
        };
        (lo[l], hi[l]) = (r as u32, (r >> 32) as u32);
    }
    let p = float_rule(e, w, &xt, &yt, false, false)?;
    let t = match &z {
        Some((_, zt)) => float_rule(e, w, &p.unwrap_or_else(|| zeros(w)), zt, false, true)?,
        None => p,
    };
    let exec = wv.exec;
    wv.vwrite(&ops[0], 0, &lo, t.as_deref(), exec)?;
    wv.vwrite(&ops[0], 1, &hi, t.as_deref(), exec)
}

/// `v.permlane16.b32 d, x, s1, s2`: lane 16·row + i of an active
/// lane takes x of lane 16·row + nibble i of s2:s1 (including its tags);
/// `v.permlanex16.b32` (`cross`) takes it from the other row of its pair,
/// 16·(row ^ 1) + nibble i. op_sel[0] is FI, op_sel[1] BOUND_CTRL. An
/// inactive source lane leaves d unwritten (FI 0, BC 0), gives 0 (FI 0,
/// BC 1), or is read anyway (FI 1).
fn permlane16(wv: &mut Wave, ins: &Ins, cross: bool) -> Result<(), EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    if ops.len() != 4 {
        return Err(fault(format!("{}: four operands", ins.text)));
    }
    let modified = ops.iter().any(|o| o.neg || o.abs)
        || ["abs", "neg", "neg_lo", "neg_hi", "omod", "clamp"]
            .iter()
            .any(|f| ins.field(f).is_some());
    if modified {
        return Err(limit(format!(
            "{}: abs, neg and omod are not emulated",
            ins.text
        )));
    }
    let x = wv.vread(&ops[1], 0)?;
    let lanesel = wv.sread(&ops[2])? & 0xFFFF_FFFF | (wv.sread(&ops[3])? & 0xFFFF_FFFF) << 32;
    let (fi, bc) = (
        list_at(ins, "op_sel", 0, 0) != 0,
        list_at(ins, "op_sel", 1, 0) != 0,
    );
    let exec = wv.exec;
    let mut out = [0u32; MAX_W];
    let mut tags = vec![[0; 4]; w];
    let mut write = 0u64;
    for l in (0..w).filter(|l| exec >> l & 1 != 0) {
        let i = l % 16;
        let row = if cross { (l - i) ^ 16 } else { l - i };
        let src = row + ((lanesel >> (4 * i)) & 15) as usize;
        let live = exec >> src & 1 != 0;
        if live || fi {
            out[l] = x.v[src];
            tags[l] = x.tag(src);
        } else if !bc {
            continue;
        }
        write |= 1 << l;
    }
    let t = x.tagged.then_some(&tags[..]);
    wv.vwrite(&ops[0], 0, &out, t, write)
}

/// CDNA 4 `v_permlane16_swap_b32` (`swap32 = false`) and `v_permlane32_swap_b32`
/// (`swap32 = true`): swaps even rows / lower 32 lanes of `src0` (`ops[1]`) with
/// odd rows / upper 32 lanes of `vdst` (`ops[0]`), honoring `exec`, `fi`, and
/// `bound_ctrl` on both destinations and supporting `vdst == src0`.
fn permlane_swap(wv: &mut Wave, ins: &Ins, swap32: bool) -> Result<(), EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    if ops.len() != 2 {
        return Err(fault(format!("{}: two operands", ins.text)));
    }
    let modified = ops.iter().any(|o| o.neg || o.abs)
        || ["abs", "neg", "neg_lo", "neg_hi", "omod", "clamp"]
            .iter()
            .any(|f| ins.field(f).is_some());
    if modified {
        return Err(limit(format!(
            "{}: abs, neg and omod are not emulated",
            ins.text
        )));
    }
    let (old_dst, old_src) = (wv.vread(&ops[0], 0)?, wv.vread(&ops[1], 0)?);
    let fi = int_field(ins, "fi", 0) != 0;
    let bc = int_field(ins, "bound_ctrl", 0) != 0;
    let exec = wv.exec;
    let step = if swap32 { 32 } else { 16 };

    let mut dst_out = [0u32; MAX_W];
    let mut src_out = [0u32; MAX_W];
    let mut dst_tags = vec![[0; 4]; w];
    let mut src_tags = vec![[0; 4]; w];
    let mut write_dst = 0u64;
    let mut write_src = 0u64;

    for lo in (0..w).filter(|&l| (l & step) == 0 && l + step < w) {
        let hi = lo + step;
        // src0[lo] <- old_dst[hi]
        if (exec >> lo) & 1 != 0 {
            let live_hi = (exec >> hi) & 1 != 0;
            if live_hi || fi {
                src_out[lo] = old_dst.v[hi];
                src_tags[lo] = old_dst.tag(hi);
                write_src |= 1 << lo;
            } else if bc {
                write_src |= 1 << lo;
            }
        }
        // vdst[hi] <- old_src[lo]
        if (exec >> hi) & 1 != 0 {
            let live_lo = (exec >> lo) & 1 != 0;
            if live_lo || fi {
                dst_out[hi] = old_src.v[lo];
                dst_tags[hi] = old_src.tag(lo);
                write_dst |= 1 << hi;
            } else if bc {
                write_dst |= 1 << hi;
            }
        }
    }
    wv.vwrite(
        &ops[1],
        0,
        &src_out,
        old_dst.tagged.then_some(src_tags.as_slice()),
        write_src,
    )?;
    wv.vwrite(
        &ops[0],
        0,
        &dst_out,
        old_src.tagged.then_some(dst_tags.as_slice()),
        write_dst,
    )
}

/// CDNA 4 `v_pk_minimum3_f16` (`max = false`) and `v_pk_maximum3_f16` (`max = true`).
fn pk_minmax3_f16(e: &mut Exec<'_>, wv: &mut Wave, ins: &Ins, max: bool) -> Result<(), EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    if ops.len() != 4 {
        return Err(fault(format!("{}: four operands", ins.text)));
    }
    let srcs = [
        wv.vread(&ops[1], 0)?,
        wv.vread(&ops[2], 0)?,
        wv.vread(&ops[3], 0)?,
    ];
    let clamp = ins.field("clamp").is_some_and(|f| field_int(f) != 0);
    let mut out = [0u32; MAX_W];
    let mut t = zeros(w);
    let mut any = false;
    for half in 0..2 {
        let mut sel = [0usize; 3];
        let mut neg = [false; 3];
        for i in 0..3 {
            if half == 0 {
                sel[i] = list_at(ins, "op_sel", i, 0) as usize & 1;
                neg[i] = list_at(ins, "neg_lo", i, 0) & 1 != 0;
            } else {
                sel[i] = list_at(ins, "op_sel_hi", i, 1) as usize & 1;
                neg[i] = list_at(ins, "neg_hi", i, 0) & 1 != 0;
            }
        }
        for l in 0..w {
            let get = |i: usize| {
                let mut h = (srcs[i].v[l] >> (16 * sel[i])) & 0xFFFF;
                if neg[i] {
                    h ^= 0x8000;
                }
                h
            };
            let mut h = minimum16(minimum16(get(0), get(1), max), get(2), max);
            if clamp {
                if num::is_nan16(h) || num::f16_value(h) <= 0.0 {
                    h = 0;
                } else if num::f16_value(h) >= 1.0 {
                    h = 0x3C00;
                }
            }
            out[l] = super::cvt::put_half(out[l], half, h);
        }
        let s0t: Vec<Lane> = (0..w).map(|l| widen16(&srcs[0].tag(l), sel[0])).collect();
        let s1t: Vec<Lane> = (0..w).map(|l| widen16(&srcs[1].tag(l), sel[1])).collect();
        let s2t: Vec<Lane> = (0..w).map(|l| widen16(&srcs[2].tag(l), sel[2])).collect();
        let p = float_rule(e, w, &s0t, &s1t, true, false)?;
        let r = match p {
            Some(p) => float_rule(e, w, &p, &s2t, true, false)?,
            None => float_rule(e, w, &zeros(w), &s2t, true, false)?,
        };
        if let Some(r) = r {
            any = true;
            for l in 0..w {
                t[l][2 * half] = r[l][0];
                t[l][2 * half + 1] = r[l][1];
            }
        }
    }
    wv.vwrite(&ops[0], 0, &out, any.then_some(t.as_slice()), wv.exec)
}

/// `v.cmp.K.T mask, x, y`.
fn cmp(wv: &mut Wave, ins: &Ins, canon: &str) -> Result<(), EmuError> {
    let m = compare(wv, ins, canon, 1)?;
    wv.swrite64(&ins.operands[0], m)
}

/// `v.cmpx.K.T [exec_lo,] x, y`: the compare per active lane, 0
/// in inactive lanes, replaces EXEC; VCC and the SGPRs are untouched.
fn cmpx(wv: &mut Wave, ins: &Ins, canon: &str) -> Result<(), EmuError> {
    let first = match ins.operands.len() {
        2 => 0,
        3 if matches!(&ins.operands[0].base, Base::Reg(f, _, _) if f == "exec") => 1,
        _ => return Err(limit(format!("{}: a v_cmpx writes only EXEC ", ins.text))),
    };
    let m = compare(wv, ins, &canon.replacen("v.cmpx.", "v.cmp.", 1), first)?;
    wv.exec = m & wv.all();
    Ok(())
}

/// The lane mask of a compare whose sources are operands `first` and
/// `first + 1`: active lanes only.
fn compare(wv: &Wave, ins: &Ins, canon: &str, first: usize) -> Result<u64, EmuError> {
    let w = wv.w;
    let parts: Vec<&str> = canon.trim_end_matches(".e64").split('.').collect();
    let (kind, ty) = (
        parts.get(2).copied().unwrap_or(""),
        parts.get(3).copied().unwrap_or(""),
    );
    let ops = &ins.operands;
    let get = |k: usize| {
        ops.get(k)
            .ok_or_else(|| fault(format!("{}: operand {k} missing", ins.text)))
    };
    let wide = ty == "u64" || ty == "i64";
    let (x, y) = (wv.vread(get(first)?, 0)?, wv.vread(get(first + 1)?, 0)?);
    let (x2, y2) = if wide {
        (
            Some(wv.vread(get(first)?, 1)?),
            Some(wv.vread(get(first + 1)?, 1)?),
        )
    } else {
        (None, None)
    };
    let mut m = 0u64;
    for l in 0..w {
        if !mask_bit(wv.exec, l) {
            continue;
        }
        let r = match ty {
            // 16-bit compares read the sources' low halves (measured on
            // gfx1201: v_cmp_lt_u16 ignores bits 31:16).
            "f16" if kind != "class" => float_compare(
                kind,
                num::f16_value(x.v[l] & 0xFFFF),
                num::f16_value(y.v[l] & 0xFFFF),
            )
            .ok_or_else(|| limit(format!("instruction not emulated: {}", ins.text)))?,
            "u16" | "i16" => {
                let h = |v: u32| {
                    if ty == "i16" {
                        i128::from((v & 0xFFFF) as u16 as i16)
                    } else {
                        i128::from(v & 0xFFFF)
                    }
                };
                let (a, b) = (h(x.v[l]), h(y.v[l]));
                match kind {
                    "eq" => a == b,
                    "ne" | "lg" | "neq" => a != b,
                    "lt" => a < b,
                    "le" => a <= b,
                    "gt" => a > b,
                    "ge" => a >= b,
                    _ => return Err(limit(format!("instruction not emulated: {}", ins.text))),
                }
            }
            "f32" => {
                let (a, b) = (f(x.v[l]), f(y.v[l]));
                if kind == "class" {
                    y.v[l] >> class_f32(x.v[l]) & 1 != 0
                } else {
                    float_compare(kind, f64::from(a), f64::from(b))
                        .ok_or_else(|| limit(format!("instruction not emulated: {}", ins.text)))?
                }
            }
            _ => {
                let (a, b): (i128, i128) = if wide {
                    let a = u64::from(x.v[l]) | u64::from(x2.as_ref().map_or(0, |s| s.v[l])) << 32;
                    let b = u64::from(y.v[l]) | u64::from(y2.as_ref().map_or(0, |s| s.v[l])) << 32;
                    if ty == "i64" {
                        (i128::from(a as i64), i128::from(b as i64))
                    } else {
                        (i128::from(a), i128::from(b))
                    }
                } else if ty == "i32" {
                    (i128::from(x.v[l] as i32), i128::from(y.v[l] as i32))
                } else {
                    (i128::from(x.v[l]), i128::from(y.v[l]))
                };
                match kind {
                    "eq" => a == b,
                    "ne" | "lg" | "neq" => a != b,
                    "lt" => a < b,
                    "le" => a <= b,
                    "gt" => a > b,
                    "ge" => a >= b,
                    _ => return Err(limit(format!("instruction not emulated: {}", ins.text))),
                }
            }
        };
        if r {
            m |= 1 << l;
        }
    }
    Ok(m)
}

/// The bit of `v_cmp_class_f32`'s mask that names the class of x (RDNA4 ISA
/// guide V_CMP_CLASS_F32): 0 signaling NaN, 1 quiet NaN, then −∞,
/// −normal, −denormal, −0, +0, +denormal, +normal, +∞ (2–9).
fn class_f32(x: u32) -> u32 {
    let (sign, exp, man) = (x >> 31 != 0, (x >> 23) & 0xFF, x & 0x7F_FFFF);
    let (neg, pos) = match (exp, man) {
        (0xFF, m) if m != 0 => return if m & 0x40_0000 != 0 { 1 } else { 0 },
        (0xFF, _) => (2, 9),
        (0, 0) => (5, 6),
        (0, _) => (4, 7),
        _ => (3, 8),
    };
    if sign {
        neg
    } else {
        pos
    }
}

/// One 32-bit dword (`sel` in `0..=1`) of a 64-bit VOP3P packed source.
/// Inline integers sign-extend into dword 1; 32-bit inline floats occupy
/// `[31:0]` with `0` in `[63:32]`.
fn pk_src_dword(wv: &Wave, o: &Operand, sel: usize) -> Result<Src, EmuError> {
    match &o.base {
        Base::Literal(v, _) if sel == 0 => Ok(Src::splat(*v)),
        Base::Literal(v, text) => {
            let int = text.parse::<i64>().is_ok() || text.trim_start_matches('-').starts_with("0x");
            let hi = if int && (*v as i32) < 0 { u32::MAX } else { 0 };
            Ok(Src::splat(hi))
        }
        _ => wv.vread(o, sel as u32),
    }
}

/// CDNA 3 packed 32-bit VOP3P ops: `v_pk_fma_f32`, `v_pk_mul_f32`,
/// `v_pk_add_f32`, and `v_pk_mov_b32`.
///
/// For `v_pk_mov_b32`, `op_sel[0]` selects the source dword of `S0` written to
/// `D0[31:0]` and `op_sel[1]` selects the source dword of `S1` written to
/// `D0[63:32]` (`op_sel_hi`, `neg_lo`, `neg_hi`, and `clamp` are ignored by
/// hardware). For the arithmetic ops, `op_sel` / `neg_lo` control `D0[31:0]`
/// and `op_sel_hi` (defaulting to `[1, 1(, 1)]`) / `neg_hi` control
/// `D0[63:32]`, with optional DX10 `[+0.0, 1.0]` clamping.
fn pk_f32_op(e: &mut Exec<'_>, wv: &mut Wave, ins: &Ins, canon: &str) -> Result<(), EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    if ["mul", "div", "omod"]
        .iter()
        .any(|k| ins.field(k).is_some())
    {
        return Err(limit(format!(
            "{}: output modifier (mul, div, omod) is not modelled",
            ins.text
        )));
    }
    if ops.iter().any(|o| o.neg || o.abs) {
        return Err(limit(format!(
            "{}: source abs / neg is not modelled on packed 32-bit ops",
            ins.text
        )));
    }
    let fma3 = canon == "v.pk.fma.f32";
    let nsrc = if fma3 { 3 } else { 2 };
    if ops.len() != nsrc + 1 {
        return Err(fault(format!("{}: operand count", ins.text)));
    }
    let exec = wv.exec;
    if canon == "v.pk.mov.b32" {
        let s0 = pk_src_dword(wv, &ops[1], list_at(ins, "op_sel", 0, 0) as usize & 1)?;
        let s1 = pk_src_dword(wv, &ops[2], list_at(ins, "op_sel", 1, 0) as usize & 1)?;
        wv.vwrite(&ops[0], 0, &s0.v, copy_tags(&s0, w).as_deref(), exec)?;
        return wv.vwrite(&ops[0], 1, &s1.v, copy_tags(&s1, w).as_deref(), exec);
    }
    let clamp = ins.field("clamp").is_some_and(|f| field_int(f) != 0);
    let mut outs = [[0u32; MAX_W]; 2];
    let mut tags: [Option<Vec<Lane>>; 2] = [None, None];
    for half in 0..2 {
        let mut srcs = Vec::with_capacity(nsrc);
        for i in 0..nsrc {
            let (sel, neg) = if half == 0 {
                (
                    list_at(ins, "op_sel", i, 0) as usize & 1,
                    list_at(ins, "neg_lo", i, 0) & 1 != 0,
                )
            } else {
                (
                    list_at(ins, "op_sel_hi", i, 1) as usize & 1,
                    list_at(ins, "neg_hi", i, 0) & 1 != 0,
                )
            };
            let mut s = pk_src_dword(wv, &ops[1 + i], sel)?;
            if neg {
                for v in &mut s.v[..w] {
                    *v ^= 0x8000_0000;
                }
            }
            srcs.push(s);
        }
        for l in 0..w {
            let (a, b) = (srcs[0].v[l], srcs[1].v[l]);
            let mut r = match canon {
                "v.pk.fma.f32" => fma(a, b, srcs[2].v[l]),
                "v.pk.mul.f32" => num::nan32(f(a) * f(b), &[a, b]),
                _ => num::nan32(f(a) + f(b), &[a, b]),
            };
            if clamp {
                let fv = f(r);
                r = if fv.is_nan() || fv <= 0.0 {
                    0
                } else if fv >= 1.0 {
                    1.0f32.to_bits()
                } else {
                    r
                };
            }
            outs[half][l] = r;
        }
        tags[half] = match canon {
            "v.pk.fma.f32" => {
                match float_rule(e, w, srcs[0].tags(w), srcs[1].tags(w), false, false)? {
                    Some(p) => float_rule(e, w, &p, srcs[2].tags(w), false, true)?,
                    None => float_rule(e, w, &zeros(w), srcs[2].tags(w), false, true)?,
                }
            }
            "v.pk.mul.f32" => float_rule(e, w, srcs[0].tags(w), srcs[1].tags(w), false, false)?,
            _ => float_rule(e, w, srcs[0].tags(w), srcs[1].tags(w), false, true)?,
        };
    }
    wv.vwrite(&ops[0], 0, &outs[0], tags[0].as_deref(), exec)?;
    wv.vwrite(&ops[0], 1, &outs[1], tags[1].as_deref(), exec)
}

/// The DPP source lane of lane `l` in a `w`-lane wave, or `None` when out of
/// bounds so `bound_ctrl` applies (measured on MI300X `gfx942`:
/// `row_bcast:15` reads `(l & 0x30) - 1` for `l > 15` and self `l` on row 0;
/// `row_bcast:31` reads lane `31` for `l > 31` and self `l` on rows 0..1;
/// `wave_shl:1` / `wave_shr:1` shift across the wave with OOB at the boundary;
/// `wave_rol:1` / `wave_ror:1` rotate across `w`).
pub(crate) fn dpp_source(ins: &Ins, l: usize, w: usize) -> Result<Option<usize>, EmuError> {
    let (row, col) = (l / 16, l % 16);
    if let Some(Field::List(q)) = ins.field("quad_perm") {
        let sel = q.get(l & 3).copied().unwrap_or(0) as usize & 3;
        return Ok(Some((l & !3) + sel));
    }
    if let Some(n) = ins.field("row_shl") {
        let n = field_int(n) as usize;
        return Ok((col + n < 16).then_some(l + n));
    }
    if let Some(n) = ins.field("row_shr") {
        let n = field_int(n) as usize;
        return Ok((col >= n).then(|| l - n));
    }
    if let Some(n) = ins.field("row_ror") {
        let n = field_int(n) as usize;
        return Ok(Some(row * 16 + (col + 16 - n % 16) % 16));
    }
    if ins.field("row_mirror").is_some() {
        return Ok(Some(row * 16 + 15 - col));
    }
    if ins.field("row_half_mirror").is_some() {
        return Ok(Some((l & !7) + 7 - (l & 7)));
    }
    if let Some(n) = ins.field("row_share").or_else(|| ins.field("row_newbcast")) {
        return Ok(Some(row * 16 + field_int(n) as usize % 16));
    }
    if let Some(n) = ins.field("row_xmask") {
        return Ok(Some(row * 16 + (col ^ (field_int(n) as usize % 16))));
    }
    if let Some(n) = ins.field("row_bcast") {
        return match field_int(n) {
            15 => Ok(Some(if l >= 16 { (l & 0x30) - 1 } else { l })),
            31 => Ok(Some(if l >= 32 { 31 } else { l })),
            _ => Err(limit("dpp control not emulated: row_bcast".into())),
        };
    }
    if let Some(n) = ins.field("wave_shr") {
        if field_int(n) != 1 {
            return Err(limit("dpp control not emulated: wave_shr".into()));
        }
        return Ok((l >= 1).then(|| l - 1));
    }
    if let Some(n) = ins.field("wave_shl") {
        if field_int(n) != 1 {
            return Err(limit("dpp control not emulated: wave_shl".into()));
        }
        return Ok((l + 1 < w).then_some(l + 1));
    }
    if let Some(n) = ins.field("wave_ror") {
        if field_int(n) != 1 {
            return Err(limit("dpp control not emulated: wave_ror".into()));
        }
        return Ok(Some((l + w - 1) % w));
    }
    if let Some(n) = ins.field("wave_rol") {
        if field_int(n) != 1 {
            return Err(limit("dpp control not emulated: wave_rol".into()));
        }
        return Ok(Some((l + 1) % w));
    }
    let control: Vec<&str> = ins
        .fields
        .iter()
        .map(|(k, _)| k.as_str())
        .filter(|k| !matches!(*k, "row_mask" | "bank_mask" | "bound_ctrl" | "fi"))
        .collect();
    Err(limit(format!(
        "dpp control not emulated: {}",
        control.join(" ")
    )))
}

fn field_int(f: &Field) -> i128 {
    match f {
        Field::Int(v) => *v,
        Field::True => 1,
        Field::List(l) => l.first().copied().unwrap_or(0),
    }
}

/// The lanes a DPP op writes: the active lanes
/// whose row is in `row_mask` and whose bank (four lanes of a row) is in
/// `bank_mask`; the others keep their value.
pub(crate) fn dpp_writes(ins: &Ins, exec: u64, w: usize) -> u64 {
    let mask = |k: &str| ins.field(k).map_or(0xF, field_int) as u64;
    let (rows, banks) = (mask("row_mask"), mask("bank_mask"));
    (0..w)
        .filter(|&l| rows >> (l / 16) & 1 != 0 && banks >> (l % 16 / 4) & 1 != 0)
        .fold(0, |m, l| m | 1 << l)
        & exec
}

fn dpp(e: &mut Exec<'_>, wv: &mut Wave, ins: &Ins, canon: &str) -> Result<bool, EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    if ops.len() < 2 {
        return Err(fault(format!("{}: operand missing", ins.text)));
    }
    let base = canon.strip_suffix(".dpp").unwrap_or(canon);
    if (matches!(base, "v.add.co.u32" | "v.sub.co.u32" | "v.subrev.co.u32") && ops.len() == 4)
        || (matches!(base, "v.addc.co.u32" | "v.subb.co.u32" | "v.subbrev.co.u32")
            && ops.len() == 5)
    {
        return dpp_carry(wv, ins, base).map(|()| true);
    }
    let plain0 = Operand {
        base: ops[1].base.clone(),
        neg: false,
        abs: false,
    };
    let raw = wv.vread(&plain0, 0)?;
    let old = wv.vread(&ops[0], 0)?;
    let set = |k: &str| ins.field(k).is_some_and(|f| field_int(f) != 0);
    let bound = set("bound_ctrl");
    // A source lane out of the row, or inactive without fetch-inactive, is
    // invalid: the lane reads 0 with bound_ctrl, else keeps its value.
    let fetch_inactive = set("fi");
    let mut srcs = [None; MAX_W];
    for (l, s) in srcs.iter_mut().enumerate().take(w) {
        *s = dpp_source(ins, l, w)?.filter(|s| *s < w && (fetch_inactive || mask_bit(wv.exec, *s)));
    }
    let mut xs = Src::splat(0);
    for l in 0..w {
        if let Some(s) = srcs[l] {
            xs.v[l] = raw.v[s];
            if raw.tagged {
                xs.tags_mut()[l] = raw.tag(s);
            }
        }
    }
    if base == "v.cvt.f32.bf16" {
        for v in &mut xs.v[..w] {
            *v = (*v & 0xFFFF) << 16;
        }
    }
    if base == "v.dot2c.f32.bf16" {
        let mask =
            (if ops[1].neg { 0x0000_8000 } else { 0 }) | (if ops[1].abs { 0x8000_0000 } else { 0 });
        if mask != 0 {
            for v in &mut xs.v[..w] {
                *v ^= mask;
            }
        }
    } else {
        if ops[1].abs {
            for v in &mut xs.v[..w] {
                *v &= 0x7FFF_FFFF;
            }
        }
        if ops[1].neg {
            for v in &mut xs.v[..w] {
                *v ^= 0x8000_0000;
            }
        }
    }
    let writes = dpp_writes(ins, wv.exec, w);
    let mut out = [0u32; MAX_W];
    let mut t = old.tags(w).to_vec();
    if ops.len() == 2 {
        let mut untagged_unary = false;
        let unary_fn: Option<fn(u32) -> u32> = match base {
            "v.mov.b32" | "v.cvt.f32.bf16" => Some(|v| v),
            "v.not.b32" => Some(|v| !v),
            "v.prng.b32" => {
                untagged_unary = true;
                Some(num::prng_b32)
            }
            _ => None,
        };
        let f32_unary = base.strip_prefix("v.").and_then(|r| r.strip_suffix(".f32"));
        if unary_fn.is_some() || f32_unary.is_some() {
            for l in 0..w {
                if srcs[l].is_some() || bound {
                    out[l] = if let Some(uf) = unary_fn {
                        uf(xs.v[l])
                    } else {
                        let Some(v) = unary_f32(f32_unary.unwrap_or(""), xs.v[l]) else {
                            return Ok(false);
                        };
                        v
                    };
                    t[l] = if untagged_unary {
                        [0; 4]
                    } else if base == "v.cvt.f32.bf16" {
                        let a = xs.tag(l);
                        [a[0], a[1], a[0], a[1]]
                    } else {
                        xs.tag(l)
                    };
                } else {
                    out[l] = old.v[l];
                }
            }
            let tagged = (!untagged_unary && xs.tagged) || old.tagged;
            wv.vwrite(&ops[0], 0, &out, tagged.then_some(t.as_slice()), writes)?;
            return Ok(true);
        }
    }
    let y_op = ops
        .get(2)
        .ok_or_else(|| fault(format!("{}: operand 2 missing", ins.text)))?;
    let y = if base == "v.dot2c.f32.bf16" {
        dot2c_src(wv, y_op)?
    } else {
        wv.vread(y_op, 0)?
    };
    let mut vals = [0u32; MAX_W];
    let rt = if let Some((op, stat, add)) = float2(base) {
        for l in 0..w {
            vals[l] = op(xs.v[l], y.v[l]);
        }
        float_rule(e, w, xs.tags(w), y.tags(w), stat, add)?
    } else if matches!(
        base,
        "v.max.f32" | "v.min.f32" | "v.max.num.f32" | "v.min.num.f32"
    ) {
        let max = base.starts_with("v.max");
        let (fmax, fmin, _) = min_max_ops(e.facts.min_max);
        for l in 0..w {
            vals[l] = if max {
                fmax(xs.v[l], y.v[l])
            } else {
                fmin(xs.v[l], y.v[l])
            };
        }
        float_rule(e, w, xs.tags(w), y.tags(w), true, false)?
    } else if base == "v.fmac.f32" || base == "v.mac.f32" || base == "v.dot2c.f32.bf16" {
        for l in 0..w {
            vals[l] = if base == "v.dot2c.f32.bf16" {
                dot2_bf16(xs.v[l], y.v[l], old.v[l])
            } else {
                fma(xs.v[l], y.v[l], old.v[l])
            };
        }
        match float_rule(e, w, xs.tags(w), y.tags(w), false, false)? {
            Some(p) => float_rule(e, w, &p, old.tags(w), false, true)?,
            None => float_rule(e, w, &zeros(w), old.tags(w), false, true)?,
        }
    } else if base == "v.cndmask.b32" {
        let m = match ops.get(3) {
            Some(m) => wv.sread64(m)?,
            None => wv.vcc,
        };
        let mut ct = zeros(w);
        for l in 0..w {
            let pick = mask_bit(m, l);
            vals[l] = if pick { y.v[l] } else { xs.v[l] };
            ct[l] = if pick { y.tag(l) } else { xs.tag(l) };
        }
        (xs.tagged || y.tagged).then_some(ct)
    } else if let Some(op) = binop_int(base) {
        for l in 0..w {
            vals[l] = op(xs.v[l], y.v[l]);
        }
        int_rule(e, w, &xs, &y, None, false)?
    } else if matches!(base, "v.mul.u32.u24" | "v.mul.i32.i24") {
        // As without DPP: the sources' low 24 bits (sign-extended for i24),
        // the product's low 32 bits.
        let i24 = |v: u32| (v << 8) as i32 >> 8;
        for l in 0..w {
            vals[l] = if base == "v.mul.u32.u24" {
                (xs.v[l] & 0xFF_FFFF).wrapping_mul(y.v[l] & 0xFF_FFFF)
            } else {
                i24(xs.v[l]).wrapping_mul(i24(y.v[l])) as u32
            };
        }
        int_rule(e, w, &xs, &y, None, false)?
    } else if matches!(base, "v.and.b32" | "v.or.b32") {
        let mut bytes = zeros(w);
        for l in 0..w {
            let (a, b) = (xs.v[l], y.v[l]);
            if base == "v.and.b32" {
                vals[l] = a & b;
                bytes[l] = rules::and_lane(a, &xs.tag(l), b, &y.tag(l));
            } else {
                vals[l] = a | b;
                bytes[l] = rules::or_lane(a, &xs.tag(l), b, &y.tag(l));
            }
        }
        int_rule(e, w, &xs, &y, Some(bytes), false)?
    } else {
        return Ok(false);
    };
    let tagged = rt.is_some() || old.tagged;
    for l in 0..w {
        if srcs[l].is_some() || bound {
            out[l] = vals[l];
            t[l] = rt.as_ref().map_or([0; 4], |rt| rt[l]);
        } else {
            out[l] = old.v[l];
        }
    }
    wv.vwrite(&ops[0], 0, &out, tagged.then_some(t.as_slice()), writes)?;
    Ok(true)
}

/// VOP2 add / sub with a carry-out under DPP (`v_add_co_u32_dpp vD, vcc, vA, vB`, and the
/// carry-in forms `v_addc_co_u32_dpp vD, vcc, vA, vB, vcc`): the DPP-selected first source,
/// the second plain; the carry (borrow) to the mask operand in the lanes written, other
/// lanes' bits kept.
fn dpp_carry(wv: &mut Wave, ins: &Ins, base: &str) -> Result<(), EmuError> {
    let w = wv.w;
    let ops = &ins.operands;
    let plain = Operand {
        base: ops[2].base.clone(),
        neg: false,
        abs: false,
    };
    let raw = wv.vread(&plain, 0)?;
    let y = wv.vread(&ops[3], 0)?;
    let old = wv.vread(&ops[0], 0)?;
    let set = |k: &str| ins.field(k).is_some_and(|f| field_int(f) != 0);
    let (bound, fetch_inactive) = (set("bound_ctrl"), set("fi"));
    let writes = dpp_writes(ins, wv.exec, w);
    let cin = match ops.get(4) {
        Some(o) => wv.sread64(o)?,
        None => 0,
    };
    let mut carry = wv.sread64(&ops[1])?;
    let mut out = [0u32; MAX_W];
    for l in 0..w {
        let src =
            dpp_source(ins, l, w)?.filter(|s| *s < w && (fetch_inactive || mask_bit(wv.exec, *s)));
        if src.is_none() && !bound {
            out[l] = old.v[l];
            continue;
        }
        let x = src.map_or(0, |s| raw.v[s]);
        let ci = u32::from(mask_bit(cin, l));
        let (r, c) = match base {
            "v.add.co.u32" | "v.addc.co.u32" => {
                let r = u64::from(x) + u64::from(y.v[l]) + u64::from(ci);
                (r as u32, r >> 32 != 0)
            }
            "v.sub.co.u32" | "v.subb.co.u32" => {
                let r = i64::from(x) - i64::from(y.v[l]) - i64::from(ci);
                (r as u32, r < 0)
            }
            _ => {
                let r = i64::from(y.v[l]) - i64::from(x) - i64::from(ci);
                (r as u32, r < 0)
            }
        };
        out[l] = r;
        if mask_bit(writes, l) {
            carry = (carry & !(1 << l)) | (u64::from(c) << l);
        }
    }
    wv.vwrite(&ops[0], 0, &out, None, writes)?;
    wv.swrite64(&ops[1], carry)
}

// --------------------------------------------------------------- scalar

/// Runs a scalar ALU op; `None` when `canon` is not one.
pub fn salu(wv: &mut Wave, ins: &Ins, canon: &str) -> Option<Result<(), EmuError>> {
    match salu_inner(wv, ins, canon) {
        Ok(true) => Some(Ok(())),
        Ok(false) => None,
        Err(e) => Some(Err(e)),
    }
}

#[allow(clippy::too_many_lines)]
fn salu_inner(wv: &mut Wave, ins: &Ins, canon: &str) -> Result<bool, EmuError> {
    let ops = &ins.operands;
    let get = |k: usize| {
        ops.get(k)
            .ok_or_else(|| fault(format!("{}: operand {k} missing", ins.text)))
    };
    let r32 = |wv: &Wave, k: usize| -> Result<u32, EmuError> { Ok(wv.sread(get(k)?)? as u32) };
    let r64 = |wv: &Wave, k: usize| -> Result<u64, EmuError> { wv.sread64(get(k)?) };
    if shipped_salu(wv, ins, canon)? {
        return Ok(true);
    }
    let scc = u32::from(wv.scc);
    match canon {
        "s.mov.b32" => {
            let v = wv.sread(get(1)?)?;
            wv.swrite(&ops[0], v)?;
        }
        // S_MOVK_I32: D = signext(SIMM16); LLVM prints the immediate as
        // 16-bit hex (`0xe800` is -6144).
        "s.movk.i32" => {
            let v = r32(wv, 1)?;
            wv.swrite(&ops[0], u64::from(i32::from(v as u16 as i16) as u32))?;
        }
        "s.mov.b64" => {
            let v = r64(wv, 1)?;
            wv.swrite64(&ops[0], v)?;
        }
        // CDNA3 ISA S_BFM_B64: D.u64 = ((1 << S0[5:0]) - 1) << S1[5:0]; SCC unchanged.
        "s.bfm.b64" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)?);
            let v = (1u64 << (x & 63)).wrapping_sub(1) << (y & 63);
            wv.swrite64(&ops[0], v)?;
        }
        // RDNA4 ISA guide S_MOVRELS_B32/B64, S_MOVRELD_B32/B64: the
        // source's (S) or destination's (D) raw SGPR number plus M0; a
        // 64-bit move needs an even index and register.
        "s.movrels.b32" | "s.movrels.b64" | "s.movreld.b32" | "s.movreld.b64" => {
            let m0 = wv.m0;
            let wide = canon.ends_with("b64");
            if wide && m0 % 2 != 0 {
                return Err(fault(format!(
                    "{}: an odd M0 index {m0} for a 64-bit move",
                    ins.text
                )));
            }
            let reads = canon.starts_with("s.movrels");
            let src = if reads {
                relative(wv, get(1)?, m0)?
            } else {
                get(1)?.clone()
            };
            let dst = if reads {
                ops[0].clone()
            } else {
                relative(wv, &ops[0], m0)?
            };
            if wide {
                let v = wv.sread64(&src)?;
                wv.swrite64(&dst, v)?;
            } else {
                let v = wv.sread(&src)?;
                wv.swrite(&dst, v)?;
            }
        }
        // CDNA3 ISA S_SET_GPR_IDX_ON / _OFF / _IDX / _MODE: M0[7:0] the
        // index, M0[15:12] which VGPR operands it moves (SRC0, SRC1, SRC2,
        // DST), MODE.GPR_IDX_EN on or off (super::run::gpr_indexed).
        "s.set.gpr.idx.on" => {
            let (idx, enable) = (r32(wv, 0)? & 0xFF, r32(wv, 1)? & 0xF);
            wv.m0 = (wv.m0 & !0xF0FF) | idx | enable << 12;
            wv.mode |= 1 << super::run::GPR_IDX_EN;
        }
        "s.set.gpr.idx.off" => wv.mode &= !(1 << super::run::GPR_IDX_EN),
        "s.set.gpr.idx.idx" => wv.m0 = (wv.m0 & !0xFF) | (r32(wv, 0)? & 0xFF),
        "s.set.gpr.idx.mode" => wv.m0 = (wv.m0 & !0xF000) | (r32(wv, 0)? & 0xF) << 12,
        "s.add.u32" | "s.addc.u32" => {
            let c = if canon == "s.addc.u32" {
                u64::from(scc)
            } else {
                0
            };
            let r = u64::from(r32(wv, 1)?) + u64::from(r32(wv, 2)?) + c;
            wv.swrite(&ops[0], r & 0xFFFF_FFFF)?;
            wv.scc = r >= 1 << 32;
        }
        "s.sub.u32" | "s.subb.u32" => {
            let (x, y) = (u64::from(r32(wv, 1)?), u64::from(r32(wv, 2)?));
            let y2 = if canon == "s.subb.u32" {
                y + u64::from(scc)
            } else {
                y
            };
            wv.swrite(&ops[0], x.wrapping_sub(y2) & 0xFFFF_FFFF)?;
            wv.scc = x < y2;
        }
        "s.mul.i32" => {
            let r = r32(wv, 1)?.wrapping_mul(r32(wv, 2)?);
            wv.swrite(&ops[0], u64::from(r))?;
        }
        "s.mul.hi.u32" => {
            let r = (u64::from(r32(wv, 1)?) * u64::from(r32(wv, 2)?)) >> 32;
            wv.swrite(&ops[0], r)?;
        }
        "s.and.b32" | "s.or.b32" | "s.xor.b32" | "s.andn2.b32" | "s.orn2.b32" | "s.nand.b32"
        | "s.nor.b32" | "s.xnor.b32" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)?);
            let r = match canon {
                "s.and.b32" => x & y,
                "s.or.b32" => x | y,
                "s.xor.b32" => x ^ y,
                "s.andn2.b32" => x & !y,
                "s.orn2.b32" => x | !y,
                "s.nand.b32" => !(x & y),
                "s.nor.b32" => !(x | y),
                _ => !(x ^ y),
            };
            wv.swrite(&ops[0], u64::from(r))?;
            wv.scc = r != 0;
        }
        "s.and.b64" | "s.or.b64" | "s.xor.b64" | "s.andn2.b64" | "s.orn2.b64" => {
            let (x, y) = (r64(wv, 1)?, r64(wv, 2)?);
            let r = match canon {
                "s.and.b64" => x & y,
                "s.or.b64" => x | y,
                "s.xor.b64" => x ^ y,
                "s.andn2.b64" => x & !y,
                _ => x | !y,
            };
            wv.swrite64(&ops[0], r)?;
            wv.scc = r != 0;
        }
        "s.lshl.b32" | "s.lshr.b32" | "s.ashr.i32" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)? & 31);
            let r = match canon {
                "s.lshl.b32" => x << y,
                "s.lshr.b32" => x >> y,
                _ => ((x as i32) >> y) as u32,
            };
            wv.swrite(&ops[0], u64::from(r))?;
            wv.scc = r != 0;
        }
        "s.lshl.b64" | "s.lshr.b64" => {
            let (x, y) = (r64(wv, 1)?, r32(wv, 2)? & 63);
            let r = if canon == "s.lshl.b64" {
                x << y
            } else {
                x >> y
            };
            wv.swrite64(&ops[0], r)?;
            wv.scc = r != 0;
        }
        "s.lshl1.add.u32" | "s.lshl2.add.u32" | "s.lshl3.add.u32" | "s.lshl4.add.u32" => {
            let n = u32::from(canon.as_bytes()[6] - b'0');
            let r = (u64::from(r32(wv, 1)?) << n) + u64::from(r32(wv, 2)?);
            wv.swrite(&ops[0], r & 0xFFFF_FFFF)?;
            wv.scc = r >= 1 << 32;
        }
        "s.bfe.u32" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)?);
            let (off, width) = (y & 31, (y >> 16) & 0x7F);
            let r = if width == 0 {
                0
            } else {
                ((u64::from(x) >> off) & ((1u64 << width.min(63)) - 1)) as u32
            };
            wv.swrite(&ops[0], u64::from(r))?;
            wv.scc = r != 0;
        }
        "s.min.u32" | "s.max.u32" | "s.min.i32" | "s.max.i32" => {
            let (x, y) = (r32(wv, 1)?, r32(wv, 2)?);
            let r = match canon {
                "s.min.u32" => x.min(y),
                "s.max.u32" => x.max(y),
                "s.min.i32" => (x as i32).min(y as i32) as u32,
                _ => (x as i32).max(y as i32) as u32,
            };
            wv.swrite(&ops[0], u64::from(r))?;
            // SCC: the first source strictly selected (measured on gfx1201:
            // equal sources give 0; the guide's pseudocode has >= for max).
            wv.scc = match canon {
                "s.min.u32" => x < y,
                "s.max.u32" => x > y,
                "s.min.i32" => (x as i32) < (y as i32),
                _ => (x as i32) > (y as i32),
            };
        }
        c if c.starts_with("s.cmp.") => {
            let parts: Vec<&str> = c.split('.').collect();
            let (kind, ty) = (
                parts.get(2).copied().unwrap_or(""),
                parts.get(3).copied().unwrap_or(""),
            );
            if ty == "f32" || ty == "f16" {
                // RDNA4 S_CMP_*_F32 / _F16: IEEE compares (an unordered
                // pair is false but for the negated kinds), F16 on the low
                // halves.
                let (x, y) = (r32(wv, 0)?, r32(wv, 1)?);
                let (a, b) = if ty == "f32" {
                    (f64::from(f(x)), f64::from(f(y)))
                } else {
                    (num::f16_value(x & 0xFFFF), num::f16_value(y & 0xFFFF))
                };
                wv.scc = float_compare(kind, a, b)
                    .ok_or_else(|| limit(format!("instruction not emulated: {}", ins.text)))?;
                return Ok(true);
            }
            let (a, b): (i128, i128) = match ty {
                "u64" => (i128::from(r64(wv, 0)?), i128::from(r64(wv, 1)?)),
                "i32" => (
                    i128::from(r32(wv, 0)? as i32),
                    i128::from(r32(wv, 1)? as i32),
                ),
                _ => (i128::from(r32(wv, 0)?), i128::from(r32(wv, 1)?)),
            };
            wv.scc = match kind {
                "eq" => a == b,
                "lg" | "ne" => a != b,
                "lt" => a < b,
                "le" => a <= b,
                "gt" => a > b,
                "ge" => a >= b,
                _ => return Err(limit(format!("instruction not emulated: {}", ins.text))),
            };
        }
        "s.cselect.b32" => {
            let v = if wv.scc { r32(wv, 1)? } else { r32(wv, 2)? };
            wv.swrite(&ops[0], u64::from(v))?;
        }
        "s.cselect.b64" => {
            let v = if wv.scc { r64(wv, 1)? } else { r64(wv, 2)? };
            wv.swrite64(&ops[0], v)?;
        }
        "s.not.b32" => {
            let r = !r32(wv, 1)?;
            wv.swrite(&ops[0], u64::from(r))?;
            wv.scc = r != 0;
        }
        "s.not.b64" => {
            let r = !r64(wv, 1)?;
            wv.swrite64(&ops[0], r)?;
            wv.scc = r != 0;
        }
        "s.bcnt1.i32.b32" | "s.bcnt1.i32.b64" => {
            let r = if canon.ends_with("b64") {
                r64(wv, 1)?.count_ones()
            } else {
                r32(wv, 1)?.count_ones()
            };
            wv.swrite(&ops[0], u64::from(r))?;
            wv.scc = r != 0;
        }
        "s.bitcmp1.b32" | "s.bitcmp0.b32" => {
            let bit = r32(wv, 0)? >> (r32(wv, 1)? & 31) & 1 != 0;
            wv.scc = if canon == "s.bitcmp1.b32" { bit } else { !bit };
        }
        "s.bitset1.b32" | "s.bitset0.b32" => {
            let b = r32(wv, 1)? & 31;
            let d = r32(wv, 0)?;
            let r = if canon == "s.bitset1.b32" {
                d | 1 << b
            } else {
                d & !(1 << b)
            };
            wv.swrite(&ops[0], u64::from(r))?;
        }
        "s.bitset1.b64" | "s.bitset0.b64" => {
            let b = r32(wv, 1)? & 63;
            let d = r64(wv, 0)?;
            let r = if canon == "s.bitset1.b64" {
                d | 1 << b
            } else {
                d & !(1 << b)
            };
            wv.swrite64(&ops[0], r)?;
        }
        // S_FLBIT_I32_B32 / _B64: the leading zeros before the first 1 from the
        // MSB, -1 for a zero source.
        "s.flbit.i32.b32" | "s.flbit.i32.b64" => {
            let r = if canon.ends_with("b64") {
                let v = r64(wv, 1)?;
                if v == 0 {
                    0xFFFF_FFFF
                } else {
                    u64::from(v.leading_zeros())
                }
            } else {
                let v = r32(wv, 1)?;
                if v == 0 {
                    0xFFFF_FFFF
                } else {
                    u64::from(v.leading_zeros())
                }
            };
            wv.swrite(&ops[0], r)?;
        }
        "s.ff1.i32.b64" | "s.ff1.i32.b32" => {
            let v = if canon.ends_with("b64") {
                r64(wv, 1)?
            } else {
                u64::from(r32(wv, 1)?)
            };
            let r = if v == 0 {
                0xFFFF_FFFF
            } else {
                u64::from(v.trailing_zeros())
            };
            wv.swrite(&ops[0], r)?;
        }
        // RDNA4 ISA guide, S_AND_SAVEEXEC_B32 / _B64 and
        // S_OR_SAVEEXEC_B32 / _B64: saveexec = EXEC; EXEC = S0 op EXEC;
        // D = saveexec; SCC = EXEC != 0. The b32 forms read and write
        // EXEC[31:0] alone, the b64 forms all of EXEC (EXEC_HI on wave32).
        "s.and.saveexec.b32" | "s.or.saveexec.b32" => {
            let x = u64::from(r32(wv, 1)?);
            let old = wv.exec64();
            let lo = old & 0xFFFF_FFFF;
            let new = if canon.starts_with("s.and") {
                x & lo
            } else {
                x | lo
            };
            wv.set_exec64(old & !0xFFFF_FFFF | new);
            wv.swrite(&ops[0], lo)?;
            wv.scc = new != 0;
        }
        "s.and.saveexec.b64" | "s.or.saveexec.b64" => {
            let x = r64(wv, 1)?;
            let old = wv.exec64();
            let new = if canon.starts_with("s.and") {
                x & old
            } else {
                x | old
            };
            wv.set_exec64(new);
            wv.swrite64(&ops[0], old)?;
            wv.scc = wv.exec64() != 0;
        }
        _ => return super::ext::salu(wv, ins, canon),
    }
    Ok(true)
}

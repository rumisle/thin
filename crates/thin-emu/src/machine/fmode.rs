//! Float mode: the MODE register's round and denormal fields, for a
//! code-object launch on a target whose MODE layout is measured (gfx1201).
//!
//! MODE[1:0] rounds f32 results, MODE[3:2] f16 and f64 ones (0 nearest
//! even, 1 toward +∞, 2 toward −∞, 3 toward zero); MODE[5:4] and MODE[7:6]
//! are the f32 and f16/f64 denormal controls: bit 0 keeps input denormals
//! (else they read as a signed zero), bit 1 keeps output denormals (else a
//! tiny result is a signed zero). Measured on gfx1201 over every MODE[7:0]
//! (the whole-kernel bundle's float-mode probe): results round once from
//! the exact value; a result is tiny when, rounded to full precision with
//! an unbounded exponent, it is below the smallest normal (so one the
//! denormal grid rounds up to the smallest normal is flushed, and one just
//! below it that rounds to it at full precision is not); an exact zero sum
//! of nonzero values is −0 only rounding toward −∞.
//!
//! This module is the rounding core: an integer significand (u128, with a
//! sticky bit where an addend lies wholly below the result's precision)
//! rounded once in any mode. A NaN result is `None`: the callers keep the
//! machine's measured NaN rules.

/// A rounding direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    /// To nearest, ties to even.
    Rne,
    /// Toward +∞.
    Rtp,
    /// Toward −∞.
    Rtn,
    /// Toward zero.
    Rtz,
}

impl Round {
    /// A MODE round field.
    pub fn of(bits: u32) -> Round {
        match bits & 3 {
            0 => Round::Rne,
            1 => Round::Rtp,
            2 => Round::Rtn,
            _ => Round::Rtz,
        }
    }
}

/// A binary format: exponent and fraction bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fmt {
    /// Exponent bits.
    pub eb: u32,
    /// Fraction bits.
    pub mb: u32,
}

/// binary16.
pub const F16: Fmt = Fmt { eb: 5, mb: 10 };
/// bfloat16.
pub const BF16: Fmt = Fmt { eb: 8, mb: 7 };
/// binary32.
pub const F32: Fmt = Fmt { eb: 8, mb: 23 };
/// binary64.
pub const F64: Fmt = Fmt { eb: 11, mb: 52 };

impl Fmt {
    fn bias(self) -> i32 {
        (1 << (self.eb - 1)) - 1
    }

    fn maxe(self) -> u64 {
        (1 << self.eb) - 1
    }

    fn emin(self) -> i32 {
        1 - self.bias()
    }

    fn pack(self, s: bool, e: u64, f: u64) -> u64 {
        (u64::from(s) << (self.eb + self.mb)) | (e << self.mb) | f
    }

    /// A signed zero.
    pub fn zero(self, s: bool) -> u64 {
        self.pack(s, 0, 0)
    }

    /// A signed infinity.
    pub fn inf(self, s: bool) -> u64 {
        self.pack(s, self.maxe(), 0)
    }

    fn maxfin(self, s: bool) -> u64 {
        self.pack(s, self.maxe() - 1, (1 << self.mb) - 1)
    }

    fn overflow(self, rm: Round, clamp: bool, s: bool) -> u64 {
        match (clamp, rm) {
            (true, _) | (_, Round::Rtz) => self.maxfin(s),
            (_, Round::Rne) => self.inf(s),
            (_, Round::Rtp) => {
                if s {
                    self.maxfin(true)
                } else {
                    self.inf(false)
                }
            }
            (_, Round::Rtn) => {
                if s {
                    self.inf(true)
                } else {
                    self.maxfin(false)
                }
            }
        }
    }

    /// Whether `raw` is a denormal.
    pub fn is_denormal(self, raw: u64) -> bool {
        (raw >> self.mb) & self.maxe() == 0 && raw & ((1 << self.mb) - 1) != 0
    }

    /// `raw`, a denormal read as a signed zero when `flush`.
    pub fn flush(self, raw: u64, flush: bool) -> u64 {
        if flush && self.is_denormal(raw) {
            self.zero(raw >> (self.eb + self.mb) & 1 == 1)
        } else {
            raw
        }
    }
}

/// A decoded value: `Fin(s, m, e)` is (−1)^s · m · 2^e, m > 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Val {
    /// A NaN.
    Nan,
    /// ±∞.
    Inf(bool),
    /// ±0.
    Zero(bool),
    /// A finite nonzero value.
    Fin(bool, u128, i32),
}

/// The value of `raw` in `f`, a denormal as a signed zero when `flush_in`.
pub fn unpack(f: Fmt, raw: u64, flush_in: bool) -> Val {
    let s = raw >> (f.eb + f.mb) & 1 == 1;
    let e = (raw >> f.mb) & f.maxe();
    let m = raw & ((1 << f.mb) - 1);
    if e == f.maxe() {
        return if m == 0 { Val::Inf(s) } else { Val::Nan };
    }
    if e == 0 {
        if m == 0 || flush_in {
            return Val::Zero(s);
        }
        return Val::Fin(s, u128::from(m), f.emin() - f.mb as i32);
    }
    Val::Fin(
        s,
        u128::from((1 << f.mb) | m),
        e as i32 - f.bias() - f.mb as i32,
    )
}

/// The integer part of `sig / 2^n` rounded in `rm` for sign `s`.
fn shifted(sig: u128, n: i32, rm: Round, s: bool) -> u128 {
    if n <= 0 {
        return sig << (-n);
    }
    let (q, half, sticky) = if n >= 128 {
        (0, false, true)
    } else {
        let n = n as u32;
        (
            sig >> n,
            sig >> (n - 1) & 1 == 1,
            sig & ((1u128 << (n - 1)) - 1) != 0,
        )
    };
    let inc = match rm {
        Round::Rne => half && (sticky || q & 1 == 1),
        Round::Rtp => !s && (half || sticky),
        Round::Rtn => s && (half || sticky),
        Round::Rtz => false,
    };
    q + u128::from(inc)
}

/// The bit index of `m`'s most significant one (m > 0).
fn msb(m: u128) -> i32 {
    127 - m.leading_zeros() as i32
}

/// (−1)^s · sig · 2^exp (sig > 0) rounded to `f` in `rm`; a tiny result
/// is a signed zero when `flush_out`; an overflow is ±max when `clamp`
/// (FP16_OVFL).
pub fn round(f: Fmt, rm: Round, flush_out: bool, clamp: bool, s: bool, sig: u128, exp: i32) -> u64 {
    let mb = f.mb as i32;
    let k = msb(sig);
    let uexp = exp + k;
    if flush_out && uexp < f.emin() {
        // Tiny after rounding to full precision, the exponent unbounded.
        let q = shifted(sig, k - mb, rm, s);
        let top = if q >> (mb + 1) != 0 { uexp + 1 } else { uexp };
        if top < f.emin() {
            return f.zero(s);
        }
    }
    let lsb = (uexp - mb).max(f.emin() - mb);
    let q = shifted(sig, lsb - exp, rm, s);
    let lead = 1u128 << mb;
    if q == 0 {
        return f.zero(s);
    }
    if q < lead {
        return if flush_out {
            f.zero(s)
        } else {
            f.pack(s, 0, q as u64)
        };
    }
    let (u, frac) = if q < 2 * lead {
        (lsb + mb, (q - lead) as u64)
    } else {
        (lsb + mb + 1, 0)
    };
    let be = u + f.bias();
    if be >= f.maxe() as i32 {
        return f.overflow(rm, clamp, s);
    }
    f.pack(s, be as u64, frac)
}

/// The exact sum of two finite nonzero values, rounded. An addend wholly
/// below the other's 124 bits is kept as a sticky bit at the bottom.
fn add_exact(
    dst: Fmt,
    rm: Round,
    fo: bool,
    clamp: bool,
    x: (bool, u128, i32),
    y: (bool, u128, i32),
) -> u64 {
    let top = |m: u128, e: i32| e + msb(m) + 1;
    let b = top(x.1, x.2).max(top(y.1, y.2)) - 124;
    let align = |m: u128, e: i32| -> u128 {
        if e >= b {
            m << (e - b)
        } else {
            let sh = b - e;
            if sh >= 128 {
                1
            } else {
                (m >> sh) | u128::from(m & ((1u128 << sh) - 1) != 0)
            }
        }
    };
    let (v1, v2) = (align(x.1, x.2), align(y.1, y.2));
    let (s, m) = if x.0 == y.0 {
        (x.0, v1 + v2)
    } else if v1 >= v2 {
        (x.0, v1 - v2)
    } else {
        (y.0, v2 - v1)
    };
    if m == 0 {
        return dst.zero(rm == Round::Rtn);
    }
    round(dst, rm, fo, clamp, s, m, b)
}

/// Rounding to `dst`: its mode, output flush and FP16_OVFL clamp.
#[derive(Clone, Copy, Debug)]
pub struct To {
    /// The format.
    pub fmt: Fmt,
    /// The rounding.
    pub rm: Round,
    /// A tiny result is a signed zero.
    pub flush_out: bool,
    /// An overflow is ±max.
    pub clamp: bool,
}

impl To {
    fn round(self, s: bool, m: u128, e: i32) -> u64 {
        round(self.fmt, self.rm, self.flush_out, self.clamp, s, m, e)
    }
}

/// x + y.
pub fn add(to: To, x: Val, y: Val) -> Option<u64> {
    let f = to.fmt;
    Some(match (x, y) {
        (Val::Nan, _) | (_, Val::Nan) => return None,
        (Val::Inf(a), Val::Inf(b)) => {
            if a == b {
                f.inf(a)
            } else {
                return None;
            }
        }
        (Val::Inf(a), _) | (_, Val::Inf(a)) => f.inf(a),
        (Val::Zero(a), Val::Zero(b)) => f.zero(if a == b { a } else { to.rm == Round::Rtn }),
        (Val::Zero(_), Val::Fin(s, m, e)) | (Val::Fin(s, m, e), Val::Zero(_)) => to.round(s, m, e),
        (Val::Fin(s1, m1, e1), Val::Fin(s2, m2, e2)) => {
            add_exact(f, to.rm, to.flush_out, to.clamp, (s1, m1, e1), (s2, m2, e2))
        }
    })
}

/// x · y.
pub fn mul(to: To, x: Val, y: Val) -> Option<u64> {
    let f = to.fmt;
    Some(match (x, y) {
        (Val::Nan, _)
        | (_, Val::Nan)
        | (Val::Inf(_), Val::Zero(_))
        | (Val::Zero(_), Val::Inf(_)) => return None,
        (Val::Inf(a), Val::Inf(b) | Val::Fin(b, ..)) | (Val::Fin(a, ..), Val::Inf(b)) => {
            f.inf(a != b)
        }
        (Val::Zero(a), Val::Zero(b) | Val::Fin(b, ..)) | (Val::Fin(a, ..), Val::Zero(b)) => {
            f.zero(a != b)
        }
        (Val::Fin(s1, m1, e1), Val::Fin(s2, m2, e2)) => to.round(s1 != s2, m1 * m2, e1 + e2),
    })
}

/// x · y + z, rounded once; `scale` multiplies the exact value by 2^scale
/// first (V_DIV_FMAS).
pub fn fma(to: To, x: Val, y: Val, z: Val, scale: i32) -> Option<u64> {
    let product = match (x, y) {
        (Val::Nan, _)
        | (_, Val::Nan)
        | (Val::Inf(_), Val::Zero(_))
        | (Val::Zero(_), Val::Inf(_)) => return None,
        (Val::Inf(a), Val::Inf(b) | Val::Fin(b, ..)) | (Val::Fin(a, ..), Val::Inf(b)) => {
            Val::Inf(a != b)
        }
        (Val::Zero(a), Val::Zero(b) | Val::Fin(b, ..)) | (Val::Fin(a, ..), Val::Zero(b)) => {
            Val::Zero(a != b)
        }
        (Val::Fin(s1, m1, e1), Val::Fin(s2, m2, e2)) => {
            Val::Fin(s1 != s2, m1 * m2, e1 + e2 + scale)
        }
    };
    let z = match z {
        Val::Fin(s, m, e) => Val::Fin(s, m, e + scale),
        z => z,
    };
    add(to, product, z)
}

/// x converted (rounded) to `to`.
pub fn cvt(to: To, x: Val) -> Option<u64> {
    Some(match x {
        Val::Nan => return None,
        Val::Inf(s) => to.fmt.inf(s),
        Val::Zero(s) => to.fmt.zero(s),
        Val::Fin(s, m, e) => to.round(s, m, e),
    })
}

/// The integer `v` rounded to `to` (int → float conversions).
pub fn from_int(to: To, v: i128) -> u64 {
    if v == 0 {
        return to.fmt.zero(false);
    }
    to.round(v < 0, v.unsigned_abs(), 0)
}

/// x · 2^k (V_LDEXP), rounded.
pub fn ldexp(to: To, x: Val, k: i32) -> Option<u64> {
    match x {
        Val::Fin(s, m, e) => Some(to.round(s, m, e.saturating_add(k))),
        x => cvt(to, x),
    }
}

/// The MODE fields one format's ops read.
#[derive(Clone, Copy, Debug)]
pub struct Fields {
    /// The rounding.
    pub rm: Round,
    /// Input denormals read as zero.
    pub flush_in: bool,
    /// Tiny results are zero.
    pub flush_out: bool,
}

/// MODE's fields for f32 ops.
pub fn f32_fields(mode: u32) -> Fields {
    Fields {
        rm: Round::of(mode),
        flush_in: mode >> 4 & 1 == 0,
        flush_out: mode >> 5 & 1 == 0,
    }
}

/// MODE's fields for f16 and f64 ops.
pub fn f16_fields(mode: u32) -> Fields {
    Fields {
        rm: Round::of(mode >> 2),
        flush_in: mode >> 6 & 1 == 0,
        flush_out: mode >> 7 & 1 == 0,
    }
}

impl Fields {
    /// Whether these are the defaults (nearest even, denormals kept).
    pub fn default(self) -> bool {
        self.rm == Round::Rne && !self.flush_in && !self.flush_out
    }

    /// Rounding to `fmt` by these fields.
    pub fn to(self, fmt: Fmt) -> To {
        To {
            fmt,
            rm: self.rm,
            flush_out: self.flush_out,
            clamp: false,
        }
    }
}

// ------------------------------------------------------------- the machine

use super::wave::{Wave, MAX_W};
use crate::{Base, Cause, EmuError, Ins, Operand};

fn limit(message: String) -> EmuError {
    EmuError::new(Some(Cause::Emulator), message)
}

/// Where an op's result lies in its destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// The whole dword.
    Dword,
    /// Bits 15:0 (the high half as the op leaves it).
    Low16,
    /// Both halves (a packed f16 op).
    Packed,
    /// Two dwords (an f64).
    Qword,
    /// Two f32 dwords (a packed f32 op): `[lo, hi]`.
    Pair,
}

/// The mode path's plan for one instruction: the results the machine's
/// own semantics must be overwritten with (`None`: a NaN), lane by lane.
pub(super) struct Plan {
    place: Place,
    fmt: Fmt,
    /// Empty: keep the machine's results, flushing tiny ones when
    /// `flush_out`.
    vals: Vec<[Option<u64>; 2]>,
    flush_out: bool,
    /// Lanes the op leaves as they are (a DPP op's unwritten lanes).
    keep: u64,
}

/// The default NaN (measured on gfx1201: sign set, quiet).
fn qnan(f: Fmt) -> u64 {
    f.pack(true, f.maxe(), 1 << (f.mb - 1))
}

fn is_nan(f: Fmt, x: u64) -> bool {
    (x >> f.mb) & f.maxe() == f.maxe() && x & ((1 << f.mb) - 1) != 0
}

/// The machine's NaN rule on flushed sources: the first NaN quieted, else
/// (an invalid operation) the default NaN.
fn nan_first(f: Fmt, xs: &[u64]) -> u64 {
    xs.iter()
        .find(|&&x| is_nan(f, x))
        .map_or(qnan(f), |&x| x | 1 << (f.mb - 1))
}

/// fma's NaN on flushed sources (measured on gfx1201, also under a flush:
/// the product first, x then y; an invalid product, a flushed denormal
/// times ∞ included, the default NaN even when z is a NaN; then z's).
fn nan_fma(f: Fmt, x: u64, y: u64, z: u64) -> u64 {
    if is_nan(f, x) || is_nan(f, y) {
        return nan_first(f, &[x, y]);
    }
    match (unpack(f, x, false), unpack(f, y, false)) {
        (Val::Inf(_), Val::Zero(_)) | (Val::Zero(_), Val::Inf(_)) => qnan(f),
        _ => nan_first(f, &[z]),
    }
}

/// The formats a canonical op name mentions: (f32, f16 / bf16 / f64); a
/// mix op reads f16 halves as well.
fn formats(canon: &str) -> (bool, bool) {
    if canon.contains(".mix") {
        return (true, true);
    }
    let mut out = (false, false);
    for t in canon.split('.') {
        match t {
            "f32" => out.0 = true,
            "f16" | "bf16" | "f64" => out.1 = true,
            _ => {}
        }
    }
    out
}

/// A source's dwords lane by lane (its tags are the machine's business:
/// a float op's tag rule does not depend on the values).
fn src(wv: &Wave, ins: &Ins, k: usize, d: u32) -> Result<[u32; MAX_W], EmuError> {
    let o =
        (ins.operands.get(k)).ok_or_else(|| limit(format!("{}: operand {k} missing", ins.text)))?;
    Ok(wv.vread(o, d)?.v)
}

/// An instruction's list field entry `i`.
fn list(ins: &Ins, name: &str, i: usize) -> i128 {
    super::alu::list_at(ins, name, i, 0)
}

/// The mode path before the machine's own semantics run: `None` when
/// MODE does not touch the instruction; a plan of the results to put in
/// its place; or a refusal for a float op under a MODE whose effect on it
/// is not modelled. Flush-only ops set the wave's read flush instead.
#[allow(clippy::too_many_lines)]
pub(super) fn prepare(wv: &mut Wave, ins: &Ins, canon: &str) -> Result<Option<Plan>, EmuError> {
    let (m32, m16) = (f32_fields(wv.mode), f16_fields(wv.mode));
    let (uses32, uses16) = formats(canon);
    // MODE.FP16_OVFL: "an overflowed FP16 result is clamped to +/- MAX_FP16,
    // regardless of round mode, while still preserving true INF values".
    let ovfl = wv.mode >> 23 & 1 == 1 && super::alu::f16_result(canon);
    let touched = (uses32 && !m32.default()) || (uses16 && !m16.default()) || ovfl;
    if !touched
        || (!(uses32 && !m32.default())
            && !(uses16 && !m16.default())
            && super::alu::CLAMPED.contains(&canon))
    {
        return Ok(None);
    }
    let refuse = |why: &str| {
        Err(limit(format!(
            "{}: {why} under MODE {:#x} (round and denormal modes, FP16_OVFL) is not modelled",
            ins.text,
            wv.mode & 0x80_00FF
        )))
    };
    let modifiers = [
        "clamp",
        "omod",
        "mul",
        "div",
        "dpp8",
        "dpp_ctrl",
        "quad_perm",
        "row_mask",
        "sdwa",
    ];
    // The DPP forms of the f32 add / sub / mul: source 0 read across lanes as
    // the machine reads it (alu::dpp), the lanes it does not write kept.
    if let Some(base) = canon.strip_suffix(".dpp") {
        if matches!(
            base,
            "v.add.f32" | "v.sub.f32" | "v.subrev.f32" | "v.mul.f32"
        ) && ins.field("dpp8").is_none()
        {
            return dpp_f32(wv, ins, base, m32);
        }
    }
    // f16 to f32 is exact and never denormal: only the f16 input field acts.
    if canon.starts_with("v.cvt.f32.f16") && !m16.flush_in {
        return Ok(None);
    }
    if modifiers.iter().any(|m| ins.field(m).is_some()) {
        return refuse("an output modifier, DPP or SDWA");
    }
    if matches!(ins.operands.first().map(|o| &o.base), Some(Base::Reg(f, ..)) if f == "vh") {
        return refuse("a high-half destination");
    }
    let w = wv.w;
    // Flush-only ops: the inputs read with denormals as zeros; the result
    // is one of them, an integer or integral, so nothing rounds.
    let flush_only = || -> Option<Fmt> {
        let rest = canon.strip_prefix("v.")?;
        let fmt = if rest.ends_with(".f32") {
            F32
        } else if rest.ends_with(".f16") {
            F16
        } else {
            return None;
        };
        let base = rest.rsplit_once('.').map_or(rest, |(b, _)| b);
        let ok = matches!(
            base,
            "max.num"
                | "min.num"
                | "max"
                | "min"
                | "max3.num"
                | "min3.num"
                | "med3.num"
                | "max3"
                | "min3"
                | "med3"
                | "frexp.mant"
                | "frexp.exp.i32"
                | "frexp.exp.i16"
                | "cvt.i32"
                | "cvt.u32"
                | "cvt.i16"
                | "cvt.u16"
                | "trunc"
                | "rndne"
                | "floor"
                | "ceil"
        ) || ((base.starts_with("cmp.") || base.starts_with("cmpx."))
            && !base.contains("class"));
        ok.then_some(fmt)
    };
    // The ops that round an f16 result here (the clamp in `t16` / `to`); a
    // flush-only op's result is one of its inputs, so never overflows.
    const OVFL_MODELLED: [&str; 12] = [
        "v.add.f16",
        "v.sub.f16",
        "v.subrev.f16",
        "v.mul.f16",
        "v.fma.f16",
        "v.pk.add.f16",
        "v.pk.mul.f16",
        "v.pk.fma.f16",
        "v.cvt.f16.f32",
        "v.cvt.pk.rtz.f16.f32",
        "v.cvt.pkrtz.f16.f32",
        "v.cvt.pk.f16.f32",
    ];
    if ovfl && !OVFL_MODELLED.contains(&canon) && flush_only().is_none() {
        return Err(limit(format!(
            "{}: MODE.FP16_OVFL is set: clamping this op's f16 result to +/-MAX_FP16 is not modelled",
            ins.text
        )));
    }
    if let Some(fmt) = flush_only() {
        let fields = if fmt == F32 { m32 } else { m16 };
        if fields.flush_in {
            wv.read_flush = Some(fmt);
        }
        return Ok(None);
    }
    let lanes = |f: &dyn Fn(usize) -> [Option<u64>; 2]| -> Vec<[Option<u64>; 2]> {
        (0..w).map(f).collect()
    };
    let v32 = |x: u32, fi: bool| unpack(F32, u64::from(x), fi);
    let v16 = |x: u32, fi: bool| unpack(F16, u64::from(x & 0xFFFF), fi);
    let plan = |place, fmt, vals| {
        Ok(Some(Plan {
            place,
            fmt,
            vals,
            flush_out: false,
            keep: 0,
        }))
    };
    let t32 = m32.to(F32);
    let mut t16 = m16.to(F16);
    t16.clamp = wv.mode >> 23 & 1 == 1;
    let t64 = m16.to(F64);
    const S32: u32 = 0x8000_0000;
    const S16: u32 = 0x8000;
    match canon {
        // CDNA's packed f32 ops (VOP3P): each half under the f32 modes; the low
        // result takes source i's dword op_sel[i], the high one op_sel_hi[i]
        // (default 1), negated by neg_lo[i] / neg_hi[i].
        "v.pk.add.f32" | "v.pk.mul.f32" | "v.pk.fma.f32" => {
            if ins.field("clamp").is_some() {
                return refuse("clamp");
            }
            let n = if canon == "v.pk.fma.f32" { 3 } else { 2 };
            let mut srcs = Vec::new();
            for k in 1..=n {
                srcs.push([src(wv, ins, k, 0)?, src(wv, ins, k, 1)?]);
            }
            let fi = m32.flush_in;
            let pick = |h: usize, i: usize, l: usize| -> u32 {
                let sel = if h == 0 {
                    list(ins, "op_sel", i)
                } else {
                    super::alu::list_at(ins, "op_sel_hi", i, 1)
                };
                let neg = list(ins, if h == 0 { "neg_lo" } else { "neg_hi" }, i) != 0;
                srcs[i][usize::from(sel != 0)][l] ^ if neg { S32 } else { 0 }
            };
            let vals = lanes(&|l| {
                let half = |h: usize| {
                    let raw: Vec<u32> = (0..n).map(|i| pick(h, i, l)).collect();
                    let v: Vec<Val> = raw.iter().map(|&x| v32(x, fi)).collect();
                    let fl = |x: u32| F32.flush(u64::from(x), fi);
                    Some(match canon {
                        "v.pk.add.f32" => add(t32, v[0], v[1])
                            .unwrap_or_else(|| nan_first(F32, &[fl(raw[0]), fl(raw[1])])),
                        "v.pk.mul.f32" => mul(t32, v[0], v[1])
                            .unwrap_or_else(|| nan_first(F32, &[fl(raw[0]), fl(raw[1])])),
                        _ => fma(t32, v[0], v[1], v[2], 0)
                            .unwrap_or_else(|| nan_fma(F32, fl(raw[0]), fl(raw[1]), fl(raw[2]))),
                    })
                };
                [half(0), half(1)]
            });
            plan(Place::Pair, F32, vals)
        }
        // f32 to bf16 ("Conversion from F32 supports MODE-based denormal
        // control"): bf16 has f32's exponent range, so a denormal result comes
        // only from a denormal input, which the f32 input field decides; a kept
        // input under a flushed output (which field?) and other round modes are
        // not modelled.
        "v.cvt.pk.bf16.f32" => {
            if m32.rm != Round::Rne || (m32.flush_out && !m32.flush_in) {
                return refuse("an f32 to bf16 conversion");
            }
            if m32.flush_in {
                wv.read_flush = Some(F32);
            }
            Ok(None)
        }
        "v.add.f32" | "v.sub.f32" | "v.subrev.f32" | "v.mul.f32" => {
            let (a, b) = (src(wv, ins, 1, 0)?, src(wv, ins, 2, 0)?);
            let fi = m32.flush_in;
            let vals = lanes(&|l| {
                let (x, y) = (v32(a[l], fi), v32(b[l], fi));
                let fl = |v: u32| F32.flush(u64::from(v), fi);
                let r = match canon {
                    "v.add.f32" => {
                        add(t32, x, y).unwrap_or_else(|| nan_first(F32, &[fl(a[l]), fl(b[l])]))
                    }
                    "v.sub.f32" => add(t32, x, v32(b[l] ^ S32, fi))
                        .unwrap_or_else(|| nan_first(F32, &[fl(a[l]), fl(b[l] ^ S32)])),
                    "v.subrev.f32" => add(t32, y, v32(a[l] ^ S32, fi))
                        .unwrap_or_else(|| nan_first(F32, &[fl(a[l] ^ S32), fl(b[l])])),
                    _ => mul(t32, x, y).unwrap_or_else(|| nan_first(F32, &[fl(a[l]), fl(b[l])])),
                };
                [Some(r), None]
            });
            plan(Place::Dword, F32, vals)
        }
        "v.fma.f32" | "v.fmac.f32" => {
            let fi = m32.flush_in;
            let (a, b) = (src(wv, ins, 1, 0)?, src(wv, ins, 2, 0)?);
            let c = src(wv, ins, if canon == "v.fmac.f32" { 0 } else { 3 }, 0)?;
            let vals = lanes(&|l| {
                let fl = |v: u32| F32.flush(u64::from(v), fi);
                let r = fma(t32, v32(a[l], fi), v32(b[l], fi), v32(c[l], fi), 0)
                    .unwrap_or_else(|| nan_fma(F32, fl(a[l]), fl(b[l]), fl(c[l])));
                [Some(r), None]
            });
            plan(Place::Dword, F32, vals)
        }
        "v.ldexp.f32" => {
            let (a, k) = (src(wv, ins, 1, 0)?, src(wv, ins, 2, 0)?);
            let vals = lanes(&|l| {
                let r = ldexp(t32, v32(a[l], m32.flush_in), k[l] as i32)
                    .unwrap_or_else(|| nan_first(F32, &[u64::from(a[l])]));
                [Some(r), None]
            });
            plan(Place::Dword, F32, vals)
        }
        "v.cvt.f32.i32" | "v.cvt.f32.u32" => {
            let a = src(wv, ins, 1, 0)?;
            let signed = canon == "v.cvt.f32.i32";
            let vals = lanes(&|l| {
                let v = if signed {
                    i128::from(a[l] as i32)
                } else {
                    i128::from(a[l])
                };
                [Some(from_int(t32, v)), None]
            });
            plan(Place::Dword, F32, vals)
        }
        // The f32 input under the f32 fields, the f16 result under the f16 / f64
        // ones ("Flush denorms on output if specified based on DP denorm mode"),
        // an overflow clamped under MODE.FP16_OVFL. CDNA's v_cvt_pk_f16_f32
        // rounds by MODE; v_cvt_pk_rtz toward zero.
        "v.cvt.f16.f32" | "v.cvt.pk.rtz.f16.f32" | "v.cvt.pkrtz.f16.f32" | "v.cvt.pk.f16.f32" => {
            let a = src(wv, ins, 1, 0)?;
            let mut to = m16.to(F16);
            to.clamp = wv.mode >> 23 & 1 == 1;
            let place = if canon == "v.cvt.f16.f32" {
                Place::Low16
            } else {
                if canon != "v.cvt.pk.f16.f32" {
                    to.rm = Round::Rtz;
                }
                Place::Packed
            };
            let b = if place == Place::Packed {
                src(wv, ins, 2, 0)?
            } else {
                a
            };
            let vals = lanes(&|l| {
                [
                    cvt(to, v32(a[l], m32.flush_in)),
                    cvt(to, v32(b[l], m32.flush_in)),
                ]
            });
            plan(place, F16, vals)
        }
        "v.cvt.f32.f16" => {
            let a = src(wv, ins, 1, 0)?;
            let vals = lanes(&|l| [cvt(t32, v16(a[l], m16.flush_in)), None]);
            plan(Place::Dword, F32, vals)
        }
        "v.cvt.f32.f64" => {
            let (lo, hi) = (src(wv, ins, 1, 0)?, src(wv, ins, 1, 1)?);
            let vals = lanes(&|l| {
                let x = u64::from(lo[l]) | u64::from(hi[l]) << 32;
                [cvt(t32, unpack(F64, x, m16.flush_in)), None]
            });
            plan(Place::Dword, F32, vals)
        }
        "v.cvt.f64.f32" => {
            let a = src(wv, ins, 1, 0)?;
            let vals = lanes(&|l| [cvt(t64, v32(a[l], m32.flush_in)), None]);
            plan(Place::Qword, F64, vals)
        }
        "v.add.f16" | "v.sub.f16" | "v.subrev.f16" | "v.mul.f16" | "v.fma.f16" => {
            if ins.field("op_sel").is_some() {
                return refuse("op_sel");
            }
            let fi = m16.flush_in;
            let (a, b) = (src(wv, ins, 1, 0)?, src(wv, ins, 2, 0)?);
            let c = if canon == "v.fma.f16" {
                src(wv, ins, 3, 0)?
            } else {
                a
            };
            let vals = lanes(&|l| {
                let (x, y) = (v16(a[l], fi), v16(b[l], fi));
                let fl = |v: u32| F16.flush(u64::from(v & 0xFFFF), fi);
                let r = match canon {
                    "v.add.f16" => {
                        add(t16, x, y).unwrap_or_else(|| nan_first(F16, &[fl(a[l]), fl(b[l])]))
                    }
                    "v.sub.f16" => add(t16, x, v16(b[l] ^ S16, fi))
                        .unwrap_or_else(|| nan_first(F16, &[fl(a[l]), fl(b[l] ^ S16)])),
                    "v.subrev.f16" => add(t16, y, v16(a[l] ^ S16, fi))
                        .unwrap_or_else(|| nan_first(F16, &[fl(a[l] ^ S16), fl(b[l])])),
                    "v.mul.f16" => {
                        mul(t16, x, y).unwrap_or_else(|| nan_first(F16, &[fl(a[l]), fl(b[l])]))
                    }
                    _ => fma(t16, x, y, v16(c[l], fi), 0)
                        .unwrap_or_else(|| nan_fma(F16, fl(a[l]), fl(b[l]), fl(c[l]))),
                };
                [Some(r), None]
            });
            plan(Place::Low16, F16, vals)
        }
        "v.pk.add.f16" | "v.pk.mul.f16" | "v.pk.fma.f16" => {
            if ["op_sel", "op_sel_hi", "neg_lo", "neg_hi"]
                .iter()
                .any(|m| ins.field(m).is_some())
            {
                return refuse("op_sel or neg_lo / neg_hi");
            }
            let fi = m16.flush_in;
            let (a, b) = (src(wv, ins, 1, 0)?, src(wv, ins, 2, 0)?);
            let c = if canon == "v.pk.fma.f16" {
                src(wv, ins, 3, 0)?
            } else {
                a
            };
            let vals = lanes(&|l| {
                let half =
                    |h: u32| {
                        let (x, y) = (v16(a[l] >> h, fi), v16(b[l] >> h, fi));
                        let fl = |v: u32| F16.flush(u64::from(v >> h & 0xFFFF), fi);
                        Some(match canon {
                            "v.pk.add.f16" => add(t16, x, y)
                                .unwrap_or_else(|| nan_first(F16, &[fl(a[l]), fl(b[l])])),
                            "v.pk.mul.f16" => mul(t16, x, y)
                                .unwrap_or_else(|| nan_first(F16, &[fl(a[l]), fl(b[l])])),
                            _ => fma(t16, x, y, v16(c[l] >> h, fi), 0)
                                .unwrap_or_else(|| nan_fma(F16, fl(a[l]), fl(b[l]), fl(c[l]))),
                        })
                    };
                [half(0), half(16)]
            });
            plan(Place::Packed, F16, vals)
        }
        "v.add.f64" | "v.mul.f64" | "v.fma.f64" => {
            let fi = m16.flush_in;
            let q = |k: usize| -> Result<[u64; MAX_W], EmuError> {
                let (lo, hi) = (src(wv, ins, k, 0)?, src(wv, ins, k, 1)?);
                let mut out = [0u64; MAX_W];
                for l in 0..w {
                    out[l] = u64::from(lo[l]) | u64::from(hi[l]) << 32;
                }
                Ok(out)
            };
            let (a, b) = (q(1)?, q(2)?);
            let c = if canon == "v.fma.f64" { q(3)? } else { a };
            let d = |x: u64| unpack(F64, x, fi);
            let vals = lanes(&|l| {
                let fl = |v: u64| F64.flush(v, fi);
                let r = match canon {
                    "v.add.f64" => add(t64, d(a[l]), d(b[l]))
                        .unwrap_or_else(|| nan_first(F64, &[fl(a[l]), fl(b[l])])),
                    "v.mul.f64" => mul(t64, d(a[l]), d(b[l]))
                        .unwrap_or_else(|| nan_first(F64, &[fl(a[l]), fl(b[l])])),
                    _ => fma(t64, d(a[l]), d(b[l]), d(c[l]), 0)
                        .unwrap_or_else(|| nan_fma(F64, fl(a[l]), fl(b[l]), fl(c[l]))),
                };
                [Some(r), None]
            });
            plan(Place::Qword, F64, vals)
        }
        "v.fma.mix.f32" => {
            // Source i is f32 unless op_sel_hi[i] picks its op_sel[i] half
            // as an f16; abs / neg apply to the value.
            let mut v: Vec<Vec<Val>> = Vec::new();
            let mut raw: Vec<Vec<u64>> = Vec::new();
            for i in 0..3 {
                let o = &ins.operands[i + 1];
                let plain = Operand {
                    base: o.base.clone(),
                    neg: false,
                    abs: false,
                };
                let s = wv.vread(&plain, 0)?;
                let half = list(ins, "op_sel_hi", i) != 0;
                let sel = list(ins, "op_sel", i) != 0;
                // (value, its f32 bits as the machine's fma sees them: an f16
                // widened, a NaN quieted with its payload).
                let both: Vec<(Val, u64)> = (0..w)
                    .map(|l| {
                        if half {
                            let h = s.v[l] >> (16 * u32::from(sel)) & 0xFFFF;
                            let h = if o.abs { h & 0x7FFF } else { h };
                            let h = if o.neg { h ^ S16 } else { h };
                            let h = F16.flush(u64::from(h), m16.flush_in) as u32;
                            (v16(h, false), u64::from(super::numbers::f32_of_f16(h)))
                        } else {
                            let x = if o.abs { s.v[l] & 0x7FFF_FFFF } else { s.v[l] };
                            let x =
                                F32.flush(u64::from(if o.neg { x ^ S32 } else { x }), m32.flush_in);
                            (unpack(F32, x, false), x)
                        }
                    })
                    .collect();
                v.push(both.iter().map(|b| b.0).collect());
                raw.push(both.iter().map(|b| b.1).collect());
            }
            let vals = lanes(&|l| {
                let r = fma(t32, v[0][l], v[1][l], v[2][l], 0)
                    .unwrap_or_else(|| nan_fma(F32, raw[0][l], raw[1][l], raw[2][l]));
                [Some(r), None]
            });
            plan(Place::Dword, F32, vals)
        }
        // The division steps too (LLVM's f32 division turns denormals on around
        // v_div_fmas when the kernel flushes; v_div_scale and v_div_fixup run in
        // the kernel's mode): denormal inputs read as zeros, a denormal result
        // flushed.
        "v.rcp.f32" | "v.rsq.f32" | "v.sqrt.f32" | "v.exp.f32" | "v.log.f32"
        | "v.div.scale.f32" | "v.div.fmas.f32" | "v.div.fixup.f32" | "v.rcp.iflag.f32" => {
            if canon.starts_with("v.div.") && m32.rm != Round::Rne {
                return refuse("a division step under a round mode");
            }
            if m32.flush_in {
                wv.read_flush = Some(F32);
            }
            Ok(Some(Plan {
                place: Place::Dword,
                fmt: F32,
                vals: Vec::new(),
                flush_out: m32.flush_out,
                keep: 0,
            }))
        }
        // Measured on gfx1201 under every MODE[7:0]: v_dot2_f32_f16 and the
        // f16 WMMA do not depend on MODE; LDS's f32 add flushes per MODE
        // (memops) with no round mode.
        "v.dot2.f32.f16" | "v.wmma.f32.16x16x16.f16" | "ds.add.f32" | "ds.add.rtn.f32" => Ok(None),
        // CDNA 4 ISA 7.1 (dense and sparse MFMA, F8F6F4 and scaled MFMA): "Ignores
        // Denorm Control from MODE and keep Input/Output Denorms", RNE; except
        // "V_MFMA_F32_*_F32 instructions, which take 32-bit inputs, honor the
        // denormal-handling flags in MODE" (A and B; matrix C and the result do
        // not flush): that one is not modelled.
        c if ins.kind == "matrix" && !(c.starts_with("v.mfma.f32.") && c.ends_with(".f32")) => {
            Ok(None)
        }
        // Mode-independent: a class test reads the raw encoding; byte
        // conversions are exact integers.
        c if c.contains("class") || c.contains("ubyte") => Ok(None),
        _ if ins.kind == "valu"
            || ins.kind == "salu"
            || ins.kind == "matrix"
            || ins.kind == "ds" =>
        {
            refuse(&format!("`{canon}`"))
        }
        _ => Ok(None),
    }
}

/// A DPP f32 add / sub / subrev / mul under the f32 modes.
fn dpp_f32(wv: &mut Wave, ins: &Ins, base: &str, m32: Fields) -> Result<Option<Plan>, EmuError> {
    use super::alu::{dpp_source, dpp_writes};
    let w = wv.w;
    let ops = &ins.operands;
    if ops.len() != 3 || ins.field("clamp").is_some() || ins.field("omod").is_some() {
        return Err(limit(format!(
            "{}: this DPP form under MODE {:#x} is not modelled",
            ins.text,
            wv.mode & 0xFF
        )));
    }
    let set = |k: &str| {
        ins.field(k)
            .is_some_and(|f| !matches!(f, crate::Field::Int(0)))
    };
    let (bound, fetch_inactive) = (set("bound_ctrl"), set("fi"));
    let raw = wv.vread(
        &Operand {
            base: ops[1].base.clone(),
            neg: false,
            abs: false,
        },
        0,
    )?;
    let y = wv.vread(&ops[2], 0)?.v;
    let writes = dpp_writes(ins, wv.exec, w);
    let fi = m32.flush_in;
    let to = m32.to(F32);
    let mut keep = 0u64;
    let mut vals = vec![[None, None]; w];
    for l in 0..w {
        let s =
            dpp_source(ins, l, w)?.filter(|s| *s < w && (fetch_inactive || wv.exec >> s & 1 == 1));
        let mut a = match s {
            Some(s) => raw.v[s],
            None if bound => 0,
            None => {
                keep |= 1 << l;
                continue;
            }
        };
        if writes >> l & 1 == 0 {
            keep |= 1 << l;
            continue;
        }
        if ops[1].abs {
            a &= 0x7FFF_FFFF;
        }
        if ops[1].neg {
            a ^= 0x8000_0000;
        }
        let b = y[l];
        let (x, yv) = (unpack(F32, u64::from(a), fi), unpack(F32, u64::from(b), fi));
        let fl = |v: u32| F32.flush(u64::from(v), fi);
        const S: u32 = 0x8000_0000;
        let r = match base {
            "v.add.f32" => add(to, x, yv).unwrap_or_else(|| nan_first(F32, &[fl(a), fl(b)])),
            "v.sub.f32" => add(to, x, unpack(F32, u64::from(b ^ S), fi))
                .unwrap_or_else(|| nan_first(F32, &[fl(a), fl(b ^ S)])),
            "v.subrev.f32" => add(to, yv, unpack(F32, u64::from(a ^ S), fi))
                .unwrap_or_else(|| nan_first(F32, &[fl(a ^ S), fl(b)])),
            _ => mul(to, x, yv).unwrap_or_else(|| nan_first(F32, &[fl(a), fl(b)])),
        };
        vals[l] = [Some(r), None];
    }
    Ok(Some(Plan {
        place: Place::Dword,
        fmt: F32,
        vals,
        flush_out: false,
        keep,
    }))
}

/// The mode path after the machine's semantics ran: the planned results
/// overwrite theirs in the EXEC lanes, the tags it wrote kept. A NaN keeps the machine's NaN (its
/// rules for payloads and order); where only the mode makes the result a
/// NaN (a flushed denormal times ∞) it is the default NaN.
pub(super) fn finish(plan: Plan, wv: &mut Wave, ins: &Ins) -> Result<(), EmuError> {
    let w = wv.w;
    let exec = wv.exec;
    let dst = Operand {
        base: ins.operands[0].base.clone(),
        neg: false,
        abs: false,
    };
    let (dnan, nanq): (u64, fn(u64) -> bool) = match plan.fmt {
        F16 => (0xFE00, |x| x & 0x7C00 == 0x7C00 && x & 0x3FF != 0),
        F64 => (0xFFF8_0000_0000_0000, |x| {
            x & 0x7FF0_0000_0000_0000 == 0x7FF0_0000_0000_0000 && x & 0xF_FFFF_FFFF_FFFF != 0
        }),
        _ => (0xFFC0_0000, |x| {
            x & 0x7F80_0000 == 0x7F80_0000 && x & 0x7F_FFFF != 0
        }),
    };
    let pick = |want: Option<u64>, had: u64| match want {
        Some(v) => v,
        None if nanq(had) => had,
        None => dnan,
    };
    let lo = wv.vread(&dst, 0)?;
    let mut out = lo.v;
    if plan.vals.is_empty() {
        for l in 0..w {
            if exec >> l & 1 == 1 && plan.flush_out {
                out[l] = plan.fmt.flush(u64::from(out[l]), true) as u32;
            }
        }
        return wv.vwrite(&dst, 0, &out[..w], lo.tagged.then(|| lo.tags(w)), exec);
    }
    let mut hi_out = [0u32; MAX_W];
    let hi = if matches!(plan.place, Place::Qword | Place::Pair) {
        Some(wv.vread(&dst, 1)?)
    } else {
        None
    };
    for l in 0..w {
        if exec >> l & 1 == 0 || plan.keep >> l & 1 == 1 {
            continue;
        }
        let [a, b] = plan.vals[l];
        match plan.place {
            Place::Dword => out[l] = pick(a, u64::from(out[l])) as u32,
            Place::Low16 => {
                let v = pick(a, u64::from(out[l] & 0xFFFF)) as u32;
                out[l] = (out[l] & 0xFFFF_0000) | v;
            }
            Place::Packed => {
                let x = pick(a, u64::from(out[l] & 0xFFFF)) as u32;
                let y = pick(b, u64::from(out[l] >> 16)) as u32;
                out[l] = x | y << 16;
            }
            Place::Pair => {
                out[l] = pick(a, u64::from(out[l])) as u32;
                hi_out[l] = pick(b, u64::from(hi.as_ref().map_or(0, |h| h.v[l]))) as u32;
            }
            Place::Qword => {
                let had = u64::from(out[l]) | u64::from(hi.as_ref().map_or(0, |h| h.v[l])) << 32;
                let v = pick(a, had);
                out[l] = v as u32;
                hi_out[l] = (v >> 32) as u32;
            }
        }
    }
    wv.vwrite(&dst, 0, &out[..w], lo.tagged.then(|| lo.tags(w)), exec)?;
    if let Some(h) = &hi {
        wv.vwrite(&dst, 1, &hi_out[..w], h.tagged.then(|| h.tags(w)), exec)?;
    }
    Ok(())
}

/// `V_CVT_PK_{FP8,BF8}_F32` under an f32 denormal flush (MODE[5:4] not 3)
/// with f32 rounding to nearest even: `Some(bf8)` when the machine's own
/// semantics stand for the result, its outputs checked after by
/// [`pk8_check`]; `None` for any other op or MODE (`prepare` decides).
///
/// The inputs: an f32 denormal is below 2^-126, under half the smallest
/// fp8 / bf8 subnormal (2^-10 / 2^-17 FNUZ, 2^-9 / 2^-16 OCP), so rounding
/// to nearest even it converts to a zero of its sign whether read as zero
/// or not (and to 0x00 either way in FNUZ, which has no negative zero): the
/// same byte. The op reads no f16 / f64 field and has no f16 result.
pub(super) fn pk8_flush(wv: &Wave, canon: &str) -> Option<bool> {
    let bf8 = match canon {
        "v.cvt.pk.fp8.f32" => false,
        "v.cvt.pk.bf8.f32" => true,
        _ => return None,
    };
    let m32 = f32_fields(wv.mode);
    (m32.rm == Round::Rne && (m32.flush_in || m32.flush_out)).then_some(bf8)
}

/// The outputs of a [`pk8_flush`] op: whether MODE's f32 output flush also
/// flushes an fp8 / bf8 subnormal result is not measured, so each active
/// lane's byte that is one (exponent field 0, mantissa not 0) is refused,
/// unless `keep` assumes the subnormal kept: then the run goes on and
/// `assumed` counts the bytes. Returns the count.
pub(super) fn pk8_check(wv: &Wave, ins: &Ins, bf8: bool, keep: bool) -> Result<u64, EmuError> {
    let word = super::cvt::hw_opsel(ins) >> 3 & 1;
    let dst =
        (ins.operands.first()).ok_or_else(|| limit(format!("{}: no destination", ins.text)))?;
    let v = wv.vread(dst, 0)?.v;
    let mbits = if bf8 { 2 } else { 3 };
    let mut n = 0u64;
    for (l, d) in v.iter().enumerate().take(wv.w) {
        if wv.exec >> l & 1 == 0 {
            continue;
        }
        let d = d >> (16 * word);
        for b in [d & 0x7F, d >> 8 & 0x7F] {
            if b != 0 && b >> mbits == 0 {
                n += 1;
            }
        }
    }
    if n > 0 && !keep {
        return Err(limit(format!(
            "{}: {n} {} subnormal result byte(s) under MODE {:#x} (an f32 denormal flush): \
             whether the flush reaches them is not measured (checks \
             {{\"fp8_subnormal\": \"keep\"}} assumes them kept)",
            ins.text,
            if bf8 { "bf8" } else { "fp8" },
            wv.mode & 0x80_00FF
        )));
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to(rm: Round, fo: bool) -> To {
        To {
            fmt: F32,
            rm,
            flush_out: fo,
            clamp: false,
        }
    }

    fn v(x: u32, fi: bool) -> Val {
        unpack(F32, u64::from(x), fi)
    }

    #[test]
    fn nearest_even_matches_the_host() {
        let xs = [
            0x3F80_0000u32,
            0x3380_0000,
            0x0000_0001,
            0x807F_FFFF,
            0x7F7F_FFFF,
            0xC2F6_E979,
            0x0080_0000,
            0x3EAA_AAAB,
        ];
        let f = |x: u32| f32::from_bits(x);
        for &x in &xs {
            for &y in &xs {
                let t = to(Round::Rne, false);
                assert_eq!(
                    add(t, v(x, false), v(y, false)),
                    Some(u64::from((f(x) + f(y)).to_bits()))
                );
                assert_eq!(
                    mul(t, v(x, false), v(y, false)),
                    Some(u64::from((f(x) * f(y)).to_bits()))
                );
                for &z in &xs {
                    let want = f(x).mul_add(f(y), f(z)).to_bits();
                    assert_eq!(
                        fma(t, v(x, false), v(y, false), v(z, false), 0),
                        Some(u64::from(want))
                    );
                }
            }
        }
    }

    #[test]
    fn directed_rounding_and_a_sticky_addend() {
        // 1 + 2^-60: up to the next f32 toward +∞, 1 otherwise.
        let one = v(0x3F80_0000, false);
        let tiny = v(0x2180_0000, false);
        assert_eq!(add(to(Round::Rtp, false), one, tiny), Some(0x3F80_0001));
        assert_eq!(add(to(Round::Rtz, false), one, tiny), Some(0x3F80_0000));
        // 1 − 2^-60 toward zero: the largest f32 below 1.
        let neg = v(0xA180_0000, false);
        assert_eq!(add(to(Round::Rtz, false), one, neg), Some(0x3F7F_FFFF));
        assert_eq!(add(to(Round::Rne, false), one, neg), Some(0x3F80_0000));
        // f64 fma with the addend far below the product.
        let d = |x: u64| unpack(F64, x, false);
        let t = To {
            fmt: F64,
            rm: Round::Rtp,
            flush_out: false,
            clamp: false,
        };
        let r = fma(
            t,
            d(1.0f64.to_bits()),
            d(1.0f64.to_bits()),
            d(1e-300f64.to_bits()),
            0,
        );
        assert_eq!(r, Some(1.0f64.to_bits() + 1));
    }

    #[test]
    fn tininess_is_judged_at_full_precision() {
        // −(2^-126 − 2^-149 + ε) toward −∞: the denormal grid gives
        // −2^-126, full precision a value below it: flushed.
        let x = v(0x006A_D077, false);
        let y = v(0x9A97_EBDC, false);
        let z = v(0x807F_FFFF, false);
        assert_eq!(fma(to(Round::Rtn, true), x, y, z, 0), Some(0x8000_0000));
        assert_eq!(fma(to(Round::Rtn, false), x, y, z, 0), Some(0x8080_0000));
        // −2^-126 + ε toward −∞ rounds to −2^-126 at full precision: kept.
        let x = v(0x80FB_2902, true);
        let y = v(0xA7AD_9138, true);
        let z = v(0x8080_0000, true);
        assert_eq!(fma(to(Round::Rtn, true), x, y, z, 0), Some(0x8080_0000));
    }

    #[test]
    fn exact_zero_sums_and_flushed_inputs() {
        let a = v(0x3F80_0000, false);
        let b = v(0xBF80_0000, false);
        assert_eq!(add(to(Round::Rtn, false), a, b), Some(0x8000_0000));
        assert_eq!(add(to(Round::Rtz, false), a, b), Some(0));
        assert_eq!(v(0x8000_0001, true), Val::Zero(true));
        assert_eq!(F32.flush(0x8000_0001, true), 0x8000_0000);
    }
}

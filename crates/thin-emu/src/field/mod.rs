//! The finite-field fingerprint shadow: every data value carries, beside its
//! float bits, a value in a finite field, so a kernel's dataflow can be
//! compared exactly with a specification evaluated in the same field on the
//! same random inputs.
//!
//! **Values.** A value is a pair `(a mod n, y mod q)` with `q = 2n + 1` a
//! safe prime: algebraic operations act on both components; `exp2` maps
//! `(a, _)` to `(⊥, g^a mod q)` with `g` of order `n`, so `exp2(x)·exp2(y) =
//! exp2(x + y)` holds in the field (online softmax rescaling cancels), and 2
//! is invertible in both components (dyadic constants embed exactly).
//!
//! **Where values live.** In the per-byte tags the machine already moves
//! with data through registers, LDS and memory: a field value is a positive
//! tag with bit 62 set ([`enc`]), holding the pair, the element width and
//! the byte's position in its element. Every existing tag rule treats a
//! positive tag as a plain provenance byte, so data movement (moves, byte
//! permutes, shifts and masks, lane exchanges, loads and stores) carries
//! field values with no change. An untagged byte is *public*: its field value
//! is the exact embedding of its float value.
//!
//! **Where values change.** After each instruction ([`Shadow::after`]) the
//! shadow recomputes the destination tags of arithmetic, selection,
//! conversion and matrix instructions from a snapshot of their sources
//! ([`Shadow::before`]); decisions (max, min, med3, select) follow the
//! machine's float result. Off (`Machine.field` none) it costs nothing.
//!
//! The pair is two 29-bit components: two polynomial expressions that
//! differ over the field agree at one output with probability at most
//! about degree / 2^28 (docs/dev/emulator.md lists what that does not
//! cover). The encoding is local to this module ([`enc`], [`dec`]); a
//! larger field needs a handle table instead.

pub mod lint;
pub mod matrix;
pub mod ops;

use std::collections::{BTreeMap, HashMap};

use crate::machine::wave::{Src, Wave, MAX_W};
use crate::tags::{Lane, Tag};
use crate::{Base, EmuError, Ins, Operand};

/// The field's parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// The safe prime `q = 2n + 1` (below 2^29 - 1).
    pub q: u64,
    /// The prime `n`.
    pub n: u64,
    /// An element of order `n` in F_q.
    pub g: u64,
    /// The seed of the random oracles.
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            q: 536_869_559,
            n: 268_434_779,
            g: 2,
            seed: 0x5eed,
        }
    }
}

impl Config {
    /// Checks the field: `q = 2n + 1` below 2^29 with `q` and `n` prime, `g`
    /// of order `n` in F_q (`g ≠ 1`, `g^n = 1`). `n ≥ 3`, so 2 is
    /// invertible in both components (dyadic values embed).
    pub fn validate(&self) -> Result<(), String> {
        let prime = |m: u64| m >= 2 && (2..).take_while(|d| d * d <= m).all(|d| m % d != 0);
        if !(7..1 << 29).contains(&self.q) || self.n != (self.q - 1) / 2 || self.q % 2 == 0 {
            return Err(format!(
                "field q = {}, n = {}: need q = 2n + 1 below 2^29",
                self.q, self.n
            ));
        }
        if !prime(self.n) || !prime(self.q) {
            return Err(format!(
                "field q = {}, n = {}: both must be prime",
                self.q, self.n
            ));
        }
        if self.g <= 1 || self.g >= self.q || pow_mod(self.g, self.n, self.q) != 1 {
            return Err(format!(
                "field g = {}: not of order n = {} mod q",
                self.g, self.n
            ));
        }
        Ok(())
    }
}

/// A field value: `a` in F_n (`n` itself: undefined, after an exp), `y` in
/// F_q (`q` itself: the value of a non-finite float).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fv {
    /// The exponent-ring component.
    pub a: u64,
    /// The value component.
    pub y: u64,
}

pub(crate) const FLAG: Tag = 1 << 62;

/// The exponent component's flag of a symbolic log `(c, F)`: `a = c |
/// LOGBIT`, `y = F` ([`Shadow::add`]). `n < 2^28` leaves the bit free.
pub const LOGBIT: u64 = 1 << 28;

/// Whether `v` is a symbolic log.
pub fn is_log(v: Fv) -> bool {
    v.a & LOGBIT != 0
}

fn coef(v: Fv) -> u64 {
    v.a & !LOGBIT
}

fn logv(c: u64, f: u64) -> Fv {
    if c == 0 {
        // 0·log X: the plain value a0, unknown here; F carries g^(a0/0): none
        return Fv { a: 0, y: f };
    }
    Fv {
        a: c | LOGBIT,
        y: f,
    }
}

/// The bit of an 8-byte element's tag that says the byte is in its high
/// dword (positions 4-7): the exponent component's top bit, free for an
/// 8-byte element (its `a` is below `n < 2^28` and never a symbolic log).
const HIGH4: Tag = 1 << 57;

/// The tag of byte `pos` of an element of `width` bytes (1, 2, 4 or 8). An
/// 8-byte element's value must not be a symbolic log (its flag is dropped).
pub fn enc(v: Fv, pos: usize, width: usize) -> Tag {
    let wcode = match width {
        1 => 0,
        2 => 1,
        4 => 2,
        _ => 3,
    };
    let a = if width == 8 { v.a & (LOGBIT - 1) } else { v.a };
    let high = if width == 8 && pos >= 4 { HIGH4 } else { 0 };
    FLAG | ((pos & 3) as i64) << 60 | high | wcode << 58 | (a as i64) << 29 | v.y as i64
}

/// A field tag's value, byte position and element width.
pub fn dec(t: Tag) -> Option<(Fv, usize, usize)> {
    // (a lint tag, [`lint::MARK`], is none: position 3 of a 1-byte element)
    if t <= 0 || t & FLAG == 0 || lint::is_lint(t) {
        return None;
    }
    let width = 1 << (t >> 58 & 3);
    let mut pos = (t >> 60 & 3) as usize;
    let mut a = (t >> 29 & ((1 << 29) - 1)) as u64;
    if width == 8 {
        pos |= ((t & HIGH4 != 0) as usize) << 2;
        a &= LOGBIT - 1;
    }
    let y = (t & ((1 << 29) - 1)) as u64;
    Some((Fv { a, y }, pos, width))
}

/// An element as read: public (its bits are its value), a field value, or
/// opaque (no field value can be given; why).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Elt {
    /// Untagged: the value is public.
    Pub,
    /// A field value.
    F(Fv),
    /// No consistent field value.
    Opaque(&'static str),
}

/// A float element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    /// binary32.
    F32,
    /// binary16.
    F16,
    /// bfloat16.
    Bf16,
    /// A small format (fp8, fp6, fp4 codes).
    Small(crate::machine::numbers::Small),
}

impl Ty {
    /// Bytes per element (a small format takes a byte).
    pub fn bytes(self) -> usize {
        match self {
            Ty::F32 => 4,
            Ty::F16 | Ty::Bf16 => 2,
            Ty::Small(_) => 1,
        }
    }

    /// The value of an element's bits.
    pub fn value(self, bits: u32) -> f64 {
        match self {
            Ty::F32 => f64::from(f32::from_bits(bits)),
            Ty::F16 => crate::machine::numbers::f16_value(bits & 0xFFFF),
            Ty::Bf16 => f64::from(f32::from_bits((bits & 0xFFFF) << 16)),
            Ty::Small(s) => s.value(bits & 0xFF),
        }
    }
}

/// The shadow: the field's arithmetic and the run's counters.
pub struct Shadow {
    /// The parameters.
    pub cfg: Config,
    p2n: Vec<u64>,
    p2q: Vec<u64>,
    /// Counters by name (unhandled ops, opaque operands, ties, …).
    pub stats: BTreeMap<String, u64>,
    /// Print each recomputed lane (`THIN_FF_TRACE` set): spec debugging.
    pub trace: bool,
    /// Scalar registers holding field data, per wave (workgroup serial,
    /// wave): register → its bytes' tags (scalar loads of data, lane reads).
    sregs: HashMap<(usize, usize), HashMap<u32, Lane>>,
    /// Arithmetic on symbolic logs the shadow cannot represent (counted at
    /// the next instruction's end).
    odd: std::cell::Cell<u64>,
    /// Public f32 constants recognised as exact rationals or named
    /// irrationals ([`Shadow::constant`]), by their bits.
    consts: HashMap<u32, Option<Fv>>,
    /// The target's fp8 / bf8 are FNUZ.
    pub fnuz: bool,
    /// f32 bit patterns of data declared to stand for named constants.
    pub declared: std::collections::HashSet<u32>,
    /// The precision lint instead of field values ([`lint`]).
    pub precision: bool,
    /// The lint's sites (instruction texts), by id, and their ids.
    lint_sites: Vec<String>,
    lint_ids: HashMap<String, u32>,
    /// The lint: the running instruction's text (for its atomics).
    lint_cur: String,
    /// The integers the machine holds for the field values integer ops
    /// made ([`Shadow::note_int`]; None: ambiguous).
    ints: HashMap<Fv, Option<i64>>,
}

const P2_OFF: i64 = 1200;

/// The snapshot of an instruction's sources before it runs.
pub struct Snap {
    /// EXEC before the instruction.
    pub exec: u64,
    /// Per operand, per dword: values and tags (operands read without their
    /// modifiers).
    pub ops: Vec<Vec<Src>>,
    /// The instruction's field semantics.
    pub op: ops::Op,
    /// A matrix op's form.
    pub form: Option<thin_target::MatrixForm>,
}

fn pow_mod(mut b: u64, mut e: u64, m: u64) -> u64 {
    let mut r = 1 % m;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = r * b % m;
        }
        b = b * b % m;
        e >>= 1;
    }
    r
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Shadow {
    /// A shadow over the field `cfg` (checked with [`Config::validate`]
    /// first; an invalid one is a caller's error).
    pub fn new(cfg: Config) -> Shadow {
        debug_assert!(cfg.validate().is_ok(), "{:?}", cfg.validate());
        let table = |m: u64| -> Vec<u64> {
            let inv2 = m.div_ceil(2);
            (0..2 * P2_OFF + 1)
                .map(|i| {
                    let e = i - P2_OFF;
                    if e >= 0 {
                        pow_mod(2, e as u64, m)
                    } else {
                        pow_mod(inv2, (-e) as u64, m)
                    }
                })
                .collect()
        };
        Shadow {
            p2n: table(cfg.n),
            p2q: table(cfg.q),
            cfg,
            stats: BTreeMap::new(),
            trace: std::env::var_os("THIN_FF_TRACE").is_some(),
            sregs: HashMap::new(),
            odd: std::cell::Cell::new(0),
            consts: HashMap::new(),
            fnuz: false,
            declared: std::collections::HashSet::new(),
            precision: false,
            lint_sites: vec![String::new()],
            lint_ids: HashMap::new(),
            lint_cur: String::new(),
            ints: HashMap::new(),
        }
    }

    /// Counts one event.
    pub fn count(&mut self, what: &str) {
        *self.stats.entry(what.to_owned()).or_default() += 1;
    }

    fn bot(&self) -> u64 {
        self.cfg.n
    }

    fn nf(&self) -> u64 {
        self.cfg.q
    }

    /// The value of a non-finite float.
    pub fn nonfinite(&self) -> Fv {
        Fv {
            a: self.bot(),
            y: self.nf(),
        }
    }

    /// Whether `v` is the non-finite value.
    pub fn is_nonfinite(&self, v: Fv) -> bool {
        v.y == self.nf()
    }

    /// The exact embedding of a float value.
    pub fn embed(&self, x: f64) -> Fv {
        if !x.is_finite() {
            return self.nonfinite();
        }
        if x == 0.0 {
            return Fv { a: 0, y: 0 };
        }
        let bits = x.to_bits();
        let neg = bits >> 63 == 1;
        let ex = (bits >> 52 & 0x7FF) as i64;
        let frac = bits & ((1 << 52) - 1);
        let (m, e) = if ex == 0 {
            (frac, -1074)
        } else {
            (frac | 1 << 52, ex - 1075)
        };
        let i = (e + P2_OFF) as usize;
        let a = (m % self.cfg.n) * self.p2n[i] % self.cfg.n;
        let y = (m % self.cfg.q) * self.p2q[i] % self.cfg.q;
        let v = Fv { a, y };
        if neg {
            self.neg(v)
        } else {
            v
        }
    }

    /// A public f32's field value: an exact rational `p/q` (q ≤ 64) or a
    /// named irrational times one (log2 e, its inverse, the square root of
    /// a rational), when the f32 is within an ulp of it and is not a short
    /// dyadic; else its exact embedding. The named constants are the
    /// embeddings of their f64 values (`log2e = LOG2_E`, `sqrt(p/q) =
    /// f64::sqrt(p as f64 / q as f64)`), so a spec reaches them alike.
    pub fn constant(&mut self, bits: u32) -> Fv {
        if let Some(c) = self.consts.get(&bits) {
            return c.unwrap_or_else(|| self.embed(f64::from(f32::from_bits(bits))));
        }
        let m = constant_match(f64::from(f32::from_bits(bits)));
        let v = m.and_then(|k| self.named(k));
        if m.is_some() && v.is_none() {
            // (a denominator not invertible in this field: the exact value instead)
            self.count(&format!(
                "constant: no field value for the named constant {bits:#010x}, its exact value taken"
            ));
        }
        if self.consts.len() < 4096 {
            self.consts.insert(bits, v);
        }
        v.unwrap_or_else(|| self.embed(f64::from(f32::from_bits(bits))))
    }

    /// An inverse defined in both components (none: a zero component).
    fn inv_both(&self, x: Fv) -> Option<Fv> {
        if x.a == 0 || x.a == self.bot() {
            return None;
        }
        self.inv(x)
    }

    /// The field value of a recognised constant; none when it has none in
    /// this field (a denominator that is zero in a component).
    pub fn named(&self, k: Named) -> Option<Fv> {
        let rational = |p: i64, q: i64| -> Option<Fv> {
            let v = self.embed(p.unsigned_abs() as f64);
            let v = self.mul(v, self.inv_both(self.embed(q as f64))?);
            Some(if p < 0 { self.neg(v) } else { v })
        };
        let l2e = self.embed(std::f64::consts::LOG2_E);
        Some(match k {
            Named::Rational(p, q) => rational(p, q)?,
            Named::Log2e(p, q) => self.mul(rational(p, q)?, l2e),
            Named::Ln2(p, q) => self.mul(rational(p, q)?, self.inv_both(l2e)?),
            Named::Sqrt(s, p, q) => {
                self.mul(rational(s, 1)?, self.embed((p as f64 / q as f64).sqrt()))
            }
            Named::Residual => Fv { a: 0, y: 0 },
            Named::Log2eSqrt(s, p, q) => self.mul(
                self.mul(rational(s, 1)?, self.embed((p as f64 / q as f64).sqrt())),
                l2e,
            ),
        })
    }

    /// `2^k` as a field value.
    pub fn pow2(&self, k: i64) -> Fv {
        let i = (k.clamp(-P2_OFF, P2_OFF) + P2_OFF) as usize;
        Fv {
            a: self.p2n[i],
            y: self.p2q[i],
        }
    }

    fn lift2(
        &self,
        x: Fv,
        z: Fv,
        fa: impl Fn(u64, u64, u64) -> u64,
        fy: impl Fn(u64, u64, u64) -> u64,
    ) -> Fv {
        if self.is_nonfinite(x) || self.is_nonfinite(z) {
            return self.nonfinite();
        }
        let a = if x.a == self.bot() || z.a == self.bot() {
            self.bot()
        } else {
            fa(x.a, z.a, self.cfg.n)
        };
        Fv {
            a,
            y: fy(x.y, z.y, self.cfg.q),
        }
    }

    /// An unsupported combination of symbolic logs: counted, and a
    /// random value in its place.
    fn odd(&self, x: Fv, z: Fv) -> Fv {
        self.odd.set(self.odd.get() + 1);
        self.oracle(
            0x0DD,
            Fv {
                a: x.a ^ z.y,
                y: x.y ^ z.a,
            },
        )
    }

    /// `x + z`. Symbolic logs ([`LOGBIT`]): `a0 + c·log2 X` is kept as
    /// `(c, F = g^(a0 / c)·X)`, a group under addition for one `c`.
    pub fn add(&self, x: Fv, z: Fv) -> Fv {
        if !is_log(x) && !is_log(z) {
            return self.lift2(x, z, |a, b, m| (a + b) % m, |a, b, m| (a + b) % m);
        }
        if self.is_nonfinite(x) || self.is_nonfinite(z) {
            return self.nonfinite();
        }
        let (n, q) = (self.cfg.n, self.cfg.q);
        match (is_log(x), is_log(z)) {
            (true, true) => {
                let (c1, c2) = (coef(x), coef(z));
                if c1 == c2 {
                    logv(c1, x.y * z.y % q)
                } else if c1 == (n - c2) % n {
                    match self.inv_q(z.y) {
                        Some(i) => logv(c1, x.y * i % q),
                        None => self.odd(x, z),
                    }
                } else {
                    self.odd(x, z)
                }
            }
            _ => {
                let (l, p) = if is_log(x) { (x, z) } else { (z, x) };
                if p.a == self.bot() {
                    return self.odd(x, z);
                }
                let ci = pow_mod(coef(l), n - 2, n);
                logv(coef(l), l.y * pow_mod(self.cfg.g, p.a * ci % n, q) % q)
            }
        }
    }

    /// `x - z`.
    pub fn sub(&self, x: Fv, z: Fv) -> Fv {
        if !is_log(x) && !is_log(z) {
            return self.lift2(x, z, |a, b, m| (a + m - b) % m, |a, b, m| (a + m - b) % m);
        }
        self.add(x, self.neg(z))
    }

    /// `x · z` (a symbolic log times a plain value scales its coefficient).
    pub fn mul(&self, x: Fv, z: Fv) -> Fv {
        if !is_log(x) && !is_log(z) {
            return self.lift2(x, z, |a, b, m| a * b % m, |a, b, m| a * b % m);
        }
        if self.is_nonfinite(x) || self.is_nonfinite(z) {
            return self.nonfinite();
        }
        if is_log(x) && is_log(z) {
            return self.odd(x, z);
        }
        let (l, p) = if is_log(x) { (x, z) } else { (z, x) };
        if p.a == self.bot() {
            return self.odd(x, z);
        }
        if p.a == 0 {
            return Fv { a: 0, y: 0 };
        }
        logv(coef(l) * p.a % self.cfg.n, l.y)
    }

    fn inv_q(&self, y: u64) -> Option<u64> {
        (y != 0).then(|| pow_mod(y, self.cfg.q - 2, self.cfg.q))
    }

    /// `log2(x)`: the symbolic `(1, X)` of the value component `X`.
    pub fn log2(&self, x: Fv) -> Fv {
        if self.is_nonfinite(x) || x.y == 0 {
            return self.nonfinite();
        }
        if is_log(x) {
            return self.odd(x, x);
        }
        logv(1, x.y)
    }

    /// `c + Σ x_k · y_k` over (value, public) pairs: the value and whether
    /// every term is public. Reduces every 32 terms (products < 2^58).
    pub fn dot(&self, xs: &[(Fv, bool)], ys: &[(Fv, bool)], c: (Fv, bool)) -> (Fv, bool) {
        if is_log(c.0) || xs.iter().chain(ys).any(|(v, _)| is_log(*v)) {
            let mut acc = c.0;
            let mut public = c.1;
            for ((x, xp), (y, yp)) in xs.iter().zip(ys) {
                public &= *xp && *yp;
                acc = self.add(acc, self.mul(*x, *y));
            }
            return (acc, public);
        }
        let (n, q) = (self.cfg.n, self.cfg.q);
        let mut public = c.1;
        let mut bot = c.0.a == self.bot();
        let mut nf = self.is_nonfinite(c.0);
        let (mut sa, mut sy) = (if bot { 0 } else { c.0.a }, c.0.y % q);
        let (mut ta, mut ty) = (0u64, 0u64);
        for (i, ((x, xp), (y, yp))) in xs.iter().zip(ys).enumerate() {
            public &= *xp && *yp;
            if self.is_nonfinite(*x) || self.is_nonfinite(*y) {
                nf = true;
                continue;
            }
            if x.a == self.bot() || y.a == self.bot() {
                bot = true;
            } else {
                ta += x.a * y.a;
            }
            ty += x.y * y.y;
            if i % 32 == 31 {
                sa = (sa + ta % n) % n;
                sy = (sy + ty % q) % q;
                ta = 0;
                ty = 0;
            }
        }
        sa = (sa + ta % n) % n;
        sy = (sy + ty % q) % q;
        if nf {
            return (self.nonfinite(), public);
        }
        (
            Fv {
                a: if bot { self.bot() } else { sa },
                y: sy,
            },
            public,
        )
    }

    /// `-x`.
    pub fn neg(&self, x: Fv) -> Fv {
        if is_log(x) {
            return logv((self.cfg.n - coef(x)) % self.cfg.n, x.y);
        }
        self.sub(Fv { a: 0, y: 0 }, x)
    }

    /// `1 / x`, none when the value component is 0.
    pub fn inv(&self, x: Fv) -> Option<Fv> {
        if self.is_nonfinite(x) || x.y == 0 || is_log(x) {
            return None;
        }
        let a = if x.a == self.bot() || x.a == 0 {
            self.bot()
        } else {
            pow_mod(x.a, self.cfg.n - 2, self.cfg.n)
        };
        Some(Fv {
            a,
            y: pow_mod(x.y, self.cfg.q - 2, self.cfg.q),
        })
    }

    /// `exp2(x)`: `(⊥, g^a)`; none when `x` has no exponent component.
    pub fn exp2(&self, x: Fv) -> Option<Fv> {
        if is_log(x) {
            let c = coef(x);
            return if c == 1 {
                Some(Fv {
                    a: self.bot(),
                    y: x.y,
                })
            } else if c == self.cfg.n - 1 {
                self.inv_q(x.y).map(|y| Fv { a: self.bot(), y })
            } else {
                None
            };
        }
        if x.a == self.bot() {
            return None;
        }
        Some(Fv {
            a: self.bot(),
            y: pow_mod(self.cfg.g, x.a, self.cfg.q),
        })
    }

    /// A random oracle: a consistent random value keyed by `what` and `x`.
    pub fn oracle(&self, what: u64, x: Fv) -> Fv {
        let h = mix(self.cfg.seed ^ mix(what ^ mix(x.a << 32 ^ x.y)));
        Fv {
            a: (h >> 32) % self.cfg.n,
            y: (h & 0xFFFF_FFFF) % self.cfg.q,
        }
    }

    /// The element of `wd` bytes at byte `b0` of one lane's dword (tags
    /// `t`, bits `bits`).
    ///
    /// Accepted: untagged (public); the field value of an element whose top
    /// `k` bytes it holds in place (`k` = its width: the element itself;
    /// fewer: a truncation such as the high half of an f32 read as a bf16),
    /// the bytes below untagged and zero (a widening such as a bf16 shifted
    /// into an f32's high half). Anything else is opaque.
    pub fn read_elt(t: &Lane, bits: u32, b0: usize, wd: usize) -> Elt {
        let ts = &t[b0..b0 + wd];
        if ts.iter().all(|&x| x == 0) {
            return Elt::Pub;
        }
        let Some((v, p, width)) = dec(ts[wd - 1]) else {
            return Elt::Opaque(if ts[wd - 1] > 0 {
                "undeclared input"
            } else {
                "mixed bytes"
            });
        };
        if p + 1 != width {
            return Elt::Opaque("not the element's top byte");
        }
        let mut k = 1;
        while k < wd {
            match dec(ts[wd - 1 - k]) {
                Some((u, q, w2)) if u == v && w2 == width && q + k + 1 == width => k += 1,
                _ => break,
            }
        }
        for (i, t) in ts.iter().enumerate().take(wd - k) {
            let byte = (bits >> (8 * (b0 + i))) & 0xFF;
            if *t != 0 || byte != 0 {
                return Elt::Opaque("mixed bytes");
            }
        }
        Elt::F(v)
    }

    /// Notes the integer the machine holds for a field value an integer
    /// op made (a float-to-int, an integer matrix op): integer readers
    /// trust that field value only where they read that integer. Two
    /// integers for one field value make it ambiguous (trusted nowhere).
    pub fn note_int(&mut self, v: Fv, n: i64) {
        let e = self.ints.entry(v).or_insert(Some(n));
        if *e != Some(n) {
            *e = None;
        }
    }

    /// An integer element of `wd` bytes at byte `b0`, read `signed` or not:
    /// untagged, public (the embedding of the integer read). Tagged, its
    /// field value only where it is that of the integer read:
    ///
    /// - a whole 4-byte element whose field value an integer op made
    ///   ([`Shadow::note_int`]) with this very integer (not, say, a
    ///   negative integer read unsigned, or a float constant's bits);
    /// - a byte: a declared one-byte input element (its declared value), or
    ///   the low byte of such an integer that the byte, read `signed` or
    ///   not, still holds (the integer fits: packed int8 data).
    ///
    /// Anything else is counted and gets an oracle value: a comparison of
    /// what it reaches is inconclusive.
    pub fn int_value(
        &mut self,
        t: &Lane,
        bits: u32,
        b0: usize,
        wd: usize,
        signed: bool,
    ) -> (Fv, bool) {
        let ts = &t[b0..b0 + wd];
        let raw = if wd == 4 {
            bits
        } else {
            (bits >> (8 * b0)) & ((1 << (8 * wd)) - 1)
        };
        let n = if signed {
            let sh = 32 - 8 * wd as u32;
            i64::from(((raw << sh) as i32) >> sh)
        } else {
            i64::from(raw)
        };
        if ts.iter().all(|&x| x == 0) {
            return (self.embed(n as f64), true);
        }
        let made = |sh: &Shadow, v: Fv| sh.ints.get(&v).copied().flatten();
        let why = match dec(ts[0]) {
            Some((v, 0, 1)) if wd == 1 && !is_log(v) => return (v, false),
            Some((v, 0, 4)) if !is_log(v) => {
                let whole = (1..wd).all(|i| dec(ts[i]) == Some((v, i, 4)));
                match made(self, v) {
                    _ if !whole => "an integer that is no whole element",
                    Some(m) if m == n => return (v, false),
                    Some(_) if wd == 4 => "an integer read as another (signedness)",
                    Some(_) => {
                        "an integer packed to bytes it does not fit (or read with other signedness)"
                    }
                    None => "an integer no integer op made",
                }
            }
            _ => "an integer that is no element's low byte",
        };
        self.count(&format!("opaque operand: {why}"));
        let key = ts.iter().fold(u64::from(bits), |h, &x| mix(h ^ x as u64));
        (
            self.oracle(
                0xBAD,
                Fv {
                    a: key,
                    y: key >> 32,
                },
            ),
            false,
        )
    }

    /// An element's field value (public: its embedding, or for a literal
    /// operand `lit` the named constant it matches) and whether it is
    /// public; an opaque element is counted and gets an oracle value keyed
    /// by its tags.
    pub fn value_of(&mut self, t: &Lane, bits: u32, b0: usize, ty: Ty, lit: bool) -> (Fv, bool) {
        let wd = ty.bytes();
        let lit = lit || (ty == Ty::F32 && !self.declared.is_empty() && self.declare(t, bits));
        match Shadow::read_elt(t, bits, b0, wd) {
            Elt::Pub => {
                let raw = if wd == 4 {
                    bits
                } else {
                    (bits >> (8 * b0)) & ((1 << (8 * wd)) - 1)
                };
                // a literal of the instruction may stand for a named
                // constant; data (loaded, computed) is its exact value
                let v = if ty == Ty::F32 && lit {
                    self.constant(raw)
                } else {
                    self.embed(ty.value(raw))
                };
                (v, true)
            }
            Elt::F(v) => (v, false),
            Elt::Opaque(why) => {
                self.count(&format!("opaque operand: {why}"));
                let key = t.iter().fold(u64::from(bits), |h, &x| mix(h ^ x as u64));
                (
                    self.oracle(
                        0xBAD,
                        Fv {
                            a: key,
                            y: key >> 32,
                        },
                    ),
                    false,
                )
            }
        }
    }

    /// Before an instruction: a snapshot of its sources when the shadow
    /// recomputes its result; for an instruction it does not model, a count
    /// when a field value enters it in a way data movement does not explain.
    pub fn before(
        &mut self,
        w: &Wave,
        ins: &Ins,
        facts: &crate::machine::facts::Facts,
        mem: &crate::machine::memory::Memory,
    ) -> Option<Snap> {
        let canon = ins.canon.trim_end_matches(".e64").trim_end_matches(".e32");
        let key = (w.wg, w.wid);
        self.fnuz = facts.fnuz_fp8;
        if self.precision {
            self.lint_cur.clear();
            self.lint_cur.push_str(&lint::where_(ins));
        }
        if canon.starts_with("s.")
            || canon.starts_with("v.readlane")
            || canon.starts_with("v.readfirstlane")
        {
            self.scalar(w, ins, canon, mem);
            return None;
        }
        if canon.starts_with("v.cmp")
            || canon.contains(".co.")
            || canon.starts_with("v.div.scale")
            || canon.starts_with("v.mad.u64")
            || canon.starts_with("v.mad.i64")
        {
            // the scalar destination: a compare's mask (operand 0; a v_cmpx
            // writes EXEC only), the others' carry or VCC (operand 1)
            let dest = if canon.starts_with("v.cmpx") {
                None
            } else if canon.starts_with("v.cmp") {
                ins.operands.first()
            } else {
                ins.operands.get(1)
            };
            if let (Some(m), Some(Base::Reg(f, r, n))) =
                (self.sregs.get_mut(&key), dest.map(|o| &o.base))
            {
                if f == "s" {
                    (*r..*r + *n).for_each(|i| {
                        m.remove(&i);
                    });
                }
            }
        }
        let sreg_src = self.sregs.get(&key).is_some_and(|m| !m.is_empty());
        if canon == "v.mov.b32" && sreg_src {
            if let Some(Base::Reg(f, r, _)) = ins.operands.get(1).map(|o| &o.base) {
                if let Some(t) = self
                    .sregs
                    .get(&key)
                    .and_then(|m| m.get(r))
                    .filter(|_| f == "s")
                {
                    let mut src = Src::splat(0);
                    src.t = vec![*t; MAX_W];
                    src.tagged = true;
                    return Some(Snap {
                        exec: w.exec,
                        ops: vec![vec![], vec![src]],
                        op: ops::Op::MovS,
                        form: None,
                    });
                }
            }
        }
        // a literal that stands for a named constant: its register carries it
        if canon == "v.mov.b32" {
            if let Some(Base::Literal(bits, _)) = ins.operands.get(1).map(|o| &o.base) {
                let t = if self.precision {
                    Some(self.lint_literal(*bits, ins))
                } else {
                    self.literal_tags(*bits)
                };
                if let Some(t) = t {
                    let mut src = Src::splat(*bits);
                    src.t = vec![t; MAX_W];
                    src.tagged = true;
                    return Some(Snap {
                        exec: w.exec,
                        ops: vec![vec![], vec![src]],
                        op: ops::Op::MovS,
                        form: None,
                    });
                }
            }
        }
        let op = match ops::classify(canon, ins) {
            Some(op) => op,
            None if canon.starts_with("v.") && !ops::moves(canon) && field_in(w, ins) => {
                ops::Op::Publicize
            }
            None => return None,
        };
        // (a DPP form may read inactive lanes, fi:1: not skipped)
        if matches!(
            op,
            ops::Op::Bits(_)
                | ops::Op::ISel { .. }
                | ops::Op::BiasAdd
                | ops::Op::Shift
                | ops::Op::Sdwa
        ) && !canon.ends_with(".dpp")
            && !field_in(w, ins)
        {
            return None;
        }
        let mut srcs = Vec::with_capacity(ins.operands.len());
        for (k, o) in ins.operands.iter().enumerate() {
            let n = match &o.base {
                Base::Reg(f, _, n) if f == "v" || f == "a" => (*n).clamp(1, 16),
                Base::Reg(f, _, n) if f == "s" || f == "vcc" || f == "exec" => (*n).clamp(1, 2),
                _ => 1,
            };
            let plain = Operand {
                base: o.base.clone(),
                neg: false,
                abs: false,
            };
            let mut dws = Vec::with_capacity(n as usize);
            for d in 0..n {
                match w.vread(&plain, d) {
                    Ok(mut s) => {
                        if let (true, Base::Reg(f, r, _)) = (sreg_src, &o.base) {
                            if let Some(t) = self
                                .sregs
                                .get(&key)
                                .and_then(|m| m.get(&(r + d)))
                                .filter(|_| f == "s")
                            {
                                s.t = vec![*t; MAX_W];
                                s.tagged = true;
                            }
                        }
                        dws.push(s)
                    }
                    Err(_) if k == 0 => break,
                    Err(_) => dws.push(Src::splat(0)),
                }
            }
            srcs.push(dws);
        }
        let form = ins
            .matrix
            .as_ref()
            .and_then(|m| facts.matrix_form(m).cloned());
        Some(Snap {
            exec: w.exec,
            ops: srcs,
            op,
            form,
        })
    }

    /// Whether an untagged f32 is declared data standing for a named
    /// constant (counted).
    pub(super) fn declare(&mut self, t: &Lane, bits: u32) -> bool {
        if t.iter().any(|x| *x != 0) || !self.declared.contains(&bits) {
            return false;
        }
        self.count(&format!("constant: declared data {bits:#010x}"));
        true
    }

    /// The tags a register gets from a literal that stands for a named
    /// constant (none: its exact value is its value, untagged).
    fn literal_tags(&mut self, bits: u32) -> Option<Lane> {
        let x = f64::from(f32::from_bits(bits));
        constant_match(x)?;
        let v = self.constant(bits);
        (v != self.embed(x)).then(|| std::array::from_fn(|i| enc(v, i, 4)))
    }

    /// After the instruction: the destination's field tags.
    pub fn after(&mut self, w: &mut Wave, ins: &Ins, snap: Snap) -> Result<(), EmuError> {
        if self.precision {
            return self.lint_after(w, ins, &snap);
        }
        let r = ops::apply(self, w, ins, snap);
        let odd = self.odd.replace(0);
        if odd > 0 {
            *self
                .stats
                .entry("symbolic log: an unsupported combination".into())
                .or_default() += odd;
        }
        r
    }
}

impl Shadow {
    /// A scalar instruction's effect on the scalar-register shadow: loads
    /// of data and lane reads give their destinations the data's tags,
    /// `s_mov` copies them, any other write clears them.
    fn scalar(&mut self, w: &Wave, ins: &Ins, canon: &str, mem: &crate::machine::memory::Memory) {
        let key = (w.wg, w.wid);
        let Some(Base::Reg(df, dr, dn)) = ins.operands.first().map(|o| &o.base) else {
            return;
        };
        if df != "s" {
            return;
        }
        let (dr, dn) = (*dr, *dn);
        let mut new: Vec<(u32, Lane)> = Vec::new();
        let load = canon.starts_with("s.load.") || canon.starts_with("s.buffer.load.");
        if load {
            let ops = &ins.operands;
            let off = match ops.get(2) {
                Some(o) => w.sread(o).unwrap_or(0) as u32 as i32 as i64,
                None => 0,
            } + crate::machine::alu::int_field(ins, "offset", 0) as i64;
            let base = if canon.starts_with("s.buffer") {
                let Some(Base::Reg(f, r, _)) = ops.get(1).map(|o| &o.base) else {
                    return;
                };
                let rd = |k: u32| {
                    w.sread(&Operand {
                        base: Base::Reg(f.clone(), r + k, 1),
                        neg: false,
                        abs: false,
                    })
                    .unwrap_or(0)
                };
                rd(0) | (rd(1) & 0xFFFF) << 32
            } else {
                ops.get(1).and_then(|o| w.sread64(o).ok()).unwrap_or(0)
            };
            let a = base.wrapping_add(off as u64);
            if let Some((b, boff)) = mem.resolve(a) {
                let buf = &mem.bufs[b];
                for d in 0..dn {
                    let t: Lane =
                        std::array::from_fn(|k| buf.tags.get(boff + 4 * u64::from(d) + k as u64));
                    if t.iter().any(|x| shadowed(*x)) {
                        new.push((dr + d, t));
                    }
                }
            }
        } else if canon.starts_with("v.readlane") || canon.starts_with("v.readfirstlane") {
            if let Some(o) = ins.operands.get(1) {
                if let Ok(s) = w.vread(o, 0) {
                    let lane = if canon.starts_with("v.readfirstlane") {
                        if w.exec == 0 {
                            0
                        } else {
                            w.exec.trailing_zeros() as usize
                        }
                    } else {
                        ins.operands
                            .get(2)
                            .and_then(|o| w.sread(o).ok())
                            .map_or(0, |v| v as usize % w.w)
                    };
                    let t = s.tag(lane);
                    if t.iter().any(|x| shadowed(*x)) {
                        new.push((dr, t));
                    }
                }
            }
        } else if canon == "s.mov.b32" || canon == "s.mov.b64" {
            match ins.operands.get(1).map(|o| &o.base) {
                Some(Base::Reg(f, r, _)) if f == "s" => {
                    if let Some(m) = self.sregs.get(&key) {
                        for d in 0..dn {
                            if let Some(t) = m.get(&(r + d)) {
                                new.push((dr + d, *t));
                            }
                        }
                    }
                }
                Some(Base::Literal(bits, _)) if canon == "s.mov.b32" => {
                    let t = if self.precision {
                        Some(self.lint_literal(*bits, ins))
                    } else {
                        self.literal_tags(*bits)
                    };
                    if let Some(t) = t {
                        new.push((dr, t));
                    }
                }
                _ => {}
            }
        }
        let m = self.sregs.entry(key).or_default();
        for d in 0..dn {
            m.remove(&(dr + d));
        }
        for (r, t) in new {
            m.insert(r, t);
        }
    }
}

/// Whether a field tag enters any vector source of `ins` (EXEC lanes).
fn field_in(w: &Wave, ins: &Ins) -> bool {
    for o in ins.operands.iter().skip(1) {
        if let Base::Reg(f, _, n) = &o.base {
            if f == "v" || f == "a" || f == "vh" {
                for d in 0..(*n).clamp(1, 16) {
                    let Ok(s) = w.vread(o, d) else { break };
                    if !s.tagged {
                        continue;
                    }
                    for l in 0..w.w.min(MAX_W) {
                        if w.exec >> l & 1 != 0 && s.tag(l).iter().any(|t| shadowed(*t)) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// A recognised constant ([`Shadow::constant`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Named {
    /// `p / q`.
    Rational(i64, i64),
    /// `(p / q)·log2 e`.
    Log2e(i64, i64),
    /// `(p / q) / log2 e` (`·ln 2`).
    Ln2(i64, i64),
    /// `s·sqrt(p / q)`, s = ±1.
    Sqrt(i64, i64, i64),
    /// `s·sqrt(p / q)·log2 e`.
    Log2eSqrt(i64, i64, i64),
    /// The low part of a constant split in two f32s (`log2 e` or `ln 2`
    /// minus its f32 rounding, either sign): zero, so `x·hi + x·lo` is
    /// the named constant's product.
    Residual,
}

fn small_rational(x: f64, qmax: i64, pmax: i64, tol: f64) -> Option<(i64, i64)> {
    for q in 1..=qmax {
        let p = (x * q as f64).round();
        if p.abs() > pmax as f64 || p == 0.0 {
            continue;
        }
        if (p / q as f64 - x).abs() <= tol * x.abs() {
            return Some((p as i64, q));
        }
    }
    None
}

/// `x = p / q` for a square root's argument: `1 / d` or `d` (d ≤ 4096: a
/// head dimension's scale), or p and q both at most 64. Wider would take
/// a random value for a constant one time in a few.
fn sqrt_rational(x: f64, tol: f64) -> Option<(i64, i64)> {
    let d = (1.0 / x).round();
    if (2.0..=4096.0).contains(&d) && (1.0 / d - x).abs() <= tol * x {
        return Some((1, d as i64));
    }
    let d = x.round();
    if (2.0..=4096.0).contains(&d) && (d - x).abs() <= tol * x {
        return Some((d as i64, 1));
    }
    small_rational(x, 64, 64, tol)
}

/// The constant an f32 value stands for, if it is one ([`Shadow::constant`]).
pub fn constant_match(x: f64) -> Option<Named> {
    if !x.is_finite() || x == 0.0 {
        return None;
    }
    // a short dyadic (12 significant bits or fewer) is itself
    let m = (x.abs() / 2f64.powi(x.abs().log2().floor() as i32)) * 2048.0;
    if m == m.round() {
        return None;
    }
    let tol = 2f64.powi(-23);
    if let Some((p, q)) = small_rational(x, 64, 1 << 20, tol) {
        return Some(Named::Rational(p, q));
    }
    // ±1 / (q·2^k) with q odd and small: 1/N for N = 3·2^11, say
    for q in (3..64).step_by(2) {
        let m = (x * f64::from(q)).abs();
        let k = -m.log2().round();
        if (1.0..=56.0).contains(&k) && (m * 2f64.powi(k as i32) - 1.0).abs() <= tol {
            let s = if x < 0.0 { -1 } else { 1 };
            return Some(Named::Rational(s, i64::from(q) << k as i64));
        }
    }
    let l = std::f64::consts::LOG2_E;
    if let Some((p, q)) = small_rational(x / l, 16, 4096, tol) {
        return Some(Named::Log2e(p, q));
    }
    if let Some((p, q)) = small_rational(x * l, 16, 4096, tol) {
        return Some(Named::Ln2(p, q));
    }
    let s = if x < 0.0 { -1 } else { 1 };
    if let Some((p, q)) = sqrt_rational(x * x, 2.0 * tol) {
        return Some(Named::Sqrt(s, p, q));
    }
    if let Some((p, q)) = sqrt_rational((x / l) * (x / l), 2.0 * tol) {
        return Some(Named::Log2eSqrt(s, p, q));
    }
    for c in [l, 1.0 / l] {
        let r = c - f64::from(c as f32);
        if (x.abs() - r.abs()).abs() <= 2f64.powi(-20) * r.abs() {
            return Some(Named::Residual);
        }
    }
    None
}

impl Shadow {
    /// An atomic read-modify-write of one memory word: `op` the atomic's
    /// operation (`add.f32`, `pk.add.bf16`, `pk.add.f16`, `max.f32`,
    /// `min.f32`, `swap`, `cmpswap`, or an integer operation), `old` and
    /// `src` the memory's and the data's bytes with their tags, `new` the
    /// bytes the machine stores. Returns the stored bytes' tags, or none
    /// when the machine's own tag rule stands (both operands public, or an
    /// operation on public integers).
    ///
    /// The machine calls it from its global and LDS atomic paths when the
    /// shadow is on (one test of an `Option` when it is off).
    pub fn atomic(
        &mut self,
        op: &str,
        old: (&[u8], &[Tag]),
        src: (&[u8], &[Tag]),
        new: &[u8],
    ) -> Option<Vec<Tag>> {
        if self.precision {
            return self.lint_atomic(op, old, src, new);
        }
        let n = new.len().min(old.0.len()).min(src.0.len());
        let any = |t: &[Tag]| t.iter().any(|x| dec(*x).is_some());
        let word = |b: &[u8], k: usize| -> u32 {
            let mut w = [0u8; 4];
            w[..(b.len() - k).min(4)].copy_from_slice(&b[k..k + (b.len() - k).min(4)]);
            u32::from_le_bytes(w)
        };
        let lane = |t: &[Tag], k: usize| -> Lane {
            std::array::from_fn(|i| t.get(k + i).copied().unwrap_or(0))
        };
        let mut out: Vec<Tag> = old.1[..n].to_vec();
        // the operation: its kind (the packed forms' "pk." prefix aside) and type
        let base = op.strip_prefix("pk.").unwrap_or(op);
        let kind = base.split('.').next().unwrap_or("");
        let float = matches!(
            op,
            "add.f32" | "max.f32" | "min.f32" | "pk.add.bf16" | "pk.add.f16"
        );
        match kind {
            "swap" => out.copy_from_slice(&src.1[..n]),
            "cmpswap" => {
                // the machine says whether it wrote (`cmpswap.ok` / `.fail`); bare,
                // equal bytes cannot tell a failure from a replacement by equal bits
                match op {
                    "cmpswap.ok" => out.copy_from_slice(&src.1[..n]),
                    "cmpswap.fail" => {}
                    _ if new[..n] != src.0[..n] => {}
                    _ => {
                        if old.0[..n] == new[..n] && old.1[..n] != src.1[..n] {
                            self.count("compare-and-swap: written or not, unknown");
                        }
                        out.copy_from_slice(&src.1[..n]);
                    }
                }
            }
            _ if float => {
                if !any(old.1) && !any(src.1) {
                    return None;
                }
                for k in (0..n).step_by(4) {
                    let (ow, sw, nw) = (word(old.0, k), word(src.0, k), word(new, k));
                    let (ot, st) = (lane(old.1, k), lane(src.1, k));
                    let elems: &[(usize, Ty)] = match op {
                        "pk.add.bf16" => &[(0, Ty::Bf16), (2, Ty::Bf16)],
                        "pk.add.f16" => &[(0, Ty::F16), (2, Ty::F16)],
                        _ => &[(0, Ty::F32)],
                    };
                    for &(b0, ty) in elems {
                        let (x, xp) = self.value_of(&ot, ow, b0, ty, false);
                        let (y, yp) = self.value_of(&st, sw, b0, ty, false);
                        let wd = ty.bytes();
                        let r = if kind == "max" || kind == "min" {
                            // select-follows: the operand whose bits were stored
                            if nw == sw {
                                (y, yp)
                            } else {
                                (x, xp)
                            }
                        } else {
                            (self.add(x, y), xp && yp)
                        };
                        for i in 0..wd {
                            if k + b0 + i < n {
                                out[k + b0 + i] = if r.1 { 0 } else { enc(r.0, i, wd) };
                            }
                        }
                    }
                }
            }
            _ => {
                // integer atomics on field data: the result is public
                if !any(old.1) && !any(src.1) {
                    return None;
                }
                self.count(&format!("publicized: atomic {op}"));
                out.iter_mut().for_each(|t| *t = 0);
            }
        }
        Some(out)
    }
}

impl crate::machine::AtomicHook for Shadow {
    fn atomic(
        &mut self,
        op: &str,
        old: (&[u8], &[Tag]),
        src: (&[u8], &[Tag]),
        new: &[u8],
    ) -> Option<Vec<Tag>> {
        Shadow::atomic(self, op, old, src, new)
    }

    fn in_order(&self) -> bool {
        true
    }
}

/// Before a run with the shadow on, for a buffer the caller keeps: its
/// tags of the other mode are refused (a field value read as lint state, or
/// the reverse, would be silently wrong), and lint tags left by an earlier
/// precision launch lose their site (the site table is the launch's own:
/// site 0).
pub fn check_buffer(b: &mut crate::machine::memory::Buffer, precision: bool) -> Result<(), String> {
    {
        let mut other = 0u64;
        b.tags.map_stored(|t| {
            if *t <= 0 || *t & FLAG == 0 {
                return;
            }
            if lint::is_lint(*t) {
                if precision {
                    *t &= !lint::SITE;
                } else {
                    other += 1;
                }
            } else if precision {
                other += 1;
            }
        });
        if other > 0 {
            let (has, mode) = if precision {
                ("fingerprint", "precision")
            } else {
                ("precision-lint", "fingerprint")
            };
            return Err(format!(
                "buffer {:?} holds {other} {has} tags (from an earlier launch or given): a {mode} launch refuses them; give the buffer's tags",
                b.name
            ));
        }
    }
    Ok(())
}

/// Whether a tag is the shadow's: a field value or a lint tag.
fn shadowed(t: Tag) -> bool {
    dec(t).is_some() || lint::is_lint(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_atomic_add_adds_field_values() {
        let mut sh = Shadow::new(Config::default());
        let (x, y) = (Fv { a: 5, y: 7 }, Fv { a: 11, y: 13 });
        let tx: Vec<Tag> = (0..4).map(|i| enc(x, i, 4)).collect();
        let ty: Vec<Tag> = (0..4).map(|i| enc(y, i, 4)).collect();
        let (ob, sb) = (1.5f32.to_le_bytes(), 2.0f32.to_le_bytes());
        let t = sh
            .atomic("add.f32", (&ob, &tx), (&sb, &ty), &3.5f32.to_le_bytes())
            .expect("field");
        assert_eq!(dec(t[0]).map(|d| d.0), Some(Fv { a: 16, y: 20 }));
        // public memory plus a field value: the sum's field value
        let t = sh
            .atomic("add.f32", (&ob, &[0; 4]), (&sb, &ty), &3.5f32.to_le_bytes())
            .expect("field");
        assert_eq!(dec(t[0]).map(|d| d.0), Some(sh.add(sh.embed(1.5), y)));
        // all public: the machine's rule stands
        assert!(sh
            .atomic("add.f32", (&ob, &[0; 4]), (&sb, &[0; 4]), &[0; 4])
            .is_none());
    }

    #[test]
    fn symbolic_logs_cancel_through_exp2() {
        let sh = Shadow::new(Config::default());
        let x = Fv {
            a: sh.bot(),
            y: 12345,
        };
        let m = Fv { a: 777, y: 1 };
        // exp2((m + log2 x) - m) = x
        let own = sh.add(m, sh.log2(x));
        let d = sh.sub(own, m);
        assert_eq!(sh.exp2(d).map(|v| v.y), Some(12345));
        // (lse_1 - lse_2) through exp2: x1 / x2 times g^(m1 - m2)
        let x2 = Fv {
            a: sh.bot(),
            y: 999,
        };
        let m2 = Fv { a: 3, y: 1 };
        let r = sh.exp2(sh.sub(own, sh.add(m2, sh.log2(x2)))).map(|v| v.y);
        let want = sh.mul(
            sh.mul(
                Fv { a: 0, y: 12345 },
                sh.inv(Fv { a: 0, y: 999 })
                    .map(|v| Fv { a: 0, y: v.y })
                    .unwrap(),
            ),
            sh.exp2(sh.sub(m, m2)).unwrap(),
        );
        assert_eq!(r, Some(want.y));
    }

    #[test]
    fn constants_are_recognised() {
        assert_eq!(
            constant_match(f64::from(1.0f32 / 14.0)),
            Some(Named::Rational(1, 14))
        );
        assert_eq!(
            constant_match(f64::from((std::f64::consts::LOG2_E / 8.0) as f32)),
            Some(Named::Log2e(1, 8))
        );
        assert_eq!(constant_match(0.5), None);
        assert_eq!(constant_match(f64::from(1e-5f32)), None);
    }
}

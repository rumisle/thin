//! The precision lint (`field` mode `precision`): instead of field values,
//! the byte tags carry where a value lost precision, and the shadow reports
//! places worth investigating. It is structural: a finding is no proof of a
//! numerical problem, and no finding is no proof of its absence.
//!
//! **What it counts** (in the shadow's `stats`, naming instructions by their
//! text, the source line when known):
//!
//! - a value narrowed to a 16- or 8-bit format (a conversion; the bit-level
//!   bf16 rounding, an integer add of 0x7fff or 0x8000 to an f32's bits; a
//!   shift right by 16 or a mask keeping the high half of a tracked f32; a
//!   byte move that keeps part of an f32, named by the instruction that
//!   reads it) that an arithmetic operation reads, as an operand or an
//!   accumulator;
//! - 16-bit arithmetic (its result is a narrowed value too);
//! - an f32 literal (or a register loaded with one) read as an f32 that
//!   looks like a named constant (a small rational, a multiple of `log2 e` or
//!   `ln 2`, a square root) but is not its nearest f32: a guess about intent.
//!
//! A narrowed value read in a narrow format by a matrix unit (A, B of a
//! 16- or 8-bit form), a dot2 (its products) or a mixed FMA (an f16 source
//! of the product) is the instruction's own input format: counted apart.
//!
//! **Tags.** A lint tag is a positive tag with the field flag
//! ([`super::FLAG`]) and the byte-position / width combination no field
//! tag has (position 3 of a 1-byte element, [`MARK`]); bits say the value is
//! narrowed (`N`), was computed from a narrowed value that arithmetic read
//! (`T`, "influenced"), from a sanctioned one (`S`), is an f32 arithmetic
//! result (`A`, each byte's position kept, so a byte move that keeps only
//! part of it shows), or a literal (`L`); the low 32 bits name one
//! representative site (an index into this launch's site table; 0: none).
//! Results are written only to the bytes and lanes the instruction writes.

use super::ops::{half_b0, opsel, MixOut, Op, Pk};
use super::{Shadow, Snap, Ty, FLAG};
use crate::machine::alu::{dpp_source, dpp_writes, list_at};
use crate::machine::wave::{Wave, MAX_W};
use crate::tags::{Lane, Tag};
use crate::{Base, EmuError, Ins, Operand};
use thin_target::Elem;

/// The lint's mark: bits 58-61 (a field tag's width code and byte
/// position) as position 3 of a 1-byte element, which no field tag is.
pub const MARK: Tag = 0b1100 << 58;
const MARK_BITS: Tag = 0b1111 << 58;
/// Narrowed to a 16- or 8-bit format.
pub const N: Tag = 1 << 56;
/// Computed from a narrowed value (influenced).
pub const T: Tag = 1 << 55;
/// Computed from a sanctioned narrowing (a matrix, dot2 or mix input).
pub const S: Tag = 1 << 54;
/// An f32 arithmetic result (bits 48-49: the byte's position).
pub const A: Tag = 1 << 53;
/// A literal (the site holds its bits).
pub const L: Tag = 1 << 52;
/// The site id.
pub const SITE: Tag = (1 << 32) - 1;

/// Whether a tag is a lint tag.
pub fn is_lint(t: Tag) -> bool {
    t > 0 && t & FLAG != 0 && t & MARK_BITS == MARK
}

/// One read slice's state.
#[derive(Clone, Copy, Default, Debug)]
struct St {
    /// Narrowed: its site.
    n: Option<u32>,
    /// Influenced: the narrowing's site.
    t: Option<u32>,
    s: bool,
    /// A whole f32 arithmetic result, in place.
    a: bool,
    /// Part of an f32 result (its high half read as a 16-bit value, say):
    /// a truncation.
    trunc: bool,
    /// A literal: its site.
    lit: Option<u32>,
}

impl St {
    /// The state of bytes `b0 .. b0 + wd` of a dword.
    fn of(l: &Lane, b0: usize, wd: usize) -> St {
        let mut s = St::default();
        let (mut inplace, mut acount) = (0, 0);
        for (i, t) in l.iter().enumerate().skip(b0).take(wd) {
            if !is_lint(*t) {
                continue;
            }
            let site = (t & SITE) as u32;
            if t & N != 0 {
                s.n = s.n.or(Some(site));
            }
            if t & T != 0 {
                s.t = s.t.or(Some(site));
            }
            s.s |= t & S != 0;
            if t & L != 0 {
                s.lit = Some(site);
            }
            if t & A != 0 {
                acount += 1;
                if ((t >> 48) & 3) as usize == i {
                    inplace += 1;
                }
            }
        }
        s.a = wd == 4 && inplace == 4;
        s.trunc = acount > 0 && !s.a && s.n.is_none();
        s
    }

    fn narrowed(&self) -> bool {
        self.n.is_some() || self.trunc
    }

    fn union(self, o: St) -> St {
        St {
            n: self.n.or(o.n),
            t: self.t.or(o.t),
            s: self.s || o.s,
            a: self.a && o.a,
            trunc: self.trunc || o.trunc,
            lit: self.lit.or(o.lit),
        }
    }
}

/// The influence bits a result inherits.
fn inh(t: bool, s: bool) -> Tag {
    (if t { T } else { 0 }) | (if s { S } else { 0 })
}

fn tags(bits: Tag, site: u32) -> Lane {
    let t = FLAG | MARK | bits | Tag::from(site);
    if bits & A != 0 {
        std::array::from_fn(|i| t | (i as Tag) << 48)
    } else {
        [t; 4]
    }
}

/// How an instruction reads an operand slice.
#[derive(Clone, Copy, PartialEq, Debug)]
enum R {
    /// As an arithmetic operand or accumulator.
    Arith,
    /// In a narrow input format (a matrix A/B, a dot2's products, a mixed
    /// FMA's f16 product source).
    Sanct,
    /// Moved, selected or converted.
    Carry,
}

/// One read: operand `k`'s dword `d`, bytes `b0 .. b0 + wd`.
#[derive(Clone, Copy, Debug)]
struct Rd {
    k: usize,
    d: u32,
    b0: usize,
    wd: usize,
    r: R,
    /// Read as an f32 (a literal there is checked).
    f32: bool,
}

/// One write: the destination's dword `d`, bytes `b0 .. b0 + wd`.
#[derive(Clone, Copy, Debug)]
struct Wr {
    d: u32,
    b0: usize,
    wd: usize,
}

/// What the result is.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Narrow,
    Arith { wide: bool },
    Carry,
    Clear,
}

/// A finding of one instruction, counted per lane.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Find {
    /// A narrowed value (its site) read by arithmetic.
    Reenter(u32),
    /// A narrowed value read in its own narrow format.
    Sanctioned(u32),
    /// 16-bit arithmetic.
    Half,
}

fn small(e: Elem) -> bool {
    !matches!(e, Elem::F32 | Elem::F64 | Elem::I32 | Elem::Xf32)
}

fn regs(ins: &Ins, k: usize) -> u32 {
    match ins.operands.get(k).map(|o| &o.base) {
        Some(Base::Reg(f, _, n)) if f != "vh" => (*n).clamp(1, 16),
        _ => 1,
    }
}

/// The instruction's reads, writes and result kind (none: the machine's
/// byte rule stands).
#[allow(clippy::too_many_lines)]
fn plan(op: Op, ins: &Ins, snap: &Snap) -> Option<(Kind, Vec<Rd>, Vec<Wr>)> {
    let nops = ins.operands.len();
    let whole = |k: usize, r: R, f32: bool| Rd {
        k,
        d: 0,
        b0: 0,
        wd: 4,
        r,
        f32,
    };
    let all_dw = |k: usize, r: R| -> Vec<Rd> {
        (0..regs(ins, k))
            .map(|d| Rd {
                k,
                d,
                b0: 0,
                wd: 4,
                r,
                f32: false,
            })
            .collect()
    };
    let full = vec![Wr { d: 0, b0: 0, wd: 4 }];
    let dst_all: Vec<Wr> = (0..regs(ins, 0)).map(|d| Wr { d, b0: 0, wd: 4 }).collect();
    // a scalar op of type t over its last n operands (16-bit: at op_sel halves)
    let scalar = |t: Ty, n: usize, r: R| -> (Vec<Rd>, Vec<Wr>) {
        let first = nops.saturating_sub(n);
        let half = t.bytes() == 2;
        let reads = (first..nops)
            .enumerate()
            .map(|(i, k)| Rd {
                k,
                d: 0,
                b0: if half { half_b0(ins, i) } else { 0 },
                wd: t.bytes(),
                r,
                f32: t == Ty::F32,
            })
            .collect();
        let w = vec![Wr {
            d: 0,
            b0: if half { half_b0(ins, 3) } else { 0 },
            wd: t.bytes(),
        }];
        (reads, w)
    };
    let arith = |t: Ty| Kind::Arith { wide: t == Ty::F32 };
    Some(match op {
        Op::Bin(_, t) => {
            let (r, w) = scalar(t, 2, R::Arith);
            (arith(t), r, w)
        }
        Op::Fma(t) | Op::Fixup(t) => {
            let (r, w) = scalar(t, 3, R::Arith);
            (arith(t), r, w)
        }
        Op::Fmac(t) => {
            let (mut r, w) = scalar(t, 2, R::Arith);
            r.push(Rd {
                k: 0,
                d: 0,
                b0: w[0].b0,
                wd: t.bytes(),
                r: R::Arith,
                f32: t == Ty::F32,
            });
            (arith(t), r, w)
        }
        Op::Exp(t) | Op::Rcp(t) | Op::Oracle(t, _) => {
            let (r, w) = scalar(t, 1, R::Arith);
            (arith(t), r, w)
        }
        Op::Scale(t, n) => {
            let (r, w) = scalar(t, if n == 1 { 1 } else { 3 }, R::Arith);
            (arith(t), r, w)
        }
        // the exponent (operand 2) is an integer
        Op::Ldexp => (
            Kind::Arith { wide: true },
            vec![whole(1, R::Arith, true)],
            full,
        ),
        Op::DivFmas => {
            let (r, w) = scalar(Ty::F32, 3, R::Arith);
            (Kind::Arith { wide: true }, r, w)
        }
        Op::Sel(t, n) => {
            let (r, w) = scalar(t, n, R::Carry);
            (Kind::Carry, r, w)
        }
        Op::Cvt(from, to) => {
            let b0 = if from.bytes() == 2 {
                half_b0(ins, 0)
            } else {
                0
            };
            let r = vec![Rd {
                k: 1,
                d: 0,
                b0,
                wd: from.bytes().min(4),
                r: R::Carry,
                f32: false,
            }];
            let db = if to.bytes() == 2 { half_b0(ins, 3) } else { 0 };
            let w = vec![Wr {
                d: 0,
                b0: db,
                wd: to.bytes(),
            }];
            let narrow = to.bytes() < from.bytes() || (to.bytes() == from.bytes() && from != to);
            (if narrow { Kind::Narrow } else { Kind::Carry }, r, w)
        }
        Op::CvtPk(from, to) => {
            let r = (1..3)
                .map(|k| Rd {
                    k,
                    d: 0,
                    b0: if from.bytes() == 2 {
                        half_b0(ins, k - 1)
                    } else {
                        0
                    },
                    wd: from.bytes().min(4),
                    r: R::Carry,
                    f32: false,
                })
                .collect();
            let w = match to {
                Ty::Small(_) => vec![Wr {
                    d: 0,
                    b0: 2 * ((crate::machine::cvt::hw_opsel(ins) >> 3) & 1) as usize,
                    wd: 2,
                }],
                _ => full,
            };
            let narrow = to.bytes() < from.bytes();
            (if narrow { Kind::Narrow } else { Kind::Carry }, r, w)
        }
        Op::CvtScale { down, pk, wide, .. } => {
            let hw = crate::machine::cvt::hw_opsel(ins);
            let hb = 2 * ((hw >> 3) & 1) as usize;
            if down {
                let n = if wide == Ty::F32 { 2 } else { 1 };
                let r = (1..=n).map(|k| whole(k, R::Carry, false)).collect();
                (
                    Kind::Narrow,
                    r,
                    vec![Wr {
                        d: 0,
                        b0: hb,
                        wd: 2,
                    }],
                )
            } else {
                let w = match wide {
                    Ty::F32 => (0..if pk { 2 } else { 1 })
                        .map(|d| Wr { d, b0: 0, wd: 4 })
                        .collect(),
                    _ if pk => full,
                    _ => vec![Wr {
                        d: 0,
                        b0: hb,
                        wd: 2,
                    }],
                };
                (Kind::Carry, vec![whole(1, R::Carry, false)], w)
            }
        }
        Op::Dot2(_, cdst) => {
            let c = if cdst { 0 } else { 3 };
            let r = vec![
                whole(1, R::Sanct, false),
                whole(2, R::Sanct, false),
                whole(c, R::Arith, true),
            ];
            (Kind::Arith { wide: true }, r, full)
        }
        Op::Packed(kind, ty) => {
            let nsrc = if kind == Pk::Fma { 3 } else { 2 };
            let r_ = if kind == Pk::Sel { R::Carry } else { R::Arith };
            let mut r = Vec::new();
            for i in 0..nsrc {
                let (lo, hi) = (opsel(ins, "op_sel", i, 0), opsel(ins, "op_sel_hi", i, 1));
                for sel in [lo, hi] {
                    r.push(if ty == Ty::F32 {
                        Rd {
                            k: i + 1,
                            d: sel as u32,
                            b0: 0,
                            wd: 4,
                            r: r_,
                            f32: true,
                        }
                    } else {
                        Rd {
                            k: i + 1,
                            d: 0,
                            b0: 2 * sel,
                            wd: 2,
                            r: r_,
                            f32: false,
                        }
                    });
                }
            }
            let w = if ty == Ty::F32 {
                vec![Wr { d: 0, b0: 0, wd: 4 }, Wr { d: 1, b0: 0, wd: 4 }]
            } else {
                full
            };
            let k = if kind == Pk::Sel {
                Kind::Carry
            } else {
                arith(ty)
            };
            (k, r, w)
        }
        Op::Mix(out) => {
            let r = (0..3)
                .map(|i| {
                    if opsel(ins, "op_sel_hi", i, 0) != 0 {
                        Rd {
                            k: i + 1,
                            d: 0,
                            b0: half_b0(ins, i),
                            wd: 2,
                            // an f16 product source is the instruction's own format; the
                            // addend an accumulator
                            r: if i < 2 { R::Sanct } else { R::Arith },
                            f32: false,
                        }
                    } else {
                        whole(i + 1, R::Arith, true)
                    }
                })
                .collect();
            let w = match out {
                MixOut::F32 => full,
                MixOut::Lo => vec![Wr { d: 0, b0: 0, wd: 2 }],
                MixOut::Hi => vec![Wr { d: 0, b0: 2, wd: 2 }],
            };
            (
                Kind::Arith {
                    wide: out == MixOut::F32,
                },
                r,
                w,
            )
        }
        Op::Matrix => {
            let f = snap.form.as_ref();
            let ab = |e: Option<Elem>| {
                if e.is_some_and(small) {
                    R::Sanct
                } else {
                    R::Arith
                }
            };
            let mut r = all_dw(1, ab(f.map(|f| f.a)));
            r.extend(all_dw(2, ab(f.map(|f| f.b))));
            if nops > 3 {
                r.extend(all_dw(3, R::Arith));
            }
            let wide = f.is_none_or(|f| !small(f.d));
            (Kind::Arith { wide }, r, dst_all)
        }
        Op::F64(k) => {
            use super::ops::F64k;
            match k {
                F64k::FromF32 => (Kind::Carry, vec![whole(1, R::Carry, false)], dst_all),
                F64k::ToF32 => (Kind::Carry, all_dw(1, R::Carry), full),
                _ => {
                    let r = (1..nops).flat_map(|k| all_dw(k, R::Arith)).collect();
                    (Kind::Arith { wide: true }, r, dst_all)
                }
            }
        }
        Op::ISel { .. } | Op::MovS => {
            let r = (1..nops).map(|k| whole(k, R::Carry, false)).collect();
            (Kind::Carry, r, full)
        }
        Op::Sdwa => {
            let int = |name: &str, d: i128| match ins.field(name) {
                Some(crate::Field::Int(v)) => *v,
                _ => d,
            };
            let slice = |sel: i128| match sel {
                0..=3 => (sel as usize, 1),
                4 | 5 => (2 * (sel as usize - 4), 2),
                _ => (0, 4),
            };
            let r = (1..nops.min(3))
                .map(|k| {
                    let (b0, wd) = slice(int(&format!("src{}_sel", k - 1), 6));
                    Rd {
                        k,
                        d: 0,
                        b0,
                        wd,
                        r: R::Carry,
                        f32: false,
                    }
                })
                .collect();
            let (b0, wd) = slice(int("dst_sel", 6));
            // the other bytes: zeroed or sign-extended (their tags cleared),
            // or preserved
            let mut w = vec![Wr { d: 0, b0, wd }];
            if wd < 4 && int("dst_unused", 0) != 2 {
                w.insert(0, Wr { d: 0, b0: 0, wd: 4 });
            }
            (Kind::Carry, r, w)
        }
        Op::Publicize => (Kind::Clear, vec![], dst_all),
        Op::ToInt | Op::FromInt { .. } => (Kind::Carry, vec![whole(1, R::Carry, false)], full),
        Op::BiasAdd | Op::Shift | Op::Bits(_) => return None,
    })
}

impl Shadow {
    /// The id of a site (its description), interned.
    fn site(&mut self, what: String) -> u32 {
        if let Some(i) = self.lint_ids.get(&what) {
            return *i;
        }
        let i = self.lint_sites.len() as u32;
        self.lint_sites.push(what.clone());
        self.lint_ids.insert(what, i);
        i
    }

    /// Names a narrowing site in the counters (`site <id>: <text>`), so the
    /// ids in an output's tags can be read back.
    fn mark(&mut self, i: u32, n: u64) {
        let k = format!("site {i}: {}", self.site_text(i));
        *self.stats.entry(k).or_default() += n;
    }

    fn site_text(&self, i: u32) -> &str {
        self.lint_sites.get(i as usize).map_or("?", String::as_str)
    }

    /// The tags a literal gets in a register (`v_mov_b32` / `s_mov_b32` of it).
    pub(super) fn lint_literal(&mut self, bits: u32, ins: &Ins) -> Lane {
        let s = self.site(format!("{bits:#010x}\u{1}{}", where_(ins)));
        tags(L, s)
    }

    /// Counts a literal read as an f32 that looks like a named constant but
    /// is not its nearest f32.
    fn check_literal(&mut self, bits: u32, at: &str, via: Option<&str>) {
        let x = f64::from(f32::from_bits(bits));
        let Some(k) = super::constant_match(x) else {
            return;
        };
        let Some((v, name)) = named_value(k) else {
            return;
        };
        let near = (v as f32).to_bits();
        if near != bits {
            let via = via.map_or(String::new(), |t| format!(" (loaded by `{t}`)"));
            self.count(&format!(
                "precision: constant {bits:#010x} at `{at}`{via} looks like {name} but is not its nearest f32 ({near:#010x})"
            ));
        }
    }

    /// After an instruction in precision mode: the destination's lint tags.
    #[allow(clippy::too_many_lines)]
    pub(super) fn lint_after(
        &mut self,
        w: &mut Wave,
        ins: &Ins,
        snap: &Snap,
    ) -> Result<(), EmuError> {
        let op = snap.op;
        let Some(dst0) = ins.operands.first() else {
            return Ok(());
        };
        let vh = matches!(&dst0.base, Base::Reg(f, _, _) if f == "vh");
        let dst = Operand {
            base: dst0.base.clone(),
            neg: false,
            abs: false,
        };
        if !matches!(&dst.base, Base::Reg(f, _, _) if f == "v" || f == "a" || f == "vh") {
            return Ok(());
        }
        let ww = w.w.min(MAX_W);
        let lanes = if ww >= 64 { u64::MAX } else { (1u64 << ww) - 1 };
        let text = where_(ins);
        let Some((kind, reads, writes)) = plan(op, ins, snap) else {
            return self.lint_bits(w, ins, snap, &dst, snap.exec & lanes, &text);
        };
        // DPP: the lanes written (row and bank masks), and src0's source lane
        let dpp = ins.canon.ends_with(".dpp");
        let mut mask = snap.exec & lanes;
        let mut route: [Option<usize>; MAX_W] = std::array::from_fn(Some);
        if dpp {
            let fi = list_at(ins, "fi", 0, 0) != 0;
            for (l, r) in route.iter_mut().enumerate().take(ww) {
                *r = dpp_source(ins, l, ww)?.filter(|s| *s < ww && (fi || snap.exec >> s & 1 != 0));
            }
            mask = dpp_writes(ins, snap.exec, ww);
        }
        let read = |rd: &Rd, l: usize| -> St {
            let l = if dpp && rd.k == 1 {
                match route[l] {
                    Some(s) => s,
                    None => return St::default(),
                }
            } else {
                l
            };
            snap.ops
                .get(rd.k)
                .and_then(|d| d.get(rd.d as usize))
                .map_or_else(St::default, |s| St::of(&s.tag(l), rd.b0, rd.wd))
        };
        // a matrix op reads across lanes: each read's union over the wave, once
        let wave: Option<Vec<St>> = (op == Op::Matrix).then(|| {
            reads
                .iter()
                .map(|rd| {
                    (0..ww)
                        .filter(|l| snap.exec >> l & 1 != 0)
                        .map(|l| read(rd, l))
                        .reduce(St::union)
                        .unwrap_or_default()
                })
                .collect()
        });
        // literal operands read as f32
        if matches!(kind, Kind::Arith { .. }) {
            let mut seen = Vec::new();
            for rd in reads.iter().filter(|rd| rd.f32) {
                if let Some(Base::Literal(bits, _)) = ins.operands.get(rd.k).map(|o| &o.base) {
                    if !seen.contains(bits) {
                        seen.push(*bits);
                        self.check_literal(*bits, &text, None);
                    }
                }
            }
        }
        let here = self.site(text.clone());
        let byte_move = |s: &mut Shadow| {
            s.site(format!(
                "an f32 kept in part by a byte move (read by `{text}`)"
            ))
        };
        let mut out: Vec<Lane> = vec![[0; 4]; ww];
        let mut finds: Vec<(Find, u64)> = Vec::new();
        let mut lits: Vec<u32> = Vec::new();
        let mut marks: Vec<(u32, u64)> = Vec::new();
        let note = |v: &mut Vec<(u32, u64)>, s: u32| match v.iter_mut().find(|x| x.0 == s) {
            Some(x) => x.1 += 1,
            None => v.push((s, 1)),
        };
        let add = |v: &mut Vec<(Find, u64)>, f: Find| match v.iter_mut().find(|x| x.0 == f) {
            Some(x) => x.1 += 1,
            None => v.push((f, 1)),
        };
        for l in (0..ww).filter(|l| mask >> l & 1 != 0) {
            let sts: Vec<St> = match &wave {
                Some(v) => v.clone(),
                None => reads.iter().map(|rd| read(rd, l)).collect(),
            };
            let all = sts.iter().copied().reduce(St::union).unwrap_or_default();
            let nsite = |s: &St, me: &mut Shadow| s.n.unwrap_or_else(|| byte_move(me));
            out[l] = match kind {
                Kind::Clear => [0; 4],
                Kind::Narrow => {
                    note(&mut marks, here);
                    tags(N | inh(all.t.is_some(), all.s), here)
                }
                Kind::Carry => {
                    let s = if let Op::Sel(..) = op {
                        select(w, &dst, snap, &reads, l, &writes).map_or(all, |i| sts[i])
                    } else {
                        all
                    };
                    let ts = inh(s.t.is_some(), s.s);
                    if let Some(n) = s.n {
                        tags(N | ts, n)
                    } else if s.trunc {
                        let site = nsite(&s, self);
                        note(&mut marks, site);
                        tags(N | ts, site)
                    } else if s.a {
                        tags(A | ts, s.t.unwrap_or(0))
                    } else if s.t.is_some() || s.s {
                        tags(ts, s.t.unwrap_or(0))
                    } else if let Some(lit) = s.lit {
                        tags(L, lit)
                    } else {
                        [0; 4]
                    }
                }
                Kind::Arith { wide } => {
                    let mut t = all.t;
                    let mut sct = all.s;
                    let mut seen: Vec<Find> = Vec::new();
                    for (rd, s) in reads.iter().zip(&sts) {
                        if let (Some(lit), true) = (s.lit, rd.f32) {
                            if !lits.contains(&lit) {
                                lits.push(lit);
                            }
                        }
                        if !s.narrowed() {
                            continue;
                        }
                        let site = nsite(s, self);
                        let f = if rd.r == R::Sanct {
                            sct = true;
                            Find::Sanctioned(site)
                        } else {
                            t = t.or(Some(site));
                            Find::Reenter(site)
                        };
                        if !seen.contains(&f) {
                            seen.push(f);
                            add(&mut finds, f);
                            note(&mut marks, site);
                        }
                    }
                    if wide {
                        tags(A | inh(t.is_some(), sct), t.unwrap_or(0))
                    } else {
                        add(&mut finds, Find::Half);
                        note(&mut marks, here);
                        tags(N | T | inh(false, sct), here)
                    }
                }
            };
        }
        for (s, n) in marks {
            self.mark(s, n);
        }
        for (f, n) in finds {
            let k = match f {
                Find::Reenter(s) => format!(
                    "precision: narrowed at `{}` re-enters arithmetic at `{text}`",
                    self.site_text(s)
                ),
                Find::Sanctioned(s) => format!(
                    "precision (sanctioned): narrowed at `{}` read as an input format by `{text}`",
                    self.site_text(s)
                ),
                Find::Half => format!("precision: 16-bit arithmetic at `{text}`"),
            };
            *self.stats.entry(k).or_default() += n;
        }
        for lit in lits {
            let s = self.site_text(lit).to_owned();
            if let Some((bits, from)) = s.split_once('\u{1}') {
                if let Ok(b) = u32::from_str_radix(bits.trim_start_matches("0x"), 16) {
                    self.check_literal(b, &text, Some(from));
                }
            }
        }
        // only the bytes and lanes the instruction writes
        for wr in &writes {
            let Ok(cur) = w.vread(&dst, wr.d) else {
                continue;
            };
            let mut t: Vec<Lane> = cur.tags(w.w).to_vec();
            let b0 = if vh { 0 } else { wr.b0 };
            for l in (0..ww).filter(|l| mask >> l & 1 != 0) {
                for i in b0..(b0 + wr.wd).min(4) {
                    t[l][i] = out[l][i];
                }
            }
            w.set_vtags(&dst, wr.d, &t, mask);
        }
        Ok(())
    }

    /// Integer ops on a value's bits: the bf16 rounding idiom (an integer add
    /// of 0x7fff or 0x8000 to a tracked f32's bits), a shift right by 16 or a
    /// mask keeping the high half of one narrow it; a sign-bit mask (abs,
    /// negation) keeps the value's state; otherwise the machine's byte rule
    /// stands.
    fn lint_bits(
        &mut self,
        w: &mut Wave,
        ins: &Ins,
        snap: &Snap,
        dst: &Operand,
        mask: u64,
        text: &str,
    ) -> Result<(), EmuError> {
        let canon = ins.canon.trim_end_matches(".e64").trim_end_matches(".e32");
        let lit = |k: usize| -> Option<u32> {
            match ins.operands.get(k).map(|o| &o.base) {
                Some(Base::Literal(b, _)) => Some(*b),
                _ => None,
            }
        };
        let ww = w.w.min(MAX_W);
        let val = |k: usize, l: usize| snap.ops.get(k).and_then(|d| d.first()).map(|s| s.v[l]);
        let whole = |k: usize, l: usize| -> Option<St> {
            let s = St::of(&snap.ops.get(k)?.first()?.tag(l), 0, 4);
            (s.a).then_some(s)
        };
        let first = if canon.contains(".co.") { 2 } else { 1 };
        let narrowing = |l: usize| -> Option<St> {
            match snap.op {
                Op::BiasAdd => {
                    let f = (first..ins.operands.len()).find(|&k| whole(k, l).is_some())?;
                    let bias = (first..ins.operands.len())
                        .filter(|&k| k != f)
                        .any(|k| matches!(val(k, l), Some(0x7FFF | 0x8000)));
                    if bias {
                        whole(f, l)
                    } else {
                        None
                    }
                }
                Op::Shift if canon == "v.lshrrev.b32" && val(1, l) == Some(16) => whole(2, l),
                Op::Bits(super::ops::BitOp::And) => (1..3).find_map(|k| {
                    (val(3 - k, l) == Some(0xFFFF_0000))
                        .then(|| whole(k, l))
                        .flatten()
                }),
                _ => None,
            }
        };
        let sign = |l: usize| -> Option<St> {
            let k = match snap.op {
                Op::Bits(super::ops::BitOp::And) => 0x7FFF_FFFF,
                Op::Bits(_) => 0x8000_0000,
                _ => return None,
            };
            let x = (1..3).find(|&j| lit(3 - j) == Some(k) || val(3 - j, l) == Some(k))?;
            let s = snap
                .ops
                .get(x)?
                .iter()
                .map(|d| St::of(&d.tag(l), 0, 4))
                .reduce(St::union)?;
            (s.a || s.n.is_some() || s.t.is_some() || s.s).then_some(s)
        };
        let mut out: Vec<Lane> = vec![[0; 4]; ww];
        let mut m = 0u64;
        let here = self.site(text.to_owned());
        let mut marked = 0;
        for l in (0..ww).filter(|l| mask >> l & 1 != 0) {
            if let Some(s) = sign(l) {
                let ts = inh(s.t.is_some(), s.s);
                out[l] = match s.n {
                    Some(n) => tags(N | ts, n),
                    None if s.a => tags(A | ts, s.t.unwrap_or(0)),
                    None => tags(ts, s.t.unwrap_or(0)),
                };
                m |= 1 << l;
                continue;
            }
            if let Some(s) = narrowing(l) {
                marked += 1;
                out[l] = tags(N | inh(s.t.is_some(), s.s), here);
                m |= 1 << l;
            }
        }
        if marked > 0 {
            self.mark(here, marked);
        }
        if m != 0 {
            w.set_vtags(dst, 0, &out, m);
        }
        Ok(())
    }

    /// An atomic in precision mode: the stored bytes' lint tags.
    pub(super) fn lint_atomic(
        &mut self,
        op: &str,
        old: (&[u8], &[Tag]),
        src: (&[u8], &[Tag]),
        new: &[u8],
    ) -> Option<Vec<Tag>> {
        let n = new.len().min(old.0.len()).min(src.0.len());
        let lane = |t: &[Tag]| -> St {
            t.chunks(4)
                .map(|c| {
                    St::of(
                        &std::array::from_fn(|i| c.get(i).copied().unwrap_or(0)),
                        0,
                        4,
                    )
                })
                .reduce(St::union)
                .unwrap_or_default()
        };
        let (os, ss) = (lane(&old.1[..n]), lane(&src.1[..n]));
        let text = self.lint_cur.clone();
        let base = op.strip_prefix("pk.").unwrap_or(op);
        let kind = base.split('.').next().unwrap_or("");
        let out: Vec<Tag> = match (kind, op) {
            ("swap", _) | (_, "cmpswap.ok") => src.1[..n].to_vec(),
            (_, "cmpswap.fail") => old.1[..n].to_vec(),
            ("cmpswap" | "max" | "min", _) => {
                if new[..n] == src.0[..n] {
                    src.1[..n].to_vec()
                } else {
                    old.1[..n].to_vec()
                }
            }
            ("add", _) if op.contains(".f32") || op.contains("f16") => {
                let here = self.site(text.clone());
                let mut t = os.t.or(ss.t);
                for (what, s) in [("the memory's value", os), ("the added value", ss)] {
                    if s.narrowed() {
                        let site = s.n.unwrap_or(here);
                        t = t.or(Some(site));
                        self.mark(site, 1);
                        self.count(&format!(
                            "precision: narrowed at `{}` re-enters an accumulator at `{text}` ({what})",
                            self.site_text(site)
                        ));
                    }
                }
                let sct = os.s || ss.s;
                let tg = if op.starts_with("pk.") {
                    self.mark(here, 1);
                    self.count(&format!(
                        "precision: 16-bit atomic accumulation at `{text}`"
                    ));
                    tags(N | T | inh(false, sct), here)
                } else {
                    tags(A | inh(t.is_some(), sct), t.unwrap_or(0))
                };
                (0..n).map(|i| tg[i % 4]).collect()
            }
            _ => vec![0; n],
        };
        Some(out)
    }
}

/// An instruction's text, with its source line when known.
pub(super) fn where_(ins: &Ins) -> String {
    let t = ins.text.trim();
    if ins.line > 0 {
        format!("{t} (line {})", ins.line)
    } else {
        t.to_owned()
    }
}

/// The selected source of a selection (the first whose bits are the
/// result's, over the written slice); an index into `reads`.
fn select(
    w: &Wave,
    dst: &Operand,
    snap: &Snap,
    reads: &[Rd],
    l: usize,
    writes: &[Wr],
) -> Option<usize> {
    let wr = writes.first()?;
    let m = if wr.wd >= 4 {
        u32::MAX
    } else {
        ((1u32 << (8 * wr.wd)) - 1) << (8 * wr.b0)
    };
    let r = w.vread(dst, wr.d).ok()?.v[l] & m & 0x7FFF_FFFF;
    reads.iter().position(|rd| {
        snap.ops
            .get(rd.k)
            .and_then(|d| d.get(rd.d as usize))
            .is_some_and(|s| {
                let v = if rd.wd >= 4 {
                    s.v[l]
                } else {
                    ((s.v[l] >> (8 * rd.b0)) & ((1 << (8 * rd.wd)) - 1)) << (8 * wr.b0)
                };
                v & m & 0x7FFF_FFFF == r
            })
    })
}

/// A named constant's value and name.
fn named_value(k: super::Named) -> Option<(f64, String)> {
    use super::Named;
    let l2e = std::f64::consts::LOG2_E;
    let r = |p: i64, q: i64| p as f64 / q as f64;
    Some(match k {
        Named::Rational(p, q) => (r(p, q), format!("{p}/{q}")),
        Named::Log2e(p, q) => (r(p, q) * l2e, format!("({p}/{q})·log2 e")),
        Named::Ln2(p, q) => (r(p, q) / l2e, format!("({p}/{q})·ln 2")),
        Named::Sqrt(s, p, q) => (s as f64 * r(p, q).sqrt(), format!("{s}·sqrt({p}/{q})")),
        Named::Log2eSqrt(s, p, q) => (
            s as f64 * r(p, q).sqrt() * l2e,
            format!("{s}·sqrt({p}/{q})·log2 e"),
        ),
        Named::Residual => return None,
    })
}

//! The field semantics of vector instructions: which instructions the
//! shadow recomputes ([`classify`]), which it trusts the machine's tag
//! movement for ([`moves`]), and the recomputation ([`apply`]).

use super::{enc, Fv, Shadow, Snap, Ty};
use crate::machine::alu::{dpp_source, dpp_writes, list_at};
use crate::machine::numbers::Small;
use crate::machine::wave::{Wave, MAX_W};
use crate::tags::Lane;
use crate::{Base, EmuError, Ins, Operand};

/// A two-operand arithmetic op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bin {
    /// `x + y`.
    Add,
    /// `x - y`.
    Sub,
    /// `y - x`.
    SubRev,
    /// `x · y`.
    Mul,
}

/// A packed op's operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pk {
    /// `x + y`.
    Add,
    /// `x · y`.
    Mul,
    /// `x · y + z`.
    Fma,
    /// A selection (max, min).
    Sel,
}

/// Where a mixed-precision FMA writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixOut {
    /// An f32 result.
    F32,
    /// An f16 result in the low half.
    Lo,
    /// An f16 result in the high half.
    Hi,
}

/// A binary64 operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F64k {
    /// `f64(src1)` of an f32.
    FromF32,
    /// `f32(src1)` of an f64.
    ToF32,
    /// `x + y`.
    Add,
    /// `x · y`.
    Mul,
    /// `x · y + z`.
    Fma,
    /// `1 / x`.
    Rcp,
    /// The rsq oracle.
    Rsq,
    /// `sqrt`: the rsq oracle's inverse.
    Sqrt,
}

/// An instruction's field semantics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// `src1 ∘ src2`.
    Bin(Bin, Ty),
    /// `src1 · src2 + src3`.
    Fma(Ty),
    /// `src1 · src2 + dst`.
    Fmac(Ty),
    /// A selection among the first `n` sources (max, min, med3, …).
    Sel(Ty, usize),
    /// `exp2(src1)`, homomorphic.
    Exp(Ty),
    /// `1 / src1`.
    Rcp(Ty),
    /// A random oracle of `src1` (rsq, sqrt, log, …), keyed by the op.
    Oracle(Ty, u64),
    /// `src1 · 2^src2`.
    Ldexp,
    /// Source `k` times the exact power of two the float result shows
    /// (div_scale, frexp_mant).
    Scale(Ty, usize),
    /// `(src1 · src2 + src3) · 2^(0 or ±64)`.
    DivFmas,
    /// div_fixup: the quotient (src1) unless a special case.
    Fixup(Ty),
    /// A rounding conversion: the identity.
    Cvt(Ty, Ty),
    /// Two sources converted into the two halves (bytes) of the result.
    CvtPk(Ty, Ty),
    /// `a.lo·b.lo + a.hi·b.hi + c` (c: src3, or the destination).
    Dot2(Ty, bool),
    /// A packed two-element op.
    Packed(Pk, Ty),
    /// `v_fma_mix*`.
    Mix(MixOut),
    /// A matrix op (WMMA / MFMA).
    Matrix,
    /// `v_mov_b32` of a scalar register holding field data.
    MovS,
    /// An integer max / min / med3 over bit patterns: a selection (the
    /// operand whose bits are the result's); `half`: per 16-bit half.
    ISel {
        /// Per 16-bit half.
        half: bool,
        /// Operands.
        n: usize,
    },
    /// An integer add of a public bias below 2^16 to an f32's bits (the
    /// bit-level bf16 rounding: `bfe`/`add3 0x7fff`, `add 0x8000`): the
    /// result's high half carries the f32's field value (a truncation reads
    /// it), its low half is public.
    BiasAdd,
    /// A shift, bit-field extract or align: whole bytes move (the machine's
    /// tags); any other amount makes the result public.
    Shift,
    /// A binary64 operation (an f64 element is a register pair whose
    /// eight bytes carry its field value, width 8, positions 0-3 in each
    /// dword).
    F64(F64k),
    /// An SDWA form (`v_<op>_sdwa`): sources' bytes / words selected, the
    /// op (moves, byte shifts, cndmask, f16-to-f32), the result placed.
    Sdwa,
    /// Integer arithmetic on field data that is no data movement (scale
    /// exponents from f32 bits, unsigned float-to-int): the result is
    /// public, its exact bits its value.
    Publicize,
    /// `v_cvt_i32_f32` (its source's `abs` and `neg` applied): on a finite
    /// value in range, truncation toward zero, a rounding the shadow elides
    /// as it does the float roundings (quantization below the field's
    /// resolution): the field value of the source, a 4-byte element whose
    /// integer is noted ([`Shadow::note_int`]). NaN, an infinity or a value
    /// out of range (the machine's 0 or clamp) is counted, an oracle value.
    ToInt,
    /// `v_cvt_f32_i32` / `_u32` of an integer element ([`Shadow::int_value`]:
    /// only an integer an integer op made, read as that integer). An
    /// integer past 2^24 rounds to f32: elided, as the float roundings are.
    FromInt {
        /// Signed.
        signed: bool,
    },
    /// `v_cvt_scalef32_*` of fp8 / bf8: the identity times the scale's power
    /// of two (2^(e - 127), e the scale's exponent field): up (from the
    /// small format; `pk`: two elements of a word) or down (into it).
    CvtScale {
        /// Into the small format.
        down: bool,
        /// Two elements.
        pk: bool,
        /// The wide side's type.
        wide: Ty,
        /// bf8 (E5M2) rather than fp8 (E4M3).
        bf8: bool,
    },
    /// A bitwise op with a public mask on field data: sign-bit xor
    /// (negation), sign-bit and (abs), sign-bit or (-abs); whole bytes kept
    /// or cleared.
    Bits(BitOp),
}

/// A bitwise op's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitOp {
    /// `x ^ m`.
    Xor,
    /// `x & m`.
    And,
    /// `x | m`.
    Or,
}

/// The field semantics of `canon`, none when the shadow does not recompute
/// it.
pub fn classify(canon: &str, ins: &Ins) -> Option<Op> {
    use Ty::{Bf16, F16, F32};
    if ins.matrix.is_some() {
        return Some(Op::Matrix);
    }
    let c = canon.strip_suffix(".dpp").unwrap_or(canon);
    Some(match c {
        "v.add.f32" => Op::Bin(Bin::Add, F32),
        "v.sub.f32" => Op::Bin(Bin::Sub, F32),
        "v.subrev.f32" => Op::Bin(Bin::SubRev, F32),
        "v.mul.f32" | "v.mul.legacy.f32" => Op::Bin(Bin::Mul, F32),
        "v.add.f16" => Op::Bin(Bin::Add, F16),
        "v.sub.f16" => Op::Bin(Bin::Sub, F16),
        "v.subrev.f16" => Op::Bin(Bin::SubRev, F16),
        "v.mul.f16" => Op::Bin(Bin::Mul, F16),
        "v.fma.f32" | "v.mad.f32" | "v.fmamk.f32" | "v.fmaak.f32" | "v.mad.legacy.f32"
        | "v.fma.legacy.f32" => Op::Fma(F32),
        "v.fma.f16" | "v.mad.f16" | "v.fmamk.f16" | "v.fmaak.f16" => Op::Fma(F16),
        "v.fmac.f32" | "v.mac.f32" | "v.fmac.legacy.f32" | "v.mac.legacy.f32" => Op::Fmac(F32),
        "v.fmac.f16" | "v.mac.f16" => Op::Fmac(F16),
        "v.max.f32" | "v.min.f32" | "v.max.num.f32" | "v.min.num.f32" | "v.maximum.f32"
        | "v.minimum.f32" => Op::Sel(F32, 2),
        "v.max.f16" | "v.min.f16" | "v.max.num.f16" | "v.min.num.f16" => Op::Sel(F16, 2),
        // a selection whose source modifiers (|x|, -x) act on the f32 value
        "v.cndmask.b32" if ins.operands.iter().any(|o| o.neg || o.abs) => Op::Sel(F32, 2),
        "v.max3.f32" | "v.min3.f32" | "v.med3.f32" | "v.max3.num.f32" | "v.min3.num.f32"
        | "v.med3.num.f32" | "v.maximum3.f32" | "v.minimum3.f32" | "v.maxmin.num.f32"
        | "v.minmax.num.f32" | "v.maxmin.f32" | "v.minmax.f32" => Op::Sel(F32, 3),
        "v.exp.f32" | "v.exp.legacy.f32" => Op::Exp(F32),
        "v.exp.f16" => Op::Exp(F16),
        "v.rcp.f32" | "v.rcp.iflag.f32" => Op::Rcp(F32),
        "v.rcp.f16" => Op::Rcp(F16),
        "v.rsq.f32" | "v.rsq.legacy.f32" => Op::Oracle(F32, 1),
        "v.sqrt.f32" => Op::Oracle(F32, 2),
        "v.log.f32" | "v.log.legacy.f32" => Op::Oracle(F32, 3),
        "v.sin.f32" => Op::Oracle(F32, 4),
        "v.cos.f32" => Op::Oracle(F32, 5),
        "v.rsq.f16" => Op::Oracle(F16, 1),
        "v.sqrt.f16" => Op::Oracle(F16, 2),
        "v.log.f16" => Op::Oracle(F16, 3),
        "v.ldexp.f32" => Op::Ldexp,
        "v.frexp.mant.f32" => Op::Scale(F32, 1),
        "v.div.scale.f32" => Op::Scale(F32, 2),
        "v.div.fmas.f32" => Op::DivFmas,
        "v.div.fixup.f32" => Op::Fixup(F32),
        "v.div.fixup.f16" => Op::Fixup(F16),
        "v.cvt.f32.f16" => Op::Cvt(F16, F32),
        "v.cvt.f16.f32" => Op::Cvt(F32, F16),
        "v.cvt.f32.bf16" => Op::Cvt(Bf16, F32),
        "v.cvt.pk.bf16.f32" => Op::CvtPk(F32, Bf16),
        "v.cvt.pk.rtz.f16.f32" | "v.cvt.pkrtz.f16.f32" | "v.cvt.pk.f16.f32" => Op::CvtPk(F32, F16),
        "v.pack.b32.f16" => Op::CvtPk(F16, F16),
        "v.cvt.pk.fp8.f32" => Op::CvtPk(F32, Ty::Small(Small::E4M3)),
        "v.cvt.pk.bf8.f32" => Op::CvtPk(F32, Ty::Small(Small::E5M2)),
        "v.dot2.f32.bf16" => Op::Dot2(Bf16, false),
        "v.dot2c.f32.bf16" => Op::Dot2(Bf16, true),
        "v.dot2.f32.f16" => Op::Dot2(F16, false),
        "v.dot2c.f32.f16" => Op::Dot2(F16, true),
        "v.pk.add.f16" => Op::Packed(Pk::Add, F16),
        "v.pk.mul.f16" => Op::Packed(Pk::Mul, F16),
        "v.pk.fma.f16" => Op::Packed(Pk::Fma, F16),
        "v.pk.max.f16" | "v.pk.min.f16" | "v.pk.max.num.f16" | "v.pk.min.num.f16"
        | "v.pk.maximum.f16" | "v.pk.minimum.f16" => Op::Packed(Pk::Sel, F16),
        "v.pk.add.f32" => Op::Packed(Pk::Add, F32),
        "v.pk.mul.f32" => Op::Packed(Pk::Mul, F32),
        "v.pk.fma.f32" => Op::Packed(Pk::Fma, F32),
        "v.fma.mix.f32" | "v.mad.mix.f32" => Op::Mix(MixOut::F32),
        "v.fma.mixlo.f16" | "v.mad.mixlo.f16" => Op::Mix(MixOut::Lo),
        "v.fma.mixhi.f16" | "v.mad.mixhi.f16" => Op::Mix(MixOut::Hi),
        c if c.starts_with("v.cvt.scalef32.") => {
            let rest = &c["v.cvt.scalef32.".len()..];
            let ty = |t: &str| match t {
                "f32" => F32,
                "f16" => F16,
                _ => Bf16,
            };
            let parts: Vec<&str> = rest.split('.').collect();
            match parts.as_slice() {
                ["pk", d, f @ ("fp8" | "bf8")] if ["f32", "f16", "bf16"].contains(d) => {
                    Op::CvtScale {
                        down: false,
                        pk: true,
                        wide: ty(d),
                        bf8: *f == "bf8",
                    }
                }
                [d, f @ ("fp8" | "bf8")] if ["f32", "f16"].contains(d) => Op::CvtScale {
                    down: false,
                    pk: false,
                    wide: ty(d),
                    bf8: *f == "bf8",
                },
                ["pk", f @ ("fp8" | "bf8"), s] if ["f32", "f16", "bf16"].contains(s) => {
                    Op::CvtScale {
                        down: true,
                        pk: true,
                        wide: ty(s),
                        bf8: *f == "bf8",
                    }
                }
                _ => return None,
            }
        }
        "v.max.u32" | "v.max.i32" | "v.min.u32" | "v.min.i32" => Op::ISel { half: false, n: 2 },
        "v.max3.u32" | "v.max3.i32" | "v.min3.u32" | "v.min3.i32" | "v.med3.u32" | "v.med3.i32" => {
            Op::ISel { half: false, n: 3 }
        }
        "v.pk.max.u16" | "v.pk.max.i16" | "v.pk.min.u16" | "v.pk.min.i16" => {
            Op::ISel { half: true, n: 2 }
        }
        "v.add.u32" | "v.add.nc.u32" | "v.add.co.u32" | "v.add3.u32" | "v.add.nc.i32"
        | "v.add.i32" => Op::BiasAdd,
        "v.lshrrev.b32" | "v.lshlrev.b32" | "v.ashrrev.i32" | "v.bfe.u32" | "v.bfe.i32"
        | "v.alignbit.b32" | "v.lshl.or.b32" | "v.lshl.add.u32" => Op::Shift,
        c if c.ends_with(".sdwa") => Op::Sdwa,
        "v.cvt.f64.f32" => Op::F64(F64k::FromF32),
        "v.cvt.f32.f64" => Op::F64(F64k::ToF32),
        "v.add.f64" => Op::F64(F64k::Add),
        "v.mul.f64" => Op::F64(F64k::Mul),
        "v.fma.f64" | "v.mad.f64" => Op::F64(F64k::Fma),
        "v.rcp.f64" => Op::F64(F64k::Rcp),
        "v.rsq.f64" => Op::F64(F64k::Rsq),
        "v.sqrt.f64" => Op::F64(F64k::Sqrt),
        "v.cvt.i32.f32" => Op::ToInt,
        "v.cvt.f32.i32" => Op::FromInt { signed: true },
        "v.cvt.f32.u32" => Op::FromInt { signed: false },
        "v.xor.b32" => Op::Bits(BitOp::Xor),
        "v.and.b32" => Op::Bits(BitOp::And),
        "v.or.b32" => Op::Bits(BitOp::Or),
        _ => return None,
    })
}

/// Whether the machine's own tag movement is the field semantics of
/// `canon`: data movement, comparisons, scalar and memory instructions.
pub fn moves(canon: &str) -> bool {
    if !canon.starts_with("v.") {
        return true;
    }
    let c = canon.strip_suffix(".dpp").unwrap_or(canon);
    const PREFIX: [&str; 22] = [
        "v.mov",
        "v.cndmask",
        "v.perm",
        "v.bfe",
        "v.bfi",
        "v.and",
        "v.or",
        "v.xor",
        "v.lshl",
        "v.lshr",
        "v.alignbit",
        "v.alignbyte",
        "v.permlane",
        "v.writelane",
        "v.swap",
        "v.pk.mov",
        "v.accvgpr",
        "v.cmp",
        "v.cmpx",
        "v.not",
        "v.nop",
        "v.bitop3",
    ];
    PREFIX.iter().any(|p| c.starts_with(p))
}

/// One input element of one lane.
#[derive(Clone, Copy, Debug)]
struct In {
    v: Fv,
    public: bool,
    x: f64,
}

/// One lane's result for one element.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Res {
    /// The lane is not written.
    Keep,
    /// A public value: the element's bytes untagged.
    Pub,
    /// A field value.
    F(Fv),
}

/// One destination element of every lane.
struct Out {
    d: u32,
    b0: usize,
    wd: usize,
    res: Vec<Res>,
}

struct Ctx<'a> {
    snap: &'a Snap,
    ins: &'a Ins,
    w: usize,
    dpp: bool,
    route: [Option<usize>; MAX_W],
    bound: bool,
    /// The destination's dwords after the instruction (values).
    after: Vec<[u32; MAX_W]>,
}

fn lanemask(w: usize) -> u64 {
    if w >= 64 {
        u64::MAX
    } else {
        (1 << w) - 1
    }
}

pub(super) fn opsel(ins: &Ins, name: &str, i: usize, default: i128) -> usize {
    (list_at(ins, name, i, default) != 0) as usize
}

impl Ctx<'_> {
    /// The raw bits and tags of dword `d` of operand `k` in lane `l` (DPP:
    /// src0 from its source lane); none: the lane reads nothing (DPP
    /// without bound_ctrl).
    fn raw(&self, k: usize, d: usize, l: usize) -> Option<(u32, Lane)> {
        let s = self.snap.ops.get(k)?.get(d)?;
        let lane = if self.dpp && k == 1 {
            match self.route[l] {
                Some(s) => s,
                None if self.bound => return Some((0, [0; 4])),
                None => return None,
            }
        } else {
            l
        };
        Some((s.v[lane], s.tag(lane)))
    }

    /// Element (`d`, `b0`) of operand `k` as type `ty`, with the operand's
    /// abs and neg when `mods`.
    #[allow(clippy::too_many_arguments)]
    fn get(
        &self,
        sh: &mut Shadow,
        k: usize,
        d: usize,
        b0: usize,
        ty: Ty,
        l: usize,
        mods: bool,
    ) -> Option<In> {
        let (bits, t) = self.raw(k, d, l)?;
        let lit = matches!(
            self.ins.operands.get(k).map(|o| &o.base),
            Some(Base::Literal(..))
        );
        let (v, public) = sh.value_of(&t, bits, b0, ty, lit);
        let raw = if ty.bytes() == 4 {
            bits
        } else {
            (bits >> (8 * b0)) & ((1 << (8 * ty.bytes())) - 1)
        };
        let mut i = In {
            v,
            public,
            x: ty.value(raw),
        };
        if mods {
            let o = &self.ins.operands[k];
            if o.abs {
                i = abs(sh, i);
            }
            if o.neg {
                i = neg(sh, i);
            }
        }
        Some(i)
    }

    /// The float result of element (`d`, `b0`) in lane `l`.
    fn result(&self, d: usize, b0: usize, ty: Ty, l: usize) -> f64 {
        let bits = self.after.get(d).map_or(0, |a| a[l]);
        let raw = if ty.bytes() == 4 {
            bits
        } else {
            (bits >> (8 * b0)) & ((1 << (8 * ty.bytes())) - 1)
        };
        ty.value(raw)
    }
}

fn neg(sh: &Shadow, i: In) -> In {
    In {
        v: sh.neg(i.v),
        public: i.public,
        x: -i.x,
    }
}

fn abs(sh: &Shadow, i: In) -> In {
    if i.x.is_sign_negative() {
        neg(sh, i)
    } else {
        i
    }
}

/// The result of an algebraic combination: public when every input is and
/// the result's float is its exact field value (else a constant of the
/// launch, `log2 e · 1/8` say, keeps its field value in a tag).
fn alg(sh: &Shadow, ins: &[In], v: Fv, r: f64) -> Res {
    if ins.iter().all(|i| i.public) && sh.embed(r) == v {
        Res::Pub
    } else {
        Res::F(v)
    }
}

/// Select-follows: the first input equal to the float result.
fn select(sh: &mut Shadow, ins: &[In], r: f64) -> Res {
    let Some(j) = ins.iter().position(|i| i.x == r) else {
        sh.count("select: no operand equals the result");
        return Res::F(sh.oracle(0x5E1, ins.first().map_or(Fv { a: 0, y: 0 }, |i| i.v)));
    };
    if ins
        .iter()
        .any(|i| i.x == r && i.v != ins[j].v && !(i.public && ins[j].public))
    {
        sh.count("select: a tie between different field values");
    }
    if ins[j].public {
        Res::Pub
    } else {
        Res::F(ins[j].v)
    }
}

/// Recomputes the destination's field tags.
pub fn apply(sh: &mut Shadow, w: &mut Wave, ins: &Ins, snap: Snap) -> Result<(), EmuError> {
    if snap.op == Op::Matrix {
        return super::matrix::apply(sh, w, ins, &snap);
    }
    if let Op::Bits(k) = snap.op {
        return bits(sh, w, ins, &snap, k);
    }
    if snap.op == Op::Sdwa {
        return sdwa(sh, w, ins, &snap);
    }
    if let Op::F64(k) = snap.op {
        return f64_op(sh, w, ins, &snap, k);
    }
    if matches!(
        snap.op,
        Op::ISel { .. } | Op::BiasAdd | Op::Shift | Op::Publicize
    ) {
        return int_ops(sh, w, ins, &snap);
    }
    if matches!(snap.op, Op::ToInt | Op::FromInt { .. }) {
        return int_cvt(sh, w, ins, &snap);
    }
    if snap.op == Op::MovS {
        if let (Some(d), Some(t)) = (ins.operands.first(), snap.ops[1].first()) {
            let tags: Vec<Lane> = (0..w.w).map(|l| t.tag(l)).collect();
            w.set_vtags(
                &Operand {
                    base: d.base.clone(),
                    neg: false,
                    abs: false,
                },
                0,
                &tags,
                snap.exec,
            );
        }
        return Ok(());
    }
    let ww = w.w;
    let Some(dst) = ins.operands.first() else {
        return Ok(());
    };
    let dst = Operand {
        base: dst.base.clone(),
        neg: false,
        abs: false,
    };
    if !matches!(&dst.base, Base::Reg(f, _, _) if f == "v" || f == "a" || f == "vh") {
        return Ok(());
    }
    let dpp = ins.canon.ends_with(".dpp");
    let mut route = [None; MAX_W];
    let mut mask = snap.exec & lanemask(ww);
    let mut bound = false;
    if dpp {
        let set = |k: &str| list_at(ins, k, 0, 0) != 0;
        bound = set("bound_ctrl");
        let fi = set("fi");
        for (l, r) in route.iter_mut().enumerate().take(ww) {
            *r = dpp_source(ins, l, ww)?.filter(|s| *s < ww && (fi || snap.exec >> s & 1 != 0));
        }
        mask = dpp_writes(ins, snap.exec, ww);
    }
    let ndw = match snap.op {
        Op::Packed(_, Ty::F32) => 2,
        _ => 1,
    };
    let mut after = Vec::new();
    for d in 0..ndw {
        let mut a = [0u32; MAX_W];
        if let Ok(s) = w.vread(&dst, d) {
            a = s.v;
        }
        after.push(a);
    }
    let cx = Ctx {
        snap: &snap,
        ins,
        w: ww,
        dpp,
        route,
        bound,
        after,
    };
    let outs = compute(sh, &cx, mask)?;
    write(w, &dst, &outs, mask);
    Ok(())
}

/// Whether a unary op's result is an f32.
fn ty_f32(cx: &Ctx<'_>) -> bool {
    matches!(cx.snap.op, Op::Oracle(Ty::F32, _))
}

pub(super) fn half_b0(ins: &Ins, i: usize) -> usize {
    2 * opsel(ins, "op_sel", i, 0)
}

#[allow(clippy::too_many_lines)]
fn compute(sh: &mut Shadow, cx: &Ctx<'_>, mask: u64) -> Result<Vec<Out>, EmuError> {
    let ins = cx.ins;
    let w = cx.w;
    let lanes = (0..w).filter(|l| mask >> l & 1 != 0);
    let one = |d: u32, b0: usize, wd: usize| Out {
        d,
        b0,
        wd,
        res: vec![Res::Keep; w],
    };
    let mut outs: Vec<Out> = Vec::new();
    match cx.snap.op {
        Op::Bin(..)
        | Op::Fma(_)
        | Op::Fmac(_)
        | Op::Sel(..)
        | Op::Exp(_)
        | Op::Rcp(_)
        | Op::Oracle(..)
        | Op::Ldexp
        | Op::Scale(..)
        | Op::DivFmas
        | Op::Fixup(_) => {
            let ty = match cx.snap.op {
                Op::Bin(_, t)
                | Op::Fma(t)
                | Op::Fmac(t)
                | Op::Sel(t, _)
                | Op::Exp(t)
                | Op::Rcp(t)
                | Op::Oracle(t, _)
                | Op::Scale(t, _)
                | Op::Fixup(t) => t,
                _ => Ty::F32,
            };
            // A 16-bit scalar op: sources and result at their op_sel halves.
            let sb = |k: usize| {
                if ty.bytes() == 2 {
                    half_b0(ins, k - 1)
                } else {
                    0
                }
            };
            let db = if ty.bytes() == 2 { half_b0(ins, 3) } else { 0 };
            let mut o = one(0, db, ty.bytes());
            for l in lanes {
                let g = |sh: &mut Shadow, k: usize| cx.get(sh, k, 0, sb(k), ty, l, true);
                let r = cx.result(0, db, ty, l);
                let res = match cx.snap.op {
                    Op::Bin(b, _) => {
                        let (Some(x), Some(z)) = (g(sh, 1), g(sh, 2)) else {
                            continue;
                        };
                        let v = match b {
                            Bin::Add => sh.add(x.v, z.v),
                            Bin::Sub => sh.sub(x.v, z.v),
                            Bin::SubRev => sh.sub(z.v, x.v),
                            Bin::Mul => sh.mul(x.v, z.v),
                        };
                        alg(sh, &[x, z], v, r)
                    }
                    Op::Fma(_) | Op::Fmac(_) => {
                        let (Some(x), Some(z)) = (g(sh, 1), g(sh, 2)) else {
                            continue;
                        };
                        let c = if let Op::Fmac(_) = cx.snap.op {
                            cx.get(sh, 0, 0, db, ty, l, false)
                        } else {
                            g(sh, 3)
                        };
                        let Some(c) = c else { continue };
                        alg(sh, &[x, z, c], sh.add(sh.mul(x.v, z.v), c.v), r)
                    }
                    Op::Sel(_, n) => {
                        let mut v = Vec::with_capacity(n);
                        for k in 1..=n {
                            let Some(i) = g(sh, k) else { break };
                            v.push(i);
                        }
                        if v.len() < n {
                            continue;
                        }
                        select(sh, &v, r)
                    }
                    Op::Exp(_) => {
                        let Some(x) = g(sh, 1) else { continue };
                        if r == 0.0 {
                            sh.count("exp: a zero result (a sentinel)");
                            Res::F(Fv { a: sh.cfg.n, y: 0 })
                        } else if !r.is_finite() {
                            Res::F(sh.nonfinite())
                        } else {
                            match sh.exp2(x.v) {
                                Some(v) => Res::F(v),
                                None => {
                                    sh.count("exp: of a value with no exponent component");
                                    Res::F(sh.oracle(0xE4, x.v))
                                }
                            }
                        }
                    }
                    Op::Rcp(_) => {
                        let Some(x) = g(sh, 1) else { continue };
                        // A public value's reciprocal: public when exact, else
                        // the field's exact inverse (as a division's Newton
                        // steps need: their residuals then vanish; 1/N of a
                        // mean)
                        if x.public && r * x.x == 1.0 {
                            Res::Pub
                        } else if let Some(v) = sh.inv(x.v) {
                            Res::F(v)
                        } else if !r.is_finite() {
                            Res::F(sh.nonfinite())
                        } else {
                            sh.count("rcp: of a field zero");
                            Res::F(sh.oracle(0x8C, x.v))
                        }
                    }
                    Op::Oracle(_, id) => {
                        let Some(x) = g(sh, 1) else { continue };
                        if x.public {
                            // a square root (or rsq, log) of a constant of the launch:
                            // the named constant its result matches (sqrt(1/d) of a
                            // head dimension, say), else the result's exact value
                            let bits = (r as f32).to_bits();
                            match super::constant_match(r) {
                                Some(super::Named::Sqrt(..)) if ty_f32(cx) && id <= 2 => {
                                    Res::F(sh.constant(bits))
                                }
                                _ => Res::Pub,
                            }
                        } else if id == 3 {
                            // log2: a symbolic log (exp2 of it is X again)
                            Res::F(sh.log2(x.v))
                        } else if id == 2 {
                            // sqrt = 1 / rsq: decompositions through either agree
                            let h = sh.oracle(1, x.v);
                            Res::F(sh.inv(h).unwrap_or(h))
                        } else {
                            Res::F(sh.oracle(id, x.v))
                        }
                    }
                    Op::Ldexp => {
                        let Some(x) = g(sh, 1) else { continue };
                        let Some((k, _)) = cx.raw(2, 0, l) else {
                            continue;
                        };
                        let k = i64::from(k as i32);
                        if x.public {
                            Res::Pub
                        } else {
                            Res::F(sh.mul(x.v, sh.pow2(k)))
                        }
                    }
                    Op::Scale(_, k) => {
                        let Some(x) = g(sh, k) else { continue };
                        if x.public {
                            Res::Pub
                        } else if x.x == 0.0 || !x.x.is_finite() || !r.is_finite() {
                            Res::F(x.v)
                        } else {
                            let e = (r / x.x).abs().log2().round() as i64;
                            if (r / x.x).abs() != (e as f64).exp2() {
                                sh.count("scale: not a power of two");
                            }
                            let v = sh.mul(x.v, sh.pow2(e));
                            Res::F(if (r < 0.0) != (x.x < 0.0) {
                                sh.neg(v)
                            } else {
                                v
                            })
                        }
                    }
                    Op::DivFmas => {
                        let (Some(x), Some(z), Some(c)) = (g(sh, 1), g(sh, 2), g(sh, 3)) else {
                            continue;
                        };
                        let f = sh.add(sh.mul(x.v, z.v), c.v);
                        let fl = x.x * z.x + c.x;
                        let e = if fl == 0.0 || r == 0.0 || !r.is_finite() {
                            0
                        } else {
                            let e = (r / fl).abs().log2().round() as i64;
                            if e.abs() < 16 {
                                0
                            } else {
                                64 * e.signum()
                            }
                        };
                        alg(sh, &[x, z, c], sh.mul(f, sh.pow2(e)), r)
                    }
                    Op::Fixup(_) => {
                        let Some(x) = g(sh, 1) else { continue };
                        if x.x == r || (x.x.is_nan() && r.is_nan()) {
                            if x.public {
                                Res::Pub
                            } else {
                                Res::F(x.v)
                            }
                        } else {
                            sh.count("div_fixup: a special case");
                            Res::F(sh.oracle(0xF1, x.v))
                        }
                    }
                    _ => unreachable!(),
                };
                if sh.trace {
                    let ins_v: Vec<String> = (1..=3)
                        .filter_map(|k| g(sh, k))
                        .map(|i| format!("({},{}|{})", i.v.a, i.v.y, i.x))
                        .collect();
                    eprintln!(
                        "ff {} lane {l}: {} -> {res:?} ({r})",
                        ins.text,
                        ins_v.join(" ")
                    );
                }
                o.res[l] = res;
            }
            outs.push(o);
        }
        Op::Cvt(from, to) => {
            let sb = if from.bytes() == 2 {
                half_b0(ins, 0)
            } else {
                0
            };
            let db = if to.bytes() == 2 { half_b0(ins, 3) } else { 0 };
            let mut o = one(0, db, to.bytes());
            for l in lanes {
                let Some(x) = cx.get(sh, 1, 0, sb, from, l, true) else {
                    continue;
                };
                o.res[l] = if x.public { Res::Pub } else { Res::F(x.v) };
            }
            outs.push(o);
        }
        Op::CvtPk(from, to) => {
            let (b, wd) = match to {
                // the destination half: OPSEL[3], the list's last entry when shorter
                Ty::Small(_) => (
                    2 * ((crate::machine::cvt::hw_opsel(ins) >> 3) & 1) as usize,
                    1,
                ),
                _ => (0, 2),
            };
            let mut lo = one(0, b, wd);
            let mut hi = one(0, b + wd, wd);
            for l in lanes {
                let sb = |k: usize| {
                    if from.bytes() == 2 {
                        half_b0(ins, k - 1)
                    } else {
                        0
                    }
                };
                let (Some(x), Some(z)) = (
                    cx.get(sh, 1, 0, sb(1), from, l, true),
                    cx.get(sh, 2, 0, sb(2), from, l, true),
                ) else {
                    continue;
                };
                lo.res[l] = if x.public { Res::Pub } else { Res::F(x.v) };
                hi.res[l] = if z.public { Res::Pub } else { Res::F(z.v) };
            }
            outs.push(lo);
            outs.push(hi);
        }
        Op::Dot2(ty, cdst) => {
            let mut o = one(0, 0, 4);
            for l in lanes {
                // the operands' signs as the machine applies them
                let (Some([a0, a1]), Some([b0, b1])) =
                    (dot2_in(sh, cx, 1, ty, l), dot2_in(sh, cx, 2, ty, l))
                else {
                    continue;
                };
                let c = if cdst {
                    cx.get(sh, 0, 0, 0, Ty::F32, l, false)
                } else {
                    cx.get(sh, 3, 0, 0, Ty::F32, l, true)
                };
                let Some(c) = c else { continue };
                let v = sh.add(sh.add(sh.mul(a0.v, b0.v), sh.mul(a1.v, b1.v)), c.v);
                let r = cx.result(0, 0, Ty::F32, l);
                o.res[l] = alg(sh, &[a0, a1, b0, b1, c], v, r);
            }
            outs.push(o);
        }
        Op::Packed(kind, ty) => {
            let nsrc = match kind {
                Pk::Fma => 3,
                _ => 2,
            };
            for h in 0..2usize {
                let mut o = if ty == Ty::F32 {
                    one(h as u32, 0, 4)
                } else {
                    one(0, 2 * h, 2)
                };
                for l in lanes.clone() {
                    let mut v = Vec::with_capacity(3);
                    for i in 0..nsrc {
                        let sel = if h == 0 {
                            opsel(ins, "op_sel", i, 0)
                        } else {
                            opsel(ins, "op_sel_hi", i, 1)
                        };
                        let negb = if h == 0 {
                            list_at(ins, "neg_lo", i, 0)
                        } else {
                            list_at(ins, "neg_hi", i, 0)
                        };
                        let x = if ty == Ty::F32 {
                            cx.get(sh, i + 1, sel, 0, ty, l, false)
                        } else {
                            cx.get(sh, i + 1, 0, 2 * sel, ty, l, false)
                        };
                        let Some(mut x) = x else { break };
                        if negb != 0 {
                            x = neg(sh, x);
                        }
                        v.push(x);
                    }
                    if v.len() < nsrc {
                        continue;
                    }
                    let r = if ty == Ty::F32 {
                        cx.result(h, 0, ty, l)
                    } else {
                        cx.result(0, 2 * h, ty, l)
                    };
                    o.res[l] = match kind {
                        Pk::Add => alg(sh, &v, sh.add(v[0].v, v[1].v), r),
                        Pk::Mul => alg(sh, &v, sh.mul(v[0].v, v[1].v), r),
                        Pk::Fma => alg(sh, &v, sh.add(sh.mul(v[0].v, v[1].v), v[2].v), r),
                        Pk::Sel => select(sh, &v, r),
                    };
                }
                outs.push(o);
            }
        }
        Op::Mix(out) => {
            let mut o = match out {
                MixOut::F32 => one(0, 0, 4),
                MixOut::Lo => one(0, 0, 2),
                MixOut::Hi => one(0, 2, 2),
            };
            for l in lanes {
                let mut v = Vec::with_capacity(3);
                for i in 0..3 {
                    let x = if opsel(ins, "op_sel_hi", i, 0) != 0 {
                        cx.get(sh, i + 1, 0, half_b0(ins, i), Ty::F16, l, false)
                    } else {
                        cx.get(sh, i + 1, 0, 0, Ty::F32, l, false)
                    };
                    let Some(mut x) = x else { break };
                    let op = &ins.operands[i + 1];
                    if op.abs || list_at(ins, "neg_hi", i, 0) != 0 {
                        x = abs(sh, x);
                    }
                    if op.neg || list_at(ins, "neg_lo", i, 0) != 0 {
                        x = neg(sh, x);
                    }
                    v.push(x);
                }
                if v.len() < 3 {
                    continue;
                }
                let (rty, rb) = match out {
                    MixOut::F32 => (Ty::F32, 0),
                    MixOut::Lo => (Ty::F16, 0),
                    MixOut::Hi => (Ty::F16, 2),
                };
                let r = cx.result(0, rb, rty, l);
                o.res[l] = alg(sh, &v, sh.add(sh.mul(v[0].v, v[1].v), v[2].v), r);
            }
            outs.push(o);
        }
        Op::CvtScale {
            down,
            pk,
            wide,
            bf8,
        } => {
            let hw = crate::machine::cvt::hw_opsel(ins);
            let small = small_fmt(sh, bf8);
            // The scale: operand 2 (two-source forms) or 3 (pk down from f32).
            let sk = if down && wide == Ty::F32 { 3 } else { 2 };
            let scale_of = |l: usize| -> i64 {
                let bits = cx.raw(sk, 0, l).map_or(0x3F80_0000, |(b, _)| b);
                i64::from((bits >> 23) & 0xFF) - 127
            };
            if down {
                let b = 2 * ((hw >> 3) & 1) as usize;
                let mut lo = one(0, b, 1);
                let mut hi = one(0, b + 1, 1);
                for l in lanes {
                    let f = sh.pow2(-scale_of(l));
                    let (x, z) = if wide == Ty::F32 {
                        (
                            cx.get(sh, 1, 0, 0, wide, l, true),
                            cx.get(sh, 2, 0, 0, wide, l, true),
                        )
                    } else {
                        (
                            cx.get(sh, 1, 0, 0, wide, l, false),
                            cx.get(sh, 1, 0, 2, wide, l, false),
                        )
                    };
                    let (Some(x), Some(z)) = (x, z) else { continue };
                    lo.res[l] = if x.public {
                        Res::Pub
                    } else {
                        Res::F(sh.mul(x.v, f))
                    };
                    hi.res[l] = if z.public {
                        Res::Pub
                    } else {
                        Res::F(sh.mul(z.v, f))
                    };
                }
                outs.push(lo);
                outs.push(hi);
            } else {
                let (srcb, n) = if pk {
                    (2 * (hw & 1) as usize, 2)
                } else {
                    ((hw & 3) as usize, 1)
                };
                let mut os: Vec<Out> = (0..n)
                    .map(|i| match wide {
                        Ty::F32 => one(i as u32, 0, 4),
                        _ if pk => one(0, 2 * i, 2),
                        _ => one(0, 2 * ((hw >> 3) & 1) as usize, 2),
                    })
                    .collect();
                for l in lanes {
                    let f = sh.pow2(scale_of(l));
                    for (i, o) in os.iter_mut().enumerate() {
                        let Some(x) = cx.get(sh, 1, 0, srcb + i, small, l, false) else {
                            continue;
                        };
                        o.res[l] = if x.public {
                            Res::Pub
                        } else {
                            Res::F(sh.mul(x.v, f))
                        };
                    }
                }
                outs.extend(os);
            }
        }
        Op::Matrix
        | Op::Bits(_)
        | Op::MovS
        | Op::ISel { .. }
        | Op::BiasAdd
        | Op::Shift
        | Op::Publicize
        | Op::ToInt
        | Op::FromInt { .. }
        | Op::Sdwa
        | Op::F64(_) => {}
    }
    Ok(outs)
}

/// Writes the results' tags into the destination, lanes of `mask`.
fn write(w: &mut Wave, dst: &Operand, outs: &[Out], mask: u64) {
    let mut dws: Vec<u32> = outs.iter().map(|o| o.d).collect();
    dws.sort_unstable();
    dws.dedup();
    for d in dws {
        let Ok(cur) = w.vread(dst, d) else { continue };
        let mut tags: Vec<Lane> = cur.tags(w.w).to_vec();
        let mut m = 0u64;
        for o in outs.iter().filter(|o| o.d == d) {
            for (l, r) in o.res.iter().enumerate() {
                if mask >> l & 1 == 0 {
                    continue;
                }
                match r {
                    Res::Keep => continue,
                    Res::Pub => {
                        for i in 0..o.wd {
                            tags[l][o.b0 + i] = 0;
                        }
                    }
                    Res::F(v) => {
                        for i in 0..o.wd {
                            tags[l][o.b0 + i] = enc(*v, i, o.wd);
                        }
                    }
                }
                m |= 1 << l;
            }
        }
        if m != 0 {
            w.set_vtags(dst, d, &tags, m);
        }
    }
}

/// `v_cvt_i32_f32` / `v_cvt_f32_[iu]32` (see [`Op::ToInt`], [`Op::FromInt`]).
fn int_cvt(sh: &mut Shadow, w: &mut Wave, ins: &Ins, snap: &Snap) -> Result<(), EmuError> {
    let Some(dst) = ins.operands.first() else {
        return Ok(());
    };
    let dst = Operand {
        base: dst.base.clone(),
        neg: false,
        abs: false,
    };
    if !matches!(&dst.base, Base::Reg(f, _, _) if f == "v") {
        return Ok(());
    }
    let Some(src) = snap.ops.get(1).and_then(|o| o.first()) else {
        return Ok(());
    };
    let mask = snap.exec & lanemask(w.w);
    let Ok(cur) = w.vread(&dst, 0) else {
        return Ok(());
    };
    let mut tags: Vec<Lane> = cur.tags(w.w).to_vec();
    let o = &ins.operands[1];
    for l in (0..w.w).filter(|l| mask >> l & 1 != 0) {
        let (v, public) = match snap.op {
            Op::ToInt => {
                // the source as the machine reads it: |x| then -x
                let x = f64::from(f32::from_bits(src.v[l]));
                let m = if o.abs { x.abs() } else { x };
                let m = if o.neg { -m } else { m };
                let (v, p) = sh.value_of(&src.tag(l), src.v[l], 0, Ty::F32, false);
                if p {
                    (v, true)
                } else if !(m.is_finite()
                    && m.trunc() >= -2147483648.0
                    && m.trunc() <= 2147483647.0)
                {
                    // NaN, an infinity or out of range: the machine's result
                    // is no rounding of the value (0, a clamp)
                    sh.count(&format!(
                        "conversion: float-to-int not finite or out of range: {}",
                        ins.canon
                    ));
                    (
                        sh.oracle(
                            0xC71,
                            Fv {
                                a: u64::from(src.v[l]),
                                y: l as u64,
                            },
                        ),
                        false,
                    )
                } else {
                    // a finite in-range value: its truncation toward zero is
                    // the rounding the shadow elides (quantization)
                    let v = if o.abs && x < 0.0 { sh.neg(v) } else { v };
                    let v = if o.neg { sh.neg(v) } else { v };
                    sh.note_int(v, m.trunc() as i64);
                    (v, false)
                }
            }
            Op::FromInt { signed } => sh.int_value(&src.tag(l), src.v[l], 0, 4, signed),
            _ => return Ok(()),
        };
        tags[l] = if public {
            [0; 4]
        } else {
            std::array::from_fn(|i| enc(v, i, 4))
        };
    }
    w.set_vtags(&dst, 0, &tags, mask);
    Ok(())
}

/// A bitwise op with a public mask on field data (see [`Op::Bits`]).
fn bits(sh: &mut Shadow, w: &mut Wave, ins: &Ins, snap: &Snap, k: BitOp) -> Result<(), EmuError> {
    let Some(dst) = ins.operands.first() else {
        return Ok(());
    };
    let dst = Operand {
        base: dst.base.clone(),
        neg: false,
        abs: false,
    };
    if !matches!(&dst.base, Base::Reg(f, _, _) if f == "v" || f == "vh") {
        return Ok(());
    }
    let ww = w.w;
    let mut mask = snap.exec & lanemask(ww);
    // a DPP form: src0 from its routed lane, the lanes the row and bank masks write
    let dpp = ins.canon.ends_with(".dpp");
    let mut route: [Option<usize>; MAX_W] = std::array::from_fn(Some);
    let mut bound = false;
    if dpp {
        let fi = list_at(ins, "fi", 0, 0) != 0;
        bound = list_at(ins, "bound_ctrl", 0, 0) != 0;
        for (l, r) in route.iter_mut().enumerate().take(ww) {
            *r = dpp_source(ins, l, ww)?.filter(|s| *s < ww && (fi || snap.exec >> s & 1 != 0));
        }
        mask = dpp_writes(ins, snap.exec, ww);
    }
    // a word whose tags carry no field value but zero (or none): dropping it
    // is the field's identity
    let field_zero = |t: &Lane| {
        t.iter()
            .all(|x| super::dec(*x).is_none_or(|(v, _, _)| v == Fv { a: 0, y: 0 }))
    };
    let Ok(cur) = w.vread(&dst, 0) else {
        return Ok(());
    };
    let mut tags: Vec<Lane> = cur.tags(ww).to_vec();
    let (Some(x0), Some(x1)) = (
        snap.ops.get(1).and_then(|o| o.first()),
        snap.ops.get(2).and_then(|o| o.first()),
    ) else {
        return Ok(());
    };
    for l in (0..ww).filter(|l| mask >> l & 1 != 0) {
        // (value, tags) of each source in this lane; src0 routed: an invalid
        // source is bound_ctrl's zero, or (without it) the lane keeps its
        // destination, value and tags
        let s0 = match route[l] {
            Some(r) => (x0.v[r], x0.tag(r)),
            None if bound => (0, [0; 4]),
            None => continue,
        };
        let s1 = (x1.v[l], x1.tag(l));
        let has = |t: &Lane| t.iter().any(|x| *x != 0);
        // or / xor with an all-zero word is the other operand: the field's
        // identity when the zero word's field value is zero (or it has
        // none); else the machine's pick, counted (the comparison is then
        // inconclusive)
        if k != BitOp::And && (s0.0 == 0 || s1.0 == 0) && (has(&s0.1) || has(&s1.1)) {
            let (keep, drop) = if s0.0 == 0 && (s1.0 != 0 || field_zero(&s0.1)) {
                (s1.1, s0.1)
            } else {
                (s0.1, s1.1)
            };
            if !field_zero(&drop) {
                sh.count(&format!(
                    "bits: a zero word with a nonzero field value dropped: {}",
                    ins.canon
                ));
            }
            tags[l] = keep;
            continue;
        }
        let ((sv, t), m) = match (has(&s0.1), has(&s1.1)) {
            (true, false) => (s0, s1.0),
            (false, true) => (s1, s0.0),
            (false, false) => continue,
            (true, true) => {
                if k != BitOp::And {
                    if let Some(t) = disjoint(s0.1, s0.0, s1.1, s1.0) {
                        tags[l] = t;
                        continue;
                    }
                }
                if [s0.1, s1.1]
                    .iter()
                    .any(|t| t.iter().any(|x| super::dec(*x).is_some()))
                {
                    sh.count(&format!("bits: two tagged operands: {}", ins.canon));
                }
                continue;
            }
        };
        let mut i = 0;
        while i < 4 {
            let Some((v, pos, wd)) = super::dec(t[i]) else {
                i += 1;
                continue;
            };
            let whole = pos == 0
                && i + wd <= 4
                && (1..wd).all(|j| super::dec(t[i + j]) == Some((v, j, wd)));
            if !whole {
                // A partial element: whole bytes kept or cleared move as bytes.
                let em = (m >> (8 * i)) & 0xFF;
                let keep = match k {
                    BitOp::Xor | BitOp::Or => em == 0,
                    BitOp::And => em == 0xFF,
                };
                tags[l][i] = if keep {
                    t[i]
                } else if k == BitOp::And && em == 0 {
                    0
                } else {
                    sh.count(&format!(
                        "bits: a mask inside a partial element: {}",
                        ins.canon
                    ));
                    t[i]
                };
                i += 1;
                continue;
            }
            let full: u64 = if wd >= 4 {
                0xFFFF_FFFF
            } else {
                (1u64 << (8 * wd)) - 1
            };
            let em = (u64::from(m) >> (8 * i)) & full;
            let sign = 1u64 << (8 * wd - 1);
            let negative = (u64::from(sv) >> (8 * i)) & sign != 0;
            let out = match (k, em) {
                (BitOp::Xor, 0) | (BitOp::Or, 0) => Some(Some(v)),
                (BitOp::And, e) if e == full => Some(Some(v)),
                (BitOp::And, 0) => Some(None),
                (BitOp::Xor, e) if e == sign => Some(Some(sh.neg(v))),
                (BitOp::And, e) if e == full ^ sign => {
                    Some(Some(if negative { sh.neg(v) } else { v }))
                }
                (BitOp::Or, e) if e == sign => Some(Some(if negative { v } else { sh.neg(v) })),
                _ => None,
            };
            match out {
                Some(Some(r)) => (0..wd).for_each(|j| tags[l][i + j] = enc(r, j, wd)),
                Some(None) => (0..wd).for_each(|j| tags[l][i + j] = 0),
                None => {
                    sh.count(&format!(
                        "bits: a mask not on a sign bit or whole bytes: {}",
                        ins.canon
                    ));
                    let r = sh.oracle(0xB175, v);
                    (0..wd).for_each(|j| tags[l][i + j] = enc(r, j, wd));
                }
            }
            i += wd;
        }
    }
    w.set_vtags(&dst, 0, &tags, mask);
    Ok(())
}

/// The integer ops on field data: selections over bit patterns, the
/// rounding bias add, shifts, and the rest made public.
fn int_ops(sh: &mut Shadow, w: &mut Wave, ins: &Ins, snap: &Snap) -> Result<(), EmuError> {
    let Some(dst) = ins.operands.first() else {
        return Ok(());
    };
    let dst = Operand {
        base: dst.base.clone(),
        neg: false,
        abs: false,
    };
    if !matches!(&dst.base, Base::Reg(f, _, _) if f == "v" || f == "vh") {
        return Ok(());
    }
    let ww = w.w;
    let dpp = ins.canon.ends_with(".dpp");
    let mut route = [None; MAX_W];
    let mut mask = snap.exec & lanemask(ww);
    let mut bound = false;
    if dpp {
        bound = list_at(ins, "bound_ctrl", 0, 0) != 0;
        let fi = list_at(ins, "fi", 0, 0) != 0;
        for (l, r) in route.iter_mut().enumerate().take(ww) {
            *r = dpp_source(ins, l, ww)?.filter(|s| *s < ww && (fi || snap.exec >> s & 1 != 0));
        }
        mask = dpp_writes(ins, snap.exec, ww);
    }
    let Ok(cur) = w.vread(&dst, 0) else {
        return Ok(());
    };
    let after = cur.v;
    let mut tags: Vec<Lane> = cur.tags(ww).to_vec();
    let cx = Ctx {
        snap,
        ins,
        w: ww,
        dpp,
        route,
        bound,
        after: vec![after],
    };
    let canon = ins.canon.trim_end_matches(".e64").trim_end_matches(".e32");
    let mut publicized = 0u64;
    for l in (0..ww).filter(|l| mask >> l & 1 != 0) {
        let tagged = |k: usize| {
            cx.raw(k, 0, l)
                .is_some_and(|(_, t)| t.iter().any(|x| *x != 0))
        };
        match snap.op {
            Op::ISel { half, n } => {
                let r = after[l];
                if half {
                    for h in 0..2 {
                        let rb = (r >> (16 * h)) & 0xFFFF;
                        let pick = (1..=n).find_map(|k| {
                            cx.raw(k, 0, l)
                                .filter(|(b, _)| (b >> (16 * h)) & 0xFFFF == rb)
                        });
                        match pick {
                            Some((_, t)) => {
                                tags[l][2 * h] = t[2 * h];
                                tags[l][2 * h + 1] = t[2 * h + 1];
                            }
                            None => {
                                tags[l][2 * h] = 0;
                                tags[l][2 * h + 1] = 0;
                                publicized += 1;
                            }
                        }
                    }
                } else {
                    let equal: Vec<Lane> = (1..=n)
                        .filter_map(|k| cx.raw(k, 0, l).filter(|(b, _)| *b == r).map(|(_, t)| t))
                        .collect();
                    if equal.iter().any(|t| *t != equal[0]) {
                        sh.count("select: a tie between different field values");
                    }
                    match (1..=n).find_map(|k| cx.raw(k, 0, l).filter(|(b, _)| *b == r)) {
                        Some((_, t)) => tags[l] = t,
                        None => {
                            tags[l] = [0; 4];
                            publicized += 1;
                        }
                    }
                }
            }
            Op::BiasAdd => {
                // a carry-out add's operand 1 is its carry destination
                let first = if canon.contains(".co.") { 2 } else { 1 };
                let srcs: Vec<usize> = (first..ins.operands.len())
                    .filter(|k| cx.raw(*k, 0, l).is_some())
                    .collect();
                // the f32 operand: whole f32 tags; the rest a bias below 2^16 whatever its
                // tags (the rounding bit an RNE takes from the f32 is one): the high half
                // then holds the f32 rounded at most one bf16 ulp away, which the
                // truncating read charges
                let whole_f32 = |k: usize| {
                    cx.raw(k, 0, l).is_some_and(|(_, t)| {
                        super::dec(t[0]).is_some_and(|(v, p, wd)| {
                            p == 0 && wd == 4 && (1..4).all(|j| super::dec(t[j]) == Some((v, j, 4)))
                        })
                    })
                };
                let wholes: Vec<usize> = srcs.iter().copied().filter(|k| whole_f32(*k)).collect();
                let fields: Vec<usize> = if wholes.len() == 1 {
                    wholes.clone()
                } else {
                    srcs.iter().copied().filter(|k| tagged(*k)).collect()
                };
                let bias: u64 = srcs
                    .iter()
                    .filter(|k| !fields.contains(k))
                    .map(|k| u64::from(cx.raw(*k, 0, l).map_or(0, |(b, _)| b)))
                    .sum();
                let whole = wholes.len() == 1 && fields.len() == 1;
                if whole && bias < 0x1_0000 {
                    let t = cx.raw(fields[0], 0, l).map_or([0; 4], |(_, t)| t);
                    tags[l] = [0, 0, t[2], t[3]];
                } else if fields.is_empty() {
                    continue;
                } else {
                    tags[l] = [0; 4];
                    publicized += 1;
                }
            }
            Op::Shift => {
                let amt = |k: usize| cx.raw(k, 0, l).map_or(0, |(b, _)| b & 31);
                // |x| of an f16 or f32 element by extracting all but its sign bit
                // (bfe x, 8k, 15 or 31): the element's absolute value, moved down
                if canon == "v.bfe.u32" && amt(2) % 8 == 0 && matches!(amt(3), 15 | 31) {
                    let (wd, b0) = ((amt(3) as usize + 1) / 8, amt(2) as usize / 8);
                    if b0 + wd <= 4 {
                        let (bits, t) = cx.raw(1, 0, l).unwrap_or((0, [0; 4]));
                        match Shadow::read_elt(&t, bits, b0, wd) {
                            super::Elt::Pub => {
                                tags[l] = [0; 4];
                                continue;
                            }
                            super::Elt::F(v) => {
                                let neg = (bits >> (8 * (b0 + wd) - 1)) & 1 != 0;
                                let v = if neg { sh.neg(v) } else { v };
                                tags[l] =
                                    std::array::from_fn(|i| if i < wd { enc(v, i, wd) } else { 0 });
                                continue;
                            }
                            super::Elt::Opaque(_) => {}
                        }
                    }
                }
                let bytewise = match canon {
                    "v.lshrrev.b32" | "v.lshlrev.b32" | "v.ashrrev.i32" => amt(1) % 8 == 0,
                    "v.bfe.u32" | "v.bfe.i32" => amt(2) % 8 == 0 && amt(3) % 8 == 0,
                    "v.alignbit.b32" => amt(3) % 8 == 0,
                    _ => amt(2) % 8 == 0,
                };
                if !bytewise && tags[l].iter().any(|x| *x != 0) {
                    tags[l] = [0; 4];
                    publicized += 1;
                }
            }
            _ => {
                if tags[l].iter().any(|x| *x != 0) || (1..ins.operands.len()).any(tagged) {
                    tags[l] = [0; 4];
                    publicized += 1;
                }
            }
        }
    }
    if publicized > 0 {
        *sh.stats.entry(format!("publicized: {canon}")).or_default() += 1;
    }
    w.set_vtags(&dst, 0, &tags, mask);
    Ok(())
}

/// An SDWA form's tags: each source's selected byte or word moved to the
/// bottom (selects 0-3 a byte, 4-5 a word, 6 the dword), the op, then the
/// destination select (DST_UNUSED 2 keeps the other bytes).
fn sdwa(sh: &mut Shadow, w: &mut Wave, ins: &Ins, snap: &Snap) -> Result<(), EmuError> {
    let Some(dst) = ins.operands.first() else {
        return Ok(());
    };
    let dst = Operand {
        base: dst.base.clone(),
        neg: false,
        abs: false,
    };
    if !matches!(&dst.base, Base::Reg(f, _, _) if f == "v") {
        return Ok(());
    }
    let int = |name: &str, d: i128| match ins.field(name) {
        Some(crate::Field::Int(v)) => *v,
        _ => d,
    };
    let canon = ins.canon.trim_end_matches(".sdwa");
    let ww = w.w;
    let mask = snap.exec & lanemask(ww);
    let Ok(cur) = w.vread(&dst, 0) else {
        return Ok(());
    };
    let old = cur.tags(ww).to_vec();
    let mut tags = old.clone();
    let pick = |t: Lane, v: u32, sel: i128| -> (Lane, u32) {
        match sel {
            0..=3 => {
                let b = sel as usize;
                ([t[b], 0, 0, 0], (v >> (8 * b)) & 0xFF)
            }
            4 | 5 => {
                let h = (sel - 4) as usize;
                ([t[2 * h], t[2 * h + 1], 0, 0], (v >> (16 * h)) & 0xFFFF)
            }
            _ => (t, v),
        }
    };
    let (dsel, unused) = (int("dst_sel", 6), int("dst_unused", 0));
    let mut publicized = false;
    for l in (0..ww).filter(|l| mask >> l & 1 != 0) {
        let src = |k: usize| -> (Lane, u32) {
            let s = snap.ops.get(k).and_then(|o| o.first());
            let (v, t) = s.map_or((0, [0; 4]), |s| (s.v[l], s.tag(l)));
            pick(t, v, int(&format!("src{}_sel", k - 1), 6))
        };
        let (t0, v0) = src(1);
        let r: Option<Lane> = match canon {
            "v.mov.b32" => Some(t0),
            "v.lshlrev.b32" | "v.lshrrev.b32" => {
                let (t1, _) = src(2);
                let a = (v0 & 31) as usize;
                if a % 8 != 0 {
                    None
                } else {
                    let k = a / 8;
                    Some(std::array::from_fn(|i| {
                        if canon == "v.lshlrev.b32" {
                            if i >= k {
                                t1[i - k]
                            } else {
                                0
                            }
                        } else if i + k < 4 {
                            t1[i + k]
                        } else {
                            0
                        }
                    }))
                }
            }
            "v.cndmask.b32" => {
                // the mask's bit (VCC, or the operand naming it) picks src1
                let (t1, _) = src(2);
                let bit = snap
                    .ops
                    .get(3)
                    .and_then(|o| o.get(l / 32))
                    .map(|s| (s.v[l] >> (l % 32)) & 1 != 0);
                match bit {
                    Some(b) => Some(if b { t1 } else { t0 }),
                    None => {
                        // no mask operand read: follow the value it wrote
                        let (_, v1) = src(2);
                        if cur.v[l] == v1 && cur.v[l] == v0 && t0 != t1 {
                            sh.count("select: a tie between different field values");
                        }
                        Some(if cur.v[l] == v1 { t1 } else { t0 })
                    }
                }
            }
            "v.or.b32" | "v.xor.b32" => {
                let (t1, v1) = src(2);
                disjoint(t0, v0, t1, v1)
            }
            "v.cvt.f32.f16" => match Shadow::read_elt(&t0, v0, 0, 2) {
                super::Elt::Pub => Some([0; 4]),
                super::Elt::F(v) => Some(std::array::from_fn(|i| enc(v, i, 4))),
                super::Elt::Opaque(_) => None,
            },
            _ => None,
        };
        let Some(r) = r else {
            publicized = true;
            tags[l] = [0; 4];
            continue;
        };
        let (off, n) = match dsel {
            0..=3 => (dsel as usize, 1),
            4 | 5 => (2 * (dsel as usize - 4), 2),
            _ => (0, 4),
        };
        let mut t = if unused == 2 { old[l] } else { [0; 4] };
        t[off..off + n].copy_from_slice(&r[..n]);
        tags[l] = t;
    }
    if publicized {
        *sh.stats
            .entry(format!("publicized: {}", ins.canon))
            .or_default() += 1;
    }
    w.set_vtags(&dst, 0, &tags, mask);
    Ok(())
}

/// The tags of `x | y` (or `x ^ y`) when no byte is set in both: each byte
/// moves from the operand where it is tagged or non-zero (a packing of
/// two halves, say); none when a byte is in both.
fn disjoint(t0: Lane, v0: u32, t1: Lane, v1: u32) -> Option<Lane> {
    let mut out = [0; 4];
    for i in 0..4 {
        let b0 = t0[i] != 0 || (v0 >> (8 * i)) & 0xFF != 0;
        let b1 = t1[i] != 0 || (v1 >> (8 * i)) & 0xFF != 0;
        if b0 && b1 {
            return None;
        }
        out[i] = if b0 { t0[i] } else { t1[i] };
    }
    Some(out)
}

/// One f64 operand of lane `l`: its field value and whether it is public
/// (none: opaque, counted).
fn f64_in(sh: &mut Shadow, ins: &Ins, snap: &Snap, k: usize, l: usize) -> Option<(Fv, bool, f64)> {
    let o = ins.operands.get(k)?;
    let (x, tl, th) = match &o.base {
        Base::Literal(bits, text) => {
            let x = text
                .parse::<f64>()
                .unwrap_or_else(|_| f64::from_bits(u64::from(*bits) << 32));
            (x, [0; 4], [0; 4])
        }
        _ => {
            let d = snap.ops.get(k)?;
            let (lo, hi) = (d.first()?, d.get(1)?);
            let x = f64::from_bits(u64::from(hi.v[l]) << 32 | u64::from(lo.v[l]));
            (x, lo.tag(l), hi.tag(l))
        }
    };
    let (mut v, public) = if tl.iter().chain(th.iter()).all(|t| *t == 0) {
        // a literal (or declared data) may stand for a named constant; any other
        // public f64 is its exact value
        let lit = matches!(o.base, Base::Literal(..))
            || (f64::from(x as f32) == x && sh.declare(&[0; 4], (x as f32).to_bits()));
        let v = if lit && f64::from(x as f32) == x {
            sh.constant((x as f32).to_bits())
        } else {
            sh.embed(x)
        };
        (v, true)
    } else {
        let d0 = super::dec(tl[0]);
        let ok = d0.is_some_and(|(v, _, wd)| {
            wd == 8
                && (0..4).all(|i| {
                    super::dec(tl[i]) == Some((v, i, 8)) && super::dec(th[i]) == Some((v, 4 + i, 8))
                })
        });
        if !ok {
            sh.count(&format!(
                "f64: an operand that is no whole f64: {}",
                ins.canon
            ));
            return None;
        }
        (d0?.0, false)
    };
    let mut x = x;
    if o.abs && x.is_sign_negative() {
        v = sh.neg(v);
        x = -x;
    }
    if o.neg {
        v = sh.neg(v);
        x = -x;
    }
    Some((v, public, x))
}

/// The tags of a binary64 operation ([`F64k`]).
fn f64_op(sh: &mut Shadow, w: &mut Wave, ins: &Ins, snap: &Snap, k: F64k) -> Result<(), EmuError> {
    let Some(dst) = ins.operands.first() else {
        return Ok(());
    };
    let dst = Operand {
        base: dst.base.clone(),
        neg: false,
        abs: false,
    };
    if !matches!(&dst.base, Base::Reg(f, _, _) if f == "v") {
        return Ok(());
    }
    let ww = w.w;
    let mask = snap.exec & lanemask(ww);
    let n_out = if k == F64k::ToF32 { 1 } else { 2 };
    let mut tags: Vec<Vec<Lane>> = vec![vec![[0; 4]; ww]; n_out];
    for l in (0..ww).filter(|l| mask >> l & 1 != 0) {
        let r: Option<(Fv, bool)> = (|| match k {
            F64k::FromF32 => {
                let s = snap.ops.get(1)?.first()?;
                let lit = matches!(ins.operands[1].base, Base::Literal(..));
                let (mut v, p) = sh.value_of(&s.tag(l), s.v[l], 0, Ty::F32, lit);
                let o = &ins.operands[1];
                let x = f64::from(f32::from_bits(s.v[l]));
                if o.abs && x.is_sign_negative() {
                    v = sh.neg(v);
                }
                if o.neg {
                    v = sh.neg(v);
                }
                Some((v, p))
            }
            F64k::ToF32 | F64k::Rcp | F64k::Rsq | F64k::Sqrt => {
                let (v, p, _) = f64_in(sh, ins, snap, 1, l)?;
                Some(match k {
                    F64k::ToF32 => (v, p),
                    _ if p => (v, true),
                    F64k::Rcp => (sh.inv(v).unwrap_or_else(|| sh.nonfinite()), false),
                    F64k::Rsq => (sh.oracle(1, v), false),
                    _ => {
                        let h = sh.oracle(1, v);
                        (sh.inv(h).unwrap_or(h), false)
                    }
                })
            }
            F64k::Add | F64k::Mul => {
                let (x, px, _) = f64_in(sh, ins, snap, 1, l)?;
                let (z, pz, _) = f64_in(sh, ins, snap, 2, l)?;
                let v = if k == F64k::Add {
                    sh.add(x, z)
                } else {
                    sh.mul(x, z)
                };
                Some((v, px && pz))
            }
            F64k::Fma => {
                let (x, px, _) = f64_in(sh, ins, snap, 1, l)?;
                let (z, pz, _) = f64_in(sh, ins, snap, 2, l)?;
                let (c, pc, _) = f64_in(sh, ins, snap, 3, l)?;
                Some((sh.add(sh.mul(x, z), c), px && pz && pc))
            }
        })();
        match r {
            Some((_, true)) => {}
            Some((v, false)) => {
                // (an f64 cannot hold a symbolic log: a random value instead)
                let v = if n_out == 2 && super::is_log(v) {
                    sh.count("f64: a symbolic log");
                    sh.oracle(0xF64, v)
                } else {
                    v
                };
                for (d, t) in tags.iter_mut().enumerate() {
                    t[l] = if n_out == 1 {
                        std::array::from_fn(|i| enc(v, i, 4))
                    } else {
                        std::array::from_fn(|i| enc(v, 4 * d + i, 8))
                    };
                }
            }
            None => {
                let v = sh.oracle(0xF64, Fv { a: l as u64, y: 0 });
                for (d, t) in tags.iter_mut().enumerate() {
                    t[l] = if n_out == 1 {
                        std::array::from_fn(|i| enc(v, i, 4))
                    } else {
                        std::array::from_fn(|i| enc(v, 4 * d + i, 8))
                    };
                }
            }
        }
    }
    for (d, t) in tags.iter().enumerate() {
        w.set_vtags(&dst, d as u32, t, mask);
    }
    Ok(())
}

/// Dot2 operand bits as the machine reads them (the operand's own
/// modifiers, then `neg_lo` / `neg_hi`, or `v_dot2c_*`'s NEG and ABS on the
/// low and high halves).
fn dot2_bits(ins: &Ins, k: usize, raw: u32) -> u32 {
    let o = &ins.operands[k];
    let c = ins.canon.trim_end_matches(".e64").trim_end_matches(".e32");
    if c.starts_with("v.dot2c.") {
        let m = (if o.neg { 0x0000_8000 } else { 0 }) | (if o.abs { 0x8000_0000 } else { 0 });
        return raw ^ m;
    }
    let mut b = raw;
    if o.abs {
        b &= 0x7FFF_FFFF;
    }
    if o.neg {
        b ^= 0x8000_0000;
    }
    let i = k - 1;
    let m = (if list_at(ins, "neg_lo", i, 0) & 1 != 0 {
        0x0000_8000
    } else {
        0
    }) | (if list_at(ins, "neg_hi", i, 0) & 1 != 0 {
        0x8000_0000
    } else {
        0
    });
    b ^ m
}

/// A dot2 operand's two elements: value, field value with the sign the
/// machine's bits give it, public.
fn dot2_in(sh: &mut Shadow, cx: &Ctx<'_>, k: usize, ty: Ty, l: usize) -> Option<[In; 2]> {
    let (raw, t) = cx.raw(k, 0, l)?;
    let bits = dot2_bits(cx.ins, k, raw);
    let mut out = [In {
        v: Fv { a: 0, y: 0 },
        public: true,
        x: 0.0,
    }; 2];
    for (h, o) in out.iter_mut().enumerate() {
        let (v, public) = sh.value_of(&t, raw, 2 * h, ty, false);
        let flipped = ((raw ^ bits) >> (16 * h + 15)) & 1 != 0;
        *o = In {
            v: if flipped { sh.neg(v) } else { v },
            public,
            x: ty.value((bits >> (16 * h)) & 0xFFFF),
        };
    }
    Some(out)
}

/// The small format of an fp8 / bf8 op on this target.
fn small_fmt(sh: &Shadow, bf8: bool) -> Ty {
    Ty::Small(match (bf8, sh.fnuz) {
        (false, false) => Small::E4M3,
        (true, false) => Small::E5M2,
        (false, true) => Small::E4M3Fnuz,
        (true, true) => Small::E5M2Fnuz,
    })
}

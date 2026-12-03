//! The field semantics of matrix ops: `D = C + Σ_k A·B` per output element
//! (scaled forms: times the public block scales), over the operand layouts
//! the value model uses (gfx1201 WMMA; CDNA MFMA through
//! [`crate::machine::mfma`]'s location maps).

use thin_target::Elem;

use super::{enc, Fv, Shadow, Snap, Ty};
use crate::machine::alu::list_at;
use crate::machine::mfma::{input_loc, output_loc};
use crate::machine::numbers::Small;
use crate::machine::wave::{Wave, MAX_W};
use crate::tags::Lane;
use crate::{Base, EmuError, Ins, Operand};

fn ty_of(e: Elem) -> Option<Ty> {
    Some(match e {
        Elem::F16 => Ty::F16,
        Elem::Bf16 => Ty::Bf16,
        Elem::F32 => Ty::F32,
        Elem::Fp8 => Ty::Small(Small::E4M3),
        Elem::Bf8 => Ty::Small(Small::E5M2),
        Elem::Fp8Fnuz => Ty::Small(Small::E4M3Fnuz),
        Elem::Bf8Fnuz => Ty::Small(Small::E5M2Fnuz),
        _ => return None,
    })
}

/// Element `(lane, dword, bit lo)` of operand `k` as type `ty`: its tag value,
/// whether it is public, and its value.
fn eltx(
    sh: &mut Shadow,
    snap: &Snap,
    k: usize,
    lane: usize,
    dw: usize,
    lo: usize,
    ty: Ty,
) -> ((Fv, bool), f64) {
    let Some(op) = snap.ops.get(k) else {
        return ((Fv { a: 0, y: 0 }, true), 0.0);
    };
    let s = op.get(dw).or_else(|| op.first());
    let Some(s) = s else {
        return ((Fv { a: 0, y: 0 }, true), 0.0);
    };
    let bits = ty.bytes() * 8;
    let raw = if bits >= 32 {
        s.v[lane]
    } else {
        (s.v[lane] >> lo) & ((1u32 << bits) - 1)
    };
    (
        sh.value_of(&s.tag(lane), s.v[lane], lo / 8, ty, false),
        ty.value(raw),
    )
}

/// A matrix op the shadow does not model: its destination random (so the
/// outputs that depend on it mismatch), counted.
fn unmodelled(sh: &mut Shadow, w: &mut Wave, ins: &Ins, what: &str) -> Result<(), EmuError> {
    sh.count(&format!("matrix: {what}: {}", ins.canon));
    let Some(dst) = ins.operands.first() else {
        return Ok(());
    };
    let Base::Reg(f, r, n) = &dst.base else {
        return Ok(());
    };
    if !(f == "v" || f == "a") {
        return Ok(());
    }
    let dst = Operand {
        base: dst.base.clone(),
        neg: false,
        abs: false,
    };
    for d in 0..(*n).clamp(1, 16) {
        let v = sh.oracle(
            0x3A7,
            Fv {
                a: u64::from(*r + d),
                y: 0,
            },
        );
        let tags: Vec<Lane> = (0..w.w)
            .map(|l| {
                let v = sh.oracle(l as u64, v);
                std::array::from_fn(|i| enc(v, i, 4))
            })
            .collect();
        w.set_vtags(&dst, d, &tags, w.all());
    }
    Ok(())
}

/// An integer matrix output: the field sum while every checked sum (the
/// exact integers, at the points where the machine wraps or saturates)
/// fits in 32 bits, its integer noted ([`Shadow::note_int`]); else counted,
/// a placeholder value (a wrapped or saturated sum is no integer's field
/// value).
fn int_out(
    sh: &mut Shadow,
    ins: &Ins,
    acc: Fv,
    public: bool,
    sums: &[f64],
    lane: usize,
    dw: usize,
) -> Option<Fv> {
    if public {
        return None;
    }
    let fits = |x: &f64| (-2147483648.0..=2147483647.0).contains(x);
    if !sums.iter().all(fits) {
        sh.count(&format!(
            "matrix: integer sum wraps or saturates: {}",
            ins.canon
        ));
        return Some(sh.oracle(
            0x1F7,
            Fv {
                a: lane as u64,
                y: dw as u64,
            },
        ));
    }
    sh.note_int(acc, *sums.last().unwrap_or(&0.0) as i64);
    Some(acc)
}

/// Recomputes a matrix op's destination tags.
pub fn apply(sh: &mut Shadow, w: &mut Wave, ins: &Ins, snap: &Snap) -> Result<(), EmuError> {
    let Some(form) = snap.form.as_ref() else {
        return unmodelled(sh, w, ins, "no form");
    };
    // f8f6f4 forms: A's format from cbsz, B's from blgp.
    let f8f6f4 = form.a == Elem::F8F6F4 || form.b == Elem::F8F6F4;
    let (ae, be) = if f8f6f4 {
        let pick = |k: &str| {
            u32::try_from(list_at(ins, k, 0, 0))
                .ok()
                .and_then(Elem::from_f8f6f4)
        };
        match (pick("cbsz"), pick("blgp")) {
            (Some(a), Some(b)) => (a, b),
            _ => return unmodelled(sh, w, ins, "f8f6f4 formats out of range"),
        }
    } else {
        (form.a, form.b)
    };
    // integer forms (int8 inputs, int32 accumulator): the field values of
    // integers ([`Shadow::int_value`]); the float path below with a stand-in type
    let ints = matches!(ae, Elem::I8 | Elem::Iu8)
        && matches!(be, Elem::I8 | Elem::Iu8)
        && form.d == Elem::I32;
    let stand = |e: Elem| {
        if ints {
            Some(if e == Elem::I32 {
                Ty::F32
            } else {
                Ty::Small(Small::E4M3)
            })
        } else {
            ty_of(e)
        }
    };
    let (Some(at), Some(bt), Some(dt)) = (stand(ae), stand(be), stand(form.d)) else {
        return unmodelled(sh, w, ins, "element types not modelled");
    };
    // iu8 (WMMA): neg_lo[i] makes source i signed; i8: signed
    let signed = |i: usize, e: Elem| e == Elem::I8 || list_at(ins, "neg_lo", i, 0) != 0;
    let (sa, sb) = (signed(0, ae), signed(1, be));
    let elt = |sh: &mut Shadow, k: usize, lane: usize, dw: usize, lo: usize, ty: Ty| {
        if !ints {
            return eltx(sh, snap, k, lane, dw, lo, ty);
        }
        let Some(s) = snap
            .ops
            .get(k)
            .and_then(|op| op.get(dw).or_else(|| op.first()))
        else {
            return ((Fv { a: 0, y: 0 }, true), 0.0);
        };
        let wd = if k == 3 { 4 } else { 1 };
        let sg = match k {
            1 => sa,
            2 => sb,
            _ => true,
        };
        // the machine's integer, beside its field value
        let raw = if wd == 4 {
            s.v[lane]
        } else {
            (s.v[lane] >> lo) & 0xFF
        };
        let num = match (wd, sg) {
            (4, _) => f64::from(raw as i32),
            (_, true) => f64::from(raw as u8 as i8),
            _ => f64::from(raw),
        };
        (sh.int_value(&s.tag(lane), s.v[lane], lo / 8, wd, sg), num)
    };
    if form.sparse {
        return unmodelled(sh, w, ins, "sparse form not modelled");
    }
    // Any field value in the sources at all? Else the result stays public.
    let tagged = (1..=3).any(|k| {
        snap.ops.get(k).is_some_and(|o| {
            o.iter()
                .any(|s| s.tagged && s.t.iter().any(|l| l.iter().any(|t| *t != 0)))
        })
    });
    let (m, n, k) = (form.m as usize, form.n as usize, form.k as usize);
    let blocks = form.blocks as usize;
    let dbits = form.d.bits() as usize;
    let ndw = form.dwords('d') as usize;
    let mut res: Vec<Vec<Option<Option<Fv>>>> = vec![vec![None; 2 * MAX_W]; ndw * 2];
    // res[dword*2 + half][lane]: Some(None) public, Some(Some(v)) field.
    let mut put = |dw: usize, at_bit: usize, lane: usize, r: Option<Fv>| {
        let half = if dbits == 16 { at_bit / 16 } else { 0 };
        res[dw * 2 + half][lane] = Some(r);
    };
    if form.wave == 32 {
        // gfx1201 WMMA: A[i][kk] from lane i + 16h, element kk - (K/2)h.
        let half = k / 2;
        let lo = [0, 1, 2].map(|i| list_at(ins, "neg_lo", i, 0) != 0);
        let hi = [0, 1, 2].map(|i| list_at(ins, "neg_hi", i, 0) != 0);
        let halves = matches!(form.a, Elem::F16 | Elem::Bf16);
        let loc = |idx: usize, kk: usize, bits: usize| {
            let (h, e) = (kk / half, kk % half);
            (idx + 16 * h, e * bits / 32, e * bits % 32, e)
        };
        let mut av = vec![(Fv { a: 0, y: 0 }, true); 16 * k];
        let mut bv = vec![(Fv { a: 0, y: 0 }, true); 16 * k];
        let (mut an, mut bn) = (vec![0.0; 16 * k], vec![0.0; 16 * k]);
        if tagged {
            for idx in 0..16 {
                for kk in 0..k {
                    let (la, da, ba, ea) = loc(idx, kk, at.bytes() * 8);
                    let (lb, db, bb, _) = loc(idx, kk, bt.bytes() * 8);
                    let ((mut x, xp), xn) = elt(sh, 1, la, da, ba, at);
                    let ((mut y, yp), yn) = elt(sh, 2, lb, db, bb, bt);
                    (an[idx * k + kk], bn[idx * k + kk]) = (xn, yn);
                    let negs = |side: usize| if ea % 2 == 0 { lo[side] } else { hi[side] };
                    if halves && negs(0) {
                        x = sh.neg(x);
                    }
                    if halves && negs(1) {
                        y = sh.neg(y);
                    }
                    av[idx * k + kk] = (x, xp);
                    bv[idx * k + kk] = (y, yp);
                }
            }
        }
        for i in 0..16 {
            for j in 0..16 {
                let (lane, e) = (j + 16 * (i / 8), i % 8);
                let (dw, atb) = (e * dbits / 32, e * dbits % 32);
                if !tagged {
                    put(dw, atb, lane, None);
                    continue;
                }
                let ((mut c, cp), cn) = elt(sh, 3, lane, dw, atb, dt);
                let cx = dt.value(
                    snap.ops[3]
                        .get(dw)
                        .or(snap.ops[3].first())
                        .map_or(0, |s| s.v[lane] >> atb),
                );
                if halves && hi[2] && cx.is_sign_negative() {
                    c = sh.neg(c);
                }
                if halves && lo[2] {
                    c = sh.neg(c);
                }
                let (acc, public) =
                    sh.dot(&av[i * k..(i + 1) * k], &bv[j * k..(j + 1) * k], (c, cp));
                let r = if ints {
                    // the machine wraps or saturates at each half of K
                    let part = |r: std::ops::Range<usize>| -> f64 {
                        r.map(|kk| an[i * k + kk] * bn[j * k + kk]).sum()
                    };
                    let h1 = cn + part(0..half);
                    int_out(sh, ins, acc, public, &[h1, h1 + part(half..k)], lane, dw)
                } else {
                    (!public).then_some(acc)
                };
                put(dw, atb, lane, r);
            }
        }
    } else {
        let cbsz = list_at(ins, "cbsz", 0, 0) as usize;
        let abid = list_at(ins, "abid", 0, 0) as usize;
        let blgp = list_at(ins, "blgp", 0, 0) as usize;
        if !f8f6f4 && (cbsz != 0 || abid != 0 || blgp != 0) {
            return unmodelled(sh, w, ins, "broadcast not modelled");
        }
        let (abits, bbits) = (ae.bits() as usize, be.bits() as usize);
        // a scale computed from the data (field values; inexact data) is not modelled
        if form.scaled {
            let bad = [4, 5].iter().any(|k| {
                snap.ops.get(*k).is_some_and(|o| {
                    o.iter().any(|s| {
                        s.tagged
                            && (0..w.w).any(|l| {
                                let t = s.tag(l);
                                t.iter().any(|x| super::dec(*x).is_some())
                            })
                    })
                })
            });
            if bad {
                return unmodelled(sh, w, ins, "a block scale from the data");
            }
        }
        // Scaled forms: public E8M0 scales per 32 of k, from operands 4, 5.
        let scale = |k_op: usize, sel: usize, row: usize, rows: usize, kk: usize| -> i64 {
            let Some(s) = snap.ops.get(k_op).and_then(|o| o.first()) else {
                return 0;
            };
            let byte = (s.v[(kk / 32) * rows + row] >> (8 * sel)) & 0xFF;
            i64::from(byte) - 127
        };
        let sel = |i: usize| {
            ((list_at(ins, "op_sel_hi", i, 0) as usize & 1) << 1)
                | (list_at(ins, "op_sel", i, 0) as usize & 1)
        };
        let mut av = vec![(Fv { a: 0, y: 0 }, true); m * k];
        let mut bv = vec![(Fv { a: 0, y: 0 }, true); n * k];
        let (mut an, mut bn) = (vec![0.0; m * k], vec![0.0; n * k]);
        for b in 0..blocks {
            if tagged {
                for i in 0..m {
                    for kk in 0..k {
                        let (da, la, ra) =
                            input_loc(m, k, blocks, i, kk, b, abits, false, false, 0, 0, 0);
                        let ((mut x, xp), xn) = elt(sh, 1, ra, da, la, at);
                        an[i * k + kk] = xn;
                        if form.scaled {
                            let s = scale(4, sel(0), i, m, kk);
                            x = sh.mul(x, sh.pow2(s));
                        }
                        av[i * k + kk] = (x, xp);
                    }
                }
                for j in 0..n {
                    for kk in 0..k {
                        let (db, lb, rb) =
                            input_loc(n, k, blocks, j, kk, b, bbits, false, false, 0, 0, 0);
                        let ((mut y, yp), yn) = elt(sh, 2, rb, db, lb, bt);
                        bn[j * k + kk] = yn;
                        if form.scaled {
                            let s = scale(5, sel(1), j, n, kk);
                            y = sh.mul(y, sh.pow2(s));
                        }
                        bv[j * k + kk] = (y, yp);
                    }
                }
            }
            for i in 0..m {
                for j in 0..n {
                    let (dw, lane) = output_loc(m, n, i, j, b, dbits);
                    if !tagged {
                        put(dw, 0, lane, None);
                        continue;
                    }
                    let (c, cn) = elt(sh, 3, lane, dw, 0, dt);
                    let (acc, public) = sh.dot(&av[i * k..(i + 1) * k], &bv[j * k..(j + 1) * k], c);
                    let r = if ints {
                        // the machine wraps the final sum to 32 bits
                        let sum = cn
                            + (0..k)
                                .map(|kk| an[i * k + kk] * bn[j * k + kk])
                                .sum::<f64>();
                        int_out(sh, ins, acc, public, &[sum], lane, dw)
                    } else {
                        (!public).then_some(acc)
                    };
                    put(dw, 0, lane, r);
                }
            }
        }
    }
    let Some(dst) = ins.operands.first() else {
        return Ok(());
    };
    let dst = Operand {
        base: dst.base.clone(),
        neg: false,
        abs: false,
    };
    if !matches!(&dst.base, Base::Reg(f, _, _) if f == "v" || f == "a") {
        return Ok(());
    }
    let wd = dbits / 8;
    for d in 0..ndw {
        let Ok(cur) = w.vread(&dst, d as u32) else {
            continue;
        };
        let mut tags: Vec<Lane> = cur.tags(w.w).to_vec();
        for half in 0..(4 / wd.min(4)).max(1) {
            let row = &res[d * 2 + half.min(1)];
            for l in 0..w.w {
                let Some(r) = row[l] else { continue };
                for i in 0..wd.min(4) {
                    tags[l][half * wd + i] = match r {
                        None => 0,
                        Some(v) => enc(v, i, wd),
                    };
                }
            }
        }
        w.set_vtags(&dst, d as u32, &tags, w.all());
    }
    Ok(())
}

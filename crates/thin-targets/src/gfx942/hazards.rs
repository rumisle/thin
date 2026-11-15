//! gfx942's hazard model: CDNA3 architectural wait-state rules, including
//! pass-count- and family-aware XDL / SMFMA / DGEMM / SMFMAC wait states.

use std::sync::OnceLock;

use thin_ir::{Instr, Operand, Reg, Snapshot};
use thin_passes::hazards::{Dep, DynamicStates, HazardModel, Rule, Side, States, Test};
use thin_target::{Elem, Flags, Kind};

use super::mfma_form;

/// The largest wait-state count among [`rules()`] (16-pass XDL -> VALU/VMEM/DS/SrcAB = 19).
pub const WINDOW: u32 = 19;

/// gfx942's hazard model.
pub struct Model;

impl HazardModel for Model {
    fn rules(&self) -> &[Rule] {
        rules()
    }
}

fn rules() -> &'static [Rule] {
    static RULES: OnceLock<Vec<Rule>> = OnceLock::new();
    RULES.get_or_init(build_rules)
}

/// Number of wait-state rules in gfx942's hazard table.
pub fn rule_count() -> u32 {
    rules().len() as u32
}

/// CDNA3 matrix execution pipeline family and hardware pass count (`2, 4, 8, 16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatClass {
    /// CDNA3 XDL pipeline (`f16`, `bf16`, `xf32`, `fp8`/`bf8`, `i8`, and all `v_smfmac_*`).
    Xdl(u32),
    /// Legacy SGEMM MAI pipeline (`f32`-input `v_mfma_f32_*_f32`).
    Smfma(u32),
    /// Double-precision DGEMM pipeline (`v_mfma_f64_*_f64`, `4` or `8` passes).
    Dgemm(u32),
}

impl MatClass {
    fn of(i: &Instr) -> Option<(MatClass, bool)> {
        let mf = mfma_form(&i.form().op)?;
        let p = mf.passes;
        let cls = if mf.d == Elem::F64 {
            MatClass::Dgemm(p)
        } else if mf.a == Elem::F32 {
            MatClass::Smfma(p)
        } else {
            MatClass::Xdl(p)
        };
        Some((cls, mf.sparse))
    }

    fn passes(self) -> u32 {
        match self {
            MatClass::Xdl(p) | MatClass::Smfma(p) | MatClass::Dgemm(p) => p,
        }
    }
}

fn no_late(_: &Snapshot, _: &Instr) -> u32 {
    0
}

fn is_dot(i: &Instr) -> bool {
    i.form().op.starts_with("v_dot")
}

fn valu_to_mat(_: &Snapshot, prev: &Instr, _: &Instr) -> u32 {
    if is_dot(prev) {
        0
    } else {
        2
    }
}

/// Matrix -> VALU RAW/WAW and Matrix -> Matrix non-SrcC (`SrcA`/`SrcB`/`Idx`) RAW.
fn mat_to_valu_or_ab(_: &Snapshot, prev: &Instr, _: &Instr) -> u32 {
    match MatClass::of(prev).map(|x| x.0) {
        Some(MatClass::Xdl(p)) => p + 3,
        Some(MatClass::Smfma(p)) => p + 2,
        Some(MatClass::Dgemm(4)) => 6,
        Some(MatClass::Dgemm(_)) => 11,
        None => 0,
    }
}

/// Matrix -> VMEM / DS RAW (`DGEMM` takes 9 / 18 states; `XDL` / `SMFMA` match VALU).
fn mat_to_mem(_: &Snapshot, prev: &Instr, _: &Instr) -> u32 {
    match MatClass::of(prev).map(|x| x.0) {
        Some(MatClass::Xdl(p)) => p + 3,
        Some(MatClass::Smfma(p)) => p + 2,
        Some(MatClass::Dgemm(4)) => 9,
        Some(MatClass::Dgemm(_)) => 18,
        None => 0,
    }
}

fn reg_extent(s: &Snapshot, r: &Reg) -> (char, u32, u32) {
    (r.file, s.phys(r), r.n)
}

/// Partial-overlap or cross-opcode `SrcC` wait states (`getMFMAOverlappedSrcCWaitStates`).
fn overlapped_src_c(prev: MatClass, cur: MatClass) -> u32 {
    match (prev, cur) {
        (MatClass::Smfma(_) | MatClass::Dgemm(_), MatClass::Xdl(_)) => 0,
        (MatClass::Dgemm(4), _) => 4,
        (MatClass::Dgemm(_), _) => 9,
        (MatClass::Smfma(p), _) => p,
        (MatClass::Xdl(p), _) => p + 1,
    }
}

/// Matrix -> Matrix `SrcC` RAW (`getMFMAReadWaitStates` with `IsSrcC = true`).
fn mat_to_src_c(s: &Snapshot, prev: &Instr, cur: &Instr) -> u32 {
    let (Some((p_cls, _)), Some((c_cls, c_sparse))) = (MatClass::of(prev), MatClass::of(cur))
    else {
        return 0;
    };
    let c_idx = if c_sparse { 0 } else { 3 };
    let full_reg = match (
        prev.ops().first().and_then(Operand::reg),
        cur.ops().get(c_idx).and_then(Operand::reg),
    ) {
        (Some(pd), Some(cc)) => reg_extent(s, pd) == reg_extent(s, cc),
        _ => false,
    };
    if full_reg {
        let base = if matches!((p_cls, c_cls), (MatClass::Dgemm(4), MatClass::Dgemm(4))) {
            4
        } else if p_cls.passes() == 2 {
            2
        } else {
            0
        };
        if prev.form().op == cur.form().op {
            base
        } else {
            base.max(overlapped_src_c(p_cls, c_cls))
        }
    } else {
        overlapped_src_c(p_cls, c_cls)
    }
}

/// Late `SrcC` read -> VALU/VMEM/DS write WAR (`SMFMAReadAsCWindow` on CDNA3: XDL only, `passes - 1`).
fn mat_src_c_late(_: &Snapshot, prev: &Instr) -> u32 {
    match MatClass::of(prev) {
        Some((MatClass::Xdl(p), false)) => p.saturating_sub(1),
        _ => 0,
    }
}

fn mat_src_c_war(s: &Snapshot, prev: &Instr, _: &Instr) -> u32 {
    mat_src_c_late(s, prev)
}

/// `v_mfma_f64_*` -> `v_fma_f64` / `v_fmac_f64` pipeline hazard (2 wait states regardless of regs).
fn dgemm_to_fma64(_: &Snapshot, prev: &Instr, cur: &Instr) -> u32 {
    if !matches!(MatClass::of(prev), Some((MatClass::Dgemm(_), _))) {
        return 0;
    }
    let op = cur.form().op.as_str();
    if op == "v_fma_f64" || op.starts_with("v_fmac_f64") {
        2
    } else {
        0
    }
}

fn dot_same_non_src_c(_: &Snapshot, prev: &Instr, cur: &Instr) -> u32 {
    if is_dot(prev) && prev.form().op == cur.form().op {
        3
    } else {
        0
    }
}

fn dot_diff(_: &Snapshot, prev: &Instr, cur: &Instr) -> u32 {
    if is_dot(prev) && prev.form().op != cur.form().op {
        3
    } else {
        0
    }
}

fn side(kinds: &[Kind], all: Flags, any: Flags, tests: &[Test]) -> Side {
    Side {
        kinds: kinds.to_vec(),
        all,
        any,
        tests: tests.to_vec(),
    }
}

fn rule(prev: Side, cur: Side, dep: Dep, states: u32) -> Rule {
    Rule {
        prev,
        cur,
        dep,
        states: States::Const(states),
    }
}

fn dyn_rule(
    prev: Side,
    cur: Side,
    dep: Dep,
    max: u32,
    pair: fn(&Snapshot, &Instr, &Instr) -> u32,
    late: fn(&Snapshot, &Instr) -> u32,
) -> Rule {
    Rule {
        prev,
        cur,
        dep,
        states: States::Dynamic(DynamicStates { max, pair, late }),
    }
}

/// CDNA3 architectural wait-state rules (AMD Instinct CDNA3 ISA Guide,
/// Chapter 4 "Program Organization / Wait States", cross-checked against
/// `GCNHazardRecognizers.cpp` and `llc -mcpu=gfx942`).
fn build_rules() -> Vec<Rule> {
    let valu = || side(&[Kind::Valu], Flags::NONE, Flags::NONE, &[]);
    let valu_or_mat = || side(&[Kind::Valu, Kind::Matrix], Flags::NONE, Flags::NONE, &[]);
    let mat = || side(&[Kind::Matrix], Flags::NONE, Flags::NONE, &[]);
    let vmem_ds = || side(&[Kind::Vmem, Kind::Ds], Flags::NONE, Flags::NONE, &[]);
    let valu_vmem_ds = || {
        side(
            &[Kind::Valu, Kind::Vmem, Kind::Ds],
            Flags::NONE,
            Flags::NONE,
            &[],
        )
    };
    vec![
        // 1. VALU writing SGPR/VCC -> VALU/Matrix reading it: 2 wait states (S_NOP 1).
        rule(
            side(
                &[Kind::Valu],
                Flags::NONE,
                Flags::NONE,
                &[Test::SgprValuDef],
            ),
            valu_or_mat(),
            Dep::Raw,
            2,
        ),
        // 1b. VALU writing SGPR -> VMEM/SMEM reading SGPR (SADDR/SRSRC/SOFFSET): 5 wait states (S_NOP 4).
        rule(
            side(
                &[Kind::Valu],
                Flags::NONE,
                Flags::NONE,
                &[Test::SgprValuDef],
            ),
            side(&[Kind::Vmem, Kind::Smem], Flags::NONE, Flags::NONE, &[]),
            Dep::Raw,
            5,
        ),
        // 1c. VALU -> READLANE / WRITELANE RAW on VGPR: 1 wait state (S_NOP 0).
        rule(
            valu(),
            side(
                &[Kind::Valu],
                Flags::NONE,
                Flags::READLANE | Flags::WRITELANE,
                &[],
            ),
            Dep::Raw,
            1,
        ),
        // 2. VALU carry-out (VCC) -> VALU/Matrix reading VCC: 2 wait states (S_NOP 1).
        rule(
            side(&[Kind::Valu], Flags::NONE, Flags::CMP, &[]),
            valu_or_mat(),
            Dep::Raw,
            2,
        ),
        // 3a. VALU writing EXEC (v_cmpx) -> DPP / lane op: 5 wait states (S_NOP 4).
        rule(
            side(&[Kind::Valu], Flags::CMPX, Flags::NONE, &[]),
            side(
                &[Kind::Valu],
                Flags::NONE,
                Flags::DPP | Flags::READLANE | Flags::WRITELANE,
                &[],
            ),
            Dep::None,
            5,
        ),
        // 3b. VALU writing EXEC (v_cmpx) -> Matrix (MFMA / SMFMAC): 4 wait states (S_NOP 3).
        rule(
            side(&[Kind::Valu], Flags::CMPX, Flags::NONE, &[]),
            mat(),
            Dep::None,
            4,
        ),
        // 4. VALU -> DPP RAW: 2 wait states (S_NOP 1).
        rule(
            valu(),
            side(&[Kind::Valu], Flags::DPP, Flags::NONE, &[]),
            Dep::Raw,
            2,
        ),
        // 5. Transcendental VALU -> non-transcendental VALU RAW: 1 wait state (S_NOP 0).
        rule(
            side(&[Kind::Valu], Flags::TRANS, Flags::NONE, &[]),
            valu(),
            Dep::Raw,
            1,
        ),
        // 6. Partial-dst VALU (SDWA / D16) -> VALU RAW: 1 wait state (S_NOP 0).
        rule(
            side(&[Kind::Valu], Flags::NONE, Flags::NONE, &[Test::PartialDst]),
            valu(),
            Dep::Raw,
            1,
        ),
        // 7. SALU writing M0 -> DS / VMEM / SALU / VALU reading M0: 1 wait state (S_NOP 0).
        rule(
            side(&[], Flags::NONE, Flags::NONE, &[Test::WritesM0]),
            side(
                &[Kind::Ds, Kind::Vmem, Kind::Salu, Kind::Valu],
                Flags::NONE,
                Flags::NONE,
                &[],
            ),
            Dep::Raw,
            1,
        ),
        // 8. Legacy VALU (non-dot) writing AGPR/VGPR -> Matrix reading it: 2 wait states (S_NOP 1).
        dyn_rule(valu(), mat(), Dep::Raw, 2, valu_to_mat, no_late),
        // 8b. v_dot* -> same v_dot* reading SrcA/SrcB (3 states) or different VALU/VMEM/DS RAW/WAW (3 states).
        dyn_rule(
            valu(),
            valu(),
            Dep::ReadsNotAsSrcC,
            3,
            dot_same_non_src_c,
            no_late,
        ),
        dyn_rule(valu(), valu_vmem_ds(), Dep::RawOrWaw, 3, dot_diff, no_late),
        // 9. Matrix -> VALU RAW or WAW: pass-count-aware (XDL: p+3, SMFMA: p+2, DGEMM: 6/11).
        dyn_rule(
            mat(),
            valu(),
            Dep::RawOrWaw,
            WINDOW,
            mat_to_valu_or_ab,
            no_late,
        ),
        // 9b. Matrix -> VMEM / DS RAW: pass-count-aware (XDL: p+3, SMFMA: p+2, DGEMM: 9/18).
        dyn_rule(mat(), vmem_ds(), Dep::Raw, WINDOW, mat_to_mem, no_late),
        // 9c. DGEMM -> v_fma_f64 / v_fmac_f64 pipeline hazard: 2 wait states.
        dyn_rule(mat(), valu(), Dep::None, 2, dgemm_to_fma64, no_late),
        // 10. Matrix -> Matrix reading result as SrcA/SrcB/Idx (non-SrcC): pass-count-aware.
        dyn_rule(
            mat(),
            mat(),
            Dep::ReadsNotAsSrcC,
            WINDOW,
            mat_to_valu_or_ab,
            no_late,
        ),
        // 11. Matrix -> Matrix reading result as SrcC: 0 on full same-op chain (2 on 2-pass, 4 on 4x4 f64),
        //     pass-count-aware on cross-opcode or partial register overlap.
        dyn_rule(mat(), mat(), Dep::ReadsAsSrcC, 17, mat_to_src_c, no_late),
        // 12. XDL Matrix reading SrcC late -> VALU/VMEM/DS overwriting SrcC: p-1 wait states (0 on SMFMA/DGEMM).
        dyn_rule(
            mat(),
            valu_vmem_ds(),
            Dep::WritesSrcC,
            15,
            mat_src_c_war,
            mat_src_c_late,
        ),
        // 13. Wide store (>2 dwords) without SGPR soffset -> VALU overwriting store data: 2 wait states (S_NOP 1).
        rule(
            side(
                &[Kind::Vmem, Kind::Ds],
                Flags::STORE,
                Flags::NONE,
                &[Test::SgprSoffset(false)],
            ),
            valu(),
            Dep::WritesWideData,
            2,
        ),
    ]
}

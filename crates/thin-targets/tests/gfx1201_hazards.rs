//! Properties of the gfx1201 hazard insertion pass.

use thin_test_support::adapters::default_target;
use thin_test_support::asm;

/// The s_wait_alu fields each line needs, as `name(count)`.
fn waits(lines: &[&str]) -> Vec<Vec<String>> {
    let t = default_target();
    let s = asm::snapshot(t, asm::read(t, lines).unwrap());
    let model = thin_targets::hazards(t.name()).unwrap();
    let fields = t.wait_fields();
    thin_passes::hazards::needs(&s, model)
        .iter()
        .map(|n| {
            (n.waits.0.iter().zip(&fields))
                .filter_map(|(c, f)| c.map(|c| format!("{f}({c})")))
                .collect()
        })
        .collect()
}

const MEMORY: [&str; 6] = [
    "s_load_b32 s20, s[0:1], 0x0",
    "s_load_b512 s[24:39], s[0:1], 0x0",
    "buffer_load_b32 v3, off, s[4:7], s8",
    "global_load_b32 v1, v0, s[4:5]",
    "ds_load_b32 v1, v2",
    "buffer_store_b32 v3, off, s[4:7], s8",
];

#[test]
fn an_salu_write_stays_pending_across_every_memory_kind() {
    for mem in MEMORY {
        let lines = [
            "v_add_nc_u32 v5, s2, v5",
            "s_mov_b32 s2, 7",
            mem,
            "s_add_co_u32 s9, s2, 1",
        ];
        let got = waits(&lines);
        assert_eq!(got[3], ["depctr_sa_sdst(0)"], "{mem}: {got:?}");
        assert!(got[..3].iter().all(Vec::is_empty), "{mem}: {got:?}");
    }
}

#[test]
fn a_valu_write_stays_pending_across_every_memory_kind() {
    for mem in MEMORY {
        let lines = [
            "v_add_nc_u32 v5, s2, v5",
            "v_readfirstlane_b32 s2, v6",
            mem,
            // a VALU read: an SALU read commits VALU writes
            "v_add_nc_u32 v7, s2, v7",
        ];
        let got = waits(&lines);
        assert_eq!(got[3], ["depctr_va_sdst(0)"], "{mem}: {got:?}");
    }
}

/// The delay hint of each line.
fn delays(lines: &[&str]) -> Vec<u32> {
    let t = default_target();
    let s = asm::snapshot(t, asm::read(t, lines).unwrap());
    let model = thin_targets::hazards(t.name()).unwrap();
    thin_passes::hazards::needs(&s, model)
        .iter()
        .map(|n| n.delay)
        .collect()
}

#[test]
fn a_reader_after_an_overwrite_names_only_the_newer_producer() {
    let trans = ["v_rcp_f32 v6, v8", "v_sqrt_f32 v6, v8", "v_exp_f32 v6, v8"];
    for t in trans {
        // trans, then a plain VALU: VALU_DEP_1 alone (1), no TRANS32_DEP.
        let got = delays(&[t, "v_mul_f32 v6, v6, v7", "v_cvt_u32_f32 v9, v6"]);
        assert_eq!(got[2], 1, "{t} then a VALU: {got:?}");
        // a plain VALU, then trans: TRANS32_DEP_1 alone (5), no VALU_DEP.
        let got = delays(&["v_mul_f32 v6, v8, v7", t, "v_cvt_u32_f32 v9, v6"]);
        assert_eq!(got[2], 5, "a VALU then {t}: {got:?}");
    }
}

/// The s_wait_alu fields each line needs by the foreign-code checker's model.
fn foreign_waits(lines: &[&str]) -> Vec<Vec<String>> {
    let t = default_target();
    let s = asm::snapshot(t, asm::read(t, lines).unwrap());
    let model = thin_targets::hazards_foreign(t.name()).unwrap();
    let fields = t.wait_fields();
    thin_passes::hazards::needs(&s, model)
        .iter()
        .map(|n| {
            (n.waits.0.iter().zip(&fields))
                .filter_map(|(c, f)| c.map(|c| format!("{f}({c})")))
                .collect()
        })
        .collect()
}

#[test]
fn the_foreign_code_checker_lets_smem_and_buffer_ops_commit() {
    // LLVM's reading, for checking code thin did not write: SMEM and buffer
    // instructions commit the SGPR writes in flight; global and LDS do not.
    for mem in MEMORY {
        let commits = mem.starts_with("s_") || mem.starts_with("buffer_");
        let got = foreign_waits(&[
            "v_add_nc_u32 v5, s2, v5",
            "s_mov_b32 s2, 7",
            mem,
            "s_add_co_u32 s9, s2, 1",
        ]);
        let want: &[&str] = if commits { &[] } else { &["depctr_sa_sdst(0)"] };
        assert_eq!(got[3], want, "{mem}: {got:?}");
    }
}

#[test]
fn thin_places_the_wait_after_every_memory_kind() {
    // Pinned: thin's own code keeps the s_wait_alu past SMEM and buffer
    // instructions until hardware probes confirm LLVM's reading.
    let t = default_target();
    let m = thin_targets::hazards(t.name()).unwrap();
    for mem in MEMORY {
        let lines = [
            "v_add_nc_u32 v5, s2, v5",
            "s_mov_b32 s2, 7",
            mem,
            "s_add_co_u32 s9, s2, 1",
        ];
        let s = asm::snapshot(t, asm::read(t, &lines).unwrap());
        let placed: Vec<String> =
            thin_passes::hazards::apply(&s, &thin_passes::hazards::needs(&s, m))
                .into_iter()
                .map(|p| asm::spell(&s, &p.0))
                .collect();
        assert!(
            placed
                .iter()
                .any(|l| l.starts_with("s_wait_alu") && l.contains("depctr_sa_sdst(0)")),
            "{mem}: {placed:?}"
        );
    }
}

/// The lines with what `model` places before them.
fn placed_by(model: &dyn thin_passes::hazards::HazardModel, lines: &[&str]) -> Vec<String> {
    let t = default_target();
    let s = asm::snapshot(t, asm::read(t, lines).unwrap());
    thin_passes::hazards::apply(&s, &thin_passes::hazards::needs(&s, model))
        .into_iter()
        .map(|p| asm::spell(&s, &p.0))
        .collect()
}

#[test]
fn a_permlane_right_after_a_cmpx_gets_a_valu_op_between() {
    // RDNA4 ISA 7.2.8. As LLVM and the formal ISA model read it, a v_nop,
    // an SALU or an s_wait_alu between them does not separate them (the
    // sequencer drops v_nop); any other VALU does. thin's code and the
    // foreign-code checker agree.
    let t = default_target();
    let models = [
        thin_targets::hazards(t.name()).unwrap(),
        thin_targets::hazards_foreign(t.name()).unwrap(),
    ];
    let permlane = "v_permlane16_b32 v3, v4, s5, s6";
    for m in models {
        for (between, needs) in [
            (None, true),
            (Some("v_nop"), true),
            (Some("s_mov_b32 s9, 1"), true),
            (Some("v_mov_b32 v7, v8"), false),
        ] {
            let mut lines = vec!["v_cmpx_eq_u32 v1, v2"];
            lines.extend(between);
            lines.push(permlane);
            // The op placed: a copy of the permlane's source, as LLVM's.
            let got = placed_by(m, &lines);
            let copy = got.iter().any(|l| l == "v_mov_b32 v4, v4");
            assert_eq!(copy, needs, "{between:?}: {got:?}");
        }
    }
}

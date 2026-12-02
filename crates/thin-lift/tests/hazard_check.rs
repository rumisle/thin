//! The static hazard check of a loaded kernel.

/// A gfx1201 code object of `body` in the first golden codegen kernel's frame.
fn object(body: &str) -> Vec<u8> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../crates/thin-codegen/tests/data/codegen/kernels.json"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let base = doc["kernels"][0]["s"].as_str().unwrap();
    let start = base.find("\ts_mov_b32").unwrap();
    let footer = base.find("\t.section\t.rodata").unwrap();
    thin_codegen::object::code_object(&format!("{}{body}\n{}", &base[..start], &base[footer..]))
        .unwrap()
}

fn findings(body: &str) -> Vec<thin_emu::Finding> {
    let img = object(body);
    let name = thin_lift::launch::kernels(&img).unwrap().remove(0);
    thin_lift::hazard_check::check(&img, &name)
        .unwrap()
        .findings
}

#[test]
fn a_missing_s_wait_alu_is_a_hazard_finding() {
    // A VALU reads s2 (pair s[2:3]), an SALU writes it, a VALU reads it.
    let f = findings(
        "\tv_add_nc_u32 v5, s2, v5\n\ts_mov_b32 s2, 7\n\tv_add_nc_u32 v6, s2, v6\n\ts_endpgm",
    );
    assert_eq!(f.len(), 1, "{f:?}");
    assert_eq!(f[0].kind, thin_emu::Kind::Hazard);
    assert!(
        f[0].message.contains("depctr_sa_sdst(0)"),
        "{}",
        f[0].message
    );
    assert_eq!(f[0].site.as_ref().unwrap().text, "v_add_nc_u32 v6, s2, v6");
}

#[test]
fn the_wait_in_the_stream_meets_it() {
    let f = findings(
        "\tv_add_nc_u32 v5, s2, v5\n\ts_mov_b32 s2, 7\n\ts_wait_alu depctr_sa_sdst(0)\n\t\
         v_add_nc_u32 v6, s2, v6\n\ts_endpgm",
    );
    assert!(f.is_empty(), "{f:?}");
}

#[test]
fn a_buffer_load_between_commits_the_salu_write() {
    let f = findings(
        "\tv_add_nc_u32 v5, s2, v5\n\ts_mov_b32 s2, 7\n\tbuffer_load_b32 v3, off, s[4:7], s8\n\t\
         v_add_nc_u32 v6, s2, v6\n\ts_endpgm",
    );
    assert!(f.is_empty(), "{f:?}");
}

/// The dynamic check over windows given as the body's instruction
/// indices (0: the body's first instruction).
fn dynamic(body: &str, windows: &[&[usize]]) -> thin_lift::hazard_check::Report {
    let img = object(body);
    let name = thin_lift::launch::kernels(&img).unwrap().remove(0);
    let spec = thin_lift::launch::load(&img, Some(&name)).unwrap();
    let starts: Vec<u64> = spec
        .code
        .pc_layout
        .as_ref()
        .unwrap()
        .ranges
        .iter()
        .map(|r| r.0)
        .collect();
    let first = (spec.code.ins.iter())
        .position(|i| i.text.contains("v5, s2, v5"))
        .unwrap();
    let w: Vec<Vec<u64>> = (windows.iter())
        .map(|w| w.iter().map(|&i| starts[first + i]).collect())
        .collect();
    thin_lift::hazard_check::dynamic(&img, &name, &w).unwrap()
}

#[test]
fn the_dynamic_check_judges_each_window_s_last_instruction_by_its_path() {
    let body = "\tv_add_nc_u32 v5, s2, v5\n\ts_cmp_eq_u32 s3, 0\n\ts_cbranch_scc1 .Lskip\n\t\
                s_mov_b32 s2, 7\n.Lskip:\n\tv_add_nc_u32 v6, s2, v6\n\ts_endpgm";
    // Through the write: 0 1 2 3 4; around it: 0 1 2 4.
    let through = dynamic(body, &[&[0, 1, 2, 3, 4]]);
    assert_eq!(through.findings.len(), 1, "{:?}", through.findings);
    assert_eq!(through.findings[0].kind, thin_emu::Kind::Hazard);
    assert!(through.findings[0].message.contains("depctr_sa_sdst(0)"));
    assert_eq!(through.checked, 1);
    let around = dynamic(body, &[&[0, 1, 2, 4]]);
    assert!(around.findings.is_empty(), "{:?}", around.findings);
    // A window cut after the write sees no VALU read before it.
    assert!(dynamic(body, &[&[3, 4]]).findings.is_empty());
}

#[test]
fn the_window_covers_the_furthest_rule() {
    for t in thin_targets::names() {
        let reach = thin_targets::hazards_foreign(t)
            .map(|m| m.rules().iter().map(|r| r.states.most()).max().unwrap_or(0))
            .unwrap_or(0);
        let w = thin_lift::hazard_check::window(t);
        assert!(w >= 64 && w > reach as usize, "{t}: {w} for reach {reach}");
    }
}

#[test]
fn code_in_expert_scheduling_mode_is_not_checked() {
    // DEP_MODE 2 (hwreg 26, WAVE_SCHED_MODE): waits the model does not track.
    for (set, checked) in [
        ("s_setreg_imm32_b32 hwreg(26, 0, 2), 2", false),
        ("s_setreg_b32 hwreg(26, 0, 2), s9", false),
        ("s_setreg_imm32_b32 hwreg(26, 0, 2), 0", true),
    ] {
        let f = findings(&format!("\t{set}\n\tv_mov_b32 v1, 0\n\ts_endpgm"));
        let unsupported = f.iter().any(|f| {
            f.kind == thin_emu::Kind::Unsupported && f.message.contains("expert scheduling mode")
        });
        assert_eq!(unsupported, !checked, "{set}: {f:?}");
    }
}

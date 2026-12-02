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

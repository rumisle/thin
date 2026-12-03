//! Loading the kernels of one image decodes its code once.

fn object() -> Vec<u8> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../crates/thin-codegen/tests/data/codegen/kernels.json"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    thin_codegen::object::code_object(doc["kernels"][0]["s"].as_str().unwrap()).unwrap()
}

#[test]
fn loads_of_one_image_share_the_decoded_code() {
    let img = object();
    let name = thin_lift::launch::kernels(&img).unwrap().remove(0);
    let a = thin_lift::launch::load(&img, Some(&name)).unwrap();
    let b = thin_lift::launch::load(&img, Some(&name)).unwrap();
    assert!(std::sync::Arc::ptr_eq(&a.code, &b.code));
    assert_eq!(a.entry, b.entry);
    // another image (one byte of its code changed) is decoded on its own
    let mut other = img.clone();
    let at = other.len() - 1;
    other[at] ^= 1;
    if let Ok(c) = thin_lift::launch::load(&other, Some(&name)) {
        assert!(!std::sync::Arc::ptr_eq(&a.code, &c.code));
    }
}

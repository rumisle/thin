//! The CDNA preload compatibility block.

#[test]
fn the_preload_block_splits_its_loads_at_aligned_destinations() {
    use thin_codegen::compile::preload_block;
    let loads = |n: u32| -> Vec<String> {
        preload_block(n)
            .lines()
            .filter(|l| l.trim_start().starts_with("s_load"))
            .map(|l| l.split("//").next().unwrap().trim().to_owned())
            .collect()
    };
    assert_eq!(preload_block(0), "");
    assert_eq!(loads(1), ["s_load_dword s2, s[0:1], 0x0"]);
    assert_eq!(
        loads(7),
        [
            "s_load_dwordx2 s[2:3], s[0:1], 0x0",
            "s_load_dwordx4 s[4:7], s[0:1], 0x8",
            "s_load_dword s8, s[0:1], 0x18"
        ]
    );
    assert_eq!(
        loads(16),
        [
            "s_load_dwordx2 s[2:3], s[0:1], 0x0",
            "s_load_dwordx8 s[4:11], s[0:1], 0x8",
            "s_load_dwordx4 s[12:15], s[0:1], 0x28",
            "s_load_dwordx2 s[16:17], s[0:1], 0x38"
        ]
    );
    assert!(preload_block(3).ends_with("s_branch .Lpreloaded\n\t.p2align\t8\n.Lpreloaded:\n"));
}

//! The emulator's default residency per target: what each chip holds at once.

use thin_emu::machine::facts::Facts;

#[test]
fn the_chip_holds_the_least_of_its_wave_slots_vgprs_and_lds() {
    let f = |t: &str| Facts::of(thin_targets::get(t).expect("target"));
    // gfx950: 256 CUs of 4 SIMDs x 8 wave slots, 512 VGPRs a lane, 160 KiB LDS.
    let g = f("gfx950");
    assert_eq!(g.resident(1, 32, 0, 0), Some(256 * 32));
    assert_eq!(g.resident(4, 32, 0, 0), Some(256 * 8));
    assert_eq!(
        g.resident(4, 256, 0, 0),
        Some(256 * 2),
        "VGPRs: 2 waves a SIMD"
    );
    assert_eq!(
        g.resident(4, 256, 256, 0),
        Some(256),
        "VGPRs + AGPRs share the file"
    );
    assert_eq!(
        g.resident(4, 32, 0, 64 << 10),
        Some(256 * 2),
        "LDS: 160 KiB / 64 KiB"
    );
    // gfx942: 304 CUs, 64 KiB LDS.
    assert_eq!(f("gfx942").resident(4, 32, 0, 40 << 10), Some(304));
    // gfx1201: 32 WGPs of 4 SIMDs x 16 wave slots, 128 KiB LDS.
    let r = f("gfx1201");
    assert_eq!(r.resident(8, 32, 0, 0), Some(32 * 8));
    assert_eq!(r.resident(8, 32, 0, 48 << 10), Some(32 * 2));
    // At least one a unit (a workgroup that fits none is refused at launch).
    assert_eq!(r.resident(64, 32, 0, 0), Some(32));
}

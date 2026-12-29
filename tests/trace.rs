//! A thread trace is followed through the listing of its kernel. `data/trace` is one of `vadd` on a
//! gfx1201: 1,024 waves, those of one SIMD of each of four shader engines traced.

use _core::image::Image;
use _core::listing::Listing;
use _core::trace::follow;

#[test]
fn a_recorded_trace_fits_its_kernel() {
    let image = Image::read(include_bytes!("data/trace/vadd.co"), None).unwrap();
    let kernel = image.kernel(None).unwrap();
    let listing = Listing::of(image.target, &image.program(&kernel));
    let traces: [&[u8]; 4] = [
        include_bytes!("data/trace/vadd.0"),
        include_bytes!("data/trace/vadd.1"),
        include_bytes!("data/trace/vadd.2"),
        include_bytes!("data/trace/vadd.3"),
    ];
    let traces = traces.map(|data| (0, data));
    let costs = follow(&listing, image.target.profile.unwrap(), &traces).unwrap();
    assert_eq!(costs.waves, 32);
    assert!(costs.each.values().all(|c| c.times == 32));
    let name = |k: &usize| listing.f.inst(*k).unwrap().op.name;
    assert_eq!(costs.around, [48328, 7510]);
    // (As tinygrad's decoder has them.)
    let clocks = [
        0, 364, 44, 40, 52, 46202, 34, 550, 288, 574, 32, 52634, 32, 544, 32, 0,
    ];
    assert!(costs.each.values().map(|c| c.clocks).eq(clocks));
    let waits = costs
        .each
        .iter()
        .flat_map(|(k, c)| c.waits.iter().map(move |w| (k, w)));
    let waits: Vec<_> = waits.map(|(k, (on, n))| (name(k), name(on), *n)).collect();
    let km = ("s_wait_kmcnt", "s_load_b32", 46202);
    assert_eq!(waits, [km, ("s_wait_loadcnt", "global_load_b32", 52634)]);
}

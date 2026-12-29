//! A thread trace is followed through the listing of its kernel. `data/trace` is one of `vadd` on a
//! gfx1201: 1,024 waves, those of one SIMD of each of four shader engines traced.

use _core::image::Image;
use _core::listing::Listing;
use _core::print;
use _core::trace::follow;

#[test]
fn a_recorded_trace_fits_its_kernel() {
    let file = include_bytes!("data/trace/vadd.co");
    let image = Image::read(file, None).unwrap();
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
    let mut out = format!("{} waves\n", costs.waves);
    for (k, c) in &costs.each {
        let text = print::inst(&listing.f, listing.f.inst(*k).unwrap());
        let on = c.waits.iter().map(|(on, n)| (listing.at[*on], *n));
        let on: Vec<_> = on.collect();
        out += &format!(
            "{:#x} {} {} {text} {on:x?}\n",
            listing.at[*k], c.times, c.clocks
        );
    }
    println!("{out}");
}

//! The static hazard check over code objects: `cargo run --example hazards -- a.co ...`.

fn main() {
    let (mut kernels, mut checked, mut found) = (0, 0, 0);
    for path in std::env::args().skip(1) {
        let img = std::fs::read(&path).expect("a code object");
        let names = thin_lift::launch::kernels(&img).expect("kernels");
        for name in names {
            kernels += 1;
            match thin_lift::hazard_check::check(&img, &name) {
                Ok(r) => {
                    checked += r.checked;
                    for f in &r.findings {
                        found += 1;
                        println!("{path}: {} {}", f.kind.name(), f.message);
                    }
                }
                Err(e) => println!("{path}: {name}: {e}"),
            }
        }
    }
    println!("{kernels} kernels, {checked} instructions checked, {found} findings");
}

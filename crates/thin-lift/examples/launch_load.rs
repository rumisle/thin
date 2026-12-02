//! Loads every kernel of the given code objects for launch and prints what
//! the emulator would run, or why the load is refused.
//!
//! cargo run --release -p thin-lift --example launch_load -- PATH...

use thin_lift::launch;

fn main() {
    let (mut ok, mut refused) = (0, 0);
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path).expect("readable file");
        let names = match launch::kernels(&bytes) {
            Ok(n) => n,
            Err(e) => {
                println!("{path}: {e}");
                refused += 1;
                continue;
            }
        };
        for name in names {
            match launch::load(&bytes, Some(&name)) {
                Ok(s) => {
                    ok += 1;
                    println!(
                        "{path}: {name}: {} instructions, entry {}, vgpr {} agpr {} lds {} private {}, {} args, {} segments, {} fixups, {} notes",
                        s.code.ins.len(),
                        s.entry,
                        s.resources.vgpr,
                        s.resources.agpr,
                        s.resources.lds,
                        s.resources.private,
                        s.args.len(),
                        s.image.segments.len(),
                        s.image.fixups.len(),
                        s.notes.len()
                    );
                    for n in &s.notes {
                        println!("    note: {n}");
                    }
                }
                Err(e) => {
                    refused += 1;
                    println!("{path}: {name}: refused: {e}");
                }
            }
        }
    }
    println!("loaded {ok}, refused {refused}");
}

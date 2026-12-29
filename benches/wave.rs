//! How long an instruction takes on a wave.

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;
use std::time::Instant;

use _core::emu::semantics::find;
use _core::emu::wave::{step, Step, Wave, Work};
use _core::table::target;

fn main() {
    for (name, exec) in [("all lanes on", !0), ("some off", 0x7fff_fffe)] {
        println!("{name}:");
        for text in [
            "v_mov_b32 v1, v2",
            "v_add_nc_u32 v1, v2, v3",
            "v_add_f32 v1, v2, v3",
            "v_add_f32 v1, 1.0, v3",
            "v_add_f32 v1, -v2, v3",
            "v_cmp_lt_f32 vcc_lo, v2, v3",
            "v_add_co_ci_u32 v1, vcc_lo, v2, v3, vcc_lo",
            "s_add_co_u32 s1, s2, s3",
        ] {
            let f = common::read(target("gfx1201").expect("a target"), text);
            let i = f.inst(0).expect("an instruction");
            let sem = find("gfx1201", i.op.name).expect("a row").sem;
            let steps: Vec<Step<32>> = vec![step(&f, i, &sem, 256); 64];
            let (mut wave, mut work) = (Wave::<32>::new(16), Work::default());
            wave.set_mask(126, exec);
            let start = Instant::now();
            for _ in 0..200_000 {
                black_box(&steps)
                    .iter()
                    .for_each(|s| (s.run)(&mut wave, s, &mut work));
            }
            let each = start.elapsed().as_secs_f64() * 1e9 / (200_000.0 * 64.0);
            println!("  {each:5.1} ns  {text}");
        }
    }
}

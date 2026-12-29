//! How long an instruction takes on a wave.

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;
use std::time::Instant;

use _core::emu::program::{Do, Program};
use _core::emu::wave::{Wave, Work};
use _core::table::target;

fn main() {
    let t = target("gfx1201").expect("a target");
    for (name, exec) in [("all lanes on", !0), ("some off", 0x7fff_fffe)] {
        println!("{name}:");
        for text in [
            "v_mov_b32 v1, v2",
            "v_add_nc_u32 v1, v2, v3",
            "v_fma_f32 v1, v2, v3, v4",
            "v_add_f16 v1, v2, v3",
            "v_rcp_f32 v1, v2",
            "v_ldexp_f32 v1, v2, v3",
            "v_add_f32 v1, v2, v3",
            "v_add_f32 v1, 1.0, v3",
            "v_add_f32 v1, -v2, v3",
            "v_cmp_lt_f32 vcc_lo, v2, v3",
            "v_add_co_ci_u32 v1, vcc_lo, v2, v3, vcc_lo",
            "s_add_co_u32 s1, s2, s3",
            "v_dot2_f32_f16 v1, v2, v3, v4",
            "v_dot4_i32_iu8 v1, v2, v3, v4",
            "v_wmma_f32_16x16x16_f16 v[8:15], v[0:3], v[4:7], v[8:15]",
            "v_wmma_i32_16x16x16_iu8 v[8:15], v[0:1], v[4:5], v[8:15]",
        ] {
            let mut program: Program<32> = Program::new(t);
            program.add(&common::program(t, text), 0, [16, 102, 0], true, None);
            let Do::Compute(step) = &program.steps[0] else {
                panic!("{:?}", program.steps[0]);
            };
            let steps = vec![step.clone(); 64];
            let (mut wave, mut work) = (Wave::<32>::new([16, 102, 0]), Work::default());
            wave.set_mask(126, exec);
            let start = Instant::now();
            let mut count = 0;
            while start.elapsed().as_millis() < 50 {
                for step in (0..16).flat_map(|_| black_box(&steps)) {
                    (step.run)(&mut wave, step, &mut work);
                }
                count += 16 * steps.len();
            }
            let each = start.elapsed().as_secs_f64() * 1e9 / count as f64;
            println!("  {each:5.1} ns  {text}");
        }
    }
}

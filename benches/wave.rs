//! How long an instruction takes on a wave, and a small kernel on one thread.

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Instant;

use _core::emu::program::{Do, Program};
use _core::emu::wave::{Wave, Work};
use _core::table::target;

const VADD: &str = "
    s_mov_b32 s8, ttmp9
    s_load_b128 s[4:7], s[0:1], 0
    s_load_b64 s[2:3], s[0:1], 16
    s_load_b64 s[10:11], s[0:1], 24
    v_lshl_add_u32 v0, s8, 8, v0
    s_wait_kmcnt 0
    s_load_b32 s9, s[10:11], 0
    s_wait_kmcnt 0
    v_cmp_gt_u32 vcc_lo, s9, v0
    s_mov_b32 exec_lo, vcc_lo
    v_lshlrev_b32 v0, 2, v0
    global_load_b32 v1, v0, s[4:5]
    global_load_b32 v2, v0, s[6:7]
    s_wait_loadcnt 0
    v_add_f32 v1, v1, v2
    global_store_b32 v0, v1, s[2:3]";

fn main() {
    // (`cargo bench -- vadd 1` is the kernel alone, on one thread.)
    let args: Vec<String> = std::env::args().collect();
    if let Some(k) = args.iter().position(|a| a == "vadd") {
        let threads = args.get(k + 1).and_then(|n| n.parse().ok());
        return vadd(&[threads.unwrap_or(1)]);
    }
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
            let program: Program<32> = Program::new(t, &common::program(t, text), [16, 0]);
            let Do::Compute(step) = &program.steps[0] else {
                panic!("{:?}", program.steps[0]);
            };
            let steps = vec![step.clone(); 64];
            let (mut wave, mut work) = (Wave::<32>::new(16), Work::default());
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
    vadd(&[1, 2, 4, 8, 16, 32]);
}

/// Adds two arrays of 2^21 floats, on one thread and on more.
fn vadd(threads: &[usize]) {
    const N: usize = 1 << 21;
    let array = |f: fn(usize) -> f32| -> Vec<AtomicU32> {
        (0..N).map(|k| AtomicU32::new(f(k).to_bits())).collect()
    };
    let (x, y) = (array(|k| k as f32), array(|_| 0.5));
    let count = [AtomicU32::new(N as u32)];
    let t = target("gfx1201").expect("a target");
    for &threads in threads {
        let z = array(|_| 0.0);
        let start = Instant::now();
        let shape = [N as u32 / 256, 256];
        let arrays: [&[AtomicU32]; 4] = [&x, &y, &z, &count];
        let outcome = common::emulate_on(t, VADD, &arrays, shape, &|n| n, threads);
        let took = start.elapsed().as_secs_f64();
        assert!(outcome.stopped.is_empty() && outcome.clashes.is_empty());
        let bits = |x: &AtomicU32| f32::from_bits(x.load(Relaxed));
        assert!(z.iter().enumerate().all(|(k, z)| bits(z) == k as f32 + 0.5));
        let wave = took * 1e9 * threads as f64 / (N / 32) as f64;
        println!(
            "vadd on {threads:2}: {:5.1} ms, {wave:.0} ns a wave",
            took * 1e3
        );
    }
}

//! How long an instruction takes on a wave, and a small kernel on one thread.

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;
use std::sync::atomic::AtomicU32;
use std::time::Instant;

use _core::emu::memory::Memory;
use _core::emu::program::{Do, Program};
use _core::emu::run::Machine;
use _core::emu::wave::{Wave, Work};
use _core::table::target;

const VADD: &str = "
    s_mov_b32 s8, ttmp9
    s_load_b128 s[4:7], s[0:1], 0
    s_load_b64 s[2:3], s[0:1], 16
    s_load_b32 s9, s[0:1], 24
    v_lshl_add_u32 v0, s8, 8, v0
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
            let program: Program<32> = Program::new(t, &common::code(t, text), 0, [16, 0]);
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
    vadd();
}

/// Adds two arrays of 2^21 floats.
fn vadd() {
    const N: usize = 1 << 21;
    let array = |f: fn(usize) -> f32| -> Vec<AtomicU32> {
        (0..N).map(|k| AtomicU32::new(f(k).to_bits())).collect()
    };
    let (x, y, z) = (array(|k| k as f32), array(|_| 0.5), array(|_| 0.0));
    let args: Vec<AtomicU32> = (0..7).map(|_| AtomicU32::new(0)).collect();
    let mut memory = Memory::default();
    let set = |k: usize, v: u32| args[k].store(v, std::sync::atomic::Ordering::Relaxed);
    for (k, words) in [&x, &y, &z].into_iter().enumerate() {
        let address = memory.add("x", words, 0, 4 * N as u64);
        set(2 * k, address as u32);
        set(2 * k + 1, (address >> 32) as u32);
    }
    set(6, N as u32);
    let block = memory.add("arguments", &args, 0, 28);
    let t = target("gfx1201").expect("a target");
    let program: Program<32> = Program::new(t, &common::code(t, VADD), 0, [3, 0]);
    let mut machine = Machine::new(&program, &memory);
    let start = Instant::now();
    let mut wave = Wave::new(3);
    for workgroup in 0..N / 256 {
        for n in 0..8 {
            (wave.scalars[0], wave.scalars[1]) = (block as u32, (block >> 32) as u32);
            wave.scalars[117] = workgroup as u32;
            wave.vectors[0] = std::array::from_fn(|l| (n * 32 + l) as u32);
            wave.set_mask(126, !0);
            let done = machine.run(&mut wave, 0);
            done.unwrap_or_else(|(k, why)| panic!("{why:?} at {k}"));
        }
    }
    let took = start.elapsed().as_secs_f64();
    let last = f32::from_bits(z[N - 1].load(std::sync::atomic::Ordering::Relaxed));
    assert_eq!(last, (N - 1) as f32 + 0.5);
    let waves = (N / 32) as f64;
    println!(
        "vadd: {:.1} ms, {:.0} ns a wave",
        took * 1e3,
        took * 1e9 / waves
    );
}

//! How long a launch takes, on one thread and on more, and the memory it adds.

#[path = "../tests/common/mod.rs"]
mod common;

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Instant;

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

/// The most memory this process had, in KB.
fn peak() -> i64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
    let number = line.and_then(|l| l.trim().trim_end_matches(" kB").parse().ok());
    number.unwrap_or(0)
}

/// Runs the kernel on so many threads, `cargo bench --bench launch -- 1`, or on 1, 2, 4, ..
fn main() {
    const N: usize = 1 << 21;
    let array = |f: fn(usize) -> f32| -> Vec<AtomicU32> {
        (0..N).map(|k| AtomicU32::new(f(k).to_bits())).collect()
    };
    let (x, y) = (array(|k| k as f32), array(|_| 0.5));
    let count = [AtomicU32::new(N as u32)];
    let t = target("gfx1201").expect("a target");
    let asked = std::env::args().find_map(|a| a.parse().ok());
    for threads in asked.map_or(vec![1, 2, 4, 8, 16, 32], |n| vec![n; 5]) {
        let z = array(|_| 0.0);
        // (So that it counts from now on.)
        let _ = std::fs::write("/proc/self/clear_refs", "5");
        let before = peak();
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
            "vadd on {threads:2}: {:5.1} ms, {wave:.0} ns a wave, {} MB more at most",
            took * 1e3,
            (peak() - before) / 1024
        );
    }
}

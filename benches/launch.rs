//! How long a launch takes, on one thread and on more, and the memory it adds.

#[path = "../tests/common/mod.rs"]
mod common;

use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Instant;

use _core::emu::entry::Given;
use _core::emu::launch::{self, Call};
use _core::emu::memory;
use _core::emu::memory::Array;
use _core::image::Image;
use _core::listing::Listing;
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

/// The line that gives each lane its element, and one that gives a workgroup's lanes elements far
/// apart, so that each is between other workgroups'.
const BESIDE: &str = "v_lshl_add_u32 v0, s8, 8, v0";
const SPREAD: &str = "v_lshlrev_b32 v0, 13, v0\n v_or_b32 v0, s8, v0";

/// The most memory this process had, in KB.
fn peak() -> i64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
    let number = line.and_then(|l| l.trim().trim_end_matches(" kB").parse().ok());
    number.unwrap_or(0)
}

/// An array: its name, where in the arguments its address is, and its dwords before and after.
type Held = (String, usize, [Vec<u32>; 2]);

/// A launch and what its arrays hold after it.
struct Saved {
    name: String,
    file: Vec<u8>,
    arrays: Vec<Held>,
    block: Vec<u8>,
    groups: [u32; 3],
    lanes: [u32; 3],
}

/// The sum of two arrays of 2^21 floats; `place` is the line that gives a lane its element.
fn vadd(name: &str, place: &str) -> Saved {
    const N: u32 = 1 << 21;
    let array = |f: fn(u32) -> f32| (0..N).map(|k| f(k).to_bits()).collect::<Vec<u32>>();
    let (x, y) = (array(|k| k as f32), array(|_| 0.5));
    let z = [array(|_| 0.0), array(|k| k as f32 + 0.5)];
    let count = vec![N];
    let arrays = [[x.clone(), x], [y.clone(), y], z, [count.clone(), count]];
    let named = |(k, array)| (format!("array {k}"), 8 * k, array);
    let code = VADD.replace(BESIDE, place);
    Saved {
        name: name.into(),
        file: common::object(target("gfx1201").expect("a target"), &code, 256, 4),
        arrays: arrays.into_iter().enumerate().map(named).collect(),
        block: vec![0; 32],
        groups: [N / 256, 1, 1],
        lanes: [256, 1, 1],
    }
}

/// The launch a directory holds: `kernel.o`, `call.txt`, and of each array `A` its bytes, `A.in` and
/// `A.out`.
fn saved(at: &Path) -> Saved {
    let bytes = |name: &str| std::fs::read(at.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let dwords = |name: String| -> Vec<u32> {
        let bytes = bytes(&name);
        let whole = bytes.chunks_exact(4);
        whole
            .map(|x| u32::from_le_bytes(x.try_into().expect("four")))
            .collect()
    };
    let mut saved = Saved {
        name: at.file_name().expect("a name").to_string_lossy().into(),
        file: bytes("kernel.o"),
        arrays: Vec::new(),
        block: Vec::new(),
        groups: [1; 3],
        lanes: [1; 3],
    };
    for line in String::from_utf8(bytes("call.txt")).expect("text").lines() {
        let words: Vec<&str> = line.split(' ').collect();
        let three = || [1, 2, 3].map(|k| words[k].parse().expect("a number"));
        match words[0] {
            "groups" => saved.groups = three(),
            "lanes" => saved.lanes = three(),
            "block" => {
                let byte = |k| u8::from_str_radix(&words[1][k..k + 2], 16).expect("hex");
                saved.block = (0..words[1].len()).step_by(2).map(byte).collect();
            }
            "array" => saved.arrays.push((
                words[1].into(),
                words[2].parse().expect("a number"),
                ["in", "out"].map(|x| dwords(format!("{}.{x}", words[1]))),
            )),
            other => panic!("{other}"),
        }
    }
    saved
}

impl Saved {
    /// Runs it on so many threads, and says how long that took and what was wrong.
    fn run(&self, threads: usize) {
        let words =
            |x: &Held| -> Vec<AtomicU32> { x.2[0].iter().copied().map(AtomicU32::new).collect() };
        let held: Vec<_> = self.arrays.iter().map(words).collect();
        // (So that the peak counts from now on.)
        let _ = std::fs::write("/proc/self/clear_refs", "5");
        let (before, start) = (peak(), Instant::now());
        let (mut end, mut block, mut arrays) = (0, self.block.clone(), Vec::new());
        for ((name, place, _), words) in self.arrays.iter().zip(&held) {
            let len = 4 * words.len() as u64;
            let at = memory::place(end, len);
            end = at + len;
            block[*place..place + 8].copy_from_slice(&at.to_le_bytes());
            arrays.push(Array {
                name,
                at,
                words,
                skew: 0,
                len,
                fixed: false,
            });
        }
        let image = Image::read(&self.file, None).expect("an image");
        let kernel = image.kernel(None).expect("a kernel");
        let call = Call {
            rank: 0,
            image: &image,
            kernel: &kernel,
            listing: &Listing::of(image.target, &image.program(&kernel)),
            args: &[Given::Bytes(&block)],
            groups: self.groups,
            lanes: self.lanes,
            lds: 0,
            count: self.groups.iter().map(|n| u64::from(*n)).product(),
            nth: &|n| n,
        };
        let ran = launch::run(&[call], &arrays, threads, None);
        let ran = ran.unwrap_or_else(|found| panic!("{}", common::report(&found)));
        let (took, more) = (start.elapsed(), peak() - before);
        let wrong = |(x, words): (&Held, &Vec<AtomicU32>)| {
            let pairs = x.2[1].iter().zip(words);
            pairs.filter(|(a, b)| **a != b.load(Relaxed)).count()
        };
        let wrong: usize = self.arrays.iter().zip(&held).map(wrong).sum();
        println!(
            "{:14} on {threads:2}: {:6.2} ms, {:5.1} MB more, {} steps, {wrong} dwords differ",
            self.name,
            took.as_secs_f64() * 1e3,
            more as f64 / 1024.0,
            ran.outcome.counts.iter().sum::<u64>(),
        );
        if !ran.found.is_empty() {
            println!("{}", common::said(&ran));
        }
    }
}

/// `cargo bench --bench launch`: the sums on 1, 2, 4, .. threads. With a number five times on so
/// many; with directories the launches they hold.
fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    let (numbers, places): (Vec<_>, Vec<_>) = args.iter().partition(|a| a.parse::<usize>().is_ok());
    let threads = match numbers.first() {
        Some(n) => vec![n.parse().expect("a number"); 5],
        None => vec![1, 2, 4, 8, 16, 32],
    };
    let mut launches: Vec<Saved> = places.iter().map(|at| saved(Path::new(at))).collect();
    if launches.is_empty() {
        launches.push(vadd("vadd", BESIDE));
        launches.push(vadd("vadd, spread", SPREAD));
    }
    for launch in launches {
        threads.iter().for_each(|n| launch.run(*n));
    }
}

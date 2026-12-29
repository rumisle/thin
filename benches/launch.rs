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

/// An array: its bytes, and its dwords before and after.
struct Held {
    bytes: usize,
    before: Vec<u32>,
    after: Vec<u32>,
}

/// A launch and what its arrays hold after it.
#[derive(Default)]
struct Saved {
    name: String,
    file: Vec<u8>,
    arrays: Vec<Held>,
    block: Vec<u8>,
    /// Where in the arguments an address is, of which array, and how far into it.
    addresses: Vec<[usize; 3]>,
    groups: [u32; 3],
    lanes: [u32; 3],
    /// The milliseconds of the old emulator, and the MB it took.
    old: Option<[f64; 2]>,
}

/// What a run took, in milliseconds and MB, and how many dwords are not as they were.
struct Took {
    time: f64,
    memory: f64,
    wrong: usize,
}

/// The sum of two arrays of 2^21 floats; `place` is the line that gives a lane its element.
fn vadd(name: &str, place: &str) -> Saved {
    const N: u32 = 1 << 21;
    let array = |f: fn(u32) -> f32| (0..N).map(|k| f(k).to_bits()).collect::<Vec<u32>>();
    let (x, y) = (array(|k| k as f32), array(|_| 0.5));
    let z = [array(|_| 0.0), array(|k| k as f32 + 0.5)];
    let count = vec![N];
    let held = |[before, after]: [Vec<u32>; 2]| Held {
        bytes: 4 * before.len(),
        before,
        after,
    };
    let arrays = [[x.clone(), x], [y.clone(), y], z, [count.clone(), count]];
    let code = VADD.replace(BESIDE, place);
    Saved {
        name: name.into(),
        file: common::object(target("gfx1201").expect("a target"), &code, 256, 4),
        arrays: arrays.map(held).into(),
        block: vec![0; 32],
        addresses: (0..4).map(|k| [8 * k, k, 0]).collect(),
        groups: [N / 256, 1, 1],
        lanes: [256, 1, 1],
        old: None,
    }
}

/// Every wave takes a number from one counter, and loads what that stands for.
fn counter(groups: u32) -> Saved {
    let code = "
        s_load_b64 s[4:5], s[0:1], 0
        s_load_b64 s[6:7], s[0:1], 8
        s_wait_kmcnt 0
        v_mov_b32 v1, 0
        v_mov_b32 v2, 1
        s_mov_b32 exec_lo, 1
        global_atomic_add_u32 v3, v1, v2, s[4:5] th:TH_ATOMIC_RETURN scope:SCOPE_DEV
        s_wait_loadcnt 0
        v_and_b32 v3, 0xff, v3
        v_lshlrev_b32 v3, 2, v3
        global_load_b32 v4, v3, s[6:7]
        s_wait_loadcnt 0";
    let held = |before: Vec<u32>, after| Held {
        bytes: 4 * before.len(),
        before,
        after,
    };
    Saved {
        name: format!("counter, {groups}"),
        file: common::object(target("gfx1201").expect("a target"), code, 256, 2),
        arrays: vec![
            held(vec![0], vec![8 * groups]),
            held(vec![7; 256], vec![7; 256]),
        ],
        block: vec![0; 16],
        addresses: vec![[0, 0, 0], [8, 1, 0]],
        groups: [groups, 1, 1],
        lanes: [256, 1, 1],
        old: None,
    }
}

/// The launch that tests/launches.py saved in a directory.
fn saved(at: &Path) -> Saved {
    let bytes = |name: &str| std::fs::read(at.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
    let dwords = |name: String| -> Vec<u32> {
        let mut bytes = bytes(&name);
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        let whole = bytes.chunks_exact(4);
        whole
            .map(|x| u32::from_le_bytes(x.try_into().expect("four")))
            .collect()
    };
    let mut saved = Saved {
        name: at.file_name().expect("a name").to_string_lossy().into(),
        file: bytes("kernel.o"),
        ..Saved::default()
    };
    for line in String::from_utf8(bytes("call.txt")).expect("text").lines() {
        let words: Vec<&str> = line.split(' ').collect();
        let number = |k: usize| words[k].parse::<usize>().expect("a number");
        match words[0] {
            "groups" => saved.groups = [1, 2, 3].map(|k| number(k) as u32),
            "lanes" => saved.lanes = [1, 2, 3].map(|k| number(k) as u32),
            "old" => saved.old = Some([1, 2].map(|k| words[k].parse().expect("a number"))),
            "block" => {
                let byte = |k| u8::from_str_radix(&words[1][k..k + 2], 16).expect("hex");
                saved.block = (0..words[1].len()).step_by(2).map(byte).collect();
            }
            "array" => saved.arrays.push(Held {
                bytes: number(2),
                before: dwords(format!("{}.in", words[1])),
                after: dwords(format!("{}.out", words[1])),
            }),
            "address" => saved.addresses.push([1, 2, 3].map(number)),
            other => panic!("{other}"),
        }
    }
    saved
}

impl Saved {
    /// Runs it on so many threads; or what is wrong with it.
    fn run(&self, threads: usize) -> Result<Took, String> {
        let words =
            |x: &Held| -> Vec<AtomicU32> { x.before.iter().copied().map(AtomicU32::new).collect() };
        let held: Vec<_> = self.arrays.iter().map(words).collect();
        // (So that the peak counts from now on.)
        let _ = std::fs::write("/proc/self/clear_refs", "5");
        let (before, start) = (peak(), Instant::now());
        let (mut end, mut arrays) = (0, Vec::new());
        for (array, words) in self.arrays.iter().zip(&held) {
            let len = array.bytes as u64;
            let at = memory::place(end, len);
            end = at + len;
            arrays.push(Array {
                name: "",
                at,
                words,
                skew: 0,
                len,
                fixed: false,
            });
        }
        let mut block = self.block.clone();
        for &[place, k, offset] in &self.addresses {
            let address = arrays[k].at + offset as u64;
            block[place..place + 8].copy_from_slice(&address.to_le_bytes());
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
        let ran =
            launch::run(&[call], &arrays, threads, None).map_err(|found| common::report(&found))?;
        let (time, more) = (start.elapsed(), peak() - before);
        if !ran.found.is_empty() {
            return Err(common::said(&ran));
        }
        let wrong = |(x, words): (&Held, &Vec<AtomicU32>)| {
            let pairs = x.after.iter().zip(words);
            pairs.filter(|(a, b)| **a != b.load(Relaxed)).count()
        };
        Ok(Took {
            time: time.as_secs_f64() * 1e3,
            memory: more as f64 / 1024.0,
            wrong: self.arrays.iter().zip(&held).map(wrong).sum(),
        })
    }

    /// Runs it five times on so many threads, less often if that takes long, and says how it went.
    fn show(&self, threads: usize) {
        let start = Instant::now();
        let mut runs = 0..5;
        let next = || {
            let more = runs.start == 0 || start.elapsed().as_secs() < 1;
            runs.next().filter(|_| more).map(|_| self.run(threads))
        };
        let all: Result<Vec<Took>, String> = std::iter::from_fn(next).collect();
        let name = format!("{:36} {threads:2}", self.name);
        match all {
            Err(why) => println!("{name}  {why}"),
            Ok(all) => {
                let best = all.iter().map(|x| x.time).fold(f64::MAX, f64::min);
                let (first, wrong) = (&all[0], all.iter().map(|x| x.wrong).max());
                print!("{name} {:8.2} {best:8.2} {:8.1}", first.time, first.memory);
                match self.old {
                    Some([time, memory]) => {
                        print!(" {time:9.1} {memory:8.1} {:6.0}x", time / best);
                    }
                    None => print!("{:26}", ""),
                }
                println!(" {:6}", wrong.unwrap_or(0));
            }
        }
    }
}

/// `cargo bench --bench launch`: the sums on 1, 2, 4, .. threads, or on so many if a number is
/// given; with directories the launches they hold.
fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    let (numbers, places): (Vec<_>, Vec<_>) = args.iter().partition(|a| a.parse::<usize>().is_ok());
    let mut threads: Vec<usize> = numbers.iter().flat_map(|n| n.parse()).collect();
    if threads.is_empty() {
        threads = vec![1, 2, 4, 8, 16, 32];
    }
    let mut launches: Vec<Saved> = places.iter().map(|at| saved(Path::new(at))).collect();
    if launches.is_empty() {
        launches.push(vadd("vadd", BESIDE));
        launches.push(vadd("vadd, spread", SPREAD));
        launches.push(counter(1000));
        launches.push(counter(10_000));
    }
    println!(
        "{:36} on {:>8} {:>8} {:>8} {:>9} {:>8} {:>7} {:>6}",
        "", "first ms", "best", "MB", "old ms", "MB", "", "wrong"
    );
    for launch in launches {
        threads.iter().for_each(|n| launch.show(*n));
    }
}

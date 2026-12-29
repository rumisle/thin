//! The matrix and dot units against what chips gave: `tests/captures.py` says where it is from.
//! `THIN_CAPTURES` names a file with more of it.

mod common;

use std::collections::BTreeMap;
use std::io::Read;

use _core::emu::memory::Memory;
use _core::emu::program::Program;
use _core::emu::run::Machine;
use _core::emu::wave::{Run, Size, Wave};
use _core::table::target;

/// Those the units differ in, and in how many dwords at most.
const KNOWN: [(&str, usize); 2] = [
    ("gfx942 v_mfma_f32_16x16x32_bf8_fp8", 1),
    ("gfx950 v_mfma_f32_16x16x128_f8f6f4", 27),
];

/// A line of what a capture is, and the dwords of its waves.
fn captures() -> Vec<(String, Vec<u32>)> {
    let path = std::env::var("THIN_CAPTURES").unwrap_or("tests/data/matrix.gz".into());
    let mut all = Vec::new();
    let file = std::fs::File::open(path).expect("captures");
    flate2::read::GzDecoder::new(file)
        .read_to_end(&mut all)
        .expect("gzip");
    let (mut found, mut left) = (Vec::new(), &all[..]);
    while let Some(end) = left.iter().position(|x| *x == b'\n') {
        let head = String::from_utf8(left[..end].into()).expect("text");
        let mut numbers = head.split(' ').skip(1).map(|x| x.parse().unwrap_or(0));
        let [waves, given, _, rows]: [usize; 4] = std::array::from_fn(|_| numbers.next().unwrap());
        let lanes = if head.starts_with("gfx12") { 32 } else { 64 };
        let (these, rest) = left[end + 1..].split_at(4 * waves * lanes * (given + rows));
        let dword = |x: &[u8]| u32::from_le_bytes(x.try_into().unwrap());
        found.push((head, these.chunks(4).map(dword).collect()));
        left = rest;
    }
    found
}

/// How many dwords of how many a capture differs in.
fn differing<const W: usize>(head: &str, dwords: &[u32]) -> (usize, usize)
where
    Wave<W>: Size<Run = Run<W>>,
{
    let parts: Vec<&str> = head.splitn(6, ' ').collect();
    let [given, first, rows] = [2, 3, 4].map(|k| parts[k].parse::<usize>().unwrap());
    let t = target(parts[0]).unwrap();
    let code = common::code(t, parts[5]);
    let program = Program::new(t, &code, 0, [256, 0]);
    let memory = Memory::default();
    let mut wave = Wave::<W>::new(256);
    let mut count = (0, 0);
    for one in dwords.chunks(W * (given + rows)) {
        let row = |k: usize| -> [u32; W] { one[W * k..][..W].try_into().unwrap() };
        (0..given).for_each(|k| wave.vectors[k] = row(k));
        if let Err((_, fault)) = Machine::new(&program, &memory).run(&mut wave, 0) {
            panic!("{head}: {fault:?}");
        }
        for k in 0..rows {
            let pairs = row(given + k).into_iter().zip(wave.vectors[first + k]);
            count.0 += pairs.filter(|(chip, ours)| chip != ours).count();
            count.1 += W;
        }
    }
    count
}

#[test]
fn what_chips_gave() {
    let mut all = BTreeMap::<String, (usize, usize)>::new();
    for (head, dwords) in captures() {
        let words: Vec<&str> = head.split(' ').collect();
        let (bad, of) = match words[0] {
            "gfx1201" => differing::<32>(&head, &dwords),
            _ => differing::<64>(&head, &dwords),
        };
        let sum = all.entry(format!("{} {}", words[0], words[5])).or_default();
        *sum = (sum.0 + bad, sum.1 + of);
    }
    let of: usize = all.values().map(|x| x.1).sum();
    println!("{} instructions, {of} dwords", all.len());
    all.retain(|name, (bad, _)| *bad > KNOWN.iter().find(|x| x.0 == name).map_or(0, |x| x.1));
    assert!(
        all.is_empty(),
        "dwords that differ, and of how many: {all:#?}"
    );
}

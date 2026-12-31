//! The matrix and dot units against what chips gave (`matrix.gz`), and against the places that
//! AMD's `matrix_calculator.py` gives the elements, where no chip was asked (`layouts.gz`: forms of
//! several blocks, `cbsz`, `abid`, `blgp` and sparse ones, on small whole numbers).
//!
//! A capture is a line, `target waves given first rows instruction`, and for each wave the VGPRs from
//! v0 on that it was given and those from `first` on that it left, a row of u32 a register.
//! `THIN_CAPTURES` names another such file to compare.

mod common;

use std::collections::BTreeMap;
use std::io::Read;

use _core::emu::wave::{Mode, Run, Size, Wave};
use common::run;

/// Those the units differ in, and in how many dwords at most.
const KNOWN: [(&str, usize); 2] = [
    ("gfx942 v_mfma_f32_16x16x32_bf8_fp8", 1),
    ("gfx950 v_mfma_f32_16x16x128_f8f6f4", 27),
];

/// A line of what a capture is, and the dwords of its waves.
fn captures(path: &str) -> Vec<(String, Vec<u32>)> {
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
    let mut wave = Wave::<W>::new([256, 102, 0]);
    let mut count = (0, 0);
    for one in dwords.chunks(W * (given + rows)) {
        let row = |k: usize| -> [u32; W] { one[W * k..][..W].try_into().unwrap() };
        (0..given).for_each(|k| wave.vectors[k] = row(k));
        run(parts[0], &mut wave, parts[5]).expect(head);
        for k in 0..rows {
            let pairs = row(given + k).into_iter().zip(wave.vectors[first + k]);
            count.0 += pairs.filter(|(chip, ours)| chip != ours).count();
            count.1 += W;
        }
    }
    count
}

/// Runs what is in a file.
fn compare(path: &str) {
    let mut all = BTreeMap::<String, (usize, usize)>::new();
    for (head, dwords) in captures(path) {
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

#[test]
fn what_chips_gave() {
    let more = std::env::var("THIN_CAPTURES");
    compare(more.as_deref().unwrap_or("tests/data/matrix.gz"));
}

#[test]
fn elements_are_where_amd_says() {
    compare("tests/data/layouts.gz");
}

/// One integer dot product, in every lane.
fn integers<const W: usize>(name: &str, text: &str, [a, b, c]: [u32; 3]) -> u32
where
    Wave<W>: Size<Run = Run<W>>,
{
    let mut wave = Wave::<W>::new([8, 102, 0]);
    wave.vectors[..4].copy_from_slice(&[[a; W], [b; W], [c; W], [c; W]]);
    run(name, &mut wave, text).unwrap();
    assert_eq!(wave.vectors[3], [wave.vectors[3][0]; W]);
    wave.vectors[3][0]
}

#[test]
fn integers_have_their_sign_and_their_range() {
    let one = |text, given| integers::<64>("gfx950", text, given);
    let bytes = [0x80FF_0102, 0x7F01_FF03, 5];
    let signed = -128 * 127 - 1 - 1 + 2 * 3 + 5;
    assert_eq!(one("v_dot4_i32_i8 v3, v0, v1, v2", bytes) as i32, signed);
    assert_eq!(one("v_dot4c_i32_i8 v3, v0, v1", bytes) as i32, signed);
    let unsigned = 128 * 127 + 255 + 255 + 2 * 3 + 5;
    assert_eq!(one("v_dot4_u32_u8 v3, v0, v1, v2", bytes), unsigned);
    let nibbles = [0x8000_0F01, 0x7000_0F02, 0];
    assert_eq!(
        one("v_dot8_i32_i4 v3, v0, v1, v2", nibbles) as i32,
        -56 + 1 + 2
    );
    // Two of the largest products there are pass the range, whatever the third operand is.
    let least = [0x8000_8000, 0x8000_8000, 1];
    assert_eq!(one("v_dot2_i32_i16 v3, v0, v1, v2", least), 0x8000_0001);
    let clamped = one("v_dot2_i32_i16 v3, v0, v1, v2 clamp", least);
    assert_eq!(clamped as i32, i32::MAX);
    let clamped = one("v_dot2_u32_u16 v3, v0, v1, v2 clamp", [!0, !0, !0]);
    assert_eq!(clamped, u32::MAX);
    let rdna = |text, given| integers::<32>("gfx1201", text, given) as i32;
    let mixed = "v_dot4_i32_iu8 v3, v0, v1, v2 neg_lo:[1,0,0]";
    assert_eq!(rdna(mixed, bytes), -128 * 127 - 1 + 255 + 2 * 3 + 5);
    assert_eq!(
        rdna("v_dot4_i32_iu8 v3, v0, v1, v2", bytes),
        unsigned as i32
    );
}

#[test]
fn a_reserved_format_is_refused() {
    let one = |rest: &str| {
        let text = format!("v_mfma_f32_16x16x128_f8f6f4 v[16:19], v[0:{rest}");
        run("gfx950", &mut Wave::<64>::new([20, 102, 0]), &text)
    };
    assert_eq!(one("7], v[8:11], 0 cbsz:1 blgp:4"), Ok(()));
    let reserved = Err("its `cbsz` or `blgp` is reserved".into());
    assert_eq!(one("7], v[8:11], 0 cbsz:5 blgp:4"), reserved);
    assert_eq!(one("7], v[8:15], 0 cbsz:1 blgp:7"), reserved);
}

/// What an instruction on these v0 and v1, the same in every lane, gives in v4 to v7 under a MODE.
fn sums<const W: usize>(name: &str, text: &str, [a, b]: [u32; 2], mode: u32) -> Vec<u32>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let mut wave = Wave::<W>::new([16, 102, 0]);
    wave.mode = Mode(mode);
    (wave.vectors[0], wave.vectors[1]) = ([a; W], [b; W]);
    run(name, &mut wave, text).unwrap();
    let mut all = wave.vectors[4..8].concat();
    all.dedup();
    all
}

#[test]
fn only_inputs_of_32_bits_are_flushed() {
    let (kept, flushed) = (0xF0, 0xC5);
    let one = |text, rows, mode| sums::<64>("gfx942", text, rows, mode);
    let single = "v_mfma_f32_4x4x1_16b_f32 v[4:7], v0, v1, 0";
    let subnormal = [0x0040_0000, 0x7F00_0000];
    assert_eq!(one(single, subnormal, kept), [1.0f32.to_bits()]);
    assert_eq!(one(single, subnormal, flushed), [0]);
    let half = "v_mfma_f32_4x4x4_16b_f16 v[4:7], v[0:1], v[2:3], 1.0";
    assert_eq!(
        one(half, [0x1, 0x3C00], flushed),
        one(half, [0x1, 0x3C00], kept)
    );
}

#[test]
fn an_inline_constant_is_every_element_of_c() {
    let integer = "v_mfma_i32_4x4x4_16b_i8 v[4:7], v0, v1, 0.5";
    assert_eq!(sums::<64>("gfx942", integer, [0; 2], 0xF0), [0x3F00_0000]);
    let double = "v_mfma_f64_4x4x4_4b_f64 v[4:5], v[0:1], v[2:3], 0.15915494309189532";
    let twice = sums::<64>("gfx942", double, [0; 2], 0xF0);
    assert_eq!(twice[..2], [0x6DC9_C882, 0x3FC4_5F30]);
    let half = "v_wmma_f16_16x16x16_f16 v[4:7], v[0:3], v[8:11], 2.0";
    assert_eq!(sums::<32>("gfx1201", half, [0; 2], 0xF0), [0x4000_4000]);
}

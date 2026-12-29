//! What a wave starts with, against what a gfx1201 had there.
//!
//! `entry.co` has six kernels that ask for different registers and store them all; a line of
//! `entry.txt.gz` is what one wave stored: the kernel, workgroups, lanes, and in dwords a mark,
//! EXEC, MODE, `s0` to `s24`, `ttmp6` to `ttmp9`, 64 of the argument block, 16 of the packet, 16
//! unused, and `v0`.

use std::collections::HashMap;
use std::io::Read;

use _core::emu::entry::{Addresses, Given, Launch, Place};
use _core::emu::wave::{Mode, Wave, POISON};
use _core::image::{Image, Passed};
use _core::table::Fill;

/// The dwords of one wave, and those that are the same whatever the runtime.
struct Record {
    dwords: Vec<u32>,
    known: Vec<bool>,
}

fn address(at: &[u32]) -> u64 {
    u64::from(at[0]) | u64::from(at[1]) << 32
}

#[test]
fn waves_start_as_on_the_chip() {
    let file = std::fs::read("tests/data/emu/entry.co").expect("the code object");
    let image = Image::read(&file, None).expect("an image");
    let mut text = String::new();
    let lines = std::fs::File::open("tests/data/emu/entry.txt.gz").expect("the records");
    let mut lines = flate2::read::GzDecoder::new(lines);
    lines.read_to_string(&mut text).expect("text");
    let mut left: HashMap<Vec<&str>, Vec<Record>> = HashMap::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split(' ').collect();
        let numbers: Vec<u32> = words[1..7]
            .iter()
            .map(|n| n.parse().expect("a number"))
            .collect();
        let bytes = |k: usize| u8::from_str_radix(&words[7][k..k + 2], 16).expect("hex");
        let bytes: Vec<u8> = (0..words[7].len()).step_by(2).map(bytes).collect();
        let dwords = bytes
            .chunks(4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")));
        let theirs: Vec<u32> = dwords.collect();
        let (groups, lanes) = ([0, 1, 2].map(|k| numbers[k]), [3, 4, 5].map(|k| numbers[k]));
        let launch = words[..7].to_vec();
        let waves = left
            .entry(launch.clone())
            .or_insert_with(|| waves(&image, words[0], groups, lanes, &theirs));
        let differ = |ours: &Record| {
            let all = ours.dwords.iter().zip(&ours.known).zip(&theirs).enumerate();
            let differ = all.filter(|(_, ((a, known), b))| **known && a != b);
            differ
                .map(|(k, ((a, _), b))| (k, *a, *b))
                .collect::<Vec<_>>()
        };
        let closest = (0..waves.len()).min_by_key(|n| differ(&waves[*n]).len());
        let closest = waves.swap_remove(closest.expect("no more waves than were launched"));
        assert_eq!(differ(&closest), [], "{launch:?}: dword, ours, the chip's");
    }
}

/// What each wave of the launch should have stored, addresses taken from `theirs`.
fn waves(
    image: &Image,
    name: &str,
    groups: [u32; 3],
    lanes: [u32; 3],
    theirs: &[u32],
) -> Vec<Record> {
    let kernel = image.kernel(Some(name)).expect("the kernel");
    let asks = |name: &str| kernel.says(name) != 0;
    // The packet's and the queue's address come before the block's, where asked for.
    let mut user = theirs[3..].chunks(2);
    let mut take = |asked: bool| {
        if asked {
            user.next().map_or(0, address)
        } else {
            0
        }
    };
    let packet = take(asks("user_sgpr_dispatch_ptr"));
    let queue = take(asks("user_sgpr_queue_ptr"));
    let kernarg = take(true);
    let mut launch = Launch {
        target: image.target,
        kernel: &kernel,
        groups,
        lanes,
        lds: 0,
        number: u64::from(theirs[30] & 0x1FF_FFFF),
        at: Addresses {
            image: 0,
            kernarg,
            packet,
            guards: vec![("queue", queue)],
        },
    };
    assert_eq!(launch.check(), []);
    if asks("user_sgpr_dispatch_ptr") {
        launch.at.image = address(&theirs[96 + 8..]) - kernel.descriptor as u64;
    }
    let block = launch
        .arguments(&[Given::Address(address(&theirs[32..]))])
        .expect("a block");
    let entry = launch.entry(&block);
    let sgprs = 3
        + kernel.says("user_sgpr_count") as usize
        + usize::from(asks("system_sgpr_workgroup_info"));
    let mut known = vec![false; 160];
    known[1..sgprs].fill(true);
    known[30..32].fill(true);
    known[29] = asks("system_sgpr_workgroup_id_y") || asks("system_sgpr_workgroup_id_z");
    for arg in &kernel.args {
        let runtimes = matches!(arg.kind, Passed::Hidden(Fill::Guard(_)));
        let dwords = arg.at.start.div_ceil(4)..arg.at.end / 4;
        known[32..96][dwords.start.min(64)..dwords.end.min(64)].fill(!runtimes);
    }
    known[96..108].fill(asks("user_sgpr_dispatch_ptr"));
    if asks("user_sgpr_private_segment_size") {
        // The runtime's, for every kernel it may run.
        let before = 2 * [
            "dispatch_ptr",
            "queue_ptr",
            "kernarg_segment_ptr",
            "dispatch_id",
        ]
        .iter()
        .filter(|name| asks(&format!("user_sgpr_{name}")))
        .count();
        known[3 + before] = false;
    }
    known[96 + 6] = false;
    let mut out = Vec::new();
    for n in 0..groups.iter().product::<u32>() {
        let group = [
            n % groups[0],
            n / groups[0] % groups[1],
            n / groups[0] / groups[1],
        ];
        for wave in 0..launch.waves() {
            let mut w = Wave::<32>::new([1, 102, 0]);
            entry.enter(&mut w, Place { group, wave });
            let mut dwords = vec![0; 3];
            (dwords[1], dwords[2]) = (w.exec() as u32, w.mode.0 & !Mode::NANS);
            dwords.extend(&w.scalars[..25]);
            dwords.extend(&w.scalars[114..118]);
            dwords.extend(
                block
                    .chunks(4)
                    .take(64)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap())),
            );
            dwords.extend(
                launch
                    .packet()
                    .chunks(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap())),
            );
            dwords.extend([0; 16]);
            dwords.extend(w.vectors[0]);
            let mut known = known.clone();
            (0..32).for_each(|l| known[128 + l] = w.exec() >> l & 1 == 1);
            out.push(Record { dwords, known });
        }
    }
    out
}

#[test]
fn arguments_in_registers_are_there_and_their_loads_skipped() {
    // thin's, for gfx942: `n` and `m`, u32, then two addresses, the first of them in SGPRs too.
    let file = std::fs::read("tests/data/emu/preload.co").expect("the code object");
    let image = Image::read(&file, None).expect("an image");
    let kernel = image.kernel(None).expect("the kernel");
    let launch = Launch {
        target: image.target,
        kernel: &kernel,
        groups: [3, 4, 1],
        lanes: [100, 1, 1],
        lds: 0,
        number: 0,
        at: Addresses {
            kernarg: 0x1_2345_6700,
            ..Addresses::default()
        },
    };
    let given: Vec<u8> = (0..24).collect();
    let block = launch.arguments(&[Given::Bytes(given.clone())]);
    let block = block.expect("a block");
    assert_eq!(block[..24], given);
    assert_eq!(block[24..], [POISON.to_le_bytes(); 2].concat());
    assert_eq!(launch.start(), kernel.code.start + 256);
    assert!(image.program(&kernel).contains_key(&launch.start()));
    let mut w = Wave::<64>::new([1, 102, 0]);
    let at = Place {
        group: [2, 3, 0],
        wave: 1,
    };
    launch.entry(&block).enter(&mut w, at);
    let args = [0x0302_0100, 0x0706_0504, 0x0B0A_0908, 0x0F0E_0D0C];
    let expected = [&[0x2345_6700, 1][..], &args, &[2, 3]].concat();
    assert_eq!(w.scalars[..expected.len()], expected);
    assert_eq!(w.exec(), (1 << 36) - 1);
    assert_eq!(w.vectors[0][..3], [64, 65, 66]);
}

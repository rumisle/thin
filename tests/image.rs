//! Every kernel of a code object is read, and its code decodes up to its end.
//!
//! `OBJECTS=dir` reads all code objects below a directory instead of those here.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use _core::emu::entry::{Addresses, Given, Launch};
use _core::image::{Image, Passed};
use _core::table::Flag;

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a directory").flatten() {
        match entry.path() {
            path if path.is_dir() => files(&path, out),
            path => out.push(path),
        }
    }
}

/// What is wrong with each kernel of a file; none if it is no code object for our targets.
fn read(file: &[u8]) -> Vec<String> {
    let image = match Image::read(file, None) {
        Ok(image) => image,
        Err(e) => return vec![e.message],
    };
    let mut wrong = Vec::new();
    for name in image.kernels() {
        let kernel = match image.kernel(Some(name)) {
            Ok(kernel) => kernel,
            Err(e) => {
                wrong.push(e.message.split("`: ").last().unwrap_or_default().to_owned());
                continue;
            }
        };
        let program = image.program(&kernel);
        // What is reached goes on to an instruction, or ends.
        let mut todo = vec![kernel.code.start];
        let mut seen = std::collections::BTreeSet::new();
        while let Some(at) = todo.pop() {
            if !seen.insert(at) {
                continue;
            }
            let Some(d) = program.get(&at) else {
                wrong.push(format!("no instruction: {name} {at:#x}"));
                break;
            };
            todo.extend(d.to);
            let op = d.insts[0].op;
            if !op.is(Flag::Always) {
                todo.push(at + d.size);
            }
        }
    }
    wrong
}

#[test]
fn kernels_are_read() {
    let dir = std::env::var("OBJECTS").unwrap_or("tests/data/emu".into());
    let mut all = Vec::new();
    files(Path::new(&dir), &mut all);
    let (mut n, mut bad): (usize, BTreeMap<String, (usize, PathBuf)>) = (0, BTreeMap::new());
    let ends = ["co", "hsaco", "o", "hipfb"];
    for path in all
        .iter()
        .filter(|p| p.extension().is_some_and(|e| ends.iter().any(|x| e == *x)))
    {
        n += 1;
        for what in read(&std::fs::read(path).expect("the file")) {
            let what = what.split(": ").next().unwrap_or_default().to_owned();
            bad.entry(what).or_insert((0, path.clone())).0 += 1;
        }
    }
    println!("{n} files");
    bad.iter()
        .for_each(|(what, (n, path))| println!("{n:6} {what} ({})", path.display()));
    assert!(n > 0 && bad.is_empty());
}

#[test]
fn a_damaged_file_is_refused_or_read() {
    let mut random = 1u64;
    let mut next = |below: usize| {
        random = random
            .wrapping_mul(0x5851_F42D_4C95_7F2D)
            .wrapping_add(0x1405_7B7E_F767_814F);
        (random >> 33) as usize % below
    };
    for name in ["entry", "preload"] {
        let whole = std::fs::read(format!("tests/data/emu/{name}.co")).expect("the file");
        for _ in 0..2000 {
            let mut file = whole.clone();
            for _ in 0..=next(4) {
                // Headers and tables more often than the rest.
                let part = [64, 2048, file.len()][next(3)];
                let at = next(part);
                file[at] = [0, 1, 0x7F, 0x80, 0xFF, next(256) as u8][next(6)];
            }
            file.truncate(if next(8) == 0 {
                next(file.len())
            } else {
                file.len()
            });
            let Ok(image) = Image::read(&file, None) else {
                continue;
            };
            for name in image.kernels() {
                let Ok(kernel) = image.kernel(Some(name)) else {
                    continue;
                };
                image.program(&kernel);
                let launch = Launch {
                    target: image.target,
                    kernel: &kernel,
                    groups: [2, 1, 1],
                    lanes: [100, 1, 1],
                    lds: 0,
                    number: 0,
                    at: Addresses::default(),
                };
                let zeros = vec![0; 1 << 16];
                let given = kernel.args.iter().map(|a| match a.kind {
                    Passed::Value => Given::Bytes(&zeros[..a.at.len().min(1 << 16)]),
                    Passed::Lds(_) => Given::Lds(64),
                    _ => Given::Address(0),
                });
                let block = launch.arguments(&given.collect::<Vec<_>>());
                if let (true, Ok(block)) = (launch.check().is_empty(), block) {
                    launch.entry(&block);
                }
            }
        }
    }
}

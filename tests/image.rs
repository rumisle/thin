//! Every kernel of a code object is read, and its code decodes up to its end.
//!
//! `OBJECTS=dir` reads all code objects below a directory instead of those here.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use _core::image::Image;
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

//! Lines in and bytes out, against what the old assembler and LLVM's give.

mod common;

use std::collections::BTreeMap;

use _core::encode;
use _core::table;

/// The line's bytes in hex, or why it has none.
fn bytes(target: &'static table::Target, line: &str) -> Result<String, String> {
    let read = std::panic::catch_unwind(|| common::read(target, line));
    let f = read.map_err(|_| "not read".to_owned())?;
    let i = f.inst(0).ok_or("no instruction")?;
    let w = encode::word(&f, i).map_err(|e| format!("{e:?}"))?;
    let word = w.bits.to_le_bytes();
    let literal = w.literal.map(u32::to_le_bytes);
    let all = word[..w.len].iter().chain(literal.iter().flatten());
    Ok(all.map(|b| format!("{b:02x}")).collect())
}

#[test]
fn compare() {
    std::panic::set_hook(Box::new(|_| {}));
    for name in ["gfx1201", "gfx942", "gfx950"] {
        let Ok(text) = std::fs::read_to_string(format!("/tmp/gold/{name}.txt")) else { continue };
        let target = table::target(name).unwrap();
        let mut bad: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let (mut same, mut refused, mut extra) = (0, 0, 0);
        for row in text.lines() {
            let mut cols = row.split('\t');
            let (old, llvm, line) = (cols.next().unwrap(), cols.next().unwrap(), cols.next().unwrap());
            let got = bytes(target, line);
            let mut miss = |kind: &str| {
                let op = line.split_whitespace().next().unwrap();
                let key = format!("{kind} {} {}", &op[..op.len().min(9)], got.as_ref().map_or_else(|e| e.clone(), |_| String::new()));
                bad.entry(key).or_default().push(format!("{line} | old {old} llvm {llvm} got {got:?}"));
            };
            match (old, llvm, &got) {
                (o, _, Ok(g)) if o == g => same += 1,
                ("-", "-", Err(_)) => refused += 1,
                ("-", l, Ok(g)) if l == g => extra += 1,
                ("-", _, Err(_)) => refused += 1,
                ("-", "-", Ok(_)) => miss("ACCEPTED"),
                ("-", _, Ok(_)) => miss("UNLIKE LLVM"),
                (_, _, Err(_)) => miss("REFUSED"),
                (_, _, Ok(_)) => miss("WRONG"),
            }
        }
        let mut bad: Vec<_> = bad.into_iter().collect();
        bad.sort_by_key(|b| std::cmp::Reverse(b.1.len()));
        println!("{name}: same {same}, refused {refused}, as llvm {extra}, bad {}", bad.iter().map(|b| b.1.len()).sum::<usize>());
        for (k, v) in bad.iter().take(60) {
            println!("{:5} {k}: {}", v.len(), v[0]);
        }
    }
}

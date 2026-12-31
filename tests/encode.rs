//! Lines in, bytes out: what LLVM's assembler and another one say of each, `-` where they refuse it.
//! `tests/data/lines.tsv.gz` has each instruction as its operands want it, and of each shape one
//! with every operand and field changed.

mod common;

use std::collections::BTreeMap;
use std::io::Read;
use std::panic::catch_unwind;

use _core::encode;
use _core::table::{self, Target};

/// The line's bytes in hex, or why it has none.
fn bytes(target: &'static Target, line: &str) -> Result<String, String> {
    let op = line.split_whitespace().next().unwrap_or_default();
    if target.named(op).next().is_none() {
        return Err("no such op".into());
    }
    let line = &line.replace("hwreg(1, 0, 4)", "6145");
    let read = catch_unwind(|| common::read(target, line));
    let f = read.map_err(|_| "not read".to_owned())?;
    let i = f.inst(0).ok_or("no instruction")?;
    let w = encode::word(&f, i).map_err(|e| format!("{e:?}"))?;
    let word = w.bits.to_le_bytes();
    let literal = w.literal.map(u32::to_le_bytes);
    let all = word[..w.len].iter().chain(literal.iter().flatten());
    Ok(all.map(|b| format!("{b:02x}")).collect())
}

/// Why a line both others take is refused: the start of the fault and the line.
const REFUSED: [&str; 11] = [
    // tools/tables.py leaves the op out.
    "no such op",
    // An integer in an f64's place, which they take as its high dword and nobody means, or a float
    // whose low dword is not 0, which LLVM drops.
    "[At(1, Constant)] v_",
    "[At(2, Constant)] v_",
    "[At(1, Constant), At(2, Constant)] v_",
    "[At(2, Constant), At(1, Literal)] v_",
    "[At(1, Literal), At(2, Constant)] v_",
    // LLVM drops the high half.
    "[At(1, Constant)] v_pk_mov_b32",
    "[At(2, Constant)] v_pk_mov_b32",
    // LLVM takes op_sel there and writes none.
    "[Field(\"op_sel\")] v_pk_fmac_f16",
    // Its short form reads an inline float as no other packed op does.
    "[At(1, Operand)] v_pk_fmac_f16",
    // The result is an integer, which has no output scale.
    "[Field(\"omod\")] v_cvt",
];

/// What neither takes and does no harm: a wait for nothing, 1/(2π) as a bf16, EXEC as a VALU result,
/// and 0 for a scalar offset, which LLVM wants written `null`.
const TAKEN: [&str; 5] = ["s_wait_alu", "s_waitcnt", "v_wmma_bf16", "v_s_", "buffer_"];

#[test]
fn lines_encode_as_others_do() {
    let path = std::env::var("LINES").unwrap_or("tests/data/lines.tsv.gz".into());
    let mut text = String::new();
    let file = std::fs::File::open(path).expect("the lines");
    flate2::read::GzDecoder::new(file)
        .read_to_string(&mut text)
        .expect("text");
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {})); // the reader panics on what it cannot read
    let mut bad = Vec::new();
    let mut counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for row in text.lines() {
        let cols: Vec<&str> = row.split('\t').collect();
        let [name, other, llvm, line] = cols[..] else {
            panic!("{row}")
        };
        let got = bytes(table::target(name).expect("a target"), line);
        let half = |b: &str| b[..b.len() - 4].to_owned();
        let says = match &got {
            Ok(b) if b == other || b == llvm => "the same",
            Ok(_) if llvm == "-" && TAKEN.iter().any(|t| line.starts_with(t)) => "harmless",
            // The half of a register is `v24.h` to LLVM, `op_sel` to us.
            Ok(_) if llvm == "-" && name == "gfx1201" && line.contains("_sel:[") => "halves",
            Ok(_) if llvm == "-" => "BAD: neither takes it",
            // Of a literal for 16 bits the rest is not read, and LLVM varies it.
            Ok(b) if b.len() == llvm.len() && half(b) == half(llvm) => "the same",
            // LLVM writes an f32 where the scalar unit reads an f16.
            Ok(_) if line.starts_with("s_") && line.contains("_f16") => "right, not LLVM's",
            // LLVM finds more inline constants, for fewer than 32 bits.
            Ok(b) if b.len() == llvm.len() + 8 => "longer than LLVM's",
            Ok(_) => "BAD: other bytes",
            Err(_) if (other, llvm) == ("-", "-") => "refused by all",
            Err(_) if other == "-" => "as the other refuses",
            Err(_) if llvm == "-" => "as LLVM refuses",
            Err(why)
                if REFUSED
                    .iter()
                    .any(|r| format!("{why} {line}").starts_with(r)) =>
            {
                "refused on purpose"
            }
            Err(_) => "BAD: both take it",
        };
        *counts.entry((name, says)).or_default() += 1;
        if says.starts_with("BAD") {
            bad.push(format!(
                "{name} {line}: {says}: {got:?}, the other {other}, LLVM {llvm}"
            ));
        }
    }
    std::panic::set_hook(hook);
    counts
        .iter()
        .for_each(|((name, says), n)| println!("{name} {says}: {n}"));
    assert!(
        bad.is_empty(),
        "{} lines:\n{}",
        bad.len(),
        bad[..bad.len().min(60)].join("\n")
    );
}

/// The shifts of 64 bits read one scalar. Read as 32 and as 64 bits, a literal is two.
#[test]
fn a_literal_of_two_sizes_is_two_scalars() {
    let t = table::target("gfx1201").expect("a target");
    for op in ["v_lshlrev_b64_e64", "v_lshrrev_b64", "v_ashrrev_i64"] {
        let why = |a: &str| bytes(t, &format!("{op} v[2:3], {a}, 0x40490fdb")).err();
        assert_eq!(why("0x40490fdb").as_deref(), Some("[Bus(1, [1, 2])]"));
        assert_eq!(why("5"), None);
    }
    let two = "v_mad_co_u64_u32 v[2:3], s8, 0x40490fdb, 1, 0x40490fdb";
    assert!(bytes(t, two).is_ok());
}

//! Every instruction decodes, and encodes back to the bytes it was read from.
//!
//! `DIS=file` takes the instructions of other code objects: a target, bytes in hex and LLVM's
//! text a line, as `tests/disassembly.py` writes them.

mod common;

use std::collections::BTreeMap;
use std::io::Read;

use _core::decode::decode;
use _core::encode;
use _core::ir::{Func, Inst};
use _core::table::{self, Dual, Holds, Op, Target};

/// The word of `i`, or of the half of a pair it is, and the bits a label has there.
fn encoded(f: &Func, i: &Inst, half: Option<Dual>) -> Result<(u128, Option<u32>), String> {
    let encodings = i.op.encodings.iter();
    let encodings = encodings.filter(|e| e.0.dual == half);
    let op = Op {
        encodings: Vec::leak(encodings.copied().collect()),
        ..*i.op
    };
    let i = Inst {
        op: Box::leak(Box::new(op)),
        ..i.clone()
    };
    let w = encode::word(f, &i).map_err(|e| format!("{e:?}"))?;
    let class = i.op.encodings[0].0;
    Ok((
        w.bits | u128::from(w.literal.unwrap_or(0)) << (8 * class.bytes % 128),
        w.literal,
    ))
}

/// What is wrong with how the bytes `hex` decode, if LLVM calls them `text`.
fn check(t: &'static Target, hex: &str, text: &str) -> Result<(), String> {
    let digits: Vec<u8> = hex.bytes().filter(u8::is_ascii_hexdigit).collect();
    let bytes = |s: &[u8]| u8::from_str_radix(std::str::from_utf8(s).unwrap(), 16).unwrap();
    let code: Vec<u8> = digits.chunks(2).map(bytes).collect();
    // Far enough in for the branches back.
    let at = 4 << 16;
    let mut all = vec![0; at + 32];
    all[at..at + code.len()].copy_from_slice(&code);
    let d = decode(t, &all, at).ok_or("not decoded")?;
    let names: Vec<&str> = d.insts.iter().map(|i| i.op.name.key()).collect();
    let theirs = text.split(" :: ").filter_map(|half| half.split(' ').next());
    let same = |(ours, theirs): (&&str, &str)| {
        *ours == theirs
            || [format!("{theirs}_e32"), format!("{theirs}_e64")].contains(&(*ours).into())
    };
    if !names.iter().zip(theirs).all(same) {
        return Err(format!("read as {names:?}"));
    }
    let f = common::read(t, "");
    let halves = match d.insts.len() {
        1 => vec![None],
        _ => vec![Some(Dual::X), Some(Dual::Y)],
    };
    let (mut word, mut label) = (0, 0);
    for (i, half) in d.insts.iter().zip(halves) {
        let one = encoded(&f, i, half).map_err(|e| format!("{:?} {:?}: {e}", i.args, i.fields))?;
        word |= one.0;
        label |=
            i.op.encodings
                .iter()
                .find(|e| e.0.dual == half)
                .map_or(0, |e| e.0.free);
        for field in i.op.encodings[0]
            .0
            .operands
            .iter()
            .filter(|_| d.to.is_some())
        {
            if field.holds == Holds::Signed {
                field.put(&mut label, u64::MAX);
            }
        }
    }
    let mut all = [0; 16];
    let n = code.len().min(16);
    all[..n].copy_from_slice(&code[..n]);
    let was = u128::from_le_bytes(all);
    if d.size != code.len() {
        return Err(format!("{} bytes long", d.size));
    }
    // A literal may stand where a short code says the same.
    if (word ^ was) & !label != 0 && !text.contains("lit(") {
        return Err(format!(
            "back to other bytes: {word:x}, not {was:x}: {:?} {:?}",
            d.insts[0].args, d.insts[0].fields
        ));
    }
    Ok(())
}

#[test]
fn the_high_half_of_a_register_reads_the_same_in_every_form() {
    let t = table::target("gfx1201").expect("a target");
    let pairs = [
        ("82070265", "014832d502070200"), // v_add_f16 v1.h, v2.h, v3.l
        ("f406036a", "011035d5f4060200"), // v_mul_f16 v1.l, 2.0, v3.h
        ("0207037c", "6a1001d402070200"), // v_cmp_lt_f16 vcc_lo, v2.l, v3.h
        ("8217027f", "81088bd502010000"), // v_cvt_f32_f16 v129, v2.h
        ("8215027f", "01408ad582010000"), // v_cvt_f16_f32 v1.h, v130
        ("0207036d", "015036d502070200"), // v_fmac_f16 v1.h, v2.l, v3.h
    ];
    for (short, long) in pairs {
        let read = |hex: &str| {
            let bytes = (0..hex.len())
                .step_by(2)
                .map(|k| u8::from_str_radix(&hex[k..k + 2], 16));
            let code: Vec<u8> = bytes.collect::<Result<_, _>>().expect("hex");
            let i = decode(t, &code, 0).expect("an instruction").insts.remove(0);
            (i.op.base, i.args, i.fields)
        };
        assert_eq!(read(short), read(long));
    }
}

/// Forms that no code object we have uses, as llvm-mc writes them.
const DPP: &str = "\
gfx1201\t010055d6e906100402c9d6fe\tv_add3_u32_e64_dpp\n\
gfx1201\t010055d6ea02110402c9d6fe\tv_add3_u32_e64_dpp\n\
gfx1201\t010055d6fa061200025201ff\tv_add3_u32_e64_dpp\n\
gfx1201\t010055d6fa060602025201ff\tv_add3_u32_e64_dpp\n\
gfx1201\t010055d6fa061000025201ff\tv_add3_u32_e64_dpp\n\
gfx1201\t7e0098d4e904024001c9d6fe\tv_cmpx_u_f32_e64_dpp\n\
gfx1201\t014013cce906121c02c9d6fe\tv_dot2_f32_f16_e64_dpp\n\
gfx1201\t014022cce906120c02c9d6fe\tv_fma_mixhi_f16_e64_dpp\n\
gfx1201\t010220ccfa061224025201ff\tv_fma_mix_f32_e64_dpp\n\
gfx1201\t010400d7e906020002c9d6fe\tv_add_co_u32_e64_dpp\n\
gfx1201\t018231d6e906122c02c9d6fe\tv_med3_num_f32_e64_dpp\n\
gfx1201\te902027e02773905\tv_mov_b32_dpp\n\
gfx1201\tea06020602c9d6fe\tv_add_f32_dpp\n\
gfx1201\te906025602c9d6fe\tv_fmac_f32_dpp\n\
gfx1201\te906020202c9d6fe\tv_cndmask_b32_dpp\n\
gfx1201\t010003d5e906000002c9d6fe\tv_add_f32_e64_dpp\n";

#[test]
fn an_instruction_encodes_back_to_its_bytes() {
    let mut text = String::new();
    match std::env::var("DIS") {
        Ok(path) => text = std::fs::read_to_string(path).expect("the instructions"),
        Err(_) => {
            let file = std::fs::File::open("tests/data/decode.tsv.gz").expect("the instructions");
            let mut lines = flate2::read::GzDecoder::new(file);
            lines.read_to_string(&mut text).expect("text");
            text += DPP;
        }
    }
    let mut bad: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let (mut n, mut wrong) = (0, 0);
    for row in text.lines() {
        let cols: Vec<&str> = row.split('\t').collect();
        let t = table::target(cols[0]).expect("a target");
        n += 1;
        if let Err(why) = check(t, cols[1], cols[2]) {
            wrong += 1;
            let op = cols[2].split(' ').next().unwrap();
            let which = format!("{} {op}: {}", cols[0], why.split(':').next().unwrap());
            bad.entry(which)
                .or_default()
                .push(format!("{} {}: {why}", cols[1], cols[2]));
        }
    }
    println!("{wrong} of {n}");
    for (which, all) in &bad {
        println!("{:6} {which}\n       {}", all.len(), all[0]);
    }
    assert!(bad.is_empty());
}

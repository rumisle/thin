//! Turns over every bit of the instructions of code objects, one at a time, and prints those that
//! the emulator still takes: the target, the instruction as it was, the field that has the bit,
//! whether it does the `same` as before or something `other`, what it is now, and its bytes.
//!
//!     cargo run --example ignored -- <code object>...
//!
//! Of instructions with the same fields it tries one, and prints a bit once for each. What the
//! emulator dies of is a `panic`. `tests/emu/encodings.py` says what this shows.

use std::collections::{BTreeMap, HashSet};
use std::panic::catch_unwind;

use _core::decode::{decode, Decoded};
use _core::emu::program::{Do, Program};
use _core::emu::wave::{Run, Size, Wave};
use _core::image::Image;
use _core::ir::{Func, Launch};
use _core::print;
use _core::table::{BitField, Class, Target};

/// What the emulator does for one instruction, or nothing if it refuses it.
fn does<const W: usize>(t: &'static Target, d: &Decoded) -> Option<String>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let mut program = Program::<W>::new(t);
    let agprs = if W == 64 { 256 } else { 0 };
    program.add(
        &BTreeMap::from([(0, d.clone())]),
        0,
        [256, agprs],
        true,
        None,
    );
    // (The last says that nothing follows.)
    program.steps.pop();
    let refused = |step: &Do<W>| matches!(step, Do::Unknown(_));
    let steps = &program.steps;
    let all = || format!("{steps:?} {:?} {:?}", program.kinds, program.uses);
    (!steps.iter().any(refused)).then(all)
}

fn run(t: &'static Target, d: &Decoded) -> Option<String> {
    match t.wave {
        32 => does::<32>(t, d),
        _ => does::<64>(t, d),
    }
}

/// The field of `class` that has bit `n`.
fn field(class: &Class, n: u32) -> String {
    let has = |f: &BitField| {
        let mut parts = f.bits.iter().map(|b| (u32::from(b.0), u32::from(b.1)));
        parts.any(|(at, width)| (at..at + width).contains(&n))
            || f.marks.iter().any(|bit| bit.map(u32::from) == Some(n))
    };
    let operand = class.operands.iter().position(has);
    let modifier = class.modifiers.iter().find(|f| has(f));
    match (modifier, operand) {
        _ if n >= 8 * class.bytes as u32 => "literal".into(),
        (Some(f), _) => f.name.into(),
        (_, Some(k)) => format!("operand {k}"),
        _ => "no field".into(),
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut seen = HashSet::new();
    for path in std::env::args().skip(1) {
        let file = std::fs::read(&path).expect("a file");
        let image = Image::read(&file, None).expect("a code object");
        let kernel = image.kernel(None).expect("a kernel");
        let (t, bytes) = (image.target, image.at(0));
        let f = Func {
            target: t,
            symbol: String::new(),
            values: Vec::new(),
            items: Vec::new(),
            launch: Launch::default(),
        };
        let text = |d: &Decoded| {
            let all: Vec<_> = d.insts.iter().map(|i| print::inst(&f, i)).collect();
            all.join(" :: ")
        };
        for (at, d) in image.program(&kernel) {
            let like = d.insts.iter().map(|i| {
                let args = i.args.iter().map(|o| std::mem::discriminant(&o.arg));
                let fields = i.fields.iter().map(|f| f.0.clone());
                (i.op.name, args.collect(), fields.collect())
            });
            let like: Vec<(_, Vec<_>, Vec<_>)> = like.collect();
            if !seen.insert((t.name, like, d.size)) {
                continue;
            }
            let Some(was) = run(t, &d) else { continue };
            let classes = d.insts[0].op.encodings.iter().map(|e| e.0);
            let class = classes
                .filter(|c| c.bytes <= d.size)
                .max_by_key(|c| c.bytes);
            for n in 0..8 * d.size {
                let mut code = bytes[at..at + d.size].to_vec();
                code[n / 8] ^= 1 << (n % 8);
                let hex: Vec<_> = code.iter().map(|b| format!("{b:#04x}")).collect();
                // (Room for a literal that it has now.)
                code.resize(d.size + 4, 0);
                let Some(now) = decode(t, &code, 0).filter(|now| now.size == d.size) else {
                    continue;
                };
                let how = match catch_unwind(|| run(t, &now)) {
                    Ok(None) => continue,
                    Ok(Some(does)) if does == was => "same",
                    Ok(_) => "other",
                    Err(_) => "panic",
                };
                let field = field(class.expect("it has one"), n as u32);
                let (was, now, hex) = (text(&d), text(&now), hex.join(","));
                println!("{}\t{was}\t{field}\t{how}\t{now}\t{hex}", t.name);
            }
        }
    }
}

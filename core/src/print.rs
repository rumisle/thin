//! A kernel as assembler text.

use std::fmt::Write;

use crate::encode::{constant, round};
use crate::ir::{Arg, Claim, Field, Func, Inst, Item, Operand, Reg, What};
use crate::table::{BitField, Holds, Slot};

/// The column comments start at.
const COMMENT: usize = 60;

/// The kernel's lines, `layout` first as comments.
pub fn body(f: &Func, layout: &[String]) -> String {
    let mut out = String::new();
    for l in layout {
        let _ = writeln!(out, "; {l}");
    }
    f.items.iter().for_each(|item| line(f, item, &mut out));
    out
}

fn line(f: &Func, item: &Item, out: &mut String) {
    let why = &item.text;
    let _ = match &item.what {
        What::Inst(i) if i.comment.is_empty() => writeln!(out, "\t{}", inst(f, i)),
        What::Inst(i) => writeln!(out, "\t{:<COMMENT$} // {}", inst(f, i), i.comment),
        What::Label { name, .. } => writeln!(out, "{name}:"),
        What::Align => writeln!(out, "\t.p2align 8"),
        What::Comment(c) => c.lines().try_for_each(|c| writeln!(out, "; {c}")),
        // The emulator reads the claims.
        What::Claim(claim, regs) => {
            let regs: Vec<String> = regs.iter().map(|r| register(f, *r)).collect();
            let all = regs.join(", ");
            match claim {
                Claim::Uniform => writeln!(out, "; uniform: {all} ({why})"),
                Claim::Undefined => writeln!(out, "; undefined: {all} ({why})"),
                Claim::Discard => writeln!(out, "; discard {all}: {why}"),
                Claim::Assume(lo, hi) => (regs.iter())
                    .try_for_each(|r| writeln!(out, "; assume: {r} in [{lo}, {hi}] ({why})")),
            }
        }
        What::Wait(..) | What::Enter | What::Leave => Ok(()),
    };
}

/// An instruction's line.
pub fn inst(f: &Func, i: &Inst) -> String {
    let mut out = i.op.name.to_owned();
    for (k, (o, slot)) in i.args.iter().zip(i.op.slots).enumerate() {
        out += if k == 0 { " " } else { ", " };
        out += &operand(f, o, slot);
    }
    // In the order of the encoding with the most of them, the longest.
    for field in i.op.encodings[i.op.encodings.len() - 1].0.modifiers {
        if let Some((_, v)) = i.fields.iter().find(|(name, _)| name == field.name) {
            out += &modifier(field, v);
        }
    }
    out
}

fn operand(f: &Func, o: &Operand, slot: &Slot) -> String {
    let text = match &o.arg {
        Arg::Reg(r) => register(f, *r),
        Arg::Named(..) if o.arg.is_off() => "off".into(),
        Arg::Named(cell, n) => {
            let named = f
                .target
                .registers
                .iter()
                .rfind(|r| (r.1, r.2) == (*cell, *n));
            named.map_or_else(|| format!("s{cell}"), |r| r.0.to_owned())
        }
        Arg::Int(v) if slot.takes.hwreg => {
            let (id, from, size) = (v & 63, v >> 6 & 31, (v >> 11 & 31) + 1);
            let named = f.target.hwregs.iter().find(|r| i64::from(r.1) == id);
            let id = named.map_or_else(|| id.to_string(), |r| r.0.to_owned());
            format!("hwreg({id}, {from}, {size})")
        }
        Arg::Int(0) if slot.takes.zero => "null".into(),
        Arg::Int(v) => v.to_string(),
        // What is encoded: its bits, where no decimal of the slot's type was written.
        Arg::Float(x) => match round(*x, slot) {
            Some((_, held)) if held == *x && x.is_finite() => float(*x),
            _ => format!("{:#x}", constant(&o.arg, slot).1.unwrap_or_default()),
        },
        Arg::Label(name) => name.clone(),
    };
    match (o.neg, o.abs) {
        (true, false) if matches!(o.arg, Arg::Int(_) | Arg::Float(_)) => format!("neg({text})"),
        (neg, true) => format!("{}|{text}|", if neg { "-" } else { "" }),
        (true, _) => format!("-{text}"),
        _ => text,
    }
}

/// A float with a point, as assemblers want one.
fn float(x: f64) -> String {
    let text = format!("{x:?}");
    match text.split_once('e') {
        Some((digits, power)) if !digits.contains('.') => format!("{digits}.0e{power}"),
        _ => text,
    }
}

fn register(f: &Func, r: Reg) -> String {
    let file = f.values[r.val as usize].file;
    let at = f.cells(r).start - file.base();
    match r.n {
        1 => format!("{}{at}", file.letter()),
        n => format!("{}[{at}:{}]", file.letter(), at + n - 1),
    }
}

fn modifier(field: &BitField, value: &Field) -> String {
    let name = field.name;
    match (field.holds, value) {
        (Holds::Flag | Holds::On, Field::Int(0)) => String::new(),
        (Holds::Flag, _) => format!(" {name}"),
        (Holds::Hex, Field::Int(v)) => format!(" {name}:{v:#x}"),
        (Holds::Count, Field::Int(v)) => format!(" {name}({v})"),
        (Holds::Control(_), Field::Name(text)) => format!(" {text}"),
        (Holds::Control(all), Field::Int(v)) => {
            let named = all.iter().find(|c| c.3 == 0 && c.1 as i64 == *v);
            named.map_or_else(String::new, |c| format!(" {}", c.0))
        }
        (_, Field::Int(v)) => format!(" {name}:{v}"),
        (_, Field::Name(text)) => format!(" {name}:{text}"),
        (_, Field::Bits(bits)) => {
            let bits: Vec<String> = bits.iter().map(u8::to_string).collect();
            format!(" {name}:[{}]", bits.join(","))
        }
    }
}

//! A kernel as assembler text.

use std::fmt::Write;

use crate::encode::is_modifier;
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
        What::Wait(_) | What::Enter | What::Leave => Ok(()),
    };
}

/// An instruction's line.
pub fn inst(f: &Func, i: &Inst) -> String {
    let mut out = i.op.name.to_owned();
    for (k, (o, slot)) in i.args.iter().zip(&i.op.slots).enumerate() {
        out += if k == 0 { " " } else { ", " };
        out += &operand(f, o, slot);
    }
    // In the order of the encoding with the most of them, the longest.
    let class = &f.target.classes[i.op.encodings.last().expect("an encoding").class];
    for field in class.fields.iter().filter(|f| is_modifier(f)) {
        if let Some((_, v)) = i.fields.iter().find(|(name, _)| name == field.name) {
            out += &modifier(f, field, v);
        }
    }
    out
}

fn operand(f: &Func, o: &Operand, slot: &Slot) -> String {
    let text = match &o.arg {
        Arg::Reg(r) => register(f, *r),
        Arg::Named(_, 0) => "off".into(),
        Arg::Named(cell, n) => {
            let named = f.target.named.iter().rfind(|r| (r.1, r.2) == (*cell, *n));
            named.map_or_else(|| format!("s{cell}"), |r| r.0.to_owned())
        }
        Arg::Int(v) if slot.takes.hwreg => {
            let (id, from, size) = (v & 63, v >> 6 & 31, (v >> 11 & 31) + 1);
            let named = f.target.hwregs.iter().find(|r| i64::from(r.1) == id);
            let id = named.map_or_else(|| id.to_string(), |r| r.0.to_owned());
            format!("hwreg({id}, {from}, {size})")
        }
        Arg::Int(v) => v.to_string(),
        Arg::Float(x) if x.is_finite() => float(*x),
        Arg::Float(x) => format!("{:#x}", (*x as f32).to_bits()),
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

fn modifier(f: &Func, field: &BitField, value: &Field) -> String {
    let name = field.name;
    match (field.holds, value) {
        (Holds::Flag | Holds::On, Field::Int(0)) => String::new(),
        (Holds::Flag, _) => format!(" {name}"),
        (Holds::Hex, Field::Int(v)) => format!(" {name}:{v:#x}"),
        (Holds::Count, Field::Int(v)) => format!(" {name}({v})"),
        (Holds::Name(e), v) => {
            let of = |v: &i64| f.target.enums[e].iter().find(|n| n.1 as i64 == *v);
            let text = match v {
                Field::Name(text) => text,
                Field::Int(v) => of(v).map_or("", |n| n.0),
                Field::Bits(_) => "",
            };
            // `row_shl:1` and `mul:2` are written without `dpp` and `omod`.
            match text.contains(':') || text.starts_with("row_") {
                true => format!(" {text}"),
                false => format!(" {name}:{text}"),
            }
        }
        (_, Field::Int(v)) => format!(" {name}:{v}"),
        (_, Field::Name(text)) => format!(" {name}:{text}"),
        (_, Field::Bits(bits)) => {
            let bits: Vec<String> = bits.iter().map(u8::to_string).collect();
            format!(" {name}:[{}]", bits.join(","))
        }
    }
}

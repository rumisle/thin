//! Whether each instruction exists in the form it was written, and if not, what to write instead.

use std::collections::BTreeSet;

use crate::diag::{Diag, Kind};
use crate::encode::{constant, round, word, Fault, Why};
use crate::ir::{Arg, Field, File, Func, Inst, Reg, What, NULL, VCC, VIRTUAL};
use crate::table::{self, By, FieldName, Flag, Holds, Num, Op, Role, Slot, Take, Target, Unit};

/// The instructions no encoding takes, and the waits on counters there are not.
pub fn check(f: &Func) -> Vec<Diag> {
    let faults = |i| match word(f, i) {
        Ok(_) => offset(f.target, i)
            .or_else(|| other_lanes(i))
            .into_iter()
            .collect(),
        Err(faults) => explain(f, i, &faults),
    };
    let mut found: Vec<Diag> = f.insts().flat_map(|(_, i)| faults(i)).collect();
    for item in &f.items {
        if let What::Wait(w) = &item.what {
            let unknown = w
                .counters
                .iter()
                .filter(|name| f.target.counters(name).is_none());
            found.extend(unknown.map(|name| no_counter(f.target, name, item.loc)));
        }
    }
    found
}

/// Whether `i` is a scalar load that the chip faults at for its offset alone.
pub fn below(t: &Target, i: &Inst) -> bool {
    let Some(o) = i.args.last() else { return false };
    let (offset, beside) = match o.arg {
        Arg::Int(x) => (x, false),
        Arg::Named(NULL, _) => (i.field(FieldName::Offset), false),
        _ => (i.field(FieldName::Offset), true),
    };
    let one = i.op.unit == Unit::Smem && t.offsets_apart;
    one && offset < 0 && (beside || i.op.is(Flag::ByDescriptor))
}

/// The finding on `i` if the chip faults at its offset.
pub fn offset(t: &Target, i: &Inst) -> Option<Diag> {
    let what = || format!("the chip faults at `{}` with an offset below 0", i.op.name);
    let diag = || Diag::new(Kind::Form, "negative-offset", i.loc, what());
    below(t, i).then(|| diag().help("add it to the pointer or the register"))
}

/// The finding on `i` if it is one whose name says what the chip does not do.
fn other_lanes(i: &Inst) -> Option<Diag> {
    i.op.is(Flag::SecondMoves).then(|| {
        let what = format!(
            "`{}` has its second source from other lanes, not its first",
            i.op.name
        );
        let diag = Diag::new(Kind::Form, "second-moves", i.loc, what);
        diag.help("bring the first with `v_mov_b32_dpp`, then subtract")
    })
}

/// A finding for each fault of `i`.
pub fn explain(f: &Func, i: &Inst, faults: &[Fault]) -> Vec<Diag> {
    let written = Written { f, i, op: i.op };
    let explain = |fault: &Fault| {
        let mut say = Say::default();
        let what = written.explain(fault, &mut say);
        say.diag(code(fault), i.loc, what)
    };
    faults.iter().map(explain).collect()
}

fn code(fault: &Fault) -> &'static str {
    match fault {
        Fault::At(_, Why::Operand) => "wrong-operand",
        Fault::At(_, Why::Width(..)) => "operand-width",
        Fault::At(_, Why::Align(..)) => "misaligned",
        Fault::At(_, Why::High) => "far-half",
        Fault::At(_, Why::Sign) => "no-sign",
        Fault::At(_, Why::Vcc) => "vcc-only",
        Fault::At(_, Why::Mixed(..)) => "mixed-files",
        Fault::At(_, Why::Literal) => "no-literal",
        Fault::At(_, Why::Literals) => "two-literals",
        Fault::At(_, Why::Constant) => "bad-constant",
        Fault::At(_, Why::Range(..)) => "out-of-range",
        Fault::Bus(..) => "constant-bus",
        Fault::Field(_) => "unknown-field",
        Fault::Value(_) => "field-value",
        Fault::Missing(_) => "missing-field",
    }
}

/// What a finding says beside what is wrong; empty for nothing.
#[derive(Default)]
struct Say {
    note: String,
    help: String,
}

impl Say {
    fn diag(self, code: &'static str, loc: u32, what: String) -> Diag {
        let mut diag = Diag::new(Kind::Form, code, loc, what);
        diag.notes
            .extend(Some(self.note).filter(|text| !text.is_empty()));
        diag.help
            .extend(Some(self.help).filter(|text| !text.is_empty()));
        diag
    }

    /// Offers the name a typo was meant to be; whether there is one.
    fn meant<'a>(&mut self, name: &str, all: impl Iterator<Item = &'a str>) -> bool {
        let near = nearest(name, all);
        self.help = near.map_or_else(String::new, |near| format!("did you mean `{near}`?"));
        near.is_some()
    }

    /// That `op` has no field `name`.
    fn no_field(&mut self, op: &Op, name: &str) -> String {
        let fields = op.modifiers().into_iter();
        let names: Vec<_> = fields.filter_map(|f| Some(f.name?.text())).collect();
        if !self.meant(name, names.iter().copied()) {
            self.note = format!("it has {}", quoted(&names));
        }
        format!("`{}` has no field `{name}`", op.name)
    }
}

/// An instruction as its author wrote it.
struct Written<'a> {
    f: &'a Func,
    i: &'a Inst,
    op: &'static Op,
}

impl Written<'_> {
    /// What is wrong with operand `k`.
    fn operand(&self, k: usize, why: Why, say: &mut Say) -> String {
        let (it, bare, place) = (self.text(k), self.bare(k), self.place(k));
        let (o, slot) = (&self.i.args[k], &self.op.slots[k]);
        let (file, r) = self.registers(k).unwrap_or((File::S, Reg::new(0, 0, 0)));
        let own = file.letter().to_ascii_uppercase();
        match why {
            Why::Width(want) => {
                let part = self.f.reg_name(Reg::new(r.val, r.lo, want.min(r.n)));
                say.help = match (r.n, want) {
                    (2, 1) if !it.contains('[') => {
                        format!("say which: `{part}`, or `{it}.lo` of a 64-bit value")
                    }
                    _ if want < r.n => format!("say which part: `{part}`"),
                    _ => format!("a value of {want} dwords is `{own}.u32(n={want})`"),
                };
                say.note = match slot.by {
                    By::Nothing => String::new(),
                    By::Fields(names, _) => format!(
                        "that follows from `{}`",
                        names
                            .iter()
                            .map(|n| n.text())
                            .collect::<Vec<_>>()
                            .join("`, `")
                    ),
                    By::Base(_) => "an address is 2, beside a pointer in SGPRs 1".into(),
                };
                let dwords = if r.n == 1 { "dword" } else { "dwords" };
                format!("`{it}` is {} {dwords}, and {place} is {want}", r.n)
            }
            Why::Align(by) => {
                let (n, kind, cell) = (r.n, files(file, r.n), self.f.cells(r).start);
                if cell < VIRTUAL {
                    say.help = format!("give it `at=` a multiple of {by}");
                    return format!(
                        "`{it}` is at {own}{}, and {kind} start at a multiple of {by}",
                        cell - file.base()
                    );
                }
                let earlier = self.f.reg_name(Reg::new(r.val, r.lo / by * by, n));
                say.help =
                    format!("begin earlier: `{earlier}`, or copy it into `{own}.u32(n={n})`");
                format!(
                    "`{it}` starts at dword {}, and {kind} at a multiple of {by}",
                    r.lo
                )
            }
            Why::High => {
                say.help = format!("give `{it}` a lower `at=`");
                format!("{place} is past v127, where this form reaches no 16 bits")
            }
            Why::Sign => {
                let code = match (slot.num, o.neg, o.abs) {
                    (Num::Int, true, false) => format!("V.i32(0 - {bare})"),
                    (_, true, true) => format!("V.f32(-abs({bare}))"),
                    (_, true, false) => format!("V.f32(-{bare})"),
                    _ => format!("V.f32(abs({bare}))"),
                };
                say.help = format!("compute it first: `{code}`");
                format!("{place} takes no sign: `{it}`")
            }
            Why::Vcc => {
                say.help = match slot.role {
                    Role::R => format!("first `b.emit(O.op(\"s.mov.mask\", O.VCC, {bare}))`"),
                    _ => format!("write `O.VCC`, and after it `{bare}` from there"),
                };
                format!("{place} is `O.VCC` only, not {}", self.what(k))
            }
            Why::Mixed(j) => {
                say.help = "make both values of `V`, or both of `A`".into();
                format!("{} and {} must be of one file", self.what(j), self.what(k))
            }
            Why::Literal => {
                let other = (0..self.i.args.len()).find(|&j| {
                    let mut i = self.i.clone();
                    i.args.swap(j, k);
                    self.op.slots[j].role == Role::R && word(self.f, &i).is_ok()
                });
                let other = other.map(|j| format!("; {} takes one", self.place(j)));
                say.note = INLINE.to_owned() + &other.unwrap_or_default();
                say.help = self.copy(k);
                format!("{place} takes no literal, and `{it}` needs one")
            }
            Why::Literals => {
                let first = (0..k).find(|&j| self.literal(j)).unwrap_or(k);
                let (first, op) = (self.text(first), self.op.name);
                say.help = self.copy(k);
                format!("`{it}` is a second literal beside `{first}`, and `{op}` holds one")
            }
            Why::Range(lo, hi) => format!("{place} is {lo} to {hi}, not {it}"),
            Why::Constant => self.constant(k, say),
            Why::Operand => {
                match &o.arg {
                    Arg::Label(name) => {
                        say.meant(name, self.f.target.registers.iter().map(|r| r.0));
                    }
                    _ if slot.role == Role::R => say.help = self.copy(k),
                    _ => say.help = self.copy_back(k),
                }
                format!("{place} is {}, not {}", takes(slot), self.what(k))
            }
        }
    }

    /// Why a constant does not fit where it is.
    fn constant(&self, k: usize, say: &mut Say) -> String {
        let slot = &self.op.slots[k];
        let (it, place, bits) = (self.text(k), self.place(k), slot.bits);
        match (&self.i.args[k].arg, slot.num) {
            (Arg::Float(_), Num::Packed) => {
                say.note = INLINE.into();
                say.help = "write its bits, as an integer".into();
                format!("{place} is a vector of small numbers, and `{it}` has no code there")
            }
            (Arg::Float(_), Num::Int | Num::SignExtended) if bits != 32 => {
                format!("{place} is an integer of {bits} bits, and `{it}` a float")
            }
            (Arg::Float(x), _) if round(*x, slot).is_none() => {
                let bits = if bits > 64 { 32 } else { bits };
                format!("{place} is an f{bits}, which cannot hold `{it}`")
            }
            (Arg::Float(_), _) => {
                say.help = self.copy(k);
                format!("a literal gives an f64 its high dword, and `{it}` needs both")
            }
            (_, Num::Float) if bits == 64 => {
                say.help = format!("write it as a float: `{it}.0`");
                format!("{place} is an f64, and `{it}` an integer")
            }
            _ if bits == 64 => {
                say.help = self.copy(k);
                format!("a literal is the low 32 bits of {place}, and `{it}` needs more")
            }
            _ => format!("{place} is {bits} bits, and `{it}` needs more"),
        }
    }

    /// What is wrong.
    fn explain(&self, fault: &Fault, say: &mut Say) -> String {
        let (op, fields) = (self.op.name, self.op.modifiers());
        match fault {
            Fault::Field(name) => say.no_field(self.op, name.text()),
            Fault::Missing(name) => {
                let field = fields.iter().find(|f| f.name == Some(*name));
                let example = match field.expect("one of the op's").holds {
                    Holds::Name(all) => format!("\"{}\"", all[0].0),
                    Holds::Control(all) => format!("\"{}\"", control(&all[1]).0),
                    _ => "True".into(),
                };
                say.help = format!("give it, as `{name}={example}`");
                format!("`{op}` needs the field `{name}`")
            }
            Fault::Value(name) => self.value(*name, say),
            Fault::Bus(most, operands) => {
                if operands.iter().any(|k| self.literal(*k)) {
                    say.note = "a literal counts as one".into();
                }
                let vector = |k: &&usize| self.op.slots[**k].takes(Take::V);
                let last = operands.iter().rfind(vector);
                say.help = last.map_or_else(String::new, |k| self.copy(*k));
                let vcc = self.op.reads.iter().any(|r| r.start == VCC);
                let all = operands.iter().map(|k| self.bare(*k));
                let all: Vec<String> = all.chain(vcc.then(|| "vcc".into())).collect();
                let (all, target) = (all.join("`, `"), self.f.target.name);
                format!("`{op}` reads the scalars `{all}`, and {target} lets it read {most}")
            }
            Fault::At(k, why) => self.operand(*k, *why, say),
        }
    }

    /// Why a field does not hold its value.
    fn value(&self, name: FieldName, say: &mut Say) -> String {
        let field = self
            .op
            .modifiers()
            .into_iter()
            .find(|f| f.name == Some(name));
        let given = self.i.fields.iter().find(|(n, _)| *n == name);
        let (field, given) = field.zip(given).expect("both have it");
        let text = match &given.1 {
            Field::Int(v) => v.to_string(),
            Field::Name(v) => v.clone(),
            Field::Bits(v) => format!("{v:?}"),
        };
        let takes = match field.holds {
            Holds::Name(all) => {
                let all: Vec<&str> = all.iter().map(|n| n.0).collect();
                say.meant(&text, all.iter().copied());
                format!("one of {}", quoted(&all))
            }
            Holds::Control(all) => {
                let meant = |c: &&Control| text.starts_with(&format!("{}:", c.0));
                let one = all.iter().filter(meant).map(control).next();
                let all = all.iter().map(|c| control(c).0).collect::<Vec<_>>();
                let one = one.map(|(first, last)| format!("`{first}` to `{last}`"));
                one.unwrap_or_else(|| format!("one like `{}`", all.join("`, `")))
            }
            Holds::List => {
                let n = field.bits.iter().filter(|b| b.1 > 0).count();
                format!("a list of {n} bits, one for each operand it can change")
            }
            Holds::Eights => "a list of 8 lanes, each 0 to 7".into(),
            _ => {
                if matches!(
                    name,
                    FieldName::Offset | FieldName::Offset0 | FieldName::Offset1
                ) {
                    say.help = "add the rest to the address".into();
                }
                let (lo, hi) = field.range();
                format!("{lo} to {hi}")
            }
        };
        format!("`{name}` of `{}` is {takes}, not `{text}`", self.op.name)
    }

    /// The code that copies operand `k` to a register its slot takes.
    fn copy(&self, k: usize) -> String {
        let (o, slot, it) = (&self.i.args[k], &self.op.slots[k], self.text(k));
        let bare = match o.arg {
            // As bits: the DSL has no type for a float of another size.
            Arg::Float(x) if slot.bits != 32 => {
                round(x, slot).map_or_else(String::new, |x| format!("{:#x}", x.0))
            }
            _ => self.bare(k),
        };
        let constant = matches!(o.arg, Arg::Int(_) | Arg::Float(_));
        let other = |j: usize| j != k && (self.scalar(j) || self.literal(j));
        let alone = constant && !(0..self.i.args.len()).any(other);
        let scalar = slot.takes(Take::S) && (alone || !slot.takes(Take::V));
        let lanes = !constant && !self.scalar(k);
        match (ty(slot), scalar) {
            (Some(ty), true) if lanes => {
                format!("write `S.{ty}(first_lane({bare}))` in place of `{it}`: a copy in an SGPR")
            }
            (Some(ty), true) => {
                format!("write `S.{ty}({bare})` in place of `{it}`: a copy in an SGPR")
            }
            (Some(ty), false) if slot.takes(Take::V) => {
                format!("write `V.{ty}({bare})` in place of `{it}`: a copy in a VGPR")
            }
            _ => String::new(),
        }
    }

    /// The code that writes operand `k` through a register its slot takes.
    fn copy_back(&self, k: usize) -> String {
        let (slot, to) = (&self.op.slots[k], self.bare(k));
        match (ty(slot), slot.takes(Take::V)) {
            (Some(ty), true) if self.scalar(k) => {
                format!("write `x = V.{ty}()`, and after it `{to}[...] = first_lane(x)`")
            }
            (Some(ty), true) => format!("write `x = V.{ty}()`, and after it `{to}[...] = x`"),
            (Some(ty), false) => format!("write `x = S.{ty}()`, and after it `{to}[...] = x`"),
            _ => String::new(),
        }
    }

    /// Whether operand `k` is written as a literal.
    fn literal(&self, k: usize) -> bool {
        let arg = &self.i.args[k].arg;
        let number = matches!(arg, Arg::Int(_) | Arg::Float(_));
        number && constant(arg, &self.op.slots[k]).0.is_none()
    }

    /// Which operand `k` is, to someone who counts them in the call.
    fn place(&self, k: usize) -> String {
        let (op, slots) = (self.op.name, self.op.slots);
        let one = slots.get(1).is_none_or(|s| s.role == Role::R);
        match k {
            0 if one && slots[0].role != Role::R => format!("the destination of `{op}`"),
            _ => format!("operand {} of `{op}`", k + 1),
        }
    }

    /// The file of operand `k`, and its registers, or as many of no value.
    fn registers(&self, k: usize) -> Option<(File, Reg)> {
        match self.i.args[k].arg {
            Arg::Reg(r) => Some((self.f.values[r.val as usize].file, r)),
            Arg::Named(_, n) => Some((File::S, Reg::new(0, 0, n))),
            _ => None,
        }
    }

    /// Whether operand `k` is registers of the scalar file.
    fn scalar(&self, k: usize) -> bool {
        self.registers(k).is_some_and(|r| r.0 == File::S)
    }

    /// Operand `k` without its sign.
    fn bare(&self, k: usize) -> String {
        match &self.i.args[k].arg {
            Arg::Reg(r) => self.f.reg_name(*r),
            Arg::Named(cell, n) => self.f.target.register_name(*cell, *n),
            // In hex where that is how one would write it.
            Arg::Int(v) if *v > 9999 => format!("{v:#x}"),
            Arg::Int(v) => v.to_string(),
            Arg::Float(x) => format!("{x:?}"),
            Arg::Label(name) => name.clone(),
        }
    }

    /// Operand `k` as it was written.
    fn text(&self, k: usize) -> String {
        let (bare, o) = (self.bare(k), &self.i.args[k]);
        let sized = if o.abs { format!("|{bare}|") } else { bare };
        format!("{}{sized}", if o.neg { "-" } else { "" })
    }

    /// What operand `k` is.
    fn what(&self, k: usize) -> String {
        let it = self.text(k);
        match &self.i.args[k].arg {
            Arg::Reg(r) => {
                let file = self.f.values[r.val as usize].file;
                format!("`{it}`, {}", files(file, r.n))
            }
            Arg::Int(_) | Arg::Float(_) => format!("the constant `{it}`"),
            Arg::Label(_) => format!("`{it}`, which is no register"),
            Arg::Named(..) => format!("`{it}`"),
        }
    }
}

/// What an operand may be.
fn takes(slot: &Slot) -> String {
    let n = slot.bits.div_ceil(32);
    let all = [
        (Take::V, files(File::V, n)),
        (Take::S, files(File::S, n)),
        (Take::A, files(File::A, n)),
        (Take::M0, "`O.M0`".into()),
        (Take::Literal, "a constant".into()),
        (Take::Inline, "an inline constant".into()),
        (Take::Number, "a number".into()),
        (Take::Label, "a label".into()),
        (Take::Off, "`\"off\"`".into()),
        (Take::Zero, "0".into()),
    ];
    let all = all.into_iter().filter(|t| slot.takes(t.0));
    let all = all.filter(|t| t.0 != Take::Inline || !slot.takes(Take::Literal));
    let mut all: Vec<String> = all.map(|t| t.1).collect();
    let last = all.pop().unwrap_or_default();
    if all.is_empty() {
        last
    } else {
        format!("{} or {last}", all.join(", "))
    }
}

/// The type of a copy of what goes in `slot`, where the DSL has one.
fn ty(slot: &Slot) -> Option<&'static str> {
    match (slot.bits, slot.num) {
        (32, Num::Float) => Some("f32"),
        (..=32, _) => Some("u32"),
        (64, _) => Some("u64"),
        _ => None,
    }
}

type Control = (&'static str, u64, u64, u64);

/// The first and last way to write a control.
fn control(&(name, _, least, most): &Control) -> (String, String) {
    match (name, most) {
        ("quad_perm", _) => ("quad_perm:[0,0,0,0]".into(), "quad_perm:[3,3,3,3]".into()),
        (_, 0) => (name.into(), name.into()),
        _ => (format!("{name}:{least}"), format!("{name}:{most}")),
    }
}

const INLINE: &str =
    "the constants with a code of their own are -16 to 64, 0.5, 1.0, 2.0, 4.0, their negatives and 1/(2π)";

/// `n` registers of `file`.
pub fn files(file: File, n: u32) -> String {
    match (n, file) {
        (1, File::V) => "a VGPR".into(),
        (1, File::S) => "an SGPR".into(),
        (1, File::A) => "an AGPR".into(),
        _ => format!("{n} {}GPRs", file.letter().to_ascii_uppercase()),
    }
}

fn quoted(names: &[&str]) -> String {
    match names {
        [] => "none".into(),
        _ => format!("`{}`", names.join("`, `")),
    }
}

/// The name of `all` a typo of which `name` is.
pub fn nearest<'a>(name: &str, all: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let far = |other: &str| {
        let mut row: Vec<usize> = (0..=other.len()).collect();
        for (i, a) in name.bytes().enumerate() {
            let mut diagonal = std::mem::replace(&mut row[0], i + 1);
            for (j, b) in other.bytes().enumerate() {
                let same = diagonal + usize::from(a != b);
                diagonal = row[j + 1];
                row[j + 1] = same.min(row[j] + 1).min(diagonal + 1);
            }
        }
        row[other.len()]
    };
    let (distance, near) = all.map(|n| (far(n), n)).min_by_key(|n| n.0)?;
    (distance <= name.len().div_ceil(3)).then_some(near)
}

/// Why the target has no `name` of `n` operands.
pub fn no_op(t: &Target, name: &str, n: usize, loc: u32) -> Diag {
    let all: Vec<&Op> = t.named(name).collect();
    let mut say = Say::default();
    if let Some(op) = all.first() {
        let counts = all.iter().map(|o| o.slots.len().to_string());
        let counts = counts
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let each = op.slots.iter().map(|s| match s.role {
            Role::R => takes(s),
            _ => takes(s) + " it writes",
        });
        let each = each.collect::<Vec<_>>().join("; ");
        say.note = format!("it takes {}", if each.is_empty() { "none" } else { &each });
        let what = format!("`{name}` takes {} operands, not {n}", counts.join(" or "));
        return say.diag("operand-count", loc, what);
    }
    let others = table::TARGETS
        .iter()
        .filter_map(|o| Some((o.name, o.named(name).next()?)));
    let others: Vec<(&str, &Op)> = others.collect();
    if let Some((other, op)) = others.first() {
        let have: Vec<&str> = others.iter().map(|o| o.0).collect();
        match t.offered().find(|o| o.canon == op.canon) {
            Some(op) => say.help = format!("what {other} calls so is `{}` here", op.name),
            None => say.note = format!("it is an instruction of {}", have.join(" and ")),
        }
    } else {
        let dotted = name.contains('.');
        say.meant(
            name,
            t.offered()
                .map(|o| (if dotted { o.canon } else { o.name }).key()),
        );
    }
    say.diag("unknown-op", loc, format!("{} has no `{name}`", t.name))
}

/// That `op` has no field `name`, which no other op has either.
pub fn no_field(op: &Op, name: &str, loc: u32) -> Diag {
    let mut say = Say::default();
    let what = say.no_field(op, name);
    say.diag("unknown-field", loc, what)
}

/// Why a wait has no counter `name`.
fn no_counter(t: &Target, name: &str, loc: u32) -> Diag {
    let names: Vec<_> = t.groups.iter().map(|g| g.0).collect();
    let what = format!("{} has no counter `{name}`", t.name);
    let help = format!("it has {}", quoted(&names));
    Diag::new(Kind::Schedule, "unknown-counter", loc, what).help(help)
}

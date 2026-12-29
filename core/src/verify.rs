//! Whether each instruction exists in the form it was written, and if not, what to write instead.

use crate::diag::{Diag, Kind};
use crate::encode::{constant, round, word, Fault};
use crate::ir::{Arg, Field, File, Func, Inst, M0, VCC, VIRTUAL};
use crate::table::{self, BitField, By, Holds, Num, Op, Role, Slot, Target};

/// The instructions no encoding takes.
pub fn check(f: &Func) -> Vec<Diag> {
    let faults = |i| word(f, i).err().map(|faults| explain(f, i, &faults));
    f.insts().filter_map(|(_, i)| faults(i)).flatten().collect()
}

/// A finding for each fault of `i`.
pub fn explain(f: &Func, i: &Inst, faults: &[Fault]) -> Vec<Diag> {
    faults
        .iter()
        .map(|fault| Written { f, i }.explain(fault))
        .collect()
}

/// An instruction as its author wrote it.
struct Written<'a> {
    f: &'a Func,
    i: &'a Inst,
}

impl Written<'_> {
    fn explain(&self, fault: &Fault) -> Diag {
        let (op, target) = (self.i.op.name, self.f.target.name);
        let new = |code, what: String| Diag::new(Kind::Form, code, self.i.loc, what);
        match *fault {
            Fault::Operand(k) => {
                let (it, place, slot) = (self.what(k), self.place(k), &self.i.op.slots[k]);
                let what = format!("{place} of `{op}` is {}, not {it}", takes(slot));
                let diag = new("wrong-operand", what);
                match &self.i.args[k].arg {
                    Arg::Label(name) => {
                        match nearest(name, self.f.target.registers.iter().map(|r| r.0)) {
                            Some(near) => diag.help(format!("there is a register `{near}`")),
                            None => diag,
                        }
                    }
                    _ if slot.role == Role::R => self.copied(diag, k),
                    _ => {
                        let Some(ty) = self.ty(k) else { return diag };
                        let file = if slot.takes.v { "V" } else { "S" };
                        let from = if slot.takes.v && self.file(k) == File::S {
                            "first_lane(x)"
                        } else {
                            "x"
                        };
                        diag.help(format!(
                            "write `x = {file}.{ty}()`, and after it `{}[...] = {from}`",
                            self.bare(k)
                        ))
                    }
                }
            }
            Fault::Width(k, want) => {
                let Arg::Reg(r) = self.i.args[k].arg else {
                    let what = format!("{} of `{op}` is {}", self.place(k), dwords(want));
                    return new(
                        "operand-width",
                        format!("{what}, and `{}` is not", self.text(k)),
                    );
                };
                let (it, place) = (self.text(k), self.place(k));
                let what = format!("`{it}` is {}, and {place} of `{op}` is {want}", dwords(r.n));
                let diag = new("operand-width", what);
                let name = &self.f.values[r.val as usize].names[0];
                let diag = match self.i.op.slots[k].by {
                    By::Nothing => diag,
                    By::Fields(names, _) => diag.note(format!(
                        "how many it is follows from `{}`",
                        names.join("` and `")
                    )),
                    By::Base(_) => diag.note(
                        "an address is 2 dwords, or beside a pointer in SGPRs an offset of 1",
                    ),
                };
                if want < r.n {
                    let parts = match want {
                        1 if r.n == 2 => {
                            format!("{name}[{}]`, or of a 64-bit one `{name}.lo", r.lo)
                        }
                        1 => format!("{name}[{}]", r.lo),
                        _ => format!("{name}[{}:{}]", r.lo, r.lo + want),
                    };
                    return diag.help(format!("say which part: `{parts}`"));
                }
                let file = home(self.f.values[r.val as usize].file);
                diag.help(format!(
                    "a value of {} is `{file}.u32(n={want})`",
                    dwords(want)
                ))
            }
            Fault::Align(k, by) => {
                let (it, n) = (self.text(k), by);
                let Arg::Reg(r) = self.i.args[k].arg else {
                    unreachable!("named ones may be anywhere")
                };
                let file = self.f.values[r.val as usize].file;
                let at = self.f.cells(r).start;
                let kind = files(file, r.n);
                if at < VIRTUAL {
                    let at = format!("{}{}", file.letter(), at - file.base());
                    let what = format!("`{it}` is at {at}, and {kind} start at a multiple of {n}");
                    return new("misaligned", what)
                        .help(format!("give it `at=` a multiple of {n}"));
                }
                let what = format!(
                    "`{it}` starts at dword {}, and {kind} at a multiple of {n}",
                    r.lo
                );
                let lo = r.lo / by * by;
                let whole = &self.f.values[r.val as usize].names[0];
                new("misaligned", what)
                    .help(format!(
                        "begin at an earlier one: `{whole}[{lo}:{}]`",
                        lo + r.n
                    ))
                    .help(format!(
                        "or copy it into a value of its own: `{}.u32(n={})`",
                        home(file),
                        r.n
                    ))
            }
            Fault::High(k) => {
                let what = format!(
                    "`{}` is placed past v127, where `{op}` reaches no 16 bits",
                    self.text(k)
                );
                new("far-half", what).help("pin it lower, with `at=`, or keep fewer values at once")
            }
            Fault::Sign(k) => {
                let (it, o) = (self.text(k), &self.i.args[k]);
                let what = format!("{} of `{op}` takes no sign: `{it}`", self.place(k));
                let float = self.i.op.slots[k].num != Num::Int;
                let bare = self.bare(k);
                let code = match (float, o.neg, o.abs) {
                    (false, true, false) => format!("V.i32(0 - {bare})"),
                    (_, true, true) => format!("V.f32(-abs({bare}))"),
                    (_, true, false) => format!("V.f32(-{bare})"),
                    _ => format!("V.f32(abs({bare}))"),
                };
                new("no-sign", what).help(format!("compute it first: `{code}`"))
            }
            Fault::Vcc(k) => {
                let what = format!(
                    "{} of `{op}` is `O.VCC` only, not {}",
                    self.place(k),
                    self.what(k)
                );
                let mov = match self.i.op.slots[k].role {
                    Role::R => format!(
                        "copy it there first: `b.emit(O.op(\"s.mov.mask\", O.VCC, {}))`",
                        self.bare(k)
                    ),
                    _ => "write `O.VCC`, and copy it from there".into(),
                };
                new("vcc-only", what).help(mov)
            }
            Fault::Mixed(k, j) => {
                let what = format!(
                    "`{op}` takes {} and {} of one file",
                    self.place(j),
                    self.place(k)
                );
                let both = format!("{} beside {}", self.what(j), self.what(k));
                new("mixed-files", what)
                    .here(both)
                    .help("make both values of `V`, or both of `A`")
            }
            Fault::Literal(k) => {
                let (it, place) = (self.text(k), self.place(k));
                let what = format!("{place} of `{op}` takes no literal, and `{it}` needs one");
                let diag = new("no-literal", what).note(INLINE);
                let reads = (0..self.i.args.len()).filter(|&j| self.i.op.slots[j].role == Role::R);
                let other = reads.clone().find(|&j| {
                    let mut i = self.i.clone();
                    i.args.swap(j, k);
                    word(self.f, &i).is_ok()
                });
                let diag = match other {
                    Some(j) => diag.note(format!("{} takes one", self.place(j))),
                    None => diag,
                };
                self.copied(diag, k)
            }
            Fault::Literals(k) => {
                let first = (0..k).find(|&j| self.literal(j)).unwrap_or(k);
                let (first, it) = (self.text(first), self.text(k));
                let what =
                    format!("`{it}` is a second literal beside `{first}`, and `{op}` holds one");
                self.copied(new("two-literals", what), k)
            }
            Fault::Constant(k) => self.constant(k),
            Fault::Range(k, lo, hi) => {
                let (it, place) = (self.text(k), self.place(k));
                new(
                    "out-of-range",
                    format!("{place} of `{op}` is {lo} to {hi}, not {it}"),
                )
            }
            Fault::Bus(most) => {
                let scalars = self.scalars();
                let all: Vec<&str> = scalars.iter().map(|s| s.0.as_str()).collect();
                let what = format!(
                    "`{op}` reads {} scalars, `{}`, and {target} lets it read {most}",
                    all.len(),
                    all.join("`, `")
                );
                let diag = new("constant-bus", what);
                let diag = match scalars.iter().any(|s| s.2) {
                    true => diag.note("a literal counts as one"),
                    false => diag,
                };
                match scalars
                    .iter()
                    .rev()
                    .find(|s| self.i.op.slots.get(s.1).is_some_and(|s| s.takes.v))
                {
                    Some(s) => self.copied(diag, s.1),
                    None => diag,
                }
            }
            Fault::Field(ref name) => {
                let fields = self.fields();
                let diag = new("unknown-field", format!("`{op}` has no field `{name}`"));
                let names = || fields.iter().map(|f| f.name);
                match nearest(name, names()) {
                    Some(near) => diag.help(format!("there is a field `{near}`")),
                    None if fields.is_empty() => diag.note("it has none"),
                    None => diag.note(format!(
                        "it has `{}`",
                        names().collect::<Vec<_>>().join("`, `")
                    )),
                }
            }
            Fault::Value(ref name) => self.value(name),
            Fault::Missing(name) => {
                let field = self
                    .fields()
                    .iter()
                    .find(|f| f.name == name)
                    .expect("it is one of them");
                let example = match field.holds {
                    Holds::Name(all) => format!("\"{}\"", all[0].0),
                    Holds::Control(all) => format!("\"{}\"", control(&all[1]).0),
                    Holds::Flag | Holds::On => "True".into(),
                    _ => "0".into(),
                };
                let what = format!("`{op}` needs the field `{name}`");
                new("missing-field", what).help(format!("give it, as `{name}={example}`"))
            }
        }
    }

    /// Why a constant fits no operand.
    fn constant(&self, k: usize) -> Diag {
        let (slot, it) = (&self.i.op.slots[k], self.text(k));
        let place = format!("{} of `{}`", self.place(k), self.i.op.name);
        let new = |what: String| Diag::new(Kind::Form, "bad-constant", self.i.loc, what);
        match self.i.args[k].arg {
            Arg::Float(x) => match (slot.bits, slot.num, round(x, slot)) {
                (_, Num::Packed, _) => {
                    let what = format!(
                        "{place} is a vector of small numbers, and `{it}` has no code there"
                    );
                    new(what)
                        .note(INLINE)
                        .help("write the bits of the whole vector, as an integer")
                }
                (16 | 64, Num::Int | Num::SignExtended, _) => new(format!(
                    "{place} is an integer of {} bits, and `{it}` a float",
                    slot.bits
                )),
                (bits, _, None) => {
                    let bits = if bits > 64 { 32 } else { bits };
                    new(format!("{place} is an f{bits}, which cannot hold `{it}`"))
                }
                (.., Some(_)) => {
                    let what =
                        format!("a literal gives an f64 its high dword, and `{it}` needs both");
                    self.copied(new(what), k)
                }
            },
            Arg::Int(v) if (slot.bits, slot.num) == (64, Num::Float) => {
                let what = format!("{place} is an f64, and `{it}` an integer");
                new(what).help(format!("write it as a float: `{v}.0`"))
            }
            _ if slot.bits == 64 => {
                let sign = if slot.num == Num::Int {
                    ""
                } else {
                    ", sign-extended"
                };
                let what =
                    format!("a literal is the low 32 bits of {place}{sign}, and `{it}` needs more");
                self.copied(new(what), k)
            }
            _ => new(format!(
                "{place} is {} bits, and `{it}` needs more",
                slot.bits
            )),
        }
    }

    /// Why a field does not hold its value.
    fn value(&self, name: &str) -> Diag {
        let field = self
            .fields()
            .iter()
            .find(|f| f.name == name)
            .expect("it is one of them");
        let given = self
            .i
            .fields
            .iter()
            .find(|(n, _)| n == name)
            .expect("it was given");
        let text = match &given.1 {
            Field::Int(v) => v.to_string(),
            Field::Name(v) => format!("\"{v}\""),
            Field::Bits(v) => format!("{v:?}"),
        };
        let (lo, hi) = field.range();
        let quoted = |names: Vec<String>| match &names[..] {
            [one] => format!("`{one}`"),
            _ => format!("one of `{}`", names.join("`, `")),
        };
        let takes = match field.holds {
            Holds::Name(all) => quoted(all.iter().map(|n| format!("\"{}\"", n.0)).collect()),
            Holds::Control(all) => {
                let meant = |c: &&Control| text[1..].starts_with(&format!("{}:", c.0));
                let one = all.iter().filter(meant);
                let some = if one.clone().next().is_some() {
                    one.collect()
                } else {
                    all.iter().collect::<Vec<_>>()
                };
                let ends = some.into_iter().map(|c| match control(c) {
                    (first, last) if first == last => format!("\"{first}\""),
                    (first, last) => format!("\"{first}\"` to `\"{last}\""),
                });
                quoted(ends.collect())
            }
            Holds::List => {
                let n = field.bits.iter().filter(|b| b.1 > 0).count();
                format!("a list of {n} bits, one for each operand it can change")
            }
            _ => format!("{lo} to {hi}"),
        };
        let what = format!("`{name}` of `{}` is {takes}, not `{text}`", self.i.op.name);
        let diag = Diag::new(Kind::Form, "field-value", self.i.loc, what);
        match (field.holds, &given.1) {
            (Holds::Name(all), Field::Name(v)) => match nearest(v, all.iter().map(|n| n.0)) {
                Some(near) => diag.help(format!("did you mean `{name}=\"{near}\"`?")),
                None => diag,
            },
            (_, Field::Int(v)) if name.starts_with("offset") && (*v > hi || *v < lo) => {
                diag.help("add the rest to the address")
            }
            _ => diag,
        }
    }

    /// `diag`, with the code that copies operand `k` to a register its slot takes.
    fn copied(&self, diag: Diag, k: usize) -> Diag {
        let (o, slot) = (&self.i.args[k], &self.i.op.slots[k]);
        let bare = match o.arg {
            // As bits, where the DSL has no type for such a float.
            Arg::Float(x) if slot.bits != 32 => {
                round(x, slot).map_or_else(|| self.bare(k), |v| format!("{:#x}", v.0))
            }
            _ => self.bare(k),
        };
        let from = match o.arg {
            Arg::Reg(r) => Some(self.f.values[r.val as usize].file),
            _ => None,
        };
        let other = |j: usize| j != k && self.scalars().iter().any(|s| s.1 == j);
        let free = from.is_none() && !(0..self.i.args.len()).any(other);
        let file = match slot.takes {
            t if t.s && (free || !t.v) => "S",
            t if t.v => "V",
            t if t.a => "A",
            _ => return diag,
        };
        let Some(ty) = self.ty(k) else { return diag };
        let copy = match (from, file) {
            (Some(File::V | File::A), "S") => format!("first_lane({bare})"),
            _ => bare,
        };
        let it = self.text(k);
        diag.help(
            format!("write `{file}.{ty}({copy})` in place of `{it}`: a copy in an {file}GPR")
                .replace("an V", "a V"),
        )
    }

    /// The type of a copy of operand `k`, where the DSL has one.
    fn ty(&self, k: usize) -> Option<&'static str> {
        let slot = &self.i.op.slots[k];
        match (slot.bits, slot.num) {
            (32, Num::Float) => Some("f32"),
            (..=32, _) => Some("u32"),
            (64, _) => Some("u64"),
            _ => None,
        }
    }

    /// Whether operand `k` is written as a literal.
    fn literal(&self, k: usize) -> bool {
        let arg = &self.i.args[k].arg;
        let number = matches!(arg, Arg::Int(_) | Arg::Float(_));
        number && constant(arg, &self.i.op.slots[k]).0.is_none()
    }

    /// The scalars it reads, once each: its text, its operand, and whether it is a literal.
    fn scalars(&self) -> Vec<(String, usize, bool)> {
        let mut out: Vec<(String, usize, bool)> = Vec::new();
        for (k, (o, slot)) in self.i.args.iter().zip(self.i.op.slots).enumerate() {
            let literal = self.literal(k);
            let scalar = match o.arg {
                Arg::Reg(r) => self.f.values[r.val as usize].file == File::S,
                Arg::Named(cell, n) => n > 0 && !(slot.takes.m0 && cell == M0),
                _ => literal,
            };
            if scalar && slot.role.has(Role::R) && !out.iter().any(|s| s.0 == self.bare(k)) {
                out.push((self.bare(k), k, literal));
            }
        }
        if self.i.op.reads.iter().any(|r| r.start == VCC) {
            out.insert(0, ("vcc".into(), usize::MAX, false));
        }
        out
    }

    /// Every field it may be given.
    fn fields(&self) -> &'static [BitField] {
        self.i
            .op
            .encodings
            .last()
            .expect("an op has an encoding")
            .0
            .modifiers
    }

    /// Which operand `k` is, to someone who counts them in the call.
    fn place(&self, k: usize) -> String {
        let writes = self
            .i
            .op
            .slots
            .iter()
            .take_while(|s| s.role != Role::R)
            .count();
        match (k, writes) {
            (0, 1) => "the destination".into(),
            (0, 2..) => "the first destination".into(),
            (1, 2..) => "the second destination".into(),
            _ => format!("operand {}", k + 1),
        }
    }

    /// The file of operand `k`, a register.
    fn file(&self, k: usize) -> File {
        match self.i.args[k].arg {
            Arg::Reg(r) => self.f.values[r.val as usize].file,
            _ => File::S,
        }
    }

    /// Operand `k` without its sign.
    fn bare(&self, k: usize) -> String {
        match &self.i.args[k].arg {
            Arg::Reg(r) => self.f.reg_name(*r),
            Arg::Named(_, 0) => "off".into(),
            Arg::Named(cell, n) => {
                let named = self
                    .f
                    .target
                    .registers
                    .iter()
                    .find(|r| (r.1, r.2) == (*cell, *n));
                named.map_or_else(|| format!("s{cell}"), |r| r.0.to_owned())
            }
            Arg::Int(v) => number(*v),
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
            Arg::Reg(r) => format!("`{it}`, {}", files(self.f.values[r.val as usize].file, r.n)),
            Arg::Int(_) | Arg::Float(_) => format!("the constant `{it}`"),
            Arg::Label(_) => format!("`{it}`, which is no register"),
            Arg::Named(..) => format!("`{it}`"),
        }
    }
}

/// What an operand may be.
fn takes(slot: &Slot) -> String {
    let (t, n) = (slot.takes, slot.bits.div_ceil(32));
    let constant = if t.literal {
        "a constant"
    } else {
        "an inline constant"
    };
    let all = [
        (t.v, files(File::V, n)),
        (t.s, files(File::S, n)),
        (t.a, files(File::A, n)),
        (t.m0 && !t.s, "`O.M0`".into()),
        (t.inline || t.literal, constant.into()),
        (t.imm, "a number".into()),
        (t.label, "a label".into()),
        (t.off, "`\"off\"`".into()),
        (t.zero, "0".into()),
    ];
    let mut all: Vec<String> = all.into_iter().filter(|t| t.0).map(|t| t.1).collect();
    let last = all.pop().unwrap_or_default();
    if all.is_empty() {
        last
    } else {
        format!("{} or {last}", all.join(", "))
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

fn home(file: File) -> &'static str {
    match file {
        File::V => "V",
        File::S => "S",
        File::A => "A",
    }
}

/// `n` registers of `file`.
fn files(file: File, n: u32) -> String {
    match (n, file) {
        (1, File::V) => "a VGPR".into(),
        (1, _) => format!("an {}GPR", home(file)),
        _ => format!("{n} {}GPRs", home(file)),
    }
}

fn dwords(n: u32) -> String {
    format!("{n} dword{}", if n == 1 { "" } else { "s" })
}

/// An integer, in hex where that is how one would write it.
fn number(v: i64) -> String {
    if v > 9999 {
        format!("{v:#x}")
    } else {
        v.to_string()
    }
}

/// The name of `all` a typo of which `name` is.
pub fn nearest<'a>(name: &str, all: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let far = |other: &str| {
        let mut row: Vec<usize> = (0..=other.len()).collect();
        for (i, a) in name.bytes().enumerate() {
            let mut diagonal = std::mem::replace(&mut row[0], i + 1);
            for (j, b) in other.bytes().enumerate() {
                let new = (diagonal + usize::from(a != b))
                    .min(row[j] + 1)
                    .min(row[j + 1] + 1);
                diagonal = std::mem::replace(&mut row[j + 1], new);
            }
        }
        row[other.len()]
    };
    let (distance, near) = all.map(|n| (far(n), n)).min_by_key(|n| n.0)?;
    (distance <= name.len().div_ceil(3)).then_some(near)
}

/// Why the target has no `name` of `n` operands.
pub fn no_op(t: &Target, name: &str, n: usize, loc: u32) -> Diag {
    let new = |code, what| Diag::new(Kind::Form, code, loc, what);
    let all: Vec<&Op> = t.named(name).collect();
    if !all.is_empty() {
        let mut counts: Vec<String> = all.iter().map(|o| o.slots.len().to_string()).collect();
        counts.dedup();
        let what = format!("`{name}` takes {} operands, not {n}", counts.join(" or "));
        let each = |s: &Slot| match s.role {
            Role::R => takes(s),
            _ => format!("{} it writes", takes(s)),
        };
        let shape = |o: &&Op| o.slots.iter().map(each).collect::<Vec<_>>().join("; ");
        let shapes = all.iter().filter(|o| !o.slots.is_empty());
        return shapes.fold(new("operand-count", what), |d, o| {
            d.note(format!("it takes: {}", shape(o)))
        });
    }
    let diag = new("unknown-op", format!("{} has no `{name}`", t.name));
    let others = table::TARGETS
        .iter()
        .filter_map(|o| Some((o.name, o.named(name).next()?)));
    if let Some((other, op)) = others.clone().next() {
        return match t.ops.iter().find(|o| o.canon == op.canon) {
            Some(same) => diag.help(format!(
                "what {other} calls `{name}` is `{}` here",
                same.name
            )),
            None => {
                let names: Vec<&str> = others.map(|o| o.0).collect();
                diag.note(format!("it is an instruction of {}", names.join(" and ")))
            }
        };
    }
    let dots = name.contains('.');
    let names = t.ops.iter().map(|o| if dots { o.canon } else { o.name });
    match nearest(name, names) {
        Some(near) => diag.help(format!("there is `{near}`")),
        None => diag,
    }
}

/// Why a wait has no counter `name`.
pub fn no_counter(t: &Target, name: &str, loc: u32) -> Diag {
    let names: Vec<_> = t.groups.iter().map(|g| format!("`{}`", g.0)).collect();
    let what = format!("{} has no counter `{name}`", t.name);
    Diag::new(Kind::Schedule, "unknown-counter", loc, what)
        .help(format!("it has {}", names.join(", ")))
}

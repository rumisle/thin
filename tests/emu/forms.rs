//! Writes programs that run every op of the tables, in every form its operands and fields have.
//!
//!     cargo run --example forms -- <target> <directory> [part of the ops' names]
//!
//! A kernel holds many cases. A case gives its instruction registers of known contents, runs it, and
//! stores what it wrote and the scalar state after it: so one launch tries hundreds. The registers
//! come from the kernel's first buffer; `tests/emu/ops.py`, which makes it, reads of `forms.tsv`
//! where each is, and where the cases' results are. The second buffer takes the results.
//!
//! What an op takes is its row's to say. Nothing here lists ops, but the few that no program can
//! show the work of.

#[path = "../common/mod.rs"]
mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::Path;

use _core::encode::{encode, word, Fault, Why};
use _core::flow::Cfg;
use _core::hazards;
use _core::ir::What;
use _core::object::{elf, Placed};
use _core::table::{self, By, Dual, Flag, Holds, Num, Op, Role, Slot, Take, Target, Unit};

/// The first VGPR of what the instructions write. Below v128, so 16-bit ops reach it.
const TO: u32 = 8;
/// A bank of registers: a kind of value, for each of four operands.
const BANKS: [&str; 5] = ["int", "f16", "f32", "f64", "packed"];
/// The first VGPR of the banks, four dwords an operand.
const FROM: u32 = 40;
/// The first VGPR of the wide operands: 32 dwords each, for three.
const WIDE: u32 = 120;
/// The rows of a workgroup's part of the first buffer, a dword a lane each: two of scalars, then
/// the VGPRs of the banks and the wide operands.
const INPUTS: u32 = 2 + END - FROM;
/// One past the last VGPR.
const END: u32 = 216;
/// The first SGPR of the banks: two dwords for each of three operands.
const SCALARS: u32 = 20;
/// The first SGPR that instructions write.
const TO_S: u32 = 64;

/// What a case cannot show, by a part of the name.
const LEFT_OUT: [(&str, &str); 18] = [
    ("s_getpc", "jumps"),
    ("s_setpc", "jumps"),
    ("s_swappc", "jumps"),
    ("s_rfe", "jumps"),
    ("s_sendmsg", "messages"),
    ("s_sethalt", "stops the wave"),
    ("s_setkill", "stops the wave"),
    ("s_trap", "stops the wave"),
    ("s_code_end", "stops the wave"),
    ("s_wait_event", "stops the wave"),
    ("movrel", "registers by a number"),
    ("s_set_gpr", "registers by a number"),
    ("s_setvskip", "registers by a number"),
    ("s_atomic", "no such unit"),
    ("s_atc", "no such unit"),
    ("_format", "typed buffers"),
    ("_bvh", "ray tracing"),
    ("addtid", "addresses by M0"),
];

/// An instruction to try.
#[derive(Clone, Debug)]
struct Form {
    op: &'static Op,
    args: Vec<String>,
    fields: BTreeMap<&'static str, String>,
    /// The second half of a dual instruction.
    pair: Option<(&'static Op, Vec<String>)>,
    /// MODE's round and denormal bits.
    mode: u32,
    /// How a memory op's addresses are.
    reach: Reach,
}

/// What the lanes of a memory op reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Reach {
    /// Each its own bytes.
    Apart,
    /// Four the same.
    Shared,
    /// Each its own, a byte further than its size likes.
    Odd,
    /// Half of them what is past the buffer's records.
    Past,
}

/// MODE at its default: round to nearest even, denormals kept.
const DEFAULT: u32 = 0xF0;
/// The other modes a float op is tried in: each rounding, then what each kind of denormal does.
const MODES: [u32; 11] = [
    0xF5, 0xFA, 0xFF, 0xC0, 0xD0, 0xE0, 0x30, 0x70, 0xB0, 0x00, 0x05,
];

impl Form {
    fn text(&self) -> String {
        let fields = self.fields.values().map(|f| format!(" {f}"));
        let args = self.args.join(", ");
        let pair = self
            .pair
            .iter()
            .map(|(op, args)| format!(" :: {} {}", op.name, args.join(", ")));
        let (fields, pair) = (fields.collect::<String>(), pair.collect::<String>());
        format!("{} {args}{fields}{pair}", self.op.name)
    }

    /// The number a field holds, 0 where it is not given.
    fn field(&self, name: &str) -> i64 {
        let given = self.fields.get(name).and_then(|f| f.rsplit(':').next());
        given.map_or(0, |v| v.parse().expect("a number"))
    }
}

/// What an operand of a memory op is for; of another op they are all data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Use {
    Data,
    /// A lane's address: 64 bits, or 32 beside a base.
    Address,
    /// A buffer's index, offset, both or neither.
    Index,
    /// Four dwords that describe a buffer.
    Buffer,
    /// An address the wave has one of.
    Base,
    /// An offset the wave has one of.
    Offset,
}

/// Whether `op` reaches memory, the LDS or scratch.
fn memory(op: &Op) -> bool {
    matches!(op.unit, Unit::Smem | Unit::Vmem) || op.is(Flag::Lds)
}

fn scratch(op: &Op) -> bool {
    op.name.key().starts_with("scratch")
}

fn usage(op: &Op, k: usize) -> Use {
    let slot = &op.slots[k];
    let scalar = slot.takes(Take::S);
    let address = op.slots.iter().position(|s| s.role == Role::R);
    if !memory(op) || slot.role != Role::R {
        return Use::Data;
    }
    match (op.unit, slot.by) {
        (_, By::Fields(..)) => Use::Index,
        (Unit::Vmem | Unit::Smem, _)
            if scalar && slot.bits == 128 && (k > 0 || !op.is(Flag::Store)) =>
        {
            Use::Buffer
        }
        (Unit::Smem, _) if op.is(Flag::Store) && k == 0 => Use::Data,
        (Unit::Smem, _) if slot.bits == 64 => Use::Base,
        (Unit::Smem, _) => Use::Offset,
        (Unit::Vmem, _) if op.is(Flag::Flat) && scalar => Use::Base,
        (Unit::Vmem, _) if scalar => Use::Offset,
        (Unit::Vmem, _) if op.is(Flag::Flat) && address == Some(k) => Use::Address,
        (Unit::Ds, _) if address == Some(k) => Use::Address,
        _ => Use::Data,
    }
}

/// The forms there are.
type Seen = BTreeSet<(Vec<u8>, u32, Reach)>;

/// Where a case starts, where its instruction is and how long that is.
type Part = (usize, usize, usize);

/// Deterministic, and good enough.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(0x5851_F42D_4C95_7F2D)
            .wrapping_add(0x1405_7B7E_F767_814F);
        (self.0 >> 33) as usize % n
    }

    fn pick<'a, T>(&mut self, all: &'a [T]) -> &'a T {
        &all[self.below(all.len())]
    }
}

fn registers(file: char, at: u32, n: u32) -> String {
    match n {
        1 => format!("{file}{at}"),
        _ => format!("{file}[{at}:{}]", at + n - 1),
    }
}

/// The dwords of a slot of `bits`.
fn dwords(bits: u32) -> u32 {
    bits.div_ceil(32)
}

/// Where the values for operand `k` are: the bank of its type.
fn bank(slot: &Slot, k: usize, n: u32, file: char) -> u32 {
    let kind = match (slot.num, slot.bits) {
        (Num::Float, 16) => 1,
        (Num::Float, 64) => 3,
        (Num::Float, _) => 2,
        (Num::Packed, _) => 4,
        _ => 0,
    };
    let k = k as u32;
    match file {
        's' => SCALARS + 6 * kind + 2 * (k % 3),
        _ if n > 4 => WIDE + 32 * (k % 3),
        _ => FROM + 16 * kind + 4 * (k % 4),
    }
}

/// The first operand that is read.
fn sources(op: &Op) -> usize {
    op.slots.iter().take_while(|s| s.role == Role::W).count()
}

/// Its operands for who reads the forms: what is done with each, its bits, and the register that has
/// what is in it before if it is written.
fn about(form: &Form) -> String {
    let slots = form.op.slots.iter().enumerate();
    let slot = slots.map(|(k, slot)| {
        let n = dwords(slot.bits);
        let role = match (slot.role, usage(form.op, k)) {
            (Role::R, Use::Data) => "r",
            (Role::R, _) => "at",
            (Role::W, _) => "w",
            (Role::RW, _) => "rw",
        };
        let old = bank(slot, 3, n, 'v') + if n > 4 { 5 } else { 0 };
        format!("{role}:{}:{old}", slot.bits)
    });
    slot.collect::<Vec<_>>().join(" ")
}

/// The bytes of `form`, if it can be.
fn bytes(t: &'static Target, form: &Form) -> Result<Vec<u8>, Vec<Fault>> {
    let mut words = Vec::new();
    for half in form.text().split(" :: ") {
        let f = common::read(t, half);
        words.push(word(&f, f.inst(0).expect("an instruction"))?);
    }
    // The halves of a pair have bits of their own, and may share a literal.
    let bits = words.iter().fold(0, |bits, w| bits | w.bits);
    let size = words.iter().map(|w| w.len).max().expect("a word");
    let mut out = bits.to_le_bytes()[..size].to_vec();
    let literal = words.iter().find_map(|w| w.literal);
    out.extend(literal.iter().flat_map(|l| l.to_le_bytes()));
    Ok(out)
}

/// A modifier's name.
fn name(field: &table::BitField) -> &'static str {
    field.name.expect("a modifier").text()
}

/// Every way to write a field.
fn values(field: &table::BitField) -> Vec<String> {
    let name = name(field);
    let (lo, hi) = field.range();
    match field.holds {
        Holds::Flag | Holds::On if field.required => vec![format!("{name}:1")],
        Holds::Flag | Holds::On => vec![format!("{name}:1"), format!("{name}:0")],
        Holds::List => {
            let n = field.bits.iter().filter(|b| b.1 > 0).count();
            let bits = |v: usize| (0..n).map(|k| (v >> k & 1).to_string()).collect::<Vec<_>>();
            let all = (0..1 << n).map(|v| format!("{name}:[{}]", bits(v).join(",")));
            all.collect()
        }
        Holds::Name(all) => all.iter().map(|n| format!("{name}:{}", n.0)).collect(),
        Holds::Control(all) => {
            let one = |c: &(&str, u64, u64, u64)| match (c.0, c.3) {
                ("quad_perm", _) => {
                    vec!["[3,1,1,0]".into(), "[0,1,2,3]".into(), "[2,2,3,0]".into()]
                }
                (_, 0) => vec![String::new()],
                (_, most) => vec![
                    c.2.to_string(),
                    (most / 2).max(c.2).to_string(),
                    most.to_string(),
                ],
            };
            let write = |name: &str, v: &String| match v.is_empty() {
                true => name.to_owned(),
                false => format!("{name}:{v}"),
            };
            all.iter()
                .flat_map(|c| one(c).iter().map(|v| write(c.0, v)).collect::<Vec<_>>())
                .collect()
        }
        _ => {
            let some = BTreeSet::from([lo, 1, 2, 3, 4, 16, hi / 3, hi]);
            some.into_iter().map(|v| format!("{name}:{v}")).collect()
        }
    }
}

/// What operand `k` may be, the plainest first.
fn choices(t: &Target, op: &Op, k: usize, n: u32) -> Vec<String> {
    let slot = &op.slots[k];
    let some = |all: &[&str]| all.iter().map(|s| (*s).to_owned()).collect();
    let constant = [
        ("s11", Take::S),
        ("0", Take::Zero),
        ("0", Take::Inline),
        ("0", Take::Number),
    ];
    let more = [("64", Take::Inline), ("64", Take::Number)];
    let constant = constant.iter().chain(&more).filter(|c| slot.takes(c.1));
    let constant: Vec<&str> = constant.map(|c| c.0).collect();
    match (usage(op, k), n) {
        (Use::Data, _) => {}
        (Use::Address, _) if scratch(op) => return some(&["v6", "off"]),
        (Use::Address | Use::Index, 1) => return some(&["v6"]),
        (Use::Address, _) => return some(&["v[4:5]"]),
        (Use::Index, _) => return some(&["v[4:5]", "off"]),
        (Use::Buffer, _) => return some(&["s[12:15]"]),
        (Use::Base, _) if scratch(op) => return some(&["off", "s11"]),
        (Use::Base, _) if slot.takes(Take::Off) => return some(&["s[12:13]", "off"]),
        (Use::Base, _) => return some(&["s[12:13]"]),
        (Use::Offset, _) => return some(&constant),
    }
    let mut out: Vec<String> = Vec::new();
    let source = slot.role == Role::R;
    for (take, file) in [(Take::V, 'v'), (Take::S, 's'), (Take::A, 'a')] {
        if slot.takes(take) {
            let after = op.slots[..k]
                .iter()
                .filter(|s| s.role != Role::R && s.takes(take));
            let to = after
                .map(|s| dwords(s.bits).next_multiple_of(4))
                .sum::<u32>();
            let at = match (source, file) {
                (true, _) => bank(slot, k - sources(op).min(k), n, file),
                (_, 's') => TO_S + to,
                _ => TO + to,
            };
            out.push(registers(file, at, n));
        }
    }
    if slot.takes(Take::S) && dwords(slot.bits) <= 2 {
        let named = [
            "vcc", "exec", "null", "scc", "vcc_hi", "exec_lo", "exec_hi", "m0",
        ];
        let fits = |name: &&&str| {
            t.register(name).is_some_and(|r| r.1 == n) && (source || **name == "null")
        };
        out.extend(named.iter().filter(fits).map(|n| (*n).to_owned()));
    }
    let constants: &[&str] = match (slot.num, slot.bits) {
        (Num::Float, 64) => &["0.0", "0.5", "-4.0", "0.15915494309189535"],
        _ => &[
            "0",
            "0.5",
            "-4.0",
            "0.15915494309189535",
            "1",
            "64",
            "-1",
            "-16",
        ],
    };
    if slot.takes(Take::Inline) {
        out.extend(constants.iter().map(|c| (*c).to_owned()));
    } else if slot.takes(Take::Zero) {
        out.push("0".into());
    }
    if slot.takes(Take::Literal) {
        let literals: &[&str] = match (slot.num, slot.bits) {
            (Num::Float, 64) => &["1234.5"],
            (_, 16) => &["0x4248", "0xc123"],
            _ => &["0x40490fdb", "0x12345678", "0xfffffff0"],
        };
        out.extend(literals.iter().map(|c| (*c).to_owned()));
    }
    if slot.takes(Take::Number) {
        out.extend(["3", "0", "0x7fff", "0x1234"].map(str::to_owned));
    }
    if slot.takes(Take::M0) && !slot.takes(Take::S) {
        out.insert(0, "m0".into());
    }
    out
}

/// `form` with what its encoding must have put right: VCC where nothing else goes, as many dwords
/// as the fields ask for, the fields it must be given, one file for two operands.
fn legal(t: &'static Target, mut form: Form) -> Option<(Form, Vec<u8>)> {
    for _ in 0..8 {
        let faults = match bytes(t, &form) {
            Ok(bytes) => return Some((form, bytes)),
            Err(faults) => faults,
        };
        match faults[0] {
            Fault::At(k, Why::Vcc) => form.args[k] = "vcc".into(),
            Fault::At(k, Why::Width(0)) => form.args[k] = "off".into(),
            Fault::At(k, Why::Width(n)) if form.args[k] == "off" => {
                form.args[k] = choices(t, form.op, k, n).swap_remove(0);
            }
            Fault::At(k, Why::Width(n)) => {
                let file = form.args[k].trim_start_matches(['-', '|']).chars().next()?;
                let all = choices(t, form.op, k, n);
                form.args[k] = all.into_iter().find(|c| c.starts_with(file))?;
            }
            Fault::At(k, Why::Mixed(j)) => {
                let file = form.args[j].chars().next()?;
                let all = choices(t, form.op, k, dwords(form.op.slots[k].bits));
                form.args[k] = all.into_iter().find(|c| c.starts_with(file))?;
            }
            Fault::Missing(missing) => {
                let field = form
                    .op
                    .modifiers()
                    .into_iter()
                    .find(|f| f.name == Some(missing))?;
                let all = values(field);
                // (A control that some lanes have no source for.)
                let first = all.iter().find(|v| v.starts_with("row_shr")).or(all.last());
                form.fields.insert(missing.text(), first?.clone());
            }
            _ => return None,
        }
    }
    None
}

/// The forms of `op`: the plain one, each operand and field in every way it can be, the
/// destination over a source, every MODE, and a few of all that at once.
/// What `seen` has is not made again: an op may have a row for each of its encodings.
fn forms(t: &'static Target, op: &'static Op, seen: &mut Seen) -> Option<Vec<Form>> {
    let all: Vec<Vec<String>> = (0..op.slots.len())
        .map(|k| choices(t, op, k, dwords(op.slots[k].bits)))
        .collect();
    if all.iter().any(Vec::is_empty) {
        return None;
    }
    let first = all.iter().map(|c| c[0].clone()).collect();
    let plain = Form {
        op,
        args: first,
        fields: BTreeMap::new(),
        pair: None,
        mode: DEFAULT,
        reach: Reach::Apart,
    };
    let mut plain = plain;
    if (0..op.slots.len()).any(|k| usage(op, k) == Use::Index) {
        plain.fields.insert("offen", "offen:1".into());
    }
    let scalar = |mut form: Form| {
        // Where the bus has no room for the first choices: the plainest that fit.
        for (k, choices) in all.iter().enumerate() {
            form.args[k] = choices.last().expect("some").clone();
        }
        form
    };
    let (plain, _) = legal(t, plain.clone()).or_else(|| legal(t, scalar(plain)))?;
    let mut out = Vec::new();
    let mut add = |form: Form| {
        if let Some((form, bytes)) = legal(t, form).filter(|f| lands(&f.0)) {
            if seen.insert((bytes, form.mode, form.reach)) {
                out.push(form);
            }
        }
    };
    add(plain.clone());
    let signs = |k: usize| {
        let signs = [
            (Take::Neg, "-", ""),
            (Take::Abs, "|", "|"),
            (Take::Abs, "-|", "|"),
        ];
        let takes = move |s: &(Take, &str, &str)| op.slots[k].takes(s.0);
        signs
            .into_iter()
            .filter(takes)
            .map(|s| (s.1, s.2))
            .collect::<Vec<_>>()
    };
    for (k, choices) in all.iter().enumerate() {
        for choice in choices {
            let mut form = plain.clone();
            form.args[k] = choice.clone();
            add(form);
        }
        for (before, after) in signs(k) {
            for choice in [&plain.args[k], choices.last().expect("some")] {
                if choice.starts_with(|c: char| c.is_ascii_lowercase()) {
                    let mut form = plain.clone();
                    form.args[k] = format!("{before}{choice}{after}");
                    add(form);
                }
            }
        }
        // Over the destination: all of it, or its last dwords.
        let slot = &op.slots[k];
        if slot.role == Role::R && op.slots[0].role != Role::R {
            let (n, wide) = (dwords(slot.bits), dwords(op.slots[0].bits));
            let (file, at) = if plain.args[0].starts_with('s') {
                ('s', TO_S)
            } else {
                ('v', TO)
            };
            let last = match usage(op, k) {
                Use::Data => at + wide.saturating_sub(n),
                _ => at,
            };
            // (An address is not the same number on two emulators, nor is a mask in a VGPR.)
            let shown = usage(op, k) != Use::Address || n == 1;
            let there =
                plain.args[0].starts_with(['v', 'a', 's']) && !plain.args[0].starts_with("vcc");
            if shown && there && plain.args[k].starts_with(file) && (file == 'v' || !memory(op)) {
                for at in BTreeSet::from([at, last]) {
                    let mut form = plain.clone();
                    form.args[k] = registers(file, at, n);
                    add(form);
                }
            }
        }
    }
    for field in op.modifiers() {
        for v in values(field) {
            let mut form = plain.clone();
            form.fields.insert(name(field), v);
            add(form);
        }
    }
    let float = |s: &Slot| matches!(s.num, Num::Float | Num::Packed);
    let modal = op.slots.iter().any(float) || op.is(Flag::FloatAtomic);
    if modal {
        for mode in MODES {
            add(Form {
                mode,
                ..plain.clone()
            });
        }
    }
    if memory(op) {
        for reach in [Reach::Shared, Reach::Odd, Reach::Past] {
            if reach == Reach::Odd && op.is(Flag::Atomic) {
                continue; // a fault on all of them
            }
            add(Form {
                reach,
                ..plain.clone()
            });
        }
    }
    let mut random = Random(
        op.name
            .key()
            .bytes()
            .fold(1, |h, b| h * 31 % 0xFFFF_FFFB + u64::from(b)),
    );
    for _ in 0..12 {
        let mut form = plain.clone();
        for (k, choices) in all.iter().enumerate() {
            form.args[k] = random.pick(choices).clone();
            let signs = signs(k);
            let register = form.args[k].starts_with(|c: char| c.is_ascii_lowercase());
            if !signs.is_empty() && register && random.below(3) == 0 {
                let (before, after) = random.pick(&signs);
                form.args[k] = format!("{before}{}{after}", form.args[k]);
            }
        }
        for field in op.modifiers() {
            if random.below(3) == 0 {
                form.fields
                    .insert(name(field), random.pick(&values(field)).clone());
            }
        }
        if modal && random.below(4) == 0 {
            form.mode = *random.pick(&MODES);
        }
        add(form);
    }
    Some(out)
}

/// The dual instructions: every two halves there are, each half with whatever its first source may
/// be, and two that read what the other writes.
fn pairs(t: &'static Target) -> Vec<Form> {
    let halves = |dual: Dual| {
        let ops = t
            .ops
            .iter()
            .filter(move |o| o.encodings[0].0.dual == Some(dual));
        // (The rows by each half's name; the others have both halves' encodings.)
        ops.filter(|o| o.encodings.len() == 1).collect::<Vec<_>>()
    };
    // Its registers are of one bank of four in the first half, of the next one in the second.
    let plain = |op: &'static Op, second: u32| {
        let args = op
            .slots
            .iter()
            .enumerate()
            .map(|(k, slot)| match (k, slot.takes(Take::V)) {
                (0, _) => format!("v{}", TO + 5 * second),
                (_, true) => format!("v{}", bank(slot, k - 1, 1, 'v') + second),
                _ if slot.takes(Take::Literal) => "0x40490fdb".into(),
                _ => "vcc".into(),
            });
        args.collect::<Vec<String>>()
    };
    let (first, second) = (halves(Dual::X), halves(Dual::Y));
    let pair = |x: &'static Op, y: &'static Op, mode| Form {
        op: x,
        args: plain(x, 0),
        fields: BTreeMap::new(),
        pair: Some((y, plain(y, 1))),
        mode,
        reach: Reach::Apart,
    };
    let mut out = Vec::new();
    for (n, x) in first.iter().enumerate() {
        out.extend(second.iter().map(|y| pair(x, y, DEFAULT)));
        out.extend(MODES.map(|mode| pair(x, second[n % second.len()], mode)));
        let mut crossed = pair(x, second[(n + 1) % second.len()], DEFAULT);
        crossed.args[1] = format!("v{}", TO + 5);
        crossed.pair.as_mut().expect("a pair").1[1] = format!("v{TO}");
        out.push(crossed);
    }
    let copy = |all: &[&'static Op]| *all.iter().find(|o| o.slots.len() == 2).expect("a move");
    for x in &first {
        for source in choices(t, x, 1, 1).split_off(1) {
            let mut form = pair(x, copy(&second), DEFAULT);
            form.args[1] = source;
            out.push(form);
        }
    }
    for y in &second {
        for source in choices(t, y, 1, 1).split_off(1) {
            let mut form = pair(copy(&first), y, DEFAULT);
            form.pair.as_mut().expect("a pair").1[1] = source;
            out.push(form);
        }
    }
    out.retain(|form| bytes(t, form).is_ok());
    out
}

/// Where in the LDS and in a lane's scratch what the cases reach begins.
const LOCAL: i64 = 0x8000;
/// The LDS bytes a kernel takes, and a lane's of scratch.
const LOCAL_BYTES: u32 = 0xA000;
/// What `s11` holds: a scalar offset.
const SCALAR: i64 = 16;

/// What a memory op adds to its lanes' addresses, the wave's own offset among it.
fn added(form: &Form) -> i64 {
    let scalar = form
        .op
        .slots
        .iter()
        .zip(&form.args)
        .enumerate()
        .map(|(k, (_, arg))| {
            let one = matches!(usage(form.op, k), Use::Offset | Use::Base);
            match arg.as_str() {
                "s11" => SCALAR,
                number if one => number.parse().unwrap_or(0),
                _ => 0,
            }
        });
    form.field("offset") + scalar.sum::<i64>()
}

/// Whether the addresses can be made: those of the LDS and scratch have no room below 0.
fn lands(form: &Form) -> bool {
    let near = form.op.is(Flag::Lds) || scratch(form.op);
    let past = form.reach != Reach::Past || form.args.iter().any(|a| a == "s[12:15]");
    // (The stores of two lanes to one byte that a second offset makes.)
    let two = form.field("offset0").max(form.field("offset1")) <= 3;
    past && two && (!near || (0..=LOCAL).contains(&added(form)))
}

/// How a target writes what has no name on all of them.
struct Words {
    wait: &'static str,
    group: &'static str,
}

const RDNA: Words = Words {
    wait: "s_wait_kmcnt 0\ns_wait_loadcnt 0\ns_wait_storecnt 0\ns_wait_dscnt 0",
    group: "ttmp9",
};
const CDNA: Words = Words {
    wait: "s_waitcnt vmcnt(0) lgkmcnt(0)",
    group: "s2",
};

/// The cases of a kernel.
const CASES: usize = 50;

/// MODE's low byte, as `s_setreg` has it.
const MODE: u32 = 1 | 7 << 11;

/// A kernel being written.
struct Kernel<'a> {
    t: &'static Target,
    w: &'a Words,
    text: Vec<String>,
    /// Rows of the results so far: a dword a lane each.
    rows: u32,
    /// For each case: its row, the dwords of VGPRs and of scalars it stores.
    cases: Vec<[u32; 3]>,
    /// Where each case starts, and the line of its instruction.
    lines: Vec<(usize, usize)>,
    /// The bytes of the pairs, by the line of what holds their place: the compiler makes none.
    pairs: Vec<(usize, Vec<u8>)>,
}

impl Kernel<'_> {
    fn line(&mut self, text: &str) {
        self.text.push(text.to_owned());
    }

    fn lines(&mut self, text: &str) {
        text.lines().for_each(|l| self.line(l.trim()));
    }

    fn start(&mut self) {
        let (group, wait, wave) = (self.w.group, self.w.wait, self.t.wave);
        self.lines(&format!(
            "s.load.b128 s[4:7], s[0:1], 0
             s_mov_b32 s3, {group}
             {wait}
             s_mul_i32 s10, s3, {}
             s.add.u32 s4, s4, s10
             s.addc.u32 s5, s5, 0
             s_mul_i32 s10, s3, ROWS
             s.add.u32 s6, s6, s10
             s.addc.u32 s7, s7, 0
             s.load.b512 s[20:35], s[4:5], 0
             s.load.b512 s[36:51], s[4:5], 64
             s.load.b128 s[52:55], s[4:5], 128
             v_lshlrev_b32 v1, 2, v0",
            INPUTS * wave * 4
        ));
        for k in 2..INPUTS {
            let (row, to) = (k * wave * 4, FROM + k - 2);
            self.lines(&format!(
                "v.add.u32 v2, {row}, v1\nglobal.load.b32 v{to}, v2, s[4:5]"
            ));
        }
        self.lines(wait);
        if self.t.files[2] > 0 {
            (FROM..END).for_each(|v| self.line(&format!("v_accvgpr_write_b32 a{v}, v{v}")));
        }
    }

    /// A mask of lanes, in scalars from `at` on.
    fn mask(&self, at: u32) -> String {
        registers('s', at, self.t.wave / 32)
    }

    /// Gives what `form` writes its contents before: a partial write or an accumulator shows them.
    /// The registers it writes, by file.
    fn destinations(&mut self, form: &Form) -> (Vec<String>, u32) {
        let (mut vectors, mut scalars) = (Vec::new(), 0);
        let first = form.op.slots.iter().zip(&form.args);
        let second = form
            .pair
            .iter()
            .flat_map(|(op, args)| op.slots.iter().zip(args));
        for (slot, arg) in first.chain(second).filter(|(s, _)| s.role != Role::R) {
            if arg == &format!("v{}", TO + 5) {
                vectors.push(String::new()); // the second half writes an odd one
            }
            let n = dwords(slot.bits);
            let file = arg.chars().next().expect("an operand");
            let named = self.t.register(arg).is_some();
            // (Four scalars of each are kept, and none is read that nobody wrote.)
            let given = if file == 's' {
                n.next_multiple_of(4)
            } else {
                n
            };
            for d in (0..given).filter(|_| !named) {
                if file == 's' {
                    let from = SCALARS + (scalars + d + 4) % 30;
                    self.line(&format!("s_mov_b32 s{}, s{from}", TO_S + scalars + d));
                    continue;
                }
                let from = match n > 4 {
                    true => WIDE + (d + 5) % 96,
                    false => bank(slot, 3, n, 'v') + d,
                };
                let to = TO + vectors.len() as u32;
                let op = if file == 'a' {
                    "v_accvgpr_write_b32"
                } else {
                    "v_mov_b32"
                };
                self.line(&format!("{op} {file}{to}, v{from}"));
                vectors.push(format!("{file}{to}"));
            }
            match file {
                's' if !named => scalars += given,
                _ => vectors.resize(vectors.len().next_multiple_of(4), String::new()),
            }
        }
        (vectors, scalars)
    }

    /// Gives a source that lies over the destination its own value.
    fn overlaid(&mut self, form: &Form) {
        for (k, (slot, arg)) in form.op.slots.iter().zip(&form.args).enumerate() {
            let n = dwords(slot.bits);
            if slot.role == Role::R && arg.trim_matches(['-', '|']) == registers('v', TO, n) {
                let from = match usage(form.op, k) {
                    Use::Data => bank(slot, k, n, 'v'),
                    _ if n == 1 => 6,
                    _ => 4,
                };
                (0..n).for_each(|d| self.line(&format!("v_mov_b32 v{}, v{}", TO + d, from + d)));
            }
        }
    }

    /// Makes the addresses of a memory op, whose bytes are the results' rows from `row` on, or are
    /// moved there after it from the LDS or scratch. How many rows.
    fn aim(&mut self, form: &Form, row: u32) -> u32 {
        let (op, wave) = (form.op, self.t.wave);
        let data = op
            .slots
            .iter()
            .enumerate()
            .filter(|(k, _)| usage(op, *k) == Use::Data);
        let bytes = data.map(|(_, s)| 4 * dwords(s.bits)).max().unwrap_or(4);
        let each = if op.is(Flag::Stride64) {
            op.bytes
        } else {
            bytes.max(32)
        };
        let near = scratch(op) || op.unit == Unit::Ds;
        let added = added(form);
        let one = u32::from(form.reach == Reach::Odd);
        let lane = if form.reach == Reach::Shared {
            u32::MAX - 3
        } else {
            u32::MAX
        };
        self.lines(&format!(
            "s_mov_b32 s11, {SCALAR}\nv_and_b32 v7, {lane}, v0"
        ));
        let base = if near {
            LOCAL - added
        } else {
            i64::from(row * wave * 4) - added
        };
        let index = form.field("idxen") == 1;
        let past = form.reach == Reach::Past;
        let records = match (past, index) {
            (false, _) => u32::MAX,
            (true, true) => wave / 2,
            (true, false) => added as u32 + each * wave / 2,
        };
        let of_lane = match (scratch(op), index) {
            (true, _) => 0,
            (_, true) => 1,
            _ => each,
        };
        let start = if near { base as u32 } else { 0 };
        self.lines(&format!(
            "s.add.u32 s12, s6, {:#x}
             s.addc.u32 s13, s7, {:#x}
             v_mul_u32_u24 v6, v7, {of_lane}
             v.add.u32 v6, {:#x}, v6",
            base as u32,
            (base >> 32) as u32,
            start + one,
        ));
        if op.slots.iter().any(|s| s.bits == 128) && form.args.iter().any(|a| a == "s[12:15]") {
            let stride = if index { each << 16 } else { 0 };
            let word = match (wave, index) {
                (32, false) => 0x3100_4000, // checked by its bytes
                (32, true) => 0x0100_4000,
                _ => 0x0002_0000,
            };
            self.lines(&format!(
                "s_and_b32 s13, s13, 0xffff\ns_or_b32 s13, s13, {stride:#x}
                 s_mov_b32 s14, {records:#x}\ns_mov_b32 s15, {word:#x}
                 v_mov_b32 v4, v6\nv_mov_b32 v5, {}",
                8 + one,
            ));
        } else {
            self.lines("v.add.co.u32 v4, vcc, s12, v6\nv_mov_b32 v5, s13\nv.addc.co.u32 v5, vcc, 0, v5, vcc");
        }
        if near || op.is(Flag::Lds) {
            self.near(form, row, true);
        }
        match scratch(op) {
            true => 8,
            false => (each * wave).max(2048) / (4 * wave),
        }
    }

    /// Fills what a case reaches of the LDS or scratch, or stores it in the results' rows.
    fn near(&mut self, form: &Form, row: u32, fill: bool) {
        let wave = self.t.wave;
        let lands = form.args.iter().any(|a| a == "v6");
        let (name, blocks, at, step) = match scratch(form.op) {
            true if lands => ("scratch", 2, LOCAL as u32, 16),
            true => ("scratch", 2, added(form) as u32, 16),
            false => ("ds", 2048 / (16 * wave), LOCAL as u32, 16 * wave),
        };
        for b in 0..blocks {
            let shift = if name == "ds" {
                "v_lshlrev_b32 v2, 4, v0"
            } else {
                "v_mov_b32 v2, 0"
            };
            self.lines(&format!("{shift}\nv.add.u32 v2, {}, v2", at + b * step));
            let from = registers('v', WIDE + 4 * b, 4);
            match (name, fill) {
                ("ds", true) => self.line(&format!("ds.store.b128 v2, {from}")),
                ("ds", false) => self.line("ds.load.b128 v[36:39], v2"),
                (_, true) => self.line(&format!("scratch.store.b128 v2, {from}, off")),
                (_, false) => self.line("scratch.load.b128 v[36:39], v2, off"),
            }
            self.lines(self.w.wait);
            if !fill {
                (0..4).for_each(|d| self.store(row + 4 * b + d, &format!("v{}", 36 + d)));
                self.lines(self.w.wait);
            }
        }
    }

    /// Stores a register in a row of the results.
    fn store(&mut self, row: u32, from: &str) {
        let at = row * self.t.wave * 4;
        self.lines(&format!(
            "v.add.u32 v2, {at}, v1\nglobal.store.b32 v2, {from}, s[6:7]"
        ));
    }

    fn case(&mut self, form: &Form) {
        let (op, wave, row) = (form.op, self.t.wave, self.rows);
        let mov = if wave == 32 { "s_mov_b32" } else { "s_mov_b64" };
        let first = self.text.len() + 1;
        let (vectors, scalars) = self.destinations(form);
        let reached = row + 1 + vectors.len() as u32;
        let reach = if memory(op) {
            self.aim(form, reached)
        } else {
            0
        };
        self.overlaid(form);
        let dma = op.unit == Unit::Vmem && op.is(Flag::Lds);
        let m0 = if dma { LOCAL.to_string() } else { "s54".into() };
        self.lines(&format!("{mov} vcc, {}\ns_mov_b32 m0, {m0}", self.mask(52)));
        if wave == 32 {
            self.lines("s_mov_b32 vcc_hi, s53\ns_mov_b32 exec_hi, s51");
        }
        if form.mode != DEFAULT {
            self.line(&format!("s_setreg_imm32_b32 {MODE}, {}", form.mode));
        }
        self.lines(&format!(
            "s_cmp_eq_u32 s55, 1\n{mov} exec, {}",
            self.mask(50)
        ));
        self.lines.push((first, self.text.len() + 1));
        if form.pair.is_some() {
            let bytes = bytes(self.t, form).expect("legal");
            let nops = "s_nop 0\n".repeat(bytes.len() / 4);
            self.pairs.push((self.text.len() + 1, bytes));
            self.lines(&nops);
        } else {
            self.line(&form.text());
        }
        if op.counter.is_some() {
            self.lines(self.w.wait);
        }
        self.lines(&format!(
            "s_cselect_b32 s11, 1, 0\n{mov} {}, exec\n{mov} exec, -1",
            self.mask(12)
        ));
        if form.mode != DEFAULT || op.name.key().ends_with("_mode") {
            self.line(&format!("s_setreg_imm32_b32 {MODE}, {DEFAULT}"));
        }
        let state = ["s11", "s12", "vcc_lo", "m0", "s13", "vcc_hi"];
        let state = &state[..if wave == 32 { 4 } else { 6 }];
        let written = (0..scalars).map(|k| format!("s{}", TO_S + k));
        let kept = state.iter().map(|s| (*s).to_owned()).chain(written);
        for (k, from) in kept.enumerate() {
            self.line(&format!("v_writelane_b32 v3, {from}, {k}"));
        }
        self.store(row, "v3");
        for (k, from) in vectors.iter().enumerate().filter(|v| !v.1.is_empty()) {
            let to = from.replace('a', "v");
            if to != *from {
                self.line(&format!("v_accvgpr_read_b32 {to}, {from}"));
            }
            self.store(row + 1 + k as u32, &to);
        }
        if memory(op) && (op.is(Flag::Lds) || scratch(op)) {
            self.lines(self.w.wait);
            self.near(form, reached, false);
        }
        let rows = vectors.len() as u32 + reach;
        self.cases.push([row, rows, scalars + state.len() as u32]);
        self.rows += 1 + rows;
    }

    /// Its code object, where the code is there, and for each case its instruction's place and size.
    fn finish(mut self) -> (Vec<u8>, [usize; 2], Vec<Part>) {
        self.line("s_endpgm");
        let last = self.text.len();
        let wave = self.t.wave;
        let text = self
            .text
            .join("\n")
            .replace("ROWS", &(self.rows * wave * 4).to_string());
        let mut f = common::read(self.t, &text);
        f.symbol = "k".into();
        f.launch.kernarg = 16;
        f.launch.lds = LOCAL_BYTES;
        let graph = Cfg::new(&f, None).expect("a graph");
        f.insert(hazards::place(&f, &graph));
        let code = encode(&f).unwrap_or_else(|d| panic!("{}", common::report(&d)));
        // Where the cases' lines went.
        let mut places = BTreeMap::new();
        for (item, at) in f.items.iter().zip(&code.at) {
            if let What::Inst(i) = &item.what {
                let size = word(&f, i).expect("encoded").size();
                places.insert(item.loc as usize, (*at as usize, size));
            }
        }
        let mut code = code.bytes;
        for (line, bytes) in &self.pairs {
            let at = places[line].0;
            code[at..at + bytes.len()].copy_from_slice(bytes);
            places.insert(*line, (at, bytes.len()));
        }
        let (mut object, _) = elf(&Placed::new(&f), &code);
        private(&mut object);
        let start = object
            .windows(code.len())
            .position(|w| w == code)
            .expect("the code");
        let after = |line: usize| places.range(line..).next().expect("more").1 .0;
        let place = |&(first, line)| (after(first), places[&line].0, places[&line].1);
        (
            object,
            [start, places[&last].0],
            self.lines.iter().map(place).collect(),
        )
    }
}

/// Gives a kernel of ours scratch, which the compiler has no use for: in its descriptor, whose first
/// numbers are these, and in its metadata.
fn private(object: &mut [u8]) {
    let head = [LOCAL_BYTES, 0, 16].map(u32::to_le_bytes).concat();
    let find = |object: &[u8], what: &[u8]| object.windows(what.len()).position(|w| w == what);
    let at = find(object, &head).expect("a descriptor");
    object[at + 4..at + 8].copy_from_slice(&LOCAL_BYTES.to_le_bytes());
    object[at + 52] |= 1; // ENABLE_PRIVATE_SEGMENT
    let key = b".private_segment_fixed_size";
    let at = find(object, key).expect("metadata") + key.len() + 1;
    object[at..at + 4].copy_from_slice(&LOCAL_BYTES.to_be_bytes());
}

/// Why no case of `op` can be made here, if none can.
fn left_out(op: &Op) -> Option<&'static str> {
    let is = |flags: &[Flag]| flags.iter().any(|f| op.is(*f));
    let named = LEFT_OUT.iter().find(|n| op.name.key().contains(n.0));
    if let Some((_, why)) = named {
        Some(why)
    } else if is(&[Flag::Branch, Flag::End, Flag::Barrier, Flag::HwReg]) {
        Some("control")
    } else if op.is(Flag::Nop) && op.is(Flag::Foreign) {
        Some("does nothing")
    } else if is(&[Flag::PerWave]) {
        Some("differs by run")
    } else if op.encodings[0].0.dual.is_some() {
        Some("half of a pair")
    } else {
        None
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t = table::target(&args[0]).expect("a target");
    let dir = Path::new(&args[1]);
    let only = args.get(2).map_or("", String::as_str);
    let words = if t.wave == 32 { RDNA } else { CDNA };
    let mut out = String::new();
    for (kind, name) in BANKS.iter().enumerate() {
        let _ = writeln!(out, "bank\t{name}\t{}\t{}", 2 + 16 * kind, 6 * kind);
    }
    let _ = writeln!(out, "inputs\t{INPUTS}\t{}", 2 + WIDE - FROM);
    let (mut all, mut seen) = (Vec::new(), Seen::new());
    for op in t.ops.iter().filter(|o| o.name.key().contains(only)) {
        match left_out(op) {
            Some(why) => {
                let _ = writeln!(out, "out\t{}\t{why}", op.name);
            }
            None => match forms(t, op, &mut seen) {
                Some(forms) => all.extend(forms),
                None => {
                    let _ = writeln!(out, "out\t{}\tno form found", op.name);
                }
            },
        }
    }
    if t.ops.iter().any(|o| o.encodings[0].0.dual.is_some()) && "v_dual".contains(only) {
        all.extend(pairs(t));
    }
    if let Some(mode) = args.get(3) {
        let mode = mode.parse().expect("MODE's low byte");
        all.iter_mut().for_each(|form| form.mode = mode);
    }
    // Scalar ops, which run in more waves, those of memory, and the others.
    let kind = |f: &Form| (f.op.unit != Unit::Salu, memory(f.op));
    all.sort_by_key(kind);
    let files = all
        .chunk_by(|a, b| kind(a) == kind(b))
        .flat_map(|forms| forms.chunks(CASES));
    for (n, forms) in files.enumerate() {
        let mut k = Kernel {
            t,
            w: &words,
            text: vec![],
            rows: 0,
            cases: vec![],
            lines: vec![],
            pairs: vec![],
        };
        k.start();
        forms.iter().for_each(|f| k.case(f));
        let (rows, cases) = (k.rows, k.cases.clone());
        let (object, [start, end], places) = k.finish();
        std::fs::write(dir.join(format!("{n}.co")), object).expect("written");
        let scalar = u32::from(forms[0].op.unit == Unit::Salu);
        let _ = writeln!(out, "file\t{n}\t{start}\t{end}\t{rows}\t{scalar}");
        for (form, ((first, at, size), [row, v, s])) in forms.iter().zip(places.iter().zip(cases)) {
            let (mode, op, mut text) = (form.mode, form.op.name, form.text());
            if form.reach != Reach::Apart {
                let _ = write!(text, " ; {:?}", form.reach);
            }
            let slots = about(form);
            let _ = writeln!(
                out,
                "case\t{first}\t{at}\t{size}\t{row}\t{v}\t{s}\t{mode}\t{op}\t{text}\t{slots}"
            );
        }
    }
    std::fs::write(dir.join("forms.tsv"), out).expect("written");
}

//! Bytes to instructions: `encode`, backwards, by the same tables.
//!
//! What a class says of its fields says too which bits are not free: those
//! must be the class's own and the opcode. An entry of the index is such a
//! mask and its bits, for one encoding of one op. A word that fits an entry
//! is read field by field, and is that op if every field holds something.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::LazyLock;

use crate::encode::{dwords, FLOATS, LITERAL};
use crate::ir::{Arg, Cell, Field, File, Inst, Operand, M0, NULL, VCC};
use crate::table::{
    BitField, By, Class, Dual, FieldName, Flag, Holds, Mark, Num, Op, Role, Slot, Take, Target,
    TARGETS,
};

/// What stands at an address of a kernel's code.
#[derive(Clone, Debug)]
pub struct Decoded {
    /// Its bytes, a literal included.
    pub size: usize,
    /// The instruction, and the second of a pair. Both read before either writes.
    pub insts: Vec<Inst>,
    /// Where a branch goes.
    pub to: Option<usize>,
}

/// One encoding of an op.
struct Entry {
    op: &'static Op,
    class: &'static Class,
    /// The bits that must be `word`'s.
    mask: u128,
    word: u128,
}

/// Per target, in the order of [`TARGETS`], the entries a first dword may be of, by its nine
/// highest bits.
static INDEX: [LazyLock<Vec<Vec<Entry>>>; 3] = [
    LazyLock::new(|| index(TARGETS[0])),
    LazyLock::new(|| index(TARGETS[1])),
    LazyLock::new(|| index(TARGETS[2])),
];

fn index(t: &Target) -> Vec<Vec<Entry>> {
    let mut all: Vec<Vec<Entry>> = (0..512).map(|_| Vec::new()).collect();
    // The last that fits is taken. Of an op that takes its fields as one number too, not that one.
    let mut ops: Vec<&Op> = t.ops.iter().collect();
    ops.sort_by_key(|op| Reverse(op.slots.len()));
    let encodings = ops
        .into_iter()
        .flat_map(|op| op.encodings.iter().map(move |e| (op, e)));
    for (op, &(class, opcode)) in encodings {
        let mask = class.fixed();
        let word = class.base & mask | u128::from(opcode) << class.op;
        let (must, are) = (mask as u32 >> 23, word as u32 >> 23);
        // Every value of the bits that are not fixed.
        let mut free = Some(!must & 511);
        while let Some(n) = free {
            all[(n | are) as usize].push(Entry {
                op,
                class,
                mask,
                word,
            });
            free = n.checked_sub(1).map(|n| n & !must & 511);
        }
    }
    all
}

/// The code reached from each start in `parts`, up to that part's end, by address. No entry where
/// the bytes are no instruction: what no wave reaches may be anything.
pub fn program(
    t: &'static Target,
    code: &[u8],
    parts: impl IntoIterator<Item = Range<usize>>,
) -> BTreeMap<usize, Decoded> {
    let mut out = BTreeMap::new();
    let mut todo: Vec<Range<usize>> = parts.into_iter().collect();
    while let Some(Range { start: mut at, end }) = todo.pop() {
        while at < end && !out.contains_key(&at) {
            let Some(d) = decode(t, code, at) else { break };
            todo.extend(d.to.map(|to| to..end));
            // What follows a jump may be where a computed one goes.
            let ends = d.insts[0].op.is(Flag::End);
            let next = at + d.size;
            out.insert(at, d);
            at = if ends { end } else { next };
        }
    }
    out
}

/// What stands at byte `at` of `code`; none where it is nothing the target has.
pub fn decode(t: &'static Target, code: &[u8], at: usize) -> Option<Decoded> {
    let mut bytes = [0; 20];
    let left = code.len().checked_sub(at)?.min(bytes.len());
    bytes[..left].copy_from_slice(&code[at..at + left]);
    let word = u128::from_le_bytes(bytes[..16].try_into().expect("16 bytes"));
    let target = TARGETS.iter().position(|other| other.name == t.name)?;
    let entries = &INDEX[target][word as usize >> 23 & 511];
    let one = |which: Option<Dual>| {
        let of = entries.iter().rev(); // the last name of an encoding is its own: `v_add_f32_e32`
        let mut of = of.filter(|e| word & e.mask == e.word && e.class.dual == which);
        of.find_map(|e| {
            let len = e.class.bytes;
            let literal = u32::from_le_bytes(bytes[len..len + 4].try_into().expect("a dword"));
            Word {
                t,
                word,
                literal,
                at,
                class: e.class,
                size: len,
                to: None,
            }
            .read(e.op)
        })
    };
    let mut found = match one(None) {
        Some(d) => d,
        None => {
            let (mut x, y) = (one(Some(Dual::X))?, one(Some(Dual::Y))?);
            x.size = x.size.max(y.size);
            x.insts.extend(y.insts);
            x
        }
    };
    found.insts.shrink_to_fit();
    (found.size <= left).then_some(found)
}

/// A word read as one of a class.
struct Word {
    t: &'static Target,
    word: u128,
    /// The dword after it.
    literal: u32,
    at: usize,
    class: &'static Class,
    /// Its bytes so far.
    size: usize,
    to: Option<usize>,
}

impl Word {
    fn read(mut self, op: &'static Op) -> Option<Decoded> {
        let mut i = Inst::new(
            op,
            vec![Arg::Named(0, 0); op.slots.len()],
            self.at as u32,
            "",
        );
        for f in self.class.modifiers {
            let v = f.get(self.word);
            if f.required && matches!(f.holds, Holds::Flag | Holds::On) && v == 0 {
                return None; // the op without it
            }
            if f.required || v != f.get(self.class.base) {
                let value = f.value(v);
                f.code(&value)?;
                i.fields.push((f.name?, value));
            }
        }
        let sources = |n: usize| op.slots[..n].iter().filter(|s| s.role == Role::R).count();
        let mut halves = vec![0; op.slots.len()]; // as `op_sel` has them: the sources, the result
                                                  // An address's width depends on an operand after it.
        for (k, f) in self.class.operands.iter().enumerate().rev() {
            let slot = &op.slots[k];
            let n = dwords(self.class, &i, slot)?;
            i.args[k] = self.operand(f, slot, n)?;
            match &mut i.args[k].arg {
                // Of the 128 registers a short form can name, the high half.
                Arg::Named(reg, _) if self.class.half && slot.bits == 16 && *reg >= 256 + 128 => {
                    *reg -= 128;
                    halves[sources(if slot.role == Role::R {
                        k
                    } else {
                        op.slots.len()
                    })] = 1;
                }
                _ => {}
            }
        }
        if halves.contains(&1) {
            i.fields.push((FieldName::OpSel, Field::Bits(halves)));
        }
        Some(Decoded {
            size: self.size,
            insts: vec![i],
            to: self.to,
        })
    }

    /// The operand of `n` dwords that field `f` holds.
    fn operand(&mut self, f: &BitField, slot: &Slot, n: u32) -> Option<Operand> {
        let marked = |mark: Mark| f.marks[mark as usize].map(|bit| self.word >> bit & 1 == 1);
        let (neg, abs) = (
            marked(Mark::Neg) == Some(true),
            marked(Mark::Abs) == Some(true),
        );
        let v = f.get(self.word);
        let code = v as u32 * f.unit;
        let vector = |file: File| Arg::Named(file.base() + code, n);
        let given = marked(Mark::Given);
        let unset = given.is_none() && slot.by == By::Nothing && v == f.get(self.class.base);
        let arg = match f.holds {
            Holds::Vcc => self.vcc(),
            _ if given == Some(false) && v != 0 => return None,
            _ if given == Some(false) && !slot.takes(Take::Off) => self.vcc(),
            _ if given == Some(false) || n == 0 || unset && slot.takes(Take::Off) => {
                Arg::Named(0, 0)
            }
            Holds::Vector if marked(Mark::Sgpr) == Some(true) => self.scalar(code, slot, n)?,
            Holds::Vector if marked(Mark::Agpr) == Some(true) => {
                slot.takes(Take::A).then(|| vector(File::A))?
            }
            Holds::Vector if slot.takes(Take::V) => vector(File::V),
            Holds::Vector => vector(File::A),
            Holds::Source if code >= 256 => {
                let file = match marked(Mark::Agpr) {
                    Some(true) => File::A,
                    None if !slot.takes(Take::V) => File::A,
                    _ => File::V,
                };
                let takes = if file == File::A { Take::A } else { Take::V };
                slot.takes(takes)
                    .then_some(Arg::Named(file.base() + code - 256, n))?
            }
            Holds::Source | Holds::Scalar => self.scalar(code, slot, n)?,
            _ if slot.takes(Take::Label) => {
                let to = (self.at + self.size) as i64 + 4 * f.signed(v);
                self.to = Some(usize::try_from(to).ok()?);
                Arg::Label(format!("L{to:x}"))
            }
            _ if slot.takes(Take::Literal) => literal(v as u32, slot),
            _ => Arg::Int(f.signed(v)),
        };
        Some(Operand { arg, neg, abs })
    }

    fn vcc(&self) -> Arg {
        Arg::Named(VCC, self.t.wave / 32)
    }

    /// What a scalar operand code is.
    fn scalar(&mut self, code: u32, slot: &Slot, n: u32) -> Option<Arg> {
        let regs = self.t.registers;
        let known = |c: Cell| regs.iter().any(|r| (r.1..r.1 + r.2).contains(&c));
        let named = |first: Cell, n: u32| {
            let last = first + n;
            let scalar = last <= self.t.files[File::S as usize] || (first..last).all(known);
            (slot.takes(Take::S) && scalar).then_some(Arg::Named(first, n))
        };
        let inline = |arg| slot.takes(Take::Inline).then_some(arg);
        match code {
            _ if code == self.t.m0 => {
                (slot.takes(Take::S) || slot.takes(Take::M0)).then_some(Arg::Named(M0, 1))
            }
            // (Another target's M0.)
            M0 => None,
            NULL => named(NULL, 1),
            128..=192 => inline(Arg::Int(i64::from(code) - 128)),
            193..=208 => inline(Arg::Int(192 - i64::from(code))),
            240..=248 => inline(Arg::Float(FLOATS[code as usize - 240])),
            LITERAL if slot.takes(Take::Literal) => {
                // The word's own K, or the dword after it.
                let mut own = self.class.operands.iter().filter(|f| f.width() == 32);
                let bits = match own.next() {
                    Some(k) => k.get(self.word) as u32,
                    None if self.class.literal => {
                        self.size = self.class.bytes + 4;
                        self.literal
                    }
                    None => return None,
                };
                Some(literal(bits, slot))
            }
            _ => named(code, n),
        }
    }
}

/// What a literal's bits give a slot.
fn literal(bits: u32, slot: &Slot) -> Arg {
    match (slot.bits, slot.num) {
        (64, Num::Float) => Arg::Float(f64::from_bits(u64::from(bits) << 32)),
        (64, Num::SignExtended) => Arg::Int((bits as i32).into()),
        (16, _) => Arg::Int((bits & 0xFFFF).into()),
        _ => Arg::Int(bits.into()),
    }
}

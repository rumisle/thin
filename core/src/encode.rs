//! Instructions to bytes.
//!
//! An encoding is a word with fixed bits, an opcode, and fields. An operand
//! goes to its field as a number (a VGPR), a scalar code or a 9-bit source
//! code; a modifier goes to the field of its name. A constant is one of the
//! inline codes, or 255 and 32 more bits after the word. That is all, for
//! every target: the rest is `tables/`.

use std::collections::HashMap;

use crate::diag::{Diag, Kind};
use crate::ir::{Arg, Cell, Field, File, Func, Inst, Operand, What, M0, NULL, VCC, VIRTUAL};
use crate::table::{BitField, By, Class, FieldName, Holds, Mark, Num, Role, Slot, Take};
use crate::verify;

/// `s_nop 0`, on every target.
const S_NOP: [u8; 4] = [0, 0, 0x80, 0xBF];
/// The code of a literal in a source field.
pub const LITERAL: u32 = 255;
/// The floats with inline codes, from 240 up: 1/(2π) is the last.
pub const FLOATS: [f64; 9] = [
    0.5,
    -0.5,
    1.0,
    -1.0,
    2.0,
    -2.0,
    4.0,
    -4.0,
    0.15915494309189532,
];

/// An encoded instruction.
#[derive(Clone, Debug)]
pub struct Word {
    /// Its word.
    pub bits: u128,
    /// The word's bytes.
    pub len: usize,
    /// The literal after it.
    pub literal: Option<u32>,
}

impl Word {
    /// All its bytes.
    pub fn size(&self) -> usize {
        self.len + 4 * usize::from(self.literal.is_some())
    }
}

/// Why an encoding does not take an instruction.
#[derive(Clone, Debug, PartialEq)]
pub enum Fault {
    /// It does not take this operand.
    At(usize, Why),
    /// It reads more scalars and literals than it may: how many it may, and these operands.
    Bus(usize, Vec<usize>),
    /// There is no such field.
    Field(FieldName),
    /// The field does not hold this value.
    Value(FieldName),
    /// The field must be given.
    Missing(FieldName),
}

/// Why an encoding does not take an operand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Why {
    /// It is of a kind the encoding does not take there.
    Operand,
    /// The register is not this many dwords.
    Width(u32),
    /// The register range does not start at a multiple of this.
    Align(u32),
    /// 16 bits past v127, in a short form.
    High,
    /// It takes no negation or absolute value.
    Sign,
    /// It must be VCC.
    Vcc,
    /// It and this other operand must both be VGPRs or both AGPRs.
    Mixed(usize),
    /// The constant is not inline, and no literal goes there.
    Literal,
    /// The number is past what its field holds, this to this.
    Range(i64, i64),
    /// It cannot hold this constant.
    Constant,
    /// It is a second literal: there is room for one.
    Literals,
}

/// Instruction `i` in the shortest encoding that takes it, or what is wrong
/// for the one that comes closest. Before placement, only what no placement
/// changes is checked.
pub fn word(f: &Func, i: &Inst) -> Result<Word, Vec<Fault>> {
    let mut closest: Option<Vec<Fault>> = None;
    for (class, opcode) in i.op.encodings {
        let mut fit = Fit::new(f, i, class, *opcode);
        fit.operands();
        fit.fields();
        if fit.faults.is_empty() {
            return Ok(fit.word);
        }
        if closest.as_ref().is_none_or(|c| fit.faults.len() <= c.len()) {
            closest = Some(fit.faults);
        }
    }
    Err(closest.expect("an op has an encoding"))
}

/// An operand on its way to its field.
#[derive(Clone, Copy)]
struct Place<'a> {
    k: usize,
    o: &'a Operand,
    slot: &'a Slot,
    field: &'a BitField,
}

/// An instruction being put in one encoding.
struct Fit<'a> {
    f: &'a Func,
    i: &'a Inst,
    class: &'static Class,
    word: Word,
    faults: Vec<Fault>,
    /// The scalars it reads, once each, a literal once in each size, and the operands that are they.
    scalars: Vec<(Cell, u32, Option<usize>)>,
    /// Per bit that says AGPR, the file and the operand that set it.
    banks: Vec<(u8, File, usize)>,
}

impl<'a> Fit<'a> {
    fn new(f: &'a Func, i: &'a Inst, class: &'static Class, opcode: u32) -> Fit<'a> {
        let word = Word {
            bits: class.base | u128::from(opcode) << class.op,
            len: class.bytes,
            literal: None,
        };
        let implied = i.op.reads.iter().filter(|r| r.start == VCC);
        Fit {
            f,
            i,
            class,
            word,
            faults: Vec::new(),
            scalars: implied.map(|r| (r.start, r.end - r.start, None)).collect(),
            banks: Vec::new(),
        }
    }

    fn operands(&mut self) {
        for (k, field) in self.class.operands.iter().enumerate() {
            let (o, slot) = (&self.i.args[k], &self.i.op.slots[k]);
            match self.operand(Place { k, o, slot, field }) {
                Ok(Some(code)) => field.put(&mut self.word.bits, code),
                Ok(None) => {}
                Err(why) => self.faults.push(Fault::At(k, why)),
            }
        }
        if self.class.bus > 0 && self.scalars.len() > self.class.bus {
            let operands = self.scalars.iter().filter_map(|s| s.2).collect();
            self.faults.push(Fault::Bus(self.class.bus, operands));
        }
    }

    /// Counts a scalar or literal the op reads.
    fn reads(&mut self, cell: Cell, n: u32, Place { k, slot, .. }: Place) {
        let free = cell == NULL || cell == M0 && slot.takes(Take::M0);
        let known = self.scalars.iter().any(|s| (s.0, s.1) == (cell, n));
        if slot.role.has(Role::R) && !free && !known {
            self.scalars.push((cell, n, Some(k)));
        }
    }

    /// What goes in the operand's field; none where it stays as it is.
    fn operand(&mut self, at: Place) -> Result<Option<u64>, Why> {
        let Place { o, slot, field, .. } = at;
        let vcc = (VCC, self.f.target.wave / 32);
        if field.holds == Holds::Vcc {
            self.reads(vcc.0, vcc.1, at);
            let is_it = o.arg == Arg::Named(vcc.0, vcc.1) && !o.neg && !o.abs;
            return is_it.then_some(None).ok_or(Why::Vcc);
        }
        for (on, mark) in [(o.neg, Mark::Neg), (o.abs, Mark::Abs)] {
            if on {
                self.word.bits |= 1 << field.marks[mark as usize].ok_or(Why::Sign)?;
            }
        }
        let none = slot.by == By::Nothing || self.dwords(slot) == Some(0);
        // Unmarked, the word says VCC, or `off`.
        let given = field.marks[Mark::Given as usize].is_some();
        let code = match o.arg {
            Arg::Reg(r) => {
                let file = self.f.values[r.val as usize].file;
                self.register(at, file, self.f.cells(r).start, r.n, r.lo)
            }
            Arg::Named(_, 0) if slot.takes(Take::Off) && none => return Ok(None),
            Arg::Named(VCC, _) if given && !slot.takes(Take::Off) => return Ok(None),
            Arg::Named(cell, n) => self.register(at, File::of(cell), cell, n, 0),
            Arg::Label(_) if slot.takes(Take::Label) => return Ok(None), // `encode` knows where it is
            Arg::Label(_) => Err(Why::Operand),
            Arg::Int(0) if slot.takes(Take::Zero) => Ok(NULL.into()),
            Arg::Int(v) if slot.takes(Take::Number) && field.holds != Holds::Scalar => {
                let (lo, hi) = field.range();
                let fits = lo <= v && v <= hi;
                fits.then_some(v as u64).ok_or(Why::Range(lo, hi))
            }
            Arg::Int(_) | Arg::Float(_) => self.constant(at).map(u64::from),
        };
        code.map(Some)
    }

    /// The dwords of a register in `slot`; none for what a wrong field gives.
    fn dwords(&self, slot: &Slot) -> Option<u32> {
        dwords(self.class, self.i, slot)
    }

    /// The code of registers: `n` from `cell` on, which are dwords `lo` on of their value.
    fn register(
        &mut self,
        place: Place,
        file: File,
        cell: Cell,
        n: u32,
        lo: u32,
    ) -> Result<u64, Why> {
        let Place { k, slot, field, .. } = place;
        let sgpr = field.marks[Mark::Sgpr as usize].filter(|_| file == File::S);
        let fits = match file {
            File::V => slot.takes(Take::V),
            File::A => slot.takes(Take::A),
            File::S => slot.takes(Take::S) || slot.takes(Take::M0) && cell == M0,
        };
        let fits = fits
            && match field.holds {
                Holds::Source => true,
                Holds::Vector => (file == File::S) == sgpr.is_some(),
                Holds::Scalar => file == File::S,
                _ => false,
            };
        if !fits || n == 0 {
            return Err(Why::Operand);
        }
        let null = file == File::S && (cell, n) == (NULL, 1);
        if let Some(want) = self.dwords(slot).filter(|want| n != *want && !null) {
            return Err(Why::Width(want));
        }
        // Where it starts: in its file, or before placement in its value.
        let placed = cell < VIRTUAL;
        let at = if placed { cell - file.base() } else { lo };
        let align = match (file, n) {
            (_, 1) => 1,
            (File::S, _) if placed && at >= VCC => 1, // a named one is where it is
            (File::S, _) => n.next_power_of_two().min(4),
            _ => self.f.target.vector_align,
        };
        if at % align != 0 {
            return Err(Why::Align(align));
        }
        if placed && self.class.half && slot.bits == 16 && file != File::S && at >= 128 {
            return Err(Why::High);
        }
        if let Some(bit) = field.marks[Mark::Agpr as usize] {
            if let Some(b) = self.banks.iter().find(|b| b.0 == bit && b.1 != file) {
                return Err(Why::Mixed(b.2));
            }
            self.banks.push((bit, file, k));
            self.word.bits |= u128::from(file == File::A) << bit;
        }
        if let Some(bit) = field.marks[Mark::Given as usize] {
            self.word.bits |= 1 << bit;
        }
        self.word.bits |= sgpr.map_or(0, |bit| 1 << bit);
        if file == File::S {
            self.reads(cell, n, place);
        }
        let code = match (file, field.holds) {
            (File::S, _) if cell == M0 => self.f.target.m0,
            (File::S, _) | (_, Holds::Vector) => at,
            _ => 256 + at,
        };
        if code >> (field.width() + field.unit.ilog2()) != 0 && placed {
            return Err(Why::Operand); // a named scalar a short field has no room for
        }
        Ok(u64::from(code / field.unit))
    }

    /// The code of a constant, which may be that of the literal.
    fn constant(&mut self, at: Place) -> Result<u32, Why> {
        let Place { o, slot, field, .. } = at;
        let (inline, literal) = constant(&o.arg, slot);
        let literal = literal.ok_or(Why::Constant);
        match field.holds {
            // K of `v_fmaak`: a dword of its own in a longer word.
            Holds::Either if slot.takes(Take::Literal) => {
                self.reads(LITERAL, 1, at);
                return literal;
            }
            Holds::Scalar | Holds::Source if slot.takes(Take::Inline) => {}
            _ => return Err(Why::Operand),
        }
        if let Some(code) = inline {
            return Ok(code);
        }
        let bits = literal?;
        if !slot.takes(Take::Literal) || !self.class.literal {
            return Err(Why::Literal);
        }
        if self.word.literal.is_some_and(|l| l != bits) {
            return Err(Why::Literals);
        }
        self.word.literal = Some(bits);
        // (As 32 and as 64 bits it is read twice.)
        self.reads(LITERAL, self.dwords(slot).unwrap_or(1).max(1), at);
        Ok(LITERAL)
    }

    fn fields(&mut self) {
        for (name, value) in &self.i.fields {
            match self.class.modifiers.iter().find(|f| f.name == Some(*name)) {
                None => self.faults.push(Fault::Field(*name)),
                Some(field) => match field.code(value) {
                    Some(v) => field.put(&mut self.word.bits, v),
                    None => self.faults.push(Fault::Value(*name)),
                },
            }
        }
        // (A flag that is 0 is as good as not given.)
        let zero = |f: &BitField, v: &Field| {
            matches!(f.holds, Holds::Flag | Holds::On) && *v == Field::Int(0)
        };
        let given = |f: &&BitField| {
            let mut fields = self.i.fields.iter();
            fields.any(|(name, v)| Some(*name) == f.name && !zero(f, v))
        };
        let missing = (self.class.modifiers.iter()).filter(|f| f.required && !given(f));
        self.faults
            .extend(missing.filter_map(|f| Some(Fault::Missing(f.name?))));
    }
}

/// The dwords of a register in `slot` of `i`; none for what a wrong field gives.
pub fn dwords(class: &Class, i: &Inst, slot: &Slot) -> Option<u32> {
    let bits = match slot.by {
        By::Nothing => slot.bits,
        By::Base(k) if i.args[k].arg.is_off() => 64,
        By::Base(_) => 32,
        By::Fields(names, bits) => {
            let mut index = 0;
            for name in names {
                let field = class.modifiers.iter().find(|f| f.name == Some(*name))?;
                let given = i.fields.iter().find(|(n, _)| n == name);
                let v = given.map_or(Some(0), |(_, v)| field.code(v))?;
                index = index << field.width() | v as usize;
            }
            bits[index]
        }
    };
    Some(bits.div_ceil(32))
}

/// `x` as the slot's type, rounded to the nearest: its bits and its value. None where that would
/// make it infinite or lose what a NaN carries.
pub fn round(x: f64, slot: &Slot) -> Option<(i64, f64)> {
    let (bits, held) = match (slot.bits, slot.num) {
        (16, Num::Float) => half(x),
        (16, Num::Int | Num::SignExtended) => return None,
        (64, Num::Float | Num::Int | Num::SignExtended) => (x.to_bits() as i64, x),
        _ => (i64::from((x as f32).to_bits() as i32), f64::from(x as f32)),
    };
    (held.is_finite() || held.to_bits() == x.to_bits()).then_some((bits, held))
}

/// `x` as f16: its bits, and what they hold. One past the greatest becomes infinite.
fn half(x: f64) -> (i64, f64) {
    let exponent = ((x.abs().to_bits() >> 52) as i32 - 1023).clamp(-14, 16);
    let last = 2f64.powi(exponent - 10); // the value of the last bit
    let n = (x.abs() / last).round_ties_even();
    let (bits, held) = if n * last < 65536.0 {
        (n as i64 + (i64::from(exponent + 14) << 10), n * last)
    } else {
        (0x7C00, f64::INFINITY)
    };
    (
        i64::from(x.is_sign_negative()) << 15 | bits,
        held.copysign(x),
    )
}

/// A constant in `slot`: its inline code, and the 32 bits that give it as a literal.
pub fn constant(arg: &Arg, slot: &Slot) -> (Option<u32>, Option<u32>) {
    let packed = slot.num == Num::Packed;
    let float = |v| {
        let mut bits = FLOATS.iter().map(|x| Some(round(*x, slot)?.0));
        Some(240 + bits.position(|bits| bits == Some(v))? as u32)
    };
    let (lo, hi) = slot.literals();
    let v = match *arg {
        Arg::Int(v) if slot.bits == 32 && !packed && lo <= v && v <= hi => i64::from(v as i32),
        Arg::Int(v) => v,
        Arg::Float(x) => match round(x, slot) {
            Some((v, _)) if packed => return (if v == 0 { Some(128) } else { float(v) }, None),
            Some((v, _)) => v,
            None => return (None, None),
        },
        _ => return (None, None),
    };
    let inline = match v {
        0..=64 => Some(128 + v as u32),
        -16..=-1 => Some((192 - v) as u32),
        _ if packed => None,
        _ => float(v),
    };
    let literal = match (arg, slot.num) {
        // The high dword of an f64.
        (Arg::Float(_), Num::Float) if slot.bits == 64 => (v as u32 == 0).then_some(v >> 32),
        _ if lo > v || v > hi => None,
        _ if slot.bits == 16 => Some(v & 0xFFFF),
        _ => Some(v),
    };
    (inline, literal.map(|v| v as u32))
}

/// A kernel's code.
#[derive(Clone, Debug)]
pub struct Code {
    /// Its bytes.
    pub bytes: Vec<u8>,
    /// At which of them each item of the kernel is.
    pub at: Vec<u32>,
}

/// The code of a placed kernel.
pub fn encode(f: &Func) -> Result<Code, Vec<Diag>> {
    let mut places = Vec::with_capacity(f.items.len());
    let mut words = Vec::new();
    let mut labels = HashMap::new();
    let mut errors = Vec::new();
    let mut at = 0;
    for item in &f.items {
        places.push(at as u32);
        match &item.what {
            What::Label { name, .. } => {
                labels.insert(name, at);
            }
            What::Align => at = usize::next_multiple_of(at, 256),
            What::Inst(i) => match word(f, i) {
                Ok(w) => {
                    let size = w.size();
                    words.push((at, i, w));
                    at += size;
                }
                Err(faults) => errors.extend(verify::explain(f, i, &faults)),
            },
            _ => {}
        }
    }
    let mut code = Vec::with_capacity(at);
    for (at, i, mut w) in words {
        while code.len() < at {
            code.extend(S_NOP); // nothing runs it
        }
        let fields = i.op.encodings[0].0.operands;
        let label = i
            .args
            .iter()
            .zip(fields)
            .find_map(|(o, field)| match &o.arg {
                Arg::Label(l) => Some((l, field)),
                _ => None,
            });
        if let Some((label, field)) = label {
            // In dwords from the next instruction.
            let far = (labels[label] as i64 - (at + w.len) as i64) / 4;
            let (lo, hi) = field.range();
            if !(lo..=hi).contains(&far) {
                let what = format!(
                    "`{label}` is {far} dwords away, past the {lo} to {hi} a branch reaches"
                );
                errors.push(Diag::new(Kind::Form, "far-branch", i.loc, what));
            }
            field.put(&mut w.bits, far as u64);
        }
        code.extend(&w.bits.to_le_bytes()[..w.len]);
        code.extend(w.literal.iter().flat_map(|l| l.to_le_bytes()));
    }
    if errors.is_empty() {
        Ok(Code {
            bytes: code,
            at: places,
        })
    } else {
        Err(errors)
    }
}

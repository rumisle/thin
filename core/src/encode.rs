//! Instructions to bytes.
//!
//! An encoding is a word with fixed bits, an opcode, and fields. An operand
//! goes to its field as a number (a VGPR), a scalar code or a 9-bit source
//! code; a modifier goes to the field of its name. A constant is one of the
//! inline codes, or 255 and 32 more bits after the word. That is all, for
//! every target: the rest is `tables/`.

use std::collections::HashMap;

use crate::diag::{Diag, Kind};
use crate::ir::{Arg, Cell, File, Func, Inst, Operand, What, M0, NULL, VCC, VIRTUAL};
use crate::table::{BitField, By, Class, Holds, Num, Role, Slot};
use crate::verify;

/// `s_nop 0`, on every target.
const S_NOP: [u8; 4] = [0, 0, 0x80, 0xBF];
/// The code of a literal in a source field.
const LITERAL: u32 = 255;
/// The floats with inline codes, from 240 up: 1/(2π) is the last.
const FLOATS: [f64; 9] = [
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

/// Why an encoding does not take an instruction. Operands are by index.
#[derive(Clone, Debug, PartialEq)]
pub enum Fault {
    /// The operand is of a kind the encoding does not take there.
    Operand(usize),
    /// The register is not this many dwords.
    Width(usize, u32),
    /// The register range does not start at a multiple of this.
    Align(usize, u32),
    /// A 16-bit operand past v127, in a short form.
    High(usize),
    /// The operand takes no negation or absolute value.
    Sign(usize),
    /// The operand must be VCC.
    Vcc(usize),
    /// Two operands must both be VGPRs or both AGPRs.
    Mixed(usize, usize),
    /// The constant is not inline, and no literal goes there.
    Literal(usize),
    /// The number is past what its field holds, this to this.
    Range(usize, i64, i64),
    /// The operand cannot hold this constant.
    Constant(usize),
    /// A second literal: there is room for one.
    Literals(usize),
    /// More scalars and literals than the op may read, this many.
    Bus(usize),
    /// There is no such field.
    Field(String),
    /// The field does not hold this value.
    Value(String),
    /// The field must be given.
    Missing(&'static str),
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

/// An instruction being put in one encoding.
struct Fit<'a> {
    f: &'a Func,
    i: &'a Inst,
    class: &'static Class,
    word: Word,
    faults: Vec<Fault>,
    /// The scalars it reads, once each.
    scalars: Vec<(Cell, u32)>,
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
            scalars: implied.map(|r| (r.start, r.end - r.start)).collect(),
            banks: Vec::new(),
        }
    }

    fn operands(&mut self) {
        let slots = self
            .i
            .args
            .iter()
            .zip(self.i.op.slots)
            .zip(self.class.operands);
        for (k, ((o, slot), field)) in slots.enumerate() {
            let put = match field.holds {
                Holds::Vcc => self.vcc(k, o, slot),
                _ => self.operand(k, o, slot, field),
            };
            self.faults.extend(put.err());
        }
        let read = self.scalars.len() + usize::from(self.word.literal.is_some());
        if let Some(most) = self.class.bus.filter(|most| read > *most) {
            self.faults.push(Fault::Bus(most));
        }
    }

    fn vcc(&mut self, k: usize, o: &Operand, slot: &Slot) -> Result<(), Fault> {
        let vcc = (VCC, self.f.target.wave / 32);
        if o.arg != Arg::Named(vcc.0, vcc.1) || o.neg || o.abs {
            return Err(Fault::Vcc(k));
        }
        self.reads(vcc, slot);
        Ok(())
    }

    /// Counts a scalar the op reads.
    fn reads(&mut self, scalar: (Cell, u32), slot: &Slot) {
        let free = scalar.0 == NULL || scalar.0 == M0 && slot.takes.m0;
        if slot.role.has(Role::R) && !free && !self.scalars.contains(&scalar) {
            self.scalars.push(scalar);
        }
    }

    fn operand(
        &mut self,
        k: usize,
        o: &Operand,
        slot: &Slot,
        field: &BitField,
    ) -> Result<(), Fault> {
        for (on, takes, bit) in [
            (o.neg, slot.takes.neg, field.neg),
            (o.abs, slot.takes.abs, field.abs),
        ] {
            let bit = bit.filter(|_| takes);
            self.word.bits |= match (on, bit) {
                (true, Some(bit)) => 1 << bit,
                (true, None) => return Err(Fault::Sign(k)),
                _ => 0,
            };
        }
        match o.arg {
            Arg::Reg(r) => {
                let file = self.f.values[r.val as usize].file;
                self.register(k, (file, self.f.cells(r).start, r.n, r.lo), slot, field)
            }
            Arg::Named(_, 0)
                if slot.takes.off && (slot.by == By::Nothing || self.dwords(slot) == Some(0)) =>
            {
                Ok(())
            }
            Arg::Named(cell, n) => self.register(k, (File::S, cell, n, 0), slot, field),
            Arg::Label(_) if slot.takes.label => Ok(()), // `encode` knows where it is.
            Arg::Label(_) => Err(Fault::Operand(k)),
            Arg::Int(0) if slot.takes.zero => {
                field.put(&mut self.word.bits, NULL.into());
                Ok(())
            }
            Arg::Int(v) if slot.takes.imm && field.holds != Holds::Scalar => {
                let (lo, hi) = field.range();
                if !(lo..=hi).contains(&v) {
                    return Err(Fault::Range(k, lo, hi));
                }
                field.put(&mut self.word.bits, v as u64);
                Ok(())
            }
            Arg::Int(_) | Arg::Float(_) => self.constant(k, &o.arg, slot, field),
        }
    }

    /// The dwords of a register in `slot`; none for what a wrong field gives.
    fn dwords(&self, slot: &Slot) -> Option<u32> {
        let bits = match slot.by {
            By::Nothing => slot.bits,
            By::Base(k) if self.i.args[k].arg.is_off() => 64,
            By::Base(_) => 32,
            By::Fields(names, bits) => {
                let mut index = 0;
                for name in names {
                    let field = self.class.modifiers.iter().find(|f| f.name == *name)?;
                    let given = self.i.fields.iter().find(|(n, _)| n == name);
                    let v = given.map_or(Some(0), |(_, v)| field.code(v))?;
                    index = index << field.width() | v as usize;
                }
                bits[index]
            }
        };
        Some(bits.div_ceil(32))
    }

    fn register(
        &mut self,
        k: usize,
        (file, cell, n, lo): (File, Cell, u32, u32),
        slot: &Slot,
        field: &BitField,
    ) -> Result<(), Fault> {
        let takes = slot.takes;
        let fits = match file {
            File::V => takes.v,
            File::A => takes.a,
            File::S => takes.s || takes.m0 && cell == M0,
        };
        let fits = fits
            && match field.holds {
                Holds::Source => true,
                Holds::Vector => file != File::S,
                Holds::Scalar => file == File::S,
                _ => false,
            };
        if !fits || n == 0 {
            return Err(Fault::Operand(k));
        }
        let null = file == File::S && (cell, n) == (NULL, 1);
        if let Some(want) = self.dwords(slot).filter(|want| n != *want && !null) {
            return Err(Fault::Width(k, want));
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
            return Err(Fault::Align(k, align));
        }
        if placed && self.class.half && slot.bits == 16 && file != File::S && at >= 128 {
            return Err(Fault::High(k));
        }
        if let Some(bit) = field.agpr.filter(|_| takes.v && takes.a) {
            if let Some(b) = self.banks.iter().find(|b| b.0 == bit && b.1 != file) {
                return Err(Fault::Mixed(k, b.2));
            }
            self.banks.push((bit, file, k));
            self.word.bits |= u128::from(file == File::A) << bit;
        }
        if let Some(bit) = field.given {
            self.word.bits |= 1 << bit;
        }
        if file == File::S {
            self.reads((cell, n), slot);
        }
        let code = match (file, field.holds) {
            (File::S, _) if cell == M0 => self.f.target.m0,
            (File::S, _) | (_, Holds::Vector) => at,
            _ => 256 + at,
        };
        if code >> (field.width() + field.unit.ilog2()) != 0 && placed {
            return Err(Fault::Operand(k)); // a named scalar a short field has no room for
        }
        field.put(&mut self.word.bits, u64::from(code / field.unit));
        Ok(())
    }

    fn constant(
        &mut self,
        k: usize,
        arg: &Arg,
        slot: &Slot,
        field: &BitField,
    ) -> Result<(), Fault> {
        let own = slot.takes.literal && field.holds == Holds::Either; // a dword of its own in a longer word: K of v_fmaak
        if !own && !matches!(field.holds, Holds::Scalar | Holds::Source)
            || !slot.takes.inline && !own
        {
            return Err(Fault::Operand(k));
        }
        let (inline, literal) = constant(arg, slot);
        if let Some(code) = inline.filter(|_| slot.takes.inline) {
            field.put(&mut self.word.bits, u64::from(code));
            return Ok(());
        }
        let bits = literal.ok_or(Fault::Constant(k))?;
        if own {
            field.put(&mut self.word.bits, u64::from(bits));
            self.scalars.push((LITERAL, 1));
            return Ok(());
        }
        if !slot.takes.literal || !self.class.literal {
            return Err(Fault::Literal(k));
        }
        if self.word.literal.is_some_and(|l| l != bits) {
            return Err(Fault::Literals(k));
        }
        self.word.literal = Some(bits);
        field.put(&mut self.word.bits, u64::from(LITERAL));
        Ok(())
    }

    fn fields(&mut self) {
        for (name, value) in &self.i.fields {
            match self.class.modifiers.iter().find(|f| f.name == name) {
                None => self.faults.push(Fault::Field(name.clone())),
                Some(field) => match field.code(value) {
                    Some(v) => field.put(&mut self.word.bits, v),
                    None => self.faults.push(Fault::Value(name.clone())),
                },
            }
        }
        let given = |f: &&BitField| self.i.fields.iter().any(|(name, _)| name == f.name);
        let missing = (self.class.modifiers.iter()).filter(|f| f.required && !given(f));
        self.faults.extend(missing.map(|f| Fault::Missing(f.name)));
    }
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

/// `x` as f16: its bits, and what they hold.
fn half(x: f64) -> (i64, f64) {
    let (sign, a) = (((x.to_bits() >> 63) << 15) as i64, x.abs());
    let exponent = ((a.to_bits() >> 52) as i32 - 1023).clamp(-14, 16);
    let last = 2f64.powi(exponent - 10); // the value of the last bit
    let n = (a / last).round_ties_even();
    if a.is_finite() && n * last < 65536.0 {
        let bits = n as i64 + (i64::from(exponent + 14) << 10);
        return (sign | bits, (n * last).copysign(x));
    }
    let carried = if a.is_nan() {
        x.to_bits() >> 42 & 0x3FF
    } else {
        0
    };
    let held = f64::INFINITY.copysign(x).to_bits() | carried << 42;
    (sign | 0x7C00 | carried as i64, f64::from_bits(held))
}

/// A constant in `slot`: its inline code, and the 32 bits that give it as a literal.
pub fn constant(arg: &Arg, slot: &Slot) -> (Option<u32>, Option<u32>) {
    let packed = slot.num == Num::Packed;
    let float = |v| {
        let i = FLOATS
            .iter()
            .position(|x| round(*x, slot).is_some_and(|x| x.0 == v))?;
        Some(240 + i as u32)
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
        (Arg::Float(_), Num::Float) if slot.bits == 64 => (v << 32 == 0).then_some(v >> 32),
        _ if slot.bits == 16 => (lo <= v && v <= hi).then_some(v & 0xFFFF),
        _ => (lo <= v && v <= hi).then_some(v),
    };
    (inline, literal.map(|v| v as u32))
}

/// The code of a placed kernel, and each item's first byte in it.
pub fn encode(f: &Func) -> Result<(Vec<u8>, Vec<usize>), Vec<Diag>> {
    let mut words = Vec::new();
    let mut places = Vec::new();
    let mut labels = HashMap::new();
    let mut errors = Vec::new();
    let mut at = 0;
    for (k, item) in f.items.iter().enumerate() {
        places.push(at);
        match &item.what {
            What::Label { name, .. } => {
                labels.insert(name, at);
            }
            What::Align => at = usize::next_multiple_of(at, 256),
            What::Inst(i) => match word(f, i) {
                Ok(w) => {
                    at += w.size();
                    words.push((k, i, w));
                }
                Err(faults) => errors.extend(verify::explain(f, i, &faults)),
            },
            _ => {}
        }
    }
    let mut code = Vec::with_capacity(at);
    for (k, i, mut w) in words {
        while code.len() < places[k] {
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
            let far = (labels[label] as i64 - (places[k] + w.len) as i64) / 4;
            let (lo, hi) = field.range();
            if !(lo..=hi).contains(&far) {
                let what = format!(
                    "`{label}` is {far} dwords away, more than `{}` can jump",
                    i.op.name
                );
                let note = format!("a branch reaches {lo} to {hi} dwords");
                errors.push(Diag::new(Kind::Form, "far-branch", i.loc, what).note(note));
            }
            field.put(&mut w.bits, far as u64);
        }
        code.extend(&w.bits.to_le_bytes()[..w.len]);
        code.extend(w.literal.iter().flat_map(|l| l.to_le_bytes()));
    }
    match errors.is_empty() {
        true => Ok((code, places)),
        false => Err(errors),
    }
}

//! From an instruction to a step: where its operands are.

pub use ops::wave::*;

use crate::encode;
use crate::ir::{Arg, Cell, Field, File, Inst, NULL, SCC};
use crate::table::{FieldName, Flag, Num, Role, Slot, Target, Unit, APERTURES};
use ops::sem::float::{Bf16, Float, F16};
use ops::sem::format::Format;
use ops::TTMPS;

/// Resolves the operands of a decoded instruction for the function of `sem`. `agprs`: the row of
/// the first AGPR. If there is something in it that this does not know, says what.
pub fn step<const W: usize>(
    t: &Target,
    i: &Inst,
    sem: &Compute,
    agprs: usize,
) -> Result<Step<W>, String>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let asked = Asked::new(i, sem, t.scales_always)?;
    let (sem, parts) = (asked.sem, &asked.parts);
    let sources = i.op.slots.iter().filter(|s| s.role == Role::R).count();
    // Which bits of `op_sel` choose something.
    let mut chosen = 0;
    let (mut from, mut to) = (Vec::new(), Vec::new());
    // Whether a result goes to a register that only a trap handler writes.
    let mut ignored = false;
    for (k, (o, slot)) in i.args.iter().zip(i.op.slots).enumerate() {
        if slot.role.has(Role::W) {
            // Its choice is after those of the sources.
            let at = match slot.bits {
                8 => 8 * (parts.op_sel >> 2 & 3) as u8,
                16 if k == 0 => 16 * u8::from(bit(parts.op_sel, sources) || sem.high),
                _ => 0,
            };
            chosen |= match slot.bits {
                8 => 0b1100,
                16 if k == 0 => 1 << sources,
                _ => 0,
            };
            let clears = t.half_clears && at == 0 && slot.num != Num::Packed && !sem.keeps;
            let written = u32::MAX >> (32 - slot.bits.min(32)) << at;
            to.push(To {
                place: match register(&o.arg) {
                    Some(NULL) => Place::Nowhere,
                    Some(cell) if TTMPS.contains(&cell) => {
                        ignored = true;
                        Place::Nowhere
                    }
                    Some(cell) => place(cell, agprs),
                    // (A register of the hardware, by its number.)
                    None => Place::Constant(constant(i, &o.arg, slot, What::Whole, None)?),
                },
                at,
                keep: if clears { 0 } else { !written },
                output: asked.output.filter(|_| k == 0),
            });
        }
        if slot.role.has(Role::R) {
            let n = from.len();
            let shape = sem.takes.get(n);
            let number = shape.map(|shape| shape.number);
            let mask = shape.is_some_and(|shape| shape.mask);
            // The bits that choose are of the sources, then of the result, which may be one.
            let held = i.op.slots[..k].iter().filter(|s| s.role == Role::RW);
            let bit = match slot.role {
                Role::R => n - held.count(),
                _ => sources,
            };
            let what = parts.what(bit, slot);
            chosen |= parts.choice(bit, slot);
            let (signs, flip) = (signs(what), parts.negated(bit, what, number)?);
            from.push(From {
                place: match register(&o.arg) {
                    Some(SCC) if mask && i.op.is(Flag::MaskOfM0) => Place::Scalar(M0 as u8),
                    Some(cell) => place(cell, agprs),
                    None => Place::Constant(match sem.constants {
                        Some(given) if halves(slot, &o.arg) => pair(given, &o.arg),
                        _ => constant(i, &o.arg, slot, what, number)?,
                    }),
                },
                rows: None,
                at: parts.at(bit, what),
                keep: signs.map(|sign| if o.abs { !sign } else { !0 }),
                flip: std::array::from_fn(|n| flip[n] ^ if o.neg { signs[n] } else { 0 }),
            });
        }
    }
    if parts.op_sel & !chosen != 0 {
        return Err("its `op_sel` chooses halves of what has none".into());
    }
    // (A lane that is off computes nothing, so that a function of lanes needs no EXEC.)
    let lanes = i.op.unit != Unit::Salu;
    let implied = i.op.reads.iter();
    let implied = implied.filter(|cells| !(lanes && cells.start == EXEC));
    let implied = implied.map(|cells| place(cells.start, agprs));
    let fields = asked.given.iter().map(|x| Place::Constant(*x));
    from.extend(implied.chain(fields).map(|place| From { place, ..NOWHERE }));
    const NONE: To = To {
        place: Place::Nowhere,
        at: 0,
        keep: 0,
        output: None,
    };
    to.extend(i.op.writes.iter().map(|cells| To {
        place: match cells.start {
            SCC if ignored => Place::Nowhere,
            cell => place(cell, agprs),
        },
        ..NONE
    }));
    // (What works on the wave looks at its operands itself, and a mask may go to several registers.)
    let across = matches!(sem.kernel, Kernel::Wave(..));
    let one_mask = matches!(sem.gives, [Shape { mask: true, .. }]);
    let takes = from.len() <= SOURCES && (across || from.len() == sem.takes.len());
    let gives = to.len() <= RESULTS && (across || one_mask || to.len() == sem.gives.len());
    if !takes || !gives {
        let (from, to) = (from.len(), to.len());
        return Err(format!(
            "its row is not for {from} operands and {to} results"
        ));
    }
    for (k, one) in from.iter_mut().enumerate() {
        let last = sem.takes.get(k).map_or(1, |shape| shape.dwords) as u16 - 1;
        one.rows = match one.place {
            Place::Row(first) if one.is_plain() => Some([first, first + last]),
            _ => None,
        };
    }
    let mut step = Step {
        run: Wave::<W>::of(sem.kernel, from.len()),
        compute: Compute {
            modes: sem.modes | if asked.clamps { Mode::CLAMPS } else { 0 },
            ..*sem
        },
        held: i.op.slots.iter().filter(|s| s.role == Role::RW).count(),
        from: [NOWHERE; SOURCES],
        to: [NONE; RESULTS],
        results: to.len(),
        // (`omod` works on a result without subnormals, rounded once.)
        off: match asked.scales {
            true => Mode::RESULTS,
            false => 0,
        },
    };
    step.from[..from.len()].copy_from_slice(&from);
    step.to[..to.len()].copy_from_slice(&to);
    Ok(step)
}

/// What the fields of an instruction ask for.
struct Asked<'a> {
    /// What it computes: another function if it is clamped.
    sem: &'a Compute,
    /// The fields that the function takes.
    given: Vec<u64>,
    /// What is done to its result, and whether that depends on what a clamp does to a NaN.
    output: Option<(Modify, Output)>,
    clamps: bool,
    scales: bool,
    parts: Parts,
}

impl<'a> Asked<'a> {
    /// `always`: see [`Output`].
    fn new(i: &Inst, sem: &'a Compute, always: bool) -> Result<Asked<'a>, String> {
        // A field that the row asks for is its own.
        let mut left: Vec<&(FieldName, Field)> = i.fields.iter().collect();
        let mut take = |name: FieldName| {
            left.remove(left.iter().position(|x| x.0 == name)?);
            i.bits(name)
        };
        let given = sem.fields.iter().map(|name| take(*name).unwrap_or(0));
        let given: Vec<u64> = given.collect();
        if let Some((_, why)) = sem.refuses.filter(|(when, _)| when(&given)) {
            return Err(why.into());
        }
        let immediate = i.args.iter().find_map(|o| match o.arg {
            Arg::Int(x) => Some(x as u64),
            _ => None,
        });
        if let Some(x) = immediate.filter(|x| sem.about.is_some_and(|known| !known(*x))) {
            return Err(format!("what {x:#x} stands for in it"));
        }
        let sem = match sem.clamped {
            Some(clamped) if take(FieldName::Clamp).is_some() => clamped,
            _ => sem,
        };
        let op_sel = take(FieldName::OpSel).unwrap_or(0);
        take(FieldName::OpSelHi);
        let has = |name: FieldName| i.op.modifiers().iter().any(|f| f.name == Some(name));
        let parts = Parts {
            packed: has(FieldName::OpSelHi),
            mixed: has(FieldName::OpSelHi) && !has(FieldName::NegLo),
            op_sel,
            high: i.bits(FieldName::OpSelHi).unwrap_or(!0),
            byte: take(FieldName::ByteSel).unwrap_or(op_sel & 3) as u8,
            neg: [FieldName::NegLo, FieldName::NegHi].map(|name| take(name).unwrap_or(0)),
        };
        let (mut output, mut clamps, mut scales) = (None, false, false);
        if let Some(modify) = sem.output {
            let asked = Output {
                scale: take(FieldName::Omod).unwrap_or(0) as u8,
                always,
                nearest: i.op.is(Flag::Trans) || i.op.is(Flag::ScalarTrans),
                clamp: take(FieldName::Clamp).is_some() && !sem.unclamped,
            };
            (clamps, scales) = (asked.clamp, asked.scale != 0);
            output = (scales || clamps).then_some((modify, asked));
        }
        if sem.gives.iter().all(|shape| shape.mask) {
            // It asks a comparison for exceptions.
            take(FieldName::Clamp);
        }
        match left.first() {
            Some((name, _)) => Err(format!("its field `{name}` is not modelled")),
            None => Ok(Asked {
                sem,
                given,
                output,
                clamps,
                scales: scales && always,
                parts,
            }),
        }
    }
}

/// The fields that choose parts of the sources and negate them, a bit for each source.
struct Parts {
    /// Both halves of a packed source are chosen: `op_sel` says where the low one is, `high` where
    /// the high one is.
    packed: bool,
    /// It takes an f16 where `high` says so, and `op_sel` where that is; else an f32.
    mixed: bool,
    op_sel: u64,
    high: u64,
    /// Which byte a source of 8 bits is.
    byte: u8,
    /// Whether the low and the high half are negated.
    neg: [u64; 2],
}

/// What a source is.
#[derive(Clone, Copy, PartialEq)]
enum What {
    Byte,
    /// A number of 16 bits.
    Half,
    /// The same, where another instruction like it has an f32.
    MixedHalf,
    /// Two numbers of 16 bits.
    Halves,
    /// Two of 32.
    Dwords,
    /// One of 32 bits or more.
    Whole,
}

/// Which bits of the first and the last dword of a source are signs.
fn signs(what: What) -> [u32; 2] {
    const LOW: u32 = 1 << 15;
    const HIGH: u32 = 1 << 31;
    match what {
        What::Byte => [0, 0],
        What::Half => [0, LOW],
        What::MixedHalf | What::Halves => [0, LOW | HIGH],
        What::Dwords => [HIGH, HIGH],
        What::Whole => [0, HIGH],
    }
}

impl Parts {
    /// What source `n` is.
    fn what(&self, n: usize, slot: &Slot) -> What {
        match (slot.num, slot.bits) {
            (_, 8) => What::Byte,
            (_, 16) => What::Half,
            _ if self.mixed && bit(self.high, n) => What::MixedHalf,
            _ if self.mixed => What::Whole,
            (Num::Packed, 64) => What::Dwords,
            (Num::Packed, _) => What::Halves,
            _ => What::Whole,
        }
    }

    /// How far up its low and its high half are.
    fn at(&self, n: usize, what: What) -> [u8; 2] {
        let [low, high] = [self.op_sel, self.high].map(|list| 16 * u8::from(bit(list, n)));
        match what {
            What::Byte => [8 * self.byte, 16],
            What::Half => [low, 16],
            What::MixedHalf => [low, low],
            What::Halves | What::Dwords => [if self.packed { low } else { 0 }, high],
            What::Whole => [0, 16],
        }
    }

    /// Which bits of `op_sel` choose something of it.
    fn choice(&self, n: usize, slot: &Slot) -> u64 {
        match (slot.num, slot.bits) {
            (_, 8) => 0b11,
            (Num::Packed, _) | (_, 16) => 1 << n,
            _ => u64::from(self.mixed) << n,
        }
    }

    /// Which bits of its first and its last dword `neg_lo` and `neg_hi` flip.
    fn negated(&self, n: usize, what: What, number: Option<Number>) -> Result<[u32; 2], String> {
        let [low, high] = self.neg.map(|list| u32::from(bit(list, n)));
        Ok(match what {
            _ if low | high == 0 => [0, 0],
            _ if number == Some(Number::Int) => {
                return Err("nobody says what a sign does to an integer".into())
            }
            What::Dwords => [low << 31, high << 31],
            What::Half | What::MixedHalf | What::Halves => [0, low << 15 | high << 31],
            What::Whole if self.mixed => [0, high << 31],
            _ => {
                let what = format!("`neg_lo` or `neg_hi` of its source {n}, which has no halves,");
                return Err(format!("{what} is not modelled"));
            }
        })
    }
}

fn bit(list: u64, n: usize) -> bool {
    list >> n & 1 == 1
}

/// The first cell of an operand that is a register; [`NULL`] of one that is none.
fn register(arg: &Arg) -> Option<Cell> {
    match *arg {
        Arg::Named(_, 0) => Some(NULL),
        Arg::Named(cell, _) => Some(cell),
        _ => None,
    }
}

/// Where the register `cell` is, or is read from.
pub fn place(cell: Cell, agprs: usize) -> Place {
    if let Some((_, reads)) = APERTURES.iter().find(|(first, _)| *first == cell) {
        return Place::Constant(*reads);
    }
    match cell {
        NULL => Place::Constant(0),
        _ if cell < File::V.base() => Place::Scalar(cell as u8),
        _ if cell < File::A.base() => Place::Row((cell - File::V.base()) as u16),
        _ => Place::Row((agprs as u32 + cell - File::A.base()) as u16),
    }
}

/// Whether an operand is an inline constant for halves of a dword. (Where an instruction takes one
/// half, an integer is one of 32 bits.)
fn halves(slot: &Slot, arg: &Arg) -> bool {
    match arg {
        Arg::Float(_) => slot.num == Num::Packed || slot.bits == 16,
        Arg::Int(-16..=64) => slot.num == Num::Packed,
        _ => false,
    }
}

/// An inline constant for a pair of numbers of `format`, once or twice.
fn pair((format, twice): (Format, bool), arg: &Arg) -> u64 {
    let code = match *arg {
        Arg::Float(x) => format.inline(x),
        Arg::Int(x) => x as u64,
        _ => 0,
    };
    match twice {
        true => (code & 0xFFFF) * 0x1_0001,
        false => code,
    }
}

/// The bits a constant source holds, for a function that takes `number` there. A float is in the
/// low half of a pair, and the other is 0 (measured for f16 on gfx1201).
fn constant(
    i: &Inst,
    arg: &Arg,
    slot: &Slot,
    what: What,
    number: Option<Number>,
) -> Result<u64, String> {
    let half = Slot {
        bits: 16,
        num: Num::Float,
        ..*slot
    };
    match *arg {
        Arg::Int(x) => Ok(x as u64),
        // (What the elements of a matrix are only its unit knows.)
        Arg::Float(x) if i.op.unit == Unit::Matrix => Ok(x.to_bits()),
        Arg::Float(x) if number == Some(Number::F16) => Ok(F16::FORMAT.inline(x)),
        Arg::Float(x) if number == Some(Number::Bf16) => Ok(Bf16::FORMAT.inline(x)),
        Arg::Float(x) if what != What::MixedHalf && slot.num == Num::Packed => {
            Ok((x as f32).to_bits().into())
        }
        Arg::Float(x) => {
            let slot = if what == What::MixedHalf { &half } else { slot };
            let bits = encode::round(x, slot).map(|(bits, _)| bits as u64);
            bits.ok_or_else(|| format!("the constant {x}"))
        }
        _ => Err("a label".into()),
    }
}

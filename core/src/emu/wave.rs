//! From an instruction to a step: where its operands are.

pub use ops::wave::*;

use crate::encode;
use crate::ir::{Arg, Cell, Field, File, Inst, NULL};
use crate::table::{Num, Role, Slot, Target, Unit, APERTURES};
use ops::sem::float::{Bf16, Float, F16};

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
    let has = |name: &str| i.op.modifiers().iter().any(|f| f.name == name);
    // Both halves of a packed operand are chosen; where only the first of them is, the second is a
    // choice too: of an f16 or an f32.
    let packed = has("op_sel_hi");
    let mixed = packed && !has("neg_lo");
    let high = i.bits("op_sel_hi").unwrap_or(!0);
    // A field that the row asks for is its own.
    let mut left: Vec<&(String, Field)> = i.fields.iter().collect();
    let mut take = |name: &str| {
        left.remove(left.iter().position(|x| x.0 == name)?);
        i.bits(name)
    };
    let given: Vec<u64> = sem
        .fields
        .iter()
        .map(|name| take(name).unwrap_or(0))
        .collect();
    if let Some((_, why)) = sem.refuses.filter(|(when, _)| when(&given)) {
        return Err(why.into());
    }
    let immediate = i.args.iter().find_map(|o| match o.arg {
        Arg::Int(x) => Some(x as u64),
        _ => None,
    });
    if let (Some(known), Some(x)) = (sem.about, immediate) {
        if !known(x) {
            return Err(format!("what {x:#x} stands for in it"));
        }
    }
    let sem = match sem.clamped {
        Some(clamped) if take("clamp").is_some() => clamped,
        _ => sem,
    };
    let op_sel = take("op_sel").unwrap_or(0);
    take("op_sel_hi");
    let [neg_lo, neg_hi] = ["neg_lo", "neg_hi"].map(|name| take(name).unwrap_or(0));
    let byte = take("byte_sel").unwrap_or(op_sel & 3) as u8;
    let (mut output, mut clamps) = (None, false);
    if let Some(modify) = sem.output {
        let asked = Output {
            scale: take("omod").unwrap_or(0) as u8,
            clamp: take("clamp").is_some(),
        };
        clamps = asked.clamp;
        output = (asked != Output::default()).then_some((modify, asked));
    }
    if sem.gives.iter().all(|shape| shape.mask) {
        // It asks a comparison for exceptions.
        take("clamp");
    }
    if let Some((name, _)) = left.first() {
        return Err(format!("its field `{name}` is not modelled"));
    }

    let sources = i.op.slots.iter().filter(|s| s.role.has(Role::R)).count();
    let bit = |list: u64, n: usize| (list >> n & 1) as u8;
    // Which bits of `op_sel` choose something.
    let mut chosen = 0;
    let mut from = Vec::new();
    let mut to = Vec::new();
    for (k, (o, slot)) in i.args.iter().zip(i.op.slots).enumerate() {
        // Its place among the sources; the bits of a list are in their order, then the result's.
        let source = from.len();
        let number = sem.takes.get(source).map(|shape| shape.number);
        let (cell, place) = match o.arg {
            Arg::Named(_, 0) => (NULL, place(NULL, agprs)),
            Arg::Named(cell, _) => (cell, place(cell, agprs)),
            _ if mixed && bit(high, from.len()) == 1 => {
                let half = Slot {
                    bits: 16,
                    num: Num::Float,
                    ..*slot
                };
                (NULL, Place::Constant(constant(&o.arg, &half, number)?))
            }
            // (What the elements of a matrix are only its unit knows.)
            Arg::Float(x) if i.op.unit == Unit::Matrix => (NULL, Place::Constant(x.to_bits())),
            _ => (NULL, Place::Constant(constant(&o.arg, slot, number)?)),
        };
        if slot.role.has(Role::W) {
            chosen |= match slot.bits {
                8 => 0b1100,
                16 if k == 0 => 1 << sources,
                _ => 0,
            };
            let at = match slot.bits {
                8 => 8 * (op_sel >> 2 & 3) as u8,
                16 if k == 0 => 16 * (bit(op_sel, sources) | u8::from(sem.high)),
                _ => 0,
            };
            let clears = t.half_clears && at == 0 && slot.num != Num::Packed && !sem.keeps;
            let written = u32::MAX >> (32 - slot.bits.min(32)) << at;
            to.push(To {
                place: match o.arg {
                    Arg::Named(..) if cell == NULL => Place::Nowhere,
                    _ => place,
                },
                at,
                keep: if clears { 0 } else { !written },
                output: output.filter(|_| k == 0),
            });
        }
        if slot.role.has(Role::R) {
            let half = mixed && bit(high, source) == 1;
            let halves = mixed || slot.bits == 16 || slot.num == Num::Packed;
            if !halves && bit(neg_lo | neg_hi, source) == 1 {
                let what =
                    format!("`neg_lo` or `neg_hi` of its source {source}, which has no halves,");
                return Err(format!("{what} is not modelled"));
            }
            if number == Some(Number::Int) && bit(neg_lo | neg_hi, source) == 1 {
                return Err("nobody says what a sign does to an integer".into());
            }
            chosen |= match slot.bits {
                8 => 0b11,
                _ => u64::from(halves) << source,
            };
            const SIGN: u32 = 1 << 31;
            let (at, signs) = match (slot.num, slot.bits) {
                (_, 8) => ([8 * byte, 16], [0; 2]),
                (_, 16) => ([16 * bit(op_sel, source), 16], [0, 1 << 15]),
                _ if half => ([16 * bit(op_sel, source); 2], [0, SIGN | 1 << 15]),
                _ if mixed => ([0, 16], [0, SIGN]),
                (Num::Packed, bits) => {
                    let lo = if packed { bit(op_sel, source) } else { 0 };
                    let signs = if bits == 64 {
                        [SIGN; 2]
                    } else {
                        [0, SIGN | 1 << 15]
                    };
                    ([16 * lo, 16 * bit(high, source)], signs)
                }
                _ => ([0, 16], [0, SIGN]),
            };
            let negated = |list: u64, sign: u32| u32::from(bit(list, source)) * sign;
            let flip = match slot.bits {
                64 => [negated(neg_lo, SIGN), negated(neg_hi, SIGN)],
                _ => [0, negated(neg_lo, 1 << 15) | negated(neg_hi, SIGN)],
            };
            from.push(From {
                place,
                rows: None,
                at,
                keep: signs.map(|s| if o.abs { !s } else { !0 }),
                flip: std::array::from_fn(|n| flip[n] ^ if o.neg { signs[n] } else { 0 }),
            });
        }
    }
    if op_sel & !chosen != 0 {
        return Err("its `op_sel` chooses halves of what has none".into());
    }
    // A lane that is off computes nothing, so that a function of lanes needs no EXEC.
    let lanes = i.op.unit != Unit::Salu;
    let implied =
        i.op.reads
            .iter()
            .filter(|cells| !(lanes && cells.start == EXEC));
    from.extend(implied.map(|cells| From {
        place: place(cells.start, agprs),
        ..NOWHERE
    }));
    from.extend(given.iter().map(|x| From {
        place: Place::Constant(*x),
        ..NOWHERE
    }));
    to.extend(i.op.writes.iter().map(|cells| To {
        place: place(cells.start, agprs),
        at: 0,
        keep: 0,
        output: None,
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
    let mut step = Step {
        run: Wave::<W>::of(sem.kernel, from.len()),
        compute: Compute {
            modes: sem.modes | if clamps { Mode::CLAMPS } else { 0 },
            ..*sem
        },
        held: i.op.slots.iter().filter(|s| s.role == Role::RW).count(),
        from: [NOWHERE; SOURCES],
        to: [To {
            place: Place::Nowhere,
            at: 0,
            keep: 0,
            output: None,
        }; RESULTS],
        results: to.len(),
    };
    for (k, one) in from.iter_mut().enumerate() {
        let last = sem.takes.get(k).map_or(1, |shape| shape.dwords) as u16 - 1;
        one.rows = match one.place {
            Place::Row(first) if one.is_plain() => Some([first, first + last]),
            _ => None,
        };
    }
    step.from[..from.len()].copy_from_slice(&from);
    step.to[..to.len()].copy_from_slice(&to);
    Ok(step)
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

/// The bits a constant operand holds, for a function that takes `number` there. A float is in the
/// low half of a pair, and the other is 0 (measured for f16 on gfx1201).
fn constant(arg: &Arg, slot: &Slot, number: Option<Number>) -> Result<u64, String> {
    match *arg {
        Arg::Int(x) => Ok(x as u64),
        Arg::Float(x) if number == Some(Number::F16) => Ok(F16::nearest(x).code()),
        Arg::Float(x) if number == Some(Number::Bf16) => Ok(Bf16::nearest(x).code()),
        Arg::Float(x) if slot.num == Num::Packed => Ok((x as f32).to_bits().into()),
        Arg::Float(x) => encode::round(x, slot)
            .map(|(bits, _)| bits as u64)
            .ok_or_else(|| format!("the constant {x}")),
        _ => Err("a label".into()),
    }
}

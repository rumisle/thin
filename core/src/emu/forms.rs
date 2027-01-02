//! The forms of an instruction that choose lanes or parts of its operands: DPP and SDWA. What it
//! computes is the plain instruction; its first operands and its result pass through rows of
//! their own.

use super::wave::{From, Place, Run, Size, Step, Wave, EXEC_BEFORE};
use crate::ir::{Inst, EXEC};
use crate::table::{FieldName, Flag, Role, Slot};
use ops::WIDE_DPP;

use super::semantics::{lane_of, part_of};

/// An operand that comes from other lanes.
#[derive(Clone, Debug)]
pub struct Lanes {
    /// Its first row, where it goes, and how many there are: none if it is a scalar.
    from: u16,
    to: u16,
    rows: u16,
    /// Where each lane's comes from, if from anywhere.
    source: Vec<Option<u8>>,
    /// The lanes that the masks of rows and banks leave on.
    on: u64,
    /// Whether a lane that has no source reads 0, not does nothing.
    bound: bool,
    /// Whether a lane that is off is a source.
    inactive: bool,
}

impl Lanes {
    /// Brings the operand together, and turns off the lanes that write nothing.
    pub fn run<const W: usize>(&self, wave: &mut Wave<W>) {
        let (was, exec) = (wave.exec(), EXEC as usize);
        wave.scalars
            .copy_within(exec..exec + 2, EXEC_BEFORE as usize);
        let mut valid = 0;
        let source = |l: usize| self.source[l].map(usize::from);
        for l in 0..W {
            let on = source(l).is_some_and(|s| self.inactive || was >> s & 1 == 1);
            valid |= u64::from(on) << l;
        }
        for n in 0..self.rows {
            let row = wave.vectors[usize::from(self.from + n)];
            let get = |l: usize| {
                source(l)
                    .filter(|_| valid >> l & 1 == 1)
                    .map_or(0, |s| row[s])
            };
            wave.vectors[usize::from(self.to + n)] = std::array::from_fn(get);
        }
        wave.set_mask(
            EXEC as usize,
            was & self.on & if self.bound { !0 } else { valid },
        );
    }
}

/// A part of a dword, extended to one.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    from: From,
    to: u16,
    part: (u32, u32),
    signed: bool,
}

impl Part {
    /// Brings the operand.
    pub fn run<const W: usize>(&self, wave: &mut Wave<W>) {
        let (at, bits) = self.part;
        let row: [u32; W] = match self.from.place {
            Place::Row(row) => wave.vectors[usize::from(row)],
            _ => [self.from.scalar(&wave.scalars, 1)[0]; W],
        };
        let signed = self.signed;
        wave.vectors[usize::from(self.to)] = row.map(|x| {
            let top = x << (32 - at - bits);
            if signed {
                (top as i32 >> (32 - bits)) as u32
            } else {
                top >> (32 - bits)
            }
        });
    }
}

/// A result that is a part of a dword.
#[derive(Clone, Copy, Debug)]
pub struct Put {
    from: u16,
    to: u16,
    part: (u32, u32),
    rest: Rest,
}

/// What the other bits of its dword become.
#[derive(Clone, Copy, Debug)]
enum Rest {
    Zero,
    /// Its sign above it, 0 below.
    Sign,
    /// What they were.
    Kept,
}

impl Put {
    /// Writes the result where lanes are on.
    pub fn run<const W: usize>(&self, wave: &mut Wave<W>) {
        let ((at, bits), exec) = (self.part, wave.exec());
        let mask = u32::MAX >> (32 - bits) << at;
        let new = wave.vectors[usize::from(self.from)];
        let row = &mut wave.vectors[usize::from(self.to)];
        for l in (0..W).filter(|l| exec >> l & 1 == 1) {
            let x = new[l] << at & mask;
            row[l] = x | match self.rest {
                Rest::Zero => 0,
                Rest::Sign if x >> (at + bits - 1) & 1 == 1 => !(mask | ((1 << at) - 1)),
                Rest::Sign => 0,
                Rest::Kept => row[l] & !mask,
            };
        }
    }
}

/// Sends the result of `step`, a dword, to row `spare`; and what brings it from there to its place.
pub fn later<const W: usize>(step: &mut Step<W>, spare: usize) -> Option<Put> {
    let Place::Row(to) = std::mem::replace(&mut step.to[0].place, Place::Row(spare as u16)) else {
        return None;
    };
    Some(Put {
        from: spare as u16,
        to,
        part: (0, 32),
        rest: Rest::Zero,
    })
}

/// What a form does before and after the plain instruction.
#[derive(Clone, Debug)]
pub enum Form {
    /// DPP.
    Lanes(Lanes),
    /// SDWA: its operands and its result.
    Parts(Vec<Part>, Option<Put>),
}

/// The fields of a form.
const FIELDS: [FieldName; 11] = [
    FieldName::Dpp,
    FieldName::Dpp8,
    FieldName::RowMask,
    FieldName::BankMask,
    FieldName::BoundCtrl,
    FieldName::Fi,
    FieldName::Src0Sel,
    FieldName::Src1Sel,
    FieldName::Sext,
    FieldName::DstSel,
    FieldName::DstUnused,
];

/// Instruction `i` without what makes it a form, but for the fields that its row asks for.
pub fn plain(i: &Inst, asked: &[FieldName]) -> Inst {
    let mut plain = i.clone();
    let stays = |name: FieldName| asked.contains(&name) || !FIELDS.contains(&name);
    plain.fields.retain(|f| stays(f.0));
    plain
}

/// The form of `i`, if it has one, whose plain instruction is `step`: that is changed to read and
/// write the rows from `spare` on.
pub fn form<const W: usize>(
    i: &Inst,
    step: &mut Step<W>,
    spare: usize,
) -> Result<Option<Form>, String>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let spare = spare as u16;
    let bits = |name: FieldName| i.bits(name).unwrap_or(0);
    // Its sources but for a result that it reads too.
    let sources = i.op.slots.iter().filter(|s| s.role != Role::W).enumerate();
    let sources: Vec<(usize, &Slot)> = sources.filter(|(_, s)| s.role == Role::R).collect();
    let through = |from: &mut From, to: u16, rows: u16| {
        from.place = Place::Row(to);
        from.rows = from.rows.map(|_| [to, to + rows - 1]);
    };
    let eights = i
        .bits(FieldName::Dpp8)
        .filter(|_| i.fields.iter().any(|f| f.0 == FieldName::Dpp8));
    if let Some(control) = eights.or(i.bits(FieldName::Dpp)) {
        // (What reads EXEC as a number does not see which lanes the form leaves out.)
        for from in &mut step.from {
            if let Place::Scalar(cell @ 126..=127) = &mut from.place {
                *cell += (EXEC_BEFORE - EXEC) as u8;
            }
        }
        let moved = usize::from(i.op.is(Flag::SecondMoves));
        let &(k, slot) = sources.get(moved).ok_or("a DPP form without a source")?;
        let (from, rows) = (&mut step.from[k], slot.bits.div_ceil(32) as u16);
        let (first, rows) = match from.place {
            Place::Row(first) => (first, rows),
            // The chip takes the second source for a VGPR, and gets 0 (measured).
            _ if moved == 1 => (0, 0),
            _ => return Err("a DPP form of a scalar is not modelled".into()),
        };
        if rows == 2 && !(eights.is_none() && WIDE_DPP.contains(&control)) {
            return Err("a DPP form on 64 bits takes one lane of each row only".into());
        }
        let source = (0..W).map(|l| match eights {
            Some(lanes) => Some(Some((l & !7) as u8 | (lanes >> (3 * (l % 8)) & 7) as u8)),
            None => lane_of(control, l, W).map(|s| s.map(|s| s as u8)),
        });
        let source: Option<Vec<_>> = source.collect();
        let source = source.ok_or("its `dpp` is not modelled")?;
        match rows {
            0 => from.place = Place::Constant(0),
            _ => through(from, spare, rows),
        }
        let (rows_on, banks_on) = (bits(FieldName::RowMask), bits(FieldName::BankMask));
        let on = |l: &usize| {
            eights.is_some() || rows_on >> (l / 16) & 1 == 1 && banks_on >> (l % 16 / 4) & 1 == 1
        };
        return Ok(Some(Form::Lanes(Lanes {
            from: first,
            to: spare,
            rows,
            source,
            on: (0..W).filter(on).fold(0, |all, l| all | 1 << l),
            bound: eights.is_some() || bits(FieldName::BoundCtrl) == 1,
            inactive: bits(FieldName::Fi) == 1,
        })));
    }
    if i.bits(FieldName::Src0Sel).is_none() {
        return Ok(None);
    }
    let mut parts = Vec::new();
    for (n, &(k, _)) in sources.iter().enumerate().take(2) {
        let part = part_of(bits([FieldName::Src0Sel, FieldName::Src1Sel][n]));
        let signed = bits(FieldName::Sext) >> n & 1 == 1;
        if part == (0, 32) {
            continue;
        }
        let (from, to) = (&mut step.from[k], spare + n as u16);
        parts.push(Part {
            from: From {
                place: from.place,
                ..super::wave::NOWHERE
            },
            to,
            part,
            signed,
        });
        through(from, to, 1);
    }
    let part = i.bits(FieldName::DstSel).map_or((0, 32), part_of);
    let mut put = None;
    if let (true, Place::Row(to)) = (part != (0, 32), step.to[0].place) {
        let from = spare + 2;
        step.to[0].place = Place::Row(from);
        step.to[0].keep = 0;
        put = Some(Put {
            from,
            to,
            part,
            rest: match bits(FieldName::DstUnused) {
                0 => Rest::Zero,
                1 => Rest::Sign,
                _ => Rest::Kept,
            },
        });
    }
    Ok(Some(Form::Parts(parts, put)))
}

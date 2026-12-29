//! Hazards: what the hardware does not wait for by itself, and the
//! instructions that wait for it.
//!
//! A [`Rule`] says how far behind one instruction another must come. RDNA 4 also
//! needs `s_wait_alu` before some reads of an SGPR ([`Sgprs`]) and takes hints
//! on how far back a VALU op's inputs were made ([`Delays`]).

use crate::flow::{solve, walk, Cfg, Flow, Way};
use crate::ir::{Arg, Field, Func, Inst, Item, Touch, What, M0, VCC};
use crate::table::{Flag, Hazards, Unit};

/// The instructions to insert, each before the item at its place. `f` is
/// placed: its cells are hardware registers.
pub fn place(f: &Func, g: &Cfg) -> Vec<(usize, Item)> {
    match f.target.hazards {
        Hazards::Rdna4 => rdna4(f, g),
        Hazards::Cdna3 | Hazards::Cdna4 => Vec::new(),
    }
}

/// A new instruction before the item at `k`.
fn new(f: &Func, k: usize, name: &str, args: Vec<Arg>, comment: &str) -> Item {
    let op = f
        .target
        .op(name, args.len(), &[])
        .expect("the target has it");
    Item::inst(op, args, f.items[k].loc, comment)
}

/// Shows `see` the state each item is met in.
fn visit<F: Flow>(g: &Cfg, flow: &F, mut see: impl FnMut(usize, &F::State)) {
    for (b, state) in solve(g, flow).into_iter().enumerate() {
        if let Some(mut state) = state {
            walk(g, flow, b, &mut state, &mut see);
        }
    }
}

fn rdna4(f: &Func, g: &Cfg) -> Vec<(usize, Item)> {
    let (rules, sgprs) = (Rules { f, table: RDNA4 }, Sgprs { f });
    let mut spaced = vec![false; f.items.len()];
    visit(g, &rules, |k, state| spaced[k] = rules.need(k, state) > 0);
    let mut waits = vec![Vec::new(); f.items.len()];
    visit(g, &sgprs, |k, state| waits[k] = sgprs.need(k, state));
    let mut out = Vec::new();
    let mut delays = Delays::new();
    for b in &g.blocks {
        delays.forget();
        for k in b.clone() {
            let Some(i) = f.inst(k) else { continue };
            if !waits[k].is_empty() {
                let mut wait = new(f, k, "s_wait_alu", Vec::new(), "hazard");
                if let What::Inst(w) = &mut wait.what {
                    let zero = |field: &&str| ((*field).to_owned(), Field::Int(0));
                    w.fields = waits[k].iter().map(zero).collect();
                }
                out.push((k, wait));
            }
            if spaced[k] {
                // The sequencer drops a `v_nop` between `v_cmpx` and a
                // permlane, so a copy of the permlane's source goes there.
                let (name, args) = match i.op.is(Flag::Permlane) {
                    true => ("v_mov_b32", vec![i.args[1].arg.clone(); 2]),
                    false => ("v_nop", Vec::new()),
                };
                let filler = new(f, k, name, args, "hazard");
                if let What::Inst(i) = &filler.what {
                    delays.issue(f, k, i, &mut out);
                }
                out.push((k, filler));
            }
            delays.issue(f, k, i, &mut out);
        }
    }
    out
}

/// The later of two instructions comes `apart` or more behind the earlier.
struct Rule {
    from: fn(&Inst) -> bool,
    to: fn(&Inst) -> bool,
    /// Whether the later depends on the earlier, given what the earlier wrote.
    linked: fn(&Func, &Inst, &[Touch]) -> bool,
    apart: u32,
}

/// Counted in VALU ops, `v_nop` aside (RDNA 4 ISA guide 7.2.8, 7.12.1).
const RDNA4: &[Rule] = &[
    Rule {
        from: |i| i.op.is(Flag::Cmpx),
        to: |i| i.op.is(Flag::Permlane),
        linked: |_, _, _| true,
        apart: 1,
    },
    // A WMMA's result forwards to the next one's C, not to its A, B or index.
    Rule {
        from: |i| i.op.unit == Unit::Matrix,
        to: |i| i.op.unit == Unit::Matrix,
        linked: |f, i, made| {
            let inputs = f
                .uses(i)
                .into_iter()
                .filter(|t| t.arg != Some(i.accumulator()));
            inputs.into_iter().any(|t| made.iter().any(|m| m.meets(&t)))
        },
        apart: 1,
    },
];

/// The spacing a table of rules asks for. A state is the instructions passed
/// and how far back each is on the shortest path, spacing included.
struct Rules<'a> {
    f: &'a Func,
    table: &'static [Rule],
}

impl Rules<'_> {
    /// How much further back what came before item `k` must be.
    fn need(&self, k: usize, state: &[(usize, u32)]) -> u32 {
        let Some(i) = self.f.inst(k) else { return 0 };
        let rules = self.table.iter().filter(|r| (r.to)(i));
        let short = rules.flat_map(|r| {
            state.iter().map(move |&(p, back)| {
                let before = self.f.inst(p).expect("an instruction");
                let holds = back < r.apart
                    && (r.from)(before)
                    && (r.linked)(self.f, i, &self.f.defs(before));
                if holds {
                    r.apart - back
                } else {
                    0
                }
            })
        });
        short.max().unwrap_or(0)
    }

    /// How far an instruction moves those before it back.
    fn moves(&self, i: &Inst) -> u32 {
        u32::from(vector(i) && !i.op.is(Flag::Nop))
    }
}

fn vector(i: &Inst) -> bool {
    matches!(i.op.unit, Unit::Valu | Unit::Matrix)
}

impl Flow for Rules<'_> {
    type State = Vec<(usize, u32)>;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Self::State {
        Vec::new()
    }

    fn join(&self, into: &mut Self::State, from: &Self::State, _: bool) -> bool {
        let mut changed = false;
        for &(p, back) in from {
            match into.iter_mut().find(|x| x.0 == p) {
                Some(x) if x.1 <= back => continue,
                Some(x) => x.1 = back,
                None => into.push((p, back)),
            }
            changed = true;
        }
        changed
    }

    fn step(&self, k: usize, state: &mut Self::State) {
        let Some(i) = self.f.inst(k) else { return };
        let moved = self.need(k, state) + self.moves(i);
        let reach = |i: &Inst| {
            let rules = self.table.iter().filter(|r| (r.from)(i));
            rules.map(|r| r.apart).max().unwrap_or(0)
        };
        state.retain_mut(|(p, back)| {
            *back += moved;
            *p != k && *back < reach(self.f.inst(*p).expect("an instruction"))
        });
        if reach(i) > 0 {
            state.push((k, 0));
        }
    }
}
/// VCC in a mask of cells.
const VCC_BITS: u128 = 3 << VCC;

/// RDNA 4's SGPRs. Once a VALU op has read a pair of them, a later write of the
/// pair is not seen by the next read: `s_wait_alu` waits for it. As masks of
/// the scalar cells below M0.
#[derive(Clone, Copy, Default, PartialEq)]
struct Pending {
    /// Pairs a VALU op has read.
    read: u128,
    /// Written by an SALU op and not waited for.
    salu: u128,
    /// Written by a VALU op and not waited for.
    valu: u128,
}

struct Sgprs<'a> {
    f: &'a Func,
}

impl Sgprs<'_> {
    /// The fields to wait with before item `k`.
    fn need(&self, k: usize, state: &Pending) -> Vec<&'static str> {
        let Some((i, valu)) = self.alu(k) else {
            return Vec::new();
        };
        let read = mask(&self.f.uses(i));
        let by_valu = if valu { state.valu & read } else { 0 };
        let waits = [
            (by_valu & !VCC_BITS, "depctr_va_sdst"),
            (state.salu & read, "depctr_sa_sdst"),
            (by_valu & VCC_BITS, "depctr_va_vcc"),
        ];
        waits.iter().filter(|w| w.0 != 0).map(|w| w.1).collect()
    }

    /// The instruction at `k` and whether it is a VALU op, if it is an ALU op.
    /// (By LLVM, SMEM and buffer ops wait for every write too. No hardware test
    /// has confirmed it.)
    fn alu(&self, k: usize) -> Option<(&Inst, bool)> {
        let i = self.f.inst(k)?;
        match i.op.unit {
            Unit::Valu | Unit::Matrix => Some((i, true)),
            Unit::Salu => Some((i, false)),
            _ => None,
        }
    }
}

fn mask(touches: &[Touch]) -> u128 {
    let cells = touches.iter().flat_map(|t| t.cells.clone());
    cells.filter(|&c| c < M0 - 1).fold(0, |m, c| m | 1 << c)
}

impl Flow for Sgprs<'_> {
    type State = Pending;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Pending {
        Pending::default()
    }

    fn join(&self, into: &mut Pending, from: &Pending, _: bool) -> bool {
        let old = *into;
        into.read |= from.read;
        into.salu |= from.salu;
        into.valu |= from.valu;
        *into != old
    }

    fn step(&self, k: usize, state: &mut Pending) {
        let Some((i, valu)) = self.alu(k) else { return };
        for wait in self.need(k, state) {
            match wait {
                "depctr_va_sdst" => state.valu &= VCC_BITS,
                "depctr_va_vcc" => state.valu &= !VCC_BITS,
                _ => state.salu = 0,
            }
        }
        let read = mask(&self.f.uses(i));
        if valu {
            let low = (read | (read >> 1)) & (u128::MAX / 3);
            state.read |= low | (low << 1);
        } else {
            // An SALU read waits for the VALU's writes, VCC's or the others'.
            for part in [VCC_BITS, !VCC_BITS] {
                if state.read & read & part != 0 {
                    state.valu &= !part;
                }
            }
        }
        let written = mask(&self.f.defs(i)) & state.read;
        let (own, other) = match valu {
            true => (&mut state.valu, &mut state.salu),
            false => (&mut state.salu, &mut state.valu),
        };
        *own |= written;
        *other &= !(written & VCC_BITS);
    }
}

/// How many VALU ops ago, and transcendental ops ago, each register was made,
/// for `s_delay_alu`.
struct Delays {
    /// The VALU ops and the transcendental ops issued.
    count: [u32; 2],
    /// Per cell, `count` when a VALU op, or a transcendental, made it.
    made: Vec<[u32; 2]>,
}

/// How far back each kind of a hint reaches, and the code of its first.
const REACH: [(u32, i64, &str); 2] = [(4, 1, "VALU_DEP"), (3, 5, "TRANS32_DEP")];

impl Delays {
    fn new() -> Delays {
        Delays {
            count: [4; 2],
            made: vec![[0; 2]; 512],
        }
    }

    /// Everything made so far is ready.
    fn forget(&mut self) {
        self.count = self.count.map(|n| n + 4);
    }

    /// Issues `i`, the hint it needs put before it.
    fn issue(&mut self, f: &Func, k: usize, i: &Inst, out: &mut Vec<(usize, Item)>) {
        if i.op.is(Flag::Wait) {
            self.forget();
        }
        if vector(i) {
            // What the op implies is VCC, or EXEC, which no hint is for.
            let mut read = f.uses(i);
            read.retain(|t| t.arg.is_some() || t.cells.start == VCC);
            let (mut value, mut text) = (0, Vec::new());
            for (kind, (reach, code, name)) in REACH.into_iter().enumerate() {
                let cells = read.iter().flat_map(|t| t.cells.clone());
                let back = cells.map(|c| self.count[kind] + 1 - self.made[c as usize][kind]);
                if let Some(back) = back.min().filter(|&n| n <= reach) {
                    value |= (code + i64::from(back) - 1) << (7 * text.len());
                    text.push(format!("instid{}({name}_{back})", text.len()));
                }
            }
            if value != 0 {
                let args = vec![Arg::Int(value)];
                out.push((k, new(f, k, "s_delay_alu", args, &text.join(" | "))));
            }
            self.count[0] += 1;
            self.count[1] += u32::from(i.op.is(Flag::Trans));
        }
        for c in f.defs(i).into_iter().flat_map(|t| t.cells) {
            let trans = i.op.is(Flag::Trans);
            self.made[c as usize] = match i.op.unit {
                Unit::Valu if trans => [0, self.count[1]],
                Unit::Valu => [self.count[0], 0],
                _ => [0; 2],
            };
        }
    }
}

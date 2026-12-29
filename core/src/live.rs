//! Which registers hold a value that is still read, and which hold one at all.
//!
//! Lanes are off in a lane region, so a vector register has one life per depth
//! of regions: a set is kept for the lanes on at depth `d` and off deeper.

use std::ops::Range;

use crate::flow::{Bits, Flow, Way};
use crate::ir::{Arg, Cell, Claim, File, Func, Inst, Touch, What, VIRTUAL};
use crate::table::Flag;

/// What an item does to the registers.
#[derive(Clone, Default)]
pub struct Effect {
    /// What it reads.
    pub reads: Vec<Range<Cell>>,
    /// What it writes, in a lane or in all.
    pub writes: Vec<Range<Cell>>,
    /// Those of its writes that have a dword per lane.
    vector: Vec<Range<Cell>>,
    /// What it leaves nothing of in the lanes that are on.
    ends: Vec<Range<Cell>>,
    /// The same in every lane: scalars.
    ends_all: Vec<Range<Cell>>,
    /// It reads lanes that are off, too.
    crosses: bool,
    /// Without it if nothing reads what it writes.
    droppable: bool,
}

/// The effect of each item.
pub fn effects(f: &Func) -> Vec<Effect> {
    let of = |k: usize| match &f.items[k].what {
        What::Inst(i) => effect(f, i),
        What::Claim(claim, regs) => {
            let regs = regs.iter().map(|&r| f.cells(r)).collect();
            match claim {
                Claim::Undefined => Effect {
                    ends_all: regs,
                    ..Effect::default()
                },
                _ => Effect {
                    reads: regs,
                    ..Effect::default()
                },
            }
        }
        _ => Effect::default(),
    };
    (0..f.items.len()).map(of).collect()
}

fn effect(f: &Func, i: &Inst) -> Effect {
    let cells = |t: Touch| t.cells;
    let defs = f.defs(i);
    let (scalar, vector): (Vec<Touch>, Vec<Touch>) =
        defs.iter().cloned().partition(|t| !per_lane(f, i, t));
    let vector: Vec<Range<Cell>> = vector.into_iter().map(cells).collect();
    let whole = !i.raw && !i.op.is(Flag::Partial);
    Effect {
        reads: f.uses(i).into_iter().map(cells).collect(),
        writes: defs.into_iter().map(cells).collect(),
        ends: if whole { vector.clone() } else { Vec::new() },
        vector,
        ends_all: scalar.into_iter().map(cells).collect(),
        crosses: i.op.is(Flag::CrossLane),
        droppable: i.droppable,
    }
}

/// Whether a register `i` touches has a dword per lane.
pub fn per_lane(f: &Func, i: &Inst, t: &Touch) -> bool {
    match t.arg.map(|a| &i.args[a].arg) {
        Some(Arg::Reg(r)) => f.values[r.val as usize].file != File::S,
        _ => t.cells.start >= File::V.base(),
    }
}

/// Liveness. A state has one set for each depth of regions.
pub struct Live<'a> {
    f: &'a Func,
    effects: &'a [Effect],
    depths: Vec<u32>,
    /// What is live where the kernel ends.
    end: Bits,
}

impl<'a> Live<'a> {
    /// Liveness with nothing read past the end, or `all` of it.
    pub fn new(f: &'a Func, effects: &'a [Effect], all: bool) -> Live<'a> {
        let mut end = Bits::new(f.ncells());
        if all {
            end.add(0..f.ncells() as u32);
        }
        Live {
            f,
            effects,
            depths: f.depths(),
            end,
        }
    }

    /// Whether any lane reads one of `cells` later.
    pub fn any(&self, state: &[Bits], cells: &[Range<Cell>]) -> bool {
        cells
            .iter()
            .any(|c| state.iter().any(|ring| ring.any(c.clone())))
    }

    /// Whether item `k` is the Builder's own and does nothing.
    pub fn drops(&self, k: usize, state: &[Bits]) -> bool {
        let e = &self.effects[k];
        e.droppable && !self.any(state, &e.writes)
    }

    /// The vector registers item `k` writes that no lane it writes reads later.
    pub fn dead(&self, k: usize, state: &[Bits]) -> Vec<Cell> {
        let ring = &state[self.depths[k] as usize];
        let written = self.effects[k].vector.iter().flat_map(|c| c.clone());
        written.filter(|&c| !ring.has(c)).collect()
    }
}

impl Flow for Live<'_> {
    type State = Vec<Bits>;
    const WAY: Way = Way::Backward;

    fn boundary(&self) -> Vec<Bits> {
        let deepest = self.depths.iter().max().copied().unwrap_or(0);
        vec![self.end.clone(); deepest as usize + 2]
    }

    fn join(&self, into: &mut Vec<Bits>, from: &Vec<Bits>, _: bool) -> bool {
        let rings = into.iter_mut().zip(from);
        rings.fold(false, |changed, (a, b)| a.or(b) | changed)
    }

    fn step(&self, k: usize, state: &mut Vec<Bits>) {
        let d = self.depths[k] as usize;
        match self.f.items[k].what {
            // Before the restore, the lanes that end up on are on or off here.
            What::Leave => state[d] = state[d - 1].clone(),
            What::Enter => {
                let inner = std::mem::take(&mut state[d + 1]);
                state[d].or(&inner);
                state[d + 1] = Bits::new(self.f.ncells());
            }
            _ if self.drops(k, state) => {}
            _ => {
                let e = &self.effects[k];
                for ring in state.iter_mut() {
                    e.ends_all.iter().for_each(|c| ring.cut(c.clone()));
                }
                e.ends.iter().for_each(|c| state[d].cut(c.clone()));
                let first = if e.crosses { 0 } else { d };
                for ring in &mut state[first..=d] {
                    e.reads.iter().for_each(|c| ring.add(c.clone()));
                }
            }
        }
    }
}

/// The registers written on some path to a point, or on every one.
pub struct Written<'a> {
    /// The kernel.
    pub f: &'a Func,
    /// What each item does.
    pub effects: &'a [Effect],
    /// On every path, not only on some.
    pub always: bool,
}

impl Flow for Written<'_> {
    type State = Bits;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Bits {
        let mut filled = Bits::new(self.f.ncells());
        filled.add(0..VIRTUAL);
        let pinned = self.f.values.iter().filter(|v| v.pin.is_some());
        pinned.for_each(|v| filled.add(v.cell..v.cell + v.n));
        filled
    }

    fn join(&self, into: &mut Bits, from: &Bits, _: bool) -> bool {
        if self.always {
            into.and(from)
        } else {
            into.or(from)
        }
    }

    fn step(&self, k: usize, state: &mut Bits) {
        self.effects[k]
            .writes
            .iter()
            .for_each(|c| state.add(c.clone()));
    }
}

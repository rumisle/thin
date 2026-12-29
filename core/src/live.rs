//! Which registers hold a value that is still read, and which hold one at all.
//!
//! Lanes are off in a lane region, so a vector register has one life per depth
//! of regions: a set is kept for the lanes on at depth `d` and off deeper.

use crate::flow::{Bits, Flow, Way};
use crate::ir::{Cell, Cells, Claim, File, Func, What, VIRTUAL};
use crate::table::Flag;

/// The cells that have a dword for each lane.
pub fn vectors(f: &Func) -> Bits {
    let mut all = Bits::new(f.ncells());
    all.add(File::V.base()..VIRTUAL);
    let vectors = f.values.iter().filter(|v| v.file != File::S);
    vectors.for_each(|v| all.add(v.cell..v.cell + v.n));
    all
}

/// What an item does to the registers.
#[derive(Clone, Default)]
pub struct Effect {
    /// What it reads.
    pub reads: Vec<Cells>,
    /// What it writes, in a lane or in all.
    pub writes: Vec<Cells>,
    /// What it says holds nothing of use.
    clears: Vec<Cells>,
    /// It leaves nothing of what it writes over, in the lanes that are on.
    whole: bool,
    /// It reads lanes that are off, too.
    crosses: bool,
    /// Without it if nothing reads what it writes.
    droppable: bool,
}

/// The effect of each item.
pub fn effects(f: &Func) -> Vec<Effect> {
    let none = Effect::default;
    let of = |what: &What| match what {
        What::Inst(i) => Effect {
            reads: f.uses(i).map(|t| t.cells).collect(),
            writes: f.defs(i).map(|t| t.cells).collect(),
            clears: Vec::new(),
            whole: !i.raw && !i.op.is(Flag::Partial),
            crosses: i.op.is(Flag::CrossLane),
            droppable: i.droppable,
        },
        What::Claim(claim, regs) => {
            let regs = regs.iter().map(|&r| f.cells(r)).collect();
            match claim {
                Claim::Undefined => Effect {
                    clears: regs,
                    ..none()
                },
                _ => Effect {
                    reads: regs,
                    ..none()
                },
            }
        }
        _ => none(),
    };
    f.items.iter().map(|i| of(&i.what)).collect()
}

/// Liveness. A state has one set for each depth of regions.
pub struct Live<'a> {
    f: &'a Func,
    effects: &'a [Effect],
    vectors: Bits,
    depths: Vec<u32>,
    /// What is live where the kernel ends.
    end: Bits,
}

impl<'a> Live<'a> {
    /// Liveness with nothing read past the end, or `all` of it.
    pub fn new(f: &'a Func, effects: &'a [Effect], all: bool) -> Live<'a> {
        let mut end = Bits::new(f.ncells());
        end.add(0..if all { f.ncells() as u32 } else { 0 });
        let (vectors, depths) = (vectors(f), f.depths());
        Live {
            f,
            effects,
            vectors,
            depths,
            end,
        }
    }

    /// Whether item `k` is the Builder's own and does nothing.
    pub fn drops(&self, k: usize, state: &[Bits]) -> bool {
        let e = &self.effects[k];
        let read = |c: &Cells| state.iter().any(|ring| ring.any(c.clone()));
        e.droppable && !e.writes.iter().any(read)
    }

    /// The vector registers item `k` writes that no lane it writes reads later.
    pub fn dead(&self, k: usize, state: &[Bits]) -> Vec<Cell> {
        let ring = &state[self.depths[k] as usize];
        let written = self.effects[k].writes.iter().cloned().flatten();
        written
            .filter(|&c| self.vectors.has(c) && !ring.has(c))
            .collect()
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
                let inner = std::mem::replace(&mut state[d + 1], Bits::new(self.f.ncells()));
                state[d].or(&inner);
            }
            _ if self.drops(k, state) => {}
            _ => {
                let e = &self.effects[k];
                let (vectors, scalars): (Vec<_>, _) = e
                    .writes
                    .iter()
                    .partition(|c| self.vectors.any((*c).clone()));
                for ring in state.iter_mut() {
                    scalars
                        .iter()
                        .copied()
                        .chain(&e.clears)
                        .for_each(|c| ring.cut(c.clone()));
                }
                vectors
                    .iter()
                    .filter(|_| e.whole)
                    .for_each(|c| state[d].cut((*c).clone()));
                for ring in &mut state[if e.crosses { 0 } else { d }..=d] {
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

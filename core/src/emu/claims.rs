//! What the author claims of registers, checked where a wave gets there.

use std::collections::hash_map::{Entry, HashMap};

use super::wave::{self, Place, Wave};
use crate::ir::{Cell, Cells, Claim};

/// A claim on registers.
#[derive(Clone, Debug)]
pub struct Claimed {
    /// Its place in the listing.
    pub item: u32,
    claim: Claim,
    cells: Vec<(Cell, Place)>,
}

/// A claim that is false.
#[derive(Clone, Debug, PartialEq)]
pub struct False {
    /// The claim's place in the listing.
    pub item: u32,
    /// The register, the lane, and what it holds there.
    pub cell: Cell,
    /// (See there.)
    pub lane: u32,
    /// (See there.)
    pub value: u32,
    /// Another wave of the workgroup, and what it held.
    pub other: Option<[u32; 2]>,
}

/// A register's value by lane, and the lanes that are on.
type Row<const W: usize> = ([u32; W], u64);

/// What waves of a workgroup said their registers hold, where it is claimed to be the same in all.
#[derive(Debug, Default)]
pub struct Said<const W: usize> {
    /// By claim, barriers passed and time since then: who said it first, and what.
    first: HashMap<[u32; 3], (u32, Vec<Row<W>>)>,
    /// By claim, barriers passed and wave: how often.
    times: HashMap<[u32; 3], u32>,
}

impl<const W: usize> Said<W> {
    /// Forgets it all.
    pub fn clear(&mut self) {
        self.first.clear();
        self.times.clear();
    }
}

impl Claimed {
    /// The claim of item `item` about `cells`; the AGPRs start at row `agprs`.
    pub fn new(item: u32, claim: &Claim, cells: &[Cells], agprs: usize) -> Claimed {
        let cells = cells.iter().cloned().flatten();
        Claimed {
            item,
            claim: claim.clone(),
            cells: cells.map(|cell| (cell, wave::place(cell, agprs))).collect(),
        }
    }

    /// Whether it is true of `wave`, the `me`th of its workgroup, which passed so many barriers.
    pub fn check<const W: usize>(
        &self,
        wave: &Wave<W>,
        [me, passed]: [u32; 2],
        said: &mut Said<W>,
    ) -> Result<(), False> {
        let held = self.cells.iter().map(|(_, place)| match place {
            Place::Scalar(cell) => ([wave.scalars[*cell as usize]; W], Wave::<W>::ALL),
            Place::Row(row) => (wave.vectors[*row as usize], wave.exec()),
            _ => ([0; W], 0),
        });
        let held: Vec<Row<W>> = held.collect();
        let wrong = |k: usize, lane: usize, other| False {
            item: self.item,
            cell: self.cells[k].0,
            lane: lane as u32,
            value: held[k].0[lane],
            other,
        };
        match self.claim {
            Claim::Assume(lo, hi) => {
                for (k, (row, on)) in held.iter().enumerate() {
                    let past = |l: &usize| on >> l & 1 == 1 && !(lo..=hi).contains(&row[*l].into());
                    if let Some(lane) = (0..W).find(past) {
                        return Err(wrong(k, lane, None));
                    }
                }
            }
            Claim::Uniform => {
                let times = said.times.entry([self.item, passed, me]).or_default();
                *times += 1;
                match said.first.entry([self.item, passed, *times]) {
                    Entry::Vacant(new) => {
                        new.insert((me, held));
                    }
                    Entry::Occupied(first) => {
                        let (who, theirs) = first.get();
                        for (k, ((a, on), (b, there))) in held.iter().zip(theirs).enumerate() {
                            let differs = |l: &usize| (on & there) >> l & 1 == 1 && a[*l] != b[*l];
                            if let Some(lane) = (0..W).find(differs) {
                                return Err(wrong(k, lane, Some([*who, b[lane]])));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

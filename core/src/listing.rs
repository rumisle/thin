//! What stands where in a kernel's code: the instruction at an address, the line it is from, what
//! its author calls its registers, and what the author claims there.

use std::collections::BTreeMap;

use crate::decode::Decoded;
use crate::foreign;
use crate::ir::{Arg, Cells, Claim, Func, Inst, What};
use crate::lds::Epochs;
use crate::print;
use crate::table::Target;

/// A placed kernel, and at which byte of its code each item is.
#[derive(Clone, Debug)]
pub struct Listing {
    /// The kernel. The line of an item we did not compile is its address.
    pub f: Func,
    /// Each item's address, never less than the one before.
    pub at: Vec<u32>,
    /// What each wave does to the LDS between barriers.
    pub epochs: Epochs,
}

/// A claim: its item, what it says, and the registers it is about.
pub type Claimed = (usize, Claim, Vec<Cells>);

impl Listing {
    /// That of code we did not compile.
    pub fn of(target: &'static Target, program: &BTreeMap<usize, Decoded>) -> Listing {
        let f = foreign::stream(target, program, program.keys().copied());
        let at = f.items.iter().map(|i| i.loc).collect();
        let epochs = Epochs::default();
        Listing { f, at, epochs }
    }

    /// The places among the items of the instructions at `address`: two of a pair.
    pub fn insts(&self, address: u32) -> impl Iterator<Item = usize> + '_ {
        let first = self.at.partition_point(|at| *at < address);
        let here = (first..self.at.len()).take_while(move |k| self.at[*k] == address);
        here.filter(|k| self.f.inst(*k).is_some())
    }

    /// The author's claims about what registers hold, by address. The
    /// first of the two lists is of those that a branch to the address goes past.
    pub fn claims(&self) -> BTreeMap<u32, [Vec<Claimed>; 2]> {
        let mut all: BTreeMap<u32, [Vec<Claimed>; 2]> = BTreeMap::new();
        for (k, (at, item)) in self.at.iter().zip(&self.f.items).enumerate() {
            match &item.what {
                What::Claim(claim @ (Claim::Uniform | Claim::Assume(..)), regs) => {
                    let cells = regs.iter().map(|r| self.f.cells(*r)).collect();
                    all.entry(*at).or_default()[1].push((k, claim.clone(), cells));
                }
                What::Label { .. } => {
                    if let Some([past, here]) = all.get_mut(at) {
                        past.append(here);
                    }
                }
                _ => {}
            }
        }
        all
    }

    /// Each instruction: its address, its text, its line, and where it jumps if it is a branch.
    pub fn code(&self) -> Vec<(u32, String, u32, Option<u32>)> {
        let label = |k: usize| match &self.f.items[k].what {
            What::Label { name, .. } => Some((&**name, self.at[k])),
            _ => None,
        };
        let labels: BTreeMap<&str, u32> = (0..self.at.len()).filter_map(label).collect();
        let row = |(k, i): (usize, &Inst)| {
            let to = i.args.iter().find_map(|a| match &a.arg {
                Arg::Label(name) => labels.get(&**name).copied(),
                _ => None,
            });
            (self.at[k], print::inst(&self.f, i), i.loc, to)
        };
        self.f.insts().map(row).collect()
    }

    /// The instruction at `address` and those around it, as text by address.
    pub fn around(&self, address: u32) -> Vec<(u32, String)> {
        let mut lines: Vec<(u32, String)> = Vec::new();
        let near = self.at.partition_point(|at| *at < address);
        // (Labels and claims stand between them.)
        for k in near.saturating_sub(12)..(near + 12).min(self.at.len()) {
            let Some(i) = self.f.inst(k) else { continue };
            let text = print::inst(&self.f, i);
            match lines.last_mut() {
                Some((at, line)) if *at == self.at[k] => *line += &format!(" :: {text}"),
                _ => lines.push((self.at[k], text)),
            }
        }
        let here = lines.partition_point(|l| l.0 < address);
        let from = here.saturating_sub(3);
        lines.into_iter().skip(from).take(here - from + 2).collect()
    }
}

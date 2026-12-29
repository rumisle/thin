//! What a run found, for who wrote the kernel: at which line or instruction, which wave and lane,
//! and what its address was made of.

use std::collections::hash_map::{Entry, HashMap};

use super::access::Space;
use super::crowd::Clash;
use super::memory::Memory;
use super::order::{cells, Kind};
use super::program::{Do, Program};
use super::run::{Launch, Outcome, Stopped};
use super::{Awaited, Fault};
use crate::diag::{Diag, Kind as Class};
use crate::foreign;
use crate::ir::{Cell, Claim, Func, Inst, What};
use crate::listing::Listing;
use crate::table::{By, Role, Unit};

/// A launch, for its author.
pub struct Shown<'a> {
    /// What stands where in the kernel's code, and where that is in memory.
    pub listing: &'a Listing,
    /// (See there.)
    pub base: u64,
    /// Its first step.
    pub first: u32,
    /// How many launches of its rank came before.
    pub number: u64,
}

/// What a report needs beside what the machine says.
pub struct Seen<'a, const W: usize> {
    /// The launches.
    pub launches: &'a [Launch<'a>],
    /// The same for their authors.
    pub shown: Vec<Shown<'a>>,
    /// Their code as it ran.
    pub program: &'a Program<W>,
    /// The arrays.
    pub memory: &'a Memory<'a>,
}

/// A finding, and of which launch each of its places is.
#[derive(Debug)]
pub struct Found {
    /// The finding.
    pub diag: Diag,
    /// The launches, by label.
    pub of: Vec<usize>,
}

/// A wave: a step of its launch, its workgroup, and its place there if it is known.
type Who = (u32, u32, Option<u32>);

impl<const W: usize> Seen<'_, W> {
    /// One finding for each cause, of the first workgroup it stopped.
    pub fn report(&self, outcome: &Outcome) -> Vec<Found> {
        let mut found: Vec<(&Stopped, u32)> = Vec::new();
        let mut known = HashMap::new();
        for s in &outcome.stopped {
            let cause = match &s.why {
                Fault::Unmapped { address, .. } => [0, self.near(s.step, *address).0 as u32],
                Fault::InFlight(load) => [1, *load],
                Fault::Race(race) => [2, race.other[0]],
                Fault::Unsignalled => [3, 0],
                Fault::Stuck(_) => [4, 0],
                Fault::Unknown(_) => [5, 0],
                Fault::False(claim) => [7, claim.item],
                Fault::Fixed { address, .. } => {
                    [6, self.memory.below(*address).unwrap_or(0) as u32]
                }
            };
            match known.entry((s.step, cause)) {
                Entry::Vacant(new) => {
                    new.insert(found.len());
                    found.push((s, 0));
                }
                Entry::Occupied(k) => found[*k.get()].1 += 1,
            }
        }
        let stopped = found.into_iter().map(|(s, more)| {
            let diag = self.stopped(s);
            let diag = match more {
                0 => diag,
                1 => diag.note("the same in 1 more workgroup"),
                _ => diag.note(format!("the same in {more} more workgroups")),
            };
            let steps = match &s.why {
                Fault::Race(race) => vec![s.step, race.other[0]],
                Fault::Stuck(all) => all.iter().map(|w| w.step).collect(),
                _ => vec![s.step; diag.labels.len()],
            };
            (diag, steps)
        });
        let clashes = outcome.clashes.iter();
        let clashes = clashes.map(|c| (self.clash(c), vec![c.steps[1], c.steps[0]]));
        let of = |steps: Vec<u32>| steps.iter().map(|k| self.launch(*k)).collect();
        let found = stopped.chain(clashes);
        found
            .map(|(diag, steps)| Found {
                diag,
                of: of(steps),
            })
            .collect()
    }

    /// The launch that a step is of.
    fn launch(&self, step: u32) -> usize {
        self.shown.partition_point(|l| l.first <= step) - 1
    }

    fn shown(&self, step: u32) -> &Shown<'_> {
        &self.shown[self.launch(step)]
    }

    fn stopped(&self, s: &Stopped) -> Diag {
        let op = self.op(s.step);
        let who = |lane| self.who(lane, (s.step, s.group, Some(s.wave)));
        match &s.why {
            Fault::Unmapped { lane, address } => {
                let (_, over, place, help) = self.near(s.step, *address);
                let does = self.does(s.step);
                let what = format!("`{op}` {does} {over}");
                let bytes = self.program.kinds[s.step as usize].bytes;
                let diag = Diag::new(Class::Run, "out-of-bounds", self.loc(s.step), what)
                    .here(format!("{place}: {bytes} bytes"))
                    .note(format!("{}{}", who(Some(*lane)), self.made(s)));
                help.into_iter().fold(diag, Diag::help)
            }
            Fault::Fixed { lane, address } => {
                let k = self.memory.below(*address);
                let b = &self.memory.buffers[k.expect("it is in one")];
                let what = format!("`{op}` writes {}, which nobody may", b.name);
                Diag::new(Class::Run, "read-only", self.loc(s.step), what)
                    .here(format!("{} + {}", b.name, address - b.base))
                    .note(format!("{}{}", who(Some(*lane)), self.made(s)))
                    .help("pass a copy of the array, if the kernel is to write it")
            }
            Fault::InFlight(load) => {
                let [uses, writes] = &self.program.uses[s.step as usize];
                let loads = &self.program.uses[*load as usize][1];
                let both = std::array::from_fn(|n| (uses[n] | writes[n]) & loads[n]);
                let mut both = cells(&both);
                let first = both.next().unwrap_or(0);
                let n = (1..).zip(both).take_while(|(n, c)| *c == first + n).count();
                let [here, load] = [s.step, *load].map(|k| self.item(k));
                let last = first + n as Cell + 1;
                let diag =
                    foreign::in_flight(&self.shown(s.step).listing.f, here, load, &(first..last));
                diag.note(who(None))
            }
            Fault::Race(race) => {
                let [step, group, wave] = race.other;
                let what = Meeting {
                    steps: [step, s.step],
                    who: [(step, group, Some(wave)), (s.step, s.group, Some(s.wave))],
                    place: self.place(race.place.0, race.place.1),
                    lds: race.place.0 == 0,
                    stale: race.stale,
                };
                self.race(&what)
                    .note(format!("{}{}", who(Some(race.lane)), self.made(s)))
            }
            Fault::Unsignalled => {
                let what = format!("`{op}` waits for a barrier that this wave did not signal");
                Diag::new(Class::Run, "deadlock", self.loc(s.step), what).note(who(None))
            }
            Fault::Stuck(all) => {
                let what = "no wave gets any further";
                let mut diag = Diag::new(Class::Run, "deadlock", self.loc(s.step), what);
                for (n, w) in all.iter().enumerate() {
                    let first = self.who(None, (w.step, w.first[0], Some(w.first[1])));
                    let waves = match w.waves {
                        1 => format!("{first} waits here"),
                        n => format!("{n} waves wait here, the first {first}"),
                    };
                    let text = match w.what {
                        Awaited::Barrier => {
                            ", until the others of its workgroup signal the barrier"
                        }
                        Awaited::Memory => ", going round its loop until memory changes",
                        Awaited::Unknown => {
                            ", going round a loop, and memory has not changed for long"
                        }
                    };
                    let text = waves + text;
                    diag = match n {
                        0 => diag.here(text),
                        _ => diag.label(self.loc(w.step), text),
                    };
                }
                diag
            }
            Fault::False(claim) => {
                let f = &self.shown(s.step).listing.f;
                let item = &f.items[claim.item as usize];
                let name = f.name(claim.item as usize, &(claim.cell..claim.cell + 1));
                let what = match (&item.what, claim.other) {
                    (_, Some([wave, value])) => {
                        let mine = claim.value;
                        format!("`{name}` is {mine} here and {value} in wave {wave}, and is claimed to be the same")
                    }
                    (What::Claim(Claim::Assume(lo, hi), _), _) => {
                        format!(
                            "`{name}` is {}, and is claimed to be in {lo} .. {hi}",
                            claim.value
                        )
                    }
                    _ => "a claim is false".into(),
                };
                let diag = Diag::new(Class::Run, "false-claim", item.loc, what);
                diag.here(item.text.clone()).note(who(Some(claim.lane)))
            }
            Fault::Unknown(why) => {
                let what = match op {
                    "" => "the code goes on where there is no instruction".into(),
                    op => format!("the emulator does not know `{op}`: {why}"),
                };
                Diag::new(Class::Run, "not-modelled", self.loc(s.step), what).note(who(None))
            }
        }
    }

    fn clash(&self, c: &Clash) -> Diag {
        let more = c.bytes - 1;
        let place = self.place(c.array as u32 + 1, c.offset);
        let meeting = Meeting {
            steps: c.steps,
            who: c.groups.map(|g| (c.steps[0], g, None)),
            place: place.clone(),
            lds: false,
            stale: false,
        };
        let diag = self.race(&meeting);
        match more {
            0 => diag,
            _ => diag.note(format!("{} bytes in all, the first at {place}", c.bytes)),
        }
    }

    fn race(&self, m: &Meeting) -> Diag {
        let kind = |k: u32| self.program.kinds[k as usize];
        let does = m.steps.map(|k| match kind(k) {
            Kind { store: true, .. } => "writes",
            _ => "reads",
        });
        let [a, b] = m.who.map(|(step, group, wave)| {
            let group = self.group(step, group);
            match wave {
                Some(wave) => format!("wave {wave} of workgroup {group}"),
                None => format!("workgroup {group}"),
            }
        });
        let [one, other] = m.who.map(|(step, group, _)| (self.launch(step), group));
        let group = one == other;
        let Meeting { place, .. } = m;
        let (code, what, help) = match (m.stale, m.lds, group) {
            (true, ..) => (
                "stale-read",
                format!("`{}` may read what {place} held before", self.op(m.steps[1])),
                "drop what this wave's cache holds after it learns of the write, and before it reads",
            ),
            (_, lds, true) => (
                if lds { "lds-race" } else { "global-race" },
                format!("nothing orders two waves of a workgroup at {place}"),
                "order them: the first waits for its access to land, then both pass a barrier",
            ),
            _ => (
                "global-race",
                format!("nothing orders two workgroups at {place}"),
                "a barrier does not reach another workgroup: give each its own bytes, or let one \
                 tell the other by an atomic that is released and acquired",
            ),
        };
        Diag::new(Class::Run, code, self.loc(m.steps[1]), what)
            .here(format!("{b} {} it here", does[1]))
            .label(self.loc(m.steps[0]), format!("{a} {} it here", does[0]))
            .help(help)
    }

    /// The buffer an address that is in none is nearest to, what is wrong with it there, where it
    /// is, and what may have made it.
    fn near(&self, step: u32, address: u64) -> (usize, String, String, Option<&'static str>) {
        let space = match &self.program.steps[step as usize] {
            Do::Access(access, _) => access.space,
            _ => Space::Global,
        };
        if space != Space::Global {
            let what = match space {
                Space::Lds => format!(
                    "the LDS, which has {} bytes",
                    self.launches[self.launch(step)].lds
                ),
                _ => "its scratch".into(),
            };
            return (
                0,
                format!("past the end of {what}"),
                format!("byte {address}"),
                None,
            );
        }
        const CLOSE: u64 = 1 << 31;
        let all = &self.memory.buffers;
        let after = all.partition_point(|b| b.base <= address);
        if let Some(k) = after.checked_sub(1) {
            let (b, offset) = (&all[k], address - all[k].base);
            if offset < b.len + CLOSE {
                let what = format!("past the end of {}, which has {} bytes", b.name, b.len);
                return (k, what, format!("{} + {offset}", b.name), None);
            }
        }
        if let Some(b) = all.get(after).filter(|b| b.base - address < CLOSE) {
            let what = format!("before the start of {}", b.name);
            let place = format!("{} - {}", b.name, b.base - address);
            return (after, what, place, None);
        }
        let place = format!("{address:#x}");
        for (off, said) in [(1 << 32, "below"), (u64::MAX << 32, "above")] {
            let right = address.wrapping_add(off);
            let Some(k) = self.memory.below(right) else {
                continue;
            };
            if right - all[k].base < all[k].len {
                let what = format!("4 GiB {said} {}", self.address(right));
                let help = "its address was made in 32 bits: the high dword needs the carry";
                return (k, what, place, Some(help));
            }
        }
        (all.len(), "where no array is".into(), place, None)
    }

    /// Which wave it is, and which lane.
    fn who(&self, lane: Option<u32>, (step, group, wave): Who) -> String {
        let lane = lane.map_or(String::new(), |l| format!("lane {l} of "));
        let wave = wave.map_or(String::new(), |w| format!("wave {w}, "));
        format!("{lane}{wave}workgroup {}", self.group(step, group))
    }

    /// What the registers that made its address held.
    fn made(&self, s: &Stopped) -> String {
        let Some(i) = self.inst(s.step) else {
            return String::new();
        };
        let mut out = String::new();
        for (first, n) in addressed(&self.shown(s.step).listing.f, i) {
            let at = s.holds.iter().position(|h| h.0 == first);
            let Some(held) = at.and_then(|k| s.holds.get(k..k + n as usize)) else {
                continue;
            };
            // (A buffer's descriptor starts with its address, of 48 bits.)
            let held = held.iter().take(2).rev();
            let value = held.fold(0, |v, h| v << 32 | u64::from(h.1));
            let value = if n == 4 {
                value & 0xFFFF_FFFF_FFFF
            } else {
                value
            };
            let name = self
                .shown(s.step)
                .listing
                .f
                .name(self.item(s.step), &(first..first + n));
            let value = match n {
                1 => value.to_string(),
                _ => self.address(value),
            };
            // (That a pointer is the array it was given says nothing.)
            if value != format!("`{name}`") {
                out += if out.is_empty() { ": " } else { ", " };
                out += &format!("`{name}` is {value}");
            }
        }
        out
    }

    /// An address, by the array it is in.
    fn address(&self, address: u64) -> String {
        let k = self.memory.below(address);
        let b = k.map(|k| &self.memory.buffers[k]);
        match b.filter(|b| address - b.base <= b.len) {
            Some(b) if address == b.base => b.name.clone(),
            Some(b) => format!("{} + {}", b.name, address - b.base),
            None => format!("{address:#x}"),
        }
    }

    /// A byte of a memory, as in [`super::order::Place`].
    fn place(&self, memory: u32, byte: u64) -> String {
        match (memory as usize).checked_sub(1) {
            None => format!("byte {byte} of the LDS"),
            Some(k) => format!("{} + {byte}", self.memory.buffers[k].name),
        }
    }

    /// A workgroup's numbers, and whose it is if there are several launches.
    fn group(&self, step: u32, n: u32) -> String {
        let Launch {
            groups: [x, y, _],
            rank,
            ..
        } = &self.launches[self.launch(step)];
        let place = format!("({}, {}, {})", n % x, n / x % y, n / x / y);
        match self.launches.len() {
            1 => place,
            _ => format!(
                "{place} of launch {} of rank {rank}",
                self.shown(step).number
            ),
        }
    }

    fn does(&self, step: u32) -> &'static str {
        match self.program.kinds[step as usize].store {
            true => "writes",
            false => "reads",
        }
    }

    /// The item of the listing that a step is of.
    fn item(&self, step: u32) -> usize {
        let shown = self.shown(step);
        let at = (self.program.at[step as usize] - shown.base) as u32;
        shown.listing.insts(at).next().unwrap_or(usize::MAX)
    }

    fn inst(&self, step: u32) -> Option<&Inst> {
        self.shown(step).listing.f.inst(self.item(step))
    }

    fn op(&self, step: u32) -> &'static str {
        self.inst(step).map_or("", |i| i.op.name)
    }

    fn loc(&self, step: u32) -> u32 {
        let item = self.shown(step).listing.f.items.get(self.item(step));
        item.map_or(0, |i| i.loc)
    }
}

/// Two accesses that nothing orders, the earlier one first.
struct Meeting {
    steps: [u32; 2],
    who: [Who; 2],
    place: String,
    lds: bool,
    stale: bool,
}

/// The registers that make the address of a memory instruction: the first cell and how many.
fn addressed(f: &Func, i: &Inst) -> Vec<(Cell, u32)> {
    let reads = (0..i.args.len()).filter(|k| i.op.slots[*k].role != Role::W);
    let by = |k: &usize| i.op.slots[*k].by;
    let args: Vec<usize> = match reads.clone().find(|k| by(k) != By::Nothing) {
        Some(at) => match by(&at) {
            By::Base(base) => vec![base, at],
            _ => reads.filter(|k| *k >= at).collect(), // a buffer's: its data are before these
        },
        None if i.op.unit == Unit::Smem => reads.collect(),
        None => reads.take(1).collect(),
    };
    let cells = args.into_iter().filter_map(|k| f.cells_of(&i.args[k].arg));
    cells.map(|c| (c.start, c.end - c.start)).collect()
}

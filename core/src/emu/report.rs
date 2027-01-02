//! What a run found, for who wrote the kernel: at which line or instruction, which wave and lane,
//! and what its address was made of.

use std::collections::hash_map::{Entry, HashMap};
use std::mem::discriminant;

use super::access::Space;
use super::claims::Untrue;
use super::crowd::Clash;
use super::memory::{self, Memory};
use super::order::Wrong;
use super::program::{Do, Program};
use super::run::{Outcome, Queued, Stopped};
use super::semantics::Buffer;
use super::waves::cells;
use super::{Awaited, Fault};
use crate::diag::{Diag, Kind as Class};
use crate::foreign;
use crate::ir::{Cell, Func, Inst};
use crate::listing::Listing;
use crate::table::{By, Role, Unit};

/// What a report needs beside what the machine says.
pub struct Seen<'a, const W: usize> {
    /// The launches.
    pub launches: &'a [Queued<'a>],
    /// What stands where in the code of each.
    pub listings: Vec<&'a Listing>,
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
            let with = match &s.why {
                Fault::Unmapped { address, .. } => self.near(s.step, *address).0 as u32,
                Fault::Fixed { address, .. } => self.memory.below(*address).unwrap_or(0) as u32,
                Fault::InFlight(load) => *load,
                Fault::Race(race) => race.other[0],
                Fault::False(claim) => claim.item,
                Fault::Nowhere(address) => *address as u32,
                Fault::Lanes { .. } | Fault::Odd { .. } | Fault::Unsignalled => 0,
                Fault::Stuck(_) | Fault::Unknown(_) => 0,
            };
            match known.entry((s.step, discriminant(&s.why), with)) {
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
        let found = stopped.chain(clashes).map(|(diag, steps)| Found {
            diag,
            of: steps.iter().map(|k| self.launch(*k)).collect(),
        });
        found.collect()
    }

    /// The launch that a step is of: their code is in this order in memory.
    fn launch(&self, step: u32) -> usize {
        let at = self.program.at[step as usize];
        let launches = self.launches;
        launches.partition_point(|l| l.entry.launch.at.image <= at) - 1
    }

    fn listing(&self, step: u32) -> &Listing {
        self.listings[self.launch(step)]
    }

    fn stopped(&self, s: &Stopped) -> Diag {
        let op = self.op(s.step);
        let me = (s.step, s.group, Some(s.wave));
        let who = |lane| self.who(lane, me);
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
            Fault::Odd { lane, address } => {
                let bytes = self.program.kinds[s.step as usize].bytes;
                let what = format!("`{op}` is atomic, and its address no multiple of {bytes}");
                Diag::new(Class::Run, "misaligned", self.loc(s.step), what)
                    .here(self.address(*address))
                    .note(format!("{}{}", who(Some(*lane)), self.made(s)))
            }
            Fault::Nowhere(address) => {
                let image = self.launches[self.launch(s.step)].entry.launch.at.image;
                let code = &self.memory.buffers[self.memory.below(image).expect("it is one")];
                let at = address.wrapping_sub(image);
                let bytes = (at..code.len).step_by(4).take(2);
                let bytes = bytes.map(|at| memory::load(code.words(), at as usize));
                let bytes: Vec<_> = bytes.map(|x| format!("{x:#010x}")).collect();
                let what = match &bytes[..] {
                    [] => "the code goes on outside of its code object".into(),
                    _ => {
                        format!("the code goes on at {at:#x}, where no instruction is that we know")
                    }
                };
                let diag = Diag::new(Class::Run, "not-modelled", self.loc(s.step), what);
                let diag = match &bytes[..] {
                    [] => diag.here(format!("to {address:#x}")),
                    _ => diag.here(format!("there: {}", bytes.join(" "))),
                };
                diag.note(who(None))
            }
            Fault::InFlight(load) => {
                let [kind, old] = [s.step, *load].map(|k| &self.program.kinds[k as usize]);
                let both = std::array::from_fn(|n| (kind.uses[n] | kind.loads[n]) & old.loads[n]);
                let mut both = cells(&both);
                let first = both.next().unwrap_or(0);
                let n = (1..).zip(both).take_while(|(n, c)| *c == first + n).count();
                let [here, load] = [s.step, *load].map(|k| self.item(k));
                let last = first + n as Cell + 1;
                let diag = foreign::in_flight(&self.listing(s.step).f, here, load, &(first..last));
                diag.note(who(None))
            }
            Fault::Race(race) => {
                let [step, group, wave] = race.other;
                let what = Meeting {
                    who: [(step, group, Some(wave)), me],
                    place: self.place(race.place.0, race.place.1),
                    lds: race.place.0 == 0,
                    stale: race.what == Wrong::Stale,
                };
                self.race(&what)
                    .note(format!("{}{}", who(Some(race.lane)), self.made(s)))
            }
            Fault::Lanes {
                place,
                lanes: [a, b],
                values: [x, y],
            } => {
                let place = self.place(place.0, place.1);
                let what = format!("two lanes of `{op}` store different values at {place}");
                let diag = Diag::new(Class::Run, "lane-race", self.loc(s.step), what);
                diag.here(format!("lane {a} stores {x}, lane {b} stores {y}"))
                    .note(format!("{}{}", who(Some(*b)), self.made(s)))
                    .help(
                        "no lane is sure to be the last: give each its own bytes, or let one store",
                    )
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
                let launch = &self.launches[self.launch(s.step)];
                if !launch.whole && launch.entry.launch.groups != [1; 3] {
                    diag = diag.help(
                        "a workgroup may have to wait until another one ends: if all must be there \
                         at once, say so: b.need(\"room\", why)",
                    );
                }
                diag
            }
            Fault::False(claim) => {
                let f = &self.listing(s.step).f;
                let item = &f.items[claim.item as usize];
                let name = f.name(claim.item as usize, &(claim.cell..claim.cell + 1));
                let mine = claim.value;
                let what = match claim.how {
                    Untrue::Other(wave, theirs) => format!(
                        "`{name}` is {mine} here and {theirs} in wave {wave}, and is claimed to be the same"
                    ),
                    Untrue::Past(lo, hi) => {
                        format!("`{name}` is {mine}, and is claimed to be in {lo} .. {hi}")
                    }
                };
                let diag = Diag::new(Class::Run, "false-claim", item.loc, what);
                diag.here(item.text.clone()).note(who(Some(claim.lane)))
            }
            Fault::Unknown(why) => {
                let what = format!("the emulator does not know `{op}`: {why}");
                Diag::new(Class::Run, "not-modelled", self.loc(s.step), what).note(who(None))
            }
        }
    }

    fn clash(&self, c: &Clash) -> Diag {
        let more = c.bytes - 1;
        let place = self.place(c.array as u32 + 1, c.offset);
        let meeting = Meeting {
            who: [0, 1].map(|n| (c.steps[n], c.groups[n], None)),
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
        let [first, then] = m.who;
        let group = (self.launch(first.0), first.1) == (self.launch(then.0), then.1);
        let wave = group && first.2.is_some() && first.2 == then.2;
        let here = |who: Who| format!("{} {} it here", self.who(None, who), self.does(who.0));
        let Meeting { place, .. } = m;
        let race = |lds| if lds { "lds-race" } else { "global-race" };
        let (code, what, help) = match (m.stale, m.lds, group) {
            (true, ..) => (
                "stale-read",
                format!("`{}` may read what {place} held before", self.op(then.0)),
                "drop what this wave's cache holds after it learns of the write, and before it reads",
            ),
            (_, lds, _) if wave => (
                race(lds),
                format!("nothing orders two accesses of one wave at {place}"),
                "they are on different counters: wait for the first before the second",
            ),
            (_, lds, true) => (
                race(lds),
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
        Diag::new(Class::Run, code, self.loc(then.0), what)
            .here(here(then))
            .label(self.loc(first.0), here(first))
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
                    self.launches[self.launch(step)].entry.launch.all_lds()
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
        for (first, n) in addressed(&self.listing(s.step).f, i) {
            let at = s.holds.iter().position(|h| h.0 == first);
            let Some(held) = at.and_then(|k| s.holds.get(k..k + n as usize)) else {
                continue;
            };
            let value = match *held {
                [(_, x)] => x.into(),
                [a, b, c, d] => Buffer::new([a, b, c, d].map(|h| h.1)).base,
                [low, high, ..] => u64::from(high.1) << 32 | u64::from(low.1),
                [] => continue,
            };
            let name = self
                .listing(s.step)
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
        let Queued { rank, entry, .. } = &self.launches[self.launch(step)];
        let [x, y, _] = entry.launch.groups;
        let place = format!("({}, {}, {})", n % x, n / x % y, n / x / y);
        match self.launches.len() {
            1 => place,
            _ => format!("{place} of launch {} of rank {rank}", entry.launch.number),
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
        let base = self.launches[self.launch(step)].entry.launch.at.image;
        let at = (self.program.at[step as usize] - base) as u32;
        self.listing(step).insts(at).next().unwrap_or(usize::MAX)
    }

    fn inst(&self, step: u32) -> Option<&Inst> {
        self.listing(step).f.inst(self.item(step))
    }

    fn op(&self, step: u32) -> &'static str {
        self.inst(step).map_or("", |i| i.op.name.key())
    }

    fn loc(&self, step: u32) -> u32 {
        let item = self.listing(step).f.items.get(self.item(step));
        item.map_or(0, |i| i.loc)
    }
}

/// Two accesses that nothing orders, the earlier one first.
struct Meeting {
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

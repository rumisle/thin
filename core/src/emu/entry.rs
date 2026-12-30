//! What a launch gives a kernel: its argument block, its dispatch packet, and
//! what a wave's registers hold at its first instruction.
//!
//! Where each value goes is a row of a table, [`Load`] for registers,
//! [`crate::table::HIDDEN`] for arguments, [`PACKET`] for the packet. Here is what each is.

use crate::diag::{Diag, Kind};
use crate::emu::wave::{unwritten, Mode, Wave, POISON};
use crate::image::{Kernel, Passed};
use crate::ir::{Cell, EXEC, M0};
use crate::table::{Fill, Load, Target, LANE_IDS, PACKET, USER};
use ops::TTMPS;

/// The most lanes a workgroup has on any chip.
const LANES: u64 = 1024;

/// One launch of a kernel.
#[derive(Clone, Debug)]
pub struct Launch<'a> {
    /// The target.
    pub target: &'static Target,
    /// The kernel.
    pub kernel: &'a Kernel,
    /// Workgroups, x first.
    pub groups: [u32; 3],
    /// Lanes of a workgroup, x first.
    pub lanes: [u32; 3],
    /// Bytes of LDS beside the kernel's own.
    pub lds: u32,
    /// How many launches came before it.
    pub number: u64,
    /// Where things are.
    pub at: Addresses,
}

/// Where the things a launch needs are.
#[derive(Clone, Debug, Default)]
pub struct Addresses {
    /// The code object.
    pub image: u64,
    /// The argument block.
    pub kernarg: u64,
    /// The dispatch packet.
    pub packet: u64,
    /// By name, buffers without a byte: a kernel that uses one is told so.
    pub guards: Vec<(&'static str, u64)>,
}

/// What a wave is, for the values that differ between waves.
#[derive(Clone, Copy, Debug, Default)]
pub struct Place {
    /// Its workgroup, x first.
    pub group: [u32; 3],
    /// Its place in the workgroup.
    pub wave: u32,
}

impl Launch<'_> {
    /// What is wrong with it, if the chip would not run it.
    pub fn check(&self) -> Vec<Diag> {
        let (k, chip) = (self.kernel, &self.target.chip);
        let mut found = Vec::new();
        let mut wrong = |what: String| {
            found.push(Diag::new(Kind::Launch, "bad-launch", 0, what));
        };
        let lanes: u64 = self.lanes.iter().map(|n| u64::from(*n)).product();
        if self.groups.contains(&0) || lanes == 0 {
            let (groups, lanes) = (self.groups, self.lanes);
            wrong(format!(
                "it launches nothing: {groups:?} workgroups of {lanes:?} lanes"
            ));
        }
        if k.group.is_some_and(|group| group != self.lanes) {
            let what = format!(
                "`{}` takes workgroups of {:?}",
                k.name,
                k.group.unwrap_or_default()
            );
            wrong(format!("{what} lanes only, not {:?}", self.lanes));
        } else if lanes > u64::from(k.lanes) || lanes > LANES {
            let most = u64::from(k.lanes).min(LANES);
            wrong(format!(
                "`{}` takes workgroups of {most} lanes at most, not {lanes}",
                k.name
            ));
        }
        // A wave is told its workgroup in so many bits, and the packet has 32 for the lanes.
        let parts = || self.target.object.system.iter().flat_map(|load| load.parts);
        for (d, n) in ["x", "y", "z"].iter().enumerate() {
            let (groups, lanes) = (u64::from(self.groups[d]), u64::from(self.lanes[d]));
            let told = parts().find(|part| matches!(part.0, Fill::Group(of) if of == d));
            let bits = told.map_or(32, |part| part.2);
            if groups * lanes > u64::from(u32::MAX) || groups > 1 << bits {
                wrong(format!(
                    "{groups} workgroups of {lanes} lanes are too many in {n}"
                ));
            }
        }
        // (A compute unit has half of a workgroup processor's SIMDs.)
        let waves = self
            .waves()
            .div_ceil(chip.simds >> u32::from(self.one_unit()));
        let vgprs = self.vectors().next_multiple_of(chip.vgpr_granule);
        for (of, takes, room) in [
            ("bytes of LDS", self.all_lds(), self.target.lds_max),
            ("waves a SIMD", waves, chip.wave_slots),
            ("VGPRs a wave", vgprs, chip.vgprs_per_lane / waves.max(1)),
        ] {
            if takes > room {
                let here = format!(
                    "{} has {room} for a workgroup of {lanes} lanes",
                    self.target.name
                );
                wrong(format!("`{}` takes {takes} {of}, and {here}", k.name));
            }
        }
        found
    }

    /// The waves of a workgroup.
    pub fn waves(&self) -> u32 {
        self.lanes
            .iter()
            .product::<u32>()
            .div_ceil(self.target.wave)
    }

    /// Whether they stay on one compute unit of a workgroup processor.
    pub fn one_unit(&self) -> bool {
        self.target.wave == 32 && self.kernel.says("workgroup_processor_mode") == 0
    }

    /// The bytes of LDS of a workgroup.
    pub fn all_lds(&self) -> u32 {
        let own = self.kernel.says("group_segment_fixed_size");
        own.saturating_add(self.lds)
    }

    /// The bytes of its argument block, which the runtime allots in units of 16.
    pub fn kernarg(&self) -> usize {
        self.kernel.kernarg.next_multiple_of(16) as usize
    }

    /// The bytes of scratch of a lane.
    pub fn scratch(&self) -> u32 {
        match self.kernel.says("enable_private_segment") {
            0 => 0,
            _ => self.kernel.says("private_segment_fixed_size"),
        }
    }

    /// The rows of a wave's vector registers.
    fn vectors(&self) -> u32 {
        self.kernel.says("next_free_vgpr")
    }

    /// The registers of a wave, by [`File`].
    pub fn files(&self) -> [u32; 3] {
        let all = self.vectors();
        let vgprs = match self.kernel.says("accum_offset") {
            0 => all,
            n => n.min(all),
        };
        // (Where the descriptor does not say how many SGPRs, a wave has them all.)
        let sgprs = match self.kernel.says("GRANULATED_WAVEFRONT_SGPR_COUNT") {
            0 => u32::MAX,
            n => n,
        };
        [vgprs, sgprs.min(self.target.files[1]), all - vgprs]
    }

    /// How many of its workgroups the chip holds at once.
    pub fn resident(&self) -> usize {
        let chip = &self.target.chip;
        let one = chip.holds(self.waves(), self.vectors(), self.all_lds()).0;
        (chip.cus * one.max(1)) as usize
    }

    /// The address in the image where a wave starts: past the loads of what is in SGPRs already.
    pub fn start(&self) -> usize {
        let preloads = self.kernel.says("user_sgpr_kernarg_preload_length") > 0;
        self.kernel.code.start + self.target.object.skip as usize * usize::from(preloads)
    }

    /// The argument block, with what the launch itself puts there: `given` are the bytes of the
    /// arguments that are not hidden, and of a part of the LDS how many it has.
    pub fn arguments(&self, given: &[u8]) -> Result<Vec<u8>, Diag> {
        let k = self.kernel;
        // (What is between its arguments, and past them, nobody says.)
        let poison = POISON.to_le_bytes().into_iter().cycle();
        let mut block: Vec<u8> = poison.take(self.kernarg()).collect();
        let mut lds = k.says("group_segment_fixed_size");
        for arg in &k.args {
            let (Some(place), given) = (block.get_mut(arg.at.clone()), given.get(arg.at.clone()))
            else {
                let what = format!(
                    "argument `{}` of `{}` is past the block's end",
                    arg.name, k.name
                );
                return Err(Diag::new(Kind::Launch, "bad-argument", 0, what));
            };
            let bytes = match arg.kind {
                Passed::Hidden(fill) => &self.value(fill, Place::default()).to_le_bytes(),
                Passed::Lds(align) => {
                    let first = lds.next_multiple_of(align);
                    lds = first.saturating_add(part(given));
                    &u64::from(first).to_le_bytes()
                }
                Passed::Value | Passed::Buffer { .. } => given.unwrap_or_default(),
            };
            let n = place.len().min(bytes.len());
            place[..n].copy_from_slice(&bytes[..n]);
        }
        Ok(block)
    }

    /// The bytes of LDS that its arguments ask for.
    pub fn parts(kernel: &Kernel, given: &[u8]) -> u32 {
        let lds = kernel
            .args
            .iter()
            .filter(|a| matches!(a.kind, Passed::Lds(_)));
        lds.map(|a| part(given.get(a.at.clone()))).sum()
    }

    /// The dispatch packet.
    pub fn packet(&self) -> [u8; 64] {
        let mut packet = [0; 64];
        for &(at, bytes, fill) in PACKET {
            let value = self.value(fill, Place::default()).to_le_bytes();
            packet[at as usize..][..bytes as usize].copy_from_slice(&value[..bytes as usize]);
        }
        packet
    }

    /// The names of the buffers no kernel may touch that this one is given.
    pub fn guards(&self) -> impl Iterator<Item = &'static str> + '_ {
        let hidden = self.kernel.args.iter().filter_map(|a| match a.kind {
            Passed::Hidden(Fill::Guard(name)) => Some(name),
            _ => None,
        });
        let user = USER
            .iter()
            .filter(|load| self.has(load))
            .flat_map(|load| load.parts);
        hidden.chain(user.filter_map(|part| match part.0 {
            Fill::Guard(name) => Some(name),
            _ => None,
        }))
    }

    /// What every wave of it starts with, with that `seed`; `block` is the argument block.
    pub fn entry(&self, block: &[u8], seed: Option<u64>) -> Entry<'_> {
        let k = self.kernel;
        // (A target that fills none of the trap handler's registers has them read as 0.)
        let system = self.target.object.system;
        let trap = system.iter().any(|load| load.cell.is_some());
        let free = |cell: usize| match cell as Cell {
            cell if TTMPS.contains(&cell) => trap,
            cell => cell < TTMPS.start || cell == M0,
        };
        let mut entry = Entry {
            launch: self,
            scalars: std::array::from_fn(|cell| if free(cell) { unwritten(seed) } else { 0 }),
            differs: Vec::new(),
            dimensions: k.says("system_vgpr_workitem_id") as usize + 1,
            mode: Mode(
                Mode::DESCRIBED
                    .iter()
                    .fold(Mode::DEFAULT.0, |all, &(name, bits)| match k.said(name) {
                        Some(value) => all & !bits | value << bits.trailing_zeros(),
                        None => all,
                    }),
            ),
        };
        let free = entry.load(USER, 0);
        let from = k.says("user_sgpr_kernarg_preload_offset") as usize * 4;
        let dwords = k.says("user_sgpr_kernarg_preload_length") as usize;
        for (n, dword) in block[from..].chunks_exact(4).take(dwords).enumerate() {
            entry.scalars[free + n] = u32::from_le_bytes(dword.try_into().expect("4 bytes"));
        }
        entry.load(
            self.target.object.system,
            k.says("user_sgpr_count") as usize,
        );
        entry
    }

    /// Whether the descriptor asks for a load.
    fn has(&self, load: &Load) -> bool {
        load.when.is_empty() || load.when.iter().any(|name| self.kernel.says(name) != 0)
    }

    /// What `fill` is, in a wave at `at`.
    fn value(&self, fill: Fill, at: Place) -> u64 {
        let number: u32 = match fill {
            Fill::Number(v) => return v,
            Fill::Kernarg => return self.at.kernarg,
            Fill::Packet => return self.at.packet,
            Fill::Descriptor => return self.at.image + self.kernel.descriptor as u64,
            Fill::Guard(name) => {
                let guard = self.at.guards.iter().find(|g| g.0 == name);
                return guard.map_or(0, |g| g.1);
            }
            Fill::Launch => return self.number,
            Fill::Scratch => self.scratch(),
            Fill::AllLds => self.all_lds(),
            Fill::AddedLds => self.lds,
            Fill::Groups(d) => self.groups[d],
            Fill::Lanes(d) => self.lanes[d],
            Fill::Grid(d) => self.groups[d].wrapping_mul(self.lanes[d]),
            Fill::Group(d) => at.group[d],
            Fill::Waves => self.waves(),
            Fill::Wave => at.wave,
            Fill::IsFirst => u32::from(at.wave == 0),
        };
        number.into()
    }
}

/// How much LDS an argument asks for.
fn part(given: Option<&[u8]>) -> u32 {
    let bytes = given.and_then(|bytes| bytes.first_chunk());
    bytes.map_or(0, |bytes| u32::from_le_bytes(*bytes))
}

/// How the waves of a launch start.
#[derive(Clone, Debug)]
pub struct Entry<'a> {
    /// Which.
    pub launch: &'a Launch<'a>,
    /// The scalars, but for what differs between waves.
    scalars: [u32; 256],
    /// That: which scalar, what it is, its lowest bit there and its width.
    differs: Vec<(usize, Fill, u32, u32)>,
    /// Its MODE.
    pub mode: Mode,
    /// How many numbers of a lane's place `v0` has.
    dimensions: usize,
}

impl Entry<'_> {
    /// Fills what the descriptor asks for of `loads`, the free SGPRs from `next` on. Gives the
    /// first one still free.
    fn load(&mut self, loads: &[Load], mut next: usize) -> usize {
        let asked = || loads.iter().filter(|load| self.launch.has(load));
        for cell in asked().filter_map(|load| load.cell) {
            self.scalars[cell as usize] = 0;
        }
        for load in asked() {
            let first = load.cell.map_or(next, |cell| cell as usize);
            if load.cell.is_none() {
                self.scalars[first..first + load.dwords as usize].fill(0);
            }
            for &(fill, shift, width) in load.parts {
                if matches!(fill, Fill::Group(_) | Fill::Wave | Fill::IsFirst) {
                    self.differs.push((first, fill, shift, width));
                    continue;
                }
                let value = self.launch.value(fill, Place::default());
                let value = (value & u64::MAX >> (64 - width)) << shift;
                self.scalars[first] |= value as u32;
                self.scalars[first + 1] |= (value >> 32) as u32;
            }
            if load.cell.is_none() {
                next += load.dwords as usize;
            }
        }
        next
    }

    /// Sets the registers of the wave at `at` as they are at its first instruction.
    pub fn enter<const W: usize>(&self, wave: &mut Wave<W>, at: Place) {
        wave.scalars = self.scalars;
        for &(cell, fill, shift, width) in &self.differs {
            let value = self.launch.value(fill, at) as u32;
            wave.scalars[cell] |= (value & u32::MAX >> (32 - width)) << shift;
        }
        wave.mode = self.mode;
        let [x, y, z] = self.launch.lanes;
        let first = at.wave * W as u32;
        let on = (x * y * z - first).min(W as u32);
        wave.set_mask(EXEC as usize, u64::MAX >> (64 - on));
        for (l, ids) in (first..).zip(&mut wave.vectors[0]) {
            let place = [l % x, l / x % y, l / (x * y)];
            let place = place.iter().zip(LANE_IDS).take(self.dimensions);
            *ids = place.fold(0, |all, (n, shift)| all | n << shift);
        }
    }
}

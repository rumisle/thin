//! A kernel ready to launch: its decoded code, its loaded image, its
//! resources, the entry state its descriptor asks for and its argument
//! table. Plain data: `thin-lift` builds it from a code object; the machine
//! and the cluster run it. Nothing here decodes or names a target.

use super::memory::{Memory, Meta};
use super::wave::Wave;
use super::POISON;
use crate::{Cause, EmuError, Program};

/// A runtime value in user SGPRs, in ABI order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserValue {
    /// The dispatch packet's address (two dwords).
    DispatchPtr,
    /// The queue's address (two dwords).
    QueuePtr,
    /// The kernarg segment's address (two dwords).
    KernargPtr,
    /// The dispatch id (two dwords).
    DispatchId,
    /// The private segment size (one dword).
    PrivateSegmentSize,
}

impl UserValue {
    /// Its width in SGPRs.
    pub fn dwords(self) -> u32 {
        if self == UserValue::PrivateSegmentSize {
            1
        } else {
            2
        }
    }
}

/// Kernarg dwords preloaded into SGPRs (CDNA): the first follows the
/// user SGPR values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Preload {
    /// The first kernarg dword preloaded.
    pub offset: u32,
    /// How many.
    pub length: u32,
}

/// The wave state at dispatch the descriptor asks for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EntryState {
    /// User SGPR values: (first SGPR, value), in ABI order.
    pub user: Vec<(u32, UserValue)>,
    /// The user SGPR count (`USER_SGPR_COUNT`).
    pub user_count: u32,
    /// Preloaded kernarg dwords.
    pub preload: Option<Preload>,
    /// Workgroup-id enables, x, y, z.
    pub workgroup_ids: [bool; 3],
    /// The workgroup information SGPR.
    pub workgroup_info: bool,
    /// The private segment wave offset SGPR.
    pub private_wave_offset: bool,
    /// Work-item id components in v0: 0 (x), 1 (x, y), 2 (x, y, z).
    pub workitem_ids: u8,
}

/// A hidden kernel argument the launch fills.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hidden {
    /// Workgroups in a dimension.
    BlockCount(usize),
    /// The block size in a dimension.
    GroupSize(usize),
    /// Work-items of the partial last workgroup in a dimension.
    Remainder(usize),
    /// Dimensions of the grid.
    GridDims,
    /// The global offset in a dimension (0).
    GlobalOffset(usize),
    /// The dynamic LDS size.
    DynamicLdsSize,
    /// The private aperture's high dword.
    PrivateBase,
    /// The shared aperture's high dword.
    SharedBase,
    /// The queue's address.
    QueuePtr,
    /// The device heap.
    Heap,
    /// A runtime service the emulator does not provide (printf, hostcall,
    /// multigrid sync, the default queue, completion action): a sentinel
    /// region whose every access is an `unsupported` finding.
    Sentinel(String),
    /// Zero (`hidden_none`, the tool correlation id).
    Zero,
}

/// How an argument is passed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArgKind {
    /// Its bytes in the kernarg segment.
    ByValue,
    /// A pointer into global memory.
    GlobalBuffer,
    /// A pointer into the dynamic LDS, with its alignment.
    DynamicSharedPointer(u32),
    /// A value the launch fills.
    Hidden(Hidden),
}

/// One kernel argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arg {
    /// Its name, when the metadata gives one.
    pub name: Option<String>,
    /// Its offset in the kernarg segment.
    pub offset: u32,
    /// Its size in bytes.
    pub size: u32,
    /// How it is passed.
    pub kind: ArgKind,
    /// The metadata's type name, when given.
    pub type_name: Option<String>,
    /// The metadata says the kernel only reads it.
    pub read_only: bool,
}

/// One loaded segment of the image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// Its virtual address in the image.
    pub vaddr: u64,
    /// Its bytes in memory: the file bytes, then zeros.
    pub bytes: Vec<u8>,
    /// Stores may change it.
    pub writable: bool,
}

/// A relocation to apply when the image is placed: the bytes at `at`
/// become `origin + symbol + addend` (8 bytes, or its low or high half),
/// `origin` being where virtual address 0 lands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fixup {
    /// The virtual address patched.
    pub at: u64,
    /// The symbol's virtual address (0 for a relative relocation).
    pub symbol: u64,
    /// The addend.
    pub addend: i64,
    /// 8, or 4 for a 32-bit half.
    pub width: u8,
    /// For a 32-bit half: the high one.
    pub high: bool,
}

/// The code object's loadable image.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Image {
    /// The loadable segments.
    pub segments: Vec<Segment>,
    /// Relocations applied when placed.
    pub fixups: Vec<Fixup>,
    /// Data symbols: (name, virtual address, size).
    pub globals: Vec<(String, u64, u64)>,
}

impl Image {
    /// The lowest and the end virtual address over all segments.
    pub fn span(&self) -> (u64, u64) {
        let lo = self.segments.iter().map(|s| s.vaddr).min().unwrap_or(0);
        let hi = (self.segments.iter())
            .map(|s| s.vaddr + s.bytes.len() as u64)
            .max()
            .unwrap_or(0);
        (lo, hi)
    }

    /// Places the image in memory as one buffer (its read-only segments
    /// refusing stores) and applies its relocations; returns the buffer
    /// and the address of virtual address 0.
    pub fn place(&self, mem: &mut Memory, name: &str) -> Result<(usize, u64), EmuError> {
        let (lo, hi) = self.span();
        let readonly = (self.segments.iter())
            .filter(|s| !s.writable)
            .map(|s| (s.vaddr - lo, s.vaddr - lo + s.bytes.len() as u64))
            .collect();
        let meta = Meta {
            readonly,
            ..Meta::default()
        };
        let b = mem.alloc(name, (hi - lo).max(16), false, 0, meta)?;
        for s in &self.segments {
            mem.write(b, (s.vaddr - lo) as usize, &s.bytes);
        }
        let origin = mem.bufs[b].base.wrapping_sub(lo);
        for f in &self.fixups {
            let v = origin.wrapping_add(f.symbol).wrapping_add_signed(f.addend);
            let at = f.at;
            let bytes = if f.width == 8 {
                v.to_le_bytes().to_vec()
            } else {
                (if f.high { v >> 32 } else { v } as u32)
                    .to_le_bytes()
                    .to_vec()
            };
            if at < lo || at + bytes.len() as u64 > hi {
                return Err(EmuError::new(
                    Some(Cause::Emulator),
                    format!("a relocation at {at:#x} lies outside the loaded image"),
                ));
            }
            mem.write(b, (at - lo) as usize, &bytes);
        }
        mem.bufs[b].version = 0;
        Ok((b, origin))
    }
}

/// The resources the descriptor and metadata give.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Resources {
    /// Architected VGPRs (the granulated allocation, or the AGPR split).
    pub vgpr: u32,
    /// AGPRs.
    pub agpr: u32,
    /// The metadata's VGPR count.
    pub vgpr_meta: u32,
    /// The metadata's AGPR count.
    pub agpr_meta: u32,
    /// The metadata's SGPR count.
    pub sgpr_meta: u32,
    /// Static LDS bytes.
    pub lds: u32,
    /// Static private bytes per work-item.
    pub private: u32,
    /// The kernel may grow its stack.
    pub dynamic_stack: bool,
    /// Lanes per wave.
    pub wave: u32,
    /// The metadata's `.max_flat_workgroup_size`.
    pub max_flat_workgroup_size: u32,
    /// The metadata's `.reqd_workgroup_size`, when given.
    pub reqd_workgroup_size: Option<[u32; 3]>,
    /// `.uniform_work_group_size`.
    pub uniform_work_group_size: bool,
    /// The descriptor asks for CU mode (WGP_MODE = 0 on a target with
    /// workgroup processors): a workgroup's waves share one CU's SIMDs.
    pub cu_mode: bool,
}

/// A kernel ready to launch.
#[derive(Clone, Debug, PartialEq)]
pub struct LaunchSpec {
    /// The kernel's symbol.
    pub symbol: String,
    /// The kernel descriptor's virtual address.
    pub descriptor: u64,
    /// The decoded code: every decoded function, with byte layout in
    /// image virtual addresses (shared by the kernels of one image).
    pub code: std::sync::Arc<Program>,
    /// The instruction where a wave starts.
    pub entry: usize,
    /// The instruction where a wave starts when the firmware skips a
    /// preload kernel's compatibility block (256 bytes past `entry`).
    pub preload_entry: Option<usize>,
    /// The loadable image.
    pub image: Image,
    /// Resources.
    pub resources: Resources,
    /// The entry state.
    pub entry_state: EntryState,
    /// rsrc1's FLOAT_MODE byte (round modes in bits 0–3, denormal modes in
    /// bits 4–7).
    pub float_mode: u8,
    /// The argument table.
    pub args: Vec<Arg>,
    /// The kernarg segment's size and alignment.
    pub kernarg_size: u32,
    /// Its alignment.
    pub kernarg_align: u32,
    /// The metadata's `amdhsa.version`.
    pub abi: (u32, u32),
    /// Non-fatal notes of the load (unknown metadata keys, undecodable
    /// unreachable code, a preload kernel without a compatibility block).
    pub notes: Vec<String>,
    /// The load's findings (an illegal dual issue: `encoding`).
    pub findings: Vec<crate::Finding>,
    /// The instructions of illegal dual issues, by index: why. Executing
    /// one is a fatal `encoding` finding.
    pub illegal: std::collections::BTreeMap<usize, String>,
}

/// What a launch gives the waves of one workgroup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatch {
    /// The kernarg segment's address.
    pub kernarg: u64,
    /// The dispatch packet's address.
    pub packet: u64,
    /// The queue's address.
    pub queue: u64,
    /// The dispatch id.
    pub id: u64,
    /// The block size.
    pub block: [u32; 3],
    /// The preloaded kernarg dwords, when the entry asks for them (read
    /// from the built kernarg segment).
    pub preload: Vec<u32>,
}

impl Dispatch {
    /// Work-items in a block.
    pub fn items(&self) -> u32 {
        self.block.iter().product()
    }
}

/// Sets a wave's dispatch state per the entry state (the targets' rules
/// in `ttmp` select the workgroup-id placement). `k` is the wave's index
/// in its workgroup and `waves` the workgroup's wave count.
#[allow(clippy::too_many_arguments)]
pub fn enter(
    wave: &mut Wave,
    e: &EntryState,
    d: &Dispatch,
    wgid: [u32; 3],
    k: usize,
    waves: usize,
    ttmp: bool,
    private_size: u32,
) {
    let w = wave.w;
    let s = &mut wave.s;
    for &(first, v) in &e.user {
        let n = first as usize;
        let value: u64 = match v {
            UserValue::DispatchPtr => d.packet,
            UserValue::QueuePtr => d.queue,
            UserValue::KernargPtr => d.kernarg,
            UserValue::DispatchId => d.id,
            UserValue::PrivateSegmentSize => u64::from(private_size),
        };
        if n < s.len() {
            s[n] = value as u32;
        }
        if v.dwords() == 2 && n + 1 < s.len() {
            s[n + 1] = (value >> 32) as u32;
        }
    }
    let mut next = (e.user.iter())
        .map(|&(f, v)| f + v.dwords())
        .max()
        .unwrap_or(0) as usize;
    if let Some(p) = e.preload {
        for (i, dw) in d.preload.iter().take(p.length as usize).enumerate() {
            if next + i < s.len() {
                s[next + i] = *dw;
            }
        }
    }
    next = e.user_count as usize;
    let size_in_waves = waves as u32 & 63;
    if ttmp {
        // RDNA4 ISA 3.5.3.4: no workgroup-id SGPRs; workgroup info right
        // after the user SGPRs; X in TTMP9, {Z, Y} in TTMP7 when either is
        // enabled, TTMP8 = {DebugMark, GridYZvalid, waveIDinGroup[4:0],
        // dispatchIndex[24:0]}.
        if e.workgroup_info && next < s.len() {
            // {14'h0, ordered_append_term[11:0], size_in_waves[5:0]}; the
            // term is the wave's index in its workgroup (measured on
            // gfx1201 over 123 waves of 1 to 4 a workgroup).
            s[next] = ((k as u32 & 0xFFF) << 6) | size_in_waves;
        }
        let yz = e.workgroup_ids[1] || e.workgroup_ids[2];
        wave.ttmp9 = wgid[0];
        wave.ttmp7 = if yz {
            (wgid[1] & 0xFFFF) | (wgid[2] & 0xFFFF) << 16
        } else {
            POISON
        };
        // dispatchIndex: the dispatch id's low 25 bits (measured on gfx1201).
        wave.ttmp8 = (u32::from(yz) << 30) | ((k as u32 & 31) << 25) | (d.id as u32 & 0x1FF_FFFF);
        wave.ttmp6 = POISON;
    } else {
        for (axis, on) in e.workgroup_ids.iter().enumerate() {
            if *on && next < s.len() {
                s[next] = wgid[axis];
                next += 1;
            }
        }
        if e.workgroup_info && next < s.len() {
            // {first_wavefront, 14'b0, ordered_append_term[10:0],
            // size_in_waves[5:0]} (AMDGPUUsage, gfx9): ordered append
            // poisoned.
            s[next] = (u32::from(k == 0) << 31) | (POISON & 0x1FFC0) | size_in_waves;
            next += 1;
        }
        if e.private_wave_offset && next < s.len() {
            s[next] = 0;
        }
    }
    // v0: work-item ids x | y << 10 | z << 20, flat id = x + y·bx + z·bx·by,
    // wave k holding flat ids [kW, (k+1)W); lanes past the block are off.
    let [bx, by, _] = d.block;
    let items = d.items() as usize;
    let mut exec = 0u64;
    for l in 0..w {
        let flat = k * w + l;
        if flat >= items {
            continue;
        }
        exec |= 1 << l;
        let f = flat as u32;
        let (x, y, z) = (f % bx, (f / bx) % by, f / (bx * by));
        let y = if e.workitem_ids >= 1 { y } else { 0 };
        let z = if e.workitem_ids >= 2 { z } else { 0 };
        wave.v[l] = x | y << 10 | z << 20;
    }
    wave.exec = exec;
}

/// The MODE register at dispatch: the descriptor's FLOAT_MODE byte.
pub fn mode_of(float_mode: u8) -> u32 {
    u32::from(float_mode)
}

/// What a launch is given beyond the spec.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Geometry {
    /// Workgroups per dimension.
    pub grid: [u32; 3],
    /// Work-items per workgroup per dimension.
    pub block: [u32; 3],
    /// Dynamic LDS bytes.
    pub dynamic_lds: u32,
    /// Device-heap bytes (0: none; a use of the heap is then `unsupported`).
    pub heap: u64,
}

/// A launch ready to dispatch: its dispatch and the buffers it made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    /// The dispatch the waves take.
    pub dispatch: Dispatch,
    /// The kernarg segment's buffer.
    pub kernarg: usize,
    /// Non-fatal launch findings.
    pub notes: Vec<String>,
}

fn launch_error(message: String) -> EmuError {
    EmuError::new(Some(Cause::Fault), format!("invalid launch: {message}"))
        .with_kind(crate::Kind::Launch)
}

/// A workgroup's waves must be resident at once on the unit that holds it
/// (a WGP's SIMDs, or a CU's in CU mode), spread evenly over its SIMDs:
/// per SIMD, the waves' VGPR allocations within a lane's register file and
/// the waves within its wave slots. The hardware refuses a dispatch that
/// does not fit: measured on gfx1201 over 64 launches (VGPRs 96 to 256,
/// WGP and CU mode, blocks of 256 to 1024 work-items), the 22 this refuses
/// abort the queue and the 42 it takes run.
fn fits(r: &Resources, facts: &super::facts::Facts, items: u64) -> Result<(), EmuError> {
    let c = &facts.chip;
    if c.simds == 0 || c.vgprs_per_lane == 0 {
        return Ok(());
    }
    let simds = if r.cu_mode {
        (c.simds / 2).max(1)
    } else {
        c.simds
    };
    let waves = items.div_ceil(u64::from(r.wave.max(1)));
    let per_simd = waves.div_ceil(u64::from(simds));
    let alloc = u64::from(facts.allocated_vgprs(r.vgpr, r.agpr));
    let unit = if r.cu_mode { "a CU" } else { "the unit" };
    if per_simd * alloc > u64::from(c.vgprs_per_lane) {
        return Err(launch_error(format!(
            "a block of {items} work-items is {waves} waves, {per_simd} on each of {unit}'s \
             {simds} SIMDs; each allocates {alloc} VGPRs, {} in all, and a SIMD lane holds {} \
             (at most {} VGPRs a wave for this block)",
            per_simd * alloc,
            c.vgprs_per_lane,
            u64::from(c.vgprs_per_lane) / per_simd / u64::from(c.granule.max(1))
                * u64::from(c.granule.max(1))
        )));
    }
    if c.wave_slots > 0 && per_simd > u64::from(c.wave_slots) {
        return Err(launch_error(format!(
            "a block of {items} work-items puts {per_simd} waves on a SIMD; it holds {}",
            c.wave_slots
        )));
    }
    Ok(())
}

/// Checks a launch against the spec and the target and builds what its
/// waves are given: the kernarg segment (the caller's explicit argument
/// bytes, then the hidden arguments), the dispatch packet, the queue and
/// the sentinels of services the emulator does not provide. `explicit`
/// holds `kernarg_size` bytes with the explicit arguments in place;
/// `origin` is where the image's virtual address 0 lies.
#[allow(clippy::too_many_lines)]
pub fn prepare(
    spec: &LaunchSpec,
    facts: &super::facts::Facts,
    mem: &mut Memory,
    origin: u64,
    explicit: &[u8],
    g: &Geometry,
    id: u64,
) -> Result<Prepared, EmuError> {
    let mut notes = Vec::new();
    let r = &spec.resources;
    let items: u64 = g.block.iter().map(|&b| u64::from(b)).product();
    if g.block.contains(&0) || g.grid.contains(&0) {
        return Err(launch_error(format!(
            "grid {:?}, block {:?}: every dimension at least 1",
            g.grid, g.block
        )));
    }
    if items > u64::from(facts.max_workitems) {
        return Err(launch_error(format!(
            "a block of {items} work-items: {} holds at most {}",
            facts.name, facts.max_workitems
        )));
    }
    if items > u64::from(r.max_flat_workgroup_size) {
        return Err(launch_error(format!(
            "a block of {items} work-items; the kernel's .max_flat_workgroup_size is {}",
            r.max_flat_workgroup_size
        )));
    }
    if let Some(req) = r.reqd_workgroup_size {
        if req != g.block {
            return Err(launch_error(format!(
                "block {:?}; the kernel requires {req:?} (.reqd_workgroup_size)",
                g.block
            )));
        }
    }
    for a in 0..3 {
        if u64::from(g.grid[a]) * u64::from(g.block[a]) > u64::from(u32::MAX) {
            return Err(launch_error(format!(
                "grid × block in dimension {a} exceeds 2^32 - 1 work-items (the packet's grid size)"
            )));
        }
    }
    if facts.ids == super::facts::Ids::Ttmp && (g.grid[1] > 0xFFFF || g.grid[2] > 0xFFFF) {
        return Err(launch_error(format!(
            "grid {:?}: y and z are 16 bits on {} (TTMP7)",
            g.grid, facts.name
        )));
    }
    let lds = u64::from(r.lds) + u64::from(g.dynamic_lds);
    if lds > u64::from(facts.lds_max) {
        return Err(launch_error(format!(
            "{lds} bytes of LDS (static {} + dynamic {}); {} holds {}",
            r.lds, g.dynamic_lds, facts.name, facts.lds_max
        )));
    }
    if r.vgpr + r.agpr > facts.vgprs_max && facts.vgprs_max > 0 {
        return Err(launch_error(format!(
            "{} VGPRs; {} holds {}",
            r.vgpr + r.agpr,
            facts.name,
            facts.vgprs_max
        )));
    }
    fits(r, facts, items)?;
    let needed = if g.block[2] > 1 {
        2
    } else {
        u8::from(g.block[1] > 1)
    };
    if needed > spec.entry_state.workitem_ids {
        notes.push(format!(
            "block {:?} on a kernel that enables {} work-item id component(s): the others read 0",
            g.block,
            spec.entry_state.workitem_ids + 1
        ));
    }
    if explicit.len() != spec.kernarg_size as usize {
        return Err(launch_error(format!(
            "{} explicit kernarg bytes; the kernel's segment is {}",
            explicit.len(),
            spec.kernarg_size
        )));
    }
    let sentinel = |mem: &mut Memory, what: &str| -> Result<u64, EmuError> {
        let meta = Meta {
            sentinel: Some(what.to_owned()),
            ..Meta::default()
        };
        let b = mem.alloc(&format!("<{what}>"), 256, false, 0, meta)?;
        Ok(mem.bufs[b].base)
    };
    let queue = sentinel(mem, "the queue structure (amd_queue_t)")?;
    let heap = if g.heap > 0 {
        let b = mem.alloc("heap", g.heap, false, 0, Meta::default())?;
        mem.bufs[b].base
    } else {
        sentinel(mem, "the device heap (pass heap=)")?
    };
    let mut kernarg = explicit.to_vec();
    // HIP's launches are 3-D whatever the grid (measured on gfx1201: the
    // packet's setup and hidden_grid_dims are 3 for 1- and 2-D grids).
    let dims = 3u64;
    let apertures = facts.apertures.unwrap_or((0, 0));
    let mut lds_next = u64::from(r.lds);
    for a in &spec.args {
        let at = a.offset as usize;
        let value: u64 = match &a.kind {
            ArgKind::Hidden(h) => match h {
                Hidden::BlockCount(x) => u64::from(g.grid[*x]),
                Hidden::GroupSize(x) => u64::from(g.block[*x]),
                Hidden::Remainder(_) | Hidden::GlobalOffset(_) | Hidden::Zero => 0,
                Hidden::GridDims => dims,
                Hidden::DynamicLdsSize => u64::from(g.dynamic_lds),
                Hidden::PrivateBase => apertures.1 >> 32,
                Hidden::SharedBase => apertures.0 >> 32,
                Hidden::QueuePtr => queue,
                Hidden::Heap => heap,
                Hidden::Sentinel(what) => sentinel(mem, what)?,
            },
            ArgKind::DynamicSharedPointer(align) => {
                let align = u64::from((*align).max(1));
                let v = lds_next.next_multiple_of(align);
                lds_next = v;
                v
            }
            ArgKind::ByValue | ArgKind::GlobalBuffer => continue,
        };
        let n = a.size as usize;
        if at + n > kernarg.len() {
            kernarg.resize(at + n, 0);
        }
        kernarg[at..at + n].copy_from_slice(&value.to_le_bytes()[..n.min(8)]);
    }
    // Rounded up to 16 bytes with a readable tail, as the runtime
    // allocates it; past the segment the bytes are poison.
    let size = kernarg.len().next_multiple_of(16) + 256;
    let poison = super::POISON.to_le_bytes();
    let mut bytes = kernarg.clone();
    while bytes.len() < size {
        bytes.push(poison[bytes.len() % 4]);
    }
    let kb = mem.alloc(
        &format!("{} kernarg", spec.symbol),
        size as u64,
        false,
        0,
        Meta::default(),
    )?;
    mem.write(kb, 0, &bytes);
    let kernarg_addr = mem.bufs[kb].base;
    // The AQL kernel dispatch packet (64 bytes).
    let mut p = [0u8; 64];
    // Kernel dispatch, barrier, acquire fence at system scope, release at
    // agent scope (measured on gfx1201: 0x0d02).
    let header: u16 = 2 | 1 << 8 | 2 << 9 | 1 << 11;
    p[0..2].copy_from_slice(&header.to_le_bytes());
    p[2..4].copy_from_slice(&(dims as u16).to_le_bytes());
    for a in 0..3 {
        p[4 + 2 * a..6 + 2 * a].copy_from_slice(&(g.block[a] as u16).to_le_bytes());
        let items = g.grid[a].wrapping_mul(g.block[a]);
        p[12 + 4 * a..16 + 4 * a].copy_from_slice(&items.to_le_bytes());
    }
    p[24..28].copy_from_slice(&r.private.to_le_bytes());
    p[28..32].copy_from_slice(&(lds as u32).to_le_bytes());
    p[32..40].copy_from_slice(&(origin.wrapping_add(spec.descriptor)).to_le_bytes());
    p[40..48].copy_from_slice(&kernarg_addr.to_le_bytes());
    let pb = mem.alloc(
        &format!("{} dispatch packet", spec.symbol),
        64,
        false,
        0,
        Meta::default(),
    )?;
    mem.write(pb, 0, &p);
    let packet = mem.bufs[pb].base;
    let preload = match spec.entry_state.preload {
        Some(pl) => (0..pl.length)
            .map(|i| {
                let at = ((pl.offset + i) * 4) as usize;
                u32::from_le_bytes(
                    bytes[at..at + 4]
                        .try_into()
                        .expect("the kernarg holds its preload"),
                )
            })
            .collect(),
        None => Vec::new(),
    };
    Ok(Prepared {
        dispatch: Dispatch {
            kernarg: kernarg_addr,
            packet,
            queue,
            id,
            block: g.block,
            preload,
        },
        kernarg: kb,
        notes,
    })
}

/// Runs one launch of a spec over the whole grid on the cluster (one
/// rank); returns the machine (its reports) and the prepared launch.
#[allow(clippy::too_many_arguments)]
pub fn run(
    spec: &LaunchSpec,
    facts: super::facts::Facts,
    mem: &mut Memory,
    tables: &mut crate::tags::Tables,
    origin: u64,
    explicit: &[u8],
    g: &Geometry,
    options: super::cluster::Options,
    firmware: bool,
) -> Result<(super::run::Machine, Prepared), EmuError> {
    run_partial(
        spec, facts, mem, tables, origin, explicit, g, options, firmware,
    )
    .map_err(|(e, _)| e)
}

/// As [`run`]; on an error, with it the machine as the run left it when
/// the launch got as far as running: its reports hold the findings
/// recorded before the error (a limit or deadlock stops the run, and what
/// it found until then is still the kernel's).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_partial(
    spec: &LaunchSpec,
    facts: super::facts::Facts,
    mem: &mut Memory,
    tables: &mut crate::tags::Tables,
    origin: u64,
    explicit: &[u8],
    g: &Geometry,
    options: super::cluster::Options,
    firmware: bool,
) -> Result<(super::run::Machine, Prepared), (EmuError, Option<Box<super::run::Machine>>)> {
    // The launch's runtime buffers (queue, packet, kernarg segment, heap)
    // are freed when it ends, failed or not.
    let first = mem.bufs.len();
    let r = run_held(
        spec, facts, mem, tables, origin, explicit, g, options, firmware,
    );
    for i in first..mem.bufs.len() {
        mem.release(i);
    }
    r
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_held(
    spec: &LaunchSpec,
    facts: super::facts::Facts,
    mem: &mut Memory,
    tables: &mut crate::tags::Tables,
    origin: u64,
    explicit: &[u8],
    g: &Geometry,
    options: super::cluster::Options,
    firmware: bool,
) -> Result<(super::run::Machine, Prepared), (EmuError, Option<Box<super::run::Machine>>)> {
    let prepared = prepare(spec, &facts, mem, origin, explicit, g, 1).map_err(|e| (e, None))?;
    let m = super::run::Machine::from_spec(spec, facts, origin, g.dynamic_lds, firmware)
        .map_err(|e| (e, None))?;
    let waves = (prepared.dispatch.items() as usize)
        .div_ceil(m.facts.w)
        .max(1);
    let kernarg = prepared.dispatch.kernarg;
    let mut c = super::cluster::Cluster::new(
        vec![m],
        vec![vec![kernarg]],
        (g.grid[0], g.grid[1]),
        waves,
        options,
    );
    c.grid[2] = g.grid[2];
    c.dispatches = vec![vec![prepared.dispatch.clone()]];
    let r = c.run(mem, tables);
    let m = c.machines.pop().expect("one machine");
    match r {
        Ok(()) => Ok((m, prepared)),
        Err(e) => Err((e, Some(Box::new(m)))),
    }
}

/// A cluster of `launches.len()` ranks running one spec, rank r's queued
/// launches in order, each with its explicit kernarg bytes (thin's
/// kernels: the whole segment), all over geometry `g`; with each launch's
/// non-fatal notes.
#[allow(clippy::too_many_arguments)]
pub fn cluster(
    spec: &LaunchSpec,
    facts: &super::facts::Facts,
    mem: &mut Memory,
    origin: u64,
    launches: &[Vec<Vec<u8>>],
    g: &Geometry,
    options: super::cluster::Options,
    firmware: bool,
) -> Result<(super::cluster::Cluster, Vec<String>), EmuError> {
    let mut machines = Vec::new();
    let (mut kernargs, mut dispatches, mut notes) = (Vec::new(), Vec::new(), Vec::new());
    let mut id = 0;
    for (rank, queue) in launches.iter().enumerate() {
        let mut m =
            super::run::Machine::from_spec(spec, facts.clone(), origin, g.dynamic_lds, firmware)?;
        m.rank = rank;
        machines.push(m);
        let (mut ks, mut ds) = (Vec::new(), Vec::new());
        for explicit in queue {
            id += 1;
            let p = prepare(spec, facts, mem, origin, explicit, g, id)?;
            ks.push(p.dispatch.kernarg);
            ds.push(p.dispatch);
            for n in p.notes {
                if !notes.contains(&n) {
                    notes.push(n);
                }
            }
        }
        kernargs.push(ks);
        dispatches.push(ds);
    }
    let items: u32 = g.block.iter().product();
    let waves = (items as usize).div_ceil(facts.w).max(1);
    let mut c =
        super::cluster::Cluster::new(machines, kernargs, (g.grid[0], g.grid[1]), waves, options);
    c.grid[2] = g.grid[2];
    c.dispatches = dispatches;
    Ok((c, notes))
}

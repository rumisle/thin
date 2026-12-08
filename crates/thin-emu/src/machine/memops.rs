//! The memory semantics: scalar, global and
//! buffer memory, LDS ops, with the flight and scope models and the tag
//! rules.

use super::alu::{int_field, tag_error};
use super::facts::role;
use super::flight::{Write, Writer};
use super::lds::Lds;
use super::numbers::{bf16_rne, f32_of, nan32};
use super::scope::{Level, Site};
use super::wave::{Src, VmOp, Wave, MAX_W};
use super::{Exec, POISON};
use crate::tags::rules::{self, Ctx as TagCtx};
use crate::tags::{AtomicAnswer, Lane, StoreCall, Tag};
use crate::{Base, Cause, EmuError, Field, Ins, Kind, Operand};

fn fault(message: String) -> EmuError {
    EmuError::new(Some(Cause::Fault), message)
}

/// An access out of bounds (cause `fault`, kind `out_of_bounds`).
fn oob(message: String) -> EmuError {
    fault(message).with_kind(Kind::OutOfBounds)
}

fn limit(message: String) -> EmuError {
    EmuError::new(Some(Cause::Emulator), message)
}

fn ipc_error(message: String) -> EmuError {
    EmuError::new(Some(Cause::Ipc), message)
}

fn active(exec: u64, w: usize) -> impl Iterator<Item = usize> {
    (0..w).filter(move |l| exec >> l & 1 != 0)
}

/// The bytes a memory mnemonic moves per lane, and whether a sub-dword
/// load sign-extends (by the canon's last part).
pub fn width(last: &str) -> Option<(u32, bool)> {
    Some(match last {
        "b32" | "u32" | "i32" | "f32" => (4, false),
        "b64" => (8, false),
        "b96" => (12, false),
        "b128" => (16, false),
        "b256" => (32, false),
        "b512" => (64, false),
        "u16" | "b16" | "d16" => (2, false),
        "i16" => (2, true),
        "u8" | "b8" => (1, false),
        "i8" => (1, true),
        _ => return None,
    })
}

/// The fields of an instruction as the scope rule reads them: a flag
/// reads 1, an integer its value.
fn field_value(ins: &Ins) -> impl Fn(&str) -> Option<i64> + '_ {
    |n: &str| match ins.field(n)? {
        Field::Int(v) => Some(*v as i64),
        _ => Some(1),
    }
}

/// Bytes a lane an access moves, from its canonical name (the last part
/// naming a width; 4 when none does).
pub(super) fn access_width(canon: &str) -> u8 {
    for p in canon.split('.').rev() {
        let w = match p {
            "x2" | "dwordx2" | "b64" | "u64" | "i64" | "f64" => 8,
            "x3" | "dwordx3" | "b96" => 12,
            "x4" | "dwordx4" | "b128" => 16,
            "dword" | "b32" | "u32" | "i32" | "f32" | "f16" | "bf16" => 4,
            "short" | "ushort" | "sshort" | "b16" | "u16" | "i16" => 2,
            "byte" | "ubyte" | "sbyte" | "b8" | "u8" | "i8" => 1,
            _ => continue,
        };
        return w;
    }
    4
}

/// The scope of an access, by the target's scope rule.
fn level(e: &Exec<'_>, ins: &Ins, atomic: bool, uncached: bool) -> Level {
    if uncached {
        return Level::System;
    }
    let rule = &e.facts.scope;
    rule.scope(rule.code_of(&field_value(ins)), atomic)
}

/// Whether the policy lets an access touch an IPC buffer: the
/// scope its fields name (an atomic's as a load's or store's, not raised)
/// reaches the rule's IPC scope, or a load or store is non-temporal.
fn ipc_ok(e: &Exec<'_>, ins: &Ins, store: Option<bool>) -> bool {
    let rule = &e.facts.scope;
    let fields = field_value(ins);
    let nt = store.is_some_and(|st| rule.nontemporal(&fields, st));
    nt || rule.scope(rule.code_of(&fields), false) >= rule.ipc
}

impl Exec<'_> {
    fn site(&self, w: &Wave) -> Site {
        Site {
            rank: self.rank,
            l2: w.xcd,
        }
    }

    fn writer(&self, w: &Wave) -> Writer {
        Writer {
            wg: self.wg.serial,
            wave: w.wid,
            rank: self.rank,
            wgx: w.wgx,
        }
    }

    fn frontier(&self, w: &Wave) -> Vec<i64> {
        let mut f = self.wg.barrier_marks.clone();
        if f.len() <= w.wid {
            f.resize(w.wid + 1, -1);
        }
        f[w.wid] = w.mark;
        f
    }

    /// The counter of a VMEM op.
    fn vm_counter(&self, store: bool) -> usize {
        if store {
            self.facts.store_counter
        } else {
            role::LOAD
        }
    }

    fn vm_issue(&mut self, w: &mut Wave, store: bool, records: Vec<usize>) -> u64 {
        let counter = self.vm_counter(store);
        let seq = w.seq[counter];
        w.seq[counter] += 1;
        w.vm_ops.push(VmOp {
            counter,
            seq,
            store,
            records,
            access: self.cur_access.unwrap_or(0),
        });
        seq
    }

    /// The IPC policy of a load (`Some(false)`), a store
    /// (`Some(true)`) or an atomic (`None`).
    fn check_ipc(&self, ins: &Ins, bufs: &[usize], store: Option<bool>) -> Result<(), EmuError> {
        if !self.ipc_policy || ipc_ok(self, ins, store) {
            return Ok(());
        }
        for &b in bufs {
            if self.mem.bufs[b].meta.ipc {
                let policy = self.facts.scope.ipc_text;
                return Err(ipc_error(format!(
                    "{}: accesses the IPC buffer {} without {policy} (another rank's view)",
                    ins.text, self.mem.bufs[b].name
                )));
            }
        }
        Ok(())
    }

    /// A read of global bytes by this workgroup: watch, traffic, the flight
    /// model's stale bytes and observation. Returns the bytes and tags read.
    fn read_global(
        &mut self,
        w: &mut Wave,
        ins: &Ins,
        buf: usize,
        offs: &[u64],
    ) -> Result<(Vec<u8>, Vec<Tag>), EmuError> {
        if !ins.canon.contains("atomic") {
            self.race(w, ins, buf, offs, false, false, None)?;
            // A scalar load completes when a KM wait of 0 retires it.
            if ins.kind == "smem" {
                if let Some(id) = self.cur_access {
                    w.smem_accesses.push(id);
                }
            }
        }
        let b = &self.mem.bufs[buf];
        w.watch.entry(buf).or_insert(b.version);
        let mut data: Vec<u8> = offs.iter().map(|o| b.data[*o as usize]).collect();
        let mut tags: Vec<Tag> = offs.iter().map(|o| b.tags.get(*o)).collect();
        // A read-modify-write is done at its scope's coherence point: the writes to a location
        // form one order and an RMW reads the one just before its own, never a stale copy (it is
        // ordered before a write still in flight, not served an older value). Observed all the
        // same.
        let rmw = ins.canon.contains("atomic");
        if self.mem.flight.active() {
            let reader = self.wg.serial;
            let current = &self.mem.bufs[buf].data;
            let served = if rmw {
                None
            } else {
                self.mem.flight.serve(reader, buf, offs, current)
            };
            if let Some((served, from)) = served {
                for (off, byte, tag) in &served.bytes {
                    for (k, o) in offs.iter().enumerate() {
                        if o == off {
                            data[k] = *byte;
                            tags[k] = *tag;
                        }
                    }
                }
                let r = &self.mem.flight.records[&from];
                let first = served.bytes[0].0;
                let observed = self.mem.flight.observed_text(reader, r.who.wg);
                // The write's counter: the one stores count on.
                let counter = &self.facts.counter_names[self.facts.store_counter];
                let msg = format!(
                    "wave {} of WG {} (rank {}) `{}` read {}[{first}] stale: wave {} of WG {} (rank {})'s `{}` was not waited for ({counter}; and a barrier, from another wave) before its workgroup's `{observed}`, which this workgroup observed - the flag may be performed first, the data late",
                    w.wid, w.wgx, self.rank, ins.text, self.mem.bufs[buf].name, r.who.wave, r.who.wgx, r.who.rank, r.text
                );
                self.reports.findings.push(crate::Finding {
                    kind: Kind::GlobalRaceUnverified,
                    site: Some(crate::Site {
                        index: self.pc,
                        offset: None,
                        text: ins.text.clone(),
                        line: (ins.line > 0).then_some(ins.line),
                        rank: self.rank,
                        workgroup: w.wgid,
                        wave: w.wid,
                        lanes: None,
                    }),
                    detail: crate::Detail {
                        hw: None,
                        address: None,
                        buffer: Some(self.mem.bufs[buf].name.clone()),
                        offset: Some(first),
                        bytes: Some(served.bytes.len() as u64),
                        other: Some(format!(
                            "wave {} of WG {} (rank {}) `{}`",
                            r.who.wave, r.who.wgx, r.who.rank, r.text
                        )),
                    },
                    message: msg.clone(),
                });
                self.mem.flight.events.push(msg);
                w.progress += 1;
            }
            self.mem.flight.observe(reader, buf, offs);
        }
        Ok((data, tags))
    }

    /// The synchronisation scope an encoding names (`rmw`: an atomic's):
    /// on gfx12 the scope field (CU: the workgroup in CU mode, the wave in
    /// WGP mode; SE: the workgroup; DEV: the agent; SYS: the system); on
    /// CDNA the rule's tables (an RMW's `sc0` selects its return).
    pub(super) fn sync_level(&self, ins: &Ins, rmw: bool, split_l0: bool) -> Level {
        let rule = &self.facts.scope;
        let code = rule.code_of(&field_value(ins));
        if self.facts.has_a {
            return rule.scope(code, rmw);
        }
        match code {
            0 if split_l0 => Level::Wave,
            0 | 1 => Level::Workgroup,
            2 => Level::Agent,
            _ => Level::System,
        }
    }

    /// This instruction's access in the race shadow (made at its first
    /// touch of memory; `rmw`: an atomic read-modify-write).
    fn access_id(&mut self, w: &Wave, ins: &Ins, write: bool, rmw: bool) -> u32 {
        if let Some(id) = self.cur_access {
            return id;
        }
        let key = (self.rank, self.wg.serial, w.wid);
        let scalar = ins.kind == "smem";
        let (split, plain_data) = {
            let r = self.mem.races.as_ref().expect("race shadow");
            (r.split_l0, r.plain_data)
        };
        let scope = self.sync_level(ins, rmw, split);
        let width = access_width(&ins.canon);
        let code = self.facts.scope.code_of(&field_value(ins));
        let races = self.mem.races.as_mut().expect("race shadow");
        let mut a = super::grace::Access::new(key, races.launch_of(self.rank), self.epoch, self.pc);
        a.write = write;
        a.rmw = rmw;
        a.maybe_atomic = !rmw && !scalar && !plain_data && width <= 8;
        a.scalar = scalar;
        a.width = width;
        a.scope = scope;
        a.bypass_l0 = !self.facts.has_a && !scalar && !write && code >= 1;
        a.sync_at = races.synced(key);
        a.wsync_at = races.wave_synced(key);
        a.inv = (w.vinv_epoch, w.sinv_epoch);
        a.ds_at = races.ds_count(key);
        if races.hb {
            a.clock = races.tick(key);
            a.sfresh = races.scalar_fresh(key);
        }
        let id = races.begin(a);
        self.cur_access = Some(id);
        id
    }

    /// The race shadow's check of this instruction's access to bytes
    /// `offs` of buffer `buf` (`new`: a store's bytes, for equal-value
    /// writes): a definite race is an error, an undecided one a finding.
    #[allow(clippy::too_many_arguments)]
    fn race(
        &mut self,
        w: &Wave,
        ins: &Ins,
        buf: usize,
        offs: &[u64],
        write: bool,
        atomic: bool,
        new: Option<&[u8]>,
    ) -> Result<(), EmuError> {
        self.fresh(w, ins, buf, offs, write, atomic);
        let Some(hb) = self.mem.races.as_ref().map(|r| r.hb) else {
            return Ok(());
        };
        let key = (self.rank, self.wg.serial, w.wid);
        let id = self.access_id(w, ins, write, atomic);
        let size = self.mem.bufs[buf].size();
        let Some(races) = self.mem.races.as_mut() else {
            return Ok(());
        };
        let me = races.get(id).clone();
        // Base mode's definite criterion: an RMW or a possibly atomic store
        // of agent scope or wider may hand on what its wave (or, after a
        // barrier, its workgroup) did.
        if me.rmw || (write && me.maybe_atomic && me.scope >= Level::Agent) {
            races.sync_event(key);
        }
        if hb {
            let pending: Vec<u32> = w
                .vm_ops
                .iter()
                .map(|o| o.access)
                .filter(|&a| a != id)
                .chain(w.smem_accesses.iter().copied())
                .collect();
            races.sync(id, buf, size, offs, &pending);
        }
        let b = &self.mem.bufs[buf];
        let same = |k: usize| new.is_some_and(|n| b.data.get(offs[k] as usize) == n.get(k));
        let found = races.access(id, buf, b.size(), offs, same);
        for (a, _, ord, bf, off, why) in found {
            let x = races.get(a).clone();
            let name = &self.mem.bufs[bf].name;
            let who = |k: (usize, usize, usize)| {
                format!("wave {} of workgroup {} (rank {})", k.2, k.1, k.0)
            };
            let other = format!(
                "{} `{}`",
                who(x.key),
                self.texts.get(x.pc).map_or("?", String::as_str)
            );
            let kind = match (x.write, write) {
                (true, true) => "write after write",
                (true, false) => "read after write",
                _ => "write after read",
            };
            if ord == super::grace::Order::Definite {
                return Err(EmuError::new(
                    Some(Cause::Fault),
                    format!(
                        "{} `{}` and {other} access {name}[{off}] unordered ({kind}): {why}",
                        who(key),
                        ins.text
                    ),
                )
                .with_kind(Kind::GlobalRace)
                .with_detail(crate::Detail {
                    hw: None,
                    address: None,
                    buffer: Some(name.clone()),
                    offset: Some(off),
                    bytes: None,
                    other: Some(other),
                }));
            }
            if races.first_report(x.pc, self.pc) {
                self.reports.findings.push(crate::Finding {
                    kind: Kind::GlobalRaceUnverified,
                    site: Some(crate::Site {
                        index: self.pc,
                        offset: None,
                        text: ins.text.clone(),
                        line: (ins.line > 0).then_some(ins.line),
                        rank: self.rank,
                        workgroup: w.wgid,
                        wave: w.wid,
                        lanes: None,
                    }),
                    detail: crate::Detail {
                        hw: None,
                        address: None,
                        buffer: Some(name.clone()),
                        offset: Some(off),
                        bytes: None,
                        other: Some(other.clone()),
                    },
                    message: format!(
                        "{} `{}` and {other} access {name}[{off}] ({kind}) undecided: {why}",
                        who(key),
                        ins.text
                    ),
                });
            }
        }
        Ok(())
    }

    /// A fresh buffer (`Buffer.written`): a read (a load, an atomic) of a
    /// byte nothing wrote since the buffer was allocated is an
    /// `uninitialized_read` finding (not fatal), once per instruction and
    /// buffer; a store or atomic marks its bytes written.
    fn fresh(&mut self, w: &Wave, ins: &Ins, buf: usize, offs: &[u64], write: bool, atomic: bool) {
        let Some(wr) = self.mem.bufs[buf].written.as_ref() else {
            return;
        };
        if !write || atomic {
            let unwritten: Vec<u64> = offs.iter().copied().filter(|&o| wr.get(o) == 0).collect();
            let name = self.mem.bufs[buf].name.clone();
            let pc = self.pc;
            let dup = self.reports.findings.iter().any(|f| {
                f.kind == Kind::UninitializedRead
                    && f.site.as_ref().is_some_and(|s| s.index == pc)
                    && f.detail.buffer.as_deref() == Some(name.as_str())
            });
            if let (Some(&first), false) = (unwritten.first(), dup) {
                let what = if atomic { "an atomic reads" } else { "reads" };
                self.reports.findings.push(crate::Finding {
                    kind: Kind::UninitializedRead,
                    site: Some(crate::Site {
                        index: pc,
                        offset: None,
                        text: ins.text.clone(),
                        line: (ins.line > 0).then_some(ins.line),
                        rank: self.rank,
                        workgroup: w.wgid,
                        wave: w.wid,
                        lanes: None,
                    }),
                    detail: crate::Detail {
                        hw: None,
                        address: Some(self.mem.bufs[buf].base + first),
                        buffer: Some(name.clone()),
                        offset: Some(first),
                        bytes: Some(unwritten.len() as u64),
                        other: None,
                    },
                    message: format!(
                        "wave {} `{}`: {what} {name}[{first}] ({} bytes) that nothing wrote since the \
                         buffer was allocated (on the GPU: whatever was there before)",
                        w.wid,
                        ins.text,
                        unwritten.len()
                    ),
                });
            }
        }
        if write {
            if let Some(wr) = self.mem.bufs[buf].written.as_mut() {
                for &o in offs {
                    wr.set(o, 1);
                }
            }
        }
    }

    /// A `buffer_range_short` finding (not fatal), once per instruction: lane
    /// elements past the descriptor's num_records whose addresses lie in the
    /// allocation that starts at the descriptor's base, within the size asked
    /// for (a descriptor over part of an allocation, a slice or one expert's
    /// rows, masks by its range on purpose; an allocation's rounding up to
    /// 16 bytes is no data). `addrs[l]` is base + `offs[l]`.
    #[allow(clippy::too_many_arguments)]
    fn range_short(
        &mut self,
        w: &Wave,
        ins: &Ins,
        addrs: &[u64],
        offs: &[u64; MAX_W],
        num: u64,
        n: u64,
        elem: u64,
    ) {
        if !self.buffer_range {
            return;
        }
        let pc = self.pc;
        if self.reports.findings.iter().any(|f| {
            f.kind == Kind::BufferRangeShort && f.site.as_ref().is_some_and(|s| s.index == pc)
        }) {
            return;
        }
        for l in active(w.exec, w.w) {
            let base = addrs[l].wrapping_sub(offs[l]);
            let Some((bi, 0)) = self.mem.resolve(base) else {
                continue;
            };
            for k in (0..n).step_by(elem as usize) {
                if offs[l] + k + elem <= num {
                    continue;
                }
                let Some((b2, off)) = self.mem.resolve(addrs[l] + k) else {
                    continue;
                };
                if b2 != bi || self.mem.bufs[bi].requested <= off {
                    continue;
                }
                let name = self.mem.bufs[bi].name.clone();
                self.reports.findings.push(crate::Finding {
                    kind: Kind::BufferRangeShort,
                    site: Some(crate::Site {
                        index: pc,
                        offset: None,
                        text: ins.text.clone(),
                        line: (ins.line > 0).then_some(ins.line),
                        rank: self.rank,
                        workgroup: w.wgid,
                        wave: w.wid,
                        lanes: Some(1 << l),
                    }),
                    detail: crate::Detail {
                        hw: None,
                        address: Some(addrs[l] + k),
                        buffer: Some(name.clone()),
                        offset: Some(off),
                        bytes: Some(elem),
                        other: None,
                    },
                    message: format!(
                        "wave {} lane {l} `{}`: byte {} past the descriptor's num_records ({num}) is still \
                         inside {name} (offset {off} of {} bytes): the access is dropped (a read gives \
                         zero), but the range looks shorter than the buffer (a truncated or short size?)",
                        w.wid,
                        ins.text,
                        offs[l] + k,
                        self.mem.bufs[bi].data.len()
                    ),
                });
                return;
            }
        }
    }

    /// A `same_address_store` finding (not fatal) for this store, once per
    /// instruction: lanes `mask` write different values to the byte at
    /// `offset` (of `buffer`, or LDS).
    fn same_address_store(
        &mut self,
        w: &Wave,
        ins: &Ins,
        buffer: Option<String>,
        offset: u64,
        mask: u64,
    ) {
        let pc = self.pc;
        let dup = self.reports.findings.iter().any(|f| {
            f.kind == Kind::SameAddressStore && f.site.as_ref().is_some_and(|s| s.index == pc)
        });
        if dup {
            return;
        }
        let place = buffer
            .as_ref()
            .map_or_else(|| "LDS".to_owned(), Clone::clone);
        let lanes: Vec<String> = (0..64)
            .filter(|l| mask >> l & 1 != 0)
            .map(|l| l.to_string())
            .collect();
        self.reports.findings.push(crate::Finding {
            kind: Kind::SameAddressStore,
            site: Some(crate::Site {
                index: pc,
                offset: None,
                text: ins.text.clone(),
                line: (ins.line > 0).then_some(ins.line),
                rank: self.rank,
                workgroup: w.wgid,
                wave: w.wid,
                lanes: Some(mask),
            }),
            detail: crate::Detail {
                hw: None,
                address: None,
                buffer,
                offset: Some(offset),
                bytes: None,
                other: None,
            },
            message: format!(
                "wave {} `{}`: lanes {} write different values to {place}[{offset}]; the highest active lane's is kept",
                w.wid,
                ins.text,
                lanes.join(", ")
            ),
        });
    }

    /// Records a global write before its bytes change.
    #[allow(clippy::too_many_arguments)]
    fn record_write(
        &mut self,
        w: &Wave,
        ins: &Ins,
        buf: usize,
        offs: Vec<u64>,
        atomic: bool,
        publisher: bool,
        performed: bool,
    ) -> usize {
        let who = self.writer(w);
        let frontier = self.frontier(w);
        let b = &self.mem.bufs[buf];
        let write = Write {
            who,
            frontier,
            buf,
            bytes: offs,
            data: &b.data,
            tags: &b.tags,
            text: &ins.text,
            atomic,
            publisher,
            performed,
            serial: self.serial,
        };
        self.mem.flight.write(write)
    }
}

/// Lanes of one store writing different values to one byte: the first such
/// byte and the lanes involved, from `(lane, offset, value)` in store order.
fn same_address(writes: impl Iterator<Item = (usize, u64, u8)>) -> Option<(u64, u64)> {
    let mut seen: crate::fastmap::HashMap<u64, (usize, u8)> = crate::fastmap::HashMap::default();
    let (mut first, mut mask) = (None, 0u64);
    for (l, o, v) in writes {
        if let Some(&(pl, pv)) = seen.get(&o) {
            if pl != l && pv != v {
                first.get_or_insert(o);
                mask |= 1 << pl | 1 << l;
            }
        }
        seen.insert(o, (l, v));
    }
    first.map(|o| (o, mask))
}

/// The per-lane global addresses of a global op: (vaddr operand, saddr
/// operand) plus the signed `offset`.
fn global_addrs(
    w: &Wave,
    ins: &Ins,
    vaddr: &Operand,
    saddr: Option<&Operand>,
) -> Result<[u64; MAX_W], EmuError> {
    let off = int_field(ins, "offset", 0) as i64;
    let mut out = [0u64; MAX_W];
    let lo = w.vread(vaddr, 0)?;
    let base = match saddr {
        Some(o) if !matches!(&o.base, Base::Reg(f, _, _) if f == "off" || f == "null") => {
            Some(w.sread64(o)?)
        }
        _ => None,
    };
    match base {
        Some(b) => {
            for l in 0..w.w {
                out[l] = b.wrapping_add(u64::from(lo.v[l])).wrapping_add(off as u64);
            }
        }
        None => {
            let hi = w.vread(vaddr, 1)?;
            for l in 0..w.w {
                let a = u64::from(lo.v[l]) | u64::from(hi.v[l]) << 32;
                out[l] = a.wrapping_add(off as u64);
            }
        }
    }
    Ok(out)
}

/// The memory addresses of a scratch access (CDNA4 10.5:
/// `flat_scratch.addr + swizzle(V/SGPR_offset + inst_offset, threadID)`): each lane's private
/// offset, the VGPR offset (none: `off`) plus the SGPR offset plus the
/// instruction's, into its own `private_bytes` (the descriptor's
/// `.amdhsa_private_segment_fixed_size`). The private bytes are a memory
/// buffer per wave, allocated at its first scratch access; an offset past
/// the segment is the program's fault.
fn scratch_addrs(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    n: u32,
    vaddr: usize,
) -> Result<[u64; MAX_W], EmuError> {
    let ops = &ins.operands;
    let off = int_field(ins, "offset", 0) as i64;
    let size = u64::from(w.private_bytes);
    if size == 0 {
        return Err(fault(format!(
            "wave {} {}: a scratch access, with no private segment (.amdhsa_private_segment_fixed_size 0)",
            w.wid, ins.text
        )));
    }
    let is_off = |o: Option<&Operand>| {
        o.is_none_or(|o| matches!(&o.base, Base::Reg(f, _, _) if f == "off" || f == "null"))
    };
    let v = if is_off(ops.get(vaddr)) {
        None
    } else {
        Some(w.vread(&ops[vaddr], 0)?)
    };
    let s = if is_off(ops.get(2)) {
        0
    } else {
        w.sread(&ops[2])? as u32
    };
    let mut offs = [0i64; MAX_W];
    for (l, o) in offs.iter_mut().enumerate().take(w.w) {
        *o = i64::from(v.as_ref().map_or(0, |v| v.v[l]).wrapping_add(s)) + off;
    }
    private_addrs(e, w, ins, &offs, n)
}

/// The memory addresses of each active lane's private offsets: its own
/// `private_bytes`, a buffer per wave allocated at its first private
/// access; an offset past the segment is the program's fault.
fn private_addrs(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    offs: &[i64; MAX_W],
    n: u32,
) -> Result<[u64; MAX_W], EmuError> {
    let size = u64::from(w.private_bytes);
    if size == 0 {
        return Err(fault(format!(
            "wave {} {}: a private access, with no private segment (.amdhsa_private_segment_fixed_size 0)",
            w.wid, ins.text
        )));
    }
    let base = match w.private_base {
        Some(b) => b,
        None => {
            let name = format!("private wg{} wave{}", w.wg, w.wid);
            let idx = e
                .mem
                .alloc(&name, size * w.w as u64, true, 0, Default::default())?;
            let b = e.mem.bufs[idx].base;
            w.private_base = Some(b);
            b
        }
    };
    let mut out = [0u64; MAX_W];
    for l in 0..w.w {
        let o = offs[l];
        if w.exec >> l & 1 != 0 && (o < 0 || o as u64 + u64::from(n) > size) {
            return Err(oob(format!(
                "wave {} {}: lane {l}'s private offset {o} (+{n}) is past its {size}-byte private segment",
                w.wid, ins.text
            )));
        }
        out[l] = base + l as u64 * size + o.max(0) as u64;
    }
    Ok(out)
}

/// Where a flat address lands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Aperture {
    Global,
    Shared,
    Private,
}

/// A flat op's per-lane addresses and the one aperture its active lanes
/// fall in (each aperture is 4 GiB from its base); private addresses as
/// the lanes' private memory. Lanes in different apertures, and flat
/// access to LDS, are not modelled.
fn flat_addrs(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    vaddr: &Operand,
    n: u32,
) -> Result<([u64; MAX_W], Aperture), EmuError> {
    let addrs = global_addrs(w, ins, vaddr, None)?;
    let Some((shared, private)) = w.apertures else {
        return Ok((addrs, Aperture::Global));
    };
    let of = |a: u64| {
        if a >> 32 == shared >> 32 {
            Aperture::Shared
        } else if a >> 32 == private >> 32 {
            Aperture::Private
        } else {
            Aperture::Global
        }
    };
    let mut seen = None;
    for l in active(w.exec, w.w) {
        let ap = of(addrs[l]);
        if seen.is_some_and(|s| s != ap) {
            return Err(limit(format!(
                "{}: lanes of one flat access in different apertures are not modelled",
                ins.text
            )));
        }
        seen = Some(ap);
    }
    match seen.unwrap_or(Aperture::Global) {
        Aperture::Global => Ok((addrs, Aperture::Global)),
        Aperture::Shared => Err(limit(format!(
            "{}: a flat access to LDS is not modelled",
            ins.text
        ))),
        Aperture::Private => {
            let mut offs = [0i64; MAX_W];
            for l in 0..w.w {
                offs[l] = (addrs[l] & 0xFFFF_FFFF) as i64;
            }
            Ok((private_addrs(e, w, ins, &offs, n)?, Aperture::Private))
        }
    }
}

/// A buffer descriptor's (base, num_records) and the per-lane offsets.
fn buffer_addrs(
    w: &Wave,
    ins: &Ins,
    voff: &Operand,
    desc: &Operand,
    soff: Option<&Operand>,
) -> Result<(u64, u64, [u64; MAX_W]), EmuError> {
    let Base::Reg(f, r, _) = &desc.base else {
        return Err(fault(format!(
            "{}: a buffer descriptor must be SGPRs",
            ins.text
        )));
    };
    if f != "s" {
        return Err(fault(format!(
            "{}: a buffer descriptor must be SGPRs",
            ins.text
        )));
    }
    // `off` and `null` as soffset both read 0: no scalar read.
    let soff = soff.filter(|o| !matches!(&o.base, Base::Reg(f, _, _) if f == "off" || f == "null"));
    let r = *r as usize;
    let d: Vec<u32> = (0..4)
        .map(|k| w.s.get(r + k).copied().unwrap_or(POISON))
        .collect();
    // An index term (idxen): the index from VADDR, the offset (offen) from
    // VADDR+1; linear addressing only (CDNA4 guide 9.1.5: stride * index +
    // offset; a structured buffer's range check is index >= num_records).
    let idxen = ins
        .field("idxen")
        .is_some_and(|f| !matches!(f, crate::Field::Int(0)));
    let stride = u64::from(d[1] >> 16 & 0x3FFF);
    if idxen {
        let swizzle = d[1] >> 31 & 1 != 0;
        let add_tid = d[3] >> 23 & 1 != 0;
        if swizzle || add_tid || stride == 0 {
            return Err(limit(format!(
                "{}: idxen with a swizzled, add-tid or stride-0 descriptor is not modelled",
                ins.text
            )));
        }
    }
    let offen = ins.field("offen").is_some();
    let index = if idxen { Some(w.vread(voff, 0)?) } else { None };
    let v = if offen {
        Some(w.vread(voff, u32::from(idxen))?)
    } else {
        None
    };
    let any = w.exec != 0;
    if any {
        let poison_desc = d.contains(&POISON);
        let so = match soff {
            Some(o) => w.sread(o)? as u32,
            None => 0,
        };
        let poison_soff =
            matches!(soff.map(|o| &o.base), Some(Base::Reg(f, _, _)) if f == "s") && so == POISON;
        let poison_lane = v
            .iter()
            .chain(index.iter())
            .any(|v| (0..w.w).any(|l| w.exec >> l & 1 != 0 && v.v[l] == POISON));
        if poison_desc || poison_soff || poison_lane {
            let which = if poison_desc {
                format!("its descriptor s[{r}:{}]", r + 3)
            } else if poison_soff {
                "its soffset".to_owned()
            } else {
                "a lane's voffset".to_owned()
            };
            return Err(fault(format!(
                "wave {} {}: {which} holds a register no instruction wrote (on the GPU: what the last kernel left)",
                w.wid, ins.text
            ))
            .with_kind(Kind::UninitializedRead));
        }
    }
    let base = u64::from(d[0]) | u64::from(d[1] & 0xFFFF) << 32;
    let num = u64::from(d[2]);
    let so = match soff {
        Some(o) => u64::from(w.sread(o)? as u32),
        None => 0,
    };
    let fo = int_field(ins, "offset", 0) as u64;
    let mut out = [0u64; MAX_W];
    for (l, o) in out.iter_mut().enumerate().take(w.w) {
        *o = v.as_ref().map_or(0, |v| u64::from(v.v[l])) + fo + so;
    }
    if let Some(index) = index {
        // In range by index: the byte check passes for any offset under the
        // (unreachable) limit; a lane past num_records sits at the limit.
        const ALL: u64 = 1 << 62;
        for (l, o) in out.iter_mut().enumerate().take(w.w) {
            let i = u64::from(index.v[l]);
            *o = if i < num { *o + stride * i } else { ALL };
        }
        return Ok((base, ALL, out));
    }
    Ok((base, num, out))
}

fn bufs_of(lanes: &[Option<(usize, u64)>]) -> Vec<usize> {
    let mut b: Vec<usize> = lanes.iter().flatten().map(|x| x.0).collect();
    b.sort_unstable();
    b.dedup();
    b
}

/// A vector-memory op: loads, stores, atomics, cache control. `Ok(false)`
/// when `canon` is none of them.
#[allow(clippy::too_many_lines)]
pub fn vmem(e: &mut Exec<'_>, w: &mut Wave, ins: &Ins, canon: &str) -> Result<bool, EmuError> {
    let mut parts: Vec<&str> = canon.split('.').collect();
    // A target whose vector cache bits are sc0 / sc1 (gfx942, gfx950) has no
    // `glc` / `slc` / `dlc` there (LLVM refuses them; `glc` stays SMEM's).
    if matches!(
        parts.first(),
        Some(&("global" | "buffer" | "flat" | "scratch"))
    ) && e.facts.scope.code.iter().any(|(f, _)| *f == "sc0")
    {
        if let Some(f) = ["glc", "slc", "dlc"]
            .into_iter()
            .find(|f| ins.field(f).is_some())
        {
            return Err(fault(format!(
                "{}: `{f}` is no cache bit of this target's vector memory (sc0, sc1, nt)",
                ins.text
            )));
        }
    }
    // The race shadow: cache write-backs / invalidates may synchronise; an
    // invalidate of scope SE or wider refreshes the L0 (at issue: later
    // loads do not pass it); a write-back is an access whose retirement
    // lets a release cover what was issued before it.
    let maint = match parts.as_slice() {
        ["global", op @ ("wb" | "inv" | "wbinv")] => Some(*op),
        _ => None,
    };
    if let (Some(op), Some(split)) = (maint, e.mem.races.as_ref().map(|r| r.split_l0)) {
        let key = (e.rank, e.wg.serial, w.wid);
        let s = e.sync_level(ins, false, split);
        let code = e.facts.scope.code_of(&field_value(ins));
        let epoch = e.epoch;
        let pc = e.pc;
        let r = e.mem.races.as_mut().expect("race shadow");
        r.sync_event(key);
        if op != "wb" {
            if code >= 1 {
                w.vinv_epoch = epoch;
            }
            r.invalidate(key, s);
        }
        if op != "inv" && r.hb {
            let mut a = super::grace::Access::new(key, r.launch_of(key.0), epoch, pc);
            a.clock = r.tick(key);
            let id = r.begin(a);
            r.writeback(key, id, s);
            e.cur_access = Some(id);
        }
    }
    let ops = &ins.operands;
    let is_lds = has(ins, "lds");
    let d16 = if is_lds { None } else { d16_load(&mut parts) };
    let old = match d16 {
        Some(_) => Some(w.vread(&ops[0], 0)?),
        None => None,
    };
    match parts.as_slice() {
        ["global", "load", "lds", last] => {
            let Some((n, signed)) = width(last).filter(|(n, _)| matches!(*n, 1 | 2 | 4 | 12 | 16))
            else {
                return Ok(false);
            };
            let addrs = global_addrs(w, ins, &ops[0], ops.get(1))?;
            load_lds(e, w, ins, &addrs, n, signed, None)?;
        }
        ["global", "load", "tr", "b128"] => load_tr_b128(e, w, ins)?,
        ["global", "load", last] => {
            let Some((n, signed)) = width(last) else {
                return Ok(false);
            };
            let addrs = global_addrs(w, ins, &ops[1], ops.get(2))?;
            load(e, w, ins, &addrs, n, signed, None, &ops[0])?;
        }
        ["buffer", "load", last] if is_lds => {
            let Some((n, signed)) = width(last).filter(|(n, _)| matches!(*n, 1 | 2 | 4 | 12 | 16))
            else {
                return Ok(false);
            };
            let (base, num, offs) = buffer_addrs(w, ins, &ops[0], &ops[1], ops.get(2))?;
            let mut addrs = [0u64; MAX_W];
            for l in 0..w.w {
                addrs[l] = base.wrapping_add(offs[l]);
            }
            load_lds(e, w, ins, &addrs, n, signed, Some((num, offs)))?;
        }
        ["buffer", "load", last] => {
            let Some((n, signed)) = width(last) else {
                return Ok(false);
            };
            let (base, num, offs) = buffer_addrs(w, ins, &ops[1], &ops[2], ops.get(3))?;
            let mut addrs = [0u64; MAX_W];
            for l in 0..w.w {
                addrs[l] = base.wrapping_add(offs[l]);
            }
            load(e, w, ins, &addrs, n, signed, Some((num, offs)), &ops[0])?;
        }
        ["global", "store", last] => {
            let Some((n, _)) = width(last) else {
                return Ok(false);
            };
            let addrs = global_addrs(w, ins, &ops[0], ops.get(2))?;
            store(e, w, ins, &addrs, n, None, &ops[1])?;
        }
        // CDNA4 GLOBAL_STORE_SHORT_D16_HI / GLOBAL_STORE_BYTE_D16_HI
        // (canon `global.store.d16.hi.b16` / `.b8`): the data from bits
        // 31:16 (RDNA4: GLOBAL_STORE_D16_HI_B16 / _B8).
        ["global", "store", "d16", "hi", last] | ["global", "store", last, "d16", "hi"] => {
            let Some((n, _)) = width(last).filter(|(n, _)| *n <= 2) else {
                return Ok(false);
            };
            let addrs = global_addrs(w, ins, &ops[0], ops.get(2))?;
            store_from(e, w, ins, &addrs, n, None, &ops[1], 2)?;
        }
        ["buffer", "store", last] => {
            let Some((n, _)) = width(last) else {
                return Ok(false);
            };
            let (base, num, offs) = buffer_addrs(w, ins, &ops[1], &ops[2], ops.get(3))?;
            let mut addrs = [0u64; MAX_W];
            for l in 0..w.w {
                addrs[l] = base.wrapping_add(offs[l]);
            }
            store(e, w, ins, &addrs, n, Some((num, offs)), &ops[0])?;
        }
        ["global", "atomic", "pk", "add", "bf16"] => float_add(e, w, ins, FloatAdd::PkBf16, true)?,
        ["global", "atomic", "pk", "add", "f16"] => float_add(e, w, ins, FloatAdd::PkF16, true)?,
        ["global", "atomic", rest @ ..] => {
            let op = rest.join(".");
            atomic(e, w, ins, &op)?;
        }
        ["scratch", op @ ("load" | "store"), last] => {
            let Some((n, signed)) = width(last) else {
                return Ok(false);
            };
            let store = *op == "store";
            let addrs = scratch_addrs(e, w, ins, n, usize::from(!store))?;
            if store {
                store_from(e, w, ins, &addrs, n, None, &ops[1], 0)?;
            } else {
                load(e, w, ins, &addrs, n, signed, None, &ops[0])?;
            }
        }
        // Flat ops: by the aperture the address falls in (flat_addrs).
        ["flat", op @ ("load" | "store"), last] => {
            let Some((n, signed)) = width(last) else {
                return Ok(false);
            };
            let store = *op == "store";
            let (addrs, _) = flat_addrs(e, w, ins, &ops[usize::from(!store)], n)?;
            if store {
                store_from(e, w, ins, &addrs, n, None, &ops[1], 0)?;
            } else {
                load(e, w, ins, &addrs, n, signed, None, &ops[0])?;
            }
        }
        ["flat", "store", "d16", "hi", last] | ["flat", "store", last, "d16", "hi"] => {
            let Some((n, _)) = width(last).filter(|(n, _)| *n <= 2) else {
                return Ok(false);
            };
            let (addrs, _) = flat_addrs(e, w, ins, &ops[0], n)?;
            store_from(e, w, ins, &addrs, n, None, &ops[1], 2)?;
        }
        ["flat", "atomic", rest @ ..] => {
            let vaddr = if ops.len() == 3 { &ops[1] } else { &ops[0] };
            let (_, ap) = flat_addrs(e, w, ins, vaddr, 4)?;
            if ap != Aperture::Global {
                return Err(limit(format!(
                    "{}: a flat atomic to private memory is not modelled",
                    ins.text
                )));
            }
            // The global form's operands: SADDR `off` after the rest.
            let mut g = ins.clone();
            g.operands.push(Operand {
                base: Base::Reg("off".into(), 0, 1),
                neg: false,
                abs: false,
            });
            atomic(e, w, &g, &rest.join("."))?;
        }
        ["buffer", "atomic", "pk", "add", "bf16"] => buffer_float_add(e, w, ins, FloatAdd::PkBf16)?,
        ["buffer", "atomic", "pk", "add", "f16"] => buffer_float_add(e, w, ins, FloatAdd::PkF16)?,
        ["buffer", "atomic", "add", "f32"] => buffer_float_add(e, w, ins, FloatAdd::F32)?,
        ["buffer", "atomic", rest @ ..] if !rest.iter().any(|p| p.starts_with('f')) => {
            atomic_of(e, w, ins, &rest.join("."), true)?;
        }
        // A write-back reaches the L2 from the rule's code; it counts as
        // a store where the rule says so. An invalidate likewise, as a
        // load; global_wbinv is the two.
        ["global", op @ ("wb" | "inv" | "wbinv")] => {
            let rule = e.facts.scope;
            let code = rule.code_of(&field_value(ins));
            let site = e.site(w);
            if *op != "inv" {
                if rule.maintenance_counted {
                    e.vm_issue(w, true, Vec::new());
                }
                let l2 = rule.writeback_l2.is_none_or(|from| code >= from);
                if let (true, Some(s)) = (l2, &mut e.mem.scope) {
                    s.writeback(site);
                }
            }
            if *op != "wb" {
                if rule.maintenance_counted {
                    e.vm_issue(w, false, Vec::new());
                }
                let l2 = code >= rule.invalidate_l2;
                if let (true, Some(s)) = (l2, &mut e.mem.scope) {
                    s.invalidate(site);
                }
            }
        }
        _ => return Ok(false),
    }
    if let (Some(hi), Some(old)) = (d16, old) {
        d16_merge(w, &ops[0], &old, hi)?;
    }
    Ok(true)
}

/// A d16 load's half (true: the high one), its `d16` and `hi` parts taken
/// out of `parts` so the plain load's arm runs it; none for any other op.
fn d16_load(parts: &mut Vec<&str>) -> Option<bool> {
    if parts.len() < 4 || parts[1] != "load" || parts[2] != "d16" {
        return None;
    }
    parts.remove(2);
    let hi = parts[2] == "hi";
    if hi {
        parts.remove(2);
    }
    (parts.len() == 3 && matches!(parts[2], "b16" | "u8" | "i8")).then_some(hi)
}

/// The d16 merge of a load's result (RDNA4 ISA guide
/// BUFFER_LOAD_D16_{B16,U8,I8} and their `_HI` forms, Table 51 "writes
/// only 16 bits"): the load wrote its 16-bit value (zero- or sign-extended
/// from a byte) into the low half; it moves to half `hi`, and the other half
/// keeps the register's value and tags from before the load. Out-of-range
/// lanes load 0 into their half; inactive lanes are unwritten.
fn d16_merge(w: &mut Wave, dst: &Operand, old: &Src, hi: bool) -> Result<(), EmuError> {
    let new = w.vread(dst, 0)?;
    let mut out = [0u32; MAX_W];
    let mut tags = vec![[0 as Tag; 4]; w.w];
    for l in 0..w.w {
        let (v, nt, ot) = (new.v[l] & 0xFFFF, new.tag(l), old.tag(l));
        (out[l], tags[l]) = if hi {
            (old.v[l] & 0xFFFF | v << 16, [ot[0], ot[1], nt[0], nt[1]])
        } else {
            (old.v[l] & 0xFFFF_0000 | v, [nt[0], nt[1], ot[2], ot[3]])
        };
    }
    let tagged = old.tagged || new.tagged;
    let exec = w.exec;
    w.vwrite(dst, 0, &out, tagged.then_some(&tags), exec)
}

#[allow(clippy::too_many_arguments)]
fn load(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    addrs: &[u64],
    n: u32,
    signed: bool,
    range: Option<(u64, [u64; MAX_W])>,
    dst: &Operand,
) -> Result<(), EmuError> {
    let wn = w.w;
    let exec = w.exec;
    let dwords = n.div_ceil(4) as usize;
    let mut vals = vec![[0u32; MAX_W]; dwords];
    let mut tags = vec![[[0 as Tag; 4]; MAX_W]; dwords];
    let mut tagged = false;
    // Per lane, the in-range elements (per dword, per element for sub-dword).
    let elem = n.min(4) as u64;
    if let Some((num, offs)) = &range {
        let (num, offs) = (*num, *offs);
        e.range_short(w, ins, addrs, &offs, num, u64::from(n), elem);
    }
    let in_range = |l: usize, k: u64| -> bool {
        match &range {
            Some((num, offs)) => offs[l] + k + elem <= *num,
            None => true,
        }
    };
    let mut lanes: Vec<Option<(usize, u64)>> = vec![None; wn];
    for l in active(exec, wn) {
        // the in-range elements, a prefix: only those bytes are fetched
        let span = (0..n as u64)
            .step_by(elem as usize)
            .filter(|&k| in_range(l, k))
            .map(|k| k + elem)
            .max();
        if let Some(span) = span {
            lanes[l] = Some(e.mem.access(addrs[l], span, false)?);
        }
    }
    let bufs = bufs_of(&lanes);
    if range.is_none() {
        e.check_ipc(ins, &bufs, Some(false))?;
    }
    for &b in &bufs {
        let mut offs: Vec<u64> = Vec::new();
        for l in 0..wn {
            if let Some((bb, o)) = lanes[l] {
                if bb == b {
                    for k in 0..n as u64 {
                        if in_range(l, k - k % elem) {
                            offs.push(o + k);
                        }
                    }
                }
            }
        }
        let uncached = e.mem.bufs[b].uncached();
        let lvl = level(e, ins, false, uncached);
        let site = e.site(w);
        let size = e.mem.bufs[b].data.len();
        let name = e.mem.bufs[b].name.clone();
        if let (false, Some(s)) = (uncached, &mut e.mem.scope) {
            s.load(b, size, &name, &offs, lvl, site, &ins.text)?;
        }
        e.mem.count(
            b,
            offs.first().copied().unwrap_or(0),
            offs.len() as u64,
            0,
            e.rank,
        );
        let (data, t) = e.read_global(w, ins, b, &offs)?;
        let mut k = 0;
        for l in 0..wn {
            if let Some((bb, _)) = lanes[l] {
                if bb != b {
                    continue;
                }
                for j in 0..n as usize {
                    if !in_range(l, (j as u64) - (j as u64) % elem) {
                        continue;
                    }
                    let (d, byte) = (j / 4, j % 4);
                    vals[d][l] |= u32::from(data[k]) << (8 * byte);
                    tags[d][l][byte] = t[k];
                    tagged |= t[k] != 0;
                    k += 1;
                }
                if n < 4 && signed {
                    let bits = 8 * n;
                    let v = vals[0][l];
                    vals[0][l] = (((v << (32 - bits)) as i32) >> (32 - bits)) as u32;
                }
            }
        }
    }
    for d in 0..dwords {
        wn_write(
            w,
            dst,
            d as u32,
            &vals[d],
            tagged.then_some(&tags[d][..wn]),
            exec,
        )?;
    }
    let count = active(exec, wn).count() as u64;
    e.reports.stats.vmem_load_bytes += count * u64::from(n);
    e.vm_issue(w, false, Vec::new());
    Ok(())
}

/// RDNA4 GLOBAL_LOAD_TR_B128 (wave32): each lane's 16 bytes, eight 16-bit
/// elements, transposed within each group of eight lanes: element k of
/// lane 8g + j goes to lane 8g + k, dword j / 2, half j % 2 (measured on
/// gfx1201). The hardware ignores EXEC (measured: every lane loads and
/// is written, EXEC 0 included; the guide calls a partial EXEC undefined).
fn load_tr_b128(e: &mut Exec<'_>, w: &mut Wave, ins: &Ins) -> Result<(), EmuError> {
    if w.w != 32 {
        return Err(limit(format!("{}: wave64 is not modelled", ins.text)));
    }
    let ops = &ins.operands;
    let saved = w.exec;
    w.exec = 0xFFFF_FFFF;
    let r = (|| {
        let addrs = global_addrs(w, ins, &ops[1], ops.get(2))?;
        load(e, w, ins, &addrs, 16, false, None, &ops[0])?;
        let src: Vec<Src> = (0..4)
            .map(|d| w.vread(&ops[0], d))
            .collect::<Result<_, _>>()?;
        let tagged = src.iter().any(|s| s.tagged);
        for d in 0..4usize {
            let mut out = [0u32; MAX_W];
            let mut t = vec![[0 as Tag; 4]; 32];
            for (l, o) in out.iter_mut().enumerate().take(32) {
                let j = l % 8;
                for h in 0..2 {
                    let s = 8 * (l / 8) + 2 * d + h;
                    let half = (src[j / 2].v[s] >> (16 * (j % 2))) & 0xFFFF;
                    *o |= half << (16 * h);
                    let st = src[j / 2].tag(s);
                    t[l][2 * h] = st[2 * (j % 2)];
                    t[l][2 * h + 1] = st[2 * (j % 2) + 1];
                }
            }
            w.vwrite(
                &ops[0],
                d as u32,
                &out,
                tagged.then_some(t.as_slice()),
                0xFFFF_FFFF,
            )?;
        }
        Ok(())
    })();
    w.exec = saved;
    r
}

/// A VMEM-to-LDS DMA (`buffer_load_* ... lds` or `global_load_lds_*`):
/// reads `n` (`1`, `2`, `4`, `12`, or `16`) bytes per active lane from
/// global/buffer memory, zero- or sign-extends sub-dword values to 32 bits,
/// writes them to `LDS[m0 + offset + stride*lane ..]` (`offset` the
/// instruction's immediate, which also offsets the memory address) with a
/// 4-byte stride (16 bytes
/// for `dwordx3`/`dwordx4`), and counts on `vmcnt`. A `dwordx3` transfer
/// writes 3 dwords and leaves the 4th dword of its 16-byte slot untouched
/// (CDNA 4 ISA manual §9.1.9).
#[allow(clippy::too_many_arguments)]
fn load_lds(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    addrs: &[u64],
    n: u32,
    signed: bool,
    range: Option<(u64, [u64; MAX_W])>,
) -> Result<(), EmuError> {
    let wn = w.w;
    let mut exec = w.exec;
    let pc = e.pc;
    if exec != 0 && w.m0 == POISON {
        return Err(fault(format!(
            "wave {} {}: m0 holds a register no instruction wrote (on the GPU: what the last kernel left)",
            w.wid, ins.text
        ))
            .with_kind(Kind::UninitializedRead));
    }
    // The instruction's immediate offset moves the LDS address too (LLVM's
    // global/buffer load-to-LDS intrinsics: "imm offset (applied to both
    // global and LDS address)"). M0 gives only its low 18 bits: "LDS_offset =
    // 18-bit unsigned byte offset from M0[17:0]" (MUBUF, CDNA 4 ISA §9.1.9),
    // "LDSoffset(M0[17:2] * 4)" (FLAT, §10).
    let m0 = u64::from(w.m0)
        & if ins.text.starts_with("buffer_") {
            0x3_FFFF
        } else {
            0x3_FFFC
        };
    let m0_base = m0 + int_field(ins, "offset", 0) as u64;
    let lds_stride: u64 = if n <= 4 { 4 } else { 16 };
    let lds_written: u64 = if n <= 4 { 4 } else { u64::from(n) };
    let lds_dwords = (lds_written / 4) as usize;
    let lds_size = e.lds.size() as u64;
    // A lane whose LDS destination is outside the workgroup's LDS is masked
    // off: no read, no LDS write and no memory violation ("Memory Buffer to
    // LDS does NOT return a memory violation if the LDS address is out of
    // range, but masks off EXEC bits of threads that would go out of range",
    // §3.11; "Set the active-mask to limit buffer reads to those threads that
    // return data to a legal LDS location", §9.1.9.1). Code relies on it to
    // skip a transfer: a masked load moves M0 out of range.
    for l in active(exec, wn) {
        if m0_base + (l as u64) * lds_stride + lds_written > lds_size {
            exec &= !(1u64 << l);
        }
    }
    if exec != 0 && m0_base % 4 != 0 {
        return Err(fault(format!(
            "wave {} {}: LDS DMA m0 offset {m0_base:#x} is not 4-byte aligned",
            w.wid, ins.text
        )));
    }
    let mut vals = vec![[0u32; MAX_W]; lds_dwords];
    let mut tags = vec![[[0 as Tag; 4]; MAX_W]; lds_dwords];
    let elem = n.min(4) as u64;
    if let Some((num, offs)) = &range {
        let (num, offs) = (*num, *offs);
        e.range_short(w, ins, addrs, &offs, num, u64::from(n), elem);
    }
    let in_range = |l: usize, k: u64| -> bool {
        match &range {
            Some((num, offs)) => offs[l] + k + elem <= *num,
            None => true,
        }
    };
    let mut lanes: Vec<Option<(usize, u64)>> = vec![None; wn];
    for l in active(exec, wn) {
        // the in-range elements, a prefix: only those bytes are fetched
        let span = (0..u64::from(n))
            .step_by(elem as usize)
            .filter(|&k| in_range(l, k))
            .map(|k| k + elem)
            .max();
        if let Some(span) = span {
            lanes[l] = Some(e.mem.access(addrs[l], span, false)?);
        }
    }
    let bufs = bufs_of(&lanes);
    if range.is_none() {
        e.check_ipc(ins, &bufs, Some(false))?;
    }
    for &b in &bufs {
        let mut offs: Vec<u64> = Vec::new();
        for l in 0..wn {
            if let Some((bb, o)) = lanes[l] {
                if bb == b {
                    for k in 0..u64::from(n) {
                        if in_range(l, k - k % elem) {
                            offs.push(o + k);
                        }
                    }
                }
            }
        }
        let uncached = e.mem.bufs[b].uncached();
        let lvl = level(e, ins, false, uncached);
        let site = e.site(w);
        let size = e.mem.bufs[b].data.len();
        let name = e.mem.bufs[b].name.clone();
        if let (false, Some(s)) = (uncached, &mut e.mem.scope) {
            s.load(b, size, &name, &offs, lvl, site, &ins.text)?;
        }
        e.mem.count(
            b,
            offs.first().copied().unwrap_or(0),
            offs.len() as u64,
            0,
            e.rank,
        );
        let (data, t) = e.read_global(w, ins, b, &offs)?;
        let mut k = 0;
        for l in 0..wn {
            if let Some((bb, _)) = lanes[l] {
                if bb != b {
                    continue;
                }
                for j in 0..n as usize {
                    if !in_range(l, (j as u64) - (j as u64) % elem) {
                        continue;
                    }
                    let (d, byte) = (j / 4, j % 4);
                    vals[d][l] |= u32::from(data[k]) << (8 * byte);
                    tags[d][l][byte] = t[k];
                    k += 1;
                }
                if n < 4 && signed {
                    let bits = 8 * n;
                    let v = vals[0][l];
                    vals[0][l] = (((v << (32 - bits)) as i32) >> (32 - bits)) as u32;
                }
            }
        }
    }
    let lds_bytes: Vec<u32> = active(exec, wn)
        .flat_map(|l| {
            let a = m0_base + (l as u64) * lds_stride;
            (0..lds_written).map(move |k| (a + k) as u32)
        })
        .collect();
    let lds_vals: Vec<u8> = active(exec, wn)
        .flat_map(|l| (0..lds_written as usize).map(move |k| (l, k)))
        .map(|(l, k)| (vals[k / 4][l] >> (8 * (k % 4))) as u8)
        .collect();
    e.lds.check_write(
        w.wid,
        e.epoch,
        pc,
        &lds_bytes,
        Some(&lds_vals),
        false,
        e.texts,
        &ins.text,
    )?;
    for l in active(exec, wn) {
        let base_j = (m0_base + (l as u64) * lds_stride) as usize;
        for d in 0..lds_dwords {
            let le = vals[d][l].to_le_bytes();
            for k in 0..4 {
                e.lds.data[base_j + 4 * d + k] = le[k];
                e.lds.tags[base_j + 4 * d + k] = tags[d][l][k];
            }
        }
    }
    let count = active(exec, wn).count() as u64;
    e.reports.stats.vmem_load_bytes += count * u64::from(n);
    e.reports.stats.lds_write_bytes += lds_bytes.len() as u64;
    w.progress += 1;
    let seq = e.vm_issue(w, false, Vec::new());
    e.lds.record_vm_write(w.wid, e.epoch, pc, seq, lds_bytes);
    Ok(())
}

fn wn_write(
    w: &mut Wave,
    dst: &Operand,
    d: u32,
    vals: &[u32],
    tags: Option<&[Lane]>,
    mask: u64,
) -> Result<(), EmuError> {
    w.vwrite(dst, d, vals, tags, mask)
}

fn store(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    addrs: &[u64],
    n: u32,
    range: Option<(u64, [u64; MAX_W])>,
    data: &Operand,
) -> Result<(), EmuError> {
    store_from(e, w, ins, addrs, n, range, data, 0)
}

/// [`store`] of the data from byte `from` of its first dword (2: a d16_hi
/// store's bits 31:16).
#[allow(clippy::too_many_arguments)]
fn store_from(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    addrs: &[u64],
    n: u32,
    range: Option<(u64, [u64; MAX_W])>,
    data: &Operand,
    from: u32,
) -> Result<(), EmuError> {
    let wn = w.w;
    let exec = w.exec;
    let dwords = n.div_ceil(4) as usize;
    let mut srcs: Vec<Src> = Vec::with_capacity(dwords);
    for d in 0..dwords {
        srcs.push(w.vread(data, d as u32)?);
    }
    if from > 0 {
        let s = &mut srcs[0];
        let t: Vec<_> = (0..wn).map(|l| s.tag(l)).collect();
        for l in 0..wn {
            s.v[l] >>= 8 * from;
        }
        if s.tagged {
            let f = from as usize;
            let tm = s.tags_mut();
            for l in 0..wn {
                let mut nt = [0; 4];
                nt[..4 - f].copy_from_slice(&t[l][f..]);
                tm[l] = nt;
            }
        }
    }
    let elem = n.min(4) as u64;
    if let Some((num, offs)) = &range {
        let (num, offs) = (*num, *offs);
        e.range_short(w, ins, addrs, &offs, num, u64::from(n), elem);
    }
    let in_range = |l: usize, k: u64| -> bool {
        match &range {
            Some((num, offs)) => offs[l] + k + elem <= *num,
            None => true,
        }
    };
    let mut lanes: Vec<Option<(usize, u64)>> = vec![None; wn];
    for l in active(exec, wn) {
        // the in-range elements, a prefix: only those bytes are written
        let span = (0..n as u64)
            .step_by(elem as usize)
            .filter(|&k| in_range(l, k))
            .map(|k| k + elem)
            .max();
        if let Some(span) = span {
            lanes[l] = Some(e.mem.access(addrs[l], span, true)?);
        }
    }
    let bufs = bufs_of(&lanes);
    if range.is_none() {
        e.check_ipc(ins, &bufs, Some(true))?;
    }
    let mut records = Vec::new();
    for &b in &bufs {
        // Flat bytes of the buffer's lanes; `ends` closes each lane's run.
        let mut offs = Vec::with_capacity(wn * n as usize);
        let mut bytes = Vec::with_capacity(wn * n as usize);
        let mut btags = Vec::with_capacity(wn * n as usize);
        let mut ends = Vec::with_capacity(wn);
        let mut run_lanes = Vec::with_capacity(wn);
        for l in 0..wn {
            let Some((bb, o)) = lanes[l] else { continue };
            if bb != b {
                continue;
            }
            for j in 0..n as usize {
                if !in_range(l, (j as u64) - (j as u64) % elem) {
                    continue;
                }
                let (d, byte) = (j / 4, j % 4);
                offs.push(o + j as u64);
                bytes.push((srcs[d].v[l] >> (8 * byte)) as u8);
                btags.push(srcs[d].tag(l)[byte]);
            }
            run_lanes.push(l);
            ends.push(offs.len());
        }
        if e.same_address {
            let mut start = 0;
            let mut runs = Vec::with_capacity(offs.len());
            for (&end, &l) in ends.iter().zip(&run_lanes) {
                runs.extend((start..end).map(|k| (l, offs[k], bytes[k])));
                start = end;
            }
            if let Some((o, mask)) = same_address(runs.into_iter()) {
                let name = e.mem.bufs[b].name.clone();
                e.same_address_store(w, ins, Some(name), o, mask);
            }
        }
        e.race(w, ins, b, &offs, true, false, Some(&bytes))?;
        let uncached = e.mem.bufs[b].uncached();
        let lvl = level(e, ins, false, uncached);
        let site = e.site(w);
        let size = e.mem.bufs[b].data.len();
        let same = {
            let data = &e.mem.bufs[b].data;
            offs.iter()
                .zip(&bytes)
                .all(|(o, v)| data.get(*o as usize) == Some(v))
        };
        if let (false, Some(s)) = (uncached, &mut e.mem.scope) {
            s.store(b, size, &offs, lvl, site, same);
        }
        let publisher = lvl >= Level::Agent;
        let id = e.record_write(w, ins, b, offs.clone(), false, publisher, false);
        records.push(id);
        let buf = &mut e.mem.bufs[b];
        for k in 0..offs.len() {
            buf.data[offs[k] as usize] = bytes[k];
            buf.tags.set(offs[k], btags[k]);
        }
        buf.version += 1;
        w.progress += 1;
        if btags.iter().any(|x| *x != 0) {
            let name = buf.name.clone();
            let split = |v: &[u64]| -> Vec<Vec<u64>> {
                let mut start = 0;
                ends.iter()
                    .map(|&e| {
                        let r = v[start..e].to_vec();
                        start = e;
                        r
                    })
                    .collect()
            };
            let o = split(&offs);
            let mut start = 0;
            let d: Vec<Vec<u8>> = ends
                .iter()
                .map(|&e| {
                    let r = bytes[start..e].to_vec();
                    start = e;
                    r
                })
                .collect();
            start = 0;
            let t: Vec<Vec<Tag>> = ends
                .iter()
                .map(|&e| {
                    let r = btags[start..e].to_vec();
                    start = e;
                    r
                })
                .collect();
            let call = StoreCall {
                buffer: b,
                name: &name,
                offsets: &o,
                data: &d,
                tags: &t,
                wave: w.wid,
            };
            e.checker.store(e.tables, &call).map_err(tag_error)?;
        }
        e.mem.count(
            b,
            offs.first().copied().unwrap_or(0),
            offs.len() as u64,
            1,
            e.rank,
        );
        e.reports.stats.store_bytes += offs.len() as u64;
    }
    e.vm_issue(w, true, records);
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn atomic(e: &mut Exec<'_>, w: &mut Wave, ins: &Ins, op: &str) -> Result<(), EmuError> {
    atomic_of(e, w, ins, op, false)
}

/// An integer (or f32 add) atomic: a global one, or with `buffer` a buffer
/// one (`vdata, vaddr, srsrc, soffset`: the data and the returned value in
/// vdata, returning by the target's hint; a lane past `num_records` does
/// nothing and returns 0).
#[allow(clippy::too_many_lines)]
fn atomic_of(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    op: &str,
    buffer: bool,
) -> Result<(), EmuError> {
    let wn = w.w;
    let exec = w.exec;
    let ops = &ins.operands;
    let wide = op.ends_with("b64")
        || op.ends_with("u64")
        || op.ends_with("i64")
        || op.ends_with("f64")
        || op.ends_with("x2");
    let returning_form = if buffer {
        e.facts.atomic_returns(ins) == Some(true)
    } else {
        ops.len() >= 4
    };
    let returns =
        returning_form && (buffer || e.facts.scope.returns.is_none_or(|f| ins.field(f).is_some()));
    let ordered = e.atomic_hook.as_ref().is_some_and(|h| h.in_order());
    if wide && returns && ordered {
        return Err(limit(format!(
            "{}: a returning 64-bit atomic under an in-order hook is not modelled",
            ins.text
        )));
    }
    let n: u64 = if wide { 8 } else { 4 };
    let mut lanes = vec![None; wn];
    let data = if buffer {
        let (base, num, offs) = buffer_addrs(w, ins, &ops[1], &ops[2], ops.get(3))?;
        for l in active(exec, wn) {
            if offs[l] + n <= num {
                lanes[l] = Some(e.mem.access(base.wrapping_add(offs[l]), n, true)?);
            }
        }
        &ops[0]
    } else {
        let (vaddr, data, saddr) = if returning_form {
            (&ops[1], &ops[2], ops.get(3))
        } else {
            (&ops[0], &ops[1], ops.get(2))
        };
        let addrs = global_addrs(w, ins, vaddr, saddr)?;
        for l in active(exec, wn) {
            if wide && addrs[l] % 8 != 0 {
                return Err(fault(format!(
                    "{}: lane {l}'s address {:#x} is not 8-aligned",
                    ins.text, addrs[l]
                )));
            }
            lanes[l] = Some(e.mem.access(addrs[l], n, true)?);
        }
        data
    };
    let x = w.vread(data, 0)?;
    let x2 = if wide { Some(w.vread(data, 1)?) } else { None };
    // CMPSWAP's data is (src, cmp): the compare value after the source, in
    // dword 1, or dwords 2 and 3 for _X2.
    let is_cmpswap = op.split('.').next() == Some("cmpswap");
    let cmp = if !is_cmpswap {
        None
    } else if wide {
        let (lo, hi) = (w.vread(data, 2)?, w.vread(data, 3)?);
        Some(
            (0..wn)
                .map(|l| u64::from(lo.v[l]) | u64::from(hi.v[l]) << 32)
                .collect::<Vec<_>>(),
        )
    } else {
        let lo = w.vread(data, 1)?;
        Some((0..wn).map(|l| u64::from(lo.v[l])).collect::<Vec<_>>())
    };
    // the lanes that touch memory (a buffer lane past num_records does not)
    let live: Vec<usize> = active(exec, wn).filter(|l| lanes[*l].is_some()).collect();
    let bufs = bufs_of(&lanes);
    e.check_ipc(ins, &bufs, None)?;
    let kind = op.split('.').next().unwrap_or("");
    let float = op == "add.f32";
    // f32 tags: the checker sees the atomic first, as it sees the packed-bf16
    // one; R3c applies to the buffers it leaves to the machine.
    let mut checked = std::collections::BTreeSet::new();
    if float {
        for &b in &bufs {
            let lane_ids: Vec<usize> = live
                .iter()
                .copied()
                .filter(|l| lanes[*l].is_some_and(|x| x.0 == b))
                .collect();
            let name = e.mem.bufs[b].name.clone();
            let o: Vec<Vec<u64>> = (lane_ids.iter())
                .map(|l| (0..4).map(|k| lanes[*l].map_or(0, |x| x.1) + k).collect())
                .collect();
            let d: Vec<Vec<u8>> = lane_ids
                .iter()
                .map(|l| x.v[*l].to_le_bytes().to_vec())
                .collect();
            let t: Vec<Vec<Tag>> = lane_ids.iter().map(|l| x.tag(*l).to_vec()).collect();
            let call = StoreCall {
                buffer: b,
                name: &name,
                offsets: &o,
                data: &d,
                tags: &t,
                wave: w.wid,
            };
            if e.checker.atomic(e.tables, &call).map_err(tag_error)? == AtomicAnswer::Checked {
                checked.insert(b);
            }
        }
    }
    let mut new_tags: Option<Vec<(usize, u64, Lane)>> = None;
    if float {
        let rec = |t: Tag| t < -1;
        let any = live.iter().copied().any(|l| {
            let (b, o) = lanes[l].unwrap_or((0, 0));
            !checked.contains(&b)
                && (x.tag(l).iter().any(|t| rec(*t))
                    || (0..4).any(|k| rec(e.mem.bufs[b].tags.get(o + k))))
        });
        if any {
            let mut words: Vec<(usize, u64)> = Vec::new();
            for l in live.iter().copied() {
                let word = lanes[l].unwrap_or((0, 0));
                if words.contains(&word) {
                    return Err(limit(format!(
                        "{}: lanes adding records into one word (not modelled)",
                        ins.text
                    )));
                }
                words.push(word);
            }
            let mut out = Vec::new();
            for l in live.iter().copied() {
                let (b, o) = lanes[l].unwrap_or((0, 0));
                if checked.contains(&b) {
                    continue;
                }
                let mt: Lane = std::array::from_fn(|k| e.mem.bufs[b].tags.get(o + k as u64));
                let mut c = TagCtx {
                    tables: e.tables,
                    sum_mode: e.sum_mode,
                };
                let r = rules::float(&mut c, &[mt], &[x.tag(l)], false, true).map_err(tag_error)?;
                out.push((b, o, r[0]));
            }
            new_tags = Some(out);
        }
    }
    let site = e.site(w);
    for &b in &bufs {
        let offs: Vec<u64> = (0..wn)
            .filter_map(|l| lanes[l].filter(|x| x.0 == b))
            .flat_map(|(_, o)| (0..n).map(move |k| o + k))
            .collect();
        let size = e.mem.bufs[b].data.len();
        let name = e.mem.bufs[b].name.clone();
        let uncached = e.mem.bufs[b].uncached();
        if let (false, Some(s)) = (uncached, &mut e.mem.scope) {
            s.atomic(b, size, &name, &offs, site, &ins.text)?;
        }
        if returns {
            let _ = e.read_global(w, ins, b, &offs)?;
        }
    }
    let mut records = Vec::new();
    for &b in &bufs {
        let offs: Vec<u64> = (0..wn)
            .filter_map(|l| lanes[l].filter(|x| x.0 == b))
            .flat_map(|(_, o)| (0..n).map(move |k| o + k))
            .collect();
        e.race(w, ins, b, &offs, true, true, None)?;
        records.push(e.record_write(w, ins, b, offs.clone(), true, true, false));
        e.mem.count(
            b,
            offs.first().copied().unwrap_or(0),
            offs.len() as u64,
            2,
            e.rank,
        );
    }
    let mut old = [0u32; MAX_W];
    let mut old_hi = [0u32; MAX_W];
    let mut hooked: Vec<(usize, u64, Vec<Tag>)> = Vec::new();
    // an in-order hook: every operation, each lane's tags applied at once, the
    // old value's tags returned
    let mut old_tags: Vec<Lane> = vec![[0; 4]; if ordered { wn } else { 0 }];
    for l in live.iter().copied() {
        let (b, o) = lanes[l].unwrap_or((0, 0));
        let buf = &mut e.mem.bufs[b];
        let o = o as usize;
        if wide {
            let cur = u64::from_le_bytes(buf.data[o..o + 8].try_into().unwrap_or([0; 8]));
            let d = u64::from(x.v[l]) | u64::from(x2.as_ref().map_or(0, |s| s.v[l])) << 32;
            let new = match kind {
                // f64 atomics: an IEEE add (a NaN result's payload is not
                // modelled); min / max not modelled
                "add" if op.ends_with("f64") => {
                    let r = f64::from_bits(cur) + f64::from_bits(d);
                    if r.is_nan() {
                        return Err(limit(format!(
                            "{}: a NaN f64 atomic add result is not modelled",
                            ins.text
                        )));
                    }
                    r.to_bits()
                }
                _ if op.ends_with("f64") => {
                    return Err(limit(format!("instruction not emulated: {}", ins.text)))
                }
                "add" => cur.wrapping_add(d),
                "sub" => cur.wrapping_sub(d),
                "and" => cur & d,
                "or" => cur | d,
                "xor" => cur ^ d,
                // gfx1201 spells the signedness as a suffix (`max.i64`)
                "max" | "min" if op.ends_with("i64") => {
                    let (c, x) = (cur as i64, d as i64);
                    (if kind == "max" { c.max(x) } else { c.min(x) }) as u64
                }
                "umax" | "max" => cur.max(d),
                "umin" | "min" => cur.min(d),
                "smax" => (cur as i64).max(d as i64) as u64,
                "smin" => (cur as i64).min(d as i64) as u64,
                "swap" => d,
                // the ISA's pseudocode: inc wraps at the data value, dec too
                "inc" => {
                    if cur >= d {
                        0
                    } else {
                        cur + 1
                    }
                }
                "dec" => {
                    if cur == 0 || cur > d {
                        d
                    } else {
                        cur - 1
                    }
                }
                "cmpswap" if cmp.as_ref().is_some_and(|c| c[l] == cur) => d,
                "cmpswap" => cur,
                _ => return Err(limit(format!("instruction not emulated: {}", ins.text))),
            };
            if let (Some(h), true) = (e.atomic_hook.as_deref_mut(), ordered) {
                let ot = buf.tags.slice(o as u64, 8);
                let mut st = x.tag(l).to_vec();
                st.extend_from_slice(&x2.as_ref().map_or([0; 4], |s| s.tag(l)));
                let src = (&d.to_le_bytes()[..], &st[..]);
                if let Some(t) = h.atomic(op, (&cur.to_le_bytes(), &ot), src, &new.to_le_bytes()) {
                    for (k, tag) in t.into_iter().take(8).enumerate() {
                        buf.tags.set(o as u64 + k as u64, tag);
                    }
                }
            }
            buf.data[o..o + 8].copy_from_slice(&new.to_le_bytes());
            (old[l], old_hi[l]) = (cur as u32, (cur >> 32) as u32);
        } else {
            let cur = u32::from_le_bytes(buf.data[o..o + 4].try_into().unwrap_or([0; 4]));
            let d = x.v[l];
            let new = match op {
                "add" | "add.u32" => cur.wrapping_add(d),
                "sub" | "sub.u32" => cur.wrapping_sub(d),
                "or" | "or.b32" => cur | d,
                "and" | "and.b32" => cur & d,
                "xor" | "xor.b32" => cur ^ d,
                "umin" | "min.u32" | "umin.u32" => cur.min(d),
                "umax" | "max.u32" | "umax.u32" => cur.max(d),
                "smin" | "min.i32" | "smin.i32" => (cur as i32).min(d as i32) as u32,
                "smax" | "max.i32" | "smax.i32" => (cur as i32).max(d as i32) as u32,
                "swap" | "swap.b32" => d,
                "cmpswap" | "cmpswap.b32"
                    if cmp.as_ref().is_some_and(|c| c[l] == u64::from(cur)) =>
                {
                    d
                }
                "cmpswap" | "cmpswap.b32" => cur,
                // A NaN by `nan32`, the data first (measured on gfx1201).
                "add.f32" => nan32(f32_of(cur) + f32_of(d), &[d, cur]),
                _ => return Err(limit(format!("instruction not emulated: {}", ins.text))),
            };
            if let (Some(h), true) = (e.atomic_hook.as_deref_mut(), ordered || op == "add.f32") {
                let ot = buf.tags.slice(o as u64, 4);
                let src = (&d.to_le_bytes()[..], &x.tag(l)[..]);
                if ordered {
                    old_tags[l] = std::array::from_fn(|k| ot.get(k).copied().unwrap_or(0));
                }
                if let Some(t) = h.atomic(op, (&cur.to_le_bytes(), &ot), src, &new.to_le_bytes()) {
                    if ordered {
                        for (k, tag) in t.iter().take(4).enumerate() {
                            buf.tags.set(o as u64 + k as u64, *tag);
                        }
                    }
                    hooked.push((b, o as u64, t));
                }
            }
            buf.data[o..o + 4].copy_from_slice(&new.to_le_bytes());
            old[l] = cur;
        }
        buf.version += 1;
    }
    if let Some(t) = new_tags {
        for (b, o, lane) in t {
            for k in 0..4 {
                e.mem.bufs[b].tags.set(o + k, lane[k as usize]);
            }
        }
    }
    for (b, o, t) in hooked {
        for (k, tag) in t.into_iter().enumerate() {
            e.mem.bufs[b].tags.set(o + k as u64, tag);
        }
    }
    w.progress += 1;
    if returns {
        let tags = (!old_tags.is_empty()).then_some(&old_tags[..]);
        w.vwrite(&ops[0], 0, &old, tags, exec)?;
        if wide {
            w.vwrite(&ops[0], 1, &old_hi, None, exec)?;
        }
    }
    e.vm_issue(w, !returning_form, records);
    Ok(())
}

/// The float adds of the buffer atomics.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FloatAdd {
    PkBf16,
    PkF16,
    F32,
}

/// The float-add atomics of the buffer form (`buffer_atomic_*`: data and
/// returned value in the first operand) or, `global`, of the global form
/// (`global_atomic_*`: `vaddr, vdata[, saddr]`, or `vdst, vaddr, vdata,
/// saddr` returning the old value).
#[allow(clippy::too_many_lines)]
fn buffer_float_add(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    kind: FloatAdd,
) -> Result<(), EmuError> {
    float_add(e, w, ins, kind, false)
}

#[allow(clippy::too_many_lines)]
fn float_add(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    kind: FloatAdd,
    global: bool,
) -> Result<(), EmuError> {
    let wn = w.w;
    let exec = w.exec;
    let ops = &ins.operands;
    let global_returning = global && ops.len() >= 4;
    let (data_op, dst_op) = match (global, global_returning) {
        (false, _) => (&ops[0], &ops[0]),
        (true, true) => (&ops[2], &ops[0]),
        (true, false) => (&ops[1], &ops[1]),
    };
    let x = w.vread(data_op, 0)?;
    let mut lanes = vec![None; wn];
    if global {
        let (vaddr, saddr) = if global_returning {
            (&ops[1], ops.get(3))
        } else {
            (&ops[0], ops.get(2))
        };
        let addrs = global_addrs(w, ins, vaddr, saddr)?;
        for l in active(exec, wn) {
            lanes[l] = Some(e.mem.access(addrs[l], 4, true)?);
        }
    } else {
        let (base, num, offs) = buffer_addrs(w, ins, &ops[1], &ops[2], ops.get(3))?;
        for l in active(exec, wn) {
            if offs[l] + 4 <= num {
                lanes[l] = Some(e.mem.access(base.wrapping_add(offs[l]), 4, true)?);
            }
        }
    }
    let bufs = bufs_of(&lanes);
    e.check_ipc(ins, &bufs, None)?;
    let site = e.site(w);
    // A buffer atomic returns by its hint (the target's returning rule).
    let returns = global_returning || (!global && e.facts.atomic_returns(ins) == Some(true));
    let mut records = Vec::new();
    let mut old_vals = [0u32; MAX_W];
    let in_order = e.atomic_hook.as_ref().is_some_and(|h| h.in_order());
    let mut ret_tags: Vec<Lane> = vec![[0; 4]; if in_order { wn } else { 0 }];
    for &b in &bufs {
        let lane_ids: Vec<usize> = (0..wn)
            .filter(|l| lanes[*l].is_some_and(|x| x.0 == b))
            .collect();
        let offs: Vec<u64> = lane_ids
            .iter()
            .flat_map(|l| {
                let o = lanes[*l].map_or(0, |x| x.1);
                (0..4).map(move |k| o + k)
            })
            .collect();
        let size = e.mem.bufs[b].data.len();
        let name = e.mem.bufs[b].name.clone();
        let uncached = e.mem.bufs[b].uncached();
        if let (false, Some(s)) = (uncached, &mut e.mem.scope) {
            s.atomic(b, size, &name, &offs, site, &ins.text)?;
        }
        if returns {
            let _ = e.read_global(w, ins, b, &offs)?;
        }
        e.race(w, ins, b, &offs, true, true, None)?;
        records.push(e.record_write(w, ins, b, offs.clone(), true, true, false));
        let o: Vec<Vec<u64>> = lane_ids
            .iter()
            .map(|l| {
                let o = lanes[*l].map_or(0, |x| x.1);
                (0..4).map(|k| o + k).collect()
            })
            .collect();
        let d: Vec<Vec<u8>> = lane_ids
            .iter()
            .map(|l| x.v[*l].to_le_bytes().to_vec())
            .collect();
        let t: Vec<Vec<Tag>> = lane_ids.iter().map(|l| x.tag(*l).to_vec()).collect();
        let call = StoreCall {
            buffer: b,
            name: &name,
            offsets: &o,
            data: &d,
            tags: &t,
            wave: w.wid,
        };
        let answer = e.checker.atomic(e.tables, &call).map_err(tag_error)?;
        // The memory's tags before this atomic, for the hook (an in-order
        // hook sees them as earlier lanes left them).
        let ordered = e.atomic_hook.as_ref().is_some_and(|h| h.in_order());
        let before: Vec<Vec<Tag>> = if e.atomic_hook.is_some() {
            o.iter()
                .map(|w| w.iter().map(|k| e.mem.bufs[b].tags.get(*k)).collect())
                .collect()
        } else {
            Vec::new()
        };
        let mut hooked: Vec<(u64, Vec<Tag>)> = Vec::new();
        let tagged = t.iter().flatten().any(|v| *v < -1)
            || o.iter()
                .flatten()
                .any(|off| e.mem.bufs[b].tags.get(*off) < -1);
        if answer == AtomicAnswer::Scratch && tagged {
            let mut words: Vec<u64> = Vec::new();
            for l in &lane_ids {
                let word = lanes[*l].map_or(0, |x| x.1);
                if words.contains(&word) {
                    return Err(limit(format!(
                        "{}: lanes adding records into one word (not modelled)",
                        ins.text
                    )));
                }
                words.push(word);
            }
            for l in &lane_ids {
                let off = lanes[*l].map_or(0, |x| x.1) as usize;
                if kind == FloatAdd::F32 {
                    let mt: Vec<Tag> = (0..4)
                        .map(|k| e.mem.bufs[b].tags.get((off + k) as u64))
                        .collect();
                    let mut c = TagCtx {
                        tables: e.tables,
                        sum_mode: e.sum_mode,
                    };
                    let r = rules::float(
                        &mut c,
                        &[[mt[0], mt[1], mt[2], mt[3]]],
                        &[x.tag(*l)],
                        false,
                        true,
                    )
                    .map_err(tag_error)?;
                    for k in 0..4 {
                        e.mem.bufs[b].tags.set((off + k) as u64, r[0][k]);
                    }
                    continue;
                }
                for h in 0..2 {
                    let mt = [
                        e.mem.bufs[b].tags.get((off + 2 * h) as u64),
                        e.mem.bufs[b].tags.get((off + 2 * h + 1) as u64),
                    ];
                    let xt = [x.tag(*l)[2 * h], x.tag(*l)[2 * h + 1]];
                    let mut c = TagCtx {
                        tables: e.tables,
                        sum_mode: e.sum_mode,
                    };
                    let r = rules::float(
                        &mut c,
                        &[[mt[0], mt[1], mt[0], mt[1]]],
                        &[[xt[0], xt[1], xt[0], xt[1]]],
                        false,
                        true,
                    )
                    .map_err(tag_error)?;
                    e.mem.bufs[b].tags.set((off + 2 * h) as u64, r[0][0]);
                    e.mem.bufs[b].tags.set((off + 2 * h + 1) as u64, r[0][1]);
                }
            }
        }
        for l in &lane_ids {
            let off = lanes[*l].map_or(0, |x| x.1) as usize;
            let buf = &mut e.mem.bufs[b];
            let cur = u32::from_le_bytes(buf.data[off..off + 4].try_into().unwrap_or([0; 4]));
            let mut new = 0u32;
            if kind == FloatAdd::F32 {
                // The f32 add, NaN as the VALU's (the data's, then
                // memory's, quieted).
                new = super::numbers::nan32(f32_of(x.v[*l]) + f32_of(cur), &[x.v[*l], cur]);
            }
            for h in 0..2 {
                if kind == FloatAdd::F32 {
                    break;
                }
                if kind == FloatAdd::PkF16 {
                    let (ah, ch) = ((cur >> (16 * h)) & 0xFFFF, (x.v[*l] >> (16 * h)) & 0xFFFF);
                    let (a, c) = (super::numbers::f16_value(ah), super::numbers::f16_value(ch));
                    let v = super::numbers::nan16(super::numbers::f16_one(a + c), &[ch, ah]);
                    new |= v << (16 * h);
                    continue;
                }
                let (ah, ch) = ((cur >> (16 * h)) & 0xFFFF, (x.v[*l] >> (16 * h)) & 0xFFFF);
                let r = f32_of(ah << 16) + f32_of(ch << 16);
                // A NaN (measured on gfx1201): the data's, then memory's,
                // quieted, or 0xFFC0; else one RNE rounding to bf16.
                let v = if r.is_nan() {
                    [ch, ah]
                        .iter()
                        .find(|u| **u & 0x7FFF > 0x7F80)
                        .map_or(0xFFC0, |u| u | 0x40)
                } else {
                    bf16_rne(r.to_bits())
                };
                new |= v << (16 * h);
            }
            if let Some(h) = e.atomic_hook.as_deref_mut() {
                let k = lane_ids.iter().position(|x| x == l).unwrap_or(0);
                let op = match kind {
                    FloatAdd::F32 => "add.f32",
                    FloatAdd::PkF16 => "pk.add.f16",
                    FloatAdd::PkBf16 => "pk.add.bf16",
                };
                let now: Vec<Tag> = if ordered {
                    buf.tags.slice(off as u64, 4)
                } else {
                    before[k].clone()
                };
                if ordered {
                    ret_tags[*l] = std::array::from_fn(|i| now.get(i).copied().unwrap_or(0));
                }
                let old = (&cur.to_le_bytes()[..], &now[..]);
                let src = (&x.v[*l].to_le_bytes()[..], &x.tag(*l)[..]);
                if let Some(t) = h.atomic(op, old, src, &new.to_le_bytes()) {
                    if ordered {
                        for (i, tag) in t.iter().take(4).enumerate() {
                            buf.tags.set(off as u64 + i as u64, *tag);
                        }
                    }
                    hooked.push((off as u64, t));
                }
            }
            buf.data[off..off + 4].copy_from_slice(&new.to_le_bytes());
            buf.version += 1;
            old_vals[*l] = cur;
        }
        for (off, t) in hooked {
            for (k, tag) in t.into_iter().enumerate() {
                e.mem.bufs[b].tags.set(off + k as u64, tag);
            }
        }
    }
    w.progress += 1;
    // A buffer atomic returns by its hint (the target's returning rule).
    let returns = global_returning || (!global && e.facts.atomic_returns(ins) == Some(true));
    if returns {
        let tags = (!ret_tags.is_empty()).then_some(&ret_tags[..]);
        w.vwrite(dst_op, 0, &old_vals, tags, exec)?;
    }
    e.vm_issue(w, !returns, records);
    Ok(())
}

/// Scalar memory. `Ok(false)` when `canon` is none of it.
#[allow(clippy::too_many_lines)]
pub fn smem(e: &mut Exec<'_>, w: &mut Wave, ins: &Ins, canon: &str) -> Result<bool, EmuError> {
    let parts: Vec<&str> = canon.split('.').collect();
    let ops = &ins.operands;
    let addr = |w: &Wave| -> Result<u64, EmuError> {
        let base = w.sread64(&ops[1])?;
        let off = match ops.get(2) {
            Some(o) => w.sread(o)? as u32 as i32 as i64,
            None => 0,
        } + int_field(ins, "offset", 0) as i64;
        Ok(base.wrapping_add(off as u64))
    };
    // A scalar load at device scope or wider reads past the scalar cache:
    // the poll report counts it.
    let polls = level(e, ins, false, false) >= Level::Agent;
    match parts.as_slice() {
        // S_DCACHE_INV: the scalar cache is invalidated (it is not
        // coherent with vector memory); for the race shadow, a scalar load
        // after it sees other waves' completed stores.
        ["s", "dcache", "inv"] | ["s", "dcache", "inv", "vol"] => {
            w.sinv_epoch = e.epoch;
            if let Some(r) = &mut e.mem.races {
                r.sync_event((e.rank, e.wg.serial, w.wid));
                r.scalar_invalidate((e.rank, e.wg.serial, w.wid));
            }
        }
        // S_BUFFER_LOAD: a raw buffer (stride 0) of NUM_RECORDS bytes at
        // the descriptor's base; a dword past it reads 0 (measured on
        // gfx1201: a dword is read when its offset + 4 <= NUM_RECORDS).
        ["s", "buffer", "load", last] => {
            let Some((n, _)) = width(last) else {
                return Ok(false);
            };
            let Base::Reg(f, r, _) = &ops[1].base else {
                return Err(fault(format!("{}: a buffer descriptor", ins.text)));
            };
            let desc = |k: u32| -> Result<u32, EmuError> {
                let o = Operand {
                    base: Base::Reg(f.clone(), r + k, 1),
                    neg: false,
                    abs: false,
                };
                Ok(w.sread(&o)? as u32)
            };
            let (d0, d1, d2) = (desc(0)?, desc(1)?, desc(2)?);
            if d1 >> 16 & 0x3FFF != 0 {
                return Err(limit(format!(
                    "{}: a scalar buffer load with a stride is not modelled",
                    ins.text
                )));
            }
            let base = u64::from(d0) | u64::from(d1 & 0xFFFF) << 32;
            let off = match ops.get(2) {
                Some(o) => w.sread(o)? as u32 as i64,
                None => 0,
            } + int_field(ins, "offset", 0) as i64;
            let Base::Reg(df, dr, _) = &ops[0].base else {
                return Err(fault(format!("scalar dest {}", ops[0].spelling())));
            };
            if df != "s" {
                return Err(fault(format!("scalar dest {}", ops[0].spelling())));
            }
            let (df, dr) = (df.clone(), *dr);
            for d in 0..u64::from(n / 4) {
                let o = off + 4 * d as i64;
                let v = if o >= 0 && o as u64 + 4 <= u64::from(d2) {
                    let a = base.wrapping_add(o as u64);
                    let Some((b, boff)) = e.mem.resolve(a) else {
                        return Err(oob(format!(
                            "load from unmapped address {a:#x}{}",
                            e.mem.near(a)
                        )));
                    };
                    if boff + 4 > e.mem.bufs[b].size() {
                        return Err(fault(format!(
                            "{}: a scalar load past the end of {}",
                            ins.text, e.mem.bufs[b].name
                        )));
                    }
                    e.check_ipc(ins, &[b], Some(false))?;
                    e.mem.count(b, boff, 4, 0, e.rank);
                    let offs: Vec<u64> = (0..4).map(|k| boff + k).collect();
                    let (data, _) = e.read_global(w, ins, b, &offs)?;
                    u32::from_le_bytes([data[0], data[1], data[2], data[3]])
                } else {
                    0
                };
                let i = dr as usize + d as usize;
                debug_assert_eq!(df, "s");
                if i < w.s.len() {
                    w.s[i] = v;
                }
            }
        }
        // S_DCACHE_WB(_VOL): the scalar cache's dirty lines written back. The
        // scalar stores below write memory at once (write-through), so
        // nothing is left to do.
        ["s", "dcache", "wb"] | ["s", "dcache", "wb", "vol"] => {}
        // S_PREFETCH_INST(_PC_REL), S_(BUFFER_)PREFETCH_DATA(_PC_REL): a cache fill, no counter and
        // no destination (RDNA 4 ISA 8.5): nothing to model.
        ["s", "prefetch", ..] | ["s", "buffer", "prefetch", ..] => {}
        // S_STORE (GFX9): SDATA's dwords to the address, at once.
        ["s", "store", last] => {
            let Some((n, _)) = width(last) else {
                return Ok(false);
            };
            let a = addr(w)?;
            let data: Vec<u8> = (0..n / 4)
                .flat_map(|d| sdword(w, &ops[0], d).to_le_bytes())
                .collect();
            scalar_write(e, w, ins, a, &data, false)?;
        }
        // S_ATOMIC_<op>(_X2) (GFX9): a read-modify-write of one (or two)
        // dwords; with GLC the old value returns to SDATA.
        ["s", "atomic", op, rest @ ..] => {
            let wide = rest.contains(&"x2") || op.ends_with("x2");
            let op = op.trim_end_matches("x2");
            let n: u64 = if wide { 8 } else { 4 };
            let a = addr(w)?;
            let Some((b, off)) = e.mem.resolve(a) else {
                return Err(oob(format!(
                    "atomic on unmapped address {a:#x}{}",
                    e.mem.near(a)
                )));
            };
            if off + n > e.mem.bufs[b].size() {
                return Err(fault(format!(
                    "{}: a scalar atomic past the end of {}",
                    ins.text, e.mem.bufs[b].name
                )));
            }
            let offs: Vec<u64> = (0..n).map(|k| off + k).collect();
            let (old_b, _) = e.read_global(w, ins, b, &offs)?;
            let get = |v: &[u8]| {
                let mut x = [0u8; 8];
                x[..v.len()].copy_from_slice(v);
                u64::from_le_bytes(x)
            };
            let old = get(&old_b);
            let src = sdword(w, &ops[0], 0) as u64
                | if wide {
                    (sdword(w, &ops[0], 1) as u64) << 32
                } else {
                    0
                };
            let mask = if wide { u64::MAX } else { 0xFFFF_FFFF };
            let sx = |v: u64| {
                if wide {
                    v as i64
                } else {
                    v as u32 as i32 as i64
                }
            };
            let new = match op {
                "add" => old.wrapping_add(src),
                "sub" => old.wrapping_sub(src),
                "swap" => src,
                "and" => old & src,
                "or" => old | src,
                "xor" => old ^ src,
                "umin" => old.min(src),
                "umax" => old.max(src),
                "smin" => {
                    if sx(old) <= sx(src) {
                        old
                    } else {
                        src
                    }
                }
                "smax" => {
                    if sx(old) >= sx(src) {
                        old
                    } else {
                        src
                    }
                }
                // inc / dec wrap at the data value (the ISA's pseudocode)
                "inc" => {
                    if old >= src {
                        0
                    } else {
                        old + 1
                    }
                }
                "dec" => {
                    if old == 0 || old > src {
                        src
                    } else {
                        old - 1
                    }
                }
                "cmpswap" => {
                    // SDATA holds (src, cmp): two dwords, or two pairs for _X2
                    let cmp = if wide {
                        sdword(w, &ops[0], 2) as u64 | (sdword(w, &ops[0], 3) as u64) << 32
                    } else {
                        sdword(w, &ops[0], 1) as u64
                    };
                    if old == cmp {
                        src
                    } else {
                        old
                    }
                }
                _ => return Err(limit(format!("instruction not emulated: {}", ins.text))),
            } & mask;
            let bytes = new.to_le_bytes()[..n as usize].to_vec();
            scalar_write(e, w, ins, a, &bytes, true)?;
            if ins.field("glc").is_some() {
                let Base::Reg(f, r, _) = &ops[0].base else {
                    return Err(fault(format!("scalar data {}", ops[0].spelling())));
                };
                for d in 0..(n / 4) as u32 {
                    let one = Operand {
                        base: Base::Reg(f.clone(), r + d, 1),
                        neg: false,
                        abs: false,
                    };
                    w.swrite(&one, (old >> (32 * d)) & 0xFFFF_FFFF)?;
                }
            }
        }
        ["s", "load", last] => {
            let Some((n, _)) = width(last) else {
                return Ok(false);
            };
            let a = addr(w)?;
            let Some((b, off)) = e.mem.resolve(a) else {
                return Err(oob(format!(
                    "load from unmapped address {a:#x}{}",
                    e.mem.near(a)
                )));
            };
            e.check_ipc(ins, &[b], Some(false))?;
            let size = e.mem.bufs[b].size();
            if off + u64::from(n) > size {
                return Err(fault(format!(
                    "{}: a scalar load past the end of {}",
                    ins.text, e.mem.bufs[b].name
                )));
            }
            if polls {
                let line = (a / 128) * 128;
                let entry = e.reports.spoll.entry((e.pc, line)).or_default();
                entry.0 += 1;
                entry.1.insert((e.rank, w.wgx, w.wid));
            }
            let offs: Vec<u64> = (0..u64::from(n)).map(|k| off + k).collect();
            e.mem.count(b, off, u64::from(n), 0, e.rank);
            let (data, _) = e.read_global(w, ins, b, &offs)?;
            let Base::Reg(f, r, _) = &ops[0].base else {
                return Err(fault(format!("scalar dest {}", ops[0].spelling())));
            };
            let (f, r) = (f.clone(), *r);
            for d in 0..(n / 4) as usize {
                let v = u32::from_le_bytes([
                    data[4 * d],
                    data[4 * d + 1],
                    data[4 * d + 2],
                    data[4 * d + 3],
                ]);
                if f == "s" {
                    let i = r as usize + d;
                    if i < w.s.len() {
                        w.s[i] = v;
                    }
                } else {
                    // A named destination (vcc, its halves): dword by dword.
                    let one = Operand {
                        base: Base::Reg(f.clone(), r + d as u32, 1),
                        neg: false,
                        abs: false,
                    };
                    w.swrite(&one, u64::from(v))?;
                }
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Dword `d` of a scalar operand (a register range).
fn sdword(w: &Wave, o: &Operand, d: u32) -> u32 {
    match &o.base {
        Base::Reg(f, r, _) => w
            .sread(&Operand {
                base: Base::Reg(f.clone(), r + d, 1),
                neg: false,
                abs: false,
            })
            .unwrap_or(0) as u32,
        _ => w.sread(o).unwrap_or(0) as u32,
    }
}

/// A scalar store's or atomic's bytes written to global memory at once,
/// untagged (scalar data carries no tags), through the race and flight
/// models as a vector store's are.
fn scalar_write(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    a: u64,
    bytes: &[u8],
    atomic: bool,
) -> Result<(), EmuError> {
    let n = bytes.len() as u64;
    let Some((b, off)) = e.mem.resolve(a) else {
        return Err(oob(format!(
            "store to unmapped address {a:#x}{}",
            e.mem.near(a)
        )));
    };
    if off + n > e.mem.bufs[b].size() {
        return Err(fault(format!(
            "{}: a scalar store past the end of {}",
            ins.text, e.mem.bufs[b].name
        )));
    }
    e.check_ipc(ins, &[b], if atomic { None } else { Some(true) })?;
    let offs: Vec<u64> = (0..n).map(|k| off + k).collect();
    e.race(w, ins, b, &offs, true, atomic, (!atomic).then_some(bytes))?;
    let uncached = e.mem.bufs[b].uncached();
    let lvl = level(e, ins, false, uncached);
    let site = e.site(w);
    let size = e.mem.bufs[b].data.len();
    let name = e.mem.bufs[b].name.clone();
    if let (false, Some(s)) = (uncached, &mut e.mem.scope) {
        if atomic {
            s.atomic(b, size, &name, &offs, site, &ins.text)?;
        } else {
            let data = &e.mem.bufs[b].data;
            let same = offs
                .iter()
                .zip(bytes)
                .all(|(o, v)| data.get(*o as usize) == Some(v));
            s.store(b, size, &offs, lvl, site, same);
        }
    }
    let _ = e.record_write(
        w,
        ins,
        b,
        offs.clone(),
        atomic,
        atomic || lvl >= Level::Agent,
        false,
    );
    e.mem.count(b, off, n, if atomic { 2 } else { 1 }, e.rank);
    let buf = &mut e.mem.bufs[b];
    for (k, o) in offs.iter().enumerate() {
        buf.data[*o as usize] = bytes[k];
        buf.tags.set(*o, 0);
    }
    buf.version += 1;
    w.progress += 1;
    Ok(())
}

/// The source lane of lane `i` under a `ds_swizzle_b32` offset.
fn swizzle_lane(offset: u32, i: usize) -> usize {
    let i = i as u32;
    let j = if offset >= 0xE000 {
        let mask = offset & 0x1F;
        let mut j = (i & 0x1F).reverse_bits() >> 27;
        j >>= mask.count_ones();
        j |= i & mask;
        j | (i & 0x20)
    } else if offset >= 0xC000 {
        let mask = offset & 0x1F;
        let mut rotate = (offset >> 5) & 0x1F;
        if offset >> 10 & 1 != 0 {
            rotate = rotate.wrapping_neg();
        }
        let j = (i & mask) | (i.wrapping_add(rotate) & !mask);
        // Within the lane's group of 32 (the guide's `j |= i & 0x20`).
        (j & 0x1F) | (i & 0x20)
    } else if offset >> 15 & 1 != 0 {
        let k = i & 3;
        (i & !3) + (offset >> (2 * k) & 3)
    } else {
        let (and, or, xor) = (offset & 0x1F, (offset >> 5) & 0x1F, (offset >> 10) & 0x1F);
        ((((i & 0x1F) & and) | or) ^ xor) | (i & 0x20)
    };
    j as usize
}

/// LDS ops. `Ok(false)` when `canon` is none of them.
#[allow(clippy::too_many_lines)]
pub fn ds(e: &mut Exec<'_>, w: &mut Wave, ins: &Ins, canon: &str) -> Result<bool, EmuError> {
    let mut parts: Vec<&str> = canon.split('.').collect();
    if let Some(r) = &mut e.mem.races {
        r.ds_op((e.rank, e.wg.serial, w.wid));
    }
    // CDNA spells the d16_hi stores `ds.store.d16.hi.b16`, RDNA4
    // `ds.store.b16.d16.hi`: one shape.
    if let ["ds", "store", "d16", "hi", last] = parts.as_slice() {
        parts = vec!["ds", "store", last, "d16", "hi"];
    }
    let ops = &ins.operands;
    let wn = w.w;
    let exec = w.exec;
    let off = int_field(ins, "offset", 0) as u64;
    let pc = e.pc;
    let size = e.lds.size() as u64;
    match parts.as_slice() {
        ["ds", "bpermute", "b32"] => {
            let (a, x) = (w.vread(&ops[1], 0)?, w.vread(&ops[2], 0)?);
            let mut out = [0u32; MAX_W];
            let mut t = vec![[0; 4]; wn];
            // The source lane is (address + offset) / 4, within the wave;
            // an inactive one gives 0 (measured on gfx1201).
            for l in 0..wn {
                let s = ((u64::from(a.v[l]) + off) >> 2) as usize % wn;
                if exec >> s & 1 != 0 {
                    out[l] = x.v[s];
                    t[l] = x.tag(s);
                }
            }
            w.vwrite(&ops[0], 0, &out, x.tagged.then_some(t.as_slice()), exec)?;
            w.seq[2] += 1;
        }
        // CDNA4 DS_PERMUTE_B32 (the guide's pseudocode): each active lane
        // sends its data to lane (address + offset) / 4 within the wave, the
        // highest-numbered sender winning; a lane no active lane sent to
        // gets 0. No LDS byte is touched; it counts on the DS counter.
        ["ds", "permute", "b32"] => {
            let (a, x) = (w.vread(&ops[1], 0)?, w.vread(&ops[2], 0)?);
            let mut out = [0u32; MAX_W];
            let mut t = vec![[0; 4]; wn];
            for l in active(exec, wn) {
                let d = ((u64::from(a.v[l]) + off) >> 2) as usize % wn;
                out[d] = x.v[l];
                t[d] = x.tag(l);
            }
            w.vwrite(&ops[0], 0, &out, x.tagged.then_some(t.as_slice()), exec)?;
            w.seq[2] += 1;
        }
        // CDNA4 / RDNA4 DS_SWIZZLE_B32: lanes exchange data within groups
        // of 32 (FFT, rotate, the 4-lane full mode and the 32-lane bitmask
        // mode, as the guide's pseudocode); a lane reading an inactive one
        // gets 0. No LDS byte is touched; it counts on the DS counter.
        ["ds", "swizzle", "b32"] => {
            let x = w.vread(&ops[1], 0)?;
            let mut out = [0u32; MAX_W];
            let mut t = vec![[0; 4]; wn];
            for l in 0..wn {
                let j = swizzle_lane(off as u32, l);
                if j < wn && exec >> j & 1 != 0 {
                    out[l] = x.v[j];
                    t[l] = x.tag(j);
                }
            }
            w.vwrite(&ops[0], 0, &out, x.tagged.then_some(t.as_slice()), exec)?;
            w.seq[2] += 1;
        }
        ["ds", "load", "2addr", rest @ ..] => {
            let stride64 = rest.first() == Some(&"stride64");
            let last = rest.last().copied().unwrap_or("");
            let Some((n, _)) = width(last) else {
                return Ok(false);
            };
            if !matches!(n, 4 | 8) {
                return Ok(false);
            }
            let scale = u64::from(n) * if stride64 { 64 } else { 1 };
            let off0 = (int_field(ins, "offset0", 0) as u64) * scale;
            let off1 = (int_field(ins, "offset1", 0) as u64) * scale;
            let a = w.vread(&ops[1], 0)?;
            let mut addrs0 = vec![0u64; wn];
            let mut addrs1 = vec![0u64; wn];
            for l in active(exec, wn) {
                addrs0[l] = u64::from(a.v[l]) + off0;
                addrs1[l] = u64::from(a.v[l]) + off1;
                for sub in [addrs0[l], addrs1[l]] {
                    if sub + u64::from(n) > size {
                        return Err(oob(format!(
                            "wave {} {}: LDS read out of range (max {})",
                            w.wid, ins.text, size
                        )));
                    }
                }
            }
            count_banks(e, true, n, &addrs0, exec, wn);
            count_banks(e, true, n, &addrs1, exec, wn);
            let bytes: Vec<u32> = active(exec, wn)
                .flat_map(|l| {
                    let (a0, a1) = (addrs0[l], addrs1[l]);
                    (0..u64::from(n))
                        .map(move |k| (a0 + k) as u32)
                        .chain((0..u64::from(n)).map(move |k| (a1 + k) as u32))
                })
                .collect();
            let racers = e
                .lds
                .check_read(w.wid, e.epoch, pc, &bytes, e.texts, &ins.text)?;
            if !racers.is_empty() {
                let list: Vec<String> = racers.iter().map(ToString::to_string).collect();
                return Err(fault(format!(
                    "wave {} {}: reads LDS bytes written by wave(s) [{}] since the last barrier",
                    w.wid,
                    ins.text,
                    list.join(", ")
                ))
                .with_kind(Kind::LdsRace));
            }
            let sub_dwords = (n / 4) as usize;
            let total_dwords = sub_dwords * 2;
            let mut vals = vec![[0u32; MAX_W]; total_dwords];
            let mut tags = vec![vec![[0 as Tag; 4]; wn]; total_dwords];
            let mut tagged = false;
            for l in active(exec, wn) {
                for (pair_idx, base_addr) in [addrs0[l], addrs1[l]].into_iter().enumerate() {
                    for k in 0..n as usize {
                        let j = base_addr as usize + k;
                        let dw = pair_idx * sub_dwords + k / 4;
                        vals[dw][l] |= u32::from(e.lds.data[j]) << (8 * (k % 4));
                        tags[dw][l][k % 4] = e.lds.tags[j];
                        tagged |= e.lds.tags[j] != 0;
                    }
                }
            }
            for d in 0..total_dwords {
                w.vwrite(
                    &ops[0],
                    d as u32,
                    &vals[d],
                    tagged.then_some(tags[d].as_slice()),
                    exec,
                )?;
            }
            let seq = w.seq[2];
            w.seq[2] += 1;
            e.reports.stats.ds_read_bytes += bytes.len() as u64;
            e.lds.record_read(w.wid, e.epoch, pc, seq, bytes);
        }
        // CDNA 4 MFMA transpose LDS loads (`ds_read_b64_tr_b{4,8,16}`, `ds_read_b96_tr_b6`;
        // derived from CDNA 4 ISA manual §11.4 and §7.1.5 without MI350X/MI355X silicon):
        // within each 16-lane row, `16 / n_elems` lanes per K column read `n_elems`
        // consecutive M/N elements (`lds_bytes` bytes per lane) and transpose them so
        // destination lane `row * 16 + m` receives `n_elems` consecutive K elements.
        ["ds", "load", load_ty @ ("b64" | "b96"), "tr", elem_ty] => {
            let (lds_bytes, dwords, elem_bits) = match (*load_ty, *elem_ty) {
                ("b64", "b4") => (8u32, 2usize, 4usize),
                ("b64", "b8") => (8u32, 2usize, 8usize),
                ("b64", "b16") => (8u32, 2usize, 16usize),
                ("b96", "b6") => (12u32, 3usize, 6usize),
                _ => return Ok(false),
            };
            if wn != 64 || exec != w.all() {
                return Err(fault(format!(
                    "wave {} {}: transpose LDS load requires wave64 with EXEC all ones (got {exec:#x})",
                    w.wid, ins.text
                )));
            }
            let align = if lds_bytes == 8 { 8u64 } else { 4u64 };
            let a = w.vread(&ops[1], 0)?;
            let mut addrs = vec![0u64; wn];
            for l in 0..wn {
                addrs[l] = u64::from(a.v[l]) + off;
                if addrs[l] % align != 0 {
                    return Err(fault(format!(
                        "wave {} {}: lane {l} LDS transpose address {:#x} is not {align}-byte aligned",
                        w.wid, ins.text, addrs[l]
                    )));
                }
                if addrs[l] + u64::from(lds_bytes) > size {
                    return Err(oob(format!(
                        "wave {} {}: LDS read out of range (max {})",
                        w.wid, ins.text, size
                    )));
                }
            }
            count_banks(e, true, lds_bytes, &addrs, exec, wn);
            let bytes: Vec<u32> = (0..wn)
                .flat_map(|l| {
                    let base = addrs[l];
                    (0..u64::from(lds_bytes)).map(move |k| (base + k) as u32)
                })
                .collect();
            let racers = e
                .lds
                .check_read(w.wid, e.epoch, pc, &bytes, e.texts, &ins.text)?;
            if !racers.is_empty() {
                let list: Vec<String> = racers.iter().map(ToString::to_string).collect();
                return Err(fault(format!(
                    "wave {} {}: reads LDS bytes written by wave(s) [{}] since the last barrier",
                    w.wid,
                    ins.text,
                    list.join(", ")
                ))
                .with_kind(Kind::LdsRace));
            }
            let mut raw_lds = [0u128; 64];
            let mut any_tagged = false;
            for l in 0..wn {
                let base = addrs[l] as usize;
                let mut v = 0u128;
                for k in 0..lds_bytes as usize {
                    v |= u128::from(e.lds.data[base + k]) << (8 * k);
                    any_tagged |= e.lds.tags[base + k] != 0;
                }
                raw_lds[l] = v;
            }
            let n_elems = (8 * lds_bytes as usize) / elem_bits;
            let lanes_per_k = 16 / n_elems;
            let elem_mask = (1u128 << elem_bits) - 1;
            let mut vals = vec![[0u32; MAX_W]; dwords];
            let mut tags = vec![vec![[0 as Tag; 4]; wn]; dwords];
            for l in 0..wn {
                let (row, dst_col) = (l / 16, l % 16);
                let mut out_bits = 0u128;
                for k in 0..n_elems {
                    let src_col = k * lanes_per_k + (dst_col / n_elems);
                    let src_elem = dst_col % n_elems;
                    let src_lane = row * 16 + src_col;
                    let elem = (raw_lds[src_lane] >> (src_elem * elem_bits)) & elem_mask;
                    out_bits |= elem << (k * elem_bits);
                    if any_tagged && elem_bits >= 8 {
                        let elem_bytes = elem_bits / 8;
                        let src_base = addrs[src_lane] as usize + src_elem * elem_bytes;
                        let dst_byte0 = k * elem_bytes;
                        for b in 0..elem_bytes {
                            let db = dst_byte0 + b;
                            tags[db / 4][l][db % 4] = e.lds.tags[src_base + b];
                        }
                    }
                }
                if any_tagged && elem_bits < 8 {
                    let mut src_set = Vec::new();
                    for k in 0..n_elems {
                        let src_lane = row * 16 + k * lanes_per_k + (dst_col / n_elems);
                        let bit0 = (dst_col % n_elems) * elem_bits;
                        let b0 = bit0 / 8;
                        let b1 = (bit0 + elem_bits - 1) / 8;
                        let base = addrs[src_lane] as usize;
                        src_set.push(e.lds.tags[base + b0]);
                        if b1 != b0 {
                            src_set.push(e.lds.tags[base + b1]);
                        }
                    }
                    let merged = crate::tags::src(&src_set);
                    for d in 0..dwords {
                        tags[d][l] = [merged; 4];
                    }
                }
                for d in 0..dwords {
                    vals[d][l] = (out_bits >> (32 * d)) as u32;
                }
            }
            for d in 0..dwords {
                w.vwrite(
                    &ops[0],
                    d as u32,
                    &vals[d],
                    any_tagged.then_some(tags[d].as_slice()),
                    exec,
                )?;
            }
            let seq = w.seq[2];
            w.seq[2] += 1;
            e.reports.stats.ds_read_bytes += bytes.len() as u64;
            e.lds.record_read(w.wid, e.epoch, pc, seq, bytes);
        }
        ["ds", "load", rest @ ..] => {
            let last = rest.last().copied().unwrap_or("");
            let Some((n, signed)) = width(last) else {
                return Ok(false);
            };
            let a = w.vread(&ops[1], 0)?;
            let mut addrs = vec![0u64; wn];
            for l in active(exec, wn) {
                addrs[l] = u64::from(a.v[l]) + off;
                if addrs[l] + u64::from(n) > size {
                    return Err(oob(format!(
                        "wave {} {}: LDS read out of range (max {})",
                        w.wid, ins.text, size
                    )));
                }
            }
            count_banks(e, true, n, &addrs, exec, wn);
            let bytes: Vec<u32> = active(exec, wn)
                .flat_map(|l| {
                    let a = addrs[l];
                    (0..u64::from(n)).map(move |k| (a + k) as u32)
                })
                .collect();
            let racers = e
                .lds
                .check_read(w.wid, e.epoch, pc, &bytes, e.texts, &ins.text)?;
            if !racers.is_empty() {
                let list: Vec<String> = racers.iter().map(ToString::to_string).collect();
                return Err(fault(format!(
                    "wave {} {}: reads LDS bytes written by wave(s) [{}] since the last barrier",
                    w.wid,
                    ins.text,
                    list.join(", ")
                ))
                .with_kind(Kind::LdsRace));
            }
            let dwords = n.div_ceil(4) as usize;
            let mut vals = vec![[0u32; MAX_W]; dwords];
            let mut tags = vec![vec![[0 as Tag; 4]; wn]; dwords];
            let mut tagged = false;
            for l in active(exec, wn) {
                for k in 0..n as usize {
                    let j = addrs[l] as usize + k;
                    vals[k / 4][l] |= u32::from(e.lds.data[j]) << (8 * (k % 4));
                    tags[k / 4][l][k % 4] = e.lds.tags[j];
                    tagged |= e.lds.tags[j] != 0;
                }
                if n < 4 && signed {
                    let bits = 8 * n;
                    let v = vals[0][l];
                    vals[0][l] = (((v << (32 - bits)) as i32) >> (32 - bits)) as u32;
                }
            }
            for d in 0..dwords {
                w.vwrite(
                    &ops[0],
                    d as u32,
                    &vals[d],
                    tagged.then_some(tags[d].as_slice()),
                    exec,
                )?;
            }
            let seq = w.seq[2];
            w.seq[2] += 1;
            e.reports.stats.ds_read_bytes += bytes.len() as u64;
            e.lds.record_read(w.wid, e.epoch, pc, seq, bytes);
        }
        ["ds", "store", "2addr", rest @ ..] => {
            let stride64 = rest.first() == Some(&"stride64");
            let last = rest.last().copied().unwrap_or("");
            let Some((n, _)) = width(last) else {
                return Ok(false);
            };
            if !matches!(n, 4 | 8) {
                return Ok(false);
            }
            let scale = u64::from(n) * if stride64 { 64 } else { 1 };
            let off0 = (int_field(ins, "offset0", 0) as u64) * scale;
            let off1 = (int_field(ins, "offset1", 0) as u64) * scale;
            let a = w.vread(&ops[0], 0)?;
            let sub_dwords = (n / 4) as usize;
            let mut srcs0 = Vec::with_capacity(sub_dwords);
            let mut srcs1 = Vec::with_capacity(sub_dwords);
            for d in 0..sub_dwords {
                srcs0.push(w.vread(&ops[1], d as u32)?);
                srcs1.push(w.vread(&ops[2], d as u32)?);
            }
            let mut addrs0 = vec![0u64; wn];
            let mut addrs1 = vec![0u64; wn];
            for l in active(exec, wn) {
                addrs0[l] = u64::from(a.v[l]) + off0;
                addrs1[l] = u64::from(a.v[l]) + off1;
                for sub in [addrs0[l], addrs1[l]] {
                    if sub + u64::from(n) > size {
                        return Err(oob(format!(
                            "wave {} {}: LDS write out of range (max {}, LDS {})",
                            w.wid,
                            ins.text,
                            sub + u64::from(n),
                            size
                        )));
                    }
                }
            }
            count_banks(e, false, n, &addrs0, exec, wn);
            count_banks(e, false, n, &addrs1, exec, wn);
            let bytes: Vec<u32> = active(exec, wn)
                .flat_map(|l| {
                    let (a0, a1) = (addrs0[l], addrs1[l]);
                    (0..u64::from(n))
                        .map(move |k| (a0 + k) as u32)
                        .chain((0..u64::from(n)).map(move |k| (a1 + k) as u32))
                })
                .collect();
            let vals: Vec<u8> = active(exec, wn)
                .flat_map(|l| {
                    let (s0, s1) = (&srcs0, &srcs1);
                    (0..n as usize)
                        .map(move |k| (s0[k / 4].v[l] >> (8 * (k % 4))) as u8)
                        .chain(
                            (0..n as usize).map(move |k| (s1[k / 4].v[l] >> (8 * (k % 4))) as u8),
                        )
                })
                .collect();
            e.lds.check_write(
                w.wid,
                e.epoch,
                pc,
                &bytes,
                Some(&vals),
                false,
                e.texts,
                &ins.text,
            )?;
            if e.same_address {
                let per = 2 * n as usize;
                let ls: Vec<usize> = active(exec, wn).collect();
                let it = (0..bytes.len()).map(|k| (ls[k / per], u64::from(bytes[k]), vals[k]));
                if let Some((o, mask)) = same_address(it) {
                    e.same_address_store(w, ins, None, o, mask);
                }
            }
            for l in active(exec, wn) {
                for (base_addr, srcs) in [(addrs0[l], &srcs0), (addrs1[l], &srcs1)] {
                    for k in 0..n as usize {
                        let j = base_addr as usize + k;
                        e.lds.data[j] = (srcs[k / 4].v[l] >> (8 * (k % 4))) as u8;
                        e.lds.tags[j] = srcs[k / 4].tag(l)[k % 4];
                    }
                }
            }
            let seq = w.seq[2];
            w.seq[2] += 1;
            e.reports.stats.lds_write_bytes += bytes.len() as u64;
            w.progress += 1;
            e.lds.record_write(w.wid, e.epoch, pc, seq, bytes, false);
        }
        // DS_STORE_B8_D16_HI / DS_STORE_B16_D16_HI:
        // MEM[ADDR] = DATA[23:16] / DATA[31:16], the data from byte 2.
        ["ds", "store", last] | ["ds", "store", last @ ("b8" | "b16"), "d16", "hi"] => {
            let Some((n, _)) = width(last) else {
                return Ok(false);
            };
            let from = if parts.len() == 5 { 2 } else { 0 };
            let a = w.vread(&ops[0], 0)?;
            let dwords = n.div_ceil(4) as usize;
            let mut srcs = Vec::with_capacity(dwords);
            for d in 0..dwords {
                srcs.push(w.vread(&ops[1], d as u32)?);
            }
            let mut addrs = vec![0u64; wn];
            for l in active(exec, wn) {
                addrs[l] = u64::from(a.v[l]) + off;
                if addrs[l] + u64::from(n) > size {
                    return Err(oob(format!(
                        "wave {} {}: LDS write out of range (max {}, LDS {})",
                        w.wid,
                        ins.text,
                        addrs[l] + u64::from(n),
                        size
                    )));
                }
            }
            count_banks(e, false, n, &addrs, exec, wn);
            let bytes: Vec<u32> = active(exec, wn)
                .flat_map(|l| {
                    let a = addrs[l];
                    (0..u64::from(n)).map(move |k| (a + k) as u32)
                })
                .collect();
            let vals: Vec<u8> = active(exec, wn)
                .flat_map(|l| {
                    let s = &srcs;
                    (0..n as usize).map(move |k| {
                        let b = k + from;
                        (s[b / 4].v[l] >> (8 * (b % 4))) as u8
                    })
                })
                .collect();
            e.lds.check_write(
                w.wid,
                e.epoch,
                pc,
                &bytes,
                Some(&vals),
                false,
                e.texts,
                &ins.text,
            )?;
            if e.same_address {
                let per = n as usize;
                let ls: Vec<usize> = active(exec, wn).collect();
                let it = (0..bytes.len()).map(|k| (ls[k / per], u64::from(bytes[k]), vals[k]));
                if let Some((o, mask)) = same_address(it) {
                    e.same_address_store(w, ins, None, o, mask);
                }
            }
            for l in active(exec, wn) {
                for k in 0..n as usize {
                    let (j, b) = (addrs[l] as usize + k, k + from);
                    e.lds.data[j] = (srcs[b / 4].v[l] >> (8 * (b % 4))) as u8;
                    e.lds.tags[j] = srcs[b / 4].tag(l)[b % 4];
                }
            }
            let seq = w.seq[2];
            w.seq[2] += 1;
            e.reports.stats.lds_write_bytes += bytes.len() as u64;
            w.progress += 1;
            e.lds.record_write(w.wid, e.epoch, pc, seq, bytes, false);
        }
        ["ds", op @ ("add" | "or" | "cmpstore" | "max" | "min" | "wrxchg" | "storexchg"), rest @ ..] =>
        {
            let rtn = rest.first() == Some(&"rtn");
            let ty = rest.last().copied().unwrap_or("u32");
            let base = usize::from(rtn);
            let a = w.vread(&ops[base], 0)?;
            let x = w.vread(&ops[base + 1], 0)?;
            let y = if *op == "cmpstore" {
                Some(w.vread(&ops[base + 2], 0)?)
            } else {
                None
            };
            let mut words = Vec::new();
            for l in active(exec, wn) {
                let addr = u64::from(a.v[l]) + off;
                if addr % 4 != 0 || addr + 4 > size {
                    return Err(fault(format!(
                        "wave {} {}: an LDS atomic at {addr} (out of range or not 4-aligned)",
                        w.wid, ins.text
                    )));
                }
                words.push((l, addr as usize));
            }
            let bytes: Vec<u32> = words
                .iter()
                .flat_map(|(_, a)| (0..4).map(move |k| (*a + k) as u32))
                .collect();
            for &j in &bytes {
                if e.lds.wrace[j as usize] >= 0 {
                    e.lds
                        .check_read(w.wid, e.epoch, pc, &[j], e.texts, &ins.text)?;
                }
            }
            let fresh = bytes
                .iter()
                .filter(|j| e.lds.writer[**j as usize] < 0)
                .count();
            if fresh > 0 {
                e.lds.unwritten.push((pc, fresh as u64));
            }
            e.lds
                .check_write(w.wid, e.epoch, pc, &bytes, None, true, e.texts, &ins.text)?;
            let mut old = [0u32; MAX_W];
            let ordered = e.atomic_hook.as_ref().is_some_and(|h| h.in_order());
            let mut lds_ret: Vec<Lane> = vec![[0; 4]; if ordered { wn } else { 0 }];
            // MODE's f32 denormal field (fmode) flushes the LDS adder's
            // inputs and result (measured on gfx1201); its round mode does
            // not apply.
            let fm = super::fmode::f32_fields(w.mode);
            let (fi, fo) = (w.float_mode && fm.flush_in, w.float_mode && fm.flush_out);
            let fl = |u: u32, on: bool| super::fmode::F32.flush(u64::from(u), on) as u32;
            for (l, addr) in &words {
                let cur =
                    u32::from_le_bytes(e.lds.data[*addr..*addr + 4].try_into().unwrap_or([0; 4]));
                let v = x.v[*l];
                let new = match (*op, ty) {
                    ("add", "f32") => {
                        let (c, d) = (fl(cur, fi), fl(v, fi));
                        fl(nan32(f32_of(c) + f32_of(d), &[d, c]), fo)
                    }
                    ("add", _) => cur.wrapping_add(v),
                    ("or", _) => cur | v,
                    // DS_WRXCHG_RTN_B32 (RDNA4 DS_STOREXCHG_RTN_B32): the data
                    // written, the old value returned.
                    ("wrxchg" | "storexchg", _) => v,
                    ("max", "u32") => cur.max(v),
                    ("min", "u32") => cur.min(v),
                    ("max", _) => (cur as i32).max(v as i32) as u32,
                    ("min", _) => (cur as i32).min(v as i32) as u32,
                    _ => {
                        // ds_cmpstore: data0 (v) is stored where data1
                        // (src) equals the old value.
                        let (cmp, src) = (y.as_ref().map_or(0, |y| y.v[*l]), v);
                        if cur == cmp {
                            src
                        } else {
                            cur
                        }
                    }
                };
                let mut tags = [0 as Tag; 4];
                let f32_add = (*op, ty) == ("add", "f32");
                if let (Some(h), true) = (e.atomic_hook.as_deref_mut(), ordered || f32_add) {
                    let old_tags: Vec<Tag> = e.lds.tags[*addr..*addr + 4].to_vec();
                    if ordered {
                        lds_ret[*l] = std::array::from_fn(|k| old_tags[k]);
                    }
                    let name = match (*op, ty) {
                        // whether it wrote: equal bytes alone cannot say
                        ("cmpstore", _) if y.as_ref().map_or(0, |y| y.v[*l]) == cur => {
                            "cmpswap.ok".to_owned()
                        }
                        ("cmpstore", _) => "cmpswap.fail".to_owned(),
                        (o, t) => format!("{o}.{t}"),
                    };
                    let src = (&v.to_le_bytes()[..], &x.tag(*l)[..]);
                    let got = h.atomic(
                        &name,
                        (&cur.to_le_bytes(), &old_tags),
                        src,
                        &new.to_le_bytes(),
                    );
                    if let Some(t) = got {
                        for (k, tag) in t.into_iter().take(4).enumerate() {
                            tags[k] = tag;
                        }
                    }
                }
                e.lds.data[*addr..*addr + 4].copy_from_slice(&new.to_le_bytes());
                for k in 0..4 {
                    e.lds.tags[*addr + k] = tags[k];
                    e.lds.epoch[*addr + k] = e.epoch;
                }
                old[*l] = cur;
            }
            let seq = w.seq[2];
            w.seq[2] += 1;
            if rtn {
                let tags = (!lds_ret.is_empty()).then_some(&lds_ret[..]);
                w.vwrite(&ops[0], 0, &old, tags, exec)?;
            }
            e.reports.stats.lds_write_bytes += bytes.len() as u64;
            w.progress += 1;
            e.lds.record_write(w.wid, e.epoch, pc, seq, bytes, true);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn count_banks(e: &mut Exec<'_>, read: bool, n: u32, addrs: &[u64], exec: u64, wn: usize) {
    if exec == 0 {
        return;
    }
    let Some((banks, phase)) = e.facts.bank_rule(read, n).cloned() else {
        return;
    };
    let rule = super::banks::BankRule { banks, phase };
    let act: Vec<bool> = (0..wn).map(|l| exec >> l & 1 != 0).collect();
    let (cycles, conflicts) = super::banks::bank_count_bytes(&rule, n, addrs, &act);
    let entry = e.reports.banks.entry(e.pc).or_insert([0; 3]);
    entry[0] += 1;
    entry[1] += cycles;
    entry[2] += conflicts;
}

/// Whether a field is set.
pub fn has(ins: &Ins, name: &str) -> bool {
    matches!(
        ins.field(name),
        Some(Field::True | Field::Int(_) | Field::List(_))
    )
}

/// An LDS for a caller that has none (ALU-only runs).
pub fn empty_lds() -> Lds {
    Lds::new(0, 1)
}

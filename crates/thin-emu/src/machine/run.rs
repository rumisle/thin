//! The machine: dispatch of waves, one step, the semantics'
//! dispatch, branches and waits, barriers and the
//! single-machine runner, the claims' checks and spins
//!

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};

use super::claims::{self, Claims};
use super::facts::{role, Facts, Ids};
use super::launch::{self, Dispatch, EntryState, LaunchSpec};
use super::lds::Lds;
use super::memory::Memory;
use super::wave::Wave;
use super::{alu, memops, Exec, Reports, WgState, POISON};
use crate::tags::{Checker, Plain, Tables};
use crate::{Base, Cause, EmuError, Ins, Program};

fn fault(message: String) -> EmuError {
    EmuError::new(Some(Cause::Fault), message)
}

fn limit(message: String) -> EmuError {
    EmuError::new(Some(Cause::Emulator), message)
}

/// The waves' recorded values of one claim occurrence.
type Held = Vec<(usize, Vec<Vec<u32>>)>;

/// What a step did to the wave's run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Yield {
    /// Keep running.
    Go,
    /// Stopped at a barrier.
    Barrier,
    /// Ended.
    Done,
    /// Parked on buffers it read.
    Parked,
}

/// How an instruction is dispatched, decided once per program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Barrier,
    /// A split barrier's signal (gfx1201 `s_barrier_signal`).
    Signal,
    End,
    Other,
}

/// One rank's interpreter of one kernel.
pub struct Machine {
    /// The target facts.
    pub facts: Facts,
    /// The program.
    pub program: Program,
    /// Instruction texts, for messages.
    pub texts: Vec<String>,
    classes: Vec<Class>,
    /// Per instruction, its index in `facts.unverified`, if there.
    unverified_at: Vec<Option<usize>>,
    /// Labels → instruction index.
    pub labels: HashMap<String, usize>,
    /// The claims by index.
    pub claims: Claims,
    /// VGPRs, AGPRs and LDS bytes of the kernel.
    pub nv: usize,
    /// AGPRs.
    pub na: usize,
    /// LDS bytes.
    pub lds_bytes: usize,
    /// u of: where the workgroup ids go (reference instance).
    pub wg_sgpr: u32,
    /// The checker.
    pub checker: Box<dyn Checker>,
    /// Sum mode.
    pub sum_records: bool,
    /// The IPC policy (on by default).
    pub ipc_policy: bool,
    /// The rank.
    pub rank: usize,
    /// Strict LDS write-write checking: every pair of plain writes of two
    /// waves to one byte in one epoch is a race, equal values too.
    pub lds_strict_ww: bool,
    /// Where the image's address 0 is in memory (`from_spec`; else 0):
    /// a site's offset is its address less this.
    pub origin: u64,
    /// The instructions of illegal dual issues, by index: why.
    pub illegal: BTreeMap<usize, String>,
    /// Run them as if legal, tainting the run.
    pub vopd_run: bool,
    /// The dynamic hazard check's window (instructions; 0: off).
    pub hazard_window: usize,
    /// The instructions whose windows are kept, by index (none: every one).
    pub hazard_watch: Option<Vec<bool>>,
    /// Reads inside the hardware's hazard bound (none: not modelled); needs
    /// `hazard_window` (the waves' windows of recent instructions).
    pub hazard_hw: Option<super::hwhazard::Shared>,
    /// Report same-address lanes of one store writing different values.
    pub same_address_report: bool,
    /// Continue past fatal findings of the kernel's ([`recoverable`]): each
    /// is recorded in `Reports.continued` and what it leaves undefined is
    /// poisoned (registers POISON, LDS bytes the POISON pattern), instead of
    /// the run stopping at it.
    pub keep_going: bool,
    /// Report buffer accesses past num_records inside their allocation
    /// (`buffer_range_short`, not fatal).
    pub buffer_range_report: bool,
    /// `v_cvt_pk_{fp8,bf8}_f32` under an f32 denormal flush giving an fp8 /
    /// bf8 subnormal: assumed kept (counted in `Reports::assumed`) instead of
    /// refused; whether the flush reaches them is not measured (fmode::pk8_check).
    pub fp8_subnormal_keep: bool,
    /// With `keep_going`: poison what a finding leaves undefined (the
    /// default); off, a missing wait's load lands and a raced LDS access
    /// goes ahead as if the program were right there ("assume"), so that the
    /// findings left are those independent of it. A skipped instruction's
    /// destination is poisoned either way.
    pub keep_going_poison: bool,
    /// The float atomics' hook (none: no cost).
    pub atomic_hook: Option<Box<dyn super::AtomicHook>>,
    /// The descriptor asks for CU mode (a workgroup on one CU).
    pub cu_mode: bool,
    /// The reports.
    pub reports: Reports,
    /// The clock the clock reads advance.
    pub clock: u64,
    /// The bounded polls' round counters: instruction index → SGPR.
    pub spin_at: BTreeMap<usize, u32>,
    /// The instructions that read a clock: a loop holding one is never
    /// parked as a spin (its time is state the registers need not show: a
    /// poll bounded by elapsed time ends when the time passes).
    pub clock_at: BTreeSet<usize>,
    /// Print each instruction.
    pub trace: bool,
    /// Record each wave's sequence of instructions (`Reports::sequences`).
    pub wave_sequences: bool,
    /// The sequences of the waves still running, by (workgroup serial, wave).
    live_sequences: HashMap<(usize, usize), Vec<u32>>,
    /// The last LDS a workgroup left.
    pub lds_last: Option<(Vec<u8>, Vec<i64>)>,
    /// A code object's entry: its entry state, the instruction a wave
    /// starts at, and the private bytes per work-item. None for a text
    /// program (the historical entry of `make_waves`).
    pub entry: Option<(EntryState, usize, u32)>,
    /// The MODE register at dispatch (the descriptor's float mode).
    pub mode: u32,
    /// The finite-field fingerprint shadow (none: off, no cost).
    pub field: Option<Box<crate::field::Shadow>>,
    serial: u64,
}

/// A wave initialiser (tests): called on each new wave.
pub type Init<'a> = &'a mut dyn FnMut(&mut Wave);

impl Machine {
    /// A machine over a decoded program, with decoded claims.
    pub fn new(
        program: Program,
        facts: Facts,
        nv: usize,
        na: usize,
        lds_bytes: usize,
    ) -> Result<Machine, EmuError> {
        if program.user_sgprs as usize + 3 > facts.ns
            || program
                .kernarg_sgpr
                .is_some_and(|n| n as usize + 2 > facts.ns)
        {
            return Err(limit("entry registers exceed the SGPR file".into()));
        }
        if let Some(layout) = &program.pc_layout {
            layout.validate(program.ins.len())?;
        }
        let claims = claims::all(&program, &facts)?;
        let texts: Vec<String> = program.ins.iter().map(|i| i.text.clone()).collect();
        let classes = program
            .ins
            .iter()
            .map(|i| {
                if i.canon == "s.endpgm" {
                    Class::End
                } else if i.canon == facts.barrier {
                    Class::Barrier
                } else if i.canon == "s.barrier.signal" {
                    Class::Signal
                } else {
                    Class::Other
                }
            })
            .collect();
        let unverified_at = (program.ins.iter())
            .map(|i| {
                let c = super::facts::base_canon(&i.canon);
                facts.unverified.iter().position(|(u, _, _)| u == c)
            })
            .collect();
        let labels = program.labels.iter().cloned().collect();
        let mut spin_at = BTreeMap::new();
        for (k, ins) in program.ins.iter().enumerate() {
            if ins.comment.starts_with("SPIN") || ins.comment.starts_with("[spin]") {
                if let Some(crate::Operand {
                    base: Base::Reg(f, r, _),
                    ..
                }) = ins.operands.first()
                {
                    if f == "s" {
                        spin_at.insert(k, *r);
                    }
                }
            }
        }
        let clock_at = program
            .ins
            .iter()
            .enumerate()
            .filter(|(_, i)| {
                matches!(
                    i.canon.as_str(),
                    "s.memrealtime" | "s.memtime" | "s.sendmsg.rtn.b64" | "s.sendmsg.rtn.b32"
                ) || i.canon.starts_with("s.getreg")
            })
            .map(|(k, _)| k)
            .collect();
        Ok(Machine {
            wg_sgpr: program.user_sgprs,
            facts,
            texts,
            classes,
            unverified_at,
            labels,
            claims,
            nv,
            na,
            lds_bytes,
            program,
            checker: Box::new(Plain),
            sum_records: false,
            ipc_policy: true,
            rank: 0,
            lds_strict_ww: false,
            reports: Reports::default(),
            clock: 0,
            clock_at,
            spin_at,
            trace: false,
            wave_sequences: false,
            live_sequences: HashMap::new(),
            lds_last: None,
            entry: None,
            mode: 0xF0,
            serial: 0,
            origin: 0,
            illegal: BTreeMap::new(),
            vopd_run: false,
            hazard_window: 0,
            hazard_watch: None,
            hazard_hw: None,
            same_address_report: false,
            keep_going: false,
            buffer_range_report: false,
            fp8_subnormal_keep: false,
            keep_going_poison: true,
            atomic_hook: None,
            cu_mode: false,
            field: None,
        })
    }

    /// The run's `unverified_semantics` findings, one per op executed whose
    /// semantics here rest on something other than a measurement on this
    /// target (with its executions and what it rests on), in place of any
    /// from before: not fatal.
    pub fn report_unverified(&mut self) {
        let kind = crate::Kind::UnverifiedSemantics;
        self.reports.findings.retain(|f| f.kind != kind);
        let target = self.facts.name.clone();
        for (&u, &(count, pc)) in &self.reports.unverified {
            let (_, mnemonic, note) = &self.facts.unverified[u];
            let ins = &self.program.ins[pc];
            self.reports.findings.push(crate::Finding {
                kind,
                site: Some(crate::Site {
                    index: pc,
                    offset: None,
                    text: ins.text.clone(),
                    line: (ins.line > 0).then_some(ins.line),
                    rank: self.rank,
                    workgroup: Default::default(),
                    wave: 0,
                    lanes: None,
                }),
                detail: crate::Detail::default(),
                message: format!(
                    "{mnemonic} ran {count} time{} with semantics not measured on {target} \
                     ({note}): outputs that depend on it are unverified",
                    if count == 1 { "" } else { "s" }
                ),
            });
        }
    }

    /// A machine over a launch spec whose image's virtual address 0 is at
    /// `origin` in memory, with `dynamic_lds` bytes past the static LDS.
    /// `firmware`: the preload firmware mode (a preload kernel starts 256
    /// bytes past its entry, its SGPRs preloaded).
    pub fn from_spec(
        spec: &LaunchSpec,
        facts: Facts,
        origin: u64,
        dynamic_lds: u32,
        firmware: bool,
    ) -> Result<Machine, EmuError> {
        let mut program = (*spec.code).clone();
        if let Some(l) = &mut program.pc_layout {
            for r in &mut l.ranges {
                *r = (r.0 + origin, r.1 + origin);
            }
            l.end += origin;
        }
        let r = &spec.resources;
        if facts.has_a && r.agpr > 0 {
            unify(&mut program, r.vgpr);
        }
        let lds = r.lds as usize + dynamic_lds as usize;
        let mut m = Machine::new(program, facts, r.vgpr as usize, r.agpr as usize, lds)?;
        let mut entry = spec.entry_state.clone();
        let start = match (firmware, spec.entry_state.preload, spec.preload_entry) {
            (true, Some(_), Some(at)) => at,
            (false, Some(_), _) => {
                entry.preload = None;
                spec.entry
            }
            _ => spec.entry,
        };
        m.entry = Some((entry, start, r.private));
        m.mode = launch::mode_of(spec.float_mode);
        m.cu_mode = spec.resources.cu_mode;
        m.origin = origin;
        m.illegal.clone_from(&spec.illegal);
        Ok(m)
    }

    /// The waves of a workgroup at dispatch, from the code object's entry
    /// state (`from_spec`).
    pub fn enter_waves(
        &self,
        d: &Dispatch,
        wgid: impl Into<crate::WorkgroupId>,
        wg: usize,
        xcd: usize,
    ) -> Vec<Wave> {
        let [x, y, z] = wgid.into().0;
        let (e, start, private) = self.entry.as_ref().expect("a machine from a launch spec");
        let waves = (d.items() as usize).div_ceil(self.facts.w).max(1);
        (0..waves)
            .map(|k| {
                let mut wave = Wave::new(k, &self.facts, self.nv.max(1), self.na);
                let ttmp = self.facts.ids == Ids::Ttmp;
                launch::enter(&mut wave, e, d, [x, y, z], k, waves, ttmp, *private);
                wave.mode = self.mode;
                wave.mode_strict = true;
                wave.float_mode = self.facts.float_mode;
                wave.unified = self.facts.has_a && self.na > 0;
                wave.pc = *start;
                wave.private_bytes = *private;
                wave.wg = wg;
                wave.wgx = x;
                wave.wgid = [x, y, z];
                wave.xcd = xcd;
                wave
            })
            .collect()
    }

    /// The waves of a workgroup at dispatch.
    pub fn make_waves(
        &self,
        kernarg: u64,
        wgid: impl Into<crate::WorkgroupId>,
        waves: usize,
        wg: usize,
        xcd: usize,
    ) -> Vec<Wave> {
        let [x, y, z] = wgid.into().0;
        let w = self.facts.w;
        (0..waves)
            .map(|k| {
                let mut wave = Wave::new(k, &self.facts, self.nv.max(1), self.na);
                // MODE starts at its defaults; s_setreg changes it under the
                // target's modelled float modes.
                wave.float_mode = self.facts.float_mode;
                // Bodies retain the historical s[0:1] ABI. A descriptor
                // can disable or relocate the kernarg pointer.
                let kernarg_sgpr = self
                    .program
                    .kernarg_sgpr
                    .or_else(|| self.program.workgroup_ids.is_none().then_some(0));
                if let Some(n) = kernarg_sgpr {
                    wave.s[n as usize] = kernarg as u32;
                    wave.s[n as usize + 1] = (kernarg >> 32) as u32;
                }
                // RDNA4 ISA guide: enabled inputs are packed with
                // no alignment holes. The descriptor ABI orders x, y, z.
                if let Some(enabled) = self.program.workgroup_ids {
                    let mut n = self.wg_sgpr as usize;
                    for (id, enabled) in [x, y, z].into_iter().zip(enabled) {
                        if enabled {
                            wave.s[n] = id;
                            n += 1;
                        }
                    }
                }
                match self.facts.ids {
                    Ids::AfterUser if self.program.workgroup_ids.is_none() => {
                        let u = self.wg_sgpr as usize;
                        if u + 1 < wave.s.len() {
                            wave.s[u] = x;
                            wave.s[u + 1] = y;
                        }
                    }
                    Ids::Ttmp => {
                        wave.ttmp9 = x;
                        wave.ttmp7 = (y & 0xFFFF) | (z & 0xFFFF) << 16;
                    }
                    Ids::AfterUser => {}
                }
                for l in 0..w {
                    wave.v[l] = (l + w * k) as u32;
                }
                wave.private_bytes = self.program.private_bytes;
                wave.wg = wg;
                wave.wgx = x;
                wave.wgid = [x, y, z];
                wave.xcd = xcd;
                wave
            })
            .collect()
    }

    /// Refuses a workgroup of more work-items than the target holds (the
    /// launch's fault: the hardware would not dispatch it).
    pub fn check_workgroup(&self, waves: usize) -> Result<(), EmuError> {
        let items = waves * self.facts.w;
        if items > self.facts.max_workitems as usize {
            return Err(fault(format!(
                "a workgroup of {waves} waves ({items} work-items): {} holds at most {} work-items",
                self.facts.name, self.facts.max_workitems
            )));
        }
        Ok(())
    }

    /// A fresh LDS for a workgroup.
    pub fn new_lds(&self, waves: usize) -> Lds {
        let mut lds = Lds::new(self.lds_bytes, waves);
        lds.strict_ww = self.lds_strict_ww;
        lds
    }

    fn exec<'a>(
        &'a mut self,
        mem: &'a mut Memory,
        tables: &'a mut Tables,
        lds: &'a mut Lds,
        wg: &'a mut WgState,
        pc: usize,
        position: i64,
    ) -> (Exec<'a>, &'a Program) {
        self.serial += 1;
        (
            Exec {
                facts: &self.facts,
                tables,
                checker: &mut *self.checker,
                sum_mode: self.sum_records,
                mem,
                lds,
                epoch: position,
                rank: self.rank,
                reports: &mut self.reports,
                texts: &self.texts,
                wg,
                ipc_policy: self.ipc_policy,
                serial: self.serial,
                pc,
                clock: &mut self.clock,
                same_address: self.same_address_report,
                buffer_range: self.buffer_range_report,
                fp8_subnormal_keep: self.fp8_subnormal_keep,
                atomic_hook: self.atomic_hook.as_deref_mut(),
                cur_access: None,
            },
            &self.program,
        )
    }

    /// One step of a wave; an error carries its site.
    pub fn step(
        &mut self,
        w: &mut Wave,
        mem: &mut Memory,
        tables: &mut Tables,
        lds: &mut Lds,
        wg: &mut WgState,
    ) -> Result<Yield, EmuError> {
        let pc = w.pc;
        let issued = w.nins;
        let seq = w.seq;
        lds.soft = self.keep_going;
        match self.step_at(w, mem, tables, lds, wg) {
            Ok(y) => Ok(y),
            Err(mut err) => {
                if err.site.is_none() {
                    err.site = self.site(w, pc).map(Box::new);
                }
                // Only an instruction that issued (pc moved on) is skipped.
                if !(self.keep_going && w.nins > issued && recoverable(&err)) {
                    return Err(err);
                }
                self.continued(err);
                self.soft_lds(w, lds, pc);
                // Skipped: what it would have written is undefined; a store
                // does not happen.
                let ins = &self.program.ins[pc];
                if let Some((f, a, n)) = dest_of(&self.facts, ins) {
                    w.poison(&f, a, n);
                }
                // It still counts on its counter, as issued on the GPU, so
                // the waits after it retire what they would have.
                if let Some(c) = super::pending::issues(&self.facts, ins) {
                    if w.seq.get(c) == seq.get(c) {
                        if ins.kind == "vmem" {
                            w.vm_ops.push(super::wave::VmOp {
                                counter: c,
                                seq: w.seq[c],
                                store: !ins.canon.contains(".load"),
                                records: Vec::new(),
                                access: 0,
                            });
                        }
                        w.seq[c] += 1;
                    }
                }
                Ok(Yield::Go)
            }
        }
    }

    /// Records a fatal finding a continuing launch went past: once per
    /// (kind, instruction), the repeats counted; at most
    /// [`CONTINUED_MAX`] distinct ones are kept.
    pub(crate) fn continued(&mut self, err: EmuError) {
        let Some(f) = err.finding() else { return };
        let key = (f.kind, f.site.as_ref().map_or(usize::MAX, |s| s.index));
        let r = &mut self.reports;
        let n = r.continued_counts.entry(key).or_insert(0);
        *n += 1;
        if *n == 1 && r.continued.len() < CONTINUED_MAX {
            r.continued.push(f);
        }
        r.tainted = true;
    }

    /// The LDS races kept in soft mode during the instruction at `pc`:
    /// recorded; a raced write's bytes become the POISON pattern, a raced
    /// read's result POISON.
    fn soft_lds(&mut self, w: &mut Wave, lds: &mut Lds, pc: usize) {
        if lds.soft_hits.is_empty() {
            return;
        }
        let poison = POISON.to_le_bytes();
        for (mut err, bytes, write) in std::mem::take(&mut lds.soft_hits) {
            if err.site.is_none() {
                err.site = self.site(w, pc).map(Box::new);
            }
            self.continued(err);
            if !self.keep_going_poison {
                continue;
            }
            if write {
                for j in bytes {
                    if let Some(b) = lds.data.get_mut(j as usize) {
                        *b = poison[j as usize % 4];
                    }
                }
            } else if let Some((f, a, n)) = dest_of(&self.facts, &self.program.ins[pc]) {
                w.poison(&f, a, n);
            }
        }
    }

    /// The dynamic hazard check: `pc` joins the wave's window of recent
    /// instructions; a window not seen before is kept. A rolling
    /// polynomial hash over the window keeps this a few operations per
    /// instruction.
    fn record_window(&mut self, w: &mut Wave, pc: usize) {
        const B: u64 = 0x0000_0100_0000_01B3;
        let n = self.hazard_window;
        let x = pc as u64 + 1;
        let mut h = w.recent_hash.wrapping_mul(B).wrapping_add(x);
        if w.recent.len() == n {
            let old = w.recent.pop_front().expect("a full window") as u64 + 1;
            h = h.wrapping_sub(old.wrapping_mul(B.wrapping_pow(n as u32)));
        }
        w.recent.push_back(pc);
        w.recent_hash = h;
        if (self.hazard_watch.as_ref()).is_some_and(|on| !on.get(pc).copied().unwrap_or(false)) {
            return;
        }
        self.reports
            .windows
            .entry(h)
            .or_insert_with(|| w.recent.iter().copied().collect());
    }

    /// The site of the instruction at `pc` in wave `w`.
    pub(crate) fn site(&self, w: &Wave, pc: usize) -> Option<crate::Site> {
        let ins = self.program.ins.get(pc)?;
        let offset = (self.program.pc_layout.as_ref())
            .and_then(|l| l.ranges.get(pc))
            .map(|r| r.0 - self.origin);
        Some(crate::Site {
            index: pc,
            offset,
            text: ins.text.clone(),
            line: (ins.line > 0).then_some(ins.line),
            rank: self.rank,
            workgroup: w.wgid,
            wave: w.wid,
            lanes: None,
        })
    }

    fn step_at(
        &mut self,
        w: &mut Wave,
        mem: &mut Memory,
        tables: &mut Tables,
        lds: &mut Lds,
        wg: &mut WgState,
    ) -> Result<Yield, EmuError> {
        let pc = w.pc;
        if pc >= self.program.ins.len() {
            self.wave_end(w, mem, lds, wg);
            return Ok(Yield::Done);
        }
        if let Some(regs) = self.claims.undefined.get(&pc) {
            for (f, a, n) in regs {
                w.poison(f, *a, *n);
            }
        }
        if let Some(list) = self.claims.assume.get(&pc) {
            for a in list {
                check_assume(w, a, pc)?;
            }
        }
        if let Some(u) = self.claims.uniform.get(&pc) {
            let vals = u
                .regs
                .iter()
                .map(|(f, a, n)| {
                    if f == "s" {
                        (*a..*a + *n)
                            .map(|r| w.s.get(r as usize).copied().unwrap_or(POISON))
                            .collect()
                    } else {
                        // A named register: its dwords as an instruction reads them.
                        let o = crate::Operand {
                            base: Base::Reg(f.clone(), *a, *n),
                            neg: false,
                            abs: false,
                        };
                        let v = w.sread64(&o).unwrap_or(u64::from(POISON));
                        (0..*n).map(|k| (v >> (32 * k)) as u32).collect()
                    }
                })
                .collect();
            w.uniform.push((pc, vals));
        }
        if let Some(why) = self.illegal.get(&pc) {
            if !self.vopd_run {
                return Err(fault(format!(
                    "an illegal dual issue executes: {why} (the hardware does not function \
                     correctly; checks vopd=\"run\" runs it as if legal, tainting the run)"
                ))
                .with_kind(crate::Kind::Encoding));
            }
            self.reports.tainted = true;
        }
        if self.hazard_window > 0 {
            self.record_window(w, pc);
        }
        w.pc += 1;
        w.nins += 1;
        self.reports.stats.ins += 1;
        if self.reports.pcs.len() != self.program.ins.len() {
            self.reports.pcs.resize(self.program.ins.len(), 0);
        }
        self.reports.pcs[pc] += 1;
        if self.wave_sequences {
            (self.live_sequences.entry((wg.serial, w.wid)).or_default()).push(pc as u32);
        }
        if let Some(u) = self.unverified_at[pc] {
            self.reports.unverified.entry(u).or_insert((0, pc)).0 += 1;
        }
        if self.trace {
            println!("w{} {pc} {}", w.wid, self.texts[pc]);
        }
        match self.classes[pc] {
            Class::Barrier => {
                // A split barrier (gfx1201): its generation completes once
                // every live wave signalled it; a wait returns once its
                // generation completed. A wait with no signal before it
                // never returns. A workgroup of one wave: no barrier. (The
                // abstract `barrier` of target-neutral programs is whole.)
                let split = self.texts[pc].starts_with("s_barrier_wait");
                if split {
                    if wg.barrier_marks.len() <= 1 {
                        w.signaled = false;
                        return Ok(Yield::Go);
                    }
                    if !w.signaled {
                        return Err(EmuError::new(
                            Some(Cause::Deadlock),
                            format!(
                                "wave {} at {pc} `{}`: no s_barrier_signal of this wave before it, so the barrier never completes",
                                w.wid, self.texts[pc]
                            ),
                        ));
                    }
                    if wg.epoch > w.signal_gen {
                        Self::pass_barrier(w, mem, (self.rank, wg.serial, w.wid));
                        return Ok(Yield::Go);
                    }
                }
                w.at_barrier = true;
                w.at_fence = self.program.ins[pc].comment.starts_with("LDS_FENCE")
                    || self.program.ins[pc].comment.starts_with("[lds fence]");
                return Ok(Yield::Barrier);
            }
            Class::End => {
                self.wave_end(w, mem, lds, wg);
                return Ok(Yield::Done);
            }
            Class::Signal if wg.barrier_marks.len() <= 1 => {}
            Class::Signal => {
                let t = self.texts[pc].trim_end();
                if !t.ends_with(" -1") {
                    return Err(limit(format!(
                        "`{t}`: only the workgroup barrier (-1) is modelled"
                    )));
                }
                if w.signaled {
                    return Err(limit(format!(
                        "wave {} `{t}`: a second signal before its wait is not modelled",
                        w.wid
                    )));
                }
                w.signaled = true;
                w.signal_gen = wg.epoch;
                // The frontier and the happens-before clock the barrier
                // passes on are this wave's at its signal.
                w.signal_mark = Some(w.mark);
                if let Some(r) = mem.races.as_mut().filter(|r| r.hb) {
                    let pending: Vec<u32> = w
                        .vm_ops
                        .iter()
                        .map(|o| o.access)
                        .chain(w.smem_accesses.iter().copied())
                        .collect();
                    r.signal((self.rank, wg.serial, w.wid), &pending);
                }
            }
            Class::Other => {}
        }
        let kind = self.program.ins[pc].kind.as_str();
        match kind {
            "salu" | "smem" | "branch" | "wait" | "nop" => self.reports.stats.salu += 1,
            "valu" => self.reports.stats.valu += 1,
            _ => {}
        }
        // A counted op on a full counter issues once its oldest op has
        // returned (Facts::caps): that op lands first.
        if let Some(c) = super::pending::issues(&self.facts, &self.program.ins[pc]) {
            let cap = self.facts.caps[c];
            if cap != u64::MAX && w.seq[c] - w.retired[c] >= cap {
                let position = super::position::of(w.passed, w.signaled);
                let (mut e, _) = self.exec(mem, tables, lds, wg, pc, position);
                wait(&mut e, w, c, cap - 1);
                let issued = w.seq[c];
                super::pending::retire(w, c, cap - 1, issued);
                self.reports.stats.full_counter += 1;
            }
        }
        // a register a pending load writes is touched by no other
        // instruction (the waits excepted); a landing op's write is kept.
        let mut overwritten: Vec<(char, u32, u32, bool)> = Vec::new();
        let in_flight = {
            let ins = &self.program.ins[pc];
            let ordered = super::pending::in_order(&self.facts, ins);
            if ins.canon.starts_with("s.wait") {
                None
            } else {
                super::pending::check(w, ins, ordered)
                    .map_err(|err| wrap(err, w.wid, pc, ins))
                    .err()
                    .map(|e| (e, ordered))
            }
        };
        if let Some((mut err, ordered)) = in_flight {
            if !self.keep_going {
                return Err(err);
            }
            // The loads land now; what the instruction reads of them is
            // undefined, and so is what it writes over them (the load may
            // land after it).
            err.site = self.site(w, pc).map(Box::new);
            self.continued(err);
            let hits = super::pending::force(w, &self.program.ins[pc], ordered);
            if self.keep_going_poison {
                for &(f, a, n, _) in &hits {
                    w.poison(&f.to_string(), a, n);
                }
                overwritten = hits.into_iter().filter(|h| h.3).collect();
            }
        }
        let landing = {
            let ins = &self.program.ins[pc];
            let ordered = super::pending::in_order(&self.facts, ins);
            super::pending::landing(&self.facts, ins).map(|(c, unordered, dest)| {
                let seq = w.seq.get(c).copied().unwrap_or(0);
                (super::pending::before(w, dest), c, seq, unordered, ordered)
            })
        };
        let position = super::position::of(w.passed, w.signaled);
        let hw_fix = if self.hazard_hw.is_some() {
            Some(self.hw_before(w, pc)?)
        } else {
            None
        };
        let taken = if self.field.is_none() {
            // (the shadow off: the instruction alone)
            let (mut e, program) = self.exec(mem, tables, lds, wg, pc, position);
            let ins = &program.ins[pc];
            semantics(&mut e, w, ins, &program.labels, program.pc_layout.as_ref())
                .map_err(|err| wrap(err, w.wid, pc, ins))
        } else {
            self.step_field(w, mem, tables, lds, wg, pc, position)
        };
        if let Some(fix) = hw_fix {
            self.hw_after(w, pc, fix);
        }
        let taken = taken?;
        for (f, a, n, _) in overwritten {
            w.poison(&f.to_string(), a, n);
        }
        self.soft_lds(w, lds, pc);
        let ins = &self.program.ins[pc];
        if let Some((before, c, seq, unordered, ordered)) = landing {
            // A transposing load fills lanes from others' data: all of them.
            let lanes = if ins.canon.split('.').any(|p| p == "tr") {
                u64::MAX
            } else {
                w.exec
            };
            super::pending::record(w, before, pc, &ins.text, c, seq, unordered, ordered, lanes);
        }
        // An edge claim poisons its registers when its edge is taken.
        if let Some(regs) = self.claims.edges.get(&(pc, w.pc)) {
            for (f, a, n) in regs {
                w.poison(f, *a, *n);
            }
        }
        if let Some(target) = taken {
            if target <= pc {
                return Ok(self.spin_check(w, mem, pc, target));
            }
        }
        Ok(Yield::Go)
    }

    /// The spin check at a taken backward branch.
    fn spin_check(&mut self, w: &mut Wave, mem: &Memory, pc: usize, target: usize) -> Yield {
        if self.clock_at.range(target..=pc).next().is_some() {
            w.head = None;
            w.watch.clear();
            return Yield::Go;
        }
        let zeroed: BTreeSet<u32> = self.spin_at.range(target..=pc).map(|(_, r)| *r).collect();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (target, w.exec, w.exec_hi, w.vcc, w.vcc_hi, w.scc, w.m0).hash(&mut h);
        for (i, s) in w.s.iter().enumerate() {
            if zeroed.contains(&(i as u32)) {
                0u32.hash(&mut h);
            } else {
                s.hash(&mut h);
            }
        }
        w.v.hash(&mut h);
        w.a.hash(&mut h);
        let hash = h.finish();
        if let Some((prev, progress)) = w.head {
            if prev == hash && progress == w.progress && !w.watch.is_empty() {
                w.parked = Some(w.watch.iter().map(|(b, v)| (*b, *v)).collect());
                w.spin_regs = zeroed.into_iter().collect();
                let _ = mem;
                return Yield::Parked;
            }
        }
        w.head = Some((hash, w.progress));
        w.watch.clear();
        Yield::Go
    }

    /// Times out a parked wave's bounded poll: its spin counters
    /// are set to run out and it runs again. Whether it had any.
    pub fn time_out(w: &mut Wave) -> bool {
        if w.parked.is_none() || w.spin_regs.is_empty() {
            return false;
        }
        for reg in std::mem::take(&mut w.spin_regs) {
            if let Some(s) = w.s.get_mut(reg as usize) {
                *s = 0x7FFF_FFFF;
            }
        }
        w.parked = None;
        w.head = None;
        w.watch.clear();
        true
    }

    /// Whether a parked wave may run again: one of its buffers changed.
    pub fn awake(w: &mut Wave, mem: &Memory) -> bool {
        let Some(on) = &w.parked else { return true };
        let woke = on
            .iter()
            .any(|(b, v)| mem.bufs.get(*b).is_some_and(|x| x.version != *v));
        if woke {
            w.parked = None;
            w.head = None;
            w.watch.clear();
        }
        woke
    }

    /// A wave's end.
    pub fn wave_end(&mut self, w: &mut Wave, mem: &mut Memory, lds: &mut Lds, wg: &WgState) {
        if w.done {
            return;
        }
        w.done = true;
        w.at_barrier = false;
        if let Some(seq) = self.live_sequences.remove(&(wg.serial, w.wid)) {
            let first = (wg.serial, w.wid);
            self.reports.sequences.entry(seq).or_insert((0, first)).0 += 1;
        }
        super::pending::retire_all(w); // Every pending write lands.
        self.reports.stats.wave_ins_max = self.reports.stats.wave_ins_max.max(w.nins);
        if w.wid < lds.waves.len() {
            lds.wave_end(w.wid, super::position::of(w.passed, w.signaled));
        }
        let pending: Vec<usize> = w
            .vm_ops
            .iter()
            .flat_map(|o| o.records.iter().copied())
            .collect();
        mem.flight.wave_end(&pending);
        if let Some(r) = mem.races.as_mut() {
            r.wave_end((self.rank, wg.serial, w.wid));
        }
    }

    /// Runs a wave until it stops at a barrier, ends or parks; with a
    /// budget, at most that many instructions.
    pub fn run_wave(
        &mut self,
        w: &mut Wave,
        mem: &mut Memory,
        tables: &mut Tables,
        lds: &mut Lds,
        wg: &mut WgState,
        budget: u64,
    ) -> Result<Yield, EmuError> {
        let mut n = 0;
        loop {
            if w.done {
                return Ok(Yield::Done);
            }
            let y = self.step(w, mem, tables, lds, wg)?;
            if y != Yield::Go {
                return Ok(y);
            }
            n += 1;
            if budget > 0 && n >= budget {
                return Ok(Yield::Go);
            }
        }
    }

    /// Releases a workgroup's barrier.
    pub fn release(
        &mut self,
        waves: &mut [Wave],
        lds: &mut Lds,
        wg: &mut WgState,
        mem: &mut Memory,
    ) -> Result<(), EmuError> {
        // Happens-before: a barrier joins the members' completed accesses
        // (at their signals), each at its wait.
        if let Some(r) = mem.races.as_mut().filter(|r| r.hb) {
            let members: Vec<_> = waves
                .iter()
                .filter(|w| !w.done)
                .map(|w| {
                    let pending = w
                        .vm_ops
                        .iter()
                        .map(|o| o.access)
                        .chain(w.smem_accesses.iter().copied())
                        .collect();
                    ((self.rank, wg.serial, w.wid), pending)
                })
                .collect();
            r.barrier(&members);
        }
        let waiting: Vec<(usize, bool)> = waves
            .iter()
            .filter(|w| w.at_barrier && !w.done)
            .map(|w| (w.wid, w.at_fence))
            .collect();
        let fence = waiting.iter().any(|(_, f)| *f);
        if fence {
            lds.fence(wg.epoch + 1, &waiting, &self.texts)?;
        }
        for w in waves.iter_mut() {
            if w.at_barrier {
                w.at_barrier = false;
                w.at_fence = false;
                Self::pass_barrier(w, mem, (self.rank, wg.serial, w.wid));
            }
        }
        wg.epoch += 1;
        wg.barrier_marks = waves
            .iter_mut()
            .map(|w| w.signal_mark.take().unwrap_or(w.mark))
            .collect();
        self.check_uniform(waves)
    }

    /// A wave passes a barrier's wait.
    fn pass_barrier(w: &mut Wave, mem: &mut Memory, key: (usize, usize, usize)) {
        w.signaled = false;
        w.passed += 1;
        if let Some(r) = mem.races.as_mut() {
            r.pass(key);
        }
    }

    /// Whether a workgroup's barrier generation is complete: every live
    /// wave arrived (signalled it, or waits at a whole barrier) and one
    /// is live.
    pub fn barrier_complete(waves: &[Wave], wg: &WgState) -> bool {
        let here =
            |w: &Wave| (w.signaled && w.signal_gen == wg.epoch) || (w.at_barrier && !w.signaled);
        waves.iter().all(|w| w.done || here(w)) && waves.iter().any(|w| !w.done && here(w))
    }

    /// The uniform claims' check: the k-th record of every wave
    /// equals the first wave's.
    pub fn check_uniform(&mut self, waves: &mut [Wave]) -> Result<(), EmuError> {
        let mut by: BTreeMap<(usize, usize), Held> = BTreeMap::new();
        for w in waves.iter() {
            let mut count: HashMap<usize, usize> = HashMap::new();
            for (pc, vals) in &w.uniform {
                let k = count.entry(*pc).or_default();
                by.entry((*pc, *k)).or_default().push((w.wid, vals.clone()));
                *k += 1;
            }
        }
        for w in waves.iter_mut() {
            w.uniform.clear();
        }
        for ((pc, _), list) in by {
            let (a, first) = &list[0];
            for (b, vals) in &list[1..] {
                if vals != first {
                    let text = &self.claims.uniform[&pc].text;
                    return Err(fault(format!(
                        "`; {text}` before instruction {pc} is false: wave {a} holds {}, wave {b} {} (Builder.uniform's claim: alike in every wave)",
                        claims::held_text(first),
                        claims::held_text(vals)
                    )));
                }
            }
        }
        Ok(())
    }

    /// Runs one workgroup on the single-machine runner.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wg(
        &mut self,
        mem: &mut Memory,
        tables: &mut Tables,
        kernarg: u64,
        wgid: impl Into<crate::WorkgroupId>,
        waves: usize,
        wg_serial: usize,
        init: Option<Init<'_>>,
    ) -> Result<(Vec<Wave>, Lds), EmuError> {
        self.check_workgroup(waves)?;
        let mut ws = self.make_waves(kernarg, wgid, waves, wg_serial, 0);
        if let Some(f) = init {
            for w in &mut ws {
                f(w);
            }
        }
        self.run_group(ws, mem, tables, wg_serial)
    }

    /// Runs one workgroup of a launch-spec machine (`from_spec`) on the
    /// single-machine runner.
    pub fn run_dispatch(
        &mut self,
        mem: &mut Memory,
        tables: &mut Tables,
        d: &Dispatch,
        wgid: impl Into<crate::WorkgroupId>,
        wg_serial: usize,
    ) -> Result<(Vec<Wave>, Lds), EmuError> {
        let waves = (d.items() as usize).div_ceil(self.facts.w).max(1);
        if d.items() as usize > self.facts.max_workitems as usize {
            return Err(fault(format!(
                "a workgroup of {} work-items: {} holds at most {}",
                d.items(),
                self.facts.name,
                self.facts.max_workitems
            )));
        }
        let ws = self.enter_waves(d, wgid, wg_serial, 0);
        debug_assert_eq!(ws.len(), waves);
        self.run_group(ws, mem, tables, wg_serial)
    }

    /// Runs a workgroup's waves to their end.
    fn run_group(
        &mut self,
        mut ws: Vec<Wave>,
        mem: &mut Memory,
        tables: &mut Tables,
        wg_serial: usize,
    ) -> Result<(Vec<Wave>, Lds), EmuError> {
        let waves = ws.len();
        let mut lds = self.new_lds(waves);
        let mut wg = WgState {
            serial: wg_serial,
            epoch: 0,
            barrier_marks: vec![-1; waves],
        };
        let mut timeouts = 0;
        loop {
            let mut ran = false;
            for i in 0..ws.len() {
                if ws[i].done || ws[i].at_barrier || !Machine::awake(&mut ws[i], mem) {
                    continue;
                }
                let mut w = std::mem::replace(&mut ws[i], Wave::new(0, &self.facts, 0, 0));
                let r = self.run_wave(&mut w, mem, tables, &mut lds, &mut wg, 0);
                ws[i] = w;
                if r? == Yield::Done {
                    timeouts = 0;
                }
                ran = true;
            }
            if ws.iter().all(|w| w.done) {
                break;
            }
            if Self::barrier_complete(&ws, &wg) {
                self.release(&mut ws, &mut lds, &mut wg, mem)?;
                continue;
            }
            // Every wave left is parked on memory only this workgroup could
            // change: its bounded polls time out, else nothing can run.
            if !ran {
                if !ws
                    .iter_mut()
                    .fold(false, |any, w| Machine::time_out(w) | any)
                {
                    return Err(self.deadlock(&ws, mem));
                }
                timeouts += 1;
                if timeouts > super::cluster::TIMEOUTS {
                    return Err(EmuError::new(
                        Some(Cause::Deadlock),
                        format!(
                            "bounded polls timed out {} times in a row, no wave ending",
                            super::cluster::TIMEOUTS
                        ),
                    ));
                }
            }
        }
        self.check_uniform(&mut ws)?;
        self.lds_last = Some((lds.data.clone(), lds.tags.clone()));
        Ok((ws, lds))
    }
}

impl Machine {
    /// The single-machine runner's deadlock: no wave of the workgroup can run.
    fn deadlock(&self, ws: &[Wave], mem: &Memory) -> EmuError {
        let parts: Vec<String> = (ws.iter().filter(|w| !w.done))
            .map(|w| match &w.parked {
                Some(on) => {
                    let mut bufs: Vec<usize> = on.iter().map(|(b, _)| *b).collect();
                    bufs.sort_unstable();
                    bufs.dedup();
                    let names: Vec<&str> = (bufs.iter())
                        .filter_map(|b| mem.bufs.get(*b).map(|x| x.name.as_str()))
                        .collect();
                    format!("wave {} waits on {}", w.wid, names.join(", "))
                }
                None => format!("wave {} at a barrier", w.wid),
            })
            .collect();
        EmuError::new(
            Some(Cause::Deadlock),
            format!("deadlock: no wave can run: {}", parts.join("; ")),
        )
    }
}

fn check_assume(w: &Wave, a: &claims::Assume, pc: usize) -> Result<(), EmuError> {
    let (f, first, count) = (&a.reg.0, a.reg.1, a.reg.2);
    if f == "s" {
        let v = (0..count).fold(0u64, |acc, k| {
            acc | u64::from(w.s.get((first + k) as usize).copied().unwrap_or(POISON)) << (32 * k)
        });
        let v = if count == 1 { v & 0xFFFF_FFFF } else { v };
        if v < a.lo || v > a.hi {
            return Err(fault(claims::assume_false(&a.text, pc, w.wid, None, v)));
        }
        return Ok(());
    }
    let wn = w.w;
    for l in 0..wn {
        if w.exec >> l & 1 == 0 {
            continue;
        }
        let r = first as usize;
        let file = if f == "a" { &w.a } else { &w.v };
        let v = u64::from(file.get(r * wn + l).copied().unwrap_or(POISON));
        if v < a.lo || v > a.hi {
            return Err(fault(claims::assume_false(&a.text, pc, w.wid, Some(l), v)));
        }
    }
    Ok(())
}

/// One unified VGPR file (CDNA 3 and 4): the architected VGPRs from 0, the
/// accumulation VGPRs from the descriptor's ACCUM_OFFSET (`accum`), within
/// the VGPRs allocated. A code object's `v[r..]` wholly at or past `accum`
/// is the register range `a[r - accum..]` names; its operands are renamed so.
/// A range across `accum` keeps its name; its dwords past `accum` are the
/// accumulation registers at access (`Wave::unified`).
fn unify(program: &mut crate::Program, accum: u32) {
    for ins in &mut program.ins {
        for o in &mut ins.operands {
            if let Base::Reg(f, r, _) = &mut o.base {
                if f == "v" && *r >= accum {
                    *f = "a".to_owned();
                    *r -= accum;
                }
            }
        }
    }
}

/// Wrap a native execution error with instruction context.
/// The most distinct fatal findings a continuing launch keeps.
pub const CONTINUED_MAX: usize = 1000;

/// Whether a continuing launch goes past this error: a fault of the
/// kernel's whose effect is undefined state (a missing wait, an access out
/// of bounds, an uninitialized address, a race), not a deadlock, a limit or
/// something the emulator does not model.
pub fn recoverable(err: &EmuError) -> bool {
    matches!(
        err.category(),
        Some(
            crate::Kind::MissingWait
                | crate::Kind::OutOfBounds
                | crate::Kind::UninitializedRead
                | crate::Kind::LdsRace
                | crate::Kind::GlobalRace
        )
    )
}

/// The registers an instruction writes through its first operand, if it
/// writes any there: not a store, a non-returning atomic, a branch, a wait.
pub(crate) fn dest_of(facts: &Facts, ins: &Ins) -> Option<(String, u32, u32)> {
    let c = ins.canon.as_str();
    let no_dest = matches!(ins.kind.as_str(), "branch" | "wait" | "nop")
        || c.contains(".store")
        || c.contains(".write")
        || c.contains(".load.lds.")
        || (ins.kind == "vmem" && ins.field("lds").is_some())
        || (c.contains(".atomic") && facts.atomic_returns(ins) != Some(true))
        || (ins.kind == "ds"
            && !(c.starts_with("ds.load")
                || c.contains(".rtn")
                || c.contains("permute")
                || c.contains("swizzle")));
    if no_dest {
        return None;
    }
    match &ins.operands.first()?.base {
        Base::Reg(f, a, n) if f == "v" || f == "s" || f == "a" => Some((f.clone(), *a, *n)),
        _ => None,
    }
}

fn wrap(err: EmuError, wid: usize, pc: usize, ins: &Ins) -> EmuError {
    if err.message.contains(&ins.text) {
        return err;
    }
    EmuError {
        message: format!("wave {wid} at {pc} `{}`: {}", ins.text, err.message),
        ..err
    }
}

/// The semantics of one instruction: `Some(target)` for a taken
/// branch. A code-object launch on a target whose MODE is modelled runs
/// float ops under the wave's round and denormal modes (fmode).
fn semantics(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    labels: &[(String, usize)],
    pc_layout: Option<&super::pc::Layout>,
) -> Result<Option<usize>, EmuError> {
    if !(w.float_mode && (w.mode & 0xFF != 0xF0 || w.mode >> 23 & 1 == 1)) {
        return semantics_of(e, w, ins, labels, pc_layout);
    }
    let canon = ins.canon.trim_end_matches(".e64").trim_end_matches(".e32");
    if let Some(bf8) = super::fmode::pk8_flush(w, canon) {
        let r = semantics_of(e, w, ins, labels, pc_layout)?;
        let n = super::fmode::pk8_check(w, ins, bf8, e.fp8_subnormal_keep)?;
        if n > 0 {
            let key = ("fp8_subnormal_kept".to_string(), e.pc);
            *e.reports.assumed.entry(key).or_default() += n;
        }
        return Ok(r);
    }
    let plan = super::fmode::prepare(w, ins, canon)?;
    let r = semantics_of(e, w, ins, labels, pc_layout);
    w.read_flush = None;
    let r = r?;
    if let Some(p) = plan {
        super::fmode::finish(p, w, ins)?;
    }
    Ok(r)
}

#[allow(clippy::too_many_lines)]
fn semantics_of(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    labels: &[(String, usize)],
    pc_layout: Option<&super::pc::Layout>,
) -> Result<Option<usize>, EmuError> {
    if w.mode >> GPR_IDX_EN & 1 == 1
        && ins.canon.starts_with("v.")
        && !ins.canon.starts_with("v.movrel")
    {
        let moved = gpr_indexed(w, ins)?;
        return semantics_inner(e, w, &moved, labels, pc_layout);
    }
    semantics_inner(e, w, ins, labels, pc_layout)
}

/// MODE.GPR_IDX_EN (CDNA3 ISA 3.3, the MODE register).
pub(crate) const GPR_IDX_EN: u32 = 27;

/// CDNA3 ISA, GPR indexing (S_SET_GPR_IDX_ON): while MODE.GPR_IDX_EN is
/// set, a VALU instruction's VGPR sources SRC0, SRC1, SRC2 and its VGPR
/// destination, as M0[12..15] enable them, name the register M0[7:0]
/// past the one written. Sources and the destination by the form's operand
/// roles; an index past the file is the program's fault.
fn gpr_indexed(w: &Wave, ins: &Ins) -> Result<Ins, EmuError> {
    if ins.roles.len() != ins.operands.len() {
        return Err(limit(format!(
            "{}: GPR index mode is on and the operands' roles are not known",
            ins.text
        )));
    }
    let (by, enable) = (w.m0 & 0xFF, w.m0 >> 12 & 0xF);
    let mut out = ins.clone();
    let (mut src, mut dst_seen) = (0u32, false);
    for (o, &role) in out.operands.iter_mut().zip(&ins.roles) {
        let bit = if role & 2 != 0 {
            let first = !dst_seen;
            dst_seen = true;
            first.then_some(3)
        } else if role & 1 != 0 {
            src += 1;
            (src <= 3).then_some(src - 1)
        } else {
            None
        };
        let Some(bit) = bit else { continue };
        if enable >> bit & 1 == 0 {
            continue;
        }
        if let Base::Reg(f, r, n) = &mut o.base {
            if f == "v" {
                let at = r
                    .checked_add(by)
                    .filter(|&at| (at + *n) as usize <= w.vt.len());
                *r = at.ok_or_else(|| {
                    fault(format!(
                        "{}: GPR index {by} moves v{r} past the {}-register file",
                        ins.text,
                        w.vt.len()
                    ))
                })?;
            }
        }
    }
    out.text = format!("{} (GPR index {by})", ins.text);
    Ok(out)
}

fn semantics_inner(
    e: &mut Exec<'_>,
    w: &mut Wave,
    ins: &Ins,
    labels: &[(String, usize)],
    pc_layout: Option<&super::pc::Layout>,
) -> Result<Option<usize>, EmuError> {
    for omod in ["clamp", "mul", "div", "omod"] {
        let allowed_clamp = omod == "clamp"
            && (ins.canon.starts_with("v.pk.")
                || ins.canon == "v.dot2.f32.bf16"
                || ins.canon == "v.dot2.f32.f16"
                || ins.canon.trim_end_matches(".e64") == "v.cvt.pk.bf16.f32"
                || [
                    "v.add.u16.sdwa",
                    "v.sub.u16.sdwa",
                    "v.add.u32.sdwa",
                    "v.sub.u32.sdwa",
                ]
                .contains(&ins.canon.as_str())
                || [
                    "v.add.u32",
                    "v.sub.u32",
                    "v.subrev.u32",
                    "v.add.nc.i32",
                    "v.sub.nc.i32",
                    "v.add.i32",
                    "v.sub.i32",
                ]
                .contains(&ins.canon.trim_end_matches(".e64"))
                || ins.canon.starts_with("v.wmma.i32."));
        if ins.field(omod).is_some() && !allowed_clamp {
            return Err(limit(format!(
                "`{}`: its output modifier (clamp, mul, div) is not modelled for {}",
                ins.text, ins.canon
            )));
        }
    }
    let canon = ins.canon.trim_end_matches(".e64").trim_end_matches(".e32");
    // CDNA4 S_SETVSKIP: VSKIP = S0.u32[S1.u32[4:0]]; while it is set no
    // VOP*/MUBUF/MIMG/DS/FLAT instruction issues (nor touches a counter).
    if canon == "s.setvskip" {
        let (a, b) = (
            w.sread(&ins.operands[0])? as u32,
            w.sread(&ins.operands[1])? as u32,
        );
        w.vskip = (a >> (b & 31)) & 1 != 0;
        return Ok(None);
    }
    if w.vskip && matches!(ins.kind.as_str(), "valu" | "vmem" | "ds" | "matrix") {
        return Ok(None);
    }
    if super::pc::is_pc(canon) {
        return super::pc::execute(canon, w, ins, pc_layout, e.pc);
    }
    let label = |l: &str| -> Result<usize, EmuError> {
        labels
            .iter()
            .rev()
            .find(|(n, _)| n == l)
            .map(|(_, i)| *i)
            .ok_or_else(|| {
                limit(format!(
                    "{}: a branch to a missing label {l} (internal)",
                    ins.text
                ))
            })
    };
    let target = || -> Result<usize, EmuError> {
        match ins.operands.first().map(|o| &o.base) {
            Some(Base::Label(l)) => label(l),
            _ => Err(fault(format!("{}: no label", ins.text))),
        }
    };
    // RDNA4's combined waits (S_WAIT_LOADCNT_DSCNT, S_WAIT_STORECNT_DSCNT):
    // the first count in SIMM16[13:8], DScnt in SIMM16[5:0]; each acts as
    // its own wait would.
    if let Some(first) = canon
        .strip_prefix("s.wait.")
        .and_then(|c| c.strip_suffix(".dscnt"))
        .filter(|c| matches!(*c, "loadcnt" | "storecnt"))
    {
        let v = match ins.operands.first().map(|o| &o.base) {
            Some(Base::Literal(v, _)) => u64::from(*v),
            _ => alu::int_field(ins, "simm16", 0) as u64,
        };
        for (name, n) in [(first, v >> 8 & 63), ("dscnt", v & 63)] {
            let Some(wt) = (e.facts.waits.iter()).find(|x| x.canon == format!("s.wait.{name}"))
            else {
                return Err(limit(format!(
                    "{}: no {name} wait on this target",
                    ins.text
                )));
            };
            for (_, roles, _) in &wt.counts.clone() {
                for &r in roles {
                    wait(e, w, r, n);
                    let issued = w.seq[r];
                    super::pending::retire(w, r, n, issued);
                }
            }
        }
        return Ok(None);
    }
    if let Some(wt) = e.facts.waits.iter().find(|x| x.canon == canon) {
        // A wait: each count retires its counters' ops past it; scalar
        // memory is unordered, so only a count of 0 retires it.
        // A count field left out holds its largest count (as the encoders
        // fill it), so a wait means the same whichever fields it spells.
        for (field, roles, max) in &wt.counts {
            let n = if wt.bare {
                match ins.operands.first().map(|o| &o.base) {
                    Some(Base::Literal(v, _)) => u64::from(*v),
                    _ => alu::int_field(ins, "simm16", 0) as u64,
                }
            } else {
                match ins.field(field) {
                    Some(crate::Field::Int(v)) => *v as u64,
                    Some(_) => 0,
                    None => *max,
                }
            };
            for &r in roles {
                if r == role::SMEM {
                    super::pending::retire(w, r, n, 0);
                    if n == 0 {
                        retire_smem(e, w);
                    }
                } else {
                    wait(e, w, r, n);
                    let issued = w.seq[r];
                    super::pending::retire(w, r, n, issued);
                }
            }
        }
        return Ok(None);
    }
    match canon {
        "s.branch" => {
            let t = target()?;
            w.pc = t;
            return Ok(Some(t));
        }
        // S_CALL_B64: the next instruction's address into SDST, then a branch
        // (the return is an S_SETPC_B64 of it).
        "s.call.b64" => {
            let layout = pc_layout.ok_or_else(|| {
                EmuError::new(
                    Some(Cause::Emulator),
                    "PC instructions require an explicit byte-address layout".into(),
                )
            })?;
            let &(address, _) = layout
                .ranges
                .get(e.pc)
                .ok_or_else(|| fault(format!("{}: no address", ins.text)))?;
            let t = match ins.operands.get(1).map(|o| &o.base) {
                Some(Base::Label(l)) => label(l)?,
                _ => return Err(fault(format!("{}: no label", ins.text))),
            };
            let dst = ins
                .operands
                .first()
                .ok_or_else(|| fault(format!("{}: no destination", ins.text)))?;
            w.swrite64(dst, address + 4)?;
            w.pc = t;
            return Ok(Some(t));
        }
        c if c.starts_with("s.cbranch.") => {
            let cond = match &c[10..] {
                "scc0" => !w.scc,
                "scc1" => w.scc,
                "execz" => w.exec == 0,
                "execnz" => w.exec != 0,
                "vccz" => w.vcc == 0,
                "vccnz" => w.vcc != 0,
                _ => return Err(limit(format!("instruction not emulated: {}", ins.text))),
            };
            if cond {
                let t = target()?;
                w.pc = t;
                return Ok(Some(t));
            }
            return Ok(None);
        }
        c if e.facts.no_ops.iter().any(|n| n == c) => return Ok(None),
        // s_clause groups the memory instructions after it for issue: no
        // effect on what they do.
        // S_WAIT_IDLE: every counter at zero.
        "s.wait.idle" => {
            for r in [role::LOAD, e.facts.store_counter, role::DS] {
                wait(e, w, r, 0);
                let issued = w.seq[r];
                super::pending::retire(w, r, 0, issued);
            }
            super::pending::retire(w, role::SMEM, 0, 0);
            retire_smem(e, w);
            return Ok(None);
        }
        "v.nop" | "s.nop" | "s.sleep" | "s.setprio" | "s.wait.expcnt" | "s.clause" => {
            return Ok(None);
        }
        // Waits on counters of ops the machine does not run (image samples,
        // BVH, exports): nothing outstanding.
        "s.wait.samplecnt" | "s.wait.bvhcnt" => {
            return Ok(None);
        }
        // The instruction cache holds no value the machine models.
        "s.icache.inv" => {
            return Ok(None);
        }
        // S_SENDMSG: MSG_DEALLOC_VGPRS (3) releases the wave's VGPRs to
        // other waves, nothing a later instruction of this wave may read
        // (the guide: only before s_endpgm); other messages are refused.
        "s.sendmsg" => {
            let msg = match ins.operands.first().map(|o| &o.base) {
                Some(Base::Literal(v, _)) => *v,
                _ => u32::MAX,
            };
            if msg & 0xFF == 3 {
                return Ok(None);
            }
            return Err(limit(format!("{}: message {msg} not modelled", ins.text)));
        }
        "s.getreg.b32" => {
            // The core cycle counter (the clock hooks' halves): a read of
            // the low half moves it on, as a clock read does; the high half
            // reads it as it is. MODE reads the wave's; no other hardware
            // register is modelled.
            let imm = match ins.operands.get(1).map(|o| &o.base) {
                Some(Base::Literal(v, _)) => *v,
                _ => 0,
            };
            let (id, off, size) = (imm & 63, (imm >> 6) & 31, ((imm >> 11) & 31) + 1);
            const MODE: u32 = 1;
            let v = match e.facts.clocks.cycles {
                _ if id == MODE => w.mode,
                Some((lo, _)) if id == lo => {
                    *e.clock += 100;
                    *e.clock as u32
                }
                Some((_, hi)) if id == hi => (*e.clock >> 32) as u32,
                _ => {
                    return Err(limit(format!(
                        "{}: hwreg {id} not modelled (only the cycle counter)",
                        ins.text
                    )));
                }
            };
            let mask = if size >= 32 {
                u32::MAX
            } else {
                (1 << size) - 1
            };
            w.swrite(&ins.operands[0], u64::from((v >> off) & mask))?;
            return Ok(None);
        }
        "s.sendmsg.rtn.b64" | "s.sendmsg.rtn.b32" => {
            // The constant clock, at a twentieth of the cycle counter's
            // rate; its result lands at the KMcnt wait (pending.rs).
            let msg = match ins.operands.get(1).map(|o| &o.base) {
                Some(Base::Literal(v, _)) => *v,
                _ => 0,
            };
            if e.facts.clocks.realtime != Some(msg) {
                return Err(limit(format!(
                    "{}: message {msg} not modelled (only the constant clock)",
                    ins.text
                )));
            }
            *e.clock += 100;
            let now = *e.clock / 20;
            if canon.ends_with("b64") {
                w.swrite64(&ins.operands[0], now)?;
            } else {
                w.swrite(&ins.operands[0], now & 0xffff_ffff)?;
            }
            return Ok(None);
        }
        "s.memtime" if e.facts.clocks.memtime => {
            *e.clock += 100;
            w.swrite64(&ins.operands[0], *e.clock)?;
            return Ok(None);
        }
        "s.memrealtime" if e.facts.clocks.memrealtime => {
            *e.clock += 100;
            w.swrite64(&ins.operands[0], *e.clock / 20)?;
            return Ok(None);
        }
        _ => {}
    }
    if let Some(name) = &ins.matrix {
        e.reports.stats.matrix += 1;
        w.progress += 1;
        let form = e.facts.matrix_form(name);
        return match form {
            Some(form) if e.checker.products() => {
                super::wmma::wmma(w, ins, form)?;
                Ok(None)
            }
            Some(form) => {
                super::mfma::check_matrix(e, w, ins, form)?;
                Ok(None)
            }
            None => Err(limit(format!(
                "{}: matrix op values are not modelled on {} ",
                ins.text, e.facts.name
            ))),
        };
    }

    if canon == "v.accvgpr.mov.b32" && w.exec == w.all() && ins.operands.len() >= 2 {
        if let (Base::Reg(df, dr, _), Base::Reg(sf, sr, _)) =
            (&ins.operands[0].base, &ins.operands[1].base)
        {
            if df == "a" && sf == "a" && w.is_acc_marked("a", *sr as usize) {
                let s = w.vread(&ins.operands[1], 0)?;
                if let (Some(di), Some(si)) = (
                    w.acc_index("a", *dr as usize),
                    w.acc_index("a", *sr as usize),
                ) {
                    if di != si {
                        let cloned = w.acc.entry(si).clone();
                        *w.acc.entry(di) = cloned;
                    }
                    let marks = vec![[crate::tags::ACC_MARK; 4]; w.w];
                    w.vwrite(&ins.operands[0], 0, &s.v, Some(&marks), w.all())?;
                    return Ok(None);
                }
            }
        }
    }

    if canon.starts_with("v.movrel") {
        w.materialize_file(e.tables, "v");
    } else if !canon.starts_with("s.") {
        for op in &ins.operands {
            w.materialize_operand(e.tables, op);
        }
    }

    let handled = if canon.starts_with("s.") {
        match alu::salu(w, ins, canon) {
            Some(r) => {
                r?;
                true
            }
            None => memops::smem(e, w, ins, canon)?,
        }
    } else if canon.starts_with("v.") {
        match alu::valu(e, w, ins, canon) {
            Some(r) => {
                r?;
                if canon == "v.accvgpr.write.b32" && w.exec == w.all() {
                    if let Some(dst_op) = ins.operands.first() {
                        if let Base::Reg(f, r, _) = &dst_op.base {
                            if let Some(acc_idx) = w.acc_index(f, *r as usize) {
                                let dst_src = w.vread(dst_op, 0)?;
                                let lanes = dst_src.tags(w.w);
                                if lanes.iter().flatten().any(|&t| crate::tags::is_record(t)) {
                                    let resumed = w
                                        .acc
                                        .resume(e.tables, acc_idx, lanes, &ins.text)
                                        .map_err(alu::tag_error)?;
                                    if resumed {
                                        let marks = vec![[crate::tags::ACC_MARK; 4]; w.w];
                                        w.vwrite(dst_op, 0, &dst_src.v, Some(&marks), w.all())?;
                                    }
                                }
                            }
                        }
                    }
                }
                true
            }
            None => false,
        }
    } else if canon.starts_with("ds.") {
        memops::ds(e, w, ins, canon)?
    } else if canon.starts_with("global.")
        || canon.starts_with("buffer.")
        || canon.starts_with("scratch.")
        || canon.starts_with("flat.")
    {
        memops::vmem(e, w, ins, canon)?
    } else {
        false
    };
    if !handled {
        return Err(limit(format!("instruction not emulated: {}", ins.text)));
    }
    Ok(None)
}

/// A KM wait of 0: the wave's scalar loads complete.
fn retire_smem(e: &mut Exec<'_>, w: &mut Wave) {
    let ids = std::mem::take(&mut w.smem_accesses);
    if let Some(r) = &mut e.mem.races {
        for id in ids {
            r.done(id, e.epoch);
        }
    }
}

/// A wait with count n on a counter.
fn wait(e: &mut Exec<'_>, w: &mut Wave, counter: usize, n: u64) {
    let seq = w.seq[counter];
    let done = seq.saturating_sub(n);
    w.retired[counter] = w.retired[counter].max(done);
    if counter == role::DS {
        e.lds_cover(w, done);
        return;
    }
    if counter == role::LOAD && w.wid < e.lds.waves.len() {
        e.lds.vm_cover(w.wid, e.epoch, done);
    }
    let (cov, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut w.vm_ops)
        .into_iter()
        .partition(|o| o.counter == counter && o.seq < done);
    w.vm_ops = keep;
    if let Some(r) = &mut e.mem.races {
        for o in cov.iter().filter(|o| o.access != 0) {
            r.done(o.access, e.epoch);
        }
    }
    if cov.is_empty() {
        return;
    }
    let entry = e.reports.vmw.entry(e.pc).or_insert([0; 6]);
    entry[0] += 1;
    let loads = cov.iter().filter(|o| !o.store).count() as u64;
    let stores = cov.iter().filter(|o| o.store).count() as u64;
    entry[1] += loads;
    entry[2] += stores;
    let youngest_load = cov.last().is_some_and(|o| !o.store);
    if youngest_load && stores > 0 {
        entry[3] += 1;
        entry[4] += stores;
    }
    let ids: Vec<usize> = cov.iter().flat_map(|o| o.records.iter().copied()).collect();
    let newest = e.mem.flight.perform(&ids);
    w.mark = w.mark.max(newest);
}

impl Exec<'_> {
    fn lds_cover(&mut self, w: &Wave, done: u64) {
        if w.wid < self.lds.waves.len() {
            self.lds.ds_cover(w.wid, self.epoch, done);
        }
    }
}

impl Machine {
    #[allow(clippy::too_many_arguments)]
    /// One instruction with the field shadow on: its snapshot before, the
    /// shadow as the atomic hook (no other hook beside it), its tags after.
    fn step_field(
        &mut self,
        w: &mut Wave,
        mem: &mut Memory,
        tables: &mut Tables,
        lds: &mut Lds,
        wg: &mut WgState,
        pc: usize,
        position: i64,
    ) -> Result<Option<usize>, EmuError> {
        let mut field = self.field.take();
        let snap =
            (field.as_mut()).and_then(|f| f.before(w, &self.program.ins[pc], &self.facts, mem));
        let taken = {
            let (mut e, program) = self.exec(mem, tables, lds, wg, pc, position);
            let ins = &program.ins[pc];
            match (field.as_deref_mut(), e.atomic_hook.is_some()) {
                (Some(_), true) => Err(limit(
                    "the field shadow and an atomic hook in one run (not supported)".into(),
                )),
                (Some(f), false) => {
                    e.atomic_hook = Some(f);
                    semantics(&mut e, w, ins, &program.labels, program.pc_layout.as_ref())
                }
                (None, _) => semantics(&mut e, w, ins, &program.labels, program.pc_layout.as_ref()),
            }
        };
        let ins = &self.program.ins[pc];
        let taken = taken.and_then(|t| match (field.as_mut(), snap) {
            (Some(f), Some(snap)) => f.after(w, ins, snap).map(|()| t),
            _ => Ok(t),
        });
        self.field = field;
        taken.map_err(|err| wrap(err, w.wid, pc, ins))
    }
}

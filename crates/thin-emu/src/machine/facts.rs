//! The target facts the core reads, each read off the
//! target's definition and hooks: nothing here names a target.

use thin_target::{Flags, MatrixForm, MinMax, Scope, ScopeRule, Target, WaitText};

/// The emulator's counters, by the ops they count: vector-memory
/// loads, vector-memory stores, LDS ops, scalar memory. A target counter
/// covers one or more of them.
pub mod role {
    /// Vector-memory loads, returning atomics and cache invalidates.
    pub const LOAD: usize = 0;
    /// Vector-memory stores, non-returning atomics and write-backs.
    pub const STORE: usize = 1;
    /// LDS ops.
    pub const DS: usize = 2;
    /// Scalar memory (unordered: only a count of 0 retires it).
    pub const SMEM: usize = 3;
}

/// Where the workgroup ids go at dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ids {
    /// They follow the user SGPRs.
    AfterUser,
    /// In the target's named registers: x in the first (ttmp9), y and z
    /// in the halves of the second (ttmp7).
    Ttmp,
}

/// A wait instruction: its canonical op, how its line gives its counts,
/// and per count field the emulator counters it waits on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wait {
    /// The canonical op name.
    pub canon: String,
    /// Whether its count is its one operand (else named fields).
    pub bare: bool,
    /// (count field, the counters it waits on, the field's largest
    /// count: a field the instruction leaves out holds it).
    pub counts: Vec<(String, Vec<usize>, u64)>,
}

/// An LDS access's bank rule: banks and each lane's phase.
pub type BankRule = (u64, Vec<u32>);

/// The resources that hold a workgroup's waves at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Residency {
    /// SIMDs of the unit that holds a workgroup (a WGP, or a CU).
    pub simds: u32,
    /// A SIMD lane's VGPR file.
    pub vgprs_per_lane: u32,
    /// Waves a SIMD holds.
    pub wave_slots: u32,
    /// The VGPR allocation granule.
    pub granule: u32,
    /// Whether VGPRs and AGPRs share the file (the AGPRs after the VGPRs
    /// rounded up to 4).
    pub unified: bool,
    /// Units (WGPs, or CUs) of the chip.
    pub units: u32,
    /// A unit's LDS bytes.
    pub lds: u32,
}

/// The facts of one target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Facts {
    /// The target's name.
    pub name: String,
    /// W, the lanes of a wave and the lane-mask width.
    pub w: usize,
    /// SGPRs.
    pub ns: usize,
    /// Whether there is an `a` file.
    pub has_a: bool,
    /// Whether `fp8` / `bf8` ops use FNUZ (`e4m3fnuz` / `e5m2fnuz`).
    pub fnuz_fp8: bool,
    /// Whether a 16-bit VALU result zeroes the destination's high half.
    pub zeroes_high16: bool,
    /// How the f32 min / max family treats NaNs and signed zeros.
    pub min_max: MinMax,
    /// Whether MODE's round and denormal fields are modelled (a measured
    /// layout): float ops of a code-object launch follow them.
    pub float_mode: bool,
    /// Same-type VMEM loads write their VGPRs in issue order (a second
    /// load of a VGPR with one in flight is no missing wait).
    pub vmem_in_order: bool,
    /// V_DIV_SCALE_F32 by exponents (measured on gfx1201).
    pub div_scale_by_exponents: bool,
    /// V_DIV_SCALE_F32 passes a signaling NaN S0 through (gfx942).
    pub div_scale_keeps_snan: bool,
    /// V_DOT2_F32_F16 in the aligned truncating adder (gfx942).
    pub dot2_f16_aligned: bool,
    /// The f64 transcendentals are the hardware's approximation, not
    /// modelled: refused.
    pub f64_trans_approximate: bool,
    /// The flat apertures (shared base, private base), where there are.
    pub apertures: Option<(u64, u64)>,
    /// The most work-items a workgroup holds.
    pub max_workitems: u32,
    /// The most LDS bytes a workgroup holds.
    pub lds_max: u32,
    /// VGPRs (architected and accumulation together) a wave may hold.
    pub vgprs_max: u32,
    /// What a workgroup must fit in.
    pub chip: Residency,
    /// The counter vector-memory stores count on: their own, or the
    /// loads' when one counter counts both.
    pub store_counter: usize,
    /// Each in-order counter's capacity (load, store, DS; `u64::MAX`
    /// none): its target counter's largest count. Assumed: an op does not
    /// issue while its counter holds that many ops in flight (the wave
    /// stalls until the oldest returns), so a count at the field's maximum
    /// always holds. The guides give the counters' widths (CDNA LGKM_CNT
    /// 4 bits, VM_CNT 6) but not the stall; code generators differ (one
    /// waits with the maximum, LLVM never above the maximum - 1). Scalar
    /// memory, unordered, is not counted against its counter's capacity
    /// (so fewer ops are taken to have returned than may have).
    pub caps: [u64; 3],
    /// The wait instructions.
    pub waits: Vec<Wait>,
    /// The canonical op of the instruction a wave waits at the workgroup
    /// barrier with (the last of the target's barrier sequence).
    pub barrier: String,
    /// The canonical ops the machine runs as no-ops: the barrier
    /// sequence's others and the target's issue hint.
    pub no_ops: Vec<String>,
    /// Where the workgroup ids go.
    pub ids: Ids,
    /// L2s per rank.
    pub xcds: usize,
    /// How accesses name their scope and temporal policy.
    pub scope: ScopeRule,
    /// The clocks the target reads (its core and real clock hooks).
    pub clocks: Clocks,
    /// The LDS bank rules per (read, bytes a lane), where the target has
    /// them: the bank model reports conflicts by them.
    pub banks: Vec<((bool, u32), BankRule)>,
    /// The matrix forms the machine computes, by mnemonic.
    pub matrix: Vec<(String, MatrixForm)>,
    /// Per emulator counter, whether its ops' register results land at a
    /// wait.
    pub lands: [bool; 4],
    /// Per emulator counter, the count field of the target counter covering it
    /// (empty for none), for messages.
    pub counter_names: [String; 4],
    /// The atomics by (canonical op, operand count), and whether such an
    /// instruction returns its old value: its form writes its first operand
    /// (a global or flat atomic with a destination), or, where a returning
    /// and a non-returning form share the operands (buffer atomics), when
    /// one of [`Facts::returning_hints`] is set.
    pub atomics: Vec<((String, usize), Returns)>,
    /// The field values that make a [`Returns::ByHint`] atomic return:
    /// (field, value), a flag field's value 1.
    pub returning_hints: Vec<(String, i128)>,
    /// The ops whose semantics here rest on something other than a
    /// measurement on this target: (canonical op without an encoding
    /// suffix, mnemonic, what they rest on). A run counts their executions.
    pub unverified: Vec<(String, String, &'static str)>,
}

/// A canonical op without its encoding suffix (`.e32`, `.e64`, `.dpp`,
/// `.sdwa`).
pub fn base_canon(canon: &str) -> &str {
    [".e32", ".e64", ".dpp", ".sdwa"]
        .iter()
        .find_map(|s| canon.strip_suffix(s))
        .unwrap_or(canon)
}

/// Whether an atomic of one canonical op and operand count returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Returns {
    /// Never (no destination).
    Never,
    /// Always (a destination operand).
    Always,
    /// When a returning hint is set.
    ByHint,
}

/// Every access at system scope, no temporal policy: for a target with no
/// scope rule.
const NO_SCOPE: ScopeRule = ScopeRule {
    code: &[],
    plain: &[Scope::System],
    atomic: &[Scope::System],
    writeback_l2: None,
    invalidate_l2: 0,
    maintenance_counted: false,
    nontemporal: ("", [0, 0]),
    ipc: Scope::Wave,
    ipc_text: "",
    returns: None,
};

/// The emulator counters a target counter covers, by its units: its first
/// VMEM counter counts loads (and stores, when it is the only one), the
/// second stores; DS and SMEM their ops.
fn roles_of(def: &thin_target::Definition, c: &thin_target::Counter) -> Vec<usize> {
    let vmem: Vec<&str> = (def.counters.iter())
        .filter(|c| c.units.has(Flags::VMEM))
        .map(|c| c.name)
        .collect();
    let mut roles = Vec::new();
    match vmem.iter().position(|n| *n == c.name) {
        Some(0) if vmem.len() == 1 => roles.extend([role::LOAD, role::STORE]),
        Some(0) => roles.push(role::LOAD),
        Some(_) => roles.push(role::STORE),
        None => {}
    }
    if c.units.has(Flags::DS) {
        roles.push(role::DS);
    }
    if c.units.has(Flags::SMEM) {
        roles.push(role::SMEM);
    }
    roles
}

impl Facts {
    /// The workgroups the chip holds at once, of `waves` waves each
    /// allocating (vgpr, agpr) and `lds` bytes of LDS per workgroup: per unit
    /// the least of its wave slots, its VGPR file and its LDS (thin's
    /// manifest `resident` per CU, the same rule), times the units; at least
    /// one. `None` for a target without these facts.
    pub fn resident(&self, waves: usize, vgpr: u32, agpr: u32, lds: u64) -> Option<usize> {
        let c = &self.chip;
        if c.units == 0 || c.simds == 0 || c.wave_slots == 0 {
            return None;
        }
        let waves = u64::try_from(waves.max(1)).unwrap_or(u64::MAX);
        let simds = u64::from(c.simds);
        let total = u64::from(self.allocated_vgprs(vgpr, agpr));
        let mut per_unit = simds * u64::from(c.wave_slots) / waves;
        if total > 0 && c.vgprs_per_lane > 0 {
            per_unit = per_unit.min(simds * (u64::from(c.vgprs_per_lane) / total) / waves);
        }
        if lds > 0 && c.lds > 0 {
            per_unit = per_unit.min(u64::from(c.lds) / lds);
        }
        let n = per_unit.max(1) * u64::from(c.units);
        Some(usize::try_from(n).unwrap_or(usize::MAX))
    }

    /// The VGPRs a wave of (vgpr, agpr) allocates.
    pub fn allocated_vgprs(&self, vgpr: u32, agpr: u32) -> u32 {
        let total = if self.chip.unified {
            vgpr.div_ceil(4) * 4 + agpr
        } else {
            vgpr
        };
        let g = self.chip.granule.max(1);
        total.div_ceil(g) * g
    }
}

impl Facts {
    /// The facts of a target, read off its definition: W,
    /// its files, its counters and wait instructions, where its workgroup
    /// ids go, its L2s, its scope rule, its LDS bank rules, its clocks and
    /// its matrix forms.
    pub fn of(target: &Target) -> Facts {
        let def = target.definition();
        let hooks = target.hooks();
        let mut matrix: Vec<(String, MatrixForm)> = Vec::new();
        for f in target.forms() {
            if let Some(m) = hooks.matrix_form(&f.name) {
                if !matrix.iter().any(|(n, _)| *n == f.name) {
                    matrix.push((f.name.clone(), m));
                }
            }
        }
        let mut waits = Vec::new();
        for wi in &def.waits {
            let Some(form) = target.forms().iter().find(|f| f.name == wi.mnemonic) else {
                continue;
            };
            let counts = (wi.fields.iter())
                .filter_map(|field| {
                    let c = def.counters.iter().find(|c| c.field == *field)?;
                    Some(((*field).to_owned(), roles_of(def, c), u64::from(c.max)))
                })
                .collect::<Vec<_>>();
            // A wait whose fields count no memory (an ALU dependency wait)
            // has no counts: the machine runs it as a no-op.
            waits.push(Wait {
                canon: form.canon.clone(),
                bare: wi.text == WaitText::Bare,
                counts,
            });
        }
        let mut lands = [false; 4];
        let mut counter_names: [String; 4] = Default::default();
        let mut store_counter = role::STORE;
        let mut caps = [u64::MAX; 3];
        for c in &def.counters {
            let roles = roles_of(def, c);
            for &r in &roles {
                if r < 3 && c.lands == thin_target::Lands::Wait {
                    caps[r] = caps[r].min(u64::from(c.max));
                }
            }
            if roles.contains(&role::LOAD) && roles.contains(&role::STORE) {
                store_counter = role::LOAD;
            }
            for r in roles {
                lands[r] = c.lands == thin_target::Lands::Wait;
                counter_names[r] = c.field.to_owned();
            }
        }
        let banks = (0..2)
            .flat_map(|read| [1, 2, 4, 8, 12, 16].map(move |n| (read == 1, n)))
            .filter_map(|(read, n)| Some(((read, n), hooks.lds_banks(read, n)?)))
            .collect();
        let canon_of = |mnemonic: &str| {
            (target.forms().iter())
                .find(|f| f.name == mnemonic)
                .map(|f| f.canon.clone())
        };
        let barrier = (def.barrier.last())
            .and_then(|(m, _)| canon_of(m))
            .unwrap_or_default();
        let lead = def.barrier.len().saturating_sub(1);
        let no_ops = (def.barrier[..lead].iter().map(|(m, _)| *m))
            .chain(def.hazards.delay_hint)
            .filter_map(canon_of)
            .collect();
        let mut atomics: Vec<((String, usize), Returns)> = Vec::new();
        let mut returning_hints: Vec<(String, i128)> = Vec::new();
        for f in target.forms() {
            if !f.flags.has(Flags::ATOMIC) || f.mem.is_none() {
                continue;
            }
            let writes = f.slots.first().is_some_and(|s| s.role & 2 != 0);
            let key = (f.canon.clone(), f.arity);
            let mine = if writes {
                Returns::Always
            } else {
                Returns::Never
            };
            match atomics.iter_mut().find(|(k, _)| *k == key) {
                Some((_, r)) if *r != mine => *r = Returns::ByHint,
                Some(_) => {}
                None => atomics.push((key, mine)),
            }
            if f.returning {
                // The hint symbols the target's returning rule accepts.
                for field in f.fields.iter().filter(|x| !x.choices.is_empty()) {
                    for c in &field.choices {
                        if hooks.returning(&f.op, Some(c)) {
                            if let Some(v) = hooks.symbol(field.name, c) {
                                let h = (field.name.to_owned(), v);
                                if !returning_hints.contains(&h) {
                                    returning_hints.push(h);
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut unverified: Vec<(String, String, &'static str)> = Vec::new();
        for f in target.forms() {
            if let Some(note) = hooks.unverified_semantics(&f.op) {
                let canon = base_canon(&f.canon).to_owned();
                if !unverified.iter().any(|(c, _, _)| *c == canon) {
                    let m = ["_e32", "_e64", "_dpp", "_sdwa"]
                        .iter()
                        .find_map(|x| f.op.strip_suffix(x))
                        .unwrap_or(&f.op);
                    unverified.push((canon, m.to_owned(), note));
                }
            }
        }
        if let Some(flag) = hooks.scope_rule().and_then(|r| r.returns) {
            returning_hints.push((flag.to_owned(), 1));
        }
        let ns = target
            .file('s')
            .map_or(def.chip.sgprs, |f| f.size.max(def.chip.sgprs));
        Facts {
            name: target.name().to_owned(),
            w: def.wave as usize,
            ns: ns as usize,
            has_a: target.file('a').is_some(),
            fnuz_fp8: hooks.fnuz_fp8(),
            zeroes_high16: hooks.zeroes_high16(),
            min_max: hooks.min_max(),
            float_mode: hooks.float_mode(),
            vmem_in_order: hooks.vmem_writes_in_order(),
            div_scale_by_exponents: hooks.div_scale_by_exponents(),
            f64_trans_approximate: hooks.f64_trans_approximate(),
            div_scale_keeps_snan: hooks.div_scale_keeps_snan(),
            dot2_f16_aligned: hooks.dot2_f16_aligned(),
            apertures: hooks.apertures(),
            max_workitems: hooks.max_workitems(),
            lds_max: def.lds_max,
            vgprs_max: target.file('v').map_or(0, |f| f.size)
                + target.file('a').map_or(0, |f| f.size),
            chip: Residency {
                simds: def.chip.simds,
                vgprs_per_lane: def.chip.vgprs_per_lane,
                wave_slots: def.chip.wave_slots,
                granule: target.file('v').map_or(1, |f| f.granule.max(1)),
                unified: target.file('a').is_some(),
                units: def.chip.cus,
                lds: def.chip.lds,
            },
            store_counter,
            caps,
            waits,
            barrier,
            no_ops,
            ids: if def.chip.wgids.is_empty() {
                Ids::AfterUser
            } else {
                Ids::Ttmp
            },
            xcds: def.chip.xcds.max(1) as usize,
            scope: hooks.scope_rule().unwrap_or(NO_SCOPE),
            clocks: Clocks::of(&hooks.lib_hooks()),
            banks,
            matrix,
            lands,
            counter_names,
            atomics,
            returning_hints,
            unverified,
        }
    }

    /// The decoded register of a named register: (name,
    /// part, count), or none for one the core does not model.
    pub fn named_reg(&self, name: &str) -> Option<(&'static str, u32, u32)> {
        // On a 32-lane wave VCC is vcc_lo and vcc_hi is an SGPR of its
        // own (`vcc`, the pair, names both: a 64-bit operand); on a 64-lane
        // one VCC is the pair and vcc_hi its high half (lanes 32-63).
        Some(match name {
            "exec_lo" => ("exec", 0, 1),
            "exec_hi" => ("exec", 1, 1),
            "exec" => ("exec", 0, 2),
            "vcc_lo" => ("vcc", 0, 1),
            "vcc_hi" => ("vcc", 1, 1),
            "vcc" => ("vcc", 0, 2),
            "m0" => ("m0", 0, 1),
            "scc" => ("scc", 0, 1),
            "null" => ("null", 0, 1),
            "ttmp7" => ("ttmp7", 0, 1),
            "ttmp9" => ("ttmp9", 0, 1),
            "ttmp8" => ("ttmp8", 0, 1),
            "ttmp6" => ("ttmp6", 0, 1),
            "src_shared_base" | "src_shared_limit" | "src_private_base" | "src_private_limit"
                if self.apertures.is_some() =>
            {
                let n: &'static str = match name {
                    "src_shared_base" => "src_shared_base",
                    "src_shared_limit" => "src_shared_limit",
                    "src_private_base" => "src_private_base",
                    _ => "src_private_limit",
                };
                (n, 0, 2)
            }
            _ => return None,
        })
    }

    /// Whether `ins` is an atomic that returns its old value (by its form,
    /// and for a [`Returns::ByHint`] one by its hint fields); `None` when it
    /// is no atomic.
    pub fn atomic_returns(&self, ins: &crate::Ins) -> Option<bool> {
        let canon = ins.canon.as_str();
        let n = ins.operands.len();
        let (_, r) = self
            .atomics
            .iter()
            .find(|((c, a), _)| c == canon && *a == n)?;
        Some(match r {
            Returns::Never => false,
            Returns::Always => true,
            Returns::ByHint => self
                .returning_hints
                .iter()
                .any(|(f, v)| match ins.field(f) {
                    Some(crate::Field::True) => *v == 1,
                    Some(crate::Field::Int(x)) => x == v,
                    _ => false,
                }),
        })
    }

    /// The matrix form of a mnemonic, if the machine computes it.
    pub fn matrix_form(&self, mnemonic: &str) -> Option<&MatrixForm> {
        self.matrix
            .iter()
            .find(|(n, _)| n == mnemonic)
            .map(|(_, m)| m)
    }

    /// The bank rule of an LDS access, if the target has one.
    pub fn bank_rule(&self, read: bool, bytes: u32) -> Option<&BankRule> {
        (self.banks.iter())
            .find(|(k, _)| *k == (read, bytes))
            .map(|(_, r)| r)
    }

    /// The lane mask of every lane.
    pub fn all_lanes(&self) -> u64 {
        if self.w == 64 {
            u64::MAX
        } else {
            (1u64 << self.w) - 1
        }
    }
}

/// How a program reads the clocks: the hardware-register ids of the core
/// cycle counter's halves, and the message id that returns the constant
/// clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Clocks {
    /// The `s_getreg` ids of the cycle counter's low and high halves.
    pub cycles: Option<(u32, u32)>,
    /// The `s_sendmsg_rtn` message that returns the constant clock.
    pub realtime: Option<u32>,
    /// Whether `s_memtime` reads the cycle counter.
    pub memtime: bool,
    /// Whether `s_memrealtime` reads the constant clock.
    pub memrealtime: bool,
}

impl Clocks {
    fn of(hooks: &thin_target::LibHooks) -> Clocks {
        use thin_target::ClockRead;
        let mut c = Clocks::default();
        for read in [hooks.core_clock, hooks.real_clock].into_iter().flatten() {
            match read {
                ClockRead::Halves { op, lo, hi } if op.starts_with("s_getreg") => {
                    c.cycles = Some((lo & 63, hi & 63));
                }
                ClockRead::Pair { op, imm: Some(m) } if op.starts_with("s_sendmsg_rtn") => {
                    c.realtime = Some(m);
                }
                ClockRead::Pair {
                    op: "s_memtime",
                    imm: None,
                } => {
                    c.memtime = true;
                }
                ClockRead::Pair {
                    op: "s_memrealtime",
                    imm: None,
                } => {
                    c.memrealtime = true;
                }
                _ => {}
            }
        }
        c
    }
}

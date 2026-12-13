//! The machine: numbers, memory, waves, the LDS, waits,
//! the semantics and clusters. It uses `tags` and never `gemm`.

// Lane loops index several per-lane arrays by the lane number.
#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeMap, BTreeSet};

pub mod alu;
pub mod banks;
pub mod claims;
pub mod cluster;
pub mod cvt;
pub mod dot;
pub mod ext;
pub mod facts;
pub mod flight;
pub mod fmode;
pub mod grace;
pub mod hwhazard;
pub mod launch;
pub mod lds;
pub mod memops;
pub mod memory;
pub mod mfma;
pub mod numbers;
pub mod paged;
pub mod pc;
pub mod pending;
pub mod program;
pub mod run;
pub mod scope;
pub mod trans32;
pub mod wave;
pub mod wmma;

use crate::tags::{Checker, Tables, Tag};

/// The value every register starts as: a bf16 NaN in both halves,
/// an f32 NaN, an address far out of range.
pub const POISON: u32 = 0x7FC1_7FC1;

/// The machine's counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Instructions.
    pub ins: u64,
    /// Matrix ops.
    pub matrix: u64,
    /// SALU issues (by form kind).
    pub salu: u64,
    /// VALU issues.
    pub valu: u64,
    /// LDS write bytes (ds writes, LDS atomics).
    pub lds_write_bytes: u64,
    /// LDS read bytes.
    pub ds_read_bytes: u64,
    /// VMEM load bytes (active lanes × bytes).
    pub vmem_load_bytes: u64,
    /// Global store bytes.
    pub store_bytes: u64,
    /// The most instructions one wave issued.
    pub wave_ins_max: u64,
    /// Counted ops that found their counter full (Facts::caps): the
    /// oldest op landed before they issued.
    pub full_counter: u64,
}

/// The (rank, WG x, wave)s of a scalar poll.
pub type Pollers = BTreeSet<(usize, u32, usize)>;

/// A machine's reports after a run.
#[derive(Clone, Debug, Default)]
pub struct Reports {
    /// The counts.
    pub stats: Stats,
    /// Instruction → [executions, cycles, conflict cycles].
    pub banks: BTreeMap<usize, [u64; 3]>,
    /// VMEM-wait index → [executions, loads retired, stores retired,
    /// coupled executions, stores those retired, coupled past the first].
    pub vmw: BTreeMap<usize, [u64; 6]>,
    /// Instruction → [executions, bytes] of LDS reads of unwritten bytes.
    pub ldsu: BTreeMap<usize, [u64; 2]>,
    /// (instruction, 128-byte line) → (executions, the (rank, WG x, wave)s).
    pub spoll: BTreeMap<(usize, u64), (u64, Pollers)>,
    /// The non-fatal findings, in the order found.
    pub findings: Vec<crate::Finding>,
    /// (assumption, instruction) → the lanes whose result rests on it, the
    /// run going on where the default refuses (`fp8_subnormal_kept`).
    pub assumed: BTreeMap<(String, usize), u64>,
    /// The fatal findings a continuing launch went past (`keep_going`), one
    /// per (kind, instruction), in the order found.
    pub continued: Vec<crate::Finding>,
    /// Their executions, by (kind, instruction).
    pub continued_counts: BTreeMap<(crate::Kind, usize), u64>,
    /// An illegal dual issue ran as if legal (`vopd_run`): the results are
    /// not the hardware's.
    pub tainted: bool,
    /// The dynamic hazard check's input (`Machine.hazard_window` > 0):
    /// each distinct sequence of the last instructions a wave issued
    /// (indices, oldest first), by its hash.
    pub windows: std::collections::HashMap<u64, Vec<usize>>,
    /// Per [`facts::Facts::unverified`] op executed: its index there →
    /// (executions, the first instruction that ran it).
    pub unverified: BTreeMap<usize, (u64, usize)>,
    /// Executions by instruction index, every wave's (an instruction a
    /// wave issues counts once, as a hardware perf counter counts it).
    pub pcs: Vec<u64>,
    /// With `Machine::wave_sequences`: each distinct sequence of
    /// instruction indices a wave issued, start to end → (its waves, the
    /// first one's (workgroup serial, wave)).
    pub sequences: BTreeMap<Vec<u32>, (u64, (usize, usize))>,
}

/// Barrier positions (the race checks' epochs). A wave's position is
/// `2 e` between its wait of barrier `e - 1` and its signal of barrier `e`
/// (`e`: the workgroup's barriers passed), and `2 e + 1` between that signal
/// and its wait (a split barrier, gfx1201): an access there is not before
/// barrier `e` (its wave signalled already) nor after it. An access at `p`
/// happens before one at `q` by the barriers iff `ordered(p, q)`: some
/// barrier lies after `p`'s signal and before `q`'s wait.
pub mod position {
    /// The position of a wave in epoch `epoch`, `signaled` or not.
    pub fn of(epoch: i64, signaled: bool) -> i64 {
        2 * epoch + i64::from(signaled)
    }

    /// Whether a barrier orders position `p` before `q`.
    pub fn ordered(p: i64, q: i64) -> bool {
        // An odd position spans its neighbours: [p - 1, p + 1].
        let hi = p + (p & 1);
        let lo = q - (q & 1);
        lo - hi >= 2
    }

    /// Whether two waves' positions are unordered by the barriers.
    pub fn concurrent(p: i64, q: i64) -> bool {
        !ordered(p, q) && !ordered(q, p)
    }
}

/// A workgroup's shared state: its serial, epoch and barrier frontier.
#[derive(Clone, Debug, Default)]
pub struct WgState {
    /// The workgroup's serial in the memory (unique over ranks).
    pub serial: usize,
    /// Its epoch: the barriers passed.
    pub epoch: i64,
    /// Every wave's mark at the last barrier.
    pub barrier_marks: Vec<i64>,
}

/// A hook on the float atomic adds (global, buffer and LDS): called per
/// lane with the memory's old bytes and tags, the source's, and the new
/// bytes; tags it returns replace those the machine gives the new bytes.
/// No cost when no hook is set.
pub trait AtomicHook {
    /// One lane's atomic `op` (`add.f32`, `pk.add.f16`, `pk.add.bf16`).
    fn atomic(
        &mut self,
        op: &str,
        old: (&[u8], &[Tag]),
        src: (&[u8], &[Tag]),
        new: &[u8],
    ) -> Option<Vec<Tag>>;

    /// Whether the hook takes the in-order contract (default: no, the
    /// contract above): it is called for every global and LDS atomic (`op`
    /// the instruction's operation: `add.u32`, `max.i32`, `swap.b32`,
    /// `cmpswap`, `add.u64`, …), lane by lane, each lane's returned tags
    /// applied before the next lane reads the word, and a returning atomic
    /// gives its old value the memory's tags.
    fn in_order(&self) -> bool {
        false
    }
}

/// What one instruction's semantics reach.
pub struct Exec<'a> {
    /// The target facts.
    pub facts: &'a facts::Facts,
    /// The tag tables.
    pub tables: &'a mut Tables,
    /// The checker.
    pub checker: &'a mut dyn Checker,
    /// Sum mode.
    pub sum_mode: bool,
    /// The memory.
    pub mem: &'a mut memory::Memory,
    /// The workgroup's LDS.
    pub lds: &'a mut lds::Lds,
    /// The workgroup's epoch.
    pub epoch: i64,
    /// The rank.
    pub rank: usize,
    /// The machine's reports.
    pub reports: &'a mut Reports,
    /// The instruction texts.
    pub texts: &'a [String],
    /// The workgroup.
    pub wg: &'a mut WgState,
    /// The IPC policy.
    pub ipc_policy: bool,
    /// The instruction's serial (so one instruction's chunks merge).
    pub serial: u64,
    /// The instruction's index.
    pub pc: usize,
    /// The machine's clock.
    pub clock: &'a mut u64,
    /// Report lanes of one store writing different values to one byte
    /// (`same_address_store`, not fatal).
    pub same_address: bool,
    /// Report buffer accesses past num_records inside their allocation
    /// (`buffer_range_short`).
    pub buffer_range: bool,
    /// `Machine::fp8_subnormal_keep`.
    pub fp8_subnormal_keep: bool,
    /// The float atomics' hook, if any.
    pub atomic_hook: Option<&'a mut (dyn AtomicHook + 'static)>,
    /// This instruction's access in the race shadow, once made.
    pub cur_access: Option<u32>,
}

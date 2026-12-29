//! Counters and a thread trace of one launch: what the command processor runs before and after it,
//! and what is in memory then. `tables/profile.rs` has every register, packet and counter.

use pyo3::prelude::*;

use crate::diag::{Diag, Kind};
use crate::py::refused;
use crate::table::{self, Target};

#[path = "../../tables/profile.rs"]
#[rustfmt::skip]
#[allow(missing_docs)]
mod gfx12;
pub use gfx12::GFX12;
use gfx12::*;

/// What a target's runs are measured by.
#[derive(Debug)]
pub struct Profile {
    /// The counters it has.
    pub counters: &'static [Count],
    /// The number of its traces' layout.
    pub layout: u64,
    /// The tokens of a trace.
    pub tokens: &'static [Token],
    /// The lowest bit of a wave's slot where one starts or ends.
    pub slot: u32,
    /// The kinds of instructions, as a token has them, that are a branch taken and one that is not.
    pub jump: u64,
    /// See [`Profile::jump`].
    pub no_jump: u64,
    /// Those of instructions that another SIMD issued.
    pub others: &'static [std::ops::Range<u64>],
    /// The instructions that have no token.
    pub silent: &'static [&'static str],
}

/// A counter.
#[derive(Debug)]
pub struct Count {
    /// Its name.
    pub name: &'static str,
    block: &'static Block,
    event: u32,
    /// What it counts.
    pub what: &'static str,
}

/// A block of the GPU that counts.
#[derive(Debug)]
struct Block {
    name: &'static str,
    /// How many counters it has.
    most: usize,
    spread: Spread,
    /// The register that says what its first counter counts, and how far it is to the next one's.
    select: (Reg, u32),
    /// The same of what they counted.
    low: (Reg, u32),
    /// Whether that has 64 bits.
    wide: bool,
}

/// How many of a block there are.
#[derive(Debug)]
enum Spread {
    /// One a WGP.
    Wgps,
    /// One a channel of the L2.
    L2,
    /// One.
    Once,
}

/// A kind of token in a trace.
#[derive(Debug)]
pub struct Token {
    /// What it says.
    pub what: What,
    /// Its lowest bits, by which it is known.
    pub code: &'static str,
    /// How long it is.
    pub nibbles: u32,
    /// Where it has the clocks since the one before: the lowest bit, and how many.
    pub delta: (u32, u32),
    /// The lowest bit of what else is asked of it.
    pub at: u32,
}

/// What a token says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    /// How the trace is laid out.
    Layout,
    /// A wave starts.
    Start,
    /// A wave ends.
    End,
    /// A wave issues its next instruction.
    Issue,
    /// The same, and of which kind that is.
    IssueOp,
    /// Each of several waves does.
    IssueEach,
    /// That time goes by, so much more than it has.
    Later(u64),
    /// That time goes by, or a mark that has none.
    Mark,
    /// Nothing that is asked.
    Pass,
}

/// The parts of a GPU that are there: shader engine, array and number of each WGP, and the L2's
/// channels.
#[derive(Debug, FromPyObject)]
pub struct Shape {
    #[pyo3(item(0))]
    wgps: Vec<[u32; 3]>,
    #[pyo3(item(1))]
    l2: Vec<u32>,
}

impl Shape {
    /// The WGP of each shader engine that is traced: the first of its first array.
    fn traced(&self) -> Vec<[u32; 3]> {
        let mut first = self.wgps.clone();
        first.sort_unstable();
        first.dedup_by_key(|w| w[0]);
        first
    }

    /// The parts that `block` is in, as [`GRBM_GFX_INDEX`] has them.
    fn parts(&self, block: &Block) -> Vec<u32> {
        let wgp = |[se, sa, wgp]: &[u32; 3]| SE.of(*se) | SA.of(*sa) | INSTANCE.of(wgp << 2);
        let every = ALL_SE.of(1) | ALL_SA.of(1);
        match block.spread {
            Spread::Wgps => self.wgps.iter().map(wgp).collect(),
            Spread::L2 => (self.l2.iter().map(|n| every | INSTANCE.of(*n))).collect(),
            Spread::Once => vec![EVERYWHERE],
        }
    }
}

const EVERYWHERE: u32 = ALL_SE.of(1) | ALL_SA.of(1) | ALL_INSTANCES.of(1);

/// The bytes that a shader engine's trace may take.
const WINDOW: u32 = 64 << 20;

/// What is measured of a launch.
#[pyclass(frozen)]
#[derive(Debug)]
pub struct Plan {
    /// Each counter, and the number that its block has it under.
    counters: Vec<(&'static Count, u32)>,
}

impl Plan {
    /// These counters on `t`, and a trace.
    pub fn of(t: &'static Target, names: &[String]) -> Result<Plan, Diag> {
        let refuse = |what: String| Diag::new(Kind::Launch, "profile", 0, what);
        let Some(profile) = t.profile else {
            return Err(refuse(format!("no run on {} can be measured", t.name)));
        };
        let mut counters: Vec<(&Count, u32)> = Vec::new();
        for name in names {
            let Some(count) = profile.counters.iter().find(|c| c.name == name) else {
                let all = profile.counters.iter().map(|c| c.name);
                let all = all.collect::<Vec<_>>().join(", ");
                let what = format!("{} has no counter `{name}`", t.name);
                return Err(refuse(what).note(format!("it has {all}")));
            };
            let Block { name, most, .. } = *count.block;
            let same = counters.iter().filter(|c| c.0.block.name == name);
            let same: Vec<_> = same.map(|c| c.0.name).chain([count.name]).collect();
            if same.len() > most {
                let what = format!("{name} counts {most} things at once, not {}", same.len());
                return Err(refuse(what)
                    .note(format!("they are {}", same.join(", ")))
                    .help("profile it twice"));
            }
            counters.push((count, same.len() as u32 - 1));
        }
        Ok(Plan { counters })
    }

    /// What runs before the launch; `trace` is where the traces go.
    pub fn before(&self, shape: &Shape, trace: u64) -> Vec<u32> {
        let mut c = Stream::default();
        c.set(GRBM_GFX_INDEX, EVERYWHERE);
        c.flush();
        c.set(SPI_SQG_EVENT_CTL, TOP_AND_BOTTOM.all());
        for ([se, sa, wgp], base) in shape
            .traced()
            .iter()
            .zip((trace..).step_by(WINDOW as usize))
        {
            c.set(GRBM_GFX_INDEX, engine(*se));
            c.set(TRACE_SIZE, WINDOW >> 12);
            c.set(TRACE_BASE_LOW, (base >> 12) as u32);
            c.set(TRACE_BASE_HIGH, (base >> 44) as u32);
            c.set(TRACE_END, 0);
            let one = TRACED_SIMD.of(0) | TRACED_WGP.of(*wgp) | TRACED_SA.of(*sa);
            c.set(TRACE_MASK, one | TRACED_KINDS.of(COMPUTE));
            let without = WITHOUT.of(EXECUTIONS) | WITHOUT_BARRIER_WAITS.of(1);
            let registers = WITH_REGISTERS.of(0x3F) | WITHOUT_REGISTERS.of(2);
            c.set(TRACE_TOKENS, without | END_EVENTS.of(1) | registers);
            c.set(TRACE_CTRL, control(1));
        }
        c.set(GRBM_GFX_INDEX, EVERYWHERE);
        c.set(COMPUTE_THREAD_TRACE_ENABLE, 1);
        c.flush();

        c.set(CP_PERFMON_CNTL, STATE.of(0));
        c.set(SQ_PERFCOUNTER_CTRL, COMPUTE_WAVES.of(1));
        c.set(SQ_PERFCOUNTER_CTRL2, FORCE.of(1) | VMIDS.all());
        for (count, n) in &self.counters {
            let (Reg(first), step) = count.block.select;
            c.set(Reg(first + n * step), count.event);
        }
        c.set(COMPUTE_PERFCOUNT_ENABLE, 1);
        c.set(CP_PERFMON_CNTL, STATE.of(1));
        c.0
    }

    /// What runs after it, and leaves the results at `out`.
    pub fn after(&self, shape: &Shape, out: u64) -> Vec<u32> {
        let mut c = Stream::default();
        let mut out = (out..).step_by(4);
        let mut next = || out.next().expect("room");
        c.packet(EVENT_WRITE, &[CS_PARTIAL_FLUSH]);
        c.set(CP_PERFMON_CNTL, STATE.of(2) | SAMPLE.of(1));
        for (count, n) in &self.counters {
            let (Reg(first), step) = count.block.low;
            for part in shape.parts(count.block) {
                c.set(GRBM_GFX_INDEX, part);
                c.copy(Reg(first + n * step), next());
                let high = next();
                if count.block.wide {
                    c.copy(Reg(first + n * step + 1), high);
                }
            }
        }

        c.flush();
        c.set(GRBM_GFX_INDEX, EVERYWHERE);
        c.set(COMPUTE_THREAD_TRACE_ENABLE, 0);
        c.packet(EVENT_WRITE, &[THREAD_TRACE_FINISH]);
        for [se, ..] in shape.traced() {
            c.set(GRBM_GFX_INDEX, engine(se));
            c.wait(TRACE_STATUS, FINISH_PENDING);
            c.set(TRACE_CTRL, control(0));
            c.wait(TRACE_STATUS, BUSY);
            for register in [TRACE_END, TRACE_STATUS, TRACE_DROPPED] {
                c.copy(register, next());
            }
        }
        c.stop();
        c.0
    }

    /// What was counted, by counter, and of each trace its WGP, its bytes, and whether some were lost.
    pub fn read(&self, shape: &Shape, out: &[u32]) -> (Counted, Vec<(u32, usize, bool)>) {
        let mut out = out.iter().copied();
        let mut next = || out.next().expect("the results are of this plan");
        let mut each = || u64::from(next()) | u64::from(next()) << 32;
        let counts = self.counters.iter().map(|(count, _)| {
            let parts = shape.parts(count.block).len();
            (count.name, (0..parts).map(|_| each()).sum())
        });
        let counts = counts.collect();
        let traces = shape.traced().into_iter().map(|[.., wgp]| {
            let [end, status, dropped] = [(); 3].map(|()| next());
            let bytes = 32 * (end & TRACE_END_AT.all());
            let lost = dropped != 0 || status & WRITE_ERROR.all() != 0 || bytes >= WINDOW - 32;
            (wgp, bytes.min(WINDOW) as usize, lost)
        });
        (counts, traces.collect())
    }

    /// How many dwords [`Plan::after`] writes.
    pub fn results(&self, shape: &Shape) -> usize {
        let parts = self.counters.iter().map(|c| shape.parts(c.0.block).len());
        2 * parts.sum::<usize>() + 3 * shape.traced().len()
    }
}

type Counted = Vec<(&'static str, u64)>;

/// The registers after it are of shader engine `se`, as those of its trace are.
fn engine(se: u32) -> u32 {
    SE.of(se) | SA.of(0) | ALL_INSTANCES.of(1)
}

fn control(mode: u32) -> u32 {
    let full = HIGH_WATER.of(5) | LOW_WATER.of(4) | REGISTERS_AT_HIGH_WATER.of(2);
    MODE.of(mode) | full | STALLS.all() | UTIL_TIMER.of(1) | DRAW_EVENTS.of(1)
}

/// Packets for the command processor.
#[derive(Default)]
struct Stream(Vec<u32>);

impl Stream {
    fn packet(&mut self, op: Packet, body: &[u32]) {
        let length = body.len() as u32 - 1;
        self.0.push(3 << 30 | length << 16 | op.0 << 8);
        self.0.extend(body);
    }

    fn set(&mut self, to: Reg, value: u32) {
        let (op, first) = match to.0 {
            UCONFIG_REGS.. => (SET_UCONFIG_REG, UCONFIG_REGS),
            _ => (SET_SH_REG, SH_REGS),
        };
        self.packet(op, &[to.0 - first, value]);
    }

    fn copy(&mut self, from: Reg, to: u64) {
        let to = [to as u32, (to >> 32) as u32];
        self.packet(COPY_DATA, &[REGISTER_TO_MEMORY, from.0, 0, to[0], to[1]]);
    }

    /// Goes on once `field` of a register is 0.
    fn wait(&mut self, register: Reg, field: Bits) {
        self.packet(WAIT_REG_MEM, &[EQUAL, register.0, 0, 0, field.all(), 4]);
    }

    /// Writes back and invalidates every cache.
    fn flush(&mut self) {
        self.packet(ACQUIRE_MEM, &[0, u32::MAX, u32::MAX, 0, 0, 0, EVERY_CACHE]);
    }

    /// Turns off whatever measures.
    fn stop(&mut self) {
        self.set(GRBM_GFX_INDEX, EVERYWHERE);
        self.set(COMPUTE_THREAD_TRACE_ENABLE, 0);
        self.set(TRACE_CTRL, control(0));
        self.set(SPI_SQG_EVENT_CTL, 0);
        self.set(COMPUTE_PERFCOUNT_ENABLE, 0);
        self.set(CP_PERFMON_CNTL, STATE.of(0));
        self.flush();
    }
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[pymethods]
impl Plan {
    /// The bytes that a shader engine's trace may take.
    #[classattr]
    const WINDOW: u32 = WINDOW;

    #[new]
    fn py_new(target: &str, counters: Vec<String>) -> PyResult<Plan> {
        let target = table::target(target).expect("a kernel's target");
        Plan::of(target, &counters).map_err(|d| refused(vec![d]))
    }

    #[pyo3(name = "before")]
    fn py_before(&self, shape: Shape, trace: u64) -> Vec<u8> {
        bytes(&self.before(&shape, trace))
    }

    #[pyo3(name = "after")]
    fn py_after(&self, shape: Shape, out: u64) -> Vec<u8> {
        bytes(&self.after(&shape, out))
    }

    /// Turns off whatever measures, after a launch that did not end.
    #[staticmethod]
    fn stop() -> Vec<u8> {
        let mut c = Stream::default();
        c.stop();
        bytes(&c.0)
    }

    /// How many bytes the results have.
    #[pyo3(name = "results")]
    fn py_results(&self, shape: Shape) -> usize {
        4 * self.results(&shape)
    }

    #[pyo3(name = "read")]
    fn py_read(&self, shape: Shape, out: &[u8]) -> (Counted, Vec<(u32, usize, bool)>) {
        let words = out.chunks_exact(4).map(|b| b.try_into().expect("four"));
        self.read(&shape, &words.map(u32::from_le_bytes).collect::<Vec<_>>())
    }
}

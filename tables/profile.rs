//! How a run is measured on GFX12: the registers of its counters and of its thread trace, the
//! packets that write and read them, and the tokens of a trace.
//!
//! Registers and packets are as the Linux driver's headers have them (`gc_12_0_0_offset.h`,
//! `gc_12_0_0_sh_mask.h`, `nvd.h`, `soc24_enum.h`), what is written to them as Mesa does it
//! (`ac_perfcounter.c`, `ac_sqtt.c`), counters as rocprofiler-sdk's `config.yaml`.

use super::{Block, Count, Each, Spread, Token, What};

/// A register, by the address of its dword.
#[derive(Clone, Copy, Debug)]
pub struct Reg(pub u32);

/// A field of a register: its lowest bit, and how many it has.
#[derive(Clone, Copy, Debug)]
pub struct Bits(u32, u32);

impl Bits {
    /// `value` there.
    pub const fn of(self, value: u32) -> u32 {
        assert!(value <= self.all() >> self.0, "wider than its field");
        value << self.0
    }

    /// Every bit of it.
    pub const fn all(self) -> u32 {
        (((1u64 << self.1) - 1) << self.0) as u32
    }
}

/// Which shader engine, array and unit the registers after it are of; or those of all.
pub const GRBM_GFX_INDEX: Reg = Reg(0xC200);
pub const INSTANCE: Bits = Bits(0, 7);
pub const SA: Bits = Bits(8, 2);
pub const SE: Bits = Bits(16, 4);
pub const ALL_SA: Bits = Bits(29, 1);
pub const ALL_INSTANCES: Bits = Bits(30, 1);
pub const ALL_SE: Bits = Bits(31, 1);

/// Resets, starts and stops all counters.
pub const CP_PERFMON_CNTL: Reg = Reg(0xD808);
/// 0 resets, 1 starts, 2 stops.
pub const STATE: Bits = Bits(0, 4);
/// Copies what was counted to where it can be read.
pub const SAMPLE: Bits = Bits(10, 1);

/// The kinds of waves that the SQ counts.
pub const SQ_PERFCOUNTER_CTRL: Reg = Reg(0xD9E0);
pub const COMPUTE_WAVES: Bits = Bits(6, 1);
/// The processes whose waves it counts, a bit each.
pub const SQ_PERFCOUNTER_CTRL2: Reg = Reg(0xD9E2);
pub const FORCE: Bits = Bits(0, 1);
pub const VMIDS: Bits = Bits(1, 16);

/// Whether what this queue launches is counted, and whether it is traced.
pub const COMPUTE_PERFCOUNT_ENABLE: Reg = Reg(0x2E0B);
pub const COMPUTE_THREAD_TRACE_ENABLE: Reg = Reg(0x2E1E);
/// What a launch's start and end tell the trace.
pub const SPI_SQG_EVENT_CTL: Reg = Reg(0xC448);
pub const TOP_AND_BOTTOM: Bits = Bits(0, 2);

/// A shader engine's trace: where it goes, by pages of 4 KB, and how much has gone there, by 32 bytes.
pub const TRACE_SIZE: Reg = Reg(0xD9E6);
pub const TRACE_BASE_LOW: Reg = Reg(0xD9E7);
pub const TRACE_BASE_HIGH: Reg = Reg(0xD9E8);
pub const TRACE_END: Reg = Reg(0xD9EF);
pub const TRACE_END_AT: Bits = Bits(0, 29);
/// What was lost on the way.
pub const TRACE_DROPPED: Reg = Reg(0xD9FA);

/// Whose instructions it has: one SIMD's, of waves of these kinds.
pub const TRACE_MASK: Reg = Reg(0xD9ED);
pub const TRACED_SIMD: Bits = Bits(0, 2);
pub const TRACED_WGP: Bits = Bits(4, 4);
pub const TRACED_SA: Bits = Bits(9, 1);
pub const TRACED_KINDS: Bits = Bits(10, 7);
/// Compute waves, of those.
pub const COMPUTE: u32 = 1 << 6;

/// Which tokens it has.
pub const TRACE_TOKENS: Reg = Reg(0xD9EE);
pub const WITHOUT: Bits = Bits(0, 12);
/// The tokens of a unit that starts what was issued before, `VMEMEXEC` and `ALUEXEC`.
pub const EXECUTIONS: u32 = 3;
pub const END_EVENTS: Bits = Bits(13, 1);
pub const WITHOUT_BARRIER_WAITS: Bits = Bits(14, 1);
pub const WITH_REGISTERS: Bits = Bits(16, 8);
pub const WITHOUT_REGISTERS: Bits = Bits(26, 3);

/// Turns it on and off.
pub const TRACE_CTRL: Reg = Reg(0xD9EC);
pub const MODE: Bits = Bits(0, 2);
/// How full its queues may be, and that waves wait rather than that it loses tokens.
pub const HIGH_WATER: Bits = Bits(6, 3);
pub const REGISTERS_AT_HIGH_WATER: Bits = Bits(9, 2);
pub const STALLS: Bits = Bits(11, 2);
pub const UTIL_TIMER: Bits = Bits(14, 1);
pub const LOW_WATER: Bits = Bits(20, 3);
pub const DRAW_EVENTS: Bits = Bits(31, 1);

/// How far it is.
pub const TRACE_STATUS: Reg = Reg(0xD9F4);
/// The pipes whose end is asked for and not there. (Mesa waits for the twelve bits after these, of those
/// whose end is there. On a gfx1201 they may stay 0 for good.)
pub const FINISH_PENDING: Bits = Bits(0, 12);
pub const WRITE_ERROR: Bits = Bits(24, 1);
pub const BUSY: Bits = Bits(25, 1);

/// A packet that the command processor runs, by its opcode.
#[derive(Clone, Copy, Debug)]
pub struct Packet(pub u32);
pub const SET_SH_REG: Packet = Packet(0x76);
pub const SET_UCONFIG_REG: Packet = Packet(0x79);
pub const COPY_DATA: Packet = Packet(0x40);
pub const EVENT_WRITE: Packet = Packet(0x46);
pub const WAIT_REG_MEM: Packet = Packet(0x3C);
pub const ACQUIRE_MEM: Packet = Packet(0x58);
/// The first register that each of the first two sets.
pub const SH_REGS: u32 = 0x2C00;
pub const UCONFIG_REGS: u32 = 0xC000;
/// For [`COPY_DATA`]: from a register to memory, and on only when it is there.
pub const REGISTER_TO_MEMORY: u32 = 4 | 2 << 8 | 1 << 20;
/// For [`WAIT_REG_MEM`]: until it equals.
pub const EQUAL: u32 = 3;
/// For [`ACQUIRE_MEM`]: writes back and invalidates every cache there is.
pub const EVERY_CACHE: u32 = 0xC3F1;
/// For [`EVENT_WRITE`]: compute waves end, and a trace does.
pub const CS_PARTIAL_FLUSH: u32 = 7 | 4 << 8;
pub const THREAD_TRACE_FINISH: u32 = 55;

const SQ: Block = Block {
    name: "SQ",
    most: 8,
    spread: Spread::Wgps,
    select: Each(0xD9C0, 2),
    low: Each(0xD1C0, 2),
    wide: false,
};
const GL2C: Block = Block {
    name: "GL2C",
    most: 4,
    spread: Spread::L2,
    select: Each(0xDB80, 2),
    low: Each(0xD380, 2),
    wide: true,
};
const GRBM: Block = Block {
    name: "GRBM",
    most: 2,
    spread: Spread::Once,
    select: Each(0xD840, 1),
    low: Each(0xD040, 3),
    wide: true,
};

const fn count(name: &'static str, block: &'static Block, event: u32, what: &'static str) -> Count {
    Count { name, block, event, what }
}

const fn token(what: What, code: &'static str, nibbles: u32, delta: (u32, u32), at: u32) -> Token {
    Token { what, code, nibbles, delta, at }
}

/// The counters that are read.
pub const COUNTERS: &[Count] = &[
    count("SQ_WAVES", &SQ, 4, "waves"),
    count("SQ_WAVE_CYCLES", &SQ, 24, "clocks of each wave, added"),
    count("SQ_BUSY_CYCLES", &SQ, 3, "clocks of each WGP that had a wave"),
    count("SQ_WAIT_ANY", &SQ, 27, "wave clocks spent waiting"),
    count("SQ_WAIT_INST_ANY", &SQ, 26, "wave clocks spent waiting to issue"),
    count("SQ_INSTS_VALU", &SQ, 50, "VALU instructions"),
    count("SQ_INSTS_SALU", &SQ, 46, "SALU instructions, but for waits, branches and barriers"),
    count("SQ_INSTS_SMEM", &SQ, 47, "scalar loads"),
    count("SQ_INSTS_LDS", &SQ, 45, "LDS instructions"),
    count("SQ_INSTS_FLAT", &SQ, 44, "flat instructions"),
    count("SQ_INSTS_TEX_LOAD", &SQ, 54, "loads of global memory"),
    count("SQ_INSTS_TEX_STORE", &SQ, 55, "stores to global memory"),
    count("SQ_INST_CYCLES_VALU", &SQ, 99, "clocks that VALU instructions took"),
    count("SQ_INST_CYCLES_VMEM", &SQ, 102, "clocks that instructions of global memory took to issue"),
    count("SQ_INST_LEVEL_LDS", &SQ, 75, "LDS instructions in flight, added every clock"),
    count("GL2C_HIT", &GL2C, 41, "requests that the L2 had"),
    count("GL2C_MISS", &GL2C, 42, "requests that it had not"),
    count("GL2C_EA_RDREQ", &GL2C, 140, "reads of the L2 from memory"),
    count("GL2C_EA_WRREQ", &GL2C, 108, "writes of the L2 to memory"),
    count("GL2C_EA_WRREQ_64B", &GL2C, 114, "those of 64 bytes"),
    count("GL2C_EA_WRREQ_STALL", &GL2C, 122, "clocks that such a write waited"),
    count("GRBM_COUNT", &GRBM, 0, "clocks"),
    count("GRBM_GUI_ACTIVE", &GRBM, 2, "clocks in which the GPU did anything"),
];

/// The kinds of tokens in a trace of layout 4: the name that others give each is beside it.
/// (Ported from tinygrad's renderer/amd/sqtt.py, Copyright (c) 2024, the tiny corp, MIT license.)
pub const TOKENS: &[Token] = &[
    token(What::Issue, "011", 3, (3, 3), 7),              // VALUINST
    token(What::Pass, "1111", 2, (4, 2), 0),              // VMEMEXEC
    token(What::Pass, "1110", 2, (4, 2), 0),              // ALUEXEC
    token(What::Issue, "1101", 3, (4, 3), 7),             // IMMEDIATE
    token(What::IssueEach, "00100", 6, (5, 3), 8),        // IMMEDIATE_MASK
    token(What::Pass, "10100", 6, (5, 3), 0),             // WAVERDY
    token(What::Pass, "0100001", 18, (8, 3), 0),          // TS_DELTA_S8_W3
    token(What::End, "10101", 5, (5, 3), 8),              // WAVEEND
    token(What::Start, "01100", 8, (5, 2), 7),            // WAVESTART
    token(What::Pass, "11100", 10, (5, 2), 0),            // TS_DELTA_S5_W2
    token(What::Pass, "00101", 6, (5, 3), 0),             // WAVEALLOC
    token(What::Pass, "00110", 14, (7, 3), 0),            // TS_DELTA_S5_W3
    token(What::Pass, "10110", 8, (7, 3), 0),             // PERF
    token(What::Pass, "0110001", 12, (7, 2), 0),          // UTILCTR
    token(What::Later(4), "1000", 2, (4, 4), 0),          // TS_DELTA_SHORT
    token(What::Pass, "0000", 1, (0, 0), 0),              // NOP
    token(What::Pass, "1010001", 6, (7, 9), 0),           // TS_WAVE_STATE
    token(What::Pass, "01100001", 6, (8, 3), 0),          // EVENT
    token(What::Pass, "11100001", 8, (8, 3), 0),          // EVENT_BIG
    token(What::Pass, "1001", 16, (4, 3), 0),             // REG
    token(What::Pass, "1110001", 16, (7, 3), 0),          // SNAPSHOT
    token(What::Mark, "0000001", 16, (12, 52), 7),        // TS_DELTA_OR_MARK
    token(What::Layout, "0010001", 16, (0, 0), 7),        // LAYOUT_HEADER
    token(What::IssueOp, "010", 5, (3, 3), 7),            // INST
];
pub const LAYOUT: u64 = 4;
/// The lowest bit of a wave's slot where one starts or ends.
pub const SLOT: u32 = 15;
/// The kinds of instructions, as a token has them: a branch taken, one that is not, and those of
/// instructions that another SIMD issued.
pub const JUMP: u64 = 3;
pub const NO_JUMP: u64 = 4;
pub const OTHERS: [std::ops::Range<u64>; 3] = [0x50..0x5A, 0x77..0x79, 0xBC..0xDE];
/// The instructions that have no token.
pub const SILENT: [&str; 3] = ["s_delay_alu", "s_wait_alu", "s_barrier_wait"];

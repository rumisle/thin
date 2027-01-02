//! The targets, but for their instructions: chips, counters, registers and
//! code objects.

use super::*;
use super::Fill::*;
use super::FieldName as F;
use crate::object::Fact;

#[path = "gfx1201.rs"]
mod gfx1201;
#[path = "gfx942.rs"]
mod gfx942;
#[path = "gfx950.rs"]
mod gfx950;

pub static GFX1201: Target = Target {
    name: "gfx1201",
    wave: 32,
    files: [256, 106, 0],
    vector_align: 1,
    m0: 125,
    loads_in_order: false,
    half_clears: false,
    offsets_apart: true, // measured
    scales_always: true,
    lds_max: 65536,
    counters: &[
        counter("load", "s_wait_loadcnt", None, 63),
        counter("store", "s_wait_storecnt", None, 63),
        counter("ds", "s_wait_dscnt", None, 63),
        counter("km", "s_wait_kmcnt", None, 31),
    ],
    joint: &[
        ("s_wait_loadcnt_dscnt", &[(LOAD, 8, 6), (DS, 0, 6)]),
        ("s_wait_storecnt_dscnt", &[(STORE, 8, 6), (DS, 0, 6)]),
        ("s_wait_idle", &[(LOAD, 0, 0), (STORE, 0, 0), (DS, 0, 0), (KM, 0, 0)]),
    ],
    groups: &[
        ("load", &[0]),
        ("store", &[1]),
        ("ds", &[2]),
        ("km", &[3]),
        ("vm", &[0, 1]),
        ("lgkm", &[2, 3]),
        ("smem", &[3]),
    ],
    wgids: &["ttmp9", "ttmp7"],
    core_clock: ("s_getreg_b32", &[29 | 31 << 11], 1), // SHADER_CYCLES_LO, all of it
    real_clock: ("s_sendmsg_rtn_b64", &[0x83], 2), // MSG_RTN_GET_REALTIME
    real_mhz: 100,
    barrier: &[("s_barrier_signal", &[-1]), ("s_barrier_wait", &[0xFFFF])],
    pairs: Some(Pairs { banks: [4, 4, 2], scalars: 2 }),
    prefetch: Some(Prefetch {
        enable: ("s_setreg_imm32_b32", [1 | 24 << 6, 1]), // MODE.SCALAR_PREFETCH_EN
        op: "s_prefetch_inst_pc_rel",
        line: 128,
        lines: 32,
        margin: 256,
    }),
    measured: true,
    // (Two waves of a workgroup may sit on the two units of a WGP, a cache each.)
    scopes: Scopes {
        fields: &[(F::Scope, 2)],
        plain: [Reach::Wave, Reach::Group, Reach::Agent, Reach::System],
        atomic: [Reach::Wave, Reach::Group, Reach::Agent, Reach::System],
        near: Reach::Wave,
        shared: Reach::Agent,
        through: false,
    },
    chip: Chip {
        cus: 32,
        simds: 4,
        lds: 131072,
        vgprs_per_lane: 1536,
        wave_slots: 16,
        vgpr_granule: 24,
    },
    hazards: Hazards::Rdna4,
    buffers: &RDNA4_BUFFERS,
    registers: &[
        ("off", 0, 0),
        ("vcc", 106, 1),
        ("vcc_lo", 106, 1),
        ("vcc_hi", 107, 1),
        ("ttmp6", 114, 1),
        ("ttmp7", 115, 1),
        ("ttmp8", 116, 1),
        ("ttmp9", 117, 1),
        ("null", 124, 1),
        ("m0", 125, 1),
        ("exec", 126, 1),
        ("exec_lo", 126, 1),
        ("exec_hi", 127, 1),
        ("src_shared_base", 235, 2),
        ("src_shared_limit", 236, 2),
        ("src_private_base", 237, 2),
        ("src_private_limit", 238, 2),
        ("vccz", 251, 1),
        ("execz", 252, 1),
        ("scc", 253, 1),
    ],
    hwregs: &[
        ("HW_REG_WAVE_MODE", 1),
        ("HW_REG_WAVE_STATUS", 2),
        ("HW_REG_WAVE_STATE_PRIV", 4),
        ("HW_REG_WAVE_GPR_ALLOC", 5),
        ("HW_REG_WAVE_LDS_ALLOC", 6),
        ("HW_REG_PERF_SNAPSHOT_DATA", 10),
        ("HW_REG_PERF_SNAPSHOT_PC_LO", 11),
        ("HW_REG_PERF_SNAPSHOT_PC_HI", 12),
        ("HW_REG_PERF_SNAPSHOT_DATA1", 15),
        ("HW_REG_PERF_SNAPSHOT_DATA2", 16),
        ("HW_REG_WAVE_EXCP_FLAG_PRIV", 17),
        ("HW_REG_WAVE_EXCP_FLAG_USER", 18),
        ("HW_REG_WAVE_TRAP_CTRL", 19),
        ("HW_REG_WAVE_SCRATCH_BASE_LO", 20),
        ("HW_REG_WAVE_SCRATCH_BASE_HI", 21),
        ("HW_REG_WAVE_HW_ID1", 23),
        ("HW_REG_WAVE_HW_ID2", 24),
        ("HW_REG_IB_STS2", 28),
        ("HW_REG_SHADER_CYCLES_LO", 29),
        ("HW_REG_SHADER_CYCLES_HI", 30),
    ],
    object: Object {
        e_flags: 0x4E,
        preload: 0,
        code_end: (0xBF9F_0000, 128, 3), // s_code_end
        descriptor: &[
            set("group_segment_fixed_size", |k| k.launch.lds, 0, 32),
            set("private_segment_fixed_size", |_| 0, 32, 32),
            set("kernarg_size", |k| k.launch.kernarg, 64, 32),
            set("KERNEL_CODE_ENTRY_BYTE_OFFSET", |k| k.entry, 128, 32),
            set("INST_PREF_SIZE", |k| k.lines(), 356, 8), // read as a wave launches
            set("next_free_vgpr", |k| k.vectors(), 384, 6).blocks(8),
            set("next_free_sgpr", |k| k.s, 0, 0),
            set("reserve_vcc", |_| 1, 0, 0),
            set("GRANULATED_WAVEFRONT_SGPR_COUNT", |_| 0, 390, 4), // not looked at
            set("float_round_mode_32", |_| 0, 396, 2),
            set("float_round_mode_16_64", |_| 0, 398, 2),
            set("float_denorm_mode_32", |_| 3, 400, 2),
            set("float_denorm_mode_16_64", |_| 3, 402, 2),
            set("round_robin_scheduling", |_| 0, 405, 1),
            set("fp16_overflow", |_| 0, 410, 1),
            set("workgroup_processor_mode", |_| 1, 413, 1),
            set("memory_ordered", |_| 1, 414, 1),
            set("forward_progress", |_| 1, 415, 1),
            set("enable_private_segment", |_| 0, 416, 1),
            set("user_sgpr_count", |k| 2 + k.launch.preload, 417, 5),
            set("system_sgpr_workgroup_id_x", |_| 1, 423, 1),
            set("system_sgpr_workgroup_id_y", |k| k.launch.wg - 1, 424, 1),
            set("system_sgpr_workgroup_id_z", |_| 0, 425, 1),
            set("system_sgpr_workgroup_info", |_| 0, 426, 1),
            set("system_vgpr_workitem_id", |_| 0, 427, 2),
            set("user_sgpr_dispatch_ptr", |_| 0, 449, 1),
            set("user_sgpr_queue_ptr", |_| 0, 450, 1),
            set("user_sgpr_kernarg_segment_ptr", |_| 1, 451, 1),
            set("user_sgpr_dispatch_id", |_| 0, 452, 1),
            set("user_sgpr_private_segment_size", |_| 0, 454, 1),
            set("wavefront_size32", |_| 1, 458, 1),
            set("uses_dynamic_stack", |_| 0, 459, 1),
        ],
        metadata: &[
            (".args", ARGS),
            (".group_segment_fixed_size", Meta::Int(|k| k.launch.lds)),
            (".kernarg_segment_align", Meta::Int(|_| 8)),
            (".kernarg_segment_size", Meta::Int(|k| k.launch.kernarg)),
            (".language", Meta::Text("OpenCL C")),
            (".language_version", Meta::List(&[Meta::Int(|_| 2), Meta::Int(|_| 0)])),
            (".max_flat_workgroup_size", Meta::Int(|k| k.launch.wgsize)),
            (".name", Meta::Text("{}")),
            (".private_segment_fixed_size", Meta::Int(|_| 0)),
            (".sgpr_count", Meta::Int(|k| k.s + 2)),
            (".sgpr_spill_count", Meta::Int(|_| 0)),
            (".symbol", Meta::Text("{}.kd")),
            (".uniform_work_group_size", Meta::Int(|_| 1)),
            (".uses_dynamic_stack", Meta::Bool(false)),
            (".vgpr_count", Meta::Int(|k| k.vectors())),
            (".vgpr_spill_count", Meta::Int(|_| 0)),
            (".wavefront_size", Meta::Int(|_| 32)),
            (".workgroup_processor_mode", Meta::Int(|_| 1)),
        ],
        models: &[
            ("wavefront_size32", 1),
            ("uses_dynamic_stack", 0),
            ("memory_ordered", 1),
            ("forward_progress", 1),
        ],
        // No SGPR has a workgroup id. (RDNA 4 ISA guide 3.5.3.4; what the wave's place and the
        // launch's number are was read off a gfx1201.)
        system: &[
            next(&["system_sgpr_workgroup_info"], 1, &[(Waves, 0, 6), (Wave, 6, 12)]),
            always(117, &[(Group(0), 0, 32)]), // ttmp9
            Load { when: YZ, ..always(115, &[(Group(1), 0, 16), (Group(2), 16, 16)]) }, // ttmp7
            always(116, &[(Launch, 0, 25), (Wave, 25, 5)]), // ttmp8
            Load { when: YZ, ..always(116, &[(Number(1), 30, 1)]) },
        ],
        skip: 0,
    },
    ops: gfx1201::OPS,
    dotted: gfx1201::DOTTED,
};

const CDNA3_LATENCIES: Latencies = Latencies { xdl_extra: 0, dgemm8: 11, dgemm8_in_c: 9, permlane: false };

pub static GFX942: Target = Target {
    name: "gfx942",
    hazards: Hazards::Cdna(CDNA3_LATENCIES),
    lds_max: 65536,
    chip: Chip { cus: 304, lds: 65536, ..CDNA.chip },
    object: Object { e_flags: 0x54C, ..CDNA.object },
    ops: gfx942::OPS,
    dotted: gfx942::DOTTED,
    ..CDNA
};

pub static GFX950: Target = Target {
    name: "gfx950",
    hazards: Hazards::Cdna(Latencies { xdl_extra: 1, dgemm8: 19, dgemm8_in_c: 17, permlane: true }),
    lds_max: 163840,
    chip: Chip { cus: 256, lds: 163840, ..CDNA.chip },
    object: Object { e_flags: 0x54F, ..CDNA.object },
    ops: gfx950::OPS,
    dotted: gfx950::DOTTED,
    ..CDNA
};

/// What CDNA 3 and 4 share.
const CDNA: Target = Target {
    name: "",
    wave: 64,
    files: [256, 102, 256],
    vector_align: 2,
    m0: 124,
    loads_in_order: true,
    half_clears: true, // measured on gfx950
    offsets_apart: false,
    scales_always: false,
    lds_max: 0,
    counters: &[
        counter("vm", "s_waitcnt", Some(F::Vmcnt), 63),
        counter("lgkm", "s_waitcnt", Some(F::Lgkmcnt), 15),
    ],
    joint: &[],
    groups: &[("vm", &[0]), ("lgkm", &[1]), ("smem", &[1])],
    wgids: &[],
    core_clock: ("s_memtime", &[], 2),
    real_clock: ("s_memrealtime", &[], 2),
    real_mhz: 100,
    barrier: &[("s_barrier", &[])],
    pairs: None,
    prefetch: None,
    measured: false,
    // (`sc0` on an atomic gives the old value back.)
    scopes: Scopes {
        fields: &[(F::Sc0, 1), (F::Sc1, 1)],
        plain: [Reach::Wave, Reach::Group, Reach::Agent, Reach::System],
        atomic: [Reach::Agent, Reach::Agent, Reach::System, Reach::System],
        near: Reach::Group,
        shared: Reach::Group,
        // "Coherent cache bypass": CDNA 3 ISA guide, table 49, and CDNA 4, table 50.
        through: true,
    },
    chip: Chip {
        cus: 0,
        simds: 4,
        lds: 0,
        vgprs_per_lane: 512,
        wave_slots: 8,
        vgpr_granule: 8,
    },
    hazards: Hazards::Cdna(CDNA3_LATENCIES),
    buffers: &CDNA_BUFFERS,
    registers: &[
        ("off", 0, 0),
        ("vcc", 106, 2),
        ("vcc_lo", 106, 1),
        ("vcc_hi", 107, 1),
        ("ttmp7", 115, 1),
        ("ttmp9", 117, 1),
        ("m0", 125, 1),
        ("exec", 126, 2),
        ("exec_lo", 126, 1),
        ("exec_hi", 127, 1),
        ("src_shared_base", 235, 2),
        ("src_shared_limit", 236, 2),
        ("src_private_base", 237, 2),
        ("src_private_limit", 238, 2),
        ("vccz", 251, 1),
        ("execz", 252, 1),
        ("scc", 253, 1),
    ],
    hwregs: &[
        ("HW_REG_MODE", 1),
        ("HW_REG_STATUS", 2),
        ("HW_REG_TRAPSTS", 3),
        ("HW_REG_HW_ID", 4),
        ("HW_REG_GPR_ALLOC", 5),
        ("HW_REG_LDS_ALLOC", 6),
        ("HW_REG_IB_STS", 7),
        ("HW_REG_PC_LO", 8),
        ("HW_REG_PC_HI", 9),
        ("HW_REG_SH_MEM_BASES", 15),
        ("HW_REG_XCC_ID", 20),
        ("HW_REG_SQ_PERF_SNAPSHOT_DATA", 21),
        ("HW_REG_SQ_PERF_SNAPSHOT_DATA1", 22),
        ("HW_REG_SQ_PERF_SNAPSHOT_PC_LO", 23),
        ("HW_REG_SQ_PERF_SNAPSHOT_PC_HI", 24),
    ],
    object: Object {
        e_flags: 0,
        preload: 16,
        code_end: (0, 1, 0),
        descriptor: &[
            set("group_segment_fixed_size", |k| k.launch.lds, 0, 32),
            set("private_segment_fixed_size", |_| 0, 32, 32),
            set("kernarg_size", |k| k.launch.kernarg, 64, 32),
            set("KERNEL_CODE_ENTRY_BYTE_OFFSET", |k| k.entry, 128, 32),
            set("accum_offset", |k| k.split(), 352, 6).blocks(4),
            set("tg_split", |_| 0, 368, 1),
            set("next_free_vgpr", |k| k.vectors(), 384, 6).blocks(8),
            set("GRANULATED_WAVEFRONT_SGPR_COUNT", |k| k.s + 6, 390, 4).blocks(8),
            set("next_free_sgpr", |k| k.s, 0, 0),
            set("reserve_vcc", |_| 1, 0, 0),
            set("float_round_mode_32", |_| 0, 396, 2),
            set("float_round_mode_16_64", |_| 0, 398, 2),
            set("float_denorm_mode_32", |_| 3, 400, 2),
            set("float_denorm_mode_16_64", |_| 3, 402, 2),
            set("dx10_clamp", |_| 1, 405, 1),
            set("ieee_mode", |_| 1, 407, 1),
            set("fp16_overflow", |_| 0, 410, 1),
            set("enable_private_segment", |_| 0, 416, 1),
            set("user_sgpr_count", |k| 2 + k.launch.preload, 417, 5),
            set("system_sgpr_workgroup_id_x", |_| 1, 423, 1),
            set("system_sgpr_workgroup_id_y", |k| k.launch.wg - 1, 424, 1),
            set("system_sgpr_workgroup_id_z", |_| 0, 425, 1),
            set("system_sgpr_workgroup_info", |_| 0, 426, 1),
            set("system_vgpr_workitem_id", |_| 0, 427, 2),
            set("user_sgpr_dispatch_ptr", |_| 0, 449, 1),
            set("user_sgpr_queue_ptr", |_| 0, 450, 1),
            set("user_sgpr_kernarg_segment_ptr", |_| 1, 451, 1),
            set("user_sgpr_dispatch_id", |_| 0, 452, 1),
            set("user_sgpr_private_segment_size", |_| 0, 454, 1),
            set("uses_dynamic_stack", |_| 0, 459, 1),
            set("user_sgpr_kernarg_preload_length", |k| k.launch.preload, 464, 7),
            set("user_sgpr_kernarg_preload_offset", |_| 0, 471, 9),
        ],
        metadata: &[
            (".args", ARGS),
            (".agpr_count", Meta::Int(|k| k.a)),
            (".group_segment_fixed_size", Meta::Int(|k| k.launch.lds)),
            (".kernarg_segment_align", Meta::Int(|_| 8)),
            (".kernarg_segment_size", Meta::Int(|k| k.launch.kernarg)),
            (".language", Meta::Text("OpenCL C")),
            (".language_version", Meta::List(&[Meta::Int(|_| 2), Meta::Int(|_| 0)])),
            (".max_flat_workgroup_size", Meta::Int(|k| k.launch.wgsize)),
            (".name", Meta::Text("{}")),
            (".private_segment_fixed_size", Meta::Int(|_| 0)),
            (".sgpr_count", Meta::Int(|k| k.s + 6)),
            (".sgpr_spill_count", Meta::Int(|_| 0)),
            (".symbol", Meta::Text("{}.kd")),
            (".uniform_work_group_size", Meta::Int(|_| 1)),
            (".uses_dynamic_stack", Meta::Bool(false)),
            (".vgpr_count", Meta::Int(|k| k.vectors())),
            (".vgpr_spill_count", Meta::Int(|_| 0)),
            (".wavefront_size", Meta::Int(|_| 64)),
        ],
        models: &[
            ("tg_split", 0),
            ("uses_dynamic_stack", 0),
        ],
        system: &[ // AMDGPUUsage, "Initial Kernel Execution State"
            next(&["system_sgpr_workgroup_id_x"], 1, &[(Group(0), 0, 32)]),
            next(&["system_sgpr_workgroup_id_y"], 1, &[(Group(1), 0, 32)]),
            next(&["system_sgpr_workgroup_id_z"], 1, &[(Group(2), 0, 32)]),
            next(&["system_sgpr_workgroup_info"], 1, &[(Waves, 0, 6), (IsFirst, 31, 1)]),
            next(&["enable_private_segment"], 1, &[]),
        ],
        skip: 256,
    },
    ops: &[],
    dotted: &[],
};

/// The arguments are one block, which the runtime copies.
const ARGS: Meta = Meta::List(&[Meta::Map(&[
    (".offset", Meta::Int(|_| 0)),
    (".size", Meta::Int(|k| k.launch.kernarg)),
    (".value_kind", Meta::Text("by_value")),
])]);

/// The descriptor's bits that ask for what a workgroup's y and z are in.
const YZ: &[&str] = &["system_sgpr_workgroup_id_y", "system_sgpr_workgroup_id_z"];

/// The first SGPRs, in order, before the arguments in SGPRs.
pub const USER: &[Load] = &[
    next(&["user_sgpr_dispatch_ptr"], 2, &[(Packet, 0, 64)]),
    next(&["user_sgpr_queue_ptr"], 2, &[(Guard("queue"), 0, 64)]),
    next(&["user_sgpr_kernarg_segment_ptr"], 2, &[(Kernarg, 0, 64)]),
    next(&["user_sgpr_dispatch_id"], 2, &[(Launch, 0, 64)]),
    next(&["user_sgpr_private_segment_size"], 1, &[(Scratch, 0, 32)]),
];

/// The ELF header's flags about ECC of memory and registers, and what they are where the code is for a
/// GPU without. (LLVM's `EF_AMDGPU_FEATURE_SRAMECC_V4`.)
pub const NO_ECC: [u32; 2] = [0xC00, 0x800];

/// Where a flat address is the LDS: 4 GiB from here (Linux, `kfd_flat_memory.c`).
pub const SHARED_BASE: u64 = 1 << 48;
/// Where it is the lane's scratch, as many.
pub const PRIVATE_BASE: u64 = 2 << 48;
/// What the registers read as that say so, by the number of the first: where each begins and ends.
/// The first of their dwords is the low one: a 32-bit read of a base gives 0 (LLVM reads 64 bits).
pub const APERTURES: [(u32, u64); 4] = [
    (235, SHARED_BASE),
    (236, SHARED_BASE | 0xFFFF_FFFF),
    (237, PRIVATE_BASE),
    (238, PRIVATE_BASE | 0xFFFF_FFFF),
];

/// The bits of M0 that say where in LDS a vector load into it begins, by whether it is from a buffer.
pub const LDS_LOAD_FROM: [u32; 2] = [0x3_FFFC, 0x3_FFFF];
/// How far apart lanes put what they load into it, of so many bytes each.
pub const fn lds_load_apart(bytes: u32) -> u32 {
    if bytes <= 4 { 4 } else { 16 }
}

/// Where in `v0` a lane's place in its workgroup is, x first: 10 bits each.
pub const LANE_IDS: [u32; 3] = [0, 10, 20];

/// The arguments the runtime adds: a kind, its bytes, what it holds. HIP launches always have 3
/// dimensions, and those that do not cooperate, enqueue or signal have no pointers for it (read
/// off a gfx1201).
pub const HIDDEN: &[(&str, u32, Fill)] = &[
    ("hidden_block_count_x", 4, Groups(0)),
    ("hidden_block_count_y", 4, Groups(1)),
    ("hidden_block_count_z", 4, Groups(2)),
    ("hidden_group_size_x", 2, Lanes(0)),
    ("hidden_group_size_y", 2, Lanes(1)),
    ("hidden_group_size_z", 2, Lanes(2)),
    ("hidden_remainder_x", 2, Number(0)),
    ("hidden_remainder_y", 2, Number(0)),
    ("hidden_remainder_z", 2, Number(0)),
    ("hidden_global_offset_x", 8, Number(0)),
    ("hidden_global_offset_y", 8, Number(0)),
    ("hidden_global_offset_z", 8, Number(0)),
    ("hidden_grid_dims", 2, Number(3)),
    ("hidden_dynamic_lds_size", 4, AddedLds),
    ("hidden_private_base", 4, Number(PRIVATE_BASE >> 32)),
    ("hidden_shared_base", 4, Number(SHARED_BASE >> 32)),
    ("hidden_queue_ptr", 8, Guard("queue")),
    ("hidden_heap_v1", 8, Guard("heap")),
    ("hidden_printf_buffer", 8, Guard("printf buffer")),
    ("hidden_hostcall_buffer", 8, Guard("hostcall buffer")),
    ("hidden_multigrid_sync_arg", 8, Number(0)),
    ("hidden_default_queue", 8, Number(0)),
    ("hidden_completion_action", 8, Number(0)),
    ("hidden_none", 8, Number(0)),
];

/// The dispatch packet: a first byte, bytes, what they hold. Its header is a kernel's launch
/// behind a barrier, acquiring from the system and releasing to the agent.
pub const PACKET: &[(u32, u32, Fill)] = &[
    (0, 2, Number(0x0D02)),
    (2, 2, Number(3)), // dimensions
    (4, 2, Lanes(0)),
    (6, 2, Lanes(1)),
    (8, 2, Lanes(2)),
    (12, 4, Grid(0)),
    (16, 4, Grid(1)),
    (20, 4, Grid(2)),
    (24, 4, Scratch),
    (28, 4, AllLds),
    (32, 8, Descriptor),
    (40, 8, Kernarg),
];

const fn always(cell: Cell, parts: &'static [(Fill, u32, u32)]) -> Load {
    Load { when: &[], cell: Some(cell), dwords: 1, parts }
}

const fn counter(
    name: &'static str,
    wait: &'static str,
    field: Option<F>,
    max: u32,
) -> Counter {
    Counter { name, wait, field, max }
}

const fn set(name: &'static str, value: Fact, at: u32, width: u32) -> Directive {
    Directive { name, value, at: (at, width), block: 1 }
}

impl Directive {
    const fn blocks(self, block: u32) -> Directive {
        Directive { block, ..self }
    }
}

/// How far a memory op's effect must be seen.
const SCOPE: Holds =
    Holds::Name(&[("SCOPE_CU", 0), ("SCOPE_SE", 1), ("SCOPE_DEV", 2), ("SCOPE_SYS", 3)]);

// RDNA 4's cache hints. Code 3 is last use, or at SCOPE_SYS a bypass.
const TH_LOAD: Holds = Holds::Name(&[
    ("TH_LOAD_RT", 0),
    ("TH_LOAD_NT", 1),
    ("TH_LOAD_HT", 2),
    ("TH_LOAD_LU", 3),
    ("TH_LOAD_BYPASS", 3),
    ("TH_LOAD_NT_RT", 4),
    ("TH_LOAD_RT_NT", 5),
    ("TH_LOAD_NT_HT", 6),
]);
const TH_STORE: Holds = Holds::Name(&[
    ("TH_STORE_RT", 0),
    ("TH_STORE_NT", 1),
    ("TH_STORE_HT", 2),
    ("TH_STORE_LU", 3),
    ("TH_STORE_BYPASS", 3),
    ("TH_STORE_NT_RT", 4),
    ("TH_STORE_RT_NT", 5),
    ("TH_STORE_NT_HT", 6),
    ("TH_STORE_NT_WB", 7),
]);
const TH_ATOMIC: Holds = Holds::Name(&[
    ("TH_ATOMIC_RT", 0),
    ("TH_ATOMIC_NT", 2),
    ("TH_ATOMIC_CASCADE_RT", 4),
    ("TH_ATOMIC_CASCADE_NT", 6),
]);
/// An atomic's that gives the old value back.
const TH_RETURN: Holds = Holds::Name(&[("TH_ATOMIC_RETURN", 1), ("TH_ATOMIC_NT_RETURN", 3)]);

const DPP_RDNA4: Holds = Holds::Control(&[
    ("quad_perm", 0, 0, 255),
    ("row_shl", 0x100, 1, 15),
    ("row_shr", 0x110, 1, 15),
    ("row_ror", 0x120, 1, 15),
    ("row_mirror", 0x140, 0, 0),
    ("row_half_mirror", 0x141, 0, 0),
    ("row_share", 0x150, 0, 15),
    ("row_xmask", 0x160, 0, 15),
]);
const DPP_CDNA: Holds = Holds::Control(&[
    ("quad_perm", 0, 0, 255),
    ("row_shl", 0x100, 1, 15),
    ("row_shr", 0x110, 1, 15),
    ("row_ror", 0x120, 1, 15),
    ("wave_shl:1", 0x130, 0, 0),
    ("wave_rol:1", 0x134, 0, 0),
    ("wave_shr:1", 0x138, 0, 0),
    ("wave_ror:1", 0x13C, 0, 0),
    ("row_mirror", 0x140, 0, 0),
    ("row_half_mirror", 0x141, 0, 0),
    ("row_bcast:15", 0x142, 0, 0),
    ("row_bcast:31", 0x143, 0, 0),
    ("row_newbcast", 0x150, 0, 15),
]);
/// The counters by their places.
const LOAD: usize = 0;
const STORE: usize = 1;
const DS: usize = 2;
const KM: usize = 3;
const VM: usize = 0;
const LGKM: usize = 1;

/// The part of a dword an SDWA operand is.
const SEL: Holds = Holds::Name(&[
    ("BYTE_0", 0),
    ("BYTE_1", 1),
    ("BYTE_2", 2),
    ("BYTE_3", 3),
    ("WORD_0", 4),
    ("WORD_1", 5),
    ("DWORD", 6),
]);
/// What goes in the rest of an SDWA result's dword.
const UNUSED: Holds =
    Holds::Name(&[("UNUSED_PAD", 0), ("UNUSED_SEXT", 1), ("UNUSED_PRESERVE", 2)]);

const OMOD: Holds = Holds::Control(&[("mul:2", 1, 0, 0), ("mul:4", 2, 0, 0), ("div:2", 3, 0, 0)]);

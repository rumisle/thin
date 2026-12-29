//! The targets, but for their instructions: chips, counters, registers and
//! code objects.

use super::*;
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
    half_clears: false,
    lds_max: 65536,
    counters: &[
        counter("load", "s_wait_loadcnt", None, 63),
        counter("store", "s_wait_storecnt", None, 63),
        counter("ds", "s_wait_dscnt", None, 63),
        counter("km", "s_wait_kmcnt", None, 31),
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
    barrier: &[("s_barrier_signal", &[-1]), ("s_barrier_wait", &[0xFFFF])],
    prefetch: Some(Prefetch {
        enable: ("s_setreg_imm32_b32", [1 | 24 << 6, 1]), // MODE.SCALAR_PREFETCH_EN
        op: "s_prefetch_inst_pc_rel",
        line: 128,
        lines: 32,
        margin: 256,
    }),
    // (Two waves of a workgroup may sit on the two units of a WGP, a cache each.)
    scopes: Scopes {
        fields: &[("scope", 2)],
        plain: [Reach::Wave, Reach::Group, Reach::Agent, Reach::System],
        atomic: [Reach::Wave, Reach::Group, Reach::Agent, Reach::System],
        near: Reach::Wave,
        shared: Reach::Agent,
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
            set("", |k| k.entry, 128, 32),
            set("", |k| k.lines(), 356, 8), // INST_PREF_SIZE: read as a wave launches
            set("next_free_vgpr", |k| k.vectors(), 384, 6).blocks(8),
            set("next_free_sgpr", |k| k.s, 0, 0),
            set("reserve_vcc", |_| 1, 0, 0),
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
    },
    ops: gfx1201::OPS,
    dotted: gfx1201::DOTTED,
};

pub static GFX942: Target = Target {
    name: "gfx942",
    hazards: Hazards::Cdna3,
    lds_max: 65536,
    chip: Chip { cus: 304, lds: 65536, ..CDNA.chip },
    object: Object { e_flags: 0x54C, ..CDNA.object },
    ops: gfx942::OPS,
    dotted: gfx942::DOTTED,
    ..CDNA
};

pub static GFX950: Target = Target {
    name: "gfx950",
    hazards: Hazards::Cdna4,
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
    half_clears: true, // measured on gfx950
    lds_max: 0,
    counters: &[
        counter("vm", "s_waitcnt", Some("vmcnt"), 63),
        counter("lgkm", "s_waitcnt", Some("lgkmcnt"), 15),
    ],
    groups: &[("vm", &[0]), ("lgkm", &[1]), ("smem", &[1])],
    wgids: &[],
    barrier: &[("s_barrier", &[])],
    prefetch: None,
    // (`sc0` on an atomic gives the old value back.)
    scopes: Scopes {
        fields: &[("sc0", 1), ("sc1", 1)],
        plain: [Reach::Wave, Reach::Group, Reach::Agent, Reach::System],
        atomic: [Reach::Agent, Reach::Agent, Reach::System, Reach::System],
        near: Reach::Group,
        shared: Reach::Group,
    },
    chip: Chip {
        cus: 0,
        simds: 4,
        lds: 0,
        vgprs_per_lane: 512,
        wave_slots: 8,
        vgpr_granule: 8,
    },
    hazards: Hazards::Cdna3,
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
            set("", |k| k.entry, 128, 32),
            set("accum_offset", |k| k.split(), 352, 6).blocks(4),
            set("tg_split", |_| 0, 368, 1),
            set("next_free_vgpr", |k| k.vectors(), 384, 6).blocks(8),
            set("", |k| k.s + 6, 390, 4).blocks(8),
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

const fn counter(
    name: &'static str,
    wait: &'static str,
    field: Option<&'static str>,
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

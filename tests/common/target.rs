//! A few ops by hand, until `tables/` has them all.

use std::sync::OnceLock;

use _core::table::{Chip, Flag, Hazards, Num, Op, Role, Slot, Takes, Target, Unit};

/// Mnemonic, unit, operand roles, flags, cells read and written unnamed.
type Row = (
    &'static str,
    Unit,
    &'static str,
    &'static [Flag],
    &'static [u32],
    &'static [u32],
);

const GFX1201: &[Row] = &[
    (
        "global_load_b32",
        Unit::Vmem,
        "wrr",
        &[Flag::Load, Flag::Flat],
        &[],
        &[],
    ),
    (
        "s_add_co_u32",
        Unit::Salu,
        "wrr",
        &[Flag::SccCarry],
        &[],
        &[253],
    ),
    (
        "s_branch",
        Unit::Salu,
        "r",
        &[Flag::Branch, Flag::Always],
        &[],
        &[],
    ),
    (
        "s_cbranch_scc1",
        Unit::Salu,
        "r",
        &[Flag::Branch],
        &[253],
        &[],
    ),
    ("s_delay_alu", Unit::Salu, "r", &[], &[], &[]),
    (
        "s_endpgm",
        Unit::Salu,
        "",
        &[Flag::End, Flag::Always],
        &[],
        &[],
    ),
    ("s_mov_b32", Unit::Salu, "wr", &[], &[], &[]),
    ("s_mov_b64", Unit::Salu, "wr", &[], &[], &[]),
    ("s_wait_alu", Unit::Salu, "", &[], &[], &[]),
    ("s_wait_loadcnt", Unit::Salu, "r", &[Flag::Wait], &[], &[]),
    ("v_add_f32", Unit::Valu, "wrr", &[], &[], &[]),
    ("v_cmp_gt_f32_e64", Unit::Valu, "wrr", &[], &[], &[]),
    (
        "v_cmpx_gt_f32",
        Unit::Valu,
        "rr",
        &[Flag::Cmpx, Flag::WritesExec],
        &[],
        &[126],
    ),
    ("v_cndmask_b32_e64", Unit::Valu, "wrrr", &[], &[], &[]),
    ("v_exp_f32", Unit::Valu, "wr", &[Flag::Trans], &[], &[]),
    ("v_mov_b32", Unit::Valu, "wr", &[], &[], &[]),
    ("v_nop", Unit::Valu, "", &[Flag::Nop], &[], &[]),
    (
        "v_permlane16_b32",
        Unit::Valu,
        "wrrr",
        &[Flag::Permlane],
        &[],
        &[],
    ),
    (
        "v_readfirstlane_b32",
        Unit::Valu,
        "wr",
        &[Flag::Lane],
        &[],
        &[],
    ),
    (
        "v_swmmac_f32_16x16x32_f16",
        Unit::Matrix,
        "urrr",
        &[],
        &[],
        &[],
    ),
    (
        "v_wmma_f32_16x16x16_f16",
        Unit::Matrix,
        "wrrr",
        &[],
        &[],
        &[],
    ),
];

fn op(&(name, unit, roles, flags, reads, writes): &Row) -> Op {
    let slot = |c| Slot {
        role: match c {
            'w' => Role::W,
            'u' => Role::RW,
            _ => Role::R,
        },
        bits: 32,
        takes: Takes::default(),
        num: Num::Int,
    };
    let cells = |cs: &[u32]| cs.iter().map(|&c| c..c + 1).collect();
    Op {
        name: name.into(),
        canon: String::new(),
        unit,
        flags: flags.iter().fold(0, |m, &f| m | 1 << f as u8),
        counter: None,
        slots: roles.chars().map(slot).collect(),
        reads: cells(reads),
        writes: cells(writes),
        bytes: 0,
        passes: 0,
        encodings: Vec::new(),
    }
}

/// The target of that name.
pub fn target(name: &str) -> &'static Target {
    static GFX: OnceLock<Target> = OnceLock::new();
    assert_eq!(name, "gfx1201");
    GFX.get_or_init(|| Target {
        name: "gfx1201",
        wave: 32,
        files: [256, 106, 0],
        lds_max: 65536,
        counters: Vec::new(),
        chip: Chip {
            cus: 1,
            simds: 2,
            lds: 131072,
            vgprs_per_lane: 1536,
            wave_slots: 16,
            vgpr_granule: 24,
            unified: false,
        },
        constant_bus: 2,
        hazards: Hazards::Rdna4,
        ops: GFX1201.iter().map(op).collect(),
        classes: Vec::new(),
    })
}

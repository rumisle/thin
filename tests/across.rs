//! What works across lanes and on the wave itself, and what loads and stores make of their bytes.

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use _core::decode::{self, Decoded};
use _core::emu::program::{Do, Program};
use _core::emu::wave::{Mode, Run, Size, Wave, Work};
use _core::table::target;

/// Runs a kernel in assembly on `wave`, or says why it is unknown.
fn run<const W: usize>(name: &str, wave: &mut Wave<W>, text: &str) -> Result<(), String>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let code = common::program(target(name).expect("a target"), text);
    run_code(name, wave, &code)
}

/// Runs one in machine code.
fn run_words<const W: usize>(name: &str, wave: &mut Wave<W>, code: &[u32]) -> Result<(), String>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let code: Vec<u8> = code.iter().flat_map(|x| x.to_le_bytes()).collect();
    let t = target(name).expect("a target");
    let code = decode::program(t, &code, std::iter::once(0..code.len()));
    run_code(name, wave, &code)
}

fn run_code<const W: usize>(
    name: &str,
    wave: &mut Wave<W>,
    code: &BTreeMap<usize, Decoded>,
) -> Result<(), String>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let t = target(name).expect("a target");
    let mut program = Program::new(t);
    program.add(code, 0, wave.files, true, None);
    let mut work = Work::default();
    for step in &program.steps {
        match step {
            Do::Compute(step) => (step.run)(wave, step, &mut work),
            Do::End => break,
            Do::Unknown(why) => return Err(why.clone()),
            other => panic!("{other:?}"),
        }
    }
    Ok(())
}

/// A wave whose v0 has each lane's number and v1 ten times that.
fn numbered<const W: usize>() -> Wave<W> {
    let mut w = Wave::new([16, 102, 0]);
    for l in 0..W {
        w.vectors[0][l] = l as u32;
        w.vectors[1][l] = 10 * l as u32;
    }
    w
}

#[test]
fn a_lane_reads_another() {
    let mut w = numbered::<32>();
    w.scalars[2] = 0x7654_3210;
    w.scalars[3] = 0xFEDC_BA98;
    w.set_mask(126, !0b10);
    let text = "
        v_readfirstlane_b32 s0, v1
        v_readlane_b32 s1, v1, 33
        v_writelane_b32 v0, s2, 1
        v_permlanex16_b32 v2, v1, s2, s3
        v_permlane16_b32 v3, v1, 1, 0
        v_permlane16_b32 v4, v1, 1, 0 op_sel:[1,0]
        v_mbcnt_lo_u32_b32 v5, 5, 100
        ds_swizzle_b32 v6, v1 offset:0x041e
        ds_swizzle_b32 v7, v1 offset:0x801b";
    run("gfx1201", &mut w, text).expect("known");
    assert_eq!((w.scalars[0], w.scalars[1]), (0, 10));
    assert_eq!(w.vectors[0][1], 0x7654_3210);
    assert_eq!((w.vectors[2][0], w.vectors[2][18]), (160, 20));
    // Lane 1 is off: read all the same, or what reads it stays.
    assert_eq!((w.vectors[3][0], w.vectors[4][0]), (0, 10));
    assert_eq!(&w.vectors[5][..5], [100, 0, 101, 102, 102]);
    assert_eq!(&w.vectors[6][..4], [0, 0, 30, 30]);
    assert_eq!(&w.vectors[7][4..8], [70, 60, 50, 40]);
}

#[test]
fn halves_of_a_wave_change_places() {
    let mut w = numbered::<64>();
    run("gfx950", &mut w, "v_permlane32_swap_b32 v0, v1").expect("known");
    assert_eq!((w.vectors[0][3], w.vectors[0][35]), (3, 30));
    assert_eq!((w.vectors[1][3], w.vectors[1][35]), (35, 350));
}

#[test]
fn registers_by_number() {
    let mut w = numbered::<32>();
    w.scalars[7] = 70;
    // (What only other compilers write is given as they encode it.)
    let words = [
        0xBEFD_0085, // s_mov_b32 m0, 5
        0xBE80_4002, // s_movrels_b32 s0, s2
        0x7E00_8501, // v_movreld_b32 v0, v1
        0xBEFD_00FF, // s_mov_b32 m0, 1000
        1000,
        0x7E04_8701, // v_movrels_b32 v2, v1
        0xBFB0_0000, // s_endpgm
    ];
    run_words("gfx1201", &mut w, &words).expect("known");
    assert_eq!(
        (w.scalars[0], w.vectors[5][3], w.vectors[2][3]),
        (70, 30, 3)
    );
    let mut w = numbered::<64>();
    let words = [
        0xBE82_0081, // s_mov_b32 s2, 1
        0xBF11_0102, // s_set_gpr_idx_on s2, gpr_idx(SRC0)
        0x7E04_0300, // v_mov_b32 v2, v0
        0xBF9D_0008, // s_set_gpr_idx_mode gpr_idx(DST)
        0x7E06_0300, // v_mov_b32 v3, v0
        0xBF9C_0000, // s_set_gpr_idx_off
        0x7E0A_0300, // v_mov_b32 v5, v0
        0xBE82_008F, // s_mov_b32 s2, 15
        0xBF11_0102, // s_set_gpr_idx_on s2, gpr_idx(SRC0)
        0x7E0C_0301, // v_mov_b32 v6, v1, past the last
        0xBF81_0000, // s_endpgm
    ];
    run_words("gfx942", &mut w, &words).expect("known");
    assert_eq!([2, 4, 5, 6].map(|r| w.vectors[r][3]), [30, 3, 3, 3]);
}

#[test]
fn mode_and_clocks() {
    let mut w = numbered::<32>();
    let words = [
        0xBF91_0003, // s_round_mode 3
        0xB980_05C1, // s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 23, 1), 1
        1,
        0xB880_3801, // s_getreg_b32 s0, hwreg(HW_REG_WAVE_MODE, 0, 8)
        0xBE82_4D83, // s_sendmsg_rtn_b64 s[2:3], sendmsg(MSG_RTN_GET_REALTIME)
        0xB884_F81D, // s_getreg_b32 s4, hwreg(HW_REG_SHADER_CYCLES_LO)
        0xB885_F81D, // s_getreg_b32 s5, hwreg(HW_REG_SHADER_CYCLES_LO)
        0xBFB0_0000, // s_endpgm
    ];
    run_words("gfx1201", &mut w, &words).expect("known");
    assert_eq!((w.scalars[0], w.mode.0 & !Mode::NANS), (0xF3, 0x80_00F3));
    assert!(w.scalars[5] > w.scalars[4]);
    // s_getreg_b32 s0, hwreg(HW_REG_WAVE_STATUS)
    let refused = run_words("gfx1201", &mut w, &[0xB880_F802]);
    let why = "what 0xf802 stands for in it";
    assert_eq!(refused, Err(why.into()));
}

#[test]
fn numbers_in_six_bits() {
    let mut w = Wave::<64>::new([48, 102, 0]);
    let ones = |n: usize| (n as f32 / 8.0).to_bits();
    for (n, row) in w.vectors[..32].iter_mut().enumerate() {
        *row = [ones(n % 16); 64];
    }
    w.set_mask(126, 1);
    let text = "
        v_cvt_scalef32_2xpk16_fp6_f32 v[32:37], v[0:15], v[16:31], 1.0
        v_cvt_scalef32_pk32_f32_fp6 v[0:31], v[32:37], 2.0";
    run("gfx950", &mut w, text).expect("known");
    let back: Vec<f32> = (0..32).map(|n| f32::from_bits(w.vectors[n][0])).collect();
    // Two operands taken in turns.
    let want: Vec<f32> = (0..32).map(|n| (n / 2) as f32 / 4.0).collect();
    assert_eq!(back, want);
    assert_eq!(w.vectors[32][1], 0);
}

/// What `text` leaves of `y`, a dword a lane. `x` begins with bytes from 0x81 up; v1 is each lane's
/// address in both, and v2 is all ones.
fn made(name: &str, lanes: u32, text: &str) -> Vec<u32> {
    let bytes = |n: u32| u32::from_le_bytes([0, 1, 2, 3].map(|k| (0x81 + 4 * n + k) as u8));
    let x: Vec<AtomicU32> = (0..256).map(|n| AtomicU32::new(bytes(n))).collect();
    let y: Vec<AtomicU32> = (0..lanes).map(|_| AtomicU32::new(0)).collect();
    let text = format!(
        "
        s_load_b64 s[2:3], s[0:1], 0x0
        s_load_b64 s[4:5], s[0:1], 0x8
        s_wait_kmcnt 0
        v_lshlrev_b32 v1, 2, v0
        v_mov_b32 v2, -1
        {text}
        global_store_b32 v1, v2, s[4:5]"
    );
    let t = target(name).expect("a target");
    let outcome = common::emulate(t, &text, &[&x, &y], [1, lanes], None);
    assert!(outcome.stopped.is_empty(), "{:?}", outcome.stopped);
    y.iter().map(|x| x.load(Relaxed)).collect()
}

#[test]
fn parts_of_a_dword() {
    let loaded = |op: &str| {
        let text = format!("{op} v2, v1, s[2:3]\n s_wait_loadcnt 0");
        made("gfx1201", 32, &text)[1]
    };
    let ops = [
        ("global_load_u8", 0x85),
        ("global_load_i8", 0xFFFF_FF85),
        ("global_load_u16", 0x8685),
        ("global_load_i16", 0xFFFF_8685),
        ("global_load_d16_u8", 0xFFFF_0085),
        ("global_load_d16_i8", 0xFFFF_FF85),
        ("global_load_d16_b16", 0xFFFF_8685),
        ("global_load_d16_hi_u8", 0x0085_FFFF),
        ("global_load_d16_hi_i8", 0xFF85_FFFF),
        ("global_load_d16_hi_b16", 0x8685_FFFF),
    ];
    assert_eq!(ops.map(|x| (x.0, loaded(x.0))), ops);
}

#[test]
fn two_places_of_lds() {
    let text = "
        v_lshlrev_b32 v3, 3, v0
        ds_store_2addr_b32 v3, v0, v1 offset1:1
        ds_load_2addr_b32 v[4:5], v3 offset0:1
        s_wait_dscnt 0
        v_lshl_or_b32 v2, v5, 16, v4";
    let got = made("gfx1201", 32, text);
    assert_eq!(got[3], 3 << 16 | 12);
}

#[test]
fn rows_become_columns() {
    // Eight lanes load eight halves each, one after another.
    let text = "
        v_lshlrev_b32 v3, 4, v0
        global_load_tr_b128 v[4:7], v3, s[2:3]
        s_wait_loadcnt 0
        v_mov_b32 v2, v5";
    let half = |lane: u32, n: u32| {
        let at = 0x81 + 16 * lane + 2 * n;
        (at & 0xFF) | ((at + 1) & 0xFF) << 8
    };
    // The second dword has the elements of lanes 2 and 3.
    let want: Vec<u32> = (0..8).map(|l| half(2, l) | half(3, l) << 16).collect();
    assert_eq!(made("gfx1201", 32, text)[..8], want);
}

#[test]
fn lanes_without_a_partner_get_zero_if_asked() {
    let mut w = numbered::<64>();
    w.set_mask(126, 0xFFFF);
    let text = "v_permlane16_swap_b32 v0, v1 bound_ctrl:1";
    run("gfx950", &mut w, text).expect("known");
    assert_eq!(w.vectors[1][..16], [0; 16]);
}

#[test]
fn parts_of_a_dword_into_scalars() {
    let ops = [
        ("s_load_u8", 0x86),
        ("s_load_i8", 0xFFFF_FF86),
        ("s_load_u16", 0x8887),
        ("s_load_i16", 0xFFFF_8887),
    ];
    let loaded = |(op, _): (&str, u32)| {
        let at = if op.ends_with('8') { 5 } else { 6 };
        let text = format!("{op} s6, s[2:3], {at}\n s_wait_kmcnt 0\n v_mov_b32 v2, s6");
        made("gfx1201", 32, &text)[0]
    };
    assert_eq!(ops.map(|x| (x.0, loaded(x))), ops);
}

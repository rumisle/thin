//! A wave's registers and the functions that run on them.

mod common;

use _core::emu::memory::Memory;
use _core::emu::program::Program;
use _core::emu::run::Machine;
use _core::emu::semantics::{find, Sem};
use _core::emu::wave::{step, Mode, Run, Size, Step, Wave, Work};
use _core::emu::Fault;
use _core::table::target;

/// Runs a kernel in assembly on `wave`.
fn run<const W: usize>(name: &str, wave: &mut Wave<W>, text: &str) -> Result<(), Fault>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let code = common::code(target(name).expect("a target"), text);
    run_code(name, wave, &code)
}

/// Runs one in machine code.
fn run_words<const W: usize>(name: &str, wave: &mut Wave<W>, code: &[u32]) -> Result<(), Fault>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let code: Vec<u8> = code.iter().flat_map(|x| x.to_le_bytes()).collect();
    run_code(name, wave, &code)
}

fn run_code<const W: usize>(name: &str, wave: &mut Wave<W>, code: &[u8]) -> Result<(), Fault>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let t = target(name).expect("a target");
    let program = Program::new(t, code, 0, [wave.vectors.len() - 1, 0]);
    let memory = Memory::default();
    let mut machine = Machine::new(&program, &memory);
    machine.run(wave, 0).map_err(|(_, fault)| fault)
}

#[test]
fn lanes_that_are_on_are_written() {
    let mut w = Wave::<32>::new(8);
    w.scalars[3] = 40;
    let text = "
        v_mov_b32 v1, 7
        v_add_nc_u32 v1, s3, v1
        v_mov_b32 v2, -1
        v_mov_b32 v3, 0x12345678";
    run("gfx1201", &mut w, text).expect("known");
    assert_eq!(
        (w.vectors[1], w.vectors[2], w.vectors[3]),
        ([47; 32], [!0; 32], [0x12345678; 32])
    );
    w.set_mask(126, 0b101);
    run("gfx1201", &mut w, "v_add_nc_u32 v1, v1, v1").expect("known");
    assert_eq!(&w.vectors[1][..4], [94, 47, 94, 47]);
}

#[test]
fn a_wave_of_64_lanes_has_two_words_of_mask() {
    let mut w = Wave::<64>::new(8);
    (0..64).for_each(|l| w.vectors[0][l] = (l as f32).to_bits());
    w.set_mask(126, !1);
    let text = "v_cmp_lt_f32_e64 s[4:5], v0, 4.0\n v_add_f32 v1, -|v0|, 1.0";
    run("gfx942", &mut w, text).expect("known");
    // The lane that is off gives 0.
    assert_eq!(w.mask(4), (1 << 4) - 2);
    assert_eq!((w.vectors[1][0], w.vectors[1][63]), (0, (-62f32).to_bits()));
}

#[test]
fn a_carry_goes_in_and_out_as_a_mask() {
    let mut w = Wave::<32>::new(8);
    w.vectors[0] = std::array::from_fn(|l| u32::MAX - l as u32);
    w.scalars[106] = 0b110;
    run("gfx1201", &mut w, "v_add_co_ci_u32 v1, s7, v0, 1, vcc_lo").expect("known");
    assert_eq!(&w.vectors[1][..3], [0, 0, u32::MAX]);
    assert_eq!(w.scalars[7], 0b11);
}

#[test]
fn a_double_takes_two_rows() {
    let mut w = Wave::<64>::new(8);
    let half = 0.5f64.to_bits();
    (w.vectors[2], w.vectors[3]) = ([half as u32; 64], [(half >> 32) as u32; 64]);
    run("gfx942", &mut w, "v_fma_f64 v[0:1], v[2:3], -v[2:3], 1.0").expect("known");
    assert_eq!(f64::from_bits(u64::from(w.vectors[1][9]) << 32), 0.75);
}

#[test]
fn a_scalar_sum_sets_scc() {
    let mut w = Wave::<32>::new(0);
    w.scalars[1] = u32::MAX;
    run("gfx1201", &mut w, "s_add_co_u32 s0, s1, 2").expect("known");
    assert_eq!((w.scalars[0], w.scalars[253]), (1, 1));
}

#[test]
fn a_float_is_scaled_and_clamped_last() {
    let mut w = Wave::<64>::new(4);
    let mut one = |text| {
        run("gfx942", &mut w, text).expect("known");
        f32::from_bits(w.vectors[0][3])
    };
    assert_eq!(one("v_add_f32_e64 v0, 1.0, 2.0 omod:mul:4"), 12.0);
    assert_eq!(one("v_add_f32_e64 v0, 1.0, 2.0 clamp:1"), 1.0);
    assert_eq!(one("v_add_f32_e64 v0, 1.0, -2.0 clamp:1"), 0.0);
}

#[test]
fn what_is_not_known_is_refused_where_it_is_reached() {
    let mut w = Wave::<32>::new(4);
    let mut why = |text| run("gfx1201", &mut w, text);
    let unknown = |why: &str| Err(Fault::Unknown(why.into()));
    assert_eq!(
        why("v_sin_f32 v0, v1"),
        unknown("no row in `tables/semantics.rs`")
    );
    assert_eq!(
        why("v_mad_u32_u24 v0, v1, v2, v3 clamp"),
        unknown("its field `clamp`")
    );
    assert_eq!(
        why("s_branch .L\n v_sin_f32 v0, v1\n .L:\n s_mov_b32 s0, 1"),
        Ok(())
    );
}

#[test]
fn another_mode_reaches_the_ones_that_take_it() {
    let t = target("gfx1201").expect("a target");
    let sem = _core::lanes!(|m, a: f32, b: f32| if m.is_default() { a + b } else { 0.0 });
    let d = _core::decode::decode(t, &common::code(t, "v_add_f32 v0, 1.0, 1.0"), 0);
    let i = &d.expect("an instruction").insts[0];
    let add: Step<32> = step(t, i, &sem, 256).expect("known");
    let (mut w, mut work) = (Wave::new(1), Work::default());
    assert_eq!(add.compute.modes, 0);
    (add.run)(&mut w, &add, &mut work);
    assert_eq!(w.vectors[0][5], 2f32.to_bits());
    w.mode = Mode(0);
    (add.run)(&mut w, &add, &mut work);
    assert_eq!(w.vectors[0][5], 0);
    // Without it a float op is for the default alone, one on integers for any.
    let any = |name| match find(
        "gfx1201",
        t.ops.iter().find(|o| o.base == name).expect("an op"),
    ) {
        Some(row) => matches!(row.sem, Sem::Compute(f) if f.modes == 0),
        None => panic!("no row for {name}"),
    };
    assert_eq!(
        ["v_fract_f32", "v_add_nc_u32", "v_add_f32"].map(any),
        [false, true, true]
    );
}

/// A wave whose v0 has each lane's number and v1 ten times that.
fn numbered<const W: usize>() -> Wave<W> {
    let mut w = Wave::new(16);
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
        0xBF81_0000, // s_endpgm
    ];
    run_words("gfx942", &mut w, &words).expect("known");
    assert_eq!([2, 4, 5].map(|r| w.vectors[r][3]), [30, 3, 3]);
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
    assert_eq!((w.scalars[0], w.mode.0), (0xF3, 0x80_00F3));
    assert!(w.scalars[5] > w.scalars[4]);
    // s_getreg_b32 s0, hwreg(HW_REG_WAVE_STATUS)
    let refused = run_words("gfx1201", &mut w, &[0xB880_F802]);
    let why = "what 0xf802 stands for in it";
    assert_eq!(refused, Err(Fault::Unknown(why.into())));
}

#[test]
fn numbers_in_six_bits() {
    let mut w = Wave::<64>::new(48);
    let ones = |n: usize| (n as f32 / 8.0).to_bits();
    for n in 0..32 {
        w.vectors[n] = [ones(n % 16); 64];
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

//! A wave's registers and the functions that run on them.

mod common;

use _core::emu::semantics::{find, Sem};
use _core::emu::wave::{step, Mode, Run, Size, Step, Wave, Work};
use _core::emu::Fault;
use _core::table::target;
use common::run;

#[test]
fn lanes_that_are_on_are_written() {
    let mut w = Wave::<32>::new([8, 102, 0]);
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
    let mut w = Wave::<64>::new([8, 102, 0]);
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
    let mut w = Wave::<32>::new([8, 102, 0]);
    w.vectors[0] = std::array::from_fn(|l| u32::MAX - l as u32);
    w.scalars[106] = 0b110;
    run("gfx1201", &mut w, "v_add_co_ci_u32 v1, s7, v0, 1, vcc_lo").expect("known");
    assert_eq!(&w.vectors[1][..3], [0, 0, u32::MAX]);
    assert_eq!(w.scalars[7], 0b11);
}

#[test]
fn a_double_takes_two_rows() {
    let mut w = Wave::<64>::new([8, 102, 0]);
    let half = 0.5f64.to_bits();
    (w.vectors[2], w.vectors[3]) = ([half as u32; 64], [(half >> 32) as u32; 64]);
    run("gfx942", &mut w, "v_fma_f64 v[0:1], v[2:3], -v[2:3], 1.0").expect("known");
    assert_eq!(f64::from_bits(u64::from(w.vectors[1][9]) << 32), 0.75);
}

#[test]
fn a_scalar_sum_sets_scc() {
    let mut w = Wave::<32>::new([0, 102, 0]);
    w.scalars[1] = u32::MAX;
    run("gfx1201", &mut w, "s_add_co_u32 s0, s1, 2").expect("known");
    assert_eq!((w.scalars[0], w.scalars[253]), (1, 1));
}

#[test]
fn a_float_is_clamped_last() {
    let mut w = Wave::<64>::new([4, 102, 0]);
    let mut one = |text| {
        run("gfx942", &mut w, text).expect("known");
        f32::from_bits(w.vectors[0][3])
    };
    assert_eq!(one("v_add_f32_e64 v0, 1.0, 2.0 clamp:1"), 1.0);
    assert_eq!(one("v_add_f32_e64 v0, 1.0, -2.0 clamp:1"), 0.0);
}

/// `omod` works on gfx1201, on CDNA only where subnormals are flushed and it is not IEEE mode.
#[test]
fn a_result_is_scaled() {
    fn doubled<const W: usize>(name: &str, mode: u32) -> f32
    where
        Wave<W>: Size<Run = Run<W>>,
    {
        let mut w = Wave::<W>::new([4, 102, 0]);
        w.vectors[0] = [3f32.to_bits(); W];
        w.mode = Mode(mode);
        run(name, &mut w, "v_mul_f32_e64 v1, v0, 1.0 omod:1").expect("known");
        f32::from_bits(w.vectors[1][0])
    }
    assert_eq!(doubled::<32>("gfx1201", Mode::DEFAULT.0), 6.0);
    let of = |mode| doubled::<64>("gfx942", mode);
    let modes = [0, Mode::CLAMPS, 0x10, 0x20, Mode::SIGNALS];
    assert_eq!(modes.map(of), [6.0, 6.0, 6.0, 3.0, 3.0]);
}

#[test]
fn what_is_not_known_is_refused_where_it_is_reached() {
    let t = target("gfx1201").expect("a target");
    let why = |text| {
        let outcome = common::emulate(t, text, &[], [1, 32], None);
        outcome.stopped.into_iter().next().map(|s| s.why)
    };
    let unknown = |why: &str| Some(Fault::Unknown(why.into()));
    let row = "it has no row in `tables/semantics/`";
    assert_eq!(why("v_sin_f32 v0, v1"), unknown(row));
    let clamp = "its field `clamp` is not modelled";
    assert_eq!(why("v_mad_u32_u24 v0, v1, v2, v3 clamp"), unknown(clamp));
    assert_eq!(
        why("s_branch .L\n v_sin_f32 v0, v1\n .L:\n s_mov_b32 s0, 1"),
        None
    );
}

#[test]
fn another_mode_reaches_the_ones_that_take_it() {
    let t = target("gfx1201").expect("a target");
    let sem = ops::lanes!(|m, a: f32, b: f32| if m.is_default() { a + b } else { 0.0 });
    let i = &common::program(t, "v_add_f32 v0, 1.0, 1.0")[&0].insts[0];
    let add: Step<32> = step(t, i, &sem, 256).expect("known");
    let (mut w, mut work) = (Wave::new([1, 102, 0]), Work::default());
    assert_eq!(add.compute.modes, 0);
    (add.run)(&mut w, &add, &mut work);
    assert_eq!(w.vectors[0][5], 2f32.to_bits());
    w.mode = Mode(0);
    (add.run)(&mut w, &add, &mut work);
    assert_eq!(w.vectors[0][5], 0);
    // Without it a float op is for the default alone, one on integers for any.
    assert_ne!(ops::lanes!(|a: f32| -a).modes, 0);
    assert_eq!(ops::lanes!(|a: u32| !a).modes, 0);
}

#[test]
fn a_row_can_refuse_what_its_fields_say() {
    let t = target("gfx950").expect("a target");
    let code = common::program(
        t,
        "v_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3] cbsz:3",
    );
    let sem = ops::wave!(nothing).fields(&[ops::FieldName::Cbsz]);
    let sem = sem.refuses(|f| f[0] > 2, "its `cbsz` is reserved");
    let one = step::<64>(t, &code[&0].insts[0], &sem, 256);
    assert_eq!(one.unwrap_err(), "its `cbsz` is reserved");
}

fn nothing<const W: usize>(_: &mut Wave<W>, _: &Step<W>, _: &mut Work<W>) {}

#[test]
fn a_whole_operand_has_no_halves_to_negate() {
    let t = target("gfx1201").expect("a target");
    let code = common::program(t, "v_dot2_f32_f16 v0, v1, v2, v3 neg_lo:[0,0,1]");
    let row = find("gfx1201", code[&0].insts[0].op).expect("a row");
    let Sem::Compute(f) = &row.sem else {
        panic!("{:?}", row.sem)
    };
    let one = step::<32>(t, &code[&0].insts[0], f, 256);
    assert!(one.unwrap_err().contains("source 2, which has no halves"));
}

/// Measured for f16 on gfx1201: an inline float is in the low half alone.
#[test]
fn constants_of_pairs() {
    let mut w = Wave::<64>::new([8, 102, 0]);
    (w.vectors[4], w.vectors[5]) = ([0x3F80_0000; 64], [0x3F80_0000; 64]);
    let text = "
        v_pk_add_f16 v0, 0.5, v1
        v_pk_add_u16 v3, -16, v1
        v_pk_mul_f32 v[6:7], -4.0, v[4:5]";
    run("gfx950", &mut w, text).expect("known");
    let first = [0, 3, 6, 7].map(|n: usize| w.vectors[n][0]);
    assert_eq!(first, [0x3800, 0xFFFF_FFF0, 0xC080_0000, 0]);
}

#[test]
fn a_sign_of_an_integer_is_refused() {
    let mut w = Wave::<32>::new([8, 102, 0]);
    let found = run("gfx1201", &mut w, "v_pk_add_u16 v0, v1, v2 neg_lo:[1,0]");
    assert!(found.expect_err("refused").contains("a sign"));
}

#[test]
fn a_mixed_fma_reads_what_op_sel_hi_says() {
    let mut w = Wave::<32>::new([8, 102, 0]);
    // 2.0 as an f32, 3.0 as an f16 in the high half, and 0.5 in the low.
    (w.vectors[1], w.vectors[2]) = ([0x4000_0000; 32], [0x4200_0000; 32]);
    (w.vectors[3], w.vectors[4]) = ([0x3800; 32], [0x1234_5678; 32]);
    let text = "v_fma_mixhi_f16 v4, v1, v2, v3 op_sel:[0,1,0] op_sel_hi:[0,1,1]";
    run("gfx1201", &mut w, text).expect("known");
    assert_eq!(w.vectors[4][0], 0x4680_5678);
}

#[test]
fn registers_that_nobody_models_are_refused() {
    let mut w = Wave::<32>::new([8, 102, 0]);
    let text = "s_mov_b64 s[0:1], src_private_base";
    run("gfx1201", &mut w, text).expect("known");
    assert_eq!(w.scalars[..2], [0, 2 << 16]);
    let found = run("gfx1201", &mut w, "s_mov_b32 s0, execz");
    assert!(found.expect_err("refused").contains("`execz`"));
}

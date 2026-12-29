//! A wave's registers and the functions that run on them.

mod common;

use _core::emu::semantics::find;
use _core::emu::wave::{step, Mode, Run, Size, Step, Wave, Work};
use _core::table::target;

/// The steps of a kernel in assembly.
fn steps<const W: usize>(name: &str, text: &str) -> Vec<Step<W>>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let f = common::read(target(name).expect("a target"), text.trim());
    let step = |(_, i)| {
        let i: &_core::ir::Inst = i;
        let row = find(name, i.op.name).unwrap_or_else(|| panic!("no {}", i.op.name));
        step(&f, i, &row.sem, 256)
    };
    f.insts().map(step).collect()
}

fn run<const W: usize>(wave: &mut Wave<W>, steps: &[Step<W>]) {
    let mut work = Work::default();
    steps.iter().for_each(|s| (s.run)(wave, s, &mut work));
}

#[test]
fn lanes_that_are_on_are_written() {
    let mut w = Wave::<32>::new(8);
    w.scalars[3] = 40;
    let start = steps(
        "gfx1201",
        "
        v_mov_b32 v1, 7
        v_add_nc_u32 v1, s3, v1
        v_mov_b32 v2, -1
        v_mov_b32 v3, 0x12345678",
    );
    run(&mut w, &start);
    assert_eq!(
        (w.vectors[1], w.vectors[2], w.vectors[3]),
        ([47; 32], [!0; 32], [0x12345678; 32])
    );
    w.set_mask(126, 0b101);
    run(&mut w, &steps("gfx1201", "v_add_nc_u32 v1, v1, v1"));
    assert_eq!(&w.vectors[1][..4], [94, 47, 94, 47]);
}

#[test]
fn a_wave_of_64_lanes_has_two_words_of_mask() {
    let mut w = Wave::<64>::new(8);
    (0..64).for_each(|l| w.vectors[0][l] = (l as f32).to_bits());
    w.set_mask(126, !1);
    run(
        &mut w,
        &steps(
            "gfx942",
            "v_cmp_lt_f32_e64 s[4:5], v0, 35.0\n v_add_f32 v1, -|v0|, 1.0",
        ),
    );
    // The lane that is off gives 0.
    assert_eq!(w.mask(4), (1 << 35) - 2);
    assert_eq!((w.vectors[1][0], w.vectors[1][63]), (0, (-62f32).to_bits()));
}

#[test]
fn a_carry_goes_in_and_out_as_a_mask() {
    let mut w = Wave::<32>::new(8);
    w.vectors[0] = std::array::from_fn(|l| u32::MAX - l as u32);
    w.scalars[106] = 0b110;
    run(
        &mut w,
        &steps("gfx1201", "v_add_co_ci_u32 v1, s7, v0, 1, vcc_lo"),
    );
    assert_eq!(&w.vectors[1][..3], [0, 0, u32::MAX]);
    assert_eq!(w.scalars[7], 0b11);
}

#[test]
fn a_double_takes_two_rows() {
    let mut w = Wave::<64>::new(8);
    let half = 0.5f64.to_bits();
    (w.vectors[2], w.vectors[3]) = ([half as u32; 64], [(half >> 32) as u32; 64]);
    run(
        &mut w,
        &steps("gfx942", "v_fma_f64 v[0:1], v[2:3], -v[2:3], 1.0"),
    );
    assert_eq!(f64::from_bits(u64::from(w.vectors[1][9]) << 32), 0.75);
}

#[test]
fn a_scalar_sum_sets_scc() {
    let mut w = Wave::<32>::new(0);
    w.scalars[1] = u32::MAX;
    run(&mut w, &steps("gfx1201", "s_add_co_u32 s0, s1, 2"));
    assert_eq!((w.scalars[0], w.scalars[253]), (1, 1));
}

#[test]
fn another_mode_reaches_the_ones_that_take_it() {
    let sem = _core::lanes!(|m, a: f32, b: f32| if m == Mode::DEFAULT { a + b } else { 0.0 });
    let f = common::read(
        target("gfx1201").expect("a target"),
        "v_add_f32 v0, 1.0, 1.0",
    );
    let add: Step<32> = step(&f, f.inst(0).expect("an instruction"), &sem, 256);
    assert!(add.any_mode);
    let mut w = Wave::new(1);
    run(&mut w, std::slice::from_ref(&add));
    assert_eq!(w.vectors[0][5], 2f32.to_bits());
    w.mode = Mode(0);
    run(&mut w, &[add]);
    assert_eq!(w.vectors[0][5], 0);
    // Without it a float op is for the default alone, one on integers for any.
    let any = |name| find("gfx1201", name).expect("a row").sem.any_mode;
    assert_eq!(
        (any("v_add_f32"), any("v_add_nc_u32"), any("v_cmp_lt_f32")),
        (false, true, false)
    );
}

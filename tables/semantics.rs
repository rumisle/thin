//! What each instruction computes, and how we know it.

use super::{does, row, Cache, Known::*, Row, Sem};
use crate::emu::wave::{Step, Wave, Work};

const GFX1201: &[&str] = &["gfx1201"];
const CDNA: &[&str] = &["gfx942", "gfx950"];
const ALL: &[&str] = &["gfx1201", "gfx942", "gfx950"];

pub static ROWS: &[Row] = &[
    does("s.load.b32", ALL, Sem::Copy, Manual),
    does("s.load.b64", ALL, Sem::Copy, Manual),
    does("s.load.b128", ALL, Sem::Copy, Manual),
    does("global.inv", ALL, Sem::Cache(Cache { back: false, vector: true, scalar: false }), Manual),
    does("global.wb", ALL, Sem::Cache(Cache { back: true, vector: false, scalar: false }), Manual),
    does("global.wbinv", ALL, Sem::Cache(Cache { back: true, vector: true, scalar: false }), Manual),
    does("s.dcache.inv", ALL, Sem::Cache(Cache { back: false, vector: false, scalar: true }), Manual),
    does("s_barrier_signal", ALL, Sem::Barrier([true, false]), Manual),
    does("s_barrier_wait", ALL, Sem::Barrier([false, true]), Manual),
    does("s_barrier", ALL, Sem::Barrier([true, true]), Manual),
    does("s_cbranch_scc0", ALL, Sem::Go(|scc| scc & 1 == 0), Manual),
    does("s_cbranch_scc1", ALL, Sem::Go(|scc| scc & 1 == 1), Manual),
    does("ds.load.b32", ALL, Sem::Copy, Manual),
    does("ds.store.b32", ALL, Sem::Copy, Manual),
    does("global.atomic.add.u32", ALL, Sem::Atomic(|old, x| [old[0].wrapping_add(x[0]), 0]), Manual),
    does("global.store.b16", ALL, Sem::Copy, Manual),
    does("global.store.b8", ALL, Sem::Copy, Manual),
    does("global.load.b32", ALL, Sem::Copy, Manual),
    does("global.store.b32", ALL, Sem::Copy, Manual),
    row("v_xor_b32", ALL, lanes!(|a: u32, b: u32| a ^ b), Manual),
    row("v_and_b32", ALL, lanes!(|a: u32, b: u32| a & b), Manual),
    row("v_readfirstlane_b32", ALL, wave!(first_lane), Manual),
    row("s_lshr_b32", ALL, scalar!(|a: u32, by: u32| (a >> (by & 31), a >> (by & 31) != 0)), Manual),
    row("s_cmp_eq_u32", ALL, scalar!(|a: u32, b: u32| a == b), Manual),
    row("s_mov_b32", ALL, scalar!(|a: u32| a), Manual),
    row("v_lshl_add_u32", ALL, lanes!(|a: u32, by: u32, b: u32| (a << (by & 31)).wrapping_add(b)), Manual),
    row("v_lshlrev_b32", ALL, lanes!(|by: u32, a: u32| a << (by & 31)), Manual),
    row("v_cmp_gt_u32", ALL, lanes!(|a: u32, b: u32| a > b), Manual),
    row("s_add_co_u32", GFX1201, scalar!(|a: u32, b: u32| a.overflowing_add(b)), Manual),
    row("s_add_u32", CDNA, scalar!(|a: u32, b: u32| a.overflowing_add(b)), Manual),
    row("v_mov_b32", ALL, lanes!(|a: u32| a), Manual),
    row("v_add_nc_u32", GFX1201, lanes!(|a: u32, b: u32| a.wrapping_add(b)), Manual),
    row("v_add_u32", CDNA, lanes!(|a: u32, b: u32| a.wrapping_add(b)), Manual),
    row("v_add_f32", ALL, lanes!(|a: f32, b: f32| a + b), Manual),
    row("v_add_co_ci_u32", GFX1201, lanes!(|a: u32, b: u32, c: bool| {
        let (sum, over) = a.overflowing_add(b);
        let (sum, again) = sum.overflowing_add(c.into());
        (sum, over | again)
    }), Manual),
    row("v_cmp_lt_f32", ALL, lanes!(|a: f32, b: f32| a < b), Manual),
    row("v_fma_f64", ALL, lanes!(|a: f64, b: f64, c: f64| a.mul_add(b, c)), Manual),
];

/// The value of the first lane that is on, or of lane 0.
fn first_lane<const W: usize>(w: &mut Wave<W>, s: &Step<W>, k: &mut Work<W>) {
    let l = w.exec().trailing_zeros() as usize % W;
    let x = s.from[0].rows::<u32, W>(w, &mut k.from[0])[0][l];
    s.to[0].scalar(&mut w.scalars, x);
}

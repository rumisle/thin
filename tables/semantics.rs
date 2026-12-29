//! What each instruction computes, and how we know it.

use super::{does, row, Known::*, Row, Sem};

const GFX1201: &[&str] = &["gfx1201"];
const CDNA: &[&str] = &["gfx942", "gfx950"];
const ALL: &[&str] = &["gfx1201", "gfx942", "gfx950"];

pub static ROWS: &[Row] = &[
    does("s.load.b32", ALL, Sem::Copy, Manual),
    does("s.load.b64", ALL, Sem::Copy, Manual),
    does("s.load.b128", ALL, Sem::Copy, Manual),
    does("global.load.b32", ALL, Sem::Copy, Manual),
    does("global.store.b32", ALL, Sem::Copy, Manual),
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

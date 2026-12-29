//! What each instruction computes, and how we know it.

use super::{row, Known::*, Row};

const GFX1201: &[&str] = &["gfx1201"];
const CDNA: &[&str] = &["gfx942", "gfx950"];
const ALL: &[&str] = &["gfx1201", "gfx942", "gfx950"];

pub static ROWS: &[Row] = &[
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

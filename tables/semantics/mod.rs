//! What each instruction computes, and how we know it.
//!
//! A row is the names of instructions and a function:
//!
//! ```text
//! op!("v_lshl_or_b32" => |a: u32, by: u32, b: u32| a << (by % 32) | b),
//! op!("v_max_f32" f32, "v_max_f16" F16 => |m, a: T, b: T| max(m, Signals, a, b); on(CDNA).copied("gfx942")),
//! ```
//!
//! **Names.** Several share a function where only its type differs, which is `T` in it. One string may
//! hold the names that RDNA 4 and CDNA have for the same. An encoding is no instruction: `_e64`, `_dpp`
//! and the like have no names here.
//!
//! **The function.** It takes the operands in their order, then what the instruction reads unwritten
//! (VCC, SCC, M0), then the fields it asks for; it gives what the instruction writes, in the same order.
//! `bool` is SCC or a lane's bit of a mask, `[u16; 2]` the halves of a register. `|m, ..|` takes MODE
//! too; a function of floats without it is for the default MODE, unless the row says more. One of
//! `s_..` runs once, on scalars, any other in each lane. What needs all lanes is a function of
//! `ops/src/across.rs`: `across transpose(..)`. What reaches memory or goes elsewhere is a [`Sem`].
//!
//! **After the `;`** is what else there is to know, each a function of [`Row`] or [`Compute`]: `on(..)`
//! the targets, if not all; `fields(..)` the fields it asks for; `any_mode()`, `guessing(..)` and so on.
//!
//! **How we know.** AMD's guides say it, unless the row says that it is as another chip does it
//! (`copied`), or that nobody says (`assumed`). A name in `measured.rs` was compared with that chip.
//!
//! **What no row says** is the same for every instruction: signs, `op_sel` and `clamp`, the forms DPP and
//! SDWA, that lanes which are off write nothing, and that CDNA clears the half of a register that a 16-bit
//! result does not fill. `omod` scales on gfx1201, and makes +0 of a subnormal result and of -0. On CDNA it
//! does nothing while MODE keeps subnormals or is in IEEE mode, as it is in nearly all compute kernels.

use crate::sem::convert::{self, byte, down, down_with_noise, floor, next_noise, part, to, toward_zero, up, with_noise, ONE};
use crate::sem::divide::{fixup, fixup_half, fmas, scale};
use crate::sem::float::{add, fma, fma_half, fract, frexp, is_class, ldexp, max, med3, min, mul, mul_zero_wins, neg, read, settle, whole, write, Bf16, Float, F16, NanRule::*};
use crate::sem::format::{Format, E2M1, E2M3, E3M2, E4M3, E4M3_FNUZ, E5M2, E5M2_FNUZ};
use crate::sem::int::{add_with, below, by_table, clipped, distance, distances, doubled, field, leading, leading_signs, low24, means, nonzero, pair, permuted, quads, shift_add, signed_field, sub_with, trailing, two, zip, zip3};
use crate::sem::trans::{exp2, half, log2, log2_legacy, rcp, rough, rsq, sqrt};
use crate::across::{self, Into6};
use crate::field::FieldName as F;
use crate::wave::{Exec, Step, Wave, Work};
use codes::Mode;
use super::{row, Cache, Row, Sem};

const GFX1201: &[&str] = &["gfx1201"];
const GFX942: &[&str] = &["gfx942"];
const CDNA: &[&str] = &["gfx942", "gfx950"];

/// Rows of one function; the head of this file says how to read them.
macro_rules! op {
    (@all $what:tt $($name:literal $t:tt),+) => { &[$(op!(@one $name $t $what)),+] };
    (@one $name:literal [$($t:ty)?] [|$m:ident, $($x:ident: $a:ty),+| $f:expr $(; $($and:tt)+)?]) => {{
        $(type T = $t;)?
        row($name, Sem::Compute(function!($name, |$m, $($x: $a),+| $f))) $(. $($and)+)?
    }};
    (@one $name:literal [$($t:ty)?] [|$($x:ident: $a:ty),+| $f:expr $(; $($and:tt)+)?]) => {{
        $(type T = $t;)?
        row($name, Sem::Compute(function!($name, |$($x: $a),+| $f))) $(. $($and)+)?
    }};
    (@one $name:literal [$($t:ty)?] [across $f:ident $(::<$g:ty>)? $(($($with:expr),+))? $(; $($and:tt)+)?]) => {{
        $(type T = $t;)?
        row($name, Sem::Compute(across!($f $(::<$g>)? $(($($with),+))?))) $(. $($and)+)?
    }};
    (@one $name:literal [$($t:ty)?] [$sem:expr $(; $($and:tt)+)?]) => {{
        $(type T = $t;)?
        row($name, $sem) $(. $($and)+)?
    }};
    ($($name:literal $($t:ty)?),+ => $($what:tt)+) => { op!(@all [$($what)+] $($name [$($t)?]),+) };
}

/// A function of `ops/src/across.rs`, and what it is given besides the wave.
macro_rules! across {
    ($f:ident $(::<$t:ty>)? $(($($with:expr),+))?) => {{
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
            across::$f$(::<$t, W>)?(wave, step $($(, $with)+)?);
        }
        wave!(run)
    }};
}

/// What some do that no guide speaks of, under a MODE that asks otherwise.
const NEAREST: &str = "it rounds to the nearest whatever MODE says";

pub mod codes;
pub mod measured;
// (A file each, so that they are compiled side by side, and one alone when it changes.)
mod memory;
mod scalars;
mod integers;
mod comparisons;
mod floats;
mod conversions;

/// Every row.
pub static ROWS: &[&[&[Row]]] = &[memory::ROWS, scalars::ROWS, integers::ROWS, comparisons::ROWS, floats::ROWS, conversions::ROWS];

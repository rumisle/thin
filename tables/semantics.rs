//! What each instruction computes, and how we know it.
//!
//! A row names the instructions it is for: often one name on RDNA 4 and another on CDNA. What it
//! computes is a function of the operands in their order, then of what is read unwritten and of
//! the fields it asks for. Encodings are not told apart, and what is the same for every
//! instruction is not said: modifiers of operands and results, halves of registers, EXEC.
//!
//! How we know: a name in [`MEASURED`] was compared with that chip; elsewhere a row says what it
//! rests on, `Manual` where AMD's guides say it.

use super::across::{self, Into6};
use super::wave::{Compute, Step, Wave, Work};
use super::{does, row, Cache, Known::*, Row, Sem};
use crate::sem::convert::{self, down, down_with_noise, floor, next_noise, part, to, toward_zero, up, with_noise, ONE};
use crate::sem::divide::{fixup, fixup_half, fmas, scale};
use crate::sem::float::{add, fma, fma_half, fract, frexp, is_class, ldexp, max, med3, min, mul, mul_zero_wins, neg, read, settle, whole, Bf16, Float, F16, Mode, NanRule::*};
use crate::sem::format::{self, E2M1, E2M3, E3M2, E4M3, E4M3_FNUZ, E5M2, E5M2_FNUZ};
use crate::sem::int::{self, add_with, by_table, clipped, distance, distances, field, leading, leading_signs, low24, means, nonzero, pair, permuted, signed_field, sub_with, trailing, twice, two, zip, zip3};
use crate::sem::trans::{exp2, half, log2, log2_legacy, rcp, rsq, sqrt};

const GFX1201: &[&str] = &["gfx1201"];
const GFX942: &[&str] = &["gfx942"];
const GFX950: &[&str] = &["gfx950"];
const CDNA: &[&str] = &["gfx942", "gfx950"];
const ALL: &[&str] = &["gfx1201", "gfx942", "gfx950"];

/// One function for several types, each `T` in it.
macro_rules! rows {
    ($targets:expr, $known:expr, $sem:expr; $($name:literal $t:ty),+) => {
        &[$(row($name, $targets, { type T = $t; $sem }, $known)),+]
    };
}

/// On integers, and what it is instead where the field `clamp` is set.
macro_rules! clamped {
    (|$a:ident, $b:ident: $t:ty| $wraps:expr, $stops:expr) => {
        lanes!(|$a: $t, $b: $t| $wraps).clamped(&const { lanes!(|$a: $t, $b: $t| $stops) })
    };
}

/// On masks of either width; SCC is whether the result is not 0.
macro_rules! masks {
    ($($f:expr; $($name:literal)+),+ $(,)?) => {
        &[$(
            row(concat!($($name, "_b32 "),+), ALL, { type T = u32; scalar!(|a: T, b: T| nonzero($f(a, b))) }, Manual),
            row(concat!($($name, "_b64 "),+), ALL, { type T = u64; scalar!(|a: T, b: T| nonzero($f(a, b))) }, Manual),
        )+]
    };
}

/// On a mask and EXEC, which the result replaces: a register keeps what it was, or (`_wrexec`) is.
macro_rules! exec_masks {
    ($keep:expr; $($f:expr; $name:literal $($other:literal)?),+ $(,)?) => {
        &[$(
            row(concat!($name, "_b32"), ALL, { type T = u32; scalar!(|a: T, exec: T| $keep(exec, $f(a, exec))) }, Manual),
            row(concat!($name, "_b64" $(, " ", $other, "_b64")?), ALL, { type T = u64; scalar!(|a: T, exec: T| $keep(exec, $f(a, exec))) }, Manual),
        )+]
    };
}

/// The comparisons of floats, for a macro that makes rows of them.
macro_rules! floats {
    ($rows:ident $s:literal $t:ty) => {
        $rows!($s $t, read;
            "lt" |a: T, b: T| a < b, "eq" |a: T, b: T| a == b, "le" |a: T, b: T| a <= b,
            "gt" |a: T, b: T| a > b, "lg" |a: T, b: T| a < b || a > b, "ge" |a: T, b: T| a >= b,
            "o" |a: T, b: T| a <= b || a > b, "u" |a: T, b: T| !(a <= b || a > b), "nge" |a: T, b: T| !(a >= b),
            "nlg" |a: T, b: T| !(a < b || a > b), "ngt" |a: T, b: T| !(a > b), "nle" |a: T, b: T| !(a <= b),
            "neq" |a: T, b: T| a != b, "nlt" |a: T, b: T| !(a < b))
    };
}

/// The comparisons of integers, likewise.
macro_rules! ints {
    ($rows:ident $ne:literal $s:literal $t:ty) => {
        $rows!($s $t, plain;
            "lt" |a: T, b: T| a < b, "eq" |a: T, b: T| a == b, "le" |a: T, b: T| a <= b,
            "gt" |a: T, b: T| a > b, $ne |a: T, b: T| a != b, "ge" |a: T, b: T| a >= b)
    };
}

const fn plain<T: Copy>(_: Mode, x: T) -> T {
    x
}

/// Into a mask; `_cmpx` into EXEC, on CDNA into both.
macro_rules! v_cmp {
    ($s:literal $t:ty, $read:ident; $($op:literal $holds:expr),+) => {
        &[$(
            row(concat!("v_cmp_", $op, "_", $s), ALL, { type T = $t; lanes!(|m, a: T, b: T| $holds($read(m, a), $read(m, b))) }, Manual),
            row(concat!("v_cmpx_", $op, "_", $s), GFX1201, { type T = $t; lanes!(|m, a: T, b: T| $holds($read(m, a), $read(m, b))) }, Manual),
            row(concat!("v_cmpx_", $op, "_", $s), CDNA, { type T = $t; lanes!(|m, a: T, b: T| twice($holds($read(m, a), $read(m, b)))) }, Manual),
        )+]
    };
}

/// Into SCC.
macro_rules! s_cmp {
    ($s:literal $t:ty, $read:ident; $($op:literal $holds:expr),+) => {
        &[$(row(concat!("s_cmp_", $op, "_", $s), ALL, { type T = $t; scalar!(|m, a: T, b: T| $holds($read(m, a), $read(m, b))) }, Manual)),+]
    };
}

/// Into SCC, with 16 bits of the instruction.
macro_rules! s_cmpk {
    ($s:literal $t:ty, $read:ident; $($op:literal $holds:expr),+) => {
        &[$(row(concat!("s_cmpk_", $op, "_", $s), CDNA, {
            type T = $t;
            type Short = <T as int::Word>::Short;
            scalar!(|m, a: T, b: Short| $holds($read(m, a), $read(m, b.into())))
        }, Manual)),+]
    };
}

/// One on fp8, bf8, fp6, bf6 or fp4 under any MODE.
const fn small(sem: Compute) -> Compute {
    sem.only(Mode::SATURATE).guessing(
        Mode::SUBNORMALS,
        "a flush does not reach the subnormals of formats under 16 bits",
    )
}

/// fp8 and bf8 as the target has them, with other formats and a scale.
macro_rules! bytes {
    ($targets:expr, $known:expr, $fp8:expr, $bf8:expr; $($sem:expr; $fp8_name:literal $bf8_name:literal),+ $(,)?) => {
        &[$(
            row($fp8_name, $targets, { const F: format::Format = $fp8; small($sem) }, $known),
            row($bf8_name, $targets, { const F: format::Format = $bf8; small($sem) }, $known),
        )+]
    };
}

/// Those without a scale.
macro_rules! unscaled {
    ($targets:expr, $fp8:expr, $bf8:expr) => {
        bytes![$targets, Manual, $fp8, $bf8;
            lanes!(|m, a: u8| up::<f32>(m, F, a.into(), ONE)); "v_cvt_f32_fp8" "v_cvt_f32_bf8",
            lanes!(|m, a: u16| two(a, 8).map(|a| up::<f32>(m, F, a, ONE))); "v_cvt_pk_f32_fp8" "v_cvt_pk_f32_bf8",
            lanes!(|m, a: f32, b: f32| pair(down(m, F, a, ONE), down(m, F, b, ONE), 8) as u32); "v_cvt_pk_fp8_f32" "v_cvt_pk_bf8_f32",
            lanes!(|m, a: f32, noise: u32| down_with_noise(m, F, a, noise, ONE)); "v_cvt_sr_fp8_f32" "v_cvt_sr_bf8_f32",
        ]
    };
}

/// 32 numbers at once, to codes of six bits and from them.
macro_rules! sixes {
    ($($s:literal $f:expr),+) => {
        &[$(
            row(concat!("v_cvt_scalef32_2xpk16_", $s, "_f32"), GFX950, wide!(pack_6::<f32>, $f, Into6::InTurns), Manual),
            row(concat!("v_cvt_scalef32_pk32_", $s, "_f16"), GFX950, wide!(pack_6::<F16>, $f, Into6::Nearest), Manual),
            row(concat!("v_cvt_scalef32_pk32_", $s, "_bf16"), GFX950, wide!(pack_6::<Bf16>, $f, Into6::Nearest), Manual),
            row(concat!("v_cvt_scalef32_sr_pk32_", $s, "_f32"), GFX950, wide!(pack_6::<f32>, $f, Into6::Noisy), Manual),
            row(concat!("v_cvt_scalef32_sr_pk32_", $s, "_f16"), GFX950, wide!(pack_6::<F16>, $f, Into6::Noisy), Manual),
            row(concat!("v_cvt_scalef32_sr_pk32_", $s, "_bf16"), GFX950, wide!(pack_6::<Bf16>, $f, Into6::Noisy), Manual),
            row(concat!("v_cvt_scalef32_pk32_f32_", $s), GFX950, wide!(unpack_6::<f32>, $f), Manual),
            row(concat!("v_cvt_scalef32_pk32_f16_", $s), GFX950, wide!(unpack_6::<F16>, $f), Manual),
            row(concat!("v_cvt_scalef32_pk32_bf16_", $s), GFX950, wide!(unpack_6::<Bf16>, $f), Manual),
        )+]
    };
}

/// A function across lanes with the arguments it needs besides.
macro_rules! wide {
    ($what:ident::<$t:ty>, $($with:expr),+) => {{
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
            across::$what::<$t, W>(wave, step, $($with),+);
        }
        small(wave!(run))
    }};
    ($what:ident, $($with:expr),+) => {{
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
            across::$what(wave, step, $($with),+);
        }
        wave!(run)
    }};
}

/// What memory holds after an atomic, from what it held and the instruction's data in their order.
/// LDS's have other names than global memory's, and others again where they return what it held.
macro_rules! atomic {
    ($targets:expr, $known:expr, $sem:expr; $op:literal $($s:literal $t:ty),+) => {
        &[$(does(concat!("atomic.", $op, $s, " ", $op, $s, " ", $op, "rtn.", $s), $targets, Sem::Atomic({ type T = $t; $sem }), $known)),+]
    };
    ($targets:expr, $known:expr, $sem:expr; =$names:literal $t:ty) => {
        &[does($names, $targets, Sem::Atomic({ type T = $t; $sem }), $known)]
    };
}

/// The lane that lane `l` of `lanes` reads under DPP's `control`, by the codes of `DPP_RDNA4` and
/// `DPP_CDNA`; inside, none where it would be past the row or the wave. A row is 16 lanes.
/// (`row_bcast` measured on gfx942: the lanes with no row before them read themselves.)
pub fn lane_of(control: u64, l: usize, lanes: usize) -> Option<Option<usize>> {
    let (row, at, by) = (l & !15, l & 15, control as usize & 15);
    Some(match control {
        0..=0xFF => Some((l & !3) + (control as usize >> (2 * (l & 3)) & 3)),
        0x101..=0x10F => (at + by < 16).then_some(l + by),
        0x111..=0x11F => (at >= by).then(|| l - by),
        0x121..=0x12F => Some(row + (at + 16 - by) % 16),
        0x130 => (l + 1 < lanes).then_some(l + 1),
        0x134 => Some((l + 1) % lanes),
        0x138 => l.checked_sub(1),
        0x13C => Some((l + lanes - 1) % lanes),
        0x140 => Some(row + 15 - at),
        0x141 => Some((l & !7) + 7 - (l & 7)),
        0x142 => Some(if l < 16 { l } else { row - 1 }),
        0x143 => Some(if l < 32 { l } else { 31 }),
        0x150..=0x15F => Some(row + by),
        0x160..=0x16F => Some(row + (at ^ by)),
        _ => return None,
    })
}

/// The lowest bit and the width of the part of a dword that an SDWA select is, by the codes of
/// `SEL`. (The guide calls the bytes reserved; LLVM emits them.)
pub fn part_of(select: u64) -> (u32, u32) {
    match select {
        0..=3 => (8 * select as u32, 8),
        4 | 5 => (16 * (select as u32 - 4), 16),
        _ => (0, 32),
    }
}

pub static ROWS: &[&[Row]] = &[
    // ------------------------------------------------------------ memory, by its name without the space
    &[
        does("load.u8 load.u16 load.b32 load.b64 load.b96 load.b128 load.b256 load.b512", ALL, Sem::Copy, Manual),
        does("load.lds.u8 load.lds.u16 load.lds.b32 load.lds.b96 load.lds.b128", CDNA, Sem::Copy, Manual),
        does("buffer.load.b32 buffer.load.b64 buffer.load.b96 buffer.load.b128 buffer.load.b256 buffer.load.b512", ALL, Sem::Copy, Manual),
        does("load.2addr.b32 load.2addr.b64 load.2addr.stride64.b32 load.2addr.stride64.b64", ALL, Sem::Copy, Manual),
        does("store.2addr.b32 store.2addr.b64 store.2addr.stride64.b32 store.2addr.stride64.b64", ALL, Sem::Copy, Manual),
        does("load.i8 load.lds.i8", ALL, Sem::Load(lanes!(|x: i8| i32::from(x))), Manual),
        does("load.i16 load.lds.i16", ALL, Sem::Load(lanes!(|x: i16| i32::from(x))), Manual),
        does("load.d16.u8", GFX1201, Sem::Load(lanes!(|x: u8, old: [u16; 2]| [x.into(), old[1]])), Manual),
        does("load.d16.i8", GFX1201, Sem::Load(lanes!(|x: i8, old: [u16; 2]| [i16::from(x) as u16, old[1]])), Manual),
        does("load.d16.b16 load.d16.u16", GFX1201, Sem::Load(lanes!(|x: u16, old: [u16; 2]| [x, old[1]])), Manual),
        does("load.d16.hi.u8", GFX1201, Sem::Load(lanes!(|x: u8, old: [u16; 2]| [old[0], x.into()])), Manual),
        does("load.d16.hi.i8", GFX1201, Sem::Load(lanes!(|x: i8, old: [u16; 2]| [old[0], i16::from(x) as u16])), Manual),
        does("load.d16.hi.b16 load.d16.hi.u16", GFX1201, Sem::Load(lanes!(|x: u16, old: [u16; 2]| [old[0], x])), Manual),
        // CDNA's registers have ECC: with it, LLVM says, the other half is lost.
        does("load.d16.u8", CDNA, Sem::Load(lanes!(|x: u8| [x.into(), 0u16])), Assumed("the other half is cleared")),
        does("load.d16.i8", CDNA, Sem::Load(lanes!(|x: i8| [i16::from(x) as u16, 0])), Assumed("the other half is cleared")),
        does("load.d16.b16 load.d16.u16", CDNA, Sem::Load(lanes!(|x: u16| [x, 0])), Assumed("the other half is cleared")),
        does("load.d16.hi.u8", CDNA, Sem::Load(lanes!(|x: u8| [0u16, x.into()])), Assumed("the other half is cleared")),
        does("load.d16.hi.i8", CDNA, Sem::Load(lanes!(|x: i8| [0, i16::from(x) as u16])), Assumed("the other half is cleared")),
        does("load.d16.hi.b16 load.d16.hi.u16", CDNA, Sem::Load(lanes!(|x: u16| [0, x])), Assumed("the other half is cleared")),
        does("store.d16.hi.b8 store.d16.hi.b16", ALL, Sem::Store(lanes!(|x: u32| x >> 16)), Manual),
        // Eight or sixteen lanes hold a square of elements, or several: its rows become columns.
        does("load.tr.b128", GFX1201, Sem::Load(wide!(transpose, 4, 16, 8)), Manual),
        does("load.tr.b64", GFX1201, Sem::Load(wide!(transpose, 2, 8, 8)), Manual),
        does("load.b64.tr.b4", GFX950, Sem::Load(wide!(transpose, 2, 4, 16)), Manual),
        does("load.b64.tr.b8", GFX950, Sem::Load(wide!(transpose, 2, 8, 16)), Manual),
        does("load.b64.tr.b16", GFX950, Sem::Load(wide!(transpose, 2, 16, 16)), Manual),
        does("load.b96.tr.b6", GFX950, Sem::Load(wide!(transpose, 3, 6, 16)), Manual),
        does("store.b8 store.b16 store.b32 store.b64 store.b96 store.b128", ALL, Sem::Copy, Manual),
    ],
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.wrapping_add(x)); "add." "u32" u32, "u64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.wrapping_sub(x)); "sub." "u32" u32, "u64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old & x); "and." "b32" u32, "b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old | x); "or." "b32" u32, "b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old ^ x); "xor." "b32" u32, "b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.min(x)); "min." "u32" u32, "u64" u64, "i32" i32, "i64" i64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.max(x)); "max." "u32" u32, "u64" u64, "i32" i32, "i64" i64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| if old >= x { 0 } else { old + 1 }); "inc." "u32" u32, "u64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| if old == 0 || old > x { x } else { old - 1 }); "dec." "u32" u32, "u64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| if old >= x { old - x } else { old }); "cond.sub." "u32" u32),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.saturating_sub(x)); "sub.clamp." "u32" u32),
    atomic!(ALL, Manual, scalar!(|_old: T, x: T| x); ="atomic.swap.b32 storexchg.rtn.b32 wrxchg.rtn.b32" u32),
    atomic!(ALL, Manual, scalar!(|_old: T, x: T| x); ="atomic.swap.b64 storexchg.rtn.b64 wrxchg.rtn.b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T, same: T| if old == same { x } else { old }); ="atomic.cmpswap.b32" u32),
    atomic!(ALL, Manual, scalar!(|old: T, x: T, same: T| if old == same { x } else { old }); ="atomic.cmpswap.b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T, same: T| if old == same { x } else { old }); ="cmpstore.b32 cmpstore.rtn.b32" u32),
    atomic!(ALL, Manual, scalar!(|old: T, x: T, same: T| if old == same { x } else { old }); ="cmpstore.b64 cmpstore.rtn.b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, same: T, x: T| if old == same { x } else { old }); ="cmpst.b32 cmpst.rtn.b32" u32),
    atomic!(ALL, Manual, scalar!(|old: T, same: T, x: T| if old == same { x } else { old }); ="cmpst.b64 cmpst.rtn.b64" u64),
    // Of two NaNs the data's comes out (measured on gfx1201 for add). MODE has LDS flush subnormals
    // and round nothing; global memory does not see it.
    &[
        does("atomic.add.f32", ALL, Sem::Atomic(scalar!(|old: f32, x: f32| add(Mode::DEFAULT, x, old)).any_mode()), Copied("gfx1201")),
        does("atomic.add.f64", ALL, Sem::Atomic(scalar!(|old: f64, x: f64| add(Mode::DEFAULT, x, old)).any_mode()), Manual),
        does("add.f32 add.rtn.f32", ALL, Sem::Atomic(scalar!(|m, old: f32, x: f32| add(m.nearest(), x, old))), Copied("gfx1201")),
        does("add.f64 add.rtn.f64", ALL, Sem::Atomic(scalar!(|m, old: f64, x: f64| add(m.nearest(), x, old))), Manual),
    ],
    atomic!(ALL, Copied("gfx1201"), scalar!(|old: T, x: T| zip(x, old, |x, old| add(Mode::DEFAULT, x, old))); "pk.add." "f16" [F16; 2]),
    atomic!(ALL, Copied("gfx1201"), scalar!(|old: T, x: T| zip(x, old, |x, old| settle(Bf16::nearest(x.wide() + old.wide()), [x, old]))); "pk.add." "bf16" [Bf16; 2]),
    atomic!(GFX1201, Manual, scalar!(|old: T, x: T| min(Mode::DEFAULT, Number, x, old)); "min." "f32" f32),
    atomic!(GFX1201, Manual, scalar!(|old: T, x: T| max(Mode::DEFAULT, Number, x, old)); "max." "f32" f32),
    atomic!(CDNA, Manual, scalar!(|old: T, x: T| min(Mode::DEFAULT, Signals, x, old)); "min." "f32" f32, "f64" f64),
    atomic!(CDNA, Manual, scalar!(|old: T, x: T| max(Mode::DEFAULT, Signals, x, old)); "max." "f32" f32, "f64" f64),

    // ------------------------------------------------------------ control
    &[
        does("global_inv buffer_inv", ALL, Sem::Cache(Cache { back: false, vector: true, scalar: false }), Manual),
        does("global_wb buffer_wbl2", ALL, Sem::Cache(Cache { back: true, vector: false, scalar: false }), Manual),
        does("global_wbinv", GFX1201, Sem::Cache(Cache { back: true, vector: true, scalar: false }), Manual),
        does("s_dcache_inv", ALL, Sem::Cache(Cache { back: false, vector: false, scalar: true }), Manual),
        does("s_dcache_wb", CDNA, Sem::Nothing, Manual),
        does("s_barrier_signal", GFX1201, Sem::Barrier([true, false]), Manual),
        does("s_barrier_wait", GFX1201, Sem::Barrier([false, true]), Manual),
        does("s_barrier", CDNA, Sem::Barrier([true, true]), Manual),
        does("s_getpc_b64 s_setpc_b64 s_swappc_b64 s_call_b64", ALL, Sem::Far, Manual),
        does("s_cbranch_scc0", ALL, Sem::Go(|scc| scc & 1 == 0), Manual),
        does("s_cbranch_scc1", ALL, Sem::Go(|scc| scc & 1 == 1), Manual),
        does("s_cbranch_vccz s_cbranch_execz", ALL, Sem::Go(|mask| mask == 0), Manual),
        does("s_cbranch_vccnz s_cbranch_execnz", ALL, Sem::Go(|mask| mask != 0), Manual),
        does("s_nop v_nop s_clause s_delay_alu s_wait_alu s_sleep s_setprio s_icache_inv s_ttracedata s_ttracedata_imm s_incperflevel s_decperflevel s_version", ALL, Sem::Nothing, Manual),
    ],
    // ------------------------------------------------------------ scalar moves and bits
    &[
        row("s_mov_b32", ALL, scalar!(|a: u32| a), Manual),
        row("s_mov_b64", ALL, scalar!(|a: u64| a), Manual),
        row("s_movk_i32", ALL, scalar!(|a: i16| i32::from(a)), Manual),
        row("s_cmov_b32", ALL, scalar!(|d: u32, a: u32, scc: bool| if scc { a } else { d }), Manual),
        row("s_cmov_b64", ALL, scalar!(|d: u64, a: u64, scc: bool| if scc { a } else { d }), Manual),
        row("s_cmovk_i32", ALL, scalar!(|d: i32, a: i16, scc: bool| if scc { a.into() } else { d }), Manual),
        row("s_cselect_b32", ALL, scalar!(|a: u32, b: u32, scc: bool| if scc { a } else { b }), Manual),
        row("s_cselect_b64", ALL, scalar!(|a: u64, b: u64, scc: bool| if scc { a } else { b }), Manual),
        row("s_not_b32", ALL, scalar!(|a: u32| nonzero(!a)), Manual),
        row("s_not_b64", ALL, scalar!(|a: u64| nonzero(!a)), Manual),
        row("s_wqm_b32", ALL, scalar!(|a: u32| nonzero(int::doubled(int::doubled(int::quads(a.into()) as u32) as u32) as u32)), Manual),
        row("s_wqm_b64", ALL, scalar!(|a: u64| nonzero(int::doubled(int::doubled(int::quads(a) as u32) as u32))), Manual),
        row("s_quadmask_b32", ALL, scalar!(|a: u32| nonzero(int::quads(a.into()) as u32)), Manual),
        row("s_quadmask_b64", ALL, scalar!(|a: u64| nonzero(int::quads(a))), Manual),
        row("s_bitreplicate_b64_b32", ALL, scalar!(|a: u32| int::doubled(a)), Manual),
        row("s_brev_b32", ALL, scalar!(|a: u32| a.reverse_bits()), Manual),
        row("s_brev_b64", ALL, scalar!(|a: u64| a.reverse_bits()), Manual),
        row("s_bcnt0_i32_b32", ALL, scalar!(|a: u32| nonzero(a.count_zeros())), Manual),
        row("s_bcnt0_i32_b64", ALL, scalar!(|a: u64| nonzero(a.count_zeros())), Manual),
        row("s_bcnt1_i32_b32", ALL, scalar!(|a: u32| nonzero(a.count_ones())), Manual),
        row("s_bcnt1_i32_b64", ALL, scalar!(|a: u64| nonzero(a.count_ones())), Manual),
        row("s_ctz_i32_b32 s_ff1_i32_b32", ALL, scalar!(|a: u32| trailing(a.into())), Manual),
        row("s_ctz_i32_b64 s_ff1_i32_b64", ALL, scalar!(|a: u64| trailing(a)), Manual),
        row("s_ff0_i32_b32", CDNA, scalar!(|a: u32| trailing((!a).into())), Manual),
        row("s_ff0_i32_b64", CDNA, scalar!(|a: u64| trailing(!a)), Manual),
        row("s_clz_i32_u32 s_flbit_i32_b32", ALL, scalar!(|a: u32| leading(a.into(), 32)), Manual),
        row("s_clz_i32_u64 s_flbit_i32_b64", ALL, scalar!(|a: u64| leading(a, 64)), Manual),
        row("s_cls_i32 s_flbit_i32", ALL, scalar!(|a: i32| leading_signs(a.into(), 32)), Manual),
        row("s_cls_i32_i64 s_flbit_i32_i64", ALL, scalar!(|a: i64| leading_signs(a, 64)), Manual),
        row("s_sext_i32_i8", ALL, scalar!(|a: i8| i32::from(a)), Manual),
        row("s_sext_i32_i16", ALL, scalar!(|a: i16| i32::from(a)), Manual),
        row("s_bitcmp0_b32", ALL, scalar!(|a: u32, n: u32| a >> (n & 31) & 1 == 0), Manual),
        row("s_bitcmp1_b32", ALL, scalar!(|a: u32, n: u32| a >> (n & 31) & 1 == 1), Manual),
        row("s_bitcmp0_b64", ALL, scalar!(|a: u64, n: u32| a >> (n & 63) & 1 == 0), Manual),
        row("s_bitcmp1_b64", ALL, scalar!(|a: u64, n: u32| a >> (n & 63) & 1 == 1), Manual),
        row("s_bitset0_b32", ALL, scalar!(|d: u32, n: u32| d & !(1 << (n & 31))), Manual),
        row("s_bitset1_b32", ALL, scalar!(|d: u32, n: u32| d | 1 << (n & 31)), Manual),
        row("s_bitset0_b64", ALL, scalar!(|d: u64, n: u32| d & !(1 << (n & 63))), Manual),
        row("s_bitset1_b64", ALL, scalar!(|d: u64, n: u32| d | 1 << (n & 63)), Manual),
        row("s_bfm_b32", ALL, scalar!(|width: u32, at: u32| ((1 << (width & 31)) - 1) << (at & 31)), Manual),
        row("s_bfm_b64", ALL, scalar!(|width: u32, at: u32| ((1u64 << (width & 63)) - 1) << (at & 63)), Manual),
        row("s_bfe_u32", ALL, scalar!(|a: u32, how: u32| nonzero(field(a.into(), how & 31, how >> 16 & 127) as u32)), Manual),
        row("s_bfe_i32", ALL, scalar!(|a: i32, how: u32| nonzero(signed_field(a.into(), how & 31, how >> 16 & 127) as i32)), Manual),
        row("s_bfe_u64", ALL, scalar!(|a: u64, how: u32| nonzero(field(a, how & 63, how >> 16 & 127))), Manual),
        row("s_bfe_i64", ALL, scalar!(|a: i64, how: u32| nonzero(signed_field(a, how & 63, how >> 16 & 127))), Manual),
        row("s_lshl_b32", ALL, scalar!(|a: u32, by: u32| nonzero(a << (by & 31))), Manual),
        row("s_lshl_b64", ALL, scalar!(|a: u64, by: u32| nonzero(a << (by & 63))), Manual),
        row("s_lshr_b32", ALL, scalar!(|a: u32, by: u32| nonzero(a >> (by & 31))), Manual),
        row("s_lshr_b64", ALL, scalar!(|a: u64, by: u32| nonzero(a >> (by & 63))), Manual),
        row("s_ashr_i32", ALL, scalar!(|a: i32, by: u32| nonzero(a >> (by & 31))), Manual),
        row("s_ashr_i64", ALL, scalar!(|a: i64, by: u32| nonzero(a >> (by & 63))), Manual),
        row("s_pack_ll_b32_b16", ALL, scalar!(|a: u16, b: u16| [a, b]), Manual),
        row("s_pack_lh_b32_b16", ALL, scalar!(|a: u16, b: u32| [a, (b >> 16) as u16]), Manual),
        row("s_pack_hh_b32_b16", ALL, scalar!(|a: u32, b: u32| [(a >> 16) as u16, (b >> 16) as u16]), Manual),
        row("s_pack_hl_b32_b16", GFX1201, scalar!(|a: u32, b: u16| [(a >> 16) as u16, b]), Manual),
    ],
    masks![
        |a: T, b: T| a & b; "s_and",
        |a: T, b: T| a | b; "s_or",
        |a: T, b: T| a ^ b; "s_xor",
        |a: T, b: T| !(a & b); "s_nand",
        |a: T, b: T| !(a | b); "s_nor",
        |a: T, b: T| !(a ^ b); "s_xnor",
        |a: T, b: T| a & !b; "s_and_not1" "s_andn2",
        |a: T, b: T| a | !b; "s_or_not1" "s_orn2",
    ],
    exec_masks![|old, new| (old, new, new != 0);
        |a: T, exec: T| a & exec; "s_and_saveexec",
        |a: T, exec: T| a | exec; "s_or_saveexec",
        |a: T, exec: T| a ^ exec; "s_xor_saveexec",
        |a: T, exec: T| !(a & exec); "s_nand_saveexec",
        |a: T, exec: T| !(a | exec); "s_nor_saveexec",
        |a: T, exec: T| !(a ^ exec); "s_xnor_saveexec",
        |a: T, exec: T| !a & exec; "s_and_not0_saveexec" "s_andn1_saveexec",
        |a: T, exec: T| a & !exec; "s_and_not1_saveexec" "s_andn2_saveexec",
        |a: T, exec: T| !a | exec; "s_or_not0_saveexec" "s_orn1_saveexec",
        |a: T, exec: T| a | !exec; "s_or_not1_saveexec" "s_orn2_saveexec",
    ],
    exec_masks![|_, new| (new, new, new != 0);
        |a: T, exec: T| !a & exec; "s_and_not0_wrexec" "s_andn1_wrexec",
        |a: T, exec: T| a & !exec; "s_and_not1_wrexec" "s_andn2_wrexec",
    ],

    // ------------------------------------------------------------ scalar integers
    &[
        row("s_add_co_u32 s_add_u32", ALL, scalar!(|a: u32, b: u32| a.overflowing_add(b)), Manual),
        row("s_sub_co_u32 s_sub_u32", ALL, scalar!(|a: u32, b: u32| a.overflowing_sub(b)), Manual),
        row("s_add_co_i32 s_add_i32", ALL, scalar!(|a: i32, b: i32| a.overflowing_add(b)), Manual),
        row("s_sub_co_i32 s_sub_i32", ALL, scalar!(|a: i32, b: i32| a.overflowing_sub(b)), Manual),
        row("s_addk_co_i32 s_addk_i32", ALL, scalar!(|d: i32, a: i16| d.overflowing_add(a.into())), Manual),
        row("s_add_co_ci_u32 s_addc_u32", ALL, scalar!(|a: u32, b: u32, scc: bool| add_with(a, b, scc)), Manual),
        row("s_sub_co_ci_u32 s_subb_u32", ALL, scalar!(|a: u32, b: u32, scc: bool| sub_with(a, b, scc)), Manual),
        row("s_add_nc_u64", GFX1201, scalar!(|a: u64, b: u64| a.wrapping_add(b)), Manual),
        row("s_sub_nc_u64", GFX1201, scalar!(|a: u64, b: u64| a.wrapping_sub(b)), Manual),
        row("s_lshl1_add_u32", ALL, scalar!(|a: u32, b: u32| int::shift_add(a, 1, b)), Manual),
        row("s_lshl2_add_u32", ALL, scalar!(|a: u32, b: u32| int::shift_add(a, 2, b)), Manual),
        row("s_lshl3_add_u32", ALL, scalar!(|a: u32, b: u32| int::shift_add(a, 3, b)), Manual),
        row("s_lshl4_add_u32", ALL, scalar!(|a: u32, b: u32| int::shift_add(a, 4, b)), Manual),
        row("s_mul_i32", ALL, scalar!(|a: u32, b: u32| a.wrapping_mul(b)), Manual),
        row("s_mulk_i32", ALL, scalar!(|d: i32, a: i16| d.wrapping_mul(a.into())), Manual),
        row("s_mul_u64", GFX1201, scalar!(|a: u64, b: u64| a.wrapping_mul(b)), Manual),
        row("s_mul_hi_u32", ALL, scalar!(|a: u32, b: u32| ((u64::from(a) * u64::from(b)) >> 32) as u32), Manual),
        row("s_mul_hi_i32", ALL, scalar!(|a: i32, b: i32| ((i64::from(a) * i64::from(b)) >> 32) as i32), Manual),
        row("s_abs_i32", ALL, scalar!(|a: i32| nonzero(a.wrapping_abs())), Manual),
        row("s_absdiff_i32", ALL, scalar!(|a: i32, b: i32| nonzero(a.wrapping_sub(b).wrapping_abs())), Manual),
        // SCC: the first is chosen; of two equal ones the second is, where the guide has the first
        // (measured on gfx1201).
        row("s_min_u32", ALL, scalar!(|a: u32, b: u32| (a.min(b), a < b)), Copied("gfx1201")),
        row("s_max_u32", ALL, scalar!(|a: u32, b: u32| (a.max(b), a > b)), Copied("gfx1201")),
        row("s_min_i32", ALL, scalar!(|a: i32, b: i32| (a.min(b), a < b)), Copied("gfx1201")),
        row("s_max_i32", ALL, scalar!(|a: i32, b: i32| (a.max(b), a > b)), Copied("gfx1201")),
    ],
    ints!(s_cmp "lg" "u32" u32), ints!(s_cmp "lg" "i32" i32),
    &[
        row("s_cmp_eq_u64", ALL, scalar!(|a: u64, b: u64| a == b), Manual),
        row("s_cmp_lg_u64", ALL, scalar!(|a: u64, b: u64| a != b), Manual),
    ],
    ints!(s_cmpk "lg" "u32" u32), ints!(s_cmpk "lg" "i32" i32),
    floats!(s_cmp "f32" f32), floats!(s_cmp "f16" F16),

    // ------------------------------------------------------------ registers by number, MODE and clocks
    &[
        row("s_movrels_b32", ALL, wide!(move_scalar_from, 1), Manual),
        row("s_movrels_b64", ALL, wide!(move_scalar_from, 2), Manual),
        row("s_movreld_b32", ALL, wide!(move_scalar_to, 1), Manual),
        row("s_movreld_b64", ALL, wide!(move_scalar_to, 2), Manual),
        row("s_movrelsd_2_b32", GFX1201, wide!(move_scalar_apart, 1), Manual),
        row("s_set_gpr_idx_on", CDNA, wave!(across::index_on), Manual),
        row("s_set_gpr_idx_off", CDNA, wave!(across::index_off), Manual),
        row("s_set_gpr_idx_idx", CDNA, wave!(across::index_by), Manual),
        row("s_set_gpr_idx_mode", CDNA, wave!(across::index_which), Manual),
        row("s_setreg_b32 s_setreg_imm32_b32", ALL, wave!(across::write_mode).about(across::may_write), Manual),
        row("s_round_mode", GFX1201, wave!(across::write_rounding), Manual),
        row("s_denorm_mode", GFX1201, wave!(across::write_subnormals), Manual),
        // MODE and the two halves of the cycle counter.
        row("s_getreg_b32", GFX1201, wave!(across::read_register).about(|x| matches!(x & 63, 1 | 29 | 30)), Manual),
        row("s_getreg_b32", CDNA, wave!(across::read_register).about(|x| x & 63 == 1), Manual),
        row("s_memtime", CDNA, wave!(across::read_cycles), Manual),
        row("s_memrealtime", CDNA, wide!(read_time, 2), Manual),
        // The message GET_REALTIME.
        row("s_sendmsg_rtn_b32", GFX1201, wide!(read_time, 1).about(|x| x == 0x83), Manual),
        row("s_sendmsg_rtn_b64", GFX1201, wide!(read_time, 2).about(|x| x == 0x83), Manual),
        // DEALLOC_VGPRS.
        row("s_sendmsg", ALL, wave!(across::nothing).about(|x| x & 0xFF == 3), Manual),
    ],

    // ------------------------------------------------------------ moves and bits
    &[
        row("v_mov_b32 v_accvgpr_read_b32 v_accvgpr_write_b32 v_accvgpr_mov_b32", ALL, lanes!(|a: u32| a), Manual),
        row("v_mov_b16", GFX1201, lanes!(|a: u16| a), Manual),
        row("v_swap_b16", GFX1201, lanes!(|a: u16, b: u16| (b, a)), Manual),
        row("v_mov_b64", CDNA, lanes!(|a: u64| a), Manual),
        row("v_pk_mov_b32", CDNA, lanes!(|a: [u32; 2], b: [u32; 2]| [a[0], b[0]]), Manual),
        row("v_swap_b32", ALL, lanes!(|a: u32, b: u32| (b, a)), Manual),
        row("v_cndmask_b32", ALL, lanes!(|a: u32, b: u32, second: bool| if second { b } else { a }), Manual),
        row("v_cndmask_b16", GFX1201, lanes!(|a: u16, b: u16, second: bool| if second { b } else { a }), Manual),
        row("v_not_b32", ALL, lanes!(|a: u32| !a), Manual),
        row("v_not_b16", GFX1201, lanes!(|a: u16| !a), Manual),
        row("v_and_b32", ALL, lanes!(|a: u32, b: u32| a & b), Manual),
        row("v_and_b16", GFX1201, lanes!(|a: u16, b: u16| a & b), Manual),
        row("v_or_b32", ALL, lanes!(|a: u32, b: u32| a | b), Manual),
        row("v_or_b16", GFX1201, lanes!(|a: u16, b: u16| a | b), Manual),
        row("v_xor_b32", ALL, lanes!(|a: u32, b: u32| a ^ b), Manual),
        row("v_xor_b16", GFX1201, lanes!(|a: u16, b: u16| a ^ b), Manual),
        row("v_xnor_b32", ALL, lanes!(|a: u32, b: u32| !(a ^ b)), Manual),
        row("v_or3_b32", ALL, lanes!(|a: u32, b: u32, c: u32| a | b | c), Manual),
        row("v_xor3_b32", GFX1201, lanes!(|a: u32, b: u32, c: u32| a ^ b ^ c), Manual),
        row("v_and_or_b32", ALL, lanes!(|a: u32, b: u32, c: u32| a & b | c), Manual),
        row("v_bfi_b32", ALL, lanes!(|mask: u32, a: u32, b: u32| mask & a | !mask & b), Manual),
        row("v_bitop3_b32", GFX950, lanes!(|a: u32, b: u32, c: u32, table: u32| by_table(a, b, c, table)).fields(&["bitop3"]), Manual),
        row("v_bitop3_b16", GFX950, lanes!(|a: u16, b: u16, c: u16, table: u32| by_table(a.into(), b.into(), c.into(), table) as u16).fields(&["bitop3"]).keeps(), Manual),
        row("v_lshlrev_b32", ALL, lanes!(|by: u32, a: u32| a << (by & 31)), Manual),
        row("v_lshrrev_b32", ALL, lanes!(|by: u32, a: u32| a >> (by & 31)), Manual),
        row("v_ashrrev_i32", ALL, lanes!(|by: u32, a: i32| a >> (by & 31)), Manual),
        row("v_lshlrev_b16", ALL, lanes!(|by: u16, a: u16| a << (by & 15)), Manual),
        row("v_lshrrev_b16", ALL, lanes!(|by: u16, a: u16| a >> (by & 15)), Manual),
        row("v_ashrrev_i16", ALL, lanes!(|by: u16, a: i16| a >> (by & 15)), Manual),
        row("v_lshlrev_b64", ALL, lanes!(|by: u32, a: u64| a << (by & 63)), Manual),
        row("v_lshrrev_b64", ALL, lanes!(|by: u32, a: u64| a >> (by & 63)), Manual),
        row("v_ashrrev_i64", ALL, lanes!(|by: u32, a: i64| a >> (by & 63)), Manual),
        row("v_pk_lshlrev_b16", ALL, lanes!(|by: [u16; 2], a: [u16; 2]| zip(by, a, |by, a| a << (by & 15))), Manual),
        row("v_pk_lshrrev_b16", ALL, lanes!(|by: [u16; 2], a: [u16; 2]| zip(by, a, |by, a| a >> (by & 15))), Manual),
        row("v_pk_ashrrev_i16", ALL, lanes!(|by: [i16; 2], a: [i16; 2]| zip(by, a, |by, a| a >> (by & 15))), Manual),
        row("v_lshl_or_b32", ALL, lanes!(|a: u32, by: u32, b: u32| a << (by & 31) | b), Manual),
        row("v_alignbit_b32", ALL, lanes!(|a: u32, b: u32, by: u32| (pair(b, a, 32) >> (by & 31)) as u32), Manual),
        row("v_alignbyte_b32", ALL, lanes!(|a: u32, b: u32, by: u32| (pair(b, a, 32) >> (8 * (by & 3))) as u32), Manual),
        row("v_perm_b32", ALL, lanes!(|a: u32, b: u32, chosen: u32| permuted(a, b, chosen)), Manual),
        row("v_bfe_u32", ALL, lanes!(|a: u32, at: u32, width: u32| a >> (at & 31) & ((1 << (width & 31)) - 1)), Manual),
        row("v_bfe_i32", ALL, lanes!(|a: i32, at: u32, width: u32| signed_field(a.into(), at & 31, width & 31) as i32), Manual),
        row("v_bfm_b32", ALL, lanes!(|width: u32, at: u32| ((1 << (width & 31)) - 1) << (at & 31)), Manual),
        row("v_bfrev_b32", ALL, lanes!(|a: u32| a.reverse_bits()), Manual),
        row("v_bcnt_u32_b32", ALL, lanes!(|a: u32, b: u32| a.count_ones().wrapping_add(b)), Manual),
        row("v_clz_i32_u32 v_ffbh_u32", ALL, lanes!(|a: u32| leading(a.into(), 32)), Manual),
        row("v_ctz_i32_b32 v_ffbl_b32", ALL, lanes!(|a: u32| trailing(a.into())), Manual),
        row("v_cls_i32 v_ffbh_i32", ALL, lanes!(|a: i32| leading_signs(a.into(), 32)), Manual),
        row("v_prng_b32", GFX950, lanes!(|a: u32| next_noise(a)), Manual),
    ],

    // ------------------------------------------------------------ across lanes
    &[
        row("v_readfirstlane_b32 v_readlane_b32", ALL, wave!(across::read_lane), Manual),
        row("v_writelane_b32", ALL, wave!(across::write_lane), Manual),
        row("v_mbcnt_lo_u32_b32", ALL, wave!(across::count_low), Manual),
        row("v_mbcnt_hi_u32_b32", ALL, wave!(across::count_high), Manual),
        // `op_sel`: a lane that is off is read as if on; it gives 0.
        row("v_permlane16_b32", GFX1201, wave!(across::permute_row).fields(&["op_sel"]), Manual),
        row("v_permlanex16_b32", GFX1201, wave!(across::permute_across).fields(&["op_sel"]), Manual),
        row("v_permlane16_swap_b32", GFX950, wave!(across::swap_16).fields(&["fi", "bound_ctrl"]), Manual),
        row("v_permlane32_swap_b32", GFX950, wave!(across::swap_32).fields(&["fi", "bound_ctrl"]), Manual),
        row("ds_bpermute_b32", ALL, wave!(across::fetch_lane).fields(&["offset"]), Manual),
        row("ds_permute_b32", ALL, wave!(across::send_lane).fields(&["offset"]), Manual),
        row("ds_swizzle_b32", ALL, wave!(across::swizzle).fields(&["offset"]), Manual),
        row("v_movrels_b32", GFX1201, wave!(across::move_from), Manual),
        row("v_movreld_b32", GFX1201, wave!(across::move_to), Manual),
        row("v_movrelsd_b32", GFX1201, wave!(across::move_both), Manual),
        row("v_movrelsd_2_b32", GFX1201, wave!(across::move_apart), Manual),
    ],

    // ------------------------------------------------------------ integers
    rows![ALL, Manual, clamped!(|a, b: T| a.wrapping_add(b), a.saturating_add(b)); "v_add_nc_u32 v_add_u32" u32, "v_add_nc_i32 v_add_i32" i32, "v_add_nc_u16 v_add_u16" u16, "v_add_nc_i16 v_add_i16" i16],
    rows![ALL, Manual, clamped!(|a, b: T| a.wrapping_sub(b), a.saturating_sub(b)); "v_sub_nc_u32 v_sub_u32" u32, "v_sub_nc_i32 v_sub_i32" i32, "v_sub_nc_u16 v_sub_u16" u16, "v_sub_nc_i16 v_sub_i16" i16],
    rows![ALL, Manual, clamped!(|a, b: T| b.wrapping_sub(a), b.saturating_sub(a)); "v_subrev_nc_u32 v_subrev_u32" u32, "v_subrev_u16" u16],
    rows![ALL, Manual, clamped!(|a, b: [T; 2]| zip(a, b, T::wrapping_add), zip(a, b, T::saturating_add)); "v_pk_add_u16" u16, "v_pk_add_i16" i16],
    rows![ALL, Manual, clamped!(|a, b: [T; 2]| zip(a, b, T::wrapping_sub), zip(a, b, T::saturating_sub)); "v_pk_sub_u16" u16, "v_pk_sub_i16" i16],
    &[
        row("v_add_co_u32", ALL, lanes!(|a: u32, b: u32| a.overflowing_add(b)), Manual),
        row("v_sub_co_u32", ALL, lanes!(|a: u32, b: u32| a.overflowing_sub(b)), Manual),
        row("v_subrev_co_u32", ALL, lanes!(|a: u32, b: u32| b.overflowing_sub(a)), Manual),
        row("v_add_co_ci_u32 v_addc_co_u32", ALL, lanes!(|a: u32, b: u32, c: bool| add_with(a, b, c)), Manual),
        row("v_sub_co_ci_u32 v_subb_co_u32", ALL, lanes!(|a: u32, b: u32, c: bool| sub_with(a, b, c)), Manual),
        row("v_subrev_co_ci_u32 v_subbrev_co_u32", ALL, lanes!(|a: u32, b: u32, c: bool| sub_with(b, a, c)), Manual),
        row("v_add3_u32", ALL, lanes!(|a: u32, b: u32, c: u32| a.wrapping_add(b).wrapping_add(c)), Manual),
        row("v_add_lshl_u32", ALL, lanes!(|a: u32, b: u32, by: u32| a.wrapping_add(b) << (by & 31)), Manual),
        row("v_lshl_add_u32", ALL, lanes!(|a: u32, by: u32, b: u32| (a << (by & 31)).wrapping_add(b)), Manual),
        // Shifts by 5 to 7 do not shift.
        row("v_lshl_add_u64", CDNA, lanes!(|a: u64, by: u32, b: u64| (a << if by & 7 > 4 { 0 } else { by & 7 }).wrapping_add(b)), Manual),
        row("v_xad_u32", ALL, lanes!(|a: u32, b: u32, c: u32| (a ^ b).wrapping_add(c)), Manual),
        row("v_mul_lo_u32", ALL, lanes!(|a: u32, b: u32| a.wrapping_mul(b)), Manual),
        row("v_mul_lo_u16", ALL, lanes!(|a: u16, b: u16| a.wrapping_mul(b)), Manual),
        row("v_mul_hi_u32", ALL, lanes!(|a: u32, b: u32| ((u64::from(a) * u64::from(b)) >> 32) as u32), Manual),
        row("v_mul_hi_i32", ALL, lanes!(|a: i32, b: i32| ((i64::from(a) * i64::from(b)) >> 32) as i32), Manual),
        row("v_mul_u32_u24", ALL, lanes!(|a: u32, b: u32| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF)), Manual),
        row("v_mul_i32_i24", ALL, lanes!(|a: u32, b: u32| low24(a).wrapping_mul(low24(b))), Manual),
        row("v_mul_hi_u32_u24", ALL, lanes!(|a: u32, b: u32| ((u64::from(a & 0xFF_FFFF) * u64::from(b & 0xFF_FFFF)) >> 32) as u32), Manual),
        row("v_mul_hi_i32_i24", ALL, lanes!(|a: u32, b: u32| ((i64::from(low24(a)) * i64::from(low24(b))) >> 32) as i32), Manual),
        row("v_mad_u32_u24", ALL, lanes!(|a: u32, b: u32, c: u32| (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF).wrapping_add(c)), Manual),
        row("v_mad_i32_i24", ALL, lanes!(|a: u32, b: u32, c: i32| low24(a).wrapping_mul(low24(b)).wrapping_add(c)), Manual),
        row("v_mad_u32_u16", ALL, lanes!(|a: u16, b: u16, c: u32| (u32::from(a) * u32::from(b)).wrapping_add(c)), Manual),
        row("v_mad_i32_i16", ALL, lanes!(|a: i16, b: i16, c: i32| (i32::from(a) * i32::from(b)).wrapping_add(c)), Manual),
        row("v_mad_u16", ALL, lanes!(|a: u16, b: u16, c: u16| a.wrapping_mul(b).wrapping_add(c)), Manual),
        row("v_mad_i16", ALL, lanes!(|a: i16, b: i16, c: i16| a.wrapping_mul(b).wrapping_add(c)), Manual),
        row("v_mad_co_u64_u32 v_mad_u64_u32", ALL, lanes!(|a: u32, b: u32, c: u64| (u64::from(a) * u64::from(b)).overflowing_add(c)), Manual),
        // The mask has the 65th bit of the sum.
        row("v_mad_co_i64_i32 v_mad_i64_i32", ALL, lanes!(|a: i32, b: i32, c: i64| {
            let (sum, over) = (i64::from(a) * i64::from(b)).overflowing_add(c);
            (sum, over != (sum < 0))
        }), Manual),
        row("v_pk_mul_lo_u16", ALL, lanes!(|a: [u16; 2], b: [u16; 2]| zip(a, b, u16::wrapping_mul)), Manual),
        row("v_pk_mad_u16 v_pk_mad_i16", ALL, lanes!(|a: [u16; 2], b: [u16; 2], c: [u16; 2]| zip3(a, b, c, |a, b, c| a.wrapping_mul(b).wrapping_add(c))), Manual),
        row("v_sad_u32", ALL, lanes!(|a: u32, b: u32, c: u32| a.abs_diff(b).wrapping_add(c)), Manual),
        row("v_sad_u16", ALL, lanes!(|a: u32, b: u32, c: u32| (a & 0xFFFF).abs_diff(b & 0xFFFF).wrapping_add((a >> 16).abs_diff(b >> 16)).wrapping_add(c)), Manual),
        row("v_sad_u8", ALL, lanes!(|a: u32, b: u32, c: u32| distance(a, b, false).wrapping_add(c)), Manual),
        row("v_sad_hi_u8", ALL, lanes!(|a: u32, b: u32, c: u32| (distance(a, b, false) << 16).wrapping_add(c)), Manual),
        row("v_msad_u8", ALL, lanes!(|a: u32, b: u32, c: u32| distance(a, b, true).wrapping_add(c)), Manual),
        row("v_qsad_pk_u16_u8", ALL, lanes!(|a: u64, b: u32, c: u64| distances(a, b, c, false)), Manual),
        row("v_mqsad_pk_u16_u8", ALL, lanes!(|a: u64, b: u32, c: u64| distances(a, b, c, true)), Manual),
        row("v_lerp_u8", ALL, lanes!(|a: u32, b: u32, up: u32| means(a, b, up)), Manual),
        row("v_ashr_pk_i8_i32", GFX950, lanes!(|a: i32, b: i32, by: u32| pair(clipped(a >> (by & 31), -128, 127) & 0xFF, clipped(b >> (by & 31), -128, 127) & 0xFF, 8) as u32), Manual),
        row("v_ashr_pk_u8_i32", GFX950, lanes!(|a: i32, b: i32, by: u32| pair(clipped(a >> (by & 31), 0, 255), clipped(b >> (by & 31), 0, 255), 8) as u32), Manual),
        row("v_sat_pk_u8_i16", ALL, lanes!(|a: [i16; 2]| { let [a, b] = a.map(|x| clipped(x.into(), 0, 255)); pair(a, b, 8) as u32 }), Manual),
    ],
    rows![ALL, Manual, lanes!(|a: T, b: T| a.min(b)); "v_min_u32" u32, "v_min_i32" i32, "v_min_u16" u16, "v_min_i16" i16],
    rows![ALL, Manual, lanes!(|a: T, b: T| a.max(b)); "v_max_u32" u32, "v_max_i32" i32, "v_max_u16" u16, "v_max_i16" i16],
    rows![ALL, Manual, lanes!(|a: [T; 2], b: [T; 2]| zip(a, b, T::min)); "v_pk_min_u16" u16, "v_pk_min_i16" i16],
    rows![ALL, Manual, lanes!(|a: [T; 2], b: [T; 2]| zip(a, b, T::max)); "v_pk_max_u16" u16, "v_pk_max_i16" i16],
    rows![ALL, Manual, lanes!(|a: T, b: T, c: T| a.min(b).min(c)); "v_min3_u32" u32, "v_min3_i32" i32, "v_min3_u16" u16, "v_min3_i16" i16],
    rows![ALL, Manual, lanes!(|a: T, b: T, c: T| a.max(b).max(c)); "v_max3_u32" u32, "v_max3_i32" i32, "v_max3_u16" u16, "v_max3_i16" i16],
    rows![ALL, Manual, lanes!(|a: T, b: T, c: T| a.min(b).max(a.max(b).min(c))); "v_med3_u32" u32, "v_med3_i32" i32, "v_med3_u16" u16, "v_med3_i16" i16],
    rows![GFX1201, Manual, lanes!(|a: T, b: T, c: T| a.min(b).max(c)); "v_minmax_u32" u32, "v_minmax_i32" i32],
    rows![GFX1201, Manual, lanes!(|a: T, b: T, c: T| a.max(b).min(c)); "v_maxmin_u32" u32, "v_maxmin_i32" i32],
    ints!(v_cmp "ne" "u32" u32), ints!(v_cmp "ne" "i32" i32), ints!(v_cmp "ne" "u16" u16), ints!(v_cmp "ne" "i16" i16),
    ints!(v_cmp "ne" "u64" u64), ints!(v_cmp "ne" "i64" i64),

    // ------------------------------------------------------------ floats
    rows![ALL, Manual, lanes!(|m, a: T, b: T| add(m, a, b)); "v_add_f32" f32, "v_add_f16" F16, "v_add_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T, b: T| add(m, a, neg(b))); "v_sub_f32" f32, "v_sub_f16" F16],
    rows![ALL, Manual, lanes!(|m, a: T, b: T| add(m, neg(a), b)); "v_subrev_f32" f32, "v_subrev_f16" F16],
    rows![ALL, Manual, lanes!(|m, a: T, b: T| mul(m, a, b)); "v_mul_f32" f32, "v_mul_f16" F16, "v_mul_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T, b: T, c: T| fma(m, a, b, c)); "v_fma_f32 v_fmaak_f32 v_fmamk_f32" f32, "v_fma_f16 v_fmaak_f16 v_fmamk_f16" F16, "v_fma_f64" f64],
    rows![ALL, Manual, lanes!(|m, d: T, a: T, b: T| fma(m, a, b, d)); "v_fmac_f32" f32, "v_fmac_f16" F16, "v_fmac_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: [T; 2], b: [T; 2]| zip(a, b, |a, b| add(m, a, b))); "v_pk_add_f16" F16, "v_pk_add_f32" f32],
    rows![ALL, Manual, lanes!(|m, a: [T; 2], b: [T; 2]| zip(a, b, |a, b| mul(m, a, b))); "v_pk_mul_f16" F16, "v_pk_mul_f32" f32],
    rows![ALL, Manual, lanes!(|m, a: [T; 2], b: [T; 2], c: [T; 2]| zip3(a, b, c, |a, b, c| fma(m, a, b, c))); "v_pk_fma_f16" F16, "v_pk_fma_f32" f32],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| add(m, a, b)); "s_add_f32" f32, "s_add_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| add(m, a, neg(b))); "s_sub_f32" f32, "s_sub_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| mul(m, a, b)); "s_mul_f32" f32, "s_mul_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, d: T, a: T, b: T| fma(m, a, b, d)); "s_fmac_f32" f32, "s_fmac_f16" F16],
    &[
        row("s_fmaak_f32 s_fmamk_f32", GFX1201, scalar!(|m, a: f32, b: f32, c: f32| fma(m, a, b, c)), Manual),
        row("v_pk_fmac_f16", ALL, lanes!(|m, d: [F16; 2], a: [F16; 2], b: [F16; 2]| zip3(a, b, d, |a, b, d| fma(m, a, b, d))), Manual),
        row("v_mul_dx9_zero_f32 v_mul_legacy_f32", ALL, lanes!(|m, a: f32, b: f32| mul_zero_wins(m, a, b)), Manual),
        // `op_sel_hi` says which operands are f16.
        row("v_fma_mix_f32", ALL, lanes!(|m, a: [u16; 2], b: [u16; 2], c: [u16; 2], halves: u32| {
            fma(m, convert::mixed(m, a, halves & 1), convert::mixed(m, b, halves & 2), convert::mixed(m, c, halves & 4))
        }).fields(&["op_sel_hi"]), Copied("gfx1201")),
        row("v_fma_mixlo_f16 v_fma_mixhi_f16", ALL, lanes!(|a: [u16; 2], b: [u16; 2], c: [u16; 2], halves: u32| {
            let m = Mode::DEFAULT;
            fma_half(convert::mixed(m, a, halves & 1), convert::mixed(m, b, halves & 2), convert::mixed(m, c, halves & 4))
        }).fields(&["op_sel_hi"]), Copied("gfx1201")),
    ],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T| max(m, Number, a, b)); "v_max_num_f32" f32, "v_max_num_f16" F16, "v_max_num_f64" f64],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T| min(m, Number, a, b)); "v_min_num_f32" f32, "v_min_num_f16" F16, "v_min_num_f64" f64],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| max(m, Number, max(m, Number, a, b), c)); "v_max3_num_f32" f32, "v_max3_num_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| min(m, Number, min(m, Number, a, b), c)); "v_min3_num_f32" f32, "v_min3_num_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| med3(m, Number, a, b, c)); "v_med3_num_f32" f32, "v_med3_num_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| max(m, Number, min(m, Number, a, b), c)); "v_minmax_num_f32" f32, "v_minmax_num_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| min(m, Number, max(m, Number, a, b), c)); "v_maxmin_num_f32" f32, "v_maxmin_num_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| max(m, Number, a, b)); "s_max_num_f32" f32, "s_max_num_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| min(m, Number, a, b)); "s_min_num_f32" f32, "s_min_num_f16" F16],
    // CDNA: the IEEE bit is set in every kernel. Two quiet NaNs give the first, where the guide has
    // the second (measured on gfx942 for f32 and f16).
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T| max(m, Signals, a, b)); "v_max_f32" f32, "v_max_f16" F16, "v_max_f64" f64],
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T| min(m, Signals, a, b)); "v_min_f32" f32, "v_min_f16" F16, "v_min_f64" f64],
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T, c: T| max(m, Signals, max(m, Signals, a, b), c)); "v_max3_f32" f32, "v_max3_f16" F16],
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T, c: T| min(m, Signals, min(m, Signals, a, b), c)); "v_min3_f32" f32, "v_min3_f16" F16],
    rows![CDNA, Copied("gfx942"), lanes!(|m, a: T, b: T, c: T| med3(m, Signals, a, b, c)); "v_med3_f32" f32, "v_med3_f16" F16],
    &[
        row("v_pk_max_num_f16", GFX1201, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| max(m, Number, a, b))), Manual),
        row("v_pk_min_num_f16", GFX1201, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| min(m, Number, a, b))), Manual),
        row("v_pk_max_f16", CDNA, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| max(m, Signals, a, b))), Copied("gfx942")),
        row("v_pk_min_f16", CDNA, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| min(m, Signals, a, b))), Copied("gfx942")),
        row("v_pk_maximum_f16", GFX1201, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| max(m, Propagates, a, b))), Manual),
        row("v_pk_minimum_f16", GFX1201, lanes!(|m, a: [F16; 2], b: [F16; 2]| zip(a, b, |a, b| min(m, Propagates, a, b))), Manual),
        row("v_pk_maximum3_f16", GFX950, lanes!(|m, a: [F16; 2], b: [F16; 2], c: [F16; 2]| zip3(a, b, c, |a, b, c| max(m, Propagates, max(m, Propagates, a, b), c))), Copied("gfx1201")),
        row("v_pk_minimum3_f16", GFX950, lanes!(|m, a: [F16; 2], b: [F16; 2], c: [F16; 2]| zip3(a, b, c, |a, b, c| min(m, Propagates, min(m, Propagates, a, b), c))), Copied("gfx1201")),
    ],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T| max(m, Propagates, a, b)); "v_maximum_f32" f32, "v_maximum_f16" F16, "v_maximum_f64" f64],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T| min(m, Propagates, a, b)); "v_minimum_f32" f32, "v_minimum_f16" F16, "v_minimum_f64" f64],
    rows![ALL, Copied("gfx1201"), lanes!(|m, a: T, b: T, c: T| max(m, Propagates, max(m, Propagates, a, b), c)); "v_maximum3_f32" f32, "v_maximum3_f16" F16],
    rows![ALL, Copied("gfx1201"), lanes!(|m, a: T, b: T, c: T| min(m, Propagates, min(m, Propagates, a, b), c)); "v_minimum3_f32" f32, "v_minimum3_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| max(m, Propagates, min(m, Propagates, a, b), c)); "v_minimummaximum_f32" f32, "v_minimummaximum_f16" F16],
    rows![GFX1201, Manual, lanes!(|m, a: T, b: T, c: T| min(m, Propagates, max(m, Propagates, a, b), c)); "v_maximumminimum_f32" f32, "v_maximumminimum_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| max(m, Propagates, a, b)); "s_maximum_f32" f32, "s_maximum_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T, b: T| min(m, Propagates, a, b)); "s_minimum_f32" f32, "s_minimum_f16" F16],
    rows![ALL, Manual, lanes!(|m, a: T| whole(m, a, f64::ceil)); "v_ceil_f32" f32, "v_ceil_f16" F16, "v_ceil_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| whole(m, a, f64::floor)); "v_floor_f32" f32, "v_floor_f16" F16, "v_floor_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| whole(m, a, f64::trunc)); "v_trunc_f32" f32, "v_trunc_f16" F16, "v_trunc_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| whole(m, a, f64::round_ties_even)); "v_rndne_f32" f32, "v_rndne_f16" F16, "v_rndne_f64" f64],
    rows![GFX1201, Manual, scalar!(|m, a: T| whole(m, a, f64::ceil)); "s_ceil_f32" f32, "s_ceil_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T| whole(m, a, f64::floor)); "s_floor_f32" f32, "s_floor_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T| whole(m, a, f64::trunc)); "s_trunc_f32" f32, "s_trunc_f16" F16],
    rows![GFX1201, Manual, scalar!(|m, a: T| whole(m, a, f64::round_ties_even)); "s_rndne_f32" f32, "s_rndne_f16" F16],
    rows![ALL, Manual, lanes!(|a: T| fract(a)); "v_fract_f32" f32, "v_fract_f16" F16, "v_fract_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| frexp(m, a).0); "v_frexp_mant_f32" f32, "v_frexp_mant_f16" F16, "v_frexp_mant_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| frexp(m, a).1); "v_frexp_exp_i32_f32" f32, "v_frexp_exp_i32_f64" f64],
    &[row("v_frexp_exp_i16_f16", ALL, lanes!(|m, a: F16| frexp(m, a).1 as i16), Manual)],
    rows![ALL, Manual, lanes!(|m, a: T, by: i32| ldexp(m, a, by)); "v_ldexp_f32" f32, "v_ldexp_f64" f64],
    &[row("v_ldexp_f16", ALL, lanes!(|m, a: F16, by: i16| ldexp(m, a, by.into())), Manual)],
    floats!(v_cmp "f32" f32), floats!(v_cmp "f16" F16), floats!(v_cmp "f64" f64),
    rows![ALL, Manual, lanes!(|a: T, wanted: u32| is_class(a, wanted)).any_mode(); "v_cmp_class_f32" f32, "v_cmp_class_f64" f64],
    rows![GFX1201, Manual, lanes!(|a: T, wanted: u32| is_class(a, wanted)).any_mode(); "v_cmpx_class_f32" f32, "v_cmpx_class_f64" f64],
    rows![CDNA, Manual, lanes!(|a: T, wanted: u32| twice(is_class(a, wanted))).any_mode(); "v_cmpx_class_f32" f32, "v_cmpx_class_f64" f64],
    &[
        row("v_cmp_class_f16", ALL, lanes!(|a: F16, wanted: u16| is_class(a, wanted.into())).any_mode(), Manual),
        row("v_cmpx_class_f16", GFX1201, lanes!(|a: F16, wanted: u16| is_class(a, wanted.into())).any_mode(), Manual),
        row("v_cmpx_class_f16", CDNA, lanes!(|a: F16, wanted: u16| twice(is_class(a, wanted.into()))).any_mode(), Manual),
    ],

    // ------------------------------------------------------------ division, roots and logarithms
    &[
        // One unit on every chip we asked, whatever MODE says.
        row("v_rcp_f32 v_rcp_iflag_f32", ALL, lanes!(|a: f32| rcp(a)).any_mode(), Copied("gfx942")),
        row("v_rsq_f32", ALL, lanes!(|a: f32| rsq(a)).any_mode(), Copied("gfx942")),
        row("v_sqrt_f32", ALL, lanes!(|a: f32| sqrt(a)).any_mode(), Copied("gfx942")),
        row("v_exp_f32 v_exp_legacy_f32", ALL, lanes!(|a: f32| exp2(a)).any_mode(), Copied("gfx942")),
        row("v_log_f32", ALL, lanes!(|a: f32| log2(a)).any_mode(), Copied("gfx942")),
        row("v_log_legacy_f32", GFX950, lanes!(|a: f32| log2_legacy(a)).any_mode(), Assumed("v_log_f32 with the least number for minus infinity")),
        row("v_rcp_f16", ALL, lanes!(|a: F16| half(a, f64::recip)), Copied("gfx942")),
        row("v_rsq_f16", ALL, lanes!(|a: F16| half(a, |x| x.sqrt().recip())), Copied("gfx942")),
        row("v_sqrt_f16", ALL, lanes!(|a: F16| half(a, f64::sqrt)), Copied("gfx942")),
        row("v_exp_f16", ALL, lanes!(|a: F16| half(a, f64::exp2)), Copied("gfx942")),
        row("v_log_f16", ALL, lanes!(|a: F16| half(a, f64::log2)), Copied("gfx942")),
        row("v_s_rcp_f32", GFX1201, scalar!(|a: f32| rcp(a)).any_mode(), Assumed("as v_rcp_f32")),
        row("v_s_rsq_f32", GFX1201, scalar!(|a: f32| rsq(a)).any_mode(), Assumed("as v_rsq_f32")),
        row("v_s_sqrt_f32", GFX1201, scalar!(|a: f32| sqrt(a)).any_mode(), Assumed("as v_sqrt_f32")),
        row("v_s_exp_f32", GFX1201, scalar!(|a: f32| exp2(a)).any_mode(), Assumed("as v_exp_f32")),
        row("v_s_log_f32", GFX1201, scalar!(|a: f32| log2(a)).any_mode(), Assumed("as v_log_f32")),
        row("v_s_rcp_f16", GFX1201, scalar!(|a: F16| half(a, f64::recip)), Assumed("as v_rcp_f16")),
        row("v_s_rsq_f16", GFX1201, scalar!(|a: F16| half(a, |x| x.sqrt().recip())), Assumed("as v_rsq_f16")),
        row("v_s_sqrt_f16", GFX1201, scalar!(|a: F16| half(a, f64::sqrt)), Assumed("as v_sqrt_f16")),
        row("v_s_exp_f16", GFX1201, scalar!(|a: F16| half(a, f64::exp2)), Assumed("as v_exp_f16")),
        row("v_s_log_f16", GFX1201, scalar!(|a: F16| half(a, f64::log2)), Assumed("as v_log_f16")),
        // The other chips only come near: refused there.
        row("v_rcp_f64", GFX950, lanes!(|a: f64| settle(a.recip(), [a])), Assumed("the nearest")),
        row("v_rsq_f64", GFX950, lanes!(|a: f64| settle(a.sqrt().recip(), [a])), Assumed("the nearest, rounded twice")),
        row("v_sqrt_f64", GFX950, lanes!(|a: f64| settle(a.sqrt(), [a])), Assumed("the nearest")),
        row("v_div_fixup_f16", ALL, lanes!(|a: F16, den: F16, num: F16| fixup_half(a, den, num)), Manual),
    ],
    // (How they round under another MODE is not known.)
    rows![ALL, Copied("gfx942"), lanes!(|m, a: T, den: T, num: T| scale(m, a, den, num)).only(Mode::SUBNORMALS); "v_div_scale_f32" f32, "v_div_scale_f64" f64],
    rows![ALL, Copied("gfx942"), lanes!(|m, a: T, b: T, c: T, back: bool| fmas(m, a, b, c, back)).only(Mode::SUBNORMALS); "v_div_fmas_f32" f32, "v_div_fmas_f64" f64],
    rows![ALL, Copied("gfx942"), lanes!(|m, a: T, den: T, num: T| fixup(m, a, den, num)).only(Mode::SUBNORMALS); "v_div_fixup_f32" f32, "v_div_fixup_f64" f64],

    // ------------------------------------------------------------ conversions
    rows![ALL, Manual, lanes!(|m, a: T| read(m, a) as i32); "v_cvt_i32_f32" f32, "v_cvt_i32_f64" f64],
    rows![ALL, Manual, lanes!(|m, a: T| read(m, a) as u32); "v_cvt_u32_f32" f32, "v_cvt_u32_f64" f64],
    &[
        row("v_cvt_i16_f16", ALL, lanes!(|m, a: F16| read(m, a).wide() as i16), Manual),
        row("v_cvt_u16_f16", ALL, lanes!(|m, a: F16| read(m, a).wide() as u16), Manual),
        row("s_cvt_i32_f32", GFX1201, scalar!(|m, a: f32| read(m, a) as i32), Manual),
        row("s_cvt_u32_f32", GFX1201, scalar!(|m, a: f32| read(m, a) as u32), Manual),
        row("v_cvt_floor_i32_f32 v_cvt_flr_i32_f32", ALL, lanes!(|a: f32| floor(a, 0.0)), Copied("gfx942")),
        row("v_cvt_nearest_i32_f32 v_cvt_rpi_i32_f32", ALL, lanes!(|a: f32| floor(a, 0.5)), Copied("gfx942")),
        row("v_cvt_f16_i16", ALL, lanes!(|m, a: i16| convert::whole::<F16>(m, a.into())), Manual),
        row("v_cvt_f16_u16", ALL, lanes!(|m, a: u16| convert::whole::<F16>(m, a.into())), Manual),
        row("v_cvt_f32_i32", ALL, lanes!(|m, a: i32| convert::whole::<f32>(m, a.into())), Manual),
        row("v_cvt_f32_u32", ALL, lanes!(|m, a: u32| convert::whole::<f32>(m, a.into())), Manual),
        row("v_cvt_f64_i32", ALL, lanes!(|a: i32| f64::from(a)).any_mode(), Manual),
        row("v_cvt_f64_u32", ALL, lanes!(|a: u32| f64::from(a)).any_mode(), Manual),
        row("s_cvt_f32_i32", GFX1201, scalar!(|m, a: i32| convert::whole::<f32>(m, a.into())), Manual),
        row("s_cvt_f32_u32", GFX1201, scalar!(|m, a: u32| convert::whole::<f32>(m, a.into())), Manual),
        row("v_cvt_f32_ubyte0", ALL, lanes!(|a: u32| (a & 0xFF) as f32).any_mode(), Manual),
        row("v_cvt_f32_ubyte1", ALL, lanes!(|a: u32| (a >> 8 & 0xFF) as f32).any_mode(), Manual),
        row("v_cvt_f32_ubyte2", ALL, lanes!(|a: u32| (a >> 16 & 0xFF) as f32).any_mode(), Manual),
        row("v_cvt_f32_ubyte3", ALL, lanes!(|a: u32| (a >> 24) as f32).any_mode(), Manual),
        row("v_cvt_off_f32_i4", ALL, lanes!(|a: u32| ((a << 28) as i32 >> 28) as f32 / 16.0).any_mode(), Manual),
        row("v_cvt_i32_i16", GFX1201, lanes!(|a: i16| i32::from(a)), Manual),
        row("v_cvt_u32_u16", GFX1201, lanes!(|a: u16| u32::from(a)), Manual),
        row("v_cvt_pk_i16_i32", ALL, lanes!(|a: i32, b: i32| [clipped(a, -32768, 32767) as u16, clipped(b, -32768, 32767) as u16]), Manual),
        row("v_cvt_pk_u16_u32", ALL, lanes!(|a: u32, b: u32| [a.min(0xFFFF) as u16, b.min(0xFFFF) as u16]), Manual),
        row("v_cvt_pk_norm_i16_f32 v_cvt_pknorm_i16_f32", ALL, lanes!(|a: f32, b: f32| [part(a, true, 32767.0) as i16, part(b, true, 32767.0) as i16]), Copied("gfx942")),
        row("v_cvt_pk_norm_u16_f32 v_cvt_pknorm_u16_f32", ALL, lanes!(|a: f32, b: f32| [part(a, false, 65535.0) as u16, part(b, false, 65535.0) as u16]), Copied("gfx942")),
        row("v_cvt_pk_norm_i16_f16 v_cvt_pknorm_i16_f16", ALL, lanes!(|a: F16, b: F16| [part(a, true, 32767.0) as i16, part(b, true, 32767.0) as i16]), Assumed("as from f32")),
        row("v_cvt_pk_norm_u16_f16 v_cvt_pknorm_u16_f16", ALL, lanes!(|a: F16, b: F16| [part(a, false, 65535.0) as u16, part(b, false, 65535.0) as u16]), Assumed("as from f32")),
        row("v_cvt_norm_i16_f16", ALL, lanes!(|a: F16| part(a, true, 32767.0) as i16), Assumed("as from f32")),
        row("v_cvt_norm_u16_f16", ALL, lanes!(|a: F16| part(a, false, 65535.0) as u16), Assumed("as from f32")),
        row("v_cvt_pk_u8_f32", ALL, lanes!(|a: f32, at: u32, rest: u32| {
            let shift = 8 * (at & 3);
            rest & !(0xFF << shift) | u32::from(a.round_ties_even() as u8) << shift
        }), Manual),
        row("v_cvt_f16_f32", ALL, lanes!(|m, a: f32| to::<f32, F16>(m, a)), Manual),
        row("v_cvt_f32_f16", ALL, lanes!(|m, a: F16| to::<F16, f32>(m, a)), Manual),
        row("v_cvt_f32_f64", ALL, lanes!(|m, a: f64| to::<f64, f32>(m, a)), Manual),
        row("v_cvt_f64_f32", ALL, lanes!(|m, a: f32| to::<f32, f64>(m, a)), Manual),
        row("s_cvt_f16_f32", GFX1201, scalar!(|m, a: f32| to::<f32, F16>(m, a)), Manual),
        row("s_cvt_f32_f16", GFX1201, scalar!(|m, a: F16| to::<F16, f32>(m, a)), Manual),
        row("s_cvt_hi_f32_f16", GFX1201, scalar!(|m, a: [F16; 2]| to::<F16, f32>(m, a[1])), Manual),
        row("v_cvt_pk_f16_f32", GFX950, lanes!(|m, a: f32, b: f32| [to::<f32, F16>(m, a), to(m, b)]), Manual),
        row("v_cvt_pk_rtz_f16_f32 v_cvt_pkrtz_f16_f32", ALL, lanes!(|m, a: f32, b: f32| [toward_zero(m, a), toward_zero(m, b)]), Manual),
        row("s_cvt_pk_rtz_f16_f32", GFX1201, scalar!(|m, a: f32, b: f32| [toward_zero(m, a), toward_zero(m, b)]), Manual),
        row("v_cvt_f32_bf16", GFX950, lanes!(|a: Bf16| to::<Bf16, f32>(Mode::DEFAULT, a)), Assumed("a NaN comes out quieted")),
        row("v_cvt_pk_bf16_f32", GFX950, lanes!(|m, a: f32, b: f32| [to::<f32, Bf16>(m, a), to(m, b)]).only(Mode::SUBNORMALS), Assumed("rounding and NaNs as for f16")),
        row("v_cvt_sr_f16_f32", GFX950, lanes!(|a: f32, noise: u32| with_noise::<F16>(a, noise)).keeps(), Manual),
        row("v_cvt_sr_bf16_f32", GFX950, lanes!(|a: f32, noise: u32| with_noise::<Bf16>(a, noise)).keeps(), Manual),
        row("v_pack_b32_f16", ALL, lanes!(|a: F16, b: F16| [settle(a, [a]), settle(b, [b])]), Copied("gfx1201")),
    ],
    unscaled!(GFX1201, E4M3, E5M2), unscaled!(GFX942, E4M3_FNUZ, E5M2_FNUZ), unscaled!(GFX950, E4M3, E5M2),
    bytes![GFX950, Manual, E4M3, E5M2;
        lanes!(|m, a: u8, by: u32| up::<f32>(m, F, a.into(), by)); "v_cvt_scalef32_f32_fp8" "v_cvt_scalef32_f32_bf8",
        lanes!(|m, a: u8, by: u32| up::<F16>(m, F, a.into(), by)).keeps(); "v_cvt_scalef32_f16_fp8" "v_cvt_scalef32_f16_bf8",
        lanes!(|m, a: u16, by: u32| two(a, 8).map(|a| up::<f32>(m, F, a, by))); "v_cvt_scalef32_pk_f32_fp8" "v_cvt_scalef32_pk_f32_bf8",
        lanes!(|m, a: u16, by: u32| two(a, 8).map(|a| up::<F16>(m, F, a, by))); "v_cvt_scalef32_pk_f16_fp8" "v_cvt_scalef32_pk_f16_bf8",
        lanes!(|m, a: u16, by: u32| two(a, 8).map(|a| up::<Bf16>(m, F, a, by))); "v_cvt_scalef32_pk_bf16_fp8" "v_cvt_scalef32_pk_bf16_bf8",
        lanes!(|m, a: f32, b: f32, by: u32| pair(down(m, F, a, by), down(m, F, b, by), 8) as u32); "v_cvt_scalef32_pk_fp8_f32" "v_cvt_scalef32_pk_bf8_f32",
        lanes!(|m, a: [F16; 2], by: u32| pair(down(m, F, a[0], by), down(m, F, a[1], by), 8) as u32); "v_cvt_scalef32_pk_fp8_f16" "v_cvt_scalef32_pk_bf8_f16",
        lanes!(|m, a: [Bf16; 2], by: u32| pair(down(m, F, a[0], by), down(m, F, a[1], by), 8) as u32); "v_cvt_scalef32_pk_fp8_bf16" "v_cvt_scalef32_pk_bf8_bf16",
        lanes!(|m, a: f32, noise: u32, by: u32| down_with_noise(m, F, a, noise, by)); "v_cvt_scalef32_sr_fp8_f32" "v_cvt_scalef32_sr_bf8_f32",
        lanes!(|m, a: F16, noise: u32, by: u32| down_with_noise(m, F, a, noise, by)); "v_cvt_scalef32_sr_fp8_f16" "v_cvt_scalef32_sr_bf8_f16",
        lanes!(|m, a: Bf16, noise: u32, by: u32| down_with_noise(m, F, a, noise, by)); "v_cvt_scalef32_sr_fp8_bf16" "v_cvt_scalef32_sr_bf8_bf16",
    ],
    &[
        row("v_cvt_scalef32_pk_f32_fp4", GFX950, small(lanes!(|m, a: u8, by: u32| two(a.into(), 4).map(|a| up::<f32>(m, E2M1, a, by)))), Manual),
        row("v_cvt_scalef32_pk_f16_fp4", GFX950, small(lanes!(|m, a: u8, by: u32| two(a.into(), 4).map(|a| up::<F16>(m, E2M1, a, by)))), Manual),
        row("v_cvt_scalef32_pk_bf16_fp4", GFX950, small(lanes!(|m, a: u8, by: u32| two(a.into(), 4).map(|a| up::<Bf16>(m, E2M1, a, by)))), Manual),
        row("v_cvt_scalef32_pk_fp4_f32", GFX950, small(lanes!(|m, a: f32, b: f32, by: u32| pair(down(m, E2M1, a, by), down(m, E2M1, b, by), 4) as u32)), Manual),
        row("v_cvt_scalef32_pk_fp4_f16", GFX950, small(lanes!(|m, a: [F16; 2], by: u32| pair(down(m, E2M1, a[0], by), down(m, E2M1, a[1], by), 4) as u32)), Manual),
        row("v_cvt_scalef32_pk_fp4_bf16", GFX950, small(lanes!(|m, a: [Bf16; 2], by: u32| pair(down(m, E2M1, a[0], by), down(m, E2M1, a[1], by), 4) as u32)), Manual),
    ],
    rows![GFX950, Manual, small(lanes!(|m, a: [T; 2], noise: u32, by: u32| {
        let [lo, hi] = [(a[0], noise), (a[1], next_noise(noise))].map(|(a, noise)| down_with_noise(m, E2M1, a, noise, by));
        pair(lo, hi, 4) as u32
    })); "v_cvt_scalef32_sr_pk_fp4_f32" f32, "v_cvt_scalef32_sr_pk_fp4_f16" F16, "v_cvt_scalef32_sr_pk_fp4_bf16" Bf16],
    sixes!["fp6" E2M3, "bf6" E3M2],
];

/// The instructions that were compared with a chip, bit for bit, on tens of thousands of inputs each:
/// the captures that the tests replay, and those of the old repository's `tests/hw`.
pub static MEASURED: &[(&str, &str)] = &[
    ("gfx1201", "\
        s_abs_i32 s_add_co_ci_u32 s_add_co_i32 s_add_co_u32 s_add_f32 s_add_nc_u64 s_addk_co_i32 s_and_b32 \
        s_and_b64 s_and_not1_b32 s_and_not1_saveexec_b32 s_and_saveexec_b32 s_and_saveexec_b64 s_ashr_i32 \
        s_ashr_i64 s_bfe_i32 s_bfm_b32 s_bitcmp0_b32 s_bitcmp1_b32 s_cmov_b32 s_cmp_eq_f32 s_cmp_eq_i32 \
        s_cmp_eq_u32 s_cmp_eq_u64 s_cmp_ge_f32 s_cmp_ge_i32 s_cmp_ge_u32 s_cmp_gt_f32 s_cmp_gt_i32 s_cmp_gt_u32 \
        s_cmp_le_f32 s_cmp_le_i32 s_cmp_le_u32 s_cmp_lg_f32 s_cmp_lg_u32 s_cmp_lg_u64 s_cmp_lt_f32 s_cmp_lt_i32 \
        s_cmp_lt_u32 s_cmp_neq_f32 s_cselect_b32 s_ctz_i32_b32 s_cvt_f32_i32 s_cvt_f32_u32 s_cvt_i32_f32 \
        s_cvt_u32_f32 s_fmaak_f32 s_fmac_f32 s_fmamk_f32 s_lshl2_add_u32 s_lshl_b32 s_lshl_b64 s_lshr_b32 \
        s_lshr_b64 s_max_i32 s_max_u32 s_min_i32 s_min_u32 s_mov_b32 s_mov_b64 s_movk_i32 s_mul_f32 s_mul_hi_i32 \
        s_mul_hi_u32 s_mul_i32 s_mul_u64 s_mulk_i32 s_or_b32 s_or_b64 s_or_saveexec_b32 s_or_saveexec_b64 \
        s_sext_i32_i16 s_sub_co_ci_u32 s_sub_co_i32 s_sub_co_u32 s_sub_f32 s_sub_nc_u64 s_trunc_f32 s_xor_b32 \
        v_add3_u32 v_add_co_ci_u32 v_add_co_u32 v_add_f16 v_add_f32 v_add_f64 v_add_lshl_u32 v_add_nc_i32 \
        v_add_nc_u16 v_add_nc_u32 v_alignbit_b32 v_alignbyte_b32 v_and_b32 v_and_or_b32 v_ashrrev_i16 \
        v_ashrrev_i32 v_bfe_i32 v_bfe_u32 v_bfi_b32 v_ceil_f32 v_cmp_class_f32 v_cmp_eq_f32 v_cmp_eq_f64 \
        v_cmp_eq_u16 v_cmp_eq_u32 v_cmp_eq_u64 v_cmp_ge_i32 v_cmp_ge_u32 v_cmp_gt_f32 v_cmp_gt_i32 v_cmp_gt_u16 \
        v_cmp_gt_u32 v_cmp_gt_u64 v_cmp_le_i32 v_cmp_le_u32 v_cmp_lt_f32 v_cmp_lt_i32 v_cmp_lt_u16 v_cmp_lt_u32 \
        v_cmp_lt_u64 v_cmp_ne_u32 v_cmp_ne_u64 v_cmp_ngt_f32 v_cmp_nlg_f32 v_cmp_nlt_f32 v_cmp_o_f16 v_cmp_o_f32 \
        v_cmp_u_f16 v_cmp_u_f32 v_cmpx_lt_u32 v_cndmask_b16 v_cndmask_b32 v_cvt_f16_f32 v_cvt_f16_i16 \
        v_cvt_f32_bf8 v_cvt_f32_f16 v_cvt_f32_f64 v_cvt_f32_fp8 v_cvt_f32_i32 v_cvt_f32_u32 v_cvt_f32_ubyte0 \
        v_cvt_f64_f32 v_cvt_i32_f32 v_cvt_pk_bf8_f32 v_cvt_pk_f32_bf8 v_cvt_pk_f32_fp8 v_cvt_pk_fp8_f32 \
        v_cvt_pk_rtz_f16_f32 v_cvt_u32_f32 v_div_fixup_f32 v_div_fixup_f64 v_div_fmas_f32 v_div_fmas_f64 \
        v_div_scale_f32 v_div_scale_f64 v_exp_f16 v_exp_f32 v_floor_f32 v_fma_f16 v_fma_f32 v_fma_f64 \
        v_fma_mix_f32 v_fma_mixhi_f16 v_fma_mixlo_f16 v_fmaak_f32 v_fmac_f32 v_fmamk_f32 v_frexp_exp_i32_f32 \
        v_frexp_mant_f32 v_ldexp_f32 v_log_f16 v_log_f32 v_lshl_add_u32 v_lshl_or_b32 v_lshlrev_b16 \
        v_lshlrev_b32 v_lshlrev_b64 v_lshrrev_b16 v_lshrrev_b32 v_lshrrev_b64 v_mad_co_u64_u32 v_mad_u32_u16 \
        v_mad_u32_u24 v_max3_num_f32 v_max_i32 v_max_num_f16 v_max_num_f32 v_max_num_f64 v_max_u32 \
        v_maximum3_f32 v_mbcnt_lo_u32_b32 v_med3_i32 v_med3_num_f32 v_min3_num_f32 v_min_i32 v_min_num_f32 \
        v_min_num_f64 v_minimum3_f32 v_minmax_i32 v_minmax_num_f32 v_mov_b32 v_mul_dx9_zero_f32 v_mul_f32 \
        v_mul_f64 v_mul_hi_u32 v_mul_i32_i24 v_mul_lo_u32 v_mul_u32_u24 v_not_b32 v_or3_b32 v_or_b32 \
        v_pack_b32_f16 v_perm_b32 v_permlane16_b32 v_permlanex16_b32 v_pk_lshlrev_b16 v_pk_mul_f16 v_rcp_f16 \
        v_rcp_f32 v_rcp_iflag_f32 v_readfirstlane_b32 v_readlane_b32 v_rndne_f32 v_rsq_f16 v_rsq_f32 v_s_rcp_f32 \
        v_sqrt_f16 v_sqrt_f32 v_sub_co_ci_u32 v_sub_co_u32 v_sub_f32 v_sub_nc_u32 v_subrev_co_ci_u32 \
        v_subrev_f32 v_subrev_nc_u32 v_trunc_f32 v_writelane_b32 v_xad_u32 v_xor_b32"),
    ("gfx942", "\
        v_cvt_f32_fp8 v_cvt_flr_i32_f32 v_cvt_pknorm_i16_f32 v_cvt_pknorm_u16_f32 v_cvt_rpi_i32_f32 \
        v_cvt_sr_bf8_f32 v_cvt_sr_fp8_f32 v_div_fixup_f32 v_div_fmas_f32 v_div_scale_f32 v_exp_f16 v_exp_f32 \
        v_fma_mix_f32 v_fma_mixhi_f16 v_fma_mixlo_f16 v_fract_f32 v_lerp_u8 v_log_f16 v_log_f32 v_max3_f32 \
        v_max_f16 v_max_f32 v_med3_f32 v_min3_f32 v_min_f16 v_min_f32 v_msad_u8 v_pk_add_f16 v_pk_fma_f16 \
        v_pk_max_f16 v_pk_min_f16 v_pk_mul_f16 v_rcp_f16 v_rcp_f32 v_rcp_iflag_f32 v_rsq_f16 v_rsq_f32 v_sad_u32 \
        v_sqrt_f16 v_sqrt_f32"),
    ("gfx950", "\
        v_cvt_f16_f32 v_cvt_f32_bf8 v_cvt_f32_fp8 v_cvt_pk_bf8_f32 v_cvt_pk_f16_f32 v_cvt_pk_f32_bf8 \
        v_cvt_pk_f32_fp8 v_cvt_pk_fp8_f32 v_cvt_pkrtz_f16_f32 v_cvt_scalef32_2xpk16_bf6_f32 \
        v_cvt_scalef32_2xpk16_fp6_f32 v_cvt_scalef32_f16_bf8 v_cvt_scalef32_f16_fp8 v_cvt_scalef32_f32_bf8 \
        v_cvt_scalef32_f32_fp8 v_cvt_scalef32_pk32_bf16_bf6 v_cvt_scalef32_pk32_bf16_fp6 \
        v_cvt_scalef32_pk32_bf6_bf16 v_cvt_scalef32_pk32_bf6_f16 v_cvt_scalef32_pk32_f16_bf6 \
        v_cvt_scalef32_pk32_f16_fp6 v_cvt_scalef32_pk32_f32_bf6 v_cvt_scalef32_pk32_f32_fp6 \
        v_cvt_scalef32_pk32_fp6_bf16 v_cvt_scalef32_pk32_fp6_f16 v_cvt_scalef32_pk_bf16_bf8 \
        v_cvt_scalef32_pk_bf16_fp4 v_cvt_scalef32_pk_bf16_fp8 v_cvt_scalef32_pk_bf8_bf16 \
        v_cvt_scalef32_pk_bf8_f16 v_cvt_scalef32_pk_bf8_f32 v_cvt_scalef32_pk_f16_bf8 v_cvt_scalef32_pk_f16_fp4 \
        v_cvt_scalef32_pk_f16_fp8 v_cvt_scalef32_pk_f32_bf8 v_cvt_scalef32_pk_f32_fp4 v_cvt_scalef32_pk_f32_fp8 \
        v_cvt_scalef32_pk_fp4_bf16 v_cvt_scalef32_pk_fp4_f16 v_cvt_scalef32_pk_fp4_f32 \
        v_cvt_scalef32_pk_fp8_bf16 v_cvt_scalef32_pk_fp8_f16 v_cvt_scalef32_pk_fp8_f32"),
];

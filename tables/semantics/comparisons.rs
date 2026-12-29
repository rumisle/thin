//! Comparisons.

use super::*;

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

pub static ROWS: &[&[Row]] = &[
    ints!(s_cmp "lg" "u32" u32), ints!(s_cmp "lg" "i32" i32),
    ints!(s_cmpk "lg" "u32" u32), ints!(s_cmpk "lg" "i32" i32),
    floats!(s_cmp "f32" f32), floats!(s_cmp "f16" F16),
    ints!(v_cmp "ne" "u32" u32), ints!(v_cmp "ne" "i32" i32), ints!(v_cmp "ne" "u16" u16), ints!(v_cmp "ne" "i16" i16),
    ints!(v_cmp "ne" "u64" u64), ints!(v_cmp "ne" "i64" i64),
    floats!(v_cmp "f32" f32), floats!(v_cmp "f16" F16), floats!(v_cmp "f64" f64),
];

//! Comparisons. Those of `v_cmp` give a mask, those of `s_cmp` SCC. `v_cmpx` writes EXEC, on CDNA the
//! mask it names too. A lane that is off gets 0.

use super::*;

/// The row of a type and the parts of its names.
macro_rules! cmp {
    ($t:ty: $($part:literal)+, $($f:tt)+) => {{
        type T = $t;
        const NAMES: &str = concat!($($part),+);
        row(NAMES, Sem::Compute(function!(NAMES, $($f)+)))
    }};
}

/// One of all floats.
macro_rules! floats {
    ($op:literal => $holds:expr) => { &[
        cmp!(f32: "v_cmp_" $op "_f32 v_cmpx_" $op "_f32", |m, a: T, b: T| $holds(read(m, a), read(m, b))),
        cmp!(F16: "v_cmp_" $op "_f16 v_cmpx_" $op "_f16", |m, a: T, b: T| $holds(read(m, a), read(m, b))),
        cmp!(f64: "v_cmp_" $op "_f64 v_cmpx_" $op "_f64", |m, a: T, b: T| $holds(read(m, a), read(m, b))),
        cmp!(f32: "s_cmp_" $op "_f32", |m, a: T, b: T| $holds(read(m, a), read(m, b))),
        cmp!(F16: "s_cmp_" $op "_f16", |m, a: T, b: T| $holds(read(m, a), read(m, b))),
    ] };
}

/// One of all integers, by its name for vectors and for scalars. (`s_cmpk` has 16 bits of the
/// instruction for the second.)
macro_rules! ints {
    ($op:literal $s_op:literal => $holds:expr) => { &[
        cmp!(u32: "v_cmp_" $op "_u32 v_cmpx_" $op "_u32", |a: T, b: T| $holds(a, b)),
        cmp!(i32: "v_cmp_" $op "_i32 v_cmpx_" $op "_i32", |a: T, b: T| $holds(a, b)),
        cmp!(u16: "v_cmp_" $op "_u16 v_cmpx_" $op "_u16", |a: T, b: T| $holds(a, b)),
        cmp!(i16: "v_cmp_" $op "_i16 v_cmpx_" $op "_i16", |a: T, b: T| $holds(a, b)),
        cmp!(u64: "v_cmp_" $op "_u64 v_cmpx_" $op "_u64", |a: T, b: T| $holds(a, b)),
        cmp!(i64: "v_cmp_" $op "_i64 v_cmpx_" $op "_i64", |a: T, b: T| $holds(a, b)),
        cmp!(u32: "s_cmp_" $s_op "_u32", |a: T, b: T| $holds(a, b)),
        cmp!(i32: "s_cmp_" $s_op "_i32", |a: T, b: T| $holds(a, b)),
        cmp!(u32: "s_cmpk_" $s_op "_u32", |a: T, b: u16| $holds(a, b.into())),
        cmp!(i32: "s_cmpk_" $s_op "_i32", |a: T, b: i16| $holds(a, b.into())),
    ] };
}

pub static ROWS: &[&[Row]] = &[
    ints!("lt" "lt" => |a: T, b: T| a < b),
    ints!("le" "le" => |a: T, b: T| a <= b),
    ints!("eq" "eq" => |a: T, b: T| a == b),
    ints!("ne" "lg" => |a: T, b: T| a != b),
    ints!("ge" "ge" => |a: T, b: T| a >= b),
    ints!("gt" "gt" => |a: T, b: T| a > b),
    op!("s_cmp_eq_u64" => |a: u64, b: u64| a == b),
    op!("s_cmp_lg_u64" => |a: u64, b: u64| a != b),

    // Those with an `n` hold where one is a NaN.
    floats!("lt" => |a: T, b: T| a < b),
    floats!("le" => |a: T, b: T| a <= b),
    floats!("eq" => |a: T, b: T| a == b),
    floats!("lg" => |a: T, b: T| a < b || a > b),
    floats!("ge" => |a: T, b: T| a >= b),
    floats!("gt" => |a: T, b: T| a > b),
    floats!("nlt" => |a: T, b: T| !(a < b)),
    floats!("nle" => |a: T, b: T| !(a <= b)),
    floats!("neq" => |a: T, b: T| a != b),
    floats!("nlg" => |a: T, b: T| !(a < b || a > b)),
    floats!("nge" => |a: T, b: T| !(a >= b)),
    floats!("ngt" => |a: T, b: T| !(a > b)),
    floats!("o" => |a: T, b: T| a <= b || a > b),
    floats!("u" => |a: T, b: T| !(a <= b || a > b)),

    op!("v_cmp_class_f32 v_cmpx_class_f32" f32, "v_cmp_class_f64 v_cmpx_class_f64" f64 => |a: T, wanted: u32| is_class(a, wanted); any_mode()),
    op!("v_cmp_class_f16 v_cmpx_class_f16" => |a: F16, wanted: u16| is_class(a, wanted.into()); any_mode()),
];

//! Loads, stores and atomics, by their names without the space, and control.

use super::*;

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

pub static ROWS: &[&[Row]] = &[
    &[
        does("load.u8 load.u16 load.b32 load.b64 load.b96 load.b128 load.b256 load.b512", ALL, Sem::Copy, Manual),
        does("load.lds.u8 load.lds.u16 load.lds.b32 load.lds.b96 load.lds.b128", CDNA, Sem::Copy, Manual),
        does("buffer.load.u8 buffer.load.u16 buffer.load.b32 buffer.load.b64 buffer.load.b96 buffer.load.b128 buffer.load.b256 buffer.load.b512", ALL, Sem::Copy, Manual),
        does("load.2addr.b32 load.2addr.b64 load.2addr.stride64.b32 load.2addr.stride64.b64", ALL, Sem::Copy, Manual),
        does("store.2addr.b32 store.2addr.b64 store.2addr.stride64.b32 store.2addr.stride64.b64", ALL, Sem::Copy, Manual),
        does("load.i8 load.lds.i8 buffer.load.i8", ALL, Sem::Load(lanes!(|x: i8| i32::from(x))), Manual),
        does("load.i16 load.lds.i16 buffer.load.i16", ALL, Sem::Load(lanes!(|x: i16| i32::from(x))), Manual),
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
        // Eight or sixteen lanes hold a square of elements, or several: its rows become columns. gfx1201's
        // ignore EXEC (measured for b128); CDNA's guide asks for all lanes.
        does("load.tr.b128", GFX1201, Sem::Load(wide!(transpose, 4, 16, 8).exec(Exec::Ignored)), Manual),
        does("load.tr.b64", GFX1201, Sem::Load(wide!(transpose, 2, 8, 8).exec(Exec::Ignored)), Manual),
        does("load.b64.tr.b4", GFX950, Sem::Load(wide!(transpose, 2, 4, 16).exec(Exec::Full)), Manual),
        does("load.b64.tr.b8", GFX950, Sem::Load(wide!(transpose, 2, 8, 16).exec(Exec::Full)), Manual),
        does("load.b64.tr.b16", GFX950, Sem::Load(wide!(transpose, 2, 16, 16).exec(Exec::Full)), Manual),
        does("load.b96.tr.b6", GFX950, Sem::Load(wide!(transpose, 3, 6, 16).exec(Exec::Full)), Manual),
        does("store.b8 store.b16 store.b32 store.b64 store.b96 store.b128", ALL, Sem::Copy, Manual),
    ],
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.wrapping_add(x)); "add." "u32" u32, "u64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.wrapping_sub(x)); "sub." "u32" u32, "u64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| x.wrapping_sub(old)); ="rsub.u32 rsub.rtn.u32" u32),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| x.wrapping_sub(old)); ="rsub.u64 rsub.rtn.u64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, off: T, on: T| old & !off | on); ="mskor.b32 mskor.rtn.b32" u32),
    atomic!(ALL, Manual, scalar!(|old: T, off: T, on: T| old & !off | on); ="mskor.b64 mskor.rtn.b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old & x); "and." "b32" u32, "b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old | x); "or." "b32" u32, "b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old ^ x); "xor." "b32" u32, "b64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.min(x)); "min." "u32" u32, "u64" u64, "i32" i32, "i64" i64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.max(x)); "max." "u32" u32, "u64" u64, "i32" i32, "i64" i64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| if old >= x { 0 } else { old + 1 }); "inc." "u32" u32, "u64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| if old == 0 || old > x { x } else { old - 1 }); "dec." "u32" u32, "u64" u64),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| if old >= x { old - x } else { old }); "cond.sub." "u32" u32),
    atomic!(ALL, Manual, scalar!(|old: T, x: T| old.saturating_sub(x)); "sub.clamp." "u32" u32),
    atomic!(ALL, Manual, scalar!(|_old: T, x: T| x); ="atomic.swap.b32 storexchg.rtn.b32 wrxchg.rtn.b32 storexchg.2addr.rtn.b32 storexchg.2addr.stride64.rtn.b32 wrxchg2.rtn.b32 wrxchg2st64.rtn.b32" u32),
    atomic!(ALL, Manual, scalar!(|_old: T, x: T| x); ="atomic.swap.b64 storexchg.rtn.b64 wrxchg.rtn.b64 storexchg.2addr.rtn.b64 storexchg.2addr.stride64.rtn.b64 wrxchg2.rtn.b64 wrxchg2st64.rtn.b64" u64),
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
    atomic!(ALL, Copied("gfx1201"), scalar!(|old: T, x: T| zip(x, old, |x, old| add(Mode::DEFAULT, x, old))).any_mode().guessing(Mode::SUBNORMALS, "a flush does not reach it"); "pk.add." "f16" [F16; 2]),
    atomic!(ALL, Copied("gfx1201"), scalar!(|old: T, x: T| zip(x, old, |x, old| settle(Bf16::nearest(x.wide() + old.wide()), [x, old]))).any_mode().guessing(Mode::SUBNORMALS, "a flush does not reach it"); "pk.add." "bf16" [Bf16; 2]),
    atomic!(GFX1201, Manual, scalar!(|old: T, x: T| min(Mode::DEFAULT, Number, x, old)).any_mode().guessing(Mode::SUBNORMALS, "a flush does not reach it"); "min." "f32" f32, "f64" f64),
    atomic!(GFX1201, Manual, scalar!(|old: T, x: T| max(Mode::DEFAULT, Number, x, old)).any_mode().guessing(Mode::SUBNORMALS, "a flush does not reach it"); "max." "f32" f32, "f64" f64),
    atomic!(CDNA, Manual, scalar!(|old: T, x: T| min(Mode::DEFAULT, Signals, x, old)).any_mode().guessing(Mode::SUBNORMALS, "a flush does not reach it"); "min." "f32" f32, "f64" f64),
    atomic!(CDNA, Manual, scalar!(|old: T, x: T| max(Mode::DEFAULT, Signals, x, old)).any_mode().guessing(Mode::SUBNORMALS, "a flush does not reach it"); "max." "f32" f32, "f64" f64),

    &[
        does("global_inv buffer_inv", ALL, Sem::Cache(Cache { back: false, vector: true, scalar: false }), Manual),
        does("global_wb buffer_wbl2", ALL, Sem::Cache(Cache { back: true, vector: false, scalar: false }), Manual),
        does("global_wbinv", GFX1201, Sem::Cache(Cache { back: true, vector: true, scalar: false }), Manual),
        does("s_dcache_inv s_dcache_inv_vol", ALL, Sem::Cache(Cache { back: false, vector: false, scalar: true }), Manual),
        does("s_dcache_wb s_dcache_wb_vol", CDNA, Sem::Nothing, Manual),
        does("s_barrier_signal", GFX1201, Sem::Barrier([true, false]), Manual),
        does("s_barrier_wait", GFX1201, Sem::Barrier([false, true]), Manual),
        does("s_barrier", CDNA, Sem::Barrier([true, true]), Manual),
        does("s_getpc_b64 s_setpc_b64 s_swappc_b64 s_call_b64", ALL, Sem::Far, Manual),
        does("s_cbranch_scc0", ALL, Sem::Go(|scc| scc & 1 == 0), Manual),
        does("s_cbranch_scc1", ALL, Sem::Go(|scc| scc & 1 == 1), Manual),
        does("s_cbranch_vccz s_cbranch_execz", ALL, Sem::Go(|mask| mask == 0), Manual),
        does("s_cbranch_vccnz s_cbranch_execnz", ALL, Sem::Go(|mask| mask != 0), Manual),
        does("s_nop v_nop s_clause s_delay_alu s_wait_alu s_sleep s_setprio s_icache_inv s_ttracedata s_ttracedata_imm s_incperflevel s_decperflevel s_version s_wakeup s_sleep_var \
            s_prefetch_inst s_prefetch_inst_pc_rel s_prefetch_data s_prefetch_data_pc_rel s_buffer_prefetch_data", ALL, Sem::Nothing, Manual),
    ],
];

//! What reaches memory, and control.
//!
//! These are named by what they do, whatever memory it is: `load.b32` is `global_load_b32` and
//! `ds_load_b32` and `scratch_load_b32`. (Atomics of LDS have no `atomic.`, and are `rtn` where they
//! return what was there.) A scalar load from a buffer is `buffer.load`, a vector load into LDS `load.lds`.
//!
//! `Sem::Copy` moves bytes as they are. `Sem::Load(f)` makes the result of what was loaded and, if `f`
//! takes two, of what the register held; `Sem::Store(f)` stores what `f` makes of the data. The function
//! of an atomic takes what memory held, then the data, and gives what it holds then.

use super::*;

/// An atomic of all memories, by its types. Floats in memory do not see MODE's rounding.
macro_rules! atomic {
    (@all $op:literal $what:tt $($s:literal $t:ty),+) => { &[$(atomic!(@one $op $s $t, $what)),+] };
    (@one $op:literal $s:literal $t:ty, [$f:expr $(; $($and:tt)+)?]) => {{
        type T = $t;
        row(concat!("atomic.", $op, ".", $s, " ", $op, ".", $s, " ", $op, ".rtn.", $s), Sem::Atomic(scalar!($f))) $(. $($and)+)?
    }};
    ($op:literal $($s:literal $t:ty),+ => $($what:tt)+) => { atomic!(@all $op [$($what)+] $($s $t),+) };
}

const CLEARED: &str = "the other half is cleared";
const NUMBER: &str = "a number wins over a quiet NaN: the guide's chapter on atomics says so, its program for this has one in memory stay";

/// The sum of two bf16.
fn sum(m: Mode, a: Bf16, b: Bf16) -> Bf16 {
    write(m, settle(Bf16::nearest(read(m, a).wide() + read(m, b).wide()), [a, b]))
}

/// CDNA's LDS compares numbers that MODE may have flushed, but keeps the one it chose as it was.
fn unflushed<T: Float>(m: Mode, x: T, old: T, chosen: T) -> T {
    let is_it = |x: &T| read(m, *x).code() == chosen.code();
    [old, x].into_iter().find(is_it).unwrap_or(chosen)
}

pub static ROWS: &[&[Row]] = &[
    op!("load.u8 load.u16 load.b32 load.b64 load.b96 load.b128 load.b256 load.b512" => Sem::Copy),
    op!("load.2addr.b32 load.2addr.b64 load.2addr.stride64.b32 load.2addr.stride64.b64" => Sem::Copy),
    op!("load.lds.u8 load.lds.u16 load.lds.b32 load.lds.b96 load.lds.b128" => Sem::Copy),
    op!("buffer.load.u8 buffer.load.u16 buffer.load.b32 buffer.load.b64 buffer.load.b96" => Sem::Copy),
    op!("buffer.load.b128 buffer.load.b256 buffer.load.b512" => Sem::Copy),
    op!("store.b8 store.b16 store.b32 store.b64 store.b96 store.b128" => Sem::Copy),
    op!("store.2addr.b32 store.2addr.b64 store.2addr.stride64.b32 store.2addr.stride64.b64" => Sem::Copy),
    op!("store.d16.hi.b8 store.d16.hi.b16" => Sem::Store(lanes!(|x: u32| x >> 16))),
    op!("load.i8 load.lds.i8 buffer.load.i8" i8, "load.i16 load.lds.i16 buffer.load.i16" i16 => Sem::Load(lanes!(|x: T| i32::from(x)))),

    // Into half a register. CDNA's registers have ECC, and with it, LLVM says, the other half is lost.
    op!("load.d16.u8" u8, "load.d16.i8" i8, "load.d16.b16 load.d16.u16" u16 => Sem::Load(lanes!(|x: T, old: [u16; 2]| [x as u16, old[1]])); on(GFX1201)),
    op!("load.d16.hi.u8" u8, "load.d16.hi.i8" i8, "load.d16.hi.b16 load.d16.hi.u16" u16 => Sem::Load(lanes!(|x: T, old: [u16; 2]| [old[0], x as u16])); on(GFX1201)),
    op!("load.d16.u8" u8, "load.d16.i8" i8, "load.d16.b16 load.d16.u16" u16 => Sem::Load(lanes!(|x: T| [x as u16, 0])); on(CDNA).assumed(CLEARED)),
    op!("load.d16.hi.u8" u8, "load.d16.hi.i8" i8, "load.d16.hi.b16 load.d16.hi.u16" u16 => Sem::Load(lanes!(|x: T| [0, x as u16])); on(CDNA).assumed(CLEARED)),

    // Rows of a matrix become columns: dwords a lane loads, bits of an element, lanes that hold a square
    // or, taken in turns, several. gfx1201's ignore EXEC (measured for b128), CDNA's need all lanes.
    op!("load.tr.b128" => Sem::Load(across!(transpose(4, 16, 8))); exec(Exec::Ignored)),
    op!("load.tr.b64" => Sem::Load(across!(transpose(2, 8, 8))); exec(Exec::Ignored)),
    op!("load.b64.tr.b4" => Sem::Load(across!(transpose(2, 4, 16))); exec(Exec::Full)),
    op!("load.b64.tr.b8" => Sem::Load(across!(transpose(2, 8, 16))); exec(Exec::Full)),
    op!("load.b64.tr.b16" => Sem::Load(across!(transpose(2, 16, 16))); exec(Exec::Full)),
    op!("load.b96.tr.b6" => Sem::Load(across!(transpose(3, 6, 16))); exec(Exec::Full)),

    atomic!("add" "u32" u32, "u64" u64 => |old: T, x: T| old.wrapping_add(x)),
    atomic!("sub" "u32" u32, "u64" u64 => |old: T, x: T| old.wrapping_sub(x)),
    atomic!("and" "b32" u32, "b64" u64 => |old: T, x: T| old & x),
    atomic!("or" "b32" u32, "b64" u64 => |old: T, x: T| old | x),
    atomic!("xor" "b32" u32, "b64" u64 => |old: T, x: T| old ^ x),
    atomic!("min" "u32" u32, "u64" u64, "i32" i32, "i64" i64 => |old: T, x: T| old.min(x)),
    atomic!("max" "u32" u32, "u64" u64, "i32" i32, "i64" i64 => |old: T, x: T| old.max(x)),
    atomic!("inc" "u32" u32, "u64" u64 => |old: T, x: T| if old >= x { 0 } else { old + 1 }),
    atomic!("dec" "u32" u32, "u64" u64 => |old: T, x: T| if old == 0 || old > x { x } else { old - 1 }),
    atomic!("cond.sub" "u32" u32 => |old: T, x: T| if old >= x { old - x } else { old }),
    atomic!("sub.clamp" "u32" u32 => |old: T, x: T| old.saturating_sub(x)),
    op!("rsub.u32 rsub.rtn.u32" u32, "rsub.u64 rsub.rtn.u64" u64 => Sem::Atomic(scalar!(|old: T, x: T| x.wrapping_sub(old)))),
    op!("mskor.b32 mskor.rtn.b32" u32, "mskor.b64 mskor.rtn.b64" u64 => Sem::Atomic(scalar!(|old: T, off: T, on: T| old & !off | on))),
    op!("atomic.swap.b32 storexchg.rtn.b32 wrxchg.rtn.b32" u32, "atomic.swap.b64 storexchg.rtn.b64 wrxchg.rtn.b64" u64,
        "storexchg.2addr.rtn.b32 storexchg.2addr.stride64.rtn.b32 wrxchg2.rtn.b32 wrxchg2st64.rtn.b32" u32,
        "storexchg.2addr.rtn.b64 storexchg.2addr.stride64.rtn.b64 wrxchg2.rtn.b64 wrxchg2st64.rtn.b64" u64 => Sem::Atomic(scalar!(|_old: T, x: T| x))),
    // (CDNA's LDS takes the value to compare with first.)
    op!("atomic.cmpswap.b32 cmpstore.b32 cmpstore.rtn.b32" u32, "atomic.cmpswap.b64 cmpstore.b64 cmpstore.rtn.b64" u64 =>
        Sem::Atomic(scalar!(|old: T, x: T, same: T| if old == same { x } else { old }))),
    op!("cmpst.b32 cmpst.rtn.b32" u32, "cmpst.b64 cmpst.rtn.b64" u64 => Sem::Atomic(scalar!(|old: T, same: T, x: T| if old == same { x } else { old }))),
    // Floats. All are rounded to the nearest, of two NaNs the data's comes out (measured on gfx1201 for
    // add), and only LDS does what MODE says of subnormals, f64's sum apart.
    op!("atomic.add.f32" => Sem::Atomic(scalar!(|old: f32, x: f32| add(Mode::DEFAULT, x, old))); any_mode().on(GFX1201)),
    op!("atomic.add.f32" => Sem::Atomic(scalar!(|old: f32, x: f32| add(Mode::DEFAULT, x, old))); any_mode().on(CDNA).assumed("it keeps subnormals: LLVM counts on it, the guide has them flushed")),
    op!("atomic.add.f64 add.f64 add.rtn.f64" => Sem::Atomic(scalar!(|old: f64, x: f64| add(Mode::DEFAULT, x, old))); any_mode()),
    op!("add.f32 add.rtn.f32" => Sem::Atomic(scalar!(|m, old: f32, x: f32| add(m.in_lds(), x, old))); copied("gfx1201")),
    op!("atomic.pk.add.f16" => Sem::Atomic(scalar!(|old: [F16; 2], x: [F16; 2]| zip(x, old, |x, old| add(Mode::DEFAULT, x, old)))); any_mode().copied("gfx1201")),
    op!("atomic.pk.add.bf16" => Sem::Atomic(scalar!(|old: [Bf16; 2], x: [Bf16; 2]| zip(x, old, |x, old| sum(Mode::DEFAULT, x, old)))); any_mode().copied("gfx1201")),
    op!("pk.add.f16 pk.add.rtn.f16" => Sem::Atomic(scalar!(|m, old: [F16; 2], x: [F16; 2]| zip(x, old, |x, old| add(m.in_lds(), x, old)))); copied("gfx1201")),
    op!("pk.add.bf16 pk.add.rtn.bf16" => Sem::Atomic(scalar!(|m, old: [Bf16; 2], x: [Bf16; 2]| zip(x, old, |x, old| sum(m.in_lds(), x, old)))); copied("gfx1201")),
    op!("atomic.min.f32" => Sem::Atomic(scalar!(|old: f32, x: f32| min(Mode::DEFAULT, Number, x, old))); any_mode()),
    op!("atomic.max.f32" => Sem::Atomic(scalar!(|old: f32, x: f32| max(Mode::DEFAULT, Number, x, old))); any_mode()),
    op!("min.f32 min.rtn.f32" f32, "min.f64 min.rtn.f64" f64 => Sem::Atomic(scalar!(|m, old: T, x: T| min(m.in_lds(), Number, x, old))); on(GFX1201)),
    op!("max.f32 max.rtn.f32" f32, "max.f64 max.rtn.f64" f64 => Sem::Atomic(scalar!(|m, old: T, x: T| max(m.in_lds(), Number, x, old))); on(GFX1201)),
    op!("atomic.min.f64" => Sem::Atomic(scalar!(|old: f64, x: f64| min(Mode::DEFAULT, Signals, x, old))); any_mode().assumed(NUMBER)),
    op!("atomic.max.f64" => Sem::Atomic(scalar!(|old: f64, x: f64| max(Mode::DEFAULT, Signals, x, old))); any_mode().assumed(NUMBER)),
    op!("min.f32 min.rtn.f32" f32, "min.f64 min.rtn.f64" f64 => Sem::Atomic(scalar!(|m, old: T, x: T| unflushed(m, x, old, min(m.in_lds(), Signals, x, old)))); on(CDNA).assumed(NUMBER)),
    op!("max.f32 max.rtn.f32" f32, "max.f64 max.rtn.f64" f64 => Sem::Atomic(scalar!(|m, old: T, x: T| unflushed(m, x, old, max(m.in_lds(), Signals, x, old)))); on(CDNA).assumed(NUMBER)),
    op!("cmpst.f32 cmpst.rtn.f32" f32, "cmpst.f64 cmpst.rtn.f64" f64 => Sem::Atomic(scalar!(|m, old: T, same: T, x: T| {
        let [old, same, x] = [old, same, x].map(|x| read(m, x));
        if old == same { x } else { old }
    }))),

    op!("global_inv buffer_inv" => Sem::Cache(Cache { back: false, vector: true, scalar: false })),
    op!("global_wb buffer_wbl2" => Sem::Cache(Cache { back: true, vector: false, scalar: false })),
    op!("global_wbinv" => Sem::Cache(Cache { back: true, vector: true, scalar: false })),
    op!("s_dcache_inv s_dcache_inv_vol" => Sem::Cache(Cache { back: false, vector: false, scalar: true })),
    // Signals the workgroup's barrier, waits for it.
    op!("s_barrier_signal" => Sem::Barrier([true, false])),
    op!("s_barrier_wait" => Sem::Barrier([false, true])),
    op!("s_barrier" => Sem::Barrier([true, true])),
    op!("s_getpc_b64 s_setpc_b64 s_swappc_b64 s_call_b64" => Sem::Far),
    op!("s_cbranch_scc0" => Sem::Go(|scc| scc & 1 == 0)),
    op!("s_cbranch_scc1" => Sem::Go(|scc| scc & 1 == 1)),
    op!("s_cbranch_vccz s_cbranch_execz" => Sem::Go(|mask| mask == 0)),
    op!("s_cbranch_vccnz s_cbranch_execnz" => Sem::Go(|mask| mask != 0)),
    // Waits that change no result, hints, and what goes with stores through the scalar cache, which are
    // refused.
    op!("s_nop v_nop s_clause s_delay_alu s_wait_alu s_sleep_var s_wakeup s_setprio s_version" => Sem::Nothing),
    // (With the high bit set it is without end.)
    op!("s_sleep" => across nothing; about(|x| x < 0x8000)),
    op!("s_prefetch_inst s_prefetch_inst_pc_rel s_prefetch_data s_prefetch_data_pc_rel s_buffer_prefetch_data s_icache_inv" => Sem::Nothing),
    op!("s_ttracedata s_ttracedata_imm s_incperflevel s_decperflevel s_dcache_wb s_dcache_wb_vol" => Sem::Nothing),
];

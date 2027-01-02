//! The rows of `tables/semantics/` against the instruction tables.

use std::collections::BTreeSet;

use _core::emu::semantics::{find, known, rows, Known, Sem};
use _core::emu::wave::{Kernel, Mode};
use _core::ir::EXEC;
use _core::table::{target, Role, Target, Unit, TARGETS};

fn ops() -> impl Iterator<Item = (&'static Target, &'static _core::table::Op)> {
    TARGETS
        .iter()
        .flat_map(|t| t.ops.iter().map(move |op| (*t, op)))
}

/// A function takes as many operands as the instruction reads, each as wide, and gives as many; or
/// one mask, for all that the instruction writes.
#[test]
fn a_function_has_the_shape_of_its_instruction() {
    let mut wrong = BTreeSet::new();
    for (t, op) in ops() {
        let Some(Sem::Compute(f)) = find(t.name, op).map(|row| &row.sem) else {
            continue;
        };
        let dwords = |role| {
            let slots = op.slots.iter().filter(move |s| s.role.has(role));
            slots.map(|s| {
                (
                    s.bits.div_ceil(32) as usize,
                    s.takes == "s" || s.takes == "S",
                )
            })
        };
        let cells = |cells: &_core::ir::Cells| {
            // (A scalar op on 64 bits of EXEC has them on a wave of 32 lanes too.)
            let all =
                op.unit == Unit::Salu && cells.start == EXEC && op.base.key().ends_with("b64");
            (if all { 2 } else { cells.len() }, op.unit != Unit::Salu)
        };
        let reads = op
            .reads
            .iter()
            .filter(|c| op.unit == Unit::Salu || c.start != EXEC);
        let mut takes: Vec<_> = dwords(Role::R).chain(reads.map(cells)).collect();
        takes.extend(f.fields.iter().map(|_| (1, false)));
        let mut gives: Vec<_> = dwords(Role::W).chain(op.writes.iter().map(cells)).collect();
        if f.gives.len() == 1 && gives.iter().all(|slot| slot.1) {
            gives.truncate(1);
        }
        let fits = |shapes: &[_core::emu::wave::Shape], slots: &[(usize, bool)]| {
            let each = |(shape, slot): (&_core::emu::wave::Shape, &(usize, bool))| {
                shape.mask && (slot.1 || slot.0 == 1) || shape.dwords == slot.0
            };
            shapes.len() == slots.len() && shapes.iter().zip(slots).all(each)
        };
        if !matches!(f.kernel, Kernel::Wave(..))
            && !(fits(f.takes, &takes) && fits(f.gives, &gives))
        {
            wrong.insert(format!(
                "{} {}: takes {takes:?}, gives {gives:?}",
                t.name, op.base
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// What works on memory runs under any MODE: nothing asks it.
#[test]
fn memory_does_not_ask_for_a_mode() {
    let reaches = |sem: &Sem| !matches!(sem, Sem::Compute(_));
    let all = rows().filter(|row| reaches(&row.sem));
    let asks: Vec<_> = all
        .filter(|row| row.sem.compute().is_some_and(|f| f.modes != 0))
        .map(|row| row.name)
        .collect();
    assert!(asks.is_empty(), "{asks:?}");
}

/// Every name in a row is an instruction's.
#[test]
fn no_row_is_for_nothing() {
    let named: BTreeSet<_> = ops()
        .flat_map(|(_, op)| {
            [
                op.base.key(),
                op.canon.key().split_once('.').map_or("", |x| x.1),
            ]
        })
        .collect();
    let names = rows().flat_map(|row| row.name.split_whitespace().map(move |name| (name, row)));
    let unknown: Vec<_> = names
        .filter(|(name, _)| !named.contains(name))
        .map(|x| x.0)
        .collect();
    assert!(unknown.is_empty(), "{unknown:?}");
}

#[test]
fn how_we_know() {
    let under = |mode, t: &str, name: &str| {
        let t = target(t).expect("a target");
        let op = t.ops.iter().find(|op| op.base.key() == name);
        known(t.name, op.expect("an op"), mode)
    };
    let of = |t: &str, name: &str| under(Mode::DEFAULT, t, name);
    assert_eq!(of("gfx1201", "v_exp_f32"), Some(Known::Measured));
    assert_eq!(of("gfx950", "v_exp_f32"), Some(Known::Copied("gfx942")));
    assert_eq!(of("gfx950", "v_xor_b32"), Some(Known::Manual));
    assert_eq!(of("gfx1201", "v_cvt_pk_fp8_f32"), Some(Known::Measured));
    let flushing = under(Mode(0xC0), "gfx1201", "v_cvt_pk_fp8_f32");
    assert!(matches!(flushing, Some(Known::Assumed(_))));
}

/// What has no row, by target.
#[test]
#[ignore]
fn missing() {
    for t in TARGETS {
        let without = ops().filter(|(of, op)| of.name == t.name && find(t.name, op).is_none());
        let names: BTreeSet<_> = without.map(|(_, op)| op.base.key()).collect();
        println!("{} {}: {names:?}", t.name, names.len());
    }
}

/// What memory holds after an atomic, which has subnormals and a NaN there.
#[test]
fn atomics_of_floats() {
    let after = |target, name, mode: u32, old: u32, new: u32| {
        let (_, op) = ops()
            .find(|(t, op)| t.name == target && op.name.key() == name)
            .expect("an op");
        let f = find(target, op)
            .and_then(|row| row.sem.compute())
            .expect("a row");
        f.change(Mode(mode | Mode::NANS), [old, 0], [[new, 0], [0; 2]])[0]
    };
    const KEEPS: u32 = 0xF0;
    let one = 1f32.to_bits();
    // Only LDS flushes, and there CDNA's `min` for the comparison alone.
    assert_eq!(after("gfx1201", "ds_add_f32", 0, 5, 6), 0);
    assert_eq!(after("gfx1201", "ds_add_f32", KEEPS, 5, 6), 11);
    assert_eq!(after("gfx1201", "global_atomic_add_f32", 0, 5, 6), 11);
    assert_eq!(after("gfx1201", "ds_min_num_f32", 0, one, 6), 0);
    assert_eq!(after("gfx942", "ds_min_f32", 0, one, 6), 6);
    assert_eq!(after("gfx942", "ds_min_f32", 0, 6, 5), 6);
    assert_eq!(after("gfx942", "ds_min_f32", KEEPS, 6, 5), 5);
    // A number wins over a quiet NaN, and one that signals comes out quiet.
    assert_eq!(after("gfx942", "ds_max_f32", KEEPS, 0x7FC0_0000, one), one);
    assert_eq!(
        after("gfx942", "ds_max_f32", 0, 0x7F80_0001, one),
        0x7FC0_0001
    );
}

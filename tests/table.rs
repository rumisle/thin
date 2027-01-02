//! What the tables must say of memory ops, whatever they are called.

use _core::table::{Flag, Op, Role, Unit, TARGETS};

/// Every op with an address in memory: all of the units' but the lane permutes and the cache ops.
fn memory(o: &&Op) -> bool {
    let lanes = o.unit == Unit::Ds && !o.is(Flag::Lds);
    matches!(o.unit, Unit::Ds | Unit::Vmem) && !lanes && !o.slots.is_empty()
}

/// Whether it gives a register back, not to the LDS.
fn returns(o: &Op) -> bool {
    o.slots.first().is_some_and(|s| s.role != Role::R)
}

#[test]
fn a_returning_op_has_the_name_of_its_other_form() {
    for t in TARGETS {
        let rtn = t.ops.iter().filter(|o| o.name.key().contains("_rtn_"));
        for o in rtn.filter(memory) {
            assert!(o.is(Flag::Atomic) && returns(o), "{} {}", t.name, o.name);
            for plain in t.named(&o.name.key().replace("_rtn_", "_")) {
                assert!(plain.is(Flag::Atomic), "{} {}", t.name, plain.name);
                let (name, bits) = plain.canon.key().rsplit_once('.').expect("a type");
                assert_eq!(o.canon.key(), format!("{name}.rtn.{bits}"), "{}", t.name);
            }
        }
    }
}

#[test]
fn a_memory_op_loads_or_stores_or_does_both() {
    for t in TARGETS {
        for o in t.ops.iter().filter(memory) {
            let kinds = [Flag::Load, Flag::Store, Flag::Atomic].map(|kind| o.is(kind));
            let to_lds = o.is(Flag::Load) && o.is(Flag::Lds) && o.unit == Unit::Vmem;
            let want = match returns(o) || to_lds {
                // What takes data and gives some back is no plain load, nor a store.
                true => [!o.is(Flag::Atomic), false, o.is(Flag::Atomic)],
                false => [false, !o.is(Flag::Atomic), o.is(Flag::Atomic)],
            };
            assert_eq!(kinds, want, "{} {}: load, store, atomic", t.name, o.name);
        }
    }
}

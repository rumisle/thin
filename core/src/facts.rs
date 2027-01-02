//! What the DSL must know of a target.

use std::collections::{BTreeMap, BTreeSet};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::table::{self, Clock, FieldName, Flag, Holds, Op, Reach, Target, Unit};

/// A target's facts.
#[derive(IntoPyObject)]
pub struct Facts {
    wave: u32,
    lds_max: u32,
    /// The compute units, or pairs of them, that the chip has.
    cus: u32,
    vgprs: u32,
    sgprs: u32,
    agprs: u32,
    preload: u32,
    counters: Vec<&'static str>,
    /// The scalars a VALU op may read.
    constant_bus: usize,
    /// Whether its long form takes a literal.
    vop3_literal: bool,
    /// The VALU ops, by dotted name, whose short form takes a literal.
    short_literal: BTreeSet<&'static str>,
    /// The branches, by mnemonic.
    branches: BTreeSet<&'static str>,
    wgids: &'static [&'static str],
    barrier: Vec<(&'static str, &'static [i64])>,
    /// The fields of an access that whoever is so far may see, or of work on the caches between, and
    /// those of an atomic.
    reach: Fields,
    atomic_reach: Fields,
    /// How far away one must be for a store to need a write-back before it is seen.
    write_back: Vec<&'static str>,
    core_clock: Clock,
    real_clock: Clock,
    real_mhz: u32,
    /// The offsets each kind of memory op takes, from the least to the greatest.
    offsets: BTreeMap<&'static str, (i64, i64)>,
}

type Fields = BTreeMap<&'static str, BTreeMap<&'static str, u32>>;

const REACHES: [(&str, Reach); 3] = [
    ("group", Reach::Group),
    ("agent", Reach::Agent),
    ("system", Reach::System),
];

/// The fields of the first code that goes so far, for each distance.
fn fields_to(t: &Target, codes: &[Reach; 4]) -> Fields {
    let fields = |far: Reach| {
        let code = codes.iter().position(|r| *r >= far).expect("one is all") as u32;
        let mut at = 0;
        let mut one = |(name, bits): &(FieldName, u32)| {
            let x = code >> at & ((1 << bits) - 1);
            at += bits;
            (name.text(), x)
        };
        let all: Vec<_> = t.scopes.fields.iter().map(&mut one).collect();
        all.into_iter().filter(|(_, x)| *x != 0).collect()
    };
    REACHES.map(|(name, far)| (name, fields(far))).into()
}

#[pyfunction]
/// Those of the target `name`.
pub fn facts(name: &str) -> PyResult<Facts> {
    let none = || PyValueError::new_err(format!("no target {name:?}"));
    let t = table::target(name).ok_or_else(none)?;
    let classes = |of: fn(&Op) -> bool| {
        t.offered()
            .filter(move |o| of(o))
            .flat_map(|o| o.encodings)
            .map(|e| e.0)
    };
    let reach = |of: fn(&Op) -> bool| {
        let fields = classes(of).flat_map(|c| c.operands.iter().chain(c.modifiers));
        let offsets =
            fields.filter(|f| f.name == Some(FieldName::Offset) || f.holds == Holds::Signed);
        let both = |a: (i64, i64), b: (i64, i64)| (a.0.min(b.0), a.1.max(b.1));
        offsets.map(|f| f.range()).fold((0, 0), both)
    };
    let mut valu = classes(|o| o.unit == Unit::Valu);
    Ok(Facts {
        wave: t.wave,
        lds_max: t.lds_max,
        cus: t.chip.cus,
        vgprs: t.files[0],
        sgprs: t.files[1],
        agprs: t.files[2],
        preload: t.object.preload,
        counters: t.counters.iter().map(|c| c.name).collect(),
        constant_bus: classes(|o| o.unit == Unit::Valu)
            .map(|c| c.bus)
            .max()
            .unwrap_or(0),
        vop3_literal: valu.any(|c| c.bytes == 8 && c.literal),
        short_literal: t
            .offered()
            .filter(|o| o.unit == Unit::Valu)
            .filter(|o| o.encodings.iter().any(|e| e.0.bytes == 4 && e.0.literal))
            .map(|o| o.canon.key())
            .collect(),
        branches: t
            .offered()
            .filter(|o| o.is(Flag::Branch))
            .map(|o| o.name.key())
            .collect(),
        wgids: t.wgids,
        barrier: t.barrier.to_vec(),
        reach: fields_to(t, &t.scopes.plain),
        atomic_reach: fields_to(t, &t.scopes.atomic),
        write_back: REACHES
            .iter()
            .filter(|r| r.1 > t.scopes.shared)
            .map(|r| r.0)
            .collect(),
        core_clock: t.core_clock,
        real_clock: t.real_clock,
        real_mhz: t.real_mhz,
        offsets: BTreeMap::from([
            ("ds", reach(|o| o.unit == Unit::Ds)),
            ("global", reach(|o| o.is(Flag::Flat))),
            (
                "buffer",
                reach(|o| o.unit == Unit::Vmem && !o.is(Flag::Flat)),
            ),
            ("smem", reach(|o| o.unit == Unit::Smem)),
        ]),
    })
}

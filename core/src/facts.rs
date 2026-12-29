//! What the DSL must know of a target.

use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::table::{self, Flag, Holds, Op, Unit};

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
    wgids: &'static [&'static str],
    barrier: Vec<(&'static str, &'static [i64])>,
    /// The offsets each kind of memory op takes, from the least to the greatest.
    offsets: BTreeMap<&'static str, (i64, i64)>,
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
        let offsets = fields.filter(|f| f.name == "offset" || f.holds == Holds::Signed);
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
        wgids: t.wgids,
        barrier: t.barrier.to_vec(),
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

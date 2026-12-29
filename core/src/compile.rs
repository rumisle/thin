//! The whole compilation: one path, its steps in order.

use std::collections::BTreeMap;
use std::fmt::Write;

use crate::diag::{Diag, Kind};
use crate::flow::{self, Cfg};
use crate::ir::{Func, Item, What};
use crate::object::Usage;
use crate::table::{Flag, Unit};
use crate::{alloc, check, encode, hazards, object, print, verify, waits};

/// What the compiler passes on and does not read, but for the layout as JSON.
#[derive(Clone, Debug, Default)]
pub struct Notes {
    /// The LDS layout's lines.
    pub layout: Vec<String>,
    /// The manifest's entries that come from the recorder: key and value.
    pub manifest: Vec<(String, String)>,
}

/// A compiled kernel.
#[derive(Clone, Debug)]
pub struct Output {
    /// Its assembler file.
    pub assembly: String,
    /// Its code object.
    pub object: Vec<u8>,
    /// Its manifest, a JSON object.
    pub manifest: String,
    /// What it takes and holds, for a person.
    pub summary: String,
}

/// Compiles `f`. The first step that finds something wrong ends it.
pub fn compile(f: &mut Func, notes: &Notes) -> Result<Output, Vec<Diag>> {
    let step = |found: Vec<Diag>| if found.is_empty() { Ok(()) } else { Err(found) };
    end(f);
    step(verify::check(f))?;
    let graphs = flow::graphs(f)?;
    step(waits::place(f, &graphs))?;
    let graphs = flow::graphs(f)?;
    step(check::check(f, &graphs))?;
    alloc::place(f, &graphs)?;
    let used = Usage::of(f);
    let fit = Fit::of(f, &used);
    step(fit.check(f, &used))?;
    let g = Cfg::new(f, None)?;
    f.insert(hazards::place(f, &g));
    let (code, _) = encode::encode(f)?;
    let mix = mix(f);
    Ok(Output {
        assembly: object::assembly(f, &used, &print::body(f, &notes.layout)),
        object: object::elf(f, &used, &code),
        manifest: manifest(f, notes, &used, &fit, &mix),
        summary: summary(f, &used, &fit, &mix),
    })
}

/// Ends the program where its last line may fall through.
fn end(f: &mut Func) {
    let real = |i: &&Item| matches!(i.what, What::Inst(_) | What::Label { .. });
    let last = f.items.iter().rfind(real);
    let ends = last.is_some_and(|i| matches!(&i.what, What::Inst(i) if i.op.is(Flag::Always)));
    if !ends {
        let op = f
            .target
            .op("s_endpgm", 0, &[])
            .expect("every target ends a program");
        let loc = last.map_or(0, |i| i.loc);
        f.items.push(Item::inst(op, Vec::new(), loc, ""));
    }
}

/// How many workgroups a workgroup processor holds, by each thing it shares.
struct Fit {
    waves: u32,
    /// The VGPRs a wave is given.
    vectors: u32,
    /// By registers, by LDS, by wave slots.
    by: [(&'static str, u32); 3],
}

impl Fit {
    fn of(f: &Func, used: &Usage) -> Fit {
        let c = &f.target.chip;
        let waves = f.wgsize.div_ceil(f.target.wave).max(1);
        let vectors = used.vectors().next_multiple_of(c.vgpr_granule);
        let by = [
            ("VGPRs", c.simds * (c.vgprs_per_lane / vectors) / waves),
            ("LDS", c.lds.checked_div(f.lds).unwrap_or(u32::MAX)),
            ("wave slots", c.simds * c.wave_slots / waves),
        ];
        Fit { waves, vectors, by }
    }

    /// What bounds it, and to how many.
    fn least(&self) -> (&'static str, u32) {
        *self.by.iter().min_by_key(|b| b.1).expect("three bounds")
    }

    /// Whether the hardware can run one workgroup at all.
    fn check(&self, f: &Func, used: &Usage) -> Vec<Diag> {
        let c = &f.target.chip;
        let each = self.waves.div_ceil(c.simds);
        let mut found = Vec::new();
        let mut over = |takes: String, most: String| {
            let what = format!(
                "`{}` takes {takes}, and {} has {most}",
                f.symbol, f.target.name
            );
            found.push(Diag::new(Kind::Assign, "over-budget", 0, what));
        };
        if self.by[0].1 == 0 {
            let waves = format!("{} VGPRs a wave, {each} waves a SIMD", self.vectors);
            over(waves, format!("{} for all of them", c.vgprs_per_lane));
        }
        if f.lds > f.target.lds_max {
            over(
                format!("{} bytes of LDS", f.lds),
                f.target.lds_max.to_string(),
            );
        }
        if used.s > f.target.files[1] {
            over(format!("{} SGPRs", used.s), f.target.files[1].to_string());
        }
        found
    }
}

/// How many instructions each unit runs.
fn mix(f: &Func) -> BTreeMap<&'static str, usize> {
    let mut mix = BTreeMap::new();
    for (_, i) in f.insts() {
        let unit = match i.op.unit {
            _ if i.op.is(Flag::Branch) => "branch",
            _ if i.op.is(Flag::Wait) => "wait",
            _ if i.op.is(Flag::Barrier) => "barrier",
            Unit::Salu => "salu",
            Unit::Valu => "valu",
            Unit::Matrix => "matrix",
            Unit::Smem => "smem",
            Unit::Vmem => "vmem",
            Unit::Ds => "ds",
        };
        *mix.entry(unit).or_default() += 1;
    }
    mix
}

fn manifest(
    f: &Func,
    notes: &Notes,
    used: &Usage,
    fit: &Fit,
    mix: &BTreeMap<&str, usize>,
) -> String {
    let mut out = format!("{{\"symbol\": {:?}", f.symbol);
    for (key, v) in [
        ("kernarg_bytes", f.kernarg),
        ("lds", f.lds),
        ("wgsize", f.wgsize),
        ("wgy", f.wg - 1),
        ("vgpr", used.v),
        ("agpr", used.a),
        ("sgpr", used.s),
        ("resident", fit.least().1),
    ] {
        let _ = write!(out, ", \"{key}\": {v}");
    }
    let mix: Vec<String> = mix.iter().map(|(k, n)| format!("\"{k}\": {n}")).collect();
    let _ = write!(out, ", \"mix\": {{{}}}", mix.join(", "));
    for (key, json) in &notes.manifest {
        let _ = write!(out, ", \"{key}\": {json}");
    }
    out + "}"
}

fn summary(f: &Func, used: &Usage, fit: &Fit, mix: &BTreeMap<&str, usize>) -> String {
    let (bound, resident) = fit.least();
    let mut out = format!(
        "{}: {} instructions, vgpr {} agpr {} sgpr {}",
        f.symbol,
        mix.values().sum::<usize>(),
        used.v,
        used.a,
        used.s
    );
    if f.lds > 0 {
        let _ = write!(out, ", lds {}", f.lds);
    }
    let _ = write!(out, ", {resident} WGs per CU");
    if resident <= 4 {
        let all = resident * f.target.chip.cus;
        let _ = write!(
            out,
            "\n  note: a grid past {all} WGs runs in rounds, for want of {bound}"
        );
    }
    out
}

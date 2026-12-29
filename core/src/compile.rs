//! The whole compilation: one path, its steps in order.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::ops::Range;

use crate::diag::{Diag, Kind};
use crate::flow::{self, Cfg};
use crate::ir::{Arg, File, Func, Item, Reg, Value, Wait, What};
use crate::lds::Epoch;
use crate::object::Usage;
use crate::ranges::Proof;
use crate::table::{Flag, Unit};
use crate::{alloc, check, encode, hazards, lds, object, prefetch, print, ranges, verify, waits};

/// A compiled kernel.
#[derive(Clone, Debug)]
pub struct Output {
    /// Its assembler file.
    pub assembly: String,
    /// Its code object.
    pub object: Vec<u8>,
    /// What it takes and holds.
    pub facts: Vec<(&'static str, u32)>,
    /// What each wave does to the LDS between barriers.
    pub epochs: Vec<Epoch>,
    /// How many instructions each unit runs.
    pub mix: BTreeMap<&'static str, usize>,
    /// Both, for a person.
    pub summary: String,
}

/// Compiles `f`. The first step that finds something wrong ends it.
pub fn compile(f: &mut Func) -> Result<Output, Vec<Diag>> {
    let step = |found: Vec<Diag>| if found.is_empty() { Ok(()) } else { Err(found) };
    end(f);
    preload(f);
    step(verify::check(f))?;
    let graphs = flow::graphs(f)?;
    step(check::check(f, &graphs))?;
    step(waits::place(f, &graphs))?;
    let graphs = flow::graphs(f)?;
    let mut proof = ranges::check(f, &Cfg::new(f, None)?);
    step(std::mem::take(&mut proof.found))?;
    let (found, epochs) = lds::check(f, &graphs, &proof)?;
    step(found)?;
    alloc::place(f, &graphs)?;
    let used = Usage::of(f);
    let fit = Fit::of(f, &used);
    step(fit.check(f, &used))?;
    let g = Cfg::new(f, None)?;
    f.insert(hazards::place(f, &g));
    if f.launch.inst_prefetch > 0 {
        f.insert(prefetch::place(f, f.launch.inst_prefetch).map_err(|d| vec![d])?);
    }
    let (code, _) = encode::encode(f)?;
    let mix = mix(f);
    Ok(Output {
        assembly: object::assembly(f, &used, &print::body(f, &f.launch.layout)),
        object: object::elf(f, &used, &code),
        facts: facts(f, &used, &fit),
        summary: summary(f, &used, &fit, &mix, &proof),
        epochs,
        mix,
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

/// Loads the arguments the hardware was asked to have in SGPRs. Firmware that knows of it enters 256
/// bytes on, past these loads; older firmware enters at the first instruction.
fn preload(f: &mut Func) {
    let pinned = |r: Range<u32>| {
        let all = f.values.iter().enumerate();
        let in_it = move |v: &Value| v.file == File::S && v.pin.is_some_and(|p| r.contains(&p));
        all.filter(move |v| in_it(v.1))
            .map(|(val, v)| (val as u32, v.n, v.pin.unwrap_or(0)))
    };
    let held: Vec<(u32, u32, u32)> = pinned(2..2 + f.launch.preload).collect();
    let Some((base, ..)) = pinned(0..1).next().filter(|_| !held.is_empty()) else {
        return;
    };
    let new = |name: &str, args: Vec<Arg>| {
        let op = f.target.op(name, args.len(), &[]);
        Item::inst(op.expect("the target has it"), args, 0, "")
    };
    let (mut block, mut regs) = (Vec::new(), Vec::new());
    for (val, dwords, at) in held {
        let mut lo = 0;
        while lo < dwords {
            let n = if dwords - lo > 1 && (at + lo) % 2 == 0 {
                2
            } else {
                1
            };
            let (to, from) = (
                Reg { val, lo, n },
                Reg {
                    val: base,
                    lo: 0,
                    n: 2,
                },
            );
            let offset = Arg::Int(i64::from(at + lo - 2) * 4);
            let name = format!("s.load.b{}", 32 * n);
            block.push(new(&name, vec![Arg::Reg(to), Arg::Reg(from), offset]));
            regs.push(to);
            lo += n;
        }
    }
    let name = ".Lpreloaded".to_owned();
    let wait = What::Wait(Wait {
        regs,
        ..Wait::default()
    });
    let text = "arguments the firmware may not have loaded".to_owned();
    block.push(Item {
        what: wait,
        loc: 0,
        text,
    });
    block.push(new("s.branch", vec![Arg::Label(name.clone())]));
    let label = What::Label {
        name,
        conservative: false,
    };
    block.extend([What::Align, label].map(|what| Item {
        what,
        loc: 0,
        text: String::new(),
    }));
    f.items.splice(0..0, block);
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
        let waves = f.launch.wgsize.div_ceil(f.target.wave).max(1);
        let vectors = used.vectors().next_multiple_of(c.vgpr_granule);
        let by = [
            ("VGPRs", c.simds * (c.vgprs_per_lane / vectors) / waves),
            ("LDS", c.lds.checked_div(f.launch.lds).unwrap_or(u32::MAX)),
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
        if f.launch.lds > f.target.lds_max {
            over(
                format!("{} bytes of LDS", f.launch.lds),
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

fn facts(f: &Func, used: &Usage, fit: &Fit) -> Vec<(&'static str, u32)> {
    vec![
        ("kernarg_bytes", f.launch.kernarg),
        ("lds", f.launch.lds),
        ("wgsize", f.launch.wgsize),
        ("wgy", f.launch.wg - 1),
        ("vgpr", used.v),
        ("agpr", used.a),
        ("sgpr", used.s),
        ("resident", fit.least().1),
    ]
}

fn summary(
    f: &Func,
    used: &Usage,
    fit: &Fit,
    mix: &BTreeMap<&str, usize>,
    proof: &Proof,
) -> String {
    let (bound, resident) = fit.least();
    let mut out = format!(
        "{}: {} instructions, vgpr {} agpr {} sgpr {}",
        f.symbol,
        mix.values().sum::<usize>(),
        used.v,
        used.a,
        used.s
    );
    if f.launch.lds > 0 {
        let _ = write!(out, ", lds {}", f.launch.lds);
    }
    let _ = write!(out, ", {resident} WGs per CU");
    if resident <= 4 {
        let all = resident * f.target.chip.cus;
        let _ = write!(
            out,
            "\n  note: a grid past {all} WGs runs in rounds, for want of {bound}"
        );
    }
    let [bound, free] = proof.addresses;
    if bound + free > 0 {
        let all = bound + free;
        let _ = write!(
            out,
            "\n  proved: {bound} of {all} addresses stay in 32 bits"
        );
    }
    let accesses = f.insts().filter(|(_, i)| i.access.is_some()).count();
    if accesses > 0 {
        let known = proof.bytes.len();
        let _ = write!(out, ", {known} of {accesses} LDS accesses in their region");
    }
    out
}

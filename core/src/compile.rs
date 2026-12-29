//! The whole compilation: one path, its steps in order.

use std::fmt::Write;

use crate::diag::{Diag, Kind};
use crate::flow::{self, Cfg};
use crate::ir::{Arg, File, Func, Item, Reg, Value, Wait, What};
use crate::lds::Epoch;
use crate::object::Placed;
use crate::ranges::Proof;
use crate::table::Flag;
use crate::{alloc, check, encode, hazards, lds, object, prefetch, print, ranges, verify, waits};

/// A compiled kernel.
#[derive(Clone, Debug)]
pub struct Output {
    /// Its assembler file.
    pub assembly: String,
    /// Its code object.
    pub object: Vec<u8>,
    /// What its launch must know of it.
    pub facts: Vec<(&'static str, u32)>,
    /// What each wave does to the LDS between barriers.
    pub epochs: Vec<Epoch>,
    /// What it takes, for a person.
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
    step(over_budget(&Placed::new(f)))?;
    let g = Cfg::new(f, None)?;
    f.insert(hazards::place(f, &g));
    if f.launch.inst_prefetch > 0 {
        f.insert(prefetch::place(f, f.launch.inst_prefetch).map_err(|d| vec![d])?);
    }
    let code = encode::encode(f)?;
    let k = Placed::new(f);
    Ok(Output {
        assembly: object::assembly(&k, &print::body(f, &f.launch.layout)),
        object: object::elf(&k, &code),
        facts: vec![
            ("kernarg_bytes", f.launch.kernarg),
            ("lds", f.launch.lds),
            ("wgsize", f.launch.wgsize),
            ("wgy", f.launch.wg - 1),
            ("vgpr", k.v),
            ("agpr", k.a),
            ("sgpr", k.s),
            ("resident", resident(&k).0),
        ],
        epochs,
        summary: summary(&k, &proof),
    })
}

/// Ends the program where its last line may fall through.
fn end(f: &mut Func) {
    let real = |i: &&Item| matches!(i.what, What::Inst(_) | What::Label { .. });
    let last = f.items.iter().rfind(real);
    if !last.is_some_and(|i| matches!(&i.what, What::Inst(i) if i.op.is(Flag::Always))) {
        let loc = last.map_or(0, |i| i.loc);
        f.items
            .push(Item::new(f.target, "s_endpgm", Vec::new(), loc, ""));
    }
}

/// Loads the arguments the hardware was asked to have in SGPRs. Firmware that knows of it enters 256
/// bytes on, past these loads; older firmware enters at the first instruction.
fn preload(f: &mut Func) {
    let pin = |v: &Value| v.pin.filter(|_| v.file == File::S);
    let base = f.values.iter().position(|v| pin(v) == Some(0));
    let new = |name: &str, args| Item::new(f.target, name, args, 0, "");
    let (mut block, mut regs) = (Vec::new(), Vec::new());
    for (val, v) in f.values.iter().enumerate() {
        let Some(at) = pin(v).filter(|p| (2..2 + f.launch.preload).contains(p)) else {
            continue;
        };
        let mut lo = 0;
        while lo < v.n {
            let n = 1 + u32::from(lo + 1 < v.n && (at + lo) % 2 == 0);
            let to = Reg::new(val as u32, lo, n);
            let from = Reg::new(base.expect("the block's address") as u32, 0, 2);
            let offset = Arg::Int(i64::from(at + lo - 2) * 4);
            let name = format!("s.load.b{}", 32 * n);
            block.push(new(&name, vec![Arg::Reg(to), Arg::Reg(from), offset]));
            regs.push(to);
            lo += n;
        }
    }
    if block.is_empty() {
        return;
    }
    let name = String::from(".Lpreloaded");
    let wait = Item::from(What::Wait(Wait {
        regs,
        ..Wait::default()
    }));
    block.push(Item {
        text: "arguments the firmware may not have loaded".into(),
        ..wait
    });
    block.push(new("s.branch", vec![Arg::Label(name.clone())]));
    block.push(What::Align.into());
    block.push(
        What::Label {
            name,
            conservative: false,
        }
        .into(),
    );
    f.items.splice(0..0, block);
}

/// How many workgroups a workgroup processor holds, and what bounds that.
fn resident(k: &Placed) -> (u32, &'static str) {
    let c = &k.f.target.chip;
    let waves = k.launch.wgsize.div_ceil(k.f.target.wave).max(1);
    let each = k.vectors().next_multiple_of(c.vgpr_granule);
    let by = [
        (c.simds * (c.vgprs_per_lane / each) / waves, "VGPRs"),
        (c.lds.checked_div(k.launch.lds).unwrap_or(u32::MAX), "LDS"),
        (c.simds * c.wave_slots / waves, "wave slots"),
    ];
    by.into_iter().min_by_key(|b| b.0).expect("three bounds")
}

/// What one workgroup needs more of than there is.
fn over_budget(k: &Placed) -> Vec<Diag> {
    let t = k.f.target;
    let v = k.vectors().next_multiple_of(t.chip.vgpr_granule);
    let waves = k.launch.wgsize.div_ceil(t.wave);
    let room = t.chip.vgprs_per_lane / waves.div_ceil(t.chip.simds).max(1);
    let all = [
        ("VGPRs a wave", v, room),
        ("bytes of LDS", k.launch.lds, t.lds_max),
        ("SGPRs", k.s, t.files[1]),
    ];
    let over = all.into_iter().filter(|(_, takes, room)| takes > room);
    let diag = |(of, takes, room)| {
        let what = format!(
            "`{}` takes {takes} {of}, and {} has {room}",
            k.f.symbol, t.name
        );
        Diag::new(Kind::Assign, "over-budget", 0, what)
    };
    over.map(diag).collect()
}

fn summary(k: &Placed, proof: &Proof) -> String {
    let (resident, bound) = resident(k);
    let count = k.f.insts().count();
    let (name, v, a, s) = (&k.f.symbol, k.v, k.a, k.s);
    let mut out = format!("{name}: {count} instructions, vgpr {v} agpr {a} sgpr {s}");
    if k.launch.lds > 0 {
        let _ = write!(out, ", lds {}", k.launch.lds);
    }
    let _ = write!(out, ", {resident} WGs per CU");
    if resident <= 4 {
        let all = resident * k.f.target.chip.cus;
        let _ = write!(
            out,
            "\n  note: a grid past {all} WGs runs in rounds, for want of {bound}"
        );
    }
    let [bound, free] = proof.addresses;
    if bound + free > 0 {
        let _ = write!(
            out,
            "\n  proved: {bound} of {} addresses stay in 32 bits",
            bound + free
        );
    }
    let accesses = k.f.insts().filter(|(_, i)| i.access.is_some()).count();
    if accesses > 0 {
        let known = proof.bytes.len();
        let _ = write!(out, ", {known} of {accesses} LDS accesses in their region");
    }
    out
}

//! The static hazard check of a loaded kernel: its code rebuilt into
//! physical IR ([`crate::program::unrender`]) with every instruction of
//! the stream kept (the `s_nop`, `s_wait_alu` and `s_delay_alu` already
//! there count), and the target's hazard model run over it. An
//! instruction whose wait states, `s_wait_alu` counts or VALU op are not
//! met is a `hazard` finding; delay hints are hints, not hazards.
//!
//! The dynamic check ([`dynamic`]) runs the same model over what a launch
//! executed: each distinct sequence of the last [`window`] instructions a
//! wave issued, as straight-line code (a branch as the one wait state it
//! takes), judging only its last instruction. A producer older than the
//! window is not seen.

use crate::interface::read_interface;
use crate::launch::LoadError;
use crate::program::unrender_lossy;
use thin_emu::{Detail, Finding, Kind, Site};

/// The hazard check's result for one kernel.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// The instructions checked.
    pub checked: usize,
    /// The `hazard` findings, and an `unsupported` "not checked" one when
    /// the code could not be rebuilt.
    pub findings: Vec<Finding>,
}

/// Checks kernel `name` of the linked code object `img`.
pub fn check(img: &[u8], name: &str) -> Result<Report, LoadError> {
    let o = crate::object::read(img).map_err(|e| LoadError(e.0))?;
    let target = thin_targets::get(o.target).map_err(|e| LoadError(e.to_string()))?;
    let k = (o.kernels.iter())
        .find(|k| k.name == name && k.descriptor.is_some())
        .ok_or_else(|| LoadError(format!("no kernel {name}")))?;
    let not_checked = |why: String| Report {
        checked: 0,
        findings: vec![Finding {
            kind: Kind::Unsupported,
            site: None,
            detail: Detail::default(),
            message: format!("{name}: not checked for hazards: {why}"),
        }],
    };
    // The kernel's own bytes: offsets and branch targets both from its start.
    let code = &img[k.code.clone()];
    let input = match crate::launch::instructions(target, code, 0, code.len()) {
        Ok(i) => i,
        Err(e) => return Ok(not_checked(format!("its code does not decode: {e}"))),
    };
    let meta = k
        .metadata
        .as_ref()
        .ok_or_else(|| LoadError("no metadata".into()))?;
    let desc = k.descriptor.expect("a kernel with a descriptor");
    let (iface, _) = read_interface(&desc, meta).map_err(|e| LoadError(e.0))?;
    let (program, rendering) = match unrender_lossy(target, &input, &iface) {
        Ok(p) => p,
        Err(e) => return Ok(not_checked(format!("its code does not lift: {e}"))),
    };
    // Foreign code is checked by LLVM's readings, which thin's own placement
    // (`thin_targets::hazards`) does not rely on.
    let model =
        thin_targets::hazards_foreign(target.name()).map_err(|e| LoadError(e.to_string()))?;
    let s = &program.snapshot;
    if let Some(why) = model.unmodelled(s) {
        return Ok(not_checked(why));
    }
    let needs = thin_passes::hazards::needs(s, model);
    let names = target.wait_fields();
    // The hardware bound column: the rule matches each row ends that the
    // stream leaves short of the rule's states.
    let bounds = thin_targets::hw_bounds(target.name()).map_err(|e| LoadError(e.to_string()))?;
    let mut hw: std::collections::HashMap<usize, Vec<thin_passes::hazards::HwPair>> =
        std::collections::HashMap::new();
    let sizes = row_bytes(&rendering, code.len());
    let bytes = |k: usize| sizes.get(&k).copied();
    for p in thin_passes::hazards::hw_pairs(s, model, bounds, &bytes) {
        if p.pair.dist < p.pair.states {
            hw.entry(p.pair.cur).or_default().push(p);
        }
    }
    let mut findings = Vec::new();
    for (row, offset) in rendering.rows() {
        let n = &needs[row];
        let waits: Vec<String> = (n.waits.0.iter().zip(&names))
            .filter_map(|(c, f)| c.map(|c| format!("{f}({c})")))
            .collect();
        let valu = !matches!(n.valu, thin_passes::Valu::None);
        if n.states == 0 && waits.is_empty() && !valu {
            continue;
        }
        let text = program.line(row).unwrap_or_default();
        let mut what = Vec::new();
        if n.states > 0 {
            what.push(format!("{} more wait states", n.states));
        }
        if !waits.is_empty() {
            what.push(format!("s_wait_alu {}", waits.join(" ")));
        }
        if valu {
            what.push("a VALU op before it".into());
        }
        let (column, note) = hw_column(&program, hw.get(&row).map_or(&[][..], |v| &v[..]));
        findings.push(Finding {
            kind: Kind::Hazard,
            site: Some(Site {
                index: row,
                offset: Some(k.addr + u64::from(offset)),
                text: text.clone(),
                ..Site::default()
            }),
            detail: Detail {
                hw: Some(column.into()),
                ..Detail::default()
            },
            message: format!(
                "{name}+{offset:#x} `{text}` needs {}{note}",
                what.join(", ")
            ),
        });
    }
    Ok(Report {
        checked: rendering.rows().count(),
        findings,
    })
}

/// The hardware bound column of a static hazard finding from the rule
/// matches its instruction ends: (`inside` / `outside` / `unmeasured`, the
/// message's note).
fn hw_column(
    program: &crate::program::Program,
    pairs: &[thin_passes::hazards::HwPair],
) -> (&'static str, String) {
    use thin_passes::hazards::Bound;
    let inside: Vec<_> = pairs.iter().filter(|p| p.inside() == Some(true)).collect();
    let text = |row: usize| program.line(row).unwrap_or_default();
    if let Some(p) = inside.first() {
        let need = (p.dwords.iter())
            .filter_map(|(_, b)| matches!(b, Bound::Measured(_)).then_some(b.states()))
            .max()
            .unwrap_or(0);
        return (
            "inside",
            format!(
                "; inside the hardware's measured bound ({}: {} wait states after `{}`, the \
                 hardware needs {need})",
                p.rule,
                states_text(p.pair.hw_dist),
                text(p.pair.prev)
            ),
        );
    }
    if !pairs.is_empty() && pairs.iter().all(|p| p.inside() == Some(false)) {
        return ("outside", "; outside the hardware's measured bound".into());
    }
    ("unmeasured", String::new())
}

/// A time in timing units as wait states (`6`, `6.8`).
pub fn states_text(units: u32) -> String {
    let u = thin_passes::hazards::UNIT;
    if units % u == 0 {
        format!("{}", units / u)
    } else {
        format!("{:.1}", f64::from(units) / f64::from(u))
    }
}

/// Each instruction row's encoding length, from the rendering's offsets.
fn row_bytes(
    rendering: &crate::program::Rendering,
    end: usize,
) -> std::collections::HashMap<usize, u32> {
    let mut rows: Vec<(u32, usize)> = rendering.rows().map(|(r, o)| (o, r)).collect();
    rows.sort_unstable();
    let ends = rows
        .iter()
        .skip(1)
        .map(|r| r.0)
        .chain(std::iter::once(end as u32));
    rows.iter()
        .zip(ends)
        .map(|(&(o, r), e)| (r, e.saturating_sub(o)))
        .collect()
}

/// One rule match of a kernel for the emulator's model of reads inside the
/// hardware's bound ([`hw_model`]).
#[derive(Clone, Debug)]
pub struct HwSite {
    /// The later instruction's virtual address.
    pub cur: u64,
    /// The earlier instruction's.
    pub prev: u64,
    /// The rule's name.
    pub rule: &'static str,
    /// The matrix op (the earlier) reads late what the later overwrites,
    /// rather than the later reading what the earlier writes.
    pub late: bool,
    /// The register dwords: (file, physical index, bound, measured).
    pub dwords: Vec<(char, u32, u32, bool)>,
}

/// A kernel's model of reads inside the hardware's bound: the register
/// dataflow rule matches on any path (the static check's), and each
/// instruction's wait states on the hardware where not one.
#[derive(Clone, Debug, Default)]
pub struct HwModel {
    /// The matches.
    pub sites: Vec<HwSite>,
    /// (virtual address, issue cost in timing units, matrix passes) of the
    /// instructions not costing one wait state or occupying the matrix
    /// pipe ([`thin_passes::hazards::Timing`]).
    pub costs: Vec<(u64, u32, u32)>,
}

/// The model of kernel `name` of `img` ([`HwModel`]); none when the code
/// could not be checked (the static check says why).
pub fn hw_model(img: &[u8], name: &str) -> Result<Option<HwModel>, LoadError> {
    use thin_passes::hazards::{Bound, Effect};
    let o = crate::object::read(img).map_err(|e| LoadError(e.0))?;
    let target = thin_targets::get(o.target).map_err(|e| LoadError(e.to_string()))?;
    let k = (o.kernels.iter())
        .find(|k| k.name == name && k.descriptor.is_some())
        .ok_or_else(|| LoadError(format!("no kernel {name}")))?;
    let code = &img[k.code.clone()];
    let Ok(input) = crate::launch::instructions(target, code, 0, code.len()) else {
        return Ok(None);
    };
    let meta = (k.metadata.as_ref()).ok_or_else(|| LoadError("no metadata".into()))?;
    let desc = k.descriptor.expect("a kernel with a descriptor");
    let (iface, _) = read_interface(&desc, meta).map_err(|e| LoadError(e.0))?;
    let Ok((program, rendering)) = unrender_lossy(target, &input, &iface) else {
        return Ok(None);
    };
    let model =
        thin_targets::hazards_foreign(target.name()).map_err(|e| LoadError(e.to_string()))?;
    let s = &program.snapshot;
    if model.unmodelled(s).is_some() {
        return Ok(None);
    }
    let bounds = thin_targets::hw_bounds(target.name()).map_err(|e| LoadError(e.to_string()))?;
    let at: std::collections::HashMap<usize, u64> = (rendering.rows())
        .map(|(row, off)| (row, k.addr + u64::from(off)))
        .collect();
    let mut out = HwModel::default();
    let sizes = row_bytes(&rendering, code.len());
    let bytes = |k: usize| sizes.get(&k).copied();
    for p in thin_passes::hazards::hw_pairs(s, model, bounds, &bytes) {
        if p.effect == Effect::None {
            continue;
        }
        let (Some(&cur), Some(&prev)) = (at.get(&p.pair.cur), at.get(&p.pair.prev)) else {
            continue;
        };
        let dwords = (p.dwords.iter())
            .filter(|((f, _), _)| matches!(f, 'v' | 'a' | 's'))
            .map(|&((f, r), b)| (f, r, b.states(), matches!(b, Bound::Measured(_))))
            .filter(|d| d.2 > 0)
            .collect::<Vec<_>>();
        if dwords.is_empty() {
            continue;
        }
        out.sites.push(HwSite {
            cur,
            prev,
            rule: p.rule,
            late: p.effect == Effect::LateRead,
            dwords,
        });
    }
    for (row, off) in rendering.rows() {
        let t = thin_passes::hazards::timing_of(bounds, s, &s.instrs()[row], bytes(row));
        if t.cost != thin_passes::hazards::UNIT || t.passes > 0 {
            out.costs.push((k.addr + u64::from(off), t.cost, t.passes));
        }
    }
    Ok(Some(out))
}

/// The emulator's tables of the model of kernel `spec` (loaded from `img`):
/// (measured bounds only, every bound), instruction indices from the
/// addresses; none when the code could not be checked.
pub fn hw_tables(
    img: &[u8],
    spec: &thin_emu::machine::launch::LaunchSpec,
) -> Result<Option<[thin_emu::machine::hwhazard::HwTable; 2]>, LoadError> {
    use thin_emu::machine::hwhazard::{HwRead, HwTable};
    let Some(m) = hw_model(img, &spec.symbol)? else {
        return Ok(None);
    };
    let o = crate::object::read(img).map_err(|e| LoadError(e.0))?;
    let starts: Vec<u64> = (spec.code.pc_layout.as_ref())
        .map_or_else(Vec::new, |l| l.ranges.iter().map(|r| r.0).collect());
    let pc = |a: u64| starts.binary_search(&a).ok();
    let n = spec.code.ins.len();
    let costs: Vec<(usize, u32, u32)> = (m.costs.iter())
        .filter_map(|&(a, c, p)| Some((pc(a)?, c, p)))
        .collect();
    let table = |all: bool| {
        let reads = (m.sites.iter())
            .filter_map(|s| {
                let dwords = s.dwords.iter().copied().filter(|d| all || d.3).collect();
                let r = HwRead {
                    prev: pc(s.prev)?,
                    rule: s.rule.into(),
                    late: s.late,
                    dwords,
                };
                Some((pc(s.cur)?, r))
            })
            .collect();
        HwTable::new(o.target, n, reads, &costs)
    };
    Ok(Some([table(false), table(true)]))
}

/// The dynamic check's window on `target` (instructions): the furthest a
/// wait-state rule reaches, and at least 64 (the gfx1201 `s_wait_alu`
/// counters have no reach; what came before the window is not seen).
pub fn window(target: &str) -> usize {
    let reach = thin_targets::hazards_foreign(target)
        .map(|m| m.rules().iter().map(|r| r.states.most()).max().unwrap_or(0))
        .unwrap_or(0);
    (reach as usize + 1).max(64)
}

/// The dynamic check of a launch of `spec` (loaded from `img`) over the
/// windows it executed, as instruction indices; the findings' sites carry
/// the index and listing line.
pub fn dynamic_launched(
    img: &[u8],
    spec: &thin_emu::machine::launch::LaunchSpec,
    windows: &[Vec<usize>],
) -> Result<Report, LoadError> {
    let starts: Vec<u64> = (spec.code.pc_layout.as_ref())
        .map_or_else(Vec::new, |l| l.ranges.iter().map(|r| r.0).collect());
    let addresses: Vec<Vec<u64>> = (windows.iter())
        .filter_map(|w| w.iter().map(|&pc| starts.get(pc).copied()).collect())
        .collect();
    let mut report = dynamic(img, &spec.symbol, &addresses)?;
    for s in report.findings.iter_mut().filter_map(|f| f.site.as_mut()) {
        if let Some(pc) = s.offset.and_then(|a| starts.binary_search(&a).ok()) {
            s.index = pc;
            s.line = spec.code.ins.get(pc).map(|i| i.line).filter(|&l| l > 0);
        }
    }
    Ok(report)
}

/// The dynamic hazard check of kernel `name` of `img`: `windows` are the
/// executed sequences, each the instructions' virtual addresses, oldest
/// first; each one's last instruction is judged by what precedes it in
/// the sequence. One finding per instruction.
pub fn dynamic(img: &[u8], name: &str, windows: &[Vec<u64>]) -> Result<Report, LoadError> {
    use thin_targets::decode::Instruction;
    let o = crate::object::read(img).map_err(|e| LoadError(e.0))?;
    let target = thin_targets::get(o.target).map_err(|e| LoadError(e.to_string()))?;
    let k = (o.kernels.iter())
        .find(|k| k.name == name && k.descriptor.is_some())
        .ok_or_else(|| LoadError(format!("no kernel {name}")))?;
    let meta = k
        .metadata
        .as_ref()
        .ok_or_else(|| LoadError("no metadata".into()))?;
    let desc = k.descriptor.expect("a kernel with a descriptor");
    let (iface, _) = read_interface(&desc, meta).map_err(|e| LoadError(e.0))?;
    let model =
        thin_targets::hazards_foreign(target.name()).map_err(|e| LoadError(e.to_string()))?;
    // Every function's instructions by virtual address.
    let mut at: std::collections::HashMap<u64, Instruction> = std::collections::HashMap::new();
    for f in &o.kernels {
        let code = &img[f.code.clone()];
        if let Ok(ins) = crate::launch::instructions(target, code, 0, code.len()) {
            at.extend(ins.into_iter().map(|i| (f.addr + u64::from(i.offset), i)));
        }
    }
    let line = |text: &str| -> Result<Instruction, LoadError> {
        let d = thin_targets::decoder(target.name()).map_err(|e| LoadError(e.to_string()))?;
        match target.hooks().encode(text) {
            Ok(thin_target::Encoded::Bytes(b)) => {
                d.decode_at(&b, 0).map_err(|e| LoadError(e.to_string()))
            }
            _ => Err(LoadError(format!("`{text}` does not encode"))),
        }
    };
    let (nop, end) = (line("s_nop 0")?, line("s_endpgm")?);
    let names = target.wait_fields();
    let mut found: std::collections::BTreeMap<u64, Finding> = std::collections::BTreeMap::new();
    let mut checked = std::collections::BTreeSet::new();
    let mut unchecked = None;
    for w in windows {
        let Some(&last) = w.last() else { continue };
        if found.contains_key(&last) {
            continue;
        }
        let mut list = Vec::with_capacity(w.len() + 1);
        let mut offset = 0u32;
        let mut missing = None;
        for a in w {
            let Some(i) = at.get(a) else {
                missing = Some(*a);
                break;
            };
            let control = ["s_branch", "s_cbranch", "s_setpc", "s_swappc"]
                .iter()
                .any(|p| i.mnemonic.starts_with(p));
            let mut i = if control { nop } else { *i };
            i.offset = offset;
            offset += u32::from(i.size);
            list.push(i);
        }
        if let Some(a) = missing {
            unchecked.get_or_insert(format!("{a:#x} does not decode"));
            continue;
        }
        let row_offset = list.last().expect("a window").offset;
        let mut tail = end;
        tail.offset = offset;
        list.push(tail);
        let (program, rendering) = match unrender_lossy(target, &list, &iface) {
            Ok(p) => p,
            Err(e) => {
                unchecked.get_or_insert(format!("the code at {last:#x} does not lift: {e}"));
                continue;
            }
        };
        checked.insert(last);
        let needs = thin_passes::hazards::needs(&program.snapshot, model);
        let Some((row, _)) = rendering.rows().find(|&(_, o)| o == row_offset) else {
            continue;
        };
        let n = &needs[row];
        let waits: Vec<String> = (n.waits.0.iter().zip(&names))
            .filter_map(|(c, f)| c.map(|c| format!("{f}({c})")))
            .collect();
        let valu = !matches!(n.valu, thin_passes::Valu::None);
        if n.states == 0 && waits.is_empty() && !valu {
            continue;
        }
        let text = program.line(row).unwrap_or_default();
        let mut what = Vec::new();
        if n.states > 0 {
            what.push(format!("{} more wait states", n.states));
        }
        if !waits.is_empty() {
            what.push(format!("s_wait_alu {}", waits.join(" ")));
        }
        if valu {
            what.push("a VALU op before it".into());
        }
        let rel = last.wrapping_sub(k.addr) as i64;
        found.insert(
            last,
            Finding {
                kind: Kind::Hazard,
                site: Some(Site {
                    offset: Some(last),
                    text: text.clone(),
                    ..Site::default()
                }),
                detail: Detail::default(),
                message: format!(
                    "{name}{rel:+#x} `{text}` needs {} as executed",
                    what.join(", ")
                ),
            },
        );
    }
    let mut findings: Vec<Finding> = found.into_values().collect();
    if let Some(why) = unchecked {
        findings.push(Finding {
            kind: Kind::Unsupported,
            site: None,
            detail: Detail::default(),
            message: format!("{name}: some executed code not checked for hazards: {why}"),
        });
    }
    Ok(Report {
        checked: checked.len(),
        findings,
    })
}

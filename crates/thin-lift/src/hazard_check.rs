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
        findings.push(Finding {
            kind: Kind::Hazard,
            site: Some(Site {
                index: row,
                offset: Some(k.addr + u64::from(offset)),
                text: text.clone(),
                ..Site::default()
            }),
            detail: Detail::default(),
            message: format!("{name}+{offset:#x} `{text}` needs {}", what.join(", ")),
        });
    }
    Ok(Report {
        checked: rendering.rows().count(),
        findings,
    })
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

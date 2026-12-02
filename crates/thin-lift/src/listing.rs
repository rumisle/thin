//! A kernel's listing (thin's `.s`) laid over its decoded code: the
//! code object stays the source of the instructions; the listing gives
//! them their `.s` lines, spellings and comments, and gives the program
//! its note lines (the claims) and label lines. The listing must encode
//! to exactly the bytes of the code section it covers.

use crate::launch::LoadError;
use thin_emu::Program;
use thin_target::{assemble_with_layout, read_s, Target};

/// Lays the listing `asm` over `code`, decoded from the code section at
/// virtual address `base` holding `text`. Every listed instruction must
/// start where a decoded one starts.
pub fn attach(
    code: &mut Program,
    target: &Target,
    base: u64,
    text: &[u8],
    asm: &str,
) -> Result<(), LoadError> {
    let refuse = |what: String| LoadError(format!("the listing: {what}"));
    let file = read_s(asm, true).map_err(|e| refuse(e.to_string()))?;
    let assembly =
        assemble_with_layout(&file.code, target.hooks()).map_err(|e| refuse(e.to_string()))?;
    if text.get(..assembly.bytes.len()) != Some(assembly.bytes.as_slice()) {
        return Err(refuse(
            "it does not encode to the code object's code section".into(),
        ));
    }
    let listed = thin_emu::read_program(asm, target).map_err(|e| refuse(e.message))?;
    let starts: Vec<u64> = (code.pc_layout.as_ref())
        .ok_or_else(|| refuse("the code has no byte layout".into()))?
        .ranges
        .iter()
        .map(|r| r.0)
        .collect();
    // Listed instruction i is decoded instruction at[i]; at[len] is the
    // one after the last.
    let mut at = Vec::with_capacity(assembly.instructions.len() + 1);
    for r in &assembly.instructions {
        let addr = base + r.start as u64;
        let j = starts
            .binary_search(&addr)
            .map_err(|_| refuse(format!("no decoded instruction at {addr:#x}")))?;
        at.push(j);
    }
    if at.len() != listed.ins.len() {
        return Err(refuse(format!(
            "{} instructions laid out, {} read",
            at.len(),
            listed.ins.len()
        )));
    }
    at.push(at.last().map_or(0, |j| j + 1));
    for (i, ins) in listed.ins.iter().enumerate() {
        let d = &mut code.ins[at[i]];
        d.text.clone_from(&ins.text);
        d.comment.clone_from(&ins.comment);
        d.line = ins.line;
    }
    code.sections = (listed.sections.iter())
        .map(|(n, t, l)| (at[*n], t.clone(), *l))
        .collect();
    code.label_lines = (listed.label_lines.iter())
        .map(|(n, l)| (at[*n], *l))
        .collect();
    Ok(())
}

/// The manifest facts the code object also carries (thin's kernels).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    /// The kernel symbol.
    pub symbol: String,
    /// The kernarg segment's bytes.
    pub kernarg_bytes: u32,
    /// Static LDS bytes.
    pub lds: u32,
    /// Work-items per workgroup.
    pub wgsize: u32,
    /// Whether the workgroup id y is enabled.
    pub wgy: bool,
    /// Next free VGPR, AGPR and SGPR.
    pub vgpr: u32,
    /// AGPRs.
    pub agpr: u32,
    /// SGPRs.
    pub sgpr: u32,
    /// Preloaded kernarg dwords, when the manifest records them.
    pub preload: Option<u32>,
    /// The arguments' (name, offset, bytes).
    pub args: Vec<(String, u32, u32)>,
}

/// Checks a thin kernel's manifest against its code object, refusing a
/// mismatch: the facts both carry agree (the metadata's register counts
/// at least the manifest's, the writer adding the registers the hardware
/// reserves), and each argument lies in the kernarg segment, aligned to
/// its size (up to 8), overlapping no other.
pub fn cross_check(
    spec: &thin_emu::machine::launch::LaunchSpec,
    m: &Manifest,
) -> Result<(), LoadError> {
    let r = &spec.resources;
    let e = &spec.entry_state;
    let preload = e.preload.map_or(0, |p| p.length);
    let pairs: [(&str, u64, u64); 6] = [
        (
            "kernarg_bytes",
            m.kernarg_bytes.into(),
            spec.kernarg_size.into(),
        ),
        ("lds", m.lds.into(), r.lds.into()),
        ("wgsize", m.wgsize.into(), r.max_flat_workgroup_size.into()),
        ("wgy", m.wgy.into(), e.workgroup_ids[1].into()),
        (
            "preload",
            m.preload.unwrap_or(preload).into(),
            preload.into(),
        ),
        ("agpr", m.agpr.into(), r.agpr_meta.into()),
    ];
    let mismatch = |what: &str, ours: String, theirs: String| {
        LoadError(format!(
            "the manifest's {what} {ours}; the code object's {theirs}"
        ))
    };
    if m.symbol != spec.symbol {
        return Err(mismatch("symbol", m.symbol.clone(), spec.symbol.clone()));
    }
    for (what, ours, theirs) in pairs {
        if ours != theirs {
            return Err(mismatch(what, ours.to_string(), theirs.to_string()));
        }
    }
    if m.vgpr.max(1) > r.vgpr || m.vgpr.max(1) > r.vgpr_meta {
        return Err(mismatch(
            "vgpr",
            m.vgpr.to_string(),
            format!("{} allocated, {} in the metadata", r.vgpr, r.vgpr_meta),
        ));
    }
    if m.sgpr > r.sgpr_meta {
        return Err(mismatch(
            "sgpr",
            m.sgpr.to_string(),
            r.sgpr_meta.to_string(),
        ));
    }
    let mut spans: Vec<(u32, u32, &str)> = Vec::new();
    for (name, offset, bytes) in &m.args {
        let align = (*bytes).clamp(1, 8);
        if offset % align != 0 || offset + bytes > m.kernarg_bytes {
            return Err(LoadError(format!(
                "the manifest's argument {name} at {offset} ({bytes} bytes): not aligned to \
                 {align} or past the {}-byte kernarg segment",
                m.kernarg_bytes
            )));
        }
        if let Some((_, _, other)) =
            (spans.iter()).find(|(o, b, _)| offset < &(o + b) && *o < offset + bytes)
        {
            return Err(LoadError(format!(
                "the manifest's arguments {other} and {name} overlap"
            )));
        }
        spans.push((*offset, *bytes, name));
    }
    Ok(())
}

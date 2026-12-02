//! The static hazard check of a loaded kernel: its code rebuilt into
//! physical IR ([`crate::program::unrender`]) with every instruction of
//! the stream kept (the `s_nop`, `s_wait_alu` and `s_delay_alu` already
//! there count), and the target's hazard model run over it. An
//! instruction whose wait states, `s_wait_alu` counts or VALU op are not
//! met is a `hazard` finding; delay hints are hints, not hazards.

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

//! Concrete target instances and their registry.
//!
//! Each target instance owns its instruction tables, encoder/decoder, line
//! syntax, code-object facts, hazard model, matrix layouts and emulator
//! hooks. It is the only crate that names target instances.
//!
//! The registry pairs a target with its hardware analyses. Instances are
//! fixed at build time. Every successful decode must re-encode byte for
//! byte, and every encoded instruction must decode.
//!
//! The registry exposes names, default_name, get, hazards and machine
//! numbers; physical encoding/decoding and instruction data are also
//! available to lifting.

use thin_formats::Machine;
use thin_target::{assemble, CodeItem, Error, Target};

pub use decode::{Decode, DecodeError, Instruction};

/// The ELF machine number (`e_flags & 0xFF`) of each registered target.
pub static MACHINES: [Machine; 3] = [
    Machine {
        number: 0x4E,
        target: gfx1201::NAME,
    },
    Machine {
        number: 0x4C,
        target: gfx942::NAME,
    },
    Machine {
        number: 0x4F,
        target: gfx950::NAME,
    },
];

mod cdna;
pub mod decode;
mod gfx1201;
pub use gfx1201::vopd;
mod gfx942;
mod gfx950;
mod tables;

use std::sync::OnceLock;

/// The hazard model of the target of that name: its rules
/// and its own pass, which the generic passes call through the hook.
pub fn hazards(name: &str) -> Result<&'static dyn thin_passes::hazards::HazardModel, Error> {
    match name {
        gfx1201::NAME => Ok(&gfx1201::hazards::Model),
        gfx942::NAME => Ok(&gfx942::HAZARD_MODEL),
        gfx950::NAME => Ok(&gfx950::HAZARD_MODEL),
        _ => get(name).map(|_| unreachable!("every registered target has a hazard model")),
    }
}

/// The hazard model the checker of foreign (non-thin) code uses: LLVM's
/// readings where thin's own placement ([`hazards`]) is more
/// conservative (docs/dev/hazard-rules.md). Never used to place thin's
/// waits.
pub fn hazards_foreign(
    name: &str,
) -> Result<&'static dyn thin_passes::hazards::HazardModel, Error> {
    match name {
        gfx1201::NAME => Ok(&gfx1201::hazards::ForeignModel),
        gfx942::NAME => Ok(&cdna::hazards::Cdna3ForeignModel),
        gfx950::NAME => Ok(&cdna::hazards::Cdna4ForeignModel),
        _ => get(name).map(|_| unreachable!("every registered target has a hazard model")),
    }
}

/// The hardware bounds of the target's wait-state rules (what its hardware
/// needs, where measured; else each rule's own states, unmeasured): the
/// emulator's model of a read inside a hazard window and the static check's
/// "inside the hardware bound" column. Measured: gfx942.
pub fn hw_bounds(name: &str) -> Result<&'static dyn thin_passes::hazards::HwBounds, Error> {
    match name {
        gfx942::NAME => Ok(&cdna::hw_bounds::Gfx942),
        gfx1201::NAME | gfx950::NAME => Ok(&thin_passes::hazards::Unmeasured),
        _ => get(name).map(|_| unreachable!("every registered target has hardware bounds")),
    }
}

/// The known target names, in the registry's order. The first is
/// the default.
pub fn names() -> &'static [&'static str] {
    &[gfx1201::NAME, gfx942::NAME, gfx950::NAME]
}

/// The default target's name.
pub fn default_name() -> &'static str {
    names()[0]
}

/// The target of that name, built on first use and shared; an unknown
/// name is `"<name>: not a target (one of <names>)"`. A target
/// that fails to build is a bug of its module, so that panics.
pub fn get(name: &str) -> Result<&'static Target, Error> {
    static GFX1201: OnceLock<Target> = OnceLock::new();
    static GFX942: OnceLock<Target> = OnceLock::new();
    static GFX950: OnceLock<Target> = OnceLock::new();
    match name {
        gfx1201::NAME => Ok(GFX1201.get_or_init(|| {
            gfx1201::build().unwrap_or_else(|e| panic!("gfx1201 does not build: {e}"))
        })),
        gfx942::NAME => Ok(GFX942.get_or_init(|| {
            gfx942::build().unwrap_or_else(|e| panic!("gfx942 does not build: {e}"))
        })),
        gfx950::NAME => Ok(GFX950.get_or_init(|| {
            gfx950::build().unwrap_or_else(|e| panic!("gfx950 does not build: {e}"))
        })),
        _ => Err(Error::Value(format!(
            "{name}: not a target (one of {})",
            names().join(", ")
        ))),
    }
}

/// The physical IR form of a decoded instruction. Encoder-proved fields
/// and source modifiers may extend the target's narrower DSL authoring form.
/// Input must come from this target's decoder; edited IR is still verified
/// and checked by the encoder when rendered.
pub fn physical_form(
    name: &str,
    instruction: &Instruction,
) -> Result<&'static thin_target::Form, Error> {
    match name {
        gfx1201::NAME => gfx1201::decoder::physical_form(instruction),
        gfx942::NAME => gfx942::physical_form(instruction),
        gfx950::NAME => gfx950::physical_form(instruction),
        _ => get(name).map(|_| unreachable!("registered target has physical forms")),
    }
}

/// A dual-issue (VOPD) instruction at `at` on a target that has them, as
/// its two operations; none when the target has no VOPD or the bytes are
/// not one.
pub fn dual(name: &str, bytes: &[u8], at: usize) -> Option<Result<vopd::Vopd, String>> {
    (name == gfx1201::NAME && vopd::is_vopd(bytes, at)).then(|| vopd::decode(bytes, at))
}

/// The bytes thin writes for an instruction the decoder refused, when the
/// target knows the difference changes nothing (on gfx1201: an unused VOP3
/// source holding the inline 0 rather than 0; a literal holding an inline
/// constant's value; on CDNA: a literal holding an inline constant's value).
/// For loaders of code thin did not write; the decoder
/// stays strict. The bytes may be shorter than the instruction.
pub fn as_written(name: &str, e: &decode::DecodeError) -> Option<Vec<u8>> {
    match name {
        gfx1201::NAME => gfx1201::decoder::as_written(e),
        gfx942::NAME => gfx942::decoder().ok()?.as_written(e),
        gfx950::NAME => gfx950::decoder().ok()?.as_written(e),
        _ => None,
    }
}

/// The decoder of the target of that name, built on first use and shared.
pub fn decoder(name: &str) -> Result<&'static dyn Decode, Error> {
    match name {
        gfx1201::NAME => Ok(gfx1201::decoder::decoder()?),
        gfx942::NAME => Ok(gfx942::decoder()?),
        gfx950::NAME => Ok(gfx950::decoder()?),
        _ => get(name).map(|_| unreachable!("every registered target has a decoder")),
    }
}

/// Decodes a word sequence of the target of that name (see [`Decode`]);
/// an unknown target is a refusal at offset 0.
pub fn decode(name: &str, bytes: &[u8]) -> Result<Vec<Instruction>, DecodeError> {
    match decoder(name) {
        Ok(d) => d.decode(bytes),
        Err(e) => Err(DecodeError {
            offset: 0,
            bits: 0,
            len: 0,
            size: None,
            why: decode::Why::NoEncoding,
            class: "",
            mnemonic: None,
            field: None,
            detail: e.to_string(),
        }),
    }
}

/// The bytes of decoded instructions, through the target's line encoder
/// and the assembler: each instruction's text, with a label `.L<offset>`
/// at every branch target.
pub fn encode(name: &str, instructions: &[Instruction]) -> Result<Vec<u8>, Error> {
    let target = get(name)?;
    let mut targets: Vec<u32> = instructions
        .iter()
        .filter_map(Instruction::branch_target)
        .collect();
    targets.sort_unstable();
    targets.dedup();
    let mut items = Vec::with_capacity(instructions.len() + targets.len());
    let mut next = targets.iter().peekable();
    for (k, i) in instructions.iter().enumerate() {
        while let Some(&&t) = next.peek() {
            if t > i.offset {
                break;
            }
            items.push(CodeItem::Label {
                name: decode::label(t),
                line: k + 1,
            });
            next.next();
        }
        items.push(CodeItem::Ins {
            text: i.to_string(),
            comment: String::new(),
            line: k + 1,
        });
    }
    for &t in next {
        items.push(CodeItem::Label {
            name: decode::label(t),
            line: instructions.len() + 1,
        });
    }
    assemble(&items, target.hooks())
}

/// The bytes of one decoded instruction through the target's line
/// encoder; a branch is placed at the instruction's own offset, so its
/// target need not be among the bytes.
pub fn encode_one(name: &str, i: &Instruction) -> Result<Vec<u8>, String> {
    let target = get(name).map_err(|e| e.to_string())?;
    match target.hooks().encode(&i.to_string())? {
        thin_target::Encoded::Bytes(bytes) => Ok(bytes),
        thin_target::Encoded::Branch { raw, label } => {
            let to = i.branch_target().filter(|&t| decode::label(t) == label);
            let to = to.ok_or_else(|| format!("{i}: the branch names {label}"))?;
            let d = (i64::from(to) - (i64::from(i.offset) + 4)).div_euclid(4);
            Ok((raw | (d as u32 & 0xFFFF)).to_le_bytes().to_vec())
        }
    }
}

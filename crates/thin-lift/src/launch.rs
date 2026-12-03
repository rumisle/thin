//! A code object's kernel as the emulator launches it: the image mapped as
//! a loader maps it, every function decoded, the descriptor's entry state
//! and resources, the metadata's argument table. Anything the emulator does
//! not model refuses the load (`LoadError`, the emulator's `unsupported`);
//! nothing is silently ignored. See docs/dev/emu-code-objects.md.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use thin_emu::machine::launch::{
    Arg, ArgKind, EntryState, Fixup, Hidden, Image, LaunchSpec, Preload, Resources, Segment,
    UserValue,
};
use thin_emu::{Ins, Program};
use thin_formats::Value;
use thin_target::Target;

use crate::interface::{read_interface, UserValue as IfaceUser};
use crate::object::{self, Object};

/// A refused load: what the emulator does not model, or a malformed image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadError(pub String);

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LoadError {}

fn refuse<T>(msg: impl Into<String>) -> Result<T, LoadError> {
    Err(LoadError(msg.into()))
}

const ET_DYN: u16 = 3;
const R_AMDGPU_NONE: u32 = 0;
const R_AMDGPU_ABS32_LO: u32 = 1;
const R_AMDGPU_ABS32_HI: u32 = 2;
const R_AMDGPU_ABS64: u32 = 3;
const R_AMDGPU_ABS32: u32 = 6;
const R_AMDGPU_RELATIVE64: u32 = 13;
const SHF_EXECINSTR: u64 = 4;
const STT_OBJECT: u8 = 1;

/// The ELF image of a clang offload bundle's entry for `target`, or the
/// bytes themselves when they are not a bundle.
pub fn unbundle(bytes: &[u8], target: &str) -> Result<Vec<u8>, LoadError> {
    const MAGIC: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";
    if bytes.starts_with(b"CCOB") {
        return refuse(
            "a compressed offload bundle: unbundle it first (clang-offload-bundler --unbundle)",
        );
    }
    if !bytes.starts_with(MAGIC) {
        return Ok(bytes.to_vec());
    }
    let u64_at = |at: usize| -> Result<u64, LoadError> {
        bytes
            .get(at..at + 8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
            .ok_or_else(|| LoadError("a truncated offload bundle".into()))
    };
    let n = u64_at(MAGIC.len())? as usize;
    let mut at = MAGIC.len() + 8;
    let mut ids = Vec::new();
    for _ in 0..n {
        let (offset, size, len) = (u64_at(at)?, u64_at(at + 8)?, u64_at(at + 16)? as usize);
        let id = bytes
            .get(at + 24..at + 24 + len)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .ok_or_else(|| LoadError("a truncated offload bundle".into()))?;
        at += 24 + len;
        // e.g. "hipv4-amdgcn-amd-amdhsa--gfx1201" (feature suffixes allowed).
        let arch = id.rsplit("--").next().unwrap_or("");
        if arch.split(':').next() == Some(target) {
            return bytes
                .get(offset as usize..(offset + size) as usize)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| LoadError("a truncated offload bundle".into()));
        }
        ids.push(id);
    }
    refuse(format!(
        "the offload bundle has no {target} entry (it has {ids:?})"
    ))
}

/// The names of the kernels of an image (symbols with a descriptor).
pub fn kernels(img: &[u8]) -> Result<Vec<String>, LoadError> {
    let o = object::read(img).map_err(|e| LoadError(e.0))?;
    Ok(o.kernels
        .iter()
        .filter(|k| k.descriptor.is_some())
        .map(|k| k.name.clone())
        .collect())
}

fn word(d: &[u8; 64], at: usize) -> u32 {
    u32::from_le_bytes(d[at..at + 4].try_into().expect("4 bytes"))
}

fn bits(v: u32, lo: u32, n: u32) -> u32 {
    (v >> lo) & ((1 << n) - 1)
}

/// Every descriptor bit modelled, refused or recorded (the table of
/// docs/dev/emu-code-objects.md 5.5). `cdna`: a gfx9-family target.
/// `float_mode`: the target's MODE round and denormal fields are modelled.
fn check_descriptor(
    d: &[u8; 64],
    cdna: bool,
    float_mode: bool,
    notes: &mut Vec<String>,
) -> Result<(), LoadError> {
    let rsrc1 = word(d, 48);
    let rsrc2 = word(d, 52);
    let rsrc3 = word(d, 44);
    let props = u32::from(u16::from_le_bytes([d[56], d[57]]));
    let preload = u16::from_le_bytes([d[58], d[59]]);
    if d[12..16]
        .iter()
        .chain(&d[24..44])
        .chain(&d[60..64])
        .any(|&b| b != 0)
    {
        return refuse("reserved kernel-descriptor bytes are not zero");
    }
    let named = |bit: u32, what: &str| -> Result<(), LoadError> {
        if rsrc1 >> bit & 1 != 0 {
            return refuse(format!("COMPUTE_PGM_RSRC1.{what} = 1 is not modelled"));
        }
        Ok(())
    };
    named(20, "PRIV")?;
    named(22, "DEBUG_MODE")?;
    named(24, "BULKY")?;
    named(25, "CDBG_USER")?;
    if bits(rsrc1, 27, 2) != 0 {
        return refuse("reserved COMPUTE_PGM_RSRC1 bits 27-28 are set");
    }
    if rsrc1 >> 26 & 1 != 0 {
        return refuse("COMPUTE_PGM_RSRC1.FP16_OVFL = 1 is not modelled yet");
    }
    if bits(rsrc1, 12, 4) != 0 && !float_mode {
        return refuse("a float round mode other than round-to-nearest-even is not modelled yet");
    }
    if bits(rsrc1, 16, 4) != 0xF && !float_mode {
        return refuse(format!(
            "float denorm mode {:#x}: denormal flushing is not modelled yet",
            bits(rsrc1, 16, 4)
        ));
    }
    if cdna {
        if rsrc1 >> 21 & 1 == 0 {
            return refuse("COMPUTE_PGM_RSRC1.ENABLE_DX10_CLAMP = 0 is not modelled");
        }
        if rsrc1 >> 23 & 1 == 0 {
            return refuse("COMPUTE_PGM_RSRC1.ENABLE_IEEE_MODE = 0 is not modelled");
        }
        if bits(rsrc1, 29, 3) != 0 {
            return refuse("COMPUTE_PGM_RSRC1 bits 29-31 are reserved on this target");
        }
    } else if rsrc1 >> 23 & 1 != 0 {
        return refuse("COMPUTE_PGM_RSRC1 bit 23 is reserved on this target");
    }
    if bits(rsrc2, 24, 7) != 0 {
        return refuse(
            "floating-point exception enables (COMPUTE_PGM_RSRC2 bits 24-30) are not modelled",
        );
    }
    if bits(rsrc2, 15, 9) != 0 {
        return refuse("COMPUTE_PGM_RSRC2.GRANULATED_LDS_SIZE must be 0");
    }
    if bits(rsrc2, 13, 2) != 0 {
        return refuse("address-watch and memory exception enables are not modelled");
    }
    if rsrc2 >> 31 != 0 {
        return refuse("reserved COMPUTE_PGM_RSRC2 bit 31 is set");
    }
    if rsrc2 >> 6 & 1 != 0 {
        return refuse(if cdna {
            "COMPUTE_PGM_RSRC2.ENABLE_TRAP_HANDLER is not modelled"
        } else {
            "COMPUTE_PGM_RSRC2.ENABLE_DYNAMIC_VGPR is not modelled"
        });
    }
    if cdna {
        if rsrc3 >> 16 & 1 != 0 {
            return refuse("COMPUTE_PGM_RSRC3.TG_SPLIT = 1 is not modelled");
        }
        if rsrc3 & !0x3F & !(1 << 16) != 0 {
            return refuse(format!(
                "COMPUTE_PGM_RSRC3 bits {:#x} are not modelled",
                rsrc3 & !0x3F & !(1 << 16)
            ));
        }
    } else {
        // INST_PREF_SIZE (bits 4-11) only prefetches.
        if bits(rsrc3, 4, 8) != 0 {
            notes.push(format!(
                "INST_PREF_SIZE {} (prefetch only)",
                bits(rsrc3, 4, 8)
            ));
        }
        if rsrc3 & !(0xFF << 4) != 0 {
            return refuse(format!(
                "COMPUTE_PGM_RSRC3 bits {:#x} are not modelled",
                rsrc3 & !(0xFF << 4)
            ));
        }
    }
    if props & 1 != 0 {
        return refuse(
            "the private segment buffer user SGPRs are not modelled (architected flat scratch)",
        );
    }
    if props >> 5 & 1 != 0 {
        return refuse("flat scratch init is not modelled (architected flat scratch)");
    }
    if props & !(0x7F | 1 << 10 | 1 << 11) != 0 {
        return refuse(format!(
            "kernel code property bits {props:#x} are not modelled"
        ));
    }
    if preload != 0 && !cdna {
        return refuse("kernarg preload on a target without it");
    }
    Ok(())
}

/// Metadata keys of a kernel the loader knows: modelled or informational.
const KERNEL_KEYS: &[&str] = &[
    ".name",
    ".symbol",
    ".args",
    ".kernarg_segment_size",
    ".kernarg_segment_align",
    ".group_segment_fixed_size",
    ".private_segment_fixed_size",
    ".wavefront_size",
    ".sgpr_count",
    ".vgpr_count",
    ".agpr_count",
    ".sgpr_spill_count",
    ".vgpr_spill_count",
    ".max_flat_workgroup_size",
    ".reqd_workgroup_size",
    ".workgroup_size_hint",
    ".vec_type_hint",
    ".device_enqueue_symbol",
    ".uses_dynamic_stack",
    ".uniform_work_group_size",
    ".language",
    ".language_version",
    ".kind",
    ".workgroup_processor_mode",
    ".uses_cluster",
    ".cluster_dims",
];

/// Metadata keys of an argument the loader knows.
const ARG_KEYS: &[&str] = &[
    ".name",
    ".type_name",
    ".offset",
    ".size",
    ".value_kind",
    ".value_type",
    ".pointee_align",
    ".address_space",
    ".access",
    ".actual_access",
    ".is_const",
    ".is_restrict",
    ".is_volatile",
    ".is_pipe",
];

fn int(v: &Value, key: &str) -> Option<u64> {
    match v.get(key) {
        Some(Value::Int(n)) => u64::try_from(*n).ok(),
        _ => None,
    }
}

fn text<'v>(v: &'v Value, key: &str) -> Option<&'v str> {
    match v.get(key) {
        Some(Value::Str(s)) => Some(s),
        _ => None,
    }
}

fn keys(v: &Value) -> Vec<&str> {
    match v {
        Value::Map(m) => m.iter().map(|(k, _)| k.as_str()).collect(),
        _ => Vec::new(),
    }
}

/// A hidden argument's kind and its ABI size.
fn hidden(kind: &str) -> Option<(Hidden, u32)> {
    let axis = |s: &str| match s.as_bytes().last() {
        Some(b'x') => Some(0),
        Some(b'y') => Some(1),
        Some(b'z') => Some(2),
        _ => None,
    };
    let k = kind.strip_prefix("hidden_")?;
    Some(match k {
        "block_count_x" | "block_count_y" | "block_count_z" => (Hidden::BlockCount(axis(k)?), 4),
        "group_size_x" | "group_size_y" | "group_size_z" => (Hidden::GroupSize(axis(k)?), 2),
        "remainder_x" | "remainder_y" | "remainder_z" => (Hidden::Remainder(axis(k)?), 2),
        "global_offset_x" | "global_offset_y" | "global_offset_z" => {
            (Hidden::GlobalOffset(axis(k)?), 8)
        }
        "grid_dims" => (Hidden::GridDims, 2),
        "dynamic_lds_size" => (Hidden::DynamicLdsSize, 4),
        "private_base" => (Hidden::PrivateBase, 4),
        "shared_base" => (Hidden::SharedBase, 4),
        "queue_ptr" => (Hidden::QueuePtr, 8),
        "heap_v1" => (Hidden::Heap, 8),
        // A launch that is not cooperative, enqueues nothing and signals
        // nothing gets null pointers (measured on gfx1201 under HIP).
        "multigrid_sync_arg" | "default_queue" | "completion_action" => (Hidden::Zero, 8),
        "printf_buffer" | "hostcall_buffer" => (Hidden::Sentinel(kind.to_owned()), 8),
        "none" | "tool_correlation_id" => (Hidden::Zero, 0),
        _ => return None,
    })
}

fn arguments(meta: &Value, notes: &mut Vec<String>) -> Result<Vec<Arg>, LoadError> {
    let list = match meta.get(".args") {
        Some(Value::Array(a)) => a.as_slice(),
        None => &[],
        _ => return refuse(".args: expected an array"),
    };
    let mut out = Vec::new();
    for a in list {
        for k in keys(a) {
            if !ARG_KEYS.contains(&k) {
                notes.push(format!("unknown argument metadata key {k}"));
            }
        }
        let name = text(a, ".name").map(str::to_owned);
        let what = name.clone().unwrap_or_else(|| "an unnamed argument".into());
        let (Some(offset), Some(size)) = (int(a, ".offset"), int(a, ".size")) else {
            return refuse(format!("{what}: no .offset or .size"));
        };
        let vk = text(a, ".value_kind").unwrap_or("");
        let kind = match vk {
            "by_value" => ArgKind::ByValue,
            "global_buffer" => ArgKind::GlobalBuffer,
            "dynamic_shared_pointer" => {
                ArgKind::DynamicSharedPointer(int(a, ".pointee_align").unwrap_or(1) as u32)
            }
            "image" | "sampler" | "pipe" | "queue" => {
                return refuse(format!("{what}: a {vk} argument is not modelled"))
            }
            _ => match hidden(vk) {
                Some((h, abi)) => {
                    if abi != 0 && size != u64::from(abi) {
                        return refuse(format!("{what}: {vk} of {size} bytes, the ABI's is {abi}"));
                    }
                    ArgKind::Hidden(h)
                }
                None => return refuse(format!("{what}: argument kind {vk:?} is not modelled")),
            },
        };
        let access = text(a, ".actual_access").or_else(|| text(a, ".access"));
        out.push(Arg {
            name,
            offset: offset as u32,
            size: size as u32,
            kind,
            type_name: text(a, ".type_name").map(str::to_owned),
            read_only: access == Some("read_only"),
        });
    }
    Ok(out)
}

/// One decoded function: its instructions' (offset in `.text`, size,
/// text), or why it did not decode.
struct Function {
    name: String,
    start: usize,
    end: usize,
    decoded: Result<Vec<(usize, usize, String)>, String>,
    /// The illegal dual-issue instructions: (offset, size, text, why).
    illegal: Vec<(usize, usize, String, String)>,
}

fn decode_function(
    target: &str,
    d: &dyn thin_targets::Decode,
    text: &[u8],
    name: &str,
    start: usize,
    end: usize,
    notes: &mut Vec<String>,
) -> Function {
    let mut out = Vec::new();
    let mut at = start;
    let mut err = None;
    let mut lenient = Vec::new();
    let mut illegal = Vec::new();
    while at < end {
        // A dual-issue instruction runs as its two operations: X on its
        // first dword's range, Y on the rest.
        match thin_targets::dual(target, text, at) {
            Some(Ok(v)) => {
                for why in &v.illegal {
                    notes.push(format!(
                        "encoding: {name}+{:#x} `{}`: {why}",
                        at - start,
                        v.text
                    ));
                }
                if !v.illegal.is_empty() {
                    illegal.push((at, v.size, v.text.clone(), v.illegal.join("; ")));
                }
                // Y first when it reads X's destination (both read
                // their sources before either writes).
                let (first, second) = if v.y_first { (v.y, v.x) } else { (v.x, v.y) };
                out.push((at, 4, first));
                out.push((at + 4, v.size - 4, second));
                at += v.size;
                continue;
            }
            Some(Err(e)) => {
                err = Some(format!("{name}+{:#x}: {e}", at - start));
                break;
            }
            None => {}
        }
        match decode_lenient(target, d, text, at, &mut lenient) {
            Ok((i, size)) => {
                out.push((at, size, i.to_string()));
                at += size;
                // Padding after the last s_endpgm: s_code_end and zero
                // words are not code.
            }
            Err(e) => {
                let word = text
                    .get(at..at + 4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
                if matches!(word, Some(0 | 0xBF9F_0000)) && out.iter().any(|x| x.2 == "s_endpgm") {
                    break;
                }
                err = Some(format!("{name}+{:#x}: {e}", at - start));
                break;
            }
        }
    }
    if let Some(&first) = lenient.first() {
        notes.push(format!(
            "encoding: {name}: {} instruction(s) (first at +{:#x}) are encoded \
             otherwise than thin writes them (an unused field, a literal for an inline \
             constant) to the same effect; read as thin writes them",
            lenient.len(),
            first - start
        ));
    }
    Function {
        name: name.to_owned(),
        start,
        end,
        decoded: err.map_or(Ok(out), Err),
        illegal,
    }
}

/// One instruction at `at` and its size; one the decoder refuses only for
/// an encoding choice that changes nothing ([`thin_targets::as_written`])
/// is read as thin writes it, at its own size (its offset added to
/// `lenient`).
fn decode_lenient(
    target: &str,
    d: &dyn thin_targets::Decode,
    text: &[u8],
    at: usize,
    lenient: &mut Vec<usize>,
) -> Result<(thin_targets::decode::Instruction, usize), thin_targets::decode::DecodeError> {
    let first = match d.decode_at(text, at) {
        Ok(i) => {
            let n = usize::from(i.size);
            return Ok((i, n));
        }
        Err(e) => e,
    };
    let size = first.size.map_or(usize::from(first.len), usize::from);
    let mut e = first.clone();
    for _ in 0..3 {
        let Some(word) = thin_targets::as_written(target, &e) else {
            break;
        };
        match d.decode_at(&word, 0) {
            Ok(i) => {
                lenient.push(at);
                return Ok((i, size));
            }
            Err(again) => e = again,
        }
    }
    Err(first)
}

/// The instructions of `text[start..end]` as the loader reads them: an
/// encoding thin writes otherwise read as thin writes it, a dual issue as
/// its two operations (each re-encoded as the VALU instruction it is, at
/// the dual issue's offset and the next dword's). Offsets are from
/// `start`; branch targets are offsets in `text`, so pass `start` 0 and
/// the code's own bytes for targets in the same space. Padding after the
/// last `s_endpgm` ends the code.
pub fn instructions(
    target: &Target,
    text: &[u8],
    start: usize,
    end: usize,
) -> Result<Vec<thin_targets::decode::Instruction>, String> {
    let d = thin_targets::decoder(target.name()).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    let mut at = start;
    let mut lenient = Vec::new();
    let one = |line: &str| -> Result<thin_targets::decode::Instruction, String> {
        match target.hooks().encode(line) {
            Ok(thin_target::Encoded::Bytes(b)) => d.decode_at(&b, 0).map_err(|e| e.to_string()),
            _ => Err(format!("`{line}` does not encode")),
        }
    };
    while at < end {
        let rel = (at - start) as u32;
        if let Some(v) = thin_targets::dual(target.name(), text, at) {
            let v = v.map_err(|e| format!("{rel:#x}: {e}"))?;
            let (first, second) = if v.y_first { (v.y, v.x) } else { (v.x, v.y) };
            let mut a = one(&first)?;
            let mut b = one(&second)?;
            (a.offset, a.size) = (rel, 4);
            (b.offset, b.size) = (rel + 4, (v.size - 4) as u8);
            out.push(a);
            out.push(b);
            at += v.size;
            continue;
        }
        match decode_lenient(target.name(), d, text, at, &mut lenient) {
            Ok((mut i, size)) => {
                (i.offset, i.size) = (rel, size as u8);
                out.push(i);
                at += size;
            }
            Err(e) => {
                let word = text
                    .get(at..at + 4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
                if matches!(word, Some(0 | 0xBF9F_0000))
                    && out.iter().any(|i| i.mnemonic == "s_endpgm")
                {
                    break;
                }
                return Err(format!("{rel:#x}: {e}"));
            }
        }
    }
    Ok(out)
}

/// Loads one kernel of an ELF image (`kernel`: its symbol, with or without
/// `.kd`; none: the image's only kernel).
pub fn load(img: &[u8], kernel: Option<&str>) -> Result<LaunchSpec, LoadError> {
    load_listed(img, kernel, None)
}

/// [`load`] with the kernel's listing (thin's `.s`) laid over its code
/// ([`crate::listing::attach`]).
pub fn load_listed(
    img: &[u8],
    kernel: Option<&str>,
    listing: Option<&str>,
) -> Result<LaunchSpec, LoadError> {
    if img.len() >= 18 && u16::from_le_bytes([img[16], img[17]]) != ET_DYN {
        return refuse("not a linked code object (ELF type is not ET_DYN): link it first");
    }
    let o = object::read(img).map_err(|e| LoadError(e.0))?;
    let target = thin_targets::get(o.target).map_err(|e| LoadError(e.to_string()))?;
    let with_kd: Vec<&object::Kernel> = o
        .kernels
        .iter()
        .filter(|k| k.descriptor.is_some())
        .collect();
    let k = match kernel {
        Some(name) => {
            let name = name.strip_suffix(".kd").unwrap_or(name);
            with_kd
                .iter()
                .find(|k| k.name == name)
                .copied()
                .ok_or_else(|| {
                    LoadError(format!(
                        "no kernel {name}; the image has {:?}",
                        with_kd.iter().map(|k| &k.name).collect::<Vec<_>>()
                    ))
                })?
        }
        None => match with_kd.as_slice() {
            [k] => k,
            ks => {
                return refuse(format!(
                    "{} kernels, name one: {:?}",
                    ks.len(),
                    ks.iter().map(|k| &k.name).collect::<Vec<_>>()
                ))
            }
        },
    };
    let desc = k.descriptor.expect("a kernel with a descriptor");
    let meta = k
        .metadata
        .clone()
        .ok_or_else(|| LoadError(format!("{}: no metadata entry", k.name)))?;
    let cdna = target.file('a').is_some();
    let mut notes = Vec::new();
    let kd_name = format!("{}.kd", k.name);
    if let Some(kd) = o.symbols.iter().find(|s| s.name == kd_name) {
        let offset = i64::from_le_bytes(desc[16..24].try_into().expect("8 bytes"));
        check_entry(kd.value, offset, k.addr, &k.name)?;
    }
    check_descriptor(&desc, cdna, target.hooks().float_mode(), &mut notes)?;
    for key in keys(&meta) {
        if !KERNEL_KEYS.contains(&key) {
            notes.push(format!("unknown kernel metadata key {key}"));
        }
    }
    let (iface, _) = read_interface(&desc, &meta).map_err(|e| LoadError(e.0))?;
    let abi = version(&o);
    let wave = if target.file('a').is_some() { 64 } else { 32 };
    if iface.wave_size != wave {
        return refuse(format!(
            "a wave{} kernel; {} runs wave{wave}",
            iface.wave_size,
            target.name()
        ));
    }
    check_agreement(&desc, &meta, &iface)?;
    let resources = resources(target, &desc, &meta)?;
    let entry_state = entry_state(&desc, &iface)?;
    let mut args = arguments(&meta, &mut notes)?;
    for a in &mut args {
        if !matches!(a.kind, ArgKind::Hidden(_)) && a.offset + a.size > iface.kernarg_size {
            return refuse(format!("argument at {} past the kernarg segment", a.offset));
        }
    }
    // The code: every function of the executable sections.
    let text_section = o
        .sections
        .iter()
        .find(|s| s.flags & SHF_EXECINSTR != 0 && (s.addr..s.addr + s.size).contains(&k.addr))
        .ok_or_else(|| LoadError(format!("{}: its code is in no executable section", k.name)))?;
    let text = img
        .get(text_section.offset as usize..(text_section.offset + text_section.size) as usize)
        .ok_or_else(|| LoadError("the code section lies past the image".into()))?;
    let base = text_section.addr;
    // Decoding the section and reading its text back is the bulk of a load and
    // the same for every kernel of the image: done once per image, shared.
    let decoded = decoded_section(
        img,
        &o,
        target,
        text_section.offset,
        base,
        text,
        text_section.size,
    )?;
    notes.extend(decoded.notes.iter().cloned());
    let functions = &decoded.functions;
    // The entry: the descriptor's address plus its signed entry offset.
    let kd = format!("{}.kd", k.name);
    let kd_addr = o
        .symbols
        .iter()
        .find(|s| s.name == kd)
        .map_or(k.addr, |s| s.value);
    let entry_vaddr = kd_addr.wrapping_add_signed(i64::from_le_bytes(
        desc[16..24].try_into().expect("8 bytes"),
    ));
    if !(base..base + text_section.size).contains(&entry_vaddr) {
        return refuse(format!(
            "{}: the entry {entry_vaddr:#x} is outside the code",
            k.name
        ));
    }
    let entry_off = (entry_vaddr - base) as usize;
    let mine = functions
        .iter()
        .find(|f| f.start <= entry_off && entry_off < f.end.max(f.start + 1))
        .ok_or_else(|| LoadError(format!("{}: the entry is in no function", k.name)))?;
    if let Err(e) = &mine.decoded {
        return refuse(format!("the kernel's own code does not decode: {e}"));
    }
    for f in functions {
        if let Err(e) = &f.decoded {
            notes.push(format!(
                "undecodable code in {} (not reachable from the entry at load): {e}",
                f.name
            ));
        }
    }
    let mut code = Arc::clone(&decoded.code);
    if let Some(asm) = listing {
        crate::listing::attach(Arc::make_mut(&mut code), target, base, text, asm)?;
    }
    // Illegal dual issues: an `encoding` finding at load, and their
    // instructions, which may not execute.
    let mut findings = Vec::new();
    let mut illegal = std::collections::BTreeMap::new();
    let starts: Vec<u64> = code
        .pc_layout
        .as_ref()
        .map_or_else(Vec::new, |l| l.ranges.iter().map(|r| r.0).collect());
    for f in functions {
        for (off, size, what, why) in &f.illegal {
            let (lo, hi) = (base + *off as u64, base + (*off + *size) as u64);
            let first = starts.partition_point(|&s| s < lo);
            let last = starts.partition_point(|&s| s < hi);
            for j in first..last {
                illegal.insert(j, format!("`{what}`: {why}"));
            }
            findings.push(thin_emu::Finding {
                kind: thin_emu::Kind::Encoding,
                site: Some(thin_emu::Site {
                    index: first,
                    offset: Some(lo),
                    text: what.clone(),
                    line: code.ins.get(first).map(|i| i.line).filter(|&l| l > 0),
                    ..thin_emu::Site::default()
                }),
                detail: thin_emu::Detail::default(),
                message: format!("{}+{:#x} `{what}`: {why}", f.name, off - f.start),
            });
        }
    }
    let index_of = |off: usize| {
        code.pc_layout
            .as_ref()
            .and_then(|l| l.ranges.iter().position(|r| r.0 == base + off as u64))
    };
    let entry = index_of(entry_off)
        .ok_or_else(|| LoadError(format!("{}: the entry is not an instruction", k.name)))?;
    let preload_entry = if entry_state.preload.is_some() {
        let at = index_of(entry_off + 256);
        let block_ok = at.is_some()
            && mine.decoded.as_ref().is_ok_and(|ins| {
                ins.iter().any(|(off, _, t)| {
                    *off >= entry_off
                        && *off < entry_off + 256
                        && t.starts_with("s_branch")
                        && t.ends_with(&thin_targets::decode::label((entry_off + 256) as u32))
                })
            });
        if !block_ok {
            notes.push(
                "a preload kernel whose first 256 bytes do not branch past themselves (no \
                 compatibility block): firmware that preloads starts mid-code"
                    .into(),
            );
        }
        at
    } else {
        None
    };
    let image = image(img, &o)?;
    Ok(LaunchSpec {
        symbol: k.name.clone(),
        descriptor: kd_addr,
        code,
        entry,
        preload_entry,
        image,
        resources,
        entry_state,
        float_mode: (word(&desc, 48) >> 12) as u8,
        args,
        kernarg_size: iface.kernarg_size,
        kernarg_align: int(&meta, ".kernarg_segment_align").unwrap_or(8) as u32,
        abi,
        notes,
        findings,
        illegal,
    })
}

fn version(o: &Object) -> (u32, u32) {
    for n in &o.metadata_notes {
        if let Some(Value::Array(v)) = n.get("amdhsa.version") {
            let at = |i: usize| match v.get(i) {
                Some(Value::Int(x)) => *x as u32,
                _ => 0,
            };
            return (at(0), at(1));
        }
    }
    (0, 0)
}

fn check_agreement(
    d: &[u8; 64],
    meta: &Value,
    iface: &crate::interface::Interface,
) -> Result<(), LoadError> {
    let pairs = [
        (
            "group segment size",
            word(d, 0),
            ".group_segment_fixed_size",
        ),
        (
            "private segment size",
            word(d, 4),
            ".private_segment_fixed_size",
        ),
    ];
    for (what, dv, key) in pairs {
        if let Some(m) = int(meta, key) {
            if m != u64::from(dv) {
                return refuse(format!(
                    "the descriptor's {what} is {dv}, the metadata's {m}"
                ));
            }
        }
    }
    let dk = iface.descriptor_kernarg_size;
    if dk != 0 && dk != iface.kernarg_size {
        return refuse(format!(
            "the descriptor's kernarg size is {dk}, the metadata's {}",
            iface.kernarg_size
        ));
    }
    if let Some(w) = int(meta, ".wavefront_size") {
        if w != u64::from(iface.wave_size) {
            return refuse(format!(
                "the descriptor's wave size is {}, the metadata's {w}",
                iface.wave_size
            ));
        }
    }
    if meta.get(".uses_dynamic_stack") == Some(&Value::Bool(true))
        || iface.private_segment.dynamic_stack
    {
        return refuse("a dynamic stack is not modelled");
    }
    Ok(())
}

fn resources(target: &Target, d: &[u8; 64], meta: &Value) -> Result<Resources, LoadError> {
    let rsrc1 = word(d, 48);
    let granule = target.hooks().granule();
    let total = (bits(rsrc1, 0, 6) + 1) * granule;
    let (vgpr, agpr) = if target.file('a').is_some() {
        let accum = (bits(word(d, 44), 0, 6) + 1) * 4;
        (accum.min(total), total.saturating_sub(accum))
    } else {
        (total, 0)
    };
    let vgpr_meta = int(meta, ".vgpr_count").unwrap_or(0) as u32;
    if vgpr_meta > total {
        return refuse(format!(
            "the metadata's {vgpr_meta} VGPRs exceed the descriptor's {total}"
        ));
    }
    let reqd = match meta.get(".reqd_workgroup_size") {
        Some(Value::Array(v)) if v.len() == 3 => {
            let at = |i: usize| match &v[i] {
                Value::Int(x) => *x as u32,
                _ => 0,
            };
            Some([at(0), at(1), at(2)])
        }
        _ => None,
    };
    Ok(Resources {
        vgpr,
        agpr,
        vgpr_meta,
        agpr_meta: int(meta, ".agpr_count").unwrap_or(0) as u32,
        sgpr_meta: int(meta, ".sgpr_count").unwrap_or(0) as u32,
        lds: word(d, 0),
        private: word(d, 4),
        dynamic_stack: false,
        wave: if target.file('a').is_some() { 64 } else { 32 },
        max_flat_workgroup_size: int(meta, ".max_flat_workgroup_size").unwrap_or(1024) as u32,
        reqd_workgroup_size: reqd,
        uniform_work_group_size: int(meta, ".uniform_work_group_size") == Some(1)
            || meta.get(".uniform_work_group_size") == Some(&Value::Bool(true)),
        // COMPUTE_PGM_RSRC1.WGP_MODE (bit 29) on a target with workgroup
        // processors.
        cu_mode: target.file('a').is_none() && rsrc1 >> 29 & 1 == 0,
    })
}

/// The descriptor's entry, its address plus `kernel_code_entry_byte_offset`,
/// is the kernel's code: the address of its function symbol, 256-byte aligned
/// (AMDHSA: the kernel code entry is 256-byte aligned). Checked before the
/// descriptor's modes so that a malformed entry is the refusal reported.
fn check_entry(kd: u64, offset: i64, code: u64, name: &str) -> Result<(), LoadError> {
    let entry = kd.wrapping_add_signed(offset);
    if entry != code {
        let (dir, by) = if entry > code {
            ("past", entry - code)
        } else {
            ("before", code - entry)
        };
        return refuse(format!(
            "{name}: the descriptor's entry {entry:#x} (the descriptor at {kd:#x} plus its \
             kernel_code_entry_byte_offset {offset:#x}) is not the kernel's code at {code:#x}: \
             the GPU would start {by} bytes {dir} it"
        ));
    }
    if entry % 256 != 0 {
        return refuse(format!(
            "{name}: the kernel's entry {entry:#x} is not 256-byte aligned (AMDHSA requires it)"
        ));
    }
    Ok(())
}

fn entry_state(d: &[u8; 64], iface: &crate::interface::Interface) -> Result<EntryState, LoadError> {
    let user: Vec<(u32, UserValue)> = iface
        .user_sgprs
        .iter()
        .map(|u| {
            let v = match u.value {
                IfaceUser::DispatchPointer => UserValue::DispatchPtr,
                IfaceUser::QueuePointer => UserValue::QueuePtr,
                IfaceUser::KernargPointer => UserValue::KernargPtr,
                IfaceUser::DispatchId => UserValue::DispatchId,
                IfaceUser::PrivateSegmentSize => UserValue::PrivateSegmentSize,
            };
            (u.first, v)
        })
        .collect();
    let used: u32 = user.iter().map(|(_, v)| v.dwords()).sum();
    let p = u16::from_le_bytes([d[58], d[59]]);
    let preload = (p & 0x7F != 0).then(|| Preload {
        length: u32::from(p & 0x7F),
        offset: u32::from(p >> 7),
    });
    let need = used + preload.map_or(0, |p| p.length);
    if iface.user_sgpr_count < need || iface.user_sgpr_count > 16 {
        return refuse(format!(
            "USER_SGPR_COUNT {} for {need} enabled user SGPRs (at most 16)",
            iface.user_sgpr_count
        ));
    }
    Ok(EntryState {
        user,
        user_count: iface.user_sgpr_count,
        preload,
        workgroup_ids: iface.workgroup_ids,
        workgroup_info: iface.workgroup_info,
        private_wave_offset: iface.private_segment.enabled,
        workitem_ids: iface.workitem_id_components,
    })
}

/// Whether a decoded function's text reads back as emulator code (its
/// branches to other functions' labels resolved to stubs).
fn reads_back(target: &Target, f: &Function) -> Result<(), String> {
    let Ok(ins) = &f.decoded else {
        return Ok(());
    };
    let mut src = String::new();
    let mut here = BTreeSet::new();
    let mut wanted = BTreeSet::new();
    for (off, _, t) in ins {
        here.insert(*off);
        if let Some(l) = t.split_whitespace().last().filter(|w| w.starts_with(".L")) {
            if let Ok(n) = l[2..].parse::<usize>() {
                wanted.insert(n);
            }
        }
    }
    for (off, _, t) in ins {
        if wanted.contains(off) {
            src += &format!("{}:\n", thin_targets::decode::label(*off as u32));
        }
        src += &format!("\t{t}\n");
    }
    for n in wanted.difference(&here) {
        src += &format!("{}:\n\ts_nop 0\n", thin_targets::decode::label(*n as u32));
    }
    thin_emu::read_program(&src, target)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// A code section decoded and read back: its functions and their program.
struct Decoded {
    functions: Vec<Function>,
    code: Arc<Program>,
    /// The decoder's notes (illegal dual issues).
    notes: Vec<String>,
}

/// Images decoded lately, by (length, hash, section offset): the kernels of
/// one image are loaded one after another.
type Cache = Vec<((usize, u64, u64), Arc<Decoded>)>;
static DECODED: Mutex<Cache> = Mutex::new(Vec::new());
const DECODED_KEEP: usize = 4;

/// The image's code section decoded into its functions and read back as one
/// program, from the cache when the same image was decoded lately.
fn decoded_section(
    img: &[u8],
    o: &Object,
    target: &Target,
    offset: u64,
    base: u64,
    text: &[u8],
    size: u64,
) -> Result<Arc<Decoded>, LoadError> {
    let key = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(img, &mut h);
        (img.len(), std::hash::Hasher::finish(&h), offset)
    };
    if let Some((_, d)) = DECODED
        .lock()
        .ok()
        .and_then(|c| c.iter().find(|(k, _)| *k == key).cloned())
    {
        return Ok(d);
    }
    let decoder = thin_targets::decoder(o.target).map_err(|e| LoadError(e.to_string()))?;
    let mut notes = Vec::new();
    let mut functions = Vec::new();
    for f in o
        .kernels
        .iter()
        .filter(|f| (base..base + size).contains(&f.addr))
    {
        let start = (f.addr - base) as usize;
        let end = start + f.code.len();
        functions.push(decode_function(
            o.target, decoder, text, &f.name, start, end, &mut notes,
        ));
    }
    functions.sort_by_key(|f| f.start);
    // The whole section reads back in one go, or a function whose decoded
    // text the emulator does not read is found and made undecodable code like
    // any other.
    let code = match program(target, base, &functions) {
        Ok(p) => p,
        Err(_) => {
            for f in &mut functions {
                if let Err(e) = reads_back(target, f) {
                    f.decoded = Err(format!("the emulator does not read it: {e}"));
                }
            }
            program(target, base, &functions)?
        }
    };
    let d = Arc::new(Decoded {
        functions,
        code: Arc::new(code),
        notes,
    });
    if let Ok(mut c) = DECODED.lock() {
        if c.len() >= DECODED_KEEP {
            c.remove(0);
        }
        c.push((key, Arc::clone(&d)));
    }
    Ok(d)
}

/// The decoded functions as one program, with byte layout in virtual
/// addresses; a function that did not decode is one instruction that is an
/// `unsupported` finding when reached.
fn program(target: &Target, base: u64, functions: &[Function]) -> Result<Program, LoadError> {
    let mut targets = BTreeSet::new();
    for f in functions {
        if let Ok(ins) = &f.decoded {
            for (_, _, t) in ins {
                if let Some(l) = t.split_whitespace().last().filter(|w| w.starts_with(".L")) {
                    if let Ok(n) = l[2..].parse::<usize>() {
                        targets.insert(n);
                    }
                }
            }
        }
    }
    let mut src = String::new();
    let mut ranges = Vec::new();
    let mut undecoded = Vec::new();
    for f in functions {
        match &f.decoded {
            Ok(ins) => {
                for (off, size, t) in ins {
                    if targets.contains(off) {
                        src += &format!("{}:\n", thin_targets::decode::label(*off as u32));
                    }
                    src += &format!("\t{t}\n");
                    ranges.push((base + *off as u64, base + (*off + *size) as u64));
                }
            }
            Err(why) => {
                if targets.contains(&f.start) {
                    src += &format!("{}:\n", thin_targets::decode::label(f.start as u32));
                }
                undecoded.push((ranges.len(), why.clone()));
                src += "\ts_nop 0\n";
                ranges.push((base + f.start as u64, base + f.start as u64 + 4));
            }
        }
    }
    let mut p = thin_emu::read_program(&src, target)
        .map_err(|e| LoadError(format!("the decoded code does not read back: {e}")))?;
    if p.ins.len() != ranges.len() {
        return refuse(format!(
            "the decoded code reads back as {} instructions, not {}",
            p.ins.len(),
            ranges.len()
        ));
    }
    for (k, why) in undecoded {
        p.ins[k] = Ins {
            canon: "undecoded".into(),
            kind: "undecoded".into(),
            operands: Vec::new(),
            fields: Vec::new(),
            matrix: None,
            text: format!("<undecodable code: {why}>"),
            comment: String::new(),
            line: 0,
            roles: Vec::new(),
        };
    }
    let end = functions
        .iter()
        .map(|f| base + f.end as u64)
        .max()
        .unwrap_or(base);
    let end = ranges
        .last()
        .map_or(end, |r| end.max(r.1))
        .next_multiple_of(4);
    p.pc_layout = Some(thin_emu::machine::pc::Layout { ranges, end });
    Ok(p)
}

fn image(img: &[u8], o: &Object) -> Result<Image, LoadError> {
    let mut segments = Vec::new();
    for s in &o.segments {
        let mut bytes = img
            .get(s.offset as usize..(s.offset + s.file_size) as usize)
            .ok_or_else(|| LoadError("a segment lies past the image".into()))?
            .to_vec();
        bytes.resize(s.mem_size as usize, 0);
        segments.push(Segment {
            vaddr: s.vaddr,
            bytes,
            writable: s.flags & 2 != 0,
        });
    }
    let mut fixups = Vec::new();
    for r in &o.relocations {
        let symbol = || {
            r.symbol_value.ok_or_else(|| {
                LoadError(format!(
                    "relocation at {:#x} against the undefined symbol {}",
                    r.at, r.symbol_name
                ))
            })
        };
        let (width, high, sym) = match r.kind {
            R_AMDGPU_NONE => continue,
            R_AMDGPU_RELATIVE64 => (8, false, 0),
            R_AMDGPU_ABS64 => (8, false, symbol()?),
            R_AMDGPU_ABS32_LO | R_AMDGPU_ABS32 => (4, false, symbol()?),
            R_AMDGPU_ABS32_HI => (4, true, symbol()?),
            k => {
                return refuse(format!(
                    "relocation type {k} at {:#x} is not modelled",
                    r.at
                ))
            }
        };
        fixups.push(Fixup {
            at: r.at,
            symbol: sym,
            addend: r.addend,
            width,
            high,
        });
    }
    let globals = o
        .symbols
        .iter()
        .filter(|s| s.kind == STT_OBJECT && s.section != 0 && !s.name.ends_with(".kd"))
        .map(|s| (s.name.clone(), s.value, s.size))
        .collect();
    Ok(Image {
        segments,
        fixups,
        globals,
    })
}

#[cfg(test)]
mod entry_tests {
    use super::check_entry;

    /// The entry is the kernel's code, 256-byte aligned; anything else is
    /// refused, saying where the GPU would start.
    #[test]
    fn the_descriptor_entry_must_be_the_kernels_code() {
        assert!(check_entry(0x1e80, 0x1080, 0x2f00, "k").is_ok());
        let e = check_entry(0x1e80, 0x1100, 0x2f00, "k").unwrap_err().0;
        assert!(e.contains("entry 0x2f80"), "{e}");
        assert!(e.contains("128 bytes past it"), "{e}");
        let e = check_entry(0x2000, -0x100, 0x1f80, "k").unwrap_err().0;
        assert!(e.contains("128 bytes before it"), "{e}");
        let e = check_entry(0x1000, 0x40, 0x1040, "k").unwrap_err().0;
        assert!(e.contains("not 256-byte aligned"), "{e}");
    }
}

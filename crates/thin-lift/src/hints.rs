//! The hints of a kernel thin rendered: the facts a machine-code prover needs
//! beyond the bytes, as an `amdgpu-hints` v0.1 document (the format
//! amdgpu-proofs reads, HINT-FORMAT.md there).
//!
//! **Owns** recovering, from the code object and its manifest record, the
//! kernel's contract (argument layout, ranges, pointer roles, grid
//! dimensions) and its loops (head, latch and exit, the trip bound in
//! argument or grid-contract terms, and which registers a trip changes). Every location is a
//! byte offset of the code object, so the hints name what the prover decodes.
//!
//! **Invariants.** Nothing here is trusted: the prover re-checks every fact
//! against the machine code, and a wrong hint makes a proof fail, never a
//! wrong one hold. A fact that cannot be recovered is a [`Refusal`] naming the
//! instruction, never a guess.

use std::collections::BTreeMap;

use thin_codegen::json::Json;
use thin_ir::{ImmValue, Instr, Operand};

use crate::{interface, object, program, schedule};

/// The format and version this module writes.
pub const FORMAT: (&str, &str) = ("amdgpu-hints", "0.1");

/// Why no hints: the instruction (its byte offset) and the reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    /// The instruction's byte offset, if one is to blame.
    pub pc: Option<u32>,
    /// Why.
    pub why: String,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.pc {
            Some(pc) => write!(f, "pc {pc}: {}", self.why),
            None => f.write_str(&self.why),
        }
    }
}

fn refuse<T>(pc: Option<u32>, why: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal {
        pc,
        why: why.into(),
    })
}

/// The hints of a manifest's kernel in a code object, as JSON text: the
/// manifest record as JSON text, the producer's version for the document.
pub fn hints_text(co: &[u8], manifest: &str, version: &str) -> Result<String, String> {
    let m = thin_codegen::json::parse(manifest)?;
    hints(co, &m, version)
        .map(|j| j.dumps())
        .map_err(|r| r.to_string())
}

/// One row of the lifted program: its byte offset and instruction.
struct Row<'a> {
    pc: u32,
    ins: &'a Instr,
}

/// The uniform source of a scalar trip-count expression.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CountSource {
    Arg(String),
    WorkgroupX,
}

/// A scalar's value in launch terms: `(source >> shift) - sub`, or a constant.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Sym {
    Term {
        source: CountSource,
        shift: u32,
        sub: i128,
    },
    Const(i128),
}

/// The roles of a manifest's kernel's pointer arguments, as JSON text
/// (`{name: "read" | "write" | "inout"}`): what its memory ops do through each.
pub fn roles_text(co: &[u8], manifest: &str) -> Result<String, String> {
    let m = thin_codegen::json::parse(manifest)?;
    let lifted = lift(co, &m).map_err(|r| r.to_string())?;
    let rows = lifted.rows();
    let roles = roles(&rows, list(&m, "args")).map_err(|r| r.to_string())?;
    Ok(Json::Map(roles.into_iter().map(|(k, v)| (k, s(v))).collect()).dumps())
}

/// A kernel's lifted physical program and where it came from.
struct Lifted {
    prog: program::Program,
    target: &'static str,
    wgid_x: Option<&'static str>,
    code_bytes: usize,
}

impl Lifted {
    fn rows(&self) -> Vec<Row<'_>> {
        (self.prog.snapshot.instrs().iter())
            .zip(&self.prog.addresses)
            .map(|(ins, &pc)| Row { pc, ins })
            .collect()
    }
}

/// The manifest's kernel of a code object, lifted to its physical program.
fn lift(co: &[u8], manifest: &Json) -> Result<Lifted, Refusal> {
    let symbol = text(manifest, "symbol").ok_or(Refusal {
        pc: None,
        why: "the manifest names no symbol".into(),
    })?;
    let obj = object::read(co).map_err(|e| Refusal {
        pc: None,
        why: format!("code object: {e}"),
    })?;
    let k = obj
        .kernels
        .iter()
        .find(|k| k.name == symbol)
        .ok_or(Refusal {
            pc: None,
            why: format!("code object: no kernel {symbol}"),
        })?;
    let target = thin_targets::get(obj.target).map_err(|e| Refusal {
        pc: None,
        why: e.to_string(),
    })?;
    let lifted = |e: String| Refusal {
        pc: None,
        why: format!("lift: {e}"),
    };
    let input =
        thin_targets::decode(obj.target, &co[k.code.clone()]).map_err(|e| lifted(e.to_string()))?;
    let (body, sched) = schedule::unschedule(&input);
    let (descriptor, metadata) = (k.descriptor.as_ref(), k.metadata.as_ref());
    let (Some(descriptor), Some(metadata)) = (descriptor, metadata) else {
        return refuse(
            None,
            "code object: the kernel has no descriptor or metadata",
        );
    };
    let iface = interface::read_interface(descriptor, metadata)
        .map_err(|e| lifted(e.to_string()))?
        .0;
    let (prog, _) =
        program::unrender(target, &body, &sched, &iface).map_err(|e| lifted(e.to_string()))?;
    Ok(Lifted {
        prog,
        target: obj.target,
        wgid_x: target.definition().chip.wgids.first().copied(),
        code_bytes: k.code.len(),
    })
}

/// The hints of the manifest's kernel in a code object (see the module).
pub fn hints(co: &[u8], manifest: &Json, version: &str) -> Result<Json, Refusal> {
    let lifted = lift(co, manifest)?;
    let rows = lifted.rows();
    let symbol = text(manifest, "symbol").unwrap_or_default();
    let args = list(manifest, "args");
    let roles = roles(&rows, args)?;
    let mut doc = BTreeMap::new();
    doc.insert("format".into(), s(FORMAT.0));
    doc.insert("version".into(), s(FORMAT.1));
    let kernel = [
        ("symbol", s(symbol)),
        ("target", s(lifted.target)),
        ("code_bytes", Json::Int(lifted.code_bytes as i128)),
    ];
    doc.insert("kernel".into(), map(kernel));
    doc.insert("interface".into(), interface_of(manifest, args, &roles));
    let max_grid_x = list(manifest, "max_grid").first().and_then(|v| match v {
        Json::Int(n) if (1..=i128::from(u32::MAX)).contains(n) => Some(*n),
        _ => None,
    });
    let (loops, cuts) = loops(&rows, args, lifted.wgid_x, max_grid_x)?;
    if !loops.is_empty() {
        doc.insert("loops".into(), Json::List(loops));
        doc.insert("cuts".into(), Json::List(cuts));
    }
    if let Some(lds) = lds_section(&rows, manifest)? {
        doc.insert("lds".into(), lds);
    }
    let exits = exits(&rows)?;
    if !exits.is_empty() {
        doc.insert("exits".into(), Json::List(exits));
    }
    doc.insert(
        "producer".into(),
        map([("name", s("thin")), ("version", s(version))]),
    );
    Ok(Json::Map(doc))
}

/// The race check's epochs (the manifest's `lds_epochs`) at final byte offsets: each epoch's LDS
/// accesses and its pairs with a write, with thin's reason they do not race (`"apart"`: any two
/// waves' bytes are apart). A pair thin takes on faith (`ordered=`, commuting atomics) or whose
/// bytes per wave it does not know (a loaded address) is refused: the prover would have to trust it.
fn lds_section(rows: &[Row], manifest: &Json) -> Result<Option<Json>, Refusal> {
    let epochs = list(manifest, "lds_epochs");
    if epochs.is_empty() {
        return Ok(None);
    }
    let ds: Vec<u32> = (rows.iter())
        .filter(|r| name(r.ins).starts_with("ds_"))
        .map(|r| r.pc)
        .collect();
    let pc_of = |o: &Json| -> Result<u32, Refusal> {
        match o {
            Json::Int(i) if *i >= 0 && (*i as usize) < ds.len() => Ok(ds[*i as usize]),
            _ => refuse(
                None,
                "lds_epochs: an access that is no DS instruction of the code",
            ),
        }
    };
    let pair = |j: &Json| -> Result<Vec<Json>, Refusal> {
        match j {
            Json::List(x) => Ok(x.clone()),
            _ => refuse(None, "lds_epochs: malformed"),
        }
    };
    let mut out = Vec::new();
    for e in epochs {
        let epoch = text(e, "name").unwrap_or_default();
        let mut accesses = Vec::new();
        for a in list(e, "accesses") {
            let x = pair(a)?;
            let kind = if x.get(1) == Some(&Json::Bool(true)) {
                "store"
            } else {
                "load"
            };
            let pc = pc_of(x.first().unwrap_or(&Json::Null))?;
            accesses.push(map([("pc", Json::Int(pc.into())), ("kind", s(kind))]));
        }
        let mut pairs = Vec::new();
        for p in list(e, "pairs") {
            let x = pair(p)?;
            let a = pc_of(x.first().unwrap_or(&Json::Null))?;
            let b = pc_of(x.get(1).unwrap_or(&Json::Null))?;
            let why = match x.get(2) {
                Some(Json::Str(w)) => w.as_str(),
                _ => "",
            };
            let claim = match (x.get(3), x.get(4)) {
                (Some(Json::Str(t)), Some(Json::Str(w))) if !w.is_empty() => {
                    format!(" of `{w}`: ordered='{t}'")
                }
                (Some(Json::Str(t)), _) => format!(": ordered='{t}'"),
                _ => String::new(),
            };
            if why == "loaded" || (why == "ordered" && !claim.is_empty()) {
                return refuse(
                    Some(a),
                    format!("the LDS accesses at {a} and {b} in epoch '{epoch}' do not race only by the author's claim about the addresses{claim} (their bytes come from values thin does not know, such as loaded data): the prover would take it on faith"),
                );
            }
            let faith = match why {
                "apart" => None,
                "ordered" => Some("their order is the author's (ordered=)"),
                "commute" => Some("they are commuting atomics"),
                "region" => {
                    Some("a wave's bytes are not known (a loaded address), only the region's")
                }
                _ => Some("thin states no reason"),
            };
            if let Some(f) = faith {
                return refuse(
                    Some(a),
                    format!("the LDS accesses at {a} and {b} in epoch '{epoch}' do not race because {f}: the prover would take it on faith"),
                );
            }
            pairs.push(map([
                ("a", Json::Int(a.into())),
                ("b", Json::Int(b.into())),
                ("why", s(why)),
            ]));
        }
        out.push(map([
            ("name", s(epoch)),
            ("accesses", Json::List(accesses)),
            ("pairs", Json::List(pairs)),
        ]));
    }
    Ok(Some(map([("epochs", Json::List(out))])))
}

fn s(v: &str) -> Json {
    Json::Str(v.into())
}

fn map<const N: usize>(items: [(&str, Json); N]) -> Json {
    Json::Map(items.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

fn text<'a>(j: &'a Json, key: &str) -> Option<&'a str> {
    match j.get(key) {
        Some(Json::Str(v)) => Some(v),
        _ => None,
    }
}

fn int(j: &Json, key: &str) -> Option<i128> {
    match j.get(key) {
        Some(Json::Int(v)) => Some(*v),
        _ => None,
    }
}

fn list<'a>(j: &'a Json, key: &str) -> &'a [Json] {
    match j.get(key) {
        Some(Json::List(v)) => v,
        _ => &[],
    }
}

/// The interface: the manifest's argument layout and ranges, the roles the
/// code gives its pointers, the grid and the workgroup.
fn interface_of(m: &Json, args: &[Json], roles: &BTreeMap<String, &'static str>) -> Json {
    let kinds = ["ptr", "u32", "i32", "u64", "f32"];
    let mut out = Vec::new();
    for a in args {
        let name = text(a, "name").unwrap_or_default();
        let kind = text(a, "kind").unwrap_or_default();
        let mut r = BTreeMap::new();
        r.insert("name".into(), s(name));
        for key in ["offset", "bytes"] {
            r.insert(key.into(), Json::Int(int(a, key).unwrap_or(0)));
        }
        r.insert(
            "kind".into(),
            s(if kinds.contains(&kind) { kind } else { "bytes" }),
        );
        if kind == "ptr" {
            r.insert("role".into(), s(roles.get(name).copied().unwrap_or("read")));
        }
        for key in ["lo", "hi"] {
            if let Some(v) = int(a, key) {
                r.insert(key.into(), Json::Int(v));
            }
        }
        if let Some(v) = int(a, "multiple").filter(|&v| v > 1) {
            r.insert("multiple".into(), Json::Int(v));
        }
        out.push(Json::Map(r));
    }
    let mut grid = BTreeMap::new();
    grid.insert(
        "dims".into(),
        Json::Int(1 + int(m, "wgy").unwrap_or(0).clamp(0, 2)),
    );
    let max: Vec<Json> = list(m, "max_grid").to_vec();
    if !max.is_empty() {
        grid.insert("max".into(), Json::List(max));
    }
    map([
        (
            "kernarg_bytes",
            Json::Int(int(m, "kernarg_bytes").unwrap_or(0)),
        ),
        ("args", Json::List(out)),
        ("grid", Json::Map(grid)),
        (
            "workgroup",
            map([("size", Json::Int(int(m, "wgsize").unwrap_or(0)))]),
        ),
        ("lds_bytes", Json::Int(int(m, "lds").unwrap_or(0))),
    ])
}

/// The `(file, first, count)` of an operand that is a plain register.
fn reg(op: &Operand) -> Option<(char, u32, u32)> {
    op.reg().map(|r| (r.file, r.lo, r.n))
}

fn imm(op: &Operand) -> Option<i128> {
    match op {
        Operand::Imm(i) => match i.value {
            ImmValue::Int(v) => Some(v),
            _ => None,
        },
        _ => None,
    }
}

fn name(ins: &Instr) -> &str {
    &ins.form().name
}

/// Whether the row writes scalar register `d`.
fn defines(ins: &Instr, file: char, d: u32) -> bool {
    ins.defs()
        .any(|r| r.file == file && r.lo <= d && d < r.lo + r.n)
}

/// The latest row before `at` that writes scalar `d`.
fn def_before(rows: &[Row], at: usize, d: u32) -> Option<usize> {
    (0..at).rev().find(|&i| defines(rows[i].ins, 's', d))
}

/// The kernarg byte offset dword `d` holds at row `at`, when a kernarg load
/// wrote it (`s_load_bN d, s[0:1], off`).
fn kernarg_at(rows: &[Row], at: usize, d: u32) -> Option<i128> {
    let i = def_before(rows, at, d)?;
    let ins = rows[i].ins;
    let ops = ins.ops();
    if !name(ins).starts_with("s_load_b") {
        return None;
    }
    let (_, lo, _) = reg(ops.first()?)?;
    (reg(ops.get(1)?)? == ('s', 0, 2)).then_some(())?;
    Some(imm(ops.get(2)?)? + 4 * i128::from(d - lo))
}

fn arg_at(args: &[Json], offset: i128, kind: &str) -> Option<String> {
    args.iter()
        .find(|a| {
            int(a, "offset") == Some(offset) && (kind.is_empty() || text(a, "kind") == Some(kind))
        })
        .and_then(|a| text(a, "name"))
        .map(str::to_owned)
}

/// The pointer argument the SGPR pair at `d` holds at row `at`.
fn pointer_at(rows: &[Row], args: &[Json], at: usize, d: u32) -> Option<String> {
    let lo = kernarg_at(rows, at, d)?;
    (kernarg_at(rows, at, d + 1)? == lo + 4).then_some(())?;
    arg_at(args, lo, "ptr")
}

/// Each pointer argument's role from the memory ops that use it as their
/// base: loads read, stores write, atomics both.
fn roles(rows: &[Row], args: &[Json]) -> Result<BTreeMap<String, &'static str>, Refusal> {
    let mut seen: BTreeMap<String, (bool, bool)> = BTreeMap::new();
    for (i, row) in rows.iter().enumerate() {
        let n = name(row.ins);
        let global = n.starts_with("global_");
        let smem = n.starts_with("s_load_b") || n.starts_with("s_buffer_load");
        if !global && !smem {
            continue;
        }
        let ops = row.ins.ops();
        let base = if smem {
            ops.get(1).and_then(reg)
        } else {
            ops.iter().rev().find_map(reg).filter(|r| r.0 == 's')
        };
        let Some((_, lo, 2)) = base else {
            if global {
                return refuse(
                    Some(row.pc),
                    format!("{n}: its base is not an SGPR pair (no saddr)"),
                );
            }
            continue;
        };
        if smem && lo == 0 {
            continue; // the kernel's own arguments
        }
        let Some(arg) = pointer_at(rows, args, i, lo) else {
            return refuse(
                Some(row.pc),
                format!("{n}: its base s[{lo}:{}] is not a pointer argument", lo + 1),
            );
        };
        let e = seen.entry(arg).or_default();
        if n.starts_with("global_load") || smem {
            e.0 = true;
        } else if n.starts_with("global_store") {
            e.1 = true;
        } else {
            *e = (true, true);
        }
    }
    let role = |&(r, w): &(bool, bool)| match (r, w) {
        (_, false) => "read",
        (false, true) => "write",
        (true, true) => "inout",
    };
    Ok(seen.iter().map(|(k, v)| (k.clone(), role(v))).collect())
}

/// A scalar's value at row `at` in launch terms, from its definitions.
fn sym_at(
    rows: &[Row],
    args: &[Json],
    wgid_x: Option<&str>,
    at: usize,
    d: u32,
    depth: u32,
) -> Option<Sym> {
    (depth < 8).then_some(())?;
    if let Some(off) = kernarg_at(rows, at, d) {
        return arg_at(args, off, "").map(|name| Sym::Term {
            source: CountSource::Arg(name),
            shift: 0,
            sub: 0,
        });
    }
    let i = def_before(rows, at, d)?;
    let ins = rows[i].ins;
    let ops = ins.ops();
    let src = |k: usize| -> Option<Sym> {
        let op = ops.get(k)?;
        match op {
            Operand::Phys(p) if Some(p.name) == wgid_x => Some(Sym::Term {
                source: CountSource::WorkgroupX,
                shift: 0,
                sub: 0,
            }),
            _ => match reg(op) {
                Some(('s', lo, 1)) => sym_at(rows, args, wgid_x, i, lo, depth + 1),
                _ => imm(op).map(Sym::Const),
            },
        }
    };
    match (name(ins), src(1)?, ops.get(2).and_then(imm)) {
        ("s_mov_b32", v, None) => Some(v),
        (
            "s_lshr_b32",
            Sym::Term {
                source,
                shift: 0,
                sub: 0,
            },
            Some(k),
        ) if (1..32).contains(&k) => Some(Sym::Term {
            source,
            shift: k as u32,
            sub: 0,
        }),
        ("s_lshr_b32", Sym::Const(c), Some(k)) if (0..32).contains(&k) => Some(Sym::Const(c >> k)),
        (
            "s_sub_co_u32" | "s_sub_u32" | "s_sub_co_i32" | "s_sub_i32",
            Sym::Term { source, shift, sub },
            Some(c),
        ) => Some(Sym::Term {
            source,
            shift,
            sub: sub.checked_add(c)?,
        }),
        (
            "s_add_co_u32" | "s_add_u32" | "s_add_co_i32" | "s_add_i32",
            Sym::Term { source, shift, sub },
            Some(c),
        ) => Some(Sym::Term {
            source,
            shift,
            sub: sub.checked_sub(c)?,
        }),
        _ => None,
    }
}

/// Whether the row writes SCC.
fn writes_scc(ins: &Instr) -> bool {
    ins.writes()
        .iter()
        .any(|&p| thin_target::PHYS[p].name == "scc")
}

/// Whether the row reads SCC.
fn reads_scc(ins: &Instr) -> bool {
    ins.reads()
        .iter()
        .any(|&p| thin_target::PHYS[p].name == "scc")
}

/// Whether the sources of scalar row `i` (all its operands for an `s_cmp`, else the ones after
/// the destination) hold the same value in every wave of a workgroup.
fn srcs_wg_uniform(rows: &[Row], i: usize, depth: u32) -> bool {
    let ins = rows[i].ins;
    let skip = usize::from(!name(ins).starts_with("s_cmp"));
    let ops_ok = ins.ops().iter().skip(skip).all(|op| match op {
        Operand::Imm(_) => true,
        Operand::Phys(p) => p.name == "ttmp9" || p.name == "ttmp7",
        Operand::Reg(r) if r.file == 's' => {
            (r.lo..r.lo + r.n).all(|k| wg_uniform(rows, i, k, depth + 1))
        }
        _ => false,
    });
    ops_ok && (!reads_scc(ins) || scc_wg_uniform(rows, i, depth + 1))
}

/// Whether scalar `d` at row `at` holds the same value in every wave of a workgroup: the kernarg
/// pointer, a kernarg load, or scalar ALU ops of those, the workgroup ids (`ttmp9`, `ttmp7`) and
/// immediates; never a lane's value (`v_readfirstlane_b32`), EXEC or VCC.
fn wg_uniform(rows: &[Row], at: usize, d: u32, depth: u32) -> bool {
    if depth > 24 {
        return false;
    }
    let Some(i) = def_before(rows, at, d) else {
        return d < 2;
    };
    let ins = rows[i].ins;
    let nm = name(ins);
    if nm.starts_with("s_load_b") {
        return ins.ops().get(1).and_then(reg) == Some(('s', 0, 2));
    }
    nm.starts_with("s_") && !nm.starts_with("s_load") && srcs_wg_uniform(rows, i, depth)
}

/// Whether SCC at row `at` holds the same value in every wave of a workgroup.
fn scc_wg_uniform(rows: &[Row], at: usize, depth: u32) -> bool {
    match (0..at).rev().find(|&i| writes_scc(rows[i].ins)) {
        Some(i) => name(rows[i].ins).starts_with("s_") && srcs_wg_uniform(rows, i, depth),
        None => false,
    }
}

/// The early exits: a branch on SCC to an `s_endpgm` with barriers after it. Its workgroups end
/// with fewer barriers than the others, which is safe only if every wave of a workgroup takes
/// it alike: its condition must read only workgroup ids, kernel arguments and constants
/// (`"uniform": "workgroup"`; the prover proves it again from the binary). A wave-dependent exit
/// would leave the other waves of its workgroup waiting at a barrier: refused.
fn exits(rows: &[Row]) -> Result<Vec<Json>, Refusal> {
    let mut out = Vec::new();
    for (j, row) in rows.iter().enumerate() {
        if !matches!(name(row.ins), "s_cbranch_scc0" | "s_cbranch_scc1") {
            continue;
        }
        let target = match row.ins.ops().first() {
            Some(Operand::Block(l)) => l.strip_prefix(".L").and_then(|t| t.parse::<u32>().ok()),
            _ => None,
        };
        let Some(target) = target.filter(|&t| t > row.pc) else {
            continue;
        };
        let Some(end) = rows
            .iter()
            .find(|r| r.pc >= target && name(r.ins) != "ir.label")
        else {
            continue;
        };
        let barrier_after = rows[j..]
            .iter()
            .any(|r| name(r.ins).starts_with("s_barrier"));
        if name(end.ins) != "s_endpgm" || !barrier_after {
            continue;
        }
        if !scc_wg_uniform(rows, j, 0) {
            return refuse(
                Some(row.pc),
                "an exit before a barrier whose condition is not the same in every wave of a \
                 workgroup (it reads a lane, EXEC, VCC or a value thin cannot trace to workgroup \
                 ids, kernel arguments and constants): the other waves would wait at the barrier",
            );
        }
        out.push(map([
            ("pc", Json::Int(row.pc.into())),
            ("exit", Json::Int(end.pc.into())),
            ("uniform", s("workgroup")),
        ]));
    }
    Ok(out)
}

/// The loops thin's counted-loop lowering leaves: the latch is
/// `s_cmp_lt_u32 i, n` and `s_cbranch_scc1` back to the head, the counter
/// starts at an immediate before the head and steps by 1.
fn loops(
    rows: &[Row],
    args: &[Json],
    wgid_x: Option<&str>,
    max_grid_x: Option<i128>,
) -> Result<(Vec<Json>, Vec<Json>), Refusal> {
    let (mut loops, mut cuts) = (Vec::new(), Vec::new());
    for (j, row) in rows.iter().enumerate() {
        let target = match row.ins.ops().first() {
            Some(Operand::Block(l)) => l.strip_prefix(".L").and_then(|t| t.parse::<u32>().ok()),
            _ => None,
        };
        let Some(head) = target.filter(|&t| t <= row.pc) else {
            continue;
        };
        if name(row.ins) != "s_cbranch_scc1" {
            return refuse(
                Some(row.pc),
                format!(
                    "{}: a backward branch thin's loops do not leave",
                    name(row.ins)
                ),
            );
        }
        // the first row from the head (a wait there is schedule, not a row)
        let at = |pc: u32| {
            rows.iter()
                .position(|r| r.pc >= pc && name(r.ins) != "ir.label")
        };
        let (Some(h), Some(cmp)) = (at(head), j.checked_sub(1)) else {
            return refuse(Some(row.pc), "the loop's head is not an instruction");
        };
        let c = rows[cmp].ins;
        let (Some(('s', i, 1)), Some(n)) = (c.ops().first().and_then(reg), c.ops().get(1)) else {
            return refuse(Some(row.pc), "the latch is not s_cmp_lt_u32 counter, count");
        };
        if name(c) != "s_cmp_lt_u32" {
            return refuse(
                Some(rows[cmp].pc),
                format!("the latch compares with {}", name(c)),
            );
        }
        let start = match def_before(rows, h, i)
            .map(|d| (name(rows[d].ins), rows[d].ins.ops().get(1).and_then(imm)))
        {
            Some(("s_mov_b32", Some(v))) => v,
            _ => {
                return refuse(
                    Some(rows[cmp].pc),
                    format!("the counter s{i} does not start at an immediate"),
                )
            }
        };
        let count = match reg(n) {
            Some(('s', d, 1)) => {
                if rows[h..j].iter().any(|r| defines(r.ins, 's', d)) {
                    return refuse(
                        Some(rows[cmp].pc),
                        format!("the count s{d} changes in the loop"),
                    );
                }
                sym_at(rows, args, wgid_x, h, d, 0)
            }
            _ => imm(n).map(Sym::Const),
        };
        let (scale, max) = match count {
            Some(Sym::Const(n)) if n - start >= 1 => (1i128, (n - start - 1).to_string()),
            Some(Sym::Term { source, shift, sub }) => {
                let scale = 1i128 << shift;
                let offset = sub
                    .checked_add(start)
                    .and_then(|v| v.checked_add(1))
                    .and_then(|v| v.checked_mul(scale));
                let Some(offset) = offset else {
                    return refuse(Some(rows[cmp].pc), "the trip count expression overflows");
                };
                match source {
                    CountSource::Arg(name) => (scale, format!("{name} - {offset}")),
                    CountSource::WorkgroupX => {
                        let Some(max) = max_grid_x.and_then(|g| (g - 1).checked_sub(offset)) else {
                            return refuse(Some(rows[cmp].pc),
                                "a WGID.x trip count needs a finite max_grid.x");
                        };
                        if max < 0 {
                            return refuse(Some(rows[cmp].pc), "the loop has no trips under max_grid.x");
                        }
                        // `wx <= max_grid.x - 1`; keep the scaled bound so the checker
                        // needn't round a quotient to a constant. Every incoming edge proves it.
                        (scale, max.to_string())
                    }
                }
            }
            _ => {
                return refuse(
                    Some(rows[cmp].pc),
                    "the trip count is not an argument form ((arg >> k) - c), a bounded WGID.x form, or a constant",
                )
            }
        };
        let id = format!("L{}", loops.len() + 1);
        let exit = rows.get(j + 1).map_or(row.pc + 4, |r| r.pc);
        let bound = map([("scale", Json::Int(scale)), ("max", s(&max))]);
        loops.push(map([
            ("id", s(&id)),
            ("head", Json::Int(head.into())),
            ("latch", Json::Int(row.pc.into())),
            ("exit", Json::Int(exit.into())),
            ("bound", bound),
        ]));
        let (sregs, vregs) = changed(&rows[h..=j])?;
        cuts.push(map([
            ("pc", Json::Int(head.into())),
            ("kind", s("loop_head")),
            ("loop", s(&id)),
            ("sregs", sregs),
            ("vregs", vregs),
            ("hazards", s("join")),
        ]));
    }
    Ok((loops, cuts))
}

/// The registers a trip writes: `"affine"` for an induction (every write in
/// the body adds an immediate to itself, as a double-buffered body that
/// advances a pointer once per block does), else `"opaque"`; SCC always. The
/// prover derives and checks the step itself.
fn changed(body: &[Row]) -> Result<(Json, Json), Refusal> {
    let mut writes: BTreeMap<(char, u32), (u32, bool)> = BTreeMap::new();
    let mut vcc = false;
    for row in body {
        let ins = row.ins;
        if ins.writes_exec() {
            return refuse(
                Some(row.pc),
                "the loop body writes EXEC (lane regions in loops are not exported)",
            );
        }
        let ops = ins.ops();
        let step = match (name(ins), ops.first().and_then(reg)) {
            ("v_add_nc_u32", Some(d @ ('v', _, 1))) => {
                (ops.get(1).and_then(imm).is_some() && ops.get(2).and_then(reg) == Some(d))
                    || (ops.get(2).and_then(imm).is_some() && ops.get(1).and_then(reg) == Some(d))
            }
            (
                "s_add_co_u32" | "s_add_u32" | "s_add_co_i32" | "s_add_i32",
                Some(d @ ('s', _, 1)),
            ) => ops.get(1).and_then(reg) == Some(d) && ops.get(2).and_then(imm).is_some(),
            _ => false,
        };
        vcc |= (ins.writes().iter()).any(|&p| thin_target::PHYS[p].name.starts_with("vcc"));
        for r in ins.defs() {
            if r.file != 's' && r.file != 'v' {
                continue;
            }
            for d in r.lo..r.lo + r.n {
                let e = writes.entry((r.file, d)).or_insert((0, true));
                e.0 += 1;
                e.1 &= step;
            }
        }
    }
    let value = |&(n, step): &(u32, bool)| s(if n >= 1 && step { "affine" } else { "opaque" });
    let mut sregs: BTreeMap<String, Json> = BTreeMap::new();
    let mut vregs: BTreeMap<String, Json> = BTreeMap::new();
    for ((file, d), e) in &writes {
        let into = if *file == 's' { &mut sregs } else { &mut vregs };
        into.insert(format!("{file}{d}"), value(e));
    }
    sregs.insert("scc".into(), s("opaque"));
    if vcc {
        sregs.insert("vcc".into(), s("opaque"));
    }
    Ok((Json::Map(sregs), Json::Map(vregs)))
}

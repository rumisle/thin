//! A code object: the kernel's descriptor and metadata, as assembler text and
//! as the ELF file the runtime loads.

use std::fmt::Write;

use crate::ir::{File, Func, VIRTUAL};
use crate::table::Directive;

/// What a kernel takes, in registers: one past the highest of each file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// VGPRs.
    pub v: u32,
    /// SGPRs.
    pub s: u32,
    /// AGPRs.
    pub a: u32,
}

impl Usage {
    /// What the placed kernel `f` takes.
    pub fn of(f: &Func) -> Usage {
        let most = |file: File| {
            let placed = f
                .values
                .iter()
                .filter(|v| v.file == file && v.cell < VIRTUAL);
            placed
                .map(|v| v.cell + v.n - file.base())
                .max()
                .unwrap_or(0)
        };
        Usage {
            v: most(File::V),
            s: most(File::S),
            a: most(File::A),
        }
    }

    /// Where the AGPRs start in the one file they share with the VGPRs.
    fn split(&self) -> u32 {
        self.v.max(1).next_multiple_of(4)
    }

    /// The vector registers a wave takes, AGPRs included.
    pub fn vectors(&self) -> u32 {
        match self.a {
            0 => self.v.max(1),
            a => self.split() + a,
        }
    }
}

/// The value the tables name.
fn fact(f: &Func, used: &Usage, code: usize, name: &str) -> u64 {
    let object = &f.target.object;
    let line = object.code_end.1 as usize;
    u64::from(match name {
        "lds" => f.lds,
        "kernarg" => f.kernarg,
        "wgsize" => f.wgsize,
        "wgy" => f.wg - 1,
        "preload" => f.preload,
        "user" => 2 + f.preload,
        "vgpr" => used.vectors(),
        "agpr" => used.a,
        "sgpr" => used.s,
        "sgprs" => used.s + object.vcc_sgprs,
        "accum" => used.split(),
        "code_lines" => code.div_ceil(line).min(255) as u32,
        number => number.parse().expect("a number or a fact's name"),
    })
}

/// The bits a descriptor's value is stored as.
fn stored(d: &Directive, value: u64) -> u64 {
    let blocks = |(block, more): (u32, u32)| (value + u64::from(more)).div_ceil(block.into()) - 1;
    d.blocks.map_or(value, blocks)
}

/// The kernel descriptor of `f`, whose code is `code` bytes.
pub fn descriptor(f: &Func, used: &Usage, code: usize) -> [u8; 64] {
    let mut bytes = [0; 64];
    for d in &f.target.object.descriptor {
        let Some((at, width)) = d.at else { continue };
        let v = stored(d, fact(f, used, code, d.value));
        for i in 0..width {
            bytes[(at + i) as usize / 8] |= (v >> i & 1) as u8 * (1 << ((at + i) % 8));
        }
    }
    bytes
}

/// A value of the metadata.
enum Meta {
    Int(u64),
    Bool(bool),
    Text(String),
    List(Vec<Meta>),
    Map(Vec<(&'static str, Meta)>),
}

fn metadata(f: &Func, used: &Usage) -> Meta {
    let value = |v: &'static str| match v {
        "name" => Meta::Text(f.symbol.clone()),
        "symbol" => Meta::Text(format!("{}.kd", f.symbol)),
        "true" | "false" => Meta::Bool(v == "true"),
        _ if v.starts_with(char::is_uppercase) => Meta::Text(v.replace('_', " ")),
        _ if v.contains(',') => Meta::List(
            v.split(',')
                .map(|n| Meta::Int(n.parse().expect("a number")))
                .collect(),
        ),
        _ => Meta::Int(fact(f, used, 0, v)),
    };
    let block = Meta::Map(vec![
        (".offset", Meta::Int(0)),
        (".size", Meta::Int(f.kernarg.into())),
        (".value_kind", Meta::Text("by_value".into())),
    ]);
    let mut kernel = vec![(".args", Meta::List(vec![block]))];
    kernel.extend(f.target.object.metadata.iter().map(|(k, v)| (*k, value(v))));
    Meta::Map(vec![
        ("amdhsa.kernels", Meta::List(vec![Meta::Map(kernel)])),
        (
            "amdhsa.target",
            Meta::Text(format!("amdgcn-amd-amdhsa--{}", f.target.name)),
        ),
        (
            "amdhsa.version",
            Meta::List(vec![Meta::Int(1), Meta::Int(2)]),
        ),
    ])
}

impl Meta {
    /// Writes it as YAML after its key or dash, its own lines at `indent`.
    fn yaml(&self, out: &mut String, indent: usize) {
        let pad = " ".repeat(indent);
        let _ = match self {
            Meta::Int(v) => writeln!(out, " {v}"),
            Meta::Bool(v) => writeln!(out, " {v}"),
            Meta::Text(v) => writeln!(out, " {v}"),
            Meta::List(items) => {
                out.push('\n');
                for v in items {
                    let mut item = String::new();
                    v.yaml(&mut item, indent + 2);
                    let _ = write!(out, "{pad}- {}", item.trim_start());
                }
                Ok(())
            }
            Meta::Map(entries) => {
                out.push('\n');
                for (k, v) in entries {
                    let _ = write!(out, "{pad}{k}:");
                    v.yaml(out, indent + 2);
                }
                Ok(())
            }
        };
    }

    /// Writes it as MessagePack.
    fn pack(&self, out: &mut Vec<u8>) {
        // A short length is in the tag itself, a longer one in 16 bits after another.
        let mut head = |short: u8, most: usize, long: u8, n: usize| {
            if n <= most {
                out.push(short | n as u8);
            } else {
                out.push(long);
                out.extend((n as u16).to_be_bytes());
            }
        };
        match self {
            Meta::Int(v @ 0..=127) => out.push(*v as u8),
            Meta::Int(v) => {
                out.push(0xCF);
                out.extend(v.to_be_bytes());
            }
            Meta::Bool(v) => out.push(0xC2 | u8::from(*v)),
            Meta::Text(v) => {
                head(0xA0, 31, 0xDA, v.len());
                out.extend(v.bytes());
            }
            Meta::List(items) => {
                head(0x90, 15, 0xDC, items.len());
                items.iter().for_each(|v| v.pack(out));
            }
            Meta::Map(entries) => {
                head(0x80, 15, 0xDE, entries.len());
                for (k, v) in entries {
                    Meta::Text((*k).into()).pack(out);
                    v.pack(out);
                }
            }
        }
    }
}

/// The assembler file of `f`, `body` its lines.
pub fn assembly(f: &Func, used: &Usage, body: &str) -> String {
    let (name, target) = (&f.symbol, f.target.name);
    let mut out = format!(
        "\t.amdgcn_target \"amdgcn-amd-amdhsa--{target}\"\n\t.amdhsa_code_object_version 6\n\
         \t.text\n\t.protected\t{name}\n\t.globl\t{name}\n\t.p2align\t8\n\
         \t.type\t{name},@function\n{name}:\n{body}\
         \t.section\t.rodata,\"a\",@progbits\n\t.p2align\t6, 0x0\n\t.amdhsa_kernel {name}\n"
    );
    for d in f.target.object.descriptor.iter().filter(|d| d.name != "-") {
        let _ = writeln!(out, "\t\t.amdhsa_{} {}", d.name, fact(f, used, 0, d.value));
    }
    let _ = write!(
        out,
        "\t.end_amdhsa_kernel\n\t.text\n.Lfunc_end0:\n\t.size\t{name}, .Lfunc_end0-{name}\n\
         \t.amdgpu_metadata\n---"
    );
    metadata(f, used).yaml(&mut out, 0);
    out + "...\n\t.end_amdgpu_metadata\n"
}

/// A section of the file: its name, type, flags, link, alignment and entry
/// size, then its bytes.
struct Section(&'static str, u32, u64, u32, u64, u64, Vec<u8>);

/// Little-endian fields: values and their bytes.
fn le(fields: &[(u64, usize)]) -> Vec<u8> {
    fields
        .iter()
        .flat_map(|(v, n)| v.to_le_bytes()[..*n].to_vec())
        .collect()
}

/// The code object of `f`, whose code is `code`.
pub fn elf(f: &Func, used: &Usage, code: &[u8]) -> Vec<u8> {
    const PAGE: u64 = 4096;
    let name = &f.symbol;
    let mut note = Vec::new();
    metadata(f, used).pack(&mut note);
    let head = le(&[(7, 4), (note.len() as u64, 4), (32, 4)]);
    note = [&head, &b"AMDGPU\0\0"[..], &note].concat();
    note.resize(note.len().next_multiple_of(4), 0);

    // An instruction prefetch may run past the code's end.
    let (end, line, lines) = f.target.object.code_end;
    let mut text = code.to_vec();
    let full = (code.len().next_multiple_of(line as usize)) + (line * lines) as usize;
    while text.len() < full {
        text.extend(end.to_le_bytes());
    }
    let strings = format!("\0{name}\0{name}.kd\0").into_bytes();
    // One bucket: symbol 1, then symbol 2.
    let hash = le(&[(1, 4), (3, 4), (1, 4), (0, 4), (2, 4), (0, 4)]);
    let mut sections = [
        Section(".note", 7, 2, 0, 4, 0, note),
        Section(".dynsym", 11, 2, 4, 8, 24, vec![0; 72]),
        Section(".hash", 5, 2, 2, 4, 4, hash),
        Section(".dynstr", 3, 2, 0, 1, 0, strings),
        Section(
            ".rodata",
            1,
            2,
            0,
            64,
            0,
            descriptor(f, used, code.len()).to_vec(),
        ),
        Section(".text", 1, 6, 0, 256, 0, text),
        Section(".dynamic", 6, 3, 4, 8, 16, vec![0; 96]),
        Section(".shstrtab", 3, 0, 0, 1, 0, Vec::new()),
    ];
    let mut names = vec![0];
    let mut name_at = Vec::new();
    for s in &sections {
        name_at.push(names.len() as u64);
        names.extend(s.0.bytes().chain([0]));
    }
    sections[7].6 = names;

    // Read-only data, code and the dynamic table each load in pages of their
    // own, at the file's place plus a page for each change of rights.
    let mut end = 64 + 6 * 56;
    let mut at = Vec::new();
    for s in &sections {
        let from = u64::next_multiple_of(end, s.4);
        at.push(from);
        end = from + s.6.len() as u64;
    }
    let address = |i: usize| match i {
        0..=4 => at[i],
        5 => at[i] + PAGE,
        6 => at[i] + 2 * PAGE,
        _ => 0,
    };
    let (descriptor, entry) = (address(4), address(5));
    sections[4].6[16..24].copy_from_slice(&(entry - descriptor).to_le_bytes());
    let kd = name.len() as u64 + 2;
    let symbol = |string, kind, section, address, size| {
        le(&[
            (string, 4),
            (kind, 1),
            (3, 1),
            (section, 2),
            (address, 8),
            (size, 8),
        ])
    };
    let code_symbol = symbol(1, 0x12, 6, entry, code.len() as u64);
    sections[1].6[24..]
        .copy_from_slice(&[code_symbol, symbol(kd, 0x11, 5, descriptor, 64)].concat());
    let strings = sections[3].6.len() as u64;
    let dynamic = [
        (4, address(2)),
        (5, address(3)),
        (6, address(1)),
        (10, strings),
        (11, 24),
        (0, 0),
    ];
    sections[6].6 = le(&dynamic.map(|(k, v)| [(k, 8), (v, 8)]).concat());

    let table = end.next_multiple_of(8);
    let mut file = b"\x7fELF\x02\x01\x01\x40\x04\0\0\0\0\0\0\0".to_vec();
    file.extend(le(&[(3, 2), (224, 2), (1, 4), (0, 8), (64, 8), (table, 8)]));
    file.extend(le(&[
        (f.target.object.e_flags.into(), 4),
        (64, 2),
        (56, 2),
        (6, 2),
        (64, 2),
        (9, 2),
        (8, 2),
    ]));
    let size = |i: usize| sections[i].6.len() as u64;
    let mut segment = |kind, rights, first: usize, from, size, align| {
        let to = address(first) - at[first] + from;
        file.extend(le(&[
            (kind, 4),
            (rights, 4),
            (from, 8),
            (to, 8),
            (to, 8),
            (size, 8),
            (size, 8),
            (align, 8),
        ]));
    };
    segment(6, 4, 0, 64, 6 * 56, 8);
    segment(1, 4, 0, 0, at[4] + 64, PAGE);
    segment(1, 5, 5, at[5], size(5), PAGE);
    segment(1, 6, 6, at[6], size(6), PAGE);
    segment(2, 6, 6, at[6], size(6), 8);
    segment(4, 4, 0, at[0], size(0), 4);
    for (s, at) in sections.iter().zip(&at) {
        file.resize(*at as usize, 0);
        file.extend(&s.6);
    }
    file.resize(table as usize + 64, 0);
    for (i, s) in sections.iter().enumerate() {
        let local = u64::from(s.0 == ".dynsym"); // the first symbol that is not
        file.extend(le(&[
            (name_at[i], 4),
            (s.1.into(), 4),
            (s.2, 8),
            (address(i), 8),
            (at[i], 8),
        ]));
        file.extend(le(&[
            (size(i), 8),
            (s.3.into(), 4),
            (local, 4),
            (s.4, 8),
            (s.5, 8),
        ]));
    }
    file
}

//! A code object: the kernel's descriptor and metadata, as assembler text and as the ELF file the
//! runtime loads.

use std::fmt::Write;

use crate::ir::{File, Func, Launch, VIRTUAL};

/// A placed kernel, as its descriptor and metadata see it.
#[derive(Clone, Copy, Debug)]
pub struct Placed<'a> {
    /// The kernel.
    pub f: &'a Func,
    /// What it asks of its launch.
    pub launch: &'a Launch,
    /// Registers it takes: one past the highest VGPR.
    pub v: u32,
    /// One past the highest SGPR.
    pub s: u32,
    /// One past the highest AGPR.
    pub a: u32,
    /// Its code's bytes.
    pub code: usize,
    /// How far from its descriptor its code is.
    pub entry: u32,
}

impl Placed<'_> {
    /// What the placed kernel `f` is, but for its code.
    pub fn new(f: &Func) -> Placed<'_> {
        let most = |file: File| {
            let placed = |v: &&crate::ir::Value| v.file == file && v.cell < VIRTUAL;
            let ends = f.values.iter().filter(placed).map(|v| v.cell + v.n);
            ends.max().map_or(0, |end| end - file.base())
        };
        let (v, s, a) = (most(File::V), most(File::S), most(File::A));
        Placed {
            f,
            launch: &f.launch,
            v,
            s,
            a,
            code: 0,
            entry: 0,
        }
    }

    /// Where the AGPRs start in the one file they share with the VGPRs.
    pub fn split(&self) -> u32 {
        self.v.max(1).next_multiple_of(4)
    }

    /// The vector registers a wave takes, AGPRs included.
    pub fn vectors(&self) -> u32 {
        match self.a {
            0 => self.v.max(1),
            a => self.split() + a,
        }
    }

    /// The code's lines, as an instruction prefetch counts them.
    pub fn lines(&self) -> u32 {
        self.code.div_ceil(self.f.target.object.code_end.1).min(255) as u32
    }
}

/// A number the descriptor or the metadata holds.
pub type Fact = fn(&Placed) -> u32;

/// A value of the kernel descriptor.
#[derive(Clone, Copy, Debug)]
pub struct Directive {
    /// Its name after `.amdhsa_`; AMD's, in capitals, for one the assembler works out.
    pub name: &'static str,
    /// The value.
    pub value: Fact,
    /// Its first bit and its width, 0 for a value the descriptor lacks.
    pub at: (u32, u32),
    /// Above 1, it is stored as blocks of this many, less one.
    pub block: u32,
}

/// The 64 bytes of the kernel's descriptor.
fn descriptor(k: &Placed) -> Vec<u8> {
    let mut bytes = vec![0; 64];
    for d in k.f.target.object.descriptor {
        let v = (d.value)(k);
        let v = if d.block > 1 {
            v.div_ceil(d.block) - 1
        } else {
            v
        };
        for i in 0..d.at.1 {
            let at = d.at.0 + i;
            bytes[at as usize / 8] |= ((v >> i & 1) as u8) << (at % 8);
        }
    }
    bytes
}

/// A value of the metadata.
#[derive(Clone, Copy, Debug)]
pub enum Meta<'a> {
    /// A number.
    Int(Fact),
    /// A flag.
    Bool(bool),
    /// A text; `{}` stands for the kernel's symbol.
    Text(&'a str),
    /// Values.
    List(&'a [Meta<'a>]),
    /// Values by their names.
    Map(&'a [(&'a str, Meta<'a>)]),
}

/// Gives `write` the kernel's metadata.
fn metadata<T>(k: &Placed, write: impl FnOnce(Meta) -> T) -> T {
    let target = format!("amdgcn-amd-amdhsa--{}", k.f.target.name);
    let kernels = [Meta::Map(k.f.target.object.metadata)];
    write(Meta::Map(&[
        ("amdhsa.kernels", Meta::List(&kernels)),
        ("amdhsa.target", Meta::Text(&target)),
        (
            "amdhsa.version",
            Meta::List(&[Meta::Int(|_| 1), Meta::Int(|_| 2)]),
        ),
    ]))
}

impl Meta<'_> {
    /// It as YAML after its key or dash, its own lines after `pad`.
    fn yaml(&self, k: &Placed, pad: &str) -> String {
        let deeper = format!("{pad}  ");
        match self {
            Meta::Int(v) => format!(" {}", v(k)),
            Meta::Bool(v) => format!(" {v}"),
            Meta::Text(v) => format!(" {}", v.replace("{}", &k.f.symbol)),
            Meta::List(all) => {
                let item = |v: &Meta| format!("{pad}- {}", v.yaml(k, &deeper).trim_start());
                all.iter().map(item).collect()
            }
            Meta::Map(all) => {
                let entry =
                    |(name, v): &(&str, Meta)| format!("{pad}{name}:{}", v.yaml(k, &deeper));
                all.iter().map(entry).collect()
            }
        }
    }

    /// Writes it as MessagePack.
    fn pack(&self, k: &Placed, out: &mut Vec<u8>) {
        // A short length is in the tag itself, a longer one in 16 bits after another.
        let head = |out: &mut Vec<u8>, short: u8, most: usize, long: u8, n: usize| {
            if n <= most {
                out.push(short | n as u8);
            } else {
                out.push(long);
                out.extend((n as u16).to_be_bytes());
            }
        };
        let text = |out: &mut Vec<u8>, v: &str| {
            head(out, 0xA0, 31, 0xDA, v.len());
            out.extend(v.bytes());
        };
        match self {
            Meta::Int(v) => {
                out.push(0xCE);
                out.extend(v(k).to_be_bytes());
            }
            Meta::Bool(v) => out.push(0xC2 | u8::from(*v)),
            Meta::Text(v) => text(out, &v.replace("{}", &k.f.symbol)),
            Meta::List(all) => {
                head(out, 0x90, 15, 0xDC, all.len());
                all.iter().for_each(|v| v.pack(k, out));
            }
            Meta::Map(all) => {
                head(out, 0x80, 15, 0xDE, all.len());
                for (name, v) in *all {
                    text(out, name);
                    v.pack(k, out);
                }
            }
        }
    }
}

/// The assembler file of `k`, `body` its lines.
pub fn assembly(k: &Placed, body: &str) -> String {
    let (name, target) = (&k.f.symbol, k.f.target.name);
    let mut out = format!(
        "\t.amdgcn_target \"amdgcn-amd-amdhsa--{target}\"\n\t.amdhsa_code_object_version 6\n\
         \t.text\n\t.protected\t{name}\n\t.globl\t{name}\n\t.p2align\t8\n\
         \t.type\t{name},@function\n{name}:\n{body}\
         \t.section\t.rodata,\"a\",@progbits\n\t.p2align\t6, 0x0\n\t.amdhsa_kernel {name}\n"
    );
    let directives = k.f.target.object.descriptor.iter();
    for d in directives.filter(|d| !d.name.starts_with(char::is_uppercase)) {
        let _ = writeln!(out, "\t\t.amdhsa_{} {}", d.name, (d.value)(k));
    }
    let _ = write!(
        out,
        "\t.end_amdhsa_kernel\n\t.text\n.Lfunc_end0:\n\t.size\t{name}, .Lfunc_end0-{name}\n\
         \t.amdgpu_metadata\n---"
    );
    out + &metadata(k, |all| all.yaml(k, "\n")) + "\n...\n\t.end_amdgpu_metadata\n"
}

/// Little-endian numbers, each of as many bytes as its digit in `widths` says.
fn le(widths: &str, values: &[u64]) -> Vec<u8> {
    let fields = widths.bytes().zip(values);
    let bytes = fields.map(|(w, v)| v.to_le_bytes()[..usize::from(w - b'0')].to_vec());
    bytes.flatten().collect()
}

/// The code object of `k`, whose code is `code`.
pub fn elf(k: &Placed, code: &[u8]) -> (Vec<u8>, u32) {
    const PAGE: u64 = 4096;
    let (name, object) = (&k.f.symbol, &k.f.target.object);
    let mut note = Vec::new();
    metadata(k, |all| all.pack(k, &mut note));
    let head = le("444", &[7, note.len() as u64, 32]);
    note = [&head, &b"AMDGPU\0\0"[..], &note].concat();
    note.resize(note.len().next_multiple_of(4), 0);

    // An instruction prefetch may run past the code's end.
    let (end, line, lines) = object.code_end;
    let mut text = code.to_vec();
    while text.len() < code.len().next_multiple_of(line) + line * lines {
        text.extend(end.to_le_bytes());
    }
    let strings = format!("\0{name}\0{name}.kd\0").into_bytes();
    // One bucket: symbol 1, then symbol 2.
    let hash = le("444444", &[1, 3, 1, 0, 2, 0]);

    // A section's name, type, flags, link, alignment and entry size.
    let sections: [(&str, [u64; 5]); 8] = [
        (".note", [7, 2, 0, 4, 0]),
        (".dynsym", [11, 2, 4, 8, 24]),
        (".hash", [5, 2, 2, 4, 4]),
        (".dynstr", [3, 2, 0, 1, 0]),
        (".rodata", [1, 2, 0, 64, 0]),
        (".text", [1, 6, 0, 256, 0]),
        (".dynamic", [6, 3, 4, 8, 16]),
        (".shstrtab", [3, 0, 0, 1, 0]),
    ];
    let names = sections
        .iter()
        .fold(String::from("\0"), |all, s| all + s.0 + "\0")
        + ".symtab\0.strtab\0";
    let sizes = [
        note.len(),
        72,
        hash.len(),
        strings.len(),
        64,
        text.len(),
        96,
        names.len(),
    ];
    let size = sizes.map(|n| n as u64);
    // Read-only data, code and the dynamic table each load in pages of their own, at the file's
    // place plus a page for each change of rights.
    let (mut at, mut address, mut end) = ([0; 8], [0; 8], 64 + 6 * 56);
    for (i, pages) in [0, 0, 0, 0, 0, 1, 2].into_iter().enumerate() {
        at[i] = u64::next_multiple_of(end, sections[i].1[3]);
        address[i] = at[i] + pages * PAGE;
        end = at[i] + size[i];
    }
    at[7] = end;
    let table = u64::next_multiple_of(end + size[7], 8);

    let symbol = |string, kind, section, address, size| {
        le("411288", &[string, kind, 3, section, address, size])
    };
    let dynsym = [
        vec![0; 24],
        symbol(1, 0x12, 6, address[5], code.len() as u64),
        symbol(name.len() as u64 + 2, 0x11, 5, address[4], 64),
    ];
    let tables = [
        4, address[2], 5, address[3], 6, address[1], 10, size[3], 11, 24, 0, 0,
    ];
    let entry = (address[5] - address[4]) as u32;
    let descriptor = descriptor(&Placed {
        entry,
        code: code.len(),
        ..*k
    });
    let dynamic = le("888888888888", &tables);
    let bytes = [
        note,
        dynsym.concat(),
        hash,
        strings,
        descriptor,
        text,
        dynamic,
        names.clone().into(),
    ];

    let mut file = b"\x7fELF\x02\x01\x01\x40\x04\0\0\0\0\0\0\0".to_vec();
    file.extend(le("224888", &[3, 224, 1, 0, 64, table]));
    file.extend(le(
        "4222222",
        &[object.e_flags.into(), 64, 56, 6, 64, 11, 8],
    ));
    let mut segment = |kind, rights, first: usize, from, size, align| {
        let to = address[first] - at[first] + from;
        file.extend(le(
            "44888888",
            &[kind, rights, from, to, to, size, size, align],
        ));
    };
    segment(6, 4, 0, 64, 6 * 56, 8);
    segment(1, 4, 0, 0, at[4] + 64, PAGE);
    segment(1, 5, 5, at[5], size[5], PAGE);
    segment(1, 6, 6, at[6], size[6], PAGE);
    segment(2, 6, 6, at[6], size[6], 8);
    segment(4, 4, 0, at[0], size[0], 4);
    for (bytes, at) in bytes.iter().zip(at) {
        file.resize(at as usize, 0);
        file.extend(bytes);
    }
    file.resize(table as usize + 64, 0);
    // HIP does not load what lacks the tables that a debugger reads: they are at the same bytes.
    let again = [
        (1, (".symtab", [2, 0, 10, 8, 24])),
        (3, (".strtab", [3, 0, 0, 1, 0])),
    ];
    let all = sections.into_iter().enumerate().chain(again);
    for (i, (name, [kind, flags, link, align, each])) in all {
        let string = names.find(&format!("\0{name}\0")).expect("one of them") as u64 + 1;
        let local = u64::from(each == 24); // the first symbol that is not
        let address = if flags == 0 { 0 } else { address[i] };
        let fields = [
            string, kind, flags, address, at[i], size[i], link, local, align, each,
        ];
        file.extend(le("4488884488", &fields));
    }
    (file, address[5] as u32)
}

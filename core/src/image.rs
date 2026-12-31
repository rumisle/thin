//! A code object as a loader sees it: what is in memory, which kernels are
//! there, and what each asks of its launch.
//!
//! The kernel descriptor is read by the table `object` writes it with. A bit
//! no row of it has is a thing we do not model, and refuses the kernel, as a
//! row does with a value other than those in [`crate::table::Object::models`].

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use crate::decode::{self, Decoded};
use crate::diag::{Diag, Kind};
use crate::table::{Fill, Target, HIDDEN, NO_ECC, TARGETS};

/// A linked code object, loaded.
#[derive(Clone, Debug)]
pub struct Image {
    /// The target it is for.
    pub target: &'static Target,
    /// Whether it may run where memory and registers have ECC.
    pub ecc: bool,
    /// What a kernel may write; the rest is read-only.
    pub writable: Vec<Range<usize>>,
    /// Its functions and globals.
    pub symbols: Vec<Symbol>,
    /// Its kernels, as the metadata has them.
    kernels: Vec<Value>,
    /// Its memory at address 0.
    bytes: Vec<u8>,
    fixups: Vec<Fixup>,
}

/// A name for part of the image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Symbol {
    /// The name.
    pub name: String,
    /// Where it is.
    pub at: Range<usize>,
    /// Whether it is code.
    pub code: bool,
}

/// Bytes that hold an address of the image: which bytes, the address, and how far down it is
/// shifted.
#[derive(Clone, Copy, Debug)]
struct Fixup {
    at: usize,
    bytes: usize,
    address: u64,
    shift: u32,
}

/// The relocations: a type, its bytes, its shift, and whether it is about a symbol.
const RELOCATIONS: [(u32, usize, u32, bool); 5] = [
    (1, 4, 0, true),   // R_AMDGPU_ABS32_LO
    (2, 4, 32, true),  // R_AMDGPU_ABS32_HI
    (3, 8, 0, true),   // R_AMDGPU_ABS64
    (6, 4, 0, true),   // R_AMDGPU_ABS32
    (13, 8, 0, false), // R_AMDGPU_RELATIVE64
];

/// A kernel.
#[derive(Clone, Debug)]
pub struct Kernel {
    /// Its name.
    pub name: String,
    /// Where its descriptor is.
    pub descriptor: usize,
    /// Its code.
    pub code: Range<usize>,
    /// Its arguments, hidden ones too.
    pub args: Vec<Argument>,
    /// The bytes of its argument block.
    pub kernarg: u32,
    /// The most lanes of a workgroup.
    pub lanes: u32,
    /// The one workgroup size it takes, if it says so.
    pub group: Option<[u32; 3]>,
    /// The descriptor's values, by name.
    says: Vec<(&'static str, u32)>,
}

/// An argument.
#[derive(Clone, Debug, PartialEq)]
pub struct Argument {
    /// Its name, if the compiler kept it.
    pub name: String,
    /// Its type as the source has it, if the compiler kept that.
    pub ctype: String,
    /// Its bytes in the block.
    pub at: Range<usize>,
    /// What it is.
    pub kind: Passed,
}

/// How an argument is passed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Passed {
    /// As its bytes.
    Value,
    /// As the address of a buffer, which the kernel may only read if it says so.
    Buffer {
        /// Whether it says so.
        readonly: bool,
    },
    /// As the offset of a part of the LDS made at launch, at a multiple of this.
    Lds(u32),
    /// Not: the runtime knows it.
    Hidden(Fill),
}

/// The greatest address and the most bytes there can be.
const MOST: u64 = 1 << 32;

type Result<T> = std::result::Result<T, Diag>;

fn refuse(what: impl Into<String>) -> Diag {
    Diag::new(Kind::Launch, "bad-code-object", 0, what)
}

/// The numbers and texts of a file.
#[derive(Clone, Copy)]
struct File<'a>(&'a [u8]);

impl<'a> File<'a> {
    fn bytes(self, at: usize, n: usize) -> Result<&'a [u8]> {
        let end = at.checked_add(n).filter(|end| *end <= self.0.len());
        end.map(|end| &self.0[at..end])
            .ok_or_else(|| refuse("the file is cut short"))
    }

    fn number(self, at: usize, n: usize) -> Result<u64> {
        let mut all = [0; 8];
        all[..n].copy_from_slice(self.bytes(at, n)?);
        Ok(u64::from_le_bytes(all))
    }

    /// A number that is a place or a size.
    fn int(self, at: usize, n: usize) -> Result<usize> {
        match self.number(at, n)? {
            v if v <= MOST => Ok(v as usize),
            v => Err(refuse(format!(
                "the code object has a size or an address of {v:#x}"
            ))),
        }
    }

    /// The text at `at`, up to a 0.
    fn text(self, at: usize) -> Result<String> {
        let rest = self.0.get(at..).unwrap_or_default();
        let text = rest.split(|b| *b == 0).next().unwrap_or_default();
        Ok(String::from_utf8_lossy(text).into())
    }

    /// A table's rows: where each is, by where the header says that the table, a row's size and
    /// the number of rows are.
    fn rows(self, table: usize, size: usize, count: usize) -> Result<impl Iterator<Item = usize>> {
        let (first, size) = (self.int(table, 8)?, self.int(size, 2)?);
        Ok((0..self.int(count, 2)?).map(move |n| first + n * size))
    }
}

impl Image {
    /// The code object `file` holds, or that for `target` in a bundle of several.
    pub fn read(file: &[u8], target: Option<&str>) -> Result<Image> {
        let elf = File(unbundle(file, target)?);
        if elf.0.get(..4) != Some(b"\x7fELF") || elf.int(18, 2)? != 224 {
            return Err(refuse("this is no AMD GPU code object"));
        }
        if elf.int(16, 2)? != 3 {
            return Err(refuse(
                "the code object is not linked: link it with ld.lld -shared",
            ));
        }
        let machine = elf.int(48, 1)?;
        let mut known = TARGETS.into_iter();
        let known = known.find(|t| t.object.e_flags as usize & 0xFF == machine);
        let target = known.ok_or_else(|| {
            let names = TARGETS.map(|t| t.name).join(", ");
            let what = format!("the code object is for machine {machine:#x}, none of {names}");
            refuse(what)
        })?;

        let (mut bytes, mut writable) = (Vec::new(), Vec::new());
        for row in elf
            .rows(32, 54, 56)?
            .filter(|row| elf.int(*row, 4) == Ok(1))
        {
            let (from, to) = (elf.int(row + 8, 8)?, elf.int(row + 16, 8)?);
            let (size, room) = (elf.int(row + 32, 8)?, elf.int(row + 40, 8)?);
            let end = to + room;
            if end > 1 << 30 || size > room {
                return Err(refuse("a segment of the code object has no sensible size"));
            }
            bytes.resize(bytes.len().max(end), 0);
            bytes[to..to + size].copy_from_slice(elf.bytes(from, size)?);
            if elf.int(row + 4, 4)? & 2 != 0 {
                writable.push(to..end);
            }
        }
        let [asks, no] = NO_ECC;
        let mut image = Image {
            target,
            ecc: elf.int(48, 4)? as u32 & asks != no,
            writable,
            symbols: Vec::new(),
            kernels: Vec::new(),
            bytes,
            fixups: Vec::new(),
        };
        let mut notes = Vec::new();
        for row in elf.rows(40, 58, 60)? {
            let (at, size) = (elf.int(row + 24, 8)?, elf.int(row + 32, 8)?);
            match elf.int(row + 4, 4)? {
                2 | 11 => {
                    let link = elf.int(40, 8)? + elf.int(row + 40, 4)? * elf.int(58, 2)?;
                    image.name(elf, at..at + size, elf.int(link + 24, 8)?)?;
                }
                4 => image.relocate(elf, at..at + size, elf.int(row + 40, 4)?)?,
                7 => notes.push(at..at + size),
                9 => return Err(refuse("the code object has relocations without addends")),
                _ => {}
            }
        }
        for note in notes {
            image.note(elf, note)?;
        }
        Ok(image)
    }

    /// Its memory where it starts at `base`.
    pub fn at(&self, base: u64) -> Vec<u8> {
        let mut bytes = self.bytes.clone();
        for f in &self.fixups {
            let address = base.wrapping_add(f.address) >> f.shift;
            bytes[f.at..f.at + f.bytes].copy_from_slice(&address.to_le_bytes()[..f.bytes]);
        }
        bytes
    }

    /// The names of its kernels.
    pub fn kernels(&self) -> impl Iterator<Item = &str> {
        self.kernels.iter().map(|k| k.get(".name").text())
    }

    /// The kernel `name`, or the only one.
    pub fn kernel(&self, name: Option<&str>) -> Result<Kernel> {
        let found = match (name, &self.kernels[..]) {
            (None, [one]) => return self.describe(one),
            (None, all) => Err(format!(
                "the code object has {} kernels: say which",
                all.len()
            )),
            (Some(name), all) => (all.iter().find(|k| k.get(".name").text() == name))
                .ok_or_else(|| format!("the code object has no kernel `{name}`")),
        };
        let named = || {
            self.kernels()
                .map(|k| format!("`{k}`"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        self.describe(found.map_err(|what| refuse(what).note(format!("it has {}", named())))?)
    }

    /// Its functions that are no kernels: what a register may jump to.
    pub fn functions(&self) -> impl Iterator<Item = &Symbol> {
        let kernels: BTreeSet<&str> = self.kernels().collect();
        let code = self.symbols.iter().filter(|s| s.code);
        code.filter(move |s| !kernels.contains(&*s.name))
    }

    /// The code kernel `k` can reach, by address.
    pub fn program(&self, k: &Kernel) -> BTreeMap<usize, Decoded> {
        let functions = self.functions().map(|s| s.at.clone());
        let parts = functions.chain([k.code.clone()]);
        decode::program(self.target, &self.bytes, parts)
    }

    /// Takes the symbols of a table, whose names are from `names` on.
    fn name(&mut self, elf: File, table: Range<usize>, names: usize) -> Result<()> {
        for row in table.step_by(24) {
            let (kind, section) = (elf.int(row + 4, 1)? & 15, elf.int(row + 6, 2)?);
            let (at, size) = (elf.int(row + 8, 8)?, elf.int(row + 16, 8)?);
            let name = elf.text(names + elf.int(row, 4)?)?;
            let symbol = Symbol {
                name,
                at: at..at + size,
                code: kind == 2,
            };
            if section != 0 && matches!(kind, 1 | 2) && !self.symbols.contains(&symbol) {
                self.symbols.push(symbol);
            }
        }
        Ok(())
    }

    /// Takes the relocations of a table, about symbols of the table in section `link`.
    fn relocate(&mut self, elf: File, table: Range<usize>, link: usize) -> Result<()> {
        let symbols = elf.int(elf.int(40, 8)? + link * elf.int(58, 2)? + 24, 8)?;
        for row in table.step_by(24) {
            let (at, kind) = (elf.int(row, 8)?, elf.int(row + 8, 4)? as u32);
            let known = RELOCATIONS.iter().find(|r| r.0 == kind);
            let Some(&(_, bytes, shift, symbolic)) = known else {
                return Err(refuse(format!("relocation type {kind} is not modelled")));
            };
            let mut address = elf.number(row + 16, 8)?;
            if symbolic {
                let symbol = symbols + 24 * elf.int(row + 12, 4)?;
                if elf.int(symbol + 6, 2)? == 0 {
                    return Err(refuse("the code object needs a symbol it does not have"));
                }
                address = address.wrapping_add(elf.int(symbol + 8, 8)? as u64);
            }
            File(&self.bytes).bytes(at, bytes)?;
            self.fixups.push(Fixup {
                at,
                bytes,
                address,
                shift,
            });
        }
        Ok(())
    }

    /// Takes the kernels the metadata in a section of notes has.
    fn note(&mut self, elf: File, mut section: Range<usize>) -> Result<()> {
        while section.start < section.end {
            let head = |n: usize| elf.int(section.start + 4 * n, 4);
            let (name, size, kind) = (head(0)?, head(1)?, head(2)?);
            let at = section.start + 12 + name.next_multiple_of(4);
            if kind == 32 {
                let all = Pack(elf.bytes(at, size)?).value(0)?;
                self.kernels
                    .extend_from_slice(all.get("amdhsa.kernels").list());
            }
            section.start = at + size.next_multiple_of(4);
        }
        Ok(())
    }

    /// The kernel the metadata `meta` is about.
    fn describe(&self, meta: &Value) -> Result<Kernel> {
        let name = meta.get(".name").text().to_owned();
        let refuse = |what: String| refuse(format!("kernel `{name}`: {what}"));
        let find = |name: &str| self.symbols.iter().find(|s| s.name == name);
        let kd = find(meta.get(".symbol").text());
        let descriptor = kd
            .ok_or_else(|| refuse("it has no descriptor".into()))?
            .at
            .start;
        let says = self
            .descriptor(File(&self.bytes).bytes(descriptor, 64)?)
            .map_err(refuse)?;
        let mut k = Kernel {
            descriptor,
            code: 0..0,
            args: Vec::new(),
            kernarg: meta.get(".kernarg_segment_size").int(),
            lanes: meta.get(".max_flat_workgroup_size").int(),
            group: match meta.get(".reqd_workgroup_size").list() {
                [x, y, z] => Some([x, y, z].map(|n| n.int())),
                _ => None,
            },
            says,
            name: name.clone(),
        };
        let entry = descriptor + k.says("KERNEL_CODE_ENTRY_BYTE_OFFSET") as usize;
        let functions = self.symbols.iter().filter(|s| s.code);
        let code = functions.clone().find(|s| s.at.start == entry);
        let code = code.ok_or_else(|| refuse("its descriptor points at no function".into()))?;
        k.code = code.at.clone();
        if k.code.is_empty() {
            // Written by hand without `.size`: up to the next.
            let after = functions.map(|s| s.at.start).filter(|at| *at > entry);
            k.code.end = after.min().unwrap_or(self.bytes.len());
        }
        for (key, field) in [
            (".group_segment_fixed_size", "group_segment_fixed_size"),
            (".private_segment_fixed_size", "private_segment_fixed_size"),
            (".kernarg_segment_size", "kernarg_size"),
        ] {
            let (theirs, ours) = (meta.get(key).int(), k.says(field));
            // Older compilers leave the last one out.
            if theirs != ours && !(field == "kernarg_size" && ours == 0) {
                return Err(refuse(format!(
                    "its descriptor says {field} {ours}, its metadata {theirs}"
                )));
            }
        }
        let [from, dwords] =
            ["offset", "length"].map(|what| k.says(&format!("user_sgpr_kernarg_preload_{what}")));
        if k.kernarg > 1 << 20 {
            return Err(refuse(format!("it has {} bytes of arguments", k.kernarg)));
        }
        if 4 * (from + dwords) > k.kernarg && dwords > 0 {
            let what = format!("{dwords} dwords from {from} on of {} bytes", k.kernarg);
            return Err(refuse(format!("it has arguments in SGPRs, {what}")));
        }
        for arg in meta.get(".args").list() {
            k.args.push(argument(arg).map_err(refuse)?);
        }
        Ok(k)
    }

    /// The values of a kernel's descriptor, or what of it is not modelled.
    fn descriptor(&self, bytes: &[u8]) -> std::result::Result<Vec<(&'static str, u32)>, String> {
        let bit = |n: u32| u32::from(bytes[n as usize / 8] >> (n % 8) & 1);
        let object = &self.target.object;
        let rows = object.descriptor.iter().filter(|d| d.at.1 > 0);
        let known = |n: &u32| rows.clone().any(|d| (d.at.0..d.at.0 + d.at.1).contains(n));
        if let Some(n) = (0..512).find(|n| bit(*n) == 1 && !known(n)) {
            return Err(format!(
                "bit {n} of its descriptor is set, which is not modelled"
            ));
        }
        let says = rows.clone().map(|d| {
            let v = (0..d.at.1).fold(0, |v, n| v | bit(d.at.0 + n) << n);
            (d.name, if d.block > 1 { (v + 1) * d.block } else { v })
        });
        let says: Vec<_> = says.collect();
        for &(name, only) in object.models {
            if let Some((_, v)) = says.iter().find(|s| s.0 == name && s.1 != only) {
                return Err(format!("{name} {v} is not modelled, only {only}"));
            }
        }
        Ok(says)
    }
}

impl Kernel {
    /// What its descriptor says of `name`, if the target's has such a value.
    pub fn said(&self, name: &str) -> Option<u32> {
        self.says.iter().find(|s| s.0 == name).map(|s| s.1)
    }

    /// The same, or 0.
    pub fn says(&self, name: &str) -> u32 {
        self.said(name).unwrap_or(0)
    }
}

fn argument(meta: &Value) -> std::result::Result<Argument, String> {
    let (at, size) = (meta.get(".offset").int(), meta.get(".size").int());
    let kind = meta.get(".value_kind").text();
    let access = [".actual_access", ".access"].map(|key| meta.get(key).text());
    let kind = match kind {
        "by_value" => Passed::Value,
        "global_buffer" => Passed::Buffer {
            readonly: access.contains(&"read_only"),
        },
        "dynamic_shared_pointer" => Passed::Lds(meta.get(".pointee_align").int().max(1)),
        _ => match HIDDEN.iter().find(|h| h.0 == kind) {
            Some(&(_, bytes, fill)) if bytes == size => Passed::Hidden(fill),
            _ => {
                return Err(format!(
                    "an argument of {size} bytes, `{kind}`, is not modelled"
                ))
            }
        },
    };
    Ok(Argument {
        name: meta.get(".name").text().into(),
        ctype: meta.get(".type_name").text().into(),
        at: at as usize..at as usize + size as usize,
        kind,
    })
}

/// The code object for `target` of a bundle, the only one for a target we have if none is asked
/// for; or `file`, if it is no bundle.
fn unbundle<'a>(file: &'a [u8], target: Option<&str>) -> Result<&'a [u8]> {
    const MAGIC: &[u8] = b"__CLANG_OFFLOAD_BUNDLE__";
    if file.starts_with(b"CCOB") {
        let what = "the bundle is compressed";
        return Err(refuse(what).help("clang-offload-bundler -unbundle"));
    }
    if !file.starts_with(MAGIC) {
        return Ok(file);
    }
    let (f, mut at, mut names) = (File(file), 32, Vec::new());
    for _ in 0..f.int(24, 8)? {
        let (from, size, n) = (f.int(at, 8)?, f.int(at + 8, 8)?, f.int(at + 16, 8)?);
        // As `hipv4-amdgcn-amd-amdhsa--gfx942:xnack-`.
        let id = String::from_utf8_lossy(f.bytes(at + 24, n)?).into_owned();
        let name = id
            .rsplit("--")
            .next()
            .and_then(|n| n.split(':').next())
            .unwrap_or_default();
        let wanted = |t: &str| t == name;
        if target.map_or_else(|| TARGETS.iter().any(|t| wanted(t.name)), wanted) {
            return f.bytes(from, size);
        }
        names.push(name.to_owned());
        at += 24 + n;
    }
    Err(refuse(format!(
        "the bundle has code for {} only",
        names.join(", ")
    )))
}

/// A value of the metadata.
#[derive(Clone, Debug, PartialEq)]
enum Value {
    /// Nothing, or what we have no use for.
    None,
    Int(i64),
    Text(String),
    List(Vec<Value>),
    Map(Vec<(String, Value)>),
}

impl Value {
    fn get(&self, key: &str) -> &Value {
        match self {
            Value::Map(all) => all
                .iter()
                .find(|e| e.0 == key)
                .map_or(&Value::None, |e| &e.1),
            _ => &Value::None,
        }
    }

    /// It as a size: 0 if it is none, the greatest if it is none that can be.
    fn int(&self) -> u32 {
        match self {
            Value::Int(v) => u32::try_from(*v).unwrap_or(u32::MAX),
            _ => 0,
        }
    }

    fn text(&self) -> &str {
        if let Value::Text(v) = self {
            v
        } else {
            ""
        }
    }

    fn list(&self) -> &[Value] {
        if let Value::List(v) = self {
            v
        } else {
            &[]
        }
    }
}

/// What is left of a MessagePack.
struct Pack<'a>(&'a [u8]);

impl<'a> Pack<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let taken = File(self.0).bytes(0, n)?;
        self.0 = &self.0[n..];
        Ok(taken)
    }

    /// A number of `n` bytes, its highest first.
    fn number(&mut self, n: usize) -> Result<usize> {
        Ok(self
            .take(n)?
            .iter()
            .fold(0, |v, b| v << 8 | usize::from(*b)))
    }

    fn text(&mut self, n: usize) -> Result<Value> {
        Ok(Value::Text(String::from_utf8_lossy(self.take(n)?).into()))
    }

    fn list(&mut self, n: usize, depth: usize) -> Result<Value> {
        let all = (0..n).map(|_| self.value(depth + 1));
        Ok(Value::List(all.collect::<Result<_>>()?))
    }

    fn map(&mut self, n: usize, depth: usize) -> Result<Value> {
        let d = depth + 1;
        let entry = |_| Ok((self.value(d)?.text().to_owned(), self.value(d)?));
        Ok(Value::Map((0..n).map(entry).collect::<Result<_>>()?))
    }

    /// The next value, inside of `depth` others.
    fn value(&mut self, depth: usize) -> Result<Value> {
        if depth > 16 {
            return Err(refuse("the metadata is nested too deep"));
        }
        let tag = self.number(1)?;
        let width = |first: usize| 1 << (tag - first);
        Ok(match tag {
            0x00..=0x7F => Value::Int(tag as i64),
            0x80..=0x8F => self.map(tag & 15, depth)?,
            0x90..=0x9F => self.list(tag & 15, depth)?,
            0xA0..=0xBF => self.text(tag & 31)?,
            0xC2 | 0xC3 => Value::Int((tag & 1) as i64),
            0xCC..=0xCF => Value::Int(self.number(width(0xCC))? as i64),
            0xD0..=0xD3 => {
                let (n, unused) = (width(0xD0), 64 - 8 * width(0xD0));
                Value::Int((self.number(n)? as i64) << unused >> unused)
            }
            0xD9..=0xDB => {
                let n = self.number(width(0xD9))?;
                self.text(n)?
            }
            0xDC | 0xDD => {
                let n = self.number(2 * width(0xDC))?;
                self.list(n, depth)?
            }
            0xDE | 0xDF => {
                let n = self.number(2 * width(0xDE))?;
                self.map(n, depth)?
            }
            0xE0..=0xFF => Value::Int(tag as i64 - 256),
            _ => Value::None,
        })
    }
}

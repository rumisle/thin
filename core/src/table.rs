//! A target's facts: its instructions, encodings, registers, counters and
//! chip.
//!
//! Everything here is read from `tables/<target>.txt`, which
//! `tools/tables.py` writes and describes. No code of the compiler asks an
//! instruction's name: what a pass must know about an op is a column.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::OnceLock;

use crate::ir::{Cell, Field};

/// The unit that runs an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Unit {
    /// Scalar ALU, program control included.
    Salu,
    /// Vector ALU.
    Valu,
    /// The matrix core: WMMA, MFMA.
    Matrix,
    /// Scalar memory.
    Smem,
    /// Global, flat, scratch and buffer memory.
    Vmem,
    /// LDS and the lane permutes.
    Ds,
}

/// Declares [`Flag`] and its names in the tables.
macro_rules! flags {
    ($($(#[$doc:meta])* $flag:ident = $name:literal,)*) => {
        /// What passes ask of an op.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Flag {
            $($(#[$doc])* $flag,)*
        }

        impl Flag {
            const NAMED: &[(&str, Flag)] = &[$(($name, Flag::$flag)),*];
        }
    };
}

flags! {
    /// Goes to its label operand.
    Branch = "branch",
    /// Never falls through.
    Always = "always",
    /// Ends the wave.
    End = "end",
    /// Waits for the workgroup.
    Barrier = "barrier",
    /// Waits on counters.
    Wait = "wait",
    /// Does nothing but take time.
    Nop = "nop",
    /// Reads memory.
    Load = "load",
    /// Writes memory.
    Store = "store",
    /// Reads and writes memory at once.
    Atomic = "atomic",
    /// An atomic whose order among its like does not matter.
    Commutes = "commutes",
    /// Reads or writes the workgroup's LDS (not the lane permutes).
    Lds = "lds",
    /// A flat, global or scratch op.
    Flat = "flat",
    /// Lands in no order: only a count of 0 waits for it.
    Unordered = "unordered",
    /// Reads lanes besides the active ones.
    CrossLane = "crosslane",
    /// Writes part of each destination dword, or some lanes: the rest stays.
    Partial = "partial",
    /// Writes EXEC as a lane mask by its name (`v_cmpx`, `saveexec`).
    WritesExec = "writesexec",
    /// A transcendental.
    Trans = "trans",
    /// Sets SCC to a comparison.
    SccCompare = "scccompare",
    /// Sets SCC to a carry.
    SccCarry = "scccarry",
    /// Selects by SCC: it wants a comparison there.
    SccSelect = "sccselect",
    /// Reads SCC as a carry.
    SccCarryIn = "scccarryin",
    /// Compares into EXEC.
    Cmpx = "cmpx",
    /// A lane permute the VALU hazards single out.
    Permlane = "permlane",
    /// Moves one lane from or to a scalar.
    Lane = "lane",
    /// A dot product accumulating in place.
    Dot = "dot",
    /// A double-precision MFMA or fused multiply-add.
    Double = "double",
    /// A DPP form.
    Dpp = "dpp",
    /// An MFMA of f32 inputs.
    Sgemm = "sgemm",
    /// An MFMA that takes half its passes when both inputs are 6 bits or
    /// fewer: `cbsz` and `blgp` 2 or more.
    HalvesPasses = "halvespasses",
    /// Writes half a dword whatever its fields say.
    Half = "half",
    /// Reads or writes a hardware register.
    HwReg = "hwreg",
    /// A `v_div_fmas`.
    DivFmas = "divfmas",
}

/// How an op uses an operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Reads it.
    R,
    /// Writes it.
    W,
    /// Reads and writes it.
    RW,
}

impl Role {
    /// Whether it includes `other`.
    pub fn has(self, other: Role) -> bool {
        self == Role::RW || self == other
    }
}

/// An explicit operand of an op.
#[derive(Clone, Debug)]
pub struct Slot {
    /// How it is used.
    pub role: Role,
    /// Its bits, the most it has if they vary.
    pub bits: u32,
    /// The bits by the value of fields, or by whether an operand is given.
    pub by: Option<(Vec<&'static str>, Vec<u32>)>,
    /// What it takes.
    pub takes: Takes,
    /// How a constant is read there.
    pub num: Num,
}

/// What an operand slot takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Takes {
    /// A VGPR.
    pub v: bool,
    /// An SGPR or a named scalar.
    pub s: bool,
    /// An AGPR.
    pub a: bool,
    /// M0; beside SGPRs, it does not count on the constant bus.
    pub m0: bool,
    /// Nothing: `off`.
    pub off: bool,
    /// An inline constant.
    pub inline: bool,
    /// A 32-bit literal.
    pub literal: bool,
    /// Negation.
    pub neg: bool,
    /// Absolute value.
    pub abs: bool,
    /// A label.
    pub label: bool,
    /// An immediate of its own field.
    pub imm: bool,
    /// A hardware register's bits, packed as `hwreg(..)` is.
    pub hwreg: bool,
}

/// How a slot reads a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Num {
    /// As a float of the slot's bits.
    Float,
    /// As plain bits; a 64-bit one zero-extends a literal.
    Int,
    /// As a signed integer; a 64-bit one sign-extends a literal.
    Signed,
    /// As a vector of small numbers: an inline float is no 32-bit pattern.
    Packed,
}

/// An instruction the target has: one spelling with one operand count.
#[derive(Clone, Debug)]
pub struct Op {
    /// Its mnemonic.
    pub name: &'static str,
    /// Its name across targets: mnemonics that do the same share it, dotted
    /// (`v.add.u32`).
    pub canon: &'static str,
    /// Its unit.
    pub unit: Unit,
    /// Its [`Flag`]s, a bit each.
    pub flags: u64,
    /// The counter it counts on, by index in [`Target::counters`].
    pub counter: Option<usize>,
    /// Its explicit operands, destinations first.
    pub slots: Vec<Slot>,
    /// The registers it reads unwritten in its operands.
    pub reads: Vec<Range<Cell>>,
    /// The registers it writes unwritten in its operands.
    pub writes: Vec<Range<Cell>>,
    /// The bytes of memory an access moves per lane, by a scalar load in all.
    pub bytes: u32,
    /// The matrix pipeline's passes, 0 where none are counted.
    pub passes: u32,
    /// Its encodings, the shortest first.
    pub encodings: Vec<Encoding>,
}

impl Op {
    /// Whether it has `flag`.
    pub fn is(&self, flag: Flag) -> bool {
        self.flags >> flag as u32 & 1 == 1
    }
}

/// One way an op is encoded.
#[derive(Clone, Debug)]
pub struct Encoding {
    /// Its class in [`Target::classes`].
    pub class: usize,
    /// Its opcode.
    pub opcode: u128,
    /// Where each operand goes.
    pub places: Vec<Place>,
}

/// Where an encoding puts an operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// In this field of its class.
    Field(usize),
    /// Nowhere: the encoding means VCC.
    Vcc,
}

/// An encoding class: where its fields are.
#[derive(Debug)]
pub struct Class {
    /// Its name.
    pub name: &'static str,
    /// Its bytes, a literal aside.
    pub bytes: usize,
    /// Its bits with no operand and no field given.
    pub base: u128,
    /// The opcode's lowest bit.
    pub op: u32,
    /// Whether a literal may follow.
    pub literal: bool,
    /// The scalars and literals its op may read; none for no limit.
    pub bus: Option<usize>,
    /// Whether a 16-bit operand reaches only the first half of the VGPRs.
    pub half: bool,
    /// Its fields.
    pub fields: Vec<BitField>,
}

/// A field of a class.
#[derive(Debug)]
pub struct BitField {
    /// Its name.
    pub name: &'static str,
    /// What it holds.
    pub holds: Holds,
    /// Its bits from the lowest up: (position, width), no position for a bit
    /// that must be 0.
    pub bits: Vec<(Option<u32>, u32)>,
    /// Whether it must be given.
    pub required: bool,
    /// The number is stored divided by this.
    pub unit: u32,
    /// The bit that negates the operand.
    pub neg: Option<u32>,
    /// The bit that takes its absolute value.
    pub abs: Option<u32>,
    /// The bit that says it is an AGPR.
    pub agpr: Option<u32>,
    /// The bit that says there is a register.
    pub given: Option<u32>,
}

impl BitField {
    /// Its bits in all.
    pub fn width(&self) -> u32 {
        self.bits.iter().map(|b| b.1).sum()
    }

    /// The least and greatest number it holds.
    pub fn range(&self) -> (i64, i64) {
        let top = 1 << self.width();
        match self.holds {
            Holds::Signed => (-top / 2, top / 2 - 1),
            Holds::Either => (-top / 2, top - 1),
            _ => (0, top - 1),
        }
    }

    /// Puts `v` in its place in `word`.
    pub fn put(&self, word: &mut u128, v: u64) {
        let mut v = u128::from(v);
        for (at, width) in &self.bits {
            let mask = (1 << width) - 1;
            if let Some(at) = at {
                *word = *word & !(mask << at) | (v & mask) << at;
            }
            v >>= width;
        }
    }
}

/// What a field holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holds {
    /// A VGPR's or AGPR's number.
    Vector,
    /// A scalar operand code.
    Scalar,
    /// A 9-bit source code.
    Source,
    /// An unsigned number.
    Unsigned,
    /// A signed number.
    Signed,
    /// A number, signed or not.
    Either,
    /// A flag written by its name.
    Flag,
    /// A flag written `name:1`.
    On,
    /// A mask written in hex.
    Hex,
    /// A counter's limit, written `name(n)`.
    Count,
    /// One bit an operand.
    List,
    /// A name of this enum in [`Target::enums`].
    Name(usize),
}

/// A counter of memory operations in flight.
#[derive(Debug)]
pub struct Counter {
    /// Its name in the DSL, as `load`.
    pub name: &'static str,
    /// The op that waits on it.
    pub wait: &'static str,
    /// The field of that op, for a wait that packs several counters.
    pub field: Option<&'static str>,
    /// The largest count it holds.
    pub max: u32,
}

/// What a workgroup processor has.
#[derive(Clone, Debug)]
pub struct Chip {
    /// Workgroup processors (or compute units).
    pub cus: u32,
    /// SIMDs of one.
    pub simds: u32,
    /// LDS bytes of one.
    pub lds: u32,
    /// VGPRs a lane of a SIMD.
    pub vgprs_per_lane: u32,
    /// Waves a SIMD holds.
    pub wave_slots: u32,
    /// VGPRs are allocated in multiples of this.
    pub vgpr_granule: u32,
    /// VGPRs and AGPRs come from one file.
    pub unified: bool,
}

/// How the target's waits for hazards are found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hazards {
    /// RDNA 4: `s_wait_alu`, `s_delay_alu`, a few single rules.
    Rdna4,
    /// CDNA 3: wait states.
    Cdna3,
    /// CDNA 4: wait states.
    Cdna4,
}

/// How the target's code objects are.
#[derive(Debug)]
pub struct Object {
    /// The ELF header's flags.
    pub e_flags: u32,
    /// The most argument dwords the hardware loads into SGPRs.
    pub preload: u32,
    /// The SGPRs VCC and its like take beyond a kernel's own.
    pub vcc_sgprs: u32,
    /// The word after the code, the bytes of a line of it, and its lines.
    pub code_end: (u32, u32, u32),
    /// The kernel descriptor's values.
    pub descriptor: Vec<Directive>,
    /// The kernel's metadata, by key.
    pub metadata: Vec<(&'static str, &'static str)>,
}

/// A value of the kernel descriptor.
#[derive(Debug)]
pub struct Directive {
    /// Its name after `.amdhsa_`; `-` for one the assembler works out.
    pub name: &'static str,
    /// A number, or the name of the kernel's fact that gives it.
    pub value: &'static str,
    /// Its bits: position and width.
    pub at: Option<(u32, u32)>,
    /// For registers, stored as blocks less one: the block, and the
    /// registers added.
    pub blocks: Option<(u32, u32)>,
}

/// A target.
#[derive(Debug)]
pub struct Target {
    /// Its name, as `gfx1201`.
    pub name: &'static str,
    /// Lanes a wave.
    pub wave: u32,
    /// A register file's size, by [`crate::ir::File`].
    pub files: [u32; 3],
    /// Where a range of VGPRs or AGPRs may start: at multiples of this.
    pub vector_align: u32,
    /// M0's operand code.
    pub m0: u32,
    /// The most LDS a workgroup may have.
    pub lds_max: u32,
    /// Its counters.
    pub counters: Vec<Counter>,
    /// Its chip.
    pub chip: Chip,
    /// Its hazard rules.
    pub hazards: Hazards,
    /// Its named registers: name, first cell and dwords.
    pub named: Vec<(&'static str, Cell, u32)>,
    /// Its hardware registers and their numbers.
    pub hwregs: Vec<(&'static str, u32)>,
    /// The names fields take, and their codes.
    pub enums: Vec<Vec<(&'static str, u64)>>,
    /// Its code objects.
    pub object: Object,
    /// Its instructions, by name then operand count.
    pub ops: Vec<Op>,
    /// Its encoding classes.
    pub classes: Vec<Class>,
    /// The places in `ops` of each name.
    index: HashMap<&'static str, Vec<usize>>,
}

/// Why a target has no such op.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoOp {
    /// No op has this name; the nearest one that exists.
    Name(&'static str),
    /// It takes other numbers of operands, these.
    Count(Vec<usize>),
}

impl Target {
    /// The op `name` (a mnemonic, or a dotted name; `mask` there is the
    /// wave's `b32` or `b64`) with `arity` operands. Where the fields tell
    /// two ops apart (a returning atomic), the one they fit.
    pub fn op(&self, name: &str, arity: usize, fields: &[(String, Field)]) -> Result<&Op, NoOp> {
        let wave = format!("b{}", self.wave);
        let name = match name.contains(".mask") {
            true => name.replace("mask", &wave),
            false => name.to_owned(),
        };
        let mnemonic = name.replace('.', "_");
        let places = self
            .index
            .get(name.as_str())
            .or_else(|| self.index.get(mnemonic.as_str()));
        let Some(places) = places else {
            return Err(NoOp::Name(self.nearest(&mnemonic)));
        };
        let named = places.iter().map(|&i| &self.ops[i]);
        let fits = named.clone().filter(|o| o.slots.len() == arity);
        fits.max_by_key(|o| self.required(o, fields))
            .ok_or_else(|| NoOp::Count(named.map(|o| o.slots.len()).collect()))
    }

    /// How many of the fields an op must have are given; none if one is not.
    fn required(&self, op: &Op, fields: &[(String, Field)]) -> Option<usize> {
        let class = &self.classes[op.encodings.last()?.class];
        let mut must = class.fields.iter().filter(|f| f.required);
        let given = |f: &BitField| {
            let (_, value) = fields.iter().find(|(name, _)| name == f.name)?;
            self.code(f, value)
        };
        must.try_fold(0, |n, f| given(f).map(|_| n + 1))
    }

    /// The name of `ops` that is the fewest edits from `name`.
    fn nearest(&self, name: &str) -> &'static str {
        let far = |other: &str| {
            let mut row: Vec<usize> = (0..=other.len()).collect();
            for (i, a) in name.bytes().enumerate() {
                let mut diagonal = std::mem::replace(&mut row[0], i + 1);
                for (j, b) in other.bytes().enumerate() {
                    let new = (diagonal + usize::from(a != b))
                        .min(row[j] + 1)
                        .min(row[j + 1] + 1);
                    diagonal = std::mem::replace(&mut row[j + 1], new);
                }
            }
            row[other.len()]
        };
        let nearest = self.ops.iter().min_by_key(|o| far(o.name));
        nearest.expect("a target has ops").name
    }

    /// The bits `value` is in a field; none where it does not hold it.
    pub fn code(&self, f: &BitField, value: &Field) -> Option<u64> {
        let width = f.width();
        let v = match (f.holds, value) {
            (Holds::List, Field::Bits(list)) => {
                let fits =
                    |(b, at): (&u8, &(Option<u32>, u32))| *b == 0 || *b == 1 && at.0.is_some();
                let ok = list.len() <= f.bits.len() && list.iter().zip(&f.bits).all(fits);
                let bits = list.iter().rev().fold(0, |v, b| v << 1 | u64::from(*b));
                return ok.then_some(bits);
            }
            (Holds::Name(e), Field::Int(v)) => {
                return self.enums[e].iter().map(|n| n.1).find(|c| *c as i64 == *v);
            }
            (Holds::Name(e), Field::Name(name)) => {
                // quad_perm:[a,b,c,d], a lane of four each.
                let (name, lanes) = name.split_once(":[").unwrap_or((name, ""));
                let code = self.enums[e].iter().find(|n| n.0 == name)?.1;
                let lanes = lanes.split([',', ']']).filter(|l| !l.is_empty());
                let lanes = lanes.map(|l| l.trim().parse::<u64>().ok().filter(|l| *l < 4));
                return lanes
                    .rev()
                    .try_fold(0, |v, l| Some(v << 2 | l?))
                    .map(|v: u64| v | code);
            }
            (_, Field::Int(v)) => *v,
            _ => return None,
        };
        let (lo, hi) = f.range();
        (lo..=hi)
            .contains(&v)
            .then_some(v as u64 & ((1 << width) - 1))
    }

    /// The named register `name`.
    pub fn register(&self, name: &str) -> Option<(Cell, u32)> {
        let r = self.named.iter().find(|r| r.0 == name)?;
        Some((r.1, r.2))
    }
}

/// The target `name`, read on first use.
pub fn target(name: &str) -> Option<&'static Target> {
    static TARGETS: [(&str, &str, OnceLock<Target>); 3] = [
        (
            "gfx1201",
            include_str!("../../tables/gfx1201.txt"),
            OnceLock::new(),
        ),
        (
            "gfx942",
            include_str!("../../tables/gfx942.txt"),
            OnceLock::new(),
        ),
        (
            "gfx950",
            include_str!("../../tables/gfx950.txt"),
            OnceLock::new(),
        ),
    ];
    let (_, text, cell) = TARGETS.iter().find(|t| t.0 == name)?;
    Some(cell.get_or_init(|| read(text)))
}

type Words = std::str::SplitWhitespace<'static>;

/// Reads a table. It is part of the compiler: a mistake in it panics.
fn read(text: &'static str) -> Target {
    let mut lines = text.lines().map(str::split_whitespace);
    let mut head = lines.next().expect("a target line").skip(1);
    let name = head.next().expect("a name");
    let facts: HashMap<_, _> = head.map(pair).collect();
    let fact = |k: &str| number(facts[k]) as u32;
    let mut t = Target {
        name,
        wave: fact("wave"),
        files: [256, fact("sgprs"), fact("agprs")],
        vector_align: fact("align"),
        m0: fact("m0"),
        lds_max: fact("lds"),
        counters: Vec::new(),
        chip: Chip {
            cus: fact("cus"),
            simds: fact("simds"),
            lds: fact("chip_lds"),
            vgprs_per_lane: fact("vgprs_per_lane"),
            wave_slots: fact("wave_slots"),
            vgpr_granule: fact("granule"),
            unified: fact("unified") == 1,
        },
        hazards: match facts["hazards"] {
            "rdna4" => Hazards::Rdna4,
            "cdna3" => Hazards::Cdna3,
            _ => Hazards::Cdna4,
        },
        named: Vec::new(),
        hwregs: Vec::new(),
        enums: Vec::new(),
        object: Object {
            e_flags: fact("e_flags"),
            preload: fact("preload"),
            vcc_sgprs: fact("vcc_sgprs"),
            code_end: (fact("code_end"), fact("code_line"), fact("code_lines")),
            descriptor: Vec::new(),
            metadata: Vec::new(),
        },
        ops: Vec::new(),
        classes: Vec::new(),
        index: HashMap::new(),
    };
    let mut enums = Vec::new();
    let mut classes = HashMap::new();
    for mut w in lines {
        let mut word = || w.next().expect("a word");
        match word() {
            "counter" => t.counters.push(Counter {
                name: word(),
                wait: word(),
                field: Some(word()).filter(|f| *f != "-"),
                max: number(word()) as u32,
            }),
            "reg" => t
                .named
                .push((word(), number(word()) as u32, number(word()) as u32)),
            "hwreg" => t.hwregs.push((word(), number(word()) as u32)),
            "enum" => {
                enums.push(word());
                t.enums
                    .push(w.map(pair).map(|(k, v)| (k, number(v) as u64)).collect());
            }
            "desc" => t.object.descriptor = w.map(directive).collect(),
            "meta" => t.object.metadata = w.map(pair).collect(),
            "class" => {
                let name = word();
                classes.insert(name, t.classes.len());
                t.classes.push(class(name, w, &enums));
            }
            "op" => {
                let op = op(w, &t, &classes);
                add(&mut t, op);
            }
            other => panic!("a table line `{other}`"),
        }
    }
    t
}

fn pair(kv: &'static str) -> (&'static str, &'static str) {
    kv.split_once('=').expect("k=v")
}

fn number(s: &str) -> u128 {
    let n = match s.strip_prefix("0x") {
        Some(hex) => u128::from_str_radix(hex, 16),
        None => s.parse(),
    };
    n.unwrap_or_else(|_| panic!("a number, not `{s}`"))
}

/// `position+width`.
fn span(s: &str) -> (u32, u32) {
    let (at, width) = s.split_once('+').expect("lo+width");
    (number(at) as u32, number(width) as u32)
}

/// `name=value[@lo+width[/block[+added]]]`.
fn directive(kv: &'static str) -> Directive {
    let (name, rest) = pair(kv);
    let (value, place) = rest.split_once('@').unwrap_or((rest, ""));
    let (at, blocks) = place.split_once('/').unwrap_or((place, ""));
    let blocks = (!blocks.is_empty()).then(|| match blocks.contains('+') {
        true => span(blocks),
        false => (number(blocks) as u32, 0),
    });
    Directive {
        name,
        value,
        at: (!at.is_empty()).then(|| span(at)),
        blocks,
    }
}

fn class(name: &'static str, mut words: Words, enums: &[&str]) -> Class {
    let mut c = Class {
        name,
        bytes: number(words.next().expect("bytes")) as usize,
        base: number(words.next().expect("a base")),
        op: 0,
        literal: false,
        bus: None,
        half: false,
        fields: Vec::new(),
    };
    for w in words {
        match w {
            "literal=1" => c.literal = true,
            "half=1" => c.half = true,
            _ if w.starts_with("op=") => c.op = number(&w[3..]) as u32,
            _ if w.starts_with("bus=") => c.bus = Some(number(&w[4..]) as usize),
            _ => c.fields.push(field(w, enums)),
        }
    }
    c
}

fn field(word: &'static str, enums: &[&str]) -> BitField {
    let mut parts = word.split(':');
    let mut part = || parts.next().expect("name:kind:bits");
    let name = part();
    let holds = match part() {
        "v" => Holds::Vector,
        "s" => Holds::Scalar,
        "x" => Holds::Source,
        "u" => Holds::Unsigned,
        "i" => Holds::Signed,
        "w" => Holds::Either,
        "flag" => Holds::Flag,
        "on" => Holds::On,
        "hex" => Holds::Hex,
        "count" => Holds::Count,
        "list" => Holds::List,
        kind => {
            let of = enums.iter().position(|e| kind.strip_prefix('=') == Some(e));
            Holds::Name(of.expect("an enum of the table"))
        }
    };
    let bits = part().split(',').map(|b| match b {
        "x" => (None, 1),
        b => (Some(span(b).0), span(b).1),
    });
    let mut f = BitField {
        name: name.trim_end_matches('!'),
        holds,
        bits: bits.collect(),
        required: name.ends_with('!'),
        unit: 1,
        neg: None,
        abs: None,
        agpr: None,
        given: None,
    };
    for extra in parts {
        let n = number(&extra[1..]) as u32;
        match extra.as_bytes()[0] {
            b'/' => f.unit = n,
            b'-' => f.neg = Some(n),
            b'|' => f.abs = Some(n),
            b'^' => f.agpr = Some(n),
            _ => f.given = Some(n),
        }
    }
    f
}

fn slot(word: &'static str) -> Slot {
    let mut parts = word.split(':');
    let mut part = || parts.next().expect("role:bits:takes");
    let role = match part() {
        "r" => Role::R,
        "w" => Role::W,
        _ => Role::RW,
    };
    let size = part();
    let (bits, by) = size[1..].split_once('@').unwrap_or((&size[1..], ""));
    let bits: Vec<u32> = bits.split('/').map(|b| number(b) as u32).collect();
    let takes = part();
    let has = |c| takes.contains(c);
    Slot {
        role,
        bits: *bits.iter().max().expect("bits"),
        by: (!by.is_empty()).then(|| (by.split('+').collect(), bits)),
        takes: Takes {
            v: has('v'),
            s: has('s'),
            a: has('a'),
            m0: has('0'),
            off: has('o'),
            inline: has('c'),
            literal: has('k'),
            neg: has('n'),
            abs: has('m'),
            label: has('l'),
            imm: has('i') || has('h'),
            hwreg: has('h'),
        },
        num: match size.as_bytes()[0] {
            b'f' => Num::Float,
            b's' => Num::Signed,
            b'p' => Num::Packed,
            _ => Num::Int,
        },
    }
}

fn op(mut words: Words, t: &Target, classes: &HashMap<&str, usize>) -> Op {
    let name = words.next().expect("a name");
    let canon = match words.next().expect("a dotted name") {
        "-" => name.replace('_', ".").leak(),
        canon => canon,
    };
    let mut tags = words.next().expect("a unit").split(',');
    let unit = match tags.next().expect("a unit") {
        "salu" => Unit::Salu,
        "valu" => Unit::Valu,
        "matrix" => Unit::Matrix,
        "smem" => Unit::Smem,
        "vmem" => Unit::Vmem,
        _ => Unit::Ds,
    };
    let bit = |tag| Flag::NAMED.iter().find(|f| f.0 == tag).expect("a flag").1 as u32;
    let slots = words.by_ref().take_while(|w| *w != "|").map(slot).collect();
    let encodings = words.by_ref().take_while(|w| *w != "|").map(|w| {
        let mut parts = w.split(':');
        let mut part = || parts.next().expect("class:opcode:places");
        let class = classes[part()];
        let at = |p| {
            let mut fields = t.classes[class].fields.iter();
            fields
                .position(|f| f.name == p)
                .expect("a field of the class")
        };
        Encoding {
            class,
            opcode: number(part()),
            places: (part().split(',').filter(|p| !p.is_empty()))
                .map(|p| {
                    if p == "=vcc" {
                        Place::Vcc
                    } else {
                        Place::Field(at(p))
                    }
                })
                .collect(),
        }
    });
    let mut op = Op {
        name,
        canon,
        unit,
        flags: tags.fold(0, |all, tag| all | 1 << bit(tag)),
        counter: None,
        slots,
        reads: Vec::new(),
        writes: Vec::new(),
        bytes: 0,
        passes: 0,
        encodings: encodings.collect(),
    };
    for (key, value) in words.map(pair) {
        let cells = || value.split(',').map(span).map(|(c, n)| c..c + n).collect();
        match key {
            "counter" => op.counter = t.counters.iter().position(|c| c.name == value),
            "bytes" => op.bytes = number(value) as u32,
            "passes" => op.passes = number(value) as u32,
            "reads" => op.reads = cells(),
            _ => op.writes = cells(),
        }
    }
    op
}

/// Adds an op; one with a short and a long form also as `_e32` and `_e64`,
/// with only that one.
fn add(t: &mut Target, op: Op) {
    let mut put = |op: Op, dotted: &'static str| {
        for name in [op.name, dotted] {
            let places = t.index.entry(name).or_default();
            if places.last() != Some(&t.ops.len()) {
                places.push(t.ops.len());
            }
        }
        t.ops.push(op);
    };
    if op.unit == Unit::Valu && op.encodings.len() > 1 {
        for (suffix, encoding) in ["e32", "e64"].iter().zip(&op.encodings) {
            let form = Op {
                name: format!("{}_{suffix}", op.name).leak(),
                encodings: vec![encoding.clone()],
                ..op.clone()
            };
            put(form, format!("{}.{suffix}", op.canon).leak());
        }
    }
    let dotted = op.canon;
    put(op, dotted);
}

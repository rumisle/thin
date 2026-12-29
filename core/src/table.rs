//! A target's facts: its instructions, encodings, registers, counters and
//! chip.
//!
//! The facts are `tables/targets.rs`, written by hand, and one file per target
//! that `tools/tables.py` writes: a line an op, made by the small functions
//! at the end. No code of the compiler asks an instruction's name: what a
//! pass must know about an op is a column.

use std::ops::Range;

use crate::ir::{Cell, Field};

#[path = "../../tables/targets.rs"]
#[rustfmt::skip]
mod targets;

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

/// What passes ask of an op.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Flag {
    /// Goes to its label operand.
    Branch,
    /// Never falls through.
    Always,
    /// Ends the wave.
    End,
    /// Waits for the workgroup.
    Barrier,
    /// Waits on counters.
    Wait,
    /// Does nothing but take time.
    Nop,
    /// Reads memory.
    Load,
    /// Writes memory.
    Store,
    /// Reads and writes memory at once.
    Atomic,
    /// An atomic on floats, in global memory.
    FloatAtomic,
    /// An atomic whose order among its like does not matter.
    Commutes,
    /// Reads or writes the workgroup's LDS (not the lane permutes).
    Lds,
    /// Counts the offsets of its two places in 64 elements.
    Stride64,
    /// A flat, global or scratch op.
    Flat,
    /// Lands in no order: only a count of 0 waits for it.
    Unordered,
    /// Reads lanes besides the active ones.
    CrossLane,
    /// Writes part of each destination dword, or some lanes: the rest stays.
    Partial,
    /// Writes EXEC as a lane mask by its name (`v_cmpx`, `saveexec`).
    WritesExec,
    /// A transcendental.
    Trans,
    /// Sets SCC to a comparison.
    SccCompare,
    /// Sets SCC to a carry.
    SccCarry,
    /// Reads SCC as a carry.
    SccCarryIn,
    /// Compares into EXEC.
    Cmpx,
    /// A lane permute the VALU hazards single out.
    Permlane,
    /// Moves one lane from or to a scalar.
    Lane,
    /// A dot product.
    Dot,
    /// A double-precision MFMA or fused multiply-add.
    Double,
    /// A DPP form.
    Dpp,
    /// An MFMA of f32 inputs.
    Sgemm,
    /// An MFMA that takes half its passes when both inputs are 6 bits or
    /// fewer: `cbsz` and `blgp` 2 or more.
    HalvesPasses,
    /// Writes half a dword whatever its fields say.
    Half,
    /// Reads or writes a hardware register.
    HwReg,
    /// A `v_div_fmas`.
    DivFmas,
}

/// The greatest a dword holds.
pub const TOP: i64 = u32::MAX as i64;

/// How an op makes its first destination's dword from `a`, `b` and `c`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Calc {
    /// `a`.
    Copy,
    /// `a` of the wave's first lane that is on.
    First,
    /// `a` or `b`.
    Pick,
    /// `a + b + c`.
    Add,
    /// `a - b`.
    Sub,
    /// `(a << b) + c`.
    ShlAdd,
    /// `(a + b) << c`.
    AddShl,
    /// `a * b + c`.
    Mul,
    /// `a * b + c`, of the low 24 bits of `a` and `b`.
    Mul24,
    /// `a >> b`.
    Shr,
    /// `a & b | c`.
    AndOr,
    /// `(a << b) | c`.
    ShlOr,
    /// `a | b | c`.
    Or,
    /// `a ^ b`.
    Xor,
    /// The least of `a` and `b`.
    Min,
    /// The greatest of `a` and `b`.
    Max,
    /// `c` bits of `a` from bit `b`.
    Bits,
    /// The same, both numbers in `b`.
    PackedBits,
    /// A mask of lanes that are on in all the masks it reads.
    Masks,
    /// A mask of the lanes where `a < b`, both at most this, or either above it.
    Less(i64),
    /// The same for `a <= b`.
    LessEqual(i64),
    /// The same for `a == b`.
    Equal(i64),
}

/// Where a calculation takes a number from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    /// An operand, by its place.
    At(usize),
    /// Itself.
    Just(i64),
}

/// An instruction the target has: one spelling with one operand count.
#[derive(Debug)]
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
    pub slots: &'static [Slot],
    /// The registers it reads unwritten in its operands.
    pub reads: &'static [Range<Cell>],
    /// The registers it writes unwritten in its operands.
    pub writes: &'static [Range<Cell>],
    /// The bytes of memory an access moves per lane, by a scalar load in all.
    pub bytes: u32,
    /// The matrix pipeline's passes, 0 where none are counted.
    pub passes: u32,
    /// What it makes of its operands, if the ranges follow it.
    pub calc: Option<(Calc, [Source; 3])>,
    /// The ways it is encoded, the shortest first: a class and an opcode.
    pub encodings: &'static [(&'static Class, u32)],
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

/// An explicit operand of an op.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    /// How it is used.
    pub role: Role,
    /// Its bits, the most it has if they vary.
    pub bits: u32,
    /// What its bits depend on.
    pub by: By,
    /// What it takes.
    pub takes: Takes,
    /// How a constant is read there.
    pub num: Num,
}

/// What an operand's bits depend on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    /// Nothing.
    Nothing,
    /// The values of these fields, the first highest: the bits for each.
    Fields(&'static [&'static str], &'static [u32]),
    /// An address of 64 bits, or 32 where this operand is given.
    Base(usize),
}

/// What an operand slot takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Takes {
    /// `v`: a VGPR.
    pub v: bool,
    /// `s`: an SGPR or a named scalar.
    pub s: bool,
    /// `a`: an AGPR.
    pub a: bool,
    /// `0`: M0; beside SGPRs, it does not count on the constant bus.
    pub m0: bool,
    /// `o`: nothing, written `off`.
    pub off: bool,
    /// `c`: an inline constant.
    pub inline: bool,
    /// `k`: a 32-bit literal.
    pub literal: bool,
    /// `n`: negation.
    pub neg: bool,
    /// `m`: absolute value (magnitude).
    pub abs: bool,
    /// `l`: a label.
    pub label: bool,
    /// `i`: an immediate of its own field.
    pub imm: bool,
    /// `h`: a hardware register's bits, packed as `hwreg(..)` is.
    pub hwreg: bool,
}

/// How a slot reads a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Num {
    /// `f`: as a float of the slot's bits.
    Float,
    /// `i`: as plain bits; a 64-bit one zero-extends a literal.
    Int,
    /// `s`: as a signed integer; a 64-bit one sign-extends a literal.
    SignExtended,
    /// `p`: as a vector of small numbers; an inline float is no 32-bit pattern.
    Packed,
}

/// An encoding class: an instruction's fixed bits and where the rest goes.
#[derive(Debug)]
pub struct Class {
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
    /// Where each operand goes.
    pub operands: &'static [BitField],
    /// Its other fields, given by name.
    pub modifiers: &'static [BitField],
}

/// A field of a class.
#[derive(Clone, Copy, Debug)]
pub struct BitField {
    /// Its name; empty for an operand's.
    pub name: &'static str,
    /// What it holds.
    pub holds: Holds,
    /// Its bits from the lowest up: position and width, at [`ZERO`] for a bit
    /// that must be 0.
    pub bits: [(u8, u8); 4],
    /// Whether it must be given.
    pub required: bool,
    /// The number is stored divided by this.
    pub unit: u32,
    /// The bit that negates the operand.
    pub neg: Option<u8>,
    /// The bit that takes its absolute value.
    pub abs: Option<u8>,
    /// The bit that says it is an AGPR.
    pub agpr: Option<u8>,
    /// The bit that says there is a register.
    pub given: Option<u8>,
}

/// No bit: what goes here must be 0.
pub const ZERO: u8 = u8::MAX;

/// What a field holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holds {
    /// Nothing: the encoding means VCC.
    Vcc,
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
    /// One of these names.
    Name(&'static [(&'static str, u64)]),
    /// One of these, written without the field's name: `row_shl:3` is the
    /// code of `row_shl` plus 3, from the least to the greatest number given.
    Control(&'static [(&'static str, u64, u64, u64)]),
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

/// How a target reads code ahead.
#[derive(Clone, Copy, Debug)]
pub struct Prefetch {
    /// The instruction that turns it on.
    pub enable: (&'static str, [i64; 2]),
    /// The one that prefetches: how far from its end, a register to add, and the lines less one.
    pub op: &'static str,
    /// Bytes a line.
    pub line: usize,
    /// The most lines at once.
    pub lines: usize,
    /// It must not read this close to the code's end, or as close to itself.
    pub margin: usize,
}

/// What a workgroup processor has.
#[derive(Clone, Copy, Debug)]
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

/// A number the kernel descriptor or the metadata holds.
#[derive(Clone, Copy, Debug)]
pub enum Fact {
    /// This one, in every kernel.
    Is(u32),
    /// LDS bytes.
    Lds,
    /// The argument block's bytes.
    Kernarg,
    /// Argument dwords loaded into SGPRs.
    Preload,
    /// The SGPRs filled at entry.
    UserSgprs,
    /// Whether it reads the workgroup id's y.
    IdY,
    /// Lanes a workgroup.
    Wgsize,
    /// Vector registers, AGPRs included.
    Vectors,
    /// AGPRs.
    Agprs,
    /// Where the AGPRs start among the vector registers.
    AgprsFrom,
    /// SGPRs, and this many more for VCC and its like.
    Sgprs(u32),
    /// The code's lines, up to 255.
    CodeLines,
}

/// A value of the kernel descriptor.
#[derive(Clone, Copy, Debug)]
pub struct Directive {
    /// Its name after `.amdhsa_`; empty for one the assembler works out.
    pub name: &'static str,
    /// The value.
    pub value: Fact,
    /// Its first bit and its width, 0 for a value the descriptor lacks.
    pub at: (u32, u32),
    /// Above 1, it is stored as blocks of this many, less one.
    pub block: u32,
}

/// A value of the metadata.
#[derive(Clone, Copy, Debug)]
pub enum Datum {
    /// A number.
    Fact(Fact),
    /// A flag.
    Bool(bool),
    /// A text; `{}` stands for the kernel's symbol.
    Text(&'static str),
    /// A version.
    Pair(u32, u32),
}

/// How a target's code objects are.
#[derive(Clone, Copy, Debug)]
pub struct Object {
    /// The ELF header's flags.
    pub e_flags: u32,
    /// The most argument dwords the hardware loads into SGPRs.
    pub preload: u32,
    /// What follows the code: a word, the bytes of a line of it, its lines.
    pub code_end: (u32, usize, usize),
    /// The kernel descriptor's values.
    pub descriptor: &'static [Directive],
    /// The kernel's metadata, by key.
    pub metadata: &'static [(&'static str, Datum)],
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
    pub counters: &'static [Counter],
    /// What a wait may call its counters: a name, and those it means by index.
    pub groups: &'static [(&'static str, &'static [usize])],
    /// The registers a workgroup's id is in at entry, x first; empty where the SGPRs after the
    /// arguments hold it.
    pub wgids: &'static [&'static str],
    /// The instructions that wait for the workgroup.
    pub barrier: &'static [(&'static str, &'static [i64])],
    /// Its instruction prefetch.
    pub prefetch: Option<Prefetch>,
    /// Its chip.
    pub chip: Chip,
    /// Its hazard rules.
    pub hazards: Hazards,
    /// Its named registers: name, first cell and dwords.
    pub named: &'static [(&'static str, Cell, u32)],
    /// Its hardware registers and their numbers.
    pub hwregs: &'static [(&'static str, u32)],
    /// Its code objects.
    pub object: Object,
    /// Its instructions, by name.
    pub ops: &'static [Op],
    /// The dotted names that are no mnemonic with dots, by name, and their
    /// mnemonics.
    pub dotted: &'static [(&'static str, &'static str)],
}

/// Every target.
pub static TARGETS: [&Target; 3] = [&targets::GFX1201, &targets::GFX942, &targets::GFX950];

/// The target `name`.
pub fn target(name: &str) -> Option<&'static Target> {
    TARGETS.into_iter().find(|t| t.name == name)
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
    pub fn op(
        &self,
        name: &str,
        arity: usize,
        fields: &[(String, Field)],
    ) -> Result<&'static Op, NoOp> {
        let name = name.replace(".mask", if self.wave == 32 { ".b32" } else { ".b64" });
        let known = self.dotted.binary_search_by_key(&name.as_str(), |d| d.0);
        let mnemonic = known.map_or_else(|_| name.replace('.', "_"), |k| self.dotted[k].1.into());
        let from = self.ops.partition_point(|o| o.name < mnemonic.as_str());
        let named = || self.ops[from..].iter().take_while(|o| o.name == mnemonic);
        if named().next().is_none() {
            return Err(NoOp::Name(self.nearest(&mnemonic)));
        }
        // How many of the fields it must have are given; none if one is not.
        let fits = |o: &&Op| {
            let given = |f: &BitField| {
                fields
                    .iter()
                    .any(|(n, v)| n == f.name && f.code(v).is_some())
            };
            let must = o
                .encodings
                .last()?
                .0
                .modifiers
                .iter()
                .filter(|f| f.required);
            must.map(|f| given(f).then_some(1)).sum::<Option<u32>>()
        };
        let best = named().filter(|o| o.slots.len() == arity).max_by_key(fits);
        best.ok_or_else(|| NoOp::Count(named().map(|o| o.slots.len()).collect()))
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

    /// The counters a wait calls `name`, by index.
    pub fn counters(&self, name: &str) -> Option<&'static [usize]> {
        Some(self.groups.iter().find(|g| g.0 == name)?.1)
    }

    /// The named register `name`.
    pub fn register(&self, name: &str) -> Option<(Cell, u32)> {
        let r = self.named.iter().find(|r| r.0 == name)?;
        Some((r.1, r.2))
    }
}

impl Op {
    /// Whether it has `flag`.
    pub fn is(&self, flag: Flag) -> bool {
        self.flags >> flag as u32 & 1 == 1
    }
}

impl Role {
    /// Whether it includes `other`.
    pub fn has(self, other: Role) -> bool {
        self == Role::RW || self == other
    }
}

impl BitField {
    /// Its bits in all.
    pub fn width(&self) -> u32 {
        self.bits.iter().map(|b| u32::from(b.1)).sum()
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
        for (at, width) in self.bits {
            let mask = (1 << width) - 1;
            if at != ZERO {
                *word = *word & !(mask << at) | (v & mask) << at;
            }
            v >>= width;
        }
    }

    /// The bits of `value` here; none where the field does not hold it.
    pub fn code(&self, value: &Field) -> Option<u64> {
        match (self.holds, value) {
            (Holds::List, Field::Bits(list)) => {
                let takes = |k: usize| self.bits.get(k).is_some_and(|b| b.1 == 1 && b.0 != ZERO);
                let ok = list
                    .iter()
                    .enumerate()
                    .all(|(k, b)| *b == 0 || *b == 1 && takes(k));
                ok.then(|| list.iter().rev().fold(0, |v, b| v << 1 | u64::from(*b)))
            }
            (Holds::Name(names), Field::Name(name)) => Some(names.iter().find(|n| n.0 == name)?.1),
            (Holds::Control(all), Field::Name(text)) => {
                if let Some(c) = all.iter().find(|c| c.0 == text) {
                    return (c.3 == 0).then_some(c.1);
                }
                let (name, n) = text.split_once(':')?;
                let (_, code, least, most) = all.iter().find(|c| c.0 == name)?;
                if let Some(lanes) = n.strip_prefix('[') {
                    // quad_perm:[a,b,c,d], a lane of four each.
                    let lanes = lanes
                        .strip_suffix(']')?
                        .split(',')
                        .map(|l| l.trim().parse().ok());
                    let lanes = lanes.collect::<Option<Vec<u64>>>()?;
                    let ok = lanes.len() == 4 && *most == 4 && lanes.iter().all(|l| l < most);
                    return ok.then(|| lanes.iter().rev().fold(0, |v, l| v << 2 | l));
                }
                let n = n.parse().ok()?;
                (*least..=*most).contains(&n).then_some(code + n)
            }
            (Holds::List | Holds::Name(_) | Holds::Control(_), _) => None,
            (_, Field::Int(v)) => {
                let (lo, hi) = self.range();
                (lo..=hi)
                    .contains(v)
                    .then_some(*v as u64 & ((1 << self.width()) - 1))
            }
            _ => None,
        }
    }
}

// What a line of a table is made of.

const fn op(
    name: &'static str,
    canon: &'static str,
    unit: Unit,
    flags: &[Flag],
    slots: &'static [Slot],
    encodings: &'static [(&'static Class, u32)],
) -> Op {
    let (mut all, mut i) = (0, 0);
    while i < flags.len() {
        all |= 1 << flags[i] as u32;
        i += 1;
    }
    Op {
        name,
        canon,
        unit,
        flags: all,
        counter: None,
        slots,
        reads: &[],
        writes: &[],
        bytes: 0,
        passes: 0,
        calc: None,
        encodings,
    }
}

impl Op {
    const fn moves(self, bytes: u32, counter: usize) -> Op {
        Op {
            bytes,
            counter: Some(counter),
            ..self
        }
    }

    const fn passes(self, passes: u32) -> Op {
        Op { passes, ..self }
    }

    const fn calc(self, calc: Calc, from: [Source; 3]) -> Op {
        Op {
            calc: Some((calc, from)),
            ..self
        }
    }

    const fn reads(self, reads: &'static [Range<Cell>]) -> Op {
        Op { reads, ..self }
    }

    const fn writes(self, writes: &'static [Range<Cell>]) -> Op {
        Op { writes, ..self }
    }
}

const fn r(num: Num, bits: u32, takes: &str) -> Slot {
    slot(Role::R, num, bits, takes)
}

const fn w(num: Num, bits: u32, takes: &str) -> Slot {
    slot(Role::W, num, bits, takes)
}

const fn rw(num: Num, bits: u32, takes: &str) -> Slot {
    slot(Role::RW, num, bits, takes)
}

const fn slot(role: Role, num: Num, bits: u32, takes: &str) -> Slot {
    Slot {
        role,
        bits,
        by: By::Nothing,
        takes: Takes::of(takes.as_bytes()),
        num,
    }
}

impl Slot {
    const fn by(self, by: By) -> Slot {
        Slot { by, ..self }
    }
}

impl Takes {
    /// By their letters.
    const fn of(letters: &[u8]) -> Takes {
        const fn has(letters: &[u8], c: u8) -> bool {
            let mut i = 0;
            while i < letters.len() {
                if letters[i] == c {
                    return true;
                }
                i += 1;
            }
            false
        }
        Takes {
            v: has(letters, b'v'),
            s: has(letters, b's'),
            a: has(letters, b'a'),
            m0: has(letters, b'0'),
            off: has(letters, b'o'),
            inline: has(letters, b'c'),
            literal: has(letters, b'k'),
            neg: has(letters, b'n'),
            abs: has(letters, b'm'),
            label: has(letters, b'l'),
            imm: has(letters, b'i') || has(letters, b'h'),
            hwreg: has(letters, b'h'),
        }
    }
}

/// `bus` and `op` as in [`Class`], 0 for no limit.
const fn class(
    bytes: usize,
    base: u128,
    op: u32,
    bus: usize,
    operands: &'static [BitField],
    modifiers: &'static [BitField],
) -> Class {
    let bus = if bus == 0 { None } else { Some(bus) };
    Class {
        bytes,
        base,
        op,
        literal: false,
        bus,
        half: false,
        operands,
        modifiers,
    }
}

impl Class {
    const fn literal(self) -> Class {
        Class {
            literal: true,
            ..self
        }
    }

    const fn half(self) -> Class {
        Class { half: true, ..self }
    }
}

/// A field in one piece.
const fn bits(name: &'static str, holds: Holds, lo: u8, width: u8) -> BitField {
    pieces(name, holds, &[(lo, width)])
}

const fn pieces(name: &'static str, holds: Holds, at: &[(u8, u8)]) -> BitField {
    let (mut bits, mut i) = ([(0, 0); 4], 0);
    while i < at.len() {
        bits[i] = at[i];
        i += 1;
    }
    BitField {
        name,
        holds,
        bits,
        required: false,
        unit: 1,
        neg: None,
        abs: None,
        agpr: None,
        given: None,
    }
}

/// An operand's field.
const fn at(holds: Holds, lo: u8, width: u8) -> BitField {
    bits("", holds, lo, width)
}

/// The operand is VCC, and goes nowhere.
const VCC: BitField = pieces("", Holds::Vcc, &[]);

impl BitField {
    const fn must(self) -> BitField {
        BitField {
            required: true,
            ..self
        }
    }

    const fn unit(self, unit: u32) -> BitField {
        BitField { unit, ..self }
    }

    const fn neg(self, bit: u8) -> BitField {
        BitField {
            neg: Some(bit),
            ..self
        }
    }

    const fn abs(self, bit: u8) -> BitField {
        BitField {
            abs: Some(bit),
            ..self
        }
    }

    const fn agpr(self, bit: u8) -> BitField {
        BitField {
            agpr: Some(bit),
            ..self
        }
    }

    const fn given(self, bit: u8) -> BitField {
        BitField {
            given: Some(bit),
            ..self
        }
    }
}

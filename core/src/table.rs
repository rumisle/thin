//! A target's facts: its instructions, encodings, registers, counters and
//! chip.
//!
//! The facts are `tables/targets.rs`, written by hand, and one file per target
//! that `tools/tables.py` writes: a line an op, made by the small functions
//! at the end. No code of the compiler asks an instruction's name: what a
//! pass must know about an op is a column.

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::LazyLock;

use crate::ir::{Arg, Cell, Field, File, Inst};
use crate::object::{Directive, Meta};
pub use ops::FieldName;
use ops::{Buffers, CDNA_BUFFERS, RDNA4_BUFFERS};

#[path = "../../tables/targets.rs"]
#[rustfmt::skip]
mod targets;
pub use targets::{
    lds_load_apart, APERTURES, HIDDEN, LANE_IDS, LDS_LOAD_FROM, NO_ECC, PACKET, PRIVATE_BASE,
    SHARED_BASE, USER,
};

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
    /// Only code from elsewhere has it: the DSL offers none, and the compiler takes none.
    Foreign,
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
    /// Says how many of the instructions after it are one clause.
    Clause,
    /// May stand in any clause, but not first.
    AnyClause,
    /// May stand in none, though others of its unit may.
    NoClause,
    /// Reads memory.
    Load,
    /// Writes memory.
    Store,
    /// Reads and writes memory at once.
    Atomic,
    /// An atomic on floats, in global memory.
    FloatAtomic,
    /// A scalar access by a buffer's descriptor.
    ByDescriptor,
    /// Reads or writes the workgroup's LDS (not the lane permutes).
    Lds,
    /// Counts the offsets of its two places in 64 elements.
    Stride64,
    /// A flat, global or scratch op.
    Flat,
    /// Lands in no order: only a count of 0 waits for it.
    Unordered,
    /// From here on, numbers are added to those of the vector registers instructions name.
    Indexes,
    /// Has vector instructions passed over.
    Skips,
    /// Reads lanes besides the active ones.
    CrossLane,
    /// Writes part of each destination dword, or some lanes: the rest stays.
    Partial,
    /// Writes EXEC as a lane mask by its name (`v_cmpx`, `saveexec`).
    WritesExec,
    /// A transcendental.
    Trans,
    /// A transcendental of scalars.
    ScalarTrans,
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
    /// One that has its second source from other lanes, not its first.
    SecondMoves,
    /// One that takes M0 where SCC is given as a mask of lanes.
    MaskOfM0,
    /// An MFMA of f32 inputs.
    Sgemm,
    /// An MFMA that takes half its passes when both inputs are 6 bits or
    /// fewer: `cbsz` and `blgp` 2 or more.
    HalvesPasses,
    /// Writes half a dword whatever its fields say.
    Half,
    /// Reads or writes a hardware register.
    HwReg,
    /// Branches where the bit or mask it reads is 0.
    IfZero,
    /// Gives each wave a number of its own.
    PerWave,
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
    /// A mask of the lanes, or SCC, where `a < b`, both at most this, or either above it.
    Less(i64),
    /// The same for `a <= b`.
    LessEqual(i64),
    /// The same for `a == b`.
    Equal(i64),
    /// The same for `a != b`.
    Unequal(i64),
}

/// Where a calculation takes a number from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    /// An operand, by its place.
    At(usize),
    /// Itself.
    Just(i64),
}

/// What an op is called. It is printed and compared with another's: what a pass must know of an op
/// is a flag or a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Name(&'static str);

impl Name {
    /// Its text, to look something up by.
    pub fn key(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.pad(self.0)
    }
}

/// An instruction the target has: one spelling with one operand count.
#[derive(Debug)]
pub struct Op {
    /// Its mnemonic.
    pub name: Name,
    /// Its name across targets: mnemonics that do the same share it, dotted
    /// (`v.add.u32`).
    pub canon: Name,
    /// The instruction it encodes: `v_add_f32` for its `_e64`, `_dpp`, `_sdwa` and `v_dual_` forms.
    pub base: Name,
    /// Its unit.
    pub unit: Unit,
    /// What passes ask of it.
    pub flags: &'static [Flag],
    /// The counter it counts on, by index in [`Target::counters`].
    pub counter: Option<usize>,
    /// The counter a flat op counts on as well, as it may reach the LDS.
    pub also: Option<usize>,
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
    /// What it takes, a [`Take`] a letter.
    pub takes: &'static str,
    /// How a constant is read there.
    pub num: Num,
}

/// What an operand's bits depend on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum By {
    /// Nothing.
    Nothing,
    /// The values of these fields, the first highest: the bits for each.
    Fields(&'static [FieldName], &'static [u32]),
    /// An address of 64 bits, or 32 where this operand is given.
    Base(usize),
}

/// What an operand slot may take, by the letter that says so in the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Take {
    /// A VGPR.
    V = b'v' as isize,
    /// An SGPR or a named scalar.
    S = b's' as isize,
    /// An AGPR.
    A = b'a' as isize,
    /// M0; beside SGPRs, it does not count on the constant bus.
    M0 = b'0' as isize,
    /// Nothing, written `off`.
    Off = b'o' as isize,
    /// An inline constant.
    Inline = b'c' as isize,
    /// 0, written as `null`, which reads as 0.
    Zero = b'z' as isize,
    /// A 32-bit literal.
    Literal = b'k' as isize,
    /// Negation.
    Neg = b'n' as isize,
    /// Absolute value (magnitude).
    Abs = b'm' as isize,
    /// A label.
    Label = b'l' as isize,
    /// An immediate of its own field.
    Number = b'i' as isize,
    /// An immediate that is a hardware register's bits, packed as `hwreg(..)` is.
    HwReg = b'h' as isize,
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
    /// The scalars and literals its op may read, 0 for no limit.
    pub bus: usize,
    /// Whether a 16-bit operand reaches only the first half of the VGPRs.
    pub half: bool,
    /// Where each operand goes.
    pub operands: &'static [BitField],
    /// Its other fields, given by name.
    pub modifiers: &'static [BitField],
    /// Which of a pair it encodes, where the word holds two instructions.
    pub dual: Option<Dual>,
    /// The bits nobody reads: the other of a pair's, or a source the op has not.
    pub free: u128,
}

/// One of the two instructions of a VOPD word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dual {
    /// The first.
    X,
    /// The second.
    Y,
}

/// A field of a class.
#[derive(Clone, Copy, Debug)]
pub struct BitField {
    /// Its name; an operand's has none.
    pub name: Option<FieldName>,
    /// What it holds.
    pub holds: Holds,
    /// Its bits from the lowest up: position and width, at [`ZERO`] for a bit
    /// that must be 0, with [`NOT`] for one that holds the opposite.
    pub bits: [(u8, u8); 4],
    /// Whether it must be given.
    pub required: bool,
    /// The number is stored divided by this.
    pub unit: u32,
    /// The operand's [`Mark`]s: each one's bit, if it has one.
    pub marks: [Option<u8>; 5],
}

/// What one bit beside an operand's field says.
#[derive(Clone, Copy, Debug)]
pub enum Mark {
    /// It is negated.
    Neg,
    /// Its absolute value is taken.
    Abs,
    /// It is an AGPR.
    Agpr,
    /// There is a register.
    Given,
    /// It is an SGPR, where the field holds a VGPR's number otherwise.
    Sgpr,
}

/// No bit: what goes here must be 0.
pub const ZERO: u8 = u8::MAX;
/// Added to a bit's place: it holds the opposite.
pub const NOT: u8 = 0x80;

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
    /// For each of eight lanes, which of them.
    Eights,
    /// One of these names.
    Name(&'static [(&'static str, u64)]),
    /// One of these, written without the field's name: `row_shl:3` is the
    /// code of `row_shl` plus 3, from the least to the greatest number given.
    Control(&'static [(&'static str, u64, u64, u64)]),
}

/// The most counters a target has.
pub const COUNTERS: usize = 4;

/// A counter of memory operations in flight.
#[derive(Debug)]
pub struct Counter {
    /// Its name in the DSL, as `load`.
    pub name: &'static str,
    /// The op that waits on it.
    pub wait: &'static str,
    /// The field of that op, for a wait that packs several counters.
    pub field: Option<FieldName>,
    /// The largest count it holds.
    pub max: u32,
}

impl Chip {
    /// How many workgroups one holds, of so many waves of so many VGPRs and with so many bytes of
    /// LDS, and what bounds that.
    pub fn holds(&self, waves: u32, vgprs: u32, lds: u32) -> (u32, &'static str) {
        let each = vgprs.max(1).next_multiple_of(self.vgpr_granule);
        let by = [
            (self.simds * (self.vgprs_per_lane / each) / waves, "VGPRs"),
            (self.lds.checked_div(lds).unwrap_or(u32::MAX), "LDS"),
            (self.simds * self.wave_slots / waves, "wave slots"),
        ];
        by.into_iter().min_by_key(|b| b.0).expect("three bounds")
    }
}

/// A circle of waves around one: how far apart two are, or how far an access goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Reach {
    /// The wave itself.
    #[default]
    Wave,
    /// Its workgroup.
    Group,
    /// Its GPU.
    Agent,
    /// Every GPU.
    System,
}

/// What a target's caches and the scopes of its memory instructions are.
#[derive(Clone, Copy, Debug)]
pub struct Scopes {
    /// The fields that make the code of a scope, the lowest bits first.
    pub fields: &'static [(FieldName, u32)],
    /// By code, how far a load, a store or work on a cache goes.
    pub plain: [Reach; 4],
    /// The same for an atomic.
    pub atomic: [Reach; 4],
    /// The widest circle of waves that surely read through one vector cache.
    pub near: Reach,
    /// The widest circle whose stores need no write-back.
    pub shared: Reach,
    /// Whether a store itself goes past the caches that its scope reaches beyond.
    pub through: bool,
}

/// A counter by index, and the lowest bit and the width of its count in a wait on several.
pub type Share = (usize, u32, u32);

/// A clock that a wave reads: by which instruction, which one of that if it has several, and how many
/// dwords it is.
pub type Clock = (&'static str, &'static [i64], usize);

/// How a target finds a pair of instructions in one word to go together (RDNA 4 ISA guide 7.8).
#[derive(Clone, Copy, Debug)]
pub struct Pairs {
    /// The banks the VGPRs are in, a register's number modulo this, for each of the three
    /// sources: the two instructions must read different ones, or for the first two one register.
    pub banks: [u32; 3],
    /// The scalars, or scalars and a literal, that the two may read.
    pub scalars: usize,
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
}

/// How the target's waits for hazards are found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hazards {
    /// RDNA 4: `s_wait_alu`, `s_delay_alu`, a few single rules.
    Rdna4,
    /// CDNA: wait states.
    Cdna(Latencies),
}

/// The wait states in which one CDNA differs from another.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Latencies {
    /// How much longer than its passes say an XDL op's result takes.
    pub xdl_extra: u32,
    /// When the result of a DGEMM of 8 passes is there for a VALU op, or as A or B of a matrix op.
    pub dgemm8: u32,
    /// The same, for a matrix op that adds into it.
    pub dgemm8_in_c: u32,
    /// Whether the VALU hazards single out the lane permutes.
    pub permlane: bool,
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
    pub metadata: &'static [(&'static str, Meta<'static>)],
    /// The values of the descriptor that the emulator knows one of, and that one.
    pub models: &'static [(&'static str, u32)],
    /// What the scalars after the user SGPRs hold at entry, in order, and the named ones.
    pub system: &'static [Load],
    /// How far into a kernel with arguments in SGPRs a wave starts.
    pub skip: u32,
}

/// What the hardware or the runtime puts somewhere for a launch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fill {
    /// This number.
    Number(u64),
    /// The address of the argument block.
    Kernarg,
    /// The address of the dispatch packet.
    Packet,
    /// The address of the kernel's descriptor.
    Descriptor,
    /// The address of something no kernel here may touch, by its name.
    Guard(&'static str),
    /// The launch's number.
    Launch,
    /// Bytes of scratch a lane.
    Scratch,
    /// Bytes of LDS.
    AllLds,
    /// Those of them made at launch.
    AddedLds,
    /// Workgroups in a dimension.
    Groups(usize),
    /// Lanes of a workgroup in a dimension.
    Lanes(usize),
    /// Lanes in all in a dimension.
    Grid(usize),
    /// The workgroup's place in a dimension.
    Group(usize),
    /// Waves of the workgroup.
    Waves,
    /// The wave's place in it.
    Wave,
    /// 1 for its first wave.
    IsFirst,
}

/// Registers filled at entry.
#[derive(Clone, Copy, Debug)]
pub struct Load {
    /// The values of the descriptor that ask for it, any one of them; none if it is always there.
    pub when: &'static [&'static str],
    /// The first cell, or none for the next free SGPR.
    pub cell: Option<Cell>,
    /// Its dwords.
    pub dwords: u32,
    /// What is in it: each its lowest bit and width.
    pub parts: &'static [(Fill, u32, u32)],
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
    /// Whether loads of global memory and scratch, and those of LDS, write their registers in the
    /// order they were issued, so that a later one may overwrite an earlier one's (LLVM: not on GFX12).
    pub loads_in_order: bool,
    /// Whether an op whose result has 16 bits clears the rest of its dword, and so does a load of 16
    /// bits where registers have ECC.
    pub half_clears: bool,
    /// Whether a scalar load looks at each of its offsets by itself: drops the low bits of each, not
    /// of the address, and faults at a constant one below 0 that a register or a buffer goes with.
    pub offsets_apart: bool,
    /// Whether `omod` works whatever MODE says.
    pub scales_always: bool,
    /// The most LDS a workgroup may have.
    pub lds_max: u32,
    /// Its counters.
    pub counters: &'static [Counter],
    /// The instructions that wait on several counters by one number.
    pub joint: &'static [(&'static str, &'static [Share])],
    /// What a wait may call its counters: a name, and those it means by index.
    pub groups: &'static [(&'static str, &'static [usize])],
    /// The registers a workgroup's id is in at entry, x first; empty where the SGPRs after the
    /// arguments hold it.
    pub wgids: &'static [&'static str],
    /// The clock its waves run at. Of one dword, it is a register's and there at once.
    pub core_clock: Clock,
    /// One that goes on always.
    pub real_clock: Clock,
    /// And its rate.
    pub real_mhz: u32,
    /// The instructions that wait for the workgroup.
    pub barrier: &'static [(&'static str, &'static [i64])],
    /// Its pairs of instructions, if it has any.
    pub pairs: Option<Pairs>,
    /// Its instruction prefetch.
    pub prefetch: Option<Prefetch>,
    /// Whether its runs can be measured, as `tables/profile.rs` has it.
    pub measured: bool,
    /// Its chip.
    pub chip: Chip,
    /// Its scopes.
    pub scopes: Scopes,
    /// Its hazard rules.
    pub hazards: Hazards,
    /// What its buffers' descriptors say.
    pub buffers: &'static Buffers,
    /// Its named registers: name, first cell and dwords.
    pub registers: &'static [(&'static str, Cell, u32)],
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

impl Target {
    /// The instructions a kernel compiled here may have.
    pub fn offered(&self) -> impl Iterator<Item = &'static Op> {
        self.ops.iter().filter(|o| !o.is(Flag::Foreign))
    }

    /// The offered ops of `name`: a mnemonic, or a dotted name, where `mask` is the wave's `b32` or `b64`.
    pub fn named(&self, name: &str) -> impl Iterator<Item = &'static Op> {
        type Named = HashMap<String, &'static [Op]>;
        static ALL: LazyLock<HashMap<&str, Named>> =
            LazyLock::new(|| TARGETS.map(|t| (t.name, t.names())).into());
        let all = &ALL[self.name];
        let ops = all.get(name).or_else(|| {
            let name = name.replace(".mask", if self.wave == 32 { ".b32" } else { ".b64" });
            all.get(&name).or_else(|| all.get(&name.replace('.', "_")))
        });
        let ops = ops.into_iter().copied().flatten();
        ops.filter(|o| !o.is(Flag::Foreign))
    }

    /// The ops by mnemonic, by that with dots, and by dotted name.
    fn names(&self) -> HashMap<String, &'static [Op]> {
        let mut all = HashMap::new();
        for ops in self.ops.chunk_by(|a, b| a.name == b.name) {
            let name = ops[0].name.key();
            all.insert(name.to_owned(), ops);
            all.insert(name.replace('_', "."), ops);
        }
        for (dotted, mnemonic) in self.dotted {
            let ops = all.get(*mnemonic).copied().unwrap_or_default();
            all.insert((*dotted).to_owned(), ops);
        }
        all
    }

    /// The op `name` with `arity` operands. Where the fields tell two apart (an atomic that gives
    /// the old value back), the one they fit.
    pub fn op(
        &self,
        name: &str,
        arity: usize,
        fields: &[(FieldName, Field)],
    ) -> Option<&'static Op> {
        let given = |f: &BitField| {
            let holds = |(n, v): &(FieldName, Field)| Some(*n) == f.name && f.code(v).is_some();
            fields.iter().any(holds)
        };
        self.named(name)
            .filter(|o| o.slots.len() == arity)
            .max_by_key(|o| {
                let fits = o.encodings.iter().map(|(class, _)| {
                    let must = class.modifiers.iter().filter(|f| f.required);
                    must.clone().all(given).then(|| must.count())
                });
                fits.max()
            })
    }

    /// The counters a wait calls `name`, by index.
    pub fn counters(&self, name: &str) -> Option<&'static [usize]> {
        Some(self.groups.iter().find(|g| g.0 == name)?.1)
    }

    /// How many operations of each counter `i` leaves in flight, if it waits on it.
    pub fn leaves(&self, i: &Inst) -> [Option<u32>; COUNTERS] {
        let number = i.args.first().and_then(|o| match o.arg {
            Arg::Int(n) => Some(n as u32),
            _ => None,
        });
        let mut counts = [None; COUNTERS];
        for (count, c) in counts.iter_mut().zip(self.counters) {
            let given = |name| {
                i.fields
                    .iter()
                    .any(|f| f.0 == name)
                    .then(|| i.field(name) as u32)
            };
            *count = Some(c.wait == i.op.name.key())
                .filter(|its| *its)
                .and_then(|_| c.field.map_or(number, given));
        }
        for (_, parts) in self.joint.iter().filter(|j| j.0 == i.op.name.key()) {
            for &(k, at, width) in *parts {
                counts[k] = Some(number.unwrap_or(0) >> at & ((1 << width) - 1));
            }
        }
        counts
    }

    /// What the assembler calls the registers of these cells.
    pub fn register_name(&self, cell: Cell, n: u32) -> String {
        let named = self.registers.iter().rfind(|r| (r.1, r.2) == (cell, n));
        let file = File::of(cell);
        let (letter, at) = (file.letter(), cell - file.base());
        match (named, n) {
            (Some(r), _) => r.0.to_owned(),
            (None, 1) => format!("{letter}{at}"),
            (None, n) => format!("{letter}[{at}:{}]", at + n - 1),
        }
    }

    /// The named register `name`.
    pub fn register(&self, name: &str) -> Option<(Cell, u32)> {
        let r = self.registers.iter().find(|r| r.0 == name)?;
        Some((r.1, r.2))
    }
}

impl Op {
    /// The fields it may be given, those of its longest encoding first.
    pub fn modifiers(&self) -> Vec<&'static BitField> {
        let mut all: Vec<&BitField> = Vec::new();
        for f in self.encodings.iter().rev().flat_map(|e| e.0.modifiers) {
            if all.iter().all(|other| other.name != f.name) {
                all.push(f);
            }
        }
        all
    }

    /// Whether it has `flag`.
    pub fn is(&self, flag: Flag) -> bool {
        self.flags.contains(&flag)
    }
}

impl Class {
    /// The bits that are the same in every word of the class, and the opcode's.
    pub fn fixed(&self) -> u128 {
        let fields = self.operands.iter().chain(self.modifiers);
        let places = fields.flat_map(|f| {
            let marks = f.marks.into_iter().flatten().map(|bit| (bit, 1));
            f.bits.into_iter().filter(|b| b.0 != ZERO).chain(marks)
        });
        let free = places.fold(self.free, |all, (at, width)| {
            all | ((1 << width) - 1) << (at & !NOT)
        });
        !0 >> (128 - 8 * self.bytes) & !free
    }
}

impl Role {
    /// Whether it includes `other`.
    pub fn has(self, other: Role) -> bool {
        self == Role::RW || self == other
    }
}

impl Slot {
    /// Whether it takes `what`.
    pub fn takes(&self, what: Take) -> bool {
        self.takes.contains(what as u8 as char)
    }

    /// The least and greatest integer a literal can give it.
    pub fn literals(&self) -> (i64, i64) {
        match (self.bits, self.num) {
            (64, Num::Float) => (0, -1),
            (64, Num::Int) => (0, u32::MAX.into()),
            (64, Num::SignExtended) => (i32::MIN.into(), i32::MAX.into()),
            (16, _) => (i16::MIN.into(), u16::MAX.into()),
            _ => (i32::MIN.into(), u32::MAX.into()),
        }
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
                let bits = if at & NOT == 0 { v & mask } else { !v & mask };
                *word = *word & !(mask << (at & !NOT)) | bits << (at & !NOT);
            }
            v >>= width;
        }
    }

    /// The number in its place in `word`.
    pub fn get(&self, word: u128) -> u64 {
        let mut v = 0;
        for (at, width) in self.bits.into_iter().rev() {
            let bits = match at {
                ZERO => 0,
                _ if at & NOT == 0 => word >> at,
                _ => !word >> (at & !NOT),
            };
            v = v << width | bits as u64 & ((1 << width) - 1);
        }
        v
    }

    /// The bits `v` as the number they stand for.
    pub fn signed(&self, v: u64) -> i64 {
        let negative = self.holds == Holds::Signed && v >> (self.width() - 1) & 1 == 1;
        v as i64 - i64::from(negative) * (1 << self.width())
    }

    /// The value whose bits here are `v`.
    pub fn value(&self, v: u64) -> Field {
        match self.holds {
            Holds::List => {
                let ones = self.bits.iter().take_while(|b| b.1 != 0).enumerate();
                Field::Bits(ones.map(|(n, _)| (v >> n & 1) as u8).collect())
            }
            Holds::Eights => Field::Bits((0..8).map(|l| (v >> (3 * l) & 7) as u8).collect()),
            _ => Field::Int(self.signed(v)),
        }
    }

    /// The bits of `value` here; none where the field does not hold it.
    pub fn code(&self, value: &Field) -> Option<u64> {
        match (self.holds, value) {
            (Holds::List, Field::Bits(list)) => {
                let bits = list.iter().zip(&self.bits);
                let mut fits = bits.map(|(b, at)| *b == 0 || *b == 1 && at.1 == 1 && at.0 != ZERO);
                let ok = list.len() <= self.bits.len() && fits.all(|fits| fits);
                ok.then(|| list.iter().rev().fold(0, |v, b| v << 1 | u64::from(*b)))
            }
            (Holds::Eights, Field::Bits(lanes)) => {
                let ok = lanes.len() == 8 && lanes.iter().all(|l| *l < 8);
                ok.then(|| (lanes.iter().rev()).fold(0, |v, l| v << 3 | u64::from(*l)))
            }
            (Holds::Name(names), Field::Name(name)) => Some(names.iter().find(|n| n.0 == name)?.1),
            (Holds::Name(names), Field::Int(v)) => Some(names.iter().find(|n| n.1 as i64 == *v)?.1),
            (Holds::Control(all), Field::Int(v)) => {
                let v = u64::try_from(*v).ok()?;
                let mut all = all.iter();
                all.any(|c| (c.1 + c.2..=c.1 + c.3).contains(&v))
                    .then_some(v)
            }
            (Holds::Control(all), Field::Name(text)) => {
                if let Some(c) = all.iter().find(|c| c.0 == text && c.3 == 0) {
                    return Some(c.1);
                }
                let (name, n) = text.split_once(':')?;
                let &(_, code, least, most) = all.iter().find(|c| c.0 == name)?;
                // A number, or a lane of four each, as `quad_perm:[0,1,2,3]`.
                let lanes = n.trim_matches(['[', ']']).split(',').rev();
                let n = lanes.map(|l| l.trim().parse().ok());
                let n = n.reduce(|v, l| Some(v? << 2 | l.filter(|l| *l < 4)?))??;
                (least..=most).contains(&n).then_some(code + n)
            }
            (Holds::List | Holds::Eights | Holds::Name(_) | Holds::Control(_), _) => None,
            (_, Field::Int(v)) => {
                let (lo, hi) = self.range();
                (lo..=hi).contains(v).then_some(*v as u64)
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
    flags: &'static [Flag],
    slots: &'static [Slot],
    encodings: &'static [(&'static Class, u32)],
) -> Op {
    Op {
        name: Name(name),
        canon: Name(canon),
        base: Name(name),
        unit,
        flags,
        counter: None,
        also: None,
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
    const fn moves(mut self, bytes: u32, counter: usize) -> Op {
        (self.bytes, self.counter) = (bytes, Some(counter));
        self
    }

    const fn of(self, base: &'static str) -> Op {
        Op {
            base: Name(base),
            ..self
        }
    }

    const fn also(self, counter: usize) -> Op {
        let also = Some(counter);
        Op { also, ..self }
    }

    const fn passes(self, passes: u32) -> Op {
        Op { passes, ..self }
    }

    const fn calc(mut self, calc: Calc, from: [Source; 3]) -> Op {
        self.calc = Some((calc, from));
        self
    }

    const fn reads(self, reads: &'static [Range<Cell>]) -> Op {
        Op { reads, ..self }
    }

    const fn writes(self, writes: &'static [Range<Cell>]) -> Op {
        Op { writes, ..self }
    }
}

/// The next free SGPRs, if the descriptor asks for them.
const fn next(
    when: &'static [&'static str],
    dwords: u32,
    parts: &'static [(Fill, u32, u32)],
) -> Load {
    Load {
        when,
        cell: None,
        dwords,
        parts,
    }
}

const fn r(num: Num, bits: u32, takes: &'static str) -> Slot {
    slot(Role::R, num, bits, takes)
}

const fn w(num: Num, bits: u32, takes: &'static str) -> Slot {
    slot(Role::W, num, bits, takes)
}

const fn rw(num: Num, bits: u32, takes: &'static str) -> Slot {
    slot(Role::RW, num, bits, takes)
}

const fn slot(role: Role, num: Num, bits: u32, takes: &'static str) -> Slot {
    Slot {
        role,
        bits,
        by: By::Nothing,
        takes,
        num,
    }
}

impl Slot {
    const fn by(self, by: By) -> Slot {
        Slot { by, ..self }
    }
}

const fn class(
    bytes: usize,
    base: u128,
    op: u32,
    bus: usize,
    operands: &'static [BitField],
    modifiers: &'static [BitField],
) -> Class {
    Class {
        bytes,
        base,
        op,
        literal: false,
        bus,
        half: false,
        operands,
        modifiers,
        dual: None,
        free: 0,
    }
}

impl Class {
    const fn literal(mut self) -> Class {
        self.literal = true;
        self
    }

    const fn dual(self, one: Dual) -> Class {
        let dual = Some(one);
        Class { dual, ..self }
    }

    const fn free(self, free: u128) -> Class {
        Class { free, ..self }
    }

    const fn half(self) -> Class {
        Class { half: true, ..self }
    }
}

/// A field in one piece.
const fn bits(name: FieldName, holds: Holds, lo: u8, width: u8) -> BitField {
    pieces(name, holds, &[(lo, width)])
}

const fn pieces(name: FieldName, holds: Holds, at: &[(u8, u8)]) -> BitField {
    BitField {
        name: Some(name),
        ..operand(holds, at)
    }
}

const fn operand(holds: Holds, at: &[(u8, u8)]) -> BitField {
    let (mut bits, mut i) = ([(0, 0); 4], 0);
    while i < at.len() {
        bits[i] = at[i];
        i += 1;
    }
    BitField {
        name: None,
        holds,
        bits,
        required: false,
        unit: 1,
        marks: [None; 5],
    }
}

/// An operand's field.
const fn at(holds: Holds, lo: u8, width: u8) -> BitField {
    operand(holds, &[(lo, width)])
}

/// The operand is VCC, and goes nowhere.
const VCC: BitField = operand(Holds::Vcc, &[]);

impl BitField {
    const fn must(mut self) -> BitField {
        self.required = true;
        self
    }

    const fn unit(self, unit: u32) -> BitField {
        BitField { unit, ..self }
    }

    const fn mark(mut self, mark: Mark, bit: u8) -> BitField {
        self.marks[mark as usize] = Some(bit);
        self
    }
}

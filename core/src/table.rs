//! A target's facts: its instructions, registers, counters and chip.
//!
//! Everything here is read from `tables/<target>.txt`, which
//! `tools/tables.py` writes. No code of the compiler asks an
//! instruction's name: what a pass must know about an op is a column.

use std::ops::Range;

use crate::ir::Cell;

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
#[repr(u8)]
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
    /// An atomic whose order among its like does not matter.
    Commutes,
    /// Reads or writes the workgroup's LDS (not the lane permutes).
    Lds,
    /// A flat, global or scratch op.
    Flat,
    /// Lands in no order: only a count of 0 waits for it.
    Unordered,
    /// Reads lanes besides the active ones.
    CrossLane,
    /// Writes part of each destination dword, or one lane: the rest stays.
    Partial,
    /// Writes EXEC as a lane mask by its name (`v_cmpx`, `saveexec`).
    WritesExec,
    /// A transcendental.
    Trans,
    /// Sets SCC to a comparison.
    SccCompare,
    /// Sets SCC to a carry.
    SccCarry,
    /// Reads SCC as a condition.
    SccSelect,
    /// Reads SCC as a carry.
    SccCarryIn,
    /// Compares into EXEC.
    Cmpx,
    /// A lane permute the VALU hazards single out.
    Permlane,
    /// Reads a lane an SGPR names.
    Lane,
    /// A dot product accumulating in place.
    Dot,
    /// A double-precision op.
    Double,
    /// A DPP form.
    Dpp,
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
    /// Its bits.
    pub bits: u32,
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
    /// An inline constant.
    pub inline: bool,
    /// A 32-bit literal.
    pub literal: bool,
    /// Negation and absolute value.
    pub signs: bool,
    /// A label.
    pub label: bool,
    /// An immediate of its own field.
    pub imm: bool,
}

/// How a slot reads a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Num {
    /// As a float of the slot's bits.
    Float,
    /// As an integer or plain bits.
    Int,
}

/// An instruction the target has: one spelling with one operand count.
#[derive(Debug)]
pub struct Op {
    /// Its mnemonic.
    pub name: String,
    /// Its name across targets: mnemonics that do the same share it, dotted
    /// (`v.add.u32`).
    pub canon: String,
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
    /// The bytes of memory an access moves per lane.
    pub bytes: u32,
    /// The matrix pipeline's passes, 0 for no matrix op.
    pub passes: u32,
    /// Its encodings, the shortest first.
    pub encodings: Vec<Encoding>,
}

impl Op {
    /// Whether it has `flag`.
    pub fn is(&self, flag: Flag) -> bool {
        self.flags >> flag as u8 & 1 == 1
    }
}

/// One way an op is encoded.
#[derive(Debug)]
pub struct Encoding {
    /// Its class in [`Target::classes`].
    pub class: usize,
    /// Its opcode.
    pub opcode: u32,
    /// The class's field each operand goes to; none for one the class
    /// implies (VOPC's VCC).
    pub fields: Vec<Option<usize>>,
}

/// An encoding class: where its fields are.
#[derive(Debug)]
pub struct Class {
    /// Its name.
    pub name: String,
    /// Its bytes, a literal aside.
    pub bytes: usize,
    /// Whether a literal may follow.
    pub literal: bool,
    /// Its bit fields.
    pub fields: Vec<BitField>,
}

/// A bit field of a class.
#[derive(Debug)]
pub struct BitField {
    /// Its name.
    pub name: String,
    /// Its lowest bit.
    pub lo: u32,
    /// Its width.
    pub bits: u32,
    /// Its value where nothing sets it.
    pub default: u64,
}

/// A counter of memory operations in flight.
#[derive(Debug)]
pub struct Counter {
    /// Its name in the DSL, as `load`.
    pub name: String,
    /// The op that waits on it.
    pub wait: &'static str,
    /// The field of that op, for a wait that packs several counters.
    pub field: String,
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

/// A target.
#[derive(Debug)]
pub struct Target {
    /// Its name, as `gfx1201`.
    pub name: &'static str,
    /// Lanes a wave.
    pub wave: u32,
    /// A register file's size, by [`crate::ir::File`].
    pub files: [u32; 3],
    /// The most LDS a workgroup may have.
    pub lds_max: u32,
    /// Its counters.
    pub counters: Vec<Counter>,
    /// Its chip.
    pub chip: Chip,
    /// The SGPRs and literals one VALU op may read.
    pub constant_bus: u32,
    /// Its hazard rules.
    pub hazards: Hazards,
    /// Its instructions, by name then operand count.
    pub ops: Vec<Op>,
    /// Its encoding classes.
    pub classes: Vec<Class>,
}

impl Target {
    /// The op of that mnemonic and operand count.
    pub fn op(&self, name: &str, arity: usize) -> Option<&Op> {
        let key = |o: &Op| (o.name.as_str().cmp(name)).then(o.slots.len().cmp(&arity));
        self.ops.binary_search_by(key).ok().map(|k| &self.ops[k])
    }
}

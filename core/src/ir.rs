//! The recorded kernel: values and items, in the author's order.
//!
//! A pass reads an [`Func`] and returns findings, a placement or items to
//! insert; none edits it in place but [`Func::insert`] and [`Func::remove`].

use std::ops::Range;

use pyo3::FromPyObject;

use crate::diag::Loc;
use crate::table::{Op, Role, Target};

/// One dword of register state.
///
/// 0..768 are the hardware's own operand codes: 0..106 the SGPRs, 106..256
/// the named scalars (`vcc` 106, `ttmp0` 108, `m0` 125, `exec` 126, `scc`
/// 253), 256.. the VGPRs and 512.. the AGPRs. From [`VIRTUAL`] on, the dwords
/// of the values before placement.
pub type Cell = u32;
/// Cells one after another.
pub type Cells = Range<Cell>;

/// Whether two have a cell in common.
pub fn meet(a: &Cells, b: &Cells) -> bool {
    a.start < b.end && b.start < a.end
}

/// The first cell of a value.
pub const VIRTUAL: Cell = 768;
/// VCC's first cell.
pub const VCC: Cell = 106;
/// The trap handler's registers, of which a kernel reads those that a launch fills.
pub const TTMP: Range<Cell> = 108..124;
/// `null`'s cell: it reads as 0 and drops a write at any width.
pub const NULL: Cell = 124;
/// M0's cell.
pub const M0: Cell = ops::wave::M0;
/// EXEC's first cell.
pub const EXEC: Cell = ops::wave::EXEC;
/// SCC's cell.
pub const SCC: Cell = 253;

/// A register file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum File {
    /// VGPRs.
    V,
    /// SGPRs.
    S,
    /// AGPRs.
    A,
}

impl File {
    /// Its first physical cell.
    pub fn base(self) -> Cell {
        match self {
            File::S => 0,
            File::V => 256,
            File::A => 512,
        }
    }

    /// The one a physical cell is in.
    pub fn of(cell: Cell) -> File {
        match cell {
            0..256 => File::S,
            256..512 => File::V,
            _ => File::A,
        }
    }

    /// Its letter.
    pub fn letter(self) -> char {
        match self {
            File::S => 's',
            File::V => 'v',
            File::A => 'a',
        }
    }
}

/// A value: consecutive dwords of one file.
#[derive(Clone, Debug)]
pub struct Value {
    /// Its file.
    pub file: File,
    /// Its dwords.
    pub n: u32,
    /// Its alignment.
    pub align: u32,
    /// The register that holds it at entry, if the hardware fills it.
    pub pin: Option<u32>,
    /// Its name in messages and comments, or one for each dword.
    pub names: Vec<String>,
    /// Its first cell; values that share storage share it.
    pub cell: Cell,
}

/// Dwords `lo..lo + n` of a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, FromPyObject)]
pub struct Reg {
    /// The value.
    #[pyo3(item(0))]
    pub val: u32,
    /// The first dword.
    #[pyo3(item(1))]
    pub lo: u32,
    /// The dwords.
    #[pyo3(item(2))]
    pub n: u32,
}

/// What an operand is.
#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    /// Part of a value.
    Reg(Reg),
    /// A named register: its first cell and dwords.
    Named(Cell, u32),
    /// An integer.
    Int(i64),
    /// A float.
    Float(f64),
    /// A label.
    Label(String),
}

impl Arg {
    /// Whether it is `off`: no register, where one may be left out.
    pub fn is_off(&self) -> bool {
        matches!(self, Arg::Named(_, 0))
    }
}

/// An operand and its source modifiers.
#[derive(Clone, Debug, PartialEq)]
pub struct Operand {
    /// What it is.
    pub arg: Arg,
    /// Whether it is negated.
    pub neg: bool,
    /// Whether its absolute value is taken (before the negation).
    pub abs: bool,
}

/// A field's value as written.
#[derive(Clone, Debug, PartialEq, FromPyObject)]
pub enum Field {
    /// A flag or a number.
    Int(i64),
    /// A name, as `SCOPE_DEV`.
    Name(String),
    /// One bit per operand.
    Bits(Vec<u8>),
}

/// An LDS access of the kernel's layout.
#[derive(Clone, Debug, PartialEq, Eq, FromPyObject)]
pub struct Access {
    /// The region's index in [`Func::regions`].
    #[pyo3(item(0))]
    pub region: usize,
    /// The address as the author wrote it.
    #[pyo3(item(1))]
    pub what: String,
    /// Why its order needs no proof; empty for none.
    #[pyo3(item(2))]
    pub ordered: String,
}

/// An instruction.
#[derive(Clone, Debug)]
pub struct Inst {
    /// Its row in the target's table.
    pub op: &'static Op,
    /// Its explicit operands, destinations first.
    pub args: Vec<Operand>,
    /// Its fields.
    pub fields: Vec<(String, Field)>,
    /// The author's line.
    pub loc: Loc,
    /// The comment printed after it.
    pub comment: String,
    /// The Builder's own load: landed where it is first read, not refused.
    pub auto: bool,
    /// The Builder's own move: deleted when nothing reads it.
    pub droppable: bool,
    /// EXEC may be anything here: its writes keep other lanes.
    pub raw: bool,
    /// The author's tag, a wait's name for it.
    pub tag: Option<String>,
    /// Its LDS access.
    pub access: Option<Access>,
    /// On a wave block's skip branch, the waves that take it, a bit each.
    pub waves: Option<u64>,
}

/// What a wait lands: every op that any of its lists names.
#[derive(Clone, Debug, Default, FromPyObject)]
pub struct Wait {
    /// The loads that write these.
    #[pyo3(item(1))]
    pub regs: Vec<Reg>,
    /// The ops on these LDS regions.
    #[pyo3(item(2))]
    pub regions: Vec<usize>,
    /// The ops with these tags.
    #[pyo3(item(3))]
    pub tags: Vec<String>,
    /// The ops on these counters, as [`Target::groups`] calls them.
    #[pyo3(item(4))]
    pub counters: Vec<String>,
    /// All but this many of the ops on `counters`.
    #[pyo3(item(5))]
    pub left: Option<u32>,
}

impl Wait {
    /// Whether it lands the ops on the target's counter `k`.
    pub fn counts(&self, t: &Target, k: usize) -> bool {
        let on = |name: &String| t.counters(name).is_some_and(|all| all.contains(&k));
        self.counters.iter().any(on)
    }
}

/// A fact the author states.
#[derive(Clone, Debug)]
pub enum Claim {
    /// Every wave holds the same value.
    Uniform,
    /// Nothing reads what the registers hold.
    Undefined,
    /// Each dword is in this range.
    Assume(i64, i64),
    /// The write before it is kept though nothing reads it.
    Discard,
}

/// What stands at a place of the stream.
#[derive(Clone, Debug)]
pub enum What {
    /// An instruction.
    Inst(Box<Inst>),
    /// A label. `conservative`: as a loop's head, its waits may exceed what a
    /// later trip needs.
    Label {
        /// Its name.
        name: String,
        /// Whether a loop here may wait for its entry's sake.
        conservative: bool,
    },
    /// A wait the author asked for.
    Wait(Wait),
    /// The author's claim about registers.
    Claim(Claim, Vec<Reg>),
    /// A comment line.
    Comment(String),
    /// What comes next starts at a multiple of 256 bytes.
    Align,
    /// A lane region opens, right after the instruction that narrows EXEC.
    Enter,
    /// The innermost lane region closes, right before EXEC is restored.
    Leave,
}

/// An item of the stream.
#[derive(Clone, Debug)]
pub struct Item {
    /// What it is.
    pub what: What,
    /// The author's line.
    pub loc: Loc,
    /// A wait's comment, or a claim's reason.
    pub text: String,
}

/// A region of the LDS layout.
#[derive(Clone, Debug, PartialEq, Eq, FromPyObject)]
#[pyo3(from_item_all)]
pub struct Region {
    /// Its name.
    pub name: String,
    /// Its first byte.
    pub base: u32,
    /// Its bytes.
    pub size: u32,
    /// The names of the regions it is part of, outermost first.
    pub within: Vec<String>,
}

impl Region {
    /// Whether the two share a byte.
    pub fn meets(&self, other: &Region) -> bool {
        self.base < other.base + other.size && other.base < self.base + self.size
    }

    /// Whether the two share bytes for different uses: neither is part of the
    /// other.
    pub fn rivals(&self, other: &Region) -> bool {
        let root = |r: &Region| r.within.first().unwrap_or(&r.name).clone();
        self.meets(other) && root(self) != root(other)
    }
}

/// A kernel argument.
#[derive(Clone, Debug, Default, PartialEq, Eq, FromPyObject)]
#[pyo3(from_item_all)]
pub struct Param {
    /// Its name.
    pub name: String,
    /// Its kind, as `ptr`.
    pub kind: String,
    /// Its first byte in the block.
    pub offset: u32,
    /// Its bytes.
    pub bytes: u32,
    /// The least value bind takes.
    pub lo: Option<i64>,
    /// The greatest value bind takes.
    pub hi: Option<i64>,
    /// Whether it is a divisor: the number, 4 bytes on its inverse and that
    /// one's shift.
    pub divisor: bool,
}

/// What a kernel asks of its launch, and of the compiler.
#[derive(Clone, Debug, Default, FromPyObject)]
#[pyo3(from_item_all)]
pub struct Launch {
    /// Its LDS regions.
    pub regions: Vec<Region>,
    /// The regions' table, a line each.
    pub layout: Vec<String>,
    /// Its LDS bytes.
    pub lds: u32,
    /// Its arguments.
    pub args: Vec<Param>,
    /// The argument block's bytes.
    pub kernarg: u32,
    /// Lanes a workgroup.
    pub wgsize: u32,
    /// The workgroup ids it reads: 1 (x) or 2 (x and y).
    pub wg: u32,
    /// Argument dwords in SGPRs at entry.
    pub preload: u32,
    /// The largest grid; empty for no bound.
    pub max_grid: Vec<u64>,
    /// The register that holds the wave's index in its workgroup.
    pub wave_reg: Option<Reg>,
    /// Whether waves are checked apart, each on its own path.
    pub by_wave: bool,
    /// The VGPRs and SGPRs it may use.
    pub limits: [u32; 2],
    /// Whether parts are ablated: checks an ablation breaks are off.
    pub ablated: bool,
    /// Bytes of code between instruction prefetches, 0 for none.
    pub inst_prefetch: usize,
}

/// A recorded kernel.
#[derive(Clone, Debug)]
pub struct Func {
    /// Its target.
    pub target: &'static Target,
    /// Its symbol.
    pub symbol: String,
    /// Its values.
    pub values: Vec<Value>,
    /// Its stream.
    pub items: Vec<Item>,
    /// What it asks of its launch.
    pub launch: Launch,
}

/// A register an instruction touches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Touch {
    /// Its cells.
    pub cells: Cells,
    /// The operand it is, or none when the op implies it.
    pub arg: Option<usize>,
}

impl Inst {
    /// An instruction with no fields.
    pub fn new(op: &'static Op, args: Vec<Arg>, loc: Loc, comment: &str) -> Inst {
        let plain = |arg| Operand {
            arg,
            neg: false,
            abs: false,
        };
        Inst {
            op,
            args: args.into_iter().map(plain).collect(),
            fields: Vec::new(),
            loc,
            comment: comment.to_owned(),
            auto: false,
            droppable: false,
            raw: false,
            tag: None,
            access: None,
            waves: None,
        }
    }

    /// A field that is a number or a flag, 0 if it is not given.
    pub fn field(&self, name: &str) -> i64 {
        match self.fields.iter().find(|x| x.0 == name) {
            Some((_, Field::Int(n))) => *n,
            _ => 0,
        }
    }
}

impl Inst {
    /// The bits of field `name`: as given, or as its encoding has them if it is not. None where
    /// there is no such field.
    pub fn bits(&self, name: &str) -> Option<u64> {
        let field = self.op.encodings.iter().rev().find_map(|(class, _)| {
            let field = class.modifiers.iter().find(|f| f.name == name);
            field.map(|f| (f, class))
        });
        match (self.fields.iter().find(|f| f.0 == name), field) {
            (Some((_, value)), Some((field, _))) => field.code(value),
            (None, field) => field.map(|(f, class)| f.get(class.base)),
            // The halves that a short form has in its registers' numbers.
            (Some((_, Field::Bits(all))), None) => {
                Some(all.iter().rev().fold(0, |v, b| v << 1 | u64::from(*b)))
            }
            _ => None,
        }
    }
}

impl Value {
    /// Its name, or its dwords' names.
    pub fn name(&self) -> String {
        self.names.join(", ")
    }
}

impl Func {
    /// The instruction at `k`, if it is one.
    pub fn inst(&self, k: usize) -> Option<&Inst> {
        match &self.items.get(k)?.what {
            What::Inst(i) => Some(i),
            _ => None,
        }
    }

    /// The instructions and their places.
    pub fn insts(&self) -> impl Iterator<Item = (usize, &Inst)> {
        (0..self.items.len()).filter_map(|k| Some((k, self.inst(k)?)))
    }

    /// The cells of part of a value.
    pub fn cells(&self, r: Reg) -> Cells {
        let first = self.values[r.val as usize].cell + r.lo;
        first..first + r.n
    }

    /// The cells an operand is, if it is a register.
    pub fn cells_of(&self, arg: &Arg) -> Option<Cells> {
        match *arg {
            Arg::Reg(r) => Some(self.cells(r)),
            Arg::Named(first, n) => Some(first..first + n),
            _ => None,
        }
    }

    /// Whether two LDS regions, by number, are one, or part of the other.
    pub fn within(&self, a: usize, b: usize) -> bool {
        let (a, b) = (&self.launch.regions[a], &self.launch.regions[b]);
        a.meets(b) && !a.rivals(b)
    }

    /// How many registers of a file it may use.
    pub fn limit(&self, file: File) -> u32 {
        match file {
            File::V => self.launch.limits[0],
            File::S => self.launch.limits[1],
            File::A => self.target.files[2],
        }
    }

    /// Per item, how many lane regions are open before it.
    pub fn depths(&self) -> Vec<u32> {
        let after = |depth: &mut u32, i: &Item| {
            let here = *depth;
            *depth = match i.what {
                What::Enter => here + 1,
                What::Leave => here - 1,
                _ => here,
            };
            Some(here)
        };
        self.items.iter().scan(0, after).collect()
    }

    /// One past the last cell in use.
    pub fn ncells(&self) -> usize {
        let last = self.values.iter().map(|v| v.cell + v.n).max();
        last.unwrap_or(0).max(VIRTUAL) as usize
    }

    /// What instruction `i` reads, explicit operands first.
    pub fn uses<'a>(&'a self, i: &'a Inst) -> impl Iterator<Item = Touch> + 'a {
        self.touches(i, Role::R)
    }

    /// What instruction `i` writes, explicit operands first.
    pub fn defs<'a>(&'a self, i: &'a Inst) -> impl Iterator<Item = Touch> + 'a {
        self.touches(i, Role::W)
    }

    fn touches<'a>(&'a self, i: &'a Inst, role: Role) -> impl Iterator<Item = Touch> + 'a {
        let explicit = i.args.iter().zip(i.op.slots).enumerate();
        let explicit = explicit.filter(move |(_, (_, slot))| slot.role.has(role));
        let explicit = explicit.filter_map(|(k, (o, _))| Some((self.cells_of(&o.arg)?, Some(k))));
        let implied = if role == Role::W {
            i.op.writes
        } else {
            i.op.reads
        };
        let all = explicit.chain(implied.iter().map(|r| (r.clone(), None)));
        all.map(|(cells, arg)| Touch { cells, arg })
    }

    /// Part of a value as the author writes it: `x`, `x[1]`, `x[0:2]`.
    pub fn reg_name(&self, r: Reg) -> String {
        let v = &self.values[r.val as usize];
        match (&v.names[..], r.n) {
            ([name], n) if n == v.n => name.clone(),
            ([name], 1) => format!("{name}[{}]", r.lo),
            ([name], n) => format!("{name}[{}:{}]", r.lo, r.lo + n),
            (each, n) => {
                // (A pointer's two dwords have one name.)
                let mut names = each[r.lo as usize..][..n as usize].to_vec();
                names.dedup();
                names.join(", ")
            }
        }
    }

    /// What item `k` calls the first registers of `cells` that it names.
    pub fn name(&self, k: usize, cells: &Cells) -> String {
        let args = self.inst(k).into_iter().flat_map(|i| &i.args);
        let regs = args.filter_map(|o| match o.arg {
            Arg::Reg(r) => Some(r),
            _ => None,
        });
        let claimed = match self.items.get(k).map(|item| &item.what) {
            Some(What::Claim(_, regs)) => &regs[..],
            _ => &[],
        };
        let regs = regs
            .chain(claimed.iter().copied())
            .map(|r| (r, self.cells(r)));
        let named = regs.filter(|(_, all)| meet(all, cells)).map(|(r, all)| {
            let first = all.start.max(cells.start);
            let n = all.end.min(cells.end) - first;
            self.reg_name(Reg {
                lo: r.lo + first - all.start,
                n,
                ..r
            })
        });
        let special = || self.target.register_name(cells.start, cells.len() as u32);
        named.into_iter().next().unwrap_or_else(special)
    }

    /// Puts each new item before the item at its place; equal places keep
    /// their order.
    pub fn insert(&mut self, mut new: Vec<(usize, Item)>) {
        new.sort_by_key(|n| n.0);
        let mut new = new.into_iter().peekable();
        for (k, item) in std::mem::take(&mut self.items).into_iter().enumerate() {
            let before = std::iter::from_fn(|| new.next_if(|n| n.0 <= k));
            self.items.extend(before.map(|n| n.1));
            self.items.push(item);
        }
        self.items.extend(new.map(|n| n.1));
    }

    /// Drops the items `gone` marks.
    pub fn remove(&mut self, gone: &[bool]) {
        let mut k = 0;
        self.items.retain(|_| {
            k += 1;
            !gone[k - 1]
        });
    }
}

impl Reg {
    /// Dwords `lo..lo + n` of `val`.
    pub fn new(val: u32, lo: u32, n: u32) -> Reg {
        Reg { val, lo, n }
    }
}

impl Item {
    /// The target's instruction `name`, which a pass inserts for the author's line `loc`.
    pub fn new(t: &Target, name: &str, args: Vec<Arg>, loc: Loc, comment: &str) -> Item {
        let op = t.op(name, args.len(), &[]).expect("the target has it");
        let what = What::Inst(Box::new(Inst::new(op, args, loc, comment)));
        Item { loc, ..what.into() }
    }
}

impl From<What> for Item {
    fn from(what: What) -> Item {
        Item {
            what,
            loc: 0,
            text: String::new(),
        }
    }
}

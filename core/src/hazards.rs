//! Hazards: what the hardware does not wait for by itself, and the
//! instructions that wait for it.
//!
//! A [`Rule`] says how far behind one instruction another must come. RDNA 4 also
//! needs `s_wait_alu` before some reads of an SGPR ([`Sgprs`]) and takes hints
//! on how far back a VALU op's inputs were made ([`Delays`]).

use std::collections::BTreeMap;

use crate::flow::{visit, Cfg, Flow, Since, Way};
use crate::ir::{meet, Arg, Field, File, Func, Inst, Item, Touch, What, EXEC, M0, VCC, VIRTUAL};
use crate::table::{FieldName, Flag, Hazards, Latencies, Op, Role, Unit};

/// The instructions to insert, each before the item at its place. `f` is
/// placed: its cells are hardware registers.
pub fn place(f: &Func, g: &Cfg) -> Vec<(usize, Item)> {
    match f.target.hazards {
        Hazards::Rdna4 => rdna4(f, g),
        Hazards::Cdna(_) => cdna(f, g),
    }
}

/// A new instruction before the item at `k`.
fn new(f: &Func, k: usize, name: &str, args: Vec<Arg>, comment: &str) -> (usize, Item) {
    (k, Item::new(f.target, name, args, f.items[k].loc, comment))
}

/// What an instruction of a stream comes too early for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Early {
    /// Its item.
    pub item: usize,
    /// The one that needs the time, where it is one.
    pub after: Option<usize>,
    /// What there must be between.
    pub needs: String,
}

/// The hazards left in a stream that has its own waits. Of the rules, those that every reading of
/// the hardware agrees on.
pub fn missing(f: &Func, g: &Cfg) -> Vec<Early> {
    let mut found = Vec::new();
    let cdna = f.target.hazards != Hazards::Rdna4;
    let rules = Rules::new(f, if cdna { &[CDNA] } else { &[RDNA4] });
    visit(g, &rules, |k, state| {
        let (left, after) = rules.need(k, state);
        if left > 0 {
            found.push(Early {
                item: k,
                after,
                needs: match cdna {
                    true => format!("{left} more wait states"),
                    false => "a VALU op that is no `v_nop`".into(),
                },
            });
        }
    });
    if !cdna {
        let masks = Masks(f);
        visit(g, &masks, |k, state| {
            if masks.need(k, state) {
                found.push(Early {
                    item: k,
                    after: None,
                    needs: "a VALU op after the write of EXEC, a `v_nop` will do,".into(),
                });
            }
        });
        let sgprs = Sgprs { f, as_llvm: true };
        visit(g, &sgprs, |k, state| {
            let waits = depctr(sgprs.need(k, state)).map(|field| format!("{field}(0)"));
            let waits = waits.collect::<Vec<_>>().join(" ");
            if !waits.is_empty() {
                let needs = format!("`s_wait_alu {waits}`");
                found.push(Early {
                    item: k,
                    after: None,
                    needs,
                });
            }
        });
    }
    found.sort_by_key(|e| e.item);
    found
}

/// The fields of `s_wait_alu` that wait for these writes of the SALU and the VALU.
fn depctr((salu, valu): (u128, u128)) -> impl Iterator<Item = FieldName> {
    let all = [
        (FieldName::DepctrVaSdst, valu & !VCC_BITS),
        (FieldName::DepctrSaSdst, salu),
        (FieldName::DepctrVaVcc, valu & VCC_BITS),
    ];
    all.into_iter().filter(|x| x.1 != 0).map(|x| x.0)
}

fn cdna(f: &Func, g: &Cfg) -> Vec<(usize, Item)> {
    let rules = Rules::new(f, &[CDNA, CAREFUL]);
    let mut out = Vec::new();
    visit(g, &rules, |k, state| {
        let left = rules.need(k, state).0;
        for passed in (0..left).step_by(16) {
            let n = (left - passed).min(16);
            out.push(new(
                f,
                k,
                "s_nop",
                vec![Arg::Int(i64::from(n) - 1)],
                "hazard",
            ));
        }
    });
    out
}

fn rdna4(f: &Func, g: &Cfg) -> Vec<(usize, Item)> {
    let (rules, sgprs) = (Rules::new(f, &[RDNA4]), Sgprs { f, as_llvm: false });
    let mut spaced = vec![false; f.items.len()];
    visit(g, &rules, |k, state| spaced[k] = rules.need(k, state).0 > 0);
    let masks = Masks(f);
    visit(g, &masks, |k, state| spaced[k] |= masks.need(k, state));
    let mut waits = vec![(0, 0); f.items.len()];
    visit(g, &sgprs, |k, state| waits[k] = sgprs.need(k, state));
    let mut out = Vec::new();
    let mut delays = Delays {
        count: [4; 2],
        made: vec![[0; 2]; VIRTUAL as usize],
    };
    for b in &g.blocks {
        delays.forget();
        for k in b.clone() {
            let Some(i) = f.inst(k) else { continue };
            if waits[k] != (0, 0) {
                let mut wait = new(f, k, "s_wait_alu", Vec::new(), "hazard");
                if let What::Inst(w) = &mut wait.1.what {
                    let zero = |field: FieldName| (field, Field::Int(0));
                    w.fields = depctr(waits[k]).map(zero).collect();
                }
                out.push(wait);
            }
            if spaced[k] {
                // The sequencer drops a `v_nop` between `v_cmpx` and a
                // permlane, so a copy of the permlane's source goes there.
                let (name, args) = match i.op.is(Flag::Permlane) {
                    true => ("v_mov_b32", vec![i.args[1].arg.clone(); 2]),
                    false => ("v_nop", Vec::new()),
                };
                let filler = new(f, k, name, args, "hazard");
                if let What::Inst(i) = &filler.1.what {
                    out.extend(delays.issue(f, k, i));
                }
                out.push(filler);
            }
            out.extend(delays.issue(f, k, i));
        }
    }
    out
}

/// The later of two instructions comes `distance` or more behind the earlier.
struct Rule {
    from: fn(&Site) -> bool,
    to: fn(&Site) -> bool,
    distance: fn(&Site, &Site) -> u32,
}

const VALU: &[Unit] = &[Unit::Valu];
const MATRIX: &[Unit] = &[Unit::Matrix];
const VECTOR: &[Unit] = &[Unit::Valu, Unit::Matrix];
const MEMORY: &[Unit] = &[Unit::Vmem, Unit::Ds];

/// Rows of: the earlier, the later, how they are linked => how far apart.
macro_rules! rules {
    ($a:ident $b:ident $($from:expr, $to:expr, $link:expr => $distance:expr;)*) => {
        &[$(Rule {
            from: |$a| $from,
            to: |$b| $to,
            distance: |$a, $b| if $link { $distance } else { 0 },
        }),*]
    };
}

/// Counted in VALU ops, `v_nop` aside (RDNA 4 ISA guide 7.2.8, 7.12.1). A
/// WMMA's result forwards to the next one's C, not to its A, B or index.
#[allow(unused_variables)]
const RDNA4: &[Rule] = rules! { a b
    a.is(Flag::Cmpx), b.is(Flag::Permlane), true => 1;
    a.on(MATRIX), b.on(MATRIX), b.reads(a, |b, t| !b.adds_into(t)) => 1;
};

/// Counted in wait states (CDNA 3 and 4 ISA guides, 4.5 and 7.6, and LLVM's
/// reading of them).
#[allow(unused_variables)]
const CDNA: &[Rule] = rules! { a b
    // SGPRs, VCC, EXEC and M0, by name.
    a.on(VALU), b.on(VECTOR), b.reads(a, |_, t| scalar(t)) => 2;
    a.on(VALU), b.is(Flag::Lane), b.reads(a, |_, t| scalar(t) && t.arg == Some(2)) => 4;
    a.on(VALU), b.is(Flag::DivFmas), b.reads(a, |_, t| t.cells.start == VCC) => 4;
    a.on(VALU), b.on(&[Unit::Vmem]), b.reads(a, |_, t| scalar(t)) => 5;
    a.is(Flag::HwReg), b.is(Flag::HwReg), true => 2;
    a.writes_m0(), !b.on(&[Unit::Smem]), b.reads(a, |_, t| t.cells.start == M0) => 1;
    // EXEC as the mask of lanes, where a pipe looks at it early.
    a.is(Flag::Cmpx), b.is(Flag::Dpp), true => 5;
    a.is(Flag::Cmpx), b.is(Flag::Lane) || b.on(MATRIX) || b.permlane(), true => 4;
    // Vector registers a VALU op writes, where they do not forward.
    a.on(VALU), b.is(Flag::Lane), b.reads(a, |_, t| t.arg == Some(1)) => 1;
    a.on(VALU), b.is(Flag::Dpp) || b.permlane(), b.reads(a, |_, _| true) => 2;
    a.is(Flag::Trans), b.on(VALU), b.reads(a, |_, _| true) => 1;
    a.half, b.on(VALU), b.touches(a) => 1;
    a.on(VALU) && !a.is(Flag::Dot), b.on(MATRIX), b.reads(a, |_, _| true) => 2;
    a.is(Flag::Dot), b.on(VALU), b.same(a) && b.reads(a, |b, t| !b.adds_into(t)) => 3;
    a.is(Flag::Dot), b.on(VALU) || b.on(MEMORY), !b.same(a) && b.touches(a) => 3;
    // What a matrix op writes, by its passes.
    a.on(MATRIX), b.on(VALU), b.touches(a) => a.lands(6, a.latencies.dgemm8);
    a.on(MATRIX), b.on(MEMORY), b.reads(a, |_, _| true) => a.lands(9, 18);
    a.on(MATRIX), b.on(MATRIX), b.reads(a, |b, t| !b.adds_into(t)) => a.lands(6, a.latencies.dgemm8);
    a.on(MATRIX), b.on(MATRIX), b.reads(a, Site::adds_into) => a.lands_in_c(b);
    a.on(MATRIX) && a.is(Flag::Double), b.on(VALU) && b.is(Flag::Double), true => 2;
    // What the earlier still reads: a matrix op its C, a store wide data.
    a.reads_c_late(), b.on(VALU) || b.on(MEMORY), b.spoils(a, 3, 1) => a.passes - 1;
    a.fixed_store() && a.on(&[Unit::Vmem]), b.on(VALU), b.spoils(a, 1, 3) || b.spoils(a, 0, 3) => 2;
};

/// What we ask for and LLVM does not, as no test on the hardware has shown that
/// less will do.
#[allow(unused_variables)]
const CAREFUL: &[Rule] = rules! { a b
    a.is(Flag::HwReg), b.on(VECTOR) || b.on(MEMORY), true => 2;
    a.on(VALU), b.on(&[Unit::Smem]), b.reads(a, |_, t| scalar(t)) => 5;
    a.on(VALU), b.is(Flag::Lane), b.reads(a, |_, _| true) => 1;
    a.is(Flag::Dot), b.on(VALU), b.same(a) && b.reads(a, |_, t| t.arg != Some(3)) => 3;
    a.fixed_store(), b.on(VALU), b.spoils(a, 1, 3) || b.spoils(a, 0, 3) => 2;
};

fn scalar(t: &Touch) -> bool {
    t.cells.start < File::V.base()
}

/// The pipe of a matrix op, by its inputs: f64, f32, or less.
#[derive(Clone, Copy, PartialEq)]
enum Pipe {
    Dgemm,
    Sgemm,
    Xdl,
}

/// An instruction as the rules see it.
struct Site {
    op: &'static Op,
    reads: Vec<Touch>,
    writes: Vec<Touch>,
    /// Of no meaning on RDNA 4, where no rule asks for them.
    latencies: Latencies,
    /// It writes half of a dword.
    half: bool,
    /// A matrix op's passes through its pipe.
    passes: u32,
    /// The operand a matrix op adds into: its destination where it reads that
    /// too, else its third source.
    accumulator: usize,
    /// How far it moves those before it back.
    moves: u32,
    /// The rules it is the earlier of, and the later of, a bit each.
    from: u32,
    to: u32,
}

impl Site {
    fn new(f: &Func, i: &Inst, tables: &[&[Rule]]) -> Site {
        let coarse = i.field(FieldName::Cbsz) >= 2 && i.field(FieldName::Blgp) >= 2;
        let halved = i.op.is(Flag::HalvesPasses) && coarse;
        // Past the sources' bits, `op_sel` has one for the half it writes.
        let high = i.fields.iter().any(|(name, value)| match value {
            Field::Bits(b) => {
                *name == FieldName::OpSel && b.len() == i.args.len() && b.ends_with(&[1])
            }
            _ => false,
        });
        // An SDWA op writes a dword (code 6) or part of one, and keeps the rest if it says so (2).
        let part = i.bits(FieldName::DstSel).is_some_and(|sel| sel != 6);
        let keeps =
            i.op.is(Flag::Partial) && i.bits(FieldName::DstUnused).is_none_or(|rest| rest == 2);
        let in_place = i.op.slots.first().is_some_and(|s| s.role == Role::RW);
        let accumulator = if in_place { 0 } else { 3 };
        let nop = i.op.is(Flag::Nop);
        let latencies = match f.target.hazards {
            Hazards::Rdna4 => Latencies::default(),
            Hazards::Cdna(latencies) => latencies,
        };
        let moves = match i.args.first().map(|a| &a.arg) {
            _ if f.target.hazards == Hazards::Rdna4 => {
                u32::from(VECTOR.contains(&i.op.unit) && !nop)
            }
            Some(Arg::Int(n)) if nop => *n as u32 + 1,
            _ => 1,
        };
        // No rule is about EXEC as the mask of lanes.
        let named = |t: &Touch| t.arg.is_some() || t.cells.start != EXEC;
        let mut site = Site {
            op: i.op,
            // What keeps part of its destination reads it.
            reads: (f.uses(i).filter(named))
                .chain(f.defs(i).filter(|_| keeps))
                .collect(),
            writes: f.defs(i).collect(),
            latencies,
            half: i.op.unit == Unit::Valu && (i.op.is(Flag::Half) || high || part),
            passes: if halved { i.op.passes / 2 } else { i.op.passes },
            accumulator,
            moves,
            from: 0,
            to: 0,
        };
        for (n, r) in tables.iter().copied().flatten().enumerate() {
            site.from |= u32::from((r.from)(&site)) << n;
            site.to |= u32::from((r.to)(&site)) << n;
        }
        site
    }

    fn is(&self, flag: Flag) -> bool {
        self.op.is(flag)
    }

    fn on(&self, units: &[Unit]) -> bool {
        units.contains(&self.op.unit)
    }

    fn permlane(&self) -> bool {
        self.is(Flag::Permlane) && self.latencies.permlane
    }

    /// A store at an offset that is no SGPR's.
    fn fixed_store(&self) -> bool {
        let offset = self.reads.iter().find(|t| t.arg == Some(3));
        self.on(MEMORY) && self.is(Flag::Store) && offset.is_none_or(|t| !scalar(t))
    }

    fn same(&self, b: &Site) -> bool {
        self.op.name == b.op.name && self.passes == b.passes
    }

    /// Whether `t` is the operand it adds into, a matrix op's C.
    fn adds_into(&self, t: &Touch) -> bool {
        t.arg == Some(self.accumulator)
    }

    /// Whether it reads what `a` writes, as one of these.
    fn reads(&self, a: &Site, which: fn(&Site, &Touch) -> bool) -> bool {
        let mut reads = self.reads.iter().filter(|t| which(self, t));
        reads.any(|t| a.writes.iter().any(|w| meet(&w.cells, &t.cells)))
    }

    fn touches(&self, a: &Site) -> bool {
        let meets = |t: &Touch| a.writes.iter().any(|w| meet(&w.cells, &t.cells));
        self.reads.iter().chain(&self.writes).any(meets)
    }

    /// Whether it writes over operand `arg` of `a`, if that has `n` dwords.
    fn spoils(&self, a: &Site, arg: usize, n: usize) -> bool {
        let mut read = a
            .reads
            .iter()
            .filter(|t| t.arg == Some(arg) && t.cells.len() >= n);
        read.any(|t| self.writes.iter().any(|w| meet(&w.cells, &t.cells)))
    }

    fn writes_m0(&self) -> bool {
        self.writes.iter().any(|t| t.cells.start == M0)
    }

    /// An XDL op with a C of its own, not one it adds into in place.
    fn reads_c_late(&self) -> bool {
        self.on(MATRIX) && self.pipe() == Pipe::Xdl && self.accumulator == 3
    }

    fn pipe(&self) -> Pipe {
        match () {
            _ if self.is(Flag::Double) => Pipe::Dgemm,
            _ if self.is(Flag::Sgemm) => Pipe::Sgemm,
            _ => Pipe::Xdl,
        }
    }

    /// How much later an XDL op's result is there than its passes say: the shortest ops are on time.
    fn late(&self) -> u32 {
        match self.passes {
            2 => 0,
            _ => self.latencies.xdl_extra,
        }
    }

    /// When a matrix op's result is in the registers. A DGEMM has 4 passes or 8, and its time for each
    /// is given.
    fn lands(&self, dgemm4: u32, dgemm8: u32) -> u32 {
        match self.pipe() {
            Pipe::Xdl => self.passes + 3 + self.late(),
            Pipe::Sgemm => self.passes + 2,
            Pipe::Dgemm if self.passes == 4 => dgemm4,
            Pipe::Dgemm => dgemm8,
        }
    }

    /// When it is there for matrix op `b` to add into. The same op may follow
    /// at once, but for the shortest.
    fn lands_in_c(&self, b: &Site) -> u32 {
        let whole = |t: &&Touch| self.writes.iter().any(|w| w.cells == t.cells);
        let whole = b.reads.iter().filter(|t| b.adds_into(t)).any(|t| whole(&t));
        let forwarded = match self.passes {
            2 => 2,
            4 if self.pipe() == Pipe::Dgemm && b.pipe() == Pipe::Dgemm && b.passes == 4 => 4,
            _ => 0,
        };
        let part = match (self.pipe(), b.pipe()) {
            // (Here the shortest are late too.)
            (Pipe::Xdl, Pipe::Xdl) => self.passes + 1 + self.latencies.xdl_extra,
            (Pipe::Xdl, _) => self.passes + 1 + self.late(),
            (_, Pipe::Xdl) => 0,
            (Pipe::Sgemm, _) => self.passes,
            (Pipe::Dgemm, _) if self.passes == 4 => 4,
            (Pipe::Dgemm, _) => self.latencies.dgemm8_in_c,
        };
        match whole {
            true if self.same(b) => forwarded,
            true => part.max(forwarded),
            false => part,
        }
    }
}

/// The spacing a table of rules asks for. A state is the instructions passed
/// and how far back each is on the shortest path, spacing included.
struct Rules {
    rules: Vec<&'static Rule>,
    sites: Vec<Option<Site>>,
}

/// No rule asks for more.
const WINDOW: u32 = 20;

impl Rules {
    fn new(f: &Func, tables: &[&'static [Rule]]) -> Rules {
        let site = |k| Some(Site::new(f, f.inst(k)?, tables));
        let sites = (0..f.items.len()).map(site).collect();
        let rules = tables.iter().copied().flatten().collect();
        Rules { rules, sites }
    }

    /// How much further back what came before item `k` must be, and the one furthest from it.
    fn need(&self, k: usize, state: &Since) -> (u32, Option<usize>) {
        let Some(b) = &self.sites[k] else {
            return (0, None);
        };
        let short = |(p, back): (usize, u32)| {
            let a = self.sites[p].as_ref().expect("an instruction");
            let both = |n: &usize| (a.from & b.to) >> n & 1 == 1;
            let rules = (0..self.rules.len()).filter(both);
            let distance = rules.map(|n| (self.rules[n].distance)(a, b)).max();
            (distance.unwrap_or(0).saturating_sub(back), Some(p))
        };
        state.iter().map(short).max().unwrap_or((0, None))
    }
}

impl Flow for Rules {
    type State = Since;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Since {
        Since::default()
    }

    fn join(&self, into: &mut Since, from: &Since, _: bool) -> bool {
        into.sooner(from)
    }

    fn step(&self, k: usize, state: &mut Since) {
        let Some(site) = &self.sites[k] else { return };
        let moved = self.need(k, state).0 + site.moves;
        state.pass(moved);
        if state.reaches(WINDOW) {
            state.retain(|_, back| back < WINDOW);
        }
        if site.from != 0 {
            state.insert(k);
        }
    }
}

/// RDNA 4: where a scalar op writes EXEC between two matrix ops with the same A, B and C and no
/// VALU op stands between them, not even a `v_nop`, the second spoils registers in lanes that were
/// off (seen on a chip, `tests/hw/wmma.py`; no guide and not LLVM says so).
struct Masks<'a>(&'a Func);

impl Masks<'_> {
    /// The operands A, B and C of item `k`, if it is a matrix op.
    fn operands(&self, k: usize) -> Option<[&Arg; 3]> {
        let i = self.0.inst(k).filter(|i| i.op.unit == Unit::Matrix)?;
        let c = if i.op.slots[0].role == Role::RW { 0 } else { 3 };
        Some([1, 2, c].map(|n| &i.args[n].arg))
    }

    fn need(&self, k: usize, state: &BTreeMap<usize, bool>) -> bool {
        let same = |a| self.operands(k).is_some() && self.operands(k) == self.operands(a);
        state.iter().any(|(&a, &written)| written && same(a))
    }
}

impl Flow for Masks<'_> {
    /// The matrix op that is the last VALU op, on each path, and whether EXEC was written since.
    type State = BTreeMap<usize, bool>;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Self::State {
        BTreeMap::new()
    }

    fn join(&self, into: &mut Self::State, from: &Self::State, _: bool) -> bool {
        let old = into.clone();
        for (&a, &written) in from {
            *into.entry(a).or_default() |= written;
        }
        *into != old
    }

    fn step(&self, k: usize, state: &mut Self::State) {
        let Some(i) = self.0.inst(k) else { return };
        if VECTOR.contains(&i.op.unit) {
            state.clear();
            state.extend((i.op.unit == Unit::Matrix).then_some((k, false)));
        } else if self.0.defs(i).any(|t| t.cells.start == EXEC) {
            state.values_mut().for_each(|written| *written = true);
        }
    }
}

/// VCC in a mask of cells.
const VCC_BITS: u128 = 3 << VCC;

/// RDNA 4's SGPRs. Once a VALU op has read a pair of them, a later write of the
/// pair is not seen by the next read: `s_wait_alu` waits for it. As masks of
/// the scalar cells below M0.
#[derive(Clone, Copy, Default, PartialEq)]
struct Pending {
    /// Pairs a VALU op has read on some path.
    read: u128,
    /// Those one has read on every path.
    always: u128,
    /// Written by an SALU op and not waited for.
    salu: u128,
    /// Written by a VALU op and not waited for.
    valu: u128,
}

struct Sgprs<'a> {
    f: &'a Func,
    /// Whether to take LLVM's word, which no hardware test has confirmed: that SMEM and buffer ops
    /// wait for every write, and an SALU read for the VALU's if on some path a VALU op has read
    /// its pair.
    as_llvm: bool,
}

impl Sgprs<'_> {
    /// The SALU's writes and the VALU's that item `k` must wait for. One wait
    /// ends all of the SALU's, VCC's of the VALU's, or the others of those.
    fn need(&self, k: usize, state: &Pending) -> (u128, u128) {
        let Some((i, valu)) = self.alu(k) else {
            return (0, 0);
        };
        let read = mask(self.f.uses(i));
        let salu = if state.salu & read != 0 { !0 } else { 0 };
        let by_valu = if valu { state.valu & read } else { 0 };
        (salu, wide(by_valu))
    }

    /// The instruction at `k` and whether it is a VALU op, if it is an ALU op.
    fn alu(&self, k: usize) -> Option<(&Inst, bool)> {
        let i = self.f.inst(k)?;
        let valu = VECTOR.contains(&i.op.unit);
        (valu || i.op.unit == Unit::Salu).then_some((i, valu))
    }
}

/// VCC and the other SGPRs, each whole where `m` has any of it.
fn wide(m: u128) -> u128 {
    let part = |p| if m & p != 0 { p } else { 0 };
    part(VCC_BITS) | part(!VCC_BITS)
}

fn mask(touches: impl Iterator<Item = Touch>) -> u128 {
    let cells = touches.flat_map(|t| t.cells);
    cells.filter(|&c| c < M0 - 1).fold(0, |m, c| m | 1 << c)
}

impl Flow for Sgprs<'_> {
    type State = Pending;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Pending {
        Pending::default()
    }

    fn join(&self, into: &mut Pending, from: &Pending, _: bool) -> bool {
        let old = *into;
        into.read |= from.read;
        into.always &= from.always;
        into.salu |= from.salu;
        into.valu |= from.valu;
        *into != old
    }

    fn step(&self, k: usize, state: &mut Pending) {
        let Some((i, valu)) = self.alu(k) else {
            let buffer = |i: &Inst| i.op.unit == Unit::Vmem && !i.op.is(Flag::Flat);
            let commits = |i: &Inst| i.op.unit == Unit::Smem || buffer(i);
            if self.as_llvm && self.f.inst(k).is_some_and(commits) {
                (state.salu, state.valu) = (0, 0);
            }
            return;
        };
        // An `s_wait_alu` of the stream's own.
        let waited = |field| if i.bits(field) == Some(0) { !0 } else { 0 };
        let vcc = waited(FieldName::DepctrVaVcc) & VCC_BITS;
        state.salu &= !waited(FieldName::DepctrSaSdst);
        state.valu &= !(waited(FieldName::DepctrVaSdst) & !VCC_BITS | vcc);
        let (salu, valu_made) = self.need(k, state);
        state.salu &= !salu;
        state.valu &= !valu_made;
        let read = mask(self.f.uses(i));
        let low = (read | (read >> 1)) & (u128::MAX / 3);
        let pairs = low | (low << 1);
        if valu {
            state.read |= pairs;
            state.always |= pairs;
        } else {
            // An SALU read of a pair a VALU op has read waits for the VALU's
            // writes by itself. (One to wait for says that its own pair was.)
            let seen = if self.as_llvm {
                state.read
            } else {
                state.always
            };
            state.valu &= !(wide(seen & read) | pairs);
        }
        let written = mask(self.f.defs(i)) & state.read;
        let (own, other) = match valu {
            true => (&mut state.valu, &mut state.salu),
            false => (&mut state.salu, &mut state.valu),
        };
        *own |= written;
        *other &= !(written & VCC_BITS);
    }
}

/// How many VALU ops ago, and transcendental ops ago, each register was made,
/// for `s_delay_alu`.
struct Delays {
    /// The VALU ops and the transcendental ops issued.
    count: [u32; 2],
    /// Per cell, `count` when a VALU op, or a transcendental, made it.
    made: Vec<[u32; 2]>,
}

/// How far back each kind of a hint reaches, and the code of its first.
const REACH: [(u32, i64, &str); 2] = [(4, 1, "VALU_DEP"), (3, 5, "TRANS32_DEP")];

impl Delays {
    /// Everything made so far is ready.
    fn forget(&mut self) {
        self.count = self.count.map(|n| n + 4);
    }

    /// Issues `i`; the hint it needs before it.
    fn issue(&mut self, f: &Func, k: usize, i: &Inst) -> Option<(usize, Item)> {
        let (trans, mut hint) = (i.op.is(Flag::Trans), None);
        if i.op.is(Flag::Wait) {
            self.forget();
        }
        if VECTOR.contains(&i.op.unit) {
            // What the op implies is VCC, or EXEC, which no hint is for.
            let hinted = |t: &Touch| t.arg.is_some() || t.cells.start == VCC;
            let (mut value, mut text) = (0, Vec::new());
            for (kind, (reach, code, name)) in REACH.into_iter().enumerate() {
                let cells = f.uses(i).filter(hinted).flat_map(|t| t.cells);
                let back = cells.map(|c| self.count[kind] + 1 - self.made[c as usize][kind]);
                if let Some(back) = back.min().filter(|&n| n <= reach) {
                    value |= (code + i64::from(back) - 1) << (7 * text.len());
                    text.push(format!("instid{}({name}_{back})", text.len()));
                }
            }
            let args = vec![Arg::Int(value)];
            hint = (value != 0).then(|| new(f, k, "s_delay_alu", args, &text.join(" | ")));
            self.count[0] += 1;
            self.count[1] += u32::from(trans);
        }
        let made = match i.op.unit {
            Unit::Valu if trans => [0, self.count[1]],
            Unit::Valu => [self.count[0], 0],
            _ => [0; 2],
        };
        f.defs(i)
            .flat_map(|t| t.cells)
            .for_each(|c| self.made[c as usize] = made);
        hint
    }
}

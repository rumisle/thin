//! Hazards: what the hardware does not wait for by itself, and the
//! instructions that wait for it.
//!
//! A [`Rule`] says how far behind one instruction another must come. RDNA 4 also
//! needs `s_wait_alu` before some reads of an SGPR ([`Sgprs`]) and takes hints
//! on how far back a VALU op's inputs were made ([`Delays`]).

use crate::flow::{visit, Cfg, Flow, Way};
use crate::ir::{meet, Arg, Field, File, Func, Inst, Item, Touch, What, EXEC, M0, VCC, VIRTUAL};
use crate::table::{Flag, Hazards, Op, Role, Unit};

/// The instructions to insert, each before the item at its place. `f` is
/// placed: its cells are hardware registers.
pub fn place(f: &Func, g: &Cfg) -> Vec<(usize, Item)> {
    match f.target.hazards {
        Hazards::Rdna4 => rdna4(f, g),
        Hazards::Cdna3 | Hazards::Cdna4 => cdna(f, g),
    }
}

/// A new instruction before the item at `k`.
fn new(f: &Func, k: usize, name: &str, args: Vec<Arg>, comment: &str) -> (usize, Item) {
    (k, Item::inst(f.target, name, args, f.items[k].loc, comment))
}

fn cdna(f: &Func, g: &Cfg) -> Vec<(usize, Item)> {
    let rules = Rules::new(f, CDNA);
    let mut out = Vec::new();
    visit(g, &rules, |k, state| {
        let left = rules.need(k, state);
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
    let (rules, sgprs) = (Rules::new(f, RDNA4), Sgprs { f });
    let mut spaced = vec![false; f.items.len()];
    visit(g, &rules, |k, state| spaced[k] = rules.need(k, state) > 0);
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
            let (salu, valu) = waits[k];
            if (salu, valu) != (0, 0) {
                let fields = [
                    ("depctr_va_sdst", valu & !VCC_BITS),
                    ("depctr_sa_sdst", salu),
                    ("depctr_va_vcc", valu & VCC_BITS),
                ];
                let mut wait = new(f, k, "s_wait_alu", Vec::new(), "hazard");
                if let What::Inst(w) = &mut wait.1.what {
                    let waited = fields.iter().filter(|x| x.1 != 0);
                    w.fields = waited.map(|x| (x.0.to_owned(), Field::Int(0))).collect();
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

/// The later of two instructions comes `apart` or more behind the earlier.
struct Rule {
    from: fn(&Site) -> bool,
    to: fn(&Site) -> bool,
    apart: fn(&Site, &Site) -> u32,
}

/// Rows of: the earlier, the later, how they are linked => how far apart.
macro_rules! rules {
    ($a:ident $b:ident $($from:expr, $to:expr, $link:expr => $apart:expr;)*) => {
        &[$(Rule {
            from: |$a| $from,
            to: |$b| $to,
            apart: |$a, $b| if $link { $apart } else { 0 },
        }),*]
    };
}

/// Counted in VALU ops, `v_nop` aside (RDNA 4 ISA guide 7.2.8, 7.12.1). A
/// WMMA's result forwards to the next one's C, not to its A, B or index.
#[allow(unused_variables)]
const RDNA4: &[Rule] = rules! { a b
    a.is(Flag::Cmpx), b.is(Flag::Permlane), true => 1;
    a.matrix(), b.matrix(), b.reads(a, Site::no_c) => 1;
};

/// Counted in wait states (CDNA 3 and 4 ISA guides, 4.5 and 7.6, and LLVM's
/// reading of them). Four ask for more than LLVM does, as no test on the
/// hardware has shown that less will do: a scalar before SMEM, a VGPR before
/// `v_writelane`, a dot product into itself, the data of an LDS store.
#[allow(unused_variables)]
const CDNA: &[Rule] = rules! { a b
    // SGPRs, VCC, EXEC and M0, by name.
    a.valu(), b.valu() || b.matrix(), b.reads(a, Site::scalar) => 2;
    a.valu(), b.is(Flag::Lane), b.reads(a, Site::lane) => 4;
    a.valu(), b.is(Flag::DivFmas), b.reads(a, Site::vcc) => 4;
    a.valu(), b.unit(Unit::Vmem) || b.unit(Unit::Smem), b.reads(a, Site::scalar) => 5;
    a.is(Flag::HwReg), b.is(Flag::HwReg) || b.vector() || b.memory(), true => 2;
    a.writes_m0(), !b.unit(Unit::Smem), b.reads(a, Site::m0) => 1;
    // EXEC as the mask of lanes, where a pipe looks at it early.
    a.is(Flag::Cmpx), b.is(Flag::Dpp), true => 5;
    a.is(Flag::Cmpx), b.is(Flag::Lane) || b.matrix() || b.permlane(), true => 4;
    // Vector registers a VALU op writes, where they do not forward.
    a.valu(), b.is(Flag::Lane), b.reads(a, Site::any) => 1;
    a.valu(), b.is(Flag::Dpp) || b.permlane(), b.reads(a, Site::any) => 2;
    a.is(Flag::Trans), b.valu(), b.reads(a, Site::any) => 1;
    a.half, b.valu(), b.touches(a) => 1;
    a.valu() && !a.is(Flag::Dot), b.matrix(), b.reads(a, Site::any) => 2;
    a.is(Flag::Dot), b.valu(), b.same(a) && b.reads(a, Site::no_src2) => 3;
    a.is(Flag::Dot), b.valu() || b.memory(), !b.same(a) && b.touches(a) => 3;
    // What a matrix op writes, by its passes.
    a.matrix(), b.valu(), b.touches(a) => a.lands(6, 11, 19);
    a.matrix(), b.memory(), b.reads(a, Site::any) => a.lands(9, 18, 18);
    a.matrix(), b.matrix(), b.reads(a, Site::no_c) => a.lands(6, 11, 19);
    a.matrix(), b.matrix(), b.reads(a, Site::c) => a.lands_in_c(b);
    a.matrix() && a.is(Flag::Double), b.valu() && b.is(Flag::Double), true => 2;
    // What the earlier still reads: a matrix op its C, a store wide data.
    a.reads_c_late(), b.valu() || b.memory(), b.spoils(a, 3, 1) => a.passes - 1;
    a.fixed_store(), b.valu(), b.spoils(a, 1, 3) || b.spoils(a, 0, 3) => 2;
};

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
    hazards: Hazards,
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
    fn new(f: &Func, i: &Inst, table: &[Rule]) -> Site {
        let coarse = i.field("cbsz") >= 2 && i.field("blgp") >= 2;
        let halved = i.op.is(Flag::HalvesPasses) && coarse;
        // Past the sources' bits, `op_sel` has one for the half it writes.
        let high = i.fields.iter().any(|(name, value)| match value {
            Field::Bits(b) => name == "op_sel" && b.len() == i.args.len() && b.ends_with(&[1]),
            _ => false,
        });
        let in_place = i.op.slots.first().is_some_and(|s| s.role == Role::RW);
        let accumulator = if in_place { 0 } else { 3 };
        let nop = i.op.is(Flag::Nop);
        let moves = match i.args.first().map(|a| &a.arg) {
            _ if f.target.hazards == Hazards::Rdna4 => u32::from(vector(i) && !nop),
            Some(Arg::Int(n)) if nop => *n as u32 + 1,
            _ => 1,
        };
        // No rule is about EXEC as the mask of lanes.
        let named = |t: &Touch| t.arg.is_some() || t.cells.start != EXEC;
        let mut site = Site {
            op: i.op,
            // What keeps part of its destination reads it.
            reads: (f.uses(i).filter(named))
                .chain(f.defs(i).filter(|_| i.op.is(Flag::Partial)))
                .collect(),
            writes: f.defs(i).collect(),
            hazards: f.target.hazards,
            half: i.op.unit == Unit::Valu && (i.op.is(Flag::Half) || high),
            passes: if halved { i.op.passes / 2 } else { i.op.passes },
            accumulator,
            moves,
            from: 0,
            to: 0,
        };
        for (n, r) in table.iter().enumerate() {
            site.from |= u32::from((r.from)(&site)) << n;
            site.to |= u32::from((r.to)(&site)) << n;
        }
        site
    }

    fn is(&self, flag: Flag) -> bool {
        self.op.is(flag)
    }

    fn unit(&self, unit: Unit) -> bool {
        self.op.unit == unit
    }

    fn valu(&self) -> bool {
        self.unit(Unit::Valu)
    }

    fn matrix(&self) -> bool {
        self.unit(Unit::Matrix)
    }

    fn vector(&self) -> bool {
        self.valu() || self.matrix()
    }

    fn memory(&self) -> bool {
        self.unit(Unit::Vmem) || self.unit(Unit::Ds)
    }

    fn permlane(&self) -> bool {
        self.is(Flag::Permlane) && self.hazards == Hazards::Cdna4
    }

    /// A store at an offset that is no SGPR's.
    fn fixed_store(&self) -> bool {
        let offset = self.reads.iter().find(|t| t.arg == Some(3));
        self.memory() && self.is(Flag::Store) && offset.is_none_or(|t| !self.scalar(t))
    }

    fn same(&self, b: &Site) -> bool {
        self.op.name == b.op.name && self.passes == b.passes
    }

    fn any(&self, _: &Touch) -> bool {
        true
    }

    fn scalar(&self, t: &Touch) -> bool {
        t.cells.start < File::V.base()
    }

    fn vcc(&self, t: &Touch) -> bool {
        t.cells.start == VCC
    }

    fn m0(&self, t: &Touch) -> bool {
        t.cells.start == M0
    }

    /// The lane an SGPR gives.
    fn lane(&self, t: &Touch) -> bool {
        self.scalar(t) && t.arg == Some(2)
    }

    fn c(&self, t: &Touch) -> bool {
        t.arg == Some(self.accumulator)
    }

    fn no_src2(&self, t: &Touch) -> bool {
        t.arg != Some(3)
    }

    fn no_c(&self, t: &Touch) -> bool {
        !self.c(t)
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
        self.matrix() && self.pipe() == Pipe::Xdl && self.accumulator == 3
    }

    fn pipe(&self) -> Pipe {
        match () {
            _ if self.is(Flag::Double) => Pipe::Dgemm,
            _ if self.is(Flag::Sgemm) => Pipe::Sgemm,
            _ => Pipe::Xdl,
        }
    }

    /// CDNA 4's XDL pipe is a state later, but for its shortest ops.
    fn late(&self) -> u32 {
        u32::from(self.hazards == Hazards::Cdna4 && self.passes != 2)
    }

    /// When a matrix op's result is in the registers: a DGEMM's of 4 passes, of
    /// 8 on CDNA 3 and on CDNA 4 as given.
    fn lands(&self, four: u32, eight: u32, eight4: u32) -> u32 {
        match (self.pipe(), self.hazards) {
            (Pipe::Xdl, _) => self.passes + 3 + self.late(),
            (Pipe::Sgemm, _) => self.passes + 2,
            _ if self.passes == 4 => four,
            (_, Hazards::Cdna4) => eight4,
            _ => eight,
        }
    }

    /// When it is there for matrix op `b` to add into. The same op may follow
    /// at once, but for the shortest.
    fn lands_in_c(&self, b: &Site) -> u32 {
        let whole = |t: &&Touch| self.writes.iter().any(|w| w.cells == t.cells);
        let whole = b.reads.iter().filter(|t| b.c(t)).any(|t| whole(&t));
        let forwarded = match self.passes {
            2 => 2,
            4 if self.pipe() == Pipe::Dgemm && b.pipe() == Pipe::Dgemm && b.passes == 4 => 4,
            _ => 0,
        };
        let cdna4 = u32::from(self.hazards == Hazards::Cdna4);
        let part = match (self.pipe(), b.pipe()) {
            (Pipe::Xdl, Pipe::Xdl) => self.passes + 1 + cdna4,
            (Pipe::Xdl, _) => self.passes + 1 + self.late(),
            (_, Pipe::Xdl) => 0,
            (Pipe::Sgemm, _) => self.passes,
            (Pipe::Dgemm, _) if self.passes == 4 => 4,
            (Pipe::Dgemm, _) => 9 + 8 * cdna4,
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
    table: &'static [Rule],
    sites: Vec<Option<Site>>,
}

/// No rule asks for more.
const WINDOW: u32 = 20;

impl Rules {
    fn new(f: &Func, table: &'static [Rule]) -> Rules {
        let site = |k| Some(Site::new(f, f.inst(k)?, table));
        let sites = (0..f.items.len()).map(site).collect();
        Rules { table, sites }
    }

    /// How much further back what came before item `k` must be.
    fn need(&self, k: usize, state: &[(usize, u32)]) -> u32 {
        let Some(b) = &self.sites[k] else { return 0 };
        let short = |&(p, back): &(usize, u32)| {
            let a = self.sites[p].as_ref().expect("an instruction");
            let both = |n: &usize| (a.from & b.to) >> n & 1 == 1;
            let rules = (0..self.table.len()).filter(both);
            let apart = rules.map(|n| (self.table[n].apart)(a, b)).max();
            apart.unwrap_or(0).saturating_sub(back)
        };
        state.iter().map(short).max().unwrap_or(0)
    }
}

fn vector(i: &Inst) -> bool {
    matches!(i.op.unit, Unit::Valu | Unit::Matrix)
}

impl Flow for Rules {
    type State = Vec<(usize, u32)>;
    const WAY: Way = Way::Forward;

    fn boundary(&self) -> Self::State {
        Vec::new()
    }

    fn join(&self, into: &mut Self::State, from: &Self::State, _: bool) -> bool {
        let mut changed = false;
        for &(p, back) in from {
            match into.iter_mut().find(|x| x.0 == p) {
                Some(x) if x.1 <= back => continue,
                Some(x) => x.1 = back,
                None => into.push((p, back)),
            }
            changed = true;
        }
        changed
    }

    fn step(&self, k: usize, state: &mut Self::State) {
        let Some(site) = &self.sites[k] else { return };
        let moved = self.need(k, state) + site.moves;
        state.retain_mut(|(p, back)| {
            *back += moved;
            *back < WINDOW && *p != k
        });
        if site.from != 0 {
            state.push((k, 0));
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
    /// Pairs a VALU op has read.
    read: u128,
    /// Written by an SALU op and not waited for.
    salu: u128,
    /// Written by a VALU op and not waited for.
    valu: u128,
}

struct Sgprs<'a> {
    f: &'a Func,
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
    /// (By LLVM, SMEM and buffer ops wait for every write too. No hardware test
    /// has confirmed it.)
    fn alu(&self, k: usize) -> Option<(&Inst, bool)> {
        let i = self.f.inst(k)?;
        match i.op.unit {
            Unit::Valu | Unit::Matrix => Some((i, true)),
            Unit::Salu => Some((i, false)),
            _ => None,
        }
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
        into.salu |= from.salu;
        into.valu |= from.valu;
        *into != old
    }

    fn step(&self, k: usize, state: &mut Pending) {
        let Some((i, valu)) = self.alu(k) else { return };
        let (salu, valu_made) = self.need(k, state);
        state.salu &= !salu;
        state.valu &= !valu_made;
        let read = mask(self.f.uses(i));
        if valu {
            let low = (read | (read >> 1)) & (u128::MAX / 3);
            state.read |= low | (low << 1);
        } else {
            // An SALU read waits for the VALU's writes by itself.
            state.valu &= !wide(state.read & read);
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
        if vector(i) {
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

//! Hazards: what each instruction needs before it, putting
//! the needs into the stream, and the clear check.

mod rules;

use std::sync::Arc;

use thin_ir::{Attr, Diag, DiagClass, FieldId, FieldValue, Imm, Instr, Operand, Part, Snapshot};
use thin_target::{Target, WaitCounts};

pub use rules::{
    elapsed, Dep, DynamicStates, Engine, Pair, Rule, Side, States, Test, Timing, UNIT,
};

use crate::need::{delay_text, Need, Valu};

/// A target's hazard model: wait-state rules and an own
/// pass. The passes define it; a target instance implements it.
pub trait HazardModel: Sync {
    /// The wait-state rules.
    fn rules(&self) -> &[Rule] {
        &[]
    }

    /// The target's own pass: one need per instruction, states 0;
    /// none for a target without one.
    fn pass(&self, s: &Snapshot) -> Option<Vec<Need>> {
        let _ = s;
        None
    }

    /// Why the model cannot judge the program (a mode it does not track),
    /// if it cannot: a check of foreign code then says "not checked".
    fn unmodelled(&self, s: &Snapshot) -> Option<String> {
        let _ = s;
        None
    }
}

/// A hardware bound of a rule match, for one register dword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// Measured on the target: a read with fewer wait states before it
    /// gets the value from before the write (or, for a late read, the
    /// later write's value).
    Measured(u32),
    /// Not measured: the rule's own states (LLVM's reading), as a bound
    /// the hardware may or may not need.
    Unmeasured(u32),
}

impl Bound {
    /// Its wait states.
    pub fn states(self) -> u32 {
        match self {
            Bound::Measured(n) | Bound::Unmeasured(n) => n,
        }
    }
}

/// What a rule match does to data when the hardware's bound is not met.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// The later instruction reads registers the earlier one writes: it
    /// reads their value from before that write.
    Read,
    /// The earlier instruction reads registers late (a matrix op's SrcC)
    /// that the later one overwrites: the earlier one reads the new value.
    LateRead,
    /// No register dataflow modelled (a WAW, a mode or pipeline hazard).
    None,
}

/// A target's hardware bounds for its wait-state rules: what its hardware
/// needs, measured, where that is known ([`Bound::Measured`]); else the
/// rule's own states, marked unmeasured.
pub trait HwBounds: Sync {
    /// Instruction `i`'s timing on the hardware (`bytes`: its encoding's
    /// length) where known; else one wait state (`s_nop N` N + 1).
    fn timing(&self, s: &Snapshot, i: &Instr, bytes: Option<u32>) -> Option<Timing> {
        let _ = (s, i, bytes);
        None
    }

    /// The bound of rule `rule` (asking `states`) between `prev` and `cur`
    /// for dword `d` of the register range `range` (the earlier
    /// instruction's def for a [`Effect::Read`], its SrcC for a
    /// [`Effect::LateRead`]; none for [`Effect::None`]).
    fn bound(
        &self,
        s: &Snapshot,
        rule: &Rule,
        prev: &Instr,
        cur: &Instr,
        range: Option<((char, u32, u32), u32)>,
        states: u32,
    ) -> Bound {
        let _ = (s, rule, prev, cur, range);
        Bound::Unmeasured(states)
    }
}

/// The bounds of a target with none measured.
pub struct Unmeasured;

impl HwBounds for Unmeasured {}

/// A rule match judged against the hardware's bounds ([`hw_pairs`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HwPair {
    /// The match.
    pub pair: Pair,
    /// Its rule's name.
    pub rule: &'static str,
    /// What missing states do.
    pub effect: Effect,
    /// The register dwords concerned ((file, physical index): `v`, `a`,
    /// `s`, or `p` for a named register) with each one's bound; a match
    /// without register dataflow has one entry, file `-`.
    pub dwords: Vec<((char, u32), Bound)>,
}

impl HwPair {
    /// Whether the states between on the path with the fewest leave some
    /// dword inside its bound: Some(true) a measured one, Some(false) every
    /// measured one met (or none concerned, the match's bound measured),
    /// None when only unmeasured bounds decide.
    pub fn inside(&self) -> Option<bool> {
        let measured = |b: &Bound| matches!(b, Bound::Measured(_));
        let short = |b: &Bound| self.pair.hw_dist < b.states() * UNIT;
        if (self.dwords.iter()).any(|(_, b)| measured(b) && short(b)) {
            return Some(true);
        }
        if !self.dwords.is_empty() && self.dwords.iter().all(|(_, b)| measured(b)) {
            return Some(false);
        }
        None
    }

    /// The largest bound among its dwords.
    pub fn most(&self) -> Option<Bound> {
        (self.dwords.iter().map(|d| d.1)).max_by_key(|b| b.states())
    }
}

/// An instruction's timing by the rules' count: one wait state, `s_nop N`
/// N + 1.
pub fn default_timing(i: &Instr) -> Timing {
    let states = match (i.form().op.as_str(), i.ops().first()) {
        (
            "s_nop",
            Some(Operand::Imm(Imm {
                value: thin_ir::ImmValue::Int(n),
                ..
            })),
        ) => *n as u32 + 1,
        _ => 1,
    };
    Timing {
        cost: states * UNIT,
        passes: 0,
    }
}

/// Instruction `i`'s timing by `bounds`, else [`default_timing`].
pub fn timing_of(bounds: &dyn HwBounds, s: &Snapshot, i: &Instr, bytes: Option<u32>) -> Timing {
    bounds
        .timing(s, i, bytes)
        .unwrap_or_else(|| default_timing(i))
}

/// Every rule match of the stream within the rule's reach on some path
/// ([`Engine::pairs`]), with the registers it concerns and the hardware's
/// bound for each; `bytes` gives instruction k's encoding length.
pub fn hw_pairs(
    s: &Snapshot,
    model: &dyn HazardModel,
    bounds: &dyn HwBounds,
    bytes: &dyn Fn(usize) -> Option<u32>,
) -> Vec<HwPair> {
    let e = Engine::new(s, model.rules());
    let cost = |k: usize| timing_of(bounds, s, &s.instrs()[k], bytes(k));
    let rules = model.rules();
    let ins = s.instrs();
    let hit =
        |a: (char, u32, u32), b: (char, u32, u32)| a.0 == b.0 && a.1 < b.1 + b.2 && b.1 < a.1 + a.2;
    (e.pairs(&cost).into_iter())
        .map(|p| {
            let rule = &rules[p.rule];
            let (prev, cur) = (&ins[p.prev], &ins[p.cur]);
            // The ranges whose dwords the match concerns: (range, dword).
            let (effect, ranges) = match rule.dep {
                Dep::WritesSrcC => {
                    let defs = e.def_extents(cur);
                    let c = e.src_c_extent(prev);
                    (
                        Effect::LateRead,
                        c.map(|c| (c, defs)).into_iter().collect::<Vec<_>>(),
                    )
                }
                Dep::Waw | Dep::WritesWideData => (Effect::None, Vec::new()),
                _ => {
                    let uses = e.use_extents(cur);
                    let defs = e.def_extents(prev);
                    let r: Vec<_> = defs.into_iter().map(|d| (d, uses.clone())).collect();
                    (Effect::Read, r)
                }
            };
            let mut dwords = Vec::new();
            for (range, others) in &ranges {
                for d in 0..range.2 {
                    let one = (range.0, range.1 + d, 1);
                    if others.iter().any(|&o| hit(one, o)) {
                        let b = bounds.bound(s, rule, prev, cur, Some((*range, d)), p.states);
                        dwords.push(((range.0, range.1 + d), b));
                    }
                }
            }
            let effect = if dwords.is_empty() {
                Effect::None
            } else {
                effect
            };
            if dwords.is_empty() {
                // a match without register dataflow: one bound for it
                let b = bounds.bound(s, rule, prev, cur, None, p.states);
                return HwPair {
                    pair: p,
                    rule: rule.name,
                    effect,
                    dwords: vec![(('-', 0), b)],
                };
            }
            HwPair {
                pair: p,
                rule: rule.name,
                effect,
                dwords,
            }
        })
        .collect()
}

/// The number of wait fields of a target.
pub fn fields(t: &Target) -> usize {
    t.wait_fields().len()
}

/// Per instruction, its need: the wait states of joined with the
/// target pass's need.
pub fn needs(s: &Snapshot, model: &dyn HazardModel) -> Vec<Need> {
    let n = fields(s.target());
    let states = Engine::new(s, model.rules()).wait_state_needs();
    let mut out: Vec<Need> = states
        .into_iter()
        .map(|states| Need {
            states,
            ..Need::empty(n)
        })
        .collect();
    if let Some(pass) = model.pass(s) {
        out.iter_mut().zip(&pass).for_each(|(a, b)| *a = a.join(b));
    }
    out
}

/// The stream without the instructions the hazard pass placed.
pub fn strip(instrs: &[Arc<Instr>]) -> Vec<Arc<Instr>> {
    instrs
        .iter()
        .filter(|i| !i.attrs().hazard)
        .cloned()
        .collect()
}

/// An instruction the hazard pass places, marked and commented.
fn placed(i: Instr, comment: String) -> Arc<Instr> {
    let i = i.with_attr(Attr::Hazard).expect("Hazard is put anywhere");
    Arc::new(
        i.with_attr(Attr::Comment(comment.into()))
            .expect("Comment is put anywhere"),
    )
}

/// The form `mnemonic` with `arity` operands, which every target has
///
fn form(t: &'static Target, mnemonic: &str, arity: usize) -> &'static thin_target::Form {
    (t.form(mnemonic, arity, false))
        .unwrap_or_else(|| panic!("{}: no {mnemonic}/{arity} ", t.name()))
}

/// The wait instructions of a count vector: one per target wait instruction
/// with a count among them, in the target's order.
pub fn wait_instrs(t: &'static Target, waits: &WaitCounts) -> Vec<Instr> {
    let names = t.wait_fields();
    let mut out = Vec::new();
    for w in &t.definition().waits {
        let fields: Vec<(FieldId, FieldValue)> = (w.fields.iter())
            .filter_map(|f| {
                let k = names.iter().position(|n| n == f)?;
                let v = waits.0[k]?;
                Some((
                    FieldId::named(f).expect("a count field"),
                    FieldValue::Int(v.into()),
                ))
            })
            .collect();
        if !fields.is_empty() {
            out.push(Instr::new(form(t, w.mnemonic, 0), Vec::new(), fields, None));
        }
    }
    out
}

/// The instructions that put a need before instruction `i`.
pub fn fill(t: &'static Target, i: &Instr, need: &Need) -> Vec<Arc<Instr>> {
    let mut out = Vec::new();
    let mark = |i: Instr| placed(i, "hazard".into());
    if need.states > 0 {
        let nop = form(t, "s_nop", 1);
        let mut rem = need.states;
        while rem > 0 {
            let chunk = rem.min(16);
            out.push(mark(Instr::new(
                nop,
                vec![Operand::Imm(Imm::int(chunk as i128 - 1))],
                Vec::new(),
                None,
            )));
            rem -= chunk;
        }
    }
    out.extend(wait_instrs(t, &need.waits).into_iter().map(mark));
    let spelled = |op: &str| {
        t.spell(op)
            .unwrap_or_else(|| panic!("{}: no {op} ", t.name()))
    };
    match need.valu {
        Valu::None => {}
        Valu::Nop => out.push(mark(Instr::new(
            form(t, &spelled("v.nop"), 0),
            Vec::new(),
            Vec::new(),
            None,
        ))),
        Valu::Copy(j) => {
            let r = i.ops()[j].clone();
            if need.valu_delay != 0 {
                out.push(delay_instr(t, need.valu_delay));
            }
            out.push(mark(Instr::new(
                form(t, &spelled("v.mov.b32"), 2),
                vec![r.clone(), r],
                Vec::new(),
                None,
            )));
        }
    }
    if need.delay != 0 {
        out.push(delay_instr(t, need.delay));
    }
    out
}

/// A placed delay hint of that operand, its comment the hint's text.
fn delay_instr(t: &'static Target, delay: u32) -> Arc<Instr> {
    let hint = t.definition().hazards.delay_hint;
    let form = form(
        t,
        hint.expect("a delay need on a target with a delay hint"),
        1,
    );
    let op = vec![Operand::Imm(Imm::int(delay.into()))];
    placed(
        Instr::new(form, op, Vec::new(), None),
        format!("hazard: {}", delay_text(delay)),
    )
}

/// The stream with each need put before its instruction: every
/// instruction, with for each placed one the index of the instruction it
/// was placed for. The stream must hold no hazard instruction (`strip`).
pub fn apply(s: &Snapshot, needs: &[Need]) -> Vec<(Arc<Instr>, Option<usize>)> {
    let mut out = Vec::new();
    for (k, (i, need)) in s.instrs().iter().zip(needs).enumerate() {
        out.extend(fill(s.target(), i, need).into_iter().map(|p| (p, Some(k))));
        out.push((i.clone(), None));
    }
    out
}

/// The text of a need in the clear check's message.
fn need_text(t: &Target, need: &Need) -> String {
    let names = t.wait_fields();
    let waits: Vec<String> = (need.waits.0.iter().zip(&names))
        .filter_map(|(c, f)| c.map(|c| format!("{f}({c})")))
        .collect();
    let valu = match need.valu {
        Valu::None => "none".to_owned(),
        Valu::Nop => "v_nop".to_owned(),
        Valu::Copy(j) => format!("copy of operand {j}"),
    };
    format!(
        "{} wait states, waits [{}], VALU op {valu} (delay {}), delay {}",
        need.states,
        waits.join(" "),
        need.valu_delay,
        need.delay
    )
}

/// The clear check: an internal error at the first instruction of
/// the final stream that still needs something.
pub fn clear(s: &Snapshot, model: &dyn HazardModel) -> Result<(), Diag> {
    let Some((k, need)) = needs(s, model)
        .into_iter()
        .enumerate()
        .find(|(_, n)| !n.is_empty())
    else {
        return Ok(());
    };
    let text = format!(
        ": hazards not clear after placement: {}",
        need_text(s.target(), &need)
    );
    Err(Diag {
        class: DiagClass::Schedule,
        loc: 0,
        msg: vec![
            Part::Text("internal error: `".into()),
            Part::Instr(k),
            Part::Text(format!("`{text}")),
        ],
        notes: Vec::new(),
    })
}

/// Whether instruction k provides something a later instruction needs: the
/// needs with k muted exceed the needs at some j > k.
pub fn gave(s: &Snapshot, model: &dyn HazardModel, k: usize) -> bool {
    let base = needs(s, model);
    let muted = needs(&s.muted(k), model);
    (k + 1..base.len()).any(|j| muted[j].exceeds(&base[j]))
}

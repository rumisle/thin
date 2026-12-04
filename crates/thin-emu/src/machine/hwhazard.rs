//! Reads inside the hardware's hazard bound: a register read with fewer
//! wait states after its write than the hardware needs gets the value from
//! before the write (a matrix op's late SrcC read, overwritten too soon,
//! gets the new value instead).
//!
//! The table ([`HwTable`]) comes from the static analysis of the code (every
//! rule match on any path, its register dwords and the hardware's bound for
//! each: thin-lift `hazard_check::hw_model`); the run judges each match as
//! executed: the states between the producer's latest issue in the wave's
//! window of recent instructions and the reader, counted by the hardware's
//! costs. A stale read is a fatal `hazard_hw` finding; continuing, the
//! instruction reads POISON there (`fatal="continue"`) or the old value
//! (`fatal="assume"`, the hardware's behaviour), and the register holds the
//! written value again after it.

use std::sync::Arc;

use super::run::Machine;
use super::wave::Wave;
use super::POISON;
use crate::tags::rules::Lane;
use crate::{Cause, Detail, EmuError, Kind};

/// One rule match ending at an instruction (the reader).
#[derive(Clone, Debug)]
pub struct HwRead {
    /// The producer's instruction index.
    pub prev: usize,
    /// The rule's name.
    pub rule: String,
    /// The producer is a matrix op reading these registers late (its SrcC)
    /// and this instruction overwrites them.
    pub late: bool,
    /// The register dwords: (file `v` / `a` / `s`, index, bound, measured).
    pub dwords: Vec<(char, u32, u32, bool)>,
}

/// A kernel's table of rule matches by instruction.
#[derive(Clone, Debug, Default)]
pub struct HwTable {
    /// The target's name (messages).
    pub target: String,
    /// Per instruction, the matches it ends.
    pub at: Vec<Vec<HwRead>>,
    /// Per instruction, the dwords it writes that a later instruction may
    /// read inside their bound: kept before and after it runs.
    pub keep: Vec<Vec<(char, u32)>>,
    /// Per instruction, its wait states on the hardware.
    pub cost: Vec<u32>,
}

impl HwTable {
    /// The table over `n` instructions from the matches (reader index,
    /// match) and the instructions not giving one wait state.
    pub fn new(
        target: &str,
        n: usize,
        reads: Vec<(usize, HwRead)>,
        costs: &[(usize, u32)],
    ) -> HwTable {
        let mut t = HwTable {
            target: target.into(),
            at: vec![Vec::new(); n],
            keep: vec![Vec::new(); n],
            cost: vec![1; n],
        };
        for &(pc, c) in costs {
            if let Some(x) = t.cost.get_mut(pc) {
                *x = c;
            }
        }
        for (pc, r) in reads {
            if pc >= n || r.prev >= n || r.dwords.is_empty() {
                continue;
            }
            if !r.late {
                let keep = &mut t.keep[r.prev];
                for &(f, x, _, _) in &r.dwords {
                    if !keep.contains(&(f, x)) {
                        keep.push((f, x));
                    }
                }
            }
            t.at[pc].push(r);
        }
        t
    }

    /// Whether it has any match.
    pub fn is_empty(&self) -> bool {
        self.at.iter().all(Vec::is_empty)
    }
}

/// One dword's lanes and tag.
#[derive(Clone, Debug)]
pub(crate) struct Dword {
    vals: Vec<u32>,
    tag: Option<Box<[Lane]>>,
}

/// A producer's dwords before and after it ran.
#[derive(Clone, Debug)]
pub struct Kept {
    /// Its execution's serial in the wave (`Wave::nins` - 1 then).
    id: u64,
    /// (file, index, before, after).
    regs: Vec<(char, u32, Dword, Option<Dword>)>,
}

/// What a reader changed before it ran, to undo after.
#[derive(Debug, Default)]
pub(crate) struct Fix {
    /// The dwords swapped: (file, index, the current value).
    restore: Vec<(char, u32, Dword)>,
    /// Matrix destinations to poison after (a late read overwritten).
    poison: Vec<(String, u32, u32)>,
    /// The producer's dwords this instruction keeps (it is a producer).
    keep: Option<Kept>,
}

fn file_str(f: char) -> &'static str {
    match f {
        'v' => "v",
        'a' => "a",
        _ => "s",
    }
}

/// Reads one dword's lanes and tag.
fn get(w: &Wave, f: char, r: u32) -> Option<Dword> {
    let r = r as usize;
    if f == 's' {
        return w.s.get(r).map(|&v| Dword {
            vals: vec![v],
            tag: None,
        });
    }
    let (vals, tags) = match f {
        'v' => (&w.v, &w.vt),
        'a' => (&w.a, &w.at),
        _ => return None,
    };
    let n = w.w;
    (r < tags.len()).then(|| Dword {
        vals: vals[r * n..r * n + n].to_vec(),
        tag: tags[r].clone(),
    })
}

/// Writes one dword's lanes and tag.
fn put(w: &mut Wave, f: char, r: u32, d: &Dword) {
    let r = r as usize;
    if f == 's' {
        if let (Some(x), Some(&v)) = (w.s.get_mut(r), d.vals.first()) {
            *x = v;
        }
        return;
    }
    let n = w.w;
    let (vals, tags) = match f {
        'v' => (&mut w.v, &mut w.vt),
        'a' => (&mut w.a, &mut w.at),
        _ => return,
    };
    if r < tags.len() && d.vals.len() == n {
        vals[r * n..r * n + n].copy_from_slice(&d.vals);
        tags[r] = d.tag.clone();
    }
}

fn poisoned(w: &Wave, f: char) -> Dword {
    Dword {
        vals: vec![POISON; if f == 's' { 1 } else { w.w }],
        tag: None,
    }
}

/// Register text of a list of dwords (`v4, v5`).
fn regs_text(d: &[(char, u32)]) -> String {
    let parts: Vec<String> = d.iter().map(|(f, r)| format!("{f}{r}")).collect();
    parts.join(", ")
}

impl Machine {
    /// Before instruction `pc` runs: judges the matches it ends against the
    /// states since their producers issued, and keeps its own dwords if it
    /// is a producer. The wave's window already holds `pc`.
    pub(crate) fn hw_before(&mut self, w: &mut Wave, pc: usize) -> Result<Fix, EmuError> {
        let mut fix = Fix::default();
        let Some(t) = self.hazard_hw.clone() else {
            return Ok(fix);
        };
        let id = w.nins.wrapping_sub(1);
        for r in &t.at[pc] {
            let most = r.dwords.iter().map(|d| d.2).max().unwrap_or(0);
            let n = w.recent.len();
            let (mut states, mut back) = (0u32, None);
            for j in 1..n {
                let q = w.recent[n - 1 - j];
                if q == r.prev {
                    back = Some(j as u64);
                    break;
                }
                states += t.cost.get(q).copied().unwrap_or(1);
                if states >= most {
                    break;
                }
            }
            let Some(back) = back else { continue };
            let inside: Vec<&(char, u32, u32, bool)> =
                r.dwords.iter().filter(|d| states < d.2).collect();
            if inside.is_empty() {
                continue;
            }
            let stale: Vec<(char, u32, Dword)> = if r.late {
                Vec::new()
            } else {
                let Some(kept) = w.hw_kept.iter().find(|k| k.id == id.wrapping_sub(back)) else {
                    continue;
                };
                // a dword written again since the producer is not its value
                (inside.iter())
                    .filter_map(|&&(f, x, _, _)| {
                        let (_, _, before, after) =
                            kept.regs.iter().find(|k| k.0 == f && k.1 == x)?;
                        let now = get(w, f, x)?;
                        (after.as_ref().map(|a| &a.vals) == Some(&now.vals))
                            .then(|| (f, x, before.clone()))
                    })
                    .collect()
            };
            if !r.late && stale.is_empty() {
                continue;
            }
            let need = inside.iter().map(|d| d.2).max().unwrap_or(0);
            let measured = inside.iter().all(|d| d.3);
            let names: Vec<(char, u32)> = if r.late {
                inside.iter().map(|d| (d.0, d.1)).collect()
            } else {
                stale.iter().map(|d| (d.0, d.1)).collect()
            };
            let what = if r.late {
                format!(
                    "overwrites {} {states} wait states after `{}` began reading them as its \
                     SrcC; the hardware needs {need}",
                    regs_text(&names),
                    self.texts[r.prev]
                )
            } else {
                format!(
                    "reads {} {states} wait states after `{}` wrote them; the hardware needs \
                     {need}",
                    regs_text(&names),
                    self.texts[r.prev]
                )
            };
            let bound = if measured {
                format!("{}, measured", t.target)
            } else {
                format!("{}, not measured: the rule's own", t.target)
            };
            let effect = if r.late {
                "the matrix op reads the new values"
            } else {
                "it reads the values from before that write"
            };
            let mut err = EmuError::new(
                Some(Cause::Fault),
                format!(
                    "wave {} at {pc} `{}`: {what} ({bound}; rule {}): {effect}",
                    w.wid, self.texts[pc], r.rule
                ),
            )
            .with_kind(Kind::HazardHw)
            .with_detail(Detail {
                other: Some(format!("`{}` (instruction {})", self.texts[r.prev], r.prev)),
                hw: Some("inside".into()),
                ..Detail::default()
            });
            err.site = self.site(w, pc).map(Box::new);
            if !self.keep_going {
                self.hw_undo(w, std::mem::take(&mut fix), None);
                return Err(err);
            }
            self.continued(err);
            if r.late {
                if self.keep_going_poison {
                    if let Some(d) = super::run::dest_of(&self.facts, &self.program.ins[r.prev]) {
                        fix.poison.push(d);
                    }
                }
                continue;
            }
            for (f, x, before) in stale {
                let Some(now) = get(w, f, x) else { continue };
                let v = if self.keep_going_poison {
                    poisoned(w, f)
                } else {
                    before
                };
                if !fix.restore.iter().any(|d| d.0 == f && d.1 == x) {
                    fix.restore.push((f, x, now));
                }
                put(w, f, x, &v);
            }
        }
        if !t.keep[pc].is_empty() {
            let regs = (t.keep[pc].iter())
                .filter_map(|&(f, x)| get(w, f, x).map(|d| (f, x, d, None)))
                .collect();
            fix.keep = Some(Kept { id, regs });
        }
        Ok(fix)
    }

    /// After instruction `pc` ran (or failed): puts back what
    /// [`Self::hw_before`] swapped (unless the instruction wrote it), poisons
    /// the matrix results a late read left wrong, keeps a producer's dwords.
    pub(crate) fn hw_after(&mut self, w: &mut Wave, pc: usize, fix: Fix) {
        let dest = super::run::dest_of(&self.facts, &self.program.ins[pc]);
        self.hw_undo(w, fix, dest);
    }

    fn hw_undo(&mut self, w: &mut Wave, fix: Fix, dest: Option<(String, u32, u32)>) {
        let wrote = |f: char, x: u32| {
            dest.as_ref()
                .is_some_and(|(df, a, n)| df == file_str(f) && *a <= x && x < a + n)
        };
        for (f, x, now) in fix.restore {
            if !wrote(f, x) {
                put(w, f, x, &now);
            }
        }
        for (f, a, n) in fix.poison {
            w.poison(&f, a, n);
        }
        if let Some(mut k) = fix.keep {
            for r in &mut k.regs {
                r.3 = get(w, r.0, r.1);
            }
            let oldest = k.id.saturating_sub(self.hazard_window as u64);
            w.hw_kept.retain(|e| e.id >= oldest);
            w.hw_kept.push_back(k);
        }
    }
}

/// The table as shared between a cluster's machines.
pub type Shared = Arc<HwTable>;

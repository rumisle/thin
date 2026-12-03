//! Pending register writes: on a counter whose results land
//! at a wait, a returning memory op's register
//! write is kept until a wait retires it in issue order, or the wave ends.
//! Any other instruction touching one of its registers meanwhile is a
//! `RegisterInFlight` error: a missing wait.

use super::facts::{role, Facts};
use super::wave::{FileTags, Wave};
use crate::{Base, Cause, EmuError, Ins};

/// Registers' contents and tags: (file, first, count), and the bytes of
/// each dword that count (`bytes`: a mask of bytes 0..3; a 16-bit load
/// writes one half).
#[derive(Clone, Debug)]
pub struct Saved {
    file: char,
    first: u32,
    count: u32,
    bytes: u8,
    /// The lanes it writes (a vector register: the EXEC lanes of the op;
    /// all for a restore).
    lanes: u64,
    vals: Vec<u32>,
    vtags: FileTags,
}

/// The bits of the bytes in a byte mask.
fn bits_of(bytes: u8) -> u32 {
    (0..4)
        .filter(|b| bytes >> b & 1 != 0)
        .fold(0, |m, b| m | 0xFF << (8 * b))
}

/// A load's register write not yet landed.
#[derive(Clone, Debug)]
pub struct Pending {
    /// The load's instruction index.
    pub pc: usize,
    /// Its text.
    pub text: String,
    /// Its counter (0 load, 1 store, 2 ds, 3 km).
    pub counter: usize,
    /// Its sequence number on that counter.
    pub seq: u64,
    /// Retired only by a count of 0 (gfx1201's scalar loads).
    pub unordered: bool,
    /// A VMEM load whose write lands in issue order with others of its
    /// type ([`in_order`]).
    pub in_order: bool,
    /// The registers and values it writes when it lands.
    pub result: Saved,
}

fn save(w: &Wave, file: char, first: u32, count: u32, bytes: u8) -> Saved {
    let (f, n) = (first as usize, count as usize);
    match file {
        's' => Saved {
            file,
            first,
            count,
            bytes,
            lanes: u64::MAX,
            vals: (f..f + n)
                .map(|r| w.s.get(r).copied().unwrap_or(0))
                .collect(),
            vtags: Vec::new(),
        },
        _ => {
            let (vals, tags) = if file == 'a' {
                (&w.a, &w.at)
            } else {
                (&w.v, &w.vt)
            };
            let lanes = w.w;
            let end = ((f + n) * lanes).min(vals.len());
            Saved {
                file,
                first,
                count,
                bytes,
                lanes: u64::MAX,
                vals: vals[(f * lanes).min(end)..end].to_vec(),
                vtags: (f..f + n).map(|r| tags.get(r).cloned().flatten()).collect(),
            }
        }
    }
}

fn put(w: &mut Wave, s: &Saved) {
    let (f, n) = (s.first as usize, s.count as usize);
    match s.file {
        's' => {
            for (k, r) in (f..f + n).enumerate() {
                if r < w.s.len() {
                    w.s[r] = s.vals[k];
                }
            }
        }
        file => {
            let lanes = w.w;
            let (vals, tags) = if file == 'a' {
                (&mut w.a, &mut w.at)
            } else {
                (&mut w.v, &mut w.vt)
            };
            let start = f * lanes;
            let full = if lanes >= 64 {
                u64::MAX
            } else {
                (1u64 << lanes) - 1
            };
            let all = s.lanes & full == full;
            if !all {
                // Only the op's lanes (and bytes): another pending write
                // to this register may own the others.
                let m = bits_of(s.bytes);
                for (k, v) in s.vals.iter().enumerate() {
                    if s.lanes >> (k % lanes) & 1 == 0 {
                        continue;
                    }
                    let cur = &mut vals[start + k];
                    *cur = (*cur & !m) | (v & m);
                }
                for (k, r) in (f..f + n).enumerate() {
                    if r >= tags.len() {
                        continue;
                    }
                    let saved = s.vtags[k].as_deref();
                    if saved.is_none() && tags[r].is_none() {
                        continue;
                    }
                    let row = tags[r].get_or_insert_with(|| vec![[0; 4]; lanes].into_boxed_slice());
                    for (l, lane) in row.iter_mut().enumerate() {
                        if s.lanes >> l & 1 == 0 {
                            continue;
                        }
                        for b in 0..4 {
                            if s.bytes >> b & 1 != 0 {
                                lane[b] = saved.map_or(0, |t| t[l][b]);
                            }
                        }
                    }
                }
                return;
            }
            if s.bytes == 0xF {
                vals[start..start + s.vals.len()].copy_from_slice(&s.vals);
                for (k, r) in (f..f + n).enumerate() {
                    if r < tags.len() {
                        tags[r] = s.vtags[k].clone();
                    }
                }
                return;
            }
            // Only the saved bytes: the rest may be another pending write's.
            let m = bits_of(s.bytes);
            for (k, v) in s.vals.iter().enumerate() {
                let cur = &mut vals[start + k];
                *cur = (*cur & !m) | (v & m);
            }
            for (k, r) in (f..f + n).enumerate() {
                if r >= tags.len() {
                    continue;
                }
                let saved = s.vtags[k].as_deref();
                if saved.is_none() && tags[r].is_none() {
                    continue;
                }
                let row = tags[r].get_or_insert_with(|| vec![[0; 4]; lanes].into_boxed_slice());
                for (l, lane) in row.iter_mut().enumerate() {
                    for b in 0..4 {
                        if s.bytes >> b & 1 != 0 {
                            lane[b] = saved.map_or(0, |t| t[l][b]);
                        }
                    }
                }
            }
        }
    }
}

/// The (file, first, count) of a register operand, v/s/a only, and the
/// bytes of each dword it names (a `vN.h` half: bytes 2-3).
fn reg_of(base: &Base) -> Option<(char, u32, u32, u8)> {
    match base {
        Base::Reg(f, r, n) if matches!(f.as_str(), "v" | "s" | "a") => {
            Some((f.chars().next().unwrap_or('v'), *r, (*n).max(1), 0xF))
        }
        Base::Reg(f, r, _) if f == "vh" => Some(('v', *r, 1, 0xC)),
        _ => None,
    }
}

/// The bytes of its destination dwords a load writes: a 16-bit (`d16`)
/// load one half, the rest every byte.
fn written_bytes(canon: &str) -> u8 {
    if canon.contains(".d16.hi") || canon.contains(".d16_hi") {
        0xC
    } else if canon.contains(".d16") {
        0x3
    } else {
        0xF
    }
}

/// A register range and the bytes of each dword: (file, first, count, bytes).
pub type Dest = (char, u32, u32, u8);

/// The in-order counter an instruction's issue adds an op to: DS ops,
/// and VMEM ops (loads, or stores on a separate store counter).
pub fn issues(facts: &Facts, ins: &Ins) -> Option<usize> {
    match ins.kind.as_str() {
        "ds" => Some(role::DS),
        "vmem" => {
            let c = ins.canon.as_str();
            let store = !(c.contains(".load") || facts.atomic_returns(ins) == Some(true));
            Some(if store {
                facts.store_counter
            } else {
                role::LOAD
            })
        }
        _ => None,
    }
}

/// The counter, unordered flag and destination of a returning memory op on
/// a counter that lands at a wait; none otherwise.
pub fn landing(facts: &Facts, ins: &Ins) -> Option<(usize, bool, Dest)> {
    let c = ins.canon.as_str();
    let (counter, unordered) = match ins.kind.as_str() {
        "smem"
            if c.starts_with("s.load")
                || c.starts_with("s.buffer.load")
                || c == "s.memtime"
                || c == "s.memrealtime" =>
        {
            (role::SMEM, true)
        }
        // A returning message counts with scalar memory, out of order.
        "salu" if c.starts_with("s.sendmsg.rtn") => (role::SMEM, true),
        "ds" if c.starts_with("ds.load")
            || c.starts_with("ds.bpermute")
            || c.starts_with("ds.permute")
            || c.starts_with("ds.swizzle")
            || c.contains(".rtn") =>
        {
            (role::DS, false)
        }
        "vmem" => {
            if c.contains(".load.lds.") || ins.field("lds").is_some() {
                return None;
            }
            let load = c.contains(".load");
            let atomic = facts.atomic_returns(ins) == Some(true);
            if !(load || atomic) {
                return None;
            }
            (role::LOAD, false)
        }
        _ => return None,
    };
    if !facts.lands.get(counter).copied().unwrap_or(false) {
        return None;
    }
    let (file, first, count, named) = reg_of(&ins.operands.first()?.base)?;
    Some((
        counter,
        unordered,
        (file, first, count, named & written_bytes(c)),
    ))
}

/// Whether `ins` is a VMEM load (buffer, global, scratch) on a target whose
/// such loads write their VGPRs in issue order, or an LDS load (LDS ops of a
/// wave return in issue order).
pub fn in_order(facts: &Facts, ins: &Ins) -> bool {
    match ins.kind.as_str() {
        "vmem" => {
            facts.vmem_in_order
                && !ins.canon.starts_with("flat.")
                && landing(facts, ins).is_some_and(|(c, ..)| c == role::LOAD)
        }
        "ds" => landing(facts, ins).is_some_and(|(c, ..)| c == role::DS),
        _ => false,
    }
}

/// Whether a write by `ins` (an in-order load) over pending `p`'s
/// registers is ordered: `p` is an in-order load of the same kind, landing
/// first.
fn ordered_after(ins: &Ins, p: &Pending) -> bool {
    let counter = if ins.kind == "ds" {
        role::DS
    } else {
        role::LOAD
    };
    p.in_order && p.counter == counter
}

/// RegisterInFlight if an instruction touches a pending register; a load
/// writing in order (`ordered`, [`in_order`]) may write over the VGPRs of
/// an earlier one of its kind still in flight: they land in issue order.
pub fn check(w: &Wave, ins: &Ins, ordered: bool) -> Result<(), EmuError> {
    if w.pending.is_empty() {
        return Ok(());
    }
    let mut hits: Vec<(char, u32, &Pending)> = Vec::new();
    for (k, o) in ins.operands.iter().enumerate() {
        let Some((file, r, n, named)) = reg_of(&o.base) else {
            continue;
        };
        // A 16-bit load's destination is the half it writes.
        let bytes = if k == 0 && ins.canon.contains(".load") {
            named & written_bytes(&ins.canon)
        } else {
            named
        };
        for p in &w.pending {
            let (pf, pr, pn) = (p.result.file, p.result.first, p.result.count);
            if pf != file
                || bytes & p.result.bytes == 0
                || (k == 0 && ordered && ordered_after(ins, p))
            {
                continue;
            }
            let (lo, hi) = (r.max(pr), (r + n).min(pr + pn));
            if lo < hi {
                hits.push((file, lo, p));
            }
        }
    }
    let Some((file, reg, p)) = hits.into_iter().min_by_key(|h| (h.0, h.1)) else {
        return Ok(());
    };
    Err(EmuError::new(Some(Cause::InFlight), format!(
            "{}: {file}{reg} is still being loaded by `{}` (instruction {}): a wait must retire it first",
            ins.text, p.text, p.pc
        )))
}

/// After a [`check`] error, in a launch that continues: the pending writes
/// the instruction touches land now (a load may return that early) and the
/// overlapping ranges are returned, (file, first, count, the destination
/// operand?), for the caller to poison: what the instruction reads there,
/// or what stays there after it writes, is undefined.
pub fn force(w: &mut Wave, ins: &Ins, ordered: bool) -> Vec<(char, u32, u32, bool)> {
    let mut hits = Vec::new();
    let mut land = Vec::new();
    for (k, o) in ins.operands.iter().enumerate() {
        let Some((file, r, n, named)) = reg_of(&o.base) else {
            continue;
        };
        let bytes = if k == 0 && ins.canon.contains(".load") {
            named & written_bytes(&ins.canon)
        } else {
            named
        };
        for (i, p) in w.pending.iter().enumerate() {
            let (pf, pr, pn) = (p.result.file, p.result.first, p.result.count);
            if pf != file
                || bytes & p.result.bytes == 0
                || (k == 0 && ordered && ordered_after(ins, p))
            {
                continue;
            }
            let (lo, hi) = (r.max(pr), (r + n).min(pr + pn));
            if lo < hi {
                hits.push((file, lo, hi - lo, k == 0));
                if !land.contains(&i) {
                    land.push(i);
                }
            }
        }
    }
    land.sort_unstable();
    // removed from the back, landed in issue order
    let mut landed: Vec<Pending> = land
        .into_iter()
        .rev()
        .map(|i| w.pending.remove(i))
        .collect();
    landed.reverse();
    for p in landed {
        put(w, &p.result);
    }
    hits
}

/// Records a pending write: the op has run (its registers written), so
/// they are put back and the result kept.
#[allow(clippy::too_many_arguments)]
pub fn record(
    w: &mut Wave,
    before: Saved,
    pc: usize,
    text: &str,
    counter: usize,
    seq: u64,
    unordered: bool,
    in_order: bool,
    lanes: u64,
) {
    let mut after = save(w, before.file, before.first, before.count, before.bytes);
    // A vector load writes `lanes` only (its EXEC lanes; all for a
    // transposing load); when it lands, the others keep what they hold
    // then (another pending load's, maybe).
    if after.file != 's' {
        after.lanes = lanes;
    }
    put(w, &before);
    w.pending.push(Pending {
        pc,
        text: text.to_owned(),
        counter,
        seq,
        unordered,
        in_order,
        result: after,
    });
}

/// The registers a landing op will write, as they are before it.
pub fn before(w: &Wave, dest: Dest) -> Saved {
    save(w, dest.0, dest.1, dest.2, dest.3)
}

/// A wait with count n on a counter, `issued` its ops so far: lands the
/// pending writes it retires, in issue order.
pub fn retire(w: &mut Wave, counter: usize, n: u64, issued: u64) {
    let done = issued.saturating_sub(n);
    let (land, keep): (Vec<Pending>, Vec<Pending>) = std::mem::take(&mut w.pending)
        .into_iter()
        .partition(|p| p.counter == counter && (if p.unordered { n == 0 } else { p.seq < done }));
    w.pending = keep;
    for p in land {
        put(w, &p.result);
    }
}

/// The wave's end: every pending write lands, in issue order.
pub fn retire_all(w: &mut Wave) {
    for p in std::mem::take(&mut w.pending) {
        put(w, &p.result);
    }
}

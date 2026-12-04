//! A workgroup's LDS with its per-byte race state.

use super::position::concurrent;
use crate::tags::Tag;
use crate::{Cause, Detail, EmuError, Kind};

/// An LDS op of one wave not yet covered.
#[derive(Clone, Debug)]
pub struct LdsOp {
    /// Its sequence number on its completion counter (`ds` or `vm`).
    pub seq: u64,
    /// The bytes it touched.
    pub bytes: Vec<u32>,
    /// Its instruction.
    pub pc: usize,
    /// Its issue epoch.
    pub epoch: i64,
    /// An atomic.
    pub atomic: bool,
    /// Retired by `vmcnt` (a VMEM-to-LDS DMA) rather than `lgkmcnt`/`dscnt`.
    pub vm: bool,
}

/// One wave's LDS ops in flight.
#[derive(Clone, Debug, Default)]
pub struct WaveOps {
    /// Uncovered reads, in issue order.
    pub reads: Vec<LdsOp>,
    /// Uncovered writes and atomics.
    pub writes: Vec<LdsOp>,
}

/// A workgroup's LDS.
#[derive(Clone, Debug, Default)]
pub struct Lds {
    /// The bytes.
    pub data: Vec<u8>,
    /// One tag per byte.
    pub tags: Vec<Tag>,
    /// The last writer wave, or −1.
    pub writer: Vec<i8>,
    /// The last write's epoch.
    pub epoch: Vec<i64>,
    /// 2·seq (+1 for an atomic) of an uncovered ds/vm write, or −1.
    pub wq: Vec<i64>,
    /// Whether the uncovered write in `wq` counts on `vm` (DMA) rather than `ds`.
    pub wvm: Vec<bool>,
    /// The waves with an uncovered read.
    pub rmask: Vec<u32>,
    /// The waves whose reads were covered in epoch `rcov_ep`.
    pub rcov: Vec<u32>,
    /// That epoch.
    pub rcov_ep: Vec<i64>,
    /// The last covered read's instruction, or −1.
    pub rcpc: Vec<i32>,
    /// Its wave.
    pub rcw: Vec<i8>,
    /// It was issued in an earlier epoch than its cover.
    pub rcx: Vec<bool>,
    /// The last write was in flight at a barrier and covered after it: 1
    /// ds write, 2 atomic.
    pub wcx: Vec<u8>,
    /// The last write's instruction.
    pub wcpc: Vec<i32>,
    /// A racy pair of writes: the earlier write's instruction, or −1.
    pub wrace: Vec<i32>,
    /// Its wave.
    pub wrwho: Vec<i8>,
    /// The last write was an atomic.
    pub watomic: Vec<bool>,
    /// Report every pair of plain writes of two waves to one byte in one
    /// epoch, even when the second writes the value already there (by
    /// default such equal-value writes are benign and pass).
    pub strict_ww: bool,
    /// The last checked write's bytes that it leaves as they are (a plain
    /// write, unless `strict_ww`, of the bytes an earlier write left
    /// there): not recorded as written, so a read sees the earlier
    /// writer; its value cannot depend on the order against this one.
    unchanged: Vec<u32>,
    /// Per wave, its ops in flight.
    pub waves: Vec<WaveOps>,
    /// Bytes read that the workgroup had not written, per instruction.
    pub unwritten: Vec<(usize, u64)>,
    /// Races are kept, not raised (a launch that continues past fatal
    /// findings): the access goes ahead and the step takes them from
    /// `soft_hits`.
    pub soft: bool,
    /// The races kept in `soft` mode: the error, the bytes, and whether the
    /// access was a write (its bytes undefined) or a read (its result).
    pub soft_hits: Vec<(EmuError, Vec<u32>, bool)>,
}

fn fault(message: String) -> EmuError {
    EmuError::new(Some(Cause::Fault), message)
}

/// A race on LDS byte `j` (cause `fault`, kind `lds_race`).
fn race(j: usize, message: String) -> EmuError {
    fault(message).with_kind(Kind::LdsRace).with_detail(Detail {
        buffer: Some("LDS".into()),
        offset: Some(j as u64),
        bytes: Some(1),
        ..Detail::default()
    })
}

/// The instruction texts of the program, for messages.
pub type Texts<'a> = &'a [String];

fn text(texts: Texts<'_>, pc: i32) -> &str {
    usize::try_from(pc)
        .ok()
        .and_then(|p| texts.get(p))
        .map_or("ds_read", String::as_str)
}

impl Lds {
    /// An LDS of `size` bytes, all zero and untagged, for `waves` waves.
    pub fn new(size: usize, waves: usize) -> Lds {
        Lds {
            data: vec![0; size],
            tags: vec![0; size],
            writer: vec![-1; size],
            epoch: vec![0; size],
            wq: vec![-1; size],
            wvm: vec![false; size],
            rmask: vec![0; size],
            rcov: vec![0; size],
            rcov_ep: vec![-1; size],
            rcpc: vec![-1; size],
            rcw: vec![-1; size],
            rcx: vec![false; size],
            wcx: vec![0; size],
            wcpc: vec![-1; size],
            wrace: vec![-1; size],
            wrwho: vec![-1; size],
            watomic: vec![false; size],
            strict_ww: false,
            unchanged: Vec::new(),
            waves: vec![WaveOps::default(); waves],
            unwritten: Vec::new(),
            soft: false,
            soft_hits: Vec::new(),
        }
    }

    /// [`Lds::check_read_strict`]; in `soft` mode a race is kept in
    /// `soft_hits` and the read goes ahead.
    pub fn check_read(
        &mut self,
        w: usize,
        e: i64,
        pc: usize,
        bytes: &[u32],
        texts: Texts<'_>,
        wtext: &str,
    ) -> Result<Vec<usize>, EmuError> {
        match self.check_read_strict(w, e, pc, bytes, texts, wtext) {
            Err(err) if self.soft && err.kind == Some(Kind::LdsRace) => {
                self.soft_hits.push((err, bytes.to_vec(), false));
                Ok(Vec::new())
            }
            r => r,
        }
    }

    /// [`Lds::check_write_strict`]; in `soft` mode a race is kept in
    /// `soft_hits` and the write goes ahead.
    #[allow(clippy::too_many_arguments)]
    pub fn check_write(
        &mut self,
        w: usize,
        e: i64,
        pc: usize,
        bytes: &[u32],
        vals: Option<&[u8]>,
        atomic: bool,
        texts: Texts<'_>,
        wtext: &str,
    ) -> Result<(), EmuError> {
        match self.check_write_strict(w, e, pc, bytes, vals, atomic, texts, wtext) {
            Err(err) if self.soft && err.kind == Some(Kind::LdsRace) => {
                self.soft_hits.push((err, bytes.to_vec(), true));
                Ok(())
            }
            r => r,
        }
    }

    /// Its size.
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// A read of `bytes` (lane-major) by wave `w` in epoch `e`: the
    /// track synchronization and return racing writers for the checker.
    fn check_read_strict(
        &mut self,
        w: usize,
        e: i64,
        pc: usize,
        bytes: &[u32],
        texts: Texts<'_>,
        wtext: &str,
    ) -> Result<Vec<usize>, EmuError> {
        for &j in bytes {
            let j = j as usize;
            if self.wrace[j] >= 0 {
                return Err(race(j, format!(
                    "wave {w} {wtext}: reads LDS byte {j}, which wave {}'s `{}` and wave {}'s later write both wrote, the first in flight at a barrier between them (a barrier waits for no LDS op; waited for only after it, or not yet): the two writes may land in either order",
                    self.wrwho[j],
                    text(texts, self.wrace[j]),
                    self.writer[j]
                )));
            }
        }
        let fresh = bytes
            .iter()
            .filter(|j| self.writer[**j as usize] < 0)
            .count();
        if fresh > 0 {
            self.unwritten.push((pc, fresh as u64));
        }
        for &j in bytes {
            let j = j as usize;
            let a = self.writer[j];
            if self.wq[j] >= 0 && a >= 0 && a as usize != w && !concurrent(self.epoch[j], e) {
                let wait_kind = if self.wvm[j] { "vm wait" } else { "ds wait" };
                return Err(race(j, format!(
                    "wave {w} {wtext}: reads LDS byte {j} of wave {a}'s `{}` still in flight: it did not wait for it ({wait_kind}) before the barrier - a barrier waits for no LDS op",
                    text(texts, self.wcpc[j])
                )));
            }
        }
        let mut racers: Vec<usize> = Vec::new();
        for &j in bytes {
            let j = j as usize;
            let a = self.writer[j];
            if concurrent(self.epoch[j], e)
                && a >= 0
                && a as usize != w
                && !racers.contains(&(a as usize))
            {
                racers.push(a as usize);
            }
        }
        racers.sort_unstable();
        Ok(racers)
    }

    /// Track the in-flight read until its wait retires it.
    pub fn record_read(&mut self, w: usize, e: i64, pc: usize, seq: u64, bytes: Vec<u32>) {
        for &j in &bytes {
            self.rmask[j as usize] |= 1 << w;
        }
        self.waves[w].reads.push(LdsOp {
            seq,
            bytes,
            pc,
            epoch: e,
            atomic: false,
            vm: false,
        });
    }

    /// The write rules of for wave `w` in epoch `e`; marks late and
    /// pending bytes. `vals` are the bytes a plain write stores, in the
    /// order of `bytes` (`None` for an atomic, whose result depends on
    /// the order): with them a write of the value already there over
    /// another wave's write of the same epoch passes, unless `strict_ww`.
    #[allow(clippy::too_many_arguments)]
    fn check_write_strict(
        &mut self,
        w: usize,
        e: i64,
        pc: usize,
        bytes: &[u32],
        vals: Option<&[u8]>,
        atomic: bool,
        texts: Texts<'_>,
        wtext: &str,
    ) -> Result<(), EmuError> {
        let me = 1u32 << w;
        self.unchanged.clear();
        for (i, &j) in bytes.iter().enumerate() {
            let j = j as usize;
            // A plain write of the byte already there: a read before or
            // after it gets that byte, so no WAR race (unless `strict_ww`).
            let unchanged = !self.strict_ww
                && !atomic
                && vals
                    .and_then(|v| v.get(i))
                    .is_some_and(|v| self.data.get(j) == Some(v));
            if unchanged && self.writer[j] >= 0 {
                self.unchanged.push(j as u32);
            }
            let others = if unchanged { 0 } else { self.rmask[j] & !me };
            let covered = if concurrent(self.rcov_ep[j], e) {
                self.rcov[j] & !me
            } else {
                0
            };
            if others != 0 {
                let a = others.trailing_zeros() as usize;
                let op = self.waves[a]
                    .reads
                    .iter()
                    .find(|r| r.bytes.contains(&(j as u32)))
                    .map_or("ds_read", |r| {
                        texts.get(r.pc).map_or("ds_read", String::as_str)
                    });
                return Err(race(j, format!(
                    "wave {w} {wtext}: writes LDS byte {j} that wave {a}'s `{op}` reads, still in flight (not covered by its ds wait; a barrier waits for no LDS op): the write may land before the read (a WAR race)"
                )));
            }
            if covered != 0 && !unchanged {
                let rcw = self.rcw[j];
                let (a, op) = if rcw >= 0 && covered >> rcw & 1 != 0 {
                    (rcw as usize, text(texts, self.rcpc[j]).to_owned())
                } else {
                    (covered.trailing_zeros() as usize, "ds_read".to_owned())
                };
                let when = if self.rcx[j] {
                    "in flight at a barrier since, waited for only after it"
                } else {
                    "since the last barrier (none between the read and the write)"
                };
                return Err(race(j, format!(
                    "wave {w} {wtext}: writes LDS byte {j} that wave {a}'s `{op}` read, {when}: the write may land before the read (a WAR race)"
                )));
            }
            let a = self.writer[j];
            if self.wq[j] >= 0 && a >= 0 && a as usize != w && !concurrent(self.epoch[j], e) {
                let theirs_atomic = self.wq[j] & 1 == 1;
                if !(atomic && theirs_atomic) {
                    let wait_kind = if self.wvm[j] { "vm wait" } else { "ds wait" };
                    return Err(race(j, format!(
                        "wave {w} {wtext}: writes LDS byte {j} that wave {a}'s `{}` writes, still in flight at a barrier since (not covered by its {wait_kind}): the two writes may land in either order",
                        text(texts, self.wcpc[j])
                    )));
                }
            }
            // Two waves' writes in one epoch, no barrier between them.
            // One in flight at a barrier and covered after it (`wcx`) is
            // the late pair below, reported where the byte is read.
            if a >= 0 && a as usize != w && concurrent(self.epoch[j], e) && self.wcx[j] == 0 {
                let theirs_atomic = if self.wq[j] >= 0 {
                    self.wq[j] & 1 == 1
                } else {
                    self.watomic[j]
                };
                let new = vals.and_then(|v| v.get(i).copied());
                let equal = !atomic && !theirs_atomic && new == Some(self.data[j]);
                if !(atomic && theirs_atomic) && (self.strict_ww || !equal) {
                    let what = match new {
                        Some(v) if !theirs_atomic => {
                            format!(" ({v:#04x} over {:#04x})", self.data[j])
                        }
                        _ => String::new(),
                    };
                    return Err(race(j, format!(
                        "wave {w} {wtext}: writes LDS byte {j}{what} that wave {a}'s `{}` wrote, since the last barrier (none between the two writes): the two writes may land in either order (a WAW race)",
                        text(texts, self.wcpc[j])
                    )));
                }
            }
        }
        self.unchanged.sort_unstable();
        for &j in bytes {
            if self.unchanged.binary_search(&j).is_ok() {
                continue;
            }
            let j = j as usize;
            let a = self.writer[j];
            let other = a >= 0 && a as usize != w;
            let late = self.wcx[j] > 0
                && other
                && concurrent(self.epoch[j], e)
                && !(atomic && self.wcx[j] == 2);
            if late {
                self.wrace[j] = self.wcpc[j];
                self.wrwho[j] = a;
            } else {
                self.wrace[j] = -1;
                self.wrwho[j] = -1;
            }
            self.writer[j] = w as i8;
            self.watomic[j] = atomic;
            self.wcx[j] = 0;
            self.wcpc[j] = pc as i32;
        }
        Ok(())
    }

    /// A ds write's state after its data and tags are written.
    pub fn record_write(
        &mut self,
        w: usize,
        e: i64,
        pc: usize,
        seq: u64,
        bytes: Vec<u32>,
        atomic: bool,
    ) {
        self.record_write_on(w, e, pc, seq, bytes, atomic, false);
    }

    /// A VMEM-to-LDS DMA write's state after its data and tags are written.
    pub fn record_vm_write(&mut self, w: usize, e: i64, pc: usize, seq: u64, bytes: Vec<u32>) {
        self.record_write_on(w, e, pc, seq, bytes, false, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_write_on(
        &mut self,
        w: usize,
        e: i64,
        pc: usize,
        seq: u64,
        bytes: Vec<u32>,
        atomic: bool,
        vm: bool,
    ) {
        let q = 2 * seq as i64 + i64::from(atomic);
        // the bytes the check found unchanged (sorted there) stay unrecorded
        let keep = std::mem::take(&mut self.unchanged);
        let bytes: Vec<u32> = if keep.is_empty() {
            bytes
        } else {
            bytes
                .into_iter()
                .filter(|j| keep.binary_search(j).is_err())
                .collect()
        };
        for &j in &bytes {
            let j = j as usize;
            self.epoch[j] = e;
            self.wq[j] = q;
            self.wvm[j] = vm;
        }
        self.waves[w].writes.push(LdsOp {
            seq,
            bytes,
            pc,
            epoch: e,
            atomic,
            vm,
        });
    }

    /// The ds cover of wave `w` in epoch `e` of its ops below `done`.
    pub fn ds_cover(&mut self, w: usize, e: i64, done: u64) {
        let me = 1u32 << w;
        let reads = std::mem::take(&mut self.waves[w].reads);
        let (cov, keep): (Vec<LdsOp>, Vec<LdsOp>) = reads.into_iter().partition(|r| r.seq < done);
        for r in &cov {
            for &j in &r.bytes {
                let j = j as usize;
                self.rmask[j] &= !me;
                if self.rcov_ep[j] != e {
                    self.rcov[j] = 0;
                }
                self.rcov_ep[j] = e;
                self.rcov[j] |= me;
                self.rcpc[j] = r.pc as i32;
                self.rcw[j] = w as i8;
                self.rcx[j] = r.epoch != e;
            }
        }
        for r in &keep {
            for &j in &r.bytes {
                self.rmask[j as usize] |= me;
            }
        }
        self.waves[w].reads = keep;
        self.cover_writes(w, e, done, false);
    }

    /// The vm cover of wave `w` in epoch `e` of its VMEM-to-LDS DMAs below `done`.
    pub fn vm_cover(&mut self, w: usize, e: i64, done: u64) {
        self.cover_writes(w, e, done, true);
    }

    fn cover_writes(&mut self, w: usize, e: i64, done: u64, vm: bool) {
        let writes = std::mem::take(&mut self.waves[w].writes);
        let (cov, keep): (Vec<LdsOp>, Vec<LdsOp>) =
            writes.into_iter().partition(|x| x.vm == vm && x.seq < done);
        for x in &cov {
            let q = 2 * x.seq as i64 + i64::from(x.atomic);
            for &j in &x.bytes {
                let j = j as usize;
                if self.wq[j] == q && self.wvm[j] == vm && self.writer[j] == w as i8 {
                    self.epoch[j] = e;
                    self.wcx[j] = if x.epoch != e {
                        1 + u8::from(x.atomic)
                    } else {
                        0
                    };
                    self.wcpc[j] = x.pc as i32;
                    self.wq[j] = -1;
                    self.wvm[j] = false;
                }
            }
        }
        self.waves[w].writes = keep;
    }

    /// A wave's end: its uncovered reads are dropped, every write covered.
    pub fn wave_end(&mut self, w: usize, e: i64) {
        let me = 1u32 << w;
        for r in std::mem::take(&mut self.waves[w].reads) {
            for j in r.bytes {
                self.rmask[j as usize] &= !me;
            }
        }
        self.ds_cover(w, e, u64::MAX);
        self.vm_cover(w, e, u64::MAX);
    }

    /// The LDS fence at a barrier release into epoch `e2`.
    pub fn fence(
        &mut self,
        e2: i64,
        waiting: &[(usize, bool)],
        texts: Texts<'_>,
    ) -> Result<(), EmuError> {
        if waiting.iter().any(|(_, f)| !f) {
            return Err(fault(
                "waves released from an LDS fence and a plain barrier together".to_owned(),
            ));
        }
        for (w, _) in waiting {
            let ops = &self.waves[*w];
            let first = ops.reads.first().or(ops.writes.first());
            if let Some(op) = first {
                let kind_text = if op.vm { "an LDS DMA" } else { "an LDS op" };
                return Err(fault(format!(
                    "wave {w}: `{}` ({kind_text}) in flight at the LDS fence",
                    texts.get(op.pc).map_or("", String::as_str)
                )));
            }
        }
        for (k, (b, t)) in self.data.iter_mut().zip(self.tags.iter_mut()).enumerate() {
            let v = (k as u32)
                .wrapping_mul(0x9E37_79B1)
                .wrapping_add((e2 as u32).wrapping_mul(0x85EB_CA77));
            *b = (v >> 24) as u8;
            *t = 0;
        }
        Ok(())
    }
}

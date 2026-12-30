//! The machine: workgroups, their waves, and the threads they run on.

use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use super::access::{Does, Reached};
use super::claims::Said;
use super::crowd::{self, Clash, Crowd};
use super::entry::{Entry, Place};
use super::memory::{Buffer, Memory};
use super::order::Order;
use super::program::{Do, Program};
use super::wave::{unwritten, Exec, Mode, Run, Size, Wave, Work};
use super::{Awaited, Fault, Waiting};
use crate::ir::{Cell, EXEC};
use crate::table::Reach;

/// A launch, ready to run.
pub struct Queued<'a> {
    /// Whose it is. The launches of a rank run one after another, and the ranks at once.
    pub rank: u32,
    /// The launch, and how its waves start.
    pub entry: Entry<'a>,
    /// The workgroups that run, in the order in which they start; all if it says nothing.
    pub only: Option<&'a [u64]>,
    /// Whether all its workgroups are there at once, as it says that it needs or as nobody knows.
    pub whole: bool,
}

/// A wave that was stopped.
#[derive(Clone, Debug)]
pub struct Stopped {
    /// Its workgroup, in the order they are launched.
    pub group: u32,
    /// Its place there.
    pub wave: u32,
    /// The step.
    pub step: u32,
    /// Why.
    pub why: Fault,
    /// What the registers its instruction uses hold in the lane it is about.
    pub holds: Vec<(Cell, u32)>,
}

/// What a run found.
#[derive(Debug, Default)]
pub struct Outcome {
    /// How often each step was taken.
    pub counts: Vec<u64>,
    /// The bits of MODE that some instruction ran under and that are not the default's.
    pub modes: u32,
    /// The waves that were stopped, a workgroup's first, by workgroup.
    pub stopped: Vec<Stopped>,
    /// Races of workgroups that nothing can order.
    pub clashes: Vec<Clash>,
}

/// A wave on its way.
struct Runner<const W: usize> {
    wave: Wave<W>,
    /// Its next step.
    at: usize,
    /// Its lanes' scratch.
    scratch: Vec<AtomicU32>,
    /// The lanes that were on before a step turned some off for one instruction.
    exec: u64,
    state: State,
    /// How many times it signalled its workgroup's barrier, and passed it.
    signalled: u32,
    passed: u32,
    /// Whether it loaded what other workgroups may tell it since it last jumped back, and how often
    /// memory had changed then.
    asked: bool,
    heard: u64,
    /// How often it jumped back in this turn, and how it was the last time that was looked at.
    laps: u32,
    was: Was,
}

/// A wave at a jump back.
#[derive(Debug, Default, PartialEq)]
struct Was {
    at: usize,
    news: u64,
    scalars: Vec<u32>,
    vectors: Vec<u32>,
}

/// How many times a wave jumps back before others get a turn.
const LAPS: u32 = 64;

impl<const W: usize> Runner<W> {
    /// Whether its turn ends at a jump back: it asked what others tell, and memory is as it was a
    /// lap before; or it had enough. If its registers are as they were too, it polls.
    fn laps(&mut self, news: u64) -> bool {
        self.laps += 1;
        let asks = std::mem::take(&mut self.asked) && self.heard == news;
        self.heard = news;
        if !asks && self.laps < LAPS - 1 {
            return false;
        }
        let now = Was {
            at: self.at,
            news,
            scalars: self.wave.scalars.to_vec(),
            vectors: digest(&self.wave.vectors),
        };
        let polls = now == self.was;
        self.was = now;
        if polls {
            self.state = State::Polls(news);
        }
        polls || asks || self.laps == LAPS
    }
}

/// A number a lane that is another one if a register is.
fn digest<const W: usize>(rows: &[[u32; W]]) -> Vec<u32> {
    let mut all = [0u32; W];
    for row in rows {
        for (all, x) in all.iter_mut().zip(row) {
            *all = (all.rotate_left(5) ^ x).wrapping_mul(0x9E37_79B1);
        }
    }
    all.to_vec()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Ready,
    /// At a barrier that others have not signalled.
    Waits,
    /// Nothing changes for it until memory is changed again, as it was this often so far.
    Polls(u64),
    Done,
}

/// A workgroup in the machine.
struct Group<const W: usize> {
    /// The launch it is of, and its number there.
    launch: usize,
    number: u32,
    /// Its place among those of its thread.
    place: u32,
    /// The number of its first wave for [`Order`].
    first: u32,
    waves: Vec<Runner<W>>,
    /// How many times all of them had signalled the barrier.
    opened: u32,
    lds: Vec<AtomicU32>,
    said: Said<W>,
}

/// The launches of a rank that a thread has yet to run, and the workgroups of the first one that are
/// this thread's to start: by their place in its order.
struct Rank {
    launches: Range<usize>,
    mine: Range<usize>,
}

/// What every thread runs.
struct Job<'a, const W: usize> {
    program: &'a Program<W>,
    launches: &'a [Queued<'a>],
    arrays: &'a Memory<'a>,
    /// Who touched the arrays, if workgroups are apart: if none can tell another one something.
    crowds: Vec<Crowd>,
    /// By launch, the workgroups that run, and how many of them some thread took.
    order: Vec<(Vec<u64>, AtomicUsize)>,
    /// By launch, how many of them there is room for at once.
    room: Vec<usize>,
    /// How many a thread takes at once: neighbours often touch the same pages.
    share: usize,
    seed: Option<u64>,
}

impl<const W: usize> Job<'_, W> {
    fn apart(&self) -> bool {
        !self.crowds.is_empty()
    }
}

/// What one thread runs with.
struct Machine<'a, const W: usize> {
    job: &'a Job<'a, W>,
    order: Order<'a>,
    work: Work<W>,
    found: Outcome,
    /// By launch, workgroups that ended, to be used again; and how many there are in all.
    spare: Vec<Vec<Group<W>>>,
    places: u32,
    /// Steps since something last changed for somebody.
    idle: u64,
    /// Which wave runs next and how long, if that is random.
    chance: Option<Random>,
}

/// So many steps in which nobody changes memory are for ever: some, and some more for each wave.
const PATIENCE: [u64; 2] = [10_000_000, 1_000_000];

/// Runs launches of the code of `program`, on so many threads if no workgroup can tell another one
/// something. With a `seed` the waves take turns of any length in any order: one seed, one run.
pub fn run<const W: usize>(
    program: &Program<W>,
    launches: &[Queued],
    arrays: &Memory,
    threads: usize,
    seed: Option<u64>,
) -> Outcome
where
    Wave<W>: Size<Run = Run<W>>,
{
    let apart = launches.len() == 1 && !program.talks();
    // Those that may talk to each other share one model of the order, on one thread.
    let threads = if apart { threads } else { 1 };
    let groups = |launch: &Queued| {
        launch
            .entry
            .launch
            .groups
            .iter()
            .map(|n| u64::from(*n))
            .product()
    };
    let crowd = |b: &Buffer| Crowd::new(b.len, groups(&launches[0]), program.steps.len());
    let mut chance = seed.map(Random::new);
    let order = launches.iter().map(|launch| {
        let mut order = launch
            .only
            .map_or_else(|| (0..groups(launch)).collect(), <[u64]>::to_vec);
        chance
            .iter_mut()
            .for_each(|chance| chance.shuffle(&mut order));
        (order, AtomicUsize::new(0))
    });
    let order: Vec<_> = order.collect();
    // (Others may hold the rest of the chip. Who waits for one that has not started shows it.)
    let room = launches.iter().map(|launch| {
        let all = launch.entry.launch.resident();
        match (apart, launch.whole, &mut chance) {
            (true, ..) | (_, false, None) => 1,
            (_, true, _) => all,
            (_, _, Some(chance)) => 1 + chance.below(all.min(groups(launch) as usize)),
        }
    });
    let room = room.collect();
    let job = Job {
        program,
        launches,
        arrays,
        crowds: arrays.buffers.iter().filter(|_| apart).map(crowd).collect(),
        share: (order[0].0.len() / (16 * threads)).max(1),
        order,
        room,
        seed,
    };
    let one = || {
        let mut machine = Machine::new(&job);
        machine.run();
        machine.found
    };
    let mut all = std::thread::scope(|scope| {
        let others: Vec<_> = (1..threads).map(|_| scope.spawn(one)).collect();
        let mut all = one();
        for other in others {
            let other = other
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e));
            all.counts
                .iter_mut()
                .zip(other.counts)
                .for_each(|(a, b)| *a += b);
            all.modes |= other.modes;
            all.stopped.extend(other.stopped);
        }
        all
    });
    if apart {
        all.stopped.sort_by_key(|s| s.group);
    }
    // Whether a store changed a place that workgroups race for depends on which ran first, and so
    // does what waves of one do to each other there.
    all.stopped.retain(|s| match &s.why {
        Fault::Race(race) => !crowd::clash(&job.crowds, race.place),
        _ => true,
    });
    let clashes = (0..).zip(&job.crowds);
    all.clashes = clashes.flat_map(|(k, crowd)| crowd.clashes(k)).collect();
    all
}

impl<'a, const W: usize> Machine<'a, W>
where
    Wave<W>: Size<Run = Run<W>>,
{
    fn new(job: &'a Job<'a, W>) -> Machine<'a, W> {
        let target = job.program.target;
        let mut scopes = target.scopes;
        if job.launches.iter().all(|x| x.entry.launch.one_unit()) {
            scopes.near = Reach::Group;
        }
        Machine {
            job,
            order: Order::new(
                &job.program.kinds,
                scopes,
                target.counters,
                job.arrays.buffers.len(),
            ),
            work: Work::default(),
            found: Outcome {
                counts: vec![0; job.program.steps.len()],
                ..Outcome::default()
            },
            spare: job.launches.iter().map(|_| Vec::new()).collect(),
            places: 0,
            idle: 0,
            chance: job.seed.map(Random::new),
        }
    }

    /// The launch and the number of a workgroup of `rank` that may start now, beside `groups`.
    fn next(&mut self, rank: &mut Rank, groups: &[Group<W>]) -> Option<(usize, u32)> {
        let k = rank.launches.clone().next()?;
        let launch = &self.job.launches[k];
        let alive = groups.iter().filter(|group| group.launch == k).count();
        if alive == self.job.room[k] {
            return None;
        }
        let (order, taken) = &self.job.order[k];
        if rank.mine.is_empty() {
            let from = taken.fetch_add(self.job.share, Relaxed);
            rank.mine = from..order.len().min(from + self.job.share);
        }
        if let Some(n) = rank.mine.next() {
            return Some((k, order[n] as u32));
        }
        if alive > 0 {
            return None;
        }
        // Its next launch starts when this one ended.
        rank.launches.start += 1;
        if !rank.launches.is_empty() {
            self.order.waves.ended(launch.rank);
        }
        self.next(rank, groups)
    }

    /// Runs what it can get.
    fn run(&mut self) {
        let mut ranks: Vec<Rank> = Vec::new();
        for all in self.job.launches.chunk_by(|a, b| a.rank == b.rank) {
            let from = ranks.last().map_or(0, |rank| rank.launches.end);
            ranks.push(Rank {
                launches: from..from + all.len(),
                mine: 0..0,
            });
        }
        let mut groups: Vec<Group<W>> = Vec::new();
        loop {
            for rank in &mut ranks {
                while let Some((launch, number)) = self.next(rank, &groups) {
                    let group = self.enter(launch, number);
                    groups.push(group);
                }
            }
            if groups.is_empty() {
                break;
            }
            if let Some(chance) = &mut self.chance {
                chance.shuffle(&mut groups);
            }
            let mut moved = false;
            for mut group in std::mem::take(&mut groups) {
                match self.turn(&mut group) {
                    Ok(true) => moved = true,
                    Ok(false) => {}
                    Err(stopped) => self.found.stopped.push(stopped),
                }
                if group.waves.iter().any(|w| w.state != State::Done) {
                    groups.push(group);
                    continue;
                }
                (moved, self.idle) = (true, 0);
                if self.job.apart() {
                    crowd::gather(&self.job.crowds, &self.order, group.number);
                    self.order.clear();
                }
                self.spare[group.launch].push(group);
            }
            let alive: usize = groups.iter().map(|group| group.waves.len()).sum();
            if !moved || self.idle > PATIENCE[0] + PATIENCE[1] * alive as u64 {
                let stuck = stuck(&mut groups);
                // (Who waits for one that was stopped is not wrong itself.)
                if self.job.apart() || self.found.stopped.is_empty() {
                    self.found.stopped.extend(stuck);
                }
                self.idle = 0;
            }
        }
    }

    /// A workgroup at its start.
    fn enter(&mut self, k: usize, number: u32) -> Group<W> {
        let Queued { rank, entry, .. } = &self.job.launches[k];
        let launch = entry.launch;
        if let (true, Some(seed)) = (self.job.apart(), self.job.seed) {
            // (Whichever thread runs it.)
            self.chance = Some(Random::new(seed ^ u64::from(number) << 32));
        }
        let mut group = self.spare[k].pop().unwrap_or_else(|| {
            let runner = |_| Runner {
                wave: Wave::new(launch.files()),
                at: 0,
                scratch: (0..W * launch.scratch().div_ceil(4) as usize)
                    .map(|_| AtomicU32::new(0))
                    .collect(),
                exec: 0,
                state: State::Ready,
                signalled: 0,
                passed: 0,
                asked: false,
                heard: 0,
                laps: 0,
                was: Was::default(),
            };
            self.places += 1;
            Group {
                launch: k,
                number: 0,
                place: self.places - 1,
                first: 0,
                waves: (0..launch.waves()).map(runner).collect(),
                opened: 0,
                lds: (0..launch.all_lds().div_ceil(4))
                    .map(|_| AtomicU32::new(0))
                    .collect(),
                said: Said::default(),
            }
        });
        (group.number, group.opened) = (number, 0);
        group.said.clear();
        let waves = group.waves.len();
        group.first = self.order.enter(*rank, number, waves, group.place);
        let fill = unwritten(self.job.seed);
        group.lds.iter_mut().for_each(|x| *x.get_mut() = fill);
        let [x, y, _] = launch.groups;
        let place = [number % x, number / x % y, number / x / y];
        let start = self
            .job
            .program
            .step_at(launch.at.image + launch.start() as u64)
            .expect("the image has its first instruction");
        for (n, w) in (0..).zip(&mut group.waves) {
            w.wave.vectors.fill([fill; W]);
            w.scratch.iter_mut().for_each(|x| *x.get_mut() = fill);
            let at = Place {
                group: place,
                wave: n,
            };
            entry.enter(&mut w.wave, at);
            (w.at, w.state) = (start, State::Ready);
            (w.signalled, w.passed) = (0, 0);
        }
        group
    }

    /// Runs each wave of `group` that can until it stops; whether one did.
    fn turn(&mut self, group: &mut Group<W>) -> Result<bool, Stopped> {
        let mut moved = false;
        let count = group.waves.len();
        let from = self.chance.as_mut().map_or(0, |c| c.below(count));
        for n in (from..count).chain(0..from) {
            match group.waves[n].state {
                State::Ready => {}
                State::Polls(news) if news != self.order.news => {}
                _ => continue,
            }
            (group.waves[n].state, group.waves[n].laps) = (State::Ready, 0);
            moved = true;
            let done = self.wave(group, n);
            if let Err(why) = done {
                group.waves.iter_mut().for_each(|w| w.state = State::Done);
                let w = &group.waves[n];
                return Err(Stopped {
                    group: group.number,
                    wave: n as u32,
                    step: w.at as u32,
                    holds: self.job.program.holds(w.at, &w.wave, why.lane()),
                    why,
                });
            }
            // The barrier opens when every wave that is left has signalled.
            let mut left = group
                .waves
                .iter()
                .filter(|w| w.state != State::Done)
                .peekable();
            if left.peek().is_some() && left.all(|w| w.signalled > group.opened) {
                self.idle = 0;
                self.order.waves.complete(group.first);
                group.opened += 1;
                for w in group.waves.iter_mut().filter(|w| w.state == State::Waits) {
                    w.state = State::Ready;
                }
            }
        }
        Ok(moved)
    }

    /// Runs a wave until it stops.
    fn wave(&mut self, group: &mut Group<W>, n: usize) -> Result<(), Fault> {
        let me = group.first + n as u32;
        let program = self.job.program;
        let reached = Reached {
            arrays: self.job.arrays,
            crowds: &self.job.crowds,
            lds: &group.lds,
            scratch: &[],
            group: group.number,
        };
        let w = &mut group.waves[n];
        let order = &mut self.order;
        let news = order.news;
        // (A turn has an end only if it is random.)
        let mut left = self.chance.as_mut().map(|c| 1 << c.below(10));
        loop {
            if let Some(left) = &mut left {
                if *left == 0 {
                    return Ok(());
                }
                *left -= 1;
            }
            let at = w.at;
            self.idle = if order.news == news { self.idle + 1 } else { 0 };
            let step = &program.steps[at];
            if let Some(load) = order.waves.in_flight(me, at) {
                return Err(Fault::InFlight(load));
            }
            let mut next = at + 1;
            match step {
                Do::Compute(step) => {
                    let differs = w.wave.mode.0 ^ Mode::DEFAULT.0;
                    self.found.modes |= differs;
                    if differs & step.compute.modes != 0 {
                        let why = "it is known at the default MODE only";
                        return Err(Fault::Unknown(why.into()));
                    }
                    (step.run)(&mut w.wave, step, &mut self.work);
                }
                Do::Lanes(lanes) => {
                    w.exec = w.wave.exec();
                    lanes.run(&mut w.wave);
                }
                Do::Whole(exec) => {
                    w.exec = w.wave.exec();
                    if *exec == Exec::Full && w.exec != Wave::<W>::ALL {
                        let why = "it is known with every lane on only";
                        return Err(Fault::Unknown(why.into()));
                    }
                    w.wave.set_mask(EXEC as usize, Wave::<W>::ALL);
                }
                Do::Clip(access) => {
                    w.exec = w.wave.exec();
                    access.clip(&mut w.wave, &group.lds);
                }
                Do::Pc(cell, at) => keep(&mut w.wave.scalars, *cell, *at),
                Do::Jump(from, back) => {
                    next = program.step_at(pair(&w.wave.scalars, *from))?;
                    if let Some((cell, at)) = back {
                        keep(&mut w.wave.scalars, *cell, *at);
                    }
                }
                Do::Restore => w.wave.set_mask(EXEC as usize, w.exec),
                Do::Part(part) => part.run(&mut w.wave),
                Do::Put(put) => put.run(&mut w.wave),
                Do::Access(access, makes) => {
                    let kind = program.kinds[at];
                    w.asked |= kind.load && kind.scope >= Reach::Agent;
                    let stores = matches!(access.does, Does::Store(_));
                    let mut make = |now: bool, wave: &mut Wave<W>| {
                        let make = makes.iter().filter(|_| now);
                        make.for_each(|step| (step.run)(wave, step, &mut self.work));
                    };
                    make(stores, &mut w.wave);
                    let id = order.waves.issue(me, at);
                    let scratch = &w.scratch[..];
                    let reached = Reached { scratch, ..reached };
                    access.run(&mut w.wave, &reached, order, (id, at as u32))?;
                    make(!stores, &mut w.wave);
                }
                Do::Scalar(load) => {
                    let id = order.waves.issue(me, at);
                    load.run(
                        (&mut w.wave.scalars, w.wave.mode),
                        self.job.arrays,
                        order,
                        id,
                    )?;
                }
                Do::Cache(cache) => {
                    order.waves.issue(me, at);
                    let reach = program.kinds[at].scope;
                    if cache.back {
                        order.waves.write_back(me, reach);
                    }
                    if cache.vector {
                        order.waves.invalidate(me, false, reach);
                    }
                    if cache.scalar {
                        order.waves.invalidate(me, true, Reach::System);
                    }
                }
                Do::Skip(to) => {
                    if w.wave.mode.0 & Mode::SKIPS != 0 {
                        w.at = *to;
                        continue;
                    }
                }
                Do::Go(when, to) => {
                    if when.is_none_or(|(holds, cell)| holds(w.wave.mask(cell.into()))) {
                        next = *to;
                    }
                }
                Do::Nowhere(when, to) => {
                    if when.is_none_or(|(holds, cell)| holds(w.wave.mask(cell.into()))) {
                        return Err(Fault::Nowhere(*to));
                    }
                }
                Do::Land(most) => order.waves.land(me, most),
                Do::Signal if w.signalled > w.passed => {
                    return Err(Fault::Unknown("it signals twice before it waits".into()));
                }
                Do::Signal => {
                    order.waves.signal(me);
                    w.signalled += 1;
                }
                Do::Pass if w.signalled == w.passed => return Err(Fault::Unsignalled),
                Do::Pass if w.passed == group.opened => {
                    w.state = State::Waits;
                    return Ok(());
                }
                Do::Pass => {
                    order.waves.pass(me);
                    w.passed += 1;
                }
                Do::Claim(claim) => {
                    let who = [n as u32, w.passed];
                    let true_ = claim.check(&w.wave, who, &mut group.said);
                    true_.map_err(Fault::False)?;
                }
                Do::Nothing => {}
                Do::End => {
                    order.waves.end(me);
                    (w.state, next) = (State::Done, at);
                }
                Do::Unknown(why) => return Err(Fault::Unknown(why.clone())),
            }
            self.found.counts[at] += 1;
            w.at = next;
            if next <= at && (w.state == State::Done || w.laps(order.news)) {
                return Ok(());
            }
        }
    }
}

/// Ends every wave of `groups`, which get no further, and says why.
fn stuck<const W: usize>(groups: &mut [Group<W>]) -> Option<Stopped> {
    let mut all: Vec<Waiting> = Vec::new();
    for group in groups {
        for (n, w) in (0..).zip(&mut group.waves) {
            let what = match std::mem::replace(&mut w.state, State::Done) {
                State::Done => continue,
                State::Waits => Awaited::Barrier,
                State::Polls(_) => Awaited::Memory,
                State::Ready => Awaited::Unknown,
            };
            let step = w.at as u32;
            match all.iter_mut().find(|x| (x.what, x.step) == (what, step)) {
                Some(like) => like.waves += 1,
                None => all.push(Waiting {
                    what,
                    step,
                    waves: 1,
                    first: [group.number, n],
                }),
            }
        }
    }
    let first = all.first()?;
    Some(Stopped {
        group: first.first[0],
        wave: first.first[1],
        step: first.step,
        why: Fault::Stuck(all),
        holds: Vec::new(),
    })
}

/// The number in the scalars from `cell` on.
fn pair(scalars: &[u32; 256], cell: u8) -> u64 {
    let [lo, hi] = [scalars[cell as usize], scalars[cell as usize + 1]];
    u64::from(hi) << 32 | u64::from(lo)
}

fn keep(scalars: &mut [u32; 256], cell: u8, x: u64) {
    scalars[cell as usize] = x as u32;
    scalars[cell as usize + 1] = (x >> 32) as u32;
}

/// Numbers by chance, the same ones from one seed: xorshift64*.
struct Random(u64);

impl Random {
    fn new(seed: u64) -> Random {
        Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// One below `n`.
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 16) % n as u64) as usize
    }

    fn shuffle<T>(&mut self, all: &mut [T]) {
        for k in (1..all.len()).rev() {
            all.swap(k, self.below(k + 1));
        }
    }
}

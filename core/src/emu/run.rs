//! The machine: waves taking their steps.

use super::access::Reach;
use super::memory::Memory;
use super::program::{Do, Program};
use super::wave::{Mode, Wave, Work};
use super::Fault;

/// Runs one workgroup after another.
pub struct Machine<'a, const W: usize> {
    program: &'a Program<W>,
    memory: &'a Memory<'a>,
    work: Work<W>,
    /// How often each step was taken.
    pub counts: Vec<u64>,
}

impl<'a, const W: usize> Machine<'a, W> {
    /// One for `program` on `memory`.
    pub fn new(program: &'a Program<W>, memory: &'a Memory<'a>) -> Machine<'a, W> {
        Machine {
            program,
            memory,
            work: Work::default(),
            counts: vec![0; program.steps.len()],
        }
    }

    /// Runs `wave` from step `k` until it stops: the step it stopped at.
    pub fn run(&mut self, wave: &mut Wave<W>, mut k: usize) -> Result<(), (usize, Fault)> {
        let reach = Reach {
            global: self.memory,
            lds: &[],
            scratch: &[],
        };
        let steps = &self.program.steps[..];
        loop {
            self.counts[k] += 1;
            match &steps[k] {
                Do::Compute(step) => {
                    if (wave.mode.0 ^ Mode::DEFAULT.0) & step.compute.modes != 0 {
                        let why = "under a MODE that is not the default";
                        return Err((k, Fault::Unknown(why.into())));
                    }
                    (step.run)(wave, step, &mut self.work);
                }
                Do::Access(access) => access.run(wave, reach).map_err(|f| (k, f))?,
                Do::Scalar(load) => {
                    let done = load.run(&mut wave.scalars, self.memory);
                    done.map_err(|f| (k, f))?;
                }
                Do::Go(when, to) => {
                    let goes = when.is_none_or(|(holds, cell)| {
                        let cell = cell as usize;
                        let [lo, hi] = [wave.scalars[cell], wave.scalars[cell + 1]];
                        holds(u64::from(hi) << 32 | u64::from(lo))
                    });
                    if goes {
                        k = *to;
                        continue;
                    }
                }
                Do::Wait(_) | Do::Nothing => {}
                Do::End => return Ok(()),
                Do::Unknown(why) => return Err((k, Fault::Unknown(why.clone()))),
            }
            k += 1;
        }
    }
}

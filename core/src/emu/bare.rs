//! A launch from Python for the tests, until there is `thin.emu`.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::launch::{Array, Call, Value};
use super::program::Program;
use super::wave::{Run, Size, Wave};
use super::Fault;
use crate::diag::Diag;
use crate::image::{Image, Passed};

/// What is wrong: a code, the text, where from the start of the kernel's code.
type Finding = (&'static str, String, Option<usize>);

const GLOBAL: &str = "global-race";

/// An argument.
#[derive(FromPyObject)]
pub enum Argument {
    /// A buffer, by its place among them.
    Buffer(usize),
    /// Its bytes.
    Bytes(Vec<u8>),
}

/// Runs a launch: what was found, and its buffers after it.
#[pyfunction]
#[pyo3(signature = (file, kernel, buffers, args, groups, lanes, lds, threads))]
#[allow(clippy::too_many_arguments)]
pub fn bare_launch<'py>(
    py: Python<'py>,
    file: &[u8],
    kernel: Option<&str>,
    buffers: Vec<Vec<u8>>,
    args: Vec<Argument>,
    groups: [u32; 3],
    lanes: [u32; 3],
    lds: u32,
    threads: usize,
) -> (Vec<Finding>, Vec<Bound<'py, PyBytes>>) {
    let words = |bytes: &Vec<u8>| {
        let dword = |b: &[u8]| {
            let mut all = [0; 4];
            all[..b.len()].copy_from_slice(b);
            AtomicU32::new(u32::from_le_bytes(all))
        };
        bytes.chunks(4).map(dword).collect::<Vec<_>>()
    };
    let given: Vec<_> = buffers.iter().map(words).collect();
    let array = |(words, bytes): (_, &Vec<u8>)| Array {
        name: "an argument",
        words,
        skew: 0,
        len: bytes.len() as u64,
    };
    let given_: Vec<_> = given
        .iter()
        .map(|b| &b[..])
        .zip(&buffers)
        .map(array)
        .collect();
    let done = launch(file, kernel, &given_, args, [groups, lanes], lds, threads);
    let bytes = |(b, old): (&Vec<AtomicU32>, &Vec<u8>)| {
        let all: Vec<u8> = b
            .iter()
            .flat_map(|w| w.load(Relaxed).to_le_bytes())
            .collect();
        PyBytes::new(py, &all[..old.len()])
    };
    let after = given.iter().zip(&buffers).map(bytes).collect();
    let refuse = |d: &Diag| ("refused", format!("{d:?}"), None);
    (
        done.unwrap_or_else(|d| d.iter().map(refuse).collect()),
        after,
    )
}

fn launch(
    file: &[u8],
    kernel: Option<&str>,
    arrays: &[Array],
    args: Vec<Argument>,
    [groups, lanes]: [[u32; 3]; 2],
    lds: u32,
    threads: usize,
) -> Result<Vec<Finding>, Vec<Diag>> {
    let image = Image::read(file, None).map_err(|d| vec![d])?;
    let k = image.kernel(kernel).map_err(|d| vec![d])?;
    let slots: Vec<_> = k
        .args
        .iter()
        .filter(|a| !matches!(a.kind, Passed::Hidden(_)))
        .collect();
    let dynamic = slots.iter().any(|a| matches!(a.kind, Passed::Lds(_)));
    let mut given = Vec::new();
    if args.len() > 1 && slots.len() == 1 {
        // As one C struct.
        let (mut all, mut places) = (Vec::new(), Vec::new());
        for a in args {
            let bytes = match a {
                Argument::Buffer(n) => {
                    places.push((all.len().next_multiple_of(8), n));
                    vec![0; 8]
                }
                Argument::Bytes(b) => b,
            };
            all.resize(all.len().next_multiple_of(bytes.len()), 0);
            all.extend(bytes);
        }
        all.resize(slots[0].at.len(), 0);
        given.push(Value::Bytes(all, places));
    } else {
        for (a, slot) in args.into_iter().zip(slots) {
            if let Passed::Lds(_) = slot.kind {
                given.push(Value::Lds(lds));
                continue;
            }
            given.push(match (a, slot.kind) {
                (Argument::Buffer(n), Passed::Value) => Value::Bytes(vec![0; 8], vec![(0, n)]),
                (Argument::Buffer(n), _) => Value::Array(n),
                (Argument::Bytes(b), _) => Value::Bytes(b, vec![]),
            });
        }
    }
    let call = Call {
        image: &image,
        kernel,
        arrays,
        args: given,
        lds: if dynamic { 0 } else { lds },
        groups,
        lanes,
        threads,
        nth: &|n| n,
    };
    let done = call.run()?;
    let code = image.program(&k);
    let at = match image.target.wave {
        32 => places::<32>(image.target, &code),
        _ => places::<64>(image.target, &code),
    };
    let name = |step: u32| {
        let insts = code
            .get(&(at[step as usize] as usize))
            .into_iter()
            .flat_map(|d| &d.insts);
        insts.map(|i| i.op.name).collect::<Vec<_>>().join(" :: ")
    };
    let place = |step: u32| (at[step as usize] as usize).checked_sub(k.code.start);
    let mut found = Vec::new();
    for s in done.stopped {
        let (code, why) = match s.why {
            Fault::Unmapped { lane, address } => {
                ("out-of-bounds", format!("lane {lane}, {address:#x}"))
            }
            Fault::InFlight(load) => ("missing-wait", format!("the load `{}`", name(load))),
            Fault::Race(r) => (
                [GLOBAL, "lds-race"][usize::from(r.place.0 == 0)],
                format!("with `{}`: {r:?}", name(r.other[0])),
            ),
            Fault::Stuck(others) => ("deadlock", format!("{others:?}")),
            Fault::Unknown(why) => ("refused", why),
            Fault::Unsignalled => ("deadlock", "without its signal".into()),
        };
        let who = format!(
            "{}: {why} (workgroup {}, wave {})",
            name(s.step),
            s.group,
            s.wave
        );
        found.push((code, who, place(s.step)));
    }
    for c in done.clashes {
        let why = format!("`{}` and `{}`: {c:?}", name(c.steps[0]), name(c.steps[1]));
        found.push((GLOBAL, why, place(c.steps[0])));
    }
    Ok(found)
}

/// The address of each step's instruction.
fn places<const W: usize>(
    target: &'static crate::table::Target,
    code: &std::collections::BTreeMap<usize, crate::decode::Decoded>,
) -> Vec<u32>
where
    Wave<W>: Size<Run = Run<W>>,
{
    Program::<W>::new(target, code, [0, 0]).at
}

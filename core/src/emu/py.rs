//! The emulator's door from Python: `python/thin/emu.py` is the other side of it.

use std::sync::atomic::AtomicU32;
use std::sync::Arc;

use pyo3::prelude::*;

use super::launch::{self, Call};
use super::memory::{self, Buffer, Held, Memory};
use super::wave;
use crate::foreign;
use crate::image::{Image, Kernel, Passed};
use crate::lds::Epoch;
use crate::listing::Listing;
use crate::py::{refused, row, rows, Row};

/// What stands where in a kernel compiled here.
#[pyclass(frozen, name = "Listing")]
pub struct PyListing(pub Arc<Listing>);

#[pymethods]
impl PyListing {
    /// What each wave does to the LDS between barriers, for a prover.
    fn epochs(&self) -> Vec<Epoch> {
        self.0.epochs.told()
    }
}

/// A loaded code object.
#[pyclass(frozen)]
pub struct Object(Arc<Image>);

/// One of its kernels.
#[pyclass(frozen, name = "Kernel")]
pub struct PyKernel {
    image: Arc<Image>,
    kernel: Kernel,
    /// What stands where in it.
    pub listing: Arc<Listing>,
}

/// Findings, of which launch each of their places is, and of each launch how often its instructions
/// ran, by address, and which ones nobody checked and why.
type Ran = (Vec<(Row, Vec<usize>)>, Vec<Did>);
type Did = (Vec<(u32, u64)>, Vec<(&'static str, String)>);

#[pymethods]
impl Object {
    #[new]
    #[pyo3(signature = (file, target=None))]
    fn new(file: &[u8], target: Option<&str>) -> PyResult<Object> {
        let image = Image::read(file, target).map_err(|d| refused(vec![d]))?;
        Ok(Object(Arc::new(image)))
    }

    #[getter]
    fn target(&self) -> &'static str {
        self.0.target.name
    }

    #[getter]
    fn kernels(&self) -> Vec<&str> {
        self.0.kernels().collect()
    }

    /// The kernel `name`, or the only one; `listing` is the compiler's, if it was ours.
    #[pyo3(signature = (name=None, listing=None))]
    fn kernel(&self, name: Option<&str>, listing: Option<&PyListing>) -> PyResult<PyKernel> {
        let image = self.0.clone();
        let kernel = image.kernel(name).map_err(|d| refused(vec![d]))?;
        let listing = match listing {
            Some(listing) => listing.0.clone(),
            None => Arc::new(Listing::of(image.target, &image.program(&kernel))),
        };
        Ok(PyKernel {
            image,
            kernel,
            listing,
        })
    }
}

#[pymethods]
impl PyKernel {
    #[getter]
    fn name(&self) -> &str {
        &self.kernel.name
    }

    /// The one workgroup it takes, or none if it takes several.
    #[getter]
    fn group(&self) -> Option<[u32; 3]> {
        self.kernel.group
    }

    /// Its arguments, but for the hidden ones: a name, a kind, the source's type, and where in the block.
    #[getter]
    fn args(&self) -> Vec<(&str, &'static str, &str, usize, usize)> {
        let given = self.kernel.args.iter().filter_map(|a| {
            let kind = match a.kind {
                Passed::Value => "value",
                Passed::Buffer { .. } => "buffer",
                Passed::Lds(_) => "lds",
                Passed::Hidden(_) => return None,
            };
            Some((&*a.name, kind, &*a.ctype, a.at.start, a.at.len()))
        });
        given.collect()
    }

    /// The instruction at `address` and those around it, by address.
    fn around(&self, address: u32) -> Vec<(u32, String)> {
        self.listing.around(address)
    }

    /// Its instructions: address, text, line, and where a branch jumps.
    fn code(&self) -> Vec<(u32, String, u32, Option<u32>)> {
        self.listing.code()
    }

    /// The waits and wait states its code lacks on some path.
    fn check(&self, py: Python) -> Vec<Row> {
        rows(py.detach(|| foreign::check(&self.image, &self.kernel)))
    }
}

/// An array as Python gives it: its name, its address there and here, its bytes, and whether nobody
/// may write it.
type There = (String, u64, usize, u64, bool);

/// A launch: its rank, its kernel, its arguments, its workgroups and the lanes of one, the bytes of
/// LDS that no argument has, the workgroups that run if not all do, and whether it may be that all
/// must be there at once.
type Asked<'py> = (
    u32,
    PyRef<'py, PyKernel>,
    Vec<u8>,
    [[u32; 3]; 2],
    u32,
    Option<Vec<u64>>,
    bool,
);

/// Runs launches, those of a rank one after another and the ranks at once.
#[pyfunction]
pub fn emulate(
    py: Python,
    arrays: Vec<There>,
    launches: Vec<Asked>,
    seed: Option<u64>,
    threads: usize,
) -> PyResult<Ran> {
    let mut memory = Memory::default();
    for (n, (name, base, here, len, fixed)) in arrays.into_iter().enumerate() {
        memory.buffers.push(Buffer {
            name: match &*name {
                "" => format!("array {n}"),
                name => format!("`{name}`"),
            },
            base,
            len,
            skew: here % 4,
            fixed,
            words: Held::Theirs(words(here, len)),
        });
    }
    let calls = launches.iter();
    let calls = calls.map(
        |(rank, kernel, args, [groups, lanes], lds, only, whole)| Call {
            rank: *rank,
            image: &kernel.image,
            kernel: &kernel.kernel,
            listing: &kernel.listing,
            args,
            groups: *groups,
            lanes: *lanes,
            lds: *lds,
            only: only.as_deref(),
            whole: *whole,
        },
    );
    let calls: Vec<Call> = calls.collect();
    let ran = py
        .detach(|| launch::run(&calls, memory, threads, seed))
        .map_err(refused)?;
    let found = ran.found.into_iter().map(|f| (row(f.diag), f.of)).collect();
    let did = ran
        .did
        .into_iter()
        .map(|d| (d.counts, d.unverified))
        .collect();
    Ok((found, did))
}

/// The dwords that the `len` bytes at address `at` lie in.
#[allow(unsafe_code)]
fn words<'a>(at: usize, len: u64) -> &'a [AtomicU32] {
    if len == 0 {
        return &[];
    }
    let dwords = (at % 4 + len as usize).div_ceil(4);
    // SAFETY: `emu.py` holds the array these bytes are of while the kernel runs, and a dword that
    // has one of them is in one page with it. Whoever writes them meanwhile races, atomics or not.
    unsafe { std::slice::from_raw_parts((at - at % 4) as *const AtomicU32, dwords) }
}

/// The dword that nobody wrote, in a run with that seed.
#[pyfunction]
pub fn unwritten(seed: Option<u64>) -> u32 {
    wave::unwritten(seed)
}

/// Where an array of `len` bytes goes, after what ends at `end`.
#[pyfunction]
pub fn place(end: u64, len: u64) -> u64 {
    memory::place(end, len)
}

//! The emulator's door from Python: `python/thin/emu.py` is the other side of it.

use std::sync::atomic::AtomicU32;
use std::sync::Arc;

use pyo3::prelude::*;

use super::entry::Given;
use super::launch::{self, Call};
use super::memory::{self, Array};
use crate::foreign;
use crate::image::{Image, Kernel, Passed};
use crate::listing::Listing;
use crate::py::{refused, row, rows, Row};

/// What stands where in a kernel compiled here.
#[pyclass(frozen, name = "Listing")]
pub struct PyListing(pub Arc<Listing>);

/// A loaded code object.
#[pyclass(frozen)]
pub struct Object(Arc<Image>);

/// One of its kernels.
#[pyclass(frozen, name = "Kernel")]
pub struct PyKernel {
    image: Arc<Image>,
    kernel: Kernel,
    listing: Arc<Listing>,
}

/// An argument as Python gives it.
#[derive(FromPyObject)]
pub enum Value {
    Address(u64),
    Bytes(Vec<u8>),
    Lds((u32,)),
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

    /// The waits and wait states its code lacks on some path.
    fn check(&self, py: Python) -> Vec<Row> {
        rows(py.detach(|| foreign::check(&self.image, &self.kernel)))
    }
}

/// An array as Python gives it: its name, its address there and here, its bytes, and whether nobody
/// may write it.
type There = (String, u64, usize, u64, bool);

/// A launch: its rank, its kernel, its arguments, its workgroups and the lanes of one, the bytes of
/// LDS that no argument has, and the workgroups that run if not all do or in another order.
type Asked<'py> = (
    u32,
    PyRef<'py, PyKernel>,
    Vec<Value>,
    [[u32; 3]; 2],
    u32,
    Option<Vec<u64>>,
);

impl Value {
    fn given(&self) -> Given<'_> {
        match self {
            Value::Address(address) => Given::Address(*address),
            Value::Bytes(bytes) => Given::Bytes(bytes),
            Value::Lds((bytes,)) => Given::Lds(*bytes),
        }
    }
}

/// Runs launches, those of a rank one after another and the ranks at once.
#[pyfunction]
pub fn emulate(
    py: Python,
    arrays: Vec<There>,
    launches: Vec<Asked>,
    seed: Option<u64>,
    threads: usize,
) -> PyResult<Ran> {
    let arrays: Vec<Array> = arrays
        .iter()
        .map(|(name, at, here, len, fixed)| Array {
            name,
            at: *at,
            words: words(*here, *len),
            skew: here % 4,
            len: *len,
            fixed: *fixed,
        })
        .collect();
    let args: Vec<Vec<Given>> = launches
        .iter()
        .map(|l| l.2.iter().map(Value::given).collect())
        .collect();
    let nths: Vec<_> = launches
        .iter()
        .map(|l| {
            let order = l.5.as_ref();
            move |n: u64| order.map_or(n, |order| order[n as usize])
        })
        .collect();
    let calls: Vec<Call> = launches
        .iter()
        .zip(&args)
        .zip(&nths)
        .map(
            |(((rank, kernel, _, [groups, lanes], lds, order), args), nth)| Call {
                rank: *rank,
                image: &kernel.image,
                kernel: &kernel.kernel,
                listing: &kernel.listing,
                args,
                groups: *groups,
                lanes: *lanes,
                lds: *lds,
                count: match order {
                    Some(order) => order.len() as u64,
                    None => groups.iter().map(|n| u64::from(*n)).product(),
                },
                nth,
            },
        )
        .collect();
    let ran = py
        .detach(|| launch::run(&calls, &arrays, threads, seed))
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

/// Where an array of `len` bytes goes, after what ends at `end`.
#[pyfunction]
pub fn place(end: u64, len: u64) -> u64 {
    memory::place(end, len)
}

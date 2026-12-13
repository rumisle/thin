//! The functions of `thin._native` over thin-emu: reading,
//! numbers, memory, machines and clusters. The GEMM checker's binding is
//! `emu_tags`.

mod hw;
mod launch;
mod memory;
mod numbers;
mod program;
mod run;

use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::raise;

/// An emulator error as the class of its cause; a reading
/// error is a `ValueError`.
pub(crate) fn emu_error(py: Python<'_>, error: thin_emu::EmuError) -> PyErr {
    use thin_emu::Cause as C;
    let class = match error.cause {
        None => return PyValueError::new_err(error.message),
        Some(C::Fault) => "EmuError",
        Some(C::Emulator) => "EmuLimit",
        Some(C::Deadlock) => "Deadlock",
        Some(C::Ipc) => "IpcPolicy",
        Some(C::Scope) => "ScopeModel",
        Some(C::InFlight) => "RegisterInFlight",
    };
    let finding = error.finding();
    let err = raise(py, "thin.emu", class, error.message);
    let attached = finding
        .map(|f| finding_object(py, &f))
        .transpose()
        .and_then(|f| err.value(py).setattr("finding", f));
    match attached {
        Ok(()) => err,
        Err(e) => e,
    }
}

/// A launch's error carrying the reports of the run so far (`partial`), when it ran.
pub(crate) fn partial_error(
    py: Python<'_>,
    e: thin_emu::EmuError,
    m: Option<&thin_emu::machine::run::Machine>,
) -> PyResult<PyErr> {
    let err = emu_error(py, e);
    if let Some(m) = m {
        err.value(py)
            .setattr("partial", launch::launch_reports(py, m)?)?;
    }
    Ok(err)
}

/// A finding as `thin.emu.Finding`.
pub(crate) fn finding_object<'py>(
    py: Python<'py>,
    f: &thin_emu::Finding,
) -> PyResult<Bound<'py, PyAny>> {
    let d = PyDict::new(py);
    d.set_item("kind", f.kind.name())?;
    let site = f
        .site
        .as_ref()
        .map(|s| -> PyResult<Bound<'py, PyDict>> {
            let sd = PyDict::new(py);
            sd.set_item("index", s.index)?;
            sd.set_item("offset", s.offset)?;
            sd.set_item("text", &s.text)?;
            sd.set_item("line", s.line)?;
            sd.set_item("rank", s.rank)?;
            sd.set_item("workgroup", s.workgroup)?;
            sd.set_item("wave", s.wave)?;
            sd.set_item("lanes", s.lanes)?;
            Ok(sd)
        })
        .transpose()?;
    d.set_item("site", site)?;
    let dd = PyDict::new(py);
    dd.set_item("address", f.detail.address)?;
    dd.set_item("buffer", &f.detail.buffer)?;
    dd.set_item("offset", f.detail.offset)?;
    dd.set_item("bytes", f.detail.bytes)?;
    dd.set_item("other", &f.detail.other)?;
    dd.set_item("hw", &f.detail.hw)?;
    d.set_item("detail", dd)?;
    d.set_item("message", &f.message)?;
    py.import("thin.emu")?
        .getattr("Finding")?
        .call_method1("of", (d,))
}

/// The process's provenance tables: append-only for
/// the life of the process, shared by every machine and run.
static TABLES: LazyLock<Mutex<thin_emu::Tables>> = LazyLock::new(Mutex::default);

/// The process's tables, locked.
pub(crate) fn tables() -> MutexGuard<'static, thin_emu::Tables> {
    TABLES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A test-only context manager whose block runs on fresh tables; the
/// process's come back at its end. Nothing else resets them.
#[pyclass(module = "thin._native")]
struct FreshTables {
    saved: Option<thin_emu::Tables>,
}

#[pymethods]
impl FreshTables {
    #[new]
    fn new() -> FreshTables {
        FreshTables { saved: None }
    }

    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.saved = Some(std::mem::take(&mut *tables()));
        slf
    }

    #[pyo3(signature = (*_exc))]
    fn __exit__(&mut self, _exc: &Bound<'_, pyo3::types::PyTuple>) {
        if let Some(saved) = self.saved.take() {
            *tables() = saved;
        }
    }
}

/// Adds this module's functions to `thin._native`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FreshTables>()?;
    program::register(m)?;
    numbers::register(m)?;
    memory::register(m)?;
    launch::register(m)?;
    run::register(m)
}

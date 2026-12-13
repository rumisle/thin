//! Code objects for launch: loading (thin-lift) and running (thin-emu)
//! as host values.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::memory::EmuMemory;
use super::run::{options, reports, EmuCluster, HostOptions};
use super::{emu_error, tables};
use thin_emu::machine::launch::{self, ArgKind, Geometry, LaunchSpec, UserValue};

/// A kernel loaded for launch.
#[pyclass(module = "thin._native", frozen)]
struct EmuLaunchSpec {
    inner: LaunchSpec,
    target: &'static str,
    /// The model of reads inside the hardware's hazard bound.
    hw: super::hw::Hw,
}

fn load_error(e: thin_lift::launch::LoadError) -> PyErr {
    PyValueError::new_err(e.0)
}

/// The ELF image of a code object or of an offload bundle's entry.
#[pyfunction]
fn emu_unbundle(bytes: &[u8], target: &str) -> PyResult<Vec<u8>> {
    thin_lift::launch::unbundle(bytes, target).map_err(load_error)
}

/// The kernels of an image (symbols with a descriptor).
#[pyfunction]
fn emu_kernels(image: &[u8]) -> PyResult<Vec<String>> {
    thin_lift::launch::kernels(image).map_err(load_error)
}

/// The target an image is for.
#[pyfunction]
fn emu_image_target(image: &[u8]) -> PyResult<&'static str> {
    thin_lift::object::read(image)
        .map(|o| o.target)
        .map_err(|e| PyValueError::new_err(e.0))
}

/// The static hazard check of one kernel of an image: its findings
/// (`hazard`, or `unsupported` when its code cannot be rebuilt).
#[pyfunction]
fn emu_hazards<'py>(
    py: Python<'py>,
    image: &[u8],
    kernel: &str,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let report = thin_lift::hazard_check::check(image, kernel).map_err(load_error)?;
    (report.findings.iter())
        .map(|f| super::finding_object(py, f))
        .collect()
}

/// The dynamic hazard check's window on a target (instructions).
#[pyfunction]
fn emu_hazard_window(target: &str) -> usize {
    thin_lift::hazard_check::window(target)
}

/// One kernel of an image, loaded for launch.
#[pyfunction]
#[pyo3(signature = (image, kernel=None, listing=None))]
fn emu_load(image: &[u8], kernel: Option<&str>, listing: Option<&str>) -> PyResult<EmuLaunchSpec> {
    let target = thin_lift::object::read(image)
        .map(|o| o.target)
        .map_err(|e| PyValueError::new_err(e.0))?;
    let inner = thin_lift::launch::load_listed(image, kernel, listing).map_err(load_error)?;
    Ok(EmuLaunchSpec {
        inner,
        target,
        hw: super::hw::Hw::default(),
    })
}

/// A thin manifest's facts as host values: (symbol, kernarg_bytes, lds,
/// wgsize, wgy, (vgpr, agpr, sgpr), preload if recorded, args as (name,
/// offset, bytes)).
type ManifestRow = (
    String,
    u32,
    u32,
    u32,
    bool,
    (u32, u32, u32),
    Option<u32>,
    Vec<(String, u32, u32)>,
);

fn kind_name(k: &ArgKind) -> String {
    match k {
        ArgKind::ByValue => "by_value".into(),
        ArgKind::GlobalBuffer => "global_buffer".into(),
        ArgKind::DynamicSharedPointer(_) => "dynamic_shared_pointer".into(),
        ArgKind::Hidden(h) => format!("hidden:{h:?}"),
    }
}

fn user_name(v: UserValue) -> &'static str {
    match v {
        UserValue::DispatchPtr => "dispatch_ptr",
        UserValue::QueuePtr => "queue_ptr",
        UserValue::KernargPtr => "kernarg_ptr",
        UserValue::DispatchId => "dispatch_id",
        UserValue::PrivateSegmentSize => "private_segment_size",
    }
}

/// An argument as (name, offset, size, kind, type name, read only).
type ArgRow = (Option<String>, u32, u32, String, Option<String>, bool);

#[pymethods]
impl EmuLaunchSpec {
    #[getter]
    fn symbol(&self) -> &str {
        &self.inner.symbol
    }

    #[getter]
    fn target(&self) -> &'static str {
        self.target
    }

    #[getter]
    fn kernarg_size(&self) -> u32 {
        self.inner.kernarg_size
    }

    #[getter]
    fn abi(&self) -> (u32, u32) {
        self.inner.abi
    }

    #[getter]
    fn notes(&self) -> Vec<String> {
        self.inner.notes.clone()
    }

    /// The load's findings, as `thin.emu.Finding`s.
    /// The dynamic hazard check over the windows (instruction indices) a
    /// launch of this kernel of `image` executed: (findings, instructions
    /// checked).
    fn hazards_dynamic<'py>(
        &self,
        py: Python<'py>,
        image: &[u8],
        windows: Vec<Vec<usize>>,
    ) -> PyResult<(Vec<Bound<'py, PyAny>>, usize)> {
        let report = thin_lift::hazard_check::dynamic_launched(image, &self.inner, &windows)
            .map_err(load_error)?;
        let f = (report.findings.iter())
            .map(|f| super::finding_object(py, f))
            .collect::<PyResult<_>>()?;
        Ok((f, report.checked))
    }

    /// Prepares the model of reads inside the hardware's hazard bound from
    /// the kernel's code in `image` (once); whether the code could be
    /// checked.
    fn hw_prepare(&self, image: &[u8]) -> PyResult<bool> {
        self.hw.prepare(image, &self.inner).map_err(load_error)
    }

    fn findings<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        (self.inner.findings.iter())
            .map(|f| super::finding_object(py, f))
            .collect()
    }

    #[getter]
    fn float_mode(&self) -> u8 {
        self.inner.float_mode
    }

    #[getter]
    fn args(&self) -> Vec<ArgRow> {
        (self.inner.args.iter())
            .map(|a| {
                let k = kind_name(&a.kind);
                (
                    a.name.clone(),
                    a.offset,
                    a.size,
                    k,
                    a.type_name.clone(),
                    a.read_only,
                )
            })
            .collect()
    }

    #[getter]
    fn globals(&self) -> Vec<(String, u64, u64)> {
        self.inner.image.globals.clone()
    }

    #[getter]
    fn resources<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = &self.inner.resources;
        let d = PyDict::new(py);
        d.set_item("vgpr", r.vgpr)?;
        d.set_item("agpr", r.agpr)?;
        d.set_item("vgpr_meta", r.vgpr_meta)?;
        d.set_item("lds", r.lds)?;
        d.set_item("private", r.private)?;
        d.set_item("wave", r.wave)?;
        d.set_item("max_flat_workgroup_size", r.max_flat_workgroup_size)?;
        d.set_item("reqd_workgroup_size", r.reqd_workgroup_size)?;
        d.set_item("uniform_work_group_size", r.uniform_work_group_size)?;
        Ok(d)
    }

    #[getter]
    fn entry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let e = &self.inner.entry_state;
        let d = PyDict::new(py);
        let user: Vec<(u32, &str)> = e.user.iter().map(|&(f, v)| (f, user_name(v))).collect();
        d.set_item("user", user)?;
        d.set_item("user_count", e.user_count)?;
        d.set_item("preload", e.preload.map(|p| (p.offset, p.length)))?;
        d.set_item("workgroup_ids", e.workgroup_ids)?;
        d.set_item("workgroup_info", e.workgroup_info)?;
        d.set_item("private_wave_offset", e.private_wave_offset)?;
        d.set_item("workitem_ids", e.workitem_ids)?;
        Ok(d)
    }

    /// Checks a thin manifest's facts against the code object.
    fn cross_check(&self, m: ManifestRow) -> PyResult<()> {
        let (symbol, kernarg_bytes, lds, wgsize, wgy, (vgpr, agpr, sgpr), preload, args) = m;
        let m = thin_lift::listing::Manifest {
            symbol,
            kernarg_bytes,
            lds,
            wgsize,
            wgy,
            vgpr,
            agpr,
            sgpr,
            preload,
            args,
        };
        thin_lift::listing::cross_check(&self.inner, &m).map_err(load_error)
    }

    /// A cluster of one rank per entry of `launches` (each rank's queued
    /// explicit kernargs) over a placed image; returns it and the notes.
    #[allow(clippy::too_many_arguments)]
    fn cluster(
        &self,
        py: Python<'_>,
        mem: &mut EmuMemory,
        origin: u64,
        launches: Vec<Vec<Vec<u8>>>,
        geometry: ([u32; 3], [u32; 3], u32, u64),
        firmware: bool,
        opts: HostOptions,
    ) -> PyResult<(EmuCluster, Vec<String>)> {
        let t = thin_targets::get(self.target).map_err(|e| crate::target::target_error(py, e))?;
        let (grid, block, dynamic_lds, heap) = geometry;
        let g = Geometry {
            grid,
            block,
            dynamic_lds,
            heap,
        };
        let watch = self.watch(opts.hazard_watch.clone());
        let hw = self.hw.table(opts.hazard_hw);
        let mut o = options(py, opts)?;
        o.hazard_watch = watch;
        o.hazard_hw = hw;
        let facts = thin_emu::api::facts(t);
        let r = launch::cluster(
            &self.inner,
            &facts,
            &mut mem.inner,
            origin,
            &launches,
            &g,
            o,
            firmware,
        );
        let (inner, notes) = r.map_err(|e| emu_error(py, e))?;
        Ok((EmuCluster { inner }, notes))
    }

    /// The decoded instructions' texts.
    fn texts(&self) -> Vec<String> {
        self.inner.code.ins.iter().map(|i| i.text.clone()).collect()
    }

    /// Places the image in a memory; returns (its buffer, the address of
    /// virtual address 0).
    fn place(&self, py: Python<'_>, mem: &mut EmuMemory, name: &str) -> PyResult<(usize, u64)> {
        (self.inner.image)
            .place(&mut mem.inner, name)
            .map_err(|e| emu_error(py, e))
    }

    /// Each instruction's virtual address.
    fn starts(&self) -> Vec<u64> {
        (self.inner.code.pc_layout.as_ref())
            .map_or_else(Vec::new, |l| l.ranges.iter().map(|r| r.0).collect())
    }

    /// The dynamic hazard check's watched instructions from their
    /// addresses (none: every one).
    fn watch(&self, addresses: Option<Vec<u64>>) -> Option<Vec<usize>> {
        let starts = self.starts();
        addresses.map(|w| {
            (w.iter())
                .filter_map(|a| starts.binary_search(a).ok())
                .collect()
        })
    }

    /// Runs one launch over the whole grid; returns (reports, notes).
    #[allow(clippy::too_many_arguments)]
    fn launch<'py>(
        &self,
        py: Python<'py>,
        mem: &mut EmuMemory,
        origin: u64,
        explicit: &[u8],
        geometry: ([u32; 3], [u32; 3], u32, u64),
        firmware: bool,
        opts: HostOptions,
    ) -> PyResult<(Bound<'py, PyDict>, Vec<String>)> {
        let t = thin_targets::get(self.target).map_err(|e| crate::target::target_error(py, e))?;
        let (grid, block, dynamic_lds, heap) = geometry;
        let g = Geometry {
            grid,
            block,
            dynamic_lds,
            heap,
        };
        let watch = self.watch(opts.hazard_watch.clone());
        let hw = self.hw.table(opts.hazard_hw);
        let mut o = options(py, opts)?;
        o.hazard_watch = watch;
        o.hazard_hw = hw;
        let facts = thin_emu::api::facts(t);
        let r = launch::run_partial(
            &self.inner,
            facts,
            &mut mem.inner,
            &mut tables(),
            origin,
            explicit,
            &g,
            o,
            firmware,
        );
        match r {
            Ok((m, prepared)) => Ok((launch_reports(py, &m)?, prepared.notes)),
            Err((e, m)) => Err(super::partial_error(py, e, m.as_deref())?),
        }
    }
}

/// A launch's reports: the machine's, the dynamic hazard check's windows
/// (instruction indices) and the field shadow's counters when it ran.
pub(super) fn launch_reports<'py>(
    py: Python<'py>,
    m: &thin_emu::machine::run::Machine,
) -> PyResult<Bound<'py, PyDict>> {
    let d = reports(py, &m.reports)?;
    if let Some(f) = &m.field {
        d.set_item("field", f.stats.clone())?;
    }
    let windows: Vec<Vec<usize>> = m.reports.windows.values().cloned().collect();
    d.set_item("windows", windows)?;
    Ok(d)
}

/// Adds this module's classes and functions.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EmuLaunchSpec>()?;
    m.add_function(wrap_pyfunction!(emu_unbundle, m)?)?;
    m.add_function(wrap_pyfunction!(emu_kernels, m)?)?;
    m.add_function(wrap_pyfunction!(emu_image_target, m)?)?;
    m.add_function(wrap_pyfunction!(emu_hazards, m)?)?;
    m.add_function(wrap_pyfunction!(emu_hazard_window, m)?)?;
    m.add_function(wrap_pyfunction!(emu_load, m)?)
}

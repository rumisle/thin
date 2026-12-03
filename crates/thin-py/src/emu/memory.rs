//! Memory and buffers.

use numpy::{PyArray1, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::emu_error;
use crate::input;
use thin_emu::machine::memory::{Memory, Meta};

/// The memory of a run, shared by every rank.
#[pyclass(module = "thin._native")]
pub(crate) struct EmuMemory {
    /// The core memory.
    pub(crate) inner: Memory,
}

#[pymethods]
impl EmuMemory {
    #[new]
    fn new(straddle: u64) -> EmuMemory {
        EmuMemory {
            inner: Memory::new(straddle),
        }
    }

    /// Allocates a buffer; returns its index.
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        &mut self,
        py: Python<'_>,
        name: &str,
        size: u64,
        tagged: bool,
        fill: u8,
        ipc: bool,
        cached: bool,
        uncached: bool,
    ) -> PyResult<usize> {
        let meta = Meta {
            ipc,
            cached,
            uncached,
            ..Meta::default()
        };
        self.inner
            .alloc(name, size, tagged, fill, meta)
            .map_err(|e| emu_error(py, e))
    }

    /// Tracks a buffer as fresh: its first read of a byte nothing wrote
    /// since is an `uninitialized_read` finding.
    fn mark_fresh(&mut self, index: usize) {
        self.inner.mark_fresh(index);
    }

    fn release(&mut self, index: usize) {
        self.inner.release(index);
    }

    fn by_name(&self, name: &str) -> Option<usize> {
        self.inner.by_name(name)
    }

    fn count(&self) -> usize {
        self.inner.bufs.len()
    }

    /// (name, base, size, version, released) of a buffer.
    fn info(&self, index: usize) -> Option<(String, u64, u64, u64, bool)> {
        let b = self.inner.bufs.get(index)?;
        Some((b.name.clone(), b.base, b.size(), b.version, b.released))
    }

    fn versions(&self) -> Vec<u64> {
        self.inner.bufs.iter().map(|b| b.version).collect()
    }

    fn resolve(&self, py: Python<'_>, addr: u64) -> PyResult<(usize, u64)> {
        self.inner.locate(addr).map_err(|e| emu_error(py, e))
    }

    fn resolve_many(&self, addrs: Vec<u64>) -> Vec<(i64, u64)> {
        self.inner.resolve_many(&addrs)
    }

    fn read<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        off: usize,
        n: usize,
    ) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.read(index, off, n))
    }

    /// Copies bytes at `off` into a writable contiguous u8 array (no copy
    /// on the way out); how many were copied.
    fn read_into(
        &self,
        index: usize,
        off: usize,
        mut out: numpy::PyReadwriteArrayDyn<'_, u8>,
    ) -> PyResult<usize> {
        let out = out
            .as_slice_mut()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("a contiguous array"))?;
        Ok(self.inner.read_into(index, off, out))
    }

    /// Writes bytes given as a u8 array (a view of the caller's memory, so
    /// nothing is copied on the way in).
    fn write(
        &mut self,
        index: usize,
        off: usize,
        data: PyReadonlyArrayDyn<'_, u8>,
    ) -> PyResult<()> {
        self.inner.write(index, off, input(&data)?);
        Ok(())
    }

    /// A copy of every byte's tag.
    fn tags<'py>(&self, py: Python<'py>, index: usize) -> Bound<'py, PyArray1<i64>> {
        let t = self
            .inner
            .bufs
            .get(index)
            .map_or_else(Vec::new, |b| b.tags.to_vec());
        PyArray1::from_vec(py, t)
    }

    /// The tags of `n` bytes at an offset (clipped to the buffer).
    fn tags_span<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        offset: u64,
        n: u64,
    ) -> Bound<'py, PyArray1<i64>> {
        let t = self.inner.bufs.get(index).map_or_else(Vec::new, |b| {
            let size = b.data.len() as u64;
            let o = offset.min(size);
            b.tags.slice(o, n.min(size - o))
        });
        PyArray1::from_vec(py, t)
    }

    /// Before a field launch: refuses the other field mode's tags in a
    /// buffer the caller keeps; clears old lint sites (`thin_emu::field::check_buffer`).
    fn field_tags_check(&mut self, index: usize, precision: bool) -> PyResult<()> {
        match self.inner.bufs.get_mut(index) {
            Some(b) => thin_emu::field::check_buffer(b, precision)
                .map_err(pyo3::exceptions::PyTypeError::new_err),
            None => Ok(()),
        }
    }

    /// Replaces the tags of these offsets.
    fn set_tags(
        &mut self,
        index: usize,
        offsets: PyReadonlyArrayDyn<'_, i64>,
        tags: PyReadonlyArrayDyn<'_, i64>,
    ) -> PyResult<()> {
        let (o, t) = (input(&offsets)?, input(&tags)?);
        if let Some(b) = self.inner.bufs.get_mut(index) {
            o.iter().zip(t).for_each(|(off, tag)| {
                b.tags.set(*off as u64, *tag);
            });
        }
        Ok(())
    }

    fn track_traffic(&mut self) {
        self.inner.track_traffic();
    }

    /// The stale reads served (flight events).
    fn events(&self) -> Vec<String> {
        self.inner.flight.events.clone()
    }

    fn end_launch(&mut self, rank: usize) {
        self.inner.flight.end_launch(rank);
    }

    fn scope_model(&self) -> bool {
        self.inner.scope.is_some()
    }

    fn ipc(&self) -> bool {
        self.inner.ipc()
    }
}

/// Adds this module's classes.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EmuMemory>()
}

//! A launch spec's model of reads inside the hardware's hazard bound,
//! prepared once from its code object.

use std::sync::{Arc, OnceLock};

use thin_emu::machine::hwhazard::Shared;
use thin_emu::machine::launch::LaunchSpec;
use thin_lift::launch::LoadError;

/// The tables (measured bounds only, every bound) once prepared; none when
/// the code could not be checked.
#[derive(Default)]
pub(crate) struct Hw(OnceLock<Option<[Shared; 2]>>);

impl Hw {
    /// Prepares the tables of `spec` from `image` (once); whether the code
    /// could be checked.
    pub(crate) fn prepare(&self, image: &[u8], spec: &LaunchSpec) -> Result<bool, LoadError> {
        if let Some(h) = self.0.get() {
            return Ok(h.is_some());
        }
        let h = thin_lift::hazard_check::hw_tables(image, spec)?;
        let ok = h.is_some();
        let _ = self.0.set(h.map(|[a, b]| [Arc::new(a), Arc::new(b)]));
        Ok(ok)
    }

    /// The table of a launch's `hazard_hw` choice (0 off, 1 measured
    /// bounds, 2 every bound), once prepared.
    pub(crate) fn table(&self, choice: u8) -> Option<Shared> {
        let h = self.0.get()?.as_ref()?;
        match choice {
            1 => Some(h[0].clone()),
            2 => Some(h[1].clone()),
            _ => None,
        }
    }
}

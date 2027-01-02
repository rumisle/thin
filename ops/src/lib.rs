//! What each instruction computes: a row a function, on typed values.
//!
//! A crate of its own because the rows are a thousand loops, most of what there is to compile, and
//! seldom change. The emulator finds an instruction's row by name. The compiler needs only
//! [`FieldName`] and the buffers' descriptors.

#[macro_use]
pub mod wave;
#[macro_use]
pub mod matrix;
pub mod across;
mod field;
pub mod sem;

pub use field::FieldName;
use wave::Compute;

#[path = "../../tables/semantics/mod.rs"]
#[rustfmt::skip]
// (`!(a < b)` of a NaN; and a row is for several types, one of which may need no cast.)
#[allow(clippy::double_comparisons, clippy::neg_cmp_op_on_partial_ord)]
#[allow(clippy::useless_conversion, clippy::unnecessary_cast)]
mod table;
#[path = "../../tables/matrix.rs"]
#[rustfmt::skip]
mod matrix_table;

pub use table::codes::{
    lane_of, of_mode, part_of, Buffer, Buffers, CDNA_BUFFERS, RDNA4_BUFFERS, TTMPS, WIDE_DPP,
};

/// How we know what an instruction computes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Known {
    /// Compared with that chip.
    Measured,
    /// AMD's guide says so.
    Manual,
    /// As another chip does, unchecked on this one.
    Copied(&'static str),
    /// Nobody says.
    Assumed(&'static str),
}

/// What an instruction does to the caches.
#[derive(Clone, Copy, Debug)]
pub struct Cache {
    /// Writes back.
    pub back: bool,
    /// Drops what the vector cache holds.
    pub vector: bool,
    /// Drops what the scalar cache holds.
    pub scalar: bool,
}

/// What an instruction does.
#[derive(Clone, Copy, Debug)]
pub enum Sem {
    /// Computes.
    Compute(Compute),
    /// Moves dwords between memory and registers, or a store its low bytes, as they are.
    Copy,
    /// Loads, and makes the result of what was loaded and, if it takes that, what the register held.
    Load(Compute),
    /// Stores what this makes of the data.
    Store(Compute),
    /// Changes memory at once, by a function of what it held and the instruction's data.
    Atomic(Compute),
    /// Works on the caches, as far as its scope says.
    Cache(Cache),
    /// Signals the workgroup's barrier, waits for it, or does both.
    Barrier([bool; 2]),
    /// Keeps the address of what follows it, if it has a result, and goes to the address or the
    /// label it is given, if it is.
    Far,
    /// Goes on elsewhere if this holds of what it reads.
    Go(fn(u64) -> bool),
    /// This message gives the VGPRs back, which nothing may use after it.
    Last(u64),
    /// Nothing a program can see.
    Nothing,
}

impl Sem {
    /// The function in it.
    pub fn compute(&self) -> Option<&Compute> {
        match self {
            Sem::Compute(f) | Sem::Load(f) | Sem::Store(f) | Sem::Atomic(f) => Some(f),
            _ => None,
        }
    }
}

/// An instruction on some targets.
#[derive(Debug)]
pub struct Row {
    /// Its names, without the suffixes of encodings, or dotted those that several share.
    pub name: &'static str,
    /// The targets.
    pub targets: &'static [&'static str],
    /// What it computes.
    pub sem: Sem,
    /// How we know, where it was not measured.
    pub known: Known,
}

const fn row(name: &'static str, sem: Sem) -> Row {
    Row {
        name,
        targets: &["gfx1201", "gfx942", "gfx950"],
        sem,
        known: Known::Manual,
    }
}

impl Row {
    /// This, on some targets only.
    const fn on(self, targets: &'static [&'static str]) -> Row {
        Row { targets, ..self }
    }

    /// This, known of another target.
    const fn copied(self, target: &'static str) -> Row {
        Row {
            known: Known::Copied(target),
            ..self
        }
    }

    /// This, known from nobody.
    const fn assumed(self, what: &'static str) -> Row {
        Row {
            known: Known::Assumed(what),
            ..self
        }
    }
}

/// What a [`Compute`] can be told, for the row it is in.
macro_rules! told {
    ($($name:ident($($x:ident: $t:ty),*)),+) => {
        impl Row {$(
            const fn $name(mut self, $($x: $t),*) -> Row {
                if let Sem::Compute(f) | Sem::Load(f) | Sem::Store(f) | Sem::Atomic(f) = &mut self.sem {
                    *f = (*f).$name($($x),*);
                }
                self
            }
        )+}
    };
}

told!(
    any_mode(),
    guessing(bits: u32, what: &'static str),
    clamped(other: &'static Compute),
    about(known: fn(u64) -> bool),
    keeps(),
    unclamped(),
    constants(format: sem::format::Format, twice: bool),
    high(),
    exec(exec: wave::Exec),
    fields(names: &'static [FieldName])
);

/// The instructions of a target that were compared with the chip.
pub use table::measured::MEASURED;

/// Every row.
pub fn rows() -> impl Iterator<Item = &'static Row> {
    let all = table::ROWS.iter().copied().flatten().copied().flatten();
    all.chain(matrix_table::ROWS)
}

//! thin's compiler: a recorded kernel in, a checked code object out.
//!
//! One path, in order: `verify` the instructions, count the `waits`, prove
//! `ranges` and `lds`, `alloc` registers, place the `hazards`, `encode`, and
//! wrap the bytes as an `object`. Each step reads the kernel and returns what
//! it found wrong; the first step with findings ends the compilation.

pub mod alloc;
pub mod check;
pub mod compile;
pub mod decode;
pub mod diag;
pub mod emu;
pub mod encode;
pub mod facts;
pub mod flow;
pub mod foreign;
pub mod hazards;
pub mod image;
pub mod ir;
pub mod lds;
pub mod listing;
pub mod live;
pub mod object;
pub mod prefetch;
pub mod print;
pub mod profile;
mod py;
pub mod ranges;
pub mod span;
pub mod table;
pub mod trace;
pub mod verify;
pub mod waits;

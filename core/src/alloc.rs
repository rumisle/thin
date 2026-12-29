//! Registers for values. A stand-in: each value gets registers of its own.

use std::collections::HashMap;

use crate::ir::{File, Func, VIRTUAL};

/// Places every value of `f`.
pub fn place(f: &mut Func) {
    let mut free = [0; 3];
    for v in f.values.iter().filter(|v| v.pin.is_some()) {
        let end = v.pin.map_or(0, |p| p + v.n);
        free[v.file as usize] = end.max(free[v.file as usize]);
    }
    let mut placed = HashMap::new();
    for v in f.values.iter_mut().filter(|v| v.cell >= VIRTUAL) {
        let free = &mut free[v.file as usize];
        let align = match v.file {
            File::S => v.n.next_power_of_two().min(4),
            _ => f.target.vector_align,
        };
        v.cell = *placed.entry(v.cell).or_insert_with(|| {
            let at = v
                .pin
                .unwrap_or_else(|| free.next_multiple_of(align.max(v.align)));
            *free = (*free).max(at + v.n);
            v.file.base() + at
        });
    }
}

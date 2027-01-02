//! The one door from Python: a record in, a compiled kernel out. DESIGN.md describes the record.

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBytes, PyDict, PyString, PyTuple};

use crate::diag::{Diag, Kind, Loc};
use crate::emu::py::{emulate, place, unwritten, Object, PyKernel, PyListing};
use crate::facts::facts;
use crate::ir::{
    Arg, Cell, Claim, Field, File, Func, Inst, Item, Launch, Operand, Value, What, VIRTUAL,
};
use crate::profile::Plan;
use crate::table::{self, FieldName, Target};
use crate::trace::costs;
use crate::{compile, verify};

create_exception!(
    _core,
    Refused,
    PyException,
    "What the compiler found wrong: a list of findings."
);

type Any<'py> = Bound<'py, PyAny>;

/// The assembly, the code object, its facts, a summary and what it rests on, and what stands where in the code.
type Compiled<'py> = (
    String,
    Bound<'py, PyBytes>,
    Bound<'py, PyDict>,
    (String, [Vec<(u32, String)>; 2]),
    PyListing,
);

/// Compiles a record.
#[pyfunction]
#[pyo3(name = "compile")]
fn compile_record<'py>(
    py: Python<'py>,
    target: &str,
    symbol: String,
    values: Vec<Bound<'py, PyTuple>>,
    items: Vec<Bound<'py, PyTuple>>,
    launch: Launch,
) -> PyResult<Compiled<'py>> {
    let mut f = Func {
        target: known(target)?,
        symbol,
        values: Vec::new(),
        items: Vec::new(),
        launch,
    };
    let mut next = VIRTUAL;
    for row in &values {
        let value = read_value(&f.values, row, next)?;
        next = next.max(value.cell + value.n);
        f.values.push(value);
    }
    let mut found = Vec::new();
    for item in &items {
        let item = read_item(&f, item, &mut found)?;
        f.items.extend(item);
    }
    let done = match found.is_empty() {
        true => py.detach(|| compile::compile(f)),
        false => Err(found),
    };
    let o = done.map_err(refused)?;
    let facts = o.facts.into_py_dict(py)?;
    let object = PyBytes::new(py, &o.object);
    let listing = PyListing(Arc::new(o.listing));
    Ok((o.assembly, object, facts, (o.summary, o.trusted), listing))
}

fn known(target: &str) -> PyResult<&'static Target> {
    table::target(target).ok_or_else(|| PyValueError::new_err(format!("no target {target:?}")))
}

/// A finding as Python has it: kind, code, message, labels, notes, help.
pub type Row = (
    &'static str,
    &'static str,
    String,
    Vec<(Loc, String)>,
    Vec<String>,
    Vec<String>,
);

pub fn rows(found: Vec<Diag>) -> Vec<Row> {
    found.into_iter().map(row).collect()
}

pub fn row(d: Diag) -> Row {
    let kind = match d.kind {
        Kind::Form => "form",
        Kind::Schedule => "schedule",
        Kind::Assign => "assign",
        Kind::Range => "range",
        Kind::Mem => "mem",
        Kind::Launch => "launch",
        Kind::Run => "run",
    };
    let labels = d.labels.into_iter().map(|l| (l.loc, l.text)).collect();
    (kind, d.code, d.message, labels, d.notes, d.help)
}

pub fn refused(found: Vec<Diag>) -> PyErr {
    Refused::new_err((rows(found),))
}

/// A value; `next` is the first cell no value has.
fn read_value(before: &[Value], row: &Bound<'_, PyTuple>, next: Cell) -> PyResult<Value> {
    let (file, n, align, pin, same_as, names): (_, _, _, _, Option<usize>, _) = row.extract()?;
    let file = match file {
        'v' => File::V,
        's' => File::S,
        _ => File::A,
    };
    let cell = same_as.map_or(next, |v| before[v].cell);
    Ok(Value {
        file,
        n,
        align,
        pin,
        names,
        cell,
    })
}

/// An item; none for what there is no such thing as, which `found` then says.
fn read_item(f: &Func, t: &Bound<'_, PyTuple>, found: &mut Vec<Diag>) -> PyResult<Option<Item>> {
    let kind = t.get_item(0)?;
    let mut text = String::new();
    let (loc, what) = match kind.cast::<PyString>()?.to_str()? {
        "i" => match inst(f, t, found)? {
            Some(i) => (i.loc, What::Inst(Box::new(i))),
            None => return Ok(None),
        },
        "label" => {
            let (_, name, loc, conservative): (Any, _, _, _) = t.extract()?;
            (loc, What::Label { name, conservative })
        }
        "wait" => {
            text = t.get_item(7)?.extract::<Option<_>>()?.unwrap_or_default();
            (t.get_item(6)?.extract()?, What::Wait(t.extract()?))
        }
        "claim" => {
            let (_, kind, regs, range, loc, why): (Any, String, _, (i64, i64), _, _) =
                t.extract()?;
            text = why;
            let claim = match kind.as_str() {
                "uniform" => Claim::Uniform,
                "assume" => Claim::Assume(range.0, range.1),
                "discard" => Claim::Discard,
                "must_read" => Claim::MustRead,
                other => return Err(PyValueError::new_err(format!("a claim {other:?}"))),
            };
            (loc, What::Claim(claim, regs))
        }
        "comment" => (0, What::Comment(t.get_item(1)?.extract()?)),
        "enter" => (t.get_item(1)?.extract()?, What::Enter),
        "leave" => (t.get_item(1)?.extract()?, What::Leave),
        other => return Err(PyValueError::new_err(format!("an item {other:?}"))),
    };
    Ok(Some(Item { what, loc, text }))
}

fn inst(f: &Func, t: &Bound<'_, PyTuple>, found: &mut Vec<Diag>) -> PyResult<Option<Inst>> {
    type Row<'py> = (
        Any<'py>,
        Bound<'py, PyString>,
        Vec<Any<'py>>,
        Option<BTreeMap<String, Field>>,
        u32,
        String,
        Option<Bound<'py, PyDict>>,
    );
    let (_, name, args, fields, loc, comment, extra): Row = t.extract()?;
    let args = args.iter().map(|a| operand(f, a));
    let args = args.collect::<PyResult<Vec<_>>>()?;
    let (mut known, mut unknown) = (Vec::new(), Vec::new());
    for (name, value) in fields.unwrap_or_default() {
        match FieldName::of(&name) {
            Some(field) => known.push((field, value)),
            None => unknown.push(name),
        }
    }
    let name = name.to_str()?;
    let Some(op) = f.target.op(name, args.len(), &known) else {
        found.push(verify::no_op(f.target, name, args.len(), loc));
        return Ok(None);
    };
    if !unknown.is_empty() {
        found.extend(unknown.iter().map(|field| verify::no_field(op, field, loc)));
        return Ok(None);
    }
    let mut i = Inst {
        args,
        fields: known,
        ..Inst::new(op, Vec::new(), loc, &comment)
    };
    for (key, v) in extra.iter().flatten() {
        match key.cast::<PyString>()?.to_str()? {
            "auto" => i.auto = true,
            "droppable" => i.droppable = true,
            "tag" => i.tag = v.extract()?,
            "waves" => i.waves = v.extract()?,
            "access" => i.access = v.extract()?,
            other => return Err(PyValueError::new_err(format!("an instruction's {other:?}"))),
        }
    }
    Ok(Some(i))
}

/// An operand, by what it is made of.
fn operand(f: &Func, v: &Any<'_>) -> PyResult<Operand> {
    let (arg, mods) = match v.cast::<PyTuple>() {
        Ok(t) if t.len() == 4 => (Arg::Reg(t.extract()?), t.get_item(3)?.extract()?),
        Ok(t) => {
            let (name, mods): (String, u8) = t.extract()?;
            let register = f.target.register(&name);
            (
                register.map_or(Arg::Label(name), |(cell, n)| Arg::Named(cell, n)),
                mods,
            )
        }
        Err(_) => match v.extract() {
            Ok(n) => (Arg::Int(n), 0),
            Err(_) => (Arg::Float(v.extract()?), 0),
        },
    };
    Ok(Operand {
        arg,
        neg: mods & 1 != 0,
        abs: mods & 2 != 0,
    })
}

/// The compiler and the emulator.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compile_record, m)?)?;
    m.add_function(wrap_pyfunction!(facts, m)?)?;
    m.add_function(wrap_pyfunction!(place, m)?)?;
    m.add_function(wrap_pyfunction!(unwritten, m)?)?;
    m.add_function(wrap_pyfunction!(emulate, m)?)?;
    m.add_class::<Object>()?;
    m.add_class::<PyKernel>()?;
    m.add_class::<PyListing>()?;
    m.add_class::<Plan>()?;
    m.add_function(wrap_pyfunction!(costs, m)?)?;
    m.add("TARGETS", table::TARGETS.map(|t| t.name).to_vec())?;
    m.add("Refused", m.py().get_type::<Refused>())
}

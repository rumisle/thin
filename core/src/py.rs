//! The one door from Python: a record in, a compiled kernel out. DESIGN.md describes the record.

use std::collections::BTreeMap;

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString, PyTuple};

use crate::diag::{Diag, Kind};
use crate::facts::facts;
use crate::ir::{
    Arg, Cell, Claim, Field, File, Func, Inst, Item, Landing, Launch, Operand, Reg, Value, What,
    VIRTUAL,
};
use crate::table::{self, Target};
use crate::{compile, verify};

create_exception!(
    _core,
    Refused,
    PyException,
    "What the compiler found wrong: a list of findings."
);

type Any<'py> = Bound<'py, PyAny>;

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
) -> PyResult<(String, Bound<'py, PyBytes>, Bound<'py, PyDict>, String)> {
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
        true => py.detach(|| compile::compile(&mut f)),
        false => Err(found),
    };
    let o = done.map_err(refused)?;
    let facts = PyDict::new(py);
    for (name, n) in o.facts {
        facts.set_item(name, n)?;
    }
    facts.set_item("lds_epochs", o.epochs)?;
    facts.set_item("mix", o.mix)?;
    Ok((o.assembly, PyBytes::new(py, &o.object), facts, o.summary))
}

fn known(target: &str) -> PyResult<&'static Target> {
    table::target(target).ok_or_else(|| PyValueError::new_err(format!("no target {target:?}")))
}

fn refused(found: Vec<Diag>) -> PyErr {
    let row = |d: Diag| {
        let kind = match d.kind {
            Kind::Form => "form",
            Kind::Schedule => "schedule",
            Kind::Assign => "assign",
            Kind::Range => "range",
            Kind::Mem => "mem",
        };
        let labels: Vec<_> = d.labels.into_iter().map(|l| (l.loc, l.text)).collect();
        (kind, d.code, d.message, labels, d.notes, d.help)
    };
    Refused::new_err((found.into_iter().map(row).collect::<Vec<_>>(),))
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
            type Row<'py> = (Any<'py>, Vec<Reg>, Vec<usize>, Vec<String>, Vec<String>);
            let (row, tail) = (t.get_slice(0, 5).extract::<Row>()?, t.get_slice(5, 8));
            let (_, regs, regions, tags, names) = row;
            let (left, loc, comment): (_, _, Option<_>) = tail.extract()?;
            text = comment.unwrap_or_default();
            let regs = regs.into_iter().map(Landing::Reg);
            let regions = regions.into_iter().map(Landing::Region);
            let mut all: Vec<_> = regs
                .chain(regions)
                .chain(tags.into_iter().map(Landing::Tag))
                .collect();
            for name in names {
                match f.target.counters(&name) {
                    Some(some) => all.extend(some.iter().map(|&c| Landing::Counter(c))),
                    None => found.push(verify::no_counter(f.target, &name, loc)),
                }
            }
            (loc, What::Wait(all, left))
        }
        "claim" => {
            let (_, kind, regs, lo, hi, loc, why): (Any, String, _, _, _, _, _) = t.extract()?;
            text = why;
            let claim = match kind.as_str() {
                "uniform" => Claim::Uniform,
                "undefined" => Claim::Undefined,
                "discard" => Claim::Discard,
                _ => Claim::Assume(lo, hi),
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
        String,
        Vec<Any<'py>>,
        Option<BTreeMap<String, Field>>,
        u32,
        String,
        Option<Bound<'py, PyDict>>,
    );
    let (_, name, args, fields, loc, comment, extra): Row = t.extract()?;
    let args = args
        .iter()
        .map(|a| operand(f, a))
        .collect::<PyResult<Vec<_>>>()?;
    let fields: Vec<_> = fields.unwrap_or_default().into_iter().collect();
    let Some(op) = f.target.op(&name, args.len(), &fields) else {
        found.push(verify::no_op(f.target, &name, args.len(), loc));
        return Ok(None);
    };
    let mut i = Inst {
        args,
        fields,
        ..Inst::new(op, Vec::new(), loc, &comment)
    };
    for (key, v) in extra.iter().flatten() {
        match key.cast::<PyString>()?.to_str()? {
            "auto" => i.auto = true,
            "droppable" => i.droppable = true,
            "raw" => i.raw = true,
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
            let named = f
                .target
                .register(&name)
                .map(|(cell, n)| Arg::Named(cell, n));
            (named.unwrap_or(Arg::Label(name)), mods)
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

/// The compiler.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compile_record, m)?)?;
    m.add_function(wrap_pyfunction!(facts, m)?)?;
    m.add("TARGETS", table::TARGETS.map(|t| t.name).to_vec())?;
    m.add("Refused", m.py().get_type::<Refused>())
}

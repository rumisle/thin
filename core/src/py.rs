//! The one door from Python: a record in, a compiled kernel out. DESIGN.md
//! describes the record.

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyTuple};

use crate::compile::{self, Notes};
use crate::diag::{Diag, Kind};
use crate::ir::{
    Access, Arg, Claim, Field, File, Func, Inst, Item, Operand, Param, Reg, Region, Value, Wait,
    What, VIRTUAL,
};
use crate::table::{self, NoOp, Target};

create_exception!(
    _core,
    Refused,
    PyException,
    "What the compiler found wrong: a list of findings."
);

type List<'py> = Vec<Bound<'py, PyTuple>>;

/// Compiles a record.
#[pyfunction]
#[pyo3(name = "compile")]
fn compile_record<'py>(
    py: Python<'py>,
    target: &str,
    symbol: String,
    values: List<'py>,
    items: List<'py>,
    launch: &Bound<'py, PyDict>,
    _options: &Bound<'py, PyAny>,
) -> PyResult<(String, Bound<'py, PyBytes>, String, String)> {
    let target = table::target(target).ok_or_else(|| PyValueError::new_err("no such target"))?;
    let (mut f, notes) = kernel(target, symbol, &values, launch)?;
    let mut found = Vec::new();
    for item in &items {
        match read_item(&f, item)? {
            Ok(item) => f.items.push(item),
            Err(diag) => found.push(*diag),
        }
    }
    let done = match found.is_empty() {
        true => py.detach(|| compile::compile(&mut f, &notes)),
        false => Err(found),
    };
    match done {
        Ok(o) => Ok((
            o.assembly,
            PyBytes::new(py, &o.object),
            o.manifest,
            o.summary,
        )),
        Err(found) => Err(Refused::new_err((found
            .into_iter()
            .map(finding)
            .collect::<Vec<_>>(),))),
    }
}

type Finding = (
    &'static str,
    &'static str,
    String,
    Vec<(u32, String)>,
    Vec<String>,
    Vec<String>,
);

fn finding(d: Diag) -> Finding {
    let kind = match d.kind {
        Kind::Form => "form",
        Kind::Schedule => "schedule",
        Kind::Assign => "assign",
        Kind::Range => "range",
        Kind::Mem => "mem",
    };
    let labels = d.labels.into_iter().map(|l| (l.loc, l.text)).collect();
    (kind, d.code, d.message, labels, d.notes, d.help)
}

/// The kernel without its stream.
fn kernel(
    target: &'static Target,
    symbol: String,
    values: &List<'_>,
    launch: &Bound<'_, PyDict>,
) -> PyResult<(Func, Notes)> {
    fn get<'py, T: for<'a> FromPyObject<'a, 'py>>(
        d: &Bound<'py, PyDict>,
        key: &str,
    ) -> PyResult<T> {
        let v = d
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("no {key}")))?;
        v.extract().map_err(Into::into)
    }
    let mut next = VIRTUAL;
    let mut all: Vec<Value> = Vec::new();
    for v in values {
        type Row = (String, u32, u32, Option<u32>, Option<usize>, String);
        let (file, n, align, pin, same_as, name): Row = v.extract()?;
        let file = match file.as_str() {
            "v" => File::V,
            "s" => File::S,
            _ => File::A,
        };
        let cell = same_as.map_or(next, |v| all[v].cell);
        next = next.max(cell + n);
        all.push(Value {
            file,
            n,
            align,
            pin,
            name,
            cell,
        });
    }
    let json = launch.py().import("json")?;
    let mut manifest = Vec::new();
    for key in ["args", "build", "grid", "max_grid", "needs"] {
        let text = json.call_method1("dumps", (launch.get_item(key)?,))?;
        manifest.push((key.to_owned(), text.extract()?));
    }
    let args: Vec<Bound<'_, PyDict>> = get(launch, "args")?;
    let params = args.iter().map(|a| {
        Ok(Param {
            name: get(a, "name")?,
            kind: get(a, "kind")?,
            offset: get(a, "offset")?,
            bytes: get(a, "bytes")?,
            lo: a.get_item("lo")?.map_or(Ok(None), |v| v.extract())?,
            hi: a.get_item("hi")?.map_or(Ok(None), |v| v.extract())?,
            divisor: get(a, "divisor")?,
        })
    });
    let regions: Vec<(String, u32, u32, Vec<String>)> = get(launch, "regions")?;
    let regions = regions.into_iter();
    let wave_reg: Option<(u32, u32, u32)> = get(launch, "wave_reg")?;
    let f = Func {
        target,
        symbol,
        values: all,
        items: Vec::new(),
        regions: regions
            .map(|(name, base, size, within)| Region {
                name,
                base,
                size,
                within,
            })
            .collect(),
        lds: get(launch, "lds")?,
        params: params.collect::<PyResult<_>>()?,
        kernarg: get(launch, "kernarg")?,
        wgsize: get(launch, "wgsize")?,
        wg: get(launch, "wg")?,
        preload: get(launch, "preload")?,
        max_grid: get(launch, "max_grid")?,
        wave_reg: wave_reg.map(reg),
        by_wave: get(launch, "by_wave")?,
        limits: get(launch, "limits")?,
        ablated: get(launch, "ablated")?,
    };
    let layout = get(launch, "layout")?;
    Ok((f, Notes { layout, manifest }))
}

fn reg((val, lo, n): (u32, u32, u32)) -> Reg {
    Reg { val, lo, n }
}

/// An item, or why there is no such instruction.
fn read_item(f: &Func, t: &Bound<'_, PyTuple>) -> PyResult<Result<Item, Box<Diag>>> {
    let at = |k| t.get_item(k);
    let regs = |k| Ok::<_, PyErr>(at(k)?.extract::<Vec<_>>()?.into_iter().map(reg).collect());
    let mut text = String::new();
    let kind: String = at(0)?.extract()?;
    let (what, loc) = match kind.as_str() {
        "i" => {
            let loc = at(4)?.extract()?;
            match inst(f, t, loc)? {
                Ok(i) => (What::Inst(Box::new(i)), loc),
                Err(d) => return Ok(Err(d)),
            }
        }
        "label" => {
            let (name, conservative) = (at(1)?.extract()?, at(3)?.extract()?);
            (What::Label { name, conservative }, at(2)?.extract()?)
        }
        "wait" => {
            text = at(7)?.extract::<Option<_>>()?.unwrap_or_default();
            let names: Vec<String> = at(4)?.extract()?;
            let known = |n: &String| f.target.counters.iter().position(|c| c.name == n);
            let wait = Wait {
                regs: regs(1)?,
                regions: at(2)?.extract()?,
                tags: at(3)?.extract()?,
                counters: names.iter().filter_map(known).collect(),
                left: at(5)?.extract()?,
            };
            (What::Wait(wait), at(6)?.extract()?)
        }
        "claim" => {
            text = at(6)?.extract()?;
            let claim = match at(1)?.extract::<String>()?.as_str() {
                "uniform" => Claim::Uniform,
                "undefined" => Claim::Undefined,
                "discard" => Claim::Discard,
                _ => Claim::Assume(at(3)?.extract()?, at(4)?.extract()?),
            };
            (What::Claim(claim, regs(2)?), at(5)?.extract()?)
        }
        "comment" => (What::Comment(at(1)?.extract()?), 0),
        "enter" => (What::Enter, at(1)?.extract()?),
        "leave" => (What::Leave, at(1)?.extract()?),
        other => return Err(PyValueError::new_err(format!("an item {other:?}"))),
    };
    Ok(Ok(Item { what, loc, text }))
}

fn inst(f: &Func, t: &Bound<'_, PyTuple>, loc: u32) -> PyResult<Result<Inst, Box<Diag>>> {
    let name: String = t.get_item(1)?.extract()?;
    let args = t.get_item(2)?.try_iter()?.map(|a| operand(f, &a?));
    let args: Vec<Operand> = args.collect::<PyResult<_>>()?;
    let fields: Option<Bound<'_, PyDict>> = t.get_item(3)?.extract()?;
    let fields = fields
        .iter()
        .flatten()
        .map(|(k, v)| Ok((k.extract()?, field(&v)?)));
    let fields = fields.collect::<PyResult<Vec<_>>>()?;
    let op = match f.target.op(&name, args.len(), &fields) {
        Ok(op) => op,
        Err(why) => return Ok(Err(Box::new(unknown(f, &name, args.len(), loc, why)))),
    };
    let extra: Option<Bound<'_, PyDict>> = t.get_item(6)?.extract()?;
    let get = |key| extra.as_ref().map_or(Ok(None), |e| e.get_item(key));
    let access: Option<(usize, String, String)> =
        get("access")?.map_or(Ok(None), |v| v.extract().map(Some))?;
    let flag = |key| Ok::<_, PyErr>(get(key)?.is_some());
    Ok(Ok(Inst {
        op,
        args,
        fields,
        loc,
        comment: t.get_item(5)?.extract::<Option<_>>()?.unwrap_or_default(),
        auto: flag("auto")?,
        droppable: flag("droppable")?,
        raw: flag("raw")?,
        tag: get("tag")?.map(|v| v.extract()).transpose()?,
        access: access.map(|(region, what, ordered)| Access {
            region,
            what,
            ordered,
        }),
        waves: get("waves")?.map(|v| v.extract()).transpose()?,
    }))
}

/// Why the target has no `name` of `n` operands.
fn unknown(f: &Func, name: &str, n: usize, loc: u32, why: NoOp) -> Diag {
    let target = f.target.name;
    match why {
        NoOp::Name(nearest) => Diag::new(
            Kind::Form,
            "unknown-op",
            loc,
            format!("{target} has no `{name}`"),
        )
        .help(format!("the nearest name is `{nearest}`")),
        NoOp::Count(mut takes) => {
            takes.sort_unstable();
            takes.dedup();
            let takes: Vec<String> = takes.iter().map(usize::to_string).collect();
            let takes = takes.join(" or ");
            Diag::new(
                Kind::Form,
                "operand-count",
                loc,
                format!("`{name}` takes {takes} operands, not {n}"),
            )
        }
    }
}

/// An operand, by what it is made of.
fn operand(f: &Func, v: &Bound<'_, PyAny>) -> PyResult<Operand> {
    let plain = |arg| Operand {
        arg,
        neg: false,
        abs: false,
    };
    if let Ok(t) = v.cast::<PyTuple>() {
        let (arg, mods): (_, u8) = match t.len() {
            4 => {
                let (val, lo, n, mods) = t.extract()?;
                (Arg::Reg(Reg { val, lo, n }), mods)
            }
            _ => {
                let (name, mods): (String, _) = t.extract()?;
                (named(f, name)?, mods)
            }
        };
        return Ok(Operand {
            arg,
            neg: mods & 1 != 0,
            abs: mods & 2 != 0,
        });
    }
    match v.extract::<i64>() {
        Ok(n) => Ok(plain(Arg::Int(n))),
        Err(_) => Ok(plain(Arg::Float(v.extract()?))),
    }
}

fn named(f: &Func, name: String) -> PyResult<Arg> {
    if name.starts_with('.') {
        return Ok(Arg::Label(name));
    }
    let known = f
        .target
        .register(&name)
        .or((name == "off").then_some((0, 0)));
    let (cell, n) = known.ok_or_else(|| PyValueError::new_err(format!("no register {name}")))?;
    Ok(Arg::Named(cell, n))
}

fn field(v: &Bound<'_, PyAny>) -> PyResult<Field> {
    if let Ok(b) = v.cast::<PyBool>() {
        return Ok(Field::Int(b.is_true().into()));
    }
    if let Ok(n) = v.extract::<i64>() {
        return Ok(Field::Int(n));
    }
    if let Ok(name) = v.extract::<String>() {
        return Ok(Field::Name(name));
    }
    Ok(Field::Bits(v.extract()?))
}

/// What the DSL must know of a target.
#[pyfunction]
fn facts<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    let t = table::target(name).ok_or_else(|| PyValueError::new_err("no such target"))?;
    let d = PyDict::new(py);
    d.set_item("wave", t.wave)?;
    d.set_item("lds_max", t.lds_max)?;
    d.set_item("vgprs", t.files[0])?;
    d.set_item("sgprs", t.files[1])?;
    d.set_item("agprs", t.files[2])?;
    d.set_item("preload", t.object.preload)?;
    d.set_item(
        "counters",
        t.counters.iter().map(|c| c.name).collect::<Vec<_>>(),
    )?;
    Ok(d)
}

/// The compiler.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compile_record, m)?)?;
    m.add_function(wrap_pyfunction!(facts, m)?)?;
    m.add("TARGETS", table::NAMES.to_vec())?;
    m.add("Refused", m.py().get_type::<Refused>())
}

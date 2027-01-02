//! Kernels as text, for the passes' tests.
//!
//! A line is an instruction (`v_add_f32 x, y, 1.0 dpp:8`), a label (`.L:`,
//! `.L: conservative`), `let x y: v[4]`, `enter`, `leave`, `wait x`,
//! `uniform x`, `assume x 0 63`, `discard x` or `; a comment`. `auto` before an
//! instruction marks it the Builder's own, `drop` its own move. A register is a value `let` gave a name
//! (`x`, `x[1]`, `x[0:1]`) or a hardware register (`v5`, `s[0:1]`, `vcc`).
//! `lanes 128` is the workgroup, `grid 4` the largest grid, `region R 0 256`
//! an LDS region by its first byte and its size; `@R` or `@R!why` after an
//! instruction is its access there, `!` one the author orders. `skip 0x2`
//! before a branch gives the waves that take it, a bit each.
//! A line's number is its location.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU32;

use _core::decode::{self, Decoded};
use _core::diag::Diag;
use _core::emu::{
    launch::{self, Call, Ran},
    memory::Memory,
    program::{Do, Program},
    run::Outcome,
    wave::{Run, Size, Wave, Work},
};
use _core::encode::encode;
use _core::image::Image;
use _core::ir::{
    Access, Arg, Claim, Field, File, Func, Inst, Item, Launch, Operand, Reg, Region, Value, Wait,
    What, VIRTUAL,
};
use _core::listing::Listing;
use _core::object::{self, Placed};
use _core::table::{self, FieldName, Target};

/// The code objects below a directory.
pub fn files(dir: &Path) -> Vec<PathBuf> {
    let mut all = Vec::new();
    for entry in std::fs::read_dir(dir).expect("a directory").flatten() {
        match entry.path() {
            path if path.is_dir() => all.extend(files(&path)),
            path => all.push(path),
        }
    }
    let ends = ["co", "hsaco", "o", "hipfb"];
    all.retain(|p| p.extension().is_some_and(|e| ends.iter().any(|x| e == *x)));
    all.sort();
    all
}

/// The kernel `text` writes.
pub fn read(target: &'static Target, text: &str) -> Func {
    let mut f = Func {
        target,
        symbol: "test".into(),
        values: Vec::new(),
        items: Vec::new(),
        launch: Launch {
            wgsize: target.wave,
            wg: 1,
            limits: [256, 102],
            ..Launch::default()
        },
    };
    for (n, line) in text.lines().enumerate() {
        let (line, loc) = (line.trim(), n as u32 + 1);
        if let Some(rest) = line.strip_prefix("let ") {
            declare(&mut f, rest);
        } else if let Some(n) = line.strip_prefix("lanes ") {
            f.launch.wgsize = n.parse().expect("lanes");
        } else if let Some(n) = line.strip_prefix("grid ") {
            f.launch.max_grid = vec![n.parse().expect("a grid")];
        } else if let Some(rest) = line.strip_prefix("region ") {
            let words: Vec<&str> = rest.split_whitespace().collect();
            f.launch.regions.push(Region {
                name: words[0].into(),
                base: words[1].parse().expect("a base"),
                size: words[2].parse().expect("a size"),
                within: words[3..].iter().map(|w| (*w).into()).collect(),
            });
        } else if !line.is_empty() {
            let (what, text) = item(&mut f, line, loc);
            f.items.push(Item { what, loc, text });
        }
    }
    f
}

/// The kernel `text` writes, of hardware registers, and an `s_endpgm`, from its bytes.
pub fn program(target: &'static Target, text: &str) -> BTreeMap<usize, Decoded> {
    let f = read(target, &format!("{text}\ns_endpgm"));
    let code = encode(&f)
        .unwrap_or_else(|found| panic!("{}", report(&found)))
        .bytes;
    decode::program(target, &code, std::iter::once(0..code.len()))
}

/// The code object of the kernel `text` writes, of workgroups of `lanes` lanes, whose arguments are
/// the addresses of so many arrays.
pub fn object(target: &'static Target, text: &str, lanes: u32, arrays: usize) -> Vec<u8> {
    let mut f = read(target, &format!("{text}\ns_endpgm"));
    (f.launch.wgsize, f.launch.lds) = (lanes, 1024);
    f.launch.kernarg = 8 * arrays as u32;
    for file in [File::S, File::V, File::A]
        .into_iter()
        .take(if target.wave == 32 { 2 } else { 3 })
    {
        f.values.push(Value {
            file,
            n: 16,
            align: 1,
            pin: None,
            names: Vec::new(),
            cell: file.base(),
        });
    }
    let code = encode(&f).unwrap_or_else(|found| panic!("{}", report(&found)));
    let (mut file, _) = object::elf(&Placed::new(&f), &code.bytes);
    // (Our own kernels have no scratch.)
    let image = Image::read(&file, None).expect("an image");
    let descriptor = image.kernel(None).expect("a kernel").descriptor;
    file[descriptor + 4] = 64;
    file[descriptor + 52] |= 1;
    let key = b".private_segment_fixed_size";
    let at = file.windows(key.len()).position(|x| x == key);
    file[at.expect("its metadata") + key.len() + 4] = 64;
    file
}

/// Runs the kernel `text` writes on arrays of dwords, whose addresses are its arguments, `groups`
/// workgroups of `lanes` lanes. It has 1 KiB of LDS, 64 bytes of scratch a lane and its first 16
/// SGPRs, VGPRs and AGPRs.
pub fn emulate(
    target: &'static Target,
    text: &str,
    arrays: &[&[AtomicU32]],
    [groups, lanes]: [u32; 2],
    only: Option<&[u64]>,
) -> Outcome {
    emulate_on(target, text, arrays, [groups, lanes], only, 1)
}

/// The same on so many threads.
pub fn emulate_on(
    target: &'static Target,
    text: &str,
    arrays: &[&[AtomicU32]],
    shape: [u32; 2],
    only: Option<&[u64]>,
    threads: usize,
) -> Outcome {
    ran(target, text, arrays, shape, only, threads).outcome
}

/// The same, and what is said of it.
pub fn ran(
    target: &'static Target,
    text: &str,
    arrays: &[&[AtomicU32]],
    shape: [u32; 2],
    only: Option<&[u64]>,
    threads: usize,
) -> Ran {
    ranks(target, &[&[text]], arrays, shape, only, (threads, None))
}

/// The same for several ranks, each with kernels that it runs one after another.
pub fn ranks(
    target: &'static Target,
    texts: &[&[&str]],
    arrays: &[&[AtomicU32]],
    [groups, lanes]: [u32; 2],
    only: Option<&[u64]>,
    (threads, seed): (usize, Option<u64>),
) -> Ran {
    let mut memory = Memory::default();
    let addresses = arrays.iter().map(|words| memory.lend("`x`", words));
    let block: Vec<u8> = addresses.flat_map(u64::to_le_bytes).collect();
    let mut loaded = Vec::new();
    for (rank, text) in (0..)
        .zip(texts)
        .flat_map(|(r, all)| all.iter().map(move |t| (r, t)))
    {
        let file = object(target, text, lanes, arrays.len());
        let image = Image::read(&file, None).expect("an image");
        let kernel = image.kernel(None).expect("a kernel");
        let listing = Listing::of(target, &image.program(&kernel));
        loaded.push((rank, image, kernel, listing));
    }
    let calls: Vec<Call> = loaded
        .iter()
        .map(|(rank, image, kernel, listing)| Call {
            rank: *rank,
            image,
            kernel,
            listing,
            args: &block,
            groups: [groups, 1, 1],
            lanes: [lanes, 1, 1],
            lds: 0,
            only,
            whole: true,
        })
        .collect();
    launch::run(&calls, memory, threads, seed).unwrap_or_else(|found| panic!("{}", report(&found)))
}

/// Runs the steps of a kernel in assembly on `wave`, whatever they jump over: why one is unknown.
pub fn run<const W: usize>(name: &str, wave: &mut Wave<W>, text: &str) -> Result<(), String>
where
    Wave<W>: Size<Run = Run<W>>,
{
    let t = table::target(name).expect("a target");
    let code = program(t, text);
    let mut program = Program::new(t);
    program.add(&code, 0, wave.files, true, None);
    let mut work = Work::default();
    for step in &program.steps {
        match step {
            Do::Compute(step) => (step.run)(wave, step, &mut work),
            Do::End => break,
            Do::Unknown(why) => return Err(why.clone()),
            other => panic!("{other:?}"),
        }
    }
    Ok(())
}

/// Makes the hardware registers a kernel names pinned values to place.
pub fn unplaced(f: &mut Func) {
    for k in 0..f.values.len() {
        if f.values[k].cell < VIRTUAL {
            f.values[k].cell = f.ncells() as u32;
        }
    }
}

/// The lines of a listing: all of them, and those a pass is given (all but
/// the ones after a `+`, which it must add).
pub fn listing(text: &str) -> (Vec<&str>, String) {
    let lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let given: Vec<&str> = lines.clone().filter(|l| !l.starts_with('+')).collect();
    (lines.collect(), given.join("\n"))
}

/// What a run says.
pub fn said(ran: &Ran) -> String {
    let found: Vec<Diag> = ran.found.iter().map(|f| f.diag.clone()).collect();
    report(&found)
}

/// Findings as text, a source line by its number.
pub fn report(diags: &[Diag]) -> String {
    let one = |d: &Diag| {
        let labels = d.labels.iter().map(|l| format!("{}: {}", l.loc, l.text));
        let notes = d.notes.iter().map(|n| format!("note: {n}"));
        let help = d.help.iter().map(|h| format!("help: {h}"));
        let lines = [format!("{}: {}", d.code, d.message)];
        let lines: Vec<String> = lines
            .into_iter()
            .chain(labels)
            .chain(notes)
            .chain(help)
            .collect();
        lines.join("\n").trim_end().to_owned()
    };
    diags.iter().map(one).collect::<Vec<_>>().join("\n")
}

fn declare(f: &mut Func, rest: &str) {
    let (names, kind) = rest.split_once(':').expect("let names: file");
    let (file, n) = kind.trim().split_once('[').unwrap_or((kind.trim(), "1]"));
    let n = n.trim_end_matches(']').parse().expect("a width");
    for name in names.split_whitespace() {
        let cell = f.ncells() as u32;
        value(f, name, letter(file), n, None, cell);
    }
}

fn letter(file: &str) -> File {
    match file {
        "v" => File::V,
        "s" => File::S,
        "a" => File::A,
        _ => panic!("no register file {file}"),
    }
}

fn value(f: &mut Func, name: &str, file: File, n: u32, pin: Option<u32>, cell: u32) -> u32 {
    let align = if file == File::S {
        n.next_power_of_two().min(4)
    } else {
        1
    };
    let names = vec![name.to_owned()];
    f.values.push(Value {
        file,
        n,
        align,
        pin,
        names,
        cell,
    });
    f.values.len() as u32 - 1
}

fn item(f: &mut Func, line: &str, loc: u32) -> (What, String) {
    let (head, rest) = line.split_once(' ').unwrap_or((line, ""));
    let regs = |f: &mut Func| {
        let reg = |t: &str| match operand(f, t).arg {
            Arg::Reg(r) => r,
            _ => panic!("{t}: no register"),
        };
        rest.split_whitespace().map(reg).collect::<Vec<Reg>>()
    };
    let what = match head {
        ";" => What::Comment(rest.into()),
        "auto" | "drop" => {
            let (what, text) = item(f, rest, loc);
            let What::Inst(mut i) = what else {
                panic!("{rest}: no instruction")
            };
            (i.auto, i.droppable) = (head == "auto", head == "drop");
            return (What::Inst(i), text);
        }
        "skip" => {
            let (waves, line) = rest.split_once(' ').expect("waves and a branch");
            let (mut what, text) = item(f, line, loc);
            if let (What::Inst(i), Some(Arg::Int(n))) = (&mut what, number(waves)) {
                i.waves = Some(n as u64);
            }
            return (what, text);
        }
        _ if line.contains(" @") => {
            let (line, region) = line.split_once(" @").expect("a region");
            let (mut what, text) = item(f, line, loc);
            let (name, ordered) = region.split_once('!').unwrap_or((region, ""));
            let region = f.launch.regions.iter().position(|r| r.name == name);
            if let What::Inst(i) = &mut what {
                i.access = Some(Access {
                    region: region.expect("a region"),
                    what: name.into(),
                    ordered: ordered.into(),
                });
            }
            return (what, text);
        }
        "enter" => What::Enter,
        "leave" => What::Leave,
        "wait" => {
            let mut wait = Wait::default();
            for word in rest.split_whitespace() {
                let region = f.launch.regions.iter().position(|r| r.name == word);
                match (region, f.target.counters(word)) {
                    (Some(region), _) => wait.regions.push(region),
                    (_, Some(_)) => wait.counters.push(word.into()),
                    _ => wait.regs.extend(match operand(f, word).arg {
                        Arg::Reg(r) => Some(r),
                        _ => panic!("{word}: no register"),
                    }),
                }
            }
            What::Wait(wait)
        }
        "uniform" => What::Claim(Claim::Uniform, regs(f)),
        "discard" => What::Claim(Claim::Discard, regs(f)),
        "must_read" => What::Claim(Claim::MustRead, regs(f)),
        "assume" => {
            let words: Vec<&str> = rest.split_whitespace().collect();
            let end = |n: usize| words[n].parse().expect("an end of a range");
            let Arg::Reg(r) = operand(f, words[0]).arg else {
                panic!("{rest}: no register")
            };
            What::Claim(Claim::Assume(end(1), end(2)), vec![r])
        }
        _ if head.ends_with(':') => What::Label {
            name: head.trim_end_matches(':').into(),
            conservative: rest == "conservative",
        },
        _ => What::Inst(Box::new(inst(f, head, rest, loc))),
    };
    (what, String::new())
}

fn inst(f: &mut Func, name: &str, rest: &str, loc: u32) -> Inst {
    let mut pieces: Vec<&str> = rest.split(", ").filter(|p| !p.is_empty()).collect();
    let mut words = pieces.pop().unwrap_or("").split_whitespace();
    pieces.extend(words.next());
    let (args, mut words): (Vec<&str>, Vec<&str>) = match pieces.last() {
        Some(p)
            if p.contains([':', '(']) && !p.contains('[') || ["sc0", "sc1", "nt"].contains(p) =>
        {
            (Vec::new(), pieces)
        }
        _ => (pieces, Vec::new()),
    };
    words.extend(
        rest.split(", ")
            .last()
            .unwrap_or("")
            .split_whitespace()
            .skip(1),
    );
    let named = |key| FieldName::of(key).unwrap_or_else(|| panic!("no field {key}"));
    let fields = words.iter().map(|w| {
        let (key, value) = w.split_once([':', '(']).unwrap_or((w, "1"));
        let value = value.trim_end_matches(')');
        let bits = value.strip_prefix('[').and_then(|v| v.strip_suffix(']'));
        // The controls LLVM writes with no key.
        for (key, names) in [
            (
                "dpp",
                "row_shl row_shr row_ror wave_ row_bcast row_newbcast row_xmask row_share row_mirror row_half quad",
            ),
            ("omod", "mul div"),
        ] {
            if w != &"row_mask" && names.split(' ').any(|n| w.starts_with(n)) {
                return (named(key), Field::Name((*w).to_owned()));
            }
        }
        let field = match (bits, number(value)) {
            (Some(b), _) => Field::Bits(b.split(',').map(|b| b.parse().unwrap()).collect()),
            (_, Some(Arg::Int(n))) => Field::Int(n),
            _ => Field::Name(value.into()),
        };
        (named(key), field)
    });
    let fields: Vec<(FieldName, Field)> = fields.collect();
    let args: Vec<Operand> = args.into_iter().map(|t| operand(f, t)).collect();
    // (One that only other compilers make is no `op`.)
    let foreign = |o: &&_core::table::Op| o.name.key() == name && o.slots.len() == args.len();
    let op = f.target.op(name, args.len(), &fields);
    let op = op.or_else(|| f.target.ops.iter().find(foreign));
    let op = op.unwrap_or_else(|| panic!("no {name} of {} operands", args.len()));
    Inst {
        args,
        fields,
        ..Inst::new(op, Vec::new(), loc, "")
    }
}

fn number(t: &str) -> Option<Arg> {
    let (sign, digits) = t.strip_prefix('-').map_or((1, t), |t| (-1, t));
    let hex = digits
        .strip_prefix("0x")
        .and_then(|h| i64::from_str_radix(h, 16).ok());
    let int = hex
        .map(|h| h * sign)
        .or_else(|| t.parse().ok())
        .map(Arg::Int);
    int.or_else(|| t.parse().ok().map(Arg::Float))
}

fn operand(f: &mut Func, token: &str) -> Operand {
    if let Some(arg) = number(token) {
        return Operand {
            arg,
            neg: false,
            abs: false,
        };
    }
    let (neg, token) = token
        .strip_prefix('-')
        .map_or((false, token), |t| (true, t));
    let inner = token.strip_prefix('|').and_then(|t| t.strip_suffix('|'));
    let (abs, token) = (inner.is_some(), inner.unwrap_or(token));
    let named = f.target.register(token);
    let arg = match named {
        Some((cell, n)) => Arg::Named(cell, n),
        None if token.starts_with('.') => Arg::Label(token.into()),
        None => Arg::Reg(register(f, token)),
    };
    Operand { arg, neg, abs }
}

fn register(f: &mut Func, token: &str) -> Reg {
    let (name, part) = token.split_once('[').unwrap_or((token, ""));
    let part = part.trim_end_matches(']');
    let (lo, hi) = part.split_once(':').unwrap_or((part, part));
    let range = lo.parse().ok().zip(hi.parse::<u32>().ok());
    if let Some(val) = f.values.iter().position(|v| v.names[0] == name) {
        let (lo, hi) = range.unwrap_or((0, f.values[val].n - 1));
        return Reg {
            val: val as u32,
            lo,
            n: hi + 1 - lo,
        };
    }
    if let Some(val) = f.values.iter().position(|v| v.names[0] == token) {
        return Reg {
            val: val as u32,
            lo: 0,
            n: f.values[val].n,
        };
    }
    let file = letter(&name[..1]);
    let first = name[1..].parse().map(|n| (n, n)).ok().or(range);
    let (first, last): (u32, u32) = first.unwrap_or_else(|| panic!("{token}: no register"));
    let n = last + 1 - first;
    let val = value(f, token, file, n, Some(first), file.base() + first);
    Reg { val, lo: 0, n }
}

/// An item as text.
pub fn show(f: &Func, item: &Item) -> String {
    let i = match &item.what {
        What::Inst(i) => i,
        What::Label { name, .. } => return format!("{name}:"),
        What::Comment(c) => return format!("; {c}"),
        What::Align => return "align".into(),
        What::Enter => return "enter".into(),
        What::Leave => return "leave".into(),
        What::Wait(..) => return "wait".into(),
        What::Claim(..) => return "claim".into(),
    };
    let args = i.args.iter().map(|o| {
        let base = match &o.arg {
            Arg::Reg(r) => {
                let v = &f.values[r.val as usize];
                match r.n == v.n {
                    true => v.name(),
                    false if r.n == 1 => format!("{}[{}]", v.name(), r.lo),
                    false => format!("{}[{}:{}]", v.name(), r.lo, r.lo + r.n - 1),
                }
            }
            Arg::Named(106, _) => "vcc".into(),
            Arg::Named(126, _) => "exec".into(),
            Arg::Named(c, _) => format!("named{c}"),
            Arg::Int(n) => n.to_string(),
            Arg::Float(x) => format!("{x:?}"),
            Arg::Label(l) => l.clone(),
        };
        let base = if o.abs { format!("|{base}|") } else { base };
        if o.neg {
            format!("-{base}")
        } else {
            base
        }
    });
    let args = args.collect::<Vec<_>>().join(", ");
    let fields = i.fields.iter().map(|(k, v)| match v {
        Field::Int(n) => format!(" {k}:{n}"),
        Field::Name(n) => format!(" {k}:{n}"),
        Field::Bits(b) => format!(" {k}:{b:?}"),
    });
    let text = format!("{} {args}{}", i.op.name, fields.collect::<String>());
    text.replace("  ", " ").trim_end().to_owned()
}

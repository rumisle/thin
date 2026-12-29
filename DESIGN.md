# How thin is made

A kernel is recorded in Python and compiled by one call into `thin-core`. The emulator, in the same crate, runs what
came out, or any other code object.

```
kernel body ──Builder──> record ───compile────> verify ─> waits ─> ranges, lds ─> alloc ─> hazards ─> encode ─> object
 (Python)                (tuples)                 └───────────────────────────────── core/ ──────────────────────────────────┘
```

| | |
|---|---|
| `python/thin/` | the DSL, the errors and their rendering; `kernel.py`, a kernel and a call of it, which `emu.py` and `gpu.py` run |
| `core/src/` | the compiler; `py.rs` is its door from Python |
| `core/src/emu/` | the emulator, by [docs/emu.md](docs/emu.md) |
| `ops/` | what instructions compute, a crate of its own, which only the emulator uses |
| `tables/` | the hardware: `targets.rs` and `semantics/` by hand, `measured/` from chips, and one file of instructions for each target, written by `tools/tables.py` |
| `tests/` | the tests; some compare with the thin this replaces, a checkout of it at `THIN_OLD` |
| `docs/` | the language, the emulator, and notes |

Each step reads the kernel (`ir::Func`) and returns what it found wrong. The first step with findings
ends the compilation, and all its findings are raised together. There is no other path: no text
is parsed back, no pass runs twice, no option picks another algorithm.

## Rules

- **One place for each fact: `tables/`.** What a pass must know about an op is a column of `tables/<target>.rs`, what
  it computes a row of `tables/semantics/`. No Rust or Python code tests a mnemonic by name or prefix; the one that does
  is `tools/tables.py`. A target difference is table data, not an `if target`.
- **One solver.** An analysis implements `flow::Flow`. None walks the graph by itself.
- **One register space.** `ir::Cell` numbers a dword of state: SCC, VCC, EXEC and M0 are cells like any
  other, so no pass treats them apart.
- **Python records, Rust decides.** Python lowers expressions and control flow to instructions, and
  refuses only what it cannot record. Whether an instruction exists, takes an operand or needs a wait
  is Rust's to say, once.
- **No special cases to match the thin this replaces.** Where its output differs, understand why. Where the new one is
  right and simpler, it stands. Register numbers, wait places and wording may differ; what a kernel computes, what is
  refused and how many registers it needs may not get worse.
- No dead options, no wrappers that only forward, no comments that say what the code says. A
  comment gives a fact of the hardware or a reason, in a line or two.
- **Small.** In lines of code, comments, tables and tests aside, the compiler has about 5,900, the DSL 2,900, the emulator
  5,800 and `ops/` 3,800, all as rustfmt and ruff lay them out. What a change adds must be worth reading.

Before `alloc` a value's cells are its own (`ir::VIRTUAL` on). `alloc` sets each `Value::cell` to its hardware
register, so `Func::cells` answers with hardware registers from there on.

## The record

`thin._core.compile(target, symbol, values, items, launch)`. Everything is a plain tuple, list,
dict, str, int or float.

**values**: `(file, dwords, align, pin, same_as, names)`, numbered by position; `file` is `"v" "s" "a"`, `pin` and
`same_as` None or a number, `names` a tuple: the value's name, or one for each dword.

**items**, in stream order, each a tuple that starts with its kind:

| Item | Fields |
|---|---|
| `("i", op, args, fields, loc, comment, extra)` | an instruction. `op` is a mnemonic or a dotted name. `fields` is a dict or None. `extra` is None or a dict with any of `auto`, `droppable`, `raw` (True), `tag` (str), `access` (`(region, what, ordered)`), `waves` (int mask) |
| `("label", name, loc, conservative)` | a label |
| `("wait", regs, regions, tags, counters, left, loc, text)` | a wait. `regs` are `(value, lo, n)`, `regions` indices, `counters` names of the target's `groups` (`load`, `vm`, `smem`, ..), `left` None or int. `text` is its comment |
| `("claim", kind, regs, lo, hi, loc, why)` | `kind`: `uniform undefined assume discard` |
| `("comment", text)` | a comment line |
| `("enter", loc)`, `("leave", loc)` | after the instruction that narrows EXEC for a lane region; before the one that restores it |

An **operand** is `(value, lo, n, mods)` for a register, `(name, mods)` for a named register, or for a
label where no register has that name, an `int` or a `float`. `mods` is 1 for neg, 2 for abs, 3 for `-|x|`. VCC and EXEC are
`vcc` and `exec`: the wave's whole mask, 1 dword on wave32.

A **field** is a bool, an int, a str or a list of ints, by its assembly name (`offset`, `th`, `op_sel`, `dpp`).

**launch** is a dict: `args` (a list of argument record dicts, as `Args` makes them), `kernarg`, `wgsize`, `wg`, `preload`, `max_grid`,
`grid`, `build`, `lds`, `regions` (dicts of `name`, `base`, `size`, `within`), `layout` (the layout's table lines), `wave_reg` (`(value, lo, n)` or None), `by_wave`,
`limits` (`(vgprs, sgprs)`), `ablated`, `needs`, `inst_prefetch` (bytes of code between prefetches, 0 for none). `ir::Launch` holds what
the compiler reads; the rest goes from Python to the manifest.

It returns `(asm, code_object, facts, summary, listing)`, `facts` the manifest's entries that are its own to say and
`listing` what stands where in the code, for the emulator's reports, or raises `_core.Refused`
whose one argument is a list of findings, `(kind, code, message, [(loc, text)], [note], [help])`; `thin.errors.raised`
makes them the exception an author sees.

`thin._core.facts(target)` is what the DSL lowers by: register counts, the constant bus, the offsets memory ops
take, the barrier.

### Three marks that replace passes

- `auto`: a load the Builder made itself (kernel arguments, `shuffle`). Where the first instruction needs it, the waits step
  places the wait. For any other load a missing wait is an error.
- `droppable`: a move the Builder made itself (workgroup ids, a lane region's exit). It is
  deleted when nothing reads what it writes.
- `raw`: inside `b.raw_exec`: EXEC is unknown.

### Lane regions

Regions nest, so liveness keeps one set of cells per nesting depth: set `d` is the cells
live in the lanes on at depth `d` and off deeper. Entering a region splits the innermost lanes in two, leaving
joins them. A write in a region ends a value only in the region's own lanes.

## Running with the old thin

Kernels in the old repository's `examples/` run unchanged on this compiler and this emulator, with the old runtime and
library. `tests/old.py` does it by adding the old `python/thin` to the end of `thin.__path__`: what is not here,
`thin.runtime` and `thin.lib`, comes from there. No shipped file knows of it.

## Diagnostics

A finding is a `diag::Diag`: a stable code, one line saying what is wrong, the line it is about, the lines
that explain it, notes, and help that says what to write. The model is rustc:

```
error[missing-wait]: `v_add_f32` reads `a` while its load is in flight
  --> vadd.py:14:13
   |
12 |         b.emit(O.global_load(a, off, x))
   |         ------------------------------- `a` is loaded here
13 |         b.emit(O.global_load(c, off, y))
14 |             a += c
   |             ^^^^^^ read here, 1 load later
   |
   = help: wait before it: b.wait(a)
```

A location is the frame chain of the author's call (code object and instruction offset), resolved to
file, line and columns only when a diagnostic is printed. A line in a library function is followed by the lines
that called it (`in this call`).

Messages name values as the author did, never by cell or register number unless that is the point. A pass reports
every finding it has, not only the first, but one cause gives one finding.

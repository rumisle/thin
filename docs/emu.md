# The emulator

Runs a code object on the CPU: thin's own kernels, and anybody's for gfx1201, gfx942 and gfx950. It gives the
hardware's bits, and says where the kernel is wrong: a race, a missing wait, an address outside its buffer,
a deadlock.

```
code object ──image──> kernel ──decode──> instructions ──bind──> steps ──run──> memory, findings, counts
              ELF,               table                    semantics    machine
              descriptor         read backwards           by target
```

It is written from scratch. The old one (`~/work/thin-public/crates/thin-emu`, `crates/thin-lift`,
`python/thin/emu`, read-only) is read for hardware facts, and run as an oracle by tests.

## Goals

| | old | aim |
|---|---|---|
| Lines (the parts we keep, decoders included) | about 32,500 | 3,300 |
| vadd, 2^21 elements | 890 ms, 255 MB added | 9 ms, under 2 bytes a byte of its buffers |
| f16 GEMM, N 1024 K 1024 M 128 | 3,130 ms | 31 ms |
| i8 GEMM, the same | 2,510 ms | 25 ms |
| A small launch (one workgroup) | | a millisecond at most, loading included |

Speed is how the machine is built, not an option of it: there is no fast mode, and every check is always on.

## Rules

Those of `DESIGN.md`, and:

- **One home for hardware facts: `tables/`.** What an instruction computes and how we know it is a row of
  `tables/semantics/`; a target's counters, chip, cache and scope rules, entry registers and apertures are in
  `tables/targets.rs`; measured numbers (fix-up tables) in `tables/measured/`. The code that uses them states no fact,
  cites no manual and asks no target's or instruction's name. A reader who wants to know what we believe about
  gfx950 reads `tables/` and nothing else.
- **The machine runs bytes.** No text, no comment, no name decides what happens.
- **The machine runs, the checks watch.** What an instruction computes knows nothing of races or waits.
- **An instruction without a row is refused**, by name, when a wave reaches it (not at load: code never reached
  may hold anything). A field it does not model is refused too, never ignored.
- **One path.** One machine, one order model, one report.

## Files

| | | owner |
|---|---|---|
| `core/src/decode.rs` | bytes to `ir::Inst`: the encoding tables read backwards, for every target at once | encode |
| `core/src/image.rs` | reads an ELF, its kernels, descriptors and metadata, by the tables `object.rs` writes with | encode |
| `core/src/emu/entry.rs` | a launch's arguments, hidden ones too, and what registers hold at entry | encode |
| `core/src/foreign.rs` | static checks of code we did not compile: `ir::Func` from it, then our own `waits` and `hazards` | encode |
| `core/src/emu/wave.rs` | a wave's registers and a `Step`, an instruction with its operands resolved | prove |
| `core/src/emu/memory.rs` | buffers, LDS, scratch | prove |
| `core/src/emu/access.rs` | addresses, loads, stores, atomics, LDS, DMA | prove |
| `core/src/emu/waves.rs`, `known.rs` | what each wave waited for, and what it knows of the others: barriers, flags, caches | prove |
| `core/src/emu/order.rs`, `blocks.rs` | what places in memory remember: every race and stale read | prove |
| `core/src/emu/crowd.rs` | races between workgroups that nothing can order, whichever ran first | prove |
| `core/src/emu/run.rs` | workgroups, barriers, ranks, threads, deadlock | prove |
| `core/src/emu/report.rs`, `python/thin/emu.py` | findings and the Python API | prove |
| `ops/src/matrix.rs`, `ops/src/sem/{dot,matrix}.rs`, `tables/matrix.rs` | the matrix and dot units: what they multiply, how they add | matrix |
| `ops/src/sem/` | pure arithmetic: formats, rounding, integer and float ops, conversions, dot and matrix units | dsl |
| `tables/semantics/`, `tables/measured/` | the rows, what the bits of MODE and of some fields stand for (`codes.rs`), which instructions were compared with a chip (`measured.rs`), and measured numbers | dsl |

File names are a proposal; the split by owner is not.

## Semantics

A row says which instruction, on which targets, what it computes and how we know it:

```rust
row("v_add_u32",      ALL,     lanes!(|a: u32, b: u32| a.wrapping_add(b)),  Manual),
row("v_max_num_f32",  GFX1201, lanes!(|a: f32, b: f32| max_number(a, b)),   Measured),
row("v_max_f32",      CDNA,    lanes!(|a: f32, b: f32| max_ieee(a, b)),     Manual),
row("v_exp_f32",      GFX1201, lanes!(|a: f32| trans::exp(a)),              Measured),
row("v_exp_f32",      CDNA,    lanes!(|a: f32| trans::exp(a)),              Copied("gfx1201's unit")),
```

- `Measured`: compared with that chip, by captures the tests replay. `Manual`: AMD's guide says so. `Copied(from)`:
  another chip's, never checked on this one. `Assumed(what)`: nobody says.
- Instructions that differ in a comparison or a type are one row that spells the family out (a macro), not forty.
  An encoding (`_e64`, DPP, SDWA, VOPD) is not another instruction: the operands are fetched and the result written by
  one piece of code for all.
- A lane function takes and gives typed values: the slot's `bits` and `num` in the instruction table say how an operand
  is read, a literal and an inline constant included. `lanes!` makes the whole wave's loop, so the compiler vectorizes it;
  no call is made for each lane.
- MODE at its default (round to nearest even, denormals kept) runs the native arithmetic; any other MODE runs one exact
  integer rounding core, for all formats. An op whose dependence on MODE is not known refuses another MODE.
- A run lists the instructions it executed that are neither measured nor in the manual (`Run.unverified`).
- `sem/` is pure: no wave, no machine, no error but "not modelled". Its tests run without either.

## The machine

- **Step.** Binding a program turns every instruction into a `Step` once: the function to run, operand places as
  indices into the wave's registers, constants spread already, what it reads and writes as register ranges, where it
  goes next. Running one looks nothing up and allocates nothing.
- **Wave.** Registers are lane arrays one after another, `[u32; 32]` or `[u32; 64]` each; the wave size is a const
  parameter. A function reads its sources in place and writes through EXEC; EXEC all ones is the straight path.
- **Schedule.** A wave runs until it waits for others (a barrier, a poll that found nothing new), so nothing is spent
  on switching. `seed` makes it random instead: which wave, workgroup and rank runs next and for how long. One seed
  gives one run.
- **Threads.** Workgroups that cannot talk to each other (no global atomic in the code, one rank, not cooperative)
  run on all cores. Their results do not depend on which ran first, or they race and that is reported. What is
  reported does not depend on the number of threads: of several findings the one of the lowest workgroup stands.
- **Residency.** No more workgroups are alive than the chip holds, so a kernel that waits for one not yet started
  deadlocks as it does there.
- **Memory.** A buffer is the caller's array, used in place. Its made-up address is chosen so that 32-bit
  arithmetic on it goes wrong. What the checks keep beside it is made a page at a time where it is touched.

## Order

One model finds the LDS race, the global race, the read before a write is visible and the read before a load has
landed. It replaces the old LDS shadow, race shadow, flight model and scope model.

- Every memory instruction a wave runs is an access. A dword remembers its last writer and three readers since; bytes
  only where accesses are smaller, and 128 bytes together where they are alike. A reader is forgotten once whoever
  follows a later one follows it too. With more than three, one goes whose wave has told others that it landed, else
  the second oldest: **a store that races with a forgotten reader and with none of the three is not found.**
- An access is *complete* when its counter was waited for, and *visible* to others as far as the caches between them were
  written back and invalidated (by the target's scope table). Two accesses of different waves are ordered by a barrier, or
  by a flag one released and the other acquired, after the first is complete and visible.
- Two accesses to one byte, one a write, not both atomic, that nothing orders, are a race. A write of the value that is
  there already is none. A plain access to global memory that could be an atomic one (LLVM writes atomic loads and stores
  as plain ones) is taken as such where a scope covers both: `docs/dev/emu-code-objects.md` 12 of the old repository has
  the cases. On the LDS, where nothing says so, it is not: a sum made with atomics is read after a barrier.
- A read of what a cache was not cleared of is stale only if that cache can hold what was before: if a wave that
  goes through it, or through another one than the writer's, loaded the line before the write, in this run. What another
  workgroup on the same unit loads, whose order model is another, is not seen.
- A load's registers are in flight until its counter is waited for: reading or writing one before is a missing wait. A
  memory instruction whose counter is full waits as the hardware does.
- Registers and LDS that nobody wrote hold a pattern that spoils results, not zeros. Reading them is no finding.
- A finding is about what this run did. A clean run is no proof.

## Findings

The compiler's: `diag::Diag`, the same codes where they mean the same (`missing-wait`), the same rendering, the same
object from Python. Its place is the author's line for a kernel compiled here, and the disassembly around the
instruction for any other code. It says which lane, wave and workgroup, the address as buffer and offset, and the
values that made it; for a race, both instructions and what was missing between them.

```
error[out-of-bounds]: `global_store_b32` writes past the end of `z`
  --> vadd.py:31:17
   |
31 |                 b.emit(O.global_store(off, a, z))
   |                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ `z` + 64: 4 bytes, `z` has 64
   |
   = note: lane 16 of wave 0, workgroup (0, 0, 0): `off` is 64
```

A finding ends its workgroup; the others go on, and all are raised together, one for each cause.

## Python

```python
co = emu.CodeObject(path_or_bytes)
run = co.kernel("vadd").launch(x, y, z, n, grid=8192, group=256)  # numpy arrays, used in place
run.counts  # how often each instruction ran
run.unverified  # what it rests on that nobody checked
emu.run([launch, ...])  # several ranks at once on one memory
```

Few things, each typed; no option without a use in a test or a tool. `tests/old.py` puts it behind the old runtime's
`Emulator`, so `Bound.emulate()`, `thin.group` and the old tests run on it.

## Left out

The fingerprint (`field/`), the precision lint, the GEMM provenance tags, serving stale values, the dynamic hazard
window, the mutant driver, the JSON and text ways in. What the old tests show of them is not a goal.

## Tests

The new emulator is compared with whoever knows better: the chips, the old emulator, AMD's guides. `pytest` runs what
is quick; what fails and is known to is in `tests/emu/known.txt`, and a fix takes it out. Each is a command too
(`uv run python -m tests.emu.NAME --help`), most of them for the old emulator as well:

1. `captures`: single instructions as the chips ran them, 567,564 cases that differ; `--all` for every one there is.
   `tests/captures.py` has the matrix units.
2. `kernels`: whole kernels as an RX 9070 XT ran them: clang's, Triton's, what a wave finds at its start, which
   workgroups the chip has room for; `--all` adds the 256 MODEs.
3. `ops`: every form of every instruction, made from `tables/`, against the old emulator.
4. `manual`: the programs AMD's guides give for the instructions, run, for what the old one does not know.
5. `bugs`: small kernels that are wrong, each beside the right one it comes from (`bugs.txt`).
6. `programs`: the fuzzer's, on both. The old suite runs through `tests/old.py`.
7. `real`: other libraries' kernels as the old scan launched them, on both; `scan` runs that scan itself.
8. `bench`: the table of goals.

Where two differ a capture decides, else the guide, and it is written down which was wrong.

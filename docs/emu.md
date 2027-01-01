# The emulator

It runs a code object on the CPU, with the bits the GPU gives, and says where the kernel is wrong. The code object may
be thin's or any other compiler's, for gfx1201, gfx942 or gfx950: the bytes run, and no listing, name or comment decides
what happens. There is one mode, and every check is always on. A finding is about what this run did, with these
arguments and this order of the waves. A run without one is no proof.

## Use it

```python
import numpy as np
from thin import emu
from thin.codegen import build
from thin.dsl import Args, ptr


def swap(lands):
    def body(b, k):
        x, y = k.load()
        mine, other = b.v.u32(k.tid * 4, name="mine"), b.v.u32((63 - k.tid) * 4, name="other")
        b.global_store(mine, mine, x)
        if lands:
            b.wait("store")
        b.barrier()
        a = b.v.u32(name="a")
        b.global_load(a, other, x)
        b.wait(a)
        b.global_store(mine, a, y)

    return build("swap", Args(x=ptr, y=ptr), body, wgsize=64)


x, y = np.zeros(64, np.uint32), np.zeros(64, np.uint32)
run = emu.CodeObject(swap(True)).kernel().launch(x, y, grid=64)
print(y[:4], run.unverified)

# As if another compiler's: a path or bytes, and its arguments in one block.
kernel = emu.CodeObject(swap(True).co).kernel("swap")
kernel.check()  # raises if a wait for a register or a wait state is missing on any path, run or not
memory = emu.Memory()
block = b"".join(memory.add(a).to_bytes(8, "little") for a in (y, x))
emu.run([emu.Launch(kernel, block, grid=64, group=64)], memory=memory)
print(x[:4])
```

```text
[252 248 244 240] {}
[252 248 244 240]
```

- Arrays are used in place. Arguments are given one by one, as the kernel or its metadata names them, or as one block.
- `grid` and `group` count lanes, for x, y and z or x alone. A kernel compiled here knows its `group`.
- `seed=` has waves and workgroups take turns at random. One seed gives one run, so try several. `only=` picks
  workgroups, `lds=` adds LDS, `threads=` limits the threads.
- What nobody wrote is a NaN, which a maximum drops. With a `seed=` it is a large number, which a maximum keeps.
- `emu.run` takes a list of launches for each rank: a rank's run one after another, the ranks at once.
- `emu.missed(kernel, runs)` lists what several runs together left out, at the author's lines: code that never ran and
  branches that went one way. It does not see which lanes a condition left on.
- `run.counts` is how often each instruction ran, by address; `run.unverified` what the result rests on that nobody
  checked ([below](#what-an-instruction-computes)).

What is wrong is raised, all of it together, one finding for each cause:

```python
# (After the example above.)
emu.CodeObject(swap(False)).kernel().launch(x, y, grid=64)
```

```error
error[global-race]: nothing orders two waves of a workgroup at `x` + 252
  --> kernel.py:16:9
   |
11 |         b.global_store(mine, mine, x)
   |         ----------------------------- wave 1, workgroup (0, 0, 0) writes it here
...
16 |         b.global_load(a, other, x)
   |         ^^^^^^^^^^^^^^^^^^^^^^^^^^ wave 0, workgroup (0, 0, 0) reads it here
   |
   = note: lane 0 of wave 0, workgroup (0, 0, 0): `other` is 252
   = help: order them: the first waits for its access to land, then both pass a barrier
```

The error is a `thin.errors.RunError`: `error.findings` are the findings and `error.run` is what ran. In code that was
not compiled here the place is an address, with the disassembly around it.

| Code | Says |
|---|---|
| `out-of-bounds`, `read-only` | an address in no array, or past the LDS or the scratch; a write to an array that numpy lets nobody write |
| `misaligned` | an atomic's address is no multiple of its bytes |
| `missing-wait` | a register is used while a load into it is in flight |
| `global-race`, `lds-race` | nothing orders two accesses to a byte, one of which changes it |
| `lane-race` | two lanes of one store leave different values in a byte |
| `stale-read` | they are ordered, but a cache of the reader's may still hold what was before |
| `deadlock` | waves wait for what never comes |
| `false-claim` | a `b.uniform` or a `b.assume` does not hold |
| `not-modelled` | the emulator does not know the instruction, a field of it, or the bytes the code goes on at; it is of registers the kernel did not ask for; or no assembler writes it so |

## Limits and assumptions

- **One finding ends its workgroup.** What is wrong later there shows once the first is fixed. Other workgroups go on.
- **Three reads.** A place remembers its last write and three of the reads since. Of more, one is forgotten whose wave
  has told others since that it is done, or else the second oldest. A write that is unordered only with a forgotten read
  is not found. (Between workgroups that have no way to tell each other anything none is missed.)
- **Stale lines.** `stale-read` needs that a cache the reader goes through loaded the line, 128 bytes, earlier in this
  run. What another workgroup on the same unit loaded is not seen.
- **Equal values.** A write of the value that is there already is no race: nobody can tell.
- **Past the end of the LDS** a load gives 0, as the chip does, and is no finding. A store there is one.
- **Never written** registers, LDS, scratch and what is between the arguments hold `0x7FC17FC1`, which spoils results.
  Reading it is no finding. SCC starts as 0.
- **Wait states** are not watched as code runs. The compiler puts them in; `kernel.check()` finds what other code lacks.
- **f64 `rcp`, `rsq`, `sqrt`** are approximations whose bits nobody knows. Here they are the exact result with 26 bits,
  about as far off as the chip's. On gfx950 a rare sum of `f8f6f4` products differs in its last bit.
- **SDWA with a carry**, as `v_add_co_u32_sdwa`, is read as LLVM writes it: the carry is VCC, and `dst_sel` counts.
  AMD's XML has a register for the carry in its place.
- **Time.** Clocks go on, at a rate that means nothing. How fast a kernel is, the emulator does not say.
- **Not modelled:** images, formatted and swizzled buffers, those that add the lane or scale their stride, `ds_append`
  and `ds_consume`, GWS, traps, `v_sin` and `v_cos`, and some others. A wave that reaches one stops with its name.

## From bytes to findings

```
code object ──image──> kernel ──decode──> instructions ──program──> steps ──run──> memory, counts, findings
```

| | |
|---|---|
| `core/src/{image,decode}.rs` | read the ELF and the instructions, by the tables that the compiler writes them with |
| `core/src/foreign.rs` | makes other compilers' code a kernel as ours is, for `check` and for the reports |
| `core/src/emu/entry.rs` | what a launch gives: arguments, hidden ones too, and the registers at the start |
| `core/src/emu/{program,wave,forms,semantics}.rs` | make steps of each instruction: its function, where its operands are |
| `core/src/emu/{run,access,memory}.rs` | take the steps: waves, barriers, workgroups, ranks, threads, memory |
| `core/src/emu/{order,known,blocks,crowd}.rs` | the order model, below |
| `core/src/emu/{claims,report}.rs` | the author's claims, and findings in words |

- A step looks nothing up and allocates nothing. An instruction runs on a whole wave at once: registers are arrays of 32
  or 64 lanes, and the compiler makes vector code of the loops.
- An array gets an address of its own, across a 4 GiB boundary, so that arithmetic in 32 bits on it goes wrong.
- A wave runs until it waits: at a barrier, or in a loop that polls memory nobody changed. Other work may hold the
  chip: there is room for one workgroup at a time, or with `seed=` for some number by chance, so a kernel that waits for
  one that has not started is a deadlock. One that says `b.need("room", why)` has all the room of an idle chip, and so
  has a kernel that thin did not compile.
- Workgroups that have no way to tell each other anything (no atomic, no wide scope, one launch) run on all threads. The
  result and the findings do not depend on how many.
- On 32 threads a vector add of 2^21 elements takes 10 ms, a GEMM of 1024 x 1024 x 128 25 ms, a small launch 0.4 ms.

What an instruction computes is in `ops/`, a crate of its own as it is most of what there is to compile. It knows
nothing of races or waits. Every fact about the hardware is in `tables/`: no other code states one, or asks for an
instruction or a target by name.

## What an instruction computes

A row of `tables/semantics/` is the names of some instructions and their function; the head of `mod.rs` says how to read
one.

```rust
op!("v_lshl_or_b32" => |a: u32, by: u32, b: u32| a << (by % 32) | b),
op!("v_add_f32" f32, "v_add_f16" F16, "s_add_f32" f32 => |m, a: T, b: T| add(m, a, b)),
op!("v_max_f32" f32, "v_max_f64" f64 => |m, a: T, b: T| max(m, Signals, a, b); copied("gfx942")),
```

After the `;` is what is unusual, and how we know it if AMD's guides do not say: `copied` from another chip, or
`assumed`. What a run used of those is in `run.unverified`. `measured.rs` lists what was compared with a chip,
`codes.rs` says what the bits of MODE and of some fields stand for. The matrix units are in `tables/matrix.rs`; caches,
scopes, counters and registers at entry in `tables/targets.rs`.

An instruction that is refused needs a row, and no other code if it computes. Signs, `op_sel`, `clamp`, DPP and SDWA are
the same for all and come by themselves.

## The order model

- Every memory instruction a wave runs is an **access**. It has *landed* when the wave waited for its counter. A store
  has *got as far* as another wave if the caches between them were written back, or need not be: on CDNA a plain store
  whose scope reaches the other wave goes past them itself.
- A wave **knows** of each other wave how far it is. A barrier tells all of a workgroup what each knew when it
  signalled. A flag tells whoever reads or swaps it what its writer knew when it stored it. A flag is an atomic, or a
  plain access of 4 or 8 bytes whose scope reaches the other wave: compilers write atomic loads and stores as that.
- Two accesses to one byte, one of which changes it, are in **order** if the wave of the later one knows that the
  earlier one landed and got as far as it. Two atomics need no order. All else is a race, even if the values are right.
- To read what another wave wrote, a wave must also have **cleared** the caches between them after it learned of it.
- A wave's own accesses are in order too, but for two to the LDS on different counters, as a copy from memory into it
  and a read of it: those are in order once the wave waited for the first.
- Within a wave a load's registers are **in flight** until its counter was waited for. A full counter waits by itself.
- Workgroups that cannot talk have no order at all, so for them each byte remembers who wrote and who read it, and the
  races are told at the end.

## Test it

`cargo test` and `uv run pytest` run what is quick. What is known to be wrong is in `tests/emu/known.txt` with its
reason; what is right again must be taken out. Each of these is a command too, as `uv run python -m tests.emu.bugs`:

| | |
|---|---|
| `captures` | single instructions as the chips ran them; `--all` for all 567,564 of a gfx1201, for who has them |
| `kernels` | whole kernels as a gfx1201 ran them |
| `bugs` | small kernels, right as they stand and wrong in each way `bugs.txt` marks |
| `manual` | the programs AMD's guides give for the instructions, run beside ours |
| `silent`, `encodings` | what is not modelled and must be refused; every bit of every instruction, for one that does nothing |
| `ops` | every form of every instruction, as a gfx1201 ran them |
| `bench` | time and memory |

`uv run python -m tests.fuzz` makes programs by chance. LLVM must give their code the same bytes, the emulator find
nothing, and those that do not ask how wide a wave is store the same on all three targets.

`tests/hw/` runs on a chip: `THIN_GPU=.. tools/gpu.sh`, or `tools/gpu.sh -- python -m tests.hw.ops`, and `programs`,
`assumed`, `places`, `waits`, `wmma` likewise. What a gfx1201 does otherwise is in `docs/gfx1201.md`.

Where two differ a capture decides, else the guide. Where a guide contradicts itself the row says `assumed`, and why.

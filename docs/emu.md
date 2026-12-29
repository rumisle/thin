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
kernel.check()  # raises if a wait or a wait state is missing on any path, run or not
memory = emu.Memory()
block = b"".join(memory.add(a).to_bytes(8, "little") for a in (y, x))
emu.run([emu.Launch(kernel, block, grid=64, group=64, memory=memory)])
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
- `emu.run` takes a list of launches for each rank: a rank's run one after another, the ranks at once.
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

<<<<<<< HEAD
The error is a `thin.errors.RunError`: `error.findings` are the findings and `error.run` is what ran. In code that was
not compiled here the place is an address, with the disassembly around it.
||||||| 5b1fedd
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
=======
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
9. `silent`: what is not modelled, which must be refused and not ignored: registers, bits of the descriptor, of MODE
   and of a buffer's. `encodings` turns over every bit of every instruction, and prints those that change nothing and
   those that LLVM says are no instruction.
>>>>>>> oracle

| Code | Says |
|---|---|
| `out-of-bounds`, `read-only` | an address in no array, or past the LDS or the scratch; a write to an array that numpy lets nobody write |
| `missing-wait` | a register is used while a load into it is in flight |
| `global-race`, `lds-race` | nothing orders two accesses to a byte, one of which changes it |
| `stale-read` | they are ordered, but a cache of the reader's may still hold what was before |
| `deadlock` | waves wait for what never comes |
| `false-claim` | a `b.assume` or `b.uniform` does not hold |
| `not-modelled` | the emulator does not know the instruction, or a field of it |

## Limits and assumptions

- **One finding ends its workgroup.** What is wrong later there shows once the first is fixed. Other workgroups go on.
- **Three reads.** A place remembers its last write and three of the reads since: the first and the last two. If more
  waves read a word before another writes it, and the write is unordered only with one of those between, that race is
  missed. (Between workgroups that have no way to tell each other anything none is missed.)
- **Stale lines.** `stale-read` needs that a cache the reader goes through loaded the line, 128 bytes, earlier in this
  run. What another workgroup on the same unit loaded is not seen.
- **Equal values.** A write of the value that is there already is no race: nobody can tell.
- **16-byte pieces.** On gfx1201 an aligned access of up to 16 bytes, whose scope reaches the other wave, is taken to be
  seen whole, so that a flag may be the last dword of its data. AMD promises 4 bytes. On CDNA it is 8, assumed too.
- **Past the end of the LDS** a load gives 0, as the chip does, and is no finding. A store there is one.
- **Never written** registers, LDS and scratch hold `0x7FC17FC1`, which spoils results. Reading it is no finding.
- **Wait states** are not watched as code runs. The compiler puts them in; `kernel.check()` finds what other code lacks.
- **f64 `rcp`, `rsq`, `sqrt`** are approximations whose bits nobody knows. Here they are the exact result with 26 bits,
  about as far off as the chip's. On gfx950 a rare sum of `f8f6f4` products differs in its last bit.
- **Time.** Clocks go on, at a rate that means nothing. How fast a kernel is, the emulator does not say.
- **Not modelled:** images, formatted and swizzled buffers, `ds_append` and `ds_consume`, GWS, traps, `v_sin` and
  `v_cos`, and some others. A wave that reaches one stops with its name.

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
- A wave runs until it waits: at a barrier, or in a loop that polls memory nobody changed. No more workgroups are there
  at once than the chip has room for, so a kernel that waits for one that cannot start is a deadlock here too.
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
  has *got as far* as another wave if the caches between them were written back, or need not be.
- A wave **knows** of each other wave how far it is. A barrier tells all of a workgroup what each knew when it
  signalled. A flag tells whoever reads or swaps it what its writer knew when it stored it. A flag is an atomic, or a
  plain access whose scope reaches the other wave: compilers write atomic loads and stores as plain ones.
- Two accesses to one byte, one of which changes it, are in **order** if the wave of the later one knows that the
  earlier one landed and got as far as it. Two atomics need no order. All else is a race, even if the values are right.
- To read what another wave wrote, a wave must also have **cleared** the caches between them after it learned of it.
- Within a wave a load's registers are **in flight** until its counter was waited for. A full counter waits by itself.
- Workgroups that cannot talk have no order at all, so for them each byte remembers who wrote and who read it, and the
  races are told at the end.

## Test it

`cargo test` and `uv run pytest` run what is quick. What is known to be wrong is in `tests/emu/known.txt` with its
reason; what is right again must be taken out. Each of these is a command too, as `uv run python -m tests.emu.bugs`:

| | |
|---|---|
| `captures` | single instructions as the chips ran them; `--all` for all 617,000 cases, for who has them |
| `kernels` | whole kernels as a gfx1201 ran them |
| `bugs` | small kernels, right as they stand and wrong in each way `bugs.txt` marks |
| `manual` | the programs AMD's guides give for the instructions, run beside ours |
| `ops` | every form of every instruction, beside the emulator of the thin this replaces |
| `programs`, `real`, `scan` | the fuzzer's kernels and other libraries', beside the same one; `bench` for time and memory |

Where two differ a capture decides, else the guide. Where a guide contradicts itself the row says `assumed`, and why.

# Above the compiler: launch, library, formats, counters

What is left of the old thin (`~/work/thin-public/python/thin/{runtime,lib,profile}`, `formats.py`,
`crates/thin-formats`: 9,700 lines) and is to be here in 1,500. It is written anew. The old one is read for facts (HIP's
and HSA's calls, PM4 packets, the protocols of `xwg`) and for what its users call.

## The bar

It is higher than the compiler's was. Before a line is written:

- **Ask what the feature is for, then whether something that is already here does it.** The cheapest lines of this part
  are those that the fast compiler, the emulator and the tables make needless. Name each thing you found so.
- **One representation.** A launch is a kernel, a grid and the bytes of its arguments. The CPU, the GPU and the profiler
  take the same one, made by the same code. Nothing is described twice, nothing is converted back.
- **State is owned by one object with a plain life.** No module-level tables, no registries, no monkeypatching, no
  environment variables, no strings that are parsed.
- **Wrong use cannot be written, or is refused at once** with a `Diag` that says what to write, at the caller's line.
  Every error a C library gives becomes one, with what was being launched.
- **Nothing is best effort.** A kernel that hangs, a launch out of memory, a missing library, a GPU of another kind, an
  array of the wrong kind: each has a test and an answer.
- A reader understands a file from top to bottom in five minutes. If a module needs a paragraph to excuse itself, it is
  the wrong module.

Rust or Python: whichever is shorter and clearer. `ctypes` is fine, in one place for each library.

## The API

What the examples write stays (`examples/` of the old repository runs unchanged, but for what reaches into the runtime's
insides, `gemm/launch.py`'s `LaunchRecord`, and for `opspec`):

```python
kernel = thin.compile(build_vadd, BLOCK=256)     # runs the generator and compiles: no cache, on disk or in memory
call = kernel(x=x, y=y, z=z, n=n)                # its host's binding, or kernel.bind(grid=, args=)
call.emulate()                                   # on the CPU
call.run()                                       # on the GPU
call.time(iters=20)                              # microseconds of a run, from the GPU's clock
print(call.profile())                           # on the GPU: where the clocks of its waves went, by line
```

- **No cache.** The compiler takes 50 ms for the largest kernel there is. `compile` always runs the generator, so no
  kernel is ever stale. The old store, its addresses, digests, identities and environment records go.
- **A call is ready.** `bind` checks the arguments once and packs them once. A second `run()` costs the driver's call and
  no more than 3 us of ours, so that nobody writes a faster path around it.
- **Arrays.** numpy arrays are used in place by `emulate` and copied there and back by `run`. torch tensors on the GPU
  are used in place on torch's current stream, in its order, graph capture included. torch is never imported unless the
  caller passes a tensor. The two are never mixed in one call.
- **Memory of the kernel's own** (`scratch`, `kept`, `carried`, `gens`, `mapped`) belongs to the `Kernel`, by device, and
  lives as long as it.
- **`emulate` and `run` give the same bytes.** That is the test of everything.

## Files

| | | lines |
|---|---|---|
| `python/thin/__init__.py` | the public names, loaded on first use | 30 |
| `python/thin/kernel.py` | `KernelDef`, `compile`, `Kernel`, `Call`: arguments checked and packed, for every way to run | 250 |
| `python/thin/gpu.py` | the GPU by HIP: code objects, memory, streams, launches, time | 200 |
| `python/thin/lib/` | `xwg`, `Laps`: written in the DSL, by the target's facts in `tables/` | 430 |
| `python/thin/formats.py` and a function in Rust | numbers to and from every format of `sem/format.rs`; MX blocks and scales | 120 |
| `python/thin/profile/`, `core/src/{profile,trace}.rs`, `tables/profile.rs` | counters and thread traces of a run: HSA queue, power state, packets, a trace followed through the listing | 450 and its table |

What `emu.py` does with arguments, memory and launches is the same as what `kernel.py` needs: they share it.

Not now: `thin.lib.comm` and `bf16_sum`, which nothing used, `opspec`, `thin.group`, layouts (only `opspec` used them),
`metron`, prover hints, tutorials.

## On the GPU

- Nothing runs on a GPU that did not run clean on the emulator first, and a test runs in a child process with a time
  limit. The machine has a monitor and people at it: look whether the GPU is idle, and stop when it is not.
- `tests/hw/` holds what needs one. Which machine that is, is not in this repository: `THIN_GPU` names it for the script
  that copies the tree there, builds it and runs the tests.
- Every program the fuzzer makes and every kernel of the tests runs on both, and all bytes are compared. This is the first
  time that this compiler's code meets a chip, and that the emulator is compared with one on whole programs.

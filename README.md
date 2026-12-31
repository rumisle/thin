# thin

**What you write is what you get.**

A Python DSL for AMD GPU kernels, at the level of the instructions. A kernel is a Python function that makes
values and says instructions over them, in the order they will run. The compiler, in Rust, does what is
mechanical: it places values in registers, counts the waits you ask for, pads hazards, and encodes a code
object. It checks the rest, and refuses a kernel that would read a register before its load lands, write a
value nobody reads, or let an address wrap. It never reorders or repairs what you wrote. An emulator runs
the kernel on the CPU, with the bits the GPU gives.

Targets: **gfx1201** (RDNA 4), and **gfx942** and **gfx950** (CDNA 3 and 4), on which no kernel of this compiler
has run yet: [targets][targets].

## Install

    pip install thin

It needs Linux on an x86-64 CPU with AVX2. To run on a GPU it takes the HIP of ROCm, or that of your torch.
`pip install git+https://github.com/rumisle/thin` builds what is in the repository, with a Rust toolchain
([rustup](https://rustup.rs)).

## Example

```python
import numpy as np
from thin import KernelDef, cdiv, compile
from thin.dsl import Args, O, ptr, u32


def body(b, k):
    V = b.v
    x, y, z, n = k.load()
    i = V.u32(k.wgid * 256 + k.tid)
    with b.lanes(i < n):
        off = V.u32(i * 4)
        a, c = V.f32(), V.f32()
        b.emit(O.global_load(a, off, x))
        b.emit(O.global_load(c, off, y))
        b.wait(a, c)
        a += c
        b.emit(O.global_store(off, a, z))


def vadd():
    args = Args(x=ptr, y=ptr, z=ptr, n=u32)
    return KernelDef("vadd", args, body, wgsize=256, max_grid=(1 << 20,))


n = 1000
x, y = np.random.rand(2, n).astype(np.float32)
z = np.zeros(n, np.float32)
kernel = compile(vadd)
call = kernel.bind(grid=cdiv(n, 256), args={"x": x, "y": y, "z": z, "n": n})
call.emulate()
assert np.array_equal(z, x + y)
print(kernel.asm.partition("vadd:\n")[2].partition("\t.section")[0], end="")
```

```text
	s_mov_b32 s8, ttmp9                                          // wgid
	s_load_b128 s[4:7], s[0:1], 0                                // x, y
	s_load_b64 s[2:3], s[0:1], 16                                // z
	s_load_b32 s9, s[0:1], 24                                    // n
	v_lshl_add_u32 v0, s8, 8, v0                                 // t = (wgid * 256) + tid
	s_wait_kmcnt 0                                               // n
	v_cmp_gt_u32 vcc_lo, s9, v0                                  // t < n
	s_mov_b32 exec_lo, vcc_lo
	v_lshlrev_b32 v0, 2, v0                                      // t = t * 4
	global_load_b32 v1, v0, s[4:5]
	global_load_b32 v2, v0, s[6:7]
	s_wait_loadcnt 0
	v_add_f32 v1, v1, v2                                         // t = t + t
	global_store_b32 v0, v1, s[2:3]
	s_endpgm
```

`emulate()` ran it on the CPU. The same call runs on a GPU:

- `call.run()` copies numpy arrays there and back. torch tensors it uses in place, on torch's current stream;
  then nothing waits, and a graph may capture it.
- `call.time()` is the microseconds a run takes, and `call.profile()` says on which of your lines they go.
- With `KernelDef(host=..)` a kernel makes its own call: `kernel(x=x, y=y, z=z, n=n)`.

Run a kernel on the emulator first. It checks each access as it goes: the bounds, the waits, the order between waves,
what caches still hold. This kernel compiles, and is wrong at its last element:

```python
import numpy as np
from thin import emu
from thin.codegen import build
from thin.dsl import Args, ptr, u32


def double(b, k):
    x, n = k.load()
    i = b.v.u32(k.wgid * 256 + k.tid, name="i")
    with b.lanes(i <= n):
        off, a = b.v.u32(i * 4, name="off"), b.v.f32(name="a")
        b.global_load(a, off, x)
        b.wait(a)
        a += a
        b.global_store(off, a, x)


art = build(
    "double", Args(x=ptr, n=u32.within(1, 1 << 24)), double, wgsize=256, max_grid=(1 << 16,)
)
kernel = emu.CodeObject(art).kernel()  # any compiler's, launched by lanes
kernel.launch(np.ones(1000, np.float32), 1000, grid=1024)
```

```error
error[out-of-bounds]: `global_load_b32` reads past the end of `x`, which has 4000 bytes
  --> kernel.py:12:9
   |
12 |         b.global_load(a, off, x)
   |         ^^^^^^^^^^^^^^^^^^^^^^^^ `x` + 4000: 4 bytes
   |
   = note: lane 8 of wave 7, workgroup (3, 0, 0): `off` is 4000
```

[The emulator][emu] says what it finds, what it does not, and how it works.

## What the compiler refuses

The vector add without the `b.wait(a, c)`:

```python
from thin.dsl import Builder, O

b = Builder()
x, y = b.s.ptr(name="x", at=2), b.s.ptr(name="y", at=4)
off = b.v.u32(name="off", at=0)
a, c = b.v.f32(name="a"), b.v.f32(name="c")
b.global_load(a, off, x)
b.global_load(c, off, y)
a += c
```

```error
error[missing-wait]: `v_add_f32` reads `a` while its load is in flight
 --> kernel.py:9:1
  |
7 | b.global_load(a, off, x)
  | ------------------------ `a` is loaded here
8 | b.global_load(c, off, y)
9 | a += c
  | ^^^^^^ read here
  |
  = help: wait before it: b.wait(a)

error[missing-wait]: `v_add_f32` reads `c` while its load is in flight
 --> kernel.py:9:1
  |
8 | b.global_load(c, off, y)
  | ------------------------ `c` is loaded here
9 | a += c
  | ^^^^^^ read here
  |
  = help: wait before it: b.wait(c)

2 errors
```

## Read on

- [The language][lang]: values, instructions, waits, checks, LDS, matrix units, and the library.
- [The emulator][emu], and [what the checks find and what they do not][checks].
- [Where the time goes][profile]: `call.profile()`.
- [Targets][targets], and [what a gfx1201 does that one would not expect][gfx1201].
- [Examples][examples]: GEMMs, and a layer of Llama 3.2 and of gpt-oss in one launch.
- [What changed][changes] since 0.1. [How thin is made][design], and [released][release].

## Work on it

    git clone https://github.com/rumisle/thin && cd thin
    uv sync
    uv run pytest                 # the DSL, the messages, the emulator, every example of the documents and of this page
    cargo test                    # the compiler's steps and the emulator's

`uv run python -m tests.test_lang` writes the examples' outputs anew.

## Citation

Please cite this work as:

    rumisle, "thin: an instruction-level DSL for AMD GPU kernels", 2026.
    https://github.com/rumisle/thin

Or use the BibTeX citation:

```bibtex
@software{rumisle2026thin,
  author = {rumisle},
  title  = {thin: an instruction-level DSL for AMD GPU kernels},
  year   = {2026},
  url    = {https://github.com/rumisle/thin},
}
```

## License

thin is licensed under the [Apache License, Version 2.0][license].
Third-party notices are in [NOTICE][notice].

[license]: https://github.com/rumisle/thin/blob/main/LICENSE
[notice]: https://github.com/rumisle/thin/blob/main/NOTICE
[changes]: https://github.com/rumisle/thin/blob/main/CHANGELOG.md
[design]: https://github.com/rumisle/thin/blob/main/DESIGN.md
[examples]: https://github.com/rumisle/thin/tree/main/examples
[lang]: https://github.com/rumisle/thin/blob/main/docs/lang.md
[emu]: https://github.com/rumisle/thin/blob/main/docs/emu.md
[checks]: https://github.com/rumisle/thin/blob/main/docs/checks.md
[profile]: https://github.com/rumisle/thin/blob/main/docs/profile.md
[targets]: https://github.com/rumisle/thin/blob/main/docs/targets.md
[gfx1201]: https://github.com/rumisle/thin/blob/main/docs/gfx1201.md
[release]: https://github.com/rumisle/thin/blob/main/docs/release.md

# thin

A Python DSL for AMD GPU kernels, at the level of the instructions. A kernel is a Python function that makes
values and says instructions over them, in the order they will run. The compiler, in Rust, does what is
mechanical: it places values in registers, counts the waits you ask for, pads hazards, and encodes a code
object. It checks the rest, and refuses a kernel that would read a register before its load lands, write a
value nobody reads, or let an address wrap. It never reorders or repairs what you wrote.

Targets: gfx1201 (RDNA 4), gfx942 and gfx950 (CDNA 3 and 4).

## Install

It needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain.

    git clone <this repository> thin && cd thin
    uv sync

## Vector add

```python
from thin.codegen import build
from thin.dsl import Args, O, ptr, u32


def vadd(b, k):
    V = b.v
    x, y, z, n = k.load()
    i = V.u32(k.wgid * 256 + k.tid, name="i")
    with b.lanes(i < n):
        off = V.u32(i * 4, name="off")
        a, c = V.f32(name="a"), V.f32(name="c")
        b.global_load(a, off, x)
        b.global_load(c, off, y)
        b.wait(a, c)
        a += c
        b.global_store(off, a, z)


args = Args(x=ptr, y=ptr, z=ptr, n=u32.within(1, 1 << 24))
art = build("vadd", args, vadd, wgsize=256, max_grid=(1 << 16,))
print(art.asm.partition("vadd:\n")[2].partition("\t.section")[0], end="")
```

```text
	s_mov_b32 s8, ttmp9                                          // wgid
	s_load_b128 s[4:7], s[0:1], 0                                // x, y
	s_load_b64 s[2:3], s[0:1], 16                                // z
	s_load_b32 s9, s[0:1], 24                                    // n
	v_lshl_add_u32 v0, s8, 8, v0                                 // i = (wgid * 256) + tid
	s_wait_kmcnt 0                                               // n
	v_cmp_gt_u32 vcc_lo, s9, v0                                  // i < n
	s_mov_b32 exec_lo, vcc_lo
	v_lshlrev_b32 v0, 2, v0                                      // off = i * 4
	global_load_b32 v1, v0, s[4:5]
	global_load_b32 v2, v0, s[6:7]
	s_wait_loadcnt 0
	v_add_f32 v1, v1, v2                                         // a = a + c
	global_store_b32 v0, v1, s[2:3]
	s_endpgm
```

`art.co` is the code object, `art.asm` the whole listing, `art.manifest` what a launch must know.
[docs/lang.md](docs/lang.md) is the language's reference.

## Run it

A generator returns a `KernelDef`, `thin.compile` runs and compiles it, and `bind` gives the kernel its arguments:

```python
# (After the example above.)
import numpy as np
import thin


def build_vadd():
    return thin.KernelDef("vadd", args, vadd, wgsize=256, max_grid=(1 << 16,))


x, y, z = np.arange(1000, dtype=np.float32), np.ones(1000, np.float32), np.zeros(1000, np.float32)
kernel = thin.compile(build_vadd)
call = kernel.bind(grid=4, args={"x": x, "y": y, "z": z, "n": 1000})
call.emulate()
print(z[:3], z[-1])
```

```text
[1. 2. 3.] 1000.0
```

- `call.emulate()` runs it on the CPU, with the bits the GPU gives.
- `call.run()` runs it on the GPU, by ROCm's HIP. numpy arrays are copied there and back. torch tensors are used in
  place, on torch's current stream; then nothing waits, and a graph may capture it.
- `call.time()` is the microseconds a run takes, by the GPU's clock.
- With `KernelDef(host=..)` a kernel makes its own call: `kernel(x=x, y=y, z=z, n=1000)`.

Run a kernel on the emulator first. It checks each access as it goes: the bounds, the waits, the order between waves, what caches still hold. This
kernel compiles, and is wrong at its last element:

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

[docs/emu.md](docs/emu.md) says what it finds, what it does not, and how it works.

`call.profile()` runs a kernel on the GPU and says on which of your lines its time goes: [docs/profile.md](docs/profile.md).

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

## Test

    uv run pytest                 # the DSL, the messages, the emulator, every example of the documents and of this page
    cargo test                    # the compiler's steps and the emulator's
    uv run tests/old_suite.py     # the kernels of the thin this replaces, on this emulator

The last needs a checkout of that repository, at `THIN_OLD`. `uv run python -m tests.test_lang` writes the
examples' outputs anew.

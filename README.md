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
        b.emit(O.global_load(a, off, x))
        b.emit(O.global_load(c, off, y))
        b.wait(a, c)
        a += c
        b.emit(O.global_store(off, a, z))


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

`art.co` is the code object, `art.asm` the whole listing, `art.manifest` what a launch must know. Launching
it is a runtime's work, which is not in this repository yet. [docs/lang.md](docs/lang.md) is the
language's reference.

## When it is wrong

Without the `b.wait(a, c)`:

```python
from thin.dsl import Builder, O

b = Builder()
x, y = b.s.ptr(name="x", at=2), b.s.ptr(name="y", at=4)
off = b.v.u32(name="off", at=0)
a, c = b.v.f32(name="a"), b.v.f32(name="c")
b.emit(O.global_load(a, off, x))
b.emit(O.global_load(c, off, y))
a += c
```

```error
error[missing-wait]: `v_add_f32` reads `a` while its load is in flight
 --> kernel.py:9:1
  |
7 | b.emit(O.global_load(a, off, x))
  | -------------------------------- `a` is loaded here
8 | b.emit(O.global_load(c, off, y))
9 | a += c
  | ^^^^^^ read here
  |
  = help: wait before it: b.wait(a)

error[missing-wait]: `v_add_f32` reads `c` while its load is in flight
 --> kernel.py:9:1
  |
8 | b.emit(O.global_load(c, off, y))
  | -------------------------------- `c` is loaded here
9 | a += c
  | ^^^^^^ read here
  |
  = help: wait before it: b.wait(c)

2 errors
```

## Test

    uv run pytest                 # the DSL, the messages, every example of the reference and of this page
    cargo test                    # the compiler's steps
    uv run tests/old_suite.py     # the kernels of the thin this replaces, on its emulator

The last needs a checkout of that repository, at `THIN_OLD`. `uv run python -m tests.test_lang` writes the
examples' outputs anew.

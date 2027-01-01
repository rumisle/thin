# The thin language

A kernel is a Python function that makes a `Builder`, makes values in its
register files and emits instructions through it: an instruction written
out (`b.emit(O.op("v_add_nc_u32", z, x, y))`), or a statement over values
(`z[...] = x + y`) that the Builder lowers to instructions as it runs.
The compiled kernel is what was emitted, in the order it was emitted.
Compilation fills in only what is mechanical: the register of every value
(placement by liveness, [1.4](#14-placement)), the count of every wait
the author asked for (`s_wait_loadcnt` and the others,
[5](#5-waits-and-hazards)), the hazard instructions between dependent
instructions (`s_delay_alu`, `s_wait_alu`, `v_nop`, `s_nop`), a final
`s_endpgm` where the last instruction falls through, and the code
object's descriptor and metadata. It then runs its checks
([7](#7-checks)); a kernel that fails one is refused, not repaired.
Nothing is reordered. Two kinds of instructions that the Builder itself
emitted go where nothing needs them: workgroup-id moves no instruction
reads, and an exit from a lane region that the next region's entry
overwrites or that nothing follows.

This text describes gfx1201 (RDNA 4), the default target.
`thin.compile(generator, "gfx942")` makes a kernel for gfx942, and
`with thin.targeting("gfx942"):` all those in its block; `"gfx950"` is gfx950: waves of 64 lanes, masks of two dwords, a
third register file `b.a` (the AGPRs), and other mnemonics under the same
dotted names. Instruction names, encodings and semantics are AMD's: see the
*RDNA 4 Instruction Set Architecture* reference guide.

| Chapter | What it covers |
|---|---|
| [1. Values](#1-values) | register files, types, elements and halves, pins, placement |
| [2. Instructions](#2-instructions) | `O.op`, operands, fields, modifiers, the memory families, refusals |
| [3. Expressions](#3-expressions) | statements, the operator table, division, floats, conversions, masks, lanes, 64-bit |
| [4. Control flow](#4-control-flow) | branches, loops, exits, lane regions, wave blocks |
| [5. Waits and hazards](#5-waits-and-hazards) | `b.wait`, the counters, what the Builder counts, hazards, delay hints |
| [6. Entry and arguments](#6-entry-and-arguments) | `Args`, argument kinds, the entry registers, loading arguments, workgroup ids |
| [7. Checks](#7-checks) | everything compilation refuses, and why |
| [8. A whole kernel](#8-a-whole-kernel) | vector add, every line explained |
| [9. Memory](#9-memory) | LDS layouts, addresses as formulas, swizzles, the LDS proof, global and buffer addressing |
| [10. Matrix cores and the rest](#10-matrix-cores-and-the-rest) | WMMA, claims, ablation, labels, the Builder's other members |
| [11. Compiling](#11-compiling) | `build`, `compile_kernel`, the `Artifact`, options, targets, limits |
| [12. The library](#12-the-library) | workgroups that tell each other something, a kernel's own clock |

This is the language and its compiler. [emu.md](emu.md) is about running a
kernel in the emulator; launching it on a GPU is a runtime's work, which is
not here. Where this text says *bind*, it means giving a compiled kernel its
grid and arguments for a launch. [Chapter 12](#12-the-library) is `thin.lib`,
which is written in it.

## How to read the examples

Every example is run by `tests/test_lang.py`, and the block under it is
what it produced: `uv run python -m tests.test_lang` writes the blocks anew.

- An example starts with a fresh `Builder` named `b` for gfx1201, its
  files `V = b.v` and `S = b.s`, and every name of `thin.dsl` imported.
- Its ```` ```asm ```` block is the kernel's instructions as compilation
  renders them, with the Builder's own comments after `//`. A kernel's
  header, descriptor and final `s_endpgm` are left out
  ([chapter 11](#11-compiling) compiles a whole one).
- Its ```` ```error ```` block is the refusal it raised, whether while the
  example ran or when it was compiled: what is wrong, the lines of the
  example it is about, what was found (`note`) and what to write instead
  (`help`).
- Its ```` ```text ```` block is what it printed.
- A value that the example never reads holds its register for one
  instruction: what is written after it may take the same.
- Inputs are pinned: `V.u32(name="x", at=3)` is the value the hardware
  holds in v3 when the kernel starts, so its number is fixed. Every other
  register number is the placement's choice, and may differ in a kernel
  with other values around.

# 1. Values

A value is a group of 32-bit registers in one file, with a type, made by
the file. The author names values, never registers: compilation places
each value in registers, by liveness.

## 1.1 Files and types

A Builder has two files: `b.v`, the VGPRs (one 32-bit register per lane
of a wave: 256 of them on gfx1201), and `b.s`, the SGPRs (one per wave:
106). Each is a `RegFile`; `Builder(vgprs=, sgprs=)` makes smaller files,
and `F.limit` is a file's size. A value is a `TypedValue`, its type a
`DslType`: `u32`, `f32` and the others below are its instances, compared
by identity.

| Type | Dwords | Files | What it is |
|---|---|---|---|
| `u32` | 1 | v, s | unsigned 32-bit integer |
| `i32` | 1 | v, s | signed 32-bit integer |
| `f32` | 1 | v, s | IEEE single |
| `u64` | 2 | v, s | unsigned 64-bit integer |
| `ptr` | 2 | v, s | a 64-bit address (a `u64` that names memory) |
| `f32x2` | 2 | v | two f32, an even-aligned VGPR pair |
| `mask` | 1 | s | a lane mask: one bit per lane (wave32: one SGPR, its type `mask32`) |

`F.u32(init=None, *, n=1, name=None, at=None, same_as=None)` makes a
value of `n` elements in file `F`; `F.i32`, `F.f32`, `F.u64`, `F.ptr`,
`F.f32x2` likewise, and `S.mask(init=None, *, name=None, at=None,
same_as=None)`. `init`, when given, is written at once (a statement,
[3.1](#31-statements)), into every element.

```python
x = V.u32(name="x", at=4)
y = V.u32(x + 1, name="y")
ones = V.f32(1.0, n=2, name="ones")
print(repr(x), x.type, x.width, len(ones), ones.width)
```

```text
v:x#1 u32 1 2 2
```

A value's `repr` is `<file>:<name>#<k>`: names repeat freely, and `k`
counts the values of a name. A name is letters, digits, `_` and `.`; a
value made without one is `t`. The comments of the `.s` show a value by
its name alone, and so do refusals: name what a reader should recognise.
`x.file`, `x.type`, `x.n` (elements), `x.width` (dwords) and `x.name`
describe it.

A mask is made in the s file only, an `f32x2` in the v file only:

```python
V.mask(name="lanes")
```

```error
error[wrong-file]: a mask in the v file
 --> kernel.py:1:1
  |
1 | V.mask(name="lanes")
  | ^^^^^^^^^^^^^^^^^^^^
  |
  = help: S.mask(..)
```

## 1.2 Elements, slices and halves

`x[j]` is element `j` (negative from the end), `x[a:b]` the elements `a`
to `b - 1`, a value of their own type; `len(x)` and `for e in x` work as
for a list. Slices are contiguous: a step is refused.

```python
q = V.u32(n=4, name="q", at=8)
q[1] = q[0] + q[3]
q[2:4][1] = q[1] - 1
```

```asm
	v_add_nc_u32 v9, v8, v11                                     // q[1] = q[0] + q[3]
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_subrev_nc_u32 v11, 1, v9                                   // q[2:4][1] = q[1] - 1
```

`.lo` and `.hi` are the halves of a two-dword value (`u64`, `ptr`,
`f32x2`) as `u32`, or `f32` for an `f32x2`:

```python
p = S.ptr(name="p", at=2)
lo = S.u32(p.lo + 64, name="lo")
hi = S.u32(p.hi, name="hi")
```

```asm
	s_add_co_u32 s0, s2, 64                                      // lo = p.lo + 64
	s_mov_b32 s0, s3                                             // hi = p.hi
```

A divisor argument ([6.2](#62-argument-kinds)) has `.mul` and `.shr`,
its magic multiplier and shift. `x.sub` is a view's dword offset into its
value.

## 1.3 Pins and aliases

`at=r` pins a value: it is the value the hardware holds in register `r`
(and the ones after it) when the kernel starts. Pins are how inputs enter
a kernel; the entry pins its own ([6.3](#63-the-entry)). Two pins may
name one register only if their values are never live together: a pinned
value is live from the entry to its last read.

```python
x = V.u32(name="x", at=0)
y = V.u32(name="y", at=0)
z = V.u32(x + y, name="z")
```

```error
error[no-room]: `y` is pinned to VGPR 0, which another value holds
 --> kernel.py:3:5
  |
3 | z = V.u32(x + y, name="z")
  |     ^^^^^^^^^^^^^^^^^^^^^^ it is first written here
  |     ---------------------- the most are live here: 2 VGPRs
  |
  = note: `x` takes 1 from the entry on
  = note: `y` takes 1 from the entry on
```

`same_as=v` puts a value on the registers of another whole value of the
same file: the two names are one storage, and a write through either is
seen through both.

```python
a = V.u32(name="a", at=2)
alias = V.u32(name="alias", same_as=a)
alias[...] = a + 1
b.emit(O.op("v_mov_b32", a, alias))
```

```asm
	v_add_nc_u32 v2, 1, v2                                       // alias = a + 1
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_mov_b32 v2, v2
```

## 1.4 Placement

Every value that is not pinned is placed: compilation gives it registers
for its live range, from each write to the last read reached from it, and
values whose ranges do not overlap share registers. Placement
guarantees:

- A read sees the last write to its value on every path to it; no other
  value is placed over a value while it is live.
- A value occupies consecutive registers, from a multiple of 2 (a value
  of two or three dwords) or of 4 (four or more), as wide operands
  require.
- A value read where no path from the entry wrote it is refused:

```python
r = V.u32(name="r")
s = V.u32(r + 1, name="s")
```

```error
error[unwritten]: `v_add_nc_u32` reads `r`, which may hold nothing yet
 --> kernel.py:2:5
  |
2 | s = V.u32(r + 1, name="s")
  |     ^^^^^^^^^^^^^^^^^^^^^^ nothing writes it
  |
  = help: write it first, or give its register at the entry: at=
```

Liveness is per lane. A VGPR written under a partial EXEC (in a lane
region, [4.4](#44-lane-regions)) keeps its other lanes, so the value
before the write stays live to it:

```python
k = b.entry(wgsize=64)
x = V.u32(name="x", at=1)
y = V.u32(5, name="y")
with b.lanes(k.tid < 10):
    y[...] = x + 1
b.emit(O.op("v_mov_b32", x, y))
```

```asm
	v_mov_b32 v2, 5                                              // y = 5
	v_cmp_gt_u32 vcc_lo, 10, v0                                  // tid < 10
	s_mov_b32 exec_lo, vcc_lo
	v_add_nc_u32 v2, 1, v1                                       // y = x + 1
	s_mov_b32 exec_lo, -1
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_mov_b32 v1, v2
```

Here `y = 5` must survive in lanes 10 and up, so `y` cannot take `tid`'s
v0. Lanes a region leaves off are not otherwise tracked: a
value written only inside a region and read outside it holds, in the
other lanes, whatever its register held.

When values do not fit, placement refuses and names the peak (here in
a file of 8 VGPRs):

```python
b = Builder(vgprs=8)
V = b.v
x = V.u32(name="x", at=0)
w = V.u32(n=8, name="w")
for e in w:
    e[...] = x + 1
b.emit(O.op("v_mov_b32", x, w[7]))
```

```error
error[no-room]: `w` does not fit in the 8 VGPRs
 --> kernel.py:6:5
  |
6 |     e[...] = x + 1
  |     ^^^^^^ it is first written here
  |     ------ the most are live here: 2 VGPRs
  |     ------ `w` takes 8
  |
  = note: `x` takes 1 from the entry on
```

# 2. Instructions

`O.op(name, *operands, **fields)` makes one instruction; `b.emit(i)`
appends it to the kernel. `name` is a gfx1201 mnemonic
(`"v_add_nc_u32"`) or thin's dotted op name (`"v.add.u32"`), which is
the mnemonic with dots; where gfx1201 renamed an op, the dotted name is
the older one (`v.add.u32` is `v_add_nc_u32`, `s.add.u32` is
`s_add_co_u32`, `v.max.f32` is `v_max_num_f32`). Operands are in the
ISA's order, destinations first.

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
k = S.u32(name="k", at=2)
b.emit(O.op("v_add3_u32", u, u, w, k))
b.emit(O.op("v.add.u32", w, u, 7, comment="w = u + 7"))
```

```asm
	v_add3_u32 v3, v3, v4, s2
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_nc_u32 v4, v3, 7                                       // w = u + 7
```

## 2.1 Operands

| Operand | Written as |
|---|---|
| a value or a view of one | `x`, `x[2]`, `p.lo`, `q[0:4]` |
| a named register | `O.VCC`, `O.EXEC`, `O.SCC`, `O.M0`, `O.NULL`, `O.VCC_LO`, `O.VCC_HI`, `O.EXEC_LO`, `O.EXEC_HI`, `O.phys(name)`, or the name as a string (`"vcc"`) |
| an integer | `7`, `-16`, `0x40` |
| a float | `1.0`, `0.1` |
| a constant's text | `"0x40"`, `"-2.0"`: the value, printed as written |
| a label | `".Lskip"` (a branch's target) |
| a source modifier | `O.neg(x)`, `O.abs_(x)`, nested in either order |

An operand's width must be its slot's: a 64-bit slot takes a two-dword
value. On wave32, `O.VCC` and `O.EXEC` name `vcc_lo` and `exec_lo`.

```python
f, g = V.f32(name="f", at=1), V.f32(name="g", at=2)
b.emit(O.op("v_fma_f32", f, O.neg(f), O.abs_(g), 1.0))
b.emit(O.op("v_cmp_gt_f32", O.VCC, 0.5, f))
b.emit(O.op("v_cndmask_b32", g, 0, g, O.VCC))
```

```asm
	v_fma_f32 v1, -v1, |v2|, 1.0
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_cmp_gt_f32 vcc_lo, 0.5, v1
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_cndmask_b32 v2, 0, v2, vcc_lo
```

## 2.2 Fields

Keyword arguments are the instruction's fields, spelled as in the ISA:
`offset`, `offset0`, `offset1`, `th`, `scope`, `offen`, `idxen`, `clamp`,
`omod`, `op_sel`, `op_sel_hi`, `neg_lo`, `neg_hi`, `dpp`, `row_mask`,
`bank_mask`, `bound_ctrl`. A field set to `None`, `False` or `""` is
left out. A field the instruction does not have is refused:

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
b.emit(O.op("v_and_b32", u, u, w, clamp=True))
```

```error
error[unknown-field]: `v_and_b32` has no field `clamp`
 --> kernel.py:2:1
  |
2 | b.emit(O.op("v_and_b32", u, u, w, clamp=True))
  | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  |
  = note: it has none
```

Three keywords are not fields: `comment=` (the text after `//`), `tag=`
(a tuple naming a memory op for a wait, [5.1](#51-waiting)) and `abl=` (its
ablation classes, [10.3](#103-ablation)).

## 2.3 Memory instructions

`O.op` makes any memory instruction by its mnemonic. The families below
pick the mnemonic from the data's width, take an address as a formula
([9.5](#95-global-and-buffer-addresses)), and put what an offset field
cannot hold into a register. `b.ds_read(..)` emits the instruction,
`O.ds_read(..)` makes it, for `b.emit` later:

| Family | Makes |
|---|---|
| `b.s_load(dst, base, offset=0)` | `s_load_b32` .. `s_load_b512` (1, 2, 4, 8 or 16 dwords) |
| `b.s_store(data, base, offset=0)` | `s_store_b32` |
| `b.global_load(dst, addr, base=None, *, offset=0, bytes=None, signed=False)` | `global_load_b32` .. `_b128`, `_u8`, `_i8`, `_u16`, `_i16` |
| `b.global_store(addr, data, base=None, *, offset=0, bytes=None)` | `global_store_b32` .. `_b128`, `_b8`, `_b16` |
| `b.buffer_load(dst, voffset, desc, soffset=0, *, offset=0, bytes=None, signed=False)` | `buffer_load_b32` .. |
| `b.buffer_store(data, voffset, desc, soffset=0, *, offset=0, bytes=None)` | `buffer_store_b32` .. |
| `b.ds_read(dst, addr, offset=0, *, bytes=None, signed=False, ordered="")` | `ds_load_b32` .. `_b128`, `_u8`, `_i8`, `_u16`, `_i16` |
| `b.ds_write(addr, data, offset=0, *, bytes=None, ordered="")` | `ds_store_b32` .. `_b128`, `_b8`, `_b16` |
| `b.ds_read_tr(dst, addr, bits=16, offset=0)` | gfx950: `ds_read_b64_tr_b16`, a lane's row of elements transposed |
| `b.ds_atomic(op, addr, data, *, ret=None, cmp=None, offset=0, ordered="")` | `ds_add_u32`, `ds_max_rtn_i32`, `ds_cmpstore_rtn_b32` .. |
| `b.global_atomic(op, addr, data, base=None, *, ret=None, cmp=None, offset=0)` | `global_atomic_add_u32`, `global_atomic_cmpswap_b32` .. |

On gfx942 and gfx950, `global_load` and `buffer_load` take a region or
an address of the LDS as `dst`: the memory goes into the LDS, each lane's
data after that of the lane before it, and M0 is set to where.

`bytes=1` or `2` makes a sub-dword access of one dword, `signed=True` its
sign-extending load. Every family also takes `comment=`, `tag=` and `abl=`; the
global, buffer and scalar ones take `th=` and `scope=` (the temporal
hint `TH_*` and scope `SCOPE_*` of the ISA).

```python
gp = S.ptr(name="gp", at=6)
i = V.u32(name="i", at=1)
d = V.u32(n=4, name="d", at=4)
h = V.u32(name="h", at=8)
b.global_load(d, i, gp, offset=16)
b.global_load(h, i, gp, bytes=2, signed=True)
b.wait(d, h)
b.global_store(i, d[1:3], gp, th="TH_STORE_NT", scope="SCOPE_DEV")
```

```asm
	global_load_b128 v[4:7], v1, s[6:7] offset:16
	global_load_i16 v8, v1, s[6:7]
	s_wait_loadcnt 0
	global_store_b64 v1, v[5:6], s[6:7] th:TH_STORE_NT scope:SCOPE_DEV
```

An atomic's operation is `"add"`, `"sub"`, `"inc"`, `"dec"`, `"min"`,
`"max"`, `"and"`, `"or"`, `"xor"`, `"swap"` or `"cmpswap"`, and what it
computes in is the type of `data`: a `min` of an i32 is signed. `ret=` is
the value that gets what was there before. A `cmpswap` takes `cmp=`, what
it compares with; the global one reads `data` and `cmp` side by side, so
they are copied into a pair first. An LDS `swap` exists with `ret=` only.

```python
k = b.entry(Args(out=ptr), wgsize=64)
(out,) = k.load()
count = b.lds().region("count", (2,), "u32")
one, old = V.u32(1, name="one"), V.u32(name="old")
b.ds_atomic("add", count.at(k.wave), one, ret=old)
b.wait(old)
b.global_atomic("max", out + (old & 7) * 4, old)
b.global_atomic("cmpswap", out + 32, k.tid, cmp=0, ret=old)
```

```asm
; lds: 8 B
;   offset    size  region
;        0       8  count [2] u32, strides 4
	s_load_b64 s[2:3], s[0:1], 0                                 // out
	v_mov_b32 v1, 1                                              // one = 1
	v_readfirstlane_b32 s0, v0                                   // wave = first_lane(tid) >> 5
	s_lshr_b32 s0, s0, 5
	s_lshl_b32 s0, s0, 2                                         // adr = wave * 4
	v_mov_b32 v2, s0
	ds_add_rtn_u32 v3, v2, v1                                    // count + wave * 4
	s_wait_dscnt 0
	v_and_b32 v1, 7, v3                                          // adr = (old & 7) * 4
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_lshlrev_b32 v1, 2, v1
	s_wait_kmcnt 0                                               // out
	global_atomic_max_u32 v1, v3, s[2:3]                         // out + (old & 7) * 4
	v_mov_b32 v0, v0                                             // pair[0] = tid
	v_mov_b32 v1, 0                                              // pair[1] = 0
	v_mov_b32 v2, 0                                              // adr = 0
	global_atomic_cmpswap_b32 v3, v2, v[0:1], s[2:3] offset:32 th:TH_ATOMIC_RETURN // out + 32
```

An operation that is none of these is refused with their list:

```python
u, w = V.u32(name="u", at=3), S.ptr(name="w", at=4)
b.global_atomic("nand", w + 4, u)
```

```error
error[no-such-atomic]: 'nand' is no atomic operation
 --> kernel.py:2:1
  |
2 | b.global_atomic("nand", w + 4, u)
  | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  |
  = note: they are add, sub, inc, dec, min, max, and, cmpswap, or, swap, xor
```

## 2.4 Control and special instructions

Branches, `s_endpgm`, `s_nop`, `s_sleep`, `s_barrier_*`, clock reads and
EXEC writes are instructions like any other:

```python
k = S.u32(name="k", at=1)
b.emit(O.op("s_cmp_lg_u32", k, 7))
b.emit(O.op("s_cbranch_scc0", ".Lskip"))
b.emit(O.op("s_mov_b32", O.M0, k))
b.put_label(".Lskip")
b.emit(O.op("s_endpgm"))
```

```asm
	s_cmp_lg_u32 s1, 7
	s_cbranch_scc0 .Lskip
	s_mov_b32 m0, s1
.Lskip:
```

The Builder has its own spellings for some: `b.nop(n)` is `s_nop n`,
`b.barrier(comment="")` the target's barrier sequence,
`b.put_label(name)` places a label and `b.comment(text)` a comment line.

## 2.5 What an instruction is refused for

Compiling refuses an instruction gfx1201 does not have, or not with these
operands:

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
b.emit(O.op("v_mul_lo_u32", u, w, w, 3))
```

```error
error[operand-count]: `v_mul_lo_u32` takes 3 operands, not 4
 --> kernel.py:2:1
  |
2 | b.emit(O.op("v_mul_lo_u32", u, w, w, 3))
  | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  |
  = note: it takes a VGPR it writes; a VGPR, an SGPR or a constant; a VGPR, an SGPR or a constant
```

an operand of the wrong file or width for its slot, a VALU instruction reading more than two SGPRs or literals
(gfx1201's constant bus), two literals in one SALU instruction, and an
offset outside its field:

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
k0, k1, k2 = S.u32(name="k0", at=0), S.u32(name="k1", at=1), S.u32(name="k2", at=2)
b.emit(O.op("v_add3_u32", u, k0, k1, k2))
```

```error
error[constant-bus]: `v_add3_u32` reads the scalars `k0`, `k1`, `k2`, and gfx1201 lets it read 2
 --> kernel.py:3:1
  |
3 | b.emit(O.op("v_add3_u32", u, k0, k1, k2))
  | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  |
  = help: write `V.u32(k2)` in place of `k2`: a copy in a VGPR
```

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
b.emit(O.op("ds_store_b32", u, w, offset=65536))
```

```error
error[field-value]: `offset` of `ds_store_b32` is 0 to 65535, not `65536`
 --> kernel.py:2:1
  |
2 | b.emit(O.op("ds_store_b32", u, w, offset=65536))
  | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  |
  = help: add the rest to the address
```

a modifier on a slot that takes none, and an unknown `th` or `scope`. What
is no operand at all (`None`, a formula) is refused at the `O.op` call.

# 3. Expressions

An expression is a Python expression over values and constants: a `Tree`,
which emits nothing. A statement writes a tree into a value; the Builder
lowers it then, instruction by instruction, into the destination and
temporaries of its own. The comment on a statement's first instruction is
the statement as written.

## 3.1 Statements

`F.T(tree)` makes a value and writes the tree into it; `x[...] = tree`
writes into an existing value or view, `x[j] = tree` into its element `j`,
and `x += tree` (any of `+ - * & | ^ << >> // %`) is `x[...] = x + tree`.
A statement writes one element: a value of several is written element by
element.

```python
x = V.u32(name="x", at=1)
y = V.u32(x << 2, name="y")
y[...] = y * x
y += 2
```

```asm
	v_lshlrev_b32 v0, 2, v1                                      // y = x << 2
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_mul_lo_u32 v0, v0, v1                                      // y = y * x
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_nc_u32 v0, 2, v0                                       // y = y + 2
```

A tree held in a Python variable is a formula, not a value: each
statement that uses it lowers it again.

```python
x = V.u32(name="x", at=1)
t = (x << 2) | 1
a = V.u32(t, name="a")
c = V.u32(t + 4, name="c")
```

```asm
	v_lshl_or_b32 v0, v1, 2, 1                                   // a = (x << 2) | 1
	v_lshl_or_b32 v0, v1, 2, 1                                   // c = ((x << 2) | 1) + 4
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_nc_u32 v0, 4, v0
```

A tree is computed in the file of its leaves: integer arithmetic over
scalar leaves only on the SALU, anything else on the VALU (f32
arithmetic, conversions and lane functions are VALU operations). A scalar result written into a
VGPR value is moved there; a vector result is never moved into an SGPR,
because which lane's value is meant must be said (`first_lane(x)`,
`lane_read(x, k)`):

```python
s = S.u32(name="s", at=4)
r = V.u32(s + 1, name="r")
```

```asm
	s_add_co_u32 s0, s4, 1                                       // r = s + 1
	v_mov_b32 v0, s0
```

```python
v = V.u32(name="v", at=1)
S.u32(v + 1)
```

```error
error[lanes-into-scalar]: `v + 1` has a value in every lane, and `t` is one scalar
 --> kernel.py:2:1
  |
2 | S.u32(v + 1)
  | ^^^^^^^^^^^^
  |
  = help: say which lane's: first_lane(x) or lane_read(x, k), of a VGPR value
```

Types do not mix. `u32(x)`, `i32(x)`, `f32(x)` read a one-dword value's
bits as another type and emit nothing of their own; `f32x2(x[2:4])` reads
two elements of an f32 value as a pair. A bool is not a constant: a
condition becomes a number through `select`.

```python
x = V.i32(name="x", at=1)
y = V.u32(name="y", at=2)
V.u32(x + y)
```

```error
error[mixed-types]: `x + y` mixes i32 and u32
 --> kernel.py:3:7
  |
3 | V.u32(x + y)
  |       ^^^^^
  |
  = help: read one as the other's type (no instruction): i32(..) or u32(..)
```

## 3.2 The operator table

<!-- tests/test_lang.py checks this table: each row's expression, of a and
c of the column's file and type, written into a value of that type (a
compare: into S.mask), gives these instructions, hazards aside. -->

| Expression | `V` u32 | `V` i32 | `V` f32 | `S` u32 | `S` i32 |
|---|---|---|---|---|---|
| `a + c` | `v_add_nc_u32` | `v_add_nc_u32` | `v_add_f32` | `s_add_co_u32` | `s_add_co_u32` |
| `a - c` | `v_sub_nc_u32` | `v_sub_nc_u32` | `v_sub_f32` | `s_sub_co_u32` | `s_sub_co_u32` |
| `a * c` | `v_mul_lo_u32` | `v_mul_lo_u32` | `v_mul_f32` | `s_mul_i32` | `s_mul_i32` |
| `a & c` | `v_and_b32` | `v_and_b32` | refused | `s_and_b32` | `s_and_b32` |
| `a \| c` | `v_or_b32` | `v_or_b32` | refused | `s_or_b32` | `s_or_b32` |
| `a ^ c` | `v_xor_b32` | `v_xor_b32` | refused | `s_xor_b32` | `s_xor_b32` |
| `a << c` | `v_lshlrev_b32` | `v_lshlrev_b32` | refused | `s_lshl_b32` | `s_lshl_b32` |
| `a >> c` | `v_lshrrev_b32` | `v_ashrrev_i32` | refused | `s_lshr_b32` | `s_ashr_i32` |
| `~a` | `v_not_b32` | `v_not_b32` | refused | `s_not_b32` | `s_not_b32` |
| `-a` | refused | refused | `v_xor_b32` | refused | refused |
| `abs(a)` | refused | refused | `v_and_b32` | refused | refused |
| `min(a, c)` | `v_min_u32` | `v_min_i32` | `v_min_num_f32` | `s_min_u32` | `s_min_i32` |
| `max(a, c)` | `v_max_u32` | `v_max_i32` | `v_max_num_f32` | `s_max_u32` | `s_max_i32` |
| `select(a < c, a, c)` | `v_cmp_lt_u32`, `v_cndmask_b32` | `v_cmp_lt_i32`, `v_cndmask_b32` | `v_cmp_lt_f32`, `v_cndmask_b32` | `s_cmp_lt_u32`, `s_cselect_b32` | `s_cmp_lt_i32`, `s_cselect_b32` |
| `a < c` | `v_cmp_lt_u32` | `v_cmp_lt_i32` | `v_cmp_lt_f32` | `s_cmp_lt_u32`, `s_cselect_b32` | `s_cmp_lt_i32`, `s_cselect_b32` |
| `a <= c` | `v_cmp_le_u32` | `v_cmp_le_i32` | `v_cmp_le_f32` | `s_cmp_le_u32`, `s_cselect_b32` | `s_cmp_le_i32`, `s_cselect_b32` |
| `a == c` | `v_cmp_eq_u32` | `v_cmp_eq_i32` | `v_cmp_eq_f32` | `s_cmp_eq_u32`, `s_cselect_b32` | `s_cmp_eq_i32`, `s_cselect_b32` |
| `a != c` | `v_cmp_ne_u32` | `v_cmp_ne_i32` | `v_cmp_neq_f32` | `s_cmp_lg_u32`, `s_cselect_b32` | `s_cmp_lg_i32`, `s_cselect_b32` |
| `~(a < c)` | `v_cmp_ge_u32` | `v_cmp_ge_i32` | `v_cmp_nlt_f32` | `s_cmp_ge_u32`, `s_cselect_b32` | `s_cmp_ge_i32`, `s_cselect_b32` |

`>` and `>=` are `<` and `<=` with the operands exchanged. `~` of a
compare is its exact complement: for f32 the unordered compare
(`~(a < c)` is `v_cmp_nlt_f32`, true when either operand is a NaN). A
compare written into a mask is a lane mask, one bit per lane
([3.7](#37-masks-and-select)); a scalar compare sets SCC, which
`s_cselect_b32` turns into a mask of every lane or none.

Every operator takes a constant on either side. A short VALU instruction
reads an SGPR or a constant in its first source only: the lowering puts it
there, and takes the reversed form (`v_subrev_nc_u32`, `v_lshlrev_b32`)
where that changes the operand order. A VALU instruction reads two SGPRs
or literals at most (gfx942, gfx950: one, and a literal in short
instructions only): what it cannot read is moved into a register first.

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
k = S.u32(name="k", at=1)
d0 = V.u32(w - k, name="d0")
d1 = V.u32(62 - w, name="d1")
d2 = V.u32(5 << u, name="d2")
d3 = V.u32(select(u > 3, u, 100), name="d3")
```

```asm
	v_subrev_nc_u32 v0, s1, v4                                   // d0 = w - k
	v_sub_nc_u32 v0, 62, v4                                      // d1 = 62 - w
	v_lshlrev_b32 v0, v3, 5                                      // d2 = 5 << u
	v_cmp_lt_u32 vcc_lo, 3, v3                                   // d3 = select(u > 3, u, 100)
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_cndmask_b32 v0, 100, v3, vcc_lo
```

A shift by a value takes the low 5 bits of the amount, as the
instruction does. Python's `bool` operators do not apply to trees: `a <
b < c`, `not c` and `if c:` raise, because a tree is no Python bool.

```python
a, c = V.u32(name="a", at=1), V.u32(name="c", at=2)
if a < c:
    pass
```

```error
error[not-a-bool]: `a < c` is known when the kernel runs, not when Python builds it
 --> kernel.py:2:4
  |
2 | if a < c:
  |    ^^^^^
  |
  = help: to branch on it: with b.when(c)
  = help: to choose a value by it: select(c, x, y)
  = help: to join compares: (a < b) & (b < c)
```

## 3.3 Rewrites

The Builder lowers a few patterns to one instruction, and drops identities:

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
k = S.u32(name="k", at=1)
la = V.u32(w + u * 8, name="la")
lo = V.u32(u | (w << 4), name="lo")
bf = V.u32((w >> 9) & 0x3F, name="bf")
m = V.u32(u * 64, name="m")
same = V.u32(u + 0, name="same")
sk = S.u32(k * 4 + k, name="sk")
```

```asm
	v_lshl_add_u32 v0, v3, 3, v4                                 // la = w + (u * 8)
	v_lshl_or_b32 v0, v4, 4, v3                                  // lo = u | (w << 4)
	v_bfe_u32 v0, v4, 9, 6                                       // bf = (w >> 9) & 63
	v_lshlrev_b32 v0, 6, v3                                      // m = u * 64
	v_mov_b32 v0, v3                                             // same = u + 0
	s_lshl2_add_u32 s0, s1, s1                                   // sk = (k * 4) + k
```

These are the rewrites, all exact: `x * 2^k` is a shift; `a + b * 2^k`
and `a + (b << k)` are `v_lshl_add_u32` (SALU: `s_lshl1_add_u32` ..
`s_lshl4_add_u32` for k of 1 to 4); `a | (b << k)` is `v_lshl_or_b32`;
`(x >> s) & (2^w - 1)` is a bit-field extract (`v_bfe_u32`, `s_bfe_u32`);
constants of `(x - c1) + c2` fold; `x + 0`,
`x - 0`, `x * 1`, `x | 0`, `x ^ 0`, `x & ~0`, `x << 0`, `x >> 0` are `x`.
Nothing else is rewritten: in particular, `a * b + c` of floats is a
multiply then an add, never a fused `v_fma_f32` (`fma(a, b, c)` is
written).

## 3.4 Integer multiply and divide

`a * b` keeps the low 32 bits (`v_mul_lo_u32`). `mulhi(a, b)` is the
high 32 bits of the u32 product, `mul_wide(a, b)` the whole 64-bit
product as a u64, `mul24(a, b)` and `mad24(a, b, c)` the product of the
low 24 bits (`v_mul_u32_u24`, `v_mad_u32_u24`; on the SALU a full
`s_mul_i32`). A 24-bit operand that may pass 24 bits is refused at
compile time ([7.5](#75-ranges)).

`x // d` and `x % d` take a u32 `x` and a positive constant, or a divisor
argument ([6.2](#62-argument-kinds)). A power of two is a shift or a
mask; another constant is a multiply by its magic number, `magic(d)`,
the triple `(m, s, short)` of the multiplier, the shift and whether the
short sequence is exact:

```python
u = V.u32(name="u", at=3)
q5 = V.u32(u // 5, name="q5")
r12 = V.u32(u % 12, name="r12")
```

```asm
	v_mul_hi_u32 v0, 3435973837, v3                              // q5 = u // 5
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_lshrrev_b32 v0, 2, v0
	v_mul_hi_u32 v0, 2863311531, v3                              // r12 = u % 12
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_lshrrev_b32 v0, 3, v0
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_mul_lo_u32 v0, 12, v0
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_sub_nc_u32 v0, v3, v0
```

```python
print(magic(5), magic(7), magic(12))
```

```text
(3435973837, 2, True) (613566757, 3, False) (2863311531, 3, True)
```

A divisor argument carries its multiplier and shift, computed at bind
([6.2](#62-argument-kinds)): the division is the long sequence, of
registers. Division of an i32, or by zero, is refused:

```python
u = V.u32(name="u", at=3)
V.u32(u % 0)
```

```error
error[bad-division]: `u % 0`: a u32 is divided, by a positive constant or an argument that is a divisor
 --> kernel.py:2:7
  |
2 | V.u32(u % 0)
  |       ^^^^^
  |
  = help: declare the argument u32.within(1, hi).divisor()
```

## 3.5 Floats

f32 arithmetic is IEEE single with round to nearest even, denormals kept,
on the VALU only: an f32 tree with scalar leaves still computes into a
VGPR value. `fma(a, b, c)` is `v_fma_f32` (one rounding); `sqrt`, `rcp`,
`rsq`, `exp2`, `log2` are the hardware's transcendentals (`v_sqrt_f32`,
`v_rcp_f32`, `v_rsq_f32`, `v_exp_f32`, `v_log_f32`), with the ISA's
precision, not correctly rounded; `min`, `max`, `min3`, `max3`, `med3`
are the `_num_` forms, which return the number when one operand is a NaN.

```python
fa, fb, fc = V.f32(name="fa", at=5), V.f32(name="fb", at=6), V.f32(name="fc", at=7)
unf = V.f32(fc + fa * fb, name="unf")
fused = V.f32(fma(fc, fb, -1.0), name="fused")
mods = V.f32(abs(fb) * -fc, name="mods")
t = V.f32(rcp(sqrt(fa)), name="t")
```

```asm
	v_mul_f32 v0, v5, v6                                         // unf = fc + (fa * fb)
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_f32 v0, v7, v0
	v_fma_f32 v0, v7, v6, -1.0                                   // fused = fma(fc, fb, -1.0)
	v_mul_f32 v0, |v6|, -v7                                      // mods = abs(fb) * -fc
	v_sqrt_f32 v0, v5                                            // t = rcp(sqrt(fa))
	s_delay_alu 5                                                // instid0(TRANS32_DEP_1)
	v_rcp_f32 v0, v0
```

`-x` and `abs(x)` are source modifiers on an operand of a float
instruction, and a sign-bit `v_xor_b32` / `v_and_b32` alone. A float
constant is an inline constant where the ISA has one (0.5, 1.0, 2.0,
4.0 and their negatives, 0.0), else a 32-bit literal; `-0.0` is the
literal `0x80000000`. An instruction takes one literal: a second is
moved into a register first.

## 3.6 Conversions and storage formats

| Function | Converts |
|---|---|
| `cvt_f32(x)` | a u32 or i32 to f32 (`v_cvt_f32_u32`, `v_cvt_f32_i32`) |
| `cvt_u32(x)`, `cvt_i32(x)` | an f32 to u32 or i32, rounding toward zero, saturating (`v_cvt_u32_f32`, `v_cvt_i32_f32`) |
| `unpack(w, fmt, at=0)` | element `at` of the dword `w` in a storage format to f32: `"f16"` (`at` 0 or 1), `"e4m3fn"`, `"e5m2"` (`at` 0) |
| `unpack2(w, fmt, at=0)` | two fp8 elements of `w` to an f32x2 (`v_cvt_pk_f32_fp8`, `v_cvt_pk_f32_bf8`) |
| `pack2(a, b, fmt, into=w, at=0)` | two f32 to two fp8 elements, word `at` of `w`, its other bits kept: written into `w` itself |
| `bf16_lo(w)`, `bf16_hi(w)` | the low or high bf16 of a dword to f32 (a shift or a mask: exact) |
| `pk_bf16(a, b)`, `bf16(x)` | two f32 to a bf16 pair, and an f32 rounded through bf16: gfx1201 has no `v_cvt_pk_bf16_f32`, so these are refused |

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
h1 = V.f32(unpack(u, "f16", at=1), name="h1")
pq = V.f32x2(unpack2(w, "e4m3fn"), name="pq")
out = V.u32(7, name="out")
out[...] = pack2(pq.hi, pq.lo, "e5m2", into=out)
hi = V.f32(bf16_hi(u), name="hi")
```

```asm
	v_lshrrev_b32 v0, 16, v3                                     // h1 = unpack_f16(u >> 16)
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_cvt_f32_f16 v0, v0
	v_cvt_pk_f32_fp8 v[0:1], v4                                  // pq = unpack2_e4m3fn(w)
	v_mov_b32 v2, 7                                              // out = 7
	s_delay_alu 2                                                // instid0(VALU_DEP_2)
	v_cvt_pk_bf8_f32 v2, v1, v0                                  // out = pack2(pq.hi, pq.lo, out, v.cvt.pk.bf8.f32, 0)
	v_and_b32 v0, 4294901760, v3                                 // hi = f32(u & 0xffff0000)
```

## 3.7 Masks and select

A compare is a condition. Written into `S.mask(...)` it is a lane mask
(each active lane's bit is its compare); combined with `&`, `|`, `^`
and `~`, conditions and masks make masks, `~m` being the active lanes
not in `m`:

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
k = S.u32(name="k", at=2)
ma = S.mask(u >= k, name="ma")
mb = S.mask((w == 0) | ma, name="mb")
mc = S.mask(~mb, name="mc")
```

```asm
	v_cmp_le_u32 s0, s2, v3                                      // ma = u >= k
	v_cmp_eq_u32 s1, 0, v4                                       // mb = (w == 0) | ma
	s_or_b32 s0, s1, s0
	s_and_not1_b32 s0, exec_lo, s0                               // mc = ~mb
```

`select(c, a, b)` is `a` in each lane where the condition or mask `c`
holds and `b` elsewhere; of scalar operands and a scalar compare it is
`s_cselect_b32` (`_b64` for a u64). `popcount(m)` counts a mask's lanes,
`first(m)` is the lowest lane in it (`s_ctz_i32_b32`), `rank(m, base=0)`
is, in each lane, `base` plus the lanes of `m` below it (`v_mbcnt_lo`).
`popcount(x)` of a u32 counts its bits. `u32(m)`, and `u64(m)` where a
wave has 64 lanes, reads a mask as a number, a bit a lane:

```python
m = S.mask(name="m", at=4)
r = V.u32(popcount(m) + rank(m), name="r")
f = S.u32(first(m), name="f")
low = S.u32(u32(m) & 0xFF, name="low")
```

```asm
	s_bcnt1_i32_b32 s0, s4                                       // r = popcount(m) + rank(m, 0)
	v_mbcnt_lo_u32_b32 v0, s4, 0
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_nc_u32 v0, s0, v0
	s_ctz_i32_b32 s0, s4                                         // f = first(m)
	s_and_b32 s0, s4, 255                                        // low = u32(m) & 255
```

`any(c)` and `all(c)` of a lane condition are wave-uniform conditions,
for branches ([4.1](#41-branches)). The DSL's `min`, `max`, `any` and
`all` are Python's own when no argument is an expression.

## 3.8 Lane operations

| Function | Is |
|---|---|
| `first_lane(x)` | `x` in the lowest active lane, a scalar (`v_readfirstlane_b32`) |
| `lane_read(x, k)` | `x` in lane `k` (a scalar or a constant), a scalar (`v_readlane_b32`) |
| `lane_write(x, k, s)` | `x` with lane `k` set to the scalar `s` (`v_writelane_b32`), written into `x` itself |
| `shuffle(x, j)` | in each lane, `x` of lane `j` (`ds_bpermute_b32`; the Builder waits for it) |
| `across(x, op, lanes)` | `op` (`"add"`, `"min"`, `"max"`) over each aligned group of `lanes` lanes (2 .. 32), in every lane of the group |
| `scan(x, op, lanes)` | the inclusive prefix `op` over each group of `lanes` lanes (16 or 32) |

```python
fa = V.f32(name="fa", at=5)
ra = V.f32(across(fa, "add", 8), name="ra")
k = S.u32(name="k", at=1)
r = S.f32(lane_read(fa, k), name="r")
```

```asm
	v_add_f32_dpp v0, v5, v5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf // ra = across(fa, add, 8)
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_f32_dpp v0, v0, v0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_f32_dpp v0, v0, v0 row_half_mirror row_mask:0xf bank_mask:0xf
	v_readlane_b32 s0, v5, s1                                    // r = lane_read(fa, k)
```

64 lanes are refused on a 32-lane wave.

## 3.9 64-bit arithmetic

A u64 or ptr takes `+` and `-` of another u64, a u32 (zero-extended), an
i32 (sign-extended) or a constant in -2^63 .. 2^64 - 1, as an add and a
carry add; it compares with the six compares on the VALU, with `==` and
`!=` on the SALU. Anything else is done on its halves.

```python
base = S.ptr(name="base", at=4)
w = V.u32(name="w", at=3)
i = V.i32(name="i", at=8)
a = V.u64(base + w, name="a")
c = S.u64(base - 40, name="c")
d = V.u64(a + i, name="d")
```

```asm
	v_add_co_u32 v0, vcc_lo, s4, v3                              // a = base + w
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_co_ci_u32 v1, vcc_lo, s5, 0, vcc_lo
	s_sub_co_u32 s0, s4, 40                                      // c = base - 40
	s_sub_co_ci_u32 s1, s5, 0
	v_ashrrev_i32 v2, 31, v8                                     // d = a + i
	s_delay_alu 3                                                // instid0(VALU_DEP_3)
	v_add_co_u32 v0, vcc_lo, v0, v8
	s_wait_alu depctr_va_vcc(0)                                  // hazard
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_co_ci_u32 v1, vcc_lo, v1, v2, vcc_lo
```

`pair(a, b)` makes an f32x2 of two f32 trees; `-p` negates both halves.
gfx1201 has no packed f32 arithmetic: `+`, `-`, `*` and `fma` of f32x2
are refused.

## 3.10 Any instruction as a node

`op(name, *args, ty=None, **fields)` is an instruction as a tree node,
its first operand the destination the statement gives it. Its result's
type is the mnemonic's (`v_add3_u32`: u32), or `ty=` for a dotted name or
a mnemonic without one.

```python
u, w = V.u32(name="u", at=3), V.u32(name="w", at=4)
k = S.u32(name="k", at=1)
o1 = V.u32(op("v_add3_u32", w, k, u) << 3, name="o1")
o2 = V.u32(op("v.mul.lo.u32", w, 6, ty=u32), name="o2")
```

```asm
	v_add3_u32 v0, v4, s1, v3                                    // o1 = v_add3_u32(w, k, u) << 3
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_lshlrev_b32 v0, 3, v0
	v_mul_lo_u32 v0, v4, 6                                       // o2 = v.mul.lo.u32(w, 6)
```

# 4. Control flow

Control flow is written with context managers and Python `for` loops
over the Builder's constructs. A branch condition must be wave-uniform:
the whole wave takes one side. A condition that varies by lane is a lane
region instead, which runs its block in every wave with EXEC narrowed.

## 4.1 Branches

`with b.when(c):` runs its block when `c` holds, `b.unless(c)` when it
does not; `b.elif_(c)` and `b.otherwise()` continue the chain right
after an arm. A condition is a scalar compare, `&` and `|` of scalar
compares (branching on each in turn, short-circuit), `any(c)` or
`all(c)` of a lane condition, or an `s_cmp*` / `s_bitcmp*` instruction.

```python
sel = S.u32(name="sel", at=3)
out = S.u32(name="out")
with b.when(sel < 2):
    out[...] = 100
with b.elif_((sel == 5) | (sel > 9)):
    out[...] = 200
with b.otherwise():
    out[...] = sel + 7
out += sel
```

```asm
	s_cmp_lt_u32 s3, 2                                           // sel < 2
	s_cbranch_scc0 .Lif_1
	s_mov_b32 s0, 100                                            // out = 100
	s_branch .Lif_end_2
.Lif_1:
	s_cmp_eq_u32 s3, 5                                           // sel == 5
	s_cbranch_scc1 .Lover_4
	s_cmp_gt_u32 s3, 9                                           // sel > 9
	s_cbranch_scc0 .Lif_3
.Lover_4:
	s_mov_b32 s0, 200                                            // out = 200
	s_branch .Lif_end_2
.Lif_3:
	s_add_co_u32 s0, s3, 7                                       // out = sel + 7
.Lif_end_2:
	s_add_co_u32 s0, s0, s3                                      // out = out + sel
```

`name=` sets the labels' stem, `end=` the join label, `comment=` the
branch's comment. A comment, a label or an instruction between two arms
ends the chain. A lane condition is refused:

```python
col = V.u32(name="col", at=2)
with b.when(col >= 6):
    pass
```

```error
error[lane-condition]: `col >= 6` differs from lane to lane, and a branch takes the whole wave
 --> kernel.py:2:6
  |
2 | with b.when(col >= 6):
  |      ^^^^^^^^^^^^^^^^
  |
  = help: to run a block in the lanes where it holds: with b.lanes(c)
  = help: to branch on it: any(c) or all(c)
```

```python
col = V.u32(name="col", at=2)
r = S.u32(0, name="r")
with b.when(any(col >= 6)):
    r[...] = 1
r += 3
```

```asm
	s_mov_b32 s0, 0                                              // r = 0
	v_cmp_le_u32 vcc_lo, 6, v2                                   // any(col >= 6)
	s_cmp_lg_u32 vcc_lo, 0
	s_cbranch_scc0 .Lif_1
	s_mov_b32 s0, 1                                              // r = 1
.Lif_1:
	s_add_co_u32 s0, s0, 3                                       // r = r + 3
```

`b.exit_when(c, to="L_end")` branches to the label `to` when `c` holds;
`b.put_label(to)` places the label.

## 4.2 Loops

`for it in b.loop(...)` writes a loop; its body is the `for` block, run
once by Python (`k + 1` times with `peel=k`).

| Call | Loop |
|---|---|
| `b.loop(n)` | counted: `it.i` from `start=0` to `n - 1` (an SGPR, `i=` to give one); `n` an int or a scalar u32 |
| `b.loop(until=c)` | the body, then again while `c` is false |
| `b.loop()` | forever, left by `it.break_when(c)` |

```python
trips = S.u32(name="trips", at=5)
total = V.u32(3, name="total")
for it in b.loop(trips, name="row"):
    total += it.i * 3
```

```asm
	v_mov_b32 v0, 3                                              // total = 3
	s_mov_b32 s0, 0
	s_cmp_lt_u32 s0, s5                                          // row.i < trips
	s_cbranch_scc0 .Lrow_end_2
.Lrow_1:
	s_mul_i32 s1, s0, 3                                          // total = total + (row.i * 3)
	s_wait_alu depctr_sa_sdst(0)                                 // hazard
	v_add_nc_u32 v0, s1, v0
	s_add_co_u32 s0, s0, 1
	s_wait_alu depctr_sa_sdst(0)                                 // hazard
	s_cmp_lt_u32 s0, s5                                          // row.i < trips
	s_cbranch_scc1 .Lrow_1
.Lrow_end_2:
```

A loop with a count not known at compile time tests it before the first
trip; a constant count does not. `it.break_when(c, comment=None)` leaves
the loop when `c` holds, to its end label (`end=` names it). A Python
`break` is refused: the loop's back edge would never be emitted.

```python
lim = S.u32(name="lim", at=1)
v = S.u32(1, name="v")
for it in b.loop(until=v > 90):
    v += 11
    it.break_when(v >= lim)
```

```asm
	s_mov_b32 s0, 1                                              // v = 1
.Luntil_1:
	s_add_co_u32 s0, s0, 11                                      // v = v + 11
	s_cmp_ge_u32 s0, s1                                          // v >= lim
	s_cbranch_scc1 .Luntil_end_2
	s_cmp_gt_u32 s0, 90                                          // v > 90
	s_cbranch_scc0 .Luntil_1
.Luntil_end_2:
```

`peel=k` writes `k` trips out before the loop: the first trips of a
software-pipelined loop, whose waits differ from the steady state's, stay
apart from it. The loop needs a count, or to be one that breaks leave.
`conservative=True` lets the waits use, for the loop, the larger of its
entry's counts and its steady state's.

## 4.3 Exits and labels

`b.put_label(name)` places a label, `b.new_label(stem)` makes a fresh
name `.L<stem>_<k>`. A branch instruction emitted with `O.op` names its
label as a string. Labels are the only way control enters a point other
than its predecessor.

## 4.4 Lane regions

`with b.lanes(*conds, save=None, skip=False, comment=""):` runs its block
with EXEC narrowed to the lanes where every condition holds. A condition
is a compare, a mask, a constant mask, or a compare instruction into VCC
or SCC.

```python
col, val = V.u32(name="col", at=2), V.u32(name="val", at=3)
keep = S.mask(name="keep", at=6)
with b.lanes(col < 30, keep):
    val += 6
with b.lanes(val != 1):
    val += 4
```

```asm
	v_cmp_gt_u32 s0, 30, v2                                      // col < 30
	s_and_b32 exec_lo, s0, s6                                    // keep
	v_add_nc_u32 v3, 6, v3                                       // val = val + 6
	s_mov_b32 exec_lo, -1
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_cmp_ne_u32 vcc_lo, 1, v3                                   // val != 1
	s_mov_b32 exec_lo, vcc_lo
	s_delay_alu 2                                                // instid0(VALU_DEP_2)
	v_add_nc_u32 v3, 4, v3                                       // val = val + 4
```

A region outside any other is entered by writing EXEC and left by
setting every lane; it requires every lane on when it is entered (a
partial wave must use `save=`), which is checked. A nested region,
or one with `save=True` or `save=m` (a mask value), saves EXEC with
`s_and_saveexec_b32` and restores it at the end. `skip=True` branches
over the block when no lane is on.

```python
col, val = V.u32(name="col", at=2), V.u32(name="val", at=3)
with b.lanes(col >= 8):
    val -= 1
    with b.lanes(val == 0, skip=True):
        val[...] = col + 1
```

```asm
	v_cmp_le_u32 vcc_lo, 8, v2                                   // col >= 8
	s_mov_b32 exec_lo, vcc_lo
	v_subrev_nc_u32 v3, 1, v3                                    // val = val - 1
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_cmp_eq_u32 vcc_lo, 0, v3                                   // val == 0
	s_and_saveexec_b32 s0, vcc_lo
	s_cbranch_execz .Lno_lane_1
	v_add_nc_u32 v3, 1, v2                                       // val = col + 1
.Lno_lane_1:
```

Inside a region, `b.narrow(c)` narrows EXEC further, to the region's
end. An instruction that writes EXEC, or a branch out of the region, is
refused: the region owns EXEC.

```python
col = V.u32(name="col", at=2)
with b.lanes(col >= 4):
    b.emit(O.op("s_or_b32", O.EXEC, O.EXEC, 1))
```

```error
error[exec-write]: `s_or_b32` writes EXEC, which is the lane regions'
 --> kernel.py:3:5
  |
3 |     b.emit(O.op("s_or_b32", O.EXEC, O.EXEC, 1))
  |     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ turns lanes on or off behind them
  |
  = help: narrow the lanes with a region: with b.lanes(condition):
```

## 4.5 Wave blocks

`with b.waves(ws):` runs its block in the waves of the contiguous list
`ws` only, by a branch on the wave's index in its workgroup: `k.wave`
([6.3](#63-the-entry)), where the entry was given its `wgsize`.
`b.wave_index(reg, nwaves, by_wave=False)` names another SGPR that holds
it, and the number of waves. With `by_wave=True` the checks treat each
class of waves apart (each takes its own path through the wave blocks),
which the LDS race check needs to prove that waves running apart touch
their own bytes.

```python
k = b.entry(wgsize=256)
acc = V.u32(0, name="acc")
with b.waves([4, 5, 6, 7]):
    acc[...] = acc + 9
```

```asm
	v_mov_b32 v1, 0                                              // acc = 0
	v_readfirstlane_b32 s0, v0                                   // wave = first_lane(tid) >> 5
	s_lshr_b32 s0, s0, 5
	s_cmp_lt_u32 s0, 4
	s_cbranch_scc1 .Lwaves_1
	v_add_nc_u32 v1, 9, v1                                       // acc = acc + 9
.Lwaves_1:
```

# 5. Waits and hazards

A memory instruction issues and returns; its result lands later. gfx1201
counts what is in flight on four counters, `load` (vector-memory loads),
`store` (vector-memory stores), `ds` (LDS) and `km` (scalar memory), and
`s_wait_loadcnt n` (and `s_wait_storecnt`, `s_wait_dscnt`,
`s_wait_kmcnt`) waits until at most `n` of its kind are left. The author
says what must have landed; the Builder works out each count.

## 5.1 Waiting

`b.wait(*what, left=None, tags=(), comment="", abl=())`
asks, at that point, for what it names to have landed:

| Argument | Waits for |
|---|---|
| a value or view | every load that writes it |
| an LDS region | every LDS op on it ([9.1](#91-layouts)) |
| a counter or a group of them: `O.LOAD`, `O.STORE`, `O.DS`, `O.KM`, `O.VM`, `O.LGKM`, `O.SMEM`, or its name (`"load"`) | everything on those counters; `left=n`: all but `n` |
| `tags=[t, ...]` | the memory ops emitted with `tag=t` |
| a trailing string | nothing: it is the wait's comment |

```python
src = S.ptr(name="src", at=2)
idx = V.u32(name="idx", at=1)
lo, hi = V.f32(name="lo"), V.f32(name="hi")
b.global_load(hi, idx, src, offset=32)
b.global_load(lo, idx, src)
b.wait(hi, "hi landed")
hi[...] = hi + 0.5
b.wait(lo)
lo[...] = lo * hi
```

```asm
	global_load_b32 v0, v1, s[2:3] offset:32
	global_load_b32 v2, v1, s[2:3]
	s_wait_loadcnt 1                                             // hi landed
	v_add_f32 v0, 0.5, v0                                        // hi = hi + 0.5
	s_wait_loadcnt 0
	v_mul_f32 v2, v2, v0                                         // lo = lo * hi
```

Loads of one counter land in order, so the count is the number of later
loads that may still be in flight: `hi` has landed once one load is
left. The count is the largest that is enough on every path to the
wait, loops included: a load issued in a loop body and waited for at the
top of the next trip is counted over the back edge.

```python
src = S.ptr(name="src", at=2)
idx = V.u32(name="idx", at=1)
trips = S.u32(name="trips", at=5)
acc = V.f32(0.0, name="acc")
x = V.f32(name="x")
b.global_load(x, idx, src)
for it in b.loop(trips):
    b.wait(x, "this trip's x")
    acc += x
    b.global_load(x, idx, src, offset=4)
```

```asm
	v_mov_b32 v0, 0.0                                            // acc = 0.0
	global_load_b32 v2, v1, s[2:3]
	s_mov_b32 s0, 0
	s_cmp_lt_u32 s0, s5                                          // loop.i < trips
	s_cbranch_scc0 .Lloop_end_2
.Lloop_1:
	s_wait_loadcnt 0                                             // this trip's x
	v_add_f32 v0, v0, v2                                         // acc = acc + x
	global_load_b32 v2, v1, s[2:3] offset:4
	s_add_co_u32 s0, s0, 1
	s_cmp_lt_u32 s0, s5                                          // loop.i < trips
	s_cbranch_scc1 .Lloop_1
.Lloop_end_2:
```

A wait for a value no load writes is refused, as is one for a tag never
issued, and a wait with nothing to wait for:

```python
t = V.u32(5, name="t")
b.wait(t)
```

```error
error[idle-wait]: a wait for `t`, which no load writes
 --> kernel.py:2:1
  |
2 | b.wait(t)
  | ^^^^^^^^^
```

## 5.2 What the Builder waits for itself

Some waits are placed without being asked for:

- **Kernel arguments**, loaded by `k.load` ([6.4](#64-loading-arguments)),
  are waited for at their first read, and before a loop that has not read
  them yet.
- **`shuffle`**, and `across` where it needs one, waits for its
  `ds_bpermute_b32`.

## 5.3 What is refused

Every register an instruction reads or writes must have landed: the
waits step refuses an instruction that touches a register a load may
still be writing, on any path.

```python
src = S.ptr(name="src", at=2)
idx = V.u32(name="idx", at=1)
lo = V.f32(name="lo")
b.global_load(lo, idx, src)
lo[...] = lo * 2.0
```

```error
error[missing-wait]: `v_mul_f32` reads `lo` while its load is in flight
 --> kernel.py:5:1
  |
4 | b.global_load(lo, idx, src)
  | --------------------------- `lo` is loaded here
5 | lo[...] = lo * 2.0
  | ^^^^^^^ read here
  |
  = help: wait before it: b.wait(lo)
```

On gfx942 and gfx950 the same goes for bytes of the LDS. A load from
memory into the LDS is counted on `vm` and a DS op on `lgkm`, and the
hardware orders no two operations on different counters, not even of one
wave. So the wave has to wait between the two if both may touch the same
bytes ([9.4](#94-what-is-proved-about-lds)):

```python
from thin import codegen, targeting


def staged(b, k):
    x, y = k.load()
    R = b.lds().region("R", (64,), "u32")
    i, a = b.v.u32(k.tid * 4, name="i"), b.v.u32(name="a")
    b.global_load(R, i, x)
    b.ds_read(a, R.at(63 - k.tid))
    b.wait(a)
    b.global_store(i, a, y)


with targeting("gfx942"):
    codegen.build("staged", Args(x=ptr, y=ptr), staged, wgsize=64)
```

```error
error[missing-wait]: `ds_read_b32` reads `R` while this wave may still be writing it
 --> kernel.py:9:5
  |
8 |     b.global_load(R, i, x)
  |     ---------------------- writes `R`
9 |     b.ds_read(a, R.at(63 - k.tid))
  |     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ reads `R + (63 - tid) * 4`
  |
  = note: bytes 0 to 256 of `R`: one is counted on `vm`, the other on `lgkm`, and only a wait orders them
  = help: wait before it: b.wait(R)
```

This is a check, not a repair: the wait is the author's, where the
author wants it, because where a wait goes decides what overlaps.

## 5.4 Hazards

The hazard pass inserts what gfx1201 needs between dependent
instructions that its hardware does not interlock, after placement (the
registers decide what depends on what):

| Instruction | Placed |
|---|---|
| `s_delay_alu instid0(...)` | before a VALU instruction that reads the result of a recent VALU (`VALU_DEP_n`, the producer `n` instructions back) or transcendental (`TRANS32_DEP_n`) instruction: a delay hint, which the hardware needs for correct timing only |
| `s_wait_alu depctr_*(0)` | before an instruction that reads an SGPR, VCC or SCC a recent SALU or VALU instruction wrote (`depctr_sa_sdst`, `depctr_va_vcc`, `depctr_va_sdst`, ...) |
| `v_nop`, `s_nop n` | between a WMMA and an instruction that reads its result as a matrix operand, and the ISA's other wait-state rules |

```python
fa = V.f32(name="fa", at=5)
t = V.f32(rcp(fa) + 1.0, name="t")
p = V.u64(name="p", at=2)
w = V.u32(name="w", at=4)
a = V.u64(p + w, name="a")
c = V.u64(a + w, name="c")
```

```asm
	v_rcp_f32 v0, v5                                             // t = rcp(fa) + 1.0
	s_delay_alu 5                                                // instid0(TRANS32_DEP_1)
	v_add_f32 v0, 1.0, v0
	v_add_co_u32 v0, vcc_lo, v2, v4                              // a = p + w
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_co_ci_u32 v1, vcc_lo, 0, v3, vcc_lo
	s_delay_alu 2                                                // instid0(VALU_DEP_2)
	v_add_co_u32 v0, vcc_lo, v0, v4                              // c = a + w
	s_wait_alu depctr_va_vcc(0)                                  // hazard
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_add_co_ci_u32 v1, vcc_lo, 0, v1, vcc_lo
```

The Builder never moves an instruction to hide a hazard: the author's
order is kept, and the pass only pads it.

# 6. Entry and arguments

A kernel's inputs are its argument block in memory, which the hardware
points to, and the registers it fills at entry: the block's address, the
workgroup ids and each lane's id in its workgroup.

## 6.1 The argument block

`Args(at=None, **kinds)` lays out the block in keyword order, each
argument aligned to its size (at most 8); `at={name: offset}` places
arguments at byte offsets of the author's.

```python
a = Args(x=ptr, n=u32, scale=f32, y=ptr)
print(a.size, a.names(), a["y"]["offset"], a["scale"]["offset"])
```

```text
24 ['x', 'n', 'scale', 'y'] 16 12
```

`a.size` is the block's end, `a.names()` every name in order,
`a.own()` the names a library did not add, `a[name]` an argument's
record (`offset`, `bytes`, `kind`, `lo`, `hi`, `divisor`, `multiple`,
`owned`, `library`, `mem`, `ranks`).

## 6.2 Argument kinds

| Kind | The argument |
|---|---|
| `ptr` | a buffer: bind gives an array or tensor, the kernel gets its address |
| `ptr(lambda n: n * 4)` | the same, of so many bytes at least: `bind` refuses a smaller one. A parameter is a number the kernel is given, by its name |
| `u32`, `i32`, `u64`, `f32` | a number |
| `T.within(lo, hi)` | a number in `lo .. hi`: `bind` refuses others, and the range checks rely on it ([7.5](#75-ranges)) |
| `k.multiple_of(m)` | of a ranged kind: a multiple of `m` |
| `u32.within(lo, hi).divisor()` | a u32 the kernel divides by: 3 dwords (of 16 bytes), the divisor, its magic multiplier (`.mul`) and shift (`.shr`), computed by `bind` |
| `scratch` | memory of the kernel's own, of a size given at bind, any bytes at entry |
| `kept` | own memory, zero at first, which every launch must leave as it found it (checked) |
| `carried` | own memory, zero at first, kept from one launch to the next |
| `gens` | carried generation words, starting at 2^32 - 3 |
| `kept.uncached`, `carried.uncached`, `gens.uncached` | the same, every access bypassing the L2 |
| `mapped(w)` | a group's carried memory, one buffer per rank of `w` (2 .. 8): the kernel gets every rank's address |
| `peers(w)` | every rank's copy of a group-shared tensor |
| `lib_arg(kind, library)` | an argument a library adds and loads itself |

A kind is a `Kind`; `T.kind` is a type as one. Own memory is given at
bind as its size in bytes. It belongs to the `Kernel`, one set for each
device, grid and sizes, and lives as long as it.

## 6.3 The entry

`b.entry(args=None, *, wg=1, preload=0, wgsize=None)` makes the
kernel's entry, once, and returns the `Entry` `k`:

| Member | Is |
|---|---|
| `k.karg` | the block's address, `s[0:1]` at entry |
| `k.tid` | the lane's id in its workgroup, v0 at entry |
| `k.wgid`, `k.wgid_y` | the workgroup ids x and y (`wg=2`), read from `ttmp9` and `ttmp7` into SGPRs of their own |
| `k.lane` | the lane's index in its wave, `tid & 31` (`tid` itself when `wgsize` is 32) |
| `k.wave` | the wave's index in its workgroup, `first_lane(tid) >> 5`, a scalar (0 when `wgsize` is 32) |
| `k.wgsize`, `k.wg`, `k.preload` | as given; `preload` dwords of arguments the hardware would load into SGPRs (gfx1201: none) |

```python
k = b.entry(Args(x=ptr, n=u32), wgsize=256)
x, n = k.load()
i = V.u32(k.wgid * 256 + k.tid, name="i")
w = V.u32(k.lane + k.wave, name="w")
```

```asm
	s_mov_b32 s4, ttmp9                                          // wgid
	s_load_b64 s[2:3], s[0:1], 0                                 // x
	s_load_b32 s5, s[0:1], 8                                     // n
	v_lshl_add_u32 v1, s4, 8, v0                                 // i = (wgid * 256) + tid
	v_and_b32 v1, 31, v0                                         // lane = tid & 31
	v_readfirstlane_b32 s0, v0                                   // wave = first_lane(tid) >> 5
	s_lshr_b32 s0, s0, 5
	s_delay_alu 2                                                // instid0(VALU_DEP_2)
	v_add_nc_u32 v0, s0, v1                                      // w = lane + wave
```

## 6.4 Loading arguments

`k.load(*names, comment="")` loads the named arguments (every argument,
none named) into SGPR values of their kinds, and returns them in order: a
ptr as a ptr, a divisor as its three dwords. Arguments next to one
another load with one `s_load` of the widest form that covers them; the
wait is placed at their first read ([5.2](#52-what-the-builder-waits-for-itself)).

```python
k = b.entry(Args(cols=u32, src=ptr, ld=u32, rows=u32))
ld, rows = k.load("ld", "rows")
span = S.u32(ld * 3 - rows, name="span")
```

```asm
	s_load_b64 s[2:3], s[0:1], 16                                // ld, rows
	s_wait_kmcnt 0                                               // ld, rows
	s_mul_i32 s0, s2, 3                                          // span = (ld * 3) - rows
	s_sub_co_u32 s0, s0, s3
```

`k.load_rank(name, d)` loads rank `d`'s address of a `mapped` or `peers`
argument. A name not in the block is refused:

```python
k = b.entry(Args(src=ptr, n=u32))
k.load("n", "cnt")
```

```error
error[no-argument]: the kernel has no argument 'cnt'
 --> kernel.py:2:1
  |
2 | k.load("n", "cnt")
  | ^^^^^^^^^^^^^^^^^^
  |
  = note: its arguments: src, n
```

## 6.5 Grids

A launch runs a grid of workgroups of `wgsize` lanes, in waves of 32.
`max_grid`, given when the kernel is compiled ([11](#11-compiling)), is the
largest grid it may be launched with, which bounds `k.wgid` for the range
checks.

# 7. Checks

Some refusals come as the Builder runs: the expressions' ([3](#3-expressions)),
control flow's ([4](#4-control-flow)), the layout's ([9.1](#91-layouts)). The
others come from the compiler, which refuses a kernel with everything the
step that failed has found. All are `ValueError`s: `FormError` (an
instruction, a value or a declaration the target has no form for) and
`ScheduleError` are kinds of `Diag`; `ExprError`, `FlowError`, `MemError`,
`AssignError` and `RangeError` are kinds of `ScheduleError`. A `Diag` holds
its `findings`, each a `code` (`mixed-types`), a `message`, `labels` (places
in the author's code), `notes` and `help`; as text it is what the examples
show.

A refusal inside a helper function shows the calls that led to it:

```python
def double(x):
    return S.u32(x * 2, name="d")


v = V.u32(name="v", at=1)
d = double(v)
```

```error
error[lanes-into-scalar]: `v * 2` has a value in every lane, and `d` is one scalar
 --> kernel.py:2:12
  |
2 |     return S.u32(x * 2, name="d")
  |            ^^^^^^^^^^^^^^^^^^^^^^
...
6 | d = double(v)
  |     --------- in this call
  |
  = help: say which lane's: first_lane(x) or lane_read(x, k), of a VGPR value
```

## 7.1 Dead writes

A write whose value is overwritten on every path before any read is
refused: it does nothing, and is usually a mistake.

```python
w = V.u32(name="w", at=4)
b.emit(O.op("v_mov_b32", w, 1))
b.emit(O.op("v_mov_b32", w, 2))
```

```error
error[dead-write]: `w` is written again before anything reads it
 --> kernel.py:2:1
  |
2 | b.emit(O.op("v_mov_b32", w, 1))
  | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ this write is lost
3 | b.emit(O.op("v_mov_b32", w, 2))
  | ------------------------------- written again here
  |
  = help: drop the write
  = help: or say why it stays: b.discard(w, why)
```

`b.discard(reg, why)` says a register's contents are not read (a write
kept on purpose). The check is off under ablation
([10.3](#103-ablation)).

## 7.2 SCC

An instruction that reads SCC (`s_cselect_*`, `s_cbranch_scc*`,
`s_add_co_ci_u32`) must read the SCC of the instruction meant for it: a
select or branch reads a compare's, a carry add an add's or a sub's.
SALU arithmetic writes SCC too, so an instruction between the two
breaks the pair:

```python
sel = S.u32(name="sel", at=1)
b.emit(O.op("s_cmp_eq_u32", sel, 2))
x = S.u32(sel + 1, name="x")
r = S.u32(name="r")
b.emit(O.op("s_cselect_b32", r, 1, x))
```

```error
error[wrong-scc]: `s_cselect_b32` reads the SCC of `s_add_co_u32`, not of a compare
 --> kernel.py:5:1
  |
3 | x = S.u32(sel + 1, name="x")
  |     ------------------------ writes SCC over
4 | r = S.u32(name="r")
5 | b.emit(O.op("s_cselect_b32", r, 1, x))
  | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ needs its condition or carry
  |
  = help: move it before the compare, or `s_cselect_b32` to right after that
```

## 7.3 Lane regions

Only the lane regions write EXEC ([4.4](#44-lane-regions)). A region without
a save register sets every lane on at its end, so it stands in no other:

```python
col = V.u32(name="col", at=2)
b.emit(O.op("s_mov_b32", O.EXEC, 0xFF))
with b.lanes(col < 9):
    col += 1
```

```error
error[exec-write]: `s_mov_b32` writes EXEC, which is the lane regions'
 --> kernel.py:2:1
  |
2 | b.emit(O.op("s_mov_b32", O.EXEC, 0xFF))
  | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ turns lanes on or off behind them
  |
  = help: narrow the lanes with a region: with b.lanes(condition):
```

## 7.4 Paths

A value written on some paths only, then read, would read on the others
whatever its registers hold. That is refused:

```python
sel = S.u32(name="sel", at=1)
t = S.u32(sel * 3, name="t")
r = S.u32(name="r")
with b.when(sel == 2):
    r[...] = t + 1
out = S.u32(r + t, name="out")
```

```error
error[unwritten]: `s_add_co_u32` reads `r`, which may hold nothing yet
 --> kernel.py:6:7
  |
5 |     r[...] = t + 1
  |     ------ `r` is first written here
6 | out = S.u32(r + t, name="out")
  |       ^^^^^^^^^^^^^^^^^^^^^^^^ a path from the entry comes here without the write
  |
  = help: write it on every path, a default before the branch
```

## 7.5 Ranges

With a `max_grid` ([6.5](#65-grids)), compilation bounds every value
from the arguments' ranges, the grid and the workgroup size, and refuses
a memory address whose 32-bit offset may wrap, an LDS address outside
its region, and a 24-bit multiply operand that may pass 24 bits. A loop's
counter is below what the loop compares it with. What
nothing bounds, such as a loaded index, is not refused: the kernel's
summary names the first ten such lines, and the claims it rests on.

```python
k = b.entry(Args(out=ptr), wgsize=64)
(out,) = k.load()
i = V.u32(k.wgid * 64 + k.tid, name="i")
o = V.u32(i * 4, name="o")
b.global_store(o, i, out)
compile_kernel(b, "k", max_grid=(1 << 26,))
```

```error
error[address-wrap]: the address of `global_store_b32` may pass 32 bits
 --> kernel.py:5:1
  |
4 | o = V.u32(i * 4, name="o")
  |     ---------------------- `o` may come to 17179869180 here
5 | b.global_store(o, i, out)
  | ^^^^^^^^^^^^^^^^^^^^^^^^^ `o` is its offset
  |
  = help: bound what it comes from: a smaller max_grid, or a range of an argument
  = help: or keep it in bounds: min(i, ..)
  = help: or claim it: b.assume(i, hi=.., why=..)
```

`b.assume(x, lo=0, hi=, why=)` claims a range the check cannot derive.

## 7.6 LDS

The LDS proof ([9.4](#94-what-is-proved-about-lds)) refuses accesses of
two waves to the same bytes, a write among them, with no barrier
between, a wave's own load into the LDS and DS op on the same bytes with no
wait between, a barrier that some waves may not come to, a read of a region
whose bytes hold another's, and an LDS op still in flight at a barrier
though another wave touches its bytes after it:

```python
k = b.entry(Args(), wgsize=64)
L = b.lds()
T = L.region("T", (64,), "u32")
x = V.u32(k.tid * 3, name="x")
b.ds_write(T.at(k.tid), x)
b.barrier()
y = V.u32(name="y")
b.ds_read(y, T.at(63 - k.tid))
b.wait(y)
```

```error
error[early-barrier]: `T + tid * 4` may be in flight at this barrier
 --> kernel.py:6:1
  |
5 | b.ds_write(T.at(k.tid), x)
  | -------------------------- issued here
6 | b.barrier()
  | ^^^^^^^^^^^ lets the other waves go on
7 | y = V.u32(name="y")
8 | b.ds_read(y, T.at(63 - k.tid))
  | ------------------------------ another wave may touch its bytes first, by `T + (63 - tid) * 4`
  |
  = help: wait before the barrier: b.wait(T)
```

## 7.7 Placement

Placement refuses a value read before any write ([1.4](#14-placement)),
pins that overlap while live, and a kernel whose registers do not fit:
the file's size, or the budget that the workgroup size sets (a
workgroup's waves share the four SIMDs of one WGP, each with 1536 VGPRs a
lane: a workgroup of 1024 lanes puts 8 waves on each SIMD, at 192 VGPRs a
wave at most).

## 7.8 Forms

Every instruction must have an encoding with its operands and fields
([2.5](#25-what-an-instruction-is-refused-for)), and a branch must reach its
label.

# 8. A whole kernel

Vector add: `z[i] = x[i] + y[i]` for `i < n`, 256 lanes a workgroup.

```python
k = b.entry(Args(x=ptr, y=ptr, z=ptr, n=u32), wgsize=256)
x, y, z, n = k.load()
i = V.u32(k.wgid * 256 + k.tid, name="i")
with b.lanes(i < n):
    off = V.u32(i * 4, name="off")
    a, c = V.f32(name="a"), V.f32(name="c")
    b.global_load(a, off, x)
    b.global_load(c, off, y)
    b.wait(a, c, "x, y landed")
    a += c
    b.global_store(off, a, z)
```

```asm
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
	s_wait_loadcnt 0                                             // x, y landed
	v_add_f32 v1, v1, v2                                         // a = a + c
	global_store_b32 v0, v1, s[2:3]
```

Line by line:

1. `b.entry(Args(...), wgsize=256)` declares the block (three pointers at
   bytes 0, 8 and 16, `n` at 24) and the entry registers: the block's
   address in `s[0:1]`, the lane's id `tid` in v0, the workgroup id in
   `ttmp9`. Reading `k.wgid` moves it into an SGPR of its own
   (`s_mov_b32 s2, ttmp9`).
2. `k.load()` loads the four arguments: `x` and `y` with one
   `s_load_b128`, `z` and `n` with one load each. The wait for them
   (`s_wait_kmcnt 0`) is placed before their first read, the compare: the
   index is computed while they load.
3. `i = V.u32(k.wgid * 256 + k.tid)` is one `v_lshl_add_u32`: `* 256` is a
   shift by 8, fused with the add ([3.3](#33-rewrites)); `wgid` is an
   SGPR, read by the VALU as an operand.
4. `with b.lanes(i < n):` compares into VCC and sets EXEC to it: the lanes
   past `n` sit out the block. Nothing follows the block, so the
   `s_mov_b32 exec_lo, -1` that would set every lane on again is left out.
5. `off = V.u32(i * 4)` is the byte offset, a shift. It takes v0: `tid` is
   no longer live.
6. The two loads issue back to back; `b.wait(a, c)` places one
   `s_wait_loadcnt 0`, since `c` is the last load issued.
7. `a += c` adds in place: the sum takes `a`'s register.
8. `global_store` writes the sum. No wait follows: a wave's stores
   complete after it ends.

Chapter 11 compiles the same kernel into a code object.

# 9. Memory

## 9.1 Layouts

LDS, the workgroup's shared memory (64 KiB a workgroup on gfx1201), is
declared as a layout of named regions; an LDS access names its region,
and the compiler proves things of every access by it.

`L = b.lds(budget=None)` makes the kernel's `Layout`, once, and
`L.region` a `Region` of it. `L.region(name,
shape=(), elem="u8", *, pitch=None, nbytes=None, align=None, at=None,
swizzle=None)` declares a region of `shape` elements of `elem` (a type,
`u32`, `f32`, ..., or a name: `b8`, `b32`, `b64`, `b128`, `u8`, `i8`,
`u16`, `i16`, `f16`, `bf16`, `e4m3`, `e5m2`, `e2m1x2`, `e8m0`), row-major.
`pitch=` is a row's bytes (a dict `{dim: bytes}` sets any dimension's
stride), `nbytes=` its size, `align=` its alignment, `at=` its byte
offset. Regions follow one another; `with L.union():` makes the regions
declared in it share their start, `with L.struct():` groups regions that
follow one another, each with `name=`, `align=` and `at=`. A layout's
table is printed at the top of the kernel:

```python
L = b.lds(budget=48 * 1024)
Hs = L.region("Hs", (32, 48), "f16", pitch=112)
with L.union():
    Acc = L.region("Acc", (16, 16), f32)
    Wt = L.region("Wt", (128, 32), "u8")
St = L.region("St", (4, 8, 64), "bf16")
s0, s1, s2, s3 = St.parts("s0", "s1", "s2", "s3")
print(L.size, Hs.strides, St.shape, s1.base)
```

```text
11776 (112, 2) (4, 8, 64) 8704
```

`R.parts(*names)` makes each entry of a region's first dimension a region
of its own. `L.size` and `R.base` freeze the layout: no region is
declared after. `L.regions`, `L.table()`, and `R.name`,
`R.shape`, `R.elem`, `R.strides`, `R.size`, `R.align`, `R.swizzle`,
`R.parent` describe it. A layout past its budget, or past the 64 KiB a
workgroup has, is refused.

## 9.2 Addresses

An `Address` is a region plus a byte offset, an int or a u32 formula:
`R + t`, `R.at(*idx)` (the element's offset, `R.offset(*idx)`), and a
`Pointer`, a value holding an element's address (`R.pointer(*idx,
name=None)`), moved by constant indices with `p.at(*d)`. The DS
families split an address into a register and the instruction's
16-bit offset: the constant part goes into the field. An index is multiplied
by its stride, with 24-bit factors where that is no power of two: an index
that nothing bounds is refused there ([7.5](#75-ranges)), so the example,
whose inputs come from nowhere, keeps its row in the tile.

```python
L = b.lds()
Tile = L.region("Tile", (32, 96), "u32", pitch=400)
row, c = V.u32(name="row", at=3), V.u32(name="c", at=5)
r = V.u32(min(row, 29), name="r")
acc = V.u32(n=3, name="acc")
cur = Tile.pointer(r, c, name="cur")
b.ds_read(acc[0], cur.at(0, 3))
b.ds_read(acc[1], cur.at(2, -1))
b.ds_read(acc[2], Tile.at(r | 1, c + 2))
b.wait(acc)
tot = V.u32(acc[0] ^ acc[1] ^ acc[2], name="tot")
b.ds_write(cur.at(1, 1), tot)
```

```asm
; lds: 12800 B
;   offset    size  region
;        0   12800  Tile [32, 96] u32, strides 400 x 4
	v_min_u32 v2, 29, v3                                         // r = min(row, 29)
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_mul_u32_u24 v0, 400, v2                                    // cur = mul24(r, 400) + (c * 4)
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_lshl_add_u32 v3, v5, 2, v0
	ds_load_b32 v0, v3 offset:12                                 // Tile: cur + 12
	ds_load_b32 v1, v3 offset:796                                // Tile: cur + 796
	s_delay_alu 3                                                // instid0(VALU_DEP_3)
	v_or_b32 v2, 1, v2                                           // adr = mul24(r | 1, 400) + (c * 4)
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_mul_u32_u24 v2, 400, v2
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_lshl_add_u32 v4, v5, 2, v2
	ds_load_b32 v2, v4 offset:8                                  // Tile + (mul24(r | 1, 400) + (c * 4)) + 8
	s_wait_dscnt 0
	v_xor_b32 v0, v0, v1                                         // tot = (acc[0] ^ acc[1]) ^ acc[2]
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_xor_b32 v0, v0, v2
	ds_store_b32 v3, v0 offset:404                               // Tile: cur + 404
```

In a kernel with a layout, an LDS access by a bare register is refused:
every access names its region. `b.wait(R)` waits for every LDS op on `R`
issued on any path, and for those on its parts and on the region it is a
part of.

## 9.3 Swizzles

`swizzle=Xor(by, into, mask, shift=0)` stores element `c` of dimension
`into` at `c ^ ((idx[by] >> shift) & mask)`: rows of a column-read tile
land in different banks. Addresses are written with the logical indices;
the swizzle is applied in the formula. `R.stored(*idx)` is an element's
stored place, `R.offset(*idx, swizzled=False)` its unswizzled offset.

```python
L = b.lds()
Sw = L.region("Sw", (64, 4), "b128", swizzle=Xor(by=0, into=1, mask=3))
ln = V.u32(name="ln", at=7)
quad = V.u32(n=4, name="quad")
b.ds_read(quad, Sw.at(ln >> 2, ln & 3))
```

```asm
; lds: 4096 B
;   offset    size  region
;        0    4096  Sw [64, 4] b128, strides 64 x 16, swizzle [1] ^= [0] & 3
	v_and_b32 v0, 3, v7                                          // adr = ((ln >> 2) * 64) + (((ln & 3) ^ ((ln >> 2) & 3)) * 16)
	v_bfe_u32 v1, v7, 2, 2
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_xor_b32 v0, v0, v1
	v_lshrrev_b32 v1, 2, v7
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_lshlrev_b32 v1, 6, v1
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_lshl_add_u32 v4, v0, 4, v1
	ds_load_b128 v[0:3], v4                                      // Sw + ((ln >> 2) * 64) + (((ln & 3) ^ ((ln >> 2) & 3)) * 16)
```

The mask is one less than a power of two that divides the dimension; a
pointer moves only by multiples that keep the swizzle.

## 9.4 What is proved about LDS

The code between two barriers is an epoch: nothing orders the waves in
it. The LDS proof reads the bytes each wave may touch (from `tid`, the
workgroup size, the lane regions and the wave blocks) and refuses:

- **Races.** In one epoch two waves may touch the same bytes, a write
  among them. Where an address cannot be bounded, the whole region counts;
  one known but for a row, such as `R.at(side, 1)` with `side` 0 or 1, is
  still known by its step, so words of different columns are apart.
  `ordered=why` on a DS family is the author's word for an order that no
  check can see. It excuses from each other the accesses that say the same
  words (one that says them alone, from itself in another wave), and from no
  others: a barrier between them is still asked for. Two atomics never race:
  the LDS runs one after the other.
- **A wave's own ops.** On gfx942 and gfx950 a load from memory into the LDS
  and a DS op of the same wave may touch the same bytes, a write among them,
  and the first may still be in flight when the second is issued, on any path:
  a loop's last trip counts for its next one. It does not matter which of the
  two comes first. `b.wait(R)`, a wait for the first one's tag, or one for its
  counter orders them. Two loads into the LDS need no wait, and neither do two
  DS ops: those on one counter are done in order. On gfx1201 every LDS op is on
  one counter.
- **Barriers too early.** An op may be in flight at a barrier, and another
  wave touches its bytes after it (`b.wait(R)` before the barrier).
- **Barriers not for all.** A barrier in a branch or a loop whose condition
  may differ between waves: the others would wait for a wave that never
  comes. `b.uniform(x, why=)` says that every wave holds the same `x`.
- **Unions.** A region is read where another arm of its union has been
  stored over it and no store of its own reaches the read. If one does on
  some path, the emulator checks the rest.

```python
k = b.entry(Args(), wgsize=64)
L = b.lds()
with L.union():
    A = L.region("A", (64,), "u32")
    B = L.region("B", (64,), "u32")
x = V.u32(k.tid * 3, name="x")
b.ds_write(A.at(k.tid), x)
b.ds_write(B.at(k.tid), x)
y = V.u32(name="y")
b.ds_read(y, A.at(k.tid))
b.wait(y)
```

```error
error[union-overwritten]: `A` is read where its bytes may hold `B`
  --> kernel.py:10:1
   |
 8 | b.ds_write(B.at(k.tid), x)
   | -------------------------- `B + tid * 4` is stored over it
 9 | y = V.u32(name="y")
10 | b.ds_read(y, A.at(k.tid))
   | ^^^^^^^^^^^^^^^^^^^^^^^^^ reads `A + tid * 4`
   |
   = note: `A` and `B` share bytes
   = help: read `A` before that, store it again, or take it out of the union
```

## 9.5 Global and buffer addresses

A global family takes `addr, base` (a VGPR offset and an SGPR pointer)
or one formula, `ptr + u32 terms`: the families put a constant term into
the 24-bit signed `offset` field, the scalar pointer into the base and
the rest into a VGPR offset. `mul24` needs factors known to have 24 bits, here
by a `min`, in a whole kernel by the ranges of its arguments.

```python
src = S.ptr(name="src", at=2)
i, row = V.u32(name="i", at=4), V.u32(name="row", at=5)
j = V.u32(min(row, 4095), name="j")
x = V.u32(name="x")
b.global_load(x, src + mul24(j, 768) + i * 8 + 4)
b.wait(x)
b.global_store(src + i * 8 + 4096, x)
```

```asm
	v_min_u32 v0, 4095, v5                                       // j = min(row, 4095)
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_mul_u32_u24 v0, 768, v0                                    // adr = mul24(j, 768) + (i * 8)
	s_delay_alu 1                                                // instid0(VALU_DEP_1)
	v_lshl_add_u32 v0, v4, 3, v0
	global_load_b32 v1, v0, s[2:3] offset:4                      // src + (mul24(j, 768) + (i * 8)) + 4
	s_wait_loadcnt 0
	v_lshlrev_b32 v0, 3, v4                                      // adr = i * 8
	global_store_b32 v0, v1, s[2:3] offset:4096                  // src + (i * 8) + 0x1000
```

A scalar load takes `ptr + scalar terms` (the constant into its offset,
a scalar remainder into `soff`); a buffer family takes a VGPR `voffset`
(or a formula), the 4-dword descriptor `desc` and an SGPR `soffset`. A
constant past an offset field goes into the register with the rest. A
formula's offset is a u32: the range check ([7.5](#75-ranges)) proves it
does not wrap.

# 10. Matrix cores and the rest

## 10.1 WMMA

gfx1201's matrix instructions compute `D = A·B + C` for one 16 × 16 tile
in one wave: `v_wmma_<D>_16x16x<K>_<A/B>`, with A 16 × K, B K × 16, C and
D 16 × 16. They are emitted with `O.op`, the operands values of the
fragment sizes below.

| Mnemonic | A, B | K | A, B dwords | C, D |
|---|---|---|---|---|
| `v_wmma_f32_16x16x16_f16` | f16 | 16 | 4 | 8 f32 |
| `v_wmma_f32_16x16x16_bf16` | bf16 | 16 | 4 | 8 f32 |
| `v_wmma_f16_16x16x16_f16` | f16 | 16 | 4 | 4 (8 f16) |
| `v_wmma_bf16_16x16x16_bf16` | bf16 | 16 | 4 | 4 (8 bf16) |
| `v_wmma_f32_16x16x16_fp8_fp8`, `_fp8_bf8`, `_bf8_fp8`, `_bf8_bf8` | e4m3 / e5m2 | 16 | 2 | 8 f32 |
| `v_wmma_i32_16x16x16_iu8` | 8-bit integers | 16 | 2 | 8 i32 |
| `v_wmma_i32_16x16x16_iu4` | 4-bit integers | 16 | 1 | 8 i32 |
| `v_wmma_i32_16x16x32_iu4` | 4-bit integers | 32 | 2 | 8 i32 |

The fragments' layout across the wave's 32 lanes, lane `l = 16h + r`
(`r` = `l % 16`, `h` = `l // 16`):

- A: lane `l` holds row `r` of A, elements `k` = `K/2·h` .. `K/2·h + K/2 - 1`,
  packed from the low bits (two f16 a dword).
- B: lane `l` holds column `r` of B, the same `k`.
- C and D: lane `l` holds column `r` of D, rows `8h` .. `8h + 7`, one
  element a dword (f32, i32) or two (f16, bf16).

```python
a = V.u32(n=4, name="a", at=8)
bm = V.u32(n=4, name="bm", at=12)
c = V.f32(n=8, name="c", at=16)
b.emit(O.op("v_wmma_f32_16x16x16_f16", c, a, bm, c))
b.emit(O.op("v_wmma_f32_16x16x16_f16", c, a, bm, c))
h = V.u32(n=4, name="h", at=24)
b.emit(O.op("v_wmma_f16_16x16x16_f16", h, a, bm, 0))
b.emit(O.op("v_wmma_f16_16x16x16_f16", a, h, bm, a))
```

```asm
	v_wmma_f32_16x16x16_f16 v[16:23], v[8:11], v[12:15], v[16:23]
	v_wmma_f32_16x16x16_f16 v[16:23], v[8:11], v[12:15], v[16:23]
	v_wmma_f16_16x16x16_f16 v[24:27], v[8:11], v[12:15], 0
	v_nop                                                        // hazard
	v_wmma_f16_16x16x16_f16 v[8:11], v[24:27], v[12:15], v[8:11]
```

A WMMA whose result is the next one's C needs nothing between them; one
whose result is read as a matrix operand gets a `v_nop` from the hazard
pass. `neg_lo=`, `neg_hi=` negate A and B elements (floats) or make them
signed (integers), as the ISA says. The sparse `v_swmmac_*` forms are
emitted the same way.

On gfx942 and gfx950 the matrix instructions are `v_mfma_*`, whose results
may stay in AGPRs. `b.mfma_acc(form, init=0, acc=None, name=None)` makes a
lane's part of what one accumulates (`form` its mnemonic after `v_mfma_`,
`acc` the file, `"a"` unless given), `O.mfma(form, dst, a, b, c=None)` the
instruction, and `b.read_acc(x, dst=None, name=None)` the elements in VGPRs.

## 10.2 Claims

A claim tells the checks and the emulator a fact they cannot derive.
Each takes its reason, is printed in the `.s` as a comment line, and is
checked by the emulator where it runs.

| Claim | Says |
|---|---|
| `b.uniform(*regs, why=)` | these SGPRs hold the same value in every wave |
| `b.assume(x, lo=0, hi=, why=)` | each dword of `x` is from `lo` to `hi`, for the range checks |
| `b.discard(reg, why)` | the register's contents are not read: the write before it is no dead write |
| `b.must_read(reg, why)` | no fact but a wish: a kernel in which nothing after it reads `reg` is refused |

```python
col, val = V.u32(name="col", at=2), V.u32(name="val", at=3)
base, flag = S.u32(name="base", at=4), S.u32(name="flag", at=5)
b.uniform(flag, base, why="the flag is broadcast from one wave")
b.assume(col, lo=16, hi=63, why="the upper lanes")
b.discard(col, "the column index is not reused")
```

```asm
; uniform: s5, s4 (the flag is broadcast from one wave)
; assume: v2 in [16, 63] (the upper lanes)
; discard v2: the column index is not reused
```

## 10.3 Ablation

Ablation builds a variant of a kernel with classes of instructions left
out, to measure what they cost. An instruction gets classes by `abl=` (on
`O.op`, `b.emit`, `b.wait`, `b.barrier`) or by a `with
b.ablatable(*classes):` block; `b.ablate` is the set of classes the
build drops, read at each emission. `b.ablated(abl)` says whether an
instruction of those classes would be dropped. A branch is not
ablatable: the instructions to drop are marked, not the block around
them. In an ablated kernel a write that nothing reads is no finding, as the
reads may be what was left out; all else is checked.

```python
val = V.u32(name="val", at=3)
b.ablate = {"tail"}
b.emit(O.op("v_mov_b32", val, 7))
with b.ablatable("tail"):
    b.emit(O.op("v_add_nc_u32", val, 5, val))
b.emit(O.op("v_lshlrev_b32", val, 3, val, abl=("tail",)))
```

```asm
	v_mov_b32 v3, 7
```

## 10.4 The Builder's other members

| Member | Is |
|---|---|
| `b.values`, `b.items` | the record the compiler takes: the values made, and the instructions, labels, waits, regions and claims in order |
| `b.record()` | ends the kernel, and gives what it asks of a launch |
| `b.need("room", why)` | that the GPU has room for every workgroup at once: `bind` refuses a larger grid |
| `b.need("co_resident", why)` | that they are there at once whatever else runs, which a wait without an end needs: the driver then runs no other such kernel beside it, which costs 9 us a launch, and refuses some grids that fit |
| `b.needs` | the needs recorded |
| `b.layout`, `b.entered`, `b.target`, `b.files`, `b.wave_reg`, `b.nwaves`, `b.by_wave` | the layout, the entry, the target, the files by letter, the wave index's register and count |

# 11. Compiling

`thin.codegen.compile_kernel(b, symbol, *, wgsize=None, max_grid=(),
grid=(), build=None)` compiles what a Builder recorded and returns an
`Artifact`: `asm`, the whole `.s`; `co`, the code object; `manifest`, a dict
of what a launch must know (registers, arguments, LDS, workgroup size, the
build parameters, the instruction mix); `summary`, what it takes, what was
proved, and by line what was not.

`thin.codegen.build(symbol, args, body, wgsize, *, wg=1, preload=0,
vgprs=None, ...)` calls `body(b, k)` with a fresh Builder and its entry, and
compiles it. `Builder(vgprs=vgprs)` is a smaller VGPR file, the budget of a
kernel whose workgroups must be resident together.

```python
from thin.codegen import build


def vadd(b, k):
    V = b.v
    x, y, z, n = k.load()
    i = V.u32(k.wgid * 256 + k.tid, name="i")
    with b.lanes(i < n):
        off = V.u32(i * 4, name="off")
        a, c = V.f32(name="a"), V.f32(name="c")
        b.global_load(a, off, x)
        b.global_load(c, off, y)
        b.wait(a, c, "x, y landed")
        a += c
        b.global_store(off, a, z)


args = Args(x=ptr, y=ptr, z=ptr, n=u32.within(1, 1 << 24))
art = build("vadd", args, vadd, wgsize=256, max_grid=(1 << 16,))
print(art.manifest["vgpr"], art.manifest["sgpr"], art.manifest["kernarg_bytes"])
print(art.asm.splitlines()[0])
print(art.summary)
```

```text
3 10 28
	.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"
vadd: 15 instructions, vgpr 3 agpr 0 sgpr 10, 8 WGs per CU
  proved: 3 of 3 addresses stay in 32 bits
```

`with thin.codegen.using(inst_prefetch=n):` builds the kernels of its block
with an `s_prefetch_inst_pc_rel` every `n` bytes of code, which reads ahead
of the waves: for straight-line code that runs once, and otherwise waits for
the instruction cache every few hundred bytes. gfx1201 only.

`with thin.targeting(name):` makes the kernels of its block for another
target; `thin.target.target_names()` lists them.

`thin.compile(generator, target, options, **params)` is told both outright,
the options as a `thin.codegen.Options`, and so is `KernelDef.compile`. In a
thread or a process of a pool there is no default: a `with` block does not
reach them, and a compilation that is told no target there is refused.

```python
from concurrent.futures import ThreadPoolExecutor

import thin


def store(n: int):
    def body(b, k):
        x = k.load("x")[0]
        b.global_store(b.v.u32(k.tid * 4), b.v.u32(n), x)

    return thin.KernelDef(f"store{n}", Args(x=ptr), body, wgsize=64)


with ThreadPoolExecutor() as pool:
    made = [pool.submit(thin.compile, store, "gfx950", n=n) for n in range(3)]
print([x.result().target for x in made])
```

```text
['gfx950', 'gfx950', 'gfx950']
```

Many kernels compile faster in processes. Recording a kernel is Python, which
one thread runs at a time, and takes over half of the time: threads gain a
fifth, however many there are, and sixteen processes make nine times as many.

## 11.1 Limits

- Instruction support is explicit: a form that cannot be encoded as written
  (a literal in an f64 operand, `clamp` on an instruction that does not take
  it) is refused, never rewritten into another.
- The waits are conservative: one may stay where a scalar read of a value
  that cannot be tracked would have let it go.
- Numerical paths new to a kernel should be checked on the GPU.

# 12. The library

`thin.lib` has parts of kernels. Each is a declaration, made in the generator:
`args()` are the arguments it adds to the kernel's, `sizes()` the bytes of
memory they take at bind, and `begin(b, k)` gives what the body calls.

## 12.1 Workgroups that tell each other something

What one workgroup stored, another may read once it knows that it is there.
`thin.lib.xwg` says so, and does what the caches between them need:

| Call | Does |
|---|---|
| `Gens(words=, wgsize=)`, `.begin(b, k, at)` | counts the launches, and gives this one's tag; each workgroup asks in every launch, at a word `at` of its own |
| `Slots(slots=)`, `.begin(b, k, tag)` | places for a value each |
| `xs.put(slot, value, lanes)` | each lane puts a value into a slot, which nobody else does in this launch; all that its wave stored is there before it |
| `xs.poll([(slot, lanes), ..], spin)` | waits until each slot was put: the values, and 1, or 0 if some were not in `spin` rounds, which a kernel must look at |
| `Counts()`, `.begin(b, k)` | counts that are 0 again after each launch |
| `cs.arrive(at, n)` | the wave arrives: 1 for the last of `n`, which may read what all stored before |

Slots are never cleared: a value is stored together with the launch's tag, 8
bytes that come as one. A slot tells of its own wave's stores, and of those
of other waves that a barrier ordered before the `put`. A poll makes `bind`
refuse a grid that the GPU has no room for at once.

```python
import numpy as np

import thin
from thin.lib import xwg

gens, slots = xwg.Gens(words=4, wgsize=32), xwg.Slots(slots=4)


def ring(b, k):
    out = k.load("out")[0]
    xs = slots.begin(b, k, gens.begin(b, k, at=k.wgid))
    xs.put(k.wgid, k.wgid * 10, lanes=k.lane == 0)
    (theirs,), there = xs.poll([((k.wgid + 1) & 3, None)], spin=1 << 20)
    at = b.v.u32((k.wgid * 32 + k.lane) * 4)
    b.emit(O.global_store(at, b.v.u32(theirs * there), out))


args = Args(out=ptr, **gens.args(), **slots.args())
kernel = thin.compile(lambda: thin.KernelDef("ring", args, ring, wgsize=32, max_grid=(4,)))
out = np.zeros((4, 32), np.uint32)
kernel.bind(4, {"out": out, **gens.sizes(), **slots.sizes()}).emulate()
print(out[:, 0])
```

```text
[10 20 30  0]
```

## 12.2 A kernel's own clock

`Laps(names, wgsize, keep="last", records=None, on=True)` notes when each
wave was where. `lp = laps.begin(b, k)` starts the clock, `lp.lap(name)`
notes it, which costs an instruction and no memory, `lp.record()` ends a round
of a loop, and `lp.end()` stores the rounds, the `"last"` or the `"first"`
`records` of them. `laps.decode(call.owned["laps"], workgroups)` gives what a
run left: `.laps[name][workgroup, wave, round]`, `.rounds`, `.clock` in MHz,
`.phases()` from each lap to the next, and all that as text. With `on=False`
it adds nothing to the kernel.

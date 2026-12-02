# Design: running code objects on the emulator

Status: **draft for review**; nothing below is implemented yet. Branch `emu-codeobject`.

## 1. Goal

Any AMDHSA code object — one thin compiled, or one another compiler produced —
runs on thin's emulator through **one** loading path. The code object is the
single source of truth for code, resources, entry state and argument layout;
everything that launches a kernel (`thin.compile` → `Kernel`, `bind` / `Bound`,
`emulate`, the GPU run, `thin.check`, metron) reads the same `LaunchSpec`
derived from it. Along the way:

- every finding is structured (category, where, who, what memory), and
  "the emulator does not model this" is never confused with a kernel bug;
- the descriptor's float mode and runtime MODE changes take effect;
- several lanes of one store writing the same bytes follow measured hardware;
- buffer memory stops costing nine times the buffer;
- the instruction semantics are checked against a large set of hardware
  captures, and whole compiled kernels against the GPU;
- a small driver runs a code object over all workgroups, shapes and schedules
  and reports findings.

## 2. What exists today (from reading the tree)

| Piece | Where | State |
|---|---|---|
| ELF reader, many kernels | `thin-lift::object` | sections, symbols, per-kernel code ranges, descriptors, metadata maps |
| Entry interface | `thin-lift::interface` | args (offset/size/kind), user SGPR layout, workgroup-id enables, work-item-id mode, LDS, wave size, private segment; silently ignores descriptor bits it does not name (private segment buffer, flat scratch init, kernarg preload) |
| Decoder | `thin-targets` (`decode`, `decoder`) | table-driven from the ISA XML, round-trip exact; used by lift and tests only. A local sample of 37 compiled gfx950 kernels (17 411 instructions) decodes except 11 instructions: 64-bit-operand literals |
| Emulator input | `thin_emu::read_program(text)` | assembly text only; entry state partly from `.amdhsa_*` lines (user SGPR count, workgroup ids, kernarg SGPR, private size) |
| Emulated device | `runtime/emulated.py` | has the code object, but emulates the `.s` after checking that it encodes to the code object's `.text`; refuses blocks that are not one row of whole waves and grids with z > 1 |
| Cluster | `machine/cluster.rs`, `emu/cluster.py` | whole grid in x, y (z dropped), ranks, scheduling knobs; resources from a hand-passed `{wgsize, vgpr, agpr, lds}` |
| One-workgroup API | `load_kernel` / `Machine.run_wg` | 1-D work-item ids, full waves, kernarg pointer in `s[0:1]` unless the text says otherwise |
| thin's metadata | codegen | `.args` is one opaque `by_value` blob of `kernarg_size` bytes; the real argument table lives only in the manifest line at the end of the `.s` |
| Manifest | `codegen/manifest.rs` | symbol, kernarg_bytes, lds, wgsize, wgy, vgpr, agpr, sgpr, args (+ lo/hi/owned/library/mem/ranks/divisor/multiple), build, resident, mix, notes, grid, phases, max_grid, needs |
| Errors | `EmuError {cause, message}` | six causes; where/who/what only inside the message text (~216 construction sites) |
| Float mode | — | none: f32/f64 arithmetic is round-to-nearest-even with denormals kept; `s_setreg` of MODE.FP_DENORM accepted and ignored |
| Same-address lanes | `memops.rs` | lanes are applied in ascending order (so the highest lane wins) by accident, not by rule; nothing reports it |
| Memory | `memory.rs` | per buffer `data: Vec<u8>` plus `tags: Vec<i64>`, one tag per byte, built eagerly for a tagged buffer (the default). A 414 MB buffer costs 4.1 GB RSS tagged, 0.85 GB untagged (the second copy is the host's `tobytes()`) |

So the parts are mostly there; what is missing is the type that ties them
together, the entry state a real dispatch gives, and moving thin's own path
onto it.

## 3. Overview

```
 .co / .hsaco / offload bundle ──► thin-lift::launch::load ─┐
 .s (assembled by thin's assembler) ─► code object ─────────┤
 thin.compile (code object + embedded manifest) ────────────┤
                                                            ▼
                                     LaunchSpec  (thin-emu type, plain data)
                                     ├ code: Program (decoded; byte offsets; listing lines if any)
                                     ├ resources: vgpr, agpr, sgpr, lds, private, wave size, entry offset
                                     ├ entry: user SGPRs, system SGPRs, work-item id packing, preload
                                     ├ float mode
                                     ├ args: metadata table (+ thin extras when the manifest is present)
                                     └ target
                                                            │
          ┌─────────────────────────┬───────────────────────┼──────────────────┐
          ▼                         ▼                       ▼                  ▼
   Bound.emulate / thin.check   GPU run (HIP)        thin.emu.launch     bug-finding driver
   (EmulatedDevice → Cluster)   (pack explicit args) (Cluster, 3-D)      (launch × shapes × schedules)
```

## 4. `LaunchSpec`

A plain Rust value in `thin-emu` (`thin_emu::launch`), so the emulator stays
free of decoding and of target names; `thin-lift` builds it. Python sees it as
an immutable `thin.emu.LaunchSpec`.

```rust
pub struct LaunchSpec {
    pub target: &'static str,
    pub symbol: String,
    pub code: Program,                 // decoded, with byte offsets (PC layout) and listing lines
    pub entry_offset: u32,             // first byte executed (preload skips 256, see 5.3)
    pub resources: Resources,
    pub entry: EntryState,
    pub float_mode: FloatMode,
    pub args: Vec<Arg>,
    pub kernarg_size: u32,
    pub kernarg_align: u32,
    pub extras: Option<Extras>,        // thin's manifest fields metadata cannot hold
}
pub struct Resources { vgpr: u32, agpr: u32, sgpr: u32, lds_static: u32, private_static: u32,
                       dynamic_stack: bool, wave: u32, max_flat_workgroup_size: u32 }
pub struct EntryState { user: Vec<UserSgpr>, user_count: u32, preload: Option<Preload>,
                        workgroup_ids: [bool; 3], workgroup_info: bool,
                        private_wave_offset: bool, workitem_ids: u8 /* 0,1,2 */ }
pub struct Arg { name: Option<String>, offset: u32, size: u32, align: u32,
                 kind: ArgKind /* by_value, global_buffer, dynamic_shared_pointer, hidden(H) */,
                 type_name: Option<String>, access: Option<Access>, address_space: Option<Space> }
```

`Program` keeps only code and labels; the entry fields now on `Program`
(`user_sgprs`, `workgroup_ids`, `kernarg_sgpr`, `private_bytes`) move into
`EntryState`, and `Machine::new` takes the `LaunchSpec`.

## 5. The loader

### 5.1 Inputs

- **ELF code object** (`.co`, `.hsaco`): `thin-lift::object::read`, any number
  of kernels; a kernel is chosen by symbol (with or without `.kd`), or the only
  one.
- **Clang offload bundle** (`__CLANG_OFFLOAD_BUNDLE__`): unbundled natively,
  the entry for the requested target taken (the corpus examples already do
  this; it moves into the library).
- **`.s` with `.amdhsa_kernel` and `.amdgpu_metadata`**: assembled by thin's
  own assembler and code-object writer into an image, then loaded like any
  other. No path executes text directly in production.

### 5.2 Code

The kernel's bytes are decoded by the target's decoder, each instruction keeps
its byte offset, branch targets become labels, and the result goes through the
shared reader into a `Program` with byte layout (so `s_getpc`, `s_setpc`,
`s_swappc` and branches are exact). No `llvm-objdump`.

- A refused decode is a load error naming the offset, bytes and why
  (category `unsupported`). Padding after `s_endpgm` (`s_code_end`, zeros) is
  not code.
- **Decoder coverage.** Every form the emulator executes must decode. The
  known gap is 64-bit-operand literals (`v_mov_b64`, `v_lshl_add_u64`,
  `s_*_b64` with a literal). The rule is enforced by a test, not a list:
  every instruction of the emulator's golden data (`alu.json`, `cdna.json`,
  `lds.json`, …) is encoded (thin's encoder, or `llvm-mc` in the golden
  generator where thin's encoder refuses a form) and must decode, print and
  read back to the same canonical instruction. A census over a local corpus
  of compiled kernels (not committed) tracks what else turns up.
- **Listing.** When the image carries thin's manifest, the code object writer
  also embeds the listing map (byte offset → `.s` line and comment), so
  diagnostics keep citing `.s line N` and the author's comments. Without it,
  diagnostics cite the byte offset and the decoded text.

### 5.3 Entry state, per the descriptor

The machine builds each wave from `EntryState`, in hardware order. The
targets' rules come from hooks, not from names in the emulator.

| Item | Source | gfx1201 | gfx942 / gfx950 |
|---|---|---|---|
| User SGPRs | `kernel_code_properties` bits, in ABI order: private segment buffer (4), dispatch ptr (2), queue ptr (2), kernarg ptr (2), dispatch id (2), flat scratch init (2), private segment size (1) | private segment buffer and flat scratch init refused (architected flat scratch) | same |
| Kernarg preload | descriptor `kernarg_preload` length/offset | none | the dwords after the user SGPRs; execution starts 256 bytes past the entry (the firmware's skip of the compatibility prologue), **provisional** |
| Workgroup ids | rsrc2 enables x, y, z; workgroup info | architected: `ttmp9` = x, `ttmp7` = y \| z << 16 | SGPRs after the user SGPRs, enabled ones only |
| Private wave offset | rsrc2 `ENABLE_PRIVATE_SEGMENT` | architected flat scratch: none | same |
| Work-item ids | rsrc2 `ENABLE_VGPR_WORKITEM_ID` (0, 1, 2) | packed in `v0`: x \| y << 10 \| z << 20 | packed in `v0` (gfx90a and later) |
| EXEC | block size | lanes past the block's last work-item off in the last wave | same |
| MODE | rsrc1 `FLOAT_MODE`, `DX10_CLAMP`, `IEEE_MODE` (where the target has them) | see 9 | see 9 |

The runtime structures pointed to are real emulator buffers, so a kernel
reading them works and a kernel reading past them faults:

- **dispatch packet** (64 bytes, AQL layout): header, setup (dimensions),
  workgroup size x/y/z, grid size x/y/z in work-items, private and group
  segment sizes, kernel object, kernarg address; completion signal 0;
- **queue** (`amd_queue_t`): only fields with a meaning here are written; the
  rest is poison, so a read of them is an `unsupported` finding naming the
  field, never a silent zero;
- **dispatch id**: the launch's serial; **private segment size**: as given.

Descriptor bits the loader does not model (for example a dynamic stack
without a size, or a flat-scratch-init request on these targets) refuse the
load with `unsupported`; nothing is silently ignored. Interface reading in
`thin-lift::interface` gains the bits it skips today.

### 5.4 Arguments

The table is the metadata's `.args`, in order, with `.offset`, `.size`,
alignment (from `.offset` and the kernarg alignment), `.value_kind`,
`.type_name`, `.address_space`, `.access` / `.actual_access`. Hidden
arguments are filled by the launch from its geometry; the user never passes
them:

| `value_kind` | Filled with |
|---|---|
| `hidden_block_count_{x,y,z}` | workgroups per dimension |
| `hidden_group_size_{x,y,z}` | block size per dimension |
| `hidden_remainder_{x,y,z}` | work-items in the partial last workgroup (0 when uniform) |
| `hidden_grid_dims` | dimensions used |
| `hidden_global_offset_{x,y,z}` | 0 |
| `hidden_dynamic_lds_size` | the launch's dynamic LDS bytes |
| `hidden_heap_v1` | a device-heap buffer when asked for (`heap=` bytes), else null; a use of null faults |
| `hidden_queue_ptr` | the queue buffer above |
| `hidden_private_base`, `hidden_shared_base` | the target's aperture high dwords |
| `hidden_printf_buffer`, `hidden_hostcall_buffer`, `hidden_multigrid_sync_arg`, `hidden_default_queue`, `hidden_completion_action` | null; a use is `unsupported` (printf, host calls and device enqueue are not modelled) |
| `hidden_none`, `hidden_tool_correlation_id` | 0 |
| anything else | load refused, naming the kind |

On the GPU, the HIP runtime fills hidden arguments itself, so the same
packer writes only the explicit ones there.

## 6. thin's own kernels on the same path

1. **Real metadata.** Codegen writes the argument table into `.args`:
   `global_buffer` (with `.address_space: global`) for `ptr`, `by_value` with
   the size for scalars, names, offsets. The opaque blob goes. Real
   metadata also helps HIP tooling.
2. **The manifest shrinks** to what metadata cannot say:
   per-argument `lo`, `hi`, `divisor`, `multiple`, `owned`, `library`,
   `mem`, `ranks`; and `build`, `resident`, `mix`, `notes`, `grid`,
   `max_grid`, `phases`, `needs`, `wgy`. `symbol`, `kernarg_bytes`, `lds`,
   `wgsize`, `vgpr`, `agpr`, `sgpr` and the arguments' `offset` / `bytes` /
   `kind` come from the code object. While a manifest still carries one of
   them (old store entries), the loader cross-checks it and refuses a
   mismatch.
3. **One artifact.** The manifest record and the listing map are embedded in
   the code object as a non-allocated section (`.thin.manifest`), which
   loaders ignore. `thin.compile` keeps the `.s` in the store as the listing
   for humans; the code object alone is enough to launch. `Kernel` gains
   `spec` (the `LaunchSpec`), and `Kernel.manifest` reads the embedded record.
4. **Every consumer reads the spec.** `bind` / `Bound.kernarg` packs from
   `spec.args` (extras supply ranges and ownership); `EmulatedDevice.load`
   takes the spec (no more text emulation or `.s`-to-`.text` check);
   `gpu.run` packs the same way; `thin.check` and metron's emulated runs
   use the emulated device, so they follow. The emulated device's limits disappear: any block shape, 3-D
   grids.
5. **Test programs.** The emulator's unit and golden tests write short
   instruction sequences without descriptors. They keep a text entry,
   `LaunchSpec::from_text(text, resources)`, which yields the same type
   (code read by the shared reader, resources and entry state from the
   caller or defaults). It is a test and authoring convenience: nothing that
   launches a compiled kernel uses it. This is a deliberate deviation from
   "every program is a code object": forcing every three-line test through
   the encoder would tie emulator tests to encoder coverage and to `.amdhsa`
   boilerplate, for no gain in fidelity.

## 7. One launch API

### 7.1 Rust

`Cluster::new(spec: &LaunchSpec, launches: Vec<Launch>, options)` with

```rust
pub struct Launch { rank: usize, grid: [u32; 3], block: [u32; 3], kernarg: u64,
                    dynamic_lds: u32, packet: u64 /* the dispatch packet buffer */ }
```

- The whole 3-D grid runs; dispatch order over (x, y, z), the existing order
  knobs (`order`, `skew`, `speed`, `jitter`, `wave_jitter`, `quantum`,
  `resident`, `wg_speed`, `lockstep`, `hog`, `lds_carry`, `max_ins`,
  `stall_rounds`) unchanged; ranks unchanged.
- Launch checks before anything runs: block ≤ the target's 1024 work-items
  and ≤ `max_flat_workgroup_size`, static + dynamic LDS ≤ the target's LDS,
  VGPRs / AGPRs / SGPRs within the target, kernarg size. Each is a `launch`
  finding.
- `Machine::run_wg` stays as the engine underneath (and for Rust unit tests);
  the one-workgroup case is `Cluster` with a 1×1×1 grid.

### 7.2 Python

```python
from thin import emu

co = emu.CodeObject.read("kernel.hsaco")         # or bytes, a bundle, or a .s
spec = co.kernel("my_kernel")                    # LaunchSpec: .args, .resources, .entry, ...
run = spec.launch(
    grid=(gx, gy, gz),                           # workgroups, as HIP counts them
    block=(bx, by, bz),
    args=[x, y, out, n],                         # or {name: value}
    dynamic_lds=0, heap=0,
    sched=None,                                  # the Cluster knobs, as a dict
    checks=None,                                 # lds_strict_ww, same_address="report", ...
)
run.ok, run.findings, run.stats                  # out arrays are written back in place
```

- **Arguments.** `global_buffer`: a NumPy array, a CPU torch tensor (through
  `__array__` / DLPack), a GPU tensor (copied to the host and back), `bytes`,
  or an int byte size for a zeroed scratch buffer. `by_value`: NumPy scalars
  pack by their own dtype; a Python `int` by the size with range checks; a
  Python `float` only into 4 or 8 bytes; `bytes` for structs. Every mismatch
  with the table is a `LaunchError` naming the argument.
- **Aliasing.** Arrays that are views of one allocation (NumPy base, torch
  storage) share one emulator buffer, with their offsets; separate arrays get
  separate buffers (out-of-bounds stays exact).
- **Write-back.** Every writable array argument is written back after the
  run; a read-only one is checked to be unchanged when the metadata says
  `read_only`.
- **Copies.** Host bytes go in through the buffer protocol without a second
  copy (today `tobytes()` doubles the footprint).
- `load_kernel`, `load_program` and `Machine.run_wg` remain as thin wrappers
  over `launch` with a text spec for the existing tests, and are documented
  as such. `Cluster(text, man, ...)` likewise builds a text spec.

## 8. Structured findings

`EmuError` becomes `{ kind, site, detail, message }`; Python's exception
classes stay (so callers keep working) and every error carries `.finding`.
`Run.findings` also lists non-fatal ones (stale reads, bank conflicts,
reports from `checks`).

| Category | Today | Fatal |
|---|---|---|
| `unsupported` | `EmuLimit`, decode or read refusal, unmodelled runtime field | yes |
| `launch` | workgroup over the limit, LDS or registers over the target, bad args | yes |
| `out_of_bounds` | access past a buffer, unmapped address, LDS / scratch past its size | yes |
| `lds_race` | RAW / WAR / WAW across waves without a barrier | yes |
| `global_race` | a read the flight model served stale; scope-model refusals | no / yes (scope) |
| `missing_wait` | `RegisterInFlight` and wait-counter misuse | yes |
| `uninitialized_read` | a poison value used where it matters | yes |
| `deadlock` | no progress, barrier mismatch | yes |
| `limit` | `max_ins` or the stall budget reached (a budget, not a bug) | yes |
| `same_address_store` | report mode only (10) | no |
| `ipc_policy` | as today | yes |

`site`: byte offset, instruction index, text, listing line, rank, launch,
workgroup (x, y, z), wave, lanes. `detail`: address, buffer (name, index,
offset), bytes, and for races the other party (wave, offset, workgroup).
Construction stays cheap: origins set `kind` and `detail`; the step loop
fills `site` once, on the way out. The ~216 sites are mostly
`limit(...)` (→ `unsupported`) and a handful of memory, LDS and wait sites
that get `detail`.

## 9. Float mode

Per wave, `MODE` holds `FP_ROUND` (f32; f16/f64), `FP_DENORM` (f32; f16/f64)
and, where the target has them, `DX10_CLAMP` and `IEEE`. It is initialised
from rsrc1 and changed by `s_setreg_b32` / `s_setreg_imm32_b32` on MODE
(`s_getreg` reads it), `s_round_mode` and `s_denorm_mode` (gfx1201).

- **One rounding core.** Every float result goes through
  `round(exact, format, mode)`, where `exact` is an unevaluated sum
  (`hi + lo`) that is exact for add, sub and mul (TwoSum / TwoProduct),
  exact for f32 fma (the product is exact in f64), and carries the sign of
  the remainder for div and sqrt; f64 fma uses 128-bit integer arithmetic.
  The f32 division work (`round_pair32`) already does the nearest-even
  case; the core generalises it to the four rounding modes.
- **Denormals.** Input flush (`FP_DENORM` bit 0 clear: denormal sources read
  as signed zero) and output flush (bit 1 clear: a denormal result becomes
  signed zero, after rounding) per format pair. Ops the ISA exempts keep their
  own rules: the transcendental unit already flushes as measured; moves,
  conversions to integers, `v_cmp_class`, min/max in IEEE mode per the
  manual's tables.
- **Scope.** All VALU float ops that round (VOP1/2/3/3P, f16/f32/f64,
  packed), conversions between float formats. WMMA and MFMA keep their
  measured models (the ISA says they ignore MODE; their tests pin that).
- **Validation.** The f32/f64 cases from an independent exact-rational
  rounding oracle for all four rounding modes × four denormal modes, and a
  hardware probe set run under every mode (11.2).

## 10. Same-address lanes in one store

Measured on gfx1201: when several active lanes of one `global_store_b*` or
`ds_store_b*` (b8 to b128) write the same bytes, each byte takes the value of
the highest active lane that writes it; there is no tearing, the result is
deterministic, and overlapping (not just equal) addresses follow the same
rule per byte, aligned or not. The emulator makes this a rule rather than an
accident of loop order:

- stores (plain, DMA-to-LDS writes, scratch) resolve per byte to the highest
  active lane, including when the store lands later from the flight queue;
  atomics are unaffected (every lane's operation is applied);
- `checks={"same_address": "report"}` adds a `same_address_store` finding
  (instruction, the bytes, the lanes, their values) where lanes write
  different values; equal values are not reported;
- the LDS race check keeps treating one instruction as one access;
- gfx942 and gfx950 (wave64) use the same rule, marked provisional.

## 11. Memory footprint

Measured: a 414 MB buffer costs 4.1 GB RSS when tagged (the default) and
0.85 GB untagged. The cause is the representation, not the kernel: one `i64`
provenance tag per byte, computed eagerly; plus a host-side copy on write.

- **Tags become paged and lazy**: per buffer, 4 KiB pages of tags, absent
  until a store writes a tag different from the page's implicit one (the
  buffer's own identity tags `mem_tag(index, offset)` for a tagged buffer,
  zero for an untagged one). Reads of an absent page compute the implicit
  tag. Provenance behaviour is unchanged; memory becomes `data` plus the
  pages actually overwritten with foreign tags.
- **No second host copy** (7.2).
- Target: a tagged 414 MB buffer under 0.5 GB RSS; a budget test in
  `tests/budgets.toml` holds it.

## 12. Validation

### 12.1 Instruction semantics against hardware captures (gfx1201)

About 500 000 hardware cases captured on an RX 9070 XT, each from a small
probe kernel: inputs loaded into registers, one instruction, outputs stored.
The probe code objects come with the captures. A driver (kept outside the
thin tree, with the captures) loads each probe code object through the new
loader, runs every case with its inputs, and compares the outputs bit for
bit. This tests the loader, decoder and semantics together.

- Every mismatch is fixed in thin, or, where the capture shows hardware
  behaviour that differs from the manual, adopted with a golden case
  ("measured on gfx1201"); a remaining deviation is documented in
  `docs/dev/emulator.md` with the instruction and the case.
- Instructions thin does not emulate are counted separately (coverage), not
  as mismatches.

### 12.2 Whole kernels against the GPU (gfx1201)

A bundle of gfx1201 kernels compiled by other compilers (clang's HIP front
end and a tile-language compiler)
with fixed inputs and a runner script for the GPU machine. It covers:
1-D with a ragged tail; 2-D and 3-D grids and blocks (work-item packing,
hidden arguments, `blockDim` / `gridDim` reads through the dispatch packet);
partial waves (block 48, 100); static and dynamic LDS with barriers
(reduction, transpose, scan); global atomics with an order-independent result;
softmax, layer norm (division), matmul (WMMA); a kernel compiled with
denormal flushing and one that switches MODE at run time; scratch spills.
Plus a float-mode probe set: each rounding float op under all 16 MODE
settings on edge inputs.

The runner writes outputs; locally each kernel runs on the emulator with the
same inputs and the outputs are compared bit for bit (atomics by result).
Mismatches are fixed or documented as in 12.1.

### 12.3 gfx942 and gfx950

The loader, entry state and launch are target-generic and tested on thin's
own gfx942/gfx950 kernels and on synthetic code objects; semantics there stay
as tested today, provisional where they are now. No hardware claims.

## 13. Bug-finding driver

`thin.emu.hunt(spec, shapes, make_args, schedules=("default",), checks=...)`:

- **shapes**: launch geometries plus scalar arguments. Built-ins derive
  typical and boundary shapes from the block and the argument ranges (one
  work-item, a partial wave, one wave, wave ± 1, block ± 1, a partial last
  workgroup, the largest grid the caller allows); external shapes come from a
  JSON launch file (grid, block, scalars, array sizes and fills), for
  example counterexample launches produced elsewhere;
- **make_args(shape)**: the caller's array factory, or the launch file's
  declarations (dtype, shape, fill: random / zeros / a pattern);
- **schedules**: named Cluster knob sets (default, reverse order, jittered
  waves, one resident workgroup, …);
- **output**: the findings of every run, deduplicated by
  (category, offset, other party), each with the shapes and schedules that
  hit it, as data (`list[Finding]`) and as JSON lines.

It is a loop over `launch`; it adds no semantics.

## 14. Plan

| Step | Content | Tests |
|---|---|---|
| 1 | `LaunchSpec` type; loader (object, bundle, `.s`), decode to `Program`, entry state, arg table, refusals; interface reads every descriptor bit | synthetic code objects from thin's writer for each descriptor feature; decode round trip over the golden data |
| 2 | Cluster on `LaunchSpec`, 3-D grids and blocks, launch checks, runtime structures, hidden args; Python `CodeObject` / `launch`; arg packing, aliasing, write-back | per-feature kernels written in assembly here (dispatch packet reads, packed ids, partial waves, preload on gfx950) |
| 3 | thin's metadata and manifest; embedded manifest and listing; `Kernel.spec`; bind, emulate, GPU run, check, metron on the spec; text spec for tests | the whole suite unchanged in behaviour; golden data regenerated where metadata text changes |
| 4 | Structured findings | each category produced by a minimal kernel; message text unchanged |
| 5 | Float mode | oracle cases (all modes), MODE-switching kernels |
| 6 | Same-address rule and report mode; lazy tags; no-copy writes | rule cases for b8–b128, global and DS, overlap; RSS budget test |
| 7 | Validation 12.1, fixes; bundle 12.2 handed over; fixes after the GPU results | the fixes' golden cases |
| 8 | Driver | shapes, dedup, JSON |

Each step lands as its own commits with the suite, clippy, fmt and ruff
green. Merging to main is fast-forward only.

## 15. Deviations from the brief and open questions

1. **Text programs** keep a text-to-`LaunchSpec` entry for tests (6.5).
2. **Loader placement**: `LaunchSpec` lives in `thin-emu` (plain data), the
   loader in `thin-lift` (it already owns object and interface reading and
   depends on the decoder); `thin-py` gains a dependency on `thin-lift`.
   Alternative: a new crate `thin-load`. Preference: `thin-lift`.
3. **Manifest storage**: embedded section in the code object, so one file is
   the whole kernel. Alternative: keep it as a store member next to the code
   object, keyed by its hash.
4. **Grid units**: workgroups, as `Bound` and HIP count them (the HSA packet
   counts work-items; the dispatch packet written for the kernel does).
5. **Kernarg preload on gfx950** follows the documented firmware behaviour
   (start 256 bytes in); provisional without silicon.
6. **"verify()"** is read as `thin.check` (operation checks); there is no
   other verify entry point on the launch path.
7. Float mode covers VALU float ops and conversions; WMMA / MFMA keep their
   measured models. Whether any matrix op honours `FP_DENORM` on gfx1201 is
   left to the hardware probes.

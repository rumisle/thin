# Design: running code objects on the emulator

Status: **accepted** (revision 2 with the re-review's N1–N8 folded in); implementation in progress. Branch `emu-codeobject`.

Revision 2 folds in the review of revision 1 and four additions: hazard
checks on loaded code, VOPD legality, a cross-check of the gfx1201 hazard
rules, and global-memory race detection. Section 0 maps every review finding
to the section that answers it.

## 0. Changes since revision 1

| Finding | Answer |
|---|---|
| H1 `kernel.verify()` reads the manifest and pins `sha256(co)` | the manifest stays complete and beside the code object; thin's code-object bytes do not change (6.1, 6.3) |
| H2 real `.args` breaks the cooperative launch | no real `.args` for thin's kernels this round; deferred to a separate step together with the launch fix and a store-format bump (6.5) |
| H3 metadata cannot carry `kind`, ranks, divisor, owned, block size | the manifest keeps them; the loader cross-checks only what both sides hold (6.2) |
| H4 thin's CDNA preload kernels lack the 256-byte compatibility block | the writer emits it; the loader warns on a preload kernel whose first 256 bytes do not branch past themselves; firmware and no-firmware modes (5.4, 6.4) |
| H5 data segments, relocations, callees | the image is mapped as a loader maps it; globals by symbol; anything unmodelled is `unsupported` (5.2) |
| H6 gfx1201 entry state, and today's workgroup-id SGPR bug | TTMP7/8/9 and workgroup info per RDNA4 §3.5.3.4; no id SGPRs on gfx12; poisoning; grid limits (5.4) |
| M1 refuse list | table of modelled / refused / benign per descriptor and metadata field (5.5) |
| M2 hidden arguments | sentinel regions, ABI sizes, version keying, kernarg built before preload, packet group size, `grid_items` (5.6, 7.1) |
| M3 float-mode scope | rewritten against the RDNA4 ISA; integer softfloat core; the existing exact oracle reused (10) |
| M4 memory budget | restated as emulator-added RSS; page dirty bits for the read-only check; flight model included (13) |
| M5 validation | capture numbers corrected; ABI-dump kernel; schedule agreement; negative controls; mismatch tracing; coverage report; matrix corpora (14, 15) |
| M6 `uninitialized_read` false positives | rounded, poisoned kernarg tail; non-fatal for external code until measured (5.6, 8) |
| M7 embedding changes identity | dropped (6.3) |
| Low items | target handle, granulated VGPRs, lane linearisation, unenabled-id warning, test-only text entry (4, 5.4, 6.6, 7.1) |
| Additions | hazard check on loaded code, VOPD legality, hazard-rule cross-check (9); global races in two steps (12) |
| Plan order | memory first; capture differential and GPU bundle right after the loader; step 3 split (16) |
| Re-review N1 preload block alignment | aligned `s_load` pieces; 256-byte offset shift in listing and golden data; in step 5a's acceptance (6.4, 16) |
| N2 WGP mode, scalar loads in base race mode | `global_inv` of scope ≥ SE required on gfx1201 WGP mode; SMEM reads in the shadow (12.1) |
| N3 "not in the table is refused" | every descriptor bit tabled or refused; metadata keys by allow-list, unknown ones a non-fatal finding (5.5) |
| N4 whole-`.text` decode | strict for what is reachable from the entry, lazy elsewhere (5.3) |
| N5 argument tiling | in bounds, non-overlapping, naturally aligned, padding poison (6.2) |
| N6 hazard check on foreign code | "not checked" where the model has no entry; zero findings on LLVM code is step 6's gate (9.1, 16) |
| N7 VOPD rules | pinned by a differential test against LLVM; thin's own VOPDs must pass (9.2) |
| N8 DRF-SC classification | an unclassifiable access is `unsupported`, never treated as plain (12.2) |
| TTMP8 / TTMP6 | dispatchIndex = packet address [24:0]; TTMP6 poison (5.4) |
| Open points | settled as the re-review recommends (8, 9.1, 9.2, 12.1, 17) |

## 1. Goal

Any AMDHSA code object — one thin compiled, or one another compiler produced —
runs on thin's emulator through **one** loading path, with the code object as
the single source of truth for code, resources, entry state and argument
layout. For thin's own kernels the manifest keeps the facts the code object
cannot hold, and every fact both carry is cross-checked. Along the way:

- every finding is structured, and "the emulator does not model this" is never
  confused with a kernel bug;
- loaded code is checked statically for hazards and encoding legality;
- races are found in global memory as well as LDS;
- the descriptor's float mode and runtime MODE changes take effect;
- same-address lanes in one store follow measured hardware;
- buffer memory stops costing nine times the buffer;
- the semantics are checked against hardware captures and whole kernels
  against the GPU;
- a driver runs a code object over workgroups, shapes and schedules.

## 2. What exists today

| Piece | Where | State |
|---|---|---|
| ELF reader, many kernels | `thin-lift::object` | sections, symbols, per-kernel code ranges, descriptors, metadata; no segment mapping, no relocations |
| Entry interface | `thin-lift::interface` | args, user SGPR layout, id enables, work-item-id mode, LDS, wave size, private segment; skips the private-segment-buffer, flat-scratch-init and preload bits without a word |
| Decoder | `thin-targets` | table-driven, round-trip exact; used by lift and tests only. A local sample of 37 compiled gfx950 kernels (17 411 instructions) decodes except 11: 64-bit-operand literals |
| Emulator input | `thin_emu::read_program(text)` | text only; some entry state from `.amdhsa_*` lines |
| Entry state | `machine/run.rs::make_waves` | writes enabled workgroup ids into SGPRs after the user SGPRs **on every target**, gfx1201 included, where hardware does not (thin's gfx1201 kernels read `ttmp9` / `ttmp7`, so they are unaffected; an LLVM kernel with workgroup info enabled would read x where it expects the info word); 1-D ids; full waves |
| Emulated device | `runtime/emulated.py` | emulates the `.s` after checking it encodes to the code object's `.text`; one-row blocks of whole waves; no z |
| Cluster | `machine/cluster.rs` | grid x, y; ranks and scheduling knobs; resources passed by hand |
| thin's metadata | codegen | `.args` is one opaque `by_value` blob of the kernarg size — the cooperative launch depends on that (H2); `amdhsa.version [1, 2]` beside `.amdhsa_code_object_version 6` |
| Preload (CDNA) | `cdna/code_object.rs`, `thin-dsl` entry | preload length up to 16, no compatibility block; used only by golden tests, never by a shipped or hardware-tested kernel |
| Errors | `EmuError {cause, message}` | six causes; context only in text (~216 sites) |
| Float mode | `machine/fmode.rs` | the descriptor's FLOAT_MODE and `s_setreg` of MODE[7:0] act on every launch, gfx1201 and CDNA (section 10) |
| Same-address lanes | `memops.rs` | ascending lane order, so the highest lane wins by accident |
| Memory | `memory.rs` | `data` plus one `i64` tag per byte, eager for tagged buffers (the default): a 414 MB buffer costs 4.1 GB RSS tagged, 0.85 GB untagged |
| Cross-workgroup memory | `flight.rs`, `scope.rs` | flight model (flag-first, data-late adversary, records with frontiers and kept previous bytes; stale reads are warnings), scope model for IPC buffers; no per-byte race shadow |

## 3. Overview

```
 .co / .hsaco / offload bundle ─┐
 .s (thin's assembler) ─────────┼─► thin-lift::launch::load ─► LaunchSpec (plain data, thin-emu type)
 thin.compile: co (+ .s, manifest beside it) ┘                   ├ image: segments, symbols, relocations applied
                                                                 ├ code: Program, all functions of .text, byte layout
                                                                 ├ resources, entry state, float mode
                                                                 ├ args (metadata), extras (manifest, thin only)
                                                                 └ target handle
              ┌───────────────────┬──────────────────┬────────────────────┬─────────────────┐
              ▼                   ▼                  ▼                    ▼                 ▼
   static checks (9)     Bound.emulate / check   GPU run (unchanged    thin.emu.launch   hunt driver (15)
   hazards, VOPD         (EmulatedDevice →       packing this round)   (Cluster, 3-D)
                          Cluster)
```

## 4. `LaunchSpec`

A plain value in `thin-emu` (`thin_emu::launch`); `thin-lift` builds it; Python
sees an immutable `thin.emu.LaunchSpec`.

```rust
pub struct LaunchSpec {
    pub target: TargetRef,             // the facts/hooks handle, not a name in emulator code
    pub symbol: String,
    pub image: Image,                  // loaded segments (5.2)
    pub code: Program,                 // decoded, every function, byte layout, listing lines if any
    pub entry_offset: u64,             // in the image; preload firmware mode adds 256 (5.4)
    pub resources: Resources,
    pub entry: EntryState,
    pub float_mode: FloatMode,
    pub args: Vec<Arg>,                // the metadata table
    pub kernarg_size: u32, pub kernarg_align: u32,
    pub abi: Abi,                      // amdhsa.version: v4 / v5 / v6 hidden-argument rules
    pub extras: Option<Extras>,        // thin's manifest, when the kernel is thin's
}
pub struct Resources { vgpr: u32 /* granulated, what hardware allocates */, vgpr_meta: u32,
                       agpr: u32, accum_offset: Option<u32>, sgpr: u32, lds_static: u32,
                       private_static: u32, dynamic_stack: bool, wave: u32,
                       max_flat_workgroup_size: u32, reqd_workgroup_size: Option<[u32; 3]>,
                       uniform_work_group_size: bool }
pub struct EntryState { user: Vec<UserSgpr>, user_count: u32, preload: Option<Preload>,
                        workgroup_ids: [bool; 3], workgroup_info: bool,
                        private_wave_offset: bool, workitem_ids: u8 }
```

The entry fields on `Program` today (`user_sgprs`, `workgroup_ids`,
`kernarg_sgpr`, `private_bytes`) move into `EntryState`; `Machine::new` takes
the spec.

## 5. The loader

### 5.1 Inputs

ELF code objects (any number of kernels, chosen by symbol with or without
`.kd`), clang offload bundles (unbundled natively for the requested target),
and `.s` files with `.amdhsa_kernel` / `.amdgpu_metadata` (assembled by
thin's own assembler and writer into an image first).

### 5.2 The image, as a loader maps it

- **Segments.** Every `PT_LOAD` segment is mapped at one base in emulator
  memory, with its file bytes, its zero fill (`.bss`) and its protection:
  read-only segments (`.text`, `.rodata`, the descriptors) refuse stores as
  `out_of_bounds`-class faults naming the segment; `.data` / `.bss` are
  writable. The image is one region whose addresses are the load base plus
  the ELF virtual address, so PC-relative addressing is exact.
- **PC.** `s_getpc_b64` returns the image address of the next instruction;
  `s_setpc` / `s_swappc` jump to image addresses. A jump into data, or past
  the image, is a fault; a jump to an address inside `.text` that is not an
  instruction boundary is a fault too.
- **Relocations.** Dynamic relocations (`R_AMDGPU_RELATIVE64`,
  `R_AMDGPU_ABS64`, `R_AMDGPU_ABS32*`) are applied against the load base and
  the image's own symbols. A relocation against an undefined symbol, or of a
  type not listed, refuses the load (`unsupported`, naming it).
- **Code.** Decoding is strict for everything reachable from the kernel's
  entry (branches and direct calls, transitively), so calls (`s_swappc_b64`)
  to device functions outside the kernel's symbol range run. Other functions
  of `.text` are decoded lazily: an undecodable instruction in unreachable
  code is an informational census entry, and executing an undecoded or
  load-time-unreachable target (an indirect jump) is an `unsupported` finding
  at that point. A multi-kernel library object is never refused because of
  another kernel. The per-kernel range is kept for diagnostics only.
- **Globals.** `CodeObject.global(name)` reads and writes a data symbol
  (the `hipMemcpyToSymbol` equivalent) before a launch; values persist
  across launches of the same loaded image, as on a device.
- **Unmodelled content** (TLS, `.init_array`, an `R_AMDGPU_REL*` the loader
  cannot apply, a `hostcall` symbol) refuses the load as `unsupported`; a
  kernel never meets such content as an out-of-bounds finding.

### 5.3 Code

Instructions are decoded by the target's decoder with their image offsets;
branch and call targets become labels; the shared reader builds a `Program`
with byte layout. No `llvm-objdump`.

- A refused decode on reachable code is a load error (offset, bytes, why) —
  a loader bug or a real gap, never "coverage".
- **Decoder coverage rule**, enforced by a test: every instruction in the
  emulator's golden data encodes (thin's encoder, or `llvm-mc` in the golden
  generator where the encoder refuses), decodes, prints and reads back to
  the same canonical instruction. The known gap, 64-bit-operand literals,
  is closed first.
- **Listing.** For thin's kernels the store's `.s` is assembled once with
  layout; that gives byte offset → `.s` line and comment, so diagnostics keep
  citing `.s line N`. Nothing is added to the code object.

### 5.4 Entry state

Work-items are linearised as flat = x + y·bx + z·bx·by; wave k holds flat ids
[kW, (k+1)W). The last wave's lanes past the block are off in EXEC. Per
target (hooks, not names):

**gfx942, gfx950** (AMDGPUUsage, "Initial Kernel Execution State"):

1. user SGPRs in ABI order from `kernel_code_properties`: private segment
   buffer (4), dispatch ptr (2), queue ptr (2), kernarg ptr (2), dispatch id
   (2), flat scratch init (2), private segment size (1) — the first and the
   flat-scratch init are refused (architected flat scratch);
2. kernarg preload: `KERNARG_PRELOAD_SPEC_LENGTH` dwords from
   `KERNARG_PRELOAD_SPEC_OFFSET`, copied from the fully built kernarg
   (explicit and hidden arguments, 5.6);
3. the enabled workgroup ids x, y, z;
4. workgroup info, if enabled:
   `{first_wavefront, 14'b0, ordered_append_term[10:0], size_in_waves[5:0]}`,
   the ordered-append bits poisoned (not modelled);
5. the private segment wave offset, if enabled;
6. `v0` = x | y << 10 | z << 20 for the components the descriptor enables;
   unenabled components are 0.

**gfx1201** (RDNA4 ISA §3.5.3.4 "CS SGPR Load"; LLVM `allocateSystemSGPRs`
skips id SGPRs with architected SGPRs):

1. user SGPRs as above (same refusals);
2. workgroup info directly after them, if enabled:
   `{14'h0, ordered_append_term[11:0], work_group_size_in_waves[5:0]}`,
   the ordered-append term being the wave's index in its workgroup
   (measured);
3. **no workgroup-id SGPRs**; `TTMP9` = X;
   `TTMP7` = {Z[15:0], Y[15:0]} when Y or Z is enabled, poisoned otherwise;
   `TTMP8` = {DebugMark = 0, GridYZvalid, waveIDinGroup[4:0],
   dispatchIndex[24:0]}, the dispatch index being the dispatch id's low
   bits (measured; LLVM reads the wave id from bits 29:25); `TTMP6`
   poisoned (it holds no launch value on hardware); `TTMP7` with Y and Z
   disabled holds no launch value on hardware either (measured: stale);
4. `v0` packed as above.

This ends today's SGPR write of workgroup ids on gfx1201 — a behaviour change
with its own test, landed after a check that no thin gfx1201 kernel or golden
program reads `s[user_count]` (thin's DSL reads `ttmp9` / `ttmp7`).

**Preload firmware mode.** By default the emulator follows firmware with
preload support: execution starts 256 bytes past the entry. With
`preload_firmware=False` it starts at the entry and preloads nothing, as old
firmware does. A correct kernel gives the same result in both, so each
preload kernel is run both ways as a free differential test. A kernel whose
descriptor asks for preload but whose first 256 bytes do not end in a branch
past them gets a `launch` warning. Provisional until checked on gfx942
hardware.

**Runtime structures** are real buffers: a 64-byte AQL dispatch packet
(dimensions, workgroup size, grid size in work-items, private segment size,
group segment size = static + dynamic LDS, kernel object, kernarg address),
a queue (`amd_queue_t`, only meaningful fields written, the rest poisoned so
a use is an `unsupported` finding naming the field), the dispatch id, and the
private segment size.

### 5.5 Descriptor and metadata fields

| Field | Modelled | Refused | Benign, recorded |
|---|---|---|---|
| user SGPR enables, count | values per 5.4 | private segment buffer, flat scratch init; `USER_SGPR_COUNT` below the enabled values + preload, or above 16 | |
| workgroup ids, info, work-item ids | per 5.4 | | |
| preload length/offset (CDNA) | per 5.4 | on gfx1201 | |
| `FLOAT_MODE` (rounding, denormals) | per 10 | until 10 lands: a round mode other than nearest-even, a denormal mode that flushes (and, in a launch, an `s_setreg` that writes one) | |
| `FP16_OVFL` | per 10 | | |
| `IEEE_MODE`, `DX10_CLAMP` (CDNA) | IEEE = 1, clamp = 1 | either 0, until modelled | |
| FP exception enables (rsrc2 24–30) | | ≠ 0 | |
| `PRIV`, `DEBUG_MODE`, `BULKY`, `CDBG_USER` | | ≠ 0 | |
| `ENABLE_DYNAMIC_VGPR` (gfx120x) | | 1 | |
| wave size | 32 on gfx1201, 64 on CDNA | wave64 on gfx1201 | |
| `TG_SPLIT` | | 1 | |
| `ACCUM_OFFSET` (gfx90a+) | the unified VGPR/AGPR file split: a VGPR index at or past it names the accumulation register `a[index - ACCUM_OFFSET]` (one file; ArchVGPRs past the split alias AccVGPRs; a range across the split, dword by dword) | | |
| VGPRs | the granulated count is the file size | metadata `.vgpr_count` above it | |
| private segment, dynamic stack | static size; dynamic stack with a launch-given size | dynamic stack without one | |
| `kernarg_size`, group / private segment sizes, wave size: descriptor vs metadata | | disagreement (except a 0 descriptor `kernarg_size` from older objects) | |
| `.reqd_workgroup_size` | launch check | block ≠ it | |
| `.uniform_work_group_size: 1` | launch check | a non-uniform launch | |
| arg kinds `image`, `sampler`, `pipe`, `queue` | | any | |
| `dynamic_shared_pointer` | LDS offset assigned after static LDS with `.pointee_align` | | |
| `WG_RR_EN`, `FWD_PROGRESS`, `GLG_EN`, `INST_PREF_SIZE`, `MEM_ORDERED` | | | yes |
| `WGP_MODE` | the scope model's L0 sharing for workgroup-scope acquires (documented assumption: WGP mode on gfx1201) | | |
| always-present descriptor fields: `GRANULATED_WAVEFRONT_SGPR_COUNT`, `PRIORITY`, rsrc2 bits 13–14, `kernel_code_entry_byte_offset` | entry offset used; the rest recorded | `GRANULATED_LDS_SIZE` ≠ 0 | yes |
| any other **descriptor bit** | | refused, naming the bits | |

**Metadata keys** are read against an explicit allow-list of known keys, each
marked modelled or informational (`.sgpr_spill_count`, `.vgpr_spill_count`,
`.agpr_count`, `.kernarg_segment_align`, `.language*`, `.workgroup_size_hint`,
`.vec_type_hint`, `.device_enqueue_symbol`, `.uses_dynamic_stack`; per
argument `.type_name`, `.access`, `.actual_access`, `.is_const`,
`.is_restrict`, `.is_volatile`, `.pointee_align`, `.address_space`, …). An
unknown key is a non-fatal finding, not a refusal; only the fields named
"refused" above refuse a load.

### 5.6 Arguments and the kernarg segment

The table is the metadata's `.args`. The ABI is keyed by `amdhsa.version`:
code-object v4 has no block-count / group-size / remainder arguments and
reads `blockDim` from the dispatch packet; v5 and v6 add the hidden table.

| Hidden kind | ABI size | Filled with |
|---|---|---|
| `block_count_{x,y,z}` | 4 | workgroups per dimension |
| `group_size_{x,y,z}` | 2 | block size per dimension |
| `remainder_{x,y,z}` | 2 | work-items of the partial last workgroup; 0 unless `grid_items=` (7.1) |
| `grid_dims` | 2 | 3: HIP's launches are 3-D (measured; the packet's setup is 3 too) |
| `global_offset_{x,y,z}` | 8 | 0 |
| `dynamic_lds_size` | 4 | the launch's dynamic LDS |
| `private_base`, `shared_base` | 4 | aperture high dwords |
| `queue_ptr` | 8 | the queue buffer |
| `heap_v1` | 8 | a heap buffer when `heap=` bytes are given; else a sentinel region |
| `printf_buffer`, `hostcall_buffer` | 8 | a distinct sentinel region each: any access is an `unsupported` finding naming the argument |
| `multigrid_sync_arg`, `default_queue`, `completion_action` | 8 | 0, as the runtime gives a launch that is not cooperative, enqueues nothing and signals nothing (measured) |
| `none`, `tool_correlation_id` | as declared | 0 |

A hidden argument whose `.size` is not the ABI size, or an unknown kind,
refuses the load. The kernarg buffer is allocated rounded up to 16 bytes plus
a readable, poisoned tail, as the runtime does, so widened scalar loads over
padding read poison instead of faulting. The whole segment (explicit and
hidden) is written before preload copies from it.

## 6. thin's own kernels this round

### 6.1 What stays

- `codegen` keeps writing the complete manifest (symbol, kernarg_bytes, lds,
  wgsize, wgy, vgpr, agpr, sgpr, args with offset / bytes / kind and all
  extras, build, resident, mix, notes, grid, phases, max_grid, needs, and the
  verify branches' `lds_epochs` when they land). `Kernel.manifest` is the same
  complete record.
- The manifest stays where it is: the last line of the stored `.s`, beside the
  code object; the store format is unchanged.
- **thin's code-object bytes do not change** (`sha256(co)` stays), with one
  exception: preload kernels gain the compatibility block (6.4). No shipped
  kernel uses preload; only golden-test programs change.

The unmerged verify branches read, from the manifest: `symbol`,
`args[*].offset`, `.bytes`, `.kind`, `.lo`, `.hi`, `.multiple`, `.owned`,
`wgy`, `wgsize`, `max_grid`, `kernarg_bytes`, `lds`, `lds_epochs`; and bind
verdicts to `sha256(co)`. All of these stay exactly as they are, so their
reads keep working with no change on either side; this design does not
depend on those branches.

### 6.2 Cross-checks

When the loader builds a spec from a thin code object with its manifest, it
checks, refusing a mismatch:

| Manifest | Code object |
|---|---|
| `symbol` | kernel symbol |
| `kernarg_bytes` | descriptor and metadata kernarg size |
| `lds` | `group_segment_fixed_size` |
| `vgpr`, `agpr`, `sgpr` | metadata counts (and `vgpr` ≤ granulated count) |
| `wgsize` | `.max_flat_workgroup_size` |
| `wgy` | `ENABLE_SGPR_WORKGROUP_ID_Y` |
| preload dwords | `KERNARG_PRELOAD_SPEC_LENGTH` |
| args' offsets and sizes | each in bounds of the kernarg size, pairwise non-overlapping, naturally aligned (metadata has one blob); padding is poison |

Argument kinds (`ptr` / `i32` / `u32` / `u64` / `f32`), ranks arrays, divisor
triples and owned buffers have no metadata counterpart this round; they come
from the manifest.

### 6.3 Path

`EmulatedDevice.load` builds the spec from the code object (+ manifest) and
runs it; the `.s`-to-`.text` encoding check and the emulation of text go. Its
block and grid limits go with them. `bind` / `Bound.kernarg` and `gpu.run`
keep packing from the manifest records (unchanged), so the GPU launch path,
cooperative launch included, is untouched this round. `thin.check` and
metron's emulated runs follow through the emulated device.

### 6.4 Preload compatibility block (CDNA)

thin's CDNA writer, for `preload > 0`, emits first: loads of the preload
dwords from the kernarg pointer into their SGPRs, `s_waitcnt lgkmcnt(0)`,
`s_branch` to byte 256, and padding to 256 bytes; the body follows. The
preload SGPRs start at `s2`, and `s_load_dwordx2/x4/x8/x16` need aligned
destinations, so the loads are split as LLVM's prologue splits them
(`s_load_dword` / `x2` / `x4` … at aligned destinations, never a naive
`s_load_dwordx4 s[2:5]`). The block shifts every body offset by 256: the
listing map and the regenerated golden data account for it. With
firmware that preloads, execution starts at byte 256 with the SGPRs already
set; without it, the block loads them. **Effect on real hardware today:** no
thin kernel on hardware is affected — preload appears only in golden-test
programs (`tools/golden/dsl_memory.py`, `passes_programs.py`), never in
`thin.lib`, the examples, metron or a hardware test. On firmware with
preload support those programs would start in the middle of their body; with
the block they are correct either way.

### 6.5 Deferred to a separate, later step

Real `.args` metadata for thin's kernels (with `.type_name` spellings parsed
back strictly, ranks / divisor / owned mapping, `.reqd_workgroup_size`,
`.language` revisited, `amdhsa.version` reconciled), the cooperative launch
passing one pointer per argument with a GPU test, a store-format bump
coordinated with the verify branches' `FORMAT = 3`, and `Kernel.spec`
replacing manifest reads where it helps. Not in this round.

### 6.6 Test programs

The emulator's unit and golden tests keep a text entry,
`LaunchSpec::_from_text(text, resources)` (test-only: underscore in Python,
`#[doc(hidden)]` in Rust). It builds a synthetic descriptor with thin's writer
defaults and runs **the same** descriptor → `EntryState` builder, so tests
exercise the real entry path. `load_kernel`, `load_program`, `Machine.run_wg`
and `Cluster(text, man, ...)` stay public as test conveniences on top of it.

## 7. One launch API

### 7.1 Rust

`Cluster::new(spec: &LaunchSpec, launches: Vec<Launch>, options)`,
`Launch { rank, grid: [u32; 3], block: [u32; 3], grid_items: Option<[u32; 3]>,
kernarg, dynamic_lds, packet }`.

- The whole 3-D grid runs, in (x, y, z) dispatch order; every scheduling
  knob kept; ranks kept. `Machine::run_wg` remains the engine.
- `grid` counts workgroups (HIP's and `Bound`'s convention). `grid_items`
  (HSA's work-item count) is accepted for non-uniform launches; it sets the
  remainders and the partial last workgroups, and is refused for a
  `.uniform_work_group_size: 1` kernel.
- Launch checks, each a `launch` finding: block ≤ 1024 work-items and
  ≤ `.max_flat_workgroup_size`, = `.reqd_workgroup_size` when present; static
  + dynamic LDS ≤ the target's; registers within the target; grid × block
  < 2³² per dimension (the packet's u32 `grid_size`); on gfx1201 grid y and
  z ≤ 65535 (16 bits in TTMP7); the workgroup resident at once on the unit
  that holds it (a WGP's SIMDs, a CU's in CU mode), its waves spread evenly:
  per SIMD, waves × the allocated VGPRs within a lane's file and waves within
  the wave slots (the hardware aborts the queue on a dispatch that does not
  fit: measured for 1024 work-items × 216 VGPRs on gfx1201). Non-fatal: a
  2-D/3-D block on a kernel that enables fewer work-item id components.

### 7.2 Python

```python
from thin import emu

co = emu.CodeObject.read("kernel.hsaco")  # bytes, bundle or .s too
co.global_("table")[:] = ...  # data symbols (5.2)
spec = co.kernel("my_kernel")
run = spec.launch(
    grid=(gx, gy, gz),
    block=(bx, by, bz),
    args=[x, y, out, n],
    dynamic_lds=0,
    heap=0,
    grid_items=None,
    preload_firmware=True,
    sched=None,
    checks=None,
)
run.ok, run.findings, run.stats  # outputs written back in place
```

- `global_buffer` args: NumPy arrays, CPU torch tensors (DLPack), GPU
  tensors (copied to the host and back), `bytes`, or a byte count (zeroed).
  `by_value`: NumPy scalars by dtype; `int` by size with range checks;
  `float` into 4 or 8 bytes; `bytes` for structs. Mismatches are
  `LaunchError`s naming the argument.
- Views of one allocation share one emulator buffer at their offsets.
- Host bytes go in through the buffer protocol, without `tobytes()`.
- Write-back: arrays whose buffer pages were stored to are written back
  (page dirty bits, 13); a `read_only` argument (metadata `.access` /
  `.actual_access`) with a dirty page is a finding.

## 8. Structured findings

`EmuError` becomes `{kind, site, detail, message}`; the Python classes stay,
each carrying `.finding`; `Run.findings` also lists non-fatal ones. Origins
set `kind` and `detail`; the step loop fills `site` once.

| Category | Source | Fatal |
|---|---|---|
| `unsupported` | `EmuLimit`; load refusals; sentinel or poisoned runtime-field access | yes |
| `launch` | launch checks (7.1); preload block warning (non-fatal) | yes / no |
| `encoding` | VOPD legality (9.2): reported at load | no at load; **yes when the illegal instruction executes** |
| `hazard` | static hazard check (9.1); dynamic check, when on | no |
| `hazard_hw` | a register read inside the hardware's measured hazard bound, as executed (hazard-rules.md, "Hardware bounds") | yes |
| `out_of_bounds` | past a buffer, unmapped, read-only segment, LDS / scratch past size | yes |
| `lds_race` | as today | yes |
| `global_race` | 12: a definite race (no happens-before edge possible), or a race under HB | yes |
| `global_race_unverified` | 12.1: a cross-workgroup conflict base mode cannot decide ("needs happens-before"), collapsed per instruction pair; today's stale reads served | no |
| `missing_wait` | `RegisterInFlight`, counter misuse | yes |
| `uninitialized_read` | poison used where it matters | yes for thin's kernels; non-fatal for external code objects until the false-positive rate on the whole-kernel bundle is measured |
| `deadlock` | no progress, barrier mismatch | yes |
| `limit` | `max_ins`, stall budget | yes |
| `same_address_store` | report mode (11) | no |
| `buffer_range_short` | report mode: a buffer access past num_records inside its allocation | no (a warning) |
| `ipc_policy`, `scope` | as today | yes |

`site`: image offset, instruction index, text, listing line, rank, launch,
workgroup (x, y, z), wave, lanes. `detail`: address, buffer or segment
(name, index, offset), bytes, and for races the other party.

### Continuing past fatal findings

A fatal finding stops the launch, so the first one hides any after it in the
same kernel. `launch(checks={"fatal": "continue"})` goes past the fatal
findings whose effect is undefined state (`missing_wait`, `out_of_bounds`,
`uninitialized_read`, `lds_race`, `global_race`): each is recorded once per
(kind, instruction) in `Run.continued` (executions in
`reports["continued_counts"]`, at most 1000 distinct), the run is `tainted`,
and what the finding leaves undefined is poisoned rather than guessed:

- a register touched while a load into it is in flight: the load lands then
  (a legal timing) and the overlapping registers become `POISON` before the
  instruction, and also after it where it writes them (the load may land
  after the write);
- a raced LDS read: its result is `POISON`; a raced LDS write: its bytes take
  the poison pattern (`POISON`'s bytes, byte `j` being byte `j % 4`);
- any other such instruction is skipped: its destination registers become
  `POISON` (an LDS DMA load has none: it names its address register first)
  and its store is not done. A skipped memory op still counts on its wait
  counter, as it would on the GPU, so the waits after it retire the same ops.

Deadlocks, limits and what the emulator does not model still stop the run.
`{"fatal": "assume"}` records the same findings but assumes the program right
where it can (the in-flight load lands as if waited for, a raced LDS access goes
ahead unpoisoned; a skipped instruction's destination is still `POISON`): poison
is sound but cascades, an address built from it making every later access out of
bounds, and "assume" shows the findings independent of the first one.
Poison then shows downstream: an address built from it is out of bounds, a
value read from it is a NaN in f32, bf16 and f16.

Fresh memory can be poisoned the same way, so that a kernel reading bytes no
one wrote shows it in its results: `launch(fresh="poison")` for the buffers
passed by their size, `Memory.alloc(fill="poison")`, and `thin.emu.poisoned(shape,
dtype)` for host arrays (outputs, scratch). Tests: `tests/test_emu_continue.py`.

Two warnings about global buffers, not fatal. With `checks={"buffer_range":
"report"}`, a buffer access past its descriptor's num_records whose address still
lies in the allocation that starts at the descriptor's base, within the size
asked for, is a `buffer_range_short` finding, once per instruction: legal (a read
gives zero, a write is dropped), but usually a size truncated to 32 bits or
computed short. A descriptor over part of an allocation (a slice, one expert's
rows) masks by its range on purpose and is not reported, nor is an allocation's
rounding up to 16 bytes; a kernel that pads by reading past an exact logical size
of a whole allocation still is. And a fresh buffer (one
passed by its size, an argument named in `launch(unwritten=[...])`, or
`Memory.alloc(fresh=True)`) tracks which of its bytes were written (by the host or
a kernel, paged: untouched pages cost nothing): a kernel's first read, a load or an
atomic, of a byte nothing wrote is an `uninitialized_read` finding, once per
instruction and buffer. Tests: `tests/test_emu_buffer_checks.py`.

The kernel's entry is checked at load before anything else in the descriptor:
the descriptor's address plus its `kernel_code_entry_byte_offset` must be the
kernel's function symbol, 256-byte aligned; otherwise the load is refused,
naming where the GPU would start.

## 9. Static checks on loaded code

### 9.1 Hazards

thin's per-target hazard model already decides, for a program in IR form,
what each instruction needs (`thin_passes::hazards::needs`) and whether a
program needs nothing more (`hazards::clear`); the independent wait checker
checks waits. For a loaded code object:

1. `thin-lift` rebuilds the decoded functions into an IR program over
   physical registers (`program::unrender`), with control flow from branches
   and resolved calls;
2. the hazard engine runs over it path-aware (it joins states over the CFG,
   as in compilation); every instruction whose need is not met by the
   `s_nop` / `s_wait_alu` / `s_delay_alu` already in the stream is a `hazard`
   finding (instruction, rule, the producer, the states missing);
3. the independent wait checker runs too; a missing wait it proves is a
   `missing_wait` finding, statically.

A function lift cannot rebuild (unknown indirect call, unresolved transfer)
gets an `unsupported` "not checked" finding — never "hazard-free". The same
honesty rule holds per instruction: thin's hazard tables were written for the
instructions thin emits, so an instruction the target's model has no entry
for (common in LLVM output: MFMA, transcendental and DPP hazards on
gfx942/gfx950) is "not checked" at that instruction, never a silent pass.

**Oracle and gate.** LLVM inserts its own `s_nop` / `s_delay_alu` /
`s_wait_alu`, so on the whole-kernel bundle (14.2) and the gfx950 sample the
expected result is **zero `hazard` findings on LLVM-compiled code**. Each
finding is either an LLVM bug (worth reporting) or a thin rule error (into the
9.3 table). This free differential test is step 6's gate.
*Static check implemented* (`thin_lift::hazard_check`, `KernelSpec.hazards()`):
the decoded code (lenient, dual issues as their two operations) lifted
for analysis (`unrender_lossy`), the hazard model run path-aware over it.
The gate holds on the whole-kernel bundle: 39 LLVM kernels, 0 `hazard`
findings; the differences found on the way are in
[hazard-rules.md](hazard-rules.md), as is the gfx950 sample's state.

**Dynamic check**: the same rules run per wave on the executed trace in the
emulator (states from the instructions as they issue, real EXEC), which
catches hazards on paths the static join merges conservatively and confirms
static findings on a real path. Its cost should be small: a per-wave,
per-instruction check of register defs and uses against a short ring of
recent instructions (wait-state windows are a few instructions), beside the
32 or 64 lane operations of emulating the instruction itself. That is to be
measured, not assumed: on implementation, the overhead is measured on several
large kernels (whole-kernel bundle, thin's GEMMs) and recorded here; the
check is **on by default if the overhead is below about 10–15 %**, opt-in
(`checks={"hazards": "dynamic"}`) otherwise. Whatever the default, it is
always on in the hunt driver's schedules, for the functions or instructions
the static check marked "not checked" (restricted to them), in the
whole-kernel bundle runs and in a CI sample of thin's own kernels.
*Dynamic check implemented* (`thin_lift::hazard_check::dynamic`,
`launch(checks={"hazards": ...})`): each wave keeps a ring of the
instruction indices it issued and their rolling hash; at a watched
instruction a window not seen before is kept (one hash lookup). After the
run each distinct window is replayed as straight-line code (a branch as the
wait state it takes) through the same foreign-code model, judging only its
last instruction; a producer older than the window (64 instructions, more
where a rule reaches further) is not seen, and EXEC is not consulted (the
rules do not depend on it). The static check is a may-analysis over every
path, so an instruction it passes needs nothing on any executed path: by
default (`"auto"`) only the instructions it flags are watched, and the
dynamic check says which of those are hazards on a path the launch took.
Measured (wall time of the launch, this machine): with nothing flagged
(thin's gfx950 and gfx942 GEMMs, 16–53 k wave instructions; the 52
whole-kernel bundle cases) +0 %; the SGPR-hazard probe loop, every
iteration through a flagged instruction, +5 %. Watching every instruction,
for code the static check cannot rebuild (`"dynamic"`), costs a fixed
~0.2 ms per distinct window: +95 % to +230 % on those launches. So `"auto"`
is the default and `"dynamic"` is opt-in; `"off"` turns it off.

### 9.2 VOPD legality (gfx1201)

Checked after decode, per RDNA4 ISA §7.8 (hard rules: "the instruction does
not function if these rules are broken"), each an `encoding` finding:

- OPX must not overwrite a source of OPY (OPY may overwrite OPX's sources).
  Not checked: LLVM emits such pairs, and gfx1201 reads both operations'
  sources before either writes (measured), so the pair runs as two
  operations with Y first; a pair where each reads the other's destination
  is refused at load;
- destination VGPRs: one even, one odd (the encoding forces it; checked for
  text input);
- SRC0X / SRC0Y in different VGPR banks (VGPR % 4) unless the same VGPR and
  size; likewise VSRC1X / VSRC1Y; with the exceptions: `FMAMK`'s S1 uses the
  SRC2 port, and `V_MOV_B32` as OPY uses SRC2 when OPX is also a mov;
- when both operations use SRC2 (`FMAMK` second input, `FMAC` and
  `DOT2ACC_*` destination), one SRC2 even and one odd;
- operand classes: VSRC1 a VGPR; at most one SGPR per operation, at most two
  SGPRs in the pair, or one SGPR and one literal, or one shared literal; SCC
  and EXEC as data count as one SGPR; `V_CNDMASK_B32`'s VCC counts as one;
- no DPP; wave32 only.

The rules match LLVM (`VOPD_VGPR_BANK_MASKS = {1, 3, 3, 1}`: destination
parity, src0/src1 by VGPR % 4, src2 parity) and are pinned by a differential
test against `llvm-mc` / LLVM's operand-legality check; every VOPD thin's own
scheduler emits must pass.

*Implemented.* The differential (`tools/vopd_llvm.py`, 2648 random pairs
llvm-mc 22 disassembles) agrees except where noted: SGPRs count by distinct
register (one both halves read, and two cndmasks' VCC, count once); one VGPR
both halves read on the SRC0 or SRC1 port is legal, as the guide's "or be
the same VGPR and same sized operand" says (its sub-bullets restate the
bank rule without that exception). LLVM agrees from May 2026: its code
generator allows it on GFX12 since `c510ee553e20` ("VOPD: AllowSameVGPR on
GFX12", "the hardware allows this"; before, only gfx1250) and its
assembler since `12e784083f9c`; llvm-mc 22.1 predates both and refuses it.
LLVM's VOPD pairing (`df10cc9b0566`) treats such a pair as taking more than
one cycle to issue and refuses it when one half depends on the other (in
its code: OPY reading OPX's destination, the order LLVM otherwise allows
for one-cycle pairs); thin's checker follows: such a pair is an `encoding`
finding. An
LLVM 23 compiled layernorm kernel in the whole-kernel bundle has one and
gives the emulator's outputs on gfx1201: consistent, not the basis. A pair whose halves each read the other's destination is refused
at load as not modelled (no order runs it as two operations). The bundle's
38 LLVM kernels load with no `encoding` finding. An illegal VOPD is a kernel bug, not an emulator
limit: an `encoding` finding, non-fatal at load (a kernel whose illegal VOPD
sits on a path not taken still runs) and **fatal when it executes**, since
hardware "does not function correctly" and continuing would invent
semantics. `checks={"vopd": "run"}` executes it as if legal, for exploration,
and marks the run tainted.

*gfx950 findings on foreign code, cross-checked* (the external corpus's
hunt: its dynamic findings fall in four classes; LLVM `GCNHazardRecognizer` at
`33df562c`, CDNA4 ISA guide):

| Class | thin | LLVM | CDNA4 guide | Kept |
|---|---|---|---|---|
| SALU writes M0, then an LDS DMA (`buffer_load … lds`): 1 state | 1 | 1 (`hasReadM0LdsDmaHazard`, GFX9; LDS buffer loads count as VALU) | 1 (SALU writes M0 → LDS add-TID, buffer LDS, global/scratch with LDS) | yes |
| XDL reads a VGPR as SrcC, a VALU writes it: passes − 1 | 3 / 7 / 15 | same (`…ReadVgprVALUWarWaitStates`) | 1 / 3 / 7 / 15 | yes |
| the same, a DS load writes it | passes − 1 | same (VMEM and DS defs too) | lists VALU writes only | yes |
| SrcC partly overlapping an older MFMA's result that a newer MFMA rewrote whole | the older's overlapped-SrcC states | 0: only the newest def counts | silent | yes (not agreed) |

The first three are hazards in the kernels as LLVM and the guide state
them; the last may be a false finding of thin's checker, kept until the
guide or a probe settles it. No rule changed; thin's code generation is
unchanged.

### 9.3 Cross-check of thin's gfx1201 hazard rules

thin's `thin-targets/src/gfx1201/hazards.rs` (the `s_wait_alu` SGPR
hazards, the VALU hazards, delay hints; no wait-state rules) is compared rule
by rule with the reviewed hazard registry of the formal ISA model (its
GFX12 hazard predicate, already differentially tested against LLVM's
`amdgpu-wait-sgpr-hazards` pass, and the proof checker's hazard
assumptions). Deliverable: a table in `docs/dev/` listing every rule on
either side, each difference resolved with an RDNA4 ISA citation (and
hardware evidence where the formal side has it), and the fixes to thin with
golden cases. Known items to settle: `GLOBAL_*` (FLAT) not clearing SGPR
hazards while SMEM / BUFFER do; `V_PERMLANE*` right after `V_CMPX*`
(§7.2.8); EXEC = 0 VALUs; expert scheduling mode inputs.
*Settled* in [hazard-rules.md](hazard-rules.md): thin, LLVM and the formal
model agree on the permlane rule (only the guide's "e.g. V_NOP" differs) and
on EXEC = 0; code that may enter expert scheduling mode is "not checked";
no codegen change.

## 10. Float mode

Per wave, `MODE` holds `FP_ROUND` and `FP_DENORM` (f32; f16/f64),
`FP16_OVFL`, and where the target has them `DX10_CLAMP` and `IEEE`;
initialised from rsrc1, changed by `s_setreg*` on MODE, `s_round_mode`,
`s_denorm_mode` (gfx1201); `s_getreg` reads it.

- **Rounding core.** An integer softfloat core (sign, exponent, wide
  significand, sticky bit) rounds every result for all formats and the four
  modes, so subnormal products and residuals are exact (TwoSum / TwoProduct
  are not, below the normal range). f64 fma's 128-bit path is the model.
- **In MODE scope** (per RDNA4 ISA §7.2.4, §13.2 and the MODE table): VALU
  float arithmetic (VOP1/2/3/3P, f16/f32/f64, packed); float↔float and
  int→float conversions (`v_cvt_f32_u32` above 2²⁴ rounds per MODE); compares
  other than `_class` (input flush only); min / max (input control only);
  SALU float ops on gfx1201 (`s_add_f32`, `s_fmac_f32`, `s_cvt_*`) once
  emulated; **LDS float atomics on gfx1201**: DS `ADD_F32`, `PK_ADD_F16/BF16`
  flush inputs and outputs per MODE, DS float min/max and compare-swap use the
  input control only, the 64-bit LDS adder never flushes; round mode never
  applies to LDS or memory atomics.
- **Out of MODE scope**: global and FLAT-routed atomics; `OMOD` ≠ 0 flushes
  output denormals regardless of MODE (and −0 × OMOD = +0); always-flush ops
  (`FMA_DX9_ZERO_F32`, `CUBE*`, `EXP_F32`, `LOG_F32`, `RCP_F32`,
  `RCP_IFLAG_F32`, `RSQ_F32`, `SQRT_F32`, `COS_F32`) keep their measured
  approximations, whose behaviour under non-RNE modes comes from probes, not
  the core; `DOT2_F16_F16`, `DOT2_BF16_BF16` always RNE, the latter flushing
  all denormals; FP8/BF8 conversions (SR variants and saturation as
  specified), `pk_bf16` conversions stated per op.
- **FP16_OVFL**: overflowed f16 results clamp to ±MAX ("regardless of round
  mode, while still preserving true INF values"). Implemented for the f16
  add / sub / mul / fma (scalar and packed), the conversions to f16 and the
  fp8 / bf8 conversions; another f16-result op is refused while it is set.
- **Tininess**: whether a result that rounds up to the smallest normal is
  flushed is settled by a probe, not assumed.
- **WMMA / MFMA** keep their measured models; the probe set runs gfx1201
  WMMA/SWMMAC under each `FP_DENORM` setting, and any dependence found is
  modelled. gfx942/gfx950 MFMA: provisional, out of scope.
- **Oracle**: the existing independent exact-rational float oracle (all four
  rounding × four denormal modes, min/max, `FP16_OVFL`) supplies the
  golden cases; f64 cases within 2⁻¹⁰⁰⁰ of zero are included on purpose.
- thin's kernels are unaffected: the writer sets denorm 3 / round 0, which is
  what the emulator does today.

*Implemented on gfx1201 and CDNA* (`thin_emu::machine::fmode`, every launch
on a target whose `Hooks::float_mode()` says its MODE layout is known; a
launch starts from the descriptor's FLOAT_MODE, a DSL launch from the
defaults).

*CDNA (gfx942, gfx950)*, from the CDNA 3/4 ISA guides (not measured): MODE's
layout is gfx1201's (6.4: FP_ROUND [3:0], FP_DENORM [7:4], per format bit 0
keeps input denormals, bit 1 output ones), and the VALU float ops are "IEEE
compliant, supports denormals, round mode" — the rounding core above, with
gfx1201's measured tininess. Per op: the packed f32 ops (`v_pk_add/mul/fma_f32`,
op_sel / op_sel_hi / neg_lo / neg_hi) and the DPP f32 add / sub / mul run under
the f32 fields; `v_cvt_pk_f16_f32` rounds by MODE (f32 input field, f16 output
field, FP16_OVFL clamp); f32 to bf16 takes the f32 input field (a kept input
under a flushed output is refused); f16 to f32 depends on the f16 input field
only; `v_max3/min3/med3_f32` flush their inputs for the comparison; the
division steps (`v_div_scale/fmas/fixup_f32`) and `v_rcp/rsq/sqrt/exp/log_f32`
flush inputs and results (round modes refused for the division steps); MFMA
and SMFMAC ignore MODE ("Ignores Denorm Control from MODE and keep Input/Output
Denorms", RNE), except `V_MFMA_F32_*_F32`, which honours it for A and B and is
refused under a flushing mode. Any other float op under a non-default MODE is
refused, not run with denormals kept.
The descriptor's FLOAT_MODE, `s_setreg*` of MODE[7:0], `s_round_mode` and
`s_denorm_mode` set the wave's MODE. Measured over every MODE[7:0] on a
gfx1201 GPU (a probe of 33 VALU ops, the f16 WMMA and LDS and global f32
atomic adds, 256 lanes of special and random values per mode; the emulator
now gives the GPU's bits for all of them) and confirmed by the 24
denormal-flush instruction captures:

- one rounding from the exact value in the op's mode (f32 ops by MODE[1:0];
  f16 and f64 by MODE[3:2]; a conversion by its result's format);
- input flush by the source format's field, output flush by the result's;
- **tininess after rounding at full precision with an unbounded exponent**:
  a result the denormal grid rounds up to the smallest normal is flushed;
  one just below the smallest normal that rounds to it at full precision is
  kept;
- an exact zero sum is −0 only toward −∞; a NaN follows the machine's NaN
  rules on the flushed sources (an fma's invalid product, a flushed
  denormal times ∞ included, gives the default NaN even with a NaN addend);
- `v_rcp/rsq/sqrt/exp/log_f32` keep their approximations, inputs and output
  flushed by MODE, no round mode; `v_dot2_f32_f16` and the f16 WMMA do not
  depend on MODE; `ds_add_f32` flushes inputs and result by the f32 field
  and never applies the round mode; global float atomics ignore MODE.

The rounding core is an integer significand (u128, an addend wholly below
the result's precision kept as a sticky bit); with MODE at its default the
machine's own arithmetic runs unchanged. A float op whose MODE effect is not
modelled yet, under a MODE that touches its formats, is an `EmuLimit`;
`fma_mix` f16 results, f64 compares and min / max, DPP / SDWA / clamp forms
are among them. Golden cases: `tests/data/emu/float_mode_gfx1201.json`
(26 modes × 32 lanes of the GPU's results), `tests/test_emu_float_mode.py`.

## 11. Same-address lanes in one store

Measured on gfx1201: when several active lanes of one `global_store_b*` or
`ds_store_b*` (b8–b128) write the same bytes, each byte takes the highest
active lane's value; no tearing, deterministic, and overlapping addresses
follow the same rule per byte, aligned or not. The emulator makes it a rule:
plain, DMA-to-LDS and scratch stores resolve per byte to the highest active
lane, also when the store lands later from the flight queue; atomics apply
every lane. `checks={"same_address": "report"}` adds a non-fatal
`same_address_store` finding where lanes write different values. gfx942 and
gfx950 use the same rule, provisional.

*Implemented.* The stores apply lanes in ascending order, so each byte, and
its tags, end as the highest active lane's; the flight model keeps the
bytes' previous values, so a stale read is served the value before the
store. DMA to LDS and scratch cannot collide within one instruction (an
address per lane, private per lane). `ds_store_2addr` follows the same order
(a lane's second address after its first), not measured.
`launch(checks={"same_address": "report"})` adds one `same_address_store`
finding per store instruction whose lanes write different values to a byte
(site lanes: those lanes; detail: the buffer, or none for LDS, and the
offset). Tests: `tests/test_emu_same_address.py`,
`lanes_storing_one_address_leave_the_highest_active_lanes_bytes_and_tags`.

The float atomic adds (global and buffer `add_f32`, packed f16 / bf16, LDS
`add_f32`) call `thin_emu::machine::AtomicHook` when a machine has one
(`Machine.atomic_hook`): per lane, the memory's old bytes and tags, the
source's, and the new bytes; tags it returns replace the machine's. No cost
without a hook.

## 12. Global-memory races

Off by default (cost); `checks={"global_races": "base" | "hb"}`. Both share
a lazily paged per-byte shadow (pages created on first access, as for tags).

### 12.1 Base: barrier epochs within a workgroup

Per global byte: the last writer (workgroup, wave, epoch, instruction,
whether atomic) and a reader summary since that write (one reader identity
plus "more than one" flag per workgroup scope). Scalar loads of global memory
(`s_load`, `s_buffer_load`) are plain reads in the shadow: the scalar cache is
not coherent with vector stores, so a cross-wave scalar read needs its own
invalidate (a classic bug class).

**Inside a workgroup**, a later access is ordered after an earlier one of
another wave when a barrier lies between them **and** the earlier access had
completed before it (a store's store counter, `s_wait_storecnt` / `vmcnt` on
CDNA; a load's load counter; waited before the barrier) **and**, for a read on
gfx1201 in WGP mode (which thin writes, 5.5), the reading wave executed a
`global_inv` of scope ≥ SE after the barrier: the waves of one workgroup can
sit on the two CUs of a WGP, each with its own L0 (AMDGPUUsage, GFX12
workgroup-scope acquire). CU mode (`WGP_MODE = 0`) does not need it. A scalar
read likewise needs the scalar-cache invalidate.

**Across workgroups** nothing orders accesses in base mode except kernel and
rank boundaries, so conflicts are split by certainty with one cheap flag per
wave epoch ("has issued a release- or acquire-capable operation since the
epoch began": an atomic or fence sequence of scope ≥ agent):

- if the writer issued no release-capable operation after its access and the
  other side no acquire-capable operation before its own, no happens-before
  edge can exist in any interleaving: a **definite race**, a fatal
  `global_race` even in base mode (this catches unsynchronised overlapping
  writes from different workgroups: tiling and bounds bugs);
- otherwise it is undecided ("needs happens-before"): a non-fatal
  `global_race_unverified`, collapsed per instruction pair, so flag-based
  communication (thin.lib's cross-workgroup code) does not flood the report.

Atomic-atomic pairs are never reported; equal-value writes pass by default
and are reported in strict mode, as for LDS.

*Implemented* (`thin_emu::machine::grace`, `launch(checks={"global_races":
"base"})`; revised after review, see 12.3). Each executed memory instruction
of a wave is an access; a wait that retires it records the barrier position
(12.3) at which it completed (a scalar load: at a KM wait of 0; every
counter at `s_wait_idle`). Per byte a paged shadow keeps the set of writes
and the set of reads (one per wave) not known to be ordered before a later
write; an exempted write (equal value, possibly atomic) keeps its
predecessors. A read unordered with a write but ordered after a later write
of the same value to the byte reads that value either way: undecided, not
definite. Ordered: sequential launches of a rank; within a workgroup a
barrier after the earlier access's completion (its wave's signal) and
before the later one (its wave's wait), and, for a read after a write, the
reader's cache seen past after it (`s_dcache_inv` for a scalar load; in
WGP mode `global_inv` of scope SE or wider, or the load itself of scope SE
or wider; nothing in CU mode or on gfx942 / gfx950). Atomicity: an RMW is
atomic; a plain load or store of at most 8 bytes a lane is *possibly
atomic* (LLVM lowers atomic loads and stores to plain instructions), unless
`checks={"plain_accesses": "data"}`. Two RMWs of one width never race within
an agent (they execute in the L2's atomic units, RDNA4 1.2.3); a conflict
whose sides could both be atomic at scopes covering both waves is
`global_race_unverified`. Definite (fatal `global_race`): otherwise, when
neither side is an RMW and no synchronising operation (an RMW, a cache
write-back / invalidate, a possibly atomic store of agent scope or wider)
followed the earlier access in its wave (within the workgroup) or in any
wave of its workgroup (across workgroups: a barrier can hand it to another
wave that releases). `s_dcache_inv` decodes and runs on gfx1201. Tests:
`tests/test_emu_global_races.py`, `tests/test_emu_memory_model.py`, `grace`
unit tests.

### 12.2 Scoped happens-before

Vector clocks per wave (FastTrack-style epochs on the shadow: a write epoch
and a read epoch or read clock per byte). Synchronization edges:

- **barriers**: as in 12.1, within the workgroup;
- **release / acquire**: classified from the instruction stream per the
  AMDGPU memory model code sequences — on gfx1201, a release at scope S is a
  `global_wb scope:S` (where required) plus `s_wait_storecnt 0` /
  `s_wait_loadcnt 0` before a store or atomic carrying scope S; an acquire is
  an atomic or load at scope S followed by its counter wait and
  `global_inv scope:S`; on CDNA the corresponding `buffer_wbl2` / `buffer_inv`
  with `sc0`/`sc1`/`nt` bits; fences as the same sequences without the access;
- **reads-from on synchronization locations**: an acquire reading a value
  written by a release joins the releaser's clock into the acquirer's, if the
  scopes include both (workgroup scope: same workgroup; agent scope: the
  device; system: all ranks);
- **kernel boundaries** and the cluster's rank launch order.

Every plain access is checked against the shadow: a conflicting access not
ordered by happens-before is a fatal `global_race` (reporting both
instructions and the missing edge — e.g. "the flag read at 0x1c0 is not an
acquire at agent scope"). Atomics are synchronization accesses outside the
data set. The DRF-SC argument below holds only as far as every access is
classified: vector and scalar loads and stores, LDS-DMA writes, scratch
(private, never shared) and FLAT accesses routed to LDS each have their
class; an access the classifier cannot place is an `unsupported`
"unclassified access" finding, never treated as plain.

The mapping from instruction bits to (kind, scope) comes from the formal
gfx1201 memory model's trusted core and its LLVM GFX12 table instantiation;
CDNA from AMDGPUUsage's GFX942 tables, provisional. **Why this is enough:**
by the DRF-SC theorem of that model, a run with no race under scoped
happens-before has only sequentially consistent behaviour, so the emulator
need not simulate weak memory for race-free runs, and for racy runs it
reports the race. **Limit:** only the synchronization order observed in this
run is checked; another interleaving may read from a different release and
expose a race this run did not. The hunt driver's schedules address that in
part. The existing flight model (flag-first adversary) remains as a separate
`stale_reads` mode and is folded into HB where they overlap.

*Implemented* (`thin_emu::machine::grace`, `launch(checks={"global_races":
"hb"})`), revised after review (12.3). It checks an observed trace at the
ISA level: completion (counter waits), cache write-back and invalidate, and
the scopes the instructions name. It is a bug finder: a clean run shows
that this trace, under the emulator's inputs, schedule and reads-from
choices, has no race it can decide; it does not establish race freedom
(DRF-SC above needs every access classified, which the ISA bits cannot do).

- **Clocks.** Each wave of each launch has a vector clock; each access
  advances the wave's own component. A component is a clock with *holes*:
  a snapshot covers the wave's accesses up to it that had retired, so an
  older load still out does not hide a retired store. A rank's later launch
  starts from everything its earlier launches did.
- **Synchronisation scope** of an access: on gfx12 the scope field (CU: the
  workgroup in CU mode, the wave in WGP mode; SE: the workgroup; DEV: the
  agent; SYS: the system), as LLVM's GFX12 scope table maps syncscopes; on
  CDNA the rule's tables (an RMW: agent, `sc1` system).
- **Release.** A store or RMW that could be atomic, at workgroup scope or
  wider. It covers the wave's accesses retired before it and, where the
  scope needs a cache write-back (gfx12: system, `global_wb scope:SCOPE_SYS`;
  CDNA: agent `buffer_wbl2 sc1`, system `sc0 sc1`), only those a retired
  write-back of that scope issued after them; without one it reaches only
  the scope below. The release is recorded on each lane's chunk of bytes
  (offset and width) with the write that wrote it; an RMW over the same
  chunk continues its release sequence; any other write ends it.
- **Acquire.** A synchronising read (a possibly atomic load, or an RMW,
  returning or not) of a chunk all of whose bytes hold the write heading
  releases, at the same width: each release whose scope and the read's
  both cover the two waves joins once the read retired (its counter: an
  RMW without return on the store counter) and, unless the waves share an
  L0, a cache invalidate covering both followed (`global_inv` / `buffer_inv`
  of the workgroup in WGP mode, the agent across workgroups, the system
  across ranks). A scalar load ordered only by an acquire needs an
  `s_dcache_inv` after it, else it is undecided.
- **Barriers.** A barrier's clock is the join of its members' clocks at
  their signals; each member joins it at its wait.
- **Decisions.** An unordered conflict is a fatal `global_race` naming the
  missing edge, except: both sides could be atomic at covering scopes
  (undecided); within a workgroup both waves used LDS since (LDS-carried
  synchronisation is not modelled; undecided). Two RMWs of one width never
  race within an agent.

Not modelled (each is either undecided or a documented miss): LDS atomics
as flags and fence sequences carried through LDS; a VMEM-to-LDS DMA's LDS
destination in the global clocks; `global_wbinv` as one store-counted
operation (its write-back and invalidate are taken at issue); CDNA thread
group split mode; the flight model's stale reads as a reads-from source
(an acquire reads the newest write); mixed-width atomics on one object
(their conflicts are undecided, not exempt). Tests:
`tests/test_emu_memory_model.py` (the review's litmus programs, each correct
and broken), `tests/test_emu_global_races.py`, `grace` unit tests. Checked
without definite findings: the bundle's 60 cases, thin's gfx942 / gfx950
GEMMs (overhead about 10 %), and the test suite with the check forced on
(two deliberately racy test kernels fail).

### 12.3 Review of steps 8–11 and the split barrier

A review of the race checks (scale-mission `fv-docs/REVIEW-EMU-RACES.md`)
found, and this revision fixes: scope bits taken for atomicity and every
scoped write for a release (now: possibly atomic, undecided; releases need
completion and the scope's write-back); acquires not tied to the write
read (now: the chunk's last write, same width); one reader and one writer
per byte (now: sets); the split barrier completing at the waits (now: at
the signals; positions below); base mode's definite verdict after a
barrier relay (now: any wave of the workgroup's synchronisation counts);
scalar loads complete at issue; snapshots truncated at the oldest pending
access; launch order not transitive; `s_wait_idle` a no-op.

Barrier positions: a wave's position is `2 e` between its wait of barrier
`e - 1` and its signal of barrier `e`, `2 e + 1` between that signal and its
wait (gfx1201's split barrier). An access (or its retirement) at an odd
position is neither before nor after barrier `e`: `p` precedes `q` iff `q`
rounded down to even minus `p` rounded up to even is at least 2
(`machine::position`). A barrier generation completes when every live wave
signalled it; a wait returns once its generation completed (a wave may run
on past its signal and its wait while another has not reached its wait).
A wait with no signal of its wave before it is a deadlock; a signal other
than the workgroup barrier's (-1), or a second signal before the wait, is
refused (`limit`); a workgroup of one wave has no barrier. The flight
model's frontier and the barrier's clock are each wave's at its signal.
Limit: the LDS check keeps one position's covered reads per byte.

## 13. Memory footprint

Measured: tags eager at 8 bytes a byte; untagged data lazily zeroed until
written; a write adds the data plus a transient `tobytes()` copy.

- Tags become lazy 4 KiB pages: absent until a store writes a tag different
  from the page's implicit one (`mem_tag(index, offset)` for a tagged buffer,
  zero otherwise); reads of absent pages compute it.
- No `tobytes()`: host bytes via the buffer protocol.
- One dirty bit per 4 KiB page (write-back and the read-only check, with no
  snapshot copy).
- The flight model's kept previous bytes are bounded and counted in the same
  budget; the race shadow (12) has its own, opt-in budget.
- **Budget** (a test in `tests/budgets.toml`): emulator-added RSS ≤ 1.05 ×
  buffer bytes + overwritten tag pages, measured on a tagged 414 MB buffer
  written once and read by a kernel; the caller's own array is not counted.

## 14. Validation

### 14.1 Hardware captures (gfx1201)

1 617 469 cases over 358 instructions, captured on a gfx1201 GPU, each from a
probe kernel (inputs into registers, one instruction, outputs stored); probe
code objects come with the captures. Mostly ALU kinds (`vgen`, `sgen`,
`valu*`, `salu*`, `sopc`, `vopc`, …), plus single-wave data-path probes of
some loads, stores and atomics; all at the default MODE; none covers ordering,
waits, barriers or WMMA. A driver kept outside the thin tree loads each probe
code object through the new loader and compares every case bit for bit.

- The input generator is pinned; a regeneration mismatch aborts loudly.
- Each mismatch is emitted as a ready-to-commit golden case with its class
  (NaN payload, signed zero, denormal, rounding, other); fixed in thin, or
  adopted as measured behaviour, or documented as a deviation.
- A decode failure is a loader bug, not coverage.

### 14.2 Whole kernels and the runtime ABI against the GPU (gfx1201)

A bundle for the GPU machine: code objects, inputs, a runner, and sources
with build scripts. Contents:

- **ABI-dump kernel** (hand-written assembly): stores every initial SGPR up
  to user count + 4, `v0` per lane, TTMP6–9, `s_getreg MODE`, EXEC, every
  hidden argument and the 64-byte dispatch packet; run over a matrix of
  descriptors (each user-SGPR enable, workgroup info, X / XY / XYZ ids) and
  geometries (1-, 2-, 3-D; partial waves; blocks 48 and 100; grid y > 1 with
  only X enabled). The emulator must match bit for bit wherever hardware
  defines the value. This settles the entry state (5.4) and HIP's
  `hidden_grid_dims` empirically.
- **Compiled kernels** (clang's HIP front end and a tile-language compiler):
  ragged 1-D; 2-D / 3-D grids and blocks; partial waves; static and dynamic
  LDS with barriers (reduction, transpose, scan); global atomics with an
  order-independent result; softmax, layer norm (division), matmul (WMMA);
  `__constant__` tables and a non-inlined device function (5.2); scratch
  spills; one compiled with denormal flushing and one switching MODE at run
  time.
- **MODE probes**: each rounding float op, the LDS float atomics and
  WMMA/SWMMAC under all 16 MODE settings on edge inputs.

Locally every kernel runs on the emulator with the same inputs; outputs are
compared bit for bit (atomic results by value). Plus:

- **Schedule agreement**: every race-free kernel runs under every named
  schedule with identical outputs and no findings.
- **Mismatch tracing**: for each differing output byte, the image offset,
  wave and lane of its last writer (from provenance), and whether that
  instruction and its producers are covered by 14.1 — "`v_…` at 0x1a4,
  uncovered" instead of "kernel X differs".
- **Coverage report** with each run: the emulator's gfx1201 opcodes against
  captures ∪ golden ∪ whole kernels; the uncovered list published.
- **Matrix corpora** (the WMMA/SWMMAC hardware corpora already used by thin's
  tests) also run through the new loader and entry path.

### 14.3 gfx942 and gfx950

Loader, entry state and launch are target-generic, tested on thin's own
kernels and on synthetic code objects; semantics stay as tested today,
provisional where they are now.

## 15. Hunt driver

`thin.emu.hunt(spec, shapes, make_args, schedules=..., checks=...)`: a loop
over `launch`.

- **shapes**: geometries plus scalar arguments; built-ins (one work-item, a
  partial wave, wave ± 1, block ± 1, a partial last workgroup through
  `grid_items`, the largest grid allowed); external shapes from a JSON launch
  file (grid, block, scalars, array declarations and fills).
- **schedules**: named knob sets (default, reverse, jittered waves, one
  resident workgroup, skewed ranks, …).
- **output**: findings deduplicated by (category, offset, other party), each
  with the shapes and schedules that hit it; `list[Finding]` and JSON lines.
- **Negative controls**: mutants of the bundle's kernels (an `s_barrier`
  dropped, an `s_wait_*` dropped or weakened, a bound shifted by one, a
  release or acquire removed) run through the driver; the detection rate is
  reported with every driver change. Agreement alone says nothing about its
  power.

*Implemented* (`thin.emu.hunt`, `thin.emu.hunting`). `hunt(kernel,
make_args, shapes, schedules=, checks=, reference=)` launches a
`LaunchSpec` once per (shape, schedule); `make_args(shape)` is called once
per shape and its arrays copied for each run (and the reference's), so a
random fill is the same everywhere. Checks default to every one on
(`CHECKS`: dynamic hazard check over all executed code where the static
check cannot rebuild it, scoped happens-before, same-address report).
Schedules (`SCHEDULES`): default, reverse, shuffled (seeded order),
jittered, fine-grained (four instructions a turn), one resident workgroup (a protocol that needs co-resident
workgroups may stop progressing there: a property of that schedule, not
necessarily a bug). Shapes: `Shape(name, grid, block, items, extra)`;
`builtin_shapes(kernel, block, items)` gives 1-D masked tails of full
workgroups (base, one item, a partial wave, wave ± 1, block ± 1, a partial
last workgroup, the largest given); with `partial_blocks=True`, for a
kernel that takes any block size, workgroups that are themselves partial
(one work item, half a wave, a wave + 1); `shapes_from_json` reads a launch
file. A finding is keyed by (kind, instruction, other party), not by
offset; `Hit.runs` keeps every (shape, schedule, fatal) that hit it. With a
`reference` kernel each run's arrays are compared byte for byte with the
reference's (`mismatch`): order-dependent results (a float atomic sum)
need a semantic oracle instead.

What a hunt shows: the findings of the runs made, under the emulator's
model, these inputs and these schedules. A clean hunt is not a proof that
a kernel is race-free or correct elsewhere.

Negative controls: `mutants(text)` yields one-change mutants of a `.s` (a
barrier dropped, gfx1201's signal with the next wait in the text; a
counter wait (`s_wait_idle` too) dropped or weakened by one within its
field; a `v_cmp` / `v_cmpx` comparison's strictness flipped; a cache
write-back or invalidate dropped). `controls(text, build, make_args, shapes,
...)` hunts each with the original as reference; a mutant counts as
detected when a hit appears that the original's hunt lacks, compared by
instruction text (a deletion shifts indexes). They are text edits, not
proven bugs: a dropped wait may be redundant, a flipped comparison may be
unreachable or change the algorithm rather than a bound, the signal / wait
pairing ignores control flow. A detection says the injected change was
seen; an undetected mutant is unexplained until shown otherwise. The tests
kill every mutant of four kernels written here (a bounded vector add, an
LDS exchange across a barrier, a release / acquire flag protocol). Over 11
LLVM-compiled kernels of the whole-kernel bundle (302 mutants, each
kernel's case geometry and smaller sizes, three schedules) 135 were
detected. Of the rest, by reading each with its context (not by a
witness run): 130 waits between volatile private-memory accesses, the
barriers and waits of a tree reduction's single-wave stages, cache
invalidates in kernels sharing data only through LDS and comparisons on
lanes whose results are never read look redundant in this code (159); 8
need inputs the runs did not have (transpose bounds reachable only at
other sizes, a modulo's correction step reachable only by particular
values). These numbers describe these controls, not the checker's
sensitivity in general.

The controls found that the emulator treated gfx1201's `s_barrier_wait` as
the whole barrier and `s_barrier_signal` as a no-op: the split barrier is
now modelled (12.3). Tests: `tests/test_emu_split_barrier.py`,
`tests/test_emu_hunt.py`.

## 16. Plan

| # | Step | Risk | Tests |
|---|---|---|---|
| 0 | Memory: lazy tag pages, no `tobytes()`, dirty bits (13) | low | RSS budget test |
| 1 | `LaunchSpec`; loader: image mapping, relocations, all functions, globals by symbol (5.2); decode incl. 64-bit literals (5.3); entry state per target incl. the gfx1201 fix (5.4); refusal table (5.5); args and hidden args (5.6) | medium | synthetic code objects from thin's writer per descriptor feature; decode round trip over golden data; the gfx12 id change with its own test |
| 2 | Cluster on `LaunchSpec`, 3-D, `grid_items`, launch checks, runtime structures, sentinels; Python `CodeObject` / `launch` | medium | per-feature assembly kernels written here |
| 3 | 14.1 capture driver and fixes; 14.2 bundle (ABI dump first) handed to the GPU machine | medium (mismatch volume unknown) | the fixes' golden cases |
| 4 | Structured findings (8) | low | one minimal kernel per category; message text unchanged |
| 5a | thin kernels through their code object; manifest cross-checks (6.2); CDNA preload block (6.4) | medium (every emulate path) | whole suite unchanged; **acceptance: the preload block uses aligned loads (N1), offsets shifted in listing and golden data, every preload golden program run in both firmware modes** |
| 6 | Static checks: VOPD (9.2, LLVM differential), hazards on loaded code (9.1) static and dynamic, hazard-rule cross-check and fixes (9.3) | medium (lift refusals on shipped code; rule differences) | **gate: zero `hazard` findings on LLVM-compiled code (bundle, gfx950 sample)**; the cross-check table; dynamic-check overhead measured, default by the 10–15 % rule |
| 7 | Float mode (10) after the MODE probe results | medium-high (many ops) | oracle cases, probe results |
| 8 | Same-address rule and report mode (11) | low | b8–b128, global and DS, overlap |
| 9 | Global races, base (12.1) with the WGP-mode and scalar-load rules and the definite / unverified split | low-medium | minimal racy / ordered pairs; thin.lib's cross-workgroup code gives no definite race |
| 10 | Global races, scoped HB (12.2) — started only after 9 has landed and been used | high (mapping, clocks, cost) | litmus-style kernels from the memory model's casebook shapes (written here); thin.lib's xwg/comm code race-free |
| 11 | Hunt driver with negative controls (15) | low | detection rate |
| later | 5b: real `.args`, cooperative launch fix, store format bump, `Kernel.spec` (6.5) | high | separate step |

Each step lands as its own commits with suite, clippy, fmt and ruff green.
The GPU round trip (step 3) runs in parallel with steps 4–6. Merging to main is
fast-forward only.

## 17. Decisions and open points

Decided: manifest complete and beside the code object, code-object bytes
unchanged (except preload kernels); no real `.args` this round; loader in
`thin-lift` (`thin-py` gains that dependency, as the verify branch also
does); grid in workgroups with optional `grid_items`; preload firmware mode
default with a no-firmware mode; test-only text entry through the real entry
builder; WMMA/MFMA keep measured models subject to the MODE probes.

Settled in re-review:

1. Base mode: definite cross-workgroup races are fatal; undecided ones are
   the non-fatal `global_race_unverified` (12.1).
2. Illegal VOPD: `encoding`, non-fatal at load, fatal when executed;
   `checks={"vopd": "run"}` runs it and taints the run (9.2).
3. Dynamic hazard check: default-on below about 10–15 % measured overhead,
   opt-in otherwise; always on in the hunt driver, for "not checked" code,
   in the bundle runs and a CI sample (9.1).

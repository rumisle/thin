# Hazard rules: cross-checks and changes

thin's hazard models (`crates/thin-targets/src/gfx1201/hazards.rs`,
`crates/thin-targets/src/cdna/hazards.rs`) decide what each instruction
needs before it. The static check of loaded code
(`thin_lift::hazard_check`, `KernelSpec.hazards()` in Python) runs them
over LLVM-compiled kernels, which carry LLVM's own `s_nop`, `s_wait_alu`
and `s_delay_alu`: a finding there is either an LLVM omission or a thin
rule that differs from the hardware. This file records each difference
found and how it was settled.

## Runs

| Sample | Kernels | Instructions checked | `hazard` findings | Not checked |
|---|---|---|---|---|
| gfx1201: LLVM-compiled kernels of the whole-kernel bundle | 39 | 5267 | 0 | 0 |
| gfx950: a sample of HIP kernels | 459 | 842 937 | 138 | 37 (`s_set_gpr_idx_on`: the decoder does not read it) |

## Dynamic check

`launch(checks={"hazards": "auto"})`, the default, replays every distinct
executed window ending at an instruction the static check flags and keeps
the flags that hold on a path the launch took (`hazard` findings, not
fatal, in `Run.findings`); `"dynamic"` watches every instruction when the
static check could not rebuild the code; `"off"` turns it off. Design and
measured overhead: emu-code-objects.md 9.1. On the SGPR-hazard probe the
dynamic and static checks agree on all 16 variants (the `none`,
`global_load` and `ds_load` reads flagged, the committing ones clean).

## Hardware bounds

The rules give what LLVM and the ISA guides ask; the hardware may need less.
`thin_targets::hw_bounds` gives, per target, what its hardware needs where it
is measured (`Bound::Measured`), else the rule's own states marked
unmeasured. Two consumers:

- The static check: each `hazard` finding carries `Finding.detail.hw`:
  `inside` (a measured bound not met: the read is stale on the hardware; the
  message names the rule, the states and the bound), `outside` (every
  measured bound met: only the rule's warning) or `unmeasured`.
- The emulator (`launch(checks={"hazards_hw": ...})`, `"measured"` by default):
  every register-dataflow rule match on any path (`hazards::hw_pairs`, the
  static check's walk without placed waits, back edges included) is judged
  as executed: the states between the producer's latest issue in the wave's
  window and the reader, counted by the hardware's costs. A read inside a
  measured bound is a fatal `hazard_hw` finding; `fatal="assume"` gives the
  read the value from before the write (the hardware's behaviour),
  `fatal="continue"` POISON, and the register holds the written value
  again after the reader. A matrix op whose late SrcC read is overwritten
  too soon is the same finding; continuing, its result is POISON
  (`"continue"`) or as emulated (`"assume"`). `"all"` applies the unmeasured
  bounds (the rules' own) as well; `"off"` none. Code the static check
  cannot rebuild gets no model.

gfx942 (MI300X, 304 CUs), measured: each probe a writer, exactly N wait
states (N `s_nop 0`), the reader, 256 iterations over 311 296 work-items at
1 and at 4 waves per SIMD (about 160 M reads per point); the bound is the
smallest N from which no read was stale.

| Rule | Rule's states | gfx942 hardware bound |
|---|---|---|
| `matrix_valu` (XDL result read by a VALU op) | p + 3 | by result register: 2-pass 4, 4, 5, 5; 4-pass 5, 5, 7, 7; 8-pass 4 + r / 2 (results land in register pairs). Measured on 4x4x4 f16; 16x16x16 f16 / bf16, 16x16x32 fp8 / i8, 16x16x8 xf32; 32x32x8 f16, 32x32x16 fp8 / i8, 32x32x4 xf32 |
| `matrix_valu` (f32-input SMFMA) | 4 / 10 / 18 | the last register pair 4 / 10 / 17 (4x4x1, 16x16x4, 32x32x2), the others 0 |
| `matrix_valu` (DGEMM) | 6 / 11 | 4x4x4 6; 16x16x4 by f64 result 0, 10, 0, 11 |
| `srcc_war` (XDL late SrcC read, then a VALU overwrite) | p - 1 | 4-pass 0; 8-pass first register 0, last 5 (the registers between take 5) |
| `valu_sgpr_read`, SGPR / VCC as a constant (`v_cndmask`, `v_addc`, an SGPR source) | 2 | 0 |
| `valu_sgpr_read`, `v_readlane` / `v_writelane` lane select | 4 | 4 |
| `valu_sgpr_mem` (VALU SGPR write, VMEM read) | 5 | 4 (measured on soffset; descriptor and saddr taken the same) |
| `valu_vgpr_readlane` | 1 | 1 |
| `valu_dpp` | 2 | 0 |
| `m0_read`, an LDS DMA's M0 | 1 | 0 |

Timing (gfx942; `HwBounds::timing`, in sixths of a wait state): measured
with N fillers of one kind between an MFMA and the read of its first / last
result register (4-pass: 5 / 7 states needed, 8-pass: 4 / 11), at 1 and 4
waves per SIMD. A 4-byte instruction (SALU, `s_waitcnt`, VOP1 / VOP2 f32 and
integer) covers 1 wait state, an 8-byte one (VOP3 such as `v_fma_f32` or
`v_mul_f32 ... clamp`, `v_perm_b32`, buffer / DS / SMEM loads) 7/6 (6 cover
7, 10 cover 11, 5 do not cover 7); `v_pk_{fma,mul,add}_f32` 6 (one covers 5
but not 7, two cover 11); a transcendental (`v_exp_f32`) 4. A matrix op
issues once the matrix pipe is free, the pipe busy for each matrix op's
passes from its issue, the producer's included (`hazards::elapsed`): a
2-pass MFMA after a 4-pass producer covers 4, two cover 6, three 8; after an
8-pass producer three are needed for 11. Along straight code the static
column simulates this; across a join it sums the costs. Near a bound the
hardware is probabilistic: 4 `v_fma_f32` (4.7 states) before a read needing
5 are stale in 71 % of reads at 1 wave per SIMD and 39 % at 4; the model
takes the no-stall case, so a read it calls stale may come out right on the
hardware some or most of the time.
Every other rule (and `matrix_valu` for other
pass counts, sparse forms, WAW; `v_div_fmas`'s VCC; matrix readers; M0
read by anything but an LDS DMA; matrix results read by VMEM / DS) is
unmeasured. gfx950: none measured. gfx1201: its model is a pass, not
wait-state rules; nothing to bound.

Validation: a family of fp8 MoE GEMM kernels whose outputs are wrong on the
MI300X because of such reads (a VALU reading an MFMA result 2 instructions
later): with the model the emulator gives wrong outputs for all 36 kernels,
the relative error equal to the hardware's in 8 and somewhat larger in most
others (reads within a fraction of a state of their bound, stale on the
hardware only some of the time; the hardware's own run-to-run variation, up
to 9 distinct outputs over 1000 runs). 144 other kernels with about 17 000
rule findings between them give no `hazard_hw`.

## Two models

thin's code generation places waits by the **conservative** models
(`thin_targets::hazards`); the checker of foreign code uses the
**LLVM-aligned** ones (`thin_targets::hazards_foreign`). Codegen inserts
conservatively; checking of foreign code follows LLVM. A rule moves from
the second to the first only with hardware evidence that would have seen
the hazard (a targeted probe) and agreement of LLVM and the formal ISA
model; on gfx942 and gfx950, with no hardware to probe, codegen stays
conservative. Tests pin the waits thin places for each pattern below.

| Target | Pattern | thin's codegen | Foreign-code checker | LLVM 22 | Formal ISA model | Hardware |
|---|---|---|---|---|---|---|
| gfx1201 | an SGPR written by an SALU or VALU, then an SMEM or buffer instruction, then a read of it | keeps the `s_wait_alu` (memory instructions commit nothing) | the SMEM / buffer instruction commits every SGPR write in flight; FLAT, global, scratch and LDS do not | the same (AMDGPUWaitSGPRHazards: `(isVMEM && !isFLAT) \|\| isSMRD` clears hazards) | the same (its GFX12 hazard predicate: SMEM and BUFFER clear, GLOBAL does not) | one LLVM-compiled layernorm kernel relies on it and gives the emulator's outputs; the targeted probe (below) saw no stale read in any variant, its positive control included, so it says nothing |
| gfx942, gfx950 | `v_dot<N>c` accumulating back to back | 3 wait states (the accumulator read counted as SrcA/SrcB) | none for the same op (the destination is its SrcC) | none (GCNHazardRecognizer: the tied src2 is SrcC) | not covered (gfx1201 only) | none available |
| gfx942, gfx950 | a store of more than 64 bits, then a VALU writing its data VGPRs | 2 wait states after buffer, FLAT and DS stores | buffer and FLAT (global, scratch) stores only | buffer and FLAT only (`createsVALUHazard`) | not covered (gfx1201 only) | none available; CDNA 4 ISA Table 11 lists buffer and FLAT stores |
| gfx942, gfx950 | a VALU writing an SGPR, then an SMEM instruction reading it | 5 wait states (as before VMEM) | none | none (the SMRD hazard is SI's) | not covered (gfx1201 only) | none available; CDNA 4 ISA Table 11 lists VMEM reads only |
| gfx942, gfx950 | a VALU writing a VGPR, then `v_writelane_b32` writing lanes of it | 1 wait state (as before `v_readlane`) | none | none (`VALUWriteVGPRReadlaneRead`: `v_readlane` / `v_readfirstlane` src0 only) | not covered (gfx1201 only) | none available; CDNA 4 ISA Table 11 lists `v_readlane` vsrc0 only |

## The gfx1201 SGPR probe

The whole-kernel bundle's `sgpr_hazard` probe: per iteration a VALU reads
pair s[2:3], an SALU (`s_add_co_u32`) or a VALU (`v_readfirstlane_b32`)
writes s2, then the instruction under test (none, `s_wait_alu`, `s_load`,
`s_buffer_load`, `buffer_load`, `buffer_store`, `global_load`, `ds_load`),
0 to 7 `s_nop`, and a VALU reads s2 against the true value; 4096 iterations
in each of 16 384 work-items (64 workgroups of 256), 64 variants, three
runs on a gfx1201 GPU. Result: no stale read in any variant, **including
the positive control** (no wait, no memory instruction between the write
and the read, the hazard the guide describes). The probe does not observe
the hazard at all, so its clean results for the memory instructions are no
evidence for them: thin's codegen stays conservative on gfx1201 as well. A
probe that observes the positive control (other instruction mixes, wave
occupancy, dependent chains) is to come; until then the rule stays in the
foreign-code checker only.

## gfx1201 rules against LLVM and the formal ISA model

The design's list of gfx1201 items (emu-code-objects.md 9.3), each read
against the RDNA4 ISA guide, LLVM 22 (AMDGPUWaitSGPRHazards,
GCNHazardRecognizer) and the formal ISA model's GFX12 hazard predicate.
Rows marked *pinned* have tests in `crates/thin-targets/tests/gfx1201_hazards.rs`
or `crates/thin-lift/tests/hazard_check.rs`.

| Rule | RDNA4 ISA | thin | LLVM 22 | Formal ISA model | Settled |
|---|---|---|---|---|---|
| An SGPR an SALU or VALU writes, then an SMEM / buffer instruction, then a read | 5.7 | codegen keeps the wait; the foreign-code checker lets SMEM / buffer commit, not FLAT / global / LDS | SMEM and non-FLAT VMEM commit | SMEM and BUFFER commit, GLOBAL does not | as "Two models" above; the hardware probe saw nothing either way, so codegen stays conservative; *pinned* |
| `V_PERMLANE*` right after `V_CMPX*` | 7.2.8: "any other VALU opcode may be inserted (e.g. V_NOP)" | a VALU op between; neither `v_nop` nor an SALU nor `s_wait_alu` separates them; the op placed is a copy of the permlane's source | the same: `v_nop` does not expire it ("V_NOP will be discarded by SQ"), it inserts `v_mov_b32 src0, src0` | the same: any VALU separates them, `v_nop` is not one | thin, LLVM and the formal model agree; the guide's "e.g. V_NOP" is the one outlier, and thin does not rely on `v_nop`. No change; *pinned* (both models) |
| A WMMA reading as A / B (or the index) what the previous WMMA wrote as D | 7.12.1: one `v_nop` or independent VALU | any VALU op between clears it | any VALU between; inserts `v_nop` | not modelled | thin agrees with the guide and LLVM |
| Four consecutive `ds_nop` clear the tracked SGPR pairs | (LLVM's reading) | yes | yes | yes | agree |
| VALUs at EXEC = 0 | 3.2.2.1: may be skipped, except those writing SGPRs / VCC and WMMA; a skipped one changes no wave state; `s_delay_alu` counts skipped VALUs | EXEC is not consulted: every VALU counts as issued | the same (static) | a skippable VALU at EXEC = 0 drops only its VGPR accesses, and the model proves its SGPR / PERMLANE and clause checks give the same answer either way; only the expert-mode counters differ | outside expert mode, EXEC = 0 changes nothing in these rules, so thin's EXEC-blind reading is exact. No change |
| Expert scheduling mode (`WAVE_SCHED_MODE.DEP_MODE` = 2, hwreg 26) | (LLVM's `amdgpu-expert-scheduling-mode`) | not modelled: thin never sets it | with the attribute it writes DEP_MODE 2 at entry and places `depctr_va_vdst` / `depctr_vm_vsrc` waits | models the VA_VDST / VM_VSRC counters | a kernel that may set DEP_MODE 2 (an immediate 2, or a value from a register) is "not checked" by the hazard check rather than passed; the emulator refuses the `s_setreg`; *pinned* |

## Open

- gfx950, newly checked once SDWA decodes (the sample's 138 findings
  besides the SrcC one below): 72 a `v_cndmask_b32_e64` writing a VGPR an
  MFMA reads as SrcC two instructions back across a taken
  `s_cbranch_execz` (the MFMA's write-after-read on SrcC; how a branch's
  wait states count is to compare with LLVM), the rest a `v_writelane_b32`
  reading an SGPR for which thin asks one wait state more than LLVM
  placed. To settle as the rules above were, before any change.
- SDWA in the analysis lift: the selections are dropped, so an SDWA write
  is a whole-register write; one that preserves the other bits also reads
  its destination, which the check does not see.

- gfx950: an MFMA reading as SrcC exactly the registers the previous MFMA
  wrote, where an older MFMA wrote part of them: LLVM looks at the nearest
  overlapping writer only (a full overlap needs nothing for MFMAs of more
  than 2 passes); thin also weighs the older one and asks one more wait
  state. To settle with a hardware case.
- gfx1201 `s_clause` legality (the formal ISA model checks the clause
  length and that a clause holds one instruction class): thin's checker
  does not check it yet. thin emits no `s_clause`.

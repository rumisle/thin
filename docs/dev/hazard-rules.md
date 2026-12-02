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
| gfx950: a sample of HIP kernels | 459 | 287 831 | 1 | 190 (SDWA, `s_set_gpr_idx_on`: the decoder reads neither) |

## Dynamic check

`launch(checks={"hazards": "auto"})`, the default, replays every distinct
executed window ending at an instruction the static check flags and keeps
the flags that hold on a path the launch took (`hazard` findings, not
fatal, in `Run.findings`); `"dynamic"` watches every instruction when the
static check could not rebuild the code; `"off"` turns it off. Design and
measured overhead: emu-code-objects.md 9.1. On the SGPR-hazard probe the
dynamic and static checks agree on all 16 variants (the `none`,
`global_load` and `ds_load` reads flagged, the committing ones clean).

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

## Open

- gfx950: an MFMA reading as SrcC exactly the registers the previous MFMA
  wrote, where an older MFMA wrote part of them: LLVM looks at the nearest
  overlapping writer only (a full overlap needs nothing for MFMAs of more
  than 2 passes); thin also weighs the older one and asks one more wait
  state. To settle with a hardware case.
- From the design's list, not yet compared: `V_PERMLANE*` right after
  `V_CMPX*` (RDNA4 ISA 7.2.8), VALUs under EXEC = 0, expert scheduling
  mode inputs.

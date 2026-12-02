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
| gfx1201: HIP (clang 22) and Triton kernels of the whole-kernel bundle | 39 | 5267 | 0 | 0 |
| gfx950: a sample of HIP kernels | 459 | 287 831 | 1 | 190 (SDWA, `s_set_gpr_idx_on`: the decoder reads neither) |

## Changes

| Target | Rule | Was | Now | Evidence |
|---|---|---|---|---|
| gfx1201 | SGPR writes in flight across memory instructions | every memory kind passed the SALU and VALU SGPR-write state through | an SMEM or buffer instruction commits it; FLAT, global, scratch and LDS do not | LLVM's SGPR-hazard pass ("SMEM or VMEM clears hazards", FLAT excepted); measured on gfx1201: a Triton layernorm kernel whose VALU reads an SGPR an SALU wrote before a buffer load, with no `s_wait_alu`, gives the emulator's outputs |
| gfx942, gfx950 | `v_dot<N>c` back to back | the accumulator read (operand 0) counted as a SrcA/SrcB read: 3 wait states | it is SrcC: none for the same op | LLVM's GCNHazardRecognizer (the tied src2 is SrcC) |
| gfx942, gfx950 | wide store data overwritten by a VALU | buffer, FLAT and DS stores | buffer and FLAT (global, scratch) stores | CDNA 4 ISA Table 11; LLVM's `createsVALUHazard` |

## Open

- gfx950: an MFMA reading as SrcC exactly the registers the previous MFMA
  wrote, where an older MFMA wrote part of them: LLVM looks at the nearest
  overlapping writer only (a full overlap needs nothing for MFMAs of more
  than 2 passes); thin also weighs the older one and asks one more wait
  state. To settle with a hardware case.
- From the design's list, not yet compared: `V_PERMLANE*` right after
  `V_CMPX*` (RDNA4 ISA 7.2.8), VALUs under EXEC = 0, expert scheduling
  mode inputs.

# Changelog

Notable changes to thin, newest first. Versions follow semantic
versioning; before 1.0 a breaking release raises the minor version.

## Unreleased

- Emulator: two waves writing one LDS byte with no barrier between them is
  a write-write race (it had passed unless the first write was in flight
  at a barrier). A write of the value already there passes; `lds_strict_ww=True`
  (`Machine.configure`, `Cluster`) reports it too. Two atomics still pass.
- Emulator: a workgroup of more than 1024 work-items is refused
  (`Machine.run_wg`, `Cluster`); the hardware would not dispatch it.
- Emulator: `s_movk_i32` sign-extends its 16-bit immediate (`0xe800` is
  -6144); it had zero-extended a hex immediate.

- Emulator, gfx1201 WMMA: a negative accumulator below one grid unit adds
  -1 grid unit when the step's grid is at or below D's smallest normal
  exponent (it adds nothing above), for f32, f16 and bf16 D; and a result
  that rounds to zero is +0 again (the dot-unit rewrite had given -0).
  Checked against edge-case evidence measured on an RX 9070 XT, now in
  `wmma_edges.json.gz`.

- Emulator, gfx1201: every dense float WMMA uses the dot unit model.
  Fixes `v_wmma_f16_16x16x16_f16` after a step overflows (∞ took the wrong
  sign, ∞ − ∞ was missed) and below 2^-40, and the fp8 / bf8 forms on
  denormal inputs, products summed in quads, NaNs decided per step, C's
  `neg_lo` / `neg_hi` (ignored there) and −0 sums (+0).
- Emulator, gfx1201: integer WMMA with `clamp`, saturating after each half
  of k.

## 0.1.0

The first release.

- Targets: gfx1201 (RDNA 4), gfx942 (CDNA 3, Instinct MI300X) and gfx950
  (CDNA 4, Instinct MI350X and MI355X; verified offline, not yet on
  hardware).
- The instruction-level DSL, its compiler and code objects, and the
  emulator with its GEMM checker.
- Licensed under Apache-2.0.

# Targets

thin compiles for, and emulates, three AMD GPU architectures. The default
is `gfx1201`; select another with `thin.target.targeting`:

```python
from thin.target import targeting

with targeting("gfx942"):
    kernel = compile(vadd)
```

| Target | Architecture | GPUs | Status |
|---|---|---|---|
| `gfx1201` | RDNA 4 | Radeon RX 9070 / 9070 XT | validated on hardware |
| `gfx942` | CDNA 3 | Instinct MI300X | validated on hardware |
| `gfx950` | CDNA 4 | Instinct MI350X, MI355X | verified offline, awaiting silicon |

[Hardware validation](dev/hardware.md) has what each hardware suite checks.

## gfx1201 (RDNA 4)

The [language reference](lang.md) and the [tutorials](tutorials/README.md)
are written for gfx1201: wave32, WMMA matrix cores, and the RDNA 4 wait
counters and hazards.

## gfx942 (CDNA 3 / MI300X)

thin models wave64 execution, AGPR (`b.a`) and VGPR (`b.v`) accumulators,
all dense `v_mfma_*` and sparse 4:2 `v_smfmac_*` shapes (`b.mfma`,
`b.smfmac`, `b.read_acc`, `b.write_acc`), pass-count-aware `s_nop` matrix
hazards, FNUZ FP8/BF8 (`e4m3fnuz` / `e5m2fnuz`), global/buffer to LDS DMA
(`O.global_load(tile, ...)` / `O.buffer_load(tile, ...)`), GFX9 DPP
broadcasts and wave shifts, packed `v_pk_*_f32` ops, and the 32-bank LDS
conflict model.

## gfx950 (CDNA 4 / MI350X and MI355X)

On top of gfx942, thin adds 128-bit `ENC_VOP3PX2` encoding and decoding,
doubled-K dense `v_mfma_*` and sparse `v_smfmac_*` shapes, mixed-precision
`v_mfma_f32_*_f8f6f4` (`b.mfma(..., fmt_a=..., fmt_b=...)`), MX E8M0
block-scaled `v_mfma_scale_f32_*_f8f6f4` (`b.mfma_scale`), OCP MX element
formats (`e4m3fn`, `e5m2`, `e2m3`, `e3m2`, `e2m1`, `e8m0`),
`v_cvt_scalef32_*` / stochastic-rounding conversions / `v_prng_b32`,
transpose LDS reads (`O.ds_read_tr`), 96/128-bit direct-to-LDS DMA
(`bytes=12 | 16`), the 160 KB / 64-bank LDS model, and CDNA 4 wait-state
hazards.

gfx950 is verified offline against AMD's ISA XML, LLVM 22 and the CDNA 4
ISA manual. New CDNA 4 matrix layouts and numerics are derived from the
manual and marked `provisional=True` until validated on MI350X/MI355X
hardware.

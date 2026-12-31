# Targets

The target is gfx1201 unless you ask for another:

```python
with thin.targeting("gfx942"):
    kernel = thin.compile(vadd)
```

| | gfx1201 | gfx942 | gfx950 |
|---|---|---|---|
| Architecture | RDNA 4 | CDNA 3 | CDNA 4 |
| GPUs | Radeon RX 9070, 9070 XT | Instinct MI300X | Instinct MI350X, MI355X |
| Lanes a wave | 32 | 64 | 64 |
| LDS a workgroup may have | 64 KB | 64 KB | 160 KB |
| Compiler, `emulate()` | yes | yes | yes |
| `run()`, `time()` | yes, tested | never tried | never tried |
| `profile()` | yes, tested | no | no |
| Instructions the emulator runs | 2,001 of 2,063 | 1,795 of 2,018 | 1,908 of 2,129 |
| Matrix instructions | 22, `v_wmma`, `v_swmmac` | 46, `v_mfma`, `v_smfmac` | 68, those and `v_mfma_scale` |
| **Kernels of this compiler on a chip** | many | **none** | **none** |

Typed buffers, images and the like are not counted: neither the compiler nor the emulator has them. What an instruction
computes, how it is encoded and what it must wait for is in `tables/`. Encodings are compared with LLVM's on 39,000
lines and on random programs.

## What was measured on a chip

**gfx1201**, an RX 9070 XT, 29 and 30 December 2026.

- Every instruction in every form of its operands: the emulator gives the same bits, but for `v_rcp_f64`,
  `v_rsq_f64` and `v_sqrt_f64`, which the chip approximates.
- 40,000 random programs, every register compared, and the examples: the same bytes as on the emulator. Five programs
  differ, for something the chip does around WMMAs. [gfx1201.md](gfx1201.md) has that and all else that surprised us.
- `tests/hw/` runs on such a GPU.

**gfx942**, an MI300X.

- November 2026: kernels of thin 0.1, another compiler, ran and gave the right
  numbers. Its bf16 GEMM is `examples/gfx942/gemm_bf16.py`.
- Up to December: 15 of the dense matrix instructions, 1.9 million results, one of which differs in its last bit, and
  about 40 other instructions. The sparse ones were never asked.

**gfx950**, an MI355X, December 2026.

- Single instructions only: the layouts of 26 matrix instructions, and about 40 others. The sums of
  `v_mfma_f32_16x16x128_f8f6f4` that round differ in the last bit in 27 of 4,096, and nobody knows why.
- No kernel of thin, old or new, ever ran on one.

What was not measured is from AMD's guides, and the emulator runs it all the same. Where no guide says it either,
`run.unverified` names the instruction. The tests replay what was measured, without a GPU.

## Before you trust gfx942 or gfx950

The waits between instructions follow the guides and LLVM, and the emulator checks them, but it was written from the
same guides. Compare the first run of a kernel with `emulate()` on the same input.

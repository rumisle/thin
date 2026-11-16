# MI300X (`gfx942`) Square BF16 GEMM Roofline & Benchmark Results

## 0. Hardware & Measured Roofline (`AMD Instinct MI300X`, SPX 8 XCDs / 304 CUs)

- **Partition & Clocks**: `gfx942:sramecc+:xnack-`, SPX (`8` XCDs $\times$ `38` CUs = `304` CUs, `1,216` SIMDs / XDL matrix pipes, `4 MiB` private L2 per XCD = `32 MiB` L2, `256 MiB` shared MALL Infinity Cache, `750 W` socket TDP cap, clocks unpinned).
- **Datasheet BF16 Peak (`2.10 GHz`)**: **`1307.44 TFLOPS`** (`304 CUs * 4 SIMDs * 512 FLOPs/clk * 2.10 GHz`).
- **Measured Pure-MFMA Compute Ceiling** (back-to-back `v_mfma_f32_16x16x16_bf16`, zero memory traffic):
  - **Sustained under `741.2 W` load (`1866.8 MHz`)**: **`1132.98 TFLOPS`** (`86.66%` of datasheet peak).
  - **Short burst**: **`1140.86 TFLOPS`**.
- **Measured Streaming HBM3 Copy Bandwidth**:
  - `torch.copy_`: **`3854.7 GB/s`**; `thin` `buffer_load_dwordx4` / `buffer_store_dwordx4 nt`: **`3605.6 GB/s`**.
- **Ridge Point & Arithmetic Intensity (`C = A @ B`, `bf16` in/out, `2*M^3 / (6*M^2)` bytes)**:
  $$\text{Ridge Point} = \frac{1132.98\text{ TFLOPS}}{3854.7\text{ GB/s}} = 293.9\text{ FLOP/B}$$
  For $M \in \{2048, 4096, 8192, 16384\}$, $\text{AI} = M/3 \in \{682.7, 1365.3, 2730.7, 5461.3\}\text{ FLOP/B} \gg 293.9\text{ FLOP/B}$: **all four sizes are strictly compute-bound** (`Roofline(M) = 1132.98 TFLOPS` at pure-MFMA clock, and clock-throttled by the `750 W` socket TDP cap when HBM3/MALL/L2 uncore is active).

---

## 1. End-to-End Results Table (`C = A @ B`, Row-Major `bf16` In, `f32` Accumulate, `bf16` Out)

All numbers below use identical `randn` `bf16` inputs, `>= 30 ms` / `25+` warmup runs, median of `60` per-iteration HIP-event timings (`torch.cuda.Event`), unpinned clocks, and `torch.allclose(..., rtol=2e-2, atol=2e-2)` verification against `torch.matmul`:

| Size (`M=N=K`) | Tuned `hipBLASLt` (`bf16` out / `f32` out) & Command | `thin` Tile & Launch Config | `thin` TFLOPS (Soaked Suite / Isolated Run) | Ratio vs `hipBLASLt` (`bf16` out) | % of Measured Roofline (`1132.98`) | % of Datasheet Peak (`1307.44`) | Main Remaining Limiter to `1132.98` Roofline |
|---|---|---|---|---|---|---|---|
| **`2048`** | **`443.6`** (`0.0387 ms`, `algo=76089` `MT128x128x64`) / `442.7` (`f32`)<br>`./hipblaslt_tune --m 2048 --n 2048 --k 2048 --out bf16 --warmup 25 --iters 60` | `64x256x64`, `w1x4`, `g8`, `occ1`, `DTV_B`, `nt`<br>(`256` WGs, `vgpr=92, agpr=64`) | **`453.9`** (`0.0379 ms`) / **`464.5`** (`0.0370 ms`, `p10=479.8`) | **`1.023x`–`1.047x`** | `40.1%`–`41.0%` | `34.7%`–`35.5%` | **304-CU integer tile quantization (`256/304 = 84.2%` active CUs)** for `>=8B` coalesced `B` loads + cold HBM3 pipeline fill/drain over `K=2048` (`32` stages, `37 us` total) + `729 W` TDP clock (`~1500 MHz`). |
| **`4096`** | **`650.2`** (`0.2114 ms`, `algo=76631` `MT512x112x64`) / `625.5` (`f32`)<br>`./hipblaslt_tune --m 4096 --n 4096 --k 4096 --out bf16 --warmup 25 --iters 60` | `112x512x64`, `w1x4`, `g6`, `DTV_B`, `nt`<br>(`296` WGs, `vgpr=180, agpr=224`) | **`654.2`** (`0.2101 ms`) / **`672.3`** (`0.2044 ms`, `p10=698.7`) | **`1.006x`–`1.034x`** | `57.7%`–`59.3%` | `50.0%`–`51.4%` | **`736 W` TDP uncore power throttling (`~1278–1430 MHz` vs `1867 MHz` pure-MFMA)** + 1-wave `296/304 = 97.4%` CU quantization + fixed prologue/epilogue fraction over `64` K-stages (`81.6%` chip-wide XDL busy). |
| **`8192`** | **`693.9`** (`1.5846 ms`, `algo=76639` `MT512x144x32`) / `667.5` (`f32`)<br>`./hipblaslt_tune --m 8192 --n 8192 --k 8192 --out bf16 --warmup 25 --iters 60` | `144x512x64`, `w1x4`, `g6`, `DTV_B`, `nt`, hybrid `a+v`<br>(`912 = 3*304` WGs, `vgpr=234, agpr=256`) | **`696.0`** (`1.5798 ms`) / **`705.1`** (`1.5594 ms`, `p10=709.6`) | **`1.003x`–`1.016x`** | `61.4%`–`62.2%` | `53.2%`–`53.9%` | **`744 W` socket TDP cap (`~1240 MHz` effective XCD clock under HBM3/MALL/L2 load)**: chip-wide XDL pipe busy is already **`92.0%`** across all `1,216` SIMDs with **`0` LDS bank conflicts**. |
| **`16384`** | **`650.1`** (`13.5297 ms`, `algo=76647` `MT512x160x32`) / `632.8` (`f32`)<br>`./hipblaslt_tune --m 16384 --n 16384 --k 16384 --out bf16 --warmup 25 --iters 60` | `160x512x64`, `w1x4`, `g12`, `WGMXCCG=304`, `DTV_B`, `nt`, hybrid `a+v`<br>(`3,296` WGs, `vgpr=242, agpr=256`) | **`662.9`** (`13.2689 ms`) / **`665.3`** (`13.2216 ms`, `p10=665.7`) | **`1.020x`–`1.023x`** | `58.5%`–`58.7%` | `50.7%`–`50.9%` | **Hard `750.0 W` socket TDP cap (`~1150–1162 MHz` XCD clock**: `1307.44 * (1155/2100) * 0.936 * (16384/16480) = 669 TFLOPS`): chip-wide XDL pipe busy is **`93.6%`** across all `1,216` SIMDs with **`0` LDS bank conflicts**. |

---

## 2. `rocprofv3` Hardware Counter Profile (`thin` Winning Kernels)

Collected in two non-multiplexed passes (`<= 6` counters/pass) per size on `gfx942`. Note that `GRBM_GUI_ACTIVE` on SPX MI300X sums across the `8` XCD `GRBM` instances (`152` SIMDs per XCD $\implies 152 \times \text{GRBM\_GUI\_ACTIVE} = 1,216 \times \text{cycles}_{\text{XCD}}$ total XDL pipe-cycles):

| Size | `SQ_WAVES` | `GRBM_GUI_ACTIVE` (sum of 8 XCDs) | Chip-Wide XDL Busy `MFMA_BUSY / (152 * GRBM)` | `SQ_LDS_BANK_CONFLICT` | L2 Hit Rate `TCC_HIT / (HIT + MISS)` | `TCC_MISS` | `SQ_WAIT_ANY / SQ_BUSY` | `VALU / VMEM_RD / LDS` Insts per Wave |
|---|---|---|---|---|---|---|---|---|
| **`2048`** | `1,024` | `527,716` (`66.0k`/XCD) | **`41.6%`** (`49.4%` on `256` active CUs) | **`0`** | **`83.4%`** | `459,304` | `99.9%` | `3,407` / `576` / `320` |
| **`4096`** | `1,184` | `2,190,760` (`273.8k`/XCD) | **`81.6%`** (`83.8%` on `296` active CUs) | **`0`** | **`78.8%`** | `2,687,264` | `38.9%` | `19,480` / `1,280` / `1,152` |
| **`8192`** | `3,648` | `15,433,140` (`1.93M`/XCD) | **`92.0%`** (`100.0%` CU wave match) | **`0`** | **`80.1%`** | `16,056,063` | `23.6%` | `46,400` / `2,688` / `2,944` |
| **`16384`** | `13,184` | `121,783,525` (`15.22M`/XCD) | **`93.6%`** (`98.6%` CU wave match) | **`0`** | **`81.8%`** | `104,644,809` | `14.7%` | `99,788` / `5,376` / `6,400` |

### Quantitative Explanation of the Roofline Gap
1. **750 W Socket Power Budget (`#1` Physical Ceiling on `4096 / 8192 / 16384`)**:
   In the pure-MFMA microbenchmark (zero HBM3, zero MALL, zero L2 traffic), the XCDs sustain `1866.8 MHz` at `741 W` (`1132.98 TFLOPS`). During real GEMM, streaming `B`/`A`/`C` across 8 HBM3 stacks, `256 MiB` MALL, `32 MiB` L2, and Infinity Fabric consumes ~`200–230 W` of uncore power, clamping socket power at **`735–750 W`** and dynamically throttling XCD clocks to **`1162–1278 MHz`**. On `8192` and `16384`, **`92.0%–93.6%` of all 1,216 XDL matrix pipes on the GPU are continuously active**, leaving `< 6.5%–8.0%` total pipeline/wavefront-tail overhead across the entire execution.
2. **304-CU (`19 x 16`) Wave Quantization & Short-`K` Cold-Miss Amortization (`#1` Ceiling on `2048`)**:
   Maintaining `>= 8 B/lane` (`dwordx2`, `128 B`/quarter-wave) coalesced `B` loads across `4` waves requires `BN >= 256` (`grid_n = 8` at `N = 2048`). Since `BM` is a multiple of the `16`-row MFMA tile, `grid_m * 8` jumps from `32 * 8 = 256` WGs (`BM = 64`, `84.2%` of `304` CUs) to `43 * 8 = 344 > 304` WGs (`BM = 48`, spilling into a second wave at `56.6%` CU utilization); `2`-wave/SIMD (`w1x8` / `occ2`) and `SPLIT_K=2` were also benchmarked (`301–410 TFLOPS`) and confirmed slower due to halved per-wave VMEM prefetch depth and workspace traffic.

---

## 3. Reproduction

```bash
# Emulator correctness & zero-bank-conflict unit tests (no GPU required):
uv run pytest tests/test_gemm_bf16.py -q

# Full MI300X GPU correctness, HIP-event benchmark & power/clock telemetry:
python3 -m benchmarks.bench_gemm_bf16 --sizes 2048 4096 8192 16384 --warmup 25 --iters 60
```

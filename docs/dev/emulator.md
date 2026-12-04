# Emulator design

`Bound.emulate()` runs a compiled program on the CPU. The same decoded program
can be run through `thin.emu` with explicit memory, execution and checker data.
The purpose is to catch functional mistakes before launching a GPU kernel,
not to predict its elapsed time.

## Execution and memory

The target reader decodes assembly into canonical operations and operands.
A machine holds waves with scalar/vector registers, EXEC and VCC, outstanding
loads and waits. Only active EXEC lanes commit vector results. Reads of
undefined values use poison so an accidental dependency can be diagnosed.

Global buffers retain byte identity, allocation bounds and initialization.
Loads can remain in flight until the appropriate counter wait; premature
register access is a fault. LDS is workgroup-local and tracks conflicting
accesses and barriers: per byte its last writer, the epoch (barriers
passed) of that write, uncovered reads and writes, so a write of another
wave's bytes in the same epoch is a write-write race unless it stores the
value already there (strict mode, `lds_strict_ww`, reports that too) or
both are atomics. A write in flight at a barrier and covered after it is
reported where the byte is next read, as before. Scope checks require policy bits when IPC memory is
used. Rank clusters model cooperating kernels and their progress; lack of
progress is reported as deadlock rather than silently completing. A workgroup of more
work-items than the target holds (1024 on every target) is refused.

A rank holds as many workgroups at once as the target's chip does unless the
schedule's `resident` says otherwise (`0`: every workgroup at once): per unit
(a CU, or a gfx1201 WGP) the least of its wave slots (SIMDs x waves a SIMD),
its VGPR file (the waves' allocations, VGPRs and AGPRs together where they
share it) and its LDS, at least one, times the units — gfx950 256 CUs with
160 KiB LDS each, gfx942 304 CUs with 64 KiB, gfx1201 32 WGPs with 128 KiB;
4 SIMDs each, 8 waves a SIMD on CDNA, 16 on gfx1201. That is the manifest's
`resident` per CU times the CUs (thin-codegen's rule). SGPRs, barriers and
scratch are not counted, and a grid past it runs in rounds as on the GPU, so
a kernel that waits for a workgroup not yet dispatched deadlocks. A
cooperative launch (`bind(..., co_resident=True)`) past it is refused, as
the runtime refuses it.

Instruction counts, bank counts and supported clock observations are model
outputs, not hardware latency estimates. Scheduling, caches and arbitrary
cross-workgroup interleavings are not simulated exhaustively.

## Decoded JSON

`Program.of` accepts a JSON-shaped dictionary. `ins` is an ordered list of
instructions, each with canonical `op`, `kind`, `operands` and `fields`.
Register operands use `{"reg": [file, first, dwords]}`; literal operands use
`{"lit": [32-bit pattern, display text]}`; labels use `{"label": name}`.
Optional `neg` and `abs` flags describe source modifiers. Program metadata
includes label indices, section ranges, user SGPR count and optional PC byte
layout. Encoding methods return these same plain dictionaries.

Lane-mask registers may be supplied as two dwords; the native reader narrows
them to one dword on a wave32 target. This changes register-mask width, not
the target's execution width. Byte layout is required for PC instructions.

## Numbers

Bit-level conversions and ALU routines explicitly handle NaNs, signed zero,
subnormals, fused rounding and destination halves. A host floating-point
operation is used only where its behavior matches the implemented instruction.
Hardware tests include payload-heavy NaNs, cancellation, midpoints and dense
transcendental sweeps. Every dense `gfx1201` WMMA runs through one model of
its dot unit (`machine::dot`): steps of four (f16, bf16 inputs; k 0-3, 8-11,
4-7, 12-15) or eight (fp8, bf8; two quads) exact products, aligned by floor
(a negative accumulator below one grid unit adds nothing while the step's grid
is above D's smallest normal exponent, and -1 unit at or below it),
rounded once per step to D's format (a bf16 D the binary32 rounding's high
half). C's `neg_lo` / `neg_hi` apply to 16-bit inputs only; integer forms
saturate with `clamp` after each half of k. It matches more than 10^5 random,
raw-encoding and edge-case outputs of each dense form measured on an RX 9070
XT bit for bit. `v_swmmac_*` is not emulated. On `gfx942` (measured on an
Instinct MI300X), integer and `f64` DGEMM forms, sequential single-rounded
`f32` SGEMM forms (including NaN payload propagation), `xf32` bitwise mantissa
truncation (`raw & 0xFFFF_E000`) and the 128-bit grouped XDLOP dot model (`f16`,
`bf16`, `xf32`, `fp8`/`bf8`, dense and sparse `v_smfmac_*`, with canonical
`0xFFC0_0000` NaN output) match hardware bit for bit across the hardware suite
(extreme wide-exponent `fp8`/`bf8` randoms remain a documented model limit).

On `gfx950` (CDNA 4 / Instinct MI350X & MI355X, verified offline against
`amdgpu_isa_cdna4.xml`, LLVM 22, `ml_dtypes`, and the CDNA 4 ISA manual,
awaiting silicon confirmation via `pytest -m gfx950`), all 68 `MatrixForm`
entries carry `provisional = True`:

- **OCP FP8/BF8 & sub-byte formats**: `fnuz_fp8 = False` selects OCP `e4m3fn`
  (`±448.0`, `0x7F`/`0xFF` NaN) and `e5m2` (`±57344.0`, `0x7C`/`0xFC` `±Inf`) on
  both shared `v_mfma_*_fp8_*` / `v_cvt_*fp8*` ops and new CDNA 4 ops, alongside
  6-bit `e2m3`/`e3m2`, 4-bit `e2m1`, and 8-bit `e8m0` (`0x00 -> 2^-127`,
  `0xFF -> NaN`).
- **Derived CDNA 4 matrix layouts & MX scaling**: AMD's `matrix_calculator.py`
  has no `cdna4` data, so all 24 new CDNA 4 matrix shapes (doubled-K dense/sparse,
  `v_mfma_f32_*_f8f6f4`, and `v_mfma_scale_f32_*_f8f6f4`) are derived from ISA
  manual §7.1.5 and §7.5.1.3. Narrow 8-VGPR operands (`fp8`/`bf8` in `f8f6f4` and
  doubled-K sparse `B`) stack two 4-VGPR K-halves (`v0..v3`, `v4..v7`), whereas
  6-VGPR FP6/BF6 (`192` bits = 32 × 6-bit packed across dword boundaries) and
  4-VGPR FP4 (`128` bits = 32 × 4-bit) pack one contiguous chunk per lane.
  `v_mfma_scale_*` multiplies each 32-element K block by `2^(ea - 127)` and
  `2^(eb - 127)` before summation (`0xFF` propagates `0xFFC0_0000` only to
  affected rows/columns). The `f8f6f4` and scaled forms sum as measured on
  gfx950 (`Summation::GroupAdds`): groups of 8 consecutive k, each product
  truncated toward zero to a multiple of `2^(E - 13)` (`E` the group's
  largest sum of the elements' exponents as their fields give them, a
  subnormal at its format's least exponent, the scale's exponent added),
  each group's sum rounded to f32 and added to the accumulator (from C) in
  f32. On randn-shaped e4m3 operands it gives 4058 of 4096 hardware sums bit
  for bit and the rest within 32 ulp (`tests/test_emu_gfx950_captures.py`). The manual also allows inline
  constants as scale operands, but LLVM 22 accepts only VGPRs, so thin does too.
- **Scaled/SR conversions & ISA manual discrepancies**: `v_cvt_scalef32_*`
  models default `FP16_OVFL = 0` (`e4m3fn` overflow -> `NaN` `0x7F`/`0xFF`;
  `e5m2` overflow -> `±Inf` `0x7C`/`0xFC`; `fp6`/`bf6`/`fp4` overflow -> `±max`).
  With `FP16_OVFL = 1` the conversions to fp8 / bf8 and to f16 saturate
  (CDNA 4 ISA 7.3) and an overflowing f16 result is ±MAX_FP16.
  Stochastic rounding (`v_cvt_sr_*`, `v_cvt_scalef32_sr_*`) implements unbiased
  add-and-truncate of `23 - mb` top random bits per CDNA 4 manual §7.3 (whereas
  VOP3 `V_CVT_SR_FP8_F32` pseudocode writes `23'U(...)` wrap + RNE; probed in
  `tests/hw/test_gfx950_hw.py`). `v_exp_legacy_f32` and `v_log_legacy_f32`
  (present in `amdgpu_isa_cdna4.xml`, LLVM `isGFX7GFX8GFX9`, and manual Table 12,
  though omitted in Chapter 12's body) follow standard GFX9 legacy semantics
  (`log.legacy(±0.0 / denorm) = -FLT_MAX`).
- **Transpose LDS reads, wide DMA & 64-bank LDS**: `ds_read_b64_tr_b{4,8,16}` and
  `ds_read_b96_tr_b6` transpose 16-lane rows into MFMA input order;
  `global_load_lds_dwordx3` and `buffer_load_dwordx3 … lds` step 16 bytes/lane in
  LDS and leave the 4th dword untouched (manual §9.1.9); and LDS models the
  160 KB (`163,840` B), 64-bank geometry.

### gfx950 hardware captures

`tests/data/emu/gfx950_captures.json.gz` holds single-instruction captures
recorded on an MI355X: the fp8/bf8, f16 and scaled f8/f6/f4 conversions (80
forms, edge inputs and every scale exponent), MFMA operand and result
layouts of the doubled-K, `f8f6f4` and scaled forms (sums exact in any order)
and `f8f6f4` sums that round. Every conversion and layout matches bit for
bit. They settled three readings: a 16-bit VALU result zeroes the
destination's high half on CDNA (`v_cvt_f16_f32`; the f16 arithmetic,
transcendental and int/f16 conversions follow `zeroes_high16` as the 16-bit
VOP2 ops already did); an f16 NaN keeps its sign where a conversion
saturates it (`v_cvt_scalef32_pk_fp4_f16`, `_pk32_fp6_f16`: -6 / -7.5, not
+); and the `f8f6f4` summation above.

### f32 min and max on CDNA

`v_max_f32`, `v_min_f32`, `v_max3_f32`, `v_min3_f32`, `v_med3_f32` (and their
DPP forms) follow the CDNA4 guide's pseudocode with WAVE_MODE.IEEE set, the
mode every compute kernel runs with (12.7 V_MAX_F32 / V_MIN_F32, 12.11
V_MAX3_F32 / V_MIN3_F32 / V_MED3_F32): a signaling NaN gives itself
quieted (S0's first), a quiet NaN gives the other operand, +0 is above -0;
med3 with any NaN is min3, else it compares max3 with the sources by value
(-0 == +0). gfx1201's `*_num_*` ops are maximumNumber / minimumNumber (a
NaN, signaling or not, gives the other operand; med3 compares bits). Each
target states its reading (`Hooks::min_max`). Not measured on CDNA.

### Unverified semantics

A run reports, as non-fatal `unverified_semantics` findings, the ops it
executed whose semantics on the target rest on something other than a
measurement on that target: another target's measurement (gfx950's
transcendentals and `v_dot2*` are gfx1201's units, its fp8 MFMA sums
gfx942's model), an assumption (CDNA `v_rcp_f64` correctly rounded, float
atomics keeping denormals) or a reading the guide leaves open (stochastic
rounding, the division macro, CDNA min / max). One finding per op: its
executions (wave issues), the first instruction that ran it, and what it
rests on. Each target lists its ops (`Hooks::unverified_semantics`; gfx1201
none). A result whose outputs depend on a reported op is as unverified as
the op.

### gfx950 instructions of LLVM-compiled kernels

The `gfx950` reader and machine also take the forms LLVM-compiled and
hand-written kernels use that the DSL itself does not: the SOP family with
signed overflow in SCC (`s_add_i32`, `s_sub_i32`, `s_addk_i32`,
`s_cmpk_*`), `s_bfe_*`, `s_ashr_i64`, the remaining `*_saveexec_b64` /
`*_wrexec_b64`, 16-bit VOP2 ops (the high half zeroed, as on all gfx9),
SDWA (`src*_sel`, `sext()`, `dst_sel`, `dst_unused`; the BYTE selects the
manual marks reserved take their GFX9 meaning), `ds_swizzle_b32` with the
`swizzle(...)` macros, `v_mad_u64_u32` / `v_mad_i64_i32`, `v_lshl_add_u64`,
`v_mov_b64`, the f64 conversions, adds, min / max, compares and classes,
`v_div_scale_f32` / `v_div_fmas_f32` / `v_div_fixup_f32`, scratch
(`scratch_*`, a lazily allocated per-lane buffer of
`.amdhsa_private_segment_fixed_size` bytes; past it is a fault),
`src_shared_base` / `src_private_base` (the apertures amdkfd programs on
GFX9: `1 << 48` and `2 << 48`), GNU numeric labels (`1:`, `1b`, `1f`) and
`*_d16_hi` stores. Each follows the CDNA4 ISA guide's pseudocode
(chapter 12); `crates/thin-emu/tests/data/emu/cdna.json` holds their
golden cases, computed by an independent model
(`tools/emu_cdna_reference.py`, exact rational rounding).

Where the guide is unclear or cannot be right, thin's reading is
provisional (no gfx950 silicon has checked it):

- The division macro. `V_DIV_FMAS_F32` scales by `2^32` in the guide,
  which cannot undo `V_DIV_SCALE_F32`'s `2^64`; thin scales by `2^64` where
  S2's exponent is above 127 and `2^-64` otherwise (the correction the
  tinygrad project measured on RDNA 3), rounding the scaled fma once.
  `1.0 / S1 == DENORM.f64` in `V_DIV_SCALE_F32` is read as the reciprocal
  below f32's normal range, and that branch with a denormal quotient
  scales the denominator by `2^-64` (the guide's `2^64` overflows it). D
  is S0 where the pseudocode assigns nothing; `NAN.f32` is `0x7FC00000`.
  `V_DIV_FIXUP_F32` gives UNDERFLOW as ±0, OVERFLOW as ±∞ and turns a NaN
  quotient into ±∞ (measured on RDNA 3). With these readings LLVM's f32
  division is the IEEE quotient on every input tested (random bits,
  denormals, near-overflow, specials).
- `v_rcp_f64`, `v_sqrt_f64`: correctly rounded; `v_rsq_f64`: `1 / sqrt`
  with two roundings. The guide promises only about 2^29 ulp accuracy.
- MODE's FP_ROUND and FP_DENORM fields (the descriptor's FLOAT_MODE,
  `s_setreg_imm32_b32`) act on gfx1201 and CDNA (emu-code-objects.md section
  10); a float op whose dependence on them is not modelled is refused. Any
  other `s_setreg` field than FP16_OVFL is refused.
- `v_mov_b64` with a 32-bit literal zero-extends it (an f64 source takes
  it as the high dword, CDNA4 §6.2.1.1).

## Provenance

A byte can be untagged, identify a byte of a global allocation, or refer to an
interned accumulator/poison/sum record. Integer byte operations preserve tags
only when they preserve identifiable bytes. Arithmetic normally drops plain
memory provenance. Matrix and supported float rules construct or combine
records describing rows, columns, problem identities and covered K blocks.

The checker interface receives memory and matrix events. The machine itself
knows nothing about matrix layouts or a particular GEMM problem. Caller-owned
tables intern equal records, so comparisons use stable tag identities during
a run. Python's fresh-table context restores the previous tables on exit.

## Experimental GEMM checker — test use only

`thin.emu.gemm` is experimental test tooling, not a supported correctness
certificate. Its API may change. It checks tagged data flow against declared
row-major layouts, dimensions and optional scatter/record mappings. It can
report wrong coordinates, missing or repeated partial sums and invalid stores.

It does not establish numerical accuracy, arbitrary epilogue equivalence,
complete K coverage across every control-flow path or correctness under every
concurrent schedule. A coordinate/provenance match is not an algebraic proof.
Dense `MatrixForm` shapes on `gfx942` and fixed-element unscaled dense shapes on
`gfx950` (MFMA over AGPR/VGPR accumulators, including inputs staged via
VMEM-to-LDS DMA) wire directly into the checker; forms without a wired GEMM
shape model (such as `gfx1201` WMMA, sparse `v_smfmac_*`, or dynamic/MX-scaled
`*_f8f6f4` forms) raise an explicit `EmuLimit` instead of claiming success.
Abstract matrix-form tests also exercise the checker independently of execution.

MX scale provenance tags, scale tables, nibble provenance layouts and pending
scales are not implemented in `thin.emu.gemm` (`thin-emu`'s machine layer
executes `v_mfma_scale_*` and sub-byte `f8f6f4` numerically, while the
experimental GEMM provenance checker refuses them with `EmuLimit`). Unsupported
machine operations and checker events must produce an explicit limit. Use
ordinary emulation output comparisons and hardware checks alongside this
checker; never treat its silence as proof of correctness.

## Fingerprints

`launch(field=...)` on a code-object kernel runs a shadow beside the
machine (`thin_emu::field`, `thin.emu.fingerprint`) that gives every data
element a value in a finite field, so a kernel's dataflow can be compared
with its specification evaluated in the same field on the same random
inputs. It is a test of dataflow, not of numerics: rounding, conversions
and quantization are the identity on field values.

The shadow keeps the value in the byte tags the machine already moves with
data, so moves, permutes, lane exchanges, LDS and memory carry it with no
change. After each modelled arithmetic, selection, conversion and matrix
instruction it recomputes the destination's values from a snapshot of the
sources. The global and LDS atomics the machine hands to an `AtomicHook`,
and the buffer float adds, reach it through the hook's in-order form (each
such operation lane by lane; another hook in the same run is refused); of
these, adds, swaps and compare-and-swaps carry field values, and the
others make their result public. Off, the instruction runs through the machine's usual path.

Each value is a pair `(a mod n, y mod q)`: `q = 2n + 1` a safe prime below
2^29, `n ≥ 3`, `g` of order `n` (`config`, checked by
`fingerprint.check_config`). Add, multiply and fused multiply-add act on
both components; `exp2` maps `(a, _)` to `(⊥, g^a)`, so
`exp2(x)·exp2(y) = exp2(x + y)` holds and online-softmax rescaling cancels;
`ldexp`, `frexp` and dyadic values embed exactly (2 is invertible in both
components; with the default `g = 2`, `g^a` is the embedding of `2^a`);
`rcp` is the field inverse; `rsq`, `sqrt` and `log` are keyed oracles (a
`log2` is kept symbolic so that `exp2` of it cancels). Elements are 1, 2,
4 or 8 bytes. Tag the inputs with random values (`fingerprint.random`),
evaluate the specification in the same field and compare per output
(`fingerprint.decode`).

What a match shows. Two expressions that are distinct, defined polynomials
in independently uniform field inputs agree at a given output with
probability at most `d / n` per component (`d` the degree, `n ≈ 2^28`);
single exponentials of distinct exponent polynomials (a generator of order
`n`) likewise. The bound is about modelled arithmetic only: it says
nothing of keyed oracle or placeholder values, and a match is no evidence
for a path through unsupported or publicized values. That covers a wrong element read,
a dropped or repeated term, a mask or scale applied twice, rows mixed up.
It does not cover:

- sums of exponentials in general, and expressions that agree modulo the
  chosen primes;
- anything below the field's resolution: rounding, quantization, a
  narrower accumulator, a constant off by an ulp;
- choices that depend on the data: max, min, med3 and selects follow the
  machine's float result (a tie between different field values is
  counted, `select: a tie …`), an exp whose result is zero or non-finite
  takes the machine's value, and integer data computed from field data
  (an unsigned float-to-int, an exponent taken from bits, an integer
  atomic) is public, its exact bits its value (`publicized: <op>`);
- integers beyond the quantisation the shadow models. `v_cvt_i32_f32` of
  a finite value in range keeps its field value: truncation toward zero
  is elided, as the float roundings are, and an `int → f32` past 2^24
  rounds the same way. NaN, an infinity or a clamp is counted
  (`conversion: float-to-int …`). The shadow notes the integer the
  machine holds for each field value an integer op makes (a signed
  float-to-int, an integer matrix op). An integer reader (`v_cvt_f32_[iu]32`,
  an int8 matrix operand) keeps a field value only where it reads that
  very integer: a byte that no longer holds it (packed out of range), a
  read with the other signedness, or the bits of anything else are counted
  (`opaque operand: …`). So is an integer matrix sum the machine wraps or
  saturates (`matrix: integer sum wraps or saturates`; WMMA at each half
  of K). The machine does those, and none is a field value's integer;
- operations the shadow does not model: a matrix form it does not model
  gets deterministic pseudo-random placeholder values (counted `matrix:
  …`), so a comparison of the outputs it reaches is inconclusive (the
  placeholders may collide or cancel); a value that is no whole element is
  opaque (counted `opaque operand: …`).

Constants. A literal of the instruction stream (or a register an
instruction loaded with one) may stand for a named constant: a small
rational, one times `log2 e` or `ln 2`, or a square root of a rational.
So may data the caller declares (`field={"constants": [...]}`, a scale
argument the host computed; counted `constant: declared data`). Any other
public value, loaded or computed, f32 or f64, is its exact value; so is a
named constant with no value in the field (a denominator that is zero
modulo `n` or `q`, counted `constant: no field value …`). Arithmetic on
public values keeps its field value (`log2 e · 1/8`), and an f32 square
root or reciprocal square root of a public value is the named constant
its result matches (the f64 forms are keyed oracles).

`Run.field` maps each buffer argument (an array: a copy; a `Buffer` or
`(Buffer, offset)`: a live `FieldTags` view up to the buffer's end) to its
tags after the run, and `Run.reports["field"]` holds the shadow's counters.
Tags given for arguments whose memory overlaps are written in argument
order, the last write winning.
`only=` runs a subset of the grid's workgroups.

## Precision lint

`launch(field={"mode": "precision"})` runs the same shadow with other
tags: instead of a field value, each value carries where it lost
precision (`thin_emu::field::lint`). It is a structural check that reads
no tolerance and compares nothing: a finding suggests a place to
investigate; it does not explain a numerical mismatch, and no finding
does not rule out precision loss. `Run.reports["field"]` counts, naming
instructions by their text (and source line when known):

- `precision: narrowed at A re-enters arithmetic at B`: a value narrowed
  to a 16- or 8-bit format at `A` is read by arithmetic at `B` as an
  operand or accumulator (an FMA's addend, a matrix unit's C, a dot2's c,
  a mixed FMA's addend or f32 source; `… re-enters an accumulator …` for
  a float atomic add). The narrowings recognised: conversions; an integer
  add of 0x7fff or 0x8000 to the bits of an f32 the lint tracks (the
  bit-level bf16 rounding); a shift right by 16 or an `and 0xffff0000` of
  one; and a byte move that keeps part of a tracked f32, named by the
  instruction that reads it (`an f32 kept in part by a byte move …`);
- `precision: 16-bit arithmetic at B`, `precision: 16-bit atomic
  accumulation at B`;
- `precision: constant X at B … looks like K but is not its nearest
  f32`: an f32 literal (or a register an `s_mov_b32` / `v_mov_b32` loaded
  with one) read as an f32 by arithmetic is close to a named constant `K`
  (as in "Fingerprints") without being its nearest f32. A guess about
  intent.

A narrowed value read in the instruction's own narrow input format (A or
B of a 16- or 8-bit matrix form, a dot2's products, an f16 product source
of a mixed FMA) is counted apart (`precision (sanctioned): …`). A narrowed
value stored to memory is no finding: storing is what narrowing is for.
`site <id>: <text>` names the narrowing sites.

The tags after the run say, per output element, whether it holds a
narrowed value, was computed from a narrowed value that arithmetic read
(or by 16-bit arithmetic), from a sanctioned one, or holds part of an f32
that a byte move truncated (`thin.emu.fingerprint.decode_precision`, with
one representative site per element: not complete provenance, and
instructions of identical text share a site). A caller comparing an
output with an f64 reference can use them as a hint where to look.

What it does not follow: scalar arithmetic (scalar loads and lane reads
are followed), forms it does not model, and data it does not track (a
public input masked to its high half is not seen as narrowed). A matrix
op takes the union of its sources' states over the wave, so it can
over-attribute; DPP reads follow the lane routing and write only the
lanes and bytes the instruction writes, as every result does.

Tags. A lint tag has the field flag and a byte-position / width
combination no field value's tag has (`fingerprint.is_precision`), so the
two never read as each other. A launch refuses given tags of the other
mode, and a buffer argument the caller keeps (`Buffer`, `(Buffer,
offset)`) that holds the other mode's tags from an earlier launch, unless
its tags are given; lint tags kept from an earlier precision launch keep
their state with site 0 (the site table is the launch's own). The field's
`config` and `constants` do not apply (refused).

## Error classes

What a run reports to a kernel writer, and as which error, is in the
language reference, [lang.md 11.4](../lang.md#114-emulating). In
`thin.emu`: `EmuError` is an invalid program or a violated execution
claim, `EmuLimit` behavior the model cannot execute or check, `Deadlock`
no modeled wave making progress, `IpcPolicy` an access lacking the
required policy, `RegisterInFlight` an access before an asynchronous
load has retired.

Each of these carries `.finding`, a `thin.emu.Finding`: `kind` (one of
`unsupported`, `launch`, `out_of_bounds`, `lds_race`, `missing_wait`,
`uninitialized_read`, `deadlock`, `limit`, `ipc_policy`, `scope`, `fault`,
and, from the checks that report them, `encoding`, `hazard`, `hazard_hw`, `global_race`,
`global_race_unverified`, `same_address_store`, `unverified_semantics`,
`buffer_range_short`),
`site` (the instruction's
index, its byte offset in the code object, text, listing line, and the rank,
workgroup and wave running it; none outside an instruction), `detail` (the
address, buffer, offset, bytes and, for a race, the other party, as far as
the origin knows) and `message`, the exception's text unchanged. The class
stays the cause's; `kind` refines it (a stalled run is a `Deadlock` of kind
`limit`). A code-object launch's `Run.findings` lists the non-fatal
findings: launch notes and the stale reads the flight model served
(`global_race_unverified`).

Assembly-reading errors remain value errors rather than runtime kernel faults.
PC instructions require assembler byte layout; literal-extension words are not
instruction boundaries. Alignment gaps advance to the next decoded row, and
implicit padding nops do not contribute to decoded-instruction statistics.

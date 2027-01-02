# Changelog

Notable changes to thin, newest first. Versions follow semantic
versioning; before 1.0 a breaking release raises the minor version.

## 0.2.1, 2 January 2027

**Fixed**

- On gfx942 and gfx950 a kernel could read the LDS before its own load from memory into it had landed, and compiled
  without a word. Such a kernel is refused now, with both lines and the wait to write. So is one that reads or writes
  bytes of the LDS and then loads over them from memory without a wait. A kernel that did this by mistake needs a
  `b.wait` of the region. Nothing changes on gfx1201.
- Some kernels were refused for want of registers although they fit, and others took more registers than they need, so
  that fewer of their waves ran at once. The compiler now tries a second way to place the values and keeps the one that
  takes fewer registers. The register numbers of some kernels change.
- When the two accesses are of one wave, the emulator's `lds-race` says so. It spoke of two waves.
- When a kernel did not compile in a process of a pool, you got `TypeError: cannot pickle code objects`. Now you get the
  error itself, with your lines.
- Errors of `profile()` point at your call, no longer at a line of thin.
- On gfx942 and gfx950, `op("v.mbcnt.lo.u32.b32", 0xABCDE, a)` was refused, as any VALU op without a short form was when
  its first operand was a literal. Now the literal goes into a register first.
- On gfx942 and gfx950, adding a constant to a 64-bit value in VGPRs took an `s_mov_b32` and an SGPR that it did not need.

**Else than before**

- `profile()` refuses a GPU whose clock was limited by hand, as the limit is gone afterwards. `profile(drop_limit=True)`
  goes on.

## 0.2.0, 31 December 2026

thin written anew: the compiler, the emulator, the language's front end and the runtime. The language is the same, and
most kernels compile as they are, those of the README and the tutorials among them. What
is below this entry is of the thin before it, and what it lists as unreleased never was in a release.

**New**

- Errors point at your line, with the lines that explain it and what to write instead.
- The emulator checks waits, bounds, LDS and global races, stale caches and claims in every run, and names your line. A
  1024 x 1024 f16 GEMM takes 15 ms, was 2.6 s.
- A kernel compiles in about 10 ms, was 160. So there is no cache.
- `call.profile()` says on which of your lines the time goes, on gfx1201.
- Numpy arrays run on a GPU, without torch.
- `thin.compile(generator, "gfx942")` names the target. In a thread or a process of a pool it has to: there is no default.
- Memory and LDS instructions are methods too: `b.global_load(a, off, x)`. `b.emit(O.global_load(a, off, x))` stays.
- The wheel is for x86-64 CPUs with AVX2, and for Linux alone. There is none for macOS.

**Else than before**

| Before | Now |
|---|---|
| `thin.runtime`: `Bound`, `Kernel`, `KernelDef` | `thin.Call`, `thin.Kernel`, `thin.KernelDef` |
| `kernel.run(grid, args)` | `kernel.bind(grid, args).run()` |
| `bind(.., co_resident=True)` | `b.need("co_resident", why)` in the kernel, which knows |
| `emulate(sched=..)` | `emulate(seed=n)`: another order of the waves for each `n` |
| `thin.runtime.DeviceFault`, `NotEmulated`, `thin.emu.EmuError` | `thin.RunError`, whose `findings` have a code each |
| `ScheduleError` and others of `thin.ir` | the same names in `thin.errors`, all a `thin.Diag` |
| `thin.Refused`, raised by a `host` | `thin.LaunchError`, or a `ValueError` |
| `thin.emu.codeobject`, `hunting`, `cluster` | `thin.emu.CodeObject(file).kernel().launch(..)`, `thin.emu.run(rank0, rank1)` |
| `b.wait_on_use`, `b.land_arguments` | `b.wait` where the value is needed |
| a branch out of `b.lanes(..)`, or into one | refused: it left lanes off |
| `thin.lib.xwg` | the same name, less to say: [docs/lang.md](docs/lang.md), 12 |

**Gone**

| | Instead |
|---|---|
| `thin.opspec`: `Spec`, `In`, `Out`, `implements`, `check`, .. | a function of yours that binds a kernel, or `KernelDef(host=..)`; compare the output yourself |
| `thin.group` | `thin.emu.run` takes a list of calls for each rank; on GPUs nothing |
| `thin.buffer` | arguments of kind `scratch`, `kept`, `carried`; an array of yours between two kernels |
| `thin.formats` | `ml_dtypes`; `examples/gfx1201/gemm/formats` packs quantized weights |
| `thin.lib.comm`, `thin.lib.folds` | nothing |
| the compile cache: `use_store`, `THIN_STORE`, `StaleEntry` | not needed |
| `thin.declare`, `thin.overriding` | parameters of `thin.compile(generator, ..)` |
| `thin.verify`, `Call.hints`, `Call.verify`: the way to an outside prover | nothing; [docs/checks.md](docs/checks.md) says what the checks prove |
| the lift: a code object back to thin's IR | `thin.emu.CodeObject` runs it and `kernel().check()` checks its waits, no more |
| `b.alias_ok`, `b.raw_exec`, `b.hold`, `b.undefined`, `b.steady_state_check`, a kernel's own passes | nothing |
| `metron`, the package that races kernels | it is in the history; `call.time()` times one |
| the bank model of the LDS, counts by class | nothing |
| the tutorials and `docs/dev/` | [docs/lang.md](docs/lang.md), [DESIGN.md](DESIGN.md) |

## 0.2.1, 2 January 2027

- Runtime: `Bound.profile(counters=None, trace=False)` runs the call once on a gfx1201 with
  hardware perf counters (SQ, GL2C, GRBM) and an SQ thread trace, through the ROCm runtime
  already in the process on a queue of thin's own, PM4 command buffers around the dispatch;
  returns a `thin.profile.Profile` (`counters`, `trace.listing(wave)`).
  It only measures: guards refuse counts taken outside the stable power state, an `SQ_WAVES`
  other than the launch's waves, and gated SQ counters. The GPU is held in the peak stable
  power state through a DRM context for the call (peak: the board's power limit still sets the
  clock, as outside a profile; standard pins it low) (one holder at a time; on release the driver
  returns to `auto`); thin never writes sysfs. The hardware tests check the counters and the
  trace against the emulator. docs/lang.md 11.5.
- Emulator: executions by instruction (`Reports.pcs`, every run) and each wave's instruction
  sequence (`Options.wave_sequences`, `Reports.sequences`).
- Runtime: `Bound.emulate(sched, poison=True)` starts the kernel's scratch as the poison pattern and
  reports a read of a byte of it the kernel did not write as an `UninitializedReads` warning
  (`Device.poison`, a no-op on a GPU).
- Emulator: a read-modify-write is never served a stale value by the flight model (the writes to a
  location form one order and an RMW reads the one just before its own): the false `StaleReads`
  on cross-workgroup arrival counts.
- Emulator: `v_fract_f32`, `v_cvt_flr_i32_f32`, `v_cvt_rpi_i32_f32`, `v_sad_u32`, `v_msad_u8`,
  `v_lerp_u8`, CDNA `v_max_f16` / `v_min_f16` / `v_pk_max_f16` / `v_pk_min_f16` (IEEE mode),
  `neg_lo` / `neg_hi` on `v_pk_{fma,mul,add}_f16`, the SDWA `v_cvt_f32_{fp8,bf8}` (a byte by
  `src0_sel`); each bit for bit against gfx942 captures (special values included).
- Emulator, CDNA IEEE-mode f32 min / max: two quiet NaNs give S0 (was S1); `v_med3_f32` compares
  its max3 with S0 / S1 by bits (−0 and +0 differ: med3(−2, −0, +0) = −0). Measured on gfx942 over
  every pairing of quiet / signaling NaNs, signed zeros, infinities and numbers.
- Emulator, gfx942 MFMA: the float XDL forms sum in the aligned adder measured on gfx942
  (`Summation::AlignedGroups`: groups of 128 / input bits, products truncated toward zero, their
  sum and the accumulator floored at fixed widths below the group's alignment exponent): the f16,
  bf16 and xf32 forms bit for bit on every captured lane; an xf32 product past f32's range is an
  infinity (both signs: the default NaN). A group sum overflowing to ±inf now stays infinite in
  the later groups (it was decomposed as a finite value). Captures in
  `tests/data/emu/gfx942_captures.json.gz`.
- Emulator, gfx942: `v_dot2_f32_f16` / `v_dot2c_f32_f16` sum as the hardware's aligned adder does
  (products truncated toward zero, their sum and S2 floored at fixed widths below the largest
  alignment exponent, one rounding; a NaN source gives the default NaN), fitted to 356,874
  captured lanes, every one matched; `v_div_scale_f32` decides by exponents (gfx1201's measured
  rule) and passes a signaling NaN S0 through, matching 131,072 captured lanes.
- Hazards against the hardware, timing: the gfx942 model counts what interleaved instructions
  cover as measured (4-byte 1 wait state, 8-byte 7/6, packed f32 6, transcendental 4; a matrix
  op waits for the matrix pipe, busy for each matrix op's passes), in sixths of a wait state
  (`hazards::Timing`, `hazards::elapsed`); `hw_pairs` takes the instructions' encoding lengths.
- Hazards against the hardware: `thin_targets::hw_bounds` gives each CDNA wait-state rule the
  hardware's bound, measured on gfx942 (MFMA results by register, packed-f32 fillers as 6 wait
  states, SGPR constant reads 0, lane selects 4, ...; gfx950 unmeasured). The static check's
  findings carry `detail.hw` (`inside` / `outside` / `unmeasured`); the emulator executes a read
  inside a measured bound as the hardware does: a fatal `hazard_hw` finding, the old value under
  `fatal="assume"`, POISON under `"continue"` (`checks={"hazards_hw": "measured" | "all" |
  "off"}`). Wait-state rules are named (`Rule.name`). docs/dev/hazard-rules.md, "Hardware bounds".
- Emulator: an LDS write that leaves the bytes as they were (a plain write of
  the value an earlier write left there) is not recorded as their writer, so a
  read of them is no race against it (except under strict write checking).
- Emulator: `v_dot2c_f32_f16`; SDWA `v_add/sub_u16`, `v_add/sub_u32` with
  clamp (saturating).
- Emulator, false positives removed (each a read whose value cannot depend on
  the order): the scope model lets several L2s hold bytes they all stored with
  the same value (a read through any of them, or after any write-back, gets
  them); a global read after the reader's own write that another wave
  repeated unordered with the same bytes is no longer a definite race; an LDS
  write of the bytes already there is no WAR race (except under strict
  write checking). A loop that reads a clock is no longer parked as a spin
  (a poll bounded by elapsed time ends when the time passes).
- Emulator: `v_cvt_pk_bf16_f32 … clamp` ([0, 1], NaN to 0); an access to an
  unmapped address names the buffer it lies past and by how many bytes.
- Emulator: SDWA `v_max/min_{u32,i32,u16,i16}`; `v_pk_mad_u16` / `v_pk_mad_i16`.
- Emulator: `global_atomic_add_f64` is a float add (it was an integer add of
  the bits); f64 atomic min / max are refused. On gfx942 / gfx950 a vector
  memory op written with `glc`, `slc` or `dlc` is refused (their cache bits
  are sc0 / sc1 / nt; LLVM refuses those spellings); it was taken, and an
  atomic did not return.
- Emulator: its race, scope and flight tables hash with a multiply-xor
  hasher instead of SipHash (about 8% faster on an MFMA-heavy kernel).
- Emulator: 64-bit vector atomics other than add and max computed an add
  (`global_atomic_cmpswap_x2`, `smax_x2`, `swap_x2`, `and/or/xor_x2`, …);
  each now computes its own op, signed or unsigned as spelled, and an
  unknown one is refused. 32-bit `global_atomic_cmpswap` is emulated.
- Emulator: the MFMA exact group sums run in 64-bit integers where every
  product fits (about 1.5x faster on fp8 dots, bit for bit the same).
- Emulator: a float inline constant (±0.5, ±1, ±2, ±4) read as an f16 source
  of `v_fma_mix*` is that value in binary16, as LLVM folds it; 1/(2*pi) there
  stays refused.
- Emulator: a launch holds as many workgroups at once as the target's chip
  does (per CU or WGP the least of wave slots, VGPRs and LDS, times the
  CUs: the manifest's `resident` rule) unless the schedule sets `resident`;
  `resident=0` still holds every workgroup at once. A cooperative launch
  past the chip's residency is refused instead of deadlocking.
- Line syntax: `neg(c)` is the neg modifier on a constant (`-1` stays the
  constant -1), as LLVM writes it. The decoders no longer refuse an
  instruction with the neg bit on an inline constant or literal; it prints
  and re-encodes as `neg(c)`.
- Emulator: MODE.FP16_OVFL clamps an overflowing f16 add / sub / mul / fma
  (and the packed f16 forms) to +/-MAX_FP16, keeping true infinities, on
  gfx942, gfx950 and gfx1201; other f16-result ops stay refused while it is
  set.
- Emulator, CDNA: denormal flushing and round modes. MODE's FP_DENORM and
  FP_ROUND (the descriptor's FLOAT_MODE, `s_setreg`) act on gfx942 and gfx950
  as on gfx1201, with the CDNA guides' layout and per-op rules: packed f32 ops
  (op_sel / neg_lo / neg_hi), DPP f32 add / sub / mul, `v_cvt_pk_f16_f32`
  (rounds by MODE), f32 to bf16 and f16 to f32, `v_max3/min3/med3_f32`, the f32
  division steps; MFMA ignores MODE except `V_MFMA_F32_*_F32` (refused under a
  flushing mode); any other float op under a non-default MODE is refused. A
  kernel whose descriptor flushes denormals now loads instead of being
  refused. DSL launches start from MODE's defaults and `s_setreg` changes it
  there too (it was accepted and ignored).
- CDNA: the encoder refuses a 32-bit literal that a 64-bit integer operand
  would read as another value (zero-extended for an unsigned or binary operand,
  sign-extended for a signed one: `s_and_b64 s[0:1], s[2:3], -256`,
  `s_ashr_i64 s[0:1], 0x80000000, 1`), where it wrote the low dword; the decoder
  gives a signed 64-bit operand's literal its sign-extended value. thin's own
  code generation never wrote such a literal (the DSL refuses a 64-bit constant
  past 2^31, gfx1201's encoder already refused it).
- Emulator, CDNA: the SDWA forms of `v_mul_i32_i24` and `v_mul_hi_i32_i24`.
- Emulator: a 32-bit literal on a 64-bit scalar operand is zero-extended, as the
  ISA manual says for unsigned integers ("64-bit unsigned integer: zero extended
  to 64 bits; 64-bit signed integer: sign extended"), and sign-extended only for
  the signed ops (`s_ashr_i64`, `s_bfe_i64`'s source). It was sign-extended for
  every op: `s_mov_b64 s[0:1], 0x80000000` (how compiled code writes the pair
  (-0.0, +0.0)) gave s1 = 0xffffffff, a NaN, and everything downstream NaN.
- Emulator, CDNA: `ds_wrxchg_rtn_b32` (the data written, the old word returned).
- Emulator, CDNA: `v_fma_mixlo_f16` / `v_fma_mixhi_f16` round `a * b + c` once to binary16 from the
  exact sum (an addend far below the product still breaks a tie); `v_cvt_pknorm_{i16,u16}_f32` scale
  by 32767 / 65535 exactly before rounding. Both measured on gfx942 hardware.
- Emulator, gfx942: `v_rcp_f64` / `v_rsq_f64` / `v_sqrt_f64` are refused: the hardware approximates
  them (as on gfx1201). The f32 / f16 transcendentals, `v_fma_mix_f32`, packed f16 arithmetic,
  `v_div_fmas_f32` / `v_div_fixup_f32`, f32 min / max / max3 / min3 and the stochastic-rounding fp8 /
  bf8 conversions, measured bit-exact on gfx942, are no longer reported as unverified semantics there.
- Emulator, CDNA: `s_bfm_b64` (((1 << S0[5:0]) - 1) << S1[5:0], e.g. into EXEC).
- Emulator: GPR index mode found the operand roles only for unsuffixed
  spellings; an `_e32` / `_e64` spelling (`v_cvt_f32_i32_e32`, as compiled
  code writes it) stopped the run. Its form is now looked up without the
  suffix.
- CDNA: GPR index mode. `s_set_gpr_idx_on sN, gpr_idx(...)` decodes and
  assembles (its 4-bit operand enable mask) and runs, with
  `s_set_gpr_idx_off`, `s_set_gpr_idx_idx` and `s_set_gpr_idx_mode`: while
  MODE.GPR_IDX_EN is set, a VALU instruction's VGPR operands the mask enables
  (SRC0, SRC1, SRC2, DST, by the form's operand roles) are moved by M0[7:0];
  an index past the file is a fault. `Ins.roles` carries the operand roles.
- CDNA: `v_readfirstlane_b32` / `v_readlane_b32` take VCC as their
  destination, and an fp8 / bf8 source (`v_cvt_f32_fp8_e32 v5, 0x7e`) a
  literal, as compilers write them. Code objects whose instructions hold an
  inline constant's value as a literal (`s_addc_u32 s1, s1, 0xffffffff`)
  load: the loader reads them as thin writes them (`as_written` on CDNA), as
  it already did on gfx1201. Together these were 517 of 14262 kernels of a
  set of compiled HIP objects that did not load; all of them load now.
- Emulator, CDNA: MODE.FP16_OVFL on the conversions to f16
  (`v_cvt_f16_f32`, `v_cvt_pk_f16_f32`, `v_cvt_pk_rtz_f16_f32`,
  `v_cvt_scalef32_[pk_]f16_{fp8,bf8}`): an overflow is ±MAX_FP16, an
  infinite source stays infinite ("an overflowed FP16 result is clamped to
  +/- MAX_FP16, regardless of round mode, while still preserving true INF
  values"); other f16 results under FP16_OVFL are still refused. Returning
  64-bit atomics (`global_atomic_add_x2 ... sc0`: the old value in both
  dwords), `op_sel` / `op_sel_hi` on the packed 16-bit integer ops and
  `v_pk_mul_lo_u16`, `s_flbit_i32_b32` / `_b64`, `v_fmac_f64`, and the SDWA
  form of `v_mul_hi_u32_u24`.
- Code objects: loading a kernel decoded every function of the image and read
  its text back twice (each function alone, then all together), for each
  kernel loaded: about 0.9 s and 145 MB per kernel of an image with 649
  kernels. The image's code is now decoded and read back once (one read, the
  per-function reads only to find a function that does not read back) and
  shared by the kernels' launch specs (`LaunchSpec.code` is an `Arc`): the
  first kernel 0.47 s, each further one 0.02 s, 100 kernels in 507 MB.
- CDNA: `s_call_b64 sdst, label` decodes, assembles (the branch offset in
  SIMM16, like SOPP branches) and runs in the emulator (the next
  instruction's address into SDST, then the branch; `s_setpc_b64` returns).
- Emulator: the happens-before race check (`global_races: "hb"`) no longer
  costs waves² memory. A vector clock was dense over every wave of the launch
  (wave i's clock had i components, almost all empty: ~28 GB at 42k waves);
  it now keeps only the waves it synchronised with. A wave's clock is freed at
  its end (folded into its rank's launch frontier, all that reads it later),
  and a release's clock is shared by every chunk and RMW that carries it
  instead of copied. 16k waves through a barrier each: 4.3 GB → 0.4 GB.
- Emulator, CDNA: the SDWA form of `v_ashrrev_i16` (the selected, extended
  source shifted as an i16; the low half of the result).
- Emulator: an LDS load may write over the registers of an earlier LDS load
  of its wave still in flight, as VMEM loads already could on targets that
  write VGPRs in order: LDS ops of a wave return in issue order, so the later
  one wins. A read of the registers in flight is still a missing wait.
- Emulator, CDNA: `v_pk_sub_u16` / `v_pk_sub_i16` (each half wraps); the SDWA
  forms of `v_cvt_{i32,u32}_f32` and `v_cvt_f32_{i32,u32}`; `v_cvt_pk_u8_f32`
  (round to nearest even, clamp to [0, 255], NaN 0, into the selected byte).
- Emulator: a memory op skipped past a fatal finding (`fatal: "continue"` /
  `"assume"`) still counts on its wait counter, so a later `s_waitcnt` retires
  what it would on the GPU; it reported a missing wait on an older load that
  the wait did retire. A skipped LDS DMA load no longer poisons its address
  register (it has no destination register).
- Emulator, CDNA: `v_cvt_pknorm_{u16,i16}_f32` (clamp, scale, round to
  nearest even, NaN 0), `v_swap_b32`, `v_pk_{min,max}_{u16,i16}`, the DPP
  forms of `v_add_co_u32` / `v_sub_co_u32` / `v_subrev_co_u32` and their
  carry-in forms (the carry written in the lanes DPP writes), and the SDWA
  form of `v_cvt_pk_f32_{fp8,bf8}` (`src0_sel:WORD_1` converts bytes 2-3).
- Emulator, CDNA: a VMEM-to-LDS DMA lane whose LDS destination is outside the
  workgroup's LDS is masked off (no read, no LDS write) instead of stopping the
  run, and M0 gives only the LDS offset's low 18 bits, as the ISA manual says
  ("Memory Buffer to LDS does NOT return a memory violation if the LDS address
  is out of range, but masks off EXEC bits of threads that would go out of
  range"; "LDS_offset = 18-bit unsigned byte offset from M0[17:0]"). Compiled
  code skips a masked transfer this way, with M0 = 0x7fffffff.
- Emulator: two more memory costs that grew with the launch. The global race
  shadow interned every reader set it made and kept it, so a chunk read by k
  waves cost k² (a weight every workgroup reads); a set no shadow byte holds
  is now freed (1 MB read by 256 workgroups: 392 → 65 MB). And each wave made
  its GEMM provenance entries for every register at dispatch (~0.85 MB a wave
  with 768 registers, all waves of a grid being resident); they are made on
  first use.
- Emulator: a launch's memory no longer grows by about 50 bytes per byte it
  stores. The flight model kept every store's byte offsets and per-byte
  previous writers (24 bytes a byte) to the launch's end; they serve only a
  stale read, which needs the previous bytes, so a store drops them with its
  previous bytes once performed (or its wave ends) unexposed. The scope model
  packs its per-byte holding L2 and write count into one word (12 → 8 bytes).
  A copy kernel over 64 MB peaks at 1.7 GB instead of 3.5 GB; what remains per
  stored byte is its tag (8, a tagged buffer), the scope word (8) and the
  flight model's last writer (4).
- Emulator, gfx950: single-instruction hardware captures (MI355X) in the
  tests (`tests/test_emu_gfx950_captures.py`): 80 conversion forms and 26
  MFMA layouts match bit for bit. They fixed three readings: a 16-bit VALU
  result zeroes the destination's high half on CDNA (`v_cvt_f16_f32`, and by
  the same rule the f16 arithmetic, transcendentals and int/f16
  conversions); an f16 NaN keeps its sign where a conversion saturates it
  (`v_cvt_scalef32_pk_fp4_f16`, `_pk32_{fp6,bf6}_f16`); and the `f8f6f4` /
  scaled MFMA summation is the measured one (`Summation::GroupAdds`: groups
  of 8, products truncated 13 bits below the group's largest field-exponent
  sum, each group added in f32), 4058 of 4096 sums bit for bit and the rest
  within 32 ulp where the group-of-32 model was off by up to 2·10^6 ulp.
- Emulator: a returning FLAT atomic (`vdst, vaddr, vdata`) is a pending load
  until its counter's wait; it was written at issue, so a read without the
  wait went unreported, and on gfx1201 it counted on STOREcnt instead of
  LOADcnt. Whether an atomic returns now comes from its form (a written
  first operand) and, where both forms share the operands (buffer atomics),
  the target's returning hint: a gfx1201 buffer atomic without
  `TH_ATOMIC_RETURN` no longer holds its data register as pending, and a
  float buffer atomic with it now writes the old value.
- Emulator, CDNA: `v_max_f32`, `v_min_f32`, `v_max3_f32`, `v_min3_f32`,
  `v_med3_f32` follow the CDNA4 guide with IEEE mode (12.7, 12.11): a
  signaling NaN gives itself quieted, and med3 compares values. They ran as
  gfx1201's maximumNumber ops. A target states its reading
  (`Hooks::min_max`).
- Emulator: `unverified_semantics` findings (not fatal): a run lists the ops
  it executed whose semantics on the target rest on another target's
  measurement, an assumption or an open reading of the guide, with their
  executions and what they rest on (`Hooks::unverified_semantics`). On
  CDNA: the transcendentals, `v_dot2*`, `v_fma_mix*`, float atomics, the
  division macro, min / max, stochastic rounding, transpose LDS reads,
  permlane swaps and gfx950's MFMA sums.
- A VMEM-to-LDS DMA's immediate offset moves the LDS address as well as the
  memory address (CDNA3 / CDNA4 ISA: LDS_ADDR = LDSbase + M0 + inst_offset +
  lane * size; LLVM's load-to-LDS intrinsics alike). Code generation now
  sets M0 to the destination less the immediate (a constant destination
  below it takes the immediate into the address register instead), so data
  lands at the destination; it used to land `offset` bytes past it (the
  gfx950 bf16 GEMM's B sub-tiles past the first: `offset:32/64/96`). The
  LDS range check counts the immediate; the emulator writes LDS at
  `M0 + offset + lane * size`.
- Emulator: the precision lint (`launch(field={"mode": "precision"})`):
  located narrowings to 16- or 8-bit formats that re-enter arithmetic or
  an accumulator, 16-bit arithmetic, and f32 literals that stand for a
  named constant but are not its nearest f32; per output element, whether
  a narrowing reached it (`thin.emu.fingerprint.decode_precision`). Docs:
  `docs/dev/emulator.md`, "Precision lint".
- Emulator: fingerprints of a code-object launch (`launch(field=...)`,
  `thin.emu.fingerprint`, `thin_emu::field`): a finite-field value per
  element carried through the run (exp2 as a power of a generator, so
  online-softmax rescaling cancels), to compare a kernel's dataflow with
  its specification evaluated in the same field on random inputs. `only=`
  runs a subset of the grid's workgroups. Docs: `docs/dev/emulator.md`,
  "Fingerprints".
- Emulator: `AtomicHook::in_order` (default off, the contract unchanged):
  an in-order hook sees every global and LDS atomic lane by lane, each
  lane's tags applied before the next reads them, and a returning atomic
  gives its old value the memory's tags. `Buffer.tags_span` reads the tags
  of a span.
- Emulator: a static hazard check of loaded code (`KernelSpec.hazards()`,
  `thin_lift::hazard_check`): an instruction whose wait states,
  `s_wait_alu` counts or VALU op the stream does not provide is a `hazard`
  finding. On the whole-kernel bundle's 39 LLVM-compiled gfx1201 kernels it
  finds none. Lifting for analysis takes `v_cmpx_*_e64` with its EXEC
  operand, DPP `bound_ctrl` / `fi`, 16-bit halves, `ttmp6`, `ttmp8` and the
  aperture registers.
- Emulator: a dynamic hazard check. A launch replays the windows of
  instructions each wave executed through the hazard model and reports, as
  non-fatal `hazard` findings in `Run.findings`, the static check's flags
  that hold on a path the launch took (`launch(checks={"hazards": "auto"})`,
  the default; `"dynamic"` also watches code the static check could not
  rebuild; `"off"`). Static-clean code costs nothing; `Run.reports` gains
  `hazards_checked`.
- Loaded gfx1201 code: a VOPD with one VGPR on a source port of both halves
  and OPY reading OPX's destination is an `encoding` finding (LLVM refuses
  such a pair: it issues over more than one cycle). An `s_wait_alu` whose
  packed value sets the bits no count holds (LLVM 23's 0xfffe for
  `depctr_sa_sdst(0)`) keeps its bytes and is checked for hazards by its
  counts (it stopped the hazard check before).
- gfx950: a `v_mfma_scale_*` whose load-scale word sets op_sel[2] or
  op_sel_hi[2] (bits that select nothing, which an assembler drops) decodes,
  prints the third bit and encodes back to its bytes (it was refused, which
  left such code unloaded and unchecked).
- Emulator, gfx942 and gfx950: buffer integer atomics (`buffer_atomic_{add,sub,and,or,xor,
  smin,smax,umin,umax,swap}`, returning by the hint; a lane past num_records
  does nothing and returns 0), and the global ones' `sub`, `and`, `xor`,
  `smin`, `smax`.
- Emulator, gfx942 and gfx950: `s_sext_i32_i8`, `s_pack_{ll,lh,hh}_b32_b16`,
  `v_ffbl_b32`, `v_ffbh_u32` run, and SDWA compares of 16-bit integers
  (`v_cmp_*_{i16,u16}_sdwa`).
- Emulator, gfx942 and gfx950: MODE.FP16_OVFL (MODE[23]) may be set with
  `s_setreg`: conversions to fp8 / bf8 clamp past-max values to the largest
  finite (CDNA 4 ISA FP16_OVFL rule) while it is set; an op writing an f16
  result while it is set is refused (that clamp is not modelled).
  `vcc_hi` reads and writes the high half of the wave64 VCC.
  `v_cvt_f16_f32` runs with SDWA.
- Emulator, gfx942 and gfx950: `s_setvskip` (while VSKIP is set, vector
  instructions do not issue).
- Emulator, gfx942 and gfx950: `global_atomic_pk_add_bf16` / `_f16` run
  (returning and not), as their buffer forms do.
- Emulator, gfx942 and gfx950: `v_mul_u32_u24` and `v_mul_i32_i24` with DPP,
  `ds_permute_b32`, and `v_add_i32` / `v_sub_i32` (with clamp) run (they
  stopped as not emulated). A code object's VGPR at or past ACCUM_OFFSET is
  the accumulation register it aliases in the unified file (it stopped as
  past the register file), a range across the split dword by dword.
- gfx942 and gfx950: a 64-bit operand's literal 0xfffffff0..0xffffffff
  (zero-extended, so no inline -16..-1) decodes; it was refused.
- The foreign-code hazard checker on gfx942 and gfx950 no longer asks a wait
  state between a VALU writing a VGPR and a `v_writelane_b32` into it (CDNA
  ISA Table 11 and LLVM name `v_readlane` src0 only), nor between a VALU
  writing an SGPR and an SMEM instruction reading it (Table 11 lists VMEM
  reads; LLVM's SMRD hazard is SI's); thin's own code keeps both.
- Emulator: a code object launch takes `None` for a null pointer and a
  `thin.emu.Buffer` of the code object's memory (or `(buffer, offset)`) as
  a pointer passed as is; the hunt driver copies such buffers for each run.
  The hunt's schedules add a fine-grained one (four instructions a turn)
  and drop lockstep.
- Emulator: the global race checks revised. A plain load or store is only
  *possibly* atomic (its scope bits do not say): a conflict of two possible
  atomics at covering scopes is undecided, never exempt
  (`checks={"plain_accesses": "data"}` treats plain accesses as data). A
  release needs its wave's accesses retired and, where its scope needs one,
  a retired cache write-back after them (gfx12: system; CDNA: agent and
  system); an acquire reads the write heading the releases on the same
  bytes at the same width. Per byte the shadow keeps every unordered reader
  and writer. A gfx1201 barrier completes when every wave signalled it, and
  its clock is taken at the signals. Base mode's definite verdict accounts
  for a hand-off through another wave of the workgroup. Scalar loads
  complete at a KM wait of 0; `s_wait_idle` waits for every counter; a
  rank's sequential launches order transitively; two RMWs of one width never
  race within an agent; a read that an equal-value write ordered before it
  makes value-deterministic is undecided.
- Emulator: a hunt driver, `thin.emu.hunt(kernel, make_args, shapes)`:
  launches over shapes and schedules with every check on, findings
  deduplicated by (kind, instruction, other party), results compared with
  a reference kernel; `thin.emu.hunting.mutants` / `controls` run one-change
  mutants of a kernel's assembly as negative controls (text edits that
  usually inject a bug) and report which were detected.
- Emulator: on gfx1201 an `s_barrier_wait` with no `s_barrier_signal` of
  its wave before it is a deadlock (it was taken as a whole barrier).
- Emulator: gfx1201's split barrier in the LDS and global race checks: an
  access issued or retired between a wave's `s_barrier_signal` and its
  `s_barrier_wait` is ordered by that barrier with no other wave's access.
  A read of LDS bytes another wave wrote since the last barrier is now an
  `lds_race` finding (it was a plain `fault`).
- Emulator: `checks={"global_races": "hb"}`, scoped happens-before over
  the global race check: per-wave vector clocks; atomics and scoped loads
  and stores synchronise; a release covers the wave's retired accesses, an
  acquire joins after its read retired and, unless the waves share an L0, a
  cache invalidate of a scope covering both waves. Barriers join the
  workgroup's clocks. An unordered conflict is a fatal `global_race` naming
  the missing edge.
- Emulator: a global-memory race check, `launch(checks={"global_races":
  "base"})`: within a workgroup a barrier after a completed access orders
  it (a read also needs the reader's cache invalidate: `s_dcache_inv` for a
  scalar load, `global_inv` of scope SE or wider in WGP mode); a conflict
  no synchronisation could order is a fatal `global_race`, an undecided one
  a `global_race_unverified` finding. `s_dcache_inv` now decodes and runs
  on gfx1201.
- Emulator: lanes of one store writing the same bytes leave the highest
  active lane's value and tags (as measured on gfx1201);
  `launch(checks={"same_address": "report"})` adds a non-fatal
  `same_address_store` finding where their values differ.
  `thin_emu::machine::AtomicHook` (`Machine.atomic_hook`) sees every float
  atomic add's old, source and new bytes and tags and may set the result's
  tags.
- Emulator, gfx942 / gfx950: a VMEM load (buffer, global, scratch) may
  write VGPRs an earlier one of its kind still has in flight; the writes
  land in issue order, as LLVM's `vmem-write-vgpr-in-order` assumes on GFX9
  (no wait between them). gfx1201, without that property, still refuses it.
  A load landing after another to the same VGPR writes only its own EXEC
  lanes (a waterfall loop's loads under disjoint masks lost lanes).
- Emulator memory: a buffer costs its data once. The scope model's
  per-byte state is paged (created only where stores land; a 540 MB buffer
  cost about 12 extra bytes per byte when touched), a launch writes results
  straight into the caller's array, and it frees its copies of the
  arguments and its runtime buffers when it ends (they accumulated per
  launch).
- Decoding, gfx942 / gfx950: `v_fmamk_f32` / `v_fmaak_f32` (K in the
  instruction; no SGPR beside it, as LLVM enforces the constant bus), 16-bit
  integer literals, and SDWA for VOP1, VOP2 (with `v_cndmask_b32`) and VOPC,
  each byte for byte as llvm-mc encodes it; the emulator runs them (SDWA
  16-bit integer ops added). The gfx950 sample's code now decodes but for
  `s_set_gpr_idx_on`.
- Emulator, gfx1201: float modes. A code-object launch runs float ops under
  the wave's MODE round and denormal fields (descriptor FLOAT_MODE,
  `s_setreg` of MODE, `s_round_mode`, `s_denorm_mode`), as measured over
  every MODE[7:0] on a gfx1201 GPU: directed rounding, input and output
  flush per format, tininess after rounding at full precision, LDS f32 add
  flushing. Kernels compiled with denormal flushing now load and run; a
  float op whose mode effect is not modelled is an `EmuLimit` under a mode
  that touches it.
- The hazard check calls a gfx1201 kernel that may enter expert scheduling
  mode (`WAVE_SCHED_MODE.DEP_MODE` 2) "not checked" instead of passing it:
  that mode's waits are not modelled (`HazardModel::unmodelled`). The
  permlane-after-`v_cmpx` rule is pinned by tests; the gfx1201 rules'
  cross-check is in `docs/dev/hazard-rules.md`.
- The hazard check of foreign code reads three patterns as LLVM does (an
  SMEM or buffer instruction committing the SGPR writes in flight on
  gfx1201; a `v_dot<N>c` accumulating back to back and wide DS stores on
  gfx942 / gfx950); thin's own code keeps its conservative waits for them,
  pinned by tests (`docs/dev/hazard-rules.md`).

- Emulator, gfx1201: an illegal dual issue (VOPD) is an `encoding` finding
  at load (`KernelSpec.findings`, `Run.findings`) and an `encoding` error
  when it executes; `launch(checks={"vopd": "run"})` runs it as if legal
  and marks the run `tainted`. The legality rules are pinned by a
  differential test against llvm-mc (`tools/vopd_llvm.py`); SGPRs now
  count by distinct register, as LLVM counts them.

- Emulator: `Bound.emulate` (the emulated device) runs thin's kernels from
  their code objects, loaded as the runtime loads them (entry state,
  kernarg segment, the whole 3-D grid; a grid in z now runs), with the
  `.s` laid over the decoded code as its listing (its lines, comments and
  claims) and the manifest checked against the code object (symbol,
  kernarg size, LDS, workgroup size, workgroup id y, register counts,
  argument offsets). The emulation of the `.s` text and its encoding check
  are gone. `DeviceFault` and `NotEmulated` from the emulator carry
  `.finding`.
- CDNA: a kernel that preloads kernarg dwords starts with a compatibility
  block (aligned loads of the preloaded dwords, a branch to byte 256), so
  it runs on firmware with and without kernarg preload.

- Emulator: structured findings. Every emulator error carries `.finding`
  (`thin.emu.Finding`: `kind`, `site`, `detail`, `message`): the category
  (`out_of_bounds`, `lds_race`, `missing_wait`, `uninitialized_read`,
  `limit`, `launch`, `unsupported`, ...), where (instruction index, byte
  offset in the code object, text, listing line, rank, workgroup, wave),
  and what it touched (address, buffer, offset, bytes, the other party of a
  race). Messages and exception classes are unchanged. A code-object
  launch's `Run.findings` lists the non-fatal findings: launch notes and
  stale reads served (`global_race_unverified`).

- Emulator, gfx1201: more instructions, each checked against hardware
  captures (1.5 million cases, all that run matching):
  `s_and/or_not0/not1_saveexec` and `_wrexec`, `s_icache_inv`,
  `s_sendmsg` MSG_DEALLOC_VGPRS (other messages are refused), `s_load_*`
  into vcc and its halves, `v_s_exp/log/rcp/rsq/sqrt_f32/_f16`, the 16-bit
  integer ops (`v_add/sub_nc_u16/i16`, `v_mul_lo_u16`, `v_min/max_u16/i16`,
  `v_lshrrev_b16`, `v_ashrrev_i16`), `v_pk_lshlrev/lshrrev_b16`,
  `v_pk_ashrrev_i16`, `v_cvt_f16_i16/u16` and `v_cvt_i16/u16_f16`,
  `v_minmax_*` / `v_maxmin_*` (the hardware's order: MINMAX takes the min
  first), `v_max/min_num_f64` (a signaling NaN gives the other operand),
  `v_mul_dx9_zero_f32`, `v_fma_mixlo_f16` / `v_fma_mixhi_f16`,
  `flat_store_d16_hi_b16`, `buffer_atomic_add_f32` and
  `buffer_atomic_pk_add_f16`, and VOP3 `clamp` on the 32-bit integer adds
  and subtracts (saturating). `v_div_scale_f64` / `v_div_fmas_f64` /
  `v_div_fixup_f64` on gfx1201, by the rules measured for their f32 forms
  at binary64's sizes; `v_div_fmas_f64` scales before its one rounding.
- gfx1201 encoder and decoder: VOP3 `clamp` on the ops that take it, the
  MIX ops' source signs (`-v2`, `|v2|`, held in NEG and NEG_HI), the
  inline floats in an f64 source (`v_fma_f64 ..., 1.0`), a literal in a
  64-bit integer source (65..2^31, where zero- and sign-extension agree),
  and `byte_sel:N` on `v_cvt_f32_fp8_e64` / `_bf8_e64` (emulated too).
- gfx1201: scratch loads and stores (`scratch_load_*` / `scratch_store_*`,
  a VGPR or `off` plus an SGPR or `off` plus the offset) encode, decode
  and run in the emulator against each lane's private memory.
  `global_load_tr_b128` runs too (wave32): an 8×8 transpose of 16-bit
  elements in each group of eight lanes, every lane loaded whatever EXEC
  holds, as measured.

- Emulator, gfx1201: fixes found by running hardware-captured probe
  kernels through the code-object loader (1.37 million cases, every one
  that runs now matching): `s_cmp_*_f32` / `_f16` compare as IEEE floats
  (they compared bits as integers); `s_min` / `s_max` set SCC only when the
  first source is strictly selected; `v_cmp_*_u16` / `_i16` / `_f16` read
  the low halves; `s_buffer_load_*` reads 0 for a dword past NUM_RECORDS
  and takes the base from the descriptor's 48 bits; `v_div_scale_f32`
  decides by exponents as the hardware does (fitted to 9528 captured
  cases); `v_div_fmas_f32` scales before its one rounding, so a product
  that overflows f32 comes back in range; `v_cvt_pk_f32_fp8` / `_bf8`
  `op_sel` reads the high word; wave32 `vcc` names vcc_lo and vcc_hi.
  `v_rcp_f64` / `v_sqrt_f64` / `v_rsq_f64` are refused on gfx1201: the
  hardware's approximation differs from the correctly rounded value.
  `v_fmaak_*` / `v_fmamk_*` / `s_fmaak_f32` / `s_fmamk_f32` encode and
  decode. A function of a code object the emulator cannot read no longer
  stops the load of its other kernels.

- Emulator, gfx1201: flat loads, stores and atomics (`flat_*`), each lane
  reaching global memory or its private memory by the aperture its address
  falls in (flat access to LDS, and lanes in different apertures, are
  refused). 16-bit operands: a short form's `vN.h` (the high half of a
  VGPR; `v_mov_b16` and the 16-bit VOP1/VOP2/VOPC sources and
  destinations), binary16 inline constants (written as their bits, as
  `0x3800`) and 16-bit literals. Two loads into the two halves of one VGPR
  may be in flight at once. `v_div_fixup_f16`. A dual-issue pair whose Y
  reads X's destination runs as the hardware does, each reading its sources
  before either writes.

- Emulator: runs a linked code object (`thin.emu.codeobject.CodeObject`:
  a path, bytes, an offload bundle or a .s). `CodeObject.read(...)
  .kernel(name).launch(grid, block, args, dynamic_lds=...)` loads one
  kernel as the runtime would: every function decoded (dual-issue VOPD as
  its two operations), the image placed with its relocations
  (RELATIVE64, ABS64, ABS32) and data symbols (`global_`), the
  descriptor's entry state per target (user SGPRs in order; gfx12's
  workgroup ids in TTMP9 / TTMP7 rather than SGPRs; packed work-item ids),
  the hidden arguments of code object v5 filled from the launch, and a
  1-, 2- or 3-D grid. What it cannot model it refuses at load (a float
  round mode other than nearest-even, denormal flushing, a dynamic stack,
  ...) or notes (unknown metadata keys). A launch whose workgroup does not
  fit the unit that holds it (waves × allocated VGPRs per SIMD) is refused,
  as the hardware refuses it. The entry state, hidden arguments and
  dispatch packet were checked field by field against a gfx1201 GPU over
  six descriptor variants and six geometries. An instruction encoded
  otherwise than thin writes it to the same effect (an unused VOP3 source
  of 128, a literal holding an inline constant's value) is read as thin
  writes it, with a note.
- Emulator, gfx1201: `s_getreg` / `s_setreg` of MODE keep the wave's MODE
  (the descriptor's float mode at dispatch); FP_ROUND may be written with
  nearest-even only. New instructions: `s_add_nc_u64` / `s_sub_nc_u64` /
  `s_mul_u64`, the SALU float ops, `v_add` / `sub` / `subrev` / `mul` /
  `fma_f16`, `v_pk_add_f16` / `v_pk_fma_f16`, `v_dot2_f32_f16`,
  `v_xor3_b32`, the aperture operands (`src_shared_base` ..),
  `global_wbinv`, `s_wait_samplecnt` / `bvhcnt`, `v_permlane16_b32` /
  `v_permlanex16_b32` with `op_sel:[fi, bound_ctrl]` in thin's syntax.
- Emulator: a buffer costs its bytes. Provenance tags (8 bytes a byte,
  built eagerly for every tagged buffer) are now paged and created only
  where a store changes them, and `Buffer.write` reads a NumPy array or
  any buffer-protocol object in place instead of copying it first: a
  414 MB tagged buffer went from 4.1 GB to 0.42 GB of added memory.
- Emulator: two waves writing one LDS byte with no barrier between them is
  a write-write race (it had passed unless the first write was in flight
  at a barrier). A write of the value already there passes; `lds_strict_ww=True`
  (`Machine.configure`, `Cluster`) reports it too. Two atomics still pass.
- Emulator: a workgroup of more than 1024 work-items is refused
  (`Machine.run_wg`, `Cluster`); the hardware would not dispatch it.
- Emulator: `s_movk_i32` sign-extends its 16-bit immediate (`0xe800` is
  -6144); it had zero-extended a hex immediate.
- Emulator, gfx950: runs the instructions LLVM-compiled kernels use beyond
  the DSL's: signed SOP arithmetic with overflow in SCC, 16-bit
  VOP2, SDWA, `ds_swizzle_b32`, 64-bit multiply-adds, f64 conversions,
  compares and min / max, LLVM's f32 division macro, scratch,
  `src_shared_base` / `src_private_base`, numeric labels and `*_d16_hi`
  stores (docs/dev/emulator.md lists them and the provisional readings).
- Emulator: f64 compares (`v_cmp_*_f64`) compared the low dwords as
  integers; a 32-bit literal f64 source is the value's high dword (it was
  sign-extended); inline float constants of an f64 source are f64 values.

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

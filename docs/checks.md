# What the checks find, and what they do not

If a kernel compiles and runs clean on the emulator, its waits are right on every path, and in that run no wave read or
wrote what it must not, but for the gaps below. Its arithmetic is not checked, and nor is any launch that you did not
make: compare the output with a reference, on launches that reach every branch.

## In numbers

4,147 mutants of 104 right kernels (examples, `thin.lib`, Advent of Code), each broken in one place, on
2026-12-30. How many there are of a kind is my choice, so the last row is no forecast. `uv run python -m tests.mutate`
does the same on the examples.

| What was broken | Mutants | Compiler refuses | Emulator finds | Only the output differs | Nothing |
|---|---|---|---|---|---|
| a wait left out | 242 | 94% | 0% | 0% | 6% |
| a barrier left out | 227 | 92% | 4% | 0% | 4% |
| an instruction left out, or moved behind its use | 559 | 74% | 1% | 10% | 16% |
| a scope or cache instruction left out | 113 | 0% | 76% | 0% | 24% |
| a lane condition left out | 247 | 0% | 63% | 4% | 33% |
| a global address: offset, or two swapped | 442 | 0% | 40% | 48% | 12% |
| an LDS address: the same | 485 | 11% | 1% | 81% | 7% |
| a comparison or a loop's trips, by one | 492 | 1% | 34% | 25% | 41% |
| an access wider or narrower | 516 | 23% | 24% | 20% | 33% |
| a constant or shift by one, two operands swapped | 824 | 5% | 20% | 45% | 30% |
| all | 4,147 | 26% | 21% | 30% | 22% |

- **Other orders of the waves found 1 more**, with 16 seeds each: the emulator finds a race in any order.
- **The launch decides.** Of 574 mutants, nothing was said of 31% with the test's own launch, 36% with one workgroup,
  and 66% with arrays of ones.
- **Of 86 silent ones read by hand**, 42 are no bug (`a + b` for `b + a`, a trip whose lanes are all off). In 30 the
  launch does not reach the place, or the test does not compare what it writes: 3 rows for a kernel of 16. In 14 the
  data hides it: a 16-bit load of a small number. I saw none that another order would have shown.

## What is passed over in silence

| Where | What | You are told | It could be |
|---|---|---|---|
| `ranges.rs`, `address` | an offset of unknown value, 26% of the examples': may pass 32 bits, or leave its LDS region (45 of 4,591, all gpt-oss) | a count in the summary | a proof: 1,426 of 1,438 in the 72 kernels I traced come from a loop's counter, whose compare is not used |
| the whole compiler | an address outside its array; a race in global memory | nothing | below |
| `lds.rs`, `clash`; `emu/order.rs` | two lanes of one instruction write different values to one place | nothing, by neither | a finding of the emulator |
| `emu/order.rs`, `emu/crowd.rs` | a race that writes the value already there | `docs/emu.md` | your part: fill outputs with noise first |
| `emu/access.rs`, `run` | a load past a buffer's end, or the LDS's, gives 0: a GEMM with 100 trips for 1 had the right output | `docs/emu.md`, for the LDS | a count in `run` |
| `live.rs`, `Written` | a register written in some lanes and read in all; LDS read before anything wrote it | nothing (the emulator puts NaNs there) | a finding, but many loads are dropped later |
| `lds.rs`, `Holds` | a union's member stored in part, then read whole | nothing | rare: leave it |
| `emu/order.rs`, `few` | the fourth reader of a place is forgotten | `docs/emu.md` | leave it |
| `check()` | an `s_clause` that the next instructions do not fit; a negative offset on `s_buffer_load`, or on `s_load` beside an SGPR: the chip stops | nothing | refusals |
| `foreign.rs` | other compilers' code: only waits and wait states are checked | the docstring | leave it: the emulator does the rest |

## What an author can switch off or claim

| | Used | Without it | Checked | Proposal |
|---|---|---|---|---|
| `b.undefined`, `b.raw_exec` | never | | no; a `raw_exec` that leaves lanes off passes both | remove |
| `b.assume` | 3, examples | the same code | emulator, where it runs | remove; `u32.within` for arguments stays |
| `b.uniform` | 4 in examples, 23 in AoC | 2 and 13 are not needed, the rest refused as `uneven-barrier` | emulator | keep, and say when one is not needed |
| `ordered=` | 32 in AoC | 4 are not needed, the rest refused as `lds-race` | emulator | keep; see below |
| `b.discard` | 1, examples | refused as a dead write | harmless | keep |
| `b.ablate` | `xwg`'s tests | | turns off LDS races and early barriers, dead and missing writes, missing waits | turn off only dead writes |
| no `max_grid` | AoC | | addresses with `wgid` are only counted | a line in the summary |
| `b.need` | `xwg` | | `bind`, against the chip's size | keep |
| `lds=` of a launch | other compilers' kernels | | the emulator | keep |

About half of the `ordered=` are for a slot that an atomic add gave out. A rule for that is easy, but the kernels write
to `min(slot, last)`: once the list is full two lanes share a slot, and the claim is false. Seven are for `tid + trip *
wgsize`, which the ranges could tell apart once they know a loop's counter. The rest (the other level's list) needs you.

**False alarms.** The fuzzer's 53 refusals in 15,000 programs are `missing-wait` but for one; the two I read are right.
AoC 10.2's race is real: it loads entries past the list's end while others write them, then drops them. To know that a
value goes nowhere the emulator would have to follow single bits. Put the load in `b.lanes(entry < count)`.

## Could global memory be proved?

What the addresses of the examples are made of (72 kernels):

| | Constants, arguments, lane | Linear in `wgid` and counters | The same times an argument | A clamp, a shift | Loaded data |
|---|---|---|---|---|---|
| 745 stores | 219 | 19 | 489 | 18 | 0 |
| 2,281 loads | 96 | 262 | 2 | 1,889 (1,396 are `min`) | 32 |

So nearly all could, but two thirds of the stores are `row * stride` with both unknown. To prove those apart for every
launch takes inequalities between arguments (`stride >= 2 * n`): formulas from the author and some 250 lines. With a
call's own numbers it is plain intervals, some 80 lines. That alone gives little today: with the arguments and the grid
of the launch filled in, 5,024 of 6,510 addresses are bounded instead of 4,980, for want of the loops' counters.

## Proposals, by bugs caught for lines added

Lines are estimates but for 1 and 2, which I tried and took out again.

1. **Two lanes, one place**: a finding of the emulator. 3 lines. Finds 11 of the 928 silent mutants, and nothing in
   the tests of the examples and the library.
2. **`min(unknown, 5)` is at most 5** in the ranges. One word. Refuses 8 more; AoC's bounded addresses go from 696 to
   1,402 of 1,656.
3. **Test launches that fill the kernel and end unevenly**: all rows of a block, a second group, outputs full of noise.
   No code; a third of the silent mutants I read.
4. **A counter is below what its loop compares it with.** About 40 lines. Nearly all unknown offsets of the examples.
5. **Take out** `undefined`, `raw_exec` and `assume`, and let `ablate` turn off less. About 60 lines fewer.
6. **`Args(x=ptr(n * 4))`**: `bind` compares the array's size. About 40 lines. The GPU runs without any such check now.
7. **The summary names** each claim and each unknown address with its line, not a count. About 20 lines.
8. After 4 and 6: bounds and races between workgroups for a call's own numbers, at `bind`. About 80 lines.

Not worth it: a rule for `uniform` (15 lines did away with 2 of 10), and proofs for all launches.

# What the checks find, and what they do not

If a kernel compiles and runs clean on the emulator, its waits are right on every path, and in that run no wave read or
wrote what it must not, but for the gaps below. Its arithmetic is not checked, and nor is any launch that you did not
make: compare the output with a reference, on launches that reach every branch.

## In numbers

4,544 mutants of 107 right kernels (examples, `thin.lib`, and 20 that solve puzzles and are not here), each broken in one place, on
2026-12-30. How many there are of a kind is my choice, so the last row is no forecast. `uv run python -m tests.mutate`
does the same on the examples.

| What was broken | Mutants | Compiler refuses | Emulator finds | Only the output differs | Nothing |
|---|---|---|---|---|---|
| a wait left out | 211 | 91% | 3% | 0% | 7% |
| a barrier left out | 267 | 95% | 4% | 0% | 1% |
| an instruction left out, or moved behind its use | 560 | 71% | 1% | 13% | 15% |
| a scope or cache instruction left out | 324 | 0% | 44% | 0% | 56% |
| a lane condition left out | 268 | 0% | 84% | 4% | 12% |
| a global address: offset, or two swapped | 485 | 1% | 39% | 49% | 12% |
| an LDS address: the same | 554 | 60% | 0% | 38% | 2% |
| a comparison or a loop's trips, by one | 511 | 2% | 29% | 36% | 33% |
| an access wider or narrower | 533 | 16% | 20% | 29% | 35% |
| a constant or shift by one, two operands swapped | 831 | 8% | 20% | 46% | 26% |
| all | 4,544 | 29% | 22% | 28% | 21% |

- **No copy from memory into the LDS is among these.** Since then the compiler refuses a wait left out between such a
  copy and a DS instruction of the same wave on the same bytes, whichever comes first (gfx942 and gfx950).
- **Other orders of the waves found no more**, with 16 seeds each: the emulator finds a race in any order.
- **The launch decides.** With the tests' launches of before, nothing was said of 31% of 574 mutants, of 36% with one
  workgroup, and of 66% with arrays of ones.
- **Of 57 silent ones read by hand**, 28 are no bug (`a + b` for `b + a`, a scope beside an invalidate). In 21 the launch
  does not reach the place, or the test does not compare what it writes. In 8 the data hides it: a 16-bit load of a
  small number.

## What is passed over in silence

| Where | What | You are told | It could be |
|---|---|---|---|
| `ranges.rs`, `address` | an offset of unknown value: may pass 32 bits, or leave its LDS region. 749 of 9,485 in the examples, 183 of 1,656 in the puzzles' | its line, in the summary | 563 of the 749 are a second counter of a loop that compares another one: some 40 lines |
| the whole compiler | an address outside its array; a race in global memory | nothing | below |
| `emu/order.rs`, `emu/crowd.rs` | a race that writes the value already there | `docs/emu.md` | your part: fill outputs with noise first, as `tests/kernels.py` does |
| `emu/access.rs`, `run` | a load past a buffer's end, or the LDS's, gives 0: a GEMM with 100 trips for 1 had the right output | `docs/emu.md`, for the LDS | a count in `run`, some 15 lines |
| `emu/order.rs`, `sees` | a scope left out, where no cache held the line before | `docs/emu.md` | leave it: a launch that loads it twice finds it |
| `live.rs`, `Written` | a register written in some lanes and read in all; LDS read before anything wrote it | nothing (the emulator puts NaNs there) | a finding, but many loads are dropped later |
| `lds.rs`, `Holds` | a union's member stored in part, then read whole | nothing | rare: leave it |
| `emu/order.rs`, `few` | the fourth reader of a place is forgotten | `docs/emu.md` | leave it |
| `foreign.rs` | other compilers' code: only waits for registers, wait states, pairs, clauses and offsets are checked | the docstring | leave it: the emulator does the rest |

## What an author can claim or switch off

The summary names each `uniform`, `assume` and `ordered` by line, and says when a kernel has no `max_grid`.

| | Used | Without it | Checked |
|---|---|---|---|
| `b.uniform` | 4 in examples, 23 in the puzzles' | 2 and 13 are not needed, the rest refused as `uneven-barrier` | emulator |
| `b.assume` | nowhere | for a number that memory holds | emulator |
| `ordered=` | 32 in the puzzles' | 12 are not needed, the rest refused as `lds-race`. It excuses only those that say the same words: 10 more accesses there must say them | emulator |
| `b.discard` | 1, examples | refused as a dead write | harmless |
| `b.must_read` | `xwg.poll` | | when it compiles, but only that something reads it |
| `b.ablate` | `xwg`'s tests | | turns off dead writes, no more |
| `ptr` without a size | most | with one, `bind` refuses a smaller array | emulator |
| no `max_grid` | the puzzles' | addresses made of `wgid` are not bounded | |
| `b.need` | `xwg` | | `bind`, against the chip's size |
| `lds=` of a launch | other compilers' kernels | | emulator |

Most `ordered=` that are needed are for a slot that an atomic add gave out. A rule for that is easy, but the kernels
write to `min(slot, last)`: once the list is full two lanes share a slot, and the claim is false. The others (the other
level's list) need you.

**False alarms.** The fuzzer's refusals are missing waits, about 4 in 1,000 programs; those I read are right. One
puzzle's race is real: it loads entries past the list's end while others write them, then drops them. To know that a value goes
nowhere the emulator would have to follow single bits. Put the load in `b.lanes(entry < count)`.

## Could global memory be proved?

For one call, whose numbers are known, of the 2,931 global accesses in the examples' launches:

| | Accesses |
|---|---|
| inside their array by the ranges as they are, or in a buffer, whose end the chip checks | 1,195 (41%) |
| the offset is bounded, and the base is an argument plus something the ranges do not follow, in 64 bits | 1,110 (38%) |
| the offset is not bounded: nearly all a loop's second counter | 531 (18%) |
| bounded, but not closely enough, or the kernel's own memory | 95 (3%) |

So bounds at `bind` need the ranges to follow a pointer plus a u32, and a rule for the second counter: some 120 lines in
all, for about 95%. Races between workgroups are harder: a GEMM's tiles of one row of the output interleave, so an
interval for each workgroup is not enough, and it takes rows and columns apart. The emulator finds both today, for the
launches it is given.

# Where the time goes

`call.time()` says how long a kernel takes on the GPU. `call.profile()` says on which of your lines:

```python
call = kernel.bind(grid=.., args={..})
print(call.profile())
```

This is the f16 GEMM of `examples/gfx1201/gemm` on an RX 9070 XT, 1024 x 2048 with K 1024:

```text
`wmma_gemm_bf16`: 512 waves of 80,551 clocks; the L2 had 92% of what they asked it for
16 of them traced, of 80,469 clocks

 share   clocks  times
 31.8%   25,586     14 | b.emit(O.op(lay.mnemonic, c, g[part], f[part], c, ** examples/gfx1201/gemm/dense.py:753
 22.0%   17,709     14 | b.barrier("the next block stored")                   examples/gfx1201/gemm/dense.py:758
 18.0%   14,498     14 | b.emit(O.global_load(x, v.u32(g + kf, name="adr"), s examples/gfx1201/gemm/dense.py:678, waited for at 707
  7.3%    5,836     14 | b.emit(O.global_load(x, v.u32(g + kb_, name="adr"),  examples/gfx1201/gemm/dense.py:695, waited for at 711
  5.8%    4,682     14 | b.emit(O.ds_read(f, self.ra[s].at(slot, 16 * i, 0))) examples/gfx1201/gemm/dense.py:735
  3.1%    2,488     14 | b.emit(O.ds_read(f, self.rb[s].at(slot, 16 * j, 0))) examples/gfx1201/gemm/dense.py:737, waited for at 753
  2.0%    1,599      1 | off = v.u32(((self.drel + 16 * i) * self.d_row + dcr examples/gfx1201/gemm/dense.py:972
  1.4%    1,139      1 | (after its last)
  1.3%    1,082      1 | b.emit(O.op("v_add3_u32", t, x, 0x7FFF, t))          examples/gfx1201/gemm/epilogue.py:324
  1.0%      836      1 | (before its first instruction)
  0.7%      555     14 | with b.when(kf == self.slice_bytes):                 examples/gfx1201/gemm/dense.py:697
  0.7%      537      1 | with b.lanes(row < mm, dc < cols):                   examples/gfx1201/gemm/dense.py:978
  0.7%      533     14 | b.emit(O.ds_write(self.wa.at(slot, tl.rows * i, 0),  examples/gfx1201/gemm/dense.py:707
  0.6%      523      1 | b.barrier("the first block stored")                  examples/gfx1201/gemm/dense.py:784
  ..
  0.5% on 31 other lines

The clocks are of the GPU's peak power state: compare shares, not times.
```

**How to read it.** `clocks` are those that a wave stood before the line's instructions, all the times it ran them
together, and `times` is how often it did. So this GEMM spends a third of its time in the matrix instruction, which is
what it is for. A fifth goes by at the barrier in its loop, where waves wait for the slowest of their workgroup. A quarter
goes to two loads: line 678 loads A, and line 707 is where its value is first needed.

The compiler puts each wait where a value is first needed. Its clocks go to the line that loaded the value: to make that quarter smaller, load earlier or load less, and look at line 678, not at 707.

`profile().listing()` has the same for every instruction, and `profile().lines()` the table as data.

**What is measured.** The kernel runs once, on the arrays you gave, and they hold its result afterwards. The trace has one
SIMD of each shader engine, here 16 of 512 waves. If their clocks are far from those of all waves, in the first line, they
are not typical. In a launch of a few workgroups it may be that none ran there, and the profile says so.

**Compare shares, not times.** While it measures, the GPU is held in its peak power state, as most counters stand still in
any other. A kernel may be a quarter slower or faster in it. To see whether a change helped, use `call.time()`.

**Counters.** `profile(["SQ_INSTS_LDS", "GL2C_EA_RDREQ"])` reads these instead of the standard ones, into
`profile().counters`. A name that does not exist is refused with a list of those that do, and what each counts.

**If you limit the GPU's clock.** The peak power state lifts a limit that was set through the power level `manual`, and
afterwards the driver goes to `auto`, without it. So `profile()` refuses a GPU at `manual`, `low` or `high`.
`profile(drop_limit=True)` goes on, and then you have to set the limit again: that takes root, so thin cannot. A limit on
the power stays as it is.

It works on gfx1201 alone, as a user who may open the GPU's render node, and one process at a time.

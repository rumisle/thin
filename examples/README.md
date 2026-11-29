# Examples

Kernel generators, imported as `examples.vadd` (or `examples.gfx942.gemm_bf16`
and `examples.gfx950.gemm_bf16` for target-specific subpackages) with the
checkout on the path.
`examples.vadd_op` and `examples.matmul_op` are operations (`thin.opspec`): a spec
and its implementation, vadd serving n, matmul compiled per size. `examples.wmma_gemm_op`
is the gfx1201 WMMA GEMM (D = A·Bᵀ, f16 or bf16; LDS double-buffered 256-column tiles),
serving M for each N and K; `benchmarks/bench_wmma_gemm.py` checks and times it on a GPU.

This folder has no `__init__.py` on purpose. A kernel's address hashes every
importable package beside its generator's import root; were `examples` a
package, that root would be the checkout's, and every compile of an example
would hash `tests` (with `tests/data`) and `tools` too. As a folder of its
own, an example's address is this folder's modules and the thin it runs on.
The examples import only each other, thin and numpy
(`tests/test_runtime_unit.py` holds them to it).

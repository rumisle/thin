# Examples

Kernel generators, imported as `examples.vadd` (or `examples.gfx942.gemm_bf16`,
`examples.gfx950.gemm_bf16` and `examples.gfx1201.gemm` for target-specific
subpackages) with the checkout on the path.
`examples.gfx1201.gemm` is the gfx1201 GEMM family (D = A·Bᵀ): a skinny kernel for
decode M and a tiled one past it, over f16 / bf16, 8-bit and quantized weight forms,
chosen by a planner model and a measured table.
What becomes of a product (a bias, an activation, a residual, a second output) is a function that
you can write: `examples.gfx1201.gemm.finish`.
`examples.gfx1201.decode_transforms` holds MoE routing and token quantization kernels.
`examples.gfx1201.mk` builds megakernels: a model layer's stages (norms, the skinny GEMVs,
attention, an MoE's routing and experts) in one launch of a resident grid, the waits between
stages derived from what each reads and writes; `mk.llama` (Llama 3.2 1B) and `mk.gptoss`
(gpt-oss-20b) run from their GGUF files (`mk.run_llama`, `mk.run_gptoss`; torch for those).

The examples import only each other, thin and numpy.

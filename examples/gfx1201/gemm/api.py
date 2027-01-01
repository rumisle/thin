"""The family's user API: pack a weight once, then call linear.

    pw = convert.gptq_to_w4(qweight, qzeros, scales, g=128)        # or weight.pack({...}, n)
    pw = weight.to(pw, lambda a: torch.from_numpy(a).cuda())        # its planes on the GPU
    y = linear(x, pw, bias, act="silu")                              # y = silu(x W^T + bias)

linear plans the GEMM for x's M bucket (plan.plan: the table, else the model), compiles the kernel
once per weight, bucket and options, and launches it: on the GPU for torch tensors, on the emulator
for numpy arrays (16-bit values as their codes: layout.codes; `half` names their type). The 8-bit
forms quantize x per token first (activations.build_quant_a); an act-order weight gathers it
(activations.build_gather).
"""

from __future__ import annotations

import functools
import weakref

import numpy as np

import thin
from examples.gfx1201.gemm import activations, plan
from examples.gfx1201.gemm.finish import standard
from examples.gfx1201.gemm.formats import plumbing
from examples.gfx1201.gemm.weight import PackedWeight

_PLANS = weakref.WeakKeyDictionary()  # a weight's {(bucket, half, options): (plan, kernel)}


def linear(
    x,
    w: PackedWeight,
    bias=None,
    residual=None,
    *,
    act: str | None = None,
    glu: bool = False,
    out: str | None = None,
    oquant: tuple | None = None,
    half: str | None = None,
):
    """D = act(x W^T + bias) + residual for x [M][K] (glu: act(gate) up, N / 2 columns).

    out "f32": D in f32. oquant (qtype, G): D quantized by groups of G columns; returns (D, DS).
    half: x's 16-bit type (torch: its dtype's; numpy: f16 by default, or the weight's).
    """
    torch_x = type(x).__module__.startswith("torch")
    if half is None:
        half = ("bf16" if "bfloat16" in str(x.dtype) else "f16") if torch_x else w.half or "f16"
    m = x.shape[0]
    made = standard(bias is not None, act, residual is not None, glu)
    options = plan.Options(made, out, tuple(oquant) if oquant else None)
    lo, hi = plan.bucket(m)
    cache = _PLANS.setdefault(w, {})
    if (hi, half, options) not in cache:
        p = plan.plan(w, m, half, options)
        cache[hi, half, options] = (p, p.build())
    p, kern = cache[hi, half, options]
    run = (lambda b: b.run()) if torch_x else (lambda b: b.emulate())
    args = dict(w.planes)
    if w.perm is not None:  # act-order: x's columns gathered as W's were stored
        g = _empty(x, x.shape, half)
        run(_gather(lo, hi, w.k)(A=x, PERM=w.perm, D=g, m=m, k=w.k))
        x = g
    if plumbing(w.dtype) in ("fp8", "i8"):  # A8: x quantized per token (W's scales: SB)
        aq, sa = _empty(x, (m, w.k), "u8"), _empty(x, (m,), "f32")
        res = run(_quant(half, lo, hi, w.k, plumbing(w.dtype))(A=x, AQ=aq, SA=sa, m=m, k=w.k))
        x, args["SA"] = (aq, sa) if torch_x else (res["AQ"], res["SA"])
    nd = w.n // 2 if glu else w.n
    d = _empty(x, (m, nd), "u8" if oquant else "f32" if out == "f32" else half)
    args |= {"A": x, "D": d, **p.sizes(m)}
    args |= {"BIAS": bias} if bias is not None else {}
    args |= {"R": residual} if residual is not None else {}
    if oquant:
        args["DS"] = _empty(x, (m, -(-nd // oquant[1])), "f32")
    res = run(kern(**args))
    if not torch_x:
        d, args["DS"] = res["D"], res.get("DS")
    return (d, args["DS"]) if oquant else d


@functools.cache
def _quant(half, lo, hi, k, qtype):
    return thin.compile(activations.build_quant_a, half=half, m=(lo, hi), qtype=qtype, fixed=k)


@functools.cache
def _gather(lo, hi, k):
    return thin.compile(activations.build_gather, m=(lo, hi), k=(k, k))


_NP = {"f16": np.uint16, "bf16": np.uint16, "f32": np.float32, "u8": np.uint8}


def _empty(like, shape, kind):
    """An output of `kind` (f16, bf16, f32, u8) shaped `shape`, as `like` (torch or numpy)."""
    if type(like).__module__.startswith("torch"):
        import torch

        types = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}
        return torch.empty(shape, dtype=types.get(kind, torch.uint8), device=like.device)
    return np.zeros(shape, _NP[kind])

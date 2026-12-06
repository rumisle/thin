"""Check wave-local decode transforms on the gfx1201 emulator."""

import ml_dtypes
import numpy as np
import pytest

import thin
from examples.gfx1201.decode_transforms import build_routing, build_token_fp8


@pytest.mark.parametrize(
    ("tokens", "experts", "topk"), [(1, 1, 1), (3, 33, 8), (5, 256, 8), (9, 64, 5)]
)
def test_routing(tokens, experts, topk):
    rng = np.random.default_rng(947)
    logits = rng.standard_normal((tokens, experts), dtype=np.float32) * 4
    logits[0] = -500  # ties across the complete row, and stable softmax shift
    if tokens > 1:
        logits[1, [0, -1]] = 25  # tie across chunks (and, for E=33, the same lane)
    ids = np.full((tokens, topk), -1, np.int32)
    weights = np.full(ids.shape, np.nan, np.float32)
    kern = thin.compile(build_routing, experts=experts, topk=topk)
    kern(logits=logits, ids=ids, weights=weights).emulate()
    ref = np.argsort(-logits, axis=1, kind="stable")[:, :topk]
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    np.testing.assert_array_equal(ids, ref)
    np.testing.assert_allclose(weights, np.take_along_axis(prob, ref, axis=1), rtol=1e-5)


@pytest.mark.parametrize(("tokens", "width"), [(1, 4), (3, 140), (5, 264), (7, 4096)])
def test_token_fp8(tokens, width):
    rng = np.random.default_rng(416)
    x = rng.standard_normal((tokens, width)).astype(np.float16)
    x[0] = 0
    if tokens > 1:
        x[1] *= np.float16(2**-20)  # FP16 subnormal input
        x[-1, -1] = -65504  # amax in the final stripe, maximum finite half
    codes = np.full(x.shape, 0x7F, np.uint8)
    scale = np.full(tokens, np.nan, np.float32)
    thin.compile(build_token_fp8, width=width)(x=x, codes=codes, scale=scale).emulate()
    xf = x.astype(np.float32)
    am = np.abs(xf).max(axis=1)
    want_scale = np.where(am == 0, 1.0, am / np.float32(448))
    np.testing.assert_allclose(scale, want_scale, rtol=2e-7)
    normal = (xf / want_scale[:, None]).clip(-448, 448)
    want = normal.astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
    got = codes.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    # Reciprocal/multiply can cross a rounding midpoint; allow either nearest
    # neighbor only there, not arbitrary one-bin deviations.
    np.testing.assert_array_less(abs(got - normal), abs(want - normal) + 6e-5)

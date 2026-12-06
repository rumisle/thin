"""examples/gfx1201/gemm on the GPU: api.linear against torch, and the short launch path."""

from __future__ import annotations

import pytest

from examples.gfx1201.gemm.formats import layout

pytestmark = pytest.mark.gfx1201


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    return torch


def _rel(got, want) -> float:
    return ((got.float() - want).abs().max() / want.abs().max()).item()


@pytest.mark.parametrize("m", [1, 13, 64, 100])
def test_linear_f16_with_epilogue(m):
    torch = _torch()
    from examples.gfx1201.gemm import weight
    from examples.gfx1201.gemm.api import linear

    n, k = 512, 1024
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.05
    bias = torch.randn(n, device="cuda", dtype=torch.float16)
    res = torch.randn(m, n, device="cuda", dtype=torch.float16)
    pw = weight.pack({"B": w.cpu().numpy().view("uint16"), "dtype": "f16"}, n)
    pw = weight.to(pw, lambda x: torch.from_numpy(x).cuda())
    d = linear(a, pw, bias, res, act="silu")
    x = a.float() @ w.float().t() + bias.float()
    assert _rel(d, x * torch.sigmoid(x) + res.float()) < 1e-2


def test_linear_glu_with_tails():
    torch = _torch()
    from examples.gfx1201.gemm import weight
    from examples.gfx1201.gemm.api import linear

    m, n2, k = 300, 272, 1024  # (2 n2: whole 32-row gate / up pairs, not a multiple of 64)
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5
    w = torch.randn(2 * n2, k, device="cuda", dtype=torch.float16) * 0.05
    pw = weight.pack({"B": w.cpu().numpy().view("uint16"), "dtype": "f16"}, 2 * n2)
    d = linear(a, weight.to(pw, lambda x: torch.from_numpy(x).cuda()), act="silu", glu=True)
    x = (a.float() @ w.float().t()).reshape(m, -1, 2, 16)
    g, u = x[:, :, 0].reshape(m, n2), x[:, :, 1].reshape(m, n2)
    assert _rel(d, g * torch.sigmoid(g) * u) < 1e-2


def test_launch_record():
    torch = _torch()
    from examples.gfx1201.gemm import plan, weight
    from examples.gfx1201.gemm.plan import LaunchRecord

    n, k = 256, 512
    kern = plan.plan(weight.facts("f16", n, k, "f16", ldb=None), 16).build()
    a = torch.randn(16, k, device="cuda", dtype=torch.float16)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16)
    d = torch.empty(16, n, device="cuda", dtype=torch.float16)
    import numpy as np

    ws = torch.from_numpy(layout.stripe(w.cpu().numpy().view(np.uint16), n).view(np.float16))
    ws = ws.cuda()  # (16-bit W in 16-row stripes, as pack makes it)
    rec = LaunchRecord(
        kern(A=a, B=ws, D=d, m=16, n=n), rebind=lambda m: kern(A=a, B=ws, D=d, m=m, n=n)
    )
    for m in (16, 9, 16):
        a2 = torch.randn(m, k, device="cuda", dtype=torch.float16)
        d2 = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float16)
        rec.launch(
            {"A": a2.data_ptr(), "D": d2.data_ptr()},
            m=m,
            stream=torch.cuda.current_stream().cuda_stream,
        )
        torch.cuda.synchronize()
        assert _rel(d2, a2.float() @ w.float().t()) < 1e-2
    with pytest.raises(ValueError):
        rec.launch({"A": a.data_ptr()}, m=17)
    with pytest.raises(ValueError):
        rec.launch({"A": a.data_ptr() + 2}, m=9)


def _gguf_case(fmt, rng, n, k):
    """Random blocks of a GGUF type: its PackedWeight and the exact weights."""
    from examples.gfx1201.gemm import convert

    raw = convert.random_gguf(rng, fmt, n, k)
    if fmt in ("q2_k", "q3_k", "q4_k", "q6_k"):
        return convert.to_kquant(fmt, raw), getattr(convert, f"decode_{fmt}")(raw)
    if fmt.endswith("_xxs"):
        return convert.to_iq_xxs(fmt, raw), convert.decode_iq_xxs(fmt, raw)
    return convert.to_iq_s(fmt, raw), convert.decode_iq_s(fmt, raw)


@pytest.mark.parametrize(
    "fmt", ["q2_k", "q3_k", "q4_k", "q6_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s"]
)
@pytest.mark.parametrize(("m", "half"), [(5, "f16"), (100, "bf16")])  # (skinny, dense)
def test_linear_gguf(fmt, m, half):
    """The GGUF records (scale bytes decoded in the kernel) and I-quant grids against f64."""
    torch = _torch()
    import numpy as np

    from examples.gfx1201.gemm import weight
    from examples.gfx1201.gemm.api import linear

    rng = np.random.default_rng(40)
    n, k = 512, 1024
    pw, exact = _gguf_case(fmt, rng, n, k)
    pw = weight.to(pw, lambda x: torch.from_numpy(np.ascontiguousarray(x)).cuda())
    a = layout.codes(rng.standard_normal((m, k)), half)
    want = layout.values(a, half) @ exact.T
    x = (
        torch.from_numpy(a.view(np.int16))
        .cuda()
        .view(torch.float16 if half == "f16" else torch.bfloat16)
    )
    got = linear(x, pw).float().cpu().numpy()
    assert np.abs(got - want).max() / np.sqrt((want**2).mean()) < (1e-2 if half == "f16" else 3e-2)

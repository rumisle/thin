"""Bound.profile on a gfx1201: the SQ instruction counters equal the emulator's counts by class
(Reports.pcs), the traced waves issue emulated waves' instructions (Reports.sequences), and the
power state is held one context at a time. This validates the counter tables and the trace
decoder; profile itself never runs the emulator."""

from __future__ import annotations

import numpy as np
import pytest

from tests import profile_emu

pytestmark = pytest.mark.gfx1201
torch = pytest.importorskip("torch")


def _vadd(n):
    from examples.vadd import build_vadd
    from thin import compile

    k = compile(build_vadd, BLOCK=256)
    x, y = np.arange(n, dtype=np.float32), np.full(n, 0.5, np.float32)
    z = np.zeros(n, np.float32)
    return k(x=x, y=y, z=z, n=n), x + y, z


def _gemm(m, n, k):
    from examples.gfx1201.gemm import weight
    from examples.gfx1201.gemm.api import linear
    from examples.gfx1201.gemm.formats import layout
    from thin.runtime.bound import Bound

    rng = np.random.default_rng(1)
    x = layout.codes(rng.standard_normal((m, k)), "bf16")
    w = layout.codes(rng.standard_normal((n, k)) * 0.05, "bf16")
    got = {}
    emulate = Bound.emulate
    Bound.emulate = lambda b, *a, **kw: got.setdefault("b", b) and {"D": b.args["D"]}
    try:
        linear(x, weight.pack({"B": w, "dtype": "f16"}, n, half="bf16"), half="bf16")
    finally:
        Bound.emulate = emulate
    want = layout.values(x, "bf16") @ layout.values(w, "bf16").T
    return got["b"], want, layout


def _as_emulated(b, trace):
    """Profiles b and compares it with the emulator's run of the same launch."""
    from thin.profile import gfx12

    emu = profile_emu.emulate(b, sequences=trace)
    p = b.profile(trace=trace)
    checked = profile_emu.compare_counters(p.counters, emu)
    assert len(checked) == 8 and checked["SQ_WAVES"] > 0
    assert p.counters["GL2C_HIT"] + p.counters["GL2C_MISS"] > 0
    assert 0 < p.counters["GRBM_GUI_ACTIVE"] <= p.counters["GRBM_COUNT"]
    if trace:
        assert all(profile_emu.complete(p.trace, se) for se in range(len(p.trace.engines)))
        assert profile_emu.compare_trace(p.trace, emu, gfx12.UNTRACED) == len(p.trace.waves)
    return p


def test_a_vadd_counts_as_emulated():
    b, want, z = _vadd(1 << 20)
    _as_emulated(b, trace=False)
    assert np.array_equal(z, want)


def test_a_traced_vadd_issues_emulated_waves():
    b, want, z = _vadd(1 << 16)
    p = _as_emulated(b, trace=True)
    assert np.array_equal(z, want)
    assert p.trace.waves and p.trace.listing(0).splitlines()[-1].split()[-1] == "s_endpgm"


@pytest.mark.parametrize(
    ("shape", "trace"),
    # Two tile plans; short K keeps the emulator's run under a second. 16 workgroups of 8 waves
    # reach the traced SIMD of every shader engine.
    [((256, 1024, 128), True), ((512, 1024, 128), False)],
)
def test_a_gemm_counts_and_traces_as_emulated(shape, trace):
    b, want, layout = _gemm(*shape)
    p = _as_emulated(b, trace)
    d = layout.values(b.args["D"], "bf16").reshape(want.shape)
    assert np.abs(d - want).max() <= 3e-2 * np.abs(want).max()
    assert p.counters["SQ_INSTS_LDS"] > 0
    if trace:
        assert {w.se for w in p.trace.waves} == set(range(len(p.trace.engines)))


def test_the_power_state_is_held_one_context_at_a_time():
    from thin.profile.drm import StablePstate, render_node
    from thin.runtime import hsa
    from thin.runtime.errors import LaunchError

    b, _, _ = _vadd(1 << 12)
    with (
        StablePstate(render_node(hsa.runtime("gfx1201").node)),
        pytest.raises(LaunchError, match="held by another process"),
    ):
        b.profile()


def test_one_rocm_runtime_in_the_process():
    from thin.runtime import hsa

    torch.zeros(1, device="cuda")
    b, _, _ = _vadd(1 << 12)
    b.profile(counters=["SQ_WAVES"])
    with open("/proc/self/maps") as f:
        loaded = {line[line.find("/") :].strip() for line in f if "/libhsa-runtime64.so" in line}
    assert loaded == {hsa.runtime("gfx1201").lib_path}

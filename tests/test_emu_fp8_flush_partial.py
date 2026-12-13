"""Two code-object launch behaviours a scan of shipped kernels needs.

``v_cvt_pk_{fp8,bf8}_f32`` under an f32 denormal flush (MODE[5:4] = 0): an f32 denormal input
converts to the same byte flushed or not, so the op runs as without the flush; an fp8 subnormal
result, which the flush may or may not reach (not measured), is refused by default and assumed
kept with ``checks={"fp8_subnormal": "keep"}``, counted in ``Run.reports["assumed"]``.

An error that stops a running launch carries the run so far as ``partial``: the findings
recorded before it."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_emu_codeobject import CDNA, build
from thin.emu import EmuLimit
from thin.emu.codeobject import CodeObject

ARGS2 = ((0, 8, "global_buffer"), (8, 8, "global_buffer"))
HEAD = (
    "\ts_load_dwordx4 s[4:7], s[0:1], 0x0\n\tv_lshlrev_b32_e32 v1, 2, v0\n\ts_waitcnt lgkmcnt(0)\n"
)
LOAD = "\tglobal_load_dword v2, v1, s[4:5]\n"
FLUSH32 = "\ts_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0\n"  # f32 denormals flushed in and out
CVT = "\tv_cvt_pk_fp8_f32 v3, v2, v2\n\tglobal_store_dword v1, v3, s[6:7]\n\ts_waitcnt vmcnt(0)\n"


def _kernel(body):
    co = CodeObject.read(
        build("k", body + "\ts_endpgm", target="gfx942", args=ARGS2, kernarg_size=16, **CDNA)
    )
    return co.kernel("k")


def _cvt(x, mode, checks=None):
    out = np.zeros(64, np.uint32)
    body = HEAD + LOAD + "\ts_waitcnt vmcnt(0)\n" + mode + CVT
    run = _kernel(body).launch(
        grid=1, block=64, args=[np.asarray(x, np.float32), out], checks=checks
    )
    return out & 0xFFFF, run


def test_an_f32_denormal_input_gives_the_same_fp8_flushed_or_not():
    # normals, +-0, +-f32 denormals (1e-40, the smallest), a value fp8 saturates
    vals = [1.0, -0.5, 0.0, -0.0, 1e-40, -1e-40, 1.4e-45, -1.4e-45, 3.0, 1000.0]
    x = np.resize(np.array(vals, np.float32), 64)
    plain, _ = _cvt(x, "")
    flushed, run = _cvt(x, FLUSH32)
    assert flushed.tolist() == plain.tolist()
    # the FNUZ zero for every denormal, either sign: 0x0000
    assert plain[4:8].tolist() == [0, 0, 0, 0]
    assert not run.reports["assumed"]


def test_an_fp8_subnormal_result_under_the_flush_is_refused_unless_assumed_kept():
    x = np.full(64, 2.0**-9, np.float32)  # e4m3fnuz: subnormal (normals from 2^-7)
    plain, _ = _cvt(x, "")
    assert plain[0] == 0x0202  # mantissa 2 of 8, exponent field 0, in both bytes
    with pytest.raises(EmuLimit, match="128 fp8 subnormal result byte"):
        _cvt(x, FLUSH32)
    kept, run = _cvt(x, FLUSH32, checks={"fp8_subnormal": "keep"})
    assert kept.tolist() == plain.tolist()
    assert list(run.reports["assumed"].values()) == [128]
    assert next(iter(run.reports["assumed"])).startswith("fp8_subnormal_kept@")


def test_an_error_carries_the_findings_recorded_before_it():
    # v2 read before its load is waited for (a missing_wait, run past), then a refused op
    # (v5 the input of the refused op, v2 poisoned by the run past the missing wait)
    body = (
        HEAD
        + "\tglobal_load_dword v5, v1, s[4:5]\n\ts_waitcnt vmcnt(0)\n"
        + LOAD
        + "\tv_add_u32_e32 v4, v2, v2\n"
        + FLUSH32
        + "\ts_waitcnt vmcnt(0)\n"
        + CVT.replace("v2, v2", "v5, v5")
    )
    x = np.full(64, 2.0**-9, np.float32)
    with pytest.raises(EmuLimit) as ex:
        _kernel(body).launch(
            grid=1, block=64, args=[x, np.zeros(64, np.uint32)], checks={"fatal": "continue"}
        )
    part = ex.value.partial
    assert [f.kind for f in part.continued] == ["missing_wait"]
    assert "v2 is still being loaded" in part.continued[0].message

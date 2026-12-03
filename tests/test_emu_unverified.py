"""A run reports the ops it executed whose semantics on the target are not
measured on it (`unverified_semantics`, not fatal): one finding per op, with
its executions (wave issues) and what its semantics rest on, so a result can
say which of its outputs depend on them."""

from __future__ import annotations

import numpy as np

from tests.test_emu_codeobject import build
from thin.emu.codeobject import CodeObject

ARGS = ((0, 8, "global_buffer"),)

CDNA = """\
\ts_load_dwordx2 s[4:5], s[0:1], 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\ts_waitcnt lgkmcnt(0)
\tglobal_load_dword v2, v1, s[4:5]
\ts_waitcnt vmcnt(0)
\tv_exp_f32_e32 v3, v2
\tv_add_f32_e32 v3, v3, v2
\tv_exp_f32_e32 v3, v3
\tglobal_store_dword v1, v3, s[4:5]
\ts_endpgm"""

RDNA = """\
\ts_load_b64 s[4:5], s[0:1], 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\ts_wait_kmcnt 0x0
\tglobal_load_b32 v2, v1, s[4:5]
\ts_wait_loadcnt 0x0
\tv_exp_f32_e32 v3, v2
\tglobal_store_b32 v1, v3, s[4:5]
\ts_endpgm"""


def _findings(target, body, waves):
    co = CodeObject.read(build("k", body, target=target, args=ARGS, kernarg_size=8))
    lanes = 64 if target != "gfx1201" else 32
    x = np.linspace(-2, 2, lanes * waves).astype(np.float32)
    run = co.kernel("k").launch(grid=1, block=lanes * waves, args=[x])
    return [f for f in run.findings if f.kind == "unverified_semantics"]


def test_a_cdna_run_reports_its_unverified_ops_with_counts():
    found = _findings("gfx950", CDNA, 3)
    assert len(found) == 1
    f = found[0]
    assert f.site.text.startswith("v_exp_f32")
    # two v_exp_f32 a wave, three waves
    assert "v_exp_f32 ran 6 times" in f.message
    assert "gfx1201" in f.message


def test_a_run_of_measured_ops_reports_none():
    assert _findings("gfx1201", RDNA, 2) == []
    body = CDNA.replace("\tv_exp_f32_e32 v3, v2\n", "").replace("\tv_exp_f32_e32 v3, v3\n", "")
    assert _findings("gfx950", body, 1) == []

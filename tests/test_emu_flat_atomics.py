"""A returning FLAT atomic's destination lands at its counter's wait.

A FLAT atomic that returns its old value names a destination (`vdst, vaddr,
vdata`); the one that does not has none. The returning one is a load on the
counters: its destination is pending until the wait (gfx950: VM_CNT; gfx1201:
LOADcnt, not STOREcnt), as a global atomic's is."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from thin.emu import RegisterInFlight
from thin.emu.codeobject import CodeObject

ARGS = ((0, 8, "global_buffer"),)

# v[2:3] = the buffer's address of this lane's dword; v4 = 1.
CDNA_ADDR = """\
\ts_load_dwordx2 s[4:5], s[0:1], 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\ts_waitcnt lgkmcnt(0)
\tv_mov_b32_e32 v3, s5
\tv_add_co_u32_e32 v2, vcc, s4, v1
\tv_addc_co_u32_e32 v3, vcc, 0, v3, vcc
\tv_mov_b32_e32 v4, 1
"""

RDNA_ADDR = """\
\ts_load_b64 s[4:5], s[0:1], 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\ts_wait_kmcnt 0x0
\tv_mov_b32_e32 v3, s5
\tv_add_co_u32 v2, vcc_lo, s4, v1
\tv_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo
\tv_mov_b32_e32 v4, 1
"""


def _launch(target, body):
    co = CodeObject.read(build("k", body + "\ts_endpgm", target=target, args=ARGS, kernarg_size=8))
    buf = np.arange(64, dtype=np.uint32) * 10
    co.kernel("k").launch(grid=1, block=64, args=[buf])
    return buf


CDNA_RTN = "\tflat_atomic_add v5, v[2:3], v4 sc0\n"
RDNA_RTN = "\tflat_atomic_add_u32 v5, v[2:3], v4 th:TH_ATOMIC_RETURN\n"
USE = "\tv_mov_b32_e32 v6, v5\n"


def test_a_returning_flat_atomic_lands_at_vmcnt_on_gfx950():
    with pytest.raises(RegisterInFlight, match="v5"):
        _launch("gfx950", CDNA_ADDR + CDNA_RTN + USE)
    buf = _launch("gfx950", CDNA_ADDR + CDNA_RTN + "\ts_waitcnt vmcnt(0)\n" + USE)
    assert list(buf) == [10 * i + 1 for i in range(64)]


def test_a_non_returning_flat_atomic_writes_no_register_on_gfx950():
    body = CDNA_ADDR + "\tflat_atomic_add v[2:3], v4\n\tv_mov_b32_e32 v5, 7\n" + USE
    assert list(_launch("gfx950", body)) == [10 * i + 1 for i in range(64)]


def test_a_returning_flat_atomic_lands_at_loadcnt_on_gfx1201():
    with pytest.raises(RegisterInFlight, match="v5"):
        _launch("gfx1201", RDNA_ADDR + RDNA_RTN + USE)
    # STOREcnt does not cover it: a returning atomic counts on LOADcnt
    with pytest.raises(RegisterInFlight, match="v5"):
        _launch("gfx1201", RDNA_ADDR + RDNA_RTN + "\ts_wait_storecnt 0x0\n" + USE)
    buf = _launch("gfx1201", RDNA_ADDR + RDNA_RTN + "\ts_wait_loadcnt 0x0\n" + USE)
    assert list(buf) == [10 * i + 1 for i in range(64)]


CDNA_RSRC = """\
\ts_load_dwordx2 s[8:9], s[0:1], 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\ts_waitcnt lgkmcnt(0)
\ts_mov_b32 s10, 0x100
\ts_mov_b32 s11, 0x27000
\tv_mov_b32_e32 v4, 1.0
"""

RDNA_RSRC = """\
\ts_load_b64 s[8:9], s[0:1], 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\ts_wait_kmcnt 0x0
\ts_mov_b32 s10, 0x100
\ts_mov_b32 s11, 0
\tv_mov_b32_e32 v4, 1.0
"""


@pytest.mark.parametrize(
    ("target", "pre", "atomic", "hint", "wait"),
    [
        (
            "gfx950",
            CDNA_RSRC,
            "buffer_atomic_add_f32 v4, v1, s[8:11], 0 offen",
            " sc0",
            "s_waitcnt vmcnt(0)",
        ),
        (
            "gfx1201",
            RDNA_RSRC,
            "buffer_atomic_add_f32 v4, v1, s[8:11], null offen",
            " th:TH_ATOMIC_RETURN",
            "s_wait_loadcnt 0x0",
        ),
    ],
)
def test_a_buffer_atomic_returns_by_its_hint(target, pre, atomic, hint, wait):
    """The returning and the non-returning buffer atomic take the same operands:
    the hint makes it return, and only then is its data register pending."""
    use = "\tv_mov_b32_e32 v6, v4\n"
    _launch(target, pre + f"\t{atomic}\n" + use)
    with pytest.raises(RegisterInFlight, match="v4"):
        _launch(target, pre + f"\t{atomic}{hint}\n" + use)
    _launch(target, pre + f"\t{atomic}{hint}\n\t{wait}\n" + use)

"""Launches that continue past fatal findings, and poisoned fresh memory.

With ``checks={"fatal": "continue"}`` a finding whose effect is undefined state
(a missing wait, an uninitialized address, a race, an access out of bounds) is
recorded in ``Run.continued`` and what it leaves undefined is poisoned, so a
first finding does not hide later ones. ``fresh="poison"``,
``Memory.alloc(fill="poison")`` and ``thin.emu.poisoned`` fill memory with the
POISON pattern so that a read of bytes nobody wrote shows in the results."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from thin.emu import POISON, RegisterInFlight, poisoned
from thin.emu.codeobject import CodeObject
from thin.emu.memory import Memory

ARGS = ((0, 8, "global_buffer"),)
ARGS2 = ((0, 8, "global_buffer"), (8, 8, "global_buffer"))
HEAD = (
    "\ts_load_dwordx2 s[2:3], s[0:1], 0x0\n\tv_lshlrev_b32_e32 v1, 2, v0\n\ts_waitcnt lgkmcnt(0)\n"
)
CONTINUE = {"fatal": "continue"}


def _kernel(body, args=ARGS, kernarg_size=8, lds=0):
    co = CodeObject.read(
        build(
            "k",
            body + "\ts_endpgm",
            target="gfx950",
            args=args,
            kernarg_size=kernarg_size,
            group_segment_fixed_size=lds,
        )
    )
    return co.kernel("k")


# a read of a load's register in flight, then a write over another's
TWO_WAITS = HEAD + (
    "\tglobal_load_dword v2, v1, s[2:3]\n"
    "\tv_mov_b32_e32 v3, v2\n"  # missing wait: reads v2 in flight
    "\ts_waitcnt vmcnt(0)\n"
    "\tglobal_load_dword v4, v1, s[2:3]\n"
    "\tv_mov_b32_e32 v4, 7\n"  # missing wait: writes over v4 in flight
    "\ts_waitcnt vmcnt(0)\n"
    "\tv_mov_b32_e32 v5, 9\n"
    "\tglobal_store_dword v1, v3, s[2:3] offset:256\n"
    "\tglobal_store_dword v1, v4, s[2:3] offset:512\n"
    "\tglobal_store_dword v1, v5, s[2:3] offset:768\n"
    "\ts_waitcnt vmcnt(0)\n"
)


def test_by_default_the_first_missing_wait_stops_the_launch():
    with pytest.raises(RegisterInFlight, match="v2"):
        _kernel(TWO_WAITS).launch(grid=1, block=64, args=[np.zeros(256, np.uint32)])


def test_continue_records_both_missing_waits_and_poisons_what_they_leave_undefined():
    x = np.zeros(256, np.uint32)
    run = _kernel(TWO_WAITS).launch(grid=1, block=64, args=[x], checks=CONTINUE)
    assert run.tainted
    kinds = [(f.kind, f.site.text) for f in run.continued]
    assert kinds == [
        ("missing_wait", "v_mov_b32_e32 v3, v2"),
        ("missing_wait", "v_mov_b32_e32 v4, 7"),
    ]
    assert "v2 is still being loaded" in run.continued[0].message
    # the read of v2 in flight: undefined; the write over v4: undefined too (the
    # load may land after it); what follows runs as written
    assert (x[64:128] == POISON).all()
    assert (x[128:192] == POISON).all()
    assert (x[192:256] == 9).all()
    assert sum(run.reports["continued_counts"].values()) == 2


def test_a_load_from_an_unmapped_address_is_skipped_and_its_result_poisoned():
    body = HEAD + (
        "\tglobal_load_dword v2, v1, s[10:11]\n"  # s[10:11] never written: unmapped
        "\ts_waitcnt vmcnt(0)\n"
        "\tglobal_store_dword v1, v2, s[2:3]\n"
        "\ts_waitcnt vmcnt(0)\n"
    )
    x = np.zeros(64, np.uint32)
    run = _kernel(body).launch(grid=1, block=64, args=[x], checks=CONTINUE)
    assert [f.kind for f in run.continued] == ["out_of_bounds"]
    assert (x == POISON).all()


def test_a_skipped_load_still_counts_on_its_counter():
    # the skipped load is the youngest; vmcnt(1) retires the one before it,
    # as on the GPU, so reading v2 after the wait is no missing wait
    body = HEAD + (
        "\tglobal_load_dword v2, v1, s[2:3]\n"
        "\tglobal_load_dword v3, v1, s[10:11]\n"  # unmapped: skipped
        "\ts_waitcnt vmcnt(1)\n"
        "\tv_mov_b32_e32 v4, v2\n"
        "\ts_waitcnt vmcnt(0)\n"
        "\tglobal_store_dword v1, v4, s[2:3] offset:256\n"
        "\ts_waitcnt vmcnt(0)\n"
    )
    x = np.arange(128, dtype=np.uint32)
    run = _kernel(body).launch(grid=1, block=64, args=[x], checks=CONTINUE)
    assert [f.kind for f in run.continued] == ["out_of_bounds"]
    assert (x[64:] == np.arange(64)).all()


def test_a_skipped_lds_dma_load_poisons_no_register():
    # an LDS DMA load names its address register first, but writes only LDS
    body = HEAD + (
        "\ts_mov_b32 m0, 0\n"
        "\tv_mov_b32_e32 v2, 5\n"
        "\ts_mov_b32 s12, 0\n"
        "\ts_mov_b32 s13, 0\n"
        "\ts_mov_b32 s14, 64\n"
        "\ts_mov_b32 s15, 0x20000\n"
        "\tbuffer_load_dword v1, s[12:15], 0 offen lds\n"  # base 0: unmapped
        "\ts_waitcnt vmcnt(0)\n"
        "\tglobal_store_dword v1, v2, s[2:3]\n"
        "\ts_waitcnt vmcnt(0)\n"
    )
    x = np.zeros(64, np.uint32)
    run = _kernel(body, lds=256).launch(grid=1, block=64, args=[x], checks=CONTINUE)
    assert [f.kind for f in run.continued] == ["out_of_bounds"]
    assert (x == 5).all()


def test_an_lds_race_poisons_the_bytes_and_the_launch_goes_on():
    # two waves write different values to the same LDS bytes, no barrier
    body = HEAD + (
        "\tv_and_b32_e32 v2, 63, v0\n"
        "\tv_lshlrev_b32_e32 v2, 2, v2\n"
        "\tds_write_b32 v2, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        "\ts_barrier\n"
        "\tds_read_b32 v3, v2\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        "\tglobal_store_dword v1, v3, s[2:3]\n"
        "\ts_waitcnt vmcnt(0)\n"
    )
    k = _kernel(body, lds=256)
    with pytest.raises(Exception, match="LDS byte"):
        k.launch(grid=1, block=128, args=[np.zeros(128, np.uint32)])
    x = np.zeros(128, np.uint32)
    run = k.launch(grid=1, block=128, args=[x], checks=CONTINUE)
    assert {f.kind for f in run.continued} == {"lds_race"}
    # the raced bytes hold the poison pattern; both waves read it after the barrier
    assert (x == POISON).all()


def test_fresh_buffers_can_be_poisoned():
    # copies the scratch buffer (passed by its size, never written) to out
    body = (
        "\ts_load_dwordx4 s[4:7], s[0:1], 0x0\n\tv_lshlrev_b32_e32 v1, 2, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        "\tglobal_load_dword v2, v1, s[6:7]\n\ts_waitcnt vmcnt(0)\n"
        "\tglobal_store_dword v1, v2, s[4:5]\n\ts_waitcnt vmcnt(0)\n"
    )
    k = _kernel(body, args=ARGS2, kernarg_size=16)
    out = np.ones(64, np.uint32)
    k.launch(grid=1, block=64, args=[out, 256])
    assert (out == 0).all()
    k.launch(grid=1, block=64, args=[out, 256], fresh="poison")
    assert (out == POISON).all()
    k.launch(grid=1, block=64, args=[out, 256], fresh=0xFF)
    assert (out == 0xFFFFFFFF).all()
    with pytest.raises(ValueError, match="fill"):
        k.launch(grid=1, block=64, args=[out, 256], fresh=256)


def test_poisoned_arrays_and_buffers_hold_the_pattern():
    a = poisoned((3, 5), np.float32)
    assert np.isnan(a).all() and (a.view(np.uint32) == POISON).all()
    h = poisoned(7, np.uint16)  # bf16: both halves of POISON are NaN
    assert list(h[:2]) == [POISON & 0xFFFF, POISON >> 16]
    b = Memory().alloc("b", 64, fill="poison")
    assert (np.frombuffer(b.read(0, 64), np.uint32) == POISON).all()

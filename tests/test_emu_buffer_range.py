"""Raw buffer accesses that straddle num_records, and the stall limit's report.

The range check is per dword: the dwords of an access past num_records read 0 (a load) or are
dropped (a store), and only the in-range dwords are fetched or written, so an access straddling
num_records at the end of its buffer is no fault."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from thin.emu import Deadlock
from thin.emu.codeobject import CodeObject

ARGS = ((0, 8, "global_buffer"), (8, 8, "global_buffer"))

# s[8:11]: a descriptor of buffer x (24 bytes, num_records 24); lane 0 accesses 16 bytes at 16
SRD = """\
\ts_load_dwordx4 s[4:7], s[0:1], 0x0
\ts_waitcnt lgkmcnt(0)
\ts_mov_b32 s8, s4
\ts_and_b32 s9, s5, 0xffff
\ts_mov_b32 s10, 24
\ts_mov_b32 s11, 0x20000
\tv_mov_b32_e32 v1, 16
\tv_cmp_eq_u32_e32 vcc, 0, v0
\ts_and_saveexec_b64 s[12:13], vcc
"""


def _kernel(body):
    co = CodeObject.read(build("k", body, target="gfx950", args=ARGS, kernarg_size=16))
    return co.kernel("k")


def test_a_load_straddling_num_records_at_the_buffer_s_end_reads_zeros_past_it():
    k = _kernel(
        SRD + "\tbuffer_load_dwordx4 v[2:5], v1, s[8:11], 0 offen\n"
        "\ts_waitcnt vmcnt(0)\n"
        "\tv_mov_b32_e32 v6, 0\n"
        "\tglobal_store_dwordx4 v6, v[2:5], s[6:7]\n"
        "\ts_endpgm"
    )
    x = np.arange(1, 7, dtype=np.uint32)  # 24 bytes: the descriptor's whole range
    out = np.full(4, 0xDEAD, np.uint32)
    k.launch(grid=1, block=64, args=[x, out])
    assert out.tolist() == [5, 6, 0, 0]


def test_a_store_straddling_num_records_writes_only_the_dwords_in_range():
    k = _kernel(
        SRD + "\tv_mov_b32_e32 v2, 0x11\n\tv_mov_b32_e32 v3, 0x22\n"
        "\tv_mov_b32_e32 v4, 0x33\n\tv_mov_b32_e32 v5, 0x44\n"
        "\tbuffer_store_dwordx4 v[2:5], v1, s[8:11], 0 offen\n"
        "\ts_endpgm"
    )
    x = np.arange(1, 7, dtype=np.uint32)
    k.launch(grid=1, block=64, args=[x, np.zeros(4, np.uint32)])
    assert x.tolist() == [1, 2, 3, 4, 0x11, 0x22]


def test_a_stall_while_registers_still_change_says_a_poll_may_still_be_counting():
    # a loop that counts and stores nothing: not shown to be stuck
    k = _kernel(
        "\ts_mov_b32 s10, 0\n.Lc:\n\ts_add_u32 s10, s10, 1\n"
        "\ts_cmp_lt_u32 s10, 20000\n\ts_cbranch_scc1 .Lc\n\ts_endpgm"
    )
    with pytest.raises(
        Deadlock, match="registers still change: a bounded poll may still be counting"
    ):
        k.launch(grid=1, block=64, args=[np.zeros(4, np.uint32)] * 2, stall_rounds=20)
    # a larger limit lets it finish
    k.launch(grid=1, block=64, args=[np.zeros(4, np.uint32)] * 2, stall_rounds=4000)


def test_a_stall_with_nothing_changing_is_no_progress():
    k = _kernel("\ts_mov_b32 s10, 7\n.Ls:\n\ts_cmp_eq_u32 s10, 7\n\ts_cbranch_scc1 .Ls\n\ts_endpgm")
    with pytest.raises(Deadlock, match="no progress for 20 rounds"):
        k.launch(grid=1, block=64, args=[np.zeros(4, np.uint32)] * 2, stall_rounds=20)

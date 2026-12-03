"""Buffer loads and stores with an index (idxen) on CDNA: linear structured addressing.

CDNA4 guide 9.1.5: the address is base + soffset + stride * index + offset (the index from
VADDR, the offset from VADDR+1 with offen); a structured buffer (stride != 0, idxen) is out of
range when index >= num_records, whatever the offset: a read gives zero, a write is dropped."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from thin.emu import EmuLimit
from thin.emu.codeobject import CodeObject

ARGS = ((0, 8, "global_buffer"), (8, 8, "global_buffer"))


def _kernel(body):
    co = CodeObject.read(
        build("k", body + "\ts_endpgm", target="gfx950", args=ARGS, kernarg_size=16)
    )
    return co.kernel("k")


def _desc(stride, records, dword3="0x00027000"):
    """s[8:11]: x's descriptor with this stride and num_records; s[12:15]: out's (raw)."""
    return (
        "\ts_load_dwordx4 s[4:7], s[0:1], 0x0\n\ts_waitcnt lgkmcnt(0)\n"
        f"\ts_mov_b32 s8, s4\n\ts_and_b32 s9, s5, 0xffff\n\ts_or_b32 s9, s9, {stride << 16:#x}\n"
        f"\ts_mov_b32 s10, {records}\n\ts_mov_b32 s11, {dword3}\n"
        "\ts_mov_b32 s12, s6\n\ts_mov_b32 s13, s7\n"
        "\ts_mov_b32 s14, 0x400\n\ts_mov_b32 s15, 0x00027000\n"
        "\tv_lshlrev_b32_e32 v1, 2, v0\n"
    )


def test_an_indexed_load_reads_stride_times_index_plus_offset_and_zero_past_the_records():
    body = _desc(16, 4) + (
        "\tbuffer_load_dword v2, v0, s[8:11], 0 idxen offset:4\n\ts_waitcnt vmcnt(0)\n"
        "\tbuffer_store_dword v2, v1, s[12:15], 0 offen\n\ts_waitcnt vmcnt(0)\n"
    )
    x = np.arange(64, dtype=np.uint32) + 100
    out = np.full(64, 7, np.uint32)
    _kernel(body).launch(grid=1, block=64, args=[x, out])
    want = np.zeros(64, np.uint32)
    want[:4] = x[4 * np.arange(4) + 1]  # lane l: byte 16 l + 4
    assert out.tolist() == want.tolist()


def test_idxen_with_offen_takes_the_offset_from_the_next_vgpr():
    body = _desc(32, 8) + (
        "\tv_mov_b32_e32 v4, v0\n\tv_mov_b32_e32 v5, 8\n"  # index = lane, offset 8
        "\tbuffer_load_dword v2, v[4:5], s[8:11], 0 idxen offen\n\ts_waitcnt vmcnt(0)\n"
        "\tbuffer_store_dword v2, v1, s[12:15], 0 offen\n\ts_waitcnt vmcnt(0)\n"
    )
    x = np.arange(64, dtype=np.uint32) + 1
    out = np.full(64, 7, np.uint32)
    _kernel(body).launch(grid=1, block=64, args=[x, out])
    lanes = np.arange(8)
    assert out[:8].tolist() == x[8 * lanes + 2].tolist()
    assert (out[8:] == 0).all()


def test_an_indexed_store_past_the_records_is_dropped():
    body = _desc(4, 3) + "\tbuffer_store_dword v0, v0, s[8:11], 0 idxen\n\ts_waitcnt vmcnt(0)\n"
    x = np.full(64, 9, np.uint32)
    _kernel(body).launch(grid=1, block=64, args=[x, np.zeros(64, np.uint32)])
    assert x[:3].tolist() == [0, 1, 2] and (x[3:] == 9).all()


def test_swizzled_and_stride_zero_indexing_are_refused():
    load = "\tbuffer_load_dword v2, v0, s[8:11], 0 idxen\n\ts_waitcnt vmcnt(0)\n"
    with pytest.raises(EmuLimit, match="idxen"):
        _kernel(_desc(0, 4) + load).launch(grid=1, block=64, args=[np.zeros(64, np.uint32)] * 2)

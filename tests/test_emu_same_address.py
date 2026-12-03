"""Lanes of one store writing the same bytes (design 11): each byte takes
the highest active lane's value (measured on gfx1201); `checks={"same_address":
"report"}` adds a non-fatal `same_address_store` finding where they differ."""

import numpy as np

from tests.test_emu_codeobject import build
from thin.emu.codeobject import CodeObject

LOAD = "\ts_load_b64 s[4:5], s[0:1], 0x0\n\ts_wait_kmcnt 0\n"


def run(body, checks=None, block=32):
    k = CodeObject.read(build("k", LOAD + body + "\n\ts_endpgm", group_segment_fixed_size=64))
    out = np.zeros(64, np.uint32)
    r = k.kernel("k").launch(block=block, args=[out], checks=checks)
    return out, [f for f in r.findings if f.kind == "same_address_store"]


def test_each_byte_takes_the_highest_active_lanes_value():
    # Every lane's b32 to word 0: lane 31's.
    out, _ = run("\tv_mov_b32 v1, 0\n\tglobal_store_b32 v1, v0, s[4:5]")
    assert out[0] == 31
    # Only lanes 0..9 active: lane 9's.
    out, _ = run("\ts_mov_b32 exec_lo, 0x3ff\n\tv_mov_b32 v1, 0\n\tglobal_store_b32 v1, v0, s[4:5]")
    assert out[0] == 9
    # b128 stores at lane * 4 overlap: word d is lane d's (the highest
    # lane covering it), up to lane 31's last three.
    out, _ = run(
        "\tv_lshlrev_b32 v1, 2, v0\n\tv_mov_b32 v2, v0\n\tv_mov_b32 v3, v0\n"
        "\tv_mov_b32 v4, v0\n\tv_mov_b32 v5, v0\n\tglobal_store_b128 v1, v[2:5], s[4:5]"
    )
    assert list(out[:35]) == [*range(32), 31, 31, 31]
    # A b8 into one byte, and LDS likewise.
    out, _ = run("\tv_mov_b32 v1, 1\n\tglobal_store_b8 v1, v0, s[4:5]")
    assert out[0] == 31 << 8
    out, _ = run(
        "\tv_mov_b32 v1, 0\n\tds_store_b32 v1, v0\n\ts_wait_dscnt 0\n"
        "\tds_load_b32 v2, v1\n\ts_wait_dscnt 0\n\tglobal_store_b32 v1, v2, s[4:5]"
    )
    assert out[0] == 31


def test_the_report_names_the_lanes_and_the_byte_once_per_instruction():
    body = "\tv_mov_b32 v1, 4\n\ts_mov_b32 exec_lo, 0x5\n\tglobal_store_b32 v1, v0, s[4:5]"
    _, none = run(body)
    assert none == []
    _, (f,) = run(body, checks={"same_address": "report"})
    assert f.site.lanes == 0x5 and f.detail.offset == 4
    assert "lanes 0, 2 write different values" in f.message
    # LDS too; equal values are no finding.
    lds = "\tv_mov_b32 v1, 0\n\tds_store_b32 v1, v0\n\ts_wait_dscnt 0"
    _, (g,) = run(lds, checks={"same_address": "report"})
    assert g.detail.buffer is None and "LDS[0]" in g.message
    _, same = run(
        "\tv_mov_b32 v1, 0\n\tv_mov_b32 v2, 7\n\tglobal_store_b32 v1, v2, s[4:5]",
        checks={"same_address": "report"},
    )
    assert same == []

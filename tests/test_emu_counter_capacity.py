"""CDNA wait counters: a full counter and a count at the field's maximum.

A counted op does not issue while its counter holds its largest count of ops
in flight (15 on LGKM, 63 on VM): the oldest returns first. A wait whose count
field is at the maximum means the same whether it is spelled alone (every field
at its maximum) or beside another count, where the decoder leaves it out."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from thin.emu import RegisterInFlight
from thin.emu.codeobject import CodeObject

ARGS = ((0, 8, "global_buffer"),)


def _kernel(body, name="k"):
    co = CodeObject.read(
        build(
            name,
            body,
            target="gfx950",
            args=ARGS,
            kernarg_size=8,
            next_free_vgpr=256,
            accum_offset=128,
            group_segment_fixed_size=256,
        )
    )
    return co.kernel(name)


def _ds_reads(n, first=10):
    """n ds_read_b32 into v[first..], all from LDS byte 0."""
    return "".join(f"\tds_read_b32 v{first + i}, v1\n" for i in range(n))


def _run(k):
    k.launch(grid=1, block=64, args=[np.zeros(64, np.uint32)])


PRE = "\tv_mov_b32_e32 v1, 0\n\tds_write_b32 v1, v1\n\ts_waitcnt lgkmcnt(0)\n"


def test_the_sixteenth_lds_op_lands_the_first():
    # 16 reads, no wait: the 16th issues once the 1st has returned
    ok = _kernel(PRE + _ds_reads(16) + "\tv_mov_b32_e32 v100, v10\n\ts_endpgm")
    _run(ok)
    late = _kernel(PRE + _ds_reads(16) + "\tv_mov_b32_e32 v100, v11\n\ts_endpgm")
    with pytest.raises(RegisterInFlight, match="v11"):
        _run(late)


@pytest.mark.parametrize(
    ("wait", "decoded"),
    [
        ("\ts_waitcnt lgkmcnt(15)\n", "s_waitcnt vmcnt(63) expcnt(7) lgkmcnt(15)"),
        ("\ts_waitcnt vmcnt(0) lgkmcnt(15)\n", "s_waitcnt vmcnt(0)"),
    ],
    ids=["all fields at the maximum", "beside a vmcnt"],
)
def test_lgkmcnt_15_means_the_same_in_either_encoding(wait, decoded):
    # 18 reads: the full counter landed the oldest 3; a count of 15 lands no
    # more, in either encoding (merged, the decoder leaves the field out)
    body = PRE + _ds_reads(18) + wait
    co = build("k", body + "\ts_endpgm", target="gfx950", args=ARGS, kernarg_size=8)
    texts = CodeObject.read(co).kernel("k").texts()
    assert decoded in texts
    _run(_kernel(body + "\tv_mov_b32_e32 v100, v12\n\ts_endpgm"))
    with pytest.raises(RegisterInFlight, match="v13"):
        _run(_kernel(body + "\tv_mov_b32_e32 v100, v13\n\ts_endpgm"))


def test_a_vmcnt_beside_a_left_out_lgkmcnt_still_waits_on_vm():
    body = (
        "\ts_load_dwordx2 s[2:3], s[0:1], 0x0\n\tv_lshlrev_b32_e32 v1, 2, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        "\tglobal_load_dword v10, v1, s[2:3]\n\tglobal_load_dword v11, v1, s[2:3]\n"
        "\ts_waitcnt vmcnt(1)\n"
    )
    _run(_kernel(body + "\tv_mov_b32_e32 v100, v10\n\ts_endpgm"))
    with pytest.raises(RegisterInFlight, match="v11"):
        _run(_kernel(body + "\tv_mov_b32_e32 v100, v11\n\ts_endpgm"))


def test_the_sixty_fourth_vmem_op_lands_the_first():
    loads = "".join(f"\tglobal_load_dword v{10 + i}, v1, s[2:3]\n" for i in range(64))
    pre = (
        "\ts_load_dwordx2 s[2:3], s[0:1], 0x0\n\tv_lshlrev_b32_e32 v1, 2, v0\n"
        "\ts_waitcnt lgkmcnt(0)\n"
    )
    _run(_kernel(pre + loads + "\tv_mov_b32_e32 v100, v10\n\ts_endpgm"))
    with pytest.raises(RegisterInFlight, match="v11"):
        _run(_kernel(pre + loads + "\tv_mov_b32_e32 v100, v11\n\ts_endpgm"))

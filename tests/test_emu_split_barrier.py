"""gfx1201's split barrier: an access between a wave's s_barrier_signal and
its s_barrier_wait is ordered by that barrier with no other wave's access
(the race checks' barrier positions)."""

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from thin.emu import EmuError
from thin.emu.codeobject import CodeObject

SIGNAL, WAIT = "\ts_barrier_signal -1\n", "\ts_barrier_wait 65535\n"


def lds_kernel(before, between):
    # Two waves; each stores its id at its slot (`before` and `between` the
    # signal and the wait), then reads the other wave's slot.
    body = (
        "\ts_load_b64 s[4:5], s[0:1], 0x0\n\tv_lshlrev_b32 v1, 2, v0\n"
        + before
        + SIGNAL
        + between
        + WAIT
        + "\tv_xor_b32 v2, 0x80, v1\n\tds_load_b32 v3, v2\n\ts_wait_dscnt 0\n"
        "\ts_wait_kmcnt 0\n\tglobal_store_b32 v1, v3, s[4:5]\n\ts_endpgm"
    )
    return CodeObject.read(build("k", body, group_segment_fixed_size=256)).kernel()


STORE, DSWAIT = "\tds_store_b32 v1, v0\n", "\ts_wait_dscnt 0\n"


def test_an_lds_store_retired_before_the_signal_is_ordered():
    out = np.zeros(64, np.uint32)
    lds_kernel(STORE + DSWAIT, "").launch(block=64, args=[out])
    assert list(out) == [(i + 32) % 64 for i in range(64)]


@pytest.mark.parametrize(
    "before, between",
    [("", STORE + DSWAIT), (STORE, DSWAIT)],
    ids=["issued_between", "retired_between"],
)
def test_an_lds_store_after_the_signal_races_with_the_other_waves_read(before, between):
    with pytest.raises(EmuError) as e:
        lds_kernel(before, between).launch(block=64, args=[np.zeros(64, np.uint32)])
    assert e.value.finding.kind == "lds_race"


def global_kernel(between):
    # Wave 0 stores out[0] before or between its signal and wait (waited
    # there); wave 1 reads it after the barrier (CU mode: no invalidate).
    store = "\tglobal_store_b32 v1, v2, s[4:5]\n\ts_wait_storecnt 0\n"
    body = (
        "\ts_load_b64 s[4:5], s[0:1], 0x0\n\ts_wait_kmcnt 0\n\tv_readfirstlane_b32 s6, v0\n"
        "\tv_mov_b32 v1, 0\n\tv_mov_b32 v2, 7\n\ts_mov_b32 exec_lo, 1\n\ts_cmp_eq_u32 s6, 0\n"
        "\ts_cbranch_scc0 .Lsig\n"
        + ("" if between else store)
        + ".Lsig:\n"
        + SIGNAL
        + "\ts_cmp_eq_u32 s6, 0\n\ts_cbranch_scc0 .Lwait\n"
        + (store if between else "")
        + ".Lwait:\n"
        + WAIT
        + "\ts_cmp_eq_u32 s6, 0\n\ts_cbranch_scc1 .Lend\n\tglobal_load_b32 v3, v1, s[4:5]\n"
        "\ts_wait_loadcnt 0\n\tglobal_store_b32 v1, v3, s[4:5] offset:4\n.Lend:\n\ts_endpgm"
    )
    return CodeObject.read(build("k", body, workgroup_processor_mode=0)).kernel()


@pytest.mark.parametrize("mode", ["base", "hb"])
def test_a_global_store_between_signal_and_wait_is_not_ordered(mode):
    # CU mode: default-scope accesses could be workgroup atomics; declared
    # data here.
    checks = {"global_races": mode, "plain_accesses": "data"}
    out = np.zeros(4, np.uint32)
    global_kernel(False).launch(block=64, args=[out], checks=checks)
    assert out[1] == 7
    with pytest.raises(EmuError, match="unordered"):
        global_kernel(True).launch(block=64, args=[out], checks=checks)

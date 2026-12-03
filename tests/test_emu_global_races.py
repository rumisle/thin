"""Global-memory races, base mode (design 12.1): `checks={"global_races":
"base"}`. Within a workgroup a barrier orders an access completed before it
(and, for a read, the reader's cache invalidate after it); across
workgroups a conflict no atomic or cache maintenance could order is a
definite race, anything else undecided."""

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from thin.emu import EmuError
from thin.emu.codeobject import CodeObject

RACES = {"global_races": "base"}


def two_waves(wait="\ts_wait_storecnt 0", inv="", read=None, **desc):
    # Wave 0 stores out[0]; both pass a barrier; wave 1 reads out[0] into
    # out[1].
    read = read or "\tglobal_load_b32 v3, v1, s[4:5]\n\ts_wait_loadcnt 0"
    body = f"""\ts_load_b64 s[4:5], s[0:1], 0x0
\ts_wait_kmcnt 0
\tv_readfirstlane_b32 s6, v0
\tv_mov_b32 v1, 0
\tv_mov_b32 v2, 7
\ts_mov_b32 exec_lo, 1
\ts_cmp_eq_u32 s6, 0
\ts_cbranch_scc0 .Lskip
\tglobal_store_b32 v1, v2, s[4:5]
{wait}
.Lskip:
\ts_barrier_signal -1
\ts_barrier_wait 65535
\ts_cmp_eq_u32 s6, 0
\ts_cbranch_scc1 .Lend
{inv}
{read}
\tglobal_store_b32 v1, v3, s[4:5] offset:4
.Lend:
\ts_endpgm"""
    k = CodeObject.read(build("k", body, **desc)).kernel("k")
    out = np.zeros(4, np.uint32)
    return k, out


def launch(k, out, **kw):
    return k.launch(block=64, args=[out], checks=RACES, **kw)


def test_a_barrier_after_a_waited_store_orders_a_read_that_invalidates_its_l0():
    k, out = two_waves(inv="\tglobal_inv scope:SCOPE_SE")
    launch(k, out)
    assert out[1] == 7


def test_in_wgp_mode_a_read_without_global_inv_races():
    k, out = two_waves()
    with pytest.raises(EmuError) as e:
        launch(k, out)
    f = e.value.finding
    assert f.kind == "global_race" and "read after write" in f.message
    assert f.detail.offset == 0 and "global_store_b32" in f.detail.other
    # Off by default.
    k.launch(block=64, args=[out])


def test_in_cu_mode_the_barrier_alone_orders_it():
    k, out = two_waves(workgroup_processor_mode=0)
    launch(k, out)
    assert out[1] == 7


def test_a_store_not_waited_before_the_barrier_races():
    k, out = two_waves(wait="", inv="\tglobal_inv scope:SCOPE_SE")
    with pytest.raises(EmuError, match="unordered"):
        launch(k, out)


def test_a_scalar_load_needs_the_scalar_cache_invalidated():
    scalar = "\ts_load_b32 s7, s[4:5], 0x0\n\ts_wait_kmcnt 0\n\tv_mov_b32 v3, s7"
    k, out = two_waves(inv="\tglobal_inv scope:SCOPE_SE", read=scalar)
    with pytest.raises(EmuError, match="read after write"):
        launch(k, out)
    k, out = two_waves(inv="\ts_dcache_inv", read=scalar)
    launch(k, out)
    assert out[1] == 7


def across(body):
    k = CodeObject.read(build("k", body)).kernel("k")
    out = np.zeros(4, np.uint32)
    return k, out


def test_workgroups_writing_one_word_unsynchronised_race_definitely():
    k, out = across(
        "\ts_load_b64 s[4:5], s[0:1], 0x0\n\ts_wait_kmcnt 0\n\ts_mov_b32 exec_lo, 1\n"
        "\tv_mov_b32 v1, 0\n\tv_mov_b32 v2, ttmp9\n\tglobal_store_b32 v1, v2, s[4:5]\n\ts_endpgm"
    )
    with pytest.raises(EmuError) as e:
        k.launch(grid=2, block=32, args=[out], checks=RACES)
    assert e.value.finding.kind == "global_race" and "write after write" in e.value.finding.message


def test_flag_communication_through_atomics_is_undecided_not_fatal():
    # Workgroup 0 stores out[0] then adds 1 to the flag out[2]; workgroup 1
    # polls the flag with atomics, then reads out[0].
    body = """\ts_load_b64 s[4:5], s[0:1], 0x0
\ts_wait_kmcnt 0
\ts_mov_b32 exec_lo, 1
\tv_mov_b32 v1, 0
\tv_mov_b32 v2, 9
\tv_mov_b32 v4, 1
\tv_mov_b32 v5, 0
\ts_cmp_eq_u32 ttmp9, 0
\ts_cbranch_scc0 .Lpoll
\tglobal_store_b32 v1, v2, s[4:5]
\ts_wait_storecnt 0
\tglobal_atomic_add_u32 v1, v4, s[4:5] offset:8 scope:SCOPE_DEV
\ts_branch .Lend
.Lpoll:
\tglobal_atomic_add_u32 v3, v1, v5, s[4:5] offset:8 th:TH_ATOMIC_RETURN scope:SCOPE_DEV
\ts_wait_loadcnt 0
\tv_readfirstlane_b32 s6, v3
\ts_cmp_eq_u32 s6, 0
\ts_cbranch_scc1 .Lpoll
\tglobal_inv scope:SCOPE_DEV
\tglobal_load_b32 v3, v1, s[4:5]
\ts_wait_loadcnt 0
\tglobal_store_b32 v1, v3, s[4:5] offset:4
.Lend:
\ts_endpgm"""
    k, out = across(body)
    r = k.launch(grid=2, block=32, args=[out], checks=RACES, stall_rounds=10**6)
    assert out[1] == 9
    kinds = [f.kind for f in r.findings]
    assert "global_race_unverified" in kinds


# Happens-before mode (design 12.2).

HB = {"global_races": "hb"}


def flag_kernel(
    wait="\ts_wait_storecnt 0",
    release="\tglobal_atomic_add_u32 v1, v4, s[4:5] offset:8 scope:SCOPE_DEV",
    poll="\tglobal_atomic_add_u32 v3, v1, v5, s[4:5] offset:8 th:TH_ATOMIC_RETURN scope:SCOPE_DEV",
    acquire="\ts_wait_loadcnt 0\n\tglobal_inv scope:SCOPE_DEV",
):
    # Workgroup 0 stores out[0] = 9, then releases the flag out[2];
    # workgroup 1 polls the flag, acquires, reads out[0] into out[1].
    body = f"""\ts_load_b64 s[4:5], s[0:1], 0x0
\ts_wait_kmcnt 0
\ts_mov_b32 exec_lo, 1
\tv_mov_b32 v1, 0
\tv_mov_b32 v2, 9
\tv_mov_b32 v4, 1
\tv_mov_b32 v5, 0
\ts_cmp_eq_u32 ttmp9, 0
\ts_cbranch_scc0 .Lpoll
\tglobal_store_b32 v1, v2, s[4:5]
{wait}
{release}
\ts_branch .Lend
.Lpoll:
{poll}
\ts_wait_loadcnt 0
\tv_readfirstlane_b32 s6, v3
\ts_cmp_eq_u32 s6, 0
\ts_cbranch_scc1 .Lpoll
{acquire}
\tglobal_load_b32 v3, v1, s[4:5]
\ts_wait_loadcnt 0
\tglobal_store_b32 v1, v3, s[4:5] offset:4
.Lend:
\ts_endpgm"""
    return across(body)


def hb_launch(k, out):
    return k.launch(grid=2, block=32, args=[out], checks=HB, stall_rounds=10**6)


def test_a_release_acquire_flag_orders_the_data_across_workgroups():
    k, out = flag_kernel()
    r = hb_launch(k, out)
    assert out[1] == 9 and not [f for f in r.findings if "race" in f.kind]


def test_a_scoped_store_and_load_are_a_release_and_an_acquire():
    k, out = flag_kernel(
        release="\tglobal_store_b32 v1, v4, s[4:5] offset:8 scope:SCOPE_DEV",
        poll="\tglobal_load_b32 v3, v1, s[4:5] offset:8 scope:SCOPE_DEV",
    )
    hb_launch(k, out)
    assert out[1] == 9


@pytest.mark.parametrize(
    "change, why",
    [
        ({"acquire": "\ts_wait_loadcnt 0"}, "did not complete the acquire"),
        ({"acquire": "\ts_wait_loadcnt 0\n\tglobal_inv scope:SCOPE_SE"}, "did not complete"),
        ({"wait": ""}, "made no release"),
        (
            {
                "release": "\tglobal_store_b32 v1, v4, s[4:5] offset:8 scope:SCOPE_SE",
                "poll": "\tglobal_load_b32 v3, v1, s[4:5] offset:8 scope:SCOPE_DEV",
            },
            "no release covering it was acquired",
        ),
    ],
    ids=["no_inv", "inv_too_narrow", "no_wait_before_release", "workgroup_scope_release"],
)
def test_a_flag_protocol_missing_an_edge_races(change, why):
    k, out = flag_kernel(**change)
    with pytest.raises(EmuError) as e:
        hb_launch(k, out)
    f = e.value.finding
    assert f.kind == "global_race" and "no happens-before edge" in f.message
    assert why in f.message, f.message
    if "wait" in change or "acquire" in change:
        # Base mode, blind to scopes, leaves it undecided.
        k.launch(grid=2, block=32, args=[out], checks=RACES, stall_rounds=10**6)


def test_hb_keeps_the_barrier_rule_within_a_workgroup():
    k, out = two_waves(inv="\tglobal_inv scope:SCOPE_SE")
    k.launch(block=64, args=[out], checks=HB)
    assert out[1] == 7
    k, out = two_waves()
    with pytest.raises(EmuError, match="did not see past its cache after it"):
        k.launch(block=64, args=[out], checks=HB)


def cdna_flag(acquire, wb="\tbuffer_wbl2 sc1"):
    body = f"""\ts_load_dwordx2 s[4:5], s[0:1], 0x0
\ts_waitcnt lgkmcnt(0)
\ts_mov_b64 exec, 1
\tv_mov_b32 v1, 0
\tv_mov_b32 v2, 9
\tv_mov_b32 v4, 1
\tv_mov_b32 v5, 0
\ts_cmp_eq_u32 s2, 0
\ts_cbranch_scc0 .Lpoll
\tglobal_store_dword v1, v2, s[4:5]
{wb}
\ts_waitcnt vmcnt(0)
\tglobal_atomic_add v1, v4, s[4:5] offset:8
\ts_branch .Lend
.Lpoll:
\tglobal_atomic_add v3, v1, v5, s[4:5] offset:8 sc0
\ts_waitcnt vmcnt(0)
\tv_readfirstlane_b32 s6, v3
\ts_cmp_eq_u32 s6, 0
\ts_cbranch_scc1 .Lpoll
{acquire}
\tglobal_load_dword v3, v1, s[4:5]
\ts_waitcnt vmcnt(0)
\tglobal_store_dword v1, v3, s[4:5] offset:4
.Lend:
\ts_endpgm"""
    k = CodeObject.read(build("k", body, target="gfx950")).kernel("k")
    return k, np.zeros(4, np.uint32)


def test_gfx950_flag_needs_an_agent_scope_buffer_inv():
    k, out = cdna_flag("\tbuffer_inv sc1")
    k.launch(grid=2, block=64, args=[out], checks=HB, stall_rounds=10**6)
    assert out[1] == 9
    k, out = cdna_flag("\tbuffer_inv sc0")
    with pytest.raises(EmuError, match="did not complete the acquire"):
        k.launch(grid=2, block=64, args=[out], checks=HB, stall_rounds=10**6)


def test_a_barrier_then_another_waves_release_carries_the_data():
    # Wave 1 of workgroup 0 stores out[0]; a barrier; wave 0 releases the
    # flag; wave 0 of workgroup 1 acquires and reads out[0].
    body = """\ts_load_b64 s[4:5], s[0:1], 0x0
\ts_wait_kmcnt 0
\tv_readfirstlane_b32 s6, v0
\ts_mov_b32 exec_lo, 1
\tv_mov_b32 v1, 0
\tv_mov_b32 v2, 9
\tv_mov_b32 v4, 1
\tv_mov_b32 v5, 0
\ts_cmp_eq_u32 ttmp9, 0
\ts_cbranch_scc0 .Lother
\ts_cmp_eq_u32 s6, 32
\ts_cbranch_scc0 .Lbar
\tglobal_store_b32 v1, v2, s[4:5]
\ts_wait_storecnt 0
.Lbar:
\ts_barrier_signal -1
\ts_barrier_wait 65535
\ts_cmp_eq_u32 s6, 0
\ts_cbranch_scc0 .Lend
\tglobal_atomic_add_u32 v1, v4, s[4:5] offset:8 scope:SCOPE_DEV
\ts_branch .Lend
.Lother:
\ts_cmp_eq_u32 s6, 0
\ts_cbranch_scc0 .Lend
.Lpoll:
\tglobal_atomic_add_u32 v3, v1, v5, s[4:5] offset:8 th:TH_ATOMIC_RETURN scope:SCOPE_DEV
\ts_wait_loadcnt 0
\tv_readfirstlane_b32 s7, v3
\ts_cmp_eq_u32 s7, 0
\ts_cbranch_scc1 .Lpoll
\tglobal_inv scope:SCOPE_DEV
\tglobal_load_b32 v3, v1, s[4:5]
\ts_wait_loadcnt 0
\tglobal_store_b32 v1, v3, s[4:5] offset:4
.Lend:
\ts_endpgm"""
    k, out = across(body)
    k.launch(grid=2, block=64, args=[out], checks=HB, stall_rounds=10**6)
    assert out[1] == 9
    # Without the store's wait before the barrier, it is not carried.
    k, out = across(
        body.replace(
            "\tglobal_store_b32 v1, v2, s[4:5]\n\ts_wait_storecnt 0",
            "\tglobal_store_b32 v1, v2, s[4:5]",
        )
    )
    with pytest.raises(EmuError, match="no happens-before edge"):
        k.launch(grid=2, block=64, args=[out], checks=HB, stall_rounds=10**6)

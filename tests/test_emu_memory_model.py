"""Litmus programs for the global race checks (design 12): each in a
correct and a broken form. Waves A, B: one active lane each; x at out[0],
the flag f at out[2]. gfx1201 unless named."""

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from tests.test_emu_global_races import cdna_flag, flag_kernel
from thin.emu import EmuError, EmuLimit
from thin.emu.codeobject import CodeObject

HB = {"global_races": "hb"}
BASE = {"global_races": "base"}

HEAD = """\ts_load_b64 s[4:5], s[0:1], 0x0
\ts_wait_kmcnt 0
\tv_readfirstlane_b32 s6, v0
\ts_mov_b32 exec_lo, 1
\tv_mov_b32 v1, 0
\tv_mov_b32 v2, 9
\tv_mov_b32 v4, 1
\tv_mov_b32 v5, 0
\tv_mov_b32 v6, ttmp9
"""
BARRIER = "\ts_barrier_signal -1\n\ts_barrier_wait 65535\n"


def kernel(body, **desc):
    return CodeObject.read(build("k", HEAD + body + "\ts_endpgm", **desc)).kernel("k")


def wgs(first, second):
    """Workgroup 0 runs `first`, workgroup 1 `second`."""
    return (
        f"\ts_cmp_eq_u32 ttmp9, 0\n\ts_cbranch_scc0 .Lsecond\n{first}\ts_branch .Lend\n"
        f".Lsecond:\n{second}.Lend:\n"
    )


def waves(first, second):
    """Wave 0 runs `first`, wave 1 `second` (one workgroup)."""
    return (
        f"\ts_cmp_eq_u32 s6, 0\n\ts_cbranch_scc0 .Lsecond\n{first}\ts_branch .Lend\n"
        f".Lsecond:\n{second}.Lend:\n"
    )


def run(k, checks, grid=2, block=32, out=None):
    out = np.zeros(4, np.uint32) if out is None else out
    return k.launch(grid=grid, block=block, args=[out], checks=checks, stall_rounds=10**6), out


def kinds(r):
    return [f.kind for f in r.findings if "race" in f.kind]


# H1: scope bits do not make an access atomic.


def test_two_workgroups_system_scope_plain_stores_are_undecided_not_exempt():
    store = "\tglobal_store_b32 v1, v6, s[4:5] scope:SCOPE_SYS\n"
    k = kernel(wgs(store, store))
    r, _ = run(k, HB)
    assert kinds(r) == ["global_race_unverified"]
    assert "could be atomic" in r.findings[-1].message
    with pytest.raises(EmuError) as e:
        run(k, {**HB, "plain_accesses": "data"})
    assert e.value.finding.kind == "global_race"


def test_a_default_scope_store_against_an_atomic_races():
    atomic = "\tglobal_atomic_add_u32 v1, v4, s[4:5] scope:SCOPE_DEV\n"
    with pytest.raises(EmuError) as e:
        run(kernel(wgs("\tglobal_store_b32 v1, v2, s[4:5]\n", atomic)), HB)
    assert e.value.finding.kind == "global_race"
    r, _ = run(kernel(wgs("\tglobal_store_b32 v1, v2, s[4:5] scope:SCOPE_DEV\n", atomic)), HB)
    assert kinds(r) == ["global_race_unverified"]


def test_shader_engine_scope_flag_operations_do_not_synchronise_workgroups():
    k, out = flag_kernel(
        release="\tglobal_atomic_add_u32 v1, v4, s[4:5] offset:8 scope:SCOPE_SE",
        poll="\tglobal_atomic_add_u32 v3, v1, v5, s[4:5] offset:8 th:TH_ATOMIC_RETURN"
        " scope:SCOPE_SE",
    )
    with pytest.raises(EmuError, match="no happens-before edge"):
        k.launch(grid=2, block=32, args=[out], checks=HB, stall_rounds=10**6)


def cu_mode_flag(wait):
    a = f"\tglobal_store_b32 v1, v2, s[4:5]\n{wait}\tglobal_store_b32 v1, v4, s[4:5] offset:8\n"
    b = (
        ".Lpoll:\n\tglobal_load_b32 v3, v1, s[4:5] offset:8\n\ts_wait_loadcnt 0\n"
        "\tv_readfirstlane_b32 s7, v3\n\ts_cmp_eq_u32 s7, 0\n\ts_cbranch_scc1 .Lpoll\n"
        "\tglobal_load_b32 v3, v1, s[4:5]\n\ts_wait_loadcnt 0\n"
        "\tglobal_store_b32 v1, v3, s[4:5] offset:4\n"
    )
    return kernel(waves(a, b), workgroup_processor_mode=0)


def test_a_cu_mode_workgroup_flag_with_default_scopes_orders_the_data():
    r, out = run(cu_mode_flag("\ts_wait_storecnt 0\n"), HB, grid=1, block=64)
    assert out[1] == 9
    # The flag's own accesses are undecided (they could be atomics); x's
    # are ordered.
    assert all(f.detail.offset == 8 for f in r.findings if "race" in f.kind)
    # Without the store wait before the flag, x's pair is not ordered.
    r, _ = run(cu_mode_flag(""), HB, grid=1, block=64)
    assert any(f.detail.offset == 0 for f in r.findings if "race" in f.kind)


def test_a_cdna_agent_release_needs_its_l2_write_back():
    k, out = cdna_flag("\tbuffer_inv sc1")
    k.launch(grid=2, block=64, args=[out], checks=HB, stall_rounds=10**6)
    # Without it: the scope model sees the stale L2 (or, the check, no
    # release covering the store).
    k, out = cdna_flag("\tbuffer_inv sc1", wb="")
    with pytest.raises(EmuError, match=r"made no release covering it|in its L2"):
        k.launch(grid=2, block=64, args=[out], checks=HB, stall_rounds=10**6)


# H2: an acquire is the read of a release, with its whole sequence.

RELEASE = (
    "\tglobal_store_b32 v1, v2, s[4:5]\n\ts_wait_storecnt 0\n"
    "\tglobal_atomic_add_u32 v1, v4, s[4:5] offset:8 scope:SCOPE_DEV\n"
)


def test_a_non_returning_rmw_acquires_after_its_store_counter_wait():
    def k(wait):
        b = (
            "\tglobal_atomic_add_u32 v1, v5, s[4:5] offset:8 scope:SCOPE_DEV\n"
            f"{wait}\tglobal_inv scope:SCOPE_DEV\n\tglobal_load_b32 v3, v1, s[4:5]\n"
            "\ts_wait_loadcnt 0\n\tglobal_store_b32 v1, v3, s[4:5] offset:4\n"
        )
        return kernel(wgs(RELEASE, b))

    # Producer first (the default order): the RMW reads the release.
    _, out = run(k("\ts_wait_storecnt 0\n"), HB)
    assert out[1] == 9
    with pytest.raises(EmuError, match="did not complete the acquire"):
        run(k(""), HB)


def test_a_flag_half_overwritten_after_its_release_carries_nothing():
    a = RELEASE + "\tglobal_store_b16 v1, v4, s[4:5] offset:8 scope:SCOPE_DEV\n"
    b = (
        ".Lpoll:\n\tglobal_load_b32 v3, v1, s[4:5] offset:8 scope:SCOPE_DEV\n\ts_wait_loadcnt 0\n"
        "\tv_readfirstlane_b32 s7, v3\n\ts_cmp_eq_u32 s7, 0\n\ts_cbranch_scc1 .Lpoll\n"
        "\tglobal_inv scope:SCOPE_DEV\n\tglobal_load_b32 v3, v1, s[4:5]\n\ts_wait_loadcnt 0\n"
    )
    # The 32-bit read reads no one write: nothing acquired.
    with pytest.raises(EmuError, match="no release covering it was acquired") as e:
        run(kernel(wgs(a, b)), HB)
    assert e.value.finding.detail.offset == 0
    # Without the half-word store the same poll acquires.
    _, out = run(kernel(wgs(RELEASE, b + "\tglobal_store_b32 v1, v3, s[4:5] offset:4\n")), HB)
    assert out[1] == 9


# H3: unordered readers and writers are kept.


def test_an_older_unordered_reader_races_with_a_later_write():
    read = "\tglobal_load_b32 v3, v1, s[4:5]\n\ts_wait_loadcnt 0\n"
    with pytest.raises(EmuError, match="write after read"):
        run(kernel(wgs(read, read + "\tglobal_store_b32 v1, v2, s[4:5]\n")), BASE)


def test_an_equal_value_write_does_not_hide_the_first_writer():
    # A W(x,1); B W(x,1); B R(x): the read is unordered with A's write but
    # reads 1 either way: reported, undecided.
    store = "\tglobal_store_b32 v1, v4, s[4:5]\n\ts_wait_storecnt 0\n"
    read = "\tglobal_load_b32 v3, v1, s[4:5]\n\ts_wait_loadcnt 0\n"
    r, _ = run(kernel(wgs(store, store + read)), BASE)
    assert any("same value" in f.message for f in r.findings if f.kind == "global_race_unverified")
    # B writes a different value later: A's write is still there to race.
    other = "\tglobal_store_b32 v1, v2, s[4:5]\n"
    with pytest.raises(EmuError, match="write after write"):
        run(kernel(wgs(store, store + other)), BASE)


# H4: the split barrier completes when every wave signalled.


def test_a_wave_may_pass_its_wait_before_the_other_reaches_its_own():
    a = "\ts_barrier_signal -1\n\ts_barrier_wait 65535\n" + (
        "\tglobal_atomic_add_u32 v1, v4, s[4:5] offset:8 scope:SCOPE_DEV\n"
    )
    b = (
        "\ts_barrier_signal -1\n.Lpoll:\n"
        "\tglobal_atomic_add_u32 v3, v1, v5, s[4:5] offset:8 th:TH_ATOMIC_RETURN scope:SCOPE_DEV\n"
        "\ts_wait_loadcnt 0\n\tv_readfirstlane_b32 s7, v3\n\ts_cmp_eq_u32 s7, 0\n"
        "\ts_cbranch_scc1 .Lpoll\n\ts_barrier_wait 65535\n"
    )
    _, out = run(kernel(waves(a, b)), HB, grid=1, block=64)
    assert out[2] == 1


def test_a_barrier_other_than_the_workgroups_is_refused():
    k = kernel("\ts_barrier_signal -2\n\ts_barrier_wait 65535\n")
    with pytest.raises(EmuLimit, match="only the workgroup barrier"):
        run(k, None, grid=1, block=64)


def test_a_store_retired_only_after_the_signal_is_not_released_by_the_barrier():
    def k(order):
        a = order + "\ts_barrier_wait 65535\n"
        b = (
            "\ts_barrier_signal -1\n\ts_barrier_wait 65535\n\tglobal_load_b32 v3, v1, s[4:5]\n"
            "\ts_wait_loadcnt 0\n"
        )
        return kernel(waves(a, b), workgroup_processor_mode=0)

    data = {**BASE, "plain_accesses": "data"}
    run(
        k("\tglobal_store_b32 v1, v2, s[4:5]\n\ts_wait_storecnt 0\n\ts_barrier_signal -1\n"),
        data,
        1,
        64,
    )
    with pytest.raises(EmuError, match="unordered"):
        run(
            k("\tglobal_store_b32 v1, v2, s[4:5]\n\ts_barrier_signal -1\n\ts_wait_storecnt 0\n"),
            data,
            1,
            64,
        )


# H5: base mode is not definite after a relay through another wave.


def relay(wait="\ts_wait_storecnt 0\n"):
    # Wave 1 of workgroup 0 stores x; a barrier; wave 0 releases f;
    # workgroup 1 acquires f and reads x.
    wg0 = (
        waves(
            BARRIER
            + RELEASE.replace("\tglobal_store_b32 v1, v2, s[4:5]\n\ts_wait_storecnt 0\n", ""),
            "\tglobal_load_b32 v7, v1, s[4:5] offset:12\n\tglobal_store_b32 v1, v2, s[4:5]\n"
            + wait
            + BARRIER,
        )
        .replace(".Lsecond", ".Lw1")
        .replace(".Lend", ".Lw0end")
    )
    wg1 = (
        "\ts_cmp_eq_u32 s6, 0\n\ts_cbranch_scc0 .Lend\n.Lpoll:\n"
        "\tglobal_atomic_add_u32 v3, v1, v5, s[4:5] offset:8 th:TH_ATOMIC_RETURN scope:SCOPE_DEV\n"
        "\ts_wait_loadcnt 0\n\tv_readfirstlane_b32 s7, v3\n\ts_cmp_eq_u32 s7, 0\n"
        "\ts_cbranch_scc1 .Lpoll\n\tglobal_inv scope:SCOPE_DEV\n\tglobal_load_b32 v3, v1, s[4:5]\n"
        "\ts_wait_loadcnt 0\n\tglobal_store_b32 v1, v3, s[4:5] offset:4\n"
    )
    return kernel(wgs(wg0, wg1))


def test_base_mode_does_not_call_a_barrier_relay_definite():
    _, out = run(relay(), BASE, block=64)
    assert out[1] == 9


# Medium: completion is per access, s_wait_idle waits, scalar loads.


def test_a_store_waited_with_an_older_load_still_out_is_released():
    # Wave 1's load of out[3] is still out when its store of x retires.
    _, out = run(relay(), HB, block=64)
    assert out[1] == 9
    _, out = run(relay("\ts_wait_idle\n"), HB, block=64)
    assert out[1] == 9
    with pytest.raises(EmuError, match="no happens-before edge"):
        run(relay(""), HB, block=64)


def test_a_scalar_load_not_waited_at_the_barrier_races_with_a_later_store():
    a = "\ts_load_b32 s7, s[4:5], 0x0\n" + BARRIER + "\ts_wait_kmcnt 0\n"
    b = BARRIER + "\tglobal_store_b32 v1, v2, s[4:5]\n"
    with pytest.raises(EmuError, match="write after read"):
        run(kernel(waves(a, b)), BASE, grid=1, block=64)
    a = "\ts_load_b32 s7, s[4:5], 0x0\n\ts_wait_kmcnt 0\n" + BARRIER
    run(kernel(waves(a, b)), BASE, grid=1, block=64)

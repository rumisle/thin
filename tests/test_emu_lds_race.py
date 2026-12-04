"""The emulator's LDS race check between waves: WAR, RAW and write-write in one epoch."""

from __future__ import annotations

import pytest

# Two waves of 32 lanes; lane l of either wave addresses LDS byte 4 l (v1), v3 = 7,
# v0 the work-item id (0..63), so `v_and_b32 v5, 0x7c, v1` gives both waves the same
# 128 bytes.
HDR = "\tv_lshlrev_b32 v1, 2, v0\n\tv_mov_b32 v3, 7\n"
BARRIER = "\ts_barrier_signal -1\n\ts_barrier_wait -1\n"
SAME = "\tv_and_b32 v5, 0x7c, v1\n"
END = "\ts_wait_dscnt 0\n\ts_endpgm\n"

CASES = {
    # A read of the other wave's slot, a barrier without a ds wait, an overwrite of the
    # own slot: the read is in flight at the barrier.
    "A_war_no_dswait": (
        HDR
        + "\tv_xor_b32 v4, 0x80, v1\n\tds_load_b32 v2, v4\n"
        + BARRIER
        + "\tds_store_b32 v1, v3\n"
        + END,
        "a WAR race",
    ),
    "A_ctrl_with_dswait": (
        HDR
        + "\tv_xor_b32 v4, 0x80, v1\n\tds_load_b32 v2, v4\n\ts_wait_dscnt 0\n"
        + BARRIER
        + "\tds_store_b32 v1, v3\n"
        + END,
        None,
    ),
    # The same, but the overwrite stores the bytes already there (0): the read gets them
    # either way, no race.
    "A2_war_same_value": (
        HDR
        + "\tv_mov_b32 v6, 0\n\tv_xor_b32 v4, 0x80, v1\n\tds_load_b32 v2, v4\n"
        + BARRIER
        + "\tds_store_b32 v1, v6\n"
        + END,
        None,
    ),
    # A write, then the other wave's read of it, no barrier.
    "C_raw_same_epoch": (
        HDR + "\tds_store_b32 v1, v3\n\ts_wait_dscnt 0\n\tv_xor_b32 v4, 0x80, v1\n"
        "\tds_load_b32 v2, v4\n" + END,
        "a WAR race",
    ),
    # Everyone zeroes its slot, a barrier; then wave 0 stores 0 over wave 1's slot and wave
    # 1 reads its slot, no barrier between: the write leaves the bytes as they were, so the
    # read gets them in either order, no race.
    "C2_raw_unchanged": (
        HDR
        + "\tv_mov_b32 v6, 0\n\tds_store_b32 v1, v6\n\ts_wait_dscnt 0\n"
        + BARRIER
        + "\ts_cmp_eq_u32 s10, 0\n\ts_cbranch_scc0 .Lr\n\tv_xor_b32 v4, 0x80, v1\n"
        "\tds_store_b32 v4, v6\n.Lr:\n\tds_load_b32 v2, v1\n" + END,
        None,
    ),
    # The same, but wave 0 stores 7: a race (which side the schedule sees first decides
    # whether it is reported at the read or at the write).
    "C3_raw_changed": (
        HDR
        + "\tv_mov_b32 v6, 0\n\tds_store_b32 v1, v6\n\ts_wait_dscnt 0\n"
        + BARRIER
        + "\ts_cmp_eq_u32 s10, 0\n\ts_cbranch_scc0 .Lr\n\tv_xor_b32 v4, 0x80, v1\n"
        "\tds_store_b32 v4, v3\n.Lr:\n\tds_load_b32 v2, v1\n" + END,
        "race|since the last barrier",
    ),
    # Both waves write the same bytes (their work-item ids: different values), no barrier.
    "B_ww_same_epoch": (HDR + SAME + "\tds_store_b32 v5, v0\n" + END, "a WAW race"),
    # The same, then a barrier and everyone reads the bytes.
    "B2_ww_then_read": (
        HDR
        + SAME
        + "\tds_store_b32 v5, v0\n\ts_wait_dscnt 0\n"
        + BARRIER
        + "\tds_load_b32 v2, v5\n"
        + END,
        "a WAW race",
    ),
    # Different values with a barrier between the waited writes: ordered.
    "B3_ww_barrier_between": (
        HDR + SAME + "\ts_cmp_eq_u32 s10, 0\n\ts_cbranch_scc0 .Lw1\n\tds_store_b32 v5, v0\n"
        "\ts_wait_dscnt 0\n.Lw1:\n" + BARRIER + "\ts_cmp_eq_u32 s10, 1\n\ts_cbranch_scc0 .Lend\n"
        "\tds_store_b32 v5, v0\n.Lend:\n" + END,
        None,
    ),
}

EQUAL = HDR + SAME + "\tds_store_b32 v5, v3\n" + END


def _run(text, strict=False, waves=2):
    from thin.emu import Memory, load_kernel
    from thin.target import targeting

    with targeting("gfx1201"):
        m = Memory()
        machine = load_kernel(text, 8, 0, 256, m).configure(lds_strict_ww=strict)
        return machine.run_wg(0, (0, 0), waves)


def _wave_ids(text):
    # s10 = the wave's index: wave k's v0 starts at 32 k.
    return text.replace(HDR, HDR + "\tv_readfirstlane_b32 s10, v0\n\ts_lshr_b32 s10, s10, 5\n")


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("strict", [False, True])
def test_lds_races_between_two_waves(name, strict):
    from thin.emu import EmuError

    text, want = CASES[name]
    if strict and name == "A2_war_same_value":
        want = "a WAR race"  # strict write checking: equal-value writes race too
    if strict and name == "C2_raw_unchanged":
        want = "race|since the last barrier"
    text = _wave_ids(text)
    if want is None:
        assert all(w.done for w in _run(text, strict))
    else:
        with pytest.raises(EmuError, match=want):
            _run(text, strict)


def test_a_write_write_race_names_both_writes_and_the_values():
    from thin.emu import EmuError

    with pytest.raises(EmuError) as e:
        _run(CASES["B_ww_same_epoch"][0])
    msg = str(e.value)
    assert "wave 1 ds_store_b32 v5, v0: writes LDS byte 0 (0x20 over 0x00)" in msg
    assert "wave 0's `ds_store_b32 v5, v0` wrote" in msg


def test_equal_value_writes_pass_unless_strict():
    from thin.emu import EmuError

    assert all(w.done for w in _run(EQUAL))
    with pytest.raises(EmuError, match=r"\(0x07 over 0x07\).*a WAW race"):
        _run(EQUAL, strict=True)


def test_one_wave_rewriting_its_own_bytes_is_no_race():
    text = HDR + "\tds_store_b32 v1, v3\n\tds_store_b32 v1, v0\n" + END
    assert all(w.done for w in _run(text, strict=True, waves=1))


def test_a_cluster_takes_the_strict_option():
    from thin.emu import Cluster, EmuError, Memory
    from thin.target import targeting

    with targeting("gfx1201"):
        for strict in (False, True):
            m = Memory()
            k = m.alloc("k", 16, tagged=False)
            c = Cluster(EQUAL, {"wgsize": 64, "vgpr": 8, "lds": 256}, m, [k], lds_strict_ww=strict)
            if strict:
                with pytest.raises(EmuError, match="a WAW race"):
                    c.run()
            else:
                c.run()

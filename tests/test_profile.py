"""thin.profile without a GPU: PM4 and AQL encodings, the counter plan, the guards, the
thread-trace decoder on a recorded trace (and its waves against the emulator's), the DRM queries.

The recorded profile (tests/data/profile/vadd_gfx1201.thinprof) is examples/vadd.py's
vadd_b256 over 2^15 elements, profiled on a gfx1201 with ``trace=True``.
"""

from __future__ import annotations

import ctypes
import errno
import pickle
import struct
from pathlib import Path

import numpy as np
import pytest

from tests import profile_emu
from thin.profile import DEFAULT, Trace, gfx12, guard, sqtt, sums
from thin.profile.pm4 import Stream
from thin.runtime.errors import LaunchError

RECORDED = Path(__file__).parent / "data/profile/vadd_gfx1201.pkl"
TOPO = gfx12.Topology(4, 2, 4, tuple(range(32)))


def recorded() -> tuple[dict, Trace]:
    """The recorded launch (kernel, grid, block, counters) and its trace."""
    with open(RECORDED, "rb") as f:
        d = pickle.load(f)
    return d, Trace(d["arch"], d["symbol"], d["code_object"], d["engines"])


def words(s: Stream) -> list[str]:
    return [f"{w:08x}" for w in s.dw]


# --- PM4 and AQL ----------------------------------------------------------------------------


def test_register_writes_pick_their_packet_by_address():
    s = Stream(gfx12.tables)
    s.set(
        "GRBM_GFX_INDEX", se_broadcast_writes=1, sa_broadcast_writes=1, instance_broadcast_writes=1
    )
    s.set("COMPUTE_PERFCOUNT_ENABLE", perfcount_enable=1)
    s.copy("SQ_PERFCOUNTER0_LO", 0x1_2345_6780, confirm=True)
    s.event("CS_PARTIAL_FLUSH", 4)
    assert words(s) == [
        "c0017900", "00000200", "e0000000",  # SET_UCONFIG_REG GRBM_GFX_INDEX (0xc200)
        "c0017600", "0000020b", "00000001",  # SET_SH_REG COMPUTE_PERFCOUNT_ENABLE (0x2e0b)
        "c0044000", "00100204", "0000d1c0", "00000000", "23456780", "00000001",  # COPY_DATA
        "c0004600", "00000407",  # EVENT_WRITE CS_PARTIAL_FLUSH, index 4
    ]  # fmt: skip


def test_a_field_wider_than_its_mask_is_refused():
    s = Stream(gfx12.tables)
    with pytest.raises(ValueError, match="perf_sel = 0x200: wider than its mask 0x1ff"):
        s.set("SQ_PERFCOUNTER0_SELECT", perf_sel=0x200)
    with pytest.raises(KeyError):
        s.set("SQ_PERFCOUNTER0_SELECT", no_such_field=1)


def test_the_counter_sequence_selects_starts_stops_and_copies_each_instance():
    before, after = Stream(gfx12.tables), Stream(gfx12.tables)
    samples = gfx12.plan(["SQ_INSTS_VALU", "GL2C_HIT"], TOPO)
    gfx12.pmc_start(before, samples)
    gfx12.pmc_stop(after, samples, 0x1000)
    w = words(before)
    assert w[3:6] == ["c0017900", "00001808", "00000000"]  # CP_PERFMON_CNTL_1: reset
    assert ["c0017900", "000019c0", f"{50:08x}"] == w[w.index("000019c0") - 1 :][:3]  # SQ select
    assert w[-3:] == ["c0017900", "00001808", "00000001"]  # start
    copies = [i for i, x in enumerate(after.dw) if x == 0xC0044000]
    assert len(copies) == 32 + 2 * 32  # SQ: one dword per WGP; GL2C: LO and HI per channel
    assert after.dw[copies[0] + 4] == 0x1000 and after.dw[copies[-1] + 4] == 0x1000 + 8 * 63 + 4


def test_the_aql_packets():
    from thin.runtime.hsa import dispatch_packet, pm4_packet

    body, first = pm4_packet(0x7F00_1234_5000, 33)
    dw = struct.unpack("<16I", body)
    assert first == dw[0] == 0x11500  # vendor packet, barrier, system fences; AMD_AQL_FORMAT_PM4_IB
    assert dw[1:6] == (0xC0023F00, 0x12345000, 0x7F00, 33 | 1 << 23, 10)
    assert dw[6:] == (0,) * 10
    with pytest.raises(LaunchError, match="a PM4 buffer of 33 dwords at 0x2"):
        pm4_packet(2, 33)
    kernel = {"private": 16, "group": 1024, "object": 0x1234_5678_9ABC}
    body, first = dispatch_packet(kernel, (4, 2, 1), (256, 1), 0xABC0)
    dw = struct.unpack("<16I", body)
    assert first == dw[0] == 0x31502  # dispatch, 3 dimensions
    assert dw[1:8] == (256 | 1 << 16, 1, 1024, 2, 1, 16, 1024)
    assert dw[8:12] == (0x56789ABC, 0x1234, 0xABC0, 0)


# --- The plan --------------------------------------------------------------------------------


def test_the_plan_lays_out_instances_and_refuses_a_full_block():
    samples = gfx12.plan(DEFAULT, TOPO)
    assert [len(s.instances) for s in samples] == [32] * 8 + [32, 32, 1, 1]
    assert samples[1].instances[5] == (0, 1, 4)  # SE0, SA1, WGP1 (instance wgp << 2)
    assert [s.slot for s in samples][-3:] == [8 * 32 + 32, 8 * 32 + 64, 8 * 32 + 65]
    harvested = gfx12.Topology(4, 2, 4, (0, 1, 3))
    assert gfx12.plan(["GL2C_HIT"], harvested)[0].instances == (
        (None, None, 0),
        (None, None, 1),
        (None, None, 3),
    )
    with pytest.raises(ValueError, match=r"9 SQ counters .*: SQ counts 8 at once on gfx12"):
        gfx12.plan([*DEFAULT[:8], "SQ_BUSY_CYCLES"], TOPO)
    with pytest.raises(ValueError, match="no counter 'SQ_VALU' on gfx12"):
        gfx12.plan(["SQ_VALU"], TOPO)
    with pytest.raises(ValueError, match="counter GL2C_HIT named twice"):
        gfx12.plan(["GL2C_HIT", "GL2C_HIT"], TOPO)


def test_sums_add_each_counters_instances():
    samples = gfx12.plan(["GRBM_COUNT", "GL2C_MISS"], TOPO)
    raw = struct.pack("<33Q", 7, *range(32))
    assert sums(samples, raw) == {"GRBM_COUNT": 7, "GL2C_MISS": 496}


def test_a_profile_of_nothing_or_cooperative_is_refused_before_the_gpu():
    b = _vadd(64)
    with pytest.raises(LaunchError, match="vadd_b256: profile of no counter and no trace"):
        b.profile(counters=[])
    b.co_resident = True
    with pytest.raises(LaunchError, match="vadd_b256: profile dispatches no cooperative launch"):
        b.profile()


def test_profile_refuses_other_arches():
    from thin.profile import _arch, counter_names
    from thin.target import target

    assert (target("gfx1201").profile, target("gfx942").profile, target("gfx950").profile) == (
        "gfx12",
        None,
        None,
    )
    with pytest.raises(
        LaunchError, match=r"profile: not supported on gfx942 \(profiled: gfx1201\)"
    ):
        _arch("gfx942")
    assert "SQ_INSTS_VALU" in counter_names("gfx1201")


# --- The emulator's prediction ---------------------------------------------------------------


def test_the_guards_refuse_counters_that_did_not_count():
    guard({"GL2C_HIT": 0}, 32)  # no SQ_WAVES read: nothing to check
    guard({"SQ_WAVES": 32, "SQ_INSTS_VALU": 128, "SQ_INSTS_LDS": 0}, 32)
    guard({"SQ_WAVES": 32}, 32)
    with pytest.raises(LaunchError, match="SQ_WAVES 31, the launch has 32 waves"):
        guard({"SQ_WAVES": 31, "SQ_INSTS_VALU": 128}, 32)
    with pytest.raises(
        LaunchError, match="every SQ_INSTS_\\* counter read zero: the SQ counters are gated"
    ):
        guard({"SQ_WAVES": 32, "SQ_INSTS_VALU": 0, "SQ_INSTS_SALU": 0, "GL2C_HIT": 9}, 32)


def _vadd(n):
    from examples.vadd import build_vadd
    from thin import compile

    k = compile(build_vadd, BLOCK=256)
    x, y = np.arange(n, dtype=np.float32), np.full(n, 0.5, np.float32)
    return k(x=x, y=y, z=np.zeros(n, np.float32), n=n)


def test_the_emulators_counts_by_class():
    """The test utility the hardware tests compare with (tests/profile_emu.py)."""
    b = _vadd(1000)
    emu = profile_emu.emulate(b, sequences=True)
    want, unchecked = profile_emu.predicted(emu)
    waves = 4 * 8
    assert unchecked == {}
    assert want == {
        "SQ_WAVES": waves,
        "SQ_INSTS_VALU": 4 * waves,
        "SQ_INSTS_SALU": 3 * waves,
        "SQ_INSTS_SMEM": 3 * waves,
        "SQ_INSTS_LDS": 0,
        "SQ_INSTS_TEX_LOAD": 2 * waves,
        "SQ_INSTS_TEX_STORE": waves,
        "SQ_INSTS_FLAT": 0,
    }
    assert [(len(s), n) for s, n, _ in emu["sequences"]] == [(16, waves)]
    assert not b.args["z"].any(), "the emulator ran on copies"
    with pytest.raises(AssertionError, match="SQ_INSTS_VALU: hardware 129, emulator 128"):
        profile_emu.compare_counters({"SQ_INSTS_VALU": 129, "SQ_WAVES": waves}, emu)
    assert [profile_emu.classify(m) for m in ("s_barrier_signal", "s_barrier_wait", "s_nop")] == [
        "none",
        "none",
        None,
    ]
    atomic = {"pcs": [2, 2], "texts": ["global_atomic_add_u32 v0, v1, s[0:1]", "s_endpgm"]}
    want, unchecked = profile_emu.predicted(atomic)
    assert "SQ_INSTS_TEX_STORE" in unchecked and "SQ_INSTS_TEX_STORE" not in want


# --- The recorded trace ----------------------------------------------------------------------


def test_the_decoder_table_picks_the_most_specific_encoding():
    names = {
        b: sqtt.TABLE_RDNA4[b].name for b in (0x00, 0x01, 0x11, 0x08, 0x02, 0x03, 0x0C, 0x61, 0xE1)
    }
    assert names == {
        0x00: "NOP",
        0x01: "TS_DELTA_OR_MARK",
        0x11: "LAYOUT_HEADER",
        0x08: "TS_DELTA_SHORT",
        0x02: "INST",
        0x03: "VALUINST",
        0x0C: "WAVESTART",
        0x61: "EVENT",
        0xE1: "EVENT_BIG",
    }
    with pytest.raises(ValueError, match="a thread trace of layout 3: only RDNA 4's"):
        sqtt.decode((0x11 | 3 << 7).to_bytes(8, "little"))


def test_a_recorded_trace_lists_a_wave():
    d, t = recorded()
    assert (d["kernel"], d["grid"], d["block"]) == ("vadd_b256", [128, 1, 1], [256, 1])
    waves = t.waves
    assert len(waves) == 32 and {len(w.issued) for w in waves} == {16}
    assert all(profile_emu.complete(t, se) for se in range(4))
    lines = t.listing(0).splitlines()
    assert lines[0].startswith("wave 0: SE0 SIMD0 slot 0, 16 traced instructions, ")
    assert lines[0].endswith(" clocks")
    assert lines[1].split() == ["clock", "stall", "pc", "instruction"]
    assert lines[2].split() == ["0", "0", "0x1500", "s_mov_b32", "s2,", "ttmp9"]
    assert lines[-1].split()[2:] == ["0x1564", "s_endpgm"]
    with pytest.raises(LaunchError, match="wave 32 of 32 traced waves"):
        t.listing(32)
    again = pickle.loads(pickle.dumps(t))
    assert again.listing(3) == t.listing(3)
    data, status, _ = t.engines[0]
    lossy = Trace(t.arch, t.symbol, t.code_object, [(data, status, 3), *t.engines[1:]])
    assert lossy.listing(0).splitlines()[0].endswith("clocks (SE0's trace lost data: 3 dropped)")


def test_the_recorded_waves_are_the_emulators():
    d, t = recorded()
    b = _vadd(1 << 15)
    if bytes(b.kernel.co) != t.code_object:
        pytest.skip("the recorded code object is not today's vadd_b256: record the trace again")
    emu = profile_emu.emulate(b, sequences=True)
    assert profile_emu.predicted(emu)[0] == {
        n: d["counters"][n] for n in profile_emu.predicted(emu)[0]
    }
    assert profile_emu.compare_trace(t, emu, gfx12.UNTRACED) == 32
    wrong = dict(emu, sequences=[(s[:-2] + s[-1:], n, f) for s, n, f in emu["sequences"]])
    with pytest.raises(AssertionError, match="after 14 in common, the hardware's next is 's_mov"):
        profile_emu.compare_trace(t, wrong, gfx12.UNTRACED)


# --- The power state -------------------------------------------------------------------------


def test_a_held_stable_power_state_is_a_clear_refusal(monkeypatch):
    from thin.profile import drm

    calls = []

    def ioctl(fd, request, buf):
        op = struct.unpack_from("<I", buf)[0]
        calls.append(op)
        if op == drm.OP_SET:
            raise OSError(errno.EBUSY, "busy")
        struct.pack_into("<I", buf, 0, 7)

    monkeypatch.setattr(drm.os, "open", lambda *a: 99)
    monkeypatch.setattr(drm.os, "close", lambda fd: calls.append("close"))
    monkeypatch.setattr(drm.fcntl, "ioctl", ioctl)
    with (
        pytest.raises(LaunchError, match=r"held by another process .*EBUSY"),
        drm.StablePstate("/dev/x"),
    ):
        pass
    assert calls == [drm.OP_ALLOC, drm.OP_SET, drm.OP_FREE, "close"]


def test_the_l2_channels_are_the_devices_less_the_harvested(monkeypatch):
    from thin.profile import drm

    def ioctl(fd, request, buf):
        address = struct.unpack_from("<Q", buf)[0]
        ctypes.memmove(address + drm.NUM_TCC_BLOCKS, struct.pack("<I", 4), 4)
        ctypes.memmove(address + drm.TCC_DISABLED_MASK, struct.pack("<Q", 0b0100), 8)

    monkeypatch.setattr(drm.os, "open", lambda *a: 99)
    monkeypatch.setattr(drm.os, "close", lambda fd: None)
    monkeypatch.setattr(drm.fcntl, "ioctl", ioctl)
    assert drm.l2_channels("/dev/x") == [0, 1, 3]

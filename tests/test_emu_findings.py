"""Structured findings: one minimal gfx1201 kernel per category.

Each error carries ``.finding`` (kind, site, detail, message); the message is
the exception's text, unchanged. Non-fatal findings are ``Run.findings``.
"""

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from thin.emu import Deadlock, EmuError, EmuLimit, Finding, RegisterInFlight
from thin.emu.codeobject import CodeObject

LOAD = "\ts_load_b64 s[4:5], s[0:1], 0x0\n\ts_wait_kmcnt 0x0\n"


def launch(body, *, grid=1, block=32, args=None, desc=None, **kw):
    co = CodeObject.read(build("k", LOAD + body + "\n\ts_endpgm", **(desc or {})))
    out = np.zeros(64, np.uint32) if args is None else args
    return co.kernel("k").launch(grid=grid, block=block, args=[out], **kw)


def finding_of(cls, body, **kw) -> Finding:
    with pytest.raises(cls) as e:
        launch(body, **kw)
    f = e.value.finding
    assert isinstance(f, Finding)
    assert f.message == str(e.value)
    return f


def test_an_unmapped_store_is_out_of_bounds_with_its_address_and_site():
    f = finding_of(
        EmuError,
        "\ts_mov_b64 s[6:7], 0x10\n\tv_mov_b32 v1, 0\n\tglobal_store_b32 v1, v1, s[6:7]",
    )
    assert f.kind == "out_of_bounds"
    assert f.detail.address == 0x10
    assert f.site.text == "global_store_b32 v1, v1, s[6:7]"
    assert (f.site.index, f.site.wave, f.site.workgroup) == (4, 0, (0, 0, 0))
    # The kernel starts at a 256-byte boundary; the store is 20 bytes in.
    assert f.site.offset % 256 == 20


def test_a_store_past_a_buffer_is_out_of_bounds_with_the_buffer():
    f = finding_of(
        EmuError,
        "\tv_mov_b32 v1, 12\n\tglobal_store_b64 v1, v[1:2], s[4:5]",
        args=np.zeros(4, np.uint32),
    )
    assert f.kind == "out_of_bounds"
    assert (f.detail.offset, f.detail.bytes) == (12, 8)
    assert f.detail.buffer is not None


def test_two_waves_writing_one_lds_byte_are_an_lds_race():
    f = finding_of(
        EmuError,
        "\ts_mov_b32 exec_lo, 1\n\tv_mov_b32 v1, 0\n\tds_store_b32 v1, v0",
        block=64,
        desc={"group_segment_fixed_size": 64},
    )
    assert f.kind == "lds_race"
    assert (f.detail.buffer, f.detail.offset) == ("LDS", 0)


def test_a_register_read_before_its_load_lands_is_a_missing_wait():
    f = finding_of(
        RegisterInFlight,
        "\tv_mov_b32 v1, 0\n\tglobal_load_b32 v2, v1, s[4:5]\n\tv_add_nc_u32 v3, v2, v2",
    )
    assert f.kind == "missing_wait"


def test_a_descriptor_no_instruction_wrote_is_an_uninitialized_read():
    f = finding_of(EmuError, "\tbuffer_load_b32 v1, off, s[12:15], null")
    assert f.kind == "uninitialized_read"


def test_an_unmodelled_instruction_is_unsupported():
    f = finding_of(EmuLimit, "\tv_rcp_f64_e32 v[2:3], v[4:5]")
    assert f.kind == "unsupported"
    assert f.site.text == "v_rcp_f64_e32 v[2:3], v[4:5]"


def test_a_scratch_access_without_a_private_segment_is_a_fault():
    f = finding_of(EmuError, "\tv_mov_b32 v1, 0\n\tscratch_store_b32 off, v1, off")
    assert f.kind == "fault"


def test_a_block_past_the_hardware_is_a_launch_finding():
    f = finding_of(EmuError, "", block=2048)
    assert f.kind == "launch"
    assert f.site is None


def test_the_instruction_cap_is_a_limit():
    # A loop that stores (progress) forever.
    body = "\tv_mov_b32 v1, 0\n.Lloop:\n\tglobal_store_b32 v1, v1, s[4:5]\n\ts_branch .Lloop"
    f = finding_of(Deadlock, body, max_ins=200)
    assert f.kind == "limit"


def test_a_wave_waiting_on_a_flag_no_one_sets_is_a_deadlock_or_limit():
    # The flag never changes: no progress.
    body = (
        "\tv_mov_b32 v1, 0\n.Lpoll:\n\tglobal_load_b32 v2, v1, s[4:5] scope:SCOPE_DEV\n"
        "\ts_wait_loadcnt 0x0\n\tv_cmp_eq_u32_e32 vcc_lo, 0, v2\n\ts_cbranch_vccnz .Lpoll"
    )
    f = finding_of(Deadlock, body, stall_rounds=20)
    assert f.kind in ("deadlock", "limit")


# Workgroup 0 stores the data, then the flag, without waiting between;
# workgroup 1 reads the flag, then the data: the data may still be in
# flight, and the flight model serves the stale bytes.
STALE = """\
\tv_mov_b32 v1, 0
\ts_cmp_eq_u32 ttmp9, 0
\ts_cbranch_scc0 .Lreader
\tv_mov_b32 v2, 7
\tglobal_store_b32 v1, v2, s[4:5] offset:4
\tv_mov_b32 v2, 1
\tglobal_store_b32 v1, v2, s[4:5] scope:SCOPE_DEV
\ts_branch .Lend
.Lreader:
\tglobal_load_b32 v2, v1, s[4:5] scope:SCOPE_DEV
\ts_wait_loadcnt 0x0
\tv_cmp_eq_u32_e32 vcc_lo, 0, v2
\ts_cbranch_vccnz .Lreader
\tglobal_load_b32 v3, v1, s[4:5] offset:4
\ts_wait_loadcnt 0x0
\tglobal_store_b32 v1, v3, s[4:5] offset:8
.Lend:"""


def test_a_stale_read_served_is_a_non_fatal_finding():
    out = np.zeros(4, np.uint32)
    run = launch(STALE, grid=2, args=out)
    kinds = [f.kind for f in run.findings]
    assert "global_race_unverified" in kinds
    f = run.findings[kinds.index("global_race_unverified")]
    assert f.site.workgroup == (1, 0, 0)
    assert f.detail.offset == 4 and f.detail.other is not None


def test_the_static_hazard_check_finds_a_missing_s_wait_alu():
    body = (
        LOAD + "\tv_add_nc_u32 v5, s2, v5\n\ts_mov_b32 s2, 7\n\tv_add_nc_u32 v6, s2, v6\n\ts_endpgm"
    )
    (f,) = CodeObject.read(build("k", body)).kernel("k").hazards()
    assert f.kind == "hazard" and "depctr_sa_sdst(0)" in f.message
    assert f.site.text == "v_add_nc_u32 v6, s2, v6"
    fixed = body.replace(
        "\ts_mov_b32 s2, 7\n", "\ts_mov_b32 s2, 7\n\ts_wait_alu depctr_sa_sdst(0)\n"
    )
    assert CodeObject.read(build("k", fixed)).kernel("k").hazards() == []


def _branchy(skip_write: int) -> str:
    # A VALU reads pair s[2:3]; an SALU writes s2 on one side of a branch;
    # a VALU reads s2 after the join. s3 == skip_write takes the branch.
    return (
        "\ts_mov_b32 s2, 1\n\ts_mov_b32 s3, 0\n\tv_mov_b32 v5, 0\n\tv_mov_b32 v6, 0\n"
        "\ts_wait_alu 0\n\tv_add_nc_u32 v5, s2, v5\n"
        f"\ts_cmp_eq_u32 s3, {skip_write}\n\ts_cbranch_scc1 .Lskip\n\ts_mov_b32 s2, 7\n"
        ".Lskip:\n\tv_add_nc_u32 v6, s2, v6"
    )


def test_the_dynamic_hazard_check_reports_only_hazards_on_executed_paths():
    for skip, want in ((1, 1), (0, 0)):
        co = CodeObject.read(build("k", LOAD + _branchy(skip) + "\n\ts_endpgm"))
        # The static check flags the read either way: one path has the write.
        (s,) = co.kernel("k").hazards()
        run = co.kernel("k").launch(block=32, args=[np.zeros(64, np.uint32)])
        hz = [f for f in run.findings if f.kind == "hazard"]
        assert len(hz) == want, (skip, hz)
        assert run.reports["hazards_checked"] == 1
        if want:
            (f,) = hz
            assert "depctr_sa_sdst(0)" in f.message and "as executed" in f.message
            assert f.site.text == "v_add_nc_u32 v6, s2, v6"
            assert f.site.offset == s.site.offset
            assert co.kernel("k").texts()[f.site.index].endswith("v6, s2, v6")


def test_the_dynamic_hazard_check_can_be_off_or_checked_everywhere():
    co = CodeObject.read(build("k", LOAD + _branchy(1) + "\n\ts_endpgm"))
    off = co.kernel("k").launch(block=32, args=[np.zeros(64, np.uint32)], checks={"hazards": "off"})
    assert not [f for f in off.findings if f.kind == "hazard"]
    assert off.reports["hazards_checked"] == 0
    every = co.kernel("k").launch(
        block=32, args=[np.zeros(64, np.uint32)], checks={"hazards": "dynamic"}
    )
    assert len([f for f in every.findings if f.kind == "hazard"]) == 1
    with pytest.raises(ValueError, match="hazards"):
        co.kernel("k").launch(block=32, args=[np.zeros(64, np.uint32)], checks={"hazards": "x"})


def test_code_the_static_check_passes_records_no_windows():
    co = CodeObject.read(build("k", LOAD + "\tv_mov_b32 v1, 1\n\ts_endpgm"))
    run = co.kernel("k").launch(block=32, args=[np.zeros(64, np.uint32)])
    assert run.reports["hazards_checked"] == 0
    assert not [f for f in run.findings if f.kind == "hazard"]


def _mfma_read(gap: int) -> bytes:
    """gfx942: a 4-pass MFMA (D = 16.0 from 1.0 inputs over 7s), its last D
    register read `gap` + 1 wait states later into out[lane], and again
    after enough into out[64 + lane]."""
    from tests.test_emu_codeobject import CDNA

    body = (
        "\ts_load_dwordx2 s[4:5], s[0:1], 0x0\n\ts_waitcnt lgkmcnt(0)\n"
        "\tv_lshlrev_b32_e32 v1, 2, v0\n"
        "\tv_mov_b32_e32 v2, 0x3c003c00\n\tv_mov_b32_e32 v3, 0x3c003c00\n"
        + "".join(f"\tv_mov_b32_e32 v{r}, 7\n" for r in range(10, 14))
        + "\ts_nop 1\n\tv_mfma_f32_16x16x16_f16 v[10:13], v[2:3], v[2:3], 0\n"
        f"\ts_nop {gap}\n\tv_mov_b32_e32 v20, v13\n\ts_nop 7\n\tv_mov_b32_e32 v21, v13\n"
        "\tglobal_store_dword v1, v20, s[4:5]\n"
        "\tglobal_store_dword v1, v21, s[4:5] offset:256\n\ts_endpgm"
    )
    return build("k", body, target="gfx942", **CDNA)


def test_a_read_inside_the_measured_hardware_bound_gets_the_old_value():
    """gfx942 measured: the 4-pass MFMA's last result register needs 7 wait
    states before a VALU read; with 2 the read is a fatal hazard_hw finding;
    continuing it reads the value from before the write (assume) or POISON
    (continue), and the register holds the result again after it."""
    k = CodeObject.read(_mfma_read(1)).kernel("k")
    (s,) = k.hazards()
    assert s.kind == "hazard" and s.detail.hw == "inside"
    assert "hardware needs 7" in s.message
    with pytest.raises(EmuError, match="hardware needs 7") as e:
        k.launch(block=64, args=[np.zeros(128, np.uint32)])
    assert e.value.finding.kind == "hazard_hw"
    for mode, stale in (("assume", 7), ("continue", 0x7FC17FC1)):
        out = np.zeros(128, np.uint32)
        run = k.launch(block=64, args=[out], checks={"fatal": mode})
        assert [f.kind for f in run.continued] == ["hazard_hw"]
        assert (out[:64] == stale).all() and (out[64:] == 0x41800000).all(), mode
    out = np.zeros(128, np.uint32)
    k.launch(block=64, args=[out], checks={"hazards_hw": "off"})
    assert (out == 0x41800000).all()


def test_a_read_the_hardware_bound_covers_is_only_the_rules_warning():
    """6 wait states fall short of both the rule's 7 and the hardware's 7
    (inside); 7 meet both (no finding). A static finding whose every measured
    bound is met (an SGPR / VCC constant read: the hardware needs 0) says
    `outside`, and the run is clean."""
    k = CodeObject.read(_mfma_read(5)).kernel("k")
    assert [f.detail.hw for f in k.hazards()] == ["inside"]
    assert CodeObject.read(_mfma_read(6)).kernel("k").hazards() == []
    from tests.test_emu_codeobject import CDNA

    body = (
        "\ts_load_dwordx2 s[4:5], s[0:1], 0x0\n\ts_waitcnt lgkmcnt(0)\n"
        "\tv_lshlrev_b32_e32 v1, 2, v0\n\tv_mov_b32_e32 v21, 1\n"
        "\tv_cmp_eq_u32_e32 vcc, 0, v0\n\tv_cndmask_b32_e32 v20, 0, v21, vcc\n"
        "\tglobal_store_dword v1, v20, s[4:5]\n\ts_endpgm"
    )
    k = CodeObject.read(build("k", body, target="gfx942", **CDNA)).kernel("k")
    (s,) = k.hazards()
    assert s.detail.hw == "outside" and "outside the hardware's measured bound" in s.message
    out = np.zeros(64, np.uint32)
    run = k.launch(block=64, args=[out])
    assert not run.continued and out[0] == 1 and (out[1:] == 0).all()

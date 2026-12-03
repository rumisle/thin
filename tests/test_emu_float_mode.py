"""Float mode on the emulator against the GPU: MODE[7:0] (round and
denormal modes) set by s_setreg, then float ops on 32 lanes whose inputs
and results were measured on a gfx1201 GPU (tests/data/emu/float_mode_gfx1201.json:
lanes where the mode changes a result first)."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_emu_codeobject import build
from thin.emu import EmuLimit
from thin.emu.codeobject import CodeObject

DATA = json.loads((Path(__file__).parent / "data/emu/float_mode_gfx1201.json").read_text())
ARGS = (
    (0, 8, "global_buffer"),
    (8, 8, "global_buffer"),
    (16, 8, "global_buffer"),
    (24, 4, "by_value"),
)


def _slots():
    out = []
    for name, n, _ in DATA["ops"]:
        out += [name] if n == 1 else [f"{name}.lo", f"{name}.hi"]
    return [*out, "ds_add_f32"]


SLOTS = _slots()


def _body():
    p = [
        "\ts_load_b256 s[4:11], s[0:1], 0x0",
        "\ts_wait_kmcnt 0",
        "\ts_setreg_b32 hwreg(HW_REG_WAVE_MODE, 0, 8), s10",
        "\tv_lshlrev_b32 v1, 2, v0",
        "\tv_lshlrev_b32 v2, 3, v0",
        "\tglobal_load_b32 v10, v1, s[4:5]",
        "\tglobal_load_b32 v11, v1, s[4:5] offset:128",
        "\tglobal_load_b32 v12, v1, s[4:5] offset:256",
        "\tglobal_load_b64 v[14:15], v2, s[6:7]",
        "\tglobal_load_b64 v[16:17], v2, s[6:7] offset:256",
        "\tglobal_load_b64 v[18:19], v2, s[6:7] offset:512",
        "\ts_wait_loadcnt 0",
    ]
    slot = 0
    for _, n, lines in DATA["ops"]:
        d = "v20" if n == 1 else "v[20:21]"
        p += ["\t" + line.format(d=d) for line in lines]
        p += [
            f"\tglobal_store_b32 v1, v{20 + k}, s[8:9] offset:{(slot + k) * 128}" for k in range(n)
        ]
        slot += n
    p += [
        "\tds_store_b32 v1, v10",
        "\ts_wait_dscnt 0",
        "\tds_add_f32 v1, v11",
        "\ts_wait_dscnt 0",
        "\tds_load_b32 v24, v1",
        "\ts_wait_dscnt 0",
        f"\tglobal_store_b32 v1, v24, s[8:9] offset:{slot * 128}",
        "\ts_endpgm",
    ]
    return "\n".join(p)


@pytest.fixture(scope="module")
def probe():
    return CodeObject.read(
        build("probe", _body(), args=ARGS, kernarg_size=28, group_segment_fixed_size=128)
    ).kernel("probe")


def _run(probe, case):
    in32 = np.array(case["x"] + case["y"] + case["z"], np.uint32)
    in64 = np.array(case["x64"] + case["y64"] + case["z64"], np.uint64)
    out = np.zeros(len(SLOTS) * 32, np.uint32)
    probe.launch(block=32, args=[in32, in64, out, np.uint32(case["mode"])])
    return out.reshape(len(SLOTS), 32)


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: f"mode_{c['mode']:02x}")
def test_float_ops_under_each_mode_give_the_gpus_results(probe, case):
    got = _run(probe, case)
    bad = [
        (slot, lane, hex(want[lane]), hex(int(got[SLOTS.index(slot), lane])))
        for slot, want in case["out"].items()
        for lane in range(32)
        if int(got[SLOTS.index(slot), lane]) != want[lane]
    ]
    assert not bad, bad[:8]


def test_a_float_op_whose_mode_effect_is_not_modelled_is_refused():
    body = (
        "\ts_mov_b32 s2, 0\n\ts_setreg_b32 hwreg(HW_REG_WAVE_MODE, 0, 8), s2\n"
        "\tv_mov_b32 v1, 1.0\n\tv_minmax_num_f32 v2, v1, v1, v1\n\ts_endpgm"
    )
    k = CodeObject.read(build("k", body)).kernel("k")
    with pytest.raises(EmuLimit, match="under MODE 0x0"):
        k.launch(block=32, args=[np.zeros(4, np.uint32)])
    # Under the default mode the same op runs.
    fine = body.replace("s_mov_b32 s2, 0", "s_mov_b32 s2, 0xf0")
    CodeObject.read(build("k", fine)).kernel("k").launch(block=32, args=[np.zeros(4, np.uint32)])


def test_s_round_mode_and_s_denorm_mode_set_mode():
    # 0x7F7FFFFF + 0x73800000 (2^104): toward +inf the sum overflows to +inf;
    # 0x00000001 + 0: a denormal, flushed to +0 under s_denorm_mode 0.
    body = (
        "\ts_load_b64 s[4:5], s[0:1], 0x0\n\ts_wait_kmcnt 0\n"
        "\tv_mov_b32 v1, 0x7f7fffff\n\tv_mov_b32 v2, 0x73800000\n\tv_mov_b32 v3, 1\n"
        "\ts_round_mode 0x1\n\tv_add_f32 v4, v1, v2\n"
        "\ts_round_mode 0x0\n\ts_denorm_mode 0x0\n\tv_add_f32 v5, v3, 0\n"
        "\tv_mov_b32 v0, 0\n\tglobal_store_b64 v0, v[4:5], s[4:5]\n\ts_endpgm"
    )
    out = np.zeros(2, np.uint32)
    CodeObject.read(build("k", body)).kernel("k").launch(block=32, args=[out])
    assert [hex(v) for v in out] == ["0x7f800000", "0x0"]

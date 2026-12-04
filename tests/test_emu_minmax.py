"""The f32 min / max family on CDNA follows the IEEE-mode pseudocode.

CDNA4 ISA guide 12.7 V_MAX_F32 / V_MIN_F32 with WAVE_MODE.IEEE (every compute
kernel's mode; the loader refuses IEEE mode off): a signaling NaN gives itself
quieted, S0's first; a quiet NaN gives the other operand; +0 is above -0.
12.11 builds V_MAX3_F32 / V_MIN3_F32 from them, and V_MED3_F32 takes min3 when
any source is a NaN and otherwise compares max3 with the sources by value.
gfx1201's `*_num_*` ops are maximumNumber / minimumNumber instead (a NaN,
signaling or not, gives the other operand; med3 compares bits).
"""

from __future__ import annotations

import pytest

SNAN, QSNAN, QNAN = 0x7FA0_0000, 0x7FE0_0000, 0x7FC0_0001
ONE, TWO, THREE = 0x3F80_0000, 0x4000_0000, 0x4040_0000
NEG4, POS0, NEG0 = 0xC080_0000, 0x0000_0000, 0x8000_0000


def _result(target, op, *srcs, mods=""):
    """`op v0, v1, v2[, v3] mods` on `target` with the sources' bits; lane 0's v0."""
    from thin.emu import Memory, load_kernel
    from thin.target import targeting

    lines = [f"\tv_mov_b32 v{1 + k}, {s:#x}\n" for k, s in enumerate(srcs)]
    regs = ", ".join(f"v{1 + k}" for k in range(len(srcs)))
    text = "".join(lines) + f"\t{op} v0, {regs}{mods}\n\ts_endpgm\n"
    with targeting(target):
        ws = load_kernel(text, 8, 0, 0, Memory()).run_wg(0, (0, 0, 0), 1)
    return int(ws[0].V[0][0])


CASES = [
    ("v_max_f32", (SNAN, ONE), QSNAN),
    ("v_max_f32", (ONE, SNAN), QSNAN),
    ("v_min_f32", (SNAN, ONE), QSNAN),
    ("v_max_f32", (QNAN, ONE), ONE),
    ("v_min_f32", (ONE, QNAN), ONE),
    ("v_max_f32", (NEG0, POS0), POS0),
    ("v_min_f32", (POS0, NEG0), NEG0),
    ("v_max_f32_e64", (TWO, SNAN), QSNAN),
    # max3 = max(max(S0, S1), S2): the quieted NaN is quiet in the second max
    ("v_max3_f32", (ONE, SNAN, TWO), TWO),
    ("v_min3_f32", (SNAN, ONE, TWO), TWO),
    # med3 with a NaN is min3
    ("v_med3_f32", (ONE, SNAN, THREE), THREE),
    # med3 compares max3 by bits: -0 != +0, so max(S0, S1) (measured on gfx942;
    # gfx950 shares the rule, not measured there)
    ("v_med3_f32", (NEG4, NEG0, POS0), NEG0),
    ("v_med3_f32", (ONE, THREE, TWO), TWO),
]


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize(("op", "srcs", "want"), CASES)
def test_cdna_min_max_follow_the_ieee_mode_pseudocode(target, op, srcs, want):
    assert _result(target, op, *srcs) == want


def test_a_dpp_max_follows_the_same_rule():
    dpp = " quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0xf"
    assert _result("gfx950", "v_max_f32_dpp", SNAN, ONE, mods=dpp) == QSNAN
    assert _result("gfx950", "v_min_f32_dpp", QNAN, ONE, mods=dpp) == ONE


@pytest.mark.parametrize(
    ("op", "srcs", "want"),
    [
        ("v_max_num_f32", (SNAN, ONE), ONE),
        ("v_min_num_f32", (ONE, SNAN), ONE),
        ("v_med3_num_f32", (NEG4, NEG0, POS0), NEG0),
    ],
)
def test_gfx1201_num_ops_are_maximum_number(op, srcs, want):
    assert _result("gfx1201", op, *srcs) == want

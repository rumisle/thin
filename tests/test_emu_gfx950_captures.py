"""gfx950 instructions against single-instruction captures on an MI355X.

`tests/data/emu/gfx950_captures.json.gz` holds, per form, the input registers
of each lane, one instruction and the destination as the hardware left it:
conversions (fp8/bf8, the scaled f8/f6/f4 conversions, f16 packing), MFMA
operand and result layouts (inputs whose sums are exact in any order) and
f8f6f4 sums of randn-shaped e4m3 operands (where rounding shows). Each case
runs on one 64-lane wave per 64 lanes: the inputs are loaded from a buffer,
then the instruction, then the destination is read from the wave.
"""

from __future__ import annotations

import base64
import functools
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data" / "emu" / "gfx950_captures.json.gz"


@functools.cache
def _cases():
    return json.loads(gzip.decompress(DATA.read_bytes()))["cases"]


def _u32(s):
    return np.frombuffer(base64.b64decode(s), dtype="<u4")


def _run(case):
    """The destination dwords of every lane of `case`, as the emulator leaves them."""
    from thin.emu import Memory, load_kernel
    from thin.target import targeting

    lanes, n = case["lanes"], case["dwords"]
    regs = sorted((int(r), _u32(v).reshape(-1)) for r, v in case["inputs"].items())
    got = np.zeros((lanes, n), np.uint32)
    with targeting("gfx950"):
        for w0 in range(0, lanes, 64):
            m = Memory()
            data = np.stack([v[w0 : w0 + 64] for _, v in regs])
            buf = m.alloc("in", data.size * 4)
            buf.write(0, data.astype("<u4").tobytes())
            k = m.alloc("k", 16, tagged=False)
            k.write(0, np.array([buf.base, 0], dtype=np.uint64).tobytes())
            lines = ["s_load_dwordx2 s[4:5], s[0:1], 0x0", "v_lshlrev_b32 v120, 2, v0"]
            lines.append("s_waitcnt lgkmcnt(0)")
            for j, (r, _) in enumerate(regs):
                lines += [
                    f"v_add_u32 v121, {j * 256}, v120",
                    f"global_load_dword v{r}, v121, s[4:5]",
                ]
            lines += ["s_waitcnt vmcnt(0)", case["text"], "s_nop 15", "s_nop 15", "s_endpgm"]
            text = "".join(f"\t{x}\n" for x in lines)
            ws = load_kernel(text, 128, 64, 0, m).run_wg(k.base, (0, 0, 0), 1)
            got[w0 : w0 + 64] = np.stack([ws[0].V[case["dst"] + e] for e in range(n)], axis=1)
    return got


def _want(case):
    return _u32(case["want"]).reshape(case["lanes"], case["dwords"])


def _exact_ids():
    return [(c["group"], c["name"]) for c in _cases() if c["group"] != "matrix sums"]


@pytest.mark.parametrize("group,name", _exact_ids(), ids=lambda x: str(x).replace(" ", "_"))
def test_an_instruction_leaves_what_the_hardware_left(group, name):
    case = next(c for c in _cases() if (c["group"], c["name"]) == (group, name))
    got, want = _run(case), _want(case)
    bad = np.argwhere(got != want)
    assert not bad.size, (
        f"{case['text']}: {len(bad)} of {want.size} dwords differ; lane {bad[0][0]} "
        f"dword {bad[0][1]}: {got[tuple(bad[0])]:#010x}, hardware {want[tuple(bad[0])]:#010x}"
    )


def test_f8f6f4_sums_are_the_hardwares_within_the_models_bound():
    """v_mfma_f32_16x16x128_f8f6f4 on randn-shaped e4m3 operands, C 0 or randn x 64.

    The model (Summation::GroupAdds: groups of 8, products truncated 13 bits
    below the group's largest field-exponent sum, each group's sum added to
    the accumulator in f32) gives 4058 of the 4096 dwords bit for bit and the
    rest within 32 ulp; the group-of-32 model it replaced was off by up to
    2,023,424 ulp."""
    same = total = worst = 0
    for case in (c for c in _cases() if c["group"] == "matrix sums"):
        got = _run(case).view(np.int32).astype(np.int64)
        want = _want(case).view(np.int32).astype(np.int64)
        same += int((got == want).sum())
        total += want.size
        worst = max(worst, int(np.abs(got - want).max()))
    assert total == 4096
    assert same >= 4058 and worst <= 32, (same, worst)

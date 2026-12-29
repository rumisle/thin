"""Where scalar loads and buffers with an index reach on the chip, beside the emulator.

    THIN_GPU=.. tools/gpu.sh -- python -m tests.hw.places

`tests/hw/ops.py` has their forms at one place each. Here offsets, records and strides are random,
odd ones too, and many are at an end of a buffer or a record.
"""

from __future__ import annotations

import numpy as np

from tests.emu.emulators import Launch
from tests.emu.objects import assemble

GROUPS, CASES, DATA = 64, 40, 1 << 15
SCALAR = {"i8": 1, "u8": 1, "i16": 1, "u16": 1, "b32": 1, "b64": 2, "b96": 3, "b128": 4,
          "b256": 8, "b512": 16}  # fmt: skip
VECTOR = {"i8": 1, "u8": 1, "i16": 1, "u16": 1, "b32": 1, "b64": 2, "b96": 3, "b128": 4}
HEAD = f"""
s_load_b128 s[4:7], s[0:1], 0
s_load_b64 s[8:9], s[0:1], 16
v_and_b32_e32 v0, 0x3ff, v0
v_lshlrev_b32_e32 v0, 2, v0
s_mul_i32 s10, ttmp9, {CASES * 512}
s_wait_kmcnt 0
s_add_u32 s6, s6, s10
s_addc_u32 s7, s7, 0
s_mul_i32 s10, ttmp9, {CASES * 2048}
s_add_u32 s8, s8, s10
s_addc_u32 s9, s9, 0
"""


def scalars(rng, buffer: bool) -> tuple[str, list[str]]:
    """Loads by an address and an SGPR, or from a buffer of so many bytes."""
    text, names = HEAD, []
    for k in range(CASES):
        kind = str(rng.choice(list(SCALAR)))
        n, offset = SCALAR[kind], int(rng.integers(0, 90))
        to = f"s[32:{31 + n}]" if n > 1 else "s32"
        name = f"s_{'buffer_' * buffer}load_{kind} {to}, {'s[12:15]' if buffer else 's[4:5]'}, "
        name += str(rng.choice(["s20", "null"])) + f" offset:{offset:#x}"
        names.append(name)
        text += f"""
s_load_b64 s[20:21], s[6:7], {512 * k}
{"".join(f"s_mov_b32 s{32 + x}, 0x7fc17fc1{chr(10)}" for x in range(16))}
s_wait_kmcnt 0
s_and_b32 s20, s20, 127
s_and_b32 s21, s21, 255
s_mov_b32 s12, s4
s_and_b32 s13, s5, 0xffff
s_mov_b32 s14, s21
s_mov_b32 s15, 0x31004000
s_nop 7
{name}
v_mov_b32_e32 v3, 0
s_wait_kmcnt 0
{"".join(f"v_writelane_b32 v3, s{32 + x}, {x}{chr(10)}" for x in range(16))}
global_store_b32 v0, v3, s[8:9] offset:{2048 * k}
s_wait_storecnt 0
"""
    return text + "s_endpgm", names


def buffers(rng) -> tuple[str, list[str]]:
    """Loads from a buffer, by an index, an offset of the lane's, an SGPR and a number."""
    text, names = HEAD, []
    for k in range(CASES):
        kind = str(rng.choice(list(VECTOR)))
        n, offset = VECTOR[kind], int(rng.choice([0, 1, 4, 8, 12, 30, 64]))
        stride, end = int(rng.choice([4, 12, 16, 20, 32, 64, 100])), int(rng.integers(0, 4))
        at, how = [("v[4:5]", "idxen offen"), ("v4", "idxen"), ("v5", "offen"), ("off", "")][
            int(rng.choice(4, p=[0.4, 0.2, 0.2, 0.2]))
        ]
        stride *= "idxen" in how or rng.random() < 0.7
        to = f"v[8:{7 + n}]" if n > 1 else "v8"
        at += f", s[12:15], {rng.choice(['s11', 'null'])} {how}"
        name = f"buffer_load_{kind} {to}, {at} offset:{offset}"
        names.append(f"{name}, records of {stride}, end by rule {end}")
        store = "\n".join(
            f"global_store_b32 v0, v{8 + x}, s[8:9] offset:{2048 * k + 128 * x}" for x in range(4)
        )
        text += f"""
global_load_b32 v4, v0, s[6:7] offset:{512 * k}
global_load_b32 v5, v0, s[6:7] offset:{512 * k + 128}
s_load_b64 s[20:21], s[6:7], {512 * k + 256}
{"".join(f"v_mov_b32_e32 v{8 + x}, 0x7fc17fc1{chr(10)}" for x in range(4))}
s_wait_loadcnt 0
s_wait_kmcnt 0
v_and_b32_e32 v4, 15, v4
v_and_b32_e32 v5, 127, v5
s_and_b32 s11, s20, 63
s_mov_b32 s12, s4
s_and_b32 s13, s5, 0xffff
s_or_b32 s13, s13, {stride << 16:#x}
s_and_b32 s14, s21, {"0x7ff" if end == 3 else "15"}
s_mov_b32 s15, {0x1004000 | end << 28:#x}
s_nop 7
{name}
s_wait_loadcnt 0
{store}
s_wait_storecnt 0
"""
    return text + "s_endpgm", names


def images() -> list[tuple[list[str], bytes]]:
    """The cases of each code object, and it."""
    rng, out = np.random.default_rng(3), []
    for what in ["s_load", "s_buffer_load", "buffer_load"] * 4:
        text, names = buffers(rng) if what[0] == "b" else scalars(rng, "buffer" in what)
        out.append((names, assemble("gfx1201", text, ("ptr",) * 3, 0, 32, strip="-x")))
    return out


def differ(chip) -> list[str]:
    """What is not as on the emulator: the first word of each case, by launch."""
    rng, out = np.random.default_rng(4), []
    data = np.arange(DATA // 4, dtype=np.uint32) * 0x04040404 + 0x03020100
    for names, image in images():
        for _ in range(4):
            given = rng.integers(0, 1 << 32, GROUPS * CASES * 128, dtype=np.uint32)
            args = [data, given, np.zeros(GROUPS * CASES * 512, np.uint32)]
            ours, ran = chip.both(Launch(image, args, GROUPS, 32, trusted=True))
            if ran is None:
                raise ValueError((ours.refused or ours.findings[0]).text)
            a, b = (r.memory[2].reshape(GROUPS, CASES, 16, 32) for r in (ours, ran))
            for k in np.flatnonzero((a != b).any((0, 2, 3))):
                g, row, lane = np.argwhere(a[:, k] != b[:, k])[0]
                x = given.reshape(GROUPS, CASES, 4, 32)[g, k]
                was = " ".join(hex(v) for v in (x[0, lane], x[1, lane], *x[2, :2]))
                words = f"ours {a[g, k, row, lane]:#x}, chip {b[g, k, row, lane]:#x}"
                out.append(f"{names[k]}: {words}, dword {row}, lane {lane}, given {was}")
    return out


if __name__ == "__main__":
    from tests.hw.chip import Chip

    with Chip() as chip:
        print(*differ(chip), sep="\n")

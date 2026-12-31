"""A gfx1201 reads a register wrong around WMMAs: which instructions it takes.

    THIN_GPU=.. tools/gpu.sh -- python -m tests.hw.wmma

A VALU instruction reads `v18` with some lanes off. A WMMA follows, EXEC is written, and a second
WMMA on the same A, B and C comes with no VALU instruction between. The next VALU instruction that
reads `v18` gets something else in the lanes that were off, though the register is right. AMD's
guide and LLVM say nothing of it.
"""

from __future__ import annotations

import numpy as np

from tests.emu.emulators import Launch
from tests.emu.objects import assemble

SOME, ALL = "s_mov_b32 exec_lo, 0x22222222", "s_mov_b32 exec_lo, -1"
READ, AGAIN, NOP = "v_mov_b32_e32 v12, v18", "v_mov_b32_e32 v20, v18", "v_nop"
OTHER = "v_mov_b32_e32 v13, v14"


def wmma(kind="f32_16x16x16_f16", a=8, b=8, c=0, d=0, n=4) -> str:
    """One, by the first registers of its operands."""
    many = 4 if kind.startswith("f16") else 8
    return (
        f"v_wmma_{kind} v[{d}:{d + many - 1}], v[{a}:{a + n - 1}], v[{b}:{b + n - 1}], "
        f"v[{c}:{c + many - 1}]"
    )


W, BF = wmma(), wmma("f32_16x16x16_bf16")
IU = wmma("i32_16x16x16_iu8", n=2)
FMA, DOT = "v_fma_f32 v1, v8, v9, v1", "v_dot2_f32_f16 v1, v8, v9, v1"
ALU = "s_add_u32 s9, s9, 1"

WRONG = {
    "the case": [SOME, READ, W, ALL, W, AGAIN],
    "another type second": [SOME, READ, W, ALL, BF, AGAIN],
    "bytes": [SOME, READ, IU, ALL, IU, AGAIN],
    "a scalar op between": [SOME, READ, W, ALU, ALL, ALU, W, AGAIN],
    "a scalar op before the first": [SOME, READ, ALU, W, ALL, W, AGAIN],
    "s_or_saveexec": [SOME, READ, W, "s_or_saveexec_b32 s8, -1", W, AGAIN],
    "s_not_b32 exec": [SOME, READ, W, "s_not_b32 exec_lo, exec_lo", W, AGAIN, ALL],
    "read as another operand": [SOME, READ, W, ALL, W, "v_add_nc_u32_e32 v20, 0, v18"],
    "s_nop after": [SOME, READ, W, ALL, W, "s_nop 15", AGAIN],
    "read by lanes that were off": [SOME, READ, W, "s_mov_b32 exec_lo, 0x11111111", W, AGAIN, ALL],
    "s_xor_saveexec": [SOME, READ, W, "s_xor_saveexec_b32 s8, -1", W, AGAIN, ALL],
    "D other": [SOME, READ, W, ALL, wmma(d=24), AGAIN],
    "v_nop after": [SOME, READ, W, ALL, W, NOP, AGAIN],
    "three": [SOME, READ, W, ALL, W, W, AGAIN],
}
RIGHT = {
    "all lanes on": [ALL, READ, W, ALL, W, AGAIN],
    "one WMMA": [SOME, READ, W, ALL, AGAIN],
    "v_nop between": [SOME, READ, W, ALL, NOP, W, AGAIN],
    "v_nop before EXEC": [SOME, READ, W, NOP, ALL, W, AGAIN],
    "v_fma for both": [SOME, READ, FMA, ALL, FMA, AGAIN],
    "v_dot2 for both": [SOME, READ, DOT, ALL, DOT, AGAIN],
}
ASKED = {
    "A other": [SOME, READ, W, ALL, wmma(a=12), AGAIN],
    "B other": [SOME, READ, W, ALL, wmma(b=12), AGAIN],
    "A, B other": [SOME, READ, W, ALL, wmma(a=12, b=12), AGAIN],
    "A, B swapped": [SOME, READ, wmma(a=8, b=12), ALL, wmma(a=12, b=8), AGAIN],
    "A, B not the same, both again": [SOME, READ, wmma(b=12), ALL, wmma(b=12), AGAIN],
    "C, D other": [SOME, READ, W, ALL, wmma(c=24, d=24), AGAIN],
    "all other": [SOME, READ, W, ALL, wmma(a=12, b=12, c=24, d=24), AGAIN],
    "EXEC is written the same": [SOME, READ, W, SOME, W, ALL, AGAIN],
    "EXEC is not written, then on": [SOME, READ, W, W, ALL, AGAIN],
    "EXEC on, W W": [SOME, READ, ALL, W, W, AGAIN],
    "on before the first": [SOME, READ, ALL, W, ALL, W, AGAIN],
    "s_and_saveexec, fewer lanes": [
        "s_mov_b32 exec_lo, 0x33333333", READ, W, "s_and_saveexec_b32 s8, s7", W, ALL, AGAIN,
    ],
    "v_cmpx": [SOME, READ, W, "v_cmpx_eq_u32_e32 v13, v13", W, ALL, AGAIN],
    "another VALU first": [SOME, READ, W, ALL, W, OTHER, AGAIN],
    "two VALUs first": [SOME, READ, W, ALL, W, OTHER, "v_mov_b32_e32 v15, v16", AGAIN],
    "two v_nop first": [SOME, READ, W, ALL, W, NOP, NOP, AGAIN],
    "read twice after": [SOME, READ, W, ALL, W, "v_mov_b32_e32 v21, v18", AGAIN],
    "EXEC on after the second": [SOME, READ, W, "s_mov_b32 exec_lo, 0x33333333", W, ALL, AGAIN],
    "read by the lanes that were on": [
        "v_mov_b32_e32 v20, v18", SOME, READ, W, ALL, W, SOME, AGAIN, ALL,
    ],
    "v_readlane": [SOME, READ, W, ALL, W, "v_readlane_b32 s9, v18, 0\nv_mov_b32_e32 v20, s9"],
    "v18 is what is stored": [SOME, READ, W, ALL, W, "v_mov_b32_e32 v20, 7", "STORE18"],
    "another between the read and W": [SOME, READ, OTHER, W, ALL, W, AGAIN],
    "v18 read as the third operand": [SOME, "v_add3_u32 v12, 0, 0, v18", W, ALL, W, AGAIN],
    "v18 and v17 read, then v17": [
        SOME, "v_add_nc_u32_e32 v12, v18, v17", W, ALL, W, "v_add_nc_u32_e32 v20, v17, v18",
    ],
    "read by nobody before": [SOME, W, ALL, W, AGAIN],
    "A itself read after": [SOME, W, ALL, W, "v_mov_b32_e32 v20, v8"],
    "written, not read, before": [SOME, "v_mov_b32_e32 v18, 0x1234", W, ALL, W, AGAIN],
    "s_nop 0 between": [SOME, READ, W, ALL, "s_nop 0", W, AGAIN],
    "s_nop 3 between": [SOME, READ, W, ALL, "s_nop 3", W, AGAIN],
    "s_delay_alu between": [SOME, READ, W, ALL, "s_delay_alu instid0(VALU_DEP_1)", W, AGAIN],
    "eight scalar ops between": [SOME, READ, W, ALL, *[ALU] * 8, W, AGAIN],
}  # fmt: skip

BEFORE = """
s_load_b64 s[4:5], s[0:1], 0
v_and_b32_e32 v0, 0x3ff, v0
s_wait_kmcnt 0
v_lshl_add_u32 v19, ttmp9, 7, v0
v_lshlrev_b32_e32 v19, 2, v19
s_mov_b32 s7, 0x11111111
"""
FILL = "".join(f"v_mov_b32_e32 v{k}, 0x3c003c00\n" for k in range(32) if k not in (18, 19))
FILL += "v_mov_b32_e32 v18, 0x1234\n"
STORED = "global_store_b32 v19, v18, s[4:5] offset:{}\n"
WORDS = 1 << 14
"""Of each third of the buffer: what the last one read, and `v18` stored before and after."""


def kernel(does: list) -> bytes:
    """Its code object: LLVM's, as are all its bytes."""
    text = "\n".join(does).replace("STORE18", "global_store_b32 v19, v18, s[4:5]")
    last = "" if "STORE18" in does else "s_nop 7\nglobal_store_b32 v19, v20, s[4:5]\n"
    body = [BEFORE, FILL, STORED.format(4 * WORDS), "s_wait_storecnt 0\ns_nop 7\n", text]
    body += ["\n", last, "s_nop 15\nv_nop\nv_nop\nv_mov_b32_e32 v14, v15\n"]
    return assemble(
        "gfx1201",
        "".join([*body, STORED.format(8 * WORDS), "s_endpgm"]),
        group=128,
        strip="-x",
        next_free_vgpr=32,
    )


def filler() -> Launch:
    """Leaves a number of its own in every VGPR, which the next kernel finds."""
    fill = "".join(f"v_mov_b32_e32 v{k}, {0xDEAD0000 + k:#x}\n" for k in range(256))
    wait = "s_mov_b32 s2, 200\n.Lx:\ns_nop 15\ns_sub_u32 s2, s2, 1\ns_cmp_lg_u32 s2, 0\n"
    body = fill + wait + "s_cbranch_scc1 .Lx\ns_endpgm"
    image = assemble("gfx1201", body, strip="-x", next_free_vgpr=256)
    return Launch(image, [np.zeros(4, np.uint32)], 1024, 64, trusted=True)


def tries(chip, does: list, times: int = 20, groups: int = 2) -> list[int]:
    """In how many launches it is wrong, and in how many `v18` was before and after it."""
    out, fill = [0, 0, 0], filler()
    launch = Launch(kernel(does), [np.zeros(3 * WORDS, np.uint32)], groups, 128, trusted=True)
    for _ in range(times):
        chip.both(fill)
        emulated, ran = chip.both(launch)
        if ran is None:
            raise ValueError((emulated.findings or [emulated.refused])[0].text)
        for k in range(3):
            part = slice(k * WORDS, (k + 1) * WORDS)
            out[k] += (emulated.memory[0][part] != ran.memory[0][part]).any()
    return out


def main() -> None:
    """Prints how often each is wrong."""
    from tests.hw.chip import Chip

    with Chip() as chip:
        for title, some in ("wrong", WRONG), ("right", RIGHT), ("asked", ASKED):
            print(f"{title}: launches of 20 with a wrong result; and v18 stored before, after")
            for name, does in some.items():
                print(f"  {name:36}", *tries(chip, does), flush=True)
        for groups in 1, 2, 4, 8, 16, 32, 64, 128:
            print(f"  the case, {groups} workgroups", *tries(chip, WRONG["the case"], 20, groups))


if __name__ == "__main__":
    main()

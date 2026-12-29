"""Where the emulator could go on in silence with what it does not model.

    uv run python -m tests.emu.silent [part of a title]

A case is a few instructions that leave a result in `v1`, which each lane stores. It is right if
the result is the chip's, or if the emulator refuses or finds something. Which *bits* of an
instruction it ignores, `encodings.py` lists.
"""

from __future__ import annotations

import dataclasses
import sys

import numpy as np

from tests.emu.emulators import Emulator, Launch
from tests.emu.objects import assemble

R, C = "gfx1201", "gfx950"
POISON = 0x7FC17FC1
WORDS = np.arange(256, dtype=np.uint32) + 0x1000
"""The buffer, whose address is in `s[4:5]`. Lane l stores to its word l;
`v0` is l, `v2` its offset and `v7` what `v0` was."""
BEFORE = {
    R: """
s_load_b64 s[4:5], s[0:1], 0
s_wait_kmcnt 0
v_mov_b32_e32 v7, v0
v_and_b32_e32 v0, 0x3ff, v0
v_lshlrev_b32_e32 v2, 2, v0
""",
    C: """
s_load_dwordx2 s[4:5], s[0:1], 0
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v7, v0
v_and_b32_e32 v0, 0x3ff, v0
v_lshlrev_b32_e32 v2, 2, v0
""",
}
AFTER = {
    R: "\nglobal_store_b32 v2, v1, s[4:5]\ns_endpgm\n",
    C: "\nglobal_store_dword v2, v1, s[4:5]\ns_endpgm\n",
}


@dataclasses.dataclass
class Case:
    """Instructions that something is wrong with, or that need what is not modelled."""

    title: str
    target: str
    body: str
    right: object = None
    """What the chip leaves in `v1`, one or by lane; none if nobody can say."""
    fields: dict = dataclasses.field(default_factory=dict)
    """Of the descriptor, and what else `assembly` takes."""
    more: tuple = ()
    """Arguments after the buffer."""
    flags: int | None = None
    """The object's `e_flags` past its machine."""

    def __str__(self) -> str:
        return f"{self.target}, {self.title}"

    def wrong(self, emulator: Emulator) -> str | None:
        """What it does in silence, if it does."""
        body = BEFORE[self.target] + self.body + AFTER[self.target]
        image = bytearray(assemble(self.target, body, **self.fields))
        if self.flags is not None:
            image[49:50] = bytes([self.flags >> 8])
        try:
            run = emulator.launch(Launch(bytes(image), [WORDS.copy(), *self.more], group=32))
        except RuntimeError as e:
            return f"a panic: {e}"
        if any(f.code == "hazard" for f in run.findings):
            return f"the test's own hazard: {run.findings[0].text}"
        if run.refused or run.findings:
            return None
        got = run.memory[0][:32]
        if self.right is None:
            return None if (got == POISON).all() else f"nothing said, {got[0]:#x}"
        right = np.broadcast_to(np.array(self.right, np.uint32), 32)
        n = int((got != right).argmax())
        return None if (got == right).all() else f"{got[n]:#x} in lane {n}, not {right[n]:#x}"


def move(source: str) -> str:
    """Shows a scalar."""
    return f"v_mov_b32_e32 v1, {source}"


LANE = np.arange(32)
SEVEN = "v_mov_b32_e32 v1, 7"
FEW = {"next_free_vgpr": 8}
SPLIT = {"next_free_vgpr": 16, "accum_offset": 8}
SCRATCH = {"private_segment_fixed_size": 16, "enable_private_segment": 0}
OMOD = "v_mov_b32_e32 v3, {}\nv_mul_f32_e64 v1, v3, 1.0 mul:2"
INDEXED = """
v_mov_b32_e32 v4, 7
v_mov_b32_e32 v5, 9
s_mov_b32 m0, 0x1001
s_setreg_imm32_b32 hwreg(1, 27, 1), 1
s_nop 3
v_mov_b32_e32 v1, v4
s_setreg_imm32_b32 hwreg(1, 27, 1), 0"""
CARRY = """
v_mov_b32_e32 v3, 0x1234
v_mov_b32_e32 v4, 1
v_add_co_u32_sdwa v1, vcc, v3, v4 dst_sel:{} dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:DWORD"""
LINEAR = {R: 0x20FAC, C: 0x27FAC}


def buffer(target: str, load: str, high: int | None = None, stride=0, records=0x400, swizzle=0):
    """A load through a descriptor whose last dword is `high`."""
    high, second = LINEAR[target] if high is None else high, swizzle << 30 | stride << 16
    load = {
        R: f"buffer_load_b32 v1, {load}\ns_wait_loadcnt 0",
        C: f"buffer_load_dword v1, {load}\ns_waitcnt vmcnt(0)",
    }[target]
    return f"""
v_mov_b32_e32 v3, 0
v_mov_b32_e32 v4, 8
s_mov_b32 s8, s4
s_and_b32 s9, s5, 0xffff
s_or_b32 s9, s9, {second:#x}
s_mov_b32 s10, {records:#x}
s_mov_b32 s11, {high:#x}
{load}"""


OFFEN, BY_INDEX = "v2, s[8:11], {} offen", "v0, s[8:11], {} idxen"
NONE = {R: "null", C: "0"}

CASES = [
    # Registers that nobody fills.
    Case("ttmp6 is read", R, move("ttmp6")),
    Case("ttmp7 is read, where no workgroup id in it was asked for", R, move("ttmp7")),
    # (Outside a trap handler they read as 0: the CDNA 4 guide.)
    Case("ttmp7 is read", C, move("ttmp7"), 0),
    Case("ttmp9 is read", C, move("ttmp9"), 0),
    # (Only a trap handler can.)
    Case("ttmp9 is written", R, f"s_mov_b32 ttmp9, 5\n{move('ttmp9')}", 0),
    *(Case("SCC is read first", t, f"s_cselect_b32 s6, 1, 2\n{move('s6')}") for t in (R, C)),
    # Registers the kernel did not ask for.
    Case("a VGPR it did not ask for", R, "v_mov_b32_e32 v9, 5\nv_mov_b32_e32 v1, v9", fields=FEW),
    Case("a VGPR far past those", R, "v_mov_b32_e32 v100, 5\n" + SEVEN, fields=FEW),
    # (It is an AGPR too: they are in one file.)
    Case(
        "a VGPR past `accum_offset`", C, "v_mov_b32_e32 v9, 5\nv_accvgpr_read_b32 v1, a1", 5, SPLIT
    ),
    Case(
        "an AGPR it did not ask for",
        C,
        "v_accvgpr_write_b32 a9, 5\nv_accvgpr_read_b32 v1, a9",
        fields=SPLIT,
    ),
    Case(
        "an SGPR it did not ask for",
        C,
        f"s_mov_b32 s90, 5\n{move('s90')}",
        fields={"next_free_sgpr": 8},
    ),
    # (s_movrels reads s0 then, and s_movreld writes nothing. Here they reach M0 and EXEC.)
    Case(
        "s_movrels past the last SGPR",
        R,
        f"s_mov_b32 s0, 3\ns_mov_b32 m0, 121\ns_movrels_b32 s6, s4\n{move('s6')}",
        3,
    ),
    Case(
        "s_movreld past the last SGPR",
        R,
        f"{SEVEN}\ns_mov_b32 s6, 5\ns_mov_b32 m0, 122\ns_movreld_b32 s4, s6",
        7,
    ),
    # MODE and the output modifiers.
    Case("MODE's bit turns register indexes on", C, INDEXED, 9),
    Case("omod where denormals are kept", C, OMOD.format("1.0"), 0x3F800000),
    Case("omod in IEEE mode", C, OMOD.format("1.0"), 0x3F800000, {"float_denorm_mode_32": 0}),
    Case("omod of a denormal", R, OMOD.format(1), 0),
    Case("omod of -0", R, OMOD.format("0x80000000"), 0),
    Case("a carry, SDWA, to a byte", C, CARRY.format("BYTE_0"), 0x35),
    # Memory.
    Case(
        "an atomic at an odd address",
        R,
        "v_mov_b32_e32 v1, 7\nglobal_atomic_add_u32 v2, v1, s[4:5] offset:514",
    ),
    Case(
        "an atomic at an odd address of LDS",
        R,
        "v_mov_b32_e32 v1, 7\nds_add_u32 v2, v1 offset:2",
        fields={"lds": 1024},
    ),
    Case(
        "a buffer that adds the lane",
        R,
        buffer(R, "off, s[8:11], null", LINEAR[R] | 1 << 23, 4),
        0x1000 + LANE,
    ),
    Case(
        "a buffer that adds the lane", C, buffer(C, "off, s[8:11], 0", 0x807FAC, 4), 0x1000 + LANE
    ),
    Case(
        "a buffer whose stride is times 4",
        R,
        buffer(R, BY_INDEX.format("null"), LINEAR[R] | 1 << 18, 4),
        0x1000 + 4 * LANE,
    ),
    Case("a buffer of no format", R, buffer(R, OFFEN.format("null"), 0), 0),
    *(
        Case("a descriptor that is no buffer's", t, buffer(t, load, LINEAR[t] | 2 << 30))
        for t, load in ((t, OFFEN.format(NONE[t])) for t in (R, C))
    ),
    *(
        Case("a swizzled buffer without an index", t, buffer(t, load, None, 16, 64, on))
        for t, load, on in ((t, OFFEN.format(NONE[t]), {R: 1, C: 2}[t]) for t in (R, C))
    ),
    Case(
        "a buffer that checks no bounds",
        R,
        buffer(R, OFFEN.format("null"), LINEAR[R] | 2 << 28, records=10),
        0x1000 + LANE,
    ),
    Case(
        "a buffer that checks its stride",
        R,
        buffer(R, "v[3:4], s[8:11], null idxen offen", None, 4),
        0,
    ),
    Case(
        "scratch that is not on",
        R,
        "v_mov_b32_e32 v3, 7\nscratch_store_b32 off, v3, off offset:4\n"
        "scratch_load_b32 v1, off, off offset:4\ns_wait_loadcnt 0",
        fields=SCRATCH,
    ),
    Case(
        "scratch that is not on",
        C,
        "v_mov_b32_e32 v3, 7\nscratch_store_dword off, v3, off offset:4\n"
        "scratch_load_dword v1, off, off offset:4\ns_waitcnt vmcnt(0)",
        fields=SCRATCH,
    ),
    Case(
        "half a register is loaded, without ECC",
        C,
        "v_mov_b32_e32 v1, -1\nglobal_load_short_d16 v1, v2, s[4:5]\ns_waitcnt vmcnt(0)",
        0xFFFF1000 + LANE,
        flags=0x900,
    ),
    # What a wave tells others.
    Case("a sleep without end", R, f"{SEVEN}\ns_sleep 0x8000"),
    Case("VGPRs are used after they were given back", R, f"{SEVEN}\ns_sendmsg 3"),
    Case("s_trap", R, f"{SEVEN}\ns_trap 2"),
    Case("s_sethalt", R, f"{SEVEN}\ns_sethalt 1"),
    Case("a message", C, f"{SEVEN}\ns_sendmsg 1"),
    # What the launch gives.
    Case(
        "arguments that no metadata has",
        R,
        f"s_load_b32 s6, s[0:1], 12\ns_wait_kmcnt 0\n{move('s6')}",
        fields={"args": ("ptr", 4, 8)},
        more=(np.uint32(5), np.uint64(6)),
    ),
    Case(
        "arguments past the block's end",
        R,
        f"s_load_b32 s6, s[0:1], 8\ns_wait_kmcnt 0\n{move('s6')}",
    ),
    # (LLVM takes the whole of v0 for x then: `allocateSpecialEntryInputVGPRs`.)
    Case("a lane's y, which it did not ask for", R, "v_bfe_u32 v1, v7, 10, 10", 0),
    Case("loads out of order", R, SEVEN, fields={"memory_ordered": 0}),
    Case("no promise of progress", R, SEVEN, fields={"forward_progress": 0}),
    # What no assembler writes. (The comment is what it says.)
    Case("a register past v255", R, ".long 0xee054004, 0xff, 0x2  // v[255:256]\n" + SEVEN),
    Case(
        "a register past a255",
        C,
        ".long 0xd3c18000, 0x7e20903  // v_mfma_f32_16x16x1_4b_f32 .. a[248:263]\n" + SEVEN,
    ),
    Case(
        "a register this target has not",
        C,
        f"s_mov_b32 m0, 5\ns_nop 0\n.long 0xbe86007d  // s6, 125\n{move('s6')}",
    ),
    Case("64 bits into M0", C, f"{SEVEN}\n.long 0xbefc0181  // s_mov_b64 m0, 1", 7),
    Case("a pair from an odd VGPR", C, ".long 0x7e147109  // v[9:10]\n" + SEVEN),
    *(
        Case("a pair from an odd SGPR", t, ".long 0xbe8a0115  // s[21:22]\n" + SEVEN)
        for t in (R, C)
    ),
    Case(
        "two SGPRs",
        C,
        "s_mov_b64 s[20:21], 1\n.long 0xd1ff0001, 0x40c2a14  // v_add3_u32 v1, s20, s21, v3",
    ),
    Case(
        "three SGPRs",
        R,
        "s_mov_b64 s[20:21], 1\ns_mov_b32 s22, 1\n"
        ".long 0xd6550001, 0x582a14  // v_add3_u32 v1, s20, s21, s22",
    ),
    Case(
        "DPP on 64 bits",
        C,
        "s_nop 4\n.long 0x7e1470fa, 0xff000102  // v_mov_b64_dpp v[10:11], v[2:3] quad_perm\n"
        + SEVEN,
    ),
    Case(
        "a matrix over a part of its own sum",
        C,
        ".long 0xd3c08000, 0x4420903  // v_mfma_f32_32x32x1_2b_f32 a[0:31], .., a[16:47]\n" + SEVEN,
    ),
]


def main() -> None:
    """Prints what each does."""
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    with Emulator("new") as emulator:
        for case in CASES:
            if part in str(case):
                print(f"{case}: {case.wrong(emulator) or 'right'}")


if __name__ == "__main__":
    main()

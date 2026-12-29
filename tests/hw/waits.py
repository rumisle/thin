"""Does this chip ever read an old SGPR where `s_wait_alu` is left out?

    uv run python -m tests.hw.waits make                          # where LLVM is
    THIN_GPU=.. tools/gpu.sh -- python -m tests.hw.waits llvm|run

In each round a VALU instruction reads a register (the hazard needs that), something writes it a new
number, and right after it is read and compared with what it must be. A kernel counts the wrong
reads. No address, branch or EXEC depends on what is read.
"""

from __future__ import annotations

import itertools
import pickle
import sys
from pathlib import Path

import numpy as np

from tests.emu import objects
from tests.emu.emulators import Launch

KEPT = Path.home() / ".cache/thin-next/hw/waits"
ALL = "s_wait_alu depctr_va_vdst(0) depctr_va_sdst(0) depctr_va_vcc(0) depctr_sa_sdst(0)"
ROUNDS = 4000

# s8 is the new number, v5 the same in each lane; {r} the register, {p} its pair, {o} what it held.
WRITES = {
    "s_mov": "s_mov_b32 {r}, s8",
    "s_add": "s_add_u32 {r}, s8, 0",
    "s_mul": "s_mul_i32 {r}, s8, 1",
    "s_mov_b64": "s_mov_b64 {p}, s[8:9]",
    "v_readfirstlane": "v_readfirstlane_b32 {r}, v5",
    "v_readlane": "v_readlane_b32 {r}, v5, 3",
    "s_mov x3": "s_mov_b32 {r}, s9\ns_mov_b32 {r}, s9\ns_mov_b32 {r}, s8",
}
READS = {
    "v_mov": "v_mov_b32_e32 v6, {r}",
    "v_add e64": "v_add_nc_u32_e64 v6, 0, {r}",
    "v_or3": "v_or3_b32 v6, 0, 0, {r}",
    "v_dual": "v_dual_mov_b32 v6, {r} :: v_dual_mov_b32 v7, {r}",
    "s_mov": "s_mov_b32 s10, {r}\ns_wait_alu depctr_sa_sdst(0)\nv_mov_b32_e32 v6, s10",
    "s_add s_add": "s_add_u32 s10, {r}, 1\ns_sub_u32 s10, s10, 1\n"
    "s_wait_alu depctr_sa_sdst(0)\nv_mov_b32_e32 v6, s10",
}
GAPS = {
    "": "",
    "s_nop 0": "s_nop 0",
    "s_nop 2": "s_nop 2",
    "v_mov": "v_mov_b32_e32 v14, v15",
    "v_rcp": "v_rcp_f32_e32 v14, v15",
    "s_mov": "s_mov_b32 s11, s12",
    "4 VALU": "\n".join(f"v_mov_b32_e32 v{k}, v15" for k in (14, 16, 17, 18)),
}
BEFORE = {
    "once": "v_mov_b32_e32 v14, {r}",
    "eight": "\n".join(f"v_add_nc_u32_e32 v{k}, {{r}}, v15" for k in range(20, 28)),
    "behind v_rcp": "v_rcp_f32_e32 v16, v15\nv_rcp_f32_e32 v17, v16\nv_mov_b32_e32 v14, {r}",
    "behind v_mul_f64": "v_mul_f64_e64 v[16:17], v[16:17], v[16:17]\n" * 2
    + "v_mov_b32_e32 v14, {r}",
}
# As masks: the new one is s8, all lanes or none; v5 is what a lane must see.
MASKS = {
    "v_cmp": "v_cmp_ne_u32_e64 {r}, 0, v5",
    "s_mov": "s_mov_b32 {r}, s8",
    "v_cmp, other half": "v_cmp_ne_u32_e64 {r}, 0, v5\ns_mov_b32 {q}, s9",
    "s_mov, other half": "s_mov_b32 {r}, s8\nv_cmp_ne_u32_e64 {q}, 0, v15",
    "s_not": "s_not_b32 {r}, s9",
}
USES = {
    "v_cndmask": "v_cndmask_b32_e64 v6, 0, -1, {r}",
    "carry": "v_sub_co_ci_u32_e64 v6, s10, 0, 0, {r}",
    "s_mov": READS["s_mov"],
}


def kernels() -> dict[str, tuple[str, str]]:
    """Every sequence: its name, with what is under test and, for a control, with every wait."""
    out = {}
    numbers = "s_add_u32 s8, s8, 0x01234567\ns_not_b32 s9, s8"
    masks = "s_not_b32 s8, s8\ns_not_b32 s9, s8"
    kinds = (numbers, WRITES, READS, ("s2", "vcc_lo")), (masks, MASKS, USES, ("s2", "vcc_lo"))
    for step, writes, reads, registers in kinds:
        for (w, write), (r, read), (g, gap), (b, before), reg in itertools.product(
            writes.items(), reads.items(), GAPS.items(), BEFORE.items(), registers
        ):
            names = {
                "r": reg,
                "p": "s[2:3]" if reg == "s2" else "vcc",
                "q": "s3" if reg == "s2" else "vcc_hi",
            }
            if step is masks and b.startswith("once"):
                before = before + "\nv_cndmask_b32_e64 v14, 0, -1, {r}"
            text = "\n".join(
                [
                    ALL,
                    step,
                    ALL,
                    "v_mov_b32_e32 v5, s8",
                    ALL,
                    "s_nop 7",
                    before,
                    write,
                    gap,
                    "@",
                    read,
                ]
            )
            title = f"{w} | {g or 'nothing'} | {r} | {b} | {reg}"
            out[title] = text.format(**names)
    return out


def one(name: str, text: str) -> str:
    """A kernel's code."""
    return f"""
.text
.globl {name}
.p2align 8
.type {name},@function
{name}:
s_load_b64 s[4:5], s[0:1], 0
v_and_b32_e32 v0, 0x3ff, v0
v_lshl_add_u32 v0, ttmp9, 7, v0
v_lshlrev_b32_e32 v0, 2, v0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v15, 1.0
v_mov_b32_e32 v16, 1.0
v_mov_b32_e32 v17, 1.0
s_mov_b32 s8, 0
s_mov_b32 s12, 0
s_mov_b64 s[2:3], 0
s_mov_b64 vcc, 0
s_mov_b32 s13, {ROUNDS}
.L{name}:
{text}
{ALL}
v_cmp_ne_u32_e64 s14, v5, v6
{ALL}
v_add_co_ci_u32_e64 v1, s15, 0, v1, s14
s_sub_u32 s13, s13, 1
s_cmp_lg_u32 s13, 0
s_cbranch_scc1 .L{name}
s_wait_kmcnt 0
global_store_b32 v0, v1, s[4:5]
s_endpgm
.L{name}_end:
.size {name}, .L{name}_end-{name}
.section .rodata,"a",@progbits
.p2align 6
.amdhsa_kernel {name}
.amdhsa_kernarg_size 8
.amdhsa_user_sgpr_count 2
.amdhsa_user_sgpr_kernarg_segment_ptr 1
.amdhsa_wavefront_size32 1
.amdhsa_next_free_sgpr 16
.amdhsa_next_free_vgpr 32
.end_amdhsa_kernel
"""


META = """  - .name: {0}
    .symbol: {0}.kd
    .kernarg_segment_size: 8
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 16
    .vgpr_count: 32
    .max_flat_workgroup_size: 128
    .args: [{{.offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global}}]
"""


def make() -> None:
    """Has LLVM assemble them, a few hundred to a code object."""
    KEPT.mkdir(parents=True, exist_ok=True)
    for path in KEPT.glob("*"):
        path.unlink()
    all_ = [(f"k{n}", *x) for n, x in enumerate(kernels().items())]
    for k, some in enumerate(itertools.batched(all_, 400)):
        head = '.amdgcn_target "amdgcn-amd-amdhsa--gfx1201"\n.amdhsa_code_object_version 6\n'
        code = "".join(one(name, text.replace("@", "")) for name, _, text in some)
        meta = "".join(META.format(name) for name, *_ in some)
        tail = "amdhsa.version: [1, 2]\namdhsa.target: amdgcn-amd-amdhsa--gfx1201\n"
        tail += f"amdhsa.kernels:\n{meta}"
        text = f"{head}{code}.amdgpu_metadata\n---\n{tail}...\n.end_amdgpu_metadata\n"
        (KEPT / f"{k}.co").write_bytes(objects.llvm("gfx1201", text, "-x"))
        (KEPT / f"{k}.pickle").write_bytes(pickle.dumps([x[:2] for x in some]))
    text = (objects.KEPT.parents[3] / "docs/notes/llvm-vcc-hazard/chip.s").read_text()
    (KEPT / "llvm.co").write_bytes(objects.llvm("gfx1201", text, "-x"))
    print(len(all_), "sequences")


def llvm() -> None:
    """LLVM's own bug: `docs/notes/llvm-vcc-hazard`."""
    from tests.hw.chip import Chip

    with Chip() as chip:
        for name in "waits", "loose":
            for groups in 1, 8, 64:
                out = [np.zeros(32, np.uint32)]
                launch = Launch(KEPT / "llvm.co", out, groups, 32, name, trusted=True)
                ran = chip.races(launch)  # (Every workgroup stores in one place.)
                print(f"`{name}`, {groups} workgroups: {ran.memory[0].sum()} old masks read")


def run(groups: int = 64) -> None:
    """Counts the wrong reads of each."""
    from tests.hw.chip import Chip

    with Chip() as chip:
        for path in sorted(KEPT.glob("*.pickle")):
            for name, title in pickle.loads(path.read_bytes()):
                for n in (1, groups):
                    out = np.zeros(n * 128, np.uint32)
                    # (`check` would ask for the waits that are left out.)
                    ours, ran = chip.both(
                        Launch(path.with_suffix(".co"), [out], n, 128, name, trusted=True)
                    )
                    if ran is None:
                        raise ValueError(title + (ours.findings or [ours.refused])[0].text)
                    if ours.memory[0].any():
                        raise ValueError(f"{title}: wrong by itself")
                    if ran.memory[0].any():
                        wrong = ran.memory[0]
                        print(f"{title}: {n} workgroups: {wrong.sum()} of {ROUNDS * wrong.size}, "
                              f"in {(wrong > 0).sum()} lanes", flush=True)  # fmt: skip
    print("done")


if __name__ == "__main__":
    {"make": make, "llvm": llvm, "run": run}[sys.argv[1]](*map(int, sys.argv[2:]))

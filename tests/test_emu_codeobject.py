"""Code objects run on the emulator: the loader, the entry state, launches.

The kernels are written here and built with thin's own .s writer
(`codegen.code_object`); bytes thin's syntax has no spelling for (VOPD, an
unused field holding another value) are patched into the built image.
"""

import numpy as np
import pytest

from thin import codegen
from thin.emu.codeobject import CodeObject

POISON = 0x7FC17FC1

DESCRIPTOR = {
    "group_segment_fixed_size": 0,
    "private_segment_fixed_size": 0,
    "kernarg_size": 8,
    "user_sgpr_count": 2,
    "user_sgpr_dispatch_ptr": 0,
    "user_sgpr_queue_ptr": 0,
    "user_sgpr_kernarg_segment_ptr": 1,
    "user_sgpr_dispatch_id": 0,
    "user_sgpr_private_segment_size": 0,
    "wavefront_size32": 1,
    "uses_dynamic_stack": 0,
    "enable_private_segment": 0,
    "system_sgpr_workgroup_id_x": 1,
    "system_sgpr_workgroup_id_y": 0,
    "system_sgpr_workgroup_id_z": 0,
    "system_sgpr_workgroup_info": 0,
    "system_vgpr_workitem_id": 0,
    "next_free_vgpr": 64,
    "next_free_sgpr": 40,
    "reserve_vcc": 1,
    "float_round_mode_32": 0,
    "float_round_mode_16_64": 0,
    "float_denorm_mode_32": 3,
    "float_denorm_mode_16_64": 3,
    "fp16_overflow": 0,
    "workgroup_processor_mode": 1,
    "memory_ordered": 1,
    "forward_progress": 1,
    "round_robin_scheduling": 0,
}

# Code object v5's hidden arguments after an 8-byte pointer: (offset, size, kind).
HIDDEN = [
    (8, 4, "hidden_block_count_x"),
    (12, 4, "hidden_block_count_y"),
    (16, 4, "hidden_block_count_z"),
    (20, 2, "hidden_group_size_x"),
    (22, 2, "hidden_group_size_y"),
    (24, 2, "hidden_group_size_z"),
    (26, 2, "hidden_remainder_x"),
    (28, 2, "hidden_remainder_y"),
    (30, 2, "hidden_remainder_z"),
    (48, 8, "hidden_global_offset_x"),
    (56, 8, "hidden_global_offset_y"),
    (64, 8, "hidden_global_offset_z"),
    (72, 2, "hidden_grid_dims"),
    (128, 4, "hidden_dynamic_lds_size"),
]


# What a gfx950 descriptor takes instead of gfx1201's wave32 and WGP fields.
CDNA = {
    "wavefront_size32": None,
    "workgroup_processor_mode": None,
    "memory_ordered": None,
    "forward_progress": None,
    "round_robin_scheduling": None,
    "accum_offset": 64,
    "dx10_clamp": 1,
    "ieee_mode": 1,
    "tg_split": 0,
    "user_sgpr_kernarg_preload_length": 0,
    "user_sgpr_kernarg_preload_offset": 0,
}


def kernel_s(name, body, args=((0, 8, "global_buffer"),), target="gfx1201", **desc):
    """A kernel's .s: `body` (instructions), `args` (offset, size, kind) and
    descriptor fields overriding DESCRIPTOR (None drops one)."""
    d = DESCRIPTOR | (CDNA if target == "gfx950" else {}) | desc
    d = {k: v for k, v in d.items() if v is not None}
    wave = 32 if d.get("wavefront_size32") else 64
    fields = "\n".join(f"\t\t.amdhsa_{k} {v}" for k, v in d.items())
    meta = []
    for off, size, kind in args:
        meta += [
            f"      - .offset: {off}",
            f"        .size: {size}",
            f"        .value_kind: {kind}",
        ]
        if kind == "global_buffer":
            meta.append("        .address_space: global")
    return f"""\t.amdgcn_target "amdgcn-amd-amdhsa--{target}"
\t.amdhsa_code_object_version 6
\t.text
\t.protected\t{name}
\t.globl\t{name}
\t.p2align\t8
\t.type\t{name},@function
{name}:
{body}
\t.section\t.rodata,"a",@progbits
\t.p2align\t6, 0x0
\t.amdhsa_kernel {name}
{fields}
\t.end_amdhsa_kernel
\t.text
.Lfunc_end0:
\t.size\t{name}, .Lfunc_end0-{name}
\t.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
{chr(10).join(meta)}
    .group_segment_fixed_size: {d["group_segment_fixed_size"]}
    .kernarg_segment_align: 8
    .kernarg_segment_size: {d["kernarg_size"]}
    .max_flat_workgroup_size: 1024
    .name: {name}
    .private_segment_fixed_size: {d["private_segment_fixed_size"]}
    .sgpr_count: {d["next_free_sgpr"]}
    .symbol: {name}.kd
    .vgpr_count: {d["next_free_vgpr"]}
    .wavefront_size: {wave}
amdhsa.target: amdgcn-amd-amdhsa--{target}
amdhsa.version:
  - 1
  - 2
...
\t.end_amdgpu_metadata
"""


def build(name, body, **kw):
    return codegen.code_object(kernel_s(name, body, **kw))


VADD = """\
\ts_load_b128 s[4:7], s[0:1], 0x0
\ts_load_b64 s[8:9], s[0:1], 0x10
\ts_load_b32 s10, s[0:1], 0x18
\ts_wait_kmcnt 0x0
\tv_lshl_add_u32 v1, ttmp9, 6, v0
\tv_cmp_gt_u32_e32 vcc_lo, s10, v1
\ts_and_saveexec_b32 s11, vcc_lo
\ts_cbranch_execz .Lend
\tv_lshlrev_b32_e32 v1, 2, v1
\tglobal_load_b32 v2, v1, s[4:5]
\tglobal_load_b32 v3, v1, s[6:7]
\ts_wait_loadcnt 0x0
\tv_add_f32_e32 v2, v2, v3
\tglobal_store_b32 v1, v2, s[8:9]
.Lend:
\ts_endpgm"""

VADD_ARGS = (
    (0, 8, "global_buffer"),
    (8, 8, "global_buffer"),
    (16, 8, "global_buffer"),
    (24, 4, "by_value"),
)


def test_a_kernel_runs_from_its_code_object():
    co = CodeObject.read(build("vadd", VADD, args=VADD_ARGS, kernarg_size=28))
    assert co.kernels == ["vadd"]
    k = co.kernel("vadd")
    assert [a["kind"] for a in k.args] == ["global_buffer"] * 3 + ["by_value"]
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(200).astype(np.float32), rng.standard_normal(200).astype(np.float32)
    out = np.zeros(200, np.float32)
    k.launch(grid=4, block=64, args=[x, y, out, np.int32(200)])
    np.testing.assert_array_equal(out, x + y)


def test_too_few_arguments_are_refused():
    k = CodeObject.read(build("vadd", VADD, args=VADD_ARGS, kernarg_size=28)).kernel()
    with pytest.raises(TypeError, match="3 arguments for 4"):
        k.launch(grid=1, block=64, args=[np.zeros(4, np.float32)] * 3)


# The entry-state dump: each workgroup's one wave stores s0..s11, ttmp7,
# ttmp9 and EXEC, then v0 per lane, into a 64-dword record at out + 256 * its
# flat workgroup index (grid 2 x 3 x 2). The kernarg pointer is s[{k}:{k}+1].
# TTMP7 holds the Y and Z ids only when the descriptor enables one of them.
DUMP = """\
\tv_mov_b32 v40, v0
{saves}
\tv_mov_b32 v22, ttmp7
\tv_mov_b32 v23, ttmp9
\tv_mov_b32 v24, exec_lo
\tv_mov_b32 v25, 0
\ts_load_b64 s[30:31], s[{k}:{k1}], 0x0
\ts_and_b32 s32, ttmp7, 0xffff
\ts_lshr_b32 s33, ttmp7, 16
\ts_mul_i32 s33, s33, 3
\ts_add_co_u32 s32, s32, s33
\ts_lshl_b32 s32, s32, 1
\ts_add_co_u32 s32, s32, ttmp9
\ts_lshl_b32 s32, s32, 8
\ts_wait_kmcnt 0x0
\ts_add_co_u32 s30, s30, s32
\ts_add_co_ci_u32 s31, s31, 0
\tv_mov_b32 v1, 0
\tglobal_store_b128 v1, v[10:13], s[30:31]
\tglobal_store_b128 v1, v[14:17], s[30:31] offset:16
\tglobal_store_b128 v1, v[18:21], s[30:31] offset:32
\tglobal_store_b128 v1, v[22:25], s[30:31] offset:48
\tv_mbcnt_lo_u32_b32 v1, -1, 0
\tv_lshlrev_b32_e32 v1, 2, v1
\tglobal_store_b32 v1, v40, s[30:31] offset:128
\ts_endpgm"""


def dump(k, **desc):
    saves = "\n".join(f"\tv_mov_b32 v{10 + i}, s{i}" for i in range(12))
    body = DUMP.format(saves=saves, k=k, k1=k + 1)
    co = CodeObject.read(build("dump", body, **desc))
    out = np.full(12 * 64, 0xDEADBEEF, np.uint32)
    run = co.kernel().launch(grid=(2, 3, 2), block=(4, 4, 2), args=[out])
    return out.reshape(12, 64), run


def test_gfx1201_takes_workgroup_ids_from_ttmps_not_sgprs():
    recs, _ = dump(
        0,
        system_sgpr_workgroup_id_y=1,
        system_sgpr_workgroup_id_z=1,
        system_vgpr_workitem_id=2,
    )
    for z in range(2):
        for y in range(3):
            for x in range(2):
                r = recs[x + 2 * (y + 3 * z)]
                assert r[13] == x and r[12] == y | z << 16
                assert r[14] == 0xFFFFFFFF
                # User SGPRs s0:1 (the kernarg pointer), then nothing: no
                # workgroup-id SGPRs on gfx12.
                assert r[2] == POISON and r[3] == POISON
                lanes = [
                    tx | ty << 10 | tz << 20
                    for tz in range(2)
                    for ty in range(4)
                    for tx in range(4)
                ]
                assert list(r[32:64]) == lanes


def test_gfx1201_user_sgprs_come_in_their_order():
    recs, _ = dump(
        4,
        user_sgpr_count=8,
        user_sgpr_dispatch_ptr=1,
        user_sgpr_queue_ptr=1,
        user_sgpr_dispatch_id=1,
        system_sgpr_workgroup_id_y=1,
        system_sgpr_workgroup_id_z=1,
        system_sgpr_workgroup_info=1,
    )
    r = recs[0]
    dispatch, queue, kernarg = (int(r[i]) | int(r[i + 1]) << 32 for i in (0, 2, 4))
    assert len({dispatch, queue, kernarg}) == 3 and 0 not in (dispatch, queue, kernarg)
    assert r[6] | int(r[7]) << 32 == 1  # the dispatch id of the first dispatch
    # Workgroup info right after the user SGPRs: one wave in the
    # workgroup, this the first.
    assert r[8] == 1


def test_a_block_with_more_dimensions_than_the_kernel_reads_is_noted():
    _, run = dump(0, system_sgpr_workgroup_id_y=1, system_sgpr_workgroup_id_z=1)
    assert any("work-item id component" in n for n in run.notes)


HIDDEN_COPY = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\ts_load_b512 s[4:19], s[0:1], 0x0
\ts_load_b512 s[20:35], s[0:1], 0x40
\ts_load_b32 s36, s[0:1], 0x80
\ts_wait_kmcnt 0x0
{moves}
\tv_mov_b32 v40, 0
{stores}
\ts_endpgm"""


def test_hidden_arguments_hold_the_launch_geometry():
    moves = "\n".join(f"\tv_mov_b32 v{i}, s{4 + i}" for i in range(33))
    stores = "\n".join(
        f"\tglobal_store_b128 v40, v[{4 * j}:{4 * j + 3}], s[2:3] offset:{16 * j}" for j in range(8)
    )
    stores += "\n\tglobal_store_b32 v40, v32, s[2:3] offset:128"
    body = HIDDEN_COPY.format(moves=moves, stores=stores)
    co = CodeObject.read(
        build("hidden", body, args=((0, 8, "global_buffer"), *HIDDEN), kernarg_size=264)
    )
    out = np.zeros(33, np.uint32)
    # block (48, 2, 1) over a grid of (3, 2, 1) workgroups.
    co.kernel().launch(grid=(3, 2), block=(48, 2), args=[out], dynamic_lds=512)
    b = out.view(np.uint8)
    u32 = lambda off: int.from_bytes(b[off : off + 4], "little")  # noqa: E731
    u16 = lambda off: int.from_bytes(b[off : off + 2], "little")  # noqa: E731
    assert [u32(8), u32(12), u32(16)] == [3, 2, 1]
    assert [u16(20), u16(22), u16(24)] == [48, 2, 1]
    assert [u16(26), u16(28), u16(30)] == [0, 0, 0]  # uniform: no partial group
    assert u16(72) == 3  # HIP's launches are 3-D
    assert u32(128) == 512


def test_an_unused_field_another_compiler_writes_is_read_as_thin_writes_it():
    body = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 0
\tv_cmp_gt_u32_e64 s4, 5, v0
\tv_cndmask_b32_e64 v2, 0, 1, s4
\tv_lshlrev_b32_e32 v3, 2, v0
\ts_wait_kmcnt 0x0
\tglobal_store_b32 v3, v2, s[2:3]
\ts_endpgm"""
    image = bytearray(build("unused", body))
    # v_cmp_gt_u32_e64 s4, 5, v0 as thin writes it; LLVM's code generator
    # writes its unused SRC2 as 128 (the inline 0): byte 7 bit 1.
    ours = bytes([0x04, 0x00, 0x4C, 0xD4, 0x85, 0x00, 0x02, 0x00])
    at = bytes(image).index(ours)
    image[at + 7] = 0x02
    k = CodeObject.read(bytes(image)).kernel()
    assert any("unused field" in n for n in k.notes)
    out = np.zeros(32, np.uint32)
    k.launch(grid=1, block=32, args=[out])
    assert list(out) == [1] * 5 + [0] * 27


def test_a_dual_issue_instruction_runs_as_its_two_operations():
    body = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 3
\tv_mov_b32 v2, 4
\tv_add_nc_u32_e32 v5, v1, v2
\tv_mov_b32 v6, v2
\tv_lshlrev_b32_e32 v7, 2, v0
\ts_wait_kmcnt 0x0
\tglobal_store_b32 v7, v5, s[2:3]
\tglobal_store_b32 v7, v6, s[2:3] offset:128
\ts_endpgm"""
    image = bytearray(build("dual", body))
    # The two ops after the moves (8 bytes) become one dual-issue
    # instruction with the same effect, `v_dual_mov_b32 v6, v1 ::
    # v_dual_add_nc_u32 v5, v2, v1` (llvm-mc -mcpu=gfx1201 -show-encoding).
    plain = bytes([0x01, 0x05, 0x0A, 0x4A, 0x02, 0x03, 0x0C, 0x7E])
    at = bytes(image).index(plain)
    image[at : at + 8] = bytes([0x01, 0x01, 0x20, 0xCA, 0x02, 0x03, 0x04, 0x06])
    k = CodeObject.read(bytes(image)).kernel()
    texts = k.texts()
    assert "v_mov_b32 v6, v1" in texts and "v_add_nc_u32 v5, v2, v1" in texts
    out = np.zeros(64, np.uint32)
    k.launch(grid=1, block=32, args=[out])
    assert list(out[:32]) == [7] * 32 and list(out[32:]) == [3] * 32


def test_a_dual_issue_pair_reads_its_sources_before_it_writes():
    body = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 3
\tv_mov_b32 v2, 4
\tv_add_nc_u32_e32 v5, v1, v2
\tv_mov_b32 v6, v2
\tv_lshlrev_b32_e32 v7, 2, v0
\ts_wait_kmcnt 0x0
\tglobal_store_b32 v7, v6, s[2:3]
\tglobal_store_b32 v7, v1, s[2:3] offset:128
\ts_endpgm"""
    image = bytearray(build("dual2", body))
    # `v_dual_mov_b32 v1, 9 :: v_dual_add_nc_u32 v6, v2, v1` (llvm-mc
    # -mcpu=gfx1201): Y reads the v1 that X writes, and reads it first.
    plain = bytes([0x01, 0x05, 0x0A, 0x4A, 0x02, 0x03, 0x0C, 0x7E])
    at = bytes(image).index(plain)
    image[at : at + 8] = bytes([0x89, 0x00, 0x20, 0xCA, 0x02, 0x03, 0x06, 0x01])
    out = np.zeros(64, np.uint32)
    CodeObject.read(bytes(image)).kernel().launch(grid=1, block=32, args=[out])
    assert list(out[:32]) == [7] * 32 and list(out[32:]) == [9] * 32


def test_an_illegal_dual_issue_is_an_encoding_finding_and_refused_when_it_runs():
    from thin.emu import EmuError

    body = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 3
\tv_mov_b32 v2, 4
\tv_add_nc_u32_e32 v5, v1, v2
\tv_mov_b32 v6, v2
\tv_lshlrev_b32_e32 v7, 2, v0
\ts_wait_kmcnt 0x0
\tglobal_store_b32 v7, v6, s[2:3]
\ts_endpgm"""
    image = bytearray(build("bad_dual", body))
    plain = bytes([0x01, 0x05, 0x0A, 0x4A, 0x02, 0x03, 0x0C, 0x7E])
    at = bytes(image).index(plain)
    # `v_dual_mov_b32 v6, v1 :: v_dual_add_nc_u32 v5, v5, v1`: both SRC0s
    # (v1, v5) in VGPR bank 1, which RDNA4 ISA 7.8 forbids.
    image[at : at + 8] = bytes([0x01, 0x01, 0x20, 0xCA, 0x05, 0x03, 0x04, 0x06])
    k = CodeObject.read(bytes(image)).kernel()
    (f,) = k.findings
    assert f.kind == "encoding" and "SRC0" in f.message
    assert f.site.text.startswith("v_dual_mov_b32")
    out = np.zeros(32, np.uint32)
    with pytest.raises(EmuError, match="an illegal dual issue executes") as e:
        k.launch(grid=1, block=32, args=[out])
    assert e.value.finding.kind == "encoding"
    run = k.launch(grid=1, block=32, args=[out], checks={"vopd": "run"})
    assert run.tainted and run.findings[0].kind == "encoding"
    assert list(out) == [3] * 32


def test_a_gfx950_descriptor_s_denormal_flushing_applies_from_dispatch():
    """CDNA's MODE is modelled too (CDNA 4 ISA 6.4): FLOAT_DENORM_32 = 0 flushes f32 input
    and output denormals: 2^-130 + 0 reads as +0, and 2^-70 * 2^-70 is a signed zero."""
    body = """\
\ts_load_dwordx2 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 0x00080000
\tv_add_f32 v2, v1, 0
\tv_mov_b32 v3, 0x1c800000
\tv_mul_f32 v4, v3, v3
\tv_mov_b32 v5, 0
\ts_waitcnt lgkmcnt(0)
\tglobal_store_dwordx2 v5, v[2:3], s[2:3]
\tglobal_store_dword v5, v4, s[2:3] offset:8
\ts_endpgm"""
    for denorm, want in ((0, [0, 0]), (3, [0x00080000, 0x200])):
        co = CodeObject.read(build("ftz", body, target="gfx950", float_denorm_mode_32=denorm))
        out = np.zeros(3, np.uint32)
        co.kernel().launch(grid=1, block=64, args=[out])
        assert [int(out[0]), int(out[2])] == want, denorm


def test_a_denorm_mode_that_flushes_loads_where_mode_is_modelled():
    # gfx1201's MODE is modelled (tests/test_emu_float_mode.py); MODE reads
    # back the descriptor's denorm field.
    co = CodeObject.read(build("mode", MODE.format(denorm="0x3"), float_denorm_mode_32=0))
    out = np.zeros(2, np.uint32)
    co.kernel().launch(grid=1, block=32, args=[out])
    assert list(out) == [0xC0, 0x30]


MODE = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\ts_getreg_b32 s4, hwreg(HW_REG_WAVE_MODE, 0, 32)
\ts_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 4, 4), {denorm}
\ts_getreg_b32 s5, hwreg(HW_REG_WAVE_MODE, 0, 8)
\tv_mov_b32 v1, s4
\tv_mov_b32 v2, s5
\tv_mov_b32 v3, 0
\ts_wait_kmcnt 0x0
\tglobal_store_b64 v3, v[1:2], s[2:3]
\ts_endpgm"""


def test_the_mode_register_reads_back_the_descriptors_float_mode():
    co = CodeObject.read(build("mode", MODE.format(denorm="0xf")))
    out = np.zeros(2, np.uint32)
    co.kernel().launch(grid=1, block=32, args=[out])
    assert list(out) == [0xF0, 0xF0]  # MODE's other bits read 0, as measured


def test_a_mode_write_that_flushes_denormals_is_taken():
    co = CodeObject.read(build("mode", MODE.format(denorm="0x3")))
    out = np.zeros(2, np.uint32)
    co.kernel().launch(grid=1, block=32, args=[out])
    assert list(out) == [0xF0, 0x30]


def test_data_symbols_and_relocations_are_placed_with_the_image():
    from pathlib import Path

    co = CodeObject.read(Path(__file__).parent / "data" / "emu" / "globals.co")
    k = co.kernel()
    assert any("encoded otherwise" in n for n in k.notes)  # the literal 0
    table = co.global_("table")
    assert table.nbytes == 132
    table.view(np.uint32)[:32] = np.arange(100, 132, dtype=np.uint32)
    out = np.zeros(32, np.uint32)
    k.launch(grid=1, block=32, args=[out])
    # Read through the relocated pointer; the kernel's write through it
    # persists in the data symbol.
    assert list(out) == list(range(100, 132))
    assert co.global_("table").view(np.uint32)[32] == 7


def test_cdna_takes_workgroup_ids_and_info_in_sgprs_after_the_user_sgprs():
    # s0:1 the kernarg pointer, then X, Y, Z and the workgroup info; each
    # workgroup stores them at out + 16 * (x + 3 * (y + 2 * z)).
    body = """\
\tv_mov_b32 v10, s2
\tv_mov_b32 v11, s3
\tv_mov_b32 v12, s4
\tv_mov_b32 v13, s5
\ts_load_dwordx2 s[8:9], s[0:1], 0x0
\ts_mul_i32 s12, s4, 2
\ts_add_u32 s12, s12, s3
\ts_mul_i32 s12, s12, 3
\ts_add_u32 s12, s12, s2
\ts_lshl_b32 s12, s12, 4
\ts_waitcnt lgkmcnt(0)
\ts_add_u32 s8, s8, s12
\ts_addc_u32 s9, s9, 0
\tv_mov_b32 v1, 0
\tglobal_store_dwordx4 v1, v[10:13], s[8:9]
\ts_endpgm"""
    co = CodeObject.read(
        build(
            "ids",
            body,
            target="gfx950",
            system_sgpr_workgroup_id_y=1,
            system_sgpr_workgroup_id_z=1,
            system_sgpr_workgroup_info=1,
        )
    )
    out = np.zeros((12, 4), np.uint32)
    co.kernel().launch(grid=(3, 2, 2), block=128, args=[out])
    for z in range(2):
        for y in range(2):
            for x in range(3):
                r = out[x + 3 * (y + 2 * z)]
                assert list(r[:3]) == [x, y, z]
                assert r[3] & 0x3F == 2  # two waves of 64 in the workgroup


def fit_kernel(vgprs, block, **desc):
    co = CodeObject.read(build("fit", "\ts_endpgm", next_free_vgpr=vgprs, **desc))
    return co.kernel().launch(grid=1, block=block, args=[np.zeros(4, np.uint32)])


def test_a_workgroup_must_fit_its_units_vgprs():
    # 1024 work-items are 8 waves on each of a WGP's 4 SIMDs: 192 VGPRs a
    # wave fit a 1536-VGPR lane, 216 do not.
    fit_kernel(192, 1024)
    with pytest.raises(Exception, match="at most 192 VGPRs"):
        fit_kernel(200, 1024)
    fit_kernel(240, 768)
    # In CU mode the waves share 2 SIMDs.
    fit_kernel(96, 1024, workgroup_processor_mode=0)
    with pytest.raises(Exception, match="a CU's"):
        fit_kernel(104, 1024, workgroup_processor_mode=0)


WAVES = """\
\ts_load_b64 s[4:5], s[0:1], 0x0
\ts_load_b128 s[8:11], s[0:1], 0xc8
\tv_mov_b32 v1, s2
\tv_mov_b32 v2, ttmp8
\ts_wait_kmcnt 0x0
\tv_mov_b32 v3, s8
\tv_mov_b32 v4, s9
\ts_lshr_b32 s6, ttmp8, 25
\ts_and_b32 s6, s6, 31
\ts_lshl_b32 s6, s6, 4
\ts_add_co_u32 s4, s4, s6
\ts_add_co_ci_u32 s5, s5, 0
\tv_mov_b32 v5, 0
\tglobal_store_b128 v5, v[1:4], s[4:5]
\ts_endpgm"""


def test_waves_see_their_index_dispatch_and_the_apertures():
    args = (
        (0, 8, "global_buffer"),
        (200, 4, "hidden_private_base"),
        (204, 4, "hidden_shared_base"),
    )
    co = CodeObject.read(
        build("waves", WAVES, args=args, kernarg_size=264, system_sgpr_workgroup_info=1)
    )
    out = np.zeros((3, 4), np.uint32)
    co.kernel().launch(grid=1, block=96, args=[out])
    for k, (info, ttmp8, private, shared) in enumerate(out):
        # Workgroup info: {wave index in the workgroup, waves}.
        assert info == k << 6 | 3
        # TTMP8: the wave index at [29:25], the dispatch id below.
        assert ttmp8 >> 25 & 31 == k and ttmp8 & 0x1FFFFFF == 1
        # The apertures' high halves.
        assert (private, shared) == (0x20000, 0x10000)


def test_services_a_launch_does_not_use_are_null():
    args = (
        (0, 8, "global_buffer"),
        (96, 8, "hidden_multigrid_sync_arg"),
        (112, 8, "hidden_default_queue"),
        (120, 8, "hidden_completion_action"),
    )
    body = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\ts_load_b64 s[4:5], s[0:1], 0x60
\ts_load_b128 s[8:11], s[0:1], 0x70
\ts_wait_kmcnt 0x0
\tv_mov_b32 v1, s4
\tv_mov_b32 v2, s5
\tv_mov_b32 v3, s8
\tv_mov_b32 v4, s9
\tv_mov_b32 v5, s10
\tv_mov_b32 v6, s11
\tv_mov_b32 v7, 0
\tglobal_store_b64 v7, v[1:2], s[2:3]
\tglobal_store_b128 v7, v[3:6], s[2:3] offset:8
\ts_endpgm"""
    co = CodeObject.read(build("nulls", body, args=args, kernarg_size=264))
    out = np.full(6, 7, np.uint32)
    co.kernel().launch(grid=1, block=32, args=[out])
    assert list(out) == [0] * 6


FLAT = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\ts_mov_b64 s[4:5], src_private_base
\tv_lshlrev_b32_e32 v1, 2, v0
\tv_mov_b32 v2, 8
\tv_mov_b32 v3, s5
\tv_add_nc_u32_e32 v4, 100, v0
\tflat_store_b32 v[2:3], v4
\ts_wait_storecnt 0x0
\tflat_load_b32 v5, v[2:3]
\ts_wait_kmcnt 0x0
\tv_mov_b32 v6, s2
\tv_mov_b32 v7, s3
\tv_add_co_u32 v6, vcc_lo, v6, v1
\tv_add_co_ci_u32_e32 v7, vcc_lo, 0, v7, vcc_lo
\ts_wait_loadcnt 0x0
\tflat_store_b32 v[6:7], v5
\ts_endpgm"""


def test_flat_ops_reach_private_memory_or_global_by_aperture():
    co = CodeObject.read(
        build("flat", FLAT, private_segment_fixed_size=16, enable_private_segment=1)
    )
    out = np.zeros(32, np.uint32)
    co.kernel().launch(grid=1, block=32, args=[out])
    # Each lane's private dword 2 held its own value; the flat store of it
    # through a global address landed in the buffer.
    assert list(out) == [100 + lane for lane in range(32)]


HALVES = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\tv_mov_b32 v2, 0x11112222
\tv_mov_b16_e32 v2.h, v0
\tv_mov_b16_e32 v3, v2.h
\tv_mov_b32 v4, 0x3c003c00
\tv_add_f16_e32 v4.h, 0x3800, v4.h
\tv_fma_f16 v5, v4, v4, 0x3800
\ts_wait_kmcnt 0x0
\tglobal_store_b32 v1, v2, s[2:3]
\tglobal_store_b32 v1, v4, s[2:3] offset:128
\tglobal_store_b16 v1, v5, s[2:3] offset:256
\ts_endpgm"""


def test_sixteen_bit_halves_and_binary16_constants():
    co = CodeObject.read(build("halves", HALVES))
    out = np.zeros(96, np.uint32)
    co.kernel().launch(grid=1, block=32, args=[out])
    lanes = np.arange(32, dtype=np.uint32)
    # v2.h = lane id, the low half kept.
    assert list(out[:32]) == list((lanes << 16) | 0x2222)
    # v4.h = 1.0 + 0.5 = 1.5 (0x3e00); v4.l = 1.0 kept.
    assert list(out[32:64]) == [0x3E003C00] * 32
    # v5.l = 1.0 * 1.0 + 0.5 = 1.5.
    assert list(out[64:96] & 0xFFFF) == [0x3E00] * 32


D16 = """\
\ts_load_b64 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 0
\tv_mov_b32 v9, 0
\ts_wait_kmcnt 0x0
\tglobal_load_d16_b16 v9, v1, s[2:3]
\tglobal_load_d16_hi_b16 v9, v1, s[2:3] offset:2
\ts_wait_loadcnt 0x0
\tglobal_store_b32 v1, v9, s[2:3] offset:4
\ts_endpgm"""


def test_two_halves_of_one_register_may_load_at_once():
    co = CodeObject.read(build("d16", D16))
    out = np.array([0xBBBBAAAA, 0], np.uint32)
    co.kernel().launch(grid=1, block=32, args=[out])
    assert out[1] == 0xBBBBAAAA


def test_gfx950_fma_literal_and_sixteen_bit_literal_forms_run():
    # V_FMAMK_F32 fma(S0, K, S1), V_FMAAK_F32 fma(S0, S1, K) with K in the
    # instruction; a 16-bit op's literal is its low half (LLVM's encodings).
    body = """\
\ts_load_dwordx2 s[2:3], s[0:1], 0x0
\tv_mov_b32 v2, 2.0
\tv_mov_b32 v3, 1.0
\tv_fmamk_f32 v4, v2, 0x40400000, v3
\tv_fmaak_f32 v5, v2, v3, 0x3f000000
\tv_mov_b32 v6, 3
\tv_mul_lo_u16_e32 v7, 0xab, v6
\tv_mov_b32 v1, 0
\ts_waitcnt lgkmcnt(0)
\tglobal_store_dwordx4 v1, v[4:7], s[2:3]
\ts_endpgm"""
    k = CodeObject.read(build("lit", body, target="gfx950")).kernel()
    out = np.zeros(4, np.uint32)
    k.launch(grid=1, block=64, args=[out])
    assert out[:2].view(np.float32).tolist() == [7.0, 2.5]
    assert out[3] & 0xFFFF == 0x201


def test_gfx950_sdwa_forms_load_and_run():
    # CDNA4 SDWA: a source select picks a byte / word (zero- or, with sext,
    # sign-extended); dst_sel places the result, dst_unused pads, extends
    # or preserves the rest.
    sel = "dst_sel:BYTE_1 dst_unused:UNUSED_SEXT src0_sel:BYTE_3 src1_sel:WORD_0"
    body = "\n".join(
        [
            "\ts_load_dwordx2 s[2:3], s[0:1], 0x0",
            "\tv_mov_b32 v2, 0x8180ff7f",
            "\tv_mov_b32 v3, 0x00010002",
            "\tv_mov_b32 v4, 0xaaaaaaaa",
            "\tv_or_b32_sdwa v4, v2, v3 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE"
            " src0_sel:BYTE_0 src1_sel:DWORD",
            "\tv_mov_b32 v5, 0xaaaaaaaa",
            f"\tv_mul_lo_u16_sdwa v5, sext(v2), v3 {sel}",
            "\tv_cmp_ne_u32_sdwa vcc, v2, v3 src0_sel:BYTE_1 src1_sel:WORD_1",
            "\tv_cndmask_b32_e64 v6, 0, 1, vcc",
            "\tv_mov_b32 v8, 2",
            "\tv_ashrrev_i16_sdwa v7, v8, sext(v2) dst_sel:DWORD dst_unused:UNUSED_PAD"
            " src0_sel:DWORD src1_sel:BYTE_3",
            "\tv_mov_b32 v1, 0",
            "\ts_waitcnt lgkmcnt(0)",
            "\tglobal_store_dwordx4 v1, v[4:7], s[2:3]",
            "\ts_endpgm",
        ]
    )
    k = CodeObject.read(build("sdwa", body, target="gfx950")).kernel()
    out = np.zeros(4, np.uint32)
    k.launch(grid=1, block=64, args=[out])
    # 0x7f | 0x00010002 = 0x0001007f: its low word into word 1, word 0 kept.
    assert hex(out[0]) == "0x7faaaa"
    # sext(0x81) = -127, times 2 = -254 = 0x..ff02: byte 1 = 0x02, the bits
    # above sign-extend it (0), below padded with zeros.
    assert hex(out[1]) == hex(0x0200)
    # byte 1 of v2 (0xff) != word 1 of v3 (0x0001).
    assert out[2] == 1
    # sext(0x81) = -127 as i16, arithmetic shift right 2 = -32: the low half 0xffe0.
    assert hex(out[3]) == "0xffe0"


def test_a_launch_frees_its_copies_of_the_arguments():
    co = CodeObject.read(build("vadd", VADD, args=VADD_ARGS, kernarg_size=28))
    a, b = np.ones(64, np.float32), np.ones(64, np.float32)
    for _ in range(3):
        out = np.zeros(64, np.float32)
        co.kernel().launch(grid=1, block=64, args=[a, b, out, np.int32(64)])
        assert (out == 2).all()
    live = [i for i in range(co.memory._native.count()) if not co.memory._native.info(i)[4]]
    # The code object's own image only; every launch's argument copies freed.
    assert len(live) == 1, [co.memory._native.info(i) for i in live]
    # A failed launch frees them too.
    with pytest.raises(TypeError):
        co.kernel().launch(grid=1, block=64, args=[a, b, out, "x"])


def test_vmem_loads_of_one_vgpr_land_in_issue_order_on_gfx950():
    # LLVM's vmem-write-vgpr-in-order (GFX9): no wait between two loads
    # writing one VGPR; the later wins. v[2:3] then v2: v2 from the second.
    body = """\
\ts_load_dwordx2 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 0
\ts_waitcnt lgkmcnt(0)
\tglobal_load_dwordx2 v[2:3], v1, s[2:3]
\tglobal_load_dword v2, v1, s[2:3] offset:8
\ts_waitcnt vmcnt(0)
\tglobal_store_dwordx2 v1, v[2:3], s[2:3] offset:16
\ts_endpgm"""
    k = CodeObject.read(build("waw", body, target="gfx950")).kernel()
    out = np.array([10, 11, 12, 13, 0, 0], np.uint32)
    k.launch(grid=1, block=64, args=[out])
    assert list(out[4:]) == [12, 11]


def test_s_call_b64_links_and_returns():
    # a call into a local function that stores 7, returning with s_setpc_b64
    body = """\
\ts_load_dwordx2 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 0
\ts_waitcnt lgkmcnt(0)
\ts_call_b64 s[6:7], .Lfn
\tv_mov_b32 v3, 9
\tglobal_store_dword v1, v3, s[2:3] offset:4
\ts_waitcnt vmcnt(0)
\ts_endpgm
.Lfn:
\tv_mov_b32 v2, 7
\tglobal_store_dword v1, v2, s[2:3]
\ts_waitcnt vmcnt(0)
\ts_setpc_b64 s[6:7]"""
    k = CodeObject.read(build("call", body, target="gfx950")).kernel()
    out = np.zeros(2, np.uint32)
    k.launch(grid=1, block=64, args=[out])
    assert list(out) == [7, 9]


def test_lds_loads_of_one_vgpr_land_in_issue_order():
    # LDS ops of a wave return in issue order: a second LDS load into a VGPR
    # an earlier one is still loading lands after it; the later wins.
    body = """\
\ts_load_dwordx2 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 0
\tv_mov_b32 v4, 5
\tv_mov_b32 v5, 7
\tds_write_b64 v1, v[4:5]
\ts_waitcnt lgkmcnt(0)
\tds_read_b64 v[2:3], v1
\tds_read_b32 v2, v1 offset:4
\ts_waitcnt lgkmcnt(0)
\tglobal_store_dwordx2 v1, v[2:3], s[2:3]
\ts_endpgm"""
    k = CodeObject.read(build("dsw", body, target="gfx950", group_segment_fixed_size=64)).kernel()
    out = np.zeros(2, np.uint32)
    k.launch(grid=1, block=64, args=[out])
    assert list(out) == [7, 7]


def test_a_read_of_an_lds_load_in_flight_is_still_a_missing_wait():
    body = """\
\ts_load_dwordx2 s[2:3], s[0:1], 0x0
\tv_mov_b32 v1, 0
\ts_waitcnt lgkmcnt(0)
\tds_read_b32 v2, v1
\tv_mov_b32 v3, v2
\ts_waitcnt lgkmcnt(0)
\ts_endpgm"""
    k = CodeObject.read(build("dsr", body, target="gfx950", group_segment_fixed_size=64)).kernel()
    from thin.emu import RegisterInFlight

    with pytest.raises(RegisterInFlight):
        k.launch(grid=1, block=64, args=[np.zeros(2, np.uint32)])


def test_a_second_load_of_a_vgpr_in_flight_is_refused_on_gfx1201():
    # gfx12 has no in-order VGPR writes (LLVM waits there).
    body = (
        "\ts_load_b64 s[2:3], s[0:1], 0x0\n\tv_mov_b32 v1, 0\n\ts_wait_kmcnt 0\n"
        "\tglobal_load_b32 v2, v1, s[2:3]\n\tglobal_load_b32 v2, v1, s[2:3] offset:4\n"
        "\ts_wait_loadcnt 0\n\ts_endpgm"
    )
    k = CodeObject.read(build("waw", body)).kernel()
    from thin.emu import RegisterInFlight

    with pytest.raises(RegisterInFlight):
        k.launch(grid=1, block=32, args=[np.zeros(4, np.uint32)])


def test_loads_of_one_vgpr_under_disjoint_exec_land_only_their_lanes_on_gfx950():
    # A waterfall loop's pattern: v2 loaded under EXEC = lanes 0..31, then
    # under lanes 32..63, no wait between; each load lands its own lanes.
    body = """\
\ts_load_dwordx2 s[2:3], s[0:1], 0x0
\tv_lshlrev_b32 v1, 2, v0
\tv_mov_b32 v2, 0
\ts_waitcnt lgkmcnt(0)
\ts_mov_b32 exec_lo, -1
\ts_mov_b32 exec_hi, 0
\tglobal_load_dword v2, v1, s[2:3]
\ts_mov_b32 exec_lo, 0
\ts_mov_b32 exec_hi, -1
\tglobal_load_dword v2, v1, s[2:3] offset:256
\ts_mov_b64 exec, -1
\ts_waitcnt vmcnt(0)
\tglobal_store_dword v1, v2, s[2:3] offset:512
\ts_endpgm"""
    k = CodeObject.read(build("wf", body, target="gfx950")).kernel()
    out = np.zeros(192, np.uint32)
    out[:128] = np.arange(128)
    k.launch(grid=1, block=64, args=[out])
    lanes = np.arange(64)
    assert list(out[128:]) == list(np.where(lanes < 32, lanes, 64 + lanes))


def test_a_buffer_of_the_code_objects_memory_passes_as_is_and_none_as_null():
    co = CodeObject.read(build("vadd", VADD, args=VADD_ARGS, kernarg_size=28))
    k = co.kernel()
    flat = co.memory.alloc("flat", 3 * 4096)
    a = np.arange(64, dtype=np.float32)
    flat.write(0, a.view(np.uint8))
    flat.write(4096, (2 * a).view(np.uint8))
    k.launch(grid=1, block=64, args=[flat, (flat, 4096), (flat, 8192), 64])
    got = np.frombuffer(flat.read(8192, 256), np.float32)
    assert list(got) == list(3 * a)
    from thin.emu import EmuError

    with pytest.raises(EmuError, match="unmapped"):
        k.launch(grid=1, block=64, args=[None, flat, flat, 64])


def test_a_packed_wait_alu_with_unused_bits_set_is_checked_by_its_counts():
    # LLVM 23 writes depctr_sa_sdst(0) as 0xfffe (bits 5-6 set): it keeps its
    # bytes and its text, and the hazard check reads its counts.
    body = "\ts_mov_b32 s2, 1\n\ts_wait_alu 0xfffe\n\tv_mov_b32 v1, s2\n\ts_endpgm"
    k = CodeObject.read(build("w", body)).kernel()
    assert "s_wait_alu 0xfffe" in k.texts()
    assert [f for f in k.hazards() if f.kind == "unsupported"] == []


def test_gfx950_vgprs_past_accum_offset_are_the_accumulation_registers():
    # One unified file: with ACCUM_OFFSET 8 of 16 VGPRs, v12 is a4 and v13 a5.
    body = "\n".join(
        [
            "\ts_load_dwordx2 s[2:3], s[0:1], 0x0",
            "\tv_mov_b32 v12, 7",
            "\tv_accvgpr_write_b32 a5, 9",
            "\ts_nop 1",
            "\tv_accvgpr_read_b32 v4, a4",
            "\tv_mov_b32 v5, v13",
            "\tv_mov_b32 v1, 0",
            "\ts_waitcnt lgkmcnt(0)",
            "\tglobal_store_dwordx2 v1, v[4:5], s[2:3]",
            "\ts_endpgm",
        ]
    )
    k = CodeObject.read(
        build("unified", body, target="gfx950", accum_offset=8, next_free_vgpr=16)
    ).kernel()
    assert (k.resources["vgpr"], k.resources["agpr"]) == (8, 8)
    out = np.zeros(2, np.uint32)
    k.launch(grid=1, block=64, args=[out])
    assert out.tolist() == [7, 9]
    # A range across the boundary: its dwords past ACCUM_OFFSET are a0, a1.
    body = "\n".join(
        [
            "\ts_load_dwordx4 s[4:7], s[0:1], 0x0",
            "\tv_mov_b32 v1, 0",
            "\ts_waitcnt lgkmcnt(0)",
            "\tglobal_load_dwordx4 v[6:9], v1, s[4:5]",
            "\ts_waitcnt vmcnt(0)",
            "\tv_accvgpr_read_b32 v2, a0",
            "\tv_accvgpr_read_b32 v3, a1",
            "\tv_mov_b32 v4, v7",
            "\tv_mov_b32 v5, v9",
            "\tglobal_store_dwordx4 v1, v[2:5], s[6:7]",
            "\ts_endpgm",
        ]
    )
    k = CodeObject.read(
        build(
            "across",
            body,
            target="gfx950",
            accum_offset=8,
            next_free_vgpr=16,
            args=((0, 8, "global_buffer"), (8, 8, "global_buffer")),
            kernarg_size=16,
        )
    ).kernel()
    src = np.array([10, 11, 12, 13], np.uint32)
    out = np.zeros(4, np.uint32)
    k.launch(grid=1, block=64, args=[src, out])
    assert out.tolist() == [12, 13, 11, 13]


def test_gfx950_global_atomic_pk_add_bf16_and_f16():
    # Each half adds with one RNE rounding; the returning form gives the old word.
    body = "\n".join(
        [
            "\ts_load_dwordx4 s[4:7], s[0:1], 0x0",
            "\tv_lshlrev_b32 v1, 2, v0",
            "\tv_mov_b32 v2, 0x3f803f80",  # bf16 (1.0, 1.0); f16 (1.875, 1.875)
            "\ts_waitcnt lgkmcnt(0)",
            "\tglobal_atomic_pk_add_bf16 v1, v2, s[4:5]",
            "\tglobal_atomic_pk_add_f16 v3, v1, v2, s[6:7] sc0",
            "\ts_waitcnt vmcnt(0)",
            "\tglobal_store_dword v1, v3, s[6:7] offset:256",
            "\ts_endpgm",
        ]
    )
    k = CodeObject.read(
        build(
            "pkadd",
            body,
            target="gfx950",
            args=((0, 8, "global_buffer"), (8, 8, "global_buffer")),
            kernarg_size=16,
        )
    ).kernel()
    a = np.full(64, 0x40004000, np.uint32)  # bf16 (2.0, 2.0)
    b = np.zeros(128, np.uint32)
    b[:64] = 0x3C003C00  # f16 (1.0, 1.0)
    k.launch(grid=1, block=64, args=[a, b])
    assert (a == 0x40404040).all()  # bf16 3.0
    # f16 1.0 + 1.875 = 2.875 = 0x41c0; the old word comes back
    assert (b[:64] == 0x41C041C0).all()
    assert (b[64:] == 0x3C003C00).all()


def test_gfx950_scalar_stores_and_atomics_write_memory():
    # S_STORE_DWORD(X2) write SDATA at once; S_ATOMIC_<op> GLC return the old value (dec wraps
    # at the data: old == 0 or old > data gives data); S_DCACHE_WB has nothing left to do.
    body = """\
\ts_load_dwordx2 s[2:3], s[0:1], 0x0
\ts_waitcnt lgkmcnt(0)
\ts_mov_b32 s4, 7
\ts_mov_b32 s5, 9
\ts_store_dwordx2 s[4:5], s[2:3], 0x0 glc
\ts_mov_b32 s6, 5
\ts_atomic_dec s6, s[2:3], 0x0 glc
\ts_mov_b32 s7, 3
\ts_atomic_dec s7, s[2:3], 0x4 glc
\ts_mov_b32 s8, 2
\ts_atomic_add s8, s[2:3], 0x8 glc
\ts_mov_b32 s10, 10
\ts_mov_b32 s11, 0
\ts_atomic_cmpswap s[10:11], s[2:3], 0xc glc
\ts_dcache_wb
\ts_waitcnt lgkmcnt(0)
\tv_mov_b32 v1, 0
\tv_mov_b32 v2, s6
\tv_mov_b32 v3, s7
\tv_mov_b32 v4, s8
\tv_mov_b32 v5, s10
\tglobal_store_dwordx4 v1, v[2:5], s[2:3] offset:16
\ts_endpgm"""
    k = CodeObject.read(build("sst", body, target="gfx950")).kernel()
    out = np.zeros(8, np.uint32)
    out[2] = 40
    k.launch(grid=1, block=64, args=[out])
    # word 0: 7 then dec by 5 (7 > 5: 5); word 1: 9 then dec by 3 (9 > 3: 3); word 2: 40 + 2;
    # word 3: 0 == cmp 0: swapped to 10; returns: 7, 9, 40, 0
    assert out.tolist() == [5, 3, 42, 10, 7, 9, 40, 0]

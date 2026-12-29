"""Writes ``tables/<target>.txt``: every fact of a target the compiler reads.

    uv run tools/tables.py DATA        # DATA/<target>/{isa_tables,operand_table}.json

DATA holds AMD's machine-readable ISA as JSON: encoding classes with their bit fields, opcodes, and
each instruction's operands. What that lacks is stated here, by name. No other code knows a name.

The table, a fact a line, words split by spaces:

    target chip counter reg hwreg enum desc meta    the target: see the constants below
    class NAME BYTES BASE k=v.. FIELD..             an encoding class; BASE is its fixed bits, op the opcode's lowest
    op NAME CANON UNIT[,FLAG..] SLOT.. | CLASS:OPCODE:PLACE,.. .. | k=v..

A FIELD is ``name[!]:kind:bits[:extra..]``. Bits are ``lo+width``, or several pieces from the lowest up,
``x`` for a bit that must be 0. ``!``: it must be given. Register fields are ``v`` (a VGPR number), ``s``
(a scalar code) or ``x`` (a 9-bit source), with ``/4`` for a number stored divided, and the bit that
is set by a negation ``-61``, an absolute value ``|8``, an AGPR ``^59``, any register ``@49``.

A SLOT is ``role:num+bits:takes``. Takes: files ``v s a``, ``c`` an inline constant, ``k`` a literal,
``n m`` negation and magnitude, ``l`` a label, ``i`` a raw immediate, ``h`` a hwreg(..) code, ``o`` off, ``0``
M0. Bits ``64/32@saddr`` depend on a field: 64 without ``saddr``, 32 with it.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NAMED = {"vcc": 106, "vcc_lo": 106, "vcc_hi": 107, "exec": 126, "exec_lo": 126, "exec_hi": 127}
NAMED |= {"vccz": 251, "execz": 252, "scc": 253, "m0": 125, "null": 124}
NAMED |= {f"ttmp{i}": 108 + i for i in range(16)}
APERTURES = {"src_shared_base": 235, "src_shared_limit": 236}
APERTURES |= {"src_private_base": 237, "src_private_limit": 238}

HWREG_CDNA = """MODE STATUS TRAPSTS HW_ID GPR_ALLOC LDS_ALLOC IB_STS PC_LO PC_HI INST_DW0 INST_DW1 IB_DBG0
    IB_DBG1 FLUSH_IB SH_MEM_BASES SQ_SHADER_TBA_LO SQ_SHADER_TBA_HI SQ_SHADER_TMA_LO SQ_SHADER_TMA_HI
    XCC_ID SQ_PERF_SNAPSHOT_DATA SQ_PERF_SNAPSHOT_DATA1 SQ_PERF_SNAPSHOT_PC_LO SQ_PERF_SNAPSHOT_PC_HI"""
HWREG_RDNA4 = """WAVE_MODE=1 WAVE_STATUS=2 WAVE_STATE_PRIV=4 WAVE_GPR_ALLOC=5 WAVE_LDS_ALLOC=6
    PERF_SNAPSHOT_DATA=10 PERF_SNAPSHOT_PC_LO=11 PERF_SNAPSHOT_PC_HI=12 PERF_SNAPSHOT_DATA1=15
    PERF_SNAPSHOT_DATA2=16 WAVE_EXCP_FLAG_PRIV=17 WAVE_EXCP_FLAG_USER=18 WAVE_TRAP_CTRL=19
    WAVE_SCRATCH_BASE_LO=20 WAVE_SCRATCH_BASE_HI=21 WAVE_HW_ID1=23 WAVE_HW_ID2=24 IB_STS2=28
    SHADER_CYCLES_LO=29 SHADER_CYCLES_HI=30"""


def dpp(**controls: tuple) -> str:
    """The DPP controls' codes: each a base and the counts it takes."""
    rows = [f"{k}:{n}={base + n - off}" for k, (base, off, ns) in controls.items() for n in ns]
    return " ".join(rows + ["row_mirror=320", "row_half_mirror=321", "quad_perm=0"])


SHIFTS = {f"row_{k}": (0x100 + 16 * i, 0, range(1, 16)) for i, k in enumerate(["shl", "shr", "ror"])}
ENUMS_RDNA4 = {
    "scope": "SCOPE_CU=0 SCOPE_SE=1 SCOPE_DEV=2 SCOPE_SYS=3",
    # Code 3 is left out: it means one thing at SCOPE_SYS and another below it.
    "load": "TH_LOAD_RT=0 TH_LOAD_NT=1 TH_LOAD_HT=2 TH_LOAD_NT_RT=4 TH_LOAD_RT_NT=5 TH_LOAD_NT_HT=6",
    "store": "TH_STORE_RT=0 TH_STORE_NT=1 TH_STORE_HT=2 TH_STORE_NT_RT=4 TH_STORE_RT_NT=5 TH_STORE_NT_HT=6 "
    "TH_STORE_NT_WB=7",
    "atomic": "TH_ATOMIC_RT=0 TH_ATOMIC_NT=2 TH_ATOMIC_CASCADE_RT=4 TH_ATOMIC_CASCADE_NT=6",
    "return": "TH_ATOMIC_RETURN=1 TH_ATOMIC_NT_RETURN=3",
    "dpp": dpp(**SHIFTS, row_share=(0x150, 0, range(16)), row_xmask=(0x160, 0, range(16))),
}
WAVES = {f"wave_{k}": (0x130 + 4 * i, 1, [1]) for i, k in enumerate(["shl", "rol", "shr", "ror"])}
ENUMS_CDNA = {
    "omod": "mul:2=1 mul:4=2 div:2=3",
    "dpp": dpp(**SHIFTS, **WAVES, row_bcast=(0x142, 15, [15]), row_newbcast=(0x150, 0, range(16))),
}

# The kernel descriptor: directive, value, and where its bits go (``-``: no directive).
DESC = """group_segment_fixed_size=lds@0+32 private_segment_fixed_size=0@32+32 kernarg_size=kernarg@64+32
    user_sgpr_count=user@417+5 user_sgpr_dispatch_ptr=0@449+1 user_sgpr_queue_ptr=0@450+1
    user_sgpr_kernarg_segment_ptr=1@451+1 user_sgpr_dispatch_id=0@452+1
    user_sgpr_private_segment_size=0@454+1 {props} uses_dynamic_stack=0@459+1
    enable_private_segment=0@416+1 system_sgpr_workgroup_id_x=1@423+1
    system_sgpr_workgroup_id_y=wgy@424+1 system_sgpr_workgroup_id_z=0@425+1
    system_sgpr_workgroup_info=0@426+1 system_vgpr_workitem_id=0@427+2 next_free_vgpr=vgpr@384+6/8
    {sgpr} reserve_vcc=1 float_round_mode_32=0@396+2 float_round_mode_16_64=0@398+2
    float_denorm_mode_32=3@400+2 float_denorm_mode_16_64=3@402+2 fp16_overflow=0@410+1 {own}"""
META = """.group_segment_fixed_size=lds .kernarg_segment_align=8 .kernarg_segment_size=kernarg
    .language=OpenCL_C .language_version=2,0 .max_flat_workgroup_size=wgsize .name=name
    .private_segment_fixed_size=0 .sgpr_count=sgprs .sgpr_spill_count=0 .symbol=symbol
    .uniform_work_group_size=1 .uses_dynamic_stack=false .vgpr_count=vgpr .vgpr_spill_count=0"""
CDNA = {
    "wave": 64, "sgprs": 102, "agprs": 256, "align": 2, "bus": 1, "m0": 124, "simds": 4,
    "vgprs_per_lane": 512, "wave_slots": 8, "granule": 8, "unified": 1, "preload": 16, "vcc_sgprs": 6,
    "code_end": 0, "code_line": 1, "code_lines": 0,
    "counters": ["vm s_waitcnt vmcnt 63", "lgkm s_waitcnt lgkmcnt 15"],
    "regs": {k: v for k, v in (NAMED | APERTURES).items() if k != "null"},
    "hwreg": {n: i + 1 for i, n in enumerate(HWREG_CDNA.split())},
    "enums": ENUMS_CDNA,
    "desc": DESC.format(
        props="user_sgpr_kernarg_preload_length=preload@464+7 user_sgpr_kernarg_preload_offset=0@471+9",
        sgpr="next_free_sgpr=sgpr@390+4/8+6 accum_offset=accum@352+6/4",
        own="dx10_clamp=1@405+1 ieee_mode=1@407+1 tg_split=0@368+1"),
    "meta": ".agpr_count=agpr " + META + " .wavefront_size=64",
}  # fmt: skip
TARGETS = {
    "gfx1201": {
        "wave": 32, "sgprs": 106, "agprs": 0, "lds": 65536, "align": 1, "bus": 2, "m0": 125,
        "hazards": "rdna4", "e_flags": 0x4E, "cus": 32, "simds": 4, "chip_lds": 131072,
        "vgprs_per_lane": 1536, "wave_slots": 16, "granule": 24, "unified": 0, "preload": 0,
        "vcc_sgprs": 2, "code_end": 0xBF9F0000, "code_line": 128, "code_lines": 3,
        "counters": ["load s_wait_loadcnt - 63", "store s_wait_storecnt - 63",
                     "ds s_wait_dscnt - 63", "km s_wait_kmcnt - 31"],
        "regs": NAMED | APERTURES,
        "hwreg": dict(kv.split("=") for kv in HWREG_RDNA4.split()),
        "enums": ENUMS_RDNA4,
        # code_lines: the instruction prefetch at a wave's launch, INST_PREF_SIZE.
        "desc": DESC.format(
            props="wavefront_size32=1@458+1", sgpr="next_free_sgpr=sgpr",
            own="workgroup_processor_mode=1@413+1 memory_ordered=1@414+1 forward_progress=1@415+1 "
                "round_robin_scheduling=0@405+1 -=code_lines@356+8"),
        "meta": META + " .wavefront_size=32 .workgroup_processor_mode=1",
    },
    "gfx942": CDNA | {"lds": 65536, "hazards": "cdna3", "e_flags": 0x54C, "cus": 304, "chip_lds": 65536},
    "gfx950": CDNA | {"lds": 163840, "hazards": "cdna4", "e_flags": 0x54F, "cus": 256, "chip_lds": 163840},
}  # fmt: skip

# Ops the compiler leaves out: they reach registers or code by a number it cannot see, or
# another op does the same, or a kernel has no use for them.
LEFT_OUT = re.compile(
    r"^(tbuffer|image|export|v_interp|v_dual|ds_(direct|param|gws|bvh|append|consume|ordered)|s_atomic|s_scratch"
    r"|s_buffer_atomic|s_(setpc|swappc|call|rfe|set_gpr|setvskip|alloc_vgpr|cbranch_(cdbg|i_|g_|join))"
    r"|v_pipeflush|v_clrexcp|s_code_end)|movrel|swaprel|addtid|_fork|_sdwa$"
)
# Mnemonics of AMD's list that RDNA 4 assemblers spell otherwise.
RENAMED = {"gfx1201": "v_mov_b16_e64 v_swap_b16 s_waitcnt s_barrier_init s_barrier_join s_get_barrier_state"}

WIDTH = r"_(?P<bits>8|16|32|64|96|128|256|512)$"
FLOAT = ("F16", "BF16", "F32", "F64")
SHORT = ("VOP1", "VOP1_SDST", "VOP2", "VOPC", "VOP2_LIT")
TAKES = {
    "VGPR": "v", "VGPR_OR_LDS": "v", "SRC_VGPR": "v", "VGPR_OR_ACCVGPR": "va", "SRC_VGPR_OR_ACCVGPR": "va",
    "SRC_VGPR_OR_ACCVGPR_OR_CONST": "vac", "ACCVGPR": "a", "SRC_ACCVGPR": "a", "SRC": "vsck",
    "SRC_NOLDS": "vsck", "SRC_SIMPLE": "vsc", "SRC_NOLIT": "vsc", "SRC_VGPR_OR_INLINE": "vc", "SSRC": "sck",
    "SSRC_NOLIT": "sc", "SSRC_LANESEL": "sc0", "SSRC_BARRIER_ID": "c0", "SMEM_OFFSET": "si",
    "SMEM_OFFSET_NOK": "s", "SREG": "s", "SREG_NOVCC": "s", "SREG_M0": "s", "SREG_LITERAL": "sk", "SDST": "s",
    "LABEL": "l", "SIMM32": "k", "HWREG": "h",
}  # fmt: skip
UNITS = [
    (r"v_(mfma|smfmac|wmma|swmmac)_", "matrix"),
    ("v_", "valu"),
    (r"s_(load|store|buffer|prefetch|dcache|atc_probe|memtime|memrealtime)", "smem"),
    ("s_", "salu"),
    ("ds_", "ds"),
    ("(global|flat|scratch|buffer)_", "vmem"),
]
TRANS = r"v_(exp|log|rcp|rsq|sqrt|sin|cos|rcp_iflag|(exp|log)_legacy)_f\d+$"
PERMUTE = "ds_(b?permute|swizzle)"
MEM = "^(ds|global|flat|scratch|buffer|s)_"
RMW = r"^ds_(?!load|store|read|write|b?permute|swizzle|nop)"
FLAGS = {
    "branch": "s_c?branch", "always": "s_(branch|endpgm)", "end": "s_endpgm", "barrier": "s_barrier(_wait)?$",
    "wait": r"s_wait(cnt|_\w+cnt)", "nop": "[sv]_nop$", "load": MEM + r"(buffer_)?(load|read(?!lane))",
    "store": MEM + "(buffer_)?(store|write)", "atomic": "(global|flat|buffer)_atomic|" + RMW,
    "commutes": r"ds_(add|sub|min|max|and|or|xor)_[uib]\d+$", "lds": "ds_(?!b?permute|swizzle|nop)|.*_load_lds_",
    "flat": "global_|flat_|scratch_", "unordered": "s_(buffer_)?load|s_memtime|s_memrealtime|s_sendmsg_rtn",
    "crosslane": r"v_(mfma|smfmac|wmma|swmmac|permlane|readlane)|.*_dpp$|" + PERMUTE,
    "partial": r"v_writelane|.*(_d16|mixlo|mixhi)|.*_dpp$", "writesexec": "v_cmpx|s_.*(saveexec|wrexec)",
    "trans": TRANS, "scccompare": "s_cmpk?_|s_bitcmp",
    "scccarry": r"s_(add|sub)(_co|c|b)?(_ci)?_u32$|s_lshl\d_add_u32$", "sccselect": "s_cselect",
    "scccarryin": "s_(add|sub)(_co_ci|c|b)_u32$", "cmpx": "v_cmpx", "permlane": "v_permlane",
    "lane": "v_(read|readfirst|write)lane", "dot": r"v_dot\d+(c_|.*acc_)", "double": "v_(mfma|fma|fmac)_f64", "dpp": ".*_dpp$",
    "sgemm": "v_mfma_f32_.*_f32$", "halvespasses": "v_mfma_.*f8f6f4", "half": "v_fma_mix(lo|hi)|v_cvt_scalef32_sr_pk_fp4",
    "hwreg": "s_[gs]etreg", "divfmas": "v_div_fmas",
}  # fmt: skip
INT_TYPE = {"b": "b", "u": "u", "s": "i"}


def canon(m: str) -> str:
    """The name shared by the mnemonics that do the same on any target, dotted."""
    m = m.removesuffix("_e32").removesuffix("_e64")
    for old, new in [
        # CDNA's memory widths, D16 halves and LDS words.
        (r"_(u|s)byte", lambda k: f"_{INT_TYPE[k[1]]}8"),
        (r"_(u|s)short", lambda k: f"_{INT_TYPE[k[1]]}16"),
        ("_byte", "_b8"),
        ("_short", "_b16"),
        (r"_dword(?:x(\d+))?", lambda k: f"_b{32 * int(k[1] or 1)}"),
        (r"(ds)_(read|write)(2?)(st64)?", _lds),
        (r"_([uib]\d+)_d16(_hi)?$", r"_d16\2_\1"),
        ("^buffer_wbl2$", "global_wb"),
        ("^buffer_inv$", "global_inv"),
        # CDNA's atomics name no type: 32 bits, or 64 with _x2.
        (r"_atomic_([us]?)(add|sub|inc|dec|min|max|and|or|xor|swap|cmpswap)(_x2)?$", _atomic),
        # RDNA 4 names a carry, a number and a complement apart.
        (r"^v_(add|sub|subrev)_nc_", r"v_\1_"),
        (r"^s_(add|sub)_co_u32", r"s_\1_u32"),
        (r"^s_add_co_ci", "s_addc"),
        (r"^s_sub_co_ci", "s_subb"),
        (r"^v_add_co_ci", "v_addc_co"),
        (r"^v_(sub|subrev)_co_ci", lambda k: f"v_{k[1].replace('sub', 'subb')}_co"),
        (r"_num(_f\d+)", r"\1"),
        (r"^s_(and|or)_not1", r"s_\1n2"),
        (r"^s_ctz_i32", "s_ff1_i32"),
        ("cvt_pkrtz", "cvt_pk_rtz"),
    ]:
        m = re.sub(old, new, m)
    return m.replace("_", ".")


def _lds(k: re.Match) -> str:
    kind = "load" if k[2] == "read" else "store"
    return f"ds_{kind}" + ("_2addr" if k[3] else "") + ("_stride64" if k[4] else "")


def _atomic(k: re.Match) -> str:
    logical = k[2] in ("and", "or", "xor", "swap", "cmpswap")
    return f"_atomic_{k[2]}_" + ("b" if logical else INT_TYPE[k[1] or "u"]) + ("64" if k[3] else "32")


def moved(name: str) -> int:
    """The bytes a memory op moves per lane, or a scalar load in all."""
    sizes = re.findall(r"[.][bui](\d+)", canon(name)) or re.findall(r"f(\d+)", name) or ["32"]
    return int(sizes[0]) // 8


def passes(name: str) -> int:
    """The matrix pipeline's passes: by the output's rows, twice as many for the shapes CDNA 1 had."""
    shape = re.search(r"_(\d+)x\d+x(\d+)", name)
    if not shape or "wmma" in name or "swmmac" in name:
        return 0
    rows, depth = map(int, shape.groups())
    slow = "f8f6f4" in name or (depth <= 4 and (rows > 4 or "f64" in name) and "xf32" not in name)
    return {4: 2, 16: 4, 32: 8}[rows] * (2 if slow else 1)


def signs(t: str, name: str, field: str, fmt: str) -> str:
    """Whether a source takes ``n`` negation and ``m`` magnitude."""
    if "fma_mix" in name:
        return "nm"
    move = re.match(r"v_(mov|cndmask)_b", name) and field in ("src0", "src1")
    if fmt.removeprefix("FMT_NUM_") not in FLOAT and not move:
        return ""
    if t == "gfx1201":
        no = re.search(r"cvt_(pk|sr)_b?fp?8_", name)
    else:
        second = field != "src0" and re.search("cmpx?_class_f16|ldexp_f16", name)
        no = second or "_pk32_" in name or "_2xpk16_" in name or name == "v_mov_b32"
    return "" if no else "n" if "dot2" in name else "nm"


def bits(*los: int | None) -> str:
    """A list field's bits, one a place, ``x`` for one that must be 0."""
    return ",".join("x" if lo is None else f"{lo}+1" for lo in los)


def modifiers(t: str, cls: str, name: str, n: int, w: dict, dst: str) -> list[str]:
    """The fields an op of ``n`` sources takes beside its operands; ``w`` places the class's bits."""

    def at(f: str) -> str:
        return f"{w[f]['lo']}+{w[f]['hi'] - w[f]['lo'] + 1}"

    rdna = t == "gfx1201"
    kind = "atomic" if "atomic" in name else "store" if "store" in name else "load"
    hints = [f"th:={kind}:52+3", "scope:=scope:50+2"]
    if cls in ("VGLOBAL", "VFLAT", "VSCRATCH"):
        return ([] if n == 0 else ["offset:i:72+24"]) + (hints if n else hints[1:])
    if cls == "VBUFFER":
        return ["offen:flag:62+1", "idxen:flag:63+1", "offset:u:72+23", *hints]
    if cls == "SMEM" and rdna:
        return ["th:=load:23+2", "scope:=scope:21+2"] if n else []
    if cls in ("GLOBAL", "SCRATCH", "FLAT", "MUBUF"):
        out = ["offen:flag:12+1", "idxen:flag:13+1"] if cls == "MUBUF" else []
        out += ["offset:u:0+12"] if cls in ("FLAT", "MUBUF") else ["offset:i:0+13"]
        return (out if n else []) + [f"{f}:flag:{at(f)}" for f in ("sc0", "sc1", "nt")]
    if cls == "DS":
        two = re.search("2addr|(read|write|wrxchg)2|2st64", name)
        out = ["offset0:u:0+8", "offset1:u:8+8"] if two else ["offset:u:0+16"]
        return out if n else []
    if cls.endswith("DPP16"):
        fi = ["fi:on:50+1"] if rdna else []
        return ["dpp!:=dpp:40+9", "row_mask:hex:60+4", "bank_mask:hex:56+4", "bound_ctrl:on:51+1", *fi]
    if cls == "VOP3P_MFMA":
        if "f64" in name:
            return ["cbsz:u:8+3", "abid:u:11+4", "neg:list:" + bits(61, 62, 63)]
        abid = [] if "f8f6f4" in name else ["abid:u:11+4"]
        return ["cbsz:u:8+3", *abid, *([] if "smfmac" in name else ["blgp:u:61+3"])]
    if cls == "VOP3PX2":
        lo, hi = w["opsel"]["lo"], w["opsel_hi"]["lo"]
        sel = ["op_sel:list:" + bits(lo, lo + 1, lo + 2)]
        sel += ["op_sel_hi:list:" + bits(hi, hi + 1, w["opsel_hi2"]["lo"])]
        return [*sel, f"cbsz:u:{at('cbsz')}", f"blgp:u:{at('blgp')}"]
    if cls == "VOP3P":
        return _packed(name, n)
    if cls in ("VOP3", "VOP3_SDST", "VOP3SD"):
        return _vop3(rdna, cls, name, n, dst)
    return []


def _packed(name: str, n: int) -> list[str]:
    """Which halves and signs a packed op's lists choose, source by source."""
    integer = re.search(r"_i?u[48]", name)
    clamp = ["clamp:flag:15+1"]
    if "accvgpr" in name:
        return []
    low, high = [[lo + i if i < n else None for i in range(4)] for lo in (61, 8)]
    half = [11 + i if i < n else None for i in range(4)]
    half_hi = [(59, 60, 14)[i] if i < n else None for i in range(4)]
    sel = ["op_sel:list:" + bits(*half), "op_sel_hi:list:" + bits(*half_hi)]
    if "fma_mix" in name:
        return sel + clamp
    if re.match(r"v_(wmma|swmmac)", name) and integer:
        return ["neg_lo:list:" + bits(61, 62, None, None)] + clamp
    neg = [low, high]
    if re.match(r"v_(wmma|swmmac|dot4_f32)", name):
        data8 = re.search(r"_b?fp?8", name)
        kept = {2} if data8 else {0, 1, 2}
        kept -= {2} if "swmmac" in name else set()
        neg = [[x if i in kept else None for i, x in enumerate(p)] for p in neg]
        sel, clamp = [], []
    elif integer or name.startswith("v_dot") and "f32_" not in name:
        sel = []
    neg = [f"{f}:list:" + bits(*p) for f, p in zip(("neg_lo", "neg_hi"), neg, strict=True) if any(p)]
    return sel + neg + clamp


def _vop3(rdna: bool, cls: str, name: str, n: int, dst: str) -> list[str]:
    clamp = ["clamp:flag:15+1"]
    if rdna:
        if re.search(r"cvt_f32_b?fp?8", name):
            return ["byte_sel:u:12+1,11+1"]
        if re.search(r"cvt_pk_b?fp?8_f32", name):
            return ["op_sel:list:" + bits(None, None, 14)]
        if re.search(r"cvt_pk_f32_b?fp?8", name):
            return ["op_sel:list:" + bits(11, None)]
        if re.search(r"permlanex?16_b32", name):  # (fetch inactive lanes, bound them)
            return ["op_sel:list:" + bits(11, 12)]
        number = r"(?!s_|cmp|dot2|.*(b?fp?8))\w*_f(16|32|64)"
        wrap = r"(add|sub|subrev)_(co|nc)_[iu]\d+$|(mad|mqsad|msad|qsad|sad)_|align|(max3|med3|min3)_[iu]16"
        return clamp if re.match(rf"v_({number}|{wrap}|mul_(i32_i|u32_u)24)", name) else []
    if "bitop3" in name:
        table = ["bitop3:u:61+3,8+3,59+2"]
        return table + (["op_sel:list:" + bits(11, 12, 13, 14)] if "b16" in name else [])
    if "_swap_" in name:
        return ["bound_ctrl:on:12+1", "fi:on:11+1"]
    exact = r"cvt_scalef32|ashr_pk|cvt_sr_b?f16|prng|readlane|writelane|permlane"
    sixteen = r"_([iu]16|f16)(_[iu]16)?$"
    half = re.match(rf"v_((mad|(max|med|min)3|fma|div_fixup|pack_b32|cvt_pknorm)\w*{sixteen}|(add|sub)_i16)", name)
    half = half or re.match(r"v_(align(bit|byte)|ashr_pk|pk_fmac|cvt_(pk_b?fp?8|sr|scalef32)(?!.*(_pk32_|2xpk16)))", name)
    four = re.search(r"cvt_sr_b?fp?8|scalef32_pk_fp4_b?f16", name)
    out = ["op_sel:list:" + bits(*(range(11, 15) if four else [*range(11, 11 + n), 14]))] if half else []
    if not re.search(exact, name):
        out += clamp + (["omod:=omod:59+2"] if dst in FLOAT else [])
    return out


class Table:
    """One target's table."""

    def __init__(self, t: str, data: Path) -> None:
        isa = json.loads((data / t / "isa_tables.json").read_text())
        self.t, self.facts = t, TARGETS[t]
        self.bits = {c["class"]: c for c in isa["encodings"]}
        self.isa = {o["mnemonic"]: o for o in isa["ops"]}
        self.rows = json.loads((data / t / "operand_table.json").read_text())
        self.classes: dict[tuple, str] = {}
        self.names: dict[str, tuple] = {}

    def fields(self, cls: str) -> dict:
        """A class's bit fields by name."""
        return {f["name"]: f for f in self.bits[cls]["fields"]}

    def cls(self, cls: str, name: str, mods: list[str], places: list[str], extra: dict, ops: int) -> str:
        """The class with exactly these fields, named by them."""
        w = self.fields(cls)
        valu = cls.startswith("VOP")
        base = sum(f["value"] << f["lo"] for f in w.values())
        for f, v in extra.items():
            base += (v - w[f]["value"]) << w[f]["lo"]
        if cls.startswith("VOP3P") and "fma_mix" in name:
            base &= ~(3 << 59 | 1 << 14)
        lit = cls + "_LIT" in self.bits
        bus = self.facts["bus"] if valu else 0
        if bus == 2 and re.match(r"v_(lshl|lshr|ashr)rev_[bi]64", name):
            bus = 1
        half = self.t == "gfx1201" and cls.removesuffix("_DPP16") in SHORT
        head = (cls, base, lit, bus, half, tuple(mods), ops == 0)
        tag = ".".join([cls, *(m.split(":")[0].rstrip("!") for m in mods)])
        if head not in self.classes:
            while tag in self.names:
                tag += "'"
            self.classes[head] = tag
            self.names[tag] = (head, {})
        used = self.names[self.classes[head]][1]
        for p in places:
            used.setdefault(p.split(":")[0], p)
        return self.classes[head]

    def register(self, cls: str, field: str) -> str:
        """A register field and the bits a register in it sets."""
        w = self.fields(cls)
        f = w[field]
        kind = {"vgpr": "v", "src": "x"}.get(f["kind"], "s")
        out = [field, kind, f"{f['lo']}+{f['hi'] - f['lo'] + 1}"]
        out += {"sbase": ["/2"], "srsrc": ["/4"]}.get(f["kind"], [])
        source = re.fullmatch(r"v?src([012])", field)
        if source and "acc_cd" not in w:
            i = int(source[1])
            if "src0_neg" in w:
                out += [f"-{w[f'src{i}_neg']['lo']}", f"|{w[f'src{i}_abs']['lo']}"]
            elif "neg" in w:
                magnitude = w.get("abs") or w.get("neg_hi")
                out += [f"-{w['neg']['lo'] + i}"] + ([f"|{magnitude['lo'] + i}"] if magnitude else [])
        if "acc_cd" in w and field in ("vdst", "src2"):
            out.append(f"^{w['acc_cd']['lo']}")
        elif "acc_cd" in w and field in ("src0", "src1"):
            out.append(f"^{w['acc']['lo'] + int(field[-1])}")
        elif "acc" in w and field in ("vdst", "data", "data0", "data1", "vdata"):
            out.append(f"^{w['acc']['lo']}")
        if cls in ("SCRATCH", "VSCRATCH") and field in ("addr", "vaddr"):
            out.append(f"@{w['sve']['lo']}")
        return ":".join(out)

    def encodings(self, row: dict, name: str) -> list[tuple[str, dict, list[str]]]:
        """The (class, opcode, places) a row is encoded as."""
        enc, types = row["encoding"], [s[0][4:] for s in row["slots"]]
        dpp = enc.endswith("_DPP") or enc.endswith("DPP16")
        base = re.sub("_(dpp|e32|e64)$", "", name)
        long = enc in ("ENC_VOP3", "VOP3_SDST_ENC")
        op = self.isa.get(base + ("_e64" if long else "_e32")) or self.isa.get(base)
        if op is None or (dpp and op["class"] not in ("VOP1", "VOP2")):
            return []
        have, cls = {o["field"] for o in op["operands"]}, op["class"]
        order = "sdst vdst vdata sdata addr vaddr vsrc data data0 data1 rsrc srsrc saddr sbase src0 ssrc0 vsrc1 " \
            "src1 ssrc1 src2 soffset scale_src0 scale_src1 simm16"  # fmt: skip
        if cls == "VOP3SD":
            order = "vdst sdst src0 src1 src2"
        if name.startswith("s_setreg"):
            order = "simm16 sdst"
        returns = "w" in (row["roles"] or [""])[0]
        fields = [f for f in order.split() if f in have and (f != "vdst" or returns)]
        if "lds" in enc:
            fields.remove("vdata")
        if "prefetch" in name:
            fields = [f for f in ("sbase", "ioffset", "soffset", "sdata") if f in have]
        places = []
        for ty in types:
            fixed = {"VCC": "=vcc", "SIMM32": "literal"}.get(ty)
            places.append(fixed or fields.pop(0))
        if dpp:
            cls += "_DPP16"
            places = ["vsrc0" if p == "src0" else p for p in places]
        if "SMEM_OFFSET" in types and "sbase" in have:
            i = types.index("SMEM_OFFSET")
            return [(c, op, places[:i] + [p]) for c, p in self.offsets(cls)]
        return [(cls, op, places)]

    def offsets(self, cls: str) -> list[tuple[str, str]]:
        """The classes of a scalar load, by where its offset is."""
        return [(cls + v, "soffset" if v != "+imm" else "offset") for v in ("+imm", "+reg", "+both")]

    def scalar_offset(self, variant: str) -> tuple[list[str], dict, str]:
        """(modifiers, set bits, the operand's field) of a scalar load whose offset is an immediate, a
        register, or a register and the ``offset`` field.
        """
        if self.t == "gfx1201":
            reg = "soffset:s:57+7"
            where = {"imm": ([], "ioffset:i:32+24"), "reg": (["offset:i:32+24"], reg)}.get(variant)
            return (where[0], {}, where[1]) if where else ([], {}, "")
        if variant == "both":
            return ["offset!:i:32+21"], {"imm": 1, "soffset_en": 1}, "soffset:s:57+7"
        return [], {"imm": int(variant == "imm")}, {"imm": "ioffset:i:32+21", "reg": "soffset:s:32+7"}[variant]

    def immediate(self, cls: str, field: str, ty: str) -> str:
        """The field of an operand that is no register."""
        f = self.fields(cls).get(field) or {"lo": 32, "hi": 63}
        wide = {"literal": 32, "SIMM5": 5, "SIMM8": 7}.get(ty, f["hi"] - f["lo"] + 1)
        kind = "i" if ty in ("SIMM24", "LABEL") else "w" if ty in ("SIMM16", "SIMM32") else "u"
        kind = "u" if cls == "SOPP" and self.t == "gfx1201" and kind == "w" else kind
        return f"{field}:{kind}:{f['lo']}+{wide}"

    def slot(self, name: str, row: dict, i: int, op: dict, cls: str, place: str) -> tuple[str, str, str]:
        """(role, number and bits, takes) of a row's operand."""
        ty, size = row["slots"][i][0][4:], str(row["slots"][i][1])
        role = row["roles"][i]
        of = {o["field"]: o["format"] for o in op["operands"]}
        field = place.replace("vsrc", "src")
        fmt = of.get(place) or of.get(field) or of.get("src0", "")
        takes = "s" if ty == "VCC" else TAKES.get(ty, "i")
        short = fmt.removeprefix("FMT_NUM_")
        num = "f" if short in ("F16", "F32", "F64") else "p" if short.startswith("PK") else "i"
        num = {"U64": "u", "B64": "u", "M64": "u", "I64": "s"}.get(short, num)
        if short in ("BF8", "FP8", "BF16") or "f8f6f4" in name or "fma_mix" in name:
            num = "p"
        if "fma_mix" in name:
            takes = takes.replace("k", "")
        if name == "v_pk_fmac_f16" and self.t == "gfx1201":
            takes = takes.replace("ck", "")  # its short form reads a constant as no other op does
        if cls.endswith("DPP16") and "v" in takes:
            takes = "v"
        signed = "fma_mix" in name or not cls.startswith("VOP3P")
        if field in ("src0", "src1", "src2") and "r" in role and signed:
            takes += signs(self.t, name, field, fmt)
        if place in ("addr", "vaddr") and row["encoding"] in ("ENC_VGLOBAL", "ENC_FLAT_GLBL"):
            size = "64/32@saddr"
        if place in ("saddr", "addr", "vaddr") and re.search("GLBL|GLOBAL|SCRATCH", row["encoding"]):
            takes += "" if place != "saddr" and "SCRATCH" not in row["encoding"] else "o"
        if place == "vaddr" and re.search("BUF", row["encoding"]):
            size, takes = "0/32/32/64@idxen+offen", takes + "o"
        if "f8f6f4" in name and place in ("src0", "src1"):
            size = "256/256/192/192/128/256/256/256@" + ("cbsz" if place == "src0" else "blgp")
        # An op that writes part of a register keeps the rest: that is `partial`, no read.
        accumulates = re.match(r"v_(pk_)?(fmac|dot\d+c|dot.*acc|smfmac|swmmac|swap|permlane.*swap)", name)
        if name.startswith("v_") and i == 0 and "w" in role:
            role = "rw" if accumulates else "w"
        return role, num + size, takes

    def op(self, name: str, rows: list[dict]) -> str | None:
        """An op's line, from its rows: one for each spelling of one encoding."""
        encodings, slots = [], []
        returns = rows[0]["mnemonic"].endswith("+rtn")
        for row in rows:
            for variant, op, places in self.encodings(row, row["mnemonic"].removesuffix("+rtn")):
                cls, _, offset = variant.partition("+")
                n = len(places)
                dst = next((o["format"][8:] for o in op["operands"] if o["field"] == "vdst"), "")
                sources = sum("src" in p for p in places)
                mods = modifiers(self.t, cls, name, sources if cls.startswith("VOP") else n, self.fields(cls), dst)
                extra, fields = {}, []
                if offset:
                    more, extra, place = self.scalar_offset(offset)
                    if not place:
                        continue
                    mods, places = mods + more, places[:-1] + [place.split(":")[0]]
                    fields.append(place)
                if "atomic" in name and (returns or (places and places[0] == "vdst")):
                    mods = [m.replace("sc0:", "sc0!:").replace("th:=atomic", "th!:=return") for m in mods]
                elif "atomic" in name:
                    mods = [m for m in mods if not m.startswith("sc0")]
                if self.t != "gfx1201" and cls == "SMEM" and n:
                    mods.append("glc:flag:16+1")
                if "lds" in row["encoding"].split():
                    extra["lds"] = 1
                if cls == "VBUFFER":
                    extra["format"] = 1  # what LLVM writes: an untyped op reads no format
                if cls.endswith("DPP16"):
                    extra |= {"src0": 250, "row_mask": 15, "bank_mask": 15}
                if n == 0 and cls in ("SMEM", "MUBUF", "GLOBAL"):
                    extra |= {f: 0 for f in ("soffset", "saddr") if f in self.fields(cls)}
                if name == "s_wait_alu" and n == 0:
                    extra["simm16"] = 0xFF9F
                    mods = [f"depctr_{f}" for f in ("sa_sdst:count:0+1", "va_vcc:count:1+1", "vm_vsrc:count:2+3",
                            "hold_cnt:count:7+1", "va_ssrc:count:8+1", "va_sdst:count:9+3", "va_vdst:count:12+4")]  # fmt: skip
                if name == "s_waitcnt" and n == 0:
                    extra["simm16"] = 0xCF7F
                    mods = ["vmcnt:count:0+4,14+2", "expcnt:count:4+3", "lgkmcnt:count:8+4"]
                if cls == "VOP3_SDST" and "cmpx" in name and self.t == "gfx1201":
                    extra["vdst"] = 126
                for i, p in enumerate(places):
                    ty = row["slots"][i][0][4:]
                    if p[0] == "=" or any(f.startswith(p + ":") for f in fields):
                        continue
                    raw = p == "literal" or set(TAKES.get(ty, "i")) <= set("ilhk")
                    fields.append(self.immediate(cls, p, ty) if raw else self.register(cls, p))
                tag = self.cls(cls, name, mods, fields, extra, n)
                encodings.append((self.bits[cls]["bytes"], f"{tag}:{op['opcode']}:{','.join(places)}"))
                here = [self.slot(name, row, i, op, cls, p) for i, p in enumerate(places)]
                slots = here if not slots else [
                    (a[0], b[1], "".join(c for c in "vsackilho0nm" if c in a[2] + b[2]))
                    for a, b in zip(slots, here, strict=True)]  # fmt: skip
        if not encodings:
            return None
        encodings.sort(key=lambda e: e[0])
        unit = next(u for p, u in UNITS if re.match(p, name))
        flags = [f for f, p in FLAGS.items() if re.match(p, name)]
        if unit == "valu" and slots and slots[0][0] != "r" and slots[0][1][1:] == "16" and "v" in slots[0][2]:
            flags += ["partial"] * ("partial" not in flags)
        if rows[0]["encoding"].endswith(" lds"):
            flags.append("lds")
        facts = {}
        writes = bool(slots) and "w" in slots[0][0]
        if counter := self.counter(name, unit, flags, writes or returns):
            facts["counter"] = counter
        if unit in ("smem", "vmem", "ds"):
            facts["bytes"] = moved(name)
        if passes(name):
            facts["passes"] = passes(name)
        for key, names in (("reads", rows[0]["uses"]), ("writes", rows[0]["defs"])):
            wide = self.facts["wave"] // 32
            cells = [f"{NAMED[r]}+{wide if r in ('vcc', 'exec', 'vcc_lo', 'exec_lo') else 1}" for r in names]
            if cells:
                facts[key] = ",".join(cells)
        dotted = canon(name)
        words = ["op", name, "-" if dotted == name.replace("_", ".") else dotted, ",".join([unit, *flags])]
        words += [":".join(s) for s in slots] + ["|", *(e[1] for e in encodings), "|"]
        return " ".join(words + [f"{k}={v}" for k, v in facts.items()])

    def counter(self, name: str, unit: str, flags: list[str], returns: bool) -> str | None:
        """The counter an op counts on."""
        if self.t != "gfx1201":
            return {"vmem": "vm", "ds": "lgkm", "smem": "lgkm"}.get(unit)
        if unit == "vmem":
            return "store" if "store" in flags or ("atomic" in flags and not returns) else "load"
        return "km" if name.startswith("s_sendmsg_rtn") else {"ds": "ds", "smem": "km"}.get(unit)

    def text(self) -> str:
        """The whole table."""
        groups: dict[tuple, list] = {}
        renamed = RENAMED.get(self.t, "").split()
        for row in self.rows:
            m, _, rtn = row["mnemonic"].partition("+")
            bare_wait = m.startswith("s_wait") and row["count"] == 0 and m not in ("s_waitcnt", "s_wait_alu")
            if LEFT_OUT.search(m) or m in renamed or bare_wait:
                continue
            groups.setdefault((re.sub("_e(32|64)$", "", m), row["count"], rtn, "lds" in row["encoding"]), []).append(row)
        ops = [line for key, rows in sorted(groups.items()) if (line := self.op(key[0], rows))]
        f = self.facts
        words = ["target", self.t, *(f"{k}={v}" for k, v in f.items() if not isinstance(v, (dict, list)) and k not in ("desc", "meta"))]
        out = [" ".join(words)]
        out += [f"counter {c}" for c in f["counters"]]
        wide = {"vcc": 2, "exec": 2} if f["wave"] == 64 else {}
        out += [f"reg {n} {c} {2 if n.startswith('src_') else wide.get(n, 1)}" for n, c in f["regs"].items()]
        out += [f"hwreg HW_REG_{n} {i}" for n, i in f["hwreg"].items()]
        out += [f"enum {n} {v}" for n, v in f["enums"].items()]
        out += ["desc " + " ".join(f["desc"].split()), "meta " + " ".join(f["meta"].split())]
        for tag, ((cls, base, lit, bus, half, mods, _), used) in sorted(self.names.items()):
            facts = [f"op={self.fields(cls)['op']['lo']}"] + ["literal=1"] * lit + [f"bus={bus}"] * (bus > 0) + ["half=1"] * half
            fields = [":".join(x.split(":")) for x in used.values()]
            out.append(" ".join(["class", tag, str(self.bits[cls]["bytes"]), f"{base:#x}", *facts, *fields, *mods]))
        return "\n".join(out + ops) + "\n"


if __name__ == "__main__":
    for target in TARGETS:
        path = Path(__file__).parents[1] / "tables" / f"{target}.txt"
        path.parent.mkdir(exist_ok=True)
        path.write_text(Table(target, Path(sys.argv[1])).text())

"""Writes ``tables/<target>.rs``: a line for every instruction of a target.

    uv run tools/tables.py DATA        # DATA/<target>/{isa_tables,operand_table}.json

DATA holds AMD's machine-readable ISA as JSON: encoding classes with their bit fields, opcodes, and
each instruction's operands. What it lacks is stated here, by name; no other code knows a name. What
the lines are made of is at the end of ``core/src/table.rs``.
"""

from __future__ import annotations

import json
import re
import sys
from itertools import chain, pairwise, product
from pathlib import Path

RDNA, CDNA = "gfx12", "gfx9"

# Ops only code from elsewhere has. They reach registers or code by a number the compiler cannot
# see, or LDS and memory at once, on two counters, or only graphics, traps and the like use them.
FOREIGN = (
    "flat_|tbuffer_|v_dual_|ds_(gws|bvh|append|consume|ordered)|s_scratch"
    "|s_(setpc|swappc|call|rfe|set_gpr|setvskip|alloc_vgpr|cbranch_(cdbg|i_|g_|join)|atc_probe)"
    "|v_(mov|swap)_b16"  # of halves, which LLVM names `v1.h`
    "|s_clause|s_code_end|v_(nop_dpp|pipeflush|clrexcp)|.*(movrel|swaprel|addtid|_sdwa)"
)
UNITS = [
    ("Matrix", "v_(mfma|smfmac|wmma|swmmac)"),
    ("Valu", "v_"),
    ("Smem", "s_(load|store|atomic|buffer|prefetch|dcache|memtime|memrealtime)"),
    ("Salu", "s_"),
    ("Ds", "ds_"),
    ("Vmem", ""),
]
PERMUTE = "ds_(b?permute|swizzle)"
NO_LDS = "b?permute|swizzle|nop|gws"  # ds_ ops that touch none
# Those that only a gfx1201 was seen to do.
MEASURED = ("MaskOfM0", "SecondMoves")
FLAGS = {
    "Foreign": FOREIGN,
    "Branch": "s_(c?branch|call|setpc)",
    "Always": "s_(branch|endpgm|setpc)",
    "End": "s_endpgm",
    "Barrier": "s_barrier(_wait)?$",
    "Wait": r"s_wait(cnt|_\w+cnt|_idle)",
    "Nop": "[sv]_nop$",
    "Clause": "s_clause$",
    "AnyClause": "s_(nop|delay_alu|setprio|version|icache_inv)$|s_wait_",
    "NoClause": "s_dcache|v_(?!mfma).*_f64",
    "Load": "(ds|global|flat|scratch|t?buffer|s|s_buffer)_(load|read(?!lane))",
    "Store": "(ds|global|flat|scratch|t?buffer|s|s_buffer)_(store(?!xchg)|write)",
    "Atomic": f"(global|flat|buffer|s|s_buffer)_atomic|ds_(?!load|store(?!x)|read|write|{NO_LDS})",
    "FloatAtomic": r"(global|flat|buffer)_atomic_\w*_(num_)?(b?f16|f32|f64)$",
    "ByDescriptor": "s_buffer_",
    "Lds": rf"ds_(?!{NO_LDS})|.*_load_lds_|.*\+lds",
    "Stride64": r"ds_\w+(st64|stride64)_",
    "Flat": "global_|flat_|scratch_",
    "Unordered": "s_(buffer_)?(load|atomic)|s_memtime|s_memrealtime|s_sendmsg_rtn",
    "CrossLane": f"v_(mfma|smfmac|wmma|swmmac|permlane|readlane)|.*_dpp$|{PERMUTE}",
    "Partial": "v_writelane|v_permlanex?16_(?!swap)|.*(_d16|mixlo|mixhi)|.*_dpp$|v_(?!cmp).*_sdwa$",
    "WritesExec": "v_cmpx|s_.*(saveexec|wrexec)",
    "Trans": r"v_(exp|log|rcp|rsq|sqrt|sin|cos|rcp_iflag|(exp|log)_legacy)_f\d+$",
    "ScalarTrans": "v_s_",
    "SccCompare": "s_cmpk?_|s_bitcmp",
    "SccCarry": r"s_(add|sub)(_co|c|b)?(_ci)?_u32$|s_lshl\d_add_u32$",
    "SccCarryIn": "s_(add|sub)(_co_ci|c|b)_u32$",
    "Cmpx": "v_cmpx",
    "Permlane": "v_permlane",
    "Lane": "v_(read|readfirst|write)lane",
    "Dot": "v_dot",
    "Double": "v_(mfma|fma|fmac)_f64",
    "Dpp": ".*_dpp$",
    "MaskOfM0": r"v_(cndmask_b32|(add|sub|subrev)_co_ci_u32)(_e64)?(_dpp)?$",
    "SecondMoves": r"v_subrev_(nc|co|co_ci)_u32(_e64)?_dpp$",
    "Sgemm": "v_mfma_f32_.*_f32$",
    "HalvesPasses": "v_mfma_.*f8f6f4",
    "Half": "v_fma_mix(lo|hi)|v_cvt_scalef32_sr_pk_fp4",
    "Indexes": "s_set_gpr_idx_on",
    "Skips": "s_setvskip",
    "HwReg": "s_[gs]etreg",
    "IfZero": "s_cbranch_(scc0|vccz|execz)$",
    "PerWave": "s_(getreg|memtime|memrealtime|sendmsg_rtn)",
    "DivFmas": "v_div_fmas",
}
# What an op makes of its operands, as `Calc` spells it: by their places, or `#` and a constant.
CALCS = [
    ("[sv].mov.b32", "Copy", "1"),
    ("v.readfirstlane.b32", "First", "1"),
    ("s.mov.b64|s.and.b64|s.and.saveexec.b(32|64)", "Masks", ""),
    ("s.cselect.b32|v.cndmask.b32", "Pick", "1 2"),
    ("[sv].add.[ui]32", "Add", "1 2"),
    ("v.add3.u32", "Add", "1 2 3"),
    ("[sv].sub.[ui]32", "Sub", "1 2"),
    ("v.subrev.[ui]32", "Sub", "2 1"),
    ("s.lshl.b32", "ShlAdd", "1 2"),
    ("v.lshlrev.b32", "ShlAdd", "2 1"),
    (r"s.lshl(\d).add.u32", "ShlAdd", r"1 #\1 2"),
    ("v.lshl.add.u32", "ShlAdd", "1 2 3"),
    ("v.add.lshl.u32", "AddShl", "1 2 3"),
    ("s.mul.i32|v.mul.lo.u32", "Mul", "1 2"),
    ("v.mul.u32.u24", "Mul24", "1 2"),
    ("v.mad.u32.u24", "Mul24", "1 2 3"),
    ("s.lshr.b32", "Shr", "1 2"),
    ("v.lshrrev.b32", "Shr", "2 1"),
    ("[sv].and.b32", "AndOr", "1 2"),
    ("v.and.or.b32", "AndOr", "1 2 3"),
    ("v.lshl.or.b32", "ShlOr", "1 2 3"),
    ("[sv].or.b32", "Or", "1 2"),
    ("v.or3.b32", "Or", "1 2 3"),
    ("[sv].xor.b32", "Xor", "1 2"),
    ("[sv].min.u32", "Min", "1 2"),
    ("[sv].max.u32", "Max", "1 2"),
    ("v.bfe.u32", "Bits", "1 2 3"),
    ("s.bfe.u32", "PackedBits", "1 2"),
    ("v.cmp.lt.([iu])32", r"Less(\1)", "1 2"),
    ("v.cmp.le.([iu])32", r"LessEqual(\1)", "1 2"),
    ("v.cmp.gt.([iu])32", r"Less(\1)", "2 1"),
    ("v.cmp.ge.([iu])32", r"LessEqual(\1)", "2 1"),
    ("v.cmp.eq.([iu])32", r"Equal(\1)", "1 2"),
    ("s.cmp.lt.([iu])32", r"Less(\1)", "0 1"),
    ("s.cmp.le.([iu])32", r"LessEqual(\1)", "0 1"),
    ("s.cmp.gt.([iu])32", r"Less(\1)", "1 0"),
    ("s.cmp.ge.([iu])32", r"LessEqual(\1)", "1 0"),
    ("s.cmp.eq.([iu])32", r"Equal(\1)", "0 1"),
    ("s.cmp.lg.([iu])32", r"Unequal(\1)", "0 1"),
]
# Ops that also read what they write.
ACCUMULATES = r"v_(pk_)?(fmac|dot\d+c|dot.*acc|smfmac|swmmac|swap|permlane.*swap)"

# The fields an op takes beside its operands: of every line whose target, classes and op match.
# The op is its name, `+rtn` if it returns the old value, and `>` its result's format. A list gives
# its bits source by source, `_` where one must be 0, `>` before the result's.
FLAT, BUFFER = "VGLOBAL|VFLAT|VSCRATCH", "VBUFFER"
DWORDS2 = ".*(2addr|(read|write|wrxchg)2)"
SMALL = r"v_(?!cmp|dot2|.*b?fp?8)"
CLAMP, SCALE = 'bits("clamp", Flag, 15, 1)', 'bits("omod", OMOD, 59, 2)'
HALVES = "op_sel 11 12 13 >14"
FIELDS = [
    (RDNA, FLAT, "(?!.*(inv|wb))", 'bits("offset", Signed, 72, 24)'),
    (RDNA, BUFFER, "", 'bits("offen", Flag, 62, 1)', 'bits("idxen", Flag, 63, 1)',
        'bits("offset", Unsigned, 72, 23)'),
    (RDNA, f"{FLAT}|{BUFFER}", ".*_load|global_inv", 'bits("th", TH_LOAD, 52, 3)'),
    (RDNA, f"{FLAT}|{BUFFER}", ".*_store", 'bits("th", TH_STORE, 52, 3)'),
    (RDNA, f"{FLAT}|{BUFFER}", r".*_atomic(?!.*\+rtn)", 'bits("th", TH_ATOMIC, 52, 3)'),
    (RDNA, f"{FLAT}|{BUFFER}", r".*_atomic.*\+rtn", 'bits("th", TH_RETURN, 52, 3).must()'),
    (RDNA, f"{FLAT}|{BUFFER}", "", 'bits("scope", SCOPE, 50, 2)'),
    (RDNA, "SMEM", "(?!s_dcache)", 'bits("th", TH_LOAD, 23, 2)', 'bits("scope", SCOPE, 21, 2)'),
    (CDNA, "MUBUF", "(?!.*(inv|wb))", 'bits("offen", Flag, 12, 1)', 'bits("idxen", Flag, 13, 1)'),
    (CDNA, "MUBUF|FLAT", "(?!.*(inv|wb))", 'bits("offset", Unsigned, 0, 12)'),
    (CDNA, "GLOBAL|SCRATCH", "", 'bits("offset", Signed, 0, 13)'),
    (CDNA, "MUBUF", "(?!.*atomic)", 'bits("sc0", Flag, 14, 1)'),
    (CDNA, "MUBUF", r".*\+rtn", 'bits("sc0", Flag, 14, 1).must()'),
    (CDNA, "FLAT|GLOBAL|SCRATCH", "(?!.*atomic)", 'bits("sc0", Flag, 16, 1)'),
    (CDNA, "FLAT|GLOBAL|SCRATCH", r".*\+rtn", 'bits("sc0", Flag, 16, 1).must()'),
    (CDNA, "MUBUF", "", 'bits("sc1", Flag, 15, 1)'),
    (CDNA, "FLAT|GLOBAL|SCRATCH", "", 'bits("sc1", Flag, 25, 1)'),
    (CDNA, "FLAT|GLOBAL|SCRATCH|MUBUF", "", 'bits("nt", Flag, 17, 1)'),
    (CDNA, "MUBUF", r".*\+lds", 'bits("lds", Flag, 16, 1).must()'),
    (CDNA, "SMEM", "(?!s_(dcache|mem))", 'bits("glc", Flag, 16, 1)'),
    ("", "DS", f"(?!ds_nop|{DWORDS2})", 'bits("offset", Unsigned, 0, 16)'),
    ("", "DS", DWORDS2, 'bits("offset0", Unsigned, 0, 8)', 'bits("offset1", Unsigned, 8, 8)'),
    ("", ".*_SDWA.*", "", 'bits("src0_sel", SEL, 48, 3)', "sext 51 59"),
    ("", "VOP[2C]_SDWA.*", "", 'bits("src1_sel", SEL, 56, 3)'),
    ("", "VOP[12]_SDWA", "", 'bits("dst_sel", SEL, 40, 3)', 'bits("dst_unused", UNUSED, 43, 2)',
        'bits("clamp", Flag, 45, 1)', 'bits("omod", OMOD, 46, 2)'),
    # MFMA: a broadcast block of A, which one, a permutation of B; f64 forms negate instead.
    ("", "VOP3P_MFMA", "", 'bits("cbsz", Unsigned, 8, 3)'),
    ("", "VOP3P_MFMA", "(?!.*f8f6f4)", 'bits("abid", Unsigned, 11, 4)'),
    ("", "VOP3P_MFMA", "v_mfma_(?!f64)", 'bits("blgp", Unsigned, 61, 3)'),
    ("", "VOP3P_MFMA", "v_mfma_f64", "neg 61 62 63"),
    ("", "VOP3PX2", "", "op_sel 11 12 13", "op_sel_hi 59 60 14", 'bits("cbsz", Unsigned, 72, 3)',
        'bits("blgp", Unsigned, 125, 3)'),
    # The halves and signs of packed sources. A matrix op takes signs of floats of 16 bits and of C.
    (RDNA, "VOP3_SDST", "v_s_", CLAMP, SCALE),
    ("", "VOP3P", "v_(pk_|fma_mix)", "op_sel 11 12 13", "op_sel_hi 59 60 14"),
    (RDNA, "VOP3P", "v_dot2_f32", "op_sel 11 12 13", "op_sel_hi 59 60 14"),
    ("", "VOP3P", "v_(pk_|dot(?!4_f32))|v_wmma_.*f16>", "neg_lo 61 62 63", "neg_hi 8 9 10"),
    ("", "VOP3P", "v_(dot4_f32|wmma_.*b?fp?8>)", "neg_lo _ _ 63", "neg_hi _ _ 10"),
    ("", "VOP3P", "v_swmmac_.*f16>|v_s?wm.*_iu[48]>", "neg_lo 61 62 _"),
    ("", "VOP3P", "v_swmmac_.*f16>", "neg_hi 8 9 _"),
    (RDNA, "VOP3P", "v_swmmac_(?!.*x64_)", 'bits("index_key", Unsigned, 11, 1)'),
    ("", "VOP3P", "v_(pk_|dot(?!4_f32)|fma_mix)|.*_iu[48]>", CLAMP),
    (RDNA, "VOP3|VOP3SD", rf"{SMALL}\w*_f\d+", CLAMP),
    (RDNA, "VOP3|VOP3SD", r"v_(add|sub(rev)?)_(co|co_ci|nc)_[iu]\d+>|v_(max|med|min)3_[iu]16",
        CLAMP),
    (RDNA, "VOP3|VOP3SD", "v_(mad|m?q?sad|mqsad|align|mul_(i32_i|u32_u)24)(?!.*_f)", CLAMP),
    (RDNA, "VOP3", "v_cvt_f32_b?fp?8", 'pieces("byte_sel", Unsigned, &[(12, 1), (11, 1)])'),
    (RDNA, "VOP3", "v_cvt_pk_b?fp?8_f32", "op_sel _ _ _ >14"),
    (RDNA, "VOP3", "v_cvt_pk_f32_b?fp?8", "op_sel 11 >_"),
    (RDNA, "VOP3", "v_permlanex?16_b32", "op_sel 11 >12"),  # read inactive lanes, bound them
    (CDNA, "VOP3", "v_bitop3", 'pieces("bitop3", Unsigned, &[(61, 3), (8, 3), (59, 2)])'),
    (CDNA, "VOP3", "v_permlane.*_swap", 'bits("bound_ctrl", On, 12, 1)', 'bits("fi", On, 11, 1)'),
    (CDNA, "VOP3", r"v_(mad|(max|med|min)3|fma|div_fixup|pack_b32|cvt_pknorm)\w*_[iuf]16(_\w16)?>",
        HALVES),
    (CDNA, "VOP3", "v_((add|sub)_i16|align|ashr_pk|bitop3_b16|cvt_pk_b?fp?8)", HALVES),
    (CDNA, "VOP3", "v_cvt_(sr_b?f16|scalef32_(?!.*(pk32|2xpk16)|pk_fp4_b?f16))", HALVES),
    (CDNA, "VOP3", "v_cvt_(sr_b?fp?8|scalef32_pk_fp4_b?f16)", "op_sel 11 12 >13 >14"),
    (CDNA, "VOP3|VOP3SD|VOP3_SDST", "v_(?!cvt_(scalef32|sr_b?f16)|ashr_pk|prng|bitop3|.*lane)",
        CLAMP),
    (RDNA, "VOP3|VOP3SD", r"v_(?!dot|cvt_\w*_b?fp?8).*>B?F(16|32|64)", SCALE),
    (CDNA, "VOP3|VOP3SD", "v_(?!cvt_(scalef32|sr_b?f16)|bitop3).*>(PK2_)?B?F", SCALE),
    ("", "SOPP", r"s_wait_alu\(\)", 'bits("depctr_sa_sdst", Count, 0, 1)',
        'bits("depctr_va_vcc", Count, 1, 1)', 'bits("depctr_vm_vsrc", Count, 2, 3)',
        'bits("depctr_hold_cnt", Count, 7, 1)', 'bits("depctr_va_ssrc", Count, 8, 1)',
        'bits("depctr_va_sdst", Count, 9, 3)', 'bits("depctr_va_vdst", Count, 12, 4)'),
    (RDNA, "SOPP", r"s_waitcnt\(\)", 'bits("expcnt", Count, 0, 3)', 'bits("lgkmcnt", Count, 4, 6)',
        'bits("vmcnt", Count, 10, 6)'),
    (CDNA, "SOPP", r"s_waitcnt\(\)", 'pieces("vmcnt", Count, &[(0, 4), (14, 2)])',
        'bits("expcnt", Count, 4, 3)', 'bits("lgkmcnt", Count, 8, 4)'),
]  # fmt: skip
# Fields a class writes without being asked, where they are not AMD's defaults.
SETS = [
    ("", "SOPP", r"s_wait_alu\(\)", "simm16", 0xFF9F),  # counts at their most: waits for nothing
    (RDNA, "SOPP", r"s_waitcnt\(\)", "simm16", 0xFFF7),
    (CDNA, "SOPP", r"s_waitcnt\(\)", "simm16", 0xCF7F),
    ("", ".*_DPP16", "", "src0", 250),
    ("", ".*_DPP8", "", "src0", 233),
    ("", ".*_SDWA.*", "", "src0", 249),
    ("", "VOP[12]_SDWA", "", "dst_sel", 6),
    ("", ".*_SDWA.*", "", "src0_sel", 6),
    ("", "VOP[2C]_SDWA.*", "", "src1_sel", 6),
    ("", ".*_DPP16", "", "row_mask", 15),
    ("", ".*_DPP16", "", "bank_mask", 15),
    (RDNA, "VOP3_SDST", "v_cmpx", "vdst", 126),  # EXEC
    (RDNA, "VBUFFER", "", "format", 1),  # read by no untyped op, but what LLVM writes
    ("", "VOP3P", "v_fma_mix", "opsel_hi", 0),
    ("", "VOP3P", "v_fma_mix", "opsel_hi2", 0),
    ("", "SMEM|MUBUF|GLOBAL", r".*\(\)", "soffset", 0),
    ("", "GLOBAL", r".*\(\)", "saddr", 0),
]

# What a kind of operand takes, as `Takes` spells it.
TAKES = {
    "VGPR": "v", "VGPR_OR_LDS": "v", "SRC_VGPR": "v", "VGPR_OR_ACCVGPR": "va",
    "SRC_VGPR_OR_ACCVGPR": "va", "SRC_VGPR_OR_ACCVGPR_OR_CONST": "vac", "ACCVGPR": "a",
    "SRC_ACCVGPR": "a", "SRC": "vsck", "SRC_NOLDS": "vsck", "SRC_SIMPLE": "vsc", "SRC_NOLIT":
    "vsc", "SRC_VGPR_OR_INLINE": "vc", "SSRC": "sck", "SSRC_NOLIT": "sc", "SSRC_LANESEL": "sc0",
    "SSRC_BARRIER_ID": "c0", "SMEM_OFFSET": "si", "SMEM_OFFSET_NOK": "sz", "SREG": "s",
    "SREG_NOVCC": "s", "SREG_M0": "sz", "SREG_LITERAL": "sk", "SDST": "s", "VCC": "s", "LABEL":
    "l", "SIMM32": "k", "HWREG": "ih",
}  # fmt: skip
NUMS = [("B?FP?8|BF16|PK.*", "Packed"), ("F..", "Float"), ("I64", "SignExtended"), ("", "Int")]
NO_SIGNS = {  # float sources that take none all the same
    RDNA: r"v_cvt_(pk|sr)_b?fp?8_|v_ldexp_f16_dpp.*\bsrc1",
    CDNA: r"v_mov_b32|.*(_pk32_|_2xpk16_)|v_(cmpx?_class|ldexp)_f16.*\bsrc1",
}

# The order of an instruction's operands, by their fields. A returning atomic has its vdst.
ORDER = """simm16 vdst sdst vdata sdata addr vaddr vsrc data data0 data1 rsrc srsrc saddr sbase
    src0 ssrc0 vsrc1 src1 ssrc1 src2 soffset scale_src0 scale_src1""".split()

CANON = [
    # CDNA's memory widths, D16 halves and LDS words.
    (r"_([us])byte", lambda k: f"_{INT[k[1]]}8"),
    (r"_([us])short", lambda k: f"_{INT[k[1]]}16"),
    ("_byte", "_b8"),
    ("_short", "_b16"),
    (r"_dword(?:x(\d+))?", lambda k: f"_b{32 * int(k[1] or 1)}"),
    (r"^ds_(read|write)(2?)(st64)?", lambda k: "ds_" + {"read": "load", "write": "store"}[k[1]]
        + "_2addr" * bool(k[2]) + "_stride64" * bool(k[3])),
    (r"_([uib]\d+)_d16(_hi)?$", r"_d16\2_\1"),
    ("^buffer_wbl2$", "global_wb"),
    ("^buffer_inv$", "global_inv"),
    # CDNA's atomics name no type: 32 bits, or 64 with _x2.
    (r"_atomic_([us]?)(add|sub|inc|dec|min|max)(_x2)?$",
        lambda k: f"_atomic_{k[2]}_{INT[k[1] or 'u']}{64 if k[3] else 32}"),
    (r"_atomic_(and|or|xor|swap|cmpswap)(_x2)?$",
        lambda k: f"_atomic_{k[1]}_b{64 if k[2] else 32}"),
    # RDNA 4 names a carry, a number and a complement apart.
    (r"^v_(add|sub|subrev)_nc_", r"v_\1_"),
    (r"^s_(add|sub)_co_u32", r"s_\1_u32"),
    ("^s_add_co_ci", "s_addc"),
    ("^s_sub_co_ci", "s_subb"),
    ("^v_add_co_ci", "v_addc_co"),
    ("^v_sub(rev)?_co_ci", r"v_subb\1_co"),
    (r"_num((_rtn)?_f\d+)", r"\1"),
    ("^s_(and|or)_not1", r"s_\1n2"),
    ("^s_ctz_i32", "s_ff1_i32"),
    ("cvt_pkrtz", "cvt_pk_rtz"),
]  # fmt: skip
INT = {"u": "u", "s": "i"}


def canon(name: str) -> str:
    """The name shared by the mnemonics that do the same on any target, dotted."""
    for old, new in CANON:
        name = re.sub(old, new, name)
    return name.replace("_", ".")


def calc(name: str) -> str:
    """What the op makes of its operands, if the ranges follow it."""
    for ops, how, places in CALCS:
        if k := re.fullmatch(ops, canon(name)):
            how = k.expand(how).replace("(i)", "(TOP / 2)").replace("(u)", "(TOP)")
            of = [f"Just({p[1:]})" if p[0] == "#" else f"At({p})" for p in k.expand(places).split()]
            return f".calc({how}, [{', '.join((of + ['Just(0)'] * 3)[:3])}])"
    return ""


def moved(name: str) -> int:
    """The bytes a memory op moves per lane, or a scalar load in all."""
    if "_pk_" in name:
        return 4
    sizes = re.findall(r"[.][bui](\d+)", canon(name)) or re.findall(r"f(\d+)", name) or ["32"]
    return int(sizes[0]) // 8 * (2 if "_pk_" in name else 1)


def passes(name: str) -> int:
    """The matrix pipeline's passes: by the output's rows, and twice that for CDNA 1's."""
    shape = re.match(r"v_(?:mfma|smfmac)\w*?_(\d+)x\d+x(\d+)", name)
    if not shape:
        return 0
    rows, depth = map(int, shape.groups())
    slow = "f8f6f4" in name or (depth <= 4 and (rows > 4 or "f64" in name) and "xf32" not in name)
    return {4: 2, 16: 4, 32: 8}[rows] * (2 if slow else 1)


HEAD = """//! Written by tools/tables.py.

use super::super::{{Calc::*, Flag::*, Holds::*, Mark::*, Num::*, Source::*, Unit::*, TOP}};
use super::super::FieldName as F;
use super::*;

const EXEC: Range<Cell> = 126..{exec};
const MASK: Range<Cell> = 106..{mask};
const M0: Range<Cell> = 125..126;
const SCC: Range<Cell> = 253..254;
"""


class Table:
    """One target's table."""

    def __init__(self, target: str, data: Path) -> None:
        isa = json.loads((data / target / "isa_tables.json").read_text())
        self.target, self.family = target, RDNA if target.startswith("gfx12") else CDNA
        self.fields = {c["class"]: {f["name"]: f for f in c["fields"]} for c in isa["encodings"]}
        self.bytes = {c["class"]: c["bytes"] for c in isa["encodings"]}
        self.isa = {o["mnemonic"]: o for o in isa["ops"]}
        self.rows = json.loads((data / target / "operand_table.json").read_text())
        if self.family == RDNA:  # it runs, for what older chips' code meant by it
            plain = {"encoding": "ENC_SOPP", "slots": [], "roles": [], "uses": [], "defs": []}
            self.rows.append({"mnemonic": "s_waitcnt", "count": 0} | plain)
            # What has a short form with DPP has a long one too, which the rows leave out.
            dpp = [r["mnemonic"] for r in self.rows if r["mnemonic"].endswith("_dpp")]
            short = {m.replace("_dpp", "_e64") for m in dpp}
            self.rows += [
                r | {"mnemonic": r["mnemonic"].replace("_e64", "_dpp"), "encoding": e + "_DPP16"}
                for r in self.rows
                if (e := r["encoding"].removeprefix("ENC_")).startswith("VOP3")
                and r["mnemonic"].endswith("_e64")
                and r["mnemonic"] in short
            ]
            for dpp in ("_DPP8", "_DPP16"):  # a mask where the others have their VGPR
                w = self.fields["VOP3" + dpp] | {"vdst": self.fields["VOP3_SDST"]["vdst"]}
                self.fields["VOP3_SDST" + dpp], self.bytes["VOP3_SDST" + dpp] = w, 12
        self.classes: dict[str, str] = {}
        self.lists: dict[str, str] = {}
        for half, lit in product("xy", ["", "_LIT"] if self.family == RDNA else []):
            w, cls = self.fields["VOPD" + lit], f"VOPD_{half.upper()}{lit}"
            own = {re.sub("[xy]", "", f): w[f] for f in w if re.search(f"{half}|^[^xy]+$", f)}
            self.fields[cls], self.bytes[cls] = own, self.bytes["VOPD" + lit]

    def matching(self, rules: list[tuple], cls: str, op: str) -> list:
        """What the rules for an op say; those of the long forms hold for their DPP too."""
        both = {cls, re.sub("(?<=VOP3)(.*)_DPP.*", r"\1", cls)}
        for family, classes, ops, *says in rules:
            ours = family in ("", self.family) and any(re.fullmatch(classes, c) for c in both)
            if ours and re.match(ops, op):
                yield says

    def modifiers(self, cls: str, op: str, places: list[str], slots: list[tuple]) -> list[str]:
        """The fields an op takes beside its operands."""
        out, sources = [], sum("src" in f for f in places)
        fields = [*chain(*self.matching(FIELDS, cls, op)), *self.lanes(cls)]
        halves = {f: slot[2] == 16 for f, slot in zip(places, slots, strict=True)}
        opsel = self.fields[cls].keys() >= {"opsel"} and not cls.startswith("VOP3P")
        if self.family == RDNA and opsel and any(halves.values()):
            bits = [("src0", "11"), ("src1", "12"), ("src2", "13"), ("vdst", ">14")]
            bits = [at if halves[f] else re.sub("[0-9]+", "_", at) for f, at in bits if f in halves]
            fields += [f"op_sel {' '.join(bits)}"] * ("op_sel" not in str(fields))
        for field in fields:
            name, *at = field.split()
            if "(" not in field:
                at = [b for b in at if b[0] != ">"][:sources] + [b[1:] for b in at if b[0] == ">"]
                places = ", ".join("(ZERO, 1)" if b == "_" else f"({b}, 1)" for b in at)
                field = f'pieces("{name}", List, &[{places}])'
            out.append(field)
        return out

    def lanes(self, cls: str) -> list[str]:
        """The fields that say which lanes a DPP form reads."""
        if "_DPP" not in cls:
            return []
        at = self.fields[cls]["vsrc0"]["lo"] + 8
        if cls.endswith("DPP8"):
            return [f'bits("dpp8", Eights, {at}, 24).must()']
        control = "DPP_CDNA" if self.family == CDNA else "DPP_RDNA4"
        masks = [f'bits("{x}_mask", Hex, {at + n}, 4)' for x, n in (("row", 20), ("bank", 16))]
        flags = [f'bits("bound_ctrl", On, {at + 11}, 1)', f'bits("fi", On, {at + 10}, 1)']
        flags = flags[: 1 if self.family == CDNA else 2]
        return [f'bits("dpp", {control}, {at}, 9).must()', *masks, *flags]

    def free(self, cls: str, op: str, places: list[str]) -> int:
        """The bits that say nothing of the op: of the other of a pair, or of what it lacks."""
        w = self.fields[cls]
        if op.startswith("s_wait_alu()"):
            return 0x60
        if cls.startswith("VOPD"):
            both = self.fields["VOPD" + cls[6:]]
            unread = [f for f in both.values() if f not in w.values()]
        else:
            unread = [w[f] for f in ("src1", "src2") if "VOP3" in cls and f in w.keys() - {*places}]
        return sum((2 << f["hi"]) - (1 << f["lo"]) for f in unread)

    def cls(self, cls: str, op: str, free: int, operands: list, modifiers: list, sets: dict) -> str:
        """The name of the class with these fields."""
        w = self.fields[cls]
        sets = {f: v for f, v in self.matching(SETS, cls, op) if f in w} | sets
        base = sum(sets.get(f, w[f]["value"]) << w[f]["lo"] for f in w)
        bus = 0 if not cls.startswith("VOP") else 1 if self.family == CDNA else 2
        if re.match("v_(lshl|lshr|ashr)rev_[bi]64", op):
            bus = 1
        text = f"class({self.bytes[cls]}, {base:#x}, {w['op']['lo']}, {bus}, "
        text += f"&[{', '.join(operands)}], &[{', '.join(modifiers)}])"
        text += ".literal()" if cls + "_LIT" in w or cls + "_LIT" in self.fields else ""
        # A 16-bit operand's top bit is its half in the short forms.
        half = self.family == RDNA and re.match("VOP[12C](?!P)", cls)
        text += ".half()" if half else ""
        text += f".dual(Dual::{cls[5]})" if cls.startswith("VOPD") else ""
        text += f".free({free:#x})" if free else ""
        if text not in self.classes:
            same = sum(n.startswith(f"{cls}_{len(operands)}") for n in self.classes.values())
            self.classes[text] = f"{cls}_{len(operands)}" + (chr(64 + same) if same else "")
        return self.classes[text]

    def register(self, cls: str, field: str, takes: str) -> str:
        """The field of a register that ``takes`` this, and the bits it or its modifiers set."""
        w = self.fields[cls]
        f = w[field]
        kind = {"vgpr": "Vector", "src": "Source"}.get(f["kind"], "Scalar")
        out = f"at({kind}, {f['lo']}, {f['hi'] - f['lo'] + 1})"
        if cls.startswith("VOPD_Y") and field == "vdst":  # one is even, the other odd
            out = "operand(Vector, &[(NOT | 56, 1), (49, 7)])"
        out += {"sbase": ".unit(2)", "srsrc": ".unit(4)"}.get(f["kind"], "")
        n = re.fullmatch(r"v?src([012])", field)
        if n:
            for part, names in ("Neg", ["neg"]), ("Abs", ["abs", "neg_hi"]):
                if part[0].lower().replace("a", "m") not in takes:
                    continue
                lo = [w[b]["lo"] + int(n[1]) for b in names if b in w]
                lo += [w[b]["lo"] for b in [f"src{n[1]}_{part.lower()}"] if b in w]
                out += f".mark({part}, {lo[0]})" if lo else ""
            out += f".mark(Sgpr, {w['s' + n[1]]['lo']})" if "s" + n[1] in w else ""
        out += f".mark(Given, {w['sd']['lo']})" if "sd" in w and field == "sdst" else ""
        bank = "acc_cd" if field in ("vdst", "src2") and "acc_cd" in w else "acc"
        if bank in w and {*"va"} <= {*takes} and re.fullmatch(r"vdst|v?data[01]?|src[012]", field):
            out += f".mark(Agpr, {w[bank]['lo'] + (field == 'src1')})"
        if "SCRATCH" in cls and field in ("addr", "vaddr"):
            out += f".mark(Given, {w['sve']['lo']})"
        return out

    def immediate(self, cls: str, field: str, kind: str) -> str:
        """The field of an operand that is no register."""
        f = self.fields[cls]["literal" if field == "SIMM32" else field]
        width = {"SIMM5": 5, "SIMM8": 7}.get(kind, f["hi"] - f["lo"] + 1)
        either = "SOPK" in cls or kind == "SIMM32" or (cls == "SOPP" and self.family == CDNA)
        signed = kind in ("SIMM24", "LABEL")
        holds = "Signed" if signed else "Either" if either else "Unsigned"
        return f"at({holds}, {f['lo']}, {width})"

    def offsets(self) -> list[tuple]:
        """The forms of a scalar load by its offset: its field, ``offset`` and what is set."""
        if self.family == RDNA:
            both = ['bits("offset", Signed, 32, 24)']
            return [("at(Signed, 32, 24)", [], {}), ("at(Scalar, 57, 7)", both, {})]
        both = ['bits("offset", Signed, 32, 21).must()']
        return [
            ("at(Signed, 32, 21)", [], {"imm": 1}),
            ("at(Scalar, 32, 7)", [], {}),
            ("at(Scalar, 57, 7)", both, {"imm": 1, "soffset_en": 1}),
        ]

    def slot(self, op: str, cls: str, row: dict, i: int, field: str, fmt: str, last: int) -> tuple:
        """(role, number, bits, takes, what the bits depend on) of an operand."""
        kind, size = row["slots"][i][0][4:], row["slots"][i][1]
        source = field.replace("vsrc", "src")
        role, by, encoding, rdna = row["roles"][i], "", row["encoding"], self.family == RDNA
        if op.startswith("v_cmp") and "src" in field:
            role = "r"  # the rows of DPP have their first operand written, whatever it is
        if re.match("s_(buffer_)?atomic", op):
            role = "r"  # written with `glc` only, which nobody uses and the emulator refuses
        takes = TAKES.get(kind, "i")
        if "DPP" in cls and "v" in takes:
            takes = "v" if source == "src0" or i == 0 else takes.replace("k", "")
        if "SDWA" in cls and "v" in takes:
            takes = "vs" if "src" in field else "v"
        num = next(n for f, n in NUMS if re.fullmatch(f, fmt) or not f)
        # What AMD's list says for some targets only.
        if re.match("v_pk_", op) or (op.startswith("v_dot") and field[-1] in "01"):
            num = "Packed"
        if re.match("v_pk_", op) and size == 16:
            size = 32  # an element's bits, not the operand's
        if re.match(r"v_(cmpx?_class|ldexp)_.*src1", f"{op} {source}"):
            num = "Int"
        if field == "SIMM32" and "_f16" in op:
            size = 16
        if re.search("fma_mix|f8f6f4|mfma_f64", op):
            num, takes = "Packed", takes.replace("k", "")
        if op.startswith("v_pk_fmac") and rdna:
            takes = takes.replace("ck", "")  # its short form reads a constant as no other op does
        signs = r"v_(mov_b\d+$|cndmask_b(16$|32))" if rdna else "v_cndmask_b32"
        signed = bool(re.fullmatch("(PK2_)?B?F(16|32|64)", fmt)) and not cls.startswith("VOP3P")
        signed &= not re.match(NO_SIGNS[self.family], f"{op} {source}")
        signed |= "fma_mix" in op or (bool(re.match(signs, op)) and source != "src2")
        if source in ("src0", "src1", "src2") and "r" in role and signed:
            takes += "n" if "dot2" in op and rdna else "nm"
        if "BUF" in encoding and field == "vaddr":
            takes, size = "vo", 64
            by = 'By::Fields(&["idxen", "offen"], &[0, 32, 32, 64])'
        if field == "saddr" or ("SCRATCH" in encoding and "addr" in field):
            takes += "o"
        elif re.search("GLOBAL|GLBL", encoding) and "addr" in field:
            by = f"By::Base({last})"
        if "f8f6f4" in op and field in ("src0", "src1"):  # 8, 6 or 4 bits an element
            of = "cbsz" if field == "src0" else "blgp"
            by = f'By::Fields(&["{of}"], &[256, 256, 192, 192, 128, 256, 256, 256])'
        # An op that writes part of a register keeps the rest: that is `Partial`, no read.
        if op.startswith("v_") and i == 0 and "w" in role:
            role = "rw" if re.match(ACCUMULATES, op) else "w"
        return role, num, size, takes, by

    def forms(self, name: str, row: dict) -> list[tuple]:
        """The (bytes, class, opcode, slots) a row is encoded as."""
        encoding, kinds = row["encoding"], [s[0][4:] for s in row["slots"]]
        long = encoding.startswith(("ENC_VOP3", "VOP3_"))
        short, form = re.fullmatch("(.*?)(?:_e64)?(_dpp|_sdwa|)", name).groups()
        isa = self.isa.get(short + ("_e64" if long else "_e32")) or self.isa.get(short)
        if isa is None or (form == "_dpp" and isa["class"] + "_DPP16" not in self.fields):
            return []
        cls, code = isa["class"] + {"_dpp": "_DPP16", "_sdwa": "_SDWA", "": ""}[form], isa["opcode"]
        formats = {o["field"]: o["format"].removeprefix("FMT_NUM_") for o in isa["operands"]}
        classes = [cls]
        if cls.endswith("_DPP16") and self.family == RDNA:
            classes.insert(0, cls.replace("DPP16", "DPP8"))
        carries = False
        if encoding.endswith("SDWA_SDST_ENC"):
            carries, formats["sdst"] = cls.startswith("VOP2"), "B64"
            classes = [cls if carries else cls + "_SDST"]
        if cls.startswith("VOPD"):  # the first of a pair has fewer to choose from
            formats = {re.sub("[xy]", "", f): v for f, v in formats.items()}
            classes = [cls.replace("VOPD", f"VOPD_{half}") for half in ("XY" if code < 16 else "Y")]
        returns = bool(kinds) and "w" in row["roles"][0]
        lds = encoding.endswith(" lds")
        here = formats.keys() - {None if returns else "vdst", "vdata" if lds else None}
        fields = [f for f in ORDER if f in here]
        if isa["class"] != "SOPK_LIT" and "simm16" in fields and not name.startswith("s_setreg"):
            fields.append(fields.pop(0))
        if "prefetch" in name:
            fields = [f for f in ("sbase", "ioffset", "soffset", "sdata") if f in formats]
        rest = iter(fields)
        places = [k if k in ("VCC", "SIMM32") else next(rest) for k in kinds]
        plain = name.replace("_dual", "")
        op = plain + "()" * (not kinds) + "+lds" * lds
        op += "+rtn" * ("atomic" in name and (row["mnemonic"].endswith("+rtn") or returns))
        op += ">" + formats.get("vdst", "")
        last = len(kinds) - 1
        slots = [
            self.slot(plain, cls, row, i, f, formats.get(f, formats.get("src0", "")), last)
            for i, f in enumerate(places)
        ]
        out = []
        for cls in classes:
            operands = []
            for kind, f, slot in zip(kinds, places, slots, strict=True):
                # (Where a VOP2 in SDWA has `dst_sel` for LLVM, AMD's XML has its carry's register.)
                if f == "VCC" or (carries and f == "sdst"):
                    operands.append("VCC")
                elif set(TAKES.get(kind, "i")) <= set("ilkh"):
                    operands.append(self.immediate(cls, f, kind))
                else:
                    operands.append(
                        self.register(cls, "vsrc0" if form and f == "src0" else f, slot[3])
                    )
            free = self.free(cls, op, places)
            more = self.modifiers(cls, op, places, slots)
            ways = [(operands, more, {})]
            if cls.endswith("DPP8"):  # another code for its first source says that lanes off count
                lo = self.fields[cls]["src0"]["lo"]
                place = f"NOT | {lo}" if lo else "NOT"
                fi = f'pieces("fi", On, &[({place}, 1)]).must()'
                ways.insert(0, (operands, [*more, fi], {"src0": 234}))
            if "SMEM_OFFSET" in kinds:
                ways = [
                    ([*operands[:-1], at], more + given, sets) for at, given, sets in self.offsets()
                ]
            out += [(self.bytes[cls], self.cls(cls, op, free, *way), code, slots) for way in ways]
        return out

    def op(self, name: str, rows: list[dict]) -> list[str]:
        """An op's lines: itself, and with a short and a long form each by its own name."""
        forms = sorted((f for row in rows for f in self.forms(name, row)), key=lambda f: f[0])
        if not forms:
            return []
        slots = list(zip(*(f[3] for f in forms), strict=True))
        text = []
        for same in slots:
            role, _, size, _, by = same[0]
            num, all_ = same[-1][1], "".join(s[3] for s in same)
            takes = "".join(c for c in "vsa0oczknmlih" if c in all_)
            text.append(f'{role}({num}, {size}, "{takes}"){f".by({by})" * bool(by)}')
        lds, rtn = rows[0]["encoding"].endswith(" lds"), rows[0]["mnemonic"].endswith("+rtn")
        unit = next(u for u, p in UNITS if re.match(p, name))
        plain = re.sub("_dual|(_e64)?_dpp$|_sdwa$", "", name)
        named = {name + "+lds" * lds, plain + "+lds" * lds}
        flags = [f for f, p in FLAGS.items() if any(re.match(p, n) for n in named)]
        if self.family != RDNA:
            flags = [f for f in flags if f not in MEASURED]
        if name == "s_waitcnt" and self.family == RDNA:
            flags = ["Foreign"]
        first = slots[0][0] if slots else ("", "", 0, "")
        if unit == "Valu" and "w" in first[0] and first[2] < 32 and "v" in first[3]:
            flags += ["Partial"] * ("Partial" not in flags)
        facts = ""
        counter = self.counter(name, unit, flags, rtn or "w" in first[0])
        if counter:
            facts += f".moves({moved(name) if unit != 'Salu' else 0}, {counter})"
            facts += f".also({'DS' if self.family == RDNA else 'LGKM'})" * name.startswith("flat")
        facts += f".passes({passes(name)})" if passes(name) else ""
        facts += calc(name)
        for key, names in (("reads", rows[0]["uses"]), ("writes", rows[0]["defs"])):
            cells = ", ".join(n.removesuffix("_lo").upper().replace("VCC", "MASK") for n in names)
            facts += f".{key}(&[{cells}])" if cells else ""

        def line(suffix: str, forms: list[tuple]) -> str:
            encodings = ", ".join(f"(&{cls}, {opcode})" for _, cls, opcode, _ in forms)
            head = f'op("{name}{suffix}", "{canon(name)}", {unit}, &[{", ".join(flags)}]'
            of = f'.of("{plain}")' * (name + suffix != plain)
            return f"    {head}, {self.slots(text)}, &[{encodings}]){of}{facts},"

        both = unit == "Valu" and len(forms) > 1 and "_dpp" not in name
        pair = [line("_e32", forms[:1]), line("_e64", forms[1:])]
        return [line("", forms), *(pair if both else [])]

    def slots(self, text: list[str]) -> str:
        """The name of a list of operands: a role, a number's kind and bits, and what it takes."""
        if not text:
            return "&[]"
        short = [
            re.sub(r"\.by\(By::(?:Fields\(&\[(.*?)\],.*|Base\((.*))", r"\1\2", t) for t in text
        ]
        name = "_".join(re.sub(r"(\w)\w*, (\d+), |\W", r"\1\2", t) for t in short).upper()
        self.lists.setdefault(name, f"&[{', '.join(text)}]")
        assert self.lists[name] == f"&[{', '.join(text)}]", name
        return name

    def counter(self, name: str, unit: str, flags: list[str], returns: bool) -> str | None:
        """The counter an op counts on."""
        if self.family == CDNA:
            return {"Vmem": "VM", "Ds": "LGKM", "Smem": "LGKM"}.get(unit)
        if unit == "Vmem":
            stores = "Store" in flags or ("Atomic" in flags and not returns)
            return "STORE" if stores or name.startswith("global_wb") else "LOAD"
        return "KM" if name.startswith("s_sendmsg_rtn") else {"Ds": "DS", "Smem": "KM"}.get(unit)

    def text(self) -> str:
        """The whole table."""
        groups: dict[tuple, list] = {}
        for row in self.rows:
            m, _, rtn = row["mnemonic"].partition("+")
            if row["encoding"].startswith("VOP3") and m.endswith("_dpp"):
                m = m.replace("_dpp", "_e64_dpp")
            bare = re.match("s_wait(?!cnt$|_alu$|_idle$)", m) and not row["count"]
            if bare:
                continue
            key = re.sub("_e(32|64)$", "", m), row["count"], rtn, "lds" in row["encoding"]
            groups.setdefault(key, []).append(row)
        ops = sorted(line for key, rows in groups.items() for line in self.op(key[0], rows))
        wide = 2 if self.family == CDNA else 1
        out = [HEAD.format(exec=126 + wide, mask=106 + wide)]
        named = sorted((name, text) for text, name in self.classes.items())
        out += [f"static {name}: Class = {text};" for name, text in named]
        out += [f"static {name}: &[Slot] = {text};" for name, text in sorted(self.lists.items())]
        out += ["", "pub static OPS: &[Op] = &[", *ops, "];", ""]
        names = {(re.search(r'"(.*?)"', o)[1], re.findall(r'"(.*?)"', o)[1]) for o in ops}
        dotted = {}
        for name, dots in names:
            suffix = re.search("_e(32|64)$", name)
            dots += suffix[0].replace("_", ".") if suffix else ""
            if dots != name.replace("_", "."):
                dotted[dots] = name
        out += ["pub static DOTTED: &[(&str, &str)] = &["]
        out += [f'    ("{d}", "{n}"),' for d, n in sorted(dotted.items())] + ["];", ""]
        assert all(a != b for a, b in pairwise(ops))
        text = "\n".join(out)
        for had in (r'(?<=bits\()"\w+"', r'(?<=pieces\()"\w+"', r"(?<=Fields\(&\[)[^]]+"):
            text = re.sub(had, lambda m: re.sub(r'"(\w+)"', field_name, m[0]), text)
        return text


def field_name(name: re.Match) -> str:
    """A field's name in quotes as `ops::FieldName` has it."""
    return "F::" + "".join(part.capitalize() for part in name[1].split("_"))


if __name__ == "__main__":
    for target in ("gfx1201", "gfx942", "gfx950"):
        path = Path(__file__).parents[1] / "tables" / f"{target}.rs"
        path.write_text(Table(target, Path(sys.argv[1])).text())

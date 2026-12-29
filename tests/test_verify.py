"""What is said of an instruction that does not exist as written, and that its way out compiles."""

from __future__ import annotations

import re
import textwrap

import pytest

from thin import codegen, dsl
from thin.errors import Diag
from thin.target import targeting

SETUP = """\
v, w, x = V.u32(name="v", at=0), V.u32(name="w", at=1), V.u32(name="x", at=2)
f, g = V.f32(name="f", at=3), V.f32(name="g", at=5)
q = V.u32(n=4, name="q", at=8)
s, t, r = S.u32(name="s", at=4), S.u32(name="t", at=5), S.u32(name="r", at=6)
p, m = S.u64(name="p", at=2), S.mask(name="m", at=8)
"""


def compiled(path, target: str, call: str) -> None:
    file = path / f"k{abs(hash((target, call)))}.py"
    file.write_text(f"{SETUP}{call}\n")
    with targeting(target):
        b = dsl.Builder()
        scope = {n: getattr(dsl, n) for n in dsl.__all__}
        scope |= {"b": b, "V": b.v, "S": b.s, "A": b.a}
        exec(compile(file.read_text(), str(file), "exec"), scope)
        codegen.compile_kernel(b, "k")


def emit(op: str) -> str:
    name, _, rest = op.partition(" ")
    return f'b.emit(O.op("{name}"{", " * bool(rest)}{rest}))'


# A line of the target, what is wrong with it, and the line that is right, where the help is not
# "write .. in place of ..".
CASES = {
    "gfx1201": [
        ("v_add3_u32 v, s, t, r",
         "constant-bus: `v_add3_u32` reads the scalars `s`, `t`, `r`, and gfx1201 lets it read 2"),
        ("v_add3_u32 v, s, 1000, r",
         "constant-bus: `v_add3_u32` reads the scalars `s`, `1000`, `r`, "
         "and gfx1201 lets it read 2"),
        ("v_add_f32 f, 0.1, 0.2",
         "two-literals: `0.2` is a second literal beside `0.1`, and `v_add_f32` holds one"),
        ("s_add_co_u32 s, 1000, 2000",
         "two-literals: `2000` is a second literal beside `1000`, and `s_add_co_u32` holds one"),
        ("s_add_co_u32 s, v, 1",
         "wrong-operand: operand 2 of `s_add_co_u32` is an SGPR or a constant, not `v`, a VGPR"),
        ("s_add_co_u32 v, s, 1",
         "wrong-operand: the destination of `s_add_co_u32` is an SGPR, not `v`, a VGPR",
         "y = S.u32(); " + emit("s_add_co_u32 y, s, 1") + "; v[...] = y"),
        ("v_mov_b32 s, v",
         "wrong-operand: the destination of `v_mov_b32` is a VGPR, not `s`, an SGPR",
         "y = V.u32(); " + emit("v_mov_b32 y, v") + "; s[...] = first_lane(y)"),
        ("v_mov_b32 v, 'vc'",
         "wrong-operand: operand 2 of `v_mov_b32` is a VGPR, an SGPR or a constant, "
         "not `vc`, which is no register",
         emit("v_mov_b32 v, 'vcc'")),
        ("v_mov_b32 v, q",
         "operand-width: `q` is 4 dwords, and operand 2 of `v_mov_b32` is 1",
         emit("v_mov_b32 v, q[0]")),
        ("v_mov_b32 v, p",
         "operand-width: `p` is 2 dwords, and operand 2 of `v_mov_b32` is 1",
         emit("v_mov_b32 v, p.lo")),
        ("global_load_b32 v, w, 'off'",
         "operand-width: `w` is 1 dword, and operand 2 of `global_load_b32` is 2",
         emit("global_load_b32 v, q[0:2], 'off'")),
        ("v_add_nc_u32 v, O.neg(w), 3",
         "no-sign: operand 2 of `v_add_nc_u32` takes no sign: `-w`",
         emit("v_add_nc_u32 v, V.i32(0 - i32(w)), 3")),
        ("v_cndmask_b32_dpp v, v, w, m, dpp='row_shl:1'",
         "vcc-only: operand 4 of `v_cndmask_b32_dpp` is `O.VCC` only, not `m`, an SGPR",
         emit("s.mov.mask O.VCC, m") + "; "
         + emit("v_cndmask_b32_dpp v, v, w, O.VCC, dpp='row_shl:1'")),
        ("v_fma_f64 q[0:2], 0.1, q[0:2], q[2:4]",
         "bad-constant: a literal gives an f64 its high dword, and `0.1` needs both"),
        ("v_fma_f64 q[0:2], q[0:2], q[0:2], 100",
         "bad-constant: operand 4 of `v_fma_f64` is an f64, and `100` an integer",
         emit("v_fma_f64 q[0:2], q[0:2], q[0:2], 100.0")),
        ("v_mul_f32 f, 1e40, f",
         "bad-constant: operand 2 of `v_mul_f32` is an f32, which cannot hold `1e40`"),
        ("v_add_f16 f, 1e6, f",
         "bad-constant: operand 2 of `v_add_f16` is an f16, which cannot hold `1000000.0`"),
        ("v_add_nc_u16 v, 1.5, v",
         "bad-constant: operand 2 of `v_add_nc_u16` is an integer of 16 bits, and `1.5` a float"),
        ("v_add_nc_u16 v, 70000, v",
         "bad-constant: operand 2 of `v_add_nc_u16` is 16 bits, and `0x11170` needs more"),
        ("s_mov_b64 p, 0x1234567890",
         "bad-constant: a literal is the low 32 bits of operand 2 of `s_mov_b64`, "
         "and `0x1234567890` needs more"),
        ("v_pk_add_f16 v, 0.3, v",
         "bad-constant: operand 2 of `v_pk_add_f16` is a vector of small numbers, "
         "and `0.3` has no code there",
         emit("v_pk_add_f16 v, 0x34CD34CD, v")),
        ("s_movk_i32 s, 70000",
         "out-of-range: operand 2 of `s_movk_i32` is -32768 to 65535, not 0x11170"),
        ("v_mul_f32 f, f, g, clmap=1",
         "unknown-field: `v_mul_f32` has no field `clmap`",
         emit("v_mul_f32 f, f, g, clamp=1")),
        ("ds_store_b32 v, w, offset=70000",
         "field-value: `offset` of `ds_store_b32` is 0 to 65535, not `70000`"),
        ("global_load_b32 v, w, p, th='TH_LOAD_NV'",
         "field-value: `th` of `global_load_b32` is one of `TH_LOAD_RT`, `TH_LOAD_NT`, "
         "`TH_LOAD_HT`, `TH_LOAD_LU`, `TH_LOAD_BYPASS`, `TH_LOAD_NT_RT`, "
         "`TH_LOAD_RT_NT`, `TH_LOAD_NT_HT`, not `TH_LOAD_NV`",
         emit("global_load_b32 v, w, p, th='TH_LOAD_NT'")),
        ("v_mov_b32_dpp v, w, dpp='row_shl:16'",
         "field-value: `dpp` of `v_mov_b32_dpp` is `row_shl:1` to `row_shl:15`, "
         "not `row_shl:16`"),
        ("v_subrev_nc_u32_dpp v, v, w, dpp='row_shl:1'",
         "second-moves: `v_subrev_nc_u32_dpp` has its second source from other lanes, "
         "not its first",
         emit("v_mov_b32_dpp x, v, dpp='row_shl:1'") + "\n" + emit("v_sub_nc_u32 v, w, x")),
        ("s_buffer_load_b32 s, S.u32(n=4, name='d', at=12), -4",
         "negative-offset: the chip faults at `s_buffer_load_b32` with an offset below 0",
         emit("s_buffer_load_b32 s, S.u32(n=4, name='d', at=12), 4")),
        ("v_mov_b32_dpp v, w",
         "missing-field: `v_mov_b32_dpp` needs the field `dpp`",
         emit("v_mov_b32_dpp v, w, dpp='row_shl:1'")),
        ("v_mull_lo_u32 v, v, w",
         "unknown-op: gfx1201 has no `v_mull_lo_u32`",
         emit("v_mul_lo_u32 v, v, w")),
        ("v_add_u32 v, v, w",
         "unknown-op: gfx1201 has no `v_add_u32`",
         emit("v_add_nc_u32 v, v, w")),
        ("v_add_nc_u32 v, w",
         "operand-count: `v_add_nc_u32` takes 3 operands, not 2",
         emit("v_add_nc_u32 v, w, 1")),
        ("s_branch 5", "wrong-operand: operand 1 of `s_branch` is a label, not the constant `5`"),
    ],
    "gfx942": [
        ("v_mul_lo_u32 v, w, 1000",
         "no-literal: operand 3 of `v_mul_lo_u32` takes no literal, and `1000` needs one"),
        ("v_mul_f32 f, 0.1, s",
         "no-literal: operand 2 of `v_mul_f32` takes no literal, and `0.1` needs one"),
        ("v_add_u32 v, s, t",
         "constant-bus: `v_add_u32` reads the scalars `s`, `t`, and gfx942 lets it read 1"),
        ("v_addc_co_u32 v, O.VCC, s, v, O.VCC",
         "constant-bus: `v_addc_co_u32` reads the scalars `s`, `vcc`, and gfx942 lets it read 1"),
        ("v_lshlrev_b64 q[1:3], 3, q[2:4]",
         "misaligned: `q[1:3]` starts at dword 1, and 2 VGPRs at a multiple of 2",
         emit("v_lshlrev_b64 q[0:2], 3, q[2:4]")),
    ],
}  # fmt: skip


@pytest.mark.parametrize(
    ("target", "case"), [(t, c) for t, cases in CASES.items() for c in cases], ids=str
)
def test_what_is_wrong_and_the_way_out(tmp_path, target, case):
    op, wrong, *right = case
    with pytest.raises(Diag) as e:
        compiled(tmp_path, target, emit(op))
    (found,) = e.value.findings
    assert f"{found.code}: {found.message}" == wrong
    if way := re.search(r"write `(.*?)` in place of `(.*?)`", "\n".join(found.help)):
        written = next(x for x in (way[2], str(int(way[2], 0)) if way[2][:2] == "0x" else "") if x)
        at = emit(op).rindex(written)
        right = [emit(op)[:at] + way[1] + emit(op)[at + len(written) :]]
    for call in right:
        compiled(tmp_path, target, call)


def test_all_of_it(tmp_path):
    with pytest.raises(Diag) as e:
        compiled(tmp_path, "gfx942", "b.emit(O.op('v_mul_f32', f, g, 0.1))")
    assert re.sub(r"/.*/k\d+.py", "kernel.py", str(e.value)) == textwrap.dedent("""\
        error[no-literal]: operand 3 of `v_mul_f32` takes no literal, and `0.1` needs one
         --> kernel.py:6:1
          |
        6 | b.emit(O.op('v_mul_f32', f, g, 0.1))
          | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
          |
          = note: the constants with a code of their own are -16 to 64, 0.5, 1.0, 2.0, 4.0, their negatives and 1/(2π); operand 2 of `v_mul_f32` takes one
          = help: write `S.f32(0.1)` in place of `0.1`: a copy in an SGPR""")  # noqa: E501

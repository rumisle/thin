"""The texts, by their examples: each of docs/lang.md, docs/emu.md and the README does what it says.

``uv run python -m tests.test_lang`` writes the blocks anew.
"""

from __future__ import annotations

import contextlib
import io
import linecache
import re
from pathlib import Path

import pytest

from tests.test_errors import COLUMNS
from thin import codegen, dsl
from thin.errors import Diag
from thin.target import targeting

ROOT = Path(__file__).parent.parent
DOC = ROOT / "docs" / "lang.md"
TEXTS = DOC, ROOT / "docs" / "emu.md", ROOT / "README.md"
EXAMPLE = re.compile(r"```python\n(.*?)```\n\n```(asm|error|text)\n(.*?)```\n", re.S)
NOT_REFUSED = "(accepted: this check is not written yet)\n"
FILES = {"V": "v", "S": "s"}


def run(code: str, kind: str, before: str) -> str:
    """What an example gives: its instructions, its refusal or what it prints.

    One that says so goes on in the file of the one ``before``.
    """
    before = before if code.startswith("# (After the example above.)") else ""
    lines = (before + code).splitlines(keepends=True)
    linecache.cache["kernel.py"] = len(lines), None, lines, "kernel.py"
    b = dsl.Builder()
    scope = {n: getattr(dsl, n) for n in dsl.__all__}
    scope.update(b=b, V=b.v, S=b.s)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(before, "kernel.py", "exec"), scope)
    code = "\n" * before.count("\n") + code
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            exec(compile(code, "kernel.py", "exec"), scope)
        asm = instructions(scope["b"]) if kind != "text" else ""
    except Diag as e:
        if kind != "error":
            raise
        return f"{e}\n"
    if kind == "error":
        return NOT_REFUSED
    return printed.getvalue() if kind == "text" else asm


def instructions(b) -> str:
    """A kernel's instructions, without what every kernel has around them."""
    asm = codegen.compile_kernel(b, "example").asm
    body = asm.partition("\nexample:\n")[2].partition("\t.section")[0]
    return body.removesuffix("\ts_endpgm\n")


def _examples():
    for file in TEXTS:
        text, before = file.read_text(), ""
        for m in EXAMPLE.finditer(text):
            marks = [pytest.mark.xfail(strict=True)] if m[3] == NOT_REFUSED else []
            marks += [COLUMNS] if m[2] == "error" else []
            line = text[: m.start()].count("\n") + 1
            yield pytest.param(*m.groups(), before, marks=marks, id=f"{file.name}:{line}")
            before = m[1]


@pytest.mark.parametrize(("code", "kind", "output", "before"), list(_examples()))
def test_example(code, kind, output, before):
    assert run(code, kind, before) == output != NOT_REFUSED


def _operators():
    """(expression, file, type, instructions) of each cell of the operators' table."""
    rows = re.findall(r"^\| `(.+?)` \|((?: [^|]+\|){5})$", DOC.read_text(), re.M)
    for x, cells in rows:
        kinds = ("V", "u32"), ("V", "i32"), ("V", "f32"), ("S", "u32"), ("S", "i32")
        for (file, ty), cell in zip(kinds, cells.split("|"), strict=False):
            want = re.findall(r"`(\w+)`", cell)
            yield pytest.param(x.replace("\\", ""), file, ty, want, id=f"{x} {file}.{ty}")


@pytest.mark.parametrize(("x", "file", "ty", "want"), list(_operators()))
def test_operator(x, file, ty, want):
    b = dsl.Builder()
    make = getattr(getattr(b, FILES[file]), ty)
    scope = {n: getattr(dsl, n) for n in dsl.__all__}
    scope |= {"a": make(name="a", at=4), "c": make(name="c", at=5)}
    if not want:
        with pytest.raises(Diag, match=r"no-such-operator|bad-operand"):
            eval(x, scope)
        return
    value = eval(x, scope)
    out = b.s.mask(value, name="m") if value.type.sort == "lanes" else make(value, name="r")
    use = ("s_mov_b32", dsl.O.M0) if out.file == "s" else ("v_mov_b32", scope["a"])
    b.emit(dsl.O.op(*use, out))
    got = re.findall(r"^\t(\w+)", instructions(b), re.M)
    assert [op for op in got if not op.startswith(("s_delay", "s_wait"))][:-1] == want


@pytest.mark.parametrize(
    ("c", "literal"),
    [(64, True), (65, True), ((1 << 31) - 1, True), (1 << 31, False), (-17, False)],
)
def test_a_64_bit_constant(c, literal):
    """Only one that 32 bits hold, signed or not, is an operand."""
    b = dsl.Builder()
    w = b.s.u64(name="w", at=4)
    use = b.s.u64(dsl.select(w == c, w, 0), name="x")
    b.emit(dsl.O.op("s_mov_b32", dsl.O.M0, use.lo))
    asm = instructions(b)
    assert re.search(r"s_cmp_eq_u64 (.*?) *(//|\n)", asm)[1].count("[") == (1 if literal else 2)


ATOMICS = """
gfx1201 ds_atomic add u32 ds_add_rtn_u32
gfx1201 ds_atomic min i32 ds_min_rtn_i32
gfx1201 ds_atomic swap f32 ds_storexchg_rtn_b32
gfx1201 ds_atomic cmpswap u64 ds_cmpstore_rtn_b64
gfx942 ds_atomic cmpswap u32 ds_cmpst_rtn_b32
gfx942 ds_atomic swap u32 ds_wrxchg_rtn_b32
gfx1201 global_atomic max f32 global_atomic_max_num_f32
gfx1201 global_atomic cmpswap i32 global_atomic_cmpswap_b32
gfx942 global_atomic min i32 global_atomic_smin
gfx942 global_atomic cmpswap u64 global_atomic_cmpswap_x2
"""


@pytest.mark.parametrize("row", ATOMICS.split("\n")[1:-1])
def test_atomic(row):
    """Named by what it does, whatever a target calls it; ``O.x`` makes what ``b.x`` emits."""
    name, family, op, ty, mnemonic = row.split()
    with targeting(name):
        asm = []
        for emit in (True, False):
            b = dsl.Builder()
            x, was = getattr(b.v, ty)(name="x", at=2), getattr(b.v, ty)(name="was")
            to = b.lds().region("r", (4, 1, 2), "u32").at(0, 0, 0)
            to = to if family == "ds_atomic" else b.s.ptr(name="p", at=4) + 8
            args, more = (op, to, x), {"ret": was, "cmp": x if op == "cmpswap" else None}
            if emit:
                getattr(b, family)(*args, **more)
            else:
                b.emit(getattr(dsl.O, family)(*args, **more))
            asm.append(instructions(b))
    assert asm[0] == asm[1]
    assert re.search(rf"^\t{mnemonic} ", asm[0], re.M)


def test_waves_on_every_path():
    """Each block reads the wave's number where it was made on its own path."""
    b = dsl.Builder()
    k = b.entry(wgsize=64)
    s = b.s.u32(k.wgid, name="s")
    x = b.v.u32(0, name="x")
    for c, w in ((s == 3, 0), (s == 4, 1)):
        with b.when(c), b.waves([w]):
            x[...] = x + 1
    assert instructions(b).count("v_readfirstlane_b32") == 2


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
def test_a_literal_where_the_short_form_takes_one(target):
    """`v_add_co_u32` has a short form on these, and `v_mbcnt_lo_u32_b32` has none."""
    with targeting(target):
        b = dsl.Builder()
        x, n = b.v.u64(name="x", at=2), b.v.u32(name="n", at=0)
        b.v.u64(x + 1000000, name="y")
        b.v.u32(dsl.op("v.mbcnt.lo.u32.b32", 1000000, n), name="m")
        asm = instructions(b)
    assert re.search(r"v_add_co_u32 v\S+ vcc, 1000000, v", asm)
    assert re.search(r"v_mbcnt_lo_u32_b32 v\S+ s\S+ v", asm)


def test_a_literal_like_the_number_of_a_value():
    with targeting("gfx942"):
        b = dsl.Builder()
        s, v = b.s.u32(name="s", at=4), b.v.u32(name="v", at=0)
        for k in range(100):
            m = b.s.mask(v == s, name=f"m{k}")
            b.v.u32(dsl.select(m, s, m.reg[0]), name=f"v{k}")
        assert "v_cndmask_b32" in instructions(b)


if __name__ == "__main__":
    for file in TEXTS:
        before = ""

        def rewrite(m) -> str:
            global before
            last, before = before, m[1]
            return f"```python\n{m[1]}```\n\n```{m[2]}\n{run(m[1], m[2], last)}```\n"

        file.write_text(EXAMPLE.sub(rewrite, file.read_text()))

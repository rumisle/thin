"""The language, by its texts: every example of docs/lang.md and of the README does what it says.

``uv run python -m tests.test_lang`` writes the blocks anew.
"""

from __future__ import annotations

import contextlib
import io
import linecache
import re
from pathlib import Path

import pytest

from thin import codegen, dsl
from thin.errors import Diag
from thin.target import targeting

ROOT = Path(__file__).parent.parent
DOC, README = ROOT / "docs" / "lang.md", ROOT / "README.md"
EXAMPLE = re.compile(r"```python\n(.*?)```\n\n```(asm|error|text)\n(.*?)```\n", re.S)
NOT_REFUSED = "(accepted: this check is not written yet)\n"
FILES = {"V": "v", "S": "s"}


def run(code: str, kind: str) -> str:
    """What an example gives: its instructions, its refusal or what it prints."""
    linecache.cache["kernel.py"] = len(code), None, code.splitlines(keepends=True), "kernel.py"
    b = dsl.Builder()
    scope = {n: getattr(dsl, n) for n in dsl.__all__}
    scope.update(b=b, V=b.v, S=b.s)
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
    for file in (DOC, README):
        text = file.read_text()
        for m in EXAMPLE.finditer(text):
            marks = pytest.mark.xfail(strict=True) if m[3] == NOT_REFUSED else ()
            line = text[: m.start()].count("\n") + 1
            yield pytest.param(*m.groups(), marks=marks, id=f"{file.name}:{line}")


@pytest.mark.parametrize(("code", "kind", "output"), list(_examples()))
def test_example(code, kind, output):
    assert run(code, kind) == output != NOT_REFUSED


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


def test_a_literal_like_the_number_of_a_value():
    with targeting("gfx942"):
        b = dsl.Builder()
        s, v = b.s.u32(name="s", at=4), b.v.u32(name="v", at=0)
        for k in range(100):
            m = b.s.mask(v == s, name=f"m{k}")
            b.v.u32(dsl.select(m, s, m.reg[0]), name=f"v{k}")
        assert "v_cndmask_b32" in instructions(b)


if __name__ == "__main__":

    def rewrite(m) -> str:
        return f"```python\n{m[1]}```\n\n```{m[2]}\n{run(m[1], m[2])}```\n"

    for file in (DOC, README):
        file.write_text(EXAMPLE.sub(rewrite, file.read_text()))

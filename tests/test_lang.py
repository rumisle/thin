"""The language, by the examples of its reference (the old repository's docs/lang.md)."""

from __future__ import annotations

import contextlib
import io
import re

import numpy as np
import pytest

from tests import old
from thin import codegen, dsl
from thin.errors import Diag

TEXT = (old.ROOT / "docs" / "lang.md").read_text()
BLOCK = re.compile(r"^```(\w+)( \w+)?\n(.*?)^```$", re.M | re.S)


def _examples():
    """(line, code, kind of its output, output) of each example that needs no GPU and no prover."""
    found = list(BLOCK.finditer(TEXT))
    for m, after in zip(found, [*found[1:], None], strict=True):
        if m[1] == "python" and not m[2]:
            line = TEXT[: m.start()].count("\n") + 2
            yield pytest.param(m[3], after[1], after[3], id=str(line))


EXCHANGED = {"v_cmp_ge_u32": "v_cmp_le_u32", "v_cmp_lt_u32": "v_cmp_gt_u32"}
BETTER = {
    "d3 = select(u > 3, u, 100)": "v_mov_b32",  # the long form of v_cndmask takes the literal
    "a = base + w": "v_mov_b32",  # that of v_add_co_ci takes the scalar
}
"""Where this core needs fewer instructions: a line of an example, and the one saved."""
LAST_EXIT = re.compile(r"(\n\ts_mov_b32 exec_lo, (-1|s\d+))+\n\Z")
"""Exits of lane regions with nothing after them, which this core drops."""
WAITS = re.compile(r"s_wait|s_delay|s_nop|v_nop|s_endpgm|s_code_end")


def operations(asm: str) -> list[str]:
    """The instructions of an assembler file, waits and hazards aside."""
    lines = re.findall(r"^\t([a-z]\w+)", asm.split(".amdhsa_kernel")[0], re.M)
    return [x.removesuffix("_e32").removesuffix("_e64") for x in lines if not WAITS.match(x)]


@pytest.mark.parametrize(("code", "kind", "output"), _examples())
def test_example(code, kind, output, tmp_path):
    file = tmp_path / "kernel.py"
    file.write_text(code)
    b = dsl.Builder()
    scope = {n: getattr(dsl, n) for n in dsl.__all__}
    scope.update(b=b, V=b.v, S=b.s, np=np, __name__="kernel")
    printed = io.StringIO()
    refused = None
    with contextlib.redirect_stdout(printed):
        try:
            exec(compile(code, str(file), "exec"), scope)
            asm = codegen.compile_kernel(scope["b"], "example").asm
        except (Diag, IndexError, ValueError) as e:
            refused = e
    if kind == "error":
        assert refused is not None, f"not refused: {output}"
        return
    if refused is not None:
        raise refused
    if kind == "text":
        assert printed.getvalue() == output
    else:
        want = operations(LAST_EXIT.sub("", output))
        for line, saved in BETTER.items():
            if line in output:
                want.remove(saved)
        assert [EXCHANGED.get(x, x) for x in operations(asm)] == [EXCHANGED.get(x, x) for x in want]

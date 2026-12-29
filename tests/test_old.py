"""The old runtime, emulator and prover's hints on this core, by the examples of their reference."""

from __future__ import annotations

import contextlib
import io
import re

import pytest

from tests import old
from thin import dsl

TEXT = (old.ROOT / "docs" / "lang.md").read_text()
EXAMPLE = re.compile(r"```python\n(.*?)```\n\n```(error|text)\n(.*?)```\n", re.S)


def alike(text: str) -> str:
    """What does not depend on where values are placed: registers and code offsets go."""
    text = re.sub(r"\{'v\d.*?\}", lambda m: str(sorted(re.findall(r": '(\w+)", m[0]))), text)
    return re.sub(r"'(exit|head|latch)': \d+|vadd \d+ \d+|vadd: \d+ inst.*sgpr \d+", "", text)


@pytest.mark.parametrize(
    ("code", "kind", "output"), EXAMPLE.findall(TEXT, TEXT.index("# 11. Compiling"))
)
def test_example(code, kind, output, tmp_path):
    file = tmp_path / "kernel.py"  # a generator's file is its identity
    file.write_text(code)
    scope = {n: getattr(dsl, n) for n in dsl.__all__} | {"__name__": "kernel"}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        try:
            exec(compile(code, str(file), "exec"), scope)
        except Exception as e:
            if kind == "text":
                raise
            print(f"{type(e).__name__}: {e}")
    assert alike(printed.getvalue()) == alike(output)

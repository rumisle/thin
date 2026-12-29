"""The old runtime, emulator and prover's hints on this core, by the examples of their reference."""

from __future__ import annotations

import contextlib
import io
import re

import numpy as np
import pytest

from tests import old
from thin import dsl
from thin.target import target_names, targeting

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


def summed(peel: int = 0):
    """z = x + 4 y for i < n: lanes of the last wave off, and a loop, some trips written out."""
    import thin

    def body(b, k):
        x, y, z, n = k.load()
        i = b.v.u32(k.wgid * 256 + k.tid, name="i")
        with b.lanes(i < n):
            off = b.v.u32(i * 4, name="off")
            total, more = b.v.u32(name="total"), b.v.u32(name="more")
            b.emit(dsl.O.global_load(total, off, x))
            b.emit(dsl.O.global_load(more, off, y))
            if not peel:
                b.wait(total, more)
            for _ in b.loop(4, peel=peel):
                if peel:  # the first trip's own copy waits, the loop does not
                    b.wait(total, more)
                total += more
            b.emit(dsl.O.global_store(off, total, z))

    args = dsl.Args(x=dsl.ptr, y=dsl.ptr, z=dsl.ptr, n=dsl.u32)
    return thin.KernelDef("summed", args, body, wgsize=256, max_grid=(8,))


@pytest.mark.parametrize("peel", [0, 1, 3])
@pytest.mark.parametrize("name", target_names())
def test_a_sum_on_the_emulator(name, peel):
    import thin

    with targeting(name):
        kernel = thin.compile(summed, peel=peel)
    for n in (1, 63, 64, 65, 255, 256, 1000):
        x, y, z = np.arange(n, dtype=np.uint32), np.full(n, 7, np.uint32), np.zeros(n, np.uint32)
        kernel.bind((n + 255) // 256, {"x": x, "y": y, "z": z, "n": n}).emulate()
        assert np.array_equal(z, x + 28)

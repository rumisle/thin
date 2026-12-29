"""Writes the instructions of code objects, a line each: target, bytes, LLVM's text.

uv run --no-project tests/disassembly.py OUT DIR...     # every code object below the DIRs
SAMPLE=1 ...                                            # two of each kind, to check in
"""

from __future__ import annotations

import gzip
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

TARGETS = {0x4E: "gfx1201", 0x4C: "gfx942", 0x4F: "gfx950"}  # e_flags' machine
LINE = re.compile(r"\s+(\S.*?)\s*// [0-9A-F]+: ([0-9A-F ]+?)(?: <.*)?$")


def instructions(path: Path) -> Iterator[tuple[str, str, str]]:
    """The instructions of a code object, but for what LLVM takes for none."""
    with path.open("rb") as f:
        head = f.read(64)
    if head[:4] != b"\x7fELF" or head[18:20] != b"\xe0\0" or head[48] not in TARGETS:
        return
    command = ["llvm-objdump", "-d", str(path)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as out:
        for line in out.stdout:
            if (k := LINE.match(line)) and not k[1].startswith((".long", "v_illegal")):
                code = b"".join(bytes.fromhex(w)[::-1] for w in k[2].split())
                yield TARGETS[head[48]], code.hex(), k[1]


def kind(target: str, code: str, text: str) -> str:
    """What two instructions share that differ in numbers only."""
    return f"{target} {len(code)} " + re.sub(r"0x[0-9a-f]+|\d+(?![\w.]*_)", "n", text)


if __name__ == "__main__":
    seen: dict[tuple[str, str, str], None] = {}
    kinds: Counter[str] = Counter()
    for path in sorted(p for d in sys.argv[2:] for p in Path(d).rglob("*") if p.is_file()):
        for row in instructions(path):
            if row not in seen and (not os.environ.get("SAMPLE") or kinds[kind(*row)] < 2):
                seen[row] = None
                kinds[kind(*row)] += 1
    with gzip.GzipFile(sys.argv[1], "wb", mtime=0) as out:
        out.write("".join("\t".join(row) + "\n" for row in sorted(seen)).encode())

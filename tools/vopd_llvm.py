"""Writes the VOPD legality cases for the differential test of thin's rules.

Random gfx1201 dual-issue encodings, each as llvm-mc disassembles it and
whether llvm-mc's assembler accepts that text (its operand-legality check);
the test is in crates/thin-targets/tests/decode.rs.

Needs llvm-mc with gfx1201. Run: uv run --no-sync python -m tools.vopd_llvm
"""

from __future__ import annotations

import json
import random
import re
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "crates/thin-targets/tests/data/target/vopd_llvm.json"
X_OPS = 14
Y_OPS = [*range(14), 16, 17, 18]
FMA_LIT = {1, 2}  # fmaak, fmamk


def source(rng: random.Random) -> int:
    """A 9-bit source: mostly a few VGPRs (bank clashes); an SGPR, constant or literal."""
    r = rng.random()
    if r < 0.7:
        return 256 + rng.randrange(12)
    if r < 0.82:
        return rng.randrange(4)
    if r < 0.95:
        return rng.choice([128, 129, 130, 193, 240, 242])
    return 255


def encode(rng: random.Random) -> bytes:
    """A random VOPD's bytes (its literal after, when it has one)."""
    opx, opy = rng.randrange(X_OPS), rng.choice(Y_OPS)
    srcx0, srcy0 = source(rng), source(rng)
    vsrcx1, vsrcy1 = rng.randrange(12), rng.randrange(12)
    vdstx, vdsty_hi = rng.randrange(12), rng.randrange(6)
    q = (
        srcx0
        | vsrcx1 << 9
        | opy << 17
        | opx << 22
        | 0b110010 << 26
        | srcy0 << 32
        | vsrcy1 << 41
        | vdsty_hi << 49
        | vdstx << 56
    )
    b = q.to_bytes(8, "little")
    if 255 in (srcx0, srcy0) or opx in FMA_LIT or opy in FMA_LIT:
        b += (0x3FC00000).to_bytes(4, "little")
    return b


def llvm(args: list[str], text: str) -> subprocess.CompletedProcess:
    """llvm-mc for gfx1201 on text."""
    cmd = ["llvm-mc", "-arch=amdgcn", "-mcpu=gfx1201", *args]
    return subprocess.run(cmd, input=text, capture_output=True, text=True, check=False)


def one(b: bytes) -> dict:
    """An encoding as llvm-mc disassembles it, and its assembler's verdict on that text."""
    dis = llvm(["-disassemble"], ",".join(f"0x{x:02x}" for x in b) + "\n")
    texts = [t.strip() for t in dis.stdout.splitlines() if t.strip() and not t.startswith("\t.")]
    if "invalid" in dis.stderr or len(texts) != 1 or not texts[0].startswith("v_dual_"):
        return {"hex": b.hex(), "text": None, "llvm_error": "not disassembled"}
    asm = llvm(["-show-encoding"], texts[0] + "\n")
    m = re.search(r"error: (.*)", asm.stderr)
    return {"hex": b.hex(), "text": texts[0], "llvm_error": m and m.group(1)}


def main() -> None:
    """Writes the cases."""
    from concurrent.futures import ThreadPoolExecutor

    rng = random.Random(20261202)
    raws = list(dict.fromkeys(encode(rng) for _ in range(3000)))
    with ThreadPoolExecutor(16) as pool:
        cases = list(pool.map(one, raws))
    version = llvm(["--version"], "").stdout.split("\n")[1].strip()
    OUT.write_text(json.dumps({"llvm": version, "cases": cases}, indent=0) + "\n")
    bad = sum(c["llvm_error"] is not None for c in cases)
    print(f"{len(cases)} cases, {bad} refused by llvm-mc -> {OUT}")


if __name__ == "__main__":
    main()

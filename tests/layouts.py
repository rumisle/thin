"""Writes tests/data/layouts.gz: CDNA's matrix forms as the old emulator runs them.

    uv run --project OLD --no-sync python tests/layouts.py OUT

What no chip was asked: forms of several blocks, `cbsz`, `abid`, `blgp` and sparse ones. The old
emulator places elements as AMD's `matrix_calculator.py` does. The values are small whole numbers:
only the places matter. The file is as `tests/captures.py` says.
"""

from __future__ import annotations

import gzip
import re
import sys
from pathlib import Path

import numpy as np

from thin.emu import Memory, load_kernel
from thin.target import targeting

RNG = np.random.default_rng(1)
# Exponent bits, fraction bits, bias.
FLOATS = {"f16": (5, 10, 15), "bf16": (8, 7, 127), "f32": (8, 23, 127), "xf32": (8, 23, 127)}
FLOATS |= {"f64": (11, 52, 1023), "fp8": (4, 3, 7), "bf8": (5, 2, 15)}
FNUZ = {"fp8": (4, 3, 8), "bf8": (5, 2, 16)}
PAIRS = np.array([0x4, 0x8, 0xC, 0x9, 0xD, 0xE], np.uint64)


def code(kind: str, x: int, target: str) -> tuple[int, int]:
    """The code of a whole number, and how many bits it has."""
    if kind[0] == "i":
        bits = int(kind[1:])
        return x & ((1 << bits) - 1), bits
    exp, frac, bias = (FNUZ if target == "gfx942" else {}).get(kind, FLOATS[kind])
    top = abs(x).bit_length() - 1
    size = (top + bias << frac) + ((abs(x) << frac >> top) - (1 << frac)) if x else 0
    return size | (x < 0) << (exp + frac), 1 + exp + frac


def values(kind: str, dwords: int, target: str, most: int) -> np.ndarray:
    """Registers full of small numbers, a row each."""
    rows = np.zeros((dwords, 64), np.uint32)
    count = 32 * dwords // code(kind, 0, target)[1]
    for lane in range(64):
        packed = 0
        for x in reversed(RNG.integers(-most, most + 1, count).tolist()):
            bits, size = code(kind, x, target)
            packed = packed << size | bits
        rows[:, lane] = [packed >> 32 * n & 0xFFFFFFFF for n in range(dwords)]
    return rows


def run(target: str, text: str, rows: np.ndarray, first: int, count: int) -> np.ndarray:
    """What `text` leaves in `count` registers from `first` on."""
    lines = ["s_load_dwordx2 s[4:5], s[0:1], 0x0", "v_lshlrev_b32 v220, 2, v0"]
    lines += ["s_waitcnt lgkmcnt(0)"]
    for n in range(len(rows)):
        lines += [f"v_add_u32 v221, {n * 256}, v220", f"global_load_dword v{n}, v221, s[4:5]"]
    lines += ["s_waitcnt vmcnt(0)", text, "s_nop 15", "s_nop 15", "s_endpgm"]
    with targeting(target):
        memory = Memory()
        data, args = memory.alloc("in", rows.size * 4), memory.alloc("args", 16, tagged=False)
        data.write(0, rows.astype("<u4").tobytes())
        args.write(0, np.array([data.base, 0], np.uint64).tobytes())
        kernel = load_kernel("".join(f"\t{x}\n" for x in lines), 224, 64, 0, memory)
        (wave,) = kernel.run_wg(args.base, (0, 0, 0), 1)
        return np.stack([wave.V[first + n] for n in range(count)])


def fields(kind: str, sparse: bool, blocks: int) -> list[str]:
    """The fields to try: every way to spread blocks on the f32 forms."""
    if sparse:
        return ["", " abid:1"]
    if kind == "f64":
        return ["", " neg:[1,0,0]", " neg:[0,1,1]"]
    if kind != "f32":
        return [""]
    shared = [f" cbsz:{c} abid:{a}" for c in range(1, 5) if 1 << c <= blocks for a in (0, 1)]
    return ["", *shared, *(f" blgp:{n}" for n in range(1, 8))]


def main() -> None:
    text = (Path(__file__).parents[1] / "tables/matrix.rs").read_text()
    out, seen = [], set()
    for name, target in re.findall(r'row\("(v_s?mf\w+)", (GFX9\d\d)', text):
        shape = re.match(r"v_(\w+?)_(\w\d+)_(\d+)x\d+x(\d+)(?:_(\d+)b)?_(\w+)$", name)
        if name in seen or "f8f6f4" in name:
            continue
        seen.add(name)
        op, of_d, m, k, blocks, kinds = shape.groups(default="1")
        m, k, blocks, sparse, target = int(m), int(k), int(blocks), op == "smfmac", target.lower()
        a, b = (kinds.split("_") * 2)[:2]
        size = [code(x, 0, target)[1] for x in (a, b, of_d)]
        da, db = (
            m * blocks * n * bits // 2048 for n, bits in zip((k >> sparse, k), size, strict=False)
        )
        dc = m * m * blocks * size[2] // 2048
        for field in fields(kinds, sparse, blocks):
            if field == " abid:1" and da > 2:
                continue  # The index register holds one set.
            at_b = da + da % 2
            at_c = at_b + db + db % 2
            at = at_c + dc + dc % 2
            rows = np.zeros((at + sparse, 64), np.uint32)
            rows[:da], rows[at_b : at_b + db] = (
                values(x, n, target, 4) for x, n in ((a, da), (b, db))
            )
            rows[at_c : at_c + dc] = values(of_d, dc, target, 100)
            regs = lambda n, count: f"v[{n}:{n + count - 1}]" if count > 1 else f"v{n}"  # noqa: E731
            sides = f"{regs(0, da)}, {regs(at_b, db)}"
            if sparse:
                picks = PAIRS[RNG.integers(0, 6, (8, 64))]
                rows[at] = sum(x << np.uint64(4 * n) for n, x in enumerate(picks))
                first, line = at_c, f"{name} {regs(at_c, dc)}, {sides}, v{at}{field}"
            else:
                first, line = at, f"{name} {regs(at, dc)}, {sides}, {regs(at_c, dc)}{field}"
            left = run(target, line, rows, first, dc)
            head = f"{target} 1 {len(rows)} {first} {dc} {line}\n"
            out.append(head.encode() + np.concatenate([rows, left]).astype("<u4").tobytes())
    Path(sys.argv[1]).write_bytes(gzip.compress(b"".join(out), 9, mtime=0))
    print(len(out), "cases")


if __name__ == "__main__":
    main()

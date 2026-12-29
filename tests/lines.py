"""Writes ``tests/data/lines.tsv.gz``: assembler lines, and their bytes by the old thin and LLVM.

    uv run --no-project tests/lines.py tests/data/lines.tsv.gz

A refused line has ``-`` for its bytes. Each instruction is written once as its operands want
it, and one of each shape also with every operand and field changed.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import sys
from itertools import count
from pathlib import Path
from zlib import crc32

OLD = Path(os.environ.get("THIN_OLD", Path.home() / "work" / "thin-public"))
DATA = OLD / "crates" / "thin-targets" / "data"

SAMPLE = int(os.environ.get("SAMPLE", "8"))
CONSTANTS = """0 64 65 -16 -17 0x1234 0x3c00 0x3f800000 0x12345678 0xffffffff 0x3ff0000000000000
    0.5 -4.0 0.15915494 0.1 3.0 1e30""".split()
NAMED = "vcc vcc_lo m0 exec exec_lo null scc src_shared_base ttmp9 off"
FIELDS = """offset:16 offset:-16 offset:4096 offset:65535 offset:8388607 offset0:1 offset1:255
    offset1:256 offen idxen offen|offset:16 idxen|offen sc0 sc1 nt glc th:TH_LOAD_NT
    th:TH_STORE_NT th:TH_ATOMIC_RETURN th:TH_ATOMIC_NT scope:SCOPE_DEV clamp mul:2
    div:2 op_sel:[1,0] op_sel:[1,0,0] op_sel:[0,1,1] op_sel:[1,0,1,1] op_sel_hi:[0,1]
    op_sel_hi:[0,1,0] neg_lo:[1,0] neg_lo:[1,1,1] neg_hi:[0,1] neg_hi:[0,0,1]
    byte_sel:1 byte_sel:3 bitop3:0xa8 bitop3:256 bound_ctrl:1 fi:1 bound_ctrl:1|fi:1
    cbsz:2 blgp:1 cbsz:4|blgp:2 abid:3 neg:[1,0,1] row_shl:1 row_shr:15 row_ror:0
    quad_perm:[0,1,2,3] quad_perm:[3,2,1,4] row_mirror row_xmask:3 row_share:2
    wave_shl:1 wave_rol:1 wave_shr:1 wave_ror:1 row_bcast:15 row_bcast:31
    row_newbcast:3 row_shl:1|row_mask:0x5|bank_mask:0xa row_half_mirror|bound_ctrl:1
    row_mirror|fi:1""".split()


def register(kind: str, bits: int, at: count) -> str:
    """A register the slot takes, a new one each time."""
    n = max(1, bits // 32)
    first = next(at) * 16 + 8
    if kind.startswith(("SREG", "SDST", "SSRC", "SMEM")):
        return f"s{first % 64}" if n == 1 else f"s[{first % 64}:{first % 64 + n - 1}]"
    file = "a" if kind in ("ACCVGPR", "SRC_ACCVGPR") else "v"
    return f"{file}{first}" if n == 1 else f"{file}[{first}:{first + n - 1}]"


def operand(kind: str, bits: int, wave: int, at: count) -> str:
    """What a slot of an instruction wants."""
    if kind == "VCC":
        return "vcc" if wave == 64 else "vcc_lo"
    if kind.startswith("SMEM_OFFSET"):
        return "0" if "NOK" in kind else "0x10"
    if "SREG_M0" in kind:
        return "s7"
    if kind == "LABEL":
        return ".L"
    if (
        kind in ("SIMM32", "HWREG")
        or kind.startswith("SIMM")
        or not re.search("SRC|SREG|SDST|VGPR", kind)
    ):
        return "hwreg(1, 0, 4)" if kind == "HWREG" else "3"
    return register(kind, bits, at)


def variants(kind: str, given: str, wave: int) -> list[str]:
    """Other things written in the slot."""
    if kind in ("LABEL", "VCC"):
        return ["s4", "s[4:5]"]
    n = re.fullmatch(r"([vsa])\[?(\d+)(?::(\d+)\])?", given)
    out = CONSTANTS + [n for n in NAMED.split() if wave == 64 or n not in ("vcc", "exec")]
    if n:
        first, last = int(n[2]), int(n[3] or n[2])
        width = last - first
        for file in "vsa":
            for lo, wide in (
                (4, width),
                (5, width),
                (4, width + 1),
                (4 if file == "s" else 200, width),
                (4, 0),
            ):
                out.append(f"{file}{lo}" if wide == 0 else f"{file}[{lo}:{lo + wide}]")
        out += [f"-{given}", f"|{given}|", f"-|{given}|"]
    return out


def lines(target: str) -> list[str]:
    """Every line to try."""
    wave = 32 if target == "gfx1201" else 64
    out, shapes = {}, {}
    for row in json.loads((DATA / target / "operand_table.json").read_text()):
        name = row["mnemonic"].removesuffix("+rtn")
        if name.startswith(("v_dual", "tbuffer")) or name.endswith("_sdwa"):
            continue
        at = count(0)
        kinds = [(k[4:], bits) for k, bits in row["slots"]]
        ops = [operand(k, bits, wave, at) for k, bits in kinds]
        sources = [i for i, (k, _) in enumerate(kinds) if k.startswith("SRC")]
        memory = re.search("VGLOBAL|GLBL|VSCRATCH|FLAT_SCRATCH", row["encoding"]) and len(kinds) > 2
        tail = " row_shl:1" if name.endswith("_dpp") else ""
        if "BUF" in row["encoding"] and kinds:
            ops[[k for k, _ in kinds].index("VGPR") if wave == 64 else 1] = "v20"
            tail += " offen" + " lds" * row["encoding"].endswith("lds")
        tail += " th:TH_ATOMIC_RETURN" * (
            "atomic" in name and "w" in row["roles"][0] and wave == 32
        )
        tail += " sc0" * ("atomic" in name and "w" in row["roles"][0] and wave == 64)
        line = lambda ops, more="": f"{name} {', '.join(ops)}{tail}{more}".strip()  # noqa: B023,E731
        both = [line(ops)]
        if memory:  # (the address with a base is one dword)
            i = next(
                i
                for i, (k, _) in enumerate(kinds)
                if k == "VGPR" and (i or "w" not in row["roles"][0])
            )
            both += [
                line([*ops[:i], "v20", *ops[i + 1 :]]),
                line([*ops[:-1], "off"]),
                line([*ops[:i], "off", *ops[i + 1 :]]),
            ]
        out.update(dict.fromkeys(both, True))
        # One instruction of each shape gets every variant.
        words = """mix dot pk mma mac 8 iu f16 f32 f64 sr scale bitop swap lane class ldexp mov cnd
            atomic store lds2 rev 2 co div"""
        shape = (row["encoding"], tuple(kinds), *(w in name for w in words.split()), tail)
        base = [
            x for x in both if x.endswith((" th:TH_ATOMIC_RETURN", ops[-1] if ops else name, tail))
        ][-1 if memory else 0]
        if shapes.setdefault(shape, name) != name:
            continue
        given = base.removesuffix(tail).partition(" ")[2].split(", ") if ops else []
        for i, (kind, _) in enumerate(kinds):
            for other in variants(kind, ops[i], wave):
                out.setdefault(line([*given[:i], other, *given[i + 1 :]]), False)
        for i in sources:
            for j in sources:
                if i < j:
                    for a, b in (
                        ("s4", "s5"),
                        ("s4", "s4"),
                        ("s4", "100"),
                        ("100", "100"),
                        ("100", "200"),
                        ("vcc" if wave == 64 else "vcc_lo", "s4"),
                    ):
                        out.setdefault(
                            line(
                                [a if k == i else b if k == j else x for k, x in enumerate(given)]
                            ),
                            False,
                        )
        for field in (f for f in FIELDS if f.split("|")[0].split(":")[0] not in tail):
            more = " " + field.replace("|", " ")
            control = tail and re.match("(row|wave)_(?!mask)|quad", field)
            out.setdefault(
                line(given, more).replace(tail, "") if control else line(given, more), False
            )
        if wave == 64 and kinds:
            out.setdefault(line([x.replace("v", "a", 1) for x in given]), False)
    # As written, and a sample of the variants.
    return [x for x, always in out.items() if always or crc32(x.encode()) % SAMPLE == 0]


def llvm(target: str, lines: list[str]) -> list[str]:
    """The bytes LLVM gives each line."""
    text = "\n".join([*lines, ".L:"]) + "\n"
    cmd = ["llvm-mc", "-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", "-show-encoding"]
    done = subprocess.run(cmd, input=text, capture_output=True, text=True, check=False)
    if done.returncode < 0:  # a line it crashes on: found by halves
        half = len(lines) // 2
        return llvm(target, lines[:half]) + llvm(target, lines[half:]) if half else ["-"]
    wrong = {int(n) for n in re.findall(r"^<stdin>:(\d+):\d+: error", done.stderr, re.M)}
    right = iter(re.findall(r"encoding: \[(.*?)\]", done.stdout))
    out = ["-" if n in wrong else next(right) for n in range(1, len(lines) + 1)]
    assert next(right, None) is None
    return [b.replace("0x", "").replace(",", "") for b in out]


def main() -> None:
    """Writes the file."""
    sys.path.insert(0, str(OLD / "python"))
    from thin import _native

    def ask(target: str, line: str) -> str:
        head = f'\t.amdgcn_target "amdgcn-amd-amdhsa--{target}"\n\t.text\n\t{line}\n'
        try:
            return _native.encode(head + (".L:\n" if ".L" in line else "")).hex()
        except ValueError:
            return "-"

    rows = []
    for target in ("gfx1201", "gfx942", "gfx950"):
        all_ = lines(target)
        rows += [
            f"{target}\t{ask(target, x)}\t{m}\t{x}\n"
            for x, m in zip(all_, llvm(target, all_), strict=True)
        ]
        print(target, len(all_))
    out = Path(sys.argv[1])
    out.write_bytes(gzip.compress("".join(rows).encode(), 9, mtime=0))
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()

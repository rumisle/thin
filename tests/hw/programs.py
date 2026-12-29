"""The fuzzer's programs on the chip: what they store, and every register they leave.

    uv run python -m tests.hw.programs make 10000 [first seed]          # where LLVM is
    THIN_GPU=.. tools/gpu.sh -- python -m tests.hw.programs run

``make`` takes the assembly of our compiler, fills all registers before it and stores them after it,
and has LLVM assemble hundreds of programs into one code object. So it also compares LLVM's bytes
with our encoder's. Their results depend on nothing but the program, but for registers that hold
addresses: those must differ by as much as the arrays' places do.
"""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import itertools
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

from tests import fuzz
from tests.emu import objects
from tests.emu.emulators import Launch

KEPT = Path.home() / ".cache/thin-next/hw/programs"
TOGETHER = 250
POISON = 0x7FC17FC1
WAVES, LANES = 8, 32
SCALARS = [*(f"s{k}" for k in range(98)), "vcc_lo", "vcc_hi", "m0"]
EXEC, SCC = len(SCALARS), len(SCALARS) + 1
"""Their places after the scalars, as EXEC is changed and SCC no operand."""
DUMP = 4 * fuzz.buffers()[1].size
"""Where in ``out`` the registers begin."""


@dataclasses.dataclass
class Program:
    """One of a code object's."""

    seed: int
    vgprs: int
    rest: list
    """The arguments after the arrays, a dword each."""

    @property
    def rows(self) -> int:
        """Of 32 dwords each: the VGPRs, then the scalars."""
        return self.vgprs + 4


def before(vgprs: int) -> str:
    """Fills every register but what the launch gives."""
    fill = [f"s_mov_b32 {s}, {POISON:#x}" for s in [*SCALARS[2:-1], "m0"]]
    fill += [f"v_mov_b32_e32 v{k}, {POISON:#x}" for k in range(1, vgprs + 2)]
    return "\n".join(["s_mov_b64 s[104:105], s[0:1]", *fill, "s_cmp_eq_u32 0, 1"])


def after(name: str, p: Program) -> str:
    """Stores them all."""
    at, one = f"v{p.vgprs}", f"v{p.vgprs + 1}"
    out = [
        f"{name}_after:",
        "s_wait_loadcnt 0\ns_wait_storecnt 0\ns_wait_dscnt 0\ns_wait_kmcnt 0",
        "s_wait_alu depctr_va_sdst(0) depctr_va_vcc(0) depctr_sa_sdst(0)",
        "s_cselect_b32 s101, 1, 0\ns_mov_b32 s100, exec_lo\ns_mov_b32 exec_lo, -1",
        # Each wave of each workgroup has its own part.
        "s_bfe_u32 s99, ttmp8, 0x50019\ns_lshl2_add_u32 s99, ttmp9, s99",
        f"s_mul_i32 s99, s99, {p.rows * 4 * LANES}\ns_add_u32 s99, s99, {DUMP}",
        "s_load_b64 s[102:103], s[104:105], 8\ns_wait_kmcnt 0",
        "s_add_u32 s102, s102, s99\ns_addc_u32 s103, s103, 0",
        f"s_wait_alu depctr_sa_sdst(0)\nv_mbcnt_lo_u32_b32 {at}, -1, 0",
        f"v_lshlrev_b32_e32 {at}, 2, {at}",
    ]
    out += [f"global_store_b32 {at}, v{k}, s[102:103] offset:{128 * k}" for k in range(p.vgprs)]
    for row, some in enumerate(itertools.batched([*SCALARS, "s100", "s101"], LANES)):
        out.append(f"v_mov_b32_e32 {one}, 0")
        out += [f"v_writelane_b32 {one}, {s}, {k}" for k, s in enumerate(some)]
        out.append(f"global_store_b32 {at}, {one}, s[102:103] offset:{128 * (p.vgprs + row)}")
        out.append("s_wait_storecnt 0")
    return "\n".join([*out, "s_endpgm"])


def define(name: str, code: str):
    """A program's kernel."""
    from thin import KernelDef, dsl

    def body(b, k):
        names = {n: getattr(dsl, n) for n in dsl.__all__} | {"b": b, "k": k}
        exec(fuzz.PRELUDE, names)
        exec(code, names)

    n, d = dsl.u32.within(1, 1 << 20), dsl.u32.within(1, 1000).divisor()
    args = dsl.Args(x=dsl.ptr, out=dsl.ptr, w=dsl.u64, n=n, d=d)
    return KernelDef(name, args, body, wgsize=128, max_grid=(2,))


def compiled(seed: int):
    """The program of a seed, its assembly and its code; nothing if the compiler refuses it."""
    import thin
    from thin.errors import Diag
    from thin.target import targeting

    name = f"k{seed}"
    code = fuzz.text(fuzz.Program(seed, "gfx1201").body)
    try:
        with targeting("gfx1201"):
            kernel = thin.compile(lambda: define(name, code))
    except Diag:
        return None
    x, out = fuzz.buffers()
    call = kernel.bind(2, {"x": x, "out": out, **fuzz.GIVEN})
    block, facts = call.block(lambda *_: 0), kernel.manifest
    if facts.sgpr > 98 or facts.vgpr > 254:
        return None
    p = Program(seed, facts.vgpr, np.frombuffer(block[16:], np.uint32).tolist())
    return p, kernel.asm, kernel.co


def together(seeds) -> str:
    """Makes one code object of the programs of some seeds."""
    all_ = [x for x in map(compiled, seeds) if x]
    bodies, metadata = [], []
    for p, asm, _ in all_:
        name = f"k{p.seed}"
        asm = re.sub(r" +//.*", "", asm)
        head, _, body = asm.partition(f"\n{name}:\n")
        code, _, tail = body.partition("\t.section\t.rodata")
        tail, _, meta = tail.partition("\t.amdgpu_metadata\n")
        # A label is a kernel's own.
        code = re.sub(r"\.L", f".L{p.seed}_", code).replace("s_endpgm", f"s_branch {name}_after")
        tail = re.sub(r"\.L", f".L{p.seed}_", tail)
        n = re.search(r"next_free_vgpr (\d+)", tail)
        tail = tail.replace(n[0], f"next_free_vgpr {p.vgprs + 2}")
        if not bodies:
            bodies.append("\n".join(head.split("\n")[:2]))
        begin = f"\t.text\n\t.globl {name}\n\t.p2align 8\n\t.type {name},@function\n{name}:\n"
        code = f"{before(p.vgprs)}\n{name}_from:\n{code}{after(name, p)}\n"
        bodies.append(f"{begin}{code}\t.section\t.rodata{tail}")
        metadata.append(meta.partition("amdhsa.kernels:\n")[2].partition("amdhsa.target")[0])
    end = "amdhsa.target: amdgcn-amd-amdhsa--gfx1201\namdhsa.version:\n  - 1\n  - 2\n...\n"
    meta = "\t.amdgpu_metadata\n---\namdhsa.kernels:\n" + "".join(metadata) + end
    image = objects.llvm(
        "gfx1201", "\n".join(bodies) + "\n" + meta + "\t.end_amdgpu_metadata\n", "-x"
    )
    wrong = [f"seed {p.seed}: {why}" for p, _, co in all_ if (why := _bytes(p, co, image))]
    path = KEPT / f"{seeds[0]:07}.co"
    path.write_bytes(image)
    path.with_suffix(".pickle").write_bytes(
        pickle.dumps([dataclasses.astuple(p) for p, _, _ in all_])
    )
    return "\n".join([f"{len(all_)} of {len(seeds)}, {len(image) >> 10} KB", *wrong])


def _bytes(p: Program, co: bytes, image: bytes) -> str:
    """Where LLVM's bytes for the program are not our encoder's."""

    def words(file, name):
        """A kernel's code up to its end."""
        symbols = _symbols(file)
        at, size = symbols[name]
        return np.frombuffer(file[at : at + size], np.uint32)

    ours = words(co, f"k{p.seed}")
    end = 0xBFB00000
    theirs = words(image, f"k{p.seed}")
    # (After what fills the registers: one dword and a constant each.)
    first = 1 + 2 * (len(SCALARS) - 2 + p.vgprs + 1) + 1
    theirs = theirs[first : first + len(ours)]
    wrong = np.flatnonzero((ours != theirs) & (ours != end))
    return (
        f"dword {wrong[0]}: {ours[wrong[0]]:#x}, LLVM {theirs[wrong[0]]:#x}" if wrong.size else ""
    )


def _symbols(file: bytes) -> dict:
    """Where each symbol's bytes are in an ELF file, and how many."""
    import struct

    (at,), (n,) = struct.unpack_from("<Q", file, 40), struct.unpack_from("<H", file, 60)
    parts = [struct.unpack_from("<IIQQQQIIQQ", file, at + 64 * k) for k in range(n)]
    table = next(s for s in parts if s[1] == 11)
    names, out = parts[table[6]][4], {}
    for place in range(table[4], table[4] + table[5], 24):
        name, _, _, section, value, size = struct.unpack_from("<IBBHQQ", file, place)
        end = file.index(b"\0", names + name)
        if section:
            out[file[names + name : end].decode()] = (
                value - parts[section][3] + parts[section][4],
                size,
            )
    return out


def make(count: int, first: int = 0, *more: int) -> None:
    """Makes the programs of so many seeds, and of ``more``."""
    KEPT.mkdir(parents=True, exist_ok=True)
    for path in KEPT.glob("*"):
        path.unlink()
    parts = [
        range(k, min(k + TOGETHER, first + count)) for k in range(first, first + count, TOGETHER)
    ]
    parts += [more] if more else []
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        for said in pool.map(together, parts):
            print(said, flush=True)


def launch(image: Path, p: Program) -> Launch:
    """A program's launch."""
    x, out = fuzz.buffers()
    out = np.r_[out, np.zeros(WAVES * p.rows * LANES, np.uint32)]
    return Launch(image, [x, out, *map(np.uint32, p.rest)], 2, 128, f"k{p.seed}")


def place(p: Program, k: int) -> str:
    """What the ``k``th dword of ``out`` is."""
    if k < DUMP // 4:
        return f"out[{k}]"
    wave, k = divmod(k - DUMP // 4, p.rows * LANES)
    row, lane = divmod(k, LANES)
    names = [*SCALARS, "exec", "scc"]
    what = f"v{row} of lane {lane}" if row < p.vgprs else names[(row - p.vgprs) * LANES + lane]
    return f"{what} in wave {wave}"


def run() -> int:
    """Compares them, and says how many are alike."""
    from tests.hw.chip import Chip

    counts, start = collections.Counter(), time.time()
    with Chip() as chip:
        for path in sorted(KEPT.glob("*.pickle")):
            for p in (Program(*x) for x in pickle.loads(path.read_bytes())):
                one = launch(path.with_suffix(".co"), p)
                emulated, ran = chip.both(one)
                if ran is None or ran.refused or ran.findings:
                    says = emulated.findings or [
                        emulated.refused or (ran.refused or ran.findings[0])
                    ]
                    counts["not run, or a finding"] += 1
                    print(f"seed {p.seed}: {says[0].text[:300]}")
                    continue
                a, b = emulated.memory[1], ran.memory[1]
                wrong = np.flatnonzero(a != b)
                # (An address, or a sum with one, is as far off as the arrays are.)
                for x, y in zip(emulated.places, ran.places, strict=True):
                    for apart in (x - y, (x >> 32) - (y >> 32)):
                        wrong = wrong[a[wrong] - b[wrong] != np.uint32(apart & 0xFFFFFFFF)]
                for seed in range(1, 4) if wrong.size else ():
                    c = chip.first.launch(dataclasses.replace(one, seed=seed)).memory[1]
                    wrong = wrong[a[wrong] == c[wrong]]
                counts["other bytes" if wrong.size else "alike"] += 1
                if wrong.size and counts["other bytes"] < 30:
                    places = ", ".join(place(p, k) for k in wrong[:4])
                    k = wrong[0]
                    print(f"seed {p.seed}: {wrong.size} dwords: {places}: "
                          f"emulator {a[k]:#x}, chip {b[k]:#x}", flush=True)  # fmt: skip
    print(f"{counts.total()} programs in {time.time() - start:.0f} s: {dict(counts)}")
    return counts["other bytes"]


if __name__ == "__main__":
    what, *more = sys.argv[1:]
    sys.exit(bool({"make": make, "run": run}[what](*map(int, more))))

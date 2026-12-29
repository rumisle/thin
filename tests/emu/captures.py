"""Single instructions as the hardware ran them, replayed on an emulator.

    uv run python -m tests.emu.captures [old|new] [instruction ...] [--all]

A few cases of each instruction are in ``tests/data/emu/captures.zip``; ``--all`` takes the whole
gfx1201 set from ``ISA_MODEL`` beside them. That is 430 files, 567,564 cases; its other 775, to 1.6
million cases, are copies to the byte, results too, as each round carried the ones before it on.
``--copies`` runs those as well.
``--pack`` writes the file anew.

A capture is an ``ISAEV001`` file: a header of ``key=value`` lines, a line ``chunk tag how cases
seed`` for each set of cases, and the words. A ``raw`` chunk's inputs come from its seed.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import gzip
import json
import os
import re
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

from tests.emu.emulators import OLD, Emulator, Launch
from tests.emu.objects import assembly, llvm

KEPT = Path(__file__).resolve().parents[1] / "data/emu/captures.zip"
MODEL = Path(os.environ.get("ISA_MODEL", Path.home() / "work/amdgpu-isa-model"))
MAGIC = b"ISAEV001"
# Kinds of a wave's lanes a case; of the others each case is a workgroup.
LANES = "valu vopc cndmask mad64 readfirstlane permlanex16 vgen".split()


@dataclasses.dataclass
class Capture:
    """Cases of one instruction, what went in and what came out, a row of words each."""

    name: str
    target: str
    image: bytes
    kernel: str
    inputs: np.ndarray
    outputs: np.ndarray
    lanes: int
    """The cases a workgroup runs."""

    def launch(self) -> Launch:
        """All of them at once."""
        args = [self.inputs.copy(), np.zeros_like(self.outputs)]
        wave = 32 if self.target == "gfx1201" else 64
        grid = len(self.inputs) // self.lanes
        return Launch(self.image, args, grid, wave, self.kernel, trusted=True)


def splitmix(seed: int, n: int) -> np.ndarray:
    """The first ``n`` words the capture tools' generator gives, their low 32 bits."""
    golden = np.uint64(0x9E3779B97F4A7C15)
    z = np.uint64(seed) + golden * np.arange(1, n + 1, dtype=np.uint64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return (z ^ (z >> np.uint64(31))).astype(np.uint32)


def inputs(kind: str, cases: int, words: int, seed: int) -> np.ndarray:
    """A ``raw`` chunk's inputs: random, but the same for a wave's lanes where it has one."""
    if not kind.startswith(tuple(LANES)):
        return splitmix(seed, cases * words).reshape(cases, words)
    scalars = {"vopc": [2], "cndmask": [2], "permlanex16": [1, 2]}.get(kind, [])
    lane = [k for k in range(words - 1) if k not in scalars]
    drawn = splitmix(seed, cases // 32 * (3 + 32 * len(lane))).reshape(cases // 32, -1)
    drawn[::2, 0] = 0xFFFFFFFF
    out = np.empty((cases // 32, 32, words), np.uint32)
    out[:, :, lane] = drawn[:, 3:].reshape(-1, 32, len(lane))
    for k, at in enumerate(scalars, 1):
        out[:, :, at] = drawn[:, k, None]
    out[:, :, words - 1] = drawn[:, 0, None]
    return out.reshape(cases, words)


def read(raw: bytes) -> tuple[dict, list]:
    """A file's header and its chunks: ``(line, inputs, outputs)``."""
    assert raw[:8] == MAGIC
    (size,) = struct.unpack("<I", raw[8:12])
    lines = raw[12 : 12 + size].decode().splitlines()
    meta = dict(line.split("=", 1) for line in lines if "=" in line)
    n, out = int(meta["in_words"]), int(meta["out_words"])
    words, at, chunks = np.frombuffer(raw[12 + size :], np.uint32), 0, []

    def take(cases, width):
        nonlocal at
        at += cases * width
        return words[at - cases * width : at].reshape(cases, width)

    for line in lines:
        if line.startswith("chunk "):
            _, _, how, cases, seed = line.split()
            cases = int(cases)
            given = inputs(meta["kind"], cases, n, int(seed)) if how == "raw" else take(cases, n)
            chunks.append((line, given, take(cases, out)))
    assert at == len(words)
    return meta, chunks


def write(meta: dict, chunks: list) -> bytes:
    """The file ``read`` reads."""
    header = "\n".join([*(f"{k}={v}" for k, v in meta.items()), *(line for line, _, _ in chunks)])
    words = [w for line, *both in chunks for w in (both[1:] if " raw " in line else both)]
    raw = header.encode()
    return MAGIC + struct.pack("<I", len(raw)) + raw + b"".join(w.tobytes() for w in words)


def capture(name: str, raw: bytes, image: bytes) -> Capture:
    """The capture a file holds, all its chunks as one."""
    meta, chunks = read(raw)
    lanes = {"gfx1201": 32}.get(meta["target"], 64)
    given, out = (np.concatenate([c[k] for c in chunks]) for k in (1, 2))
    each = lanes if meta["kind"].startswith(tuple(LANES)) else 1
    kernel = meta.get("kernel", f"probe_{meta['inst'].lower()}")
    return Capture(name, meta["target"], image, kernel, given, out, each)


def kept() -> list[Capture]:
    """The cases in the repository."""
    with zipfile.ZipFile(KEPT) as z:
        files = {n: z.read(n) for n in z.namelist()}
    return [
        capture(name.removesuffix(".isaev"), raw, files[f"{Path(name).parent}.co"])
        for name, raw in files.items()
        if name.endswith(".isaev")
    ]


def model(copies: bool = False) -> dict[str, tuple[bytes, str]]:
    """The whole gfx1201 set: a file and its probes' code object by name, a copy once if at all."""
    out, seen = {}, set()
    for path in sorted(MODEL.glob("evidence*/*.isaev")):
        raw = path.read_bytes()
        if copies or raw not in seen:
            seen.add(raw)
            part = path.parent.name.removeprefix("evidence").replace("-", "_")
            own = MODEL / f"build/probes{part}_gfx1201.co"
            image = own if own.exists() else MODEL / f"build/probes{part[:-3]}_gfx1201.co"
            out[f"{image.stem}/{path.name}"] = raw, image
    return out


# Writing the kept file.


def cdna(target: str) -> dict[str, tuple[bytes, bytes]]:
    """The old repository's captures of a target, as files of ours with a kernel each."""
    data = OLD / f"tests/data/emu/{target}_captures.json.gz"
    out = {}
    for case in json.loads(gzip.decompress(data.read_bytes()))["cases"]:
        word = lambda s, n: np.frombuffer(base64.b64decode(s), "<u4").reshape(n, -1)  # noqa: E731
        registers = [int(r) for r in case["inputs"]]
        given = np.concatenate([word(v, 1) for v in case["inputs"].values()]).T
        text = case["text"] if isinstance(case["text"], list) else [case["text"]]
        if case["dst"] not in registers:
            text = [f"v_mov_b32_e32 v{case['dst']}, 0", "s_nop 7", *text]
        name = case["name"].replace(" ", "_").replace("/", "_")
        chunks = [("captured", given, word(case["want"], case["lanes"]))]
        out[name] = single(target, name, registers, text, case["dst"], chunks)
    return out


def modes() -> dict[str, tuple[bytes, bytes]]:
    """The old repository's captures of gfx1201's float ops under other MODEs."""
    data = json.loads((OLD / "tests/data/emu/float_mode_gfx1201.json").read_text())
    store = ["ds_store_b32 v9, v10", "s_wait_dscnt 0", "ds_add_f32 v9, v11", "s_wait_dscnt 0"]
    ops = [*data["ops"], ["ds_add_f32", 1, [*store, "ds_load_b32 {d}, v9", "s_wait_dscnt 0"]]]
    out, before = {}, None
    for name, dwords, text in ops:
        text = [line.format(d="v20" if dwords == 1 else "v[20:21]") for line in text]
        slots = [name] if dwords == 1 else [f"{name}.lo", f"{name}.hi"]
        chunks = []
        for case in data["cases"]:
            wide = [np.array(case[k], np.uint64) for k in ("x64", "y64", "z64")]
            halves = [part for v in wide for part in (v & 0xFFFFFFFF, v >> np.uint64(32))]
            # The probe ran the ops one after another into one register: a half stays.
            old = case["out"][before] if before else [0] * 32
            values = [[case["mode"]] * 32, case["x"], case["y"], case["z"], *halves, old]
            values = dict(zip([9, 10, 11, 12, *range(14, 21)], values, strict=True))
            read = [
                r for r in values if r in (9, 20) or re.search(rf"v{r}\b|v\[{r & ~1}:", str(text))
            ]
            given = np.array([values[r] for r in read]).T
            want = np.array([case["out"][slot] for slot in slots]).T
            chunks.append((f"mode_{case['mode']:02x}", given, want))
        mode = [
            "v_readfirstlane_b32 s9, v9",
            "s_setreg_b32 hwreg(HW_REG_WAVE_MODE, 0, 8), s9",
            "v_lshlrev_b32_e32 v9, 2, v0",
        ]
        out[name] = single("gfx1201", name, read, [*mode, *text], 20, chunks)
        before = slots[0]
    return out


def single(target, name, registers, text, dst, chunks) -> tuple[bytes, bytes]:
    """The file of a capture and its kernel: a lane's inputs loaded, ``text``, its result stored."""
    dwords, n, rdna = chunks[0][2].shape[1], len(registers), target == "gfx1201"
    meta = {"target": target, "inst": name, "kind": "vgen", "kernel": "k"}
    meta |= {"in_words": n, "out_words": dwords}
    lines = [
        (f"chunk {tag} explicit {len(given)} 0", given.astype(np.uint32), want.astype(np.uint32))
        for tag, given, want in chunks
    ]
    load, group, shift, wait, end = (
        ("s_load_b128", "ttmp9", 5, ["s_wait_loadcnt 0"], [])
        if rdna
        else ("s_load_dwordx4", "s2", 6, ["s_waitcnt vmcnt(0)"], ["s_nop 15"] * 2)
    )
    size = "b32" if rdna else "dword"
    body = [
        f"{load} s[4:7], s[0:1], 0x0",
        f"v_mov_b32_e32 v120, {group}",
        f"v_lshl_add_u32 v120, v120, {shift}, v0",
        f"v_mul_u32_u24_e32 v121, {4 * n}, v120",
        f"v_mul_u32_u24_e32 v122, {4 * dwords}, v120",
        "s_wait_kmcnt 0" if rdna else "s_waitcnt lgkmcnt(0)",
        *(f"global_load_{size} v{r}, v121, s[4:5] offset:{4 * k}" for k, r in enumerate(registers)),
        *wait,
        *text,
        *end,
        *(f"global_store_{size} v122, v{dst + k}, s[6:7] offset:{4 * k}" for k in range(dwords)),
        "s_endpgm",
    ]
    image = llvm(target, assembly(target, "\n".join(body), ("ptr", "ptr"), lds=256))
    return write(meta, lines), image


def shorter(raw: bytes, most: int = 32) -> bytes:
    """The file with all its edge cases, up to 256, and ``most`` of its random ones."""
    meta, chunks = read(raw)
    out = []
    for line, *both in chunks:
        _, tag, how, cases, seed = line.split()
        n = min(int(cases), most if how == "raw" else 256)
        out.append((f"chunk {tag} {how} {n} {seed}", *(w[:n] for w in both)))
    return write(meta, out)


def pack() -> None:
    """Writes the kept file."""
    with zipfile.ZipFile(KEPT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:

        def add(name, raw):
            z.writestr(zipfile.ZipInfo(name), raw, zipfile.ZIP_DEFLATED)

        images = {}
        for name, (raw, image) in model().items():
            images[f"{image.stem}.co"] = image.read_bytes()
            add(name, shorter(raw))
        ours = {"modes": modes(), "gfx942": cdna("gfx942"), "gfx950": cdna("gfx950")}
        for part, captures in ours.items():
            for name, (raw, image) in captures.items():
                add(f"{part}/{name}/{name}.isaev", raw)
                images[f"{part}/{name}.co"] = image
        for name, image in images.items():
            add(name, image)
    print(f"{KEPT}: {KEPT.stat().st_size:,} bytes")


# Replaying.


@dataclasses.dataclass
class Result:
    """What an emulator made of a capture."""

    capture: Capture
    refused: str
    wrong: np.ndarray
    """The cases with a word that differs."""
    words: int
    """The words that differ."""
    got: np.ndarray | None = None

    def __str__(self) -> str:
        c = self.capture
        if self.refused:
            return f"{c.name}: {self.refused}"
        out = [f"{c.name}: {len(self.wrong)} of {len(c.inputs)} cases, {self.words} words"]
        for k in self.wrong[:3]:
            show = lambda row: " ".join(f"{w:08x}" for w in row)  # noqa: E731
            out.append(f"  case {k}: {show(c.inputs[k])}")
            out.append(f"    hardware {show(c.outputs[k])}, emulator {show(self.got[k])}")
        return "\n".join(out)


def replay(emulator: Emulator, captures: list[Capture]) -> list[Result]:
    """Runs them all."""
    out = []
    runs = emulator.launches([c.launch() for c in captures])
    for c, run in zip(captures, runs, strict=True):
        found = [f"{f.code}: {f.text}" for f in run.findings]
        why = run.refused.text if run.refused else "; ".join(found)
        differs = run.memory[1] != c.outputs
        wrong = np.flatnonzero(differs.any(1))
        out.append(Result(c, why, wrong, int(differs.sum()), run.memory[1]))
    return out


def main() -> int:
    """Replays what the command line asks for."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("emulator", nargs="?", default="new", choices=["old", "new"])
    parser.add_argument("instructions", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--copies", action="store_true")
    parser.add_argument("--pack", action="store_true")
    given = parser.parse_args()
    if given.pack:
        pack()
        return 0
    captures = kept()
    if given.all or given.copies:
        captures = [c for c in captures if not c.name.startswith("probes")]
        captures += [
            capture(name.removesuffix(".isaev"), raw, image.read_bytes())
            for name, (raw, image) in model(given.copies).items()
        ]
    wanted = [x.lower() for x in given.instructions]
    captures = [c for c in captures if not wanted or Path(c.name).name.lower() in wanted]
    with Emulator(given.emulator) as emulator:
        results = replay(emulator, captures)
    bad = [r for r in results if r.refused or r.words]
    print(*bad, sep="\n")
    cases = sum(len(r.capture.inputs) for r in results)
    refused, words = sum(bool(r.refused) for r in bad), sum(r.words for r in bad if not r.refused)
    print(f"{len(results)} captures, {cases:,} cases: {len(bad)} wrong", end=" ")
    print(f"({refused} not run), {words} words differ")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())

"""Whole kernels as an RX 9070 XT ran them: clang's and Triton's, and one that stores what a wave
finds at its start.

    uv run python -m tests.emu.kernels [old|new] [part of a name] [--all]

64 more launch workgroups that the GPU has room for or not. Their code, inputs and results are in
``tests/data/emu/kernels.npz``. ``--all`` adds the 256 MODEs under which one kernel runs 47 float
ops, from ``KERNELS_HW``. Those of `aoc` run too if they are there. ``--pack`` writes the file anew.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from tests.emu import aoc
from tests.emu.emulators import Emulator, Launch, Run

KEPT = Path(__file__).resolve().parents[1] / "data/emu/kernels.npz"
SOURCE = Path(
    os.environ.get("KERNELS_HW", Path.home() / "captures/emu-kernels-hw")
)


@dataclasses.dataclass
class Whole:
    """A launch and what the GPU gave: arrays by the place of their argument."""

    name: str
    launch: Launch
    gave: dict[int, np.ndarray]
    """Nothing where the GPU did not take the launch: its workgroup had no room."""

    def judge(self, run: Run) -> str:
        """How an emulator's results differ, if they do."""
        if not self.gave:
            code = run.refused and run.refused.code
            return "" if code in ("bad-launch", "refused") else "the hardware has no room for it"
        if self.name in aoc.WRONG:
            code = aoc.WRONG[self.name]
            return "" if {f.code for f in run.findings} == {code} else f"{code} is there"
        if run.refused or run.findings:
            return str(run.refused or run.findings[0])
        places = [k for k, a in enumerate(self.launch.args) if a.ndim]
        for at, want in self.gave.items():
            got = run.memory[places.index(at)]
            if self.name.startswith("abi"):
                return starts(self.launch.kernel, want, got)
            wrong = np.flatnonzero(got != want)
            if wrong.size:
                k = wrong[0]
                what = f"{wrong.size} of {want.size} words, the first {k}"
                return f"{what}: hardware {want[k]:#x}, emulator {got[k]:#x}"
        return ""


# What the kernels that store their start have in SGPRs, in this order: which of the dispatch
# packet's address, the queue's, the arguments', the dispatch's number, the scratch size, the
# workgroup's info.
USER = {
    "abi_a": "a",
    "abi_b": "pqadsi",
    "abi_c": "pa",
    "abi_d": "a",
    "abi_e": "adi",
    "abi_f": "qasi",
}
DWORDS = {"p": 2, "q": 2, "a": 2, "d": 2, "s": 1, "i": 1}
# A hidden argument's first byte and its bytes; those that are addresses, which are null or not.
HIDDEN = {
    **{name: (8 + 4 * k, 4) for k, name in enumerate(["count_x", "count_y", "count_z"])},
    **{name: (20 + 2 * k, 2) for k, name in enumerate(["size_x", "size_y", "size_z"])},
    **{name: (26 + 2 * k, 2) for k, name in enumerate(["rest_x", "rest_y", "rest_z"])},
    **{name: (48 + 8 * k, 8) for k, name in enumerate(["offset_x", "offset_y", "offset_z"])},
    **{"dims": (72, 2), "dynamic_lds": (128, 4), "private_base": (200, 4), "shared_base": (204, 4)},
}
ADDRESSES = {"hostcall": 88, "multigrid": 96, "heap": 104, "queue": 112, "completion": 120}


def records(out: np.ndarray) -> np.ndarray:
    """The waves' records, by workgroup and wave."""
    r = out[4 : 4 + 160 * int(out[0])].reshape(-1, 160)
    yz = np.where(r[:, 30] >> 30 & 1, r[:, 29], 0)
    return r[np.lexsort((r[:, 128] & 0x7FF, r[:, 30] >> 25 & 31, yz, r[:, 31]))]


def start(kernel: str, r: np.ndarray) -> dict:
    """What a record says that does not depend on the runtime's choices."""
    user, at = {}, 3
    for what in USER[kernel]:
        user[what] = int.from_bytes(r[at : at + DWORDS[what]].tobytes(), "little")
        at += DWORDS[what]
    block, wave = r[32:96].tobytes(), int(r[30])
    number = lambda at, n: int.from_bytes(block[at : at + n], "little")  # noqa: E731
    out = {"exec": int(r[1]), "mode": int(r[2]), "ttmp8": wave >> 25, "ttmp9": int(r[31])}
    out["ttmp7"] = int(r[29]) if wave >> 30 & 1 else None
    out |= {name: number(*place) for name, place in HIDDEN.items()}
    out |= {name: number(at, 8) != 0 for name, at in ADDRESSES.items()}
    out["queue_ptr"] = number(208, 8) == user["q"] if "q" in user else number(208, 8) != 0
    out["info"] = user.get("i")
    out["dispatch"] = "d" not in user or user["d"] % (1 << 25) == wave % (1 << 25)
    if "p" in user:
        out["packet"] = r[96:104].tolist()
        out["packet's arguments"] = int(r[106]) | int(r[107]) << 32 == user["a"]
    out["v0"] = r[128 : 128 + int(r[1]).bit_count()].tolist()
    return out


def starts(kernel: str, want: np.ndarray, got: np.ndarray) -> str:
    """How the waves' starts differ from the hardware's, if they do."""
    want, got = records(want), records(got)
    if len(want) != len(got):
        return f"{len(want)} waves on the hardware, {len(got)} here"
    for k, (a, b) in enumerate(zip(want, got, strict=True)):
        a, b = start(kernel, a), start(kernel, b)
        for name in a:
            if a[name] != b[name]:
                return f"wave {k}: {name} is {a[name]} on the hardware, {b[name]} here"
    return ""


def kept() -> list[Whole]:
    """The kernels in the repository."""
    out, z = [], np.load(KEPT)
    for name, about in json.loads(str(z["about"])).items():
        args = [z[f"{name}/{k}"] for k in range(about.pop("args"))]
        image = z[about.pop("image")].tobytes()
        gave = {k: z[f"{name}/gave/{k}"] for k in about.pop("gave")}
        grid, group = (tuple(about.pop(k)) for k in ("grid", "group"))
        launch = Launch(image, [a if a.ndim else a[()] for a in args], grid, group, **about)
        out.append(Whole(name, launch, gave))
    return out


def source(modes: bool) -> list[Whole]:
    """The kernels where they come from: those of the MODEs, or the others."""
    sys.path.insert(0, str(SOURCE))
    cases, out = importlib.import_module("cases"), []
    gpu, fits = (np.load(SOURCE / f"{name}.npz") for name in ("gpu", "fit"))
    for k, (name, image, kernel, grid, group, lds, args) in enumerate(cases.CASES):
        ran = fits if name.startswith("fit") else gpu
        gave = {j: ran[f"{name}/{j}"] for j in range(len(args)) if f"{name}/{j}" in ran.files}
        # (Of the hazard's kernels none ever showed it.)
        if (not gave and ran is gpu) or image.startswith("mode") != modes:
            continue
        given = [_words(a) for a in cases.inputs(k, args)]
        if image.startswith("abi"):
            given[0][:4] = 0
        image = (SOURCE / "co" / image).read_bytes()
        launch = Launch(image, given, grid, group, kernel, dynamic_lds=lds)
        out.append(Whole(name, launch, {j: _words(a) for j, a in gave.items()}))
    return out


def _words(a: np.ndarray) -> np.ndarray:
    """An array as numbers that are equal only where the bits are."""
    return a.view(f"u{a.dtype.itemsize}") if a.ndim else a


def pack() -> None:
    """Writes the kept file."""
    arrays, about = {}, {}
    for w in source(modes=False):
        one = w.launch
        image = f"image{hash(one.image)}"
        arrays[image] = np.frombuffer(one.image, np.uint8)
        arrays |= {f"{w.name}/{k}": a for k, a in enumerate(one.args)}
        arrays |= {f"{w.name}/gave/{k}": a for k, a in w.gave.items()}
        about[w.name] = {"image": image, "args": len(one.args), "gave": list(w.gave)}
        about[w.name] |= {"grid": one.grid, "group": one.group, "kernel": one.kernel}
        about[w.name] |= {"dynamic_lds": one.dynamic_lds}
    np.savez_compressed(KEPT, about=json.dumps(about), **arrays)
    print(f"{KEPT}: {KEPT.stat().st_size:,} bytes")


def main() -> int:
    """Runs them, and says what is not as on the hardware."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("emulator", nargs="?", default="new", choices=["old", "new"])
    parser.add_argument("name", nargs="?", default="")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--pack", action="store_true")
    given = parser.parse_args()
    if given.pack:
        pack()
        return 0
    solvers = [Whole(*x) for x in aoc.kept()]
    wholes = [
        w
        for w in kept() + solvers + (source(modes=True) if given.all else [])
        if given.name in w.name
    ]
    with Emulator(given.emulator) as emulator:
        judged = [(w, w.judge(emulator.launch(w.launch))) for w in wholes]
    print(*(f"{w.name}: {why}" for w, why in judged if why), sep="\n")
    print(f"{len(judged)} kernels, {sum(bool(why) for _, why in judged)} wrong")
    return any(why for _, why in judged)


if __name__ == "__main__":
    sys.exit(main())

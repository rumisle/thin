"""The old emulator and the new one behind one door, each in a process of its own.

    with Emulator("old") as emu:
        run = emu.launch(Launch(code_object, args=[x, y, z, n], grid=4, group=256))

A process each, as both packages are called ``thin``, and one that dies takes nothing with it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import os
import pickle
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
OLD = Path(os.environ.get("THIN_OLD", Path.home() / "work" / "thin-public"))
PYTHON = {"old": OLD / ".venv/bin/python"} | dict.fromkeys(
    ("new", "chip"), ROOT / ".venv/bin/python"
)

# What the old calls what the compiler has a code for, or would.
CODES = {
    "missing_wait": "missing-wait",
    "out_of_bounds": "out-of-bounds",
    "lds_race": "lds-race",
    "global_race": "global-race",
    "uninitialized_read": "uninitialized-read",
    "deadlock": "deadlock",
    "scope": "global-race",
    "hazard": "hazard",
    "hazard_hw": "hazard",
}
# What it says that is about itself, or about the launch.
QUIET = "launch", "unverified_semantics", "global_race_unverified", "same_address_store"


@dataclasses.dataclass
class Launch:
    """A kernel, its explicit arguments in order (an array is a buffer) and how many run it.

    A kernel whose metadata has one argument is given them as a struct.
    """

    image: bytes | Path
    """A code object, or its file: that is read once for all that are launched one after another."""
    args: list
    """Arrays and numpy scalars."""
    grid: int | tuple = 1
    """Workgroups."""
    group: int | tuple = 64
    """Work-items of one."""
    kernel: str | None = None
    dynamic_lds: int = 0
    """Bytes of LDS beside those the kernel says."""
    trusted: bool = False
    """Only what it computes is asked for: hazards are not."""
    ranks: int = 1
    """So many run it at once, each given its number after the other arguments."""
    seed: int | None = None
    """Turns by chance, or each wave as far as it goes. (Not on the old one.)"""


@dataclasses.dataclass
class Finding:
    """What an emulator says of a kernel."""

    code: str
    text: str
    offset: int | None = None
    """Of the instruction, from the start of the kernel's code."""


@dataclasses.dataclass
class Run:
    """What came of a launch."""

    memory: list
    """The launch's arrays, in order, after it."""
    findings: list[Finding] = dataclasses.field(default_factory=list)
    refused: Finding | None = None
    """What the emulator cannot do; the memory is then of no use."""
    places: list[int] = dataclasses.field(default_factory=list)
    """The arrays' addresses. (Not of the old one.)"""
    seconds: float = 0
    added: int = 0
    """Bytes by which the process grew to its most."""


class Emulator:
    """An emulator's process: ``old``, ``new``, or ``chip`` (`tests/hw`). A new one now and then, as
    the old one grows."""

    ASKED = 1000

    def __init__(self, name: str, threads: int | None = None, timeout: float = 600):
        self.name, self.timeout, self.process, self.left = name, timeout, None, 0
        self.env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1", "THIN_STORE": "off"}
        if threads:
            self.env["RAYON_NUM_THREADS"] = str(threads)

    def __enter__(self) -> Emulator:
        return self

    def __exit__(self, *_) -> None:
        if self.process:
            self.process.kill()
            self.process.communicate()
        self.process = None

    def launch(self, launch: Launch) -> Run:
        """Runs one launch."""
        return self.launches([launch])[0]

    def launches(self, launches: list[Launch]) -> list[Run]:
        """Runs them one after another, each on memory of its own."""
        return self.ask("run", launches)

    def ask(self, what: str, given):
        """What ``Server.<what>(given)`` gives in the process."""
        self.left -= 1
        if self.left < 0:
            self.__exit__()
        if not self.process:
            self.left = self.ASKED
            pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE}
            command = [PYTHON[self.name], HERE, self.name]
            self.process = subprocess.Popen(command, **pipes, env=self.env, cwd="/")
        late = threading.Timer(self.timeout, self.process.kill)
        late.start()
        try:
            pickle.dump((what, given), self.process.stdin)
            self.process.stdin.flush()
            answer = pickle.load(self.process.stdout)
        except (EOFError, BrokenPipeError, pickle.UnpicklingError):
            self.__exit__()
            raise RuntimeError(f"the {self.name} emulator died, or took {self.timeout} s") from None
        finally:
            late.cancel()
        if isinstance(answer, Exception):
            raise answer
        return answer


# What runs in the process.


def vm(what: str) -> int:
    """The bytes this process has (``VmRSS``), or the most it had since ``forget`` (``VmHWM``)."""
    return int(re.search(rf"{what}:\s+(\d+)", Path("/proc/self/status").read_text())[1]) * 1024


def forget() -> int:
    """Starts the count of the most memory anew, from what the process has now."""
    Path("/proc/self/clear_refs").write_text("5")
    return vm("VmRSS")


def block(args) -> bytes:
    """Arguments as one C struct, a buffer by its address."""
    out = b""
    for a in args:
        raw = a.to_bytes(8, "little") if isinstance(a, int) else a.tobytes()
        out += bytes(-len(out) % len(raw)) + raw
    return out


def entry(image: bytes | Path, kernel: str) -> int:
    """Where a kernel's code is loaded, from the start of its ELF file's addresses."""
    image = image if isinstance(image, bytes) else image.read_bytes()
    (at,), (n,) = struct.unpack_from("<Q", image, 40), struct.unpack_from("<H", image, 60)
    sections = [struct.unpack_from("<IIQQQQII", image, at + 64 * k) for k in range(n)]
    symbols = next(s for s in sections if s[1] == 11)  # SHT_DYNSYM
    names = sections[symbols[6]][4]
    for place in range(symbols[4], symbols[4] + symbols[5], 24):
        name, _, value = struct.unpack_from("<IIQ", image, place)
        if image[names + name : names + name + 256].startswith(kernel.encode() + b"\0"):
            return value
    raise ValueError(f"no symbol {kernel}")


def old(launch: Launch) -> Run:
    """The launch on the old emulator, every check on."""
    from thin.emu import Deadlock, EmuError, codeobject, hunting

    def refusal(text: str) -> Finding:
        place = re.search(r"\+0x([0-9a-f]+)", text)
        return Finding("refused", text, place and int(place[1], 16))

    def finding(f) -> Finding:
        at = f.site and f.site.offset and f.site.offset - entry(launch.image, kernel.symbol)
        return Finding(CODES.get(f.kind, f.kind), f.message, at)

    run, before = Run([a for a in launch.args if isinstance(a, np.ndarray)]), forget()
    start = time.perf_counter()
    if launch.ranks > 1:
        run.refused = Finding("refused", "several ranks: not asked of the old one")
        return run
    try:
        co = codeobject.CodeObject.read(launch.image)
        kernel, args, buffers = co.kernel(launch.kernel), launch.args, []
        if len(args) > 1 and sum(not a["kind"].startswith("hidden") for a in kernel.args) == 1:
            for k, a in enumerate(run.memory):
                buffers.append(co.memory.alloc(f"argument {k}", max(a.nbytes, 16)))
                buffers[k].write(0, a)
            bases = iter(b.base for b in buffers)
            args = [block(next(bases) if isinstance(a, np.ndarray) else a for a in args)]
        more = {"checks": {"hazards": "off"} if launch.trusted else hunting.CHECKS}
        more |= {"stall_rounds": 1000, "dynamic_lds": launch.dynamic_lds}
        done = kernel.launch(launch.grid, launch.group, args, **more)
        for a, b in zip(run.memory, buffers, strict=False):  # none, or one each
            a.reshape(-1).view(np.uint8)[:] = np.frombuffer(b.read(0, a.nbytes), np.uint8)
        run.findings = [finding(f) for f in done.findings if f.kind not in QUIET]
    except Deadlock as e:
        run.findings = [Finding("deadlock", str(e))]
    except EmuError as e:
        if e.finding and e.finding.kind in CODES:
            run.findings = [finding(e.finding)]
        else:
            run.refused = refusal(str(e))
            if e.finding and e.finding.site:
                run.refused.offset = finding(e.finding).offset
    except ValueError as e:
        run.refused = refusal(str(e))
    run.seconds, run.added = time.perf_counter() - start, vm("VmHWM") - before
    return run


@functools.lru_cache(2)
def read(image: bytes | Path):
    """The new emulator's code object."""
    from thin import emu

    return emu.CodeObject(image if isinstance(image, bytes) else image.read_bytes())


def new(launch: Launch) -> Run:
    """The launch on the new emulator."""
    from thin import emu
    from thin.errors import Diag

    def finding(f) -> Finding:
        # (A place is a disassembly and an address in it.)
        at = next((place[0][1] for place, _ in f.labels), None)
        at = at and at - entry(launch.image, kernel.name)
        return Finding(f.code, " ".join([f.message, *(t for _, t in f.labels), *f.notes]), at)

    def three(n) -> tuple:
        return (n, 1, 1) if isinstance(n, int) else (*n, 1, 1)[:3]

    run, before = Run([a for a in launch.args if isinstance(a, np.ndarray)]), forget()
    start = time.perf_counter()
    try:
        kernel = read(launch.image).kernel(launch.kernel)
        memory, slots = emu.Memory(), kernel._core.args
        group = three(launch.group)
        grid = [n * g for n, g in zip(three(launch.grid), group, strict=True)]
        shape = {"grid": grid, "group": group, "lds": launch.dynamic_lds}
        ranks = []
        for rank in range(launch.ranks):
            given = [*launch.args, *([np.uint32(rank)] if launch.ranks > 1 else [])]
            packed, args = len(given) > 1 and len(slots) == 1, []
            for k, a in enumerate(given):
                # (Some hand their pointers over as numbers, and none as 0.)
                buffer = not packed and slots[k][1] == "buffer"
                if a.ndim and not buffer:
                    a = np.uint64(memory.add(a, slots[not packed and k][0]))
                    run.places.append(int(a))
                args.append(int(a) if buffer and not a.ndim else a)
            if packed:
                args = [block(args).ljust(slots[0][-1], b"\0")]
            ranks.append([emu.Launch(kernel, *args, **shape)])
        threads = int(os.environ.get("RAYON_NUM_THREADS", 0)) or None
        emu.run(*ranks, memory=memory, seed=launch.seed, threads=threads)
        if not launch.trusted:
            kernel.check()
    except Diag as e:
        run.findings = [finding(f) for f in e.findings]
        no = "not-modelled", "bad-code-object", "bad-launch", "bad-argument"
        run.refused = next((f for f in run.findings if f.code in no), None)
    run.seconds, run.added = time.perf_counter() - start, vm("VmHWM") - before
    return run


def serve(name: str) -> None:
    """Answers what comes in, until nothing does."""
    answers, sys.stdout = sys.stdout.buffer, sys.stderr
    one = {"old": old, "new": new}.get(name)
    if name == "chip":
        from tests.hw.chip import run as one
    does = {"run": lambda launches: [one(x) for x in launches]}
    with contextlib.suppress(EOFError):
        while True:
            what, given = pickle.load(sys.stdin.buffer)
            try:
                answer = does[what](given)
            except BaseException as e:  # (what a panic is)
                answer = e if isinstance(e, Exception) else RuntimeError(str(e))
            pickle.dump(answer, answers)
            answers.flush()


if __name__ == "__main__":
    # The parent knows these classes as this module's.
    sys.path[0] = str(ROOT)
    from tests.emu.emulators import serve

    serve(sys.argv[1])

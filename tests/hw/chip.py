"""A gfx1201 chip as one more emulator: what `emulators.py` runs on the others, run on it.

    with Chip() as chip:
        chip.differ([Launch(code_object, args=[x, y, z, n], grid=4, group=256)])

What does not run clean on the emulator never reaches it. What hangs is killed, and ends it all.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import fcntl
import functools
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from tests.emu.emulators import Emulator, Finding, Launch, Run, block, read

LOCK = "/tmp/thin-gpu.lock"
"""Whoever launches on this machine's GPU holds it (flock) as long as the launch runs."""
BUSY = 10
"""Percent: someone else is at it."""


class NoChipError(Exception):
    """There is no gfx1201 to run on now, and why; or no longer."""


@functools.cache
def _chip() -> tuple[int, Path]:
    """Which of the GPUs that ROCm sees it is, and its directory in sysfs."""
    nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    each = (dict(x.split() for x in (n / "properties").read_text().splitlines())
            for n in sorted(nodes.glob("*"), key=lambda n: int(n.name)))  # fmt: skip
    gpus = [n for n in each if n["simd_count"] != "0"]
    for k, n in enumerate(gpus):
        if n["gfx_target_version"] == "120001":
            at = int(n["location_id"])
            pci = f"{int(n['domain']):04x}:{at >> 8:02x}:{at >> 3 & 31:02x}.{at & 7}"
            return k, Path("/sys/bus/pci/devices") / pci
    raise NoChipError("there is no gfx1201 here")


@contextlib.contextmanager
def alone(seconds: float = 60):
    """Holds the lock, once whoever has it is done."""
    late = time.time() + seconds
    with open(os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o666), "w") as file:
        while True:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > late:
                    raise NoChipError(f"another has {LOCK} for {seconds} s") from None
                time.sleep(0.001)
        yield


def _look(samples: int) -> None:
    """Refuses it if someone uses it. What we ran ourselves counts for a moment more."""
    time.sleep(0.2)
    busy = []
    for _ in range(samples):
        busy.append(int((_chip()[1] / "gpu_busy_percent").read_text()))
        time.sleep(0.1)
    if min(busy) > BUSY:
        raise NoChipError(f"the GPU is busy: {busy} percent")


def _resets() -> int:
    """How often the kernel's log says that a GPU was reset."""
    log = subprocess.run(["journalctl", "-kb", "-ocat"], capture_output=True, text=True).stdout
    return sum("GPU reset" in line for line in log.splitlines())


class Chip:
    """The chip, for as long as nobody else uses it and nothing goes wrong."""

    def __init__(self, seconds: float = 5):
        """A launch may take ``seconds``."""
        self._over = None
        with alone():
            _look(10)
        self._resets, self._looked = _resets(), time.time()
        self.first = Emulator("new")
        """The emulator that runs all first."""
        self._chip = Emulator("chip", timeout=seconds)
        self._chip.env["ROCR_VISIBLE_DEVICES"] = str(_chip()[0])

    def __enter__(self) -> Chip:
        return self

    def __exit__(self, *_) -> None:
        self._chip.__exit__()
        self.first.__exit__()
        if not self._over and _resets() > self._resets:
            raise self._end("the GPU was reset")

    def _end(self, why: str) -> NoChipError:
        self._over = self._over or NoChipError(why)
        self._chip.__exit__()
        return self._over

    def both(self, launch: Launch) -> tuple[Run, Run | None]:
        """What the emulator makes of it, and the chip, if it is clean. A `RuntimeError`: the chip
        stopped it."""
        run = self.first.launch(launch)
        clean = not run.refused and not run.findings
        return run, self._launch(launch) if clean else None

    def races(self, launch: Launch) -> Run:
        """What the chip makes of a kernel in which workgroups race, and nothing else is wrong."""
        run = self.first.launch(launch)
        others = [f.text for f in [run.refused, *run.findings] if f and f.code != "global-race"]
        if others:
            raise ValueError(others[0])
        return self._launch(launch)

    def unknown(self, launch: Launch, known: Launch) -> Run:
        """What the chip makes of a kernel that has an instruction the emulator does not know.
        ``known`` is the same one with another in its place, which must run clean."""
        run = self.first.launch(known)
        if run.refused or run.findings:
            raise ValueError((run.refused or run.findings[0]).text)
        return self._launch(launch)

    def _launch(self, launch: Launch) -> Run:
        if self._over:
            raise self._over
        try:
            with alone():
                if time.time() - self._looked > 2:
                    _look(3)
                    self._looked = time.time()
                start = time.time()
                return self._chip.launch(launch)
        except NoChipError as e:
            raise self._end(str(e)) from None
        except RuntimeError as e:
            # A queue that the chip ends for what a kernel did takes its process along, no more.
            late, resets = time.time() - start > self._chip.timeout, _resets() - self._resets
            if late or resets:
                why = f"`{launch.kernel}`: {e}; {resets} resets of the GPU"
                raise self._end(why) from None
            raise

    def differ(self, launches: list[Launch]) -> list[str]:
        """What each gives on the chip that it does not on the emulator. (An array whose bytes other
        orders of the waves change there too counts as alike.)"""
        return [self._differ(launch) for launch in launches]

    def _differ(self, launch: Launch) -> str:
        run, chip = self.both(launch)
        why = _differ(run, chip)
        if not why.startswith("array"):
            return why
        others = [self.first.launch(dataclasses.replace(launch, seed=n)) for n in range(1, 5)]
        for k, a in enumerate(run.memory):
            if any(a.tobytes() != other.memory[k].tobytes() for other in others):
                a[...] = chip.memory[k]
        return _differ(run, chip)


def _differ(run: Run, chip: Run | None) -> str:
    if chip is None or chip.refused:
        says = [chip.refused] if chip else [run.refused, *run.findings]
        return "not run: " + next(f.text for f in says if f)
    for k, (a, b) in enumerate(zip(run.memory, chip.memory, strict=True)):
        a, b = (x.reshape(-1).view(np.uint8) for x in (a, b))
        wrong = np.flatnonzero(a != b)
        if wrong.size:
            at = wrong[0] & ~3
            words = [bytes(x[at : at + 4])[::-1].hex() for x in (a, b)]
            what = f"array {k} in {wrong.size} bytes, the first at {at}"
            return f"{what}: emulator {words[0]}, chip {words[1]}"
    return "" if not chip.findings else chip.findings[0].text


# What runs in the process of the chip.

APART = 4096
"""Bytes between arrays, which a kernel must leave as they are."""
GUARD = 0xA5


class Hip:
    """HIP's library, on its first device."""

    def __init__(self):
        self._lib = ctypes.CDLL("libamdhip64.so.7")
        self._lib.hipGetErrorName.restype = ctypes.c_char_p
        self._image = self._module = None
        self._room, self._at = 0, ctypes.c_void_p()

    def __getattr__(self, name: str):
        def call(*args):
            code = getattr(self._lib, name)(*args)
            if code:
                raise RuntimeError(f"{name}: {self._lib.hipGetErrorName(code).decode()}")

        return call

    def function(self, image: bytes | Path, kernel: str) -> ctypes.c_void_p:
        """A kernel, of the last code object or a new one."""
        if image != self._image:
            if self._image:
                self.hipModuleUnload(self._module)
            self._image, self._module = None, ctypes.c_void_p()
            code = image if isinstance(image, bytes) else image.read_bytes()
            self.hipModuleLoadData(ctypes.byref(self._module), code)
            self._image = image
        out = ctypes.c_void_p()
        self.hipModuleGetFunction(ctypes.byref(out), self._module, kernel.encode())
        return out

    def room(self, size: int) -> int:
        """The address of so many bytes, which the next call gives again."""
        if size > self._room:
            if self._room:
                self.hipFree(self._at)
            self._room = max(size, 1 << 24)
            self.hipMalloc(ctypes.byref(self._at), ctypes.c_size_t(self._room))
        return self._at.value


@functools.cache
def _hip() -> Hip:
    return Hip()


def run(launch: Launch) -> Run:
    """The launch on the chip."""
    co, hip = read(launch.image), _hip()
    kernel = co.kernel(launch.kernel)
    out = Run([a for a in launch.args if isinstance(a, np.ndarray)])
    if co.target != "gfx1201" or launch.ranks > 1:
        out.refused = Finding("refused", "it is for another chip, or for several ranks")
        return out
    # All arrays go there and back in one piece.
    places, end = [], APART
    for a in out.memory:
        places.append(end)
        end = -(-(end + a.nbytes) // APART) * APART + APART
    here = np.full(end, GUARD, np.uint8)
    for a, at in zip(out.memory, places, strict=True):
        here[at : at + a.nbytes] = a.reshape(-1).view(np.uint8)
    base = hip.room(end)
    out.places = [base + at for at in places]
    there = iter(out.places)
    given = [np.uint64(next(there)) if isinstance(a, np.ndarray) else a for a in launch.args]
    args = _arguments(kernel, given)
    size, held = ctypes.c_size_t(len(args)), ctypes.create_string_buffer(args, len(args) or 1)
    # HIP_LAUNCH_PARAM_BUFFER_POINTER, _SIZE, _END
    extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(held), 2, ctypes.addressof(size), 3)
    three = [
        (n, 1, 1) if isinstance(n, int) else (*n, 1, 1)[:3] for n in (launch.grid, launch.group)
    ]
    shape = [ctypes.c_uint(n) for n in (*three[0], *three[1], launch.dynamic_lds)]
    f, start = hip.function(launch.image, kernel.name), time.perf_counter()
    pointer, bytes_ = here.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(end)
    hip.hipMemcpyHtoD(ctypes.c_void_p(base), pointer, bytes_)
    hip.hipModuleLaunchKernel(f, *shape, None, None, extra)
    hip.hipDeviceSynchronize()
    hip.hipMemcpyDtoH(pointer, ctypes.c_void_p(base), bytes_)
    out.seconds = time.perf_counter() - start
    for a, at in zip(out.memory, places, strict=True):
        a.reshape(-1).view(np.uint8)[:] = here[at : at + a.nbytes]
        here[at : at + a.nbytes] = GUARD
    if (here != GUARD).any():
        k = int((here != GUARD).argmax())
        after = sum(at <= k for at in places) - 1
        out.findings = [Finding("out-of-bounds", f"byte {k - places[after]} from array {after} on")]
    return out


def _arguments(kernel, given: list) -> bytes:
    """The block of a kernel's explicit arguments."""
    slots = kernel._core.args
    if len(given) > 1 and len(slots) == 1:
        return block([int(a) if a.dtype == np.uint64 else a for a in given]).ljust(
            slots[0][-1], b"\0"
        )
    out = bytearray(max((s[3] + s[4] for s in slots), default=0))
    for (*_, at, size), a in zip(slots, given, strict=True):
        out[at : at + size] = a.tobytes()
    return bytes(out)

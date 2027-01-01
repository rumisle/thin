"""The GPU by its render node: which parts of it are there, and its power state."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import os
import struct
from pathlib import Path

from thin.errors import LaunchError, fail

__all__ = ["Peak"]

# <drm/amdgpu_drm.h>: requests of ioctl, and what is asked with them.
CONTEXT, INFO = 0xC0106442, 0x40206445
NEW, FREE, STATE, SET_STATE = 1, 2, 5, 6
PEAK = 4
DEVICE, DEVICE_BYTES = 0x16, 440
ENGINES, UNITS, L2, L2_MISSING = 20, 56, 252, 360
"""Where its answer has the shader engines and their arrays, the compute units of each array as
bits, how many channels the L2 has, and those that are missing, as bits."""


def keeps_level(file: Path) -> None:
    """Refuses a GPU whose power level, in this file, would not come back after a profile."""
    level = file.read_text().strip() if file.exists() else "auto"
    if level == "auto" or level.startswith("profile_"):
        return
    fail(
        LaunchError,
        "profile",
        f"this GPU's power level was set by hand, to `{level}`, and a profile would end that",
        notes=["the driver goes to `auto` after it, without a limit on the clock that was set"],
        help=["profile(drop_limit=True) does it all the same: set the level again afterwards"],
    )


class Peak:
    """The GPU at the clocks of its peak power state, as long as the ``with`` lasts.

    In any other its blocks turn themselves off between two uses, and most counters stay 0. The
    driver gives the state to one process at a time, and takes it back when that ends. It then
    goes back to where it was only from `auto` and the `profile_*` levels: one that someone set by
    hand, as to limit the clock, is lost. That is refused, unless ``drop_limit``.
    """

    def __init__(self, pci: str, drop_limit: bool = False):
        if not drop_limit:
            keeps_level(Path(f"/sys/bus/pci/devices/{pci}/power_dpm_force_performance_level"))
        node = next(Path(f"/sys/bus/pci/devices/{pci}/drm").glob("renderD*"), None)
        try:
            self._file = os.open(f"/dev/dri/{node and node.name}", os.O_RDWR | os.O_CLOEXEC)
        except OSError as e:
            fail(LaunchError, "profile", f"the GPU's render node does not open: {e.strerror}")
        self._context = 0
        self.shape = self._shape()
        """Its WGPs, each by shader engine, array and number, and the channels of its L2."""

    def __enter__(self) -> Peak:
        try:
            self._context = self._ask(NEW)
            self._ask(SET_STATE, PEAK)
        except OSError as e:
            self.__exit__()
            what = f"the GPU does not go into its peak power state: {e.strerror}"
            held = e.errno == errno.EBUSY
            fail(LaunchError, "profile", what, notes=["another process holds it"] if held else [])
        return self

    def __exit__(self, *_) -> None:
        if self._context:
            self._ask(FREE)
        os.close(self._file)

    def _ask(self, what: int, flags: int = 0) -> int:
        room = bytearray(struct.pack("<4I", what, flags, self._context, 0))
        fcntl.ioctl(self._file, CONTEXT, room)
        return struct.unpack_from("<I", room)[0]

    @property
    def held(self) -> bool:
        """Whether it still is in that state: whoever may write to sysfs can change it."""
        return self._ask(STATE) == PEAK

    def _shape(self) -> tuple[list, list]:
        out = ctypes.create_string_buffer(DEVICE_BYTES)
        ask = struct.pack("<QII16x", ctypes.addressof(out), DEVICE_BYTES, DEVICE)
        fcntl.ioctl(self._file, INFO, ask)
        engines, arrays = struct.unpack_from("<II", out, ENGINES)
        # (Shader engines from 4 on are in the third and fourth place of the first four.)
        units = {
            (se, sa): struct.unpack_from("<I", out, UNITS + 16 * (se % 4) + 4 * (sa + se // 4 * 2))
            for se in range(engines)
            for sa in range(arrays)
        }
        wgps = [(*at, n) for at, (bits,) in units.items() for n in range(16) if bits >> 2 * n & 3]
        (channels,), (missing,) = (
            struct.unpack_from("<I", out, L2),
            struct.unpack_from("<Q", out, L2_MISSING),
        )
        return wgps, [n for n in range(channels) if not missing >> n & 1]

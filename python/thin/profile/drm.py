"""The GPU's DRM render node: its stable power state, held for one profile, and its L2 channels.

Most of the SQ and GL2C counters count only with the clock and power gating that the
driver's stable power states turn off. thin takes one the way Mesa does for its own counters
and thread traces: a DRM context on the GPU's render node asks for
``AMDGPU_CTX_STABLE_PSTATE_PEAK`` (``AMDGPU_CTX_OP_SET_STABLE_PSTATE``, amdgpu_drm.h). Peak,
not standard: standard pins the shader clock low, under the board's power limit (a power-bound
GEMM 2.7 x its time at a manual level), while at peak the power limit still sets the clock (1.25
x; the gating off and the memory clock held at its top move the balance: compute somewhat slower,
memory-bound work faster).
The driver gives it to one context at a time (another gets EBUSY) and takes it back when
the context closes, also when the process dies.

What the driver restores is the level it found, as one of the stable states: from ``manual``
(which is none of them) it returns to ``auto``. Restoring a site's own baseline (a manual
level, clock caps) after a profile is the site's job. thin never writes sysfs.
"""

from __future__ import annotations

import errno
import fcntl
import os
import struct

from thin.runtime.errors import LaunchError

__all__ = ["StablePstate", "l2_channels", "render_node"]

DRM_IOCTL_AMDGPU_CTX = (3 << 30) | (16 << 16) | (ord("d") << 8) | (0x40 + 0x02)
"""DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDGPU_CTX, union drm_amdgpu_ctx) (16 bytes)."""
OP_ALLOC, OP_FREE, OP_GET, OP_SET = 1, 2, 5, 6
"""AMDGPU_CTX_OP_ALLOC_CTX, _FREE_CTX, _GET_STABLE_PSTATE, _SET_STABLE_PSTATE."""
PEAK = 4
"""AMDGPU_CTX_STABLE_PSTATE_PEAK."""
DRM_IOCTL_AMDGPU_INFO = (1 << 30) | (32 << 16) | (ord("d") << 8) | (0x40 + 0x05)
"""DRM_IOW(DRM_COMMAND_BASE + DRM_AMDGPU_INFO, struct drm_amdgpu_info) (32 bytes)."""
INFO_DEV_INFO, DEV_INFO_BYTES = 0x16, 440
"""AMDGPU_INFO_DEV_INFO and the bytes of struct drm_amdgpu_info_device read."""
NUM_TCC_BLOCKS, TCC_DISABLED_MASK = 252, 360
"""Their offsets in struct drm_amdgpu_info_device (amdgpu_drm.h)."""


def render_node(node: int) -> str:
    """The DRM render node of a KFD topology node."""
    props = f"/sys/class/kfd/kfd/topology/nodes/{node}/properties"
    try:
        with open(props) as f:
            minor = next(int(x.split()[1]) for x in f if x.startswith("drm_render_minor "))
    except (OSError, StopIteration):
        raise LaunchError(f"profile: no DRM render node for KFD node {node} ({props})") from None
    return f"/dev/dri/renderD{minor}"


def l2_channels(path: str) -> list[int]:
    """The GPU's L2 (GL2C) channels, those not harvested.

    AMDGPU_INFO_DEV_INFO's num_tcc_blocks less its tcc_disabled_mask, as Mesa counts them.
    """
    import ctypes

    out = ctypes.create_string_buffer(DEV_INFO_BYTES)
    request = struct.pack("<QII16x", ctypes.addressof(out), DEV_INFO_BYTES, INFO_DEV_INFO)
    fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    try:
        fcntl.ioctl(fd, DRM_IOCTL_AMDGPU_INFO, request)
    except OSError as e:
        raise LaunchError(f"profile: AMDGPU_INFO_DEV_INFO on {path}: {e.strerror}") from None
    finally:
        os.close(fd)
    count = struct.unpack_from("<I", out.raw, NUM_TCC_BLOCKS)[0]
    disabled = struct.unpack_from("<Q", out.raw, TCC_DISABLED_MASK)[0]
    return [i for i in range(count) if not disabled >> i & 1]


class StablePstate:
    """A context manager: the GPU in the peak stable power state while inside."""

    def __init__(self, path: str):
        self.path = path
        self.fd, self.ctx = -1, 0

    def _ioctl(self, op: int, flags: int = 0) -> tuple[int, int]:
        buf = bytearray(struct.pack("<IIIi", op, flags, self.ctx, 0))
        try:
            fcntl.ioctl(self.fd, DRM_IOCTL_AMDGPU_CTX, buf)
        except OSError as e:
            return e.errno, 0
        return 0, struct.unpack_from("<I", buf)[0]

    def state(self) -> int:
        """The device's stable power state now (AMDGPU_CTX_STABLE_PSTATE_*)."""
        err, flags = self._ioctl(OP_GET)
        if err:
            raise LaunchError(f"profile: reading the stable power state: {os.strerror(err)}")
        return flags

    def __enter__(self) -> StablePstate:
        try:
            self.fd = os.open(self.path, os.O_RDWR | os.O_CLOEXEC)
        except OSError as e:
            raise LaunchError(f"profile: opening {self.path}: {e.strerror}") from None
        try:
            err, self.ctx = self._ioctl(OP_ALLOC)
            if err:
                raise LaunchError(f"profile: a DRM context on {self.path}: {os.strerror(err)}")
            err, _ = self._ioctl(OP_SET, PEAK)
            if err == errno.EBUSY:
                raise LaunchError(
                    f"profile: the GPU's stable power state is held by another process "
                    f"(AMDGPU_CTX_OP_SET_STABLE_PSTATE on {self.path}: EBUSY); the counters need "
                    "it, and one context holds it at a time"
                )
            if err:
                raise LaunchError(
                    f"profile: setting the peak stable power state on {self.path}: "
                    f"{os.strerror(err)}"
                )
        except BaseException:
            self._close()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self._close()

    def _close(self) -> None:
        if self.fd >= 0:
            if self.ctx:
                self._ioctl(OP_FREE)
            os.close(self.fd)
            self.fd, self.ctx = -1, 0

"""A device on the ROCm runtime's queue of thin's own, with PM4 around each launch.

HsaDevice implements the device-implementer protocol (thin.runtime.device): buffers are
allocations in VRAM, a launch is a kernel dispatch packet with its kernarg in VRAM, and
the perf counters and thread trace asked for are set up and read back by PM4 command
buffers (in executable host memory) run before and after the dispatch.
"""

from __future__ import annotations

import ctypes

from thin.profile import pm4
from thin.runtime.device import Device

__all__ = ["HsaDevice"]


class HsaDevice(Device):
    """One profile's device.

    ``arch`` is the module of the GPU's arch (thin.profile.gfx12), ``samples`` the counters to read,
    ``trace`` whether to trace.
    """

    def __init__(self, rt, arch, topo, samples=(), trace=False):
        super().__init__()
        self.rt, self.arch, self.topo = rt, arch, topo
        self.samples, self.trace = list(samples), trace
        self.mine: list[int] = []
        self.launches: list[dict] = []

    def _alloc(self, n: int, where: str = "vram") -> int:
        p = self.rt.alloc(n, where)
        self.mine.append(p)
        return p

    def alloc_bytes(self, n, fill, meta):
        """VRAM of n bytes, each ``fill``."""
        p = self._alloc(n)
        self.rt.write(p, bytes([fill]) * n)
        return p, p

    def write_bytes(self, allocation, offset, data):
        """Writes host bytes, synchronously."""
        self.rt.write(allocation + offset, data)

    def read_bytes(self, allocation, offset, n):
        """Reads n bytes, synchronously."""
        return self.rt.read(allocation + offset, n)

    def copy_bytes(self, dst, dst_offset, src, src_offset, n):
        """A copy after what is queued."""
        self.rt.finish()
        self.rt.copy(dst + dst_offset, src + src_offset, n)

    def fill_bytes(self, allocation, offset, n, byte):
        """A fill after what is queued."""
        self.rt.finish()
        self.rt.write(allocation + offset, bytes([byte]) * n)

    def sync(self, what):
        """Waits for the queue."""
        self.rt.finish()

    def free(self):
        """Frees every allocation of the device's."""
        for p in self.mine:
            self.rt.free(p)
        self.mine.clear()

    def load(self, image, code_object, asm, block, key):
        """The code object loaded on the runtime's agent."""
        return dict(self.rt.load(image, code_object.symbol), block=tuple(block))

    def _buffer(self, words: pm4.Stream) -> int:
        at = self._alloc(4 * len(words.dw), "code")
        ctypes.memmove(at, words.bytes(), 4 * len(words.dw))
        return at

    def run(self, code, key, grid, block, kernarg, what, cooperative):
        """The dispatch between its PM4 buffers; waits, then reads the counters and trace."""
        rt, arch, topo = self.rt, self.arch, self.topo
        args = self._alloc(max(len(kernarg), 64))
        rt.write(args, bytes(kernarg))
        before, after = pm4.Stream(arch.tables), pm4.Stream(arch.tables)
        out = trace = info = None
        slots = sum(len(s.instances) for s in self.samples)
        if self.samples:
            out = self._alloc(8 * slots, "host")
            ctypes.memset(out, 0, 8 * slots)
            arch.pmc_start(before, self.samples)
            arch.pmc_stop(after, self.samples, out)
        if self.trace:
            trace = self._alloc(arch.SQTT_WINDOW * topo.se)
            info = self._alloc(12 * topo.se, "host")
            ctypes.memset(info, 0, 12 * topo.se)
            arch.sqtt_start(before, topo, trace)
            arch.sqtt_stop(after, topo, info)
        if before.dw:
            rt.pm4(self._buffer(before), len(before.dw))
        rt.dispatch(code, grid, code["block"], args)
        if after.dw:
            rt.pm4(self._buffer(after), len(after.dw))
        rt.finish()
        launch: dict = {"kernel": key, "grid": tuple(grid), "block": tuple(code["block"])}
        if out is not None:
            launch["counters"] = ctypes.string_at(out, 8 * slots)
        if trace is not None:
            engines = []
            for se in range(topo.se):
                wptr, status, dropped = (ctypes.c_uint32 * 3).from_address(info + 12 * se)
                n = arch.trace_bytes(wptr)
                engines.append((rt.read(trace + se * arch.SQTT_WINDOW, n), status, dropped))
            launch["trace"] = engines
        self.launches.append(launch)

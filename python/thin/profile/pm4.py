"""PM4 command streams: type-3 packets over an arch's register table.

A table (``tables_<arch>``) gives each register's dword address and fields; the packet
layouts are the PM4 ones of the amdgpu headers (nvd.h for gfx10 to gfx12).
"""

from __future__ import annotations

import functools
import struct

__all__ = ["Stream"]

WAIT_EQUAL, WAIT_NOT_EQUAL = 3, 4
"""PACKET3_WAIT_REG_MEM__FUNCTION__EQUAL_TO_THE_REFERENCE_VALUE / __NOT_EQUAL_REFERENCE_VALUE."""
COPY_SRC_PERF, COPY_DST_MEMORY, COPY_WRITE_CONFIRM = 4, 2 << 8, 1 << 20
"""COPY_DATA's control: source a perf counter or register, destination memory (through L2),
confirm the write."""
EVENT_INDEX_PARTIAL_FLUSH = 4
"""The EVENT_WRITE index of a partial flush (CS_PARTIAL_FLUSH)."""


class Stream:
    """A PM4 dword stream over a register table (REGS, PM4 of a ``tables_<arch>`` module)."""

    def __init__(self, tables):
        self.t = tables
        self.dw: list[int] = []

    def packet(self, op: int, *body: int) -> None:
        """A type-3 packet: PACKET3(op, len(body) - 1) and its body."""
        self.dw += [(3 << 30) | ((op & 0xFF) << 8) | ((len(body) - 1) & 0x3FFF) << 16]
        self.dw += [v & 0xFFFFFFFF for v in body]

    def address(self, reg: str) -> int:
        """A register's dword address."""
        return self.t.REGS[reg][0]

    def encode(self, reg: str, **fields: int) -> int:
        """A register value of its named fields; refuses a field it lacks or a value too wide."""
        known = self.t.REGS[reg][1]
        out = 0
        for name, v in fields.items():
            shift, mask = known[name]
            if v & ~mask:
                raise ValueError(f"{reg}.{name} = {v:#x}: wider than its mask {mask:#x}")
            out |= v << shift
        return out

    def mask(self, reg: str, field: str) -> int:
        """A field's mask in place."""
        shift, mask = self.t.REGS[reg][1][field]
        return mask << shift

    def set(self, reg: str, *values: int, **fields: int) -> None:
        """Writes a register (and the ones after it, given several values).

        SET_SH_REG or SET_UCONFIG_REG by its address.
        """
        p, a = self.t.PM4, self.address(reg)
        values = values or (self.encode(reg, **fields),)
        if p["SET_SH_REG_START"] <= a < p["SET_UCONFIG_REG_START"]:
            self.packet(p["SET_SH_REG"], a - p["SET_SH_REG_START"], *values)
        elif a >= p["SET_UCONFIG_REG_START"]:
            self.packet(p["SET_UCONFIG_REG"], a - p["SET_UCONFIG_REG_START"], *values)
        else:
            raise ValueError(f"{reg} ({a:#x}) is no register a PM4 packet sets")

    def event(self, name: str, index: int = 0) -> None:
        """EVENT_WRITE of an event type (EVENTS)."""
        self.packet(self.t.PM4["EVENT_WRITE"], self.t.EVENTS[name] | (index << 8))

    def copy(self, reg: str, dst: int, confirm: bool = False) -> None:
        """COPY_DATA of a register to memory at dst."""
        ctrl = COPY_SRC_PERF | COPY_DST_MEMORY | (COPY_WRITE_CONFIRM if confirm else 0)
        self.packet(self.t.PM4["COPY_DATA"], ctrl, self.address(reg), 0, dst, dst >> 32)

    def wait(self, reg: str, field: str, function: int, value: int = 0) -> None:
        """WAIT_REG_MEM on a register's field (poll interval 4)."""
        self.packet(
            self.t.PM4["WAIT_REG_MEM"],
            function,
            self.address(reg),
            0,
            value,
            self.mask(reg, field),
            4,
        )

    def bytes(self) -> bytes:
        """The stream as little-endian dwords."""
        return struct.pack(f"<{len(self.dw)}I", *self.dw)


@functools.cache
def acquire_all_gcr() -> int:
    """ACQUIRE_MEM's GCR_CNTL (gfx10+, nvd.h) that flushes every cache.

    It invalidates the instruction, scalar, vector, GL1 and GL2 caches and writes GL2 and the
    metadata back.
    """
    gli, glm_wb, glm_inv, glk_wb, glk_inv, glv, gl1, gl2_inv, gl2_wb = (
        1 << 0,
        1 << 4,
        1 << 5,
        1 << 6,
        1 << 7,
        1 << 8,
        1 << 9,
        1 << 14,
        1 << 15,
    )
    return gli | glm_wb | glm_inv | glk_wb | glk_inv | glv | gl1 | gl2_inv | gl2_wb

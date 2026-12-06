"""Hardware perf counters and SQ thread traces of a launch: ``Bound.profile``.

``bound.profile(counters=..., trace=True)`` runs the Bound once on the GPU through the
ROCm runtime, on a queue of thin's own, with PM4 command buffers before and after its
dispatch that program and read the counters and the thread trace; the GPU is held in the
standard stable power state meanwhile (thin.profile.drm). It is the same execution path
as ``Bound.emulate`` (``joint_run``, here with an HsaDevice): the caller's arrays get the
outputs.

``profile`` only measures; it never runs the emulator. Two guards catch counters that did
not count: the power state must read back unchanged after the launch, and when SQ_WAVES is
read it must be the launch's wave count, with not every SQ_INSTS_* counter read at zero.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import cached_property

from thin.runtime.errors import LaunchError

__all__ = ["DEFAULT", "Profile", "Trace", "counter_names", "profile"]

DEFAULT = (
    "SQ_WAVES",
    "SQ_INSTS_VALU",
    "SQ_INSTS_SALU",
    "SQ_INSTS_SMEM",
    "SQ_INSTS_LDS",
    "SQ_INSTS_TEX_LOAD",
    "SQ_INSTS_TEX_STORE",
    "SQ_INSTS_FLAT",
    "GL2C_HIT",
    "GL2C_MISS",
    "GRBM_GUI_ACTIVE",
    "GRBM_COUNT",
)
"""The counters of ``profile(counters=None)``: the waves and the SQ instruction mix, L2 hits
and misses, and the GPU's busy and total clocks."""


def _arch(name: str):
    """The module of a target's profiling tables; refuses a target that has none."""
    import importlib

    from thin.target import target, target_names

    family = target(name).profile
    if family is None:
        profiled = ", ".join(n for n in target_names() if target(n).profile)
        raise LaunchError(f"profile: not supported on {name} (profiled: {profiled})")
    return importlib.import_module(f"thin.profile.{family}")


def counter_names(name: str | None = None) -> list[str]:
    """The counters ``profile`` reads on a target (by default the current one)."""
    from thin.target import target

    return sorted(_arch(name or target().name).COUNTERS)


# The program, as the trace and the listing see it.


class Program:
    """A code object's instructions: addresses, assembly texts, mnemonics, branch targets."""

    def __init__(self, co: bytes, symbol: str):
        from thin import _native, formats

        obj = formats.read(co)
        spec = _native.emu_load(co, symbol, None)
        self.starts = list(spec.starts())
        self.texts = list(spec.texts())
        self.mnemonics = [t.split()[0] if t.split() else "" for t in self.texts]
        text = next(s for s in obj.sections if s.name == ".text")
        self._code, self._base = obj.text, text.addr
        self._index = {a: i for i, a in enumerate(self.starts)}

    def branch_target(self, i: int) -> int:
        """The instruction a taken branch at i goes to (SOPP: simm16 dwords past the next)."""
        at = self.starts[i] - self._base
        word = int.from_bytes(self._code[at : at + 4], "little")
        simm = word & 0xFFFF
        simm -= (simm & 0x8000) << 1
        return self._index[self.starts[i] + 4 + 4 * simm]


# The trace.


@dataclass
class Trace:
    """A launch's thread trace.

    Each shader engine's bytes (with its status and dropped count), and the code object they trace.
    ``waves`` decodes them.
    """

    arch: str
    symbol: str
    code_object: bytes
    engines: list
    """Per shader engine: (trace bytes, SQ_THREAD_TRACE_STATUS, dropped count)."""

    @cached_property
    def program(self) -> Program:
        """The traced code object's instructions."""
        return Program(self.code_object, self.symbol)

    @cached_property
    def waves(self) -> list:
        """The traced waves (sqtt.TracedWave), engine by engine, each in the order it ended."""
        from thin.profile import sqtt

        untraced = _arch(self.arch).UNTRACED
        out = []
        for se, (data, _, _) in enumerate(self.engines):
            out += sqtt.waves(sqtt.decode(data), self.program, se, untraced)
        return out

    def listing(self, wave: int = 0) -> str:
        """One traced wave's instructions, a line each.

        Issue clock (from the wave's first), clocks since its previous traced instruction, address,
        assembly.
        """
        ws = self.waves
        if not ws:
            raise LaunchError(
                "profile: no traced wave (the trace follows SIMD 0 of WGP 0 of array 0 of each "
                "shader engine; a launch of few workgroups may not reach it)"
            )
        if not 0 <= wave < len(ws):
            raise LaunchError(f"profile: wave {wave} of {len(ws)} traced waves")
        w, p = ws[wave], self.program
        t0, prev = w.issued[0][0], w.issued[0][0]
        from thin.profile import gfx12

        data, status, dropped = self.engines[w.se]
        lost = dropped or status >> 24 & 1 or len(data) >= gfx12.SQTT_WINDOW - 32
        lines = [
            f"wave {wave}: SE{w.se} SIMD{w.simd} slot {w.slot}, {len(w.issued)} traced "
            f"instructions, {w.issued[-1][0] - t0} clocks"
            + (f" (SE{w.se}'s trace lost data: {dropped} dropped)" if lost else ""),
            f"{'clock':>8} {'stall':>6} {'pc':>8}  instruction",
        ]
        for t, i in w.issued:
            lines.append(f"{t - t0:8} {t - prev:6} {p.starts[i]:#8x}  {p.texts[i]}")
            prev = t
        return "\n".join(lines)


# The profile.


@dataclass
class Profile:
    """One profiled launch: its counters (each summed over its instances) and its trace."""

    kernel: str
    arch: str
    grid: tuple
    block: tuple
    counters: dict
    """Counter name → its count, summed over the block's instances."""
    trace: Trace | None = None


def sums(samples, raw: bytes) -> dict:
    """Each counter's instances summed (u64 each, low dword only where the counter is 32-bit)."""
    vals = struct.unpack(f"<{len(raw) // 8}Q", raw)
    return {s.name: sum(vals[s.slot : s.slot + len(s.instances)]) for s in samples}


def guard(counters: dict, waves: int) -> None:
    """Refuses counts that did not count (the requested counters only).

    SQ_WAVES, when read, must be the launch's wave count; and with it above zero, the SQ_INSTS_*
    counters read must not all be zero (the signature of gated SQ counters).
    """
    if "SQ_WAVES" not in counters:
        return
    if counters["SQ_WAVES"] != waves:
        raise LaunchError(
            f"profile: SQ_WAVES {counters['SQ_WAVES']}, the launch has {waves} waves: the "
            "counters did not count the launch"
        )
    insts = [n for n in counters if n.startswith("SQ_INSTS_")]
    if waves and insts and not any(counters[n] for n in insts):
        raise LaunchError(
            f"profile: {waves} waves and every SQ_INSTS_* counter read zero: the SQ counters are "
            "gated (the GPU was not in its standard stable power state while it ran)"
        )


def profile(bound, counters=None, trace=False) -> Profile:
    """Bound.profile: see the module's docstring."""
    from thin import formats
    from thin.profile.device import HsaDevice
    from thin.profile.drm import StablePstate, render_node
    from thin.runtime import hsa
    from thin.runtime.bound import HeldTable, joint_run
    from thin.target import target as target_of

    k = bound.kernel
    if bound.group is not None:
        raise LaunchError(f"{k.name}: profile runs one launch; a group's call is not profiled")
    if bound.co_resident:
        raise LaunchError(f"{k.name}: profile dispatches no cooperative launch (co_resident)")
    target = formats.read(k.co).target
    arch = _arch(target)
    names = list(DEFAULT if counters is None else counters)
    if not names and not trace:
        raise LaunchError(f"{k.name}: profile of no counter and no trace")
    rt = hsa.runtime(target)
    topo = arch.Topology.of_node(rt.node)
    try:
        samples = arch.plan(names, topo)
    except ValueError as e:
        raise LaunchError(f"{k.name}: profile: {e}") from None
    device = HsaDevice(rt, arch, topo, samples, trace)
    with StablePstate(render_node(rt.node)) as pstate:
        try:
            joint_run([bound], [device], HeldTable(), lambda _: "profiled", ())
        finally:
            if not device.closed:
                device.close()
        if pstate.state() != 1:
            raise LaunchError(
                f"{k.name}: profile: the GPU left the standard stable power state during the "
                "launch (another writer of its power level): the counts are not valid"
            )
    launch = device.launches[-1]
    got = sums(samples, launch.get("counters", b""))
    t = Trace(target, formats.read(k.co).symbol, bytes(k.co), launch["trace"]) if trace else None
    (gx, gy, gz), block = launch["grid"], launch["block"]
    guard(got, gx * gy * gz * -(-block[0] * block[1] // target_of(target).wave))
    return Profile(k.name, target, launch["grid"], block, got, t)

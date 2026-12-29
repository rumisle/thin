"""Where the time of a kernel goes, by the lines its author wrote.

    print(kernel(x=x, y=y, z=z, n=n).profile())

The call runs once on the GPU, between packets that start and read its counters and a trace of when
the waves of a few SIMDs issued what. The clocks before an instruction are of its line; those of a
wait are of the line that loaded what it waited for.
"""

from __future__ import annotations

import ctypes
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from thin import _core
from thin.errors import LaunchError, Spot, fail, refusing, spot
from thin.kernel import Call, Kernel, cdiv
from thin.profile.drm import Peak
from thin.profile.hsa import Queue
from thin.target import target

__all__ = ["STANDARD", "Line", "Profile", "profile"]

STANDARD = "SQ_WAVE_CYCLES", "SQ_INSTS_VALU", "GL2C_HIT", "GL2C_MISS", "GL2C_EA_RDREQ"
"""The counters of a profile that names none."""
ALWAYS = "SQ_WAVES", "GRBM_GUI_ACTIVE"


@dataclass(frozen=True)
class Line:
    """A line of the author's, and what it cost a wave."""

    share: float
    """Of the clocks of the traced waves."""
    clocks: float
    times: float
    """How often a wave ran it."""
    spot: Spot
    """Where it is, and its text."""
    waited: Spot | None
    """The line that waited longest for what this one loads."""


@dataclass(frozen=True)
class Profile:
    """What a run on the GPU cost."""

    kernel: Kernel
    counters: dict[str, int]
    """What each counted, all of its blocks added."""
    waves: int
    """How many waves the trace has from start to end."""
    lost: int
    """How many shader engines' traces lost something, and are left out."""
    rows: list = field(repr=False)
    """Each instruction: its place, its address, its text, how often the traced waves issued it, the
    clocks before it, and of those of a wait the row of what it waited for."""

    @property
    def clocks(self) -> int:
        """Those of all traced waves."""
        return sum(row[4] for row in self.rows)

    def lines(self) -> list[Line]:
        """The author's lines, the costliest first."""
        clocks, times, waits, spots = Counter(), Counter(), {}, {}

        def at(row) -> tuple:
            if row[0] not in spots:
                spots[row[0]] = spot(self.kernel.sites.place(row[0])[0])
            return spots[row[0]].file, spots[row[0]].line

        by = {}
        for row in self.rows:
            here = at(row)
            by.setdefault(here, spots[row[0]])
            times[here] = max(times[here], row[3])
            clocks[here] += row[4]
            for k, n in row[5]:
                there = at(self.rows[k])
                by.setdefault(there, spots[self.rows[k][0]])
                clocks[here] -= n
                clocks[there] += n
                waits.setdefault(there, Counter())[here] += n
        all_, waves = max(self.clocks, 1), max(self.waves, 1)
        return [
            Line(n / all_, n / waves, times[x] / waves, by[x], self._longest(waits.get(x), by))
            for x, n in clocks.most_common()
        ]

    def _longest(self, waits: Counter | None, by: dict) -> Spot | None:
        return by[waits.most_common(1)[0][0]] if waits else None

    def listing(self) -> str:
        """Its instructions, each with its line and the clocks before it: their share."""
        out, all_ = [f"{'share':>6} {'clocks':>7} {'times':>6}  address"], max(self.clocks, 1)
        for place, at, text, times, clocks, _ in self.rows:
            each, often = clocks / max(times, 1), times / max(self.waves, 1)
            line = f"{clocks / all_:6.1%} {each:7,.0f} {often:6.4g}  {at:#07x} {text}"
            out.append(f"{line:<90} {spot(self.kernel.sites.place(place)[0]).where}")
        return "\n".join(out)

    def __str__(self) -> str:
        c = self.counters
        clocks, waves = c["GRBM_GUI_ACTIVE"], c["SQ_WAVES"]
        out = [f"`{self.kernel.name}`: {waves:,} waves in {clocks:,} clocks"]
        if "SQ_WAVE_CYCLES" in c:
            out[0] += f", {c['SQ_WAVE_CYCLES'] / max(clocks, 1):,.0f} at a time"
        if asked := c.get("GL2C_HIT", 0) + c.get("GL2C_MISS", 0):
            out[0] += f"; the L2 had {c.get('GL2C_HIT', 0) / asked:.0%} of what they asked it for"
        each = self.clocks / max(self.waves, 1)
        out += [f"{self.waves} waves were traced, which took {each:,.0f} clocks each"]
        if self.lost:
            out[-1] += f"; the traces of {self.lost} shader engines lost something"
        if self.waves:
            out += ["", f"{'share':>6} {'clocks':>8} {'times':>6}"]
        seen = 0.0
        for line in self.lines() if self.waves else []:
            if seen > 0.98:
                break
            seen += line.share
            what = f"{line.share:6.1%} {line.clocks:8,.0f} {line.times:6.4g} | {line.spot.source}"
            wait = f", waited for at line {line.waited.line}" if line.waited else ""
            out.append(f"{what:<78} {line.spot.where}{wait}")
        out += [
            "",
            "The clocks are those of the GPU's peak power state: compare shares, not times.",
        ]
        return "\n".join(out)


def profile(call: Call, counters=STANDARD, *, seconds: float = 10) -> Profile:
    """Runs a call once on the GPU, and says what it cost: see `Call.profile`."""
    from thin.gpu import Room, place

    kernel, names = call.kernel, list(dict.fromkeys([*ALWAYS, *counters]))
    plan = refusing(_core.Plan, kernel.target, names)
    placed, _ = place(call)
    on, of, pci = placed.on, kernel.name, placed.on.pci()
    on.call("hipDeviceSynchronize", of=of)
    with Peak(pci) as peak:
        shape = peak.shape
        trace = Room(on, plan.WINDOW * len({w[0] for w in shape[0]}), of)
        block = Room(on, len(placed.block), of)
        block.write(np.frombuffer(placed.block or bytes(4), np.uint8), of)
        placed.there()
        try:
            with Queue(on.library, pci, of) as queue:
                results = queue.room(plan.results(shape))
                queue.packets(plan.before(shape, trace.address))
                queue.launch(kernel.co, of, call.grid, call.group, call.lds, block.address)
                queue.packets(plan.after(shape, results))
                if why := queue.wait(seconds):
                    on.lose(f"`{of}`: {why}")
                got = ctypes.string_at(results, plan.results(shape))
        except BaseException:
            _stop(on, pci, of)
            raise
        held = peak.held
    counted, engines = plan.read(shape, got)
    counted = dict(counted)
    _check(call, counted, held)
    traces = []
    for k, (wgp, size, lost) in enumerate(engines):
        if not lost:
            data = np.empty(size, np.uint8)
            trace.read(data, of, k * plan.WINDOW)
            traces.append((wgp, data.tobytes()))
    waves, rows = refusing(_core.costs, kernel._core, traces)
    placed.back()
    return Profile(kernel, counted, waves, len(engines) - len(traces), rows)


def _stop(on, pci: str, of: str) -> None:
    """Turns the trace off, before the memory it goes to is given back."""
    with Queue(on.library, pci, of) as queue:
        queue.packets(_core.Plan.stop())
        queue.wait(1)


def _check(call: Call, counted: dict, held: bool) -> None:
    """Refuses what was not counted right."""
    lanes = call.group[0] * call.group[1] * call.group[2]
    waves = call.workgroups * cdiv(lanes, target(call.kernel.target).wave)
    why = None
    if not held:
        why = "it left its peak power state while the kernel ran: something else sets it"
    elif counted["SQ_WAVES"] != waves:
        why = f"it counted {counted['SQ_WAVES']} waves, and the launch has {waves}"
    elif waves and counted.get("SQ_INSTS_VALU") == 0 == counted.get("SQ_WAVE_CYCLES", 0):
        why = "its counters stood still"
    if why:
        what = f"what the GPU counted of `{call.kernel.name}` cannot be right"
        fail(LaunchError, "profile", what, notes=[why], help=["profile it again"])

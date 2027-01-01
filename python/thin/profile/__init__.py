"""Where the time of a kernel goes, by the lines its author wrote.

    print(kernel(x=x, y=y, z=z, n=n).profile())

The call runs once on the GPU, between packets that start and read its counters and a trace of when
the waves of a few SIMDs issued what. The clocks before an instruction are of its line; those of a
wait are of the line that loaded what it waited for.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from thin import _core
from thin.errors import LaunchError, fail, refusing, spot
from thin.kernel import Call, Kernel, cdiv
from thin.profile.drm import Peak
from thin.profile.hsa import Queue
from thin.target import target

__all__ = ["STANDARD", "Line", "Profile", "profile"]

STANDARD = "SQ_INSTS_VALU", "GL2C_HIT", "GL2C_MISS", "GL2C_EA_RDREQ"
"""The counters of a profile that names none."""
ALWAYS = "SQ_WAVES", "SQ_WAVE_CYCLES"


SHOWN = 24
"""Lines that a printed profile has at most."""


@dataclass(frozen=True)
class Line:
    """A line of the author's, and what it cost a traced wave."""

    share: float
    """Of the clocks of the traced waves."""
    clocks: float
    times: float
    """How often a wave ran it."""
    text: str
    where: str
    """Its file and number; none for the time before a wave's first line and after its last."""
    waited: str
    """The line that waited longest for what this one loads, if one did."""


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
    around: tuple[int, int]
    """The clocks of the traced waves before their first instruction and after their last."""
    rows: list = field(repr=False)
    """Each instruction: its place, its address, its text, how often the traced waves issued it, the
    clocks before it, and of those of a wait the row of what it waited for."""

    @property
    def clocks(self) -> int:
        """Those of all traced waves."""
        return sum(self.around) + sum(row[4] for row in self.rows)

    def lines(self) -> list[Line]:
        """The author's lines, the costliest first."""
        clocks, times, waits, texts = Counter(), Counter(), defaultdict(Counter), {}
        places = [spot(self.kernel.sites.place(row[0])[0]) for row in self.rows]
        for row, place in zip(self.rows, places, strict=True):
            here = place.where
            texts[here] = place.source
            times[here] = max(times[here], row[3])
            clocks[here] += row[4]
            for k, n in row[5]:
                there = places[k].where
                clocks[here] -= n
                clocks[there] += n
                waits[there][here] += n
        texts |= {"": "(before its first instruction)", " ": "(after its last)"}
        clocks[""], clocks[" "] = self.around
        times[""] = times[" "] = self.waves
        all_, waves = max(self.clocks, 1), max(self.waves, 1)
        return [
            Line(
                share=n / all_,
                clocks=n / waves,
                times=times[x] / waves,
                text=texts[x],
                where=x.strip(),
                waited=next((y for y, _ in waits[x].most_common(1)), ""),
            )
            for x, n in clocks.most_common()
        ]

    def listing(self) -> str:
        """Its instructions, each with its line and the clocks before it: their share."""
        out, all_ = [f"{'share':>6} {'clocks':>7} {'times':>6}  address"], max(self.clocks, 1)
        for place, at, text, times, clocks, _ in self.rows:
            each, often = clocks / max(times, 1), times / max(self.waves, 1)
            line = f"{clocks / all_:6.1%} {each:7,.0f} {often:6.4g}  {at:#07x} {text}"
            out.append(f"{line:<90} {spot(self.kernel.sites.place(place)[0]).where}")
        return "\n".join(out)

    def __str__(self) -> str:
        c, waves = self.counters, max(self.waves, 1)
        out = f"`{self.kernel.name}`: {c['SQ_WAVES']:,} waves"
        out += f" of {c['SQ_WAVE_CYCLES'] / max(c['SQ_WAVES'], 1):,.0f} clocks"
        if asked := c.get("GL2C_HIT", 0) + c.get("GL2C_MISS", 0):
            out += f"; the L2 had {c.get('GL2C_HIT', 0) / asked:.0%} of what they asked it for"
        out += f"\n{self.waves} of them traced, of {self.clocks / waves:,.0f} clocks"
        if self.lost:
            out += f"; the traces of {self.lost} shader engines lost something"
        if not self.waves:
            return out + "\nnone ran where the trace looks: give it more workgroups"
        lines = self.lines()
        first = [x for x in lines[:SHOWN] if x.share >= 0.001]
        rows = [f"{x.share:6.1%} {x.clocks:8,.0f} {x.times:6.4g} | {x.text:.52}" for x in first]
        waits = [x.waited and f", waited for at {x.waited.rpartition(':')[2]}" for x in first]
        out += f"\n\n{'share':>6} {'clocks':>8} {'times':>6}"
        for row, x, wait in zip(rows, first, waits, strict=True):
            out += f"\n{row:<77} {x.where}{wait}".rstrip()
        if rest := lines[len(first) :]:
            out += f"\n{sum(x.share for x in rest):6.1%} on {len(rest)} other lines"
        return out + "\n\nThe clocks are of the GPU's peak power state: compare shares, not times."


def profile(
    call: Call, counters=STANDARD, *, seconds: float = 10, drop_limit: bool = False
) -> Profile:
    """Runs a call once on the GPU, and says what it cost: see `Call.profile`."""
    from thin.gpu import Room, place

    kernel, names = call.kernel, list(dict.fromkeys([*ALWAYS, *counters]))
    plan = refusing(_core.Plan, kernel.target, names)
    placed, _ = place(call)
    on, of, pci = placed.on, kernel.name, placed.on.pci()
    on.call("hipDeviceSynchronize", of=of)
    placed.there()
    block = Room(on, len(placed.block), of)
    block.write(np.frombuffer(placed.block or bytes(4), np.uint8), of)
    with Peak(pci, drop_limit) as peak:
        room = Room(on, plan.room(peak.shape), of)
        before, after = plan.packets(peak.shape, room.address)
        try:
            with Queue(on.library, pci, of) as queue:
                queue.packets(before)
                queue.launch(kernel.co, of, call.grid, call.group, call.lds, block.address)
                queue.packets(after)
                if why := queue.wait(seconds):
                    on.lose(f"`{of}`: {why}")
        except BaseException:
            # (Or the trace would go on into memory that is given back.)
            with Queue(on.library, pci, of) as queue:
                queue.packets(plan.stop())
                queue.wait(1)
            raise
        held = peak.held

    def read(start: int, size: int) -> bytes:
        out = np.empty(size, np.uint8)
        room.read(out, of, start)
        return out.tobytes()

    counted, traces = plan.read(peak.shape, read(0, plan.HEAD))
    counted = dict(counted)
    _check(call, counted, held)
    whole = [(wgp, read(at, size)) for wgp, at, size, lost in traces if not lost]
    waves, around, rows = refusing(_core.costs, kernel._core, whole)
    placed.back()
    return Profile(kernel, counted, waves, len(traces) - len(whole), tuple(around), rows)


def _check(call: Call, counted: dict, held: bool) -> None:
    """Refuses what was not counted right."""
    lanes = call.group[0] * call.group[1] * call.group[2]
    waves = call.workgroups * cdiv(lanes, target(call.kernel.target).wave)
    why = None
    if not held:
        why = "it left its peak power state while the kernel ran: something else sets it"
    elif counted["SQ_WAVES"] != waves:
        why = f"it counted {counted['SQ_WAVES']} waves, and the launch has {waves}"
    elif waves and counted.get("SQ_INSTS_VALU") == 0:
        why = "its counters stood still"
    if why:
        what = f"what the GPU counted of `{call.kernel.name}` cannot be right"
        fail(LaunchError, "profile", what, notes=[why], help=["profile it again"])

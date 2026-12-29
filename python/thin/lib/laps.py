"""A kernel's own clock: each wave notes when it was where.

    laps = Laps(["loaded", "stored"], wgsize=256)
    ...
    lp = laps.begin(b, k)
    ... ; lp.lap("loaded"); ... ; lp.lap("stored")      # in a loop: lp.record() after each round
    lp.end()

    print(laps.decode(call.owned["laps"], workgroups))

Clocks are kept in registers until the end, so that a lap costs an instruction and no memory.
"""

from __future__ import annotations

import numpy as np

from thin.dsl import O, lane_write, lib_arg, mul_wide, scratch
from thin.errors import FormError, fail
from thin.target import target

__all__ = ["Laps", "Timeline"]


def _refuse(what: str) -> None:
    fail(FormError, "bad-laps", what)


class Laps:
    """Laps by name, in the order a round takes them."""

    def __init__(self, names, wgsize: int, keep: str = "last", records: int | None = None, on=True):
        """Keeps ``records`` rounds, the ``last`` or the ``first``: a wave's lanes at most.

        Not ``on``, it adds nothing to the kernel.
        """
        self.names, wave = tuple(names), target().wave
        records = wave if records is None else records
        if not self.names or len({*self.names}) < len(self.names):
            _refuse(f"laps {self.names}: one or more, each once")
        if type(wgsize) is not int or wgsize < 1 or wgsize % wave:
            _refuse(f"wgsize is {wgsize!r}: whole waves, of {wave} lanes each")
        if keep not in ("last", "first"):
            _refuse(f'keep is {keep!r}: "last" or "first"')
        if type(records) is not int or not 1 <= records <= wave:
            _refuse(f"records is {records!r}: 1 to {wave}")
        self.keep, self.records, self.on = keep, records, on
        self.waves, self.wave, self.mhz = wgsize // wave, wave, target().real_mhz
        self._shape = self.waves, 1 + len(self.names), wave
        """Of a workgroup's records: a row of clocks and one for each lap, for each wave."""

    def args(self) -> dict:
        """The argument it adds."""
        return {"laps": lib_arg(scratch, "laps")} if self.on else {}

    def sizes(self, workgroups: int) -> dict:
        """The bytes of its memory."""
        return {"laps": 4 * workgroups * int(np.prod(self._shape))} if self.on else {}

    def begin(self, b, k) -> _Off:
        """Starts the clock in a body."""
        return _On(self, b, k) if self.on else _Off(self)

    def decode(self, data, workgroups: int) -> Timeline:
        """What a run left in its memory."""
        if not self.on:
            _refuse("the kernel was built without its laps: nothing was recorded")
        data = np.asarray(data.cpu() if hasattr(data, "cpu") else data)
        words = np.ascontiguousarray(data).reshape(-1).view(np.uint32)
        need = workgroups * int(np.prod(self._shape))
        if words.size < need:
            _refuse(f"{4 * words.size} bytes are not the records of {workgroups} workgroups")
        return Timeline(self, words[:need].reshape(workgroups, *self._shape).astype(np.int64))


class _Off:
    """A body's laps when they are off: names are checked, and nothing else is done."""

    def __init__(self, laps: Laps):
        self._laps = laps

    def lap(self, name: str) -> None:
        """The wave is here now."""
        if name not in self._laps.names:
            _refuse(f"no lap {name!r}: they are {', '.join(self._laps.names)}")

    def record(self) -> None:
        """A round ends."""

    def end(self, wg=None) -> None:
        """Stores the records, as workgroup ``wg``'s if that is not ``k.wgid``.

        Laps since the last `record` are a round too.
        """


class _On(_Off):
    def __init__(self, laps: Laps, b, k):
        super().__init__(laps)
        self._b, self._k = b, k
        self._start = self._clocks()
        dwords = b.target.core_clock[2]
        self._now = {n: b.s.u32(n=dwords, name=f"lap_{n}") for n in laps.names}
        for now in self._now.values():
            now[0] = 0
        self._open = False
        """Whether laps were taken since the last round ended."""
        self._kept = {n: b.v.u32(0, name=f"laps_{n}") for n in laps.names}
        self._round = b.s.u32(0, name="laps_round")

    def _read(self, clock, into=None):
        """A clock, not waited for."""
        op, args, dwords = clock
        x = self._b.s.u32(n=dwords, name="laps_clock") if into is None else into
        self._b.emit(O.op(op, x, *args))
        return x

    def _clocks(self) -> list:
        """The low dword of the wave's clock, and both of the one whose rate is known."""
        t = self._b.target
        core, real = self._read(t.core_clock), self._read(t.real_clock)
        self._b.wait(*[x for x in (core, real) if x.n > 1])
        return [core[0], real[0], real[1]]

    def lap(self, name: str) -> None:
        super().lap(name)
        self._read(self._b.target.core_clock, self._now[name])
        self._open = True

    def record(self) -> None:
        laps, b, r = self._laps, self._b, self._round
        self._open = False
        if b.target.core_clock[2] > 1:  # (The laps' clocks come as scalar loads do.)
            b.wait("lgkm")
        at = b.s.u32(r % laps.records if laps.keep == "last" else r, name="laps_at")
        with b.when(at < laps.records):
            for name, kept in self._kept.items():
                kept[...] = lane_write(kept, at, self._now[name][0])
        for now in self._now.values():
            now[0] = 0
        r += 1

    def end(self, wg=None) -> None:
        laps, b, k = self._laps, self._b, self._k
        if self._open:
            self.record()
        head = b.v.u32(0, name="laps_head")
        for lane, word in enumerate([self._round, *self._start, *self._clocks()]):
            head[...] = lane_write(head, lane, word)
        (base,) = k.load("laps")
        waves, rows, lanes = laps._shape
        wave = b.s.u32((k.wgid if wg is None else wg) * waves + k.wave, name="laps_wave")
        mine = b.s.ptr(base + mul_wide(wave, 4 * rows * lanes), name="laps_mine")
        for n, row in enumerate([head, *self._kept.values()]):
            at = b.v.u32((n * lanes + k.lane) * 4, name="laps_to")
            b.emit(O.global_store(at, row, mine, comment="laps: a row"))


class Timeline:
    """The laps of a run.

    ``laps[name][workgroup, wave, round]`` is its clock, 0 where the lap was not taken.
    """

    def __init__(self, laps: Laps, rows: np.ndarray):
        head = rows[:, :, 0]
        self.names, self.rounds = laps.names, head[:, :, 0]
        """How many rounds each wave took, by workgroup and wave."""
        kept = min(laps.records, int(self.rounds.max()))
        first = np.where(self.rounds > laps.records, self.rounds, 0) * (laps.keep == "last")
        order = (first[..., None] + np.arange(kept)) % laps.records
        self.laps = {
            name: np.take_along_axis(rows[:, :, 1 + n], order, 2)
            for n, name in enumerate(laps.names)
        }
        core = (head[:, :, 4] - head[:, :, 1]) % (1 << 32)
        low, high = head[:, :, 5] - head[:, :, 2], head[:, :, 6] - head[:, :, 3]
        real = low + (high << 32)
        # (In half a second the wave's clock may have gone round.)
        good = (real > 0) & (real < laps.mhz * 500_000)
        self.clock: float | None = (
            float(core[good].sum() / real[good].sum() * laps.mhz) if good.any() else None
        )
        """The MHz of the waves' clock, over all of them."""

    def phases(self) -> dict:
        """The clocks from the lap before to each, over all workgroups, waves and rounds."""
        out, before = {name: [] for name in self.names}, np.zeros_like(self.rounds)
        for r in range(self.laps[self.names[0]].shape[2]):
            for name in self.names:
                now = self.laps[name][:, :, r]
                both = (now != 0) & (before != 0)
                out[name].append((now - before)[both] % (1 << 32))
                before = np.where(now != 0, now, before)
        return {name: np.concatenate(each) for name, each in out.items()}

    def summary(self) -> str:
        """A line for each lap: the median of its phases, and a tenth and nine tenths of them."""
        mhz = "an unknown rate" if self.clock is None else f"{self.clock:.0f} MHz"
        rounds = f"{np.median(self.rounds):.0f} rounds a wave"
        lines = [f"laps of {self.rounds.size} waves, {rounds}, at {mhz}"]
        for name, x in self.phases().items():
            if not x.size:
                lines.append(f"  {name:12s} no lap before it")
                continue
            low, mid, high = np.percentile(x, (10, 50, 90))
            us = "" if self.clock is None else f" {mid / self.clock:10.3f} us"
            lines.append(f"  {name:12s} {mid:10.0f} clocks{us}  ({low:.0f} to {high:.0f})")
        return "\n".join(lines)

    __str__ = summary

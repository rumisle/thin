"""Workgroups of one launch tell each other something.

    gens, slots = xwg.Gens(words=8, wgsize=256), xwg.Slots(slots=8)
    ...
    g = gens.begin(b, k, at=k.wgid)
    xs = slots.begin(b, k, g)
    xs.put(k.wgid, value, lanes=k.lane == 0)            # what this wave stored is there before it
    (values,), arrived = xs.poll([(k.lane, k.lane < 8)], spin=1 << 20)

A slot holds a value and the tag of the launch that put it there, 8 bytes that are stored and
loaded as one. The tag is another one in each launch, so nobody has to clear the slots. What a wave
stored before a `put` or an `arrive`, and other waves of its workgroup before a barrier, may be read
plainly by whoever has seen it.
"""

from __future__ import annotations

from thin.dsl import O, carried, first_lane, gens, kept, lib_arg, popcount, select
from thin.errors import FormError, fail
from thin.target import target

__all__ = ["ABLATIONS", "Counts", "Gens", "Slots"]

ABLATIONS = "xwg_tag", "xwg_reach", "xwg_release", "xwg_acquire", "xwg_reset"
"""The classes of what the protocol cannot do without."""


def _reach(b, atomic: bool = False) -> dict:
    """The fields of an access that other workgroups see."""
    reach = b.target.atomic_reach if atomic else b.target.reach
    return {} if b.ablated(["xwg_reach"]) else reach["agent"]


def _release(b) -> None:
    """What the wave stored has landed where other workgroups read it."""
    t = b.target
    with b.ablatable("xwg_release"):
        if "agent" in t.write_back:
            b.emit(O.op("global.wb", **t.reach["agent"], comment="xwg: written back"))
        b.wait("store" if "store" in t.counters else "vm", comment="xwg: the stores before")


def _acquire(b) -> None:
    """The wave's caches hold nothing from before what it has seen."""
    inv = O.op("global.inv", **b.target.reach["agent"], comment="xwg: nothing stale")
    b.emit(inv, abl=["xwg_acquire"])


def _lanes(b, lanes):
    return b.lanes(*[] if lanes is None else [lanes])


def _several(what: str, n) -> None:
    if type(n) is not int or n < 1:
        fail(FormError, "bad-declaration", f"{what} is {n!r}: a whole number, 1 or more")


class Gens:
    """A word a wave, which counts the launches."""

    def __init__(self, name: str = "xwg_gen", *, words: int, wgsize: int):
        """For ``words`` workgroups of ``wgsize`` lanes."""
        _several("words", words)
        wave = target().wave
        if type(wgsize) is not int or wgsize < 1 or wgsize % wave:
            what = f"wgsize is {wgsize!r}: whole waves, of {wave} lanes each"
            fail(FormError, "bad-declaration", what)
        self.name, self.words, self.waves = name, words, wgsize // wave

    def args(self) -> dict:
        """The argument it adds."""
        return {self.name: lib_arg(gens, "xwg")}

    def sizes(self) -> dict:
        """The bytes of its memory."""
        return {self.name: 4 * self.words * self.waves}

    def begin(self, b, k, at):
        """The launch's tag. Every workgroup must ask in every launch, each at a word of its own."""
        (base,) = k.load(self.name)
        off = b.s.u32((at * self.waves + k.wave) * 4, name="xwg_off")
        g = b.s.u32(name="xwg_g")
        b.emit(O.s_load(g, base + off, comment="xwg: the launches before"))
        b.wait(g)
        with b.lanes(k.lane == 0):
            more = b.v.u32(g + 1, name="xwg_g1")
            b.emit(O.global_store(b.v.u32(off, name="xwg_go"), more, base, comment="xwg: and this"))
        # (Odd, as memory at first is 0.)
        return b.s.u32(1 if b.ablated(["xwg_tag"]) else g * 2 + 1, name="xwg_tag")


class Slots:
    """Places for a value each."""

    def __init__(self, name: str = "xwg_slots", *, slots: int):
        """So many."""
        _several("slots", slots)
        self.name, self.slots = name, slots

    def args(self) -> dict:
        """The argument it adds."""
        return {self.name: lib_arg(carried, "xwg")}

    def sizes(self) -> dict:
        """The bytes of its memory."""
        return {self.name: 8 * self.slots}

    def begin(self, b, k, tag) -> SlotsBody:
        """Them in a body; ``tag`` is what `Gens.begin` gave."""
        (base,) = k.load(self.name)
        return SlotsBody(b, base, tag)


class SlotsBody:
    """Slots in a kernel's body."""

    def __init__(self, b, base, tag):
        self._b, self._base, self._tag = b, base, tag

    def put(self, slot, value=0, lanes=None) -> None:
        """Each of ``lanes`` puts a value into a slot, which nobody else does in this launch."""
        b = self._b
        _release(b)
        with _lanes(b, lanes):
            word = b.v.u32(n=2, name="xwg_word")
            word[0], word[1] = value, self._tag
            at = b.v.u32(slot * 8, name="xwg_at")
            b.emit(O.global_store(at, word, self._base, **_reach(b), comment="xwg: put"))

    def poll(self, reads, spin: int):
        """Waits until each slot of ``reads``, pairs of one a lane and the lanes or none, was put.

        Gives the values, one for each pair, and a scalar that is 1, or 0 if not all were there in
        ``spin`` rounds: then what they are is not known, so something must look at it.
        """
        b, t = self._b, self._tag
        if type(spin) is not int or not 1 <= spin < 1 << 31:
            fail(FormError, "bad-poll", f"spin is {spin!r}: a number of rounds, below 2^31")
        b.need("room", "its workgroups wait for one another")
        ats = [b.v.u32(slot * 8, name="xwg_at") for slot, _ in reads]
        words = [b.v.u32(n=2, name="xwg_word") for _ in reads]
        rounds = b.s.u32(0, name="xwg_rounds")
        for it in b.loop(name="xwg_poll"):
            for at, word, (_, lanes) in zip(ats, words, reads, strict=True):
                with _lanes(b, lanes):
                    load = O.global_load(word, at, self._base, **_reach(b), comment="xwg: poll")
                    b.emit(load)
            b.wait(*words)
            missing = b.s.mask(name="xwg_missing")
            for n, (word, (_, lanes)) in enumerate(zip(words, reads, strict=True)):
                with _lanes(b, lanes):
                    more = b.s.mask(word[1] != t, name="xwg_more")
                missing[...] = missing | more if n else more
            it.break_when(popcount(missing) == 0)
            rounds += 1
            it.break_when(rounds >= spin)
            b.emit(O.op("s_sleep", 1))
        _acquire(b)
        there = b.s.u32(select(rounds < spin, 1, 0), name="xwg_in")
        b.must_read(there, "it is 0 if some did not come, and then their values are not known")
        return [word[0] for word in words], there


class Counts:
    """Counts of who has arrived. Each is 0 again once all have."""

    def __init__(self, name: str = "xwg_counts"):
        self.name = name

    def args(self) -> dict:
        """The argument it adds."""
        return {self.name: lib_arg(kept, "xwg")}

    def sizes(self, counts: int) -> dict:
        """The bytes of so many."""
        _several("counts", counts)
        return {self.name: LINE * counts}

    def begin(self, b, k) -> CountsBody:
        """Them in a body."""
        (base,) = k.load(self.name)
        return CountsBody(b, k, base)


LINE = 256
"""How far apart counts are, so that none waits for another."""


class CountsBody:
    """Counts in a kernel's body."""

    def __init__(self, b, k, base):
        self._b, self._k, self._base = b, k, base

    def _add(self, at, n, **more) -> None:
        b = self._b
        with b.lanes(self._k.lane == 0):
            at = b.v.u32(at * LINE, name="xwg_at")
            b.global_atomic(
                "add", at, b.v.u32(n, name="xwg_n"), self._base, **more, **_reach(b, True)
            )

    def arrive(self, at, n):
        """The wave arrives at count ``at``: a scalar that is 1 for the last of ``n``, else 0."""
        b = self._b
        _release(b)
        old = b.v.u32(name="xwg_old")
        self._add(at, 1, ret=old, comment="xwg: arrive")
        b.wait(old)
        last = b.s.u32(select(first_lane(old) == n - 1, 1, 0), name="xwg_last")
        with b.when(last == 1):
            _acquire(b)
            with b.ablatable("xwg_reset"):
                self._add(at, 0 - n, comment="xwg: the count is 0 again")
        return last

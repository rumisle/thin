"""Small kernels that the tests of launches share, on the emulator and on a GPU."""

import numpy as np

from thin import KernelDef, cdiv
from thin.dsl import Args, O, any, carried, gens, ptr, scratch, u32
from thin.lib import xwg


def noise(shape, dtype=np.uint32) -> np.ndarray:
    """An output before the run: what a kernel leaves out shows, which zeros would hide."""
    out = np.empty(shape, dtype)
    out[...] = (
        np.random.default_rng(9)
        .integers(1, 256, (*out.shape, out.itemsize), np.uint8)
        .view(dtype)[..., 0]
    )
    return out


def vadd(block: int = 256):
    """z = x + y."""

    def body(b, k):
        x, y, z, n = k.load("x", "y", "z", "n")
        i = b.v.u32(k.wgid * block + k.tid, name="i")
        with b.lanes(i < n):
            off = b.v.u32(i * 4, name="off")
            a, c = b.v.f32(name="a"), b.v.f32(name="c")
            b.emit(O.global_load(a, off, x))
            b.emit(O.global_load(c, off, y))
            b.wait(a, c)
            a += c
            b.emit(O.global_store(off, a, z))

    def host(bind, x, y, z, n):
        return bind(cdiv(n, block), {"x": x, "y": y, "z": z, "n": n})

    f32s = ptr(lambda n: 4 * n)
    args = Args(x=f32s, y=f32s, z=f32s, n=u32.within(1, 1 << 24))
    return KernelDef("vadd", args, body, wgsize=block, max_grid=(1 << 16,), host=host)


def count():
    """One more in the first word of its memory of both kinds that go on, by the first workgroup."""

    def body(b, k):
        c, g, s = k.load("c", "g", "s")
        at = b.v.u32(0)
        with b.lanes(b.v.u32(k.wgid * 32 + k.tid) == 0):
            for x in (c, g):
                n = b.v.u32()
                b.emit(O.global_load(n, at, x))
                b.wait(n)
                n += 1
                b.emit(O.global_store(at, n, x))
            b.emit(O.global_store(at, n, s))

    return KernelDef("count", Args(c=carried, g=gens, s=scratch), body, wgsize=32)


def spin():
    """Loads one word so many times."""

    def body(b, k):
        x, n = k.load("x", "n")
        at, v = b.v.u32(0), b.v.u32(0)
        for _ in b.loop(n):
            b.emit(O.global_load(v, at, x))
            b.wait(v)
        with b.lanes(k.tid == 0):
            b.emit(O.global_store(at, v, x, offset=4))

    return KernelDef("spin", Args(x=ptr, n=u32.within(1, 1 << 30)), body, wgsize=32, grid=(1,))


def meet(groups: int = 8, rounds: int = 1 << 20):
    """Each workgroup says that it is there, and stores how many it saw before it left."""

    def body(b, k):
        b.need("co_resident", "each waits for all others")
        here, out = k.load("here", "out")
        at, seen = b.v.u32(0), b.v.u32(0)
        with b.lanes(k.tid == 0):
            b.emit(O.op("global_atomic_add_u32", at, b.v.u32(1), here))
            for it in b.loop(rounds):
                b.emit(O.op("global_atomic_add_u32", seen, at, b.v.u32(0), here, th=1))
                b.wait(seen)
                it.break_when(any(seen >= groups))
            b.emit(O.global_store(b.v.u32(k.wgid * 4), seen, out))

    return KernelDef("meet", Args(here=ptr, out=ptr), body, wgsize=32, grid=(groups,))


def hand_over(groups: int = 4, spin: int = 1 << 20):
    """Every wave of a workgroup adds the round's number to its part of a row, and one the round to
    the row's end. Then each reads the row of the workgroup after it, and what that one put into its
    slot. Beside each word is one that nobody writes: who reads it first has the line in a cache."""
    gens, slots = xwg.Gens(words=groups, wgsize=256), xwg.Slots(slots=groups)

    def body(b, k):
        data, out, round_ = k.load("data", "out", "round")
        xs = slots.begin(b, k, gens.begin(b, k, at=k.wgid))
        n = b.s.u32(name="n")
        b.emit(O.s_load(n, round_))
        near = b.s.u32((k.wgid + 1) & (groups - 1), name="near")
        mine = b.v.u32((k.wgid * 264 + k.tid) * 8, name="mine")
        theirs = b.v.u32((near * 264 + k.tid) * 8, name="theirs")
        x, y, end = b.v.u32(name="x"), b.v.u32(name="y"), b.v.u32(name="end")
        b.emit(O.global_load(x, mine, data))
        b.emit(O.global_load(y, theirs, data, offset=4))
        b.wait(n, x, y)
        b.emit(O.global_store(mine, b.v.u32(x + n, name="more"), data))
        b.wait("store" if "store" in b.target.counters else "vm")
        b.barrier()
        with b.waves([0]), b.lanes(k.lane == 0):
            b.emit(O.global_store(mine, b.v.u32(n, name="round"), data, offset=256 * 8))
        with b.waves([0]):
            xs.put(k.wgid, k.wgid, lanes=k.lane == 0)
        (said,), there = xs.poll([(near, None)], spin=spin)
        b.emit(O.global_load(x, theirs, data))
        b.emit(O.global_load(end, b.v.u32(near * 264 * 8, name="row"), data, offset=256 * 8))
        b.wait(x, end)
        to = b.v.u32((k.wgid * 256 + k.tid) * 4, name="to")
        b.emit(O.global_store(to, b.v.u32((x + y + end * 10 + said) * there, name="sum"), out))

    args = Args(data=ptr, out=ptr, round=ptr, **gens.args(), **slots.args())
    meta = {"sizes": {**gens.sizes(), **slots.sizes()}}
    return KernelDef("hand_over", args, body, wgsize=256, max_grid=(groups,), meta=meta)


def arrivals(groups: int = 4, turns: int = 2):
    """Every wave writes its part of `data` and arrives. The last one adds them all up, and has read
    before what is beside them. So for some turns, each with a count of its own."""
    counts = xwg.Counts()

    def body(b, k):
        data, out = k.load("data", "out")
        cs = counts.begin(b, k)
        lanes, parts = b.target.wave, groups * 256 // b.target.wave
        x, total = b.v.u32(name="x"), b.v.u32(name="total")

        def add_up(turn, beside):
            total[...] = 0
            for part in range(turn * parts, (turn + 1) * parts):
                at = b.v.u32((part * lanes + k.lane) * 8, name="from")
                b.emit(O.global_load(x, at, data, offset=beside))
                b.wait(x)
                total[...] = total + x

        for turn in range(turns):
            add_up(turn, 4)
            before = b.v.u32(total, name="before")
            mine = b.v.u32(((turn * groups + k.wgid) * 256 + k.tid) * 8, name="mine")
            b.emit(O.global_store(mine, b.v.u32(k.tid + k.wgid + turn, name="value"), data))
            last = cs.arrive(turn, parts)
            with b.when(last == 1):
                add_up(turn, 0)
                to = b.v.u32((turn * lanes + k.lane) * 4, name="to")
                b.emit(O.global_store(to, b.v.u32(total + before, name="sum"), out))

    args = Args(data=ptr, out=ptr, **counts.args())
    meta = {"sizes": counts.sizes(turns)}
    return KernelDef("arrivals", args, body, wgsize=256, max_grid=(groups,), meta=meta)


def rounds(laps):
    """`n` rounds, each of two laps, the second of which only every other round takes."""

    def body(b, k):
        n, out = k.load("n", "out")
        lp = laps.begin(b, k)
        x = b.v.u32(k.tid, name="x")
        r = b.s.u32(0, name="r")
        for it in b.loop(name="rounds"):
            lp.lap("begun")
            for _ in range(8):
                x[...] = x * 3 + 1
            with b.when(r & 1 == 0):
                lp.lap("even")
            lp.record()
            r += 1
            it.break_when(r >= n)
        lp.end()
        b.emit(O.global_store(b.v.u32((k.wgid * 256 + k.tid) * 4, name="to"), x, out))

    args = Args(n=u32, out=ptr, **laps.args())
    return KernelDef("rounds", args, body, wgsize=256, meta={"laps": laps})

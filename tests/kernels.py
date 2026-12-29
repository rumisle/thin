"""Small kernels that the tests of launches share, on the emulator and on a GPU."""

from thin import KernelDef, cdiv
from thin.dsl import Args, O, any, carried, gens, ptr, scratch, u32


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

    args = Args(x=ptr, y=ptr, z=ptr, n=u32.within(1, 1 << 24))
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

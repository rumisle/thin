"""What compiling costs: as much an instruction in a large kernel as in a small one."""

from __future__ import annotations

import itertools
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import thin
from tests.kernels import count, vadd
from thin import _core, codegen
from thin.dsl import Args, any, first_lane, ptr
from thin.target import target_names


def loads(b, i, x, a, n):
    """Thousands of values, 32 loads of them in flight."""
    for _ in range(n // 32):
        ys = [b.v.u32(name="y") for _ in range(32)]
        for k, y in enumerate(ys):
            b.global_load(y, x + i * 4 + k * 4)
        for y in ys:
            b.wait(y)
            a += y


def epoch(b, i, x, a, n):
    """An epoch of the LDS with thousands of accesses."""
    table = b.lds().region("table", (64, 64), "u32")
    for k in range(n):
        b.ds_write(table.at(k % 64, b.entered.tid), i)


def claimed(b, i, x, a, n):
    """The same at addresses nobody knows, each pair in order by the author's word."""
    table, y = b.lds().region("table", (4096,), "u32"), b.v.u32(name="y")
    b.global_load(y, x + i * 4)
    b.wait(y)
    y &= 1023
    for _ in range(n):
        b.ds_write(table.at(y), i, ordered="each lane has its own")


def unions(b, i, x, a, n):
    """Stores to one region, then the other, of a union, and reads of each."""
    with (lds := b.lds()).union():
        arms = [lds.region(name, (64, 64), "u32") for name in "pq"]
    y, tid = b.v.u32(name="y"), b.entered.tid
    for k in range(n // 2):
        row = arms[k // 64 % 2].at(k % 64, tid)
        b.ds_write(row, i)
        b.ds_read(y, row)
        b.wait(y)
        a += y


def copies(b, i, x, a, n):
    """Loads from memory into the LDS, in flight as it is read elsewhere."""
    table, y = b.lds().region("table", (40, 64), "u32"), b.v.u32(name="y")
    for k in range(n // 8):
        if k % 8 == 0:
            b.wait(table)
        for row in range(4):
            b.global_load(table.at(k % 8 * 4 + row, 0), i, x)
        b.ds_read(y, table.at(32 + k % 8, b.entered.tid))
        b.wait(y)
        a += y


def lanes(b, i, x, a, n):
    """Lane regions one after another."""
    for k in range(n // 4):
        with b.lanes(a < k + 5):
            a[...] = a * 3 + k


def branches(b, i, x, a, n):
    """Blocks that some waves go around, with waits in them."""
    y = b.v.u32(0, name="y")
    for k in range(n // 4):
        with b.when(any(a < k)):
            b.global_load(y, x + i * 4)
            b.wait(y)
            a += y


def parted(b, i, x, a, n):
    """Branches that waves take apart, each because of the one before, and barriers around."""
    flags = [b.s.u32(k, name="s") for k in range(32)]
    b.barrier()
    with b.when(first_lane(b.entered.tid) == 32):
        flags[0] += 1
    for k in range(1, n // 4):
        with b.when(flags[(k - 1) % 32] == 1):
            flags[k % 32][...] = k
    for s in flags:
        a += s
    b.barrier()


def columns(b, i, x, a, n):
    """Every lane of the workgroup its row, in an order no step tells, and a column an access."""
    table, y = b.lds().region("table", (1024, 16), "u32"), b.v.u32(name="y")
    for k in range(n // 32):
        for column in range(16):
            b.ds_write(table.at(b.entered.tid ^ k, column), i)
        b.wait(table)
        b.barrier()
        for column in range(16):
            b.ds_read(y, table.at(b.entered.tid, column))
            b.wait(y)
            a += y
        b.barrier()


def record(body, n: int, monkeypatch, lanes=64) -> tuple:
    """What the compiler is given for a kernel of size ``n``."""
    seen = []

    def whole(b, k):
        (x,) = k.load()
        i, a = b.v.u32(k.wgid * 64 + k.tid, name="i"), b.v.u32(0, name="a")
        body(b, i, x, a, n)
        b.global_store(x + i * 4, a)

    class Core:
        Refused = _core.Refused

        @staticmethod
        def compile(*args):
            seen.append(args)
            return _core.compile(*args)

    with monkeypatch.context() as m:
        m.setattr(codegen, "_core", Core)
        codegen.build("k", Args(x=ptr), whole, lanes, max_grid=(1024,))
    return seen[0]


def seconds(args) -> float:
    """The time of this thread that compiling takes."""
    start = time.thread_time()
    _core.compile(*args)
    return time.thread_time() - start


def compare(small, large, most: float) -> None:
    """The large one takes less than ``most`` times what the small one does."""
    # On a busy machine one run may take long: the least of a few tells.
    least = [1.0, 1.0]
    for _ in range(10):
        least = [min(t, seconds(x)) for t, x in zip(least, (small, large), strict=True)]
        if least[1] < most * least[0]:
            return
    pytest.fail(f"it takes {least[1] / least[0]:.1f} times as long, and may take {most:.1f} times")


@pytest.mark.parametrize("body", [loads, epoch, claimed, unions, copies, lanes, branches, parted])
def test_an_instruction_costs_no_more_in_a_large_kernel(body, monkeypatch):
    with thin.targeting("gfx950" if body is copies else "gfx1201"):
        small, large = (record(body, n, monkeypatch) for n in (500, 4000))
    compare(small, large, 2 * len(large[3]) / len(small[3]))


def test_a_lane_costs_no_more_in_a_large_workgroup(monkeypatch):
    compare(*(record(columns, 256, monkeypatch, lanes) for lanes in (64, 1024)), 16)


def test_threads_make_what_one_makes():
    jobs = [(g, t) for g, t in itertools.product((vadd, count), target_names())] * 4

    def made(job):
        kernel = thin.compile(*job)
        return kernel.co, kernel.asm, kernel.summary

    with ThreadPoolExecutor(16) as pool:
        assert list(pool.map(made, jobs)) == [made(job) for job in jobs]

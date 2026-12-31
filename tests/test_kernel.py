"""`thin.compile`, a kernel's call, and how each wrong use of them ends."""

import collections
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest

import thin
from tests.kernels import count, noise, vadd
from thin import codegen, emu
from thin.dsl import Args, O, gens, kept, mapped, peers, ptr, scratch, u32
from thin.errors import FormError, LaunchError, RunError
from thin.target import target_names

spawned = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("spawn"))


def ones(n=1000):
    return np.ones(n, np.float32)


def test_a_call_runs_on_its_arrays_in_place():
    kernel, x, z = thin.compile(vadd, block=64), ones(), noise(1000, np.float32)
    call, last = kernel(x=x, y=x, z=z, n=999), z[999]
    assert call.grid == (16, 1, 1) and call.emulate()["z"] is z
    assert z[:999].tolist() == [2] * 999 and z[999] == last
    assert (kernel.name, kernel.manifest.build["block"]) == ("vadd", "64")
    assert kernel.definition.args.names() == ["x", "y", "z", "n"]


def summed(peel: int = 0):
    """z = x + 4 y for i < n: lanes of the last wave off, and a loop, some trips written out."""

    def body(b, k):
        x, y, z, n = k.load()
        i = b.v.u32(k.wgid * 256 + k.tid, name="i")
        with b.lanes(i < n):
            off = b.v.u32(i * 4, name="off")
            total, more = b.v.u32(name="total"), b.v.u32(name="more")
            b.emit(O.global_load(total, off, x))
            b.emit(O.global_load(more, off, y))
            if not peel:
                b.wait(total, more)
            for _ in b.loop(4, peel=peel):
                if peel:  # the first trip's own copy waits, the loop does not
                    b.wait(total, more)
                total += more
            b.emit(O.global_store(off, total, z))

    return thin.KernelDef("summed", Args(x=ptr, y=ptr, z=ptr, n=u32), body, 256, max_grid=(8,))


@pytest.mark.parametrize("peel", [0, 1, 3])
@pytest.mark.parametrize("name", target_names())
def test_a_loop_with_trips_written_out(name, peel):
    with thin.targeting(name):
        kernel = thin.compile(summed, peel=peel)
    for n in (1, 63, 64, 65, 255, 256, 1000):
        x, y, z = np.arange(n, dtype=np.uint32), np.full(n, 7, np.uint32), noise(n)
        kernel.bind(thin.cdiv(n, 256), {"x": x, "y": y, "z": z, "n": n}).emulate()
        assert np.array_equal(z, x + 28)


def test_gaps_between_arguments_have_no_zeros():
    def body(b, k):
        k.load("a", "x")

    args = Args(a=u32, x=ptr)
    call = thin.KernelDef("gap", args, body, wgsize=32).compile().bind(1, {"a": 5, "x": None})
    assert call.block(lambda a, v: 7).hex() == "05000000c17fc17f0700000000000000"


def test_own_memory_stays_with_its_kernel_and_grid():
    kernel = thin.compile(count)
    calls = [kernel.bind(grid, {"c": 256, "g": 4, "s": 4}) for grid in (1, 1, 2)]
    for call in calls:
        call.emulate()
    assert [int(c.owned["c"][0]) for c in calls] == [2, 2, 1]
    assert [int(c.owned["g"][0]) for c in calls] == [(1 << 32) - k for k in (1, 1, 2)]
    assert calls[0].owned["c"] is calls[1].owned["c"] is not calls[2].owned["c"]


def test_kept_memory_is_left_as_it_was():
    def body(b, k):
        k0, clears = k.load("k0", "clears")
        with b.lanes(k.tid == 0):
            b.emit(O.global_store(b.v.u32(0), b.v.u32(1 - clears), k0))

    kernel = thin.KernelDef("keeps", Args(k0=kept, clears=u32.within(0, 1)), body, 32).compile()
    kernel.bind(1, {"k0": 64, "clears": 1}).emulate()
    for _ in range(2):  # and an error leaves it so
        with pytest.raises(RunError, match=r"`keeps` leaves its kept memory `k0` changed"):
            kernel.bind(1, {"k0": 64, "clears": 0}).emulate()
    kernel.bind(1, {"k0": 64, "clears": 1}).emulate()


def test_ranks_have_each_others_arrays():
    """Each stores its number in its own array, and reads the next one's of a launch before."""

    def body(b, k):
        x, m, rank = k.load("x", "m", "rank")
        with b.lanes(k.tid == 0):
            b.emit(O.global_store(b.v.u32(0), b.v.u32(rank + 7), x.own))
            b.emit(O.global_store(b.v.u32(0), b.v.u32(rank + 9), m.own))

    args = Args(x=peers(2), m=mapped(2), rank=u32.within(0, 1))
    kernel = thin.KernelDef("ranks", args, body, 32).compile()
    arrays = [np.zeros(1, np.uint32) for _ in range(2)]
    calls = [kernel.bind(1, {"x": arrays, "m": 4, "rank": q}) for q in range(2)]
    emu.run(*([call] for call in calls))
    assert [int(a[0]) for a in arrays] == [7, 8]
    assert [int(call.owned["m"][0]) for call in calls] == [9, 10]
    with pytest.raises(LaunchError, match="argument `x` is for 2 ranks, and 1 run"):
        calls[0].emulate()
    with pytest.raises(LaunchError, match="`x` is a list of arrays, one for each of 2 ranks"):
        kernel.bind(1, {"x": arrays[0], "m": 4, "rank": 0})


def given(**changes):
    args = {"x": ones(), "y": ones(), "z": ones(), "n": 1000} | changes
    return {name: v for name, v in args.items() if v is not ...}


@pytest.mark.parametrize(
    ("grid", "args", "why"),
    [
        (4, given(n=...), "is given other arguments than it takes: `n` is missing"),
        (4, given(m=1), "it takes no `m`"),
        (4, given(n=0), "argument `n` is a whole number from 1 to 16777216, not 0"),
        (4, given(n=True), "argument `n` is a whole number from 1 to 16777216, not True"),
        (4, given(n=1.0), "argument `n` is a whole number from 1 to 16777216, not 1.0"),
        (4, given(x=[1.0]), "argument `x` is an array, not list"),
        (4, given(x=np.ones((9, 9))[:, 0]), "argument `x` is not in one piece"),
        (1 << 17, given(), "for a grid of [65536, 1, 1] workgroups at most, not [131072, 1, 1]"),
        ((4, 2), given(), "at most, not [4, 2, 1]"),
        (None, given(), "`vadd` has no grid of its own: say which"),
        (0, given(), "`vadd` has no grid of its own: say which"),
        (-1, given(), "a grid is of 1 or more workgroups, not [-1, 1, 1]"),
    ],
)
def test_a_wrong_bind_is_refused_at_its_line(grid, args, why):
    kernel = thin.compile(vadd)
    with pytest.raises(LaunchError, match=re.escape(why)) as e:
        kernel.bind(grid, args)
    assert "kernel.bind(grid, args)" in str(e.value)


def test_an_array_holds_what_the_kernel_uses():
    kernel = thin.compile(vadd)
    with pytest.raises(LaunchError) as e:
        kernel.bind(4, given(y=ones(999)))
    assert "argument `y` has 3996 bytes, and the kernel uses 4000" in str(e.value)
    assert "= note: `n` is 1000" in str(e.value)
    kernel.bind(4, given(y=1 << 32))  # (An address says nothing of what is there.)
    with pytest.raises(FormError, match="its size is by `m`, which is no number of these"):
        Args(x=ptr(lambda m: m * 4), n=u32)


@pytest.mark.parametrize("size", [0, 6, "8", 8.0])
def test_own_memory_is_so_many_bytes(size):
    kernel = thin.KernelDef("own", Args(s=scratch, g=gens), lambda b, k: None, 32).compile()
    with pytest.raises(LaunchError, match="argument `s` is the kernel's own memory: a multiple"):
        kernel.bind(1, {"s": size, "g": 4})


@pytest.mark.parametrize("what", ["room", "co_resident"])
def test_a_kernel_whose_workgroups_wait_for_each_other_has_to_fit(what):
    def body(b, k):
        b.need(what, "they meet")

    kernel = thin.KernelDef("meets", Args(), body, 32).compile()
    most = kernel.manifest.resident * 32
    assert kernel.bind(most).workgroups == most
    with pytest.raises(LaunchError, match=f"runs on {most + 1} workgroups, and the GPU has {most}"):
        kernel.bind(most + 1)


def test_what_is_no_generator_and_what_has_no_host():
    with pytest.raises(LaunchError, match="`ones` returned ndarray, no KernelDef"):
        thin.compile(ones)
    kernel = thin.KernelDef("bare", Args(), lambda b, k: None, 32).compile()
    with pytest.raises(LaunchError, match="`bare` has no host that would bind its arguments"):
        kernel()


def test_without_hip_a_run_says_so(monkeypatch):
    from thin import gpu

    def none(name):
        raise OSError(f"{name}: no such file")

    monkeypatch.setattr(gpu.ctypes, "CDLL", none)
    gpu.gpu.cache_clear()
    with pytest.raises(LaunchError, match="there is no HIP library here"):
        thin.compile(vadd).bind(4, given()).run()


def test_without_a_gpu_a_run_says_so(monkeypatch):
    """HIP is there, and every call of it says hipErrorNoDevice."""
    from thin import gpu

    hip = collections.defaultdict(lambda: lambda *_: 100)
    hip["hipGetErrorString"] = lambda _: b"no ROCm-capable device is detected"
    library = type("Hip", (), {"__getattr__": lambda _, name: hip[name]})()
    monkeypatch.setattr(gpu.ctypes, "CDLL", lambda _: library)
    gpu.gpu.cache_clear()
    with pytest.raises(LaunchError, match="HIP finds no GPU here") as e:
        thin.compile(vadd).bind(4, given()).run()
    assert "hipGetDevice" in str(e.value)
    gpu.gpu.cache_clear()


def wave_of_its_target(target: int = 0):
    """A generator with a parameter called `target`, whose code depends on the one in force."""
    from thin.target import target as facts

    wave = facts().wave

    def body(b, k):
        x, a = k.load("x")[0], b.v.u32(wave + target)
        for _ in range(100):
            a *= 3
        b.emit(O.global_store(b.v.u32(k.tid * 4), a, x))

    return thin.KernelDef("wave", Args(x=ptr), body, wgsize=64)


def test_a_target_and_options_are_told_outright():
    told = thin.compile(wave_of_its_target, "gfx950", target=5)
    with thin.targeting("gfx950"):
        block, definition = thin.compile(wave_of_its_target, target=5), wave_of_its_target(5)
    assert told.target == "gfx950" and told.co == block.co == definition.compile().co
    with thin.targeting("gfx1201"):  # what is told counts more
        assert thin.compile(wave_of_its_target, "gfx950", target=5).co == told.co
        with pytest.raises(FormError, match="was made for gfx950, and is to be compiled for gfx1"):
            definition.compile()
    options = codegen.Options(inst_prefetch=256)
    with codegen.using(inst_prefetch=256):
        want, definition = thin.compile(wave_of_its_target).asm, wave_of_its_target()
    assert "s_prefetch_inst" in want and want != thin.compile(wave_of_its_target).asm
    assert thin.compile(wave_of_its_target, None, options).asm == want == definition.compile().asm


def refused(does) -> str:
    try:
        return does().target
    except FormError as e:
        return str(e)


@pytest.mark.parametrize("pool", [ThreadPoolExecutor, spawned])
def test_a_pool_is_told_the_target(pool):
    with thin.targeting("gfx950"), pool(1) as threads:
        made = [threads.submit(thin.compile, vadd, name) for name in ("gfx950", "gfx1201")]
        silent = threads.submit(refused, partial(thin.compile, vadd)).result()
        assert "nothing says here which target the kernel is for" in silent
        assert 'thin.compile(generator, "gfx950", ..)' in silent
        if pool is ThreadPoolExecutor:
            assert [x.result().target for x in made] == ["gfx950", "gfx1201"]
            assert threads.submit(vadd().compile).result().target == "gfx950"

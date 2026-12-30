"""`Call.run` and `Call.time` on the GPU, each test in a process of its own with a time limit."""

import inspect
import subprocess
import sys

import numpy as np
import pytest

import thin
from tests import kernels
from tests.hw.chip import NoChipError, _chip, alone
from thin.dsl import Args, O, ptr, select
from thin.errors import LaunchError
from thin.lib import Laps, xwg


def fails(why: str, does, *args, **more) -> None:
    """That a call is refused so."""
    with pytest.raises(LaunchError, match=why):
        does(*args, **more)


def adds(n=100_000):
    """A call of vadd, clean on the emulator, and what it gives there."""
    x, y = np.random.default_rng(1).normal(size=(2, n)).astype(np.float32)
    call = thin.compile(kernels.vadd)(x=x, y=y, z=np.zeros_like(x), n=n - 1)
    want = call.emulate()["z"].copy()
    call.arrays()["z"][:] = 0
    return call, want


def runs():
    """The emulator's bytes, twice."""
    call, want = adds()
    for _ in range(2):
        assert np.array_equal(call.run()["z"], want)
        call.arrays()["z"][:] = 0
    us = call.time(20)
    assert 0.1 < us < 10_000 and np.array_equal(call.arrays()["z"], want)


def arrays_that_overlap():
    """One array in place, and parts of one."""
    kernel, x = thin.compile(kernels.vadd), np.arange(3000, dtype=np.float32)
    for run in ("emulate", "run"):
        a, b = x.copy(), x.copy()
        getattr(kernel(x=a, y=a, z=a, n=3000), run)()
        assert np.array_equal(a, 2 * x)
        whole = {"x": b, "y": b[1000:2000], "z": b[2000:], "n": 1000}
        getattr(kernel(**whole), run)()
        assert np.array_equal(b, [*x[:2000], *(x[:1000] + x[1000:2000])])


def own_memory():
    """What stays, starts and goes on as on the emulator."""
    kernel = thin.compile(kernels.count)
    for run in ("emulate", "run"):
        calls = [kernel.bind(grid, {"c": 256, "g": 4, "s": 4}) for grid in (1, 1, 2)]
        for call in calls:
            getattr(call, run)()
        words = [[int(c.owned[n].view(np.uint32)[0]) for n in "cg"] for c in calls]
        assert words == [[2, 2**32 - 1], [2, 2**32 - 1], [1, 2**32 - 2]]


def workgroups_that_wait_for_each_other():
    """All of them are there at once."""
    kernel = thin.compile(kernels.meet)
    here, out = np.zeros(1, np.uint32), np.zeros(8, np.uint32)
    kernel.bind(args={"here": here, "out": out}).emulate()
    assert (here[0], out.min()) == (8, 8)
    here[0], out[:] = 0, 0
    kernel.bind(args={"here": here, "out": out}).run()
    assert (here[0], out.min()) == (8, 8)


def the_library():
    """What workgroups tell each other launch after launch is as on the emulator."""
    for gen, given in (
        (kernels.hand_over, {"data": 2112, "out": 1024, "round": 1}),
        (kernels.arrivals, {"data": 4096, "out": 128}),
    ):
        kernel, outs = thin.compile(gen), {}
        for run in ("emulate", "run"):
            args = {n: np.zeros(size, np.uint32) for n, size in given.items()}
            outs[run] = []
            for n in range(1 if run == "emulate" and "round" not in args else 20):
                if "round" in args:
                    args["round"][:] = n + 1
                getattr(kernel.bind(4, args | kernel.definition.meta["sizes"]), run)()
                outs[run].append(args["out"].copy())
        assert len({*map(bytes, outs["run"])}) == (20 if "round" in given else 1)
        assert all(map(np.array_equal, outs["run"], outs["emulate"]))


def laps():
    """The clock of the waves is one that a GPU has, and laps are in order."""
    laps = Laps(["begun", "even"], wgsize=256, records=4)
    out = np.zeros(1024, np.uint32)
    call = thin.compile(kernels.rounds, laps=laps).bind(4, {"n": 7, "out": out, **laps.sizes(4)})
    call.emulate()
    call.run()
    t = laps.decode(call.owned["laps"], 4)
    print(t)
    assert (t.rounds == 7).all() and 300 < t.clock < 5000
    assert (np.diff(t.laps["begun"]) > 0).all() and (t.phases()["even"] < 10_000).all()


def wrong_uses():
    """Each says what is wrong, and the process goes on."""
    with thin.targeting("gfx950"):
        other = thin.compile(kernels.vadd)
    x = np.ones(64, np.float32)
    fails("`vadd` is for another GPU than `", other(x=x, y=x, z=x, n=64).run)
    kernel = thin.compile(kernels.count)
    huge = kernel.bind(1, {"c": 1 << 45, "g": 4, "s": 4})
    fails("the GPU has no memory left for `count`", huge.run)
    kernel = thin.compile(kernels.vadd)
    fails("argument `x` is an array, not 4096", kernel(x=4096, y=x, z=x, n=64).run)
    call, want = adds()
    fails(r"time\(iters=0\)", call.time, 0)
    assert np.array_equal(call.run()["z"], want)


def takes_too_long():
    """It is given up, and so is the GPU."""
    kernel, x = thin.compile(kernels.spin), np.array([5, 0], np.uint32)
    assert kernel.bind(args={"x": x, "n": 9}).emulate()["x"][1] == 5
    late = kernel.bind(args={"x": x, "n": 1_000_000})
    fails("this process can no longer use the GPU", late.run, seconds=0.02)
    call, _ = adds()
    fails("still ran on it after 0.02 s", call.run)


def tensors():
    """In place, on torch's stream, in a captured graph, and not mixed."""
    import torch

    call, want = adds()
    x, y, z = (torch.from_numpy(a).cuda() for a in call.arrays().values())
    kernel, n = call.kernel, len(want) - 1
    on = kernel(x=x, y=y, z=z, n=n)
    on.run()
    assert np.array_equal(z.cpu().numpy(), want)
    stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        assert 0.1 < on.time(20) < 10_000
    with torch.cuda.graph(graph):
        on.run()
    z.zero_()
    graph.replay()
    assert np.array_equal(z.cpu().numpy(), want)
    fails("both numpy arrays and torch tensors", kernel(x=x, y=y, z=want, n=n).run)
    fails("argument `x` is on cpu, and the current device is cuda:0", _on_cpu(kernel, x))
    fails("is a torch tensor, and the emulator takes numpy", on.emulate)
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        fails("cannot run for the first time while torch captures", kernel(x=x, y=y, z=x, n=n).run)


def streams_that_overlap():
    """Two streams run one kernel at once, and count in memory of their own."""
    import torch

    counts = xwg.Counts()

    def body(b, k):
        """Each adds 1, some later than others, and the last to arrive looks whether all have."""
        out = k.load("out")[0]
        for _ in b.loop(k.wgid % 61 + 1, name="held"):
            b.emit(O.op("s_sleep", 1))
        at, seen = b.v.u32(4), b.v.u32()
        with b.lanes(k.lane == 0):
            b.global_atomic("add", at, b.v.u32(1), out, ret=seen, **b.target.atomic_reach["agent"])
        b.wait(seen)
        last = counts.begin(b, k).arrive(0, 256)
        with b.when(last == 1), b.lanes(k.lane == 0):
            b.emit(O.global_load(seen, at, out, **b.target.reach["agent"]))
            b.wait(seen)
            all_ = b.v.u32(select((seen & 255) == 0, 1, 0))
            b.global_atomic("add", b.v.u32(0), all_, out)

    args = Args(out=ptr, **counts.args())
    kernel = thin.compile(lambda: thin.KernelDef("last", args, body, wgsize=32, grid=(256,)))
    outs = [torch.zeros(2, dtype=torch.int32, device="cuda") for _ in range(2)]
    calls = [kernel.bind(args={"out": out, **counts.sizes(1)}) for out in outs]
    streams = [torch.cuda.Stream() for _ in outs]
    for _ in range(500):
        for call, stream in zip(calls, streams, strict=True):
            with torch.cuda.stream(stream):
                call.run()
    torch.cuda.synchronize()
    assert [out.tolist() for out in outs] == [[500, 500 * 256]] * 2


def workgroups_that_wait_in_a_graph():
    """A graph lets all of them run at once too."""
    import torch

    kernel = thin.compile(kernels.meet)
    here, out = (torch.zeros(n, dtype=torch.int32, device="cuda") for n in (1, 8))
    kernel.bind(args={"here": np.zeros(1, np.uint32), "out": np.zeros(8, np.uint32)}).emulate()
    call, graph = kernel.bind(args={"here": here, "out": out}), torch.cuda.CUDAGraph()
    call.run()
    with torch.cuda.graph(graph):
        call.run()
    here.zero_(), out.zero_()
    graph.replay()
    assert (here.item(), out.min().item()) == (8, 8)


def _on_cpu(kernel, x):
    return kernel(x=x.cpu(), y=x.cpu(), z=x.cpu(), n=9).run


def what_a_run_costs():
    """Our own microseconds of a run with tensors: prints them."""
    import time

    import torch

    call, _ = adds(64)
    given = {k: torch.from_numpy(a).cuda() for k, a in call.arrays().items()}
    kernel, on = call.kernel, call.kernel(**given, n=64)
    on.run()

    def us(does, n=2000):
        torch.cuda.synchronize()
        best = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(n // 100):
                for _ in range(100):
                    does()
                torch.cuda.synchronize()
            best.append((time.perf_counter() - start) / n * 1e6)
        return min(best)

    placed = on.placed
    stream = torch.cuda.current_stream().cuda_stream
    driver = us(lambda: placed.on.launch(*placed._shape, stream, None, placed._extra))
    again, new = us(on.run), us(lambda: kernel(**given, n=64).run())
    print(f"\nHIP's call {driver:.1f} us, run {again:.1f}, a new call and its run {new:.1f}")
    assert again < driver + 5


TESTS = (runs, arrays_that_overlap, own_memory, workgroups_that_wait_for_each_other, the_library,
         laps, wrong_uses,
         takes_too_long, tensors, streams_that_overlap, workgroups_that_wait_in_a_graph,
         what_a_run_costs)  # fmt: skip


@pytest.mark.parametrize("name", [t.__name__ for t in TESTS])
def test_run(name):
    if "import torch" in inspect.getsource(globals()[name]):
        pytest.importorskip("torch")
    try:
        _chip()
        with alone():
            command = [sys.executable, "-m", "tests.hw.test_run", name]
            done = subprocess.run(command, timeout=60, capture_output=True, text=True)
    except NoChipError as e:
        pytest.skip(str(e))
    print(done.stdout)
    assert done.returncode == 0, done.stderr


if __name__ == "__main__":
    globals()[sys.argv[1]]()

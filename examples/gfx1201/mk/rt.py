"""The model runners' GPU helpers: arrays to the device, a graph's time, the laps' table.

torch is imported when a helper is called (the examples import numpy and thin only).
"""

import statistics

import numpy as np

SIGNED = {np.dtype(np.uint16): np.int16, np.dtype(np.uint32): np.int32}


def dev(a):
    """A numpy array on the GPU (a torch tensor; u16 / u32 as the signed type's bits)."""
    import torch

    a = np.ascontiguousarray(a)
    return torch.from_numpy(a.view(SIGNED.get(a.dtype, a.dtype))).cuda()


def run_numpy(kern, grid, args):
    """A kernel run on the GPU with numpy arguments.

    Each array is copied there and back (the outputs in place), the rest passed as given.
    """
    import torch

    on = {k: dev(v) if isinstance(v, np.ndarray) else v for k, v in args.items()}
    kern.bind(grid=grid, args=on).run()
    torch.cuda.synchronize()
    for k, v in args.items():
        if isinstance(v, np.ndarray):
            v[...] = on[k].cpu().numpy().view(v.dtype).reshape(v.shape)


def zeros(n, dtype="float16"):
    """Zeros on the GPU (n of them)."""
    import torch

    return torch.zeros(n, dtype=getattr(torch, dtype), device="cuda")


def timed(fn, reps=30):
    """The time of a call of fn (us), from a CUDA graph of one call.

    The graph replayed reps times between two events, the median of 5 such after 5 warm-ups.
    """
    import torch

    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(5):
        g.replay()
    out = []
    for _ in range(5):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) * 1000 / reps)
    return statistics.median(out)


def print_laps(title, rows, med, mx, mhz):
    """mk.lap_report's table."""
    print(f"{title}: span median {med:.1f} us, max {mx:.1f} (clock {mhz:.0f} MHz)")
    for name, cm, cx, wm, wx in rows:
        print(f"   {name:7s} work med {cm:6.2f} max {cx:6.2f} | wait med {wm:6.2f} max {wx:6.2f}")

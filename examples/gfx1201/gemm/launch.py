"""The launch path of the GEMM family on gfx1201: grid contracts, host functions, LaunchRecord.

The launch path. thin's Bound.run checks every argument, resolves addresses and packs
the kernarg block on each call (about 18 µs of host time on the test machine). A LaunchRecord does
that work once, with a checked Bound, and then launches with only the per-call values patched into
its kernarg block: the tensors' addresses and M (about 2 µs).

    rec = LaunchRecord(kern(A=a, B=w, D=d, m=m, n=n))   # a checked Bound: its first run validates
    rec.launch({"A": a2.data_ptr(), "D": d2.data_ptr()}, m=5)

What the fast path still checks: M within its range and multiple, each address's alignment, and each
grid against the kernel's grid contract (check_grid: once a bound and a new M). What it relies on
(the plan's registration): the tensors given are the registered kind (same device,
dtype, extents, strides) as the checked Bound's. The grid of each M comes from a checked bind (the
kernel's own host function) the first time that M is seen.
"""

from __future__ import annotations

import ctypes
import struct
import threading


def grid_of(contract: tuple, args: dict) -> tuple:
    """The grid a kernel's contract (KernelDef.meta["grid"]) gives for its arguments.

    A contract is a tuple of dimensions (arg, div, mul, cap): ceil(args[arg] / div) mul, at most
    cap (0: no cap), or a function of the arguments (dense's stream-K grid). The kernels' host
    functions launch it; check_grid refuses any other.
    """
    if callable(contract):
        return tuple(contract(args))
    out = []
    for arg, div, mul, cap in contract:
        g = -(-args[arg] // div) * mul
        out.append(min(g, cap) if cap else g)
    return tuple(out)


# the family's pointer arguments: a host leaves out those its kernel does not take
PLANES = ("SA", "SB", "SZ", "H", "GS", "B2", "GRID", "DS", "BIAS", "R")


def host_of(contract: tuple, names, check=None, derived=None):
    """A kernel's host function (KernelDef.host) from its argument names and grid contract.

    It binds the arguments given by name with the contract's grid; arguments given as None, or
    another form's planes (the family's pointers this kernel does not take), are left out; any
    other name is refused. check(args) may refuse the launch. derived(args) gives the arguments
    the host adds itself (own memory's sizes, divisors of the given ones), which the caller does not
    name. Its signature names every argument the caller gives (KernelDef.accepts reads it).
    """
    import inspect

    names = tuple(names)

    def host(bind, **given):
        other = [n for n in given if n not in names and n not in PLANES]
        if other:
            raise TypeError(f"unknown arguments {other} (the kernel's: {names})")
        args = {n: given[n] for n in names if given.get(n) is not None}
        if check is not None:
            check(args)
        if derived is not None:
            args |= derived(args)
        return bind(grid=grid_of(contract, args), args=args)

    kw = inspect.Parameter.KEYWORD_ONLY
    host.__signature__ = inspect.Signature(
        [inspect.Parameter("bind", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        + [inspect.Parameter(n, kw, default=None) for n in names]
    )
    return host


SIMD_VGPRS, SIMD_WAVES, WGP_LDS, VGPR_GRANULE = 1536, 16, 128 * 1024, 8


def occupancy(kernel) -> int:
    """The workgroups of `kernel` (a compiled one) resident at once on a WGP.

    Its waves spread over the 4 SIMDs, each SIMD's VGPRs (1536 a lane, allocated in 8s) and 16
    wave slots; the WGP's 128 KB of LDS.
    """
    import re

    asm = kernel.asm
    vgprs = int(re.search(r"\.vgpr_count:\s*(\d+)", asm).group(1))
    lds = int(re.search(r"\.group_segment_fixed_size:\s*(\d+)", asm).group(1))
    waves = -(-kernel.definition.wgsize // 32)
    per_simd = -(-waves // 4)
    alloc = -(-max(vgprs, 1) // VGPR_GRANULE) * VGPR_GRANULE
    by_vgpr = min(SIMD_WAVES, SIMD_VGPRS // alloc) // per_simd
    by_lds = WGP_LDS // lds if lds else by_vgpr
    return max(1, min(by_vgpr, by_lds))


def fits(builder, **params) -> bool:
    """Whether builder's kernel at these parameters fits the registers (and the LDS).

    thin's allocator raises AssignError where it does not (MemError for the LDS). Parameters that
    do not make a kernel at all (a planner asked without the format's build parameters) cannot be
    judged here: True, and the real compile reports them. The compile is the one a bind would do
    (thin keeps it).
    """
    from thin.ir import AssignError, MemError
    from thin.runtime.kernel import compile as compile_

    try:
        compile_(builder, **params)
    except AssignError:
        return False
    except MemError as e:  # (the LDS layout past the workgroup's: does not fit either)
        return "a workgroup has" not in str(e)
    except Exception:  # (not a register fit question)
        return True
    return True


def check_grid(kernel, grid, args: dict) -> None:
    """Refuse a launch of `kernel` whose grid is not its contract's for `args`.

    The family's kernels are written for exactly that grid: a larger one is safe (the tiles past
    M or N exit) but a smaller one would leave part of D unwritten.
    """
    contract = kernel.definition.meta.get("grid")
    if contract is None:
        raise ValueError(f"{kernel.name}: no grid contract (KernelDef.meta['grid'])")
    want, grid = grid_of(contract, args), tuple(grid)
    if grid[: len(want)] != want or any(g != 1 for g in grid[len(want) :]):
        raise ValueError(f"{kernel.name}: grid {tuple(grid)}: the contract's is {want} for {args}")


class LaunchRecord:
    """An immutable launch template of one kernel instance, patched per call."""

    def __init__(self, bound, rebind=None):
        """Build from a Bound; `rebind(m)` returns a checked Bound for another M (default: none)."""
        import torch

        from thin.runtime import gpu, hip

        b = bound
        b.run()  # the checked path, once: validation, owned buffers, module load
        torch.cuda.synchronize()
        device = torch.cuda.current_device()
        stream = torch.cuda.current_stream()
        addrs, padded, _ = gpu._addresses(b, device, stream, False)
        assert not padded, "a LaunchRecord needs tensors the kernel takes as they are"
        self.kernel = b.kernel
        self.fn = gpu._function(b.kernel, device)
        self.block = b.kernel.manifest.wgsize
        self.recs = {r["name"]: r for r in b.kernel.args.values()}
        self.template = bytes(b.kernarg(lambda n: addrs[n]))
        self.values = {k: v for k, v in b.args.items() if isinstance(v, int)}
        check_grid(b.kernel, b.grid, self.values)
        self.grids = {b.args["m"]: tuple(b.grid)}
        self.rebind = rebind
        self.hip = hip.lib()
        self.extra_keys = hip._EXTRA
        self.local = threading.local()

    def _buffers(self):
        loc = self.local
        if not hasattr(loc, "buf"):  # per thread: a launch copies the block, so reuse is safe
            loc.buf = ctypes.create_string_buffer(self.template, len(self.template))
            loc.size = ctypes.c_size_t(len(self.template))
            vp = ctypes.c_void_p
            k = self.extra_keys
            loc.extra = (vp * 5)(
                vp(k[0]),
                vp(ctypes.addressof(loc.buf)),
                vp(k[1]),
                vp(ctypes.addressof(loc.size)),
                vp(k[2]),
            )
        return loc

    def grid(self, m: int) -> tuple:
        """The grid of M (from a checked bind the first time)."""
        g = self.grids.get(m)
        if g is None:
            if self.rebind is None:
                raise ValueError(f"{self.kernel.name}: M = {m} was not bound; give `rebind`")
            g = tuple(self.rebind(m).grid)
            check_grid(self.kernel, g, {**self.values, "m": m})
            self.grids[m] = g
        return g

    def launch(self, ptrs: dict, m: int, stream: int = 0) -> None:
        """Launch with these addresses (by argument name; the others as bound) and M."""
        r = self.recs["m"]
        lo, hi, mult = r.get("lo", 0), r.get("hi", 1 << 32), r.get("multiple") or 1
        if not (lo <= m <= hi and m % mult == 0):
            raise ValueError(f"{self.kernel.name}: m = {m}: outside {lo} .. {hi} (multiple {mult})")
        loc = self._buffers()
        for name, p in ptrs.items():
            if p & 15:
                raise ValueError(f"{self.kernel.name}: {name} at {p:#x}: not 16-byte aligned")
            struct.pack_into("<Q", loc.buf, self.recs[name]["offset"], p)
        struct.pack_into("<I", loc.buf, r["offset"], m)
        gx, gy, gz = self.grid(m)
        code = self.hip.hipModuleLaunchKernel(
            self.fn, gx, gy, gz, self.block, 1, 1, 0, ctypes.c_void_p(stream), None, loc.extra
        )
        if code:
            raise RuntimeError(f"{self.kernel.name}: launch: HIP error {code}")

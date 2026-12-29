"""From a recorded kernel to a code object."""

from __future__ import annotations

import contextlib
import contextvars
from dataclasses import asdict, dataclass, field, replace

from thin import _core
from thin.errors import Sites, raised

__all__ = ["Artifact", "Options", "build", "compile_kernel", "using"]


@dataclass(frozen=True)
class Options:
    """What a build is asked for beside its kernel."""

    inst_prefetch: int = 0
    """Bytes of code between instruction prefetches, 0 for none."""


_OPTIONS = contextvars.ContextVar("thin.options", default=Options())


@contextlib.contextmanager
def using(**changes):
    """Kernels compiled in the block are built with these options."""
    token = _OPTIONS.set(replace(_OPTIONS.get(), **changes))
    try:
        yield _OPTIONS.get()
    finally:
        _OPTIONS.reset(token)


@dataclass(frozen=True)
class Artifact:
    """A compiled kernel."""

    asm: str
    co: bytes
    manifest: dict
    summary: str
    listing: object = field(repr=False, compare=False)
    """What stands where in the code, for the emulator, ``sites`` its author's lines."""
    sites: Sites = field(repr=False, compare=False)


def compile_kernel(
    b, symbol: str, *, wgsize: int | None = None, max_grid=(), grid=(), build: dict | None = None
) -> Artifact:
    """Compiles what a Builder recorded."""
    launch = b.record()
    launch |= {
        "wgsize": wgsize or launch["wgsize"],
        "max_grid": list(max_grid),
        "grid": list(grid),
        "build": build or {},
        **asdict(_OPTIONS.get()),
    }
    try:
        out = _core.compile(b.target.name, symbol, b.values, b.items, launch)
    except _core.Refused as e:
        raise raised(e.args[0], b.sites) from None
    asm, co, facts, summary, listing = out
    kept = {k: launch[k] for k in ("args", "build", "grid", "max_grid", "needs")}
    return Artifact(asm, co, {"symbol": symbol, **facts, **kept}, summary, listing, b.sites)


def build(
    symbol: str,
    args,
    body,
    wgsize: int,
    *,
    wg: int = 1,
    preload: int = 0,
    vgprs: int | None = None,
    **launch,
) -> Artifact:
    """Compiles the kernel ``body(b, k)`` records, b its Builder and k its entry."""
    from thin.dsl import Builder

    b = Builder(vgprs=vgprs)
    body(b, b.entry(args, wg=wg, preload=preload, wgsize=wgsize))
    return compile_kernel(b, symbol, **launch)

"""From a recorded kernel to a code object."""

from __future__ import annotations

import contextlib
import contextvars
from collections import Counter
from dataclasses import asdict, dataclass, field, replace

from thin import _core
from thin.errors import Sites, refusing

__all__ = ["Artifact", "Options", "build", "compile_kernel", "said", "using"]


@dataclass(frozen=True)
class Options:
    """What a build is asked for beside its kernel."""

    inst_prefetch: int = 0
    """Bytes of code between instruction prefetches, 0 for none."""


_SAID = contextvars.ContextVar("thin.options", default=None)


def said() -> Options | None:
    """The options that a block around this says, if there is one."""
    return _SAID.get()


@contextlib.contextmanager
def using(options: Options | None = None, **changes):
    """Kernels compiled in the block are built with these options."""
    token = _SAID.set(replace(options or said() or Options(), **changes))
    try:
        yield said()
    finally:
        _SAID.reset(token)


@dataclass(frozen=True)
class Artifact:
    """A compiled kernel."""

    asm: str
    co: bytes
    manifest: dict
    told: tuple = field(repr=False)
    """What it takes, the addresses that nothing bounds and the author's claims."""
    listing: object = field(repr=False, compare=False)
    """What stands where in the code, for the emulator, ``sites`` its author's lines."""
    sites: Sites = field(repr=False, compare=False)

    @property
    def summary(self) -> str:
        """What it takes, what was proved, and by line what was not or is only claimed."""
        out, rest = self.told
        for head, rows in zip(("not known to stay in 32 bits", "claimed"), rest, strict=True):
            lines = Counter(f"{self.sites.where(n)}: {what}" for n, what in rows)
            shown = [f"    {x}{f' ({n} times)' if n > 1 else ''}" for x, n in lines.items()]
            more = [f"    and {len(shown) - 10} more"] if len(shown) > 10 else []
            out = "\n".join([out, *([f"  {head}:"] if shown else []), *shown[:10], *more])
        return out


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
        **asdict(said() or Options()),
    }
    args = b.target.name, symbol, b.values, b.items, launch
    asm, co, facts, told, listing = refusing(_core.compile, *args, sites=b.sites)
    kept = {k: launch[k] for k in ("args", "build", "grid", "max_grid", "needs")}
    return Artifact(asm, co, {"symbol": symbol, **facts, **kept}, told, listing, b.sites)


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

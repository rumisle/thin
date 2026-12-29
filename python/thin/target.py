"""The targets: which one kernels are made for, and what the DSL must know of it."""

from __future__ import annotations

import contextlib
import contextvars
import functools
from types import SimpleNamespace

from thin import _core

__all__ = ["target", "target_names", "targeting"]

_CURRENT = contextvars.ContextVar("thin.target", default="gfx1201")

_RDNA4 = {
    "constant_bus": 2,
    "vop3_literal": True,
    "wgids": ["ttmp9", "ttmp7"],
    "barrier": [("s_barrier_signal", [-1]), ("s_barrier_wait", [65535])],
    "offsets": {
        "ds": (0, (1 << 16) - 1),
        "global": (-(1 << 23), (1 << 23) - 1),
        "buffer": (0, (1 << 23) - 1),
        "smem": (-(1 << 23), (1 << 23) - 1),
    },
}
_CDNA = {
    "constant_bus": 1,
    "vop3_literal": False,
    "wgids": [],
    "barrier": [("s_barrier", [])],
    "offsets": {
        "ds": (0, (1 << 16) - 1),
        "global": (-(1 << 12), (1 << 12) - 1),
        "buffer": (0, (1 << 12) - 1),
        "smem": (-(1 << 20), (1 << 20) - 1),
    },
}


def target_names() -> list[str]:
    """Every target."""
    return list(_core.TARGETS)


@functools.cache
def _facts(name: str) -> SimpleNamespace:
    if name not in _core.TARGETS:
        raise ValueError(f"no target {name!r}: {', '.join(_core.TARGETS)}")
    known = _core.facts(name)
    return SimpleNamespace(name=name, **known, **(_RDNA4 if known["wave"] == 32 else _CDNA))


def target(name: str | None = None) -> SimpleNamespace:
    """What is known of a target, or of the one in force."""
    return _facts(name or _CURRENT.get())


@contextlib.contextmanager
def targeting(name: str):
    """Kernels made in the block are for this target."""
    token = _CURRENT.set(target(name).name)
    try:
        yield target(name)
    finally:
        _CURRENT.reset(token)

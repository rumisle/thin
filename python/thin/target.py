"""The targets: which one kernels are made for, and what the DSL must know of it."""

from __future__ import annotations

import contextlib
import contextvars
import functools
from types import SimpleNamespace

from thin import _core

__all__ = ["target", "target_names", "targeting"]

_CURRENT = contextvars.ContextVar("thin.target", default="gfx1201")


def target_names() -> list[str]:
    """Every target."""
    return list(_core.TARGETS)


@functools.cache
def _facts(name: str) -> SimpleNamespace:
    if name not in _core.TARGETS:
        raise ValueError(f"no target {name!r}: {', '.join(_core.TARGETS)}")
    return SimpleNamespace(name=name, **_core.facts(name))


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

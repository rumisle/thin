"""The targets: which one kernels are made for, and what the DSL must know of it."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import sys
import threading
from types import SimpleNamespace

from thin import _core
from thin.errors import FormError, fail

__all__ = ["said", "target", "target_names", "targeting"]

_SAID = contextvars.ContextVar("thin.target", default=None)


def target_names() -> list[str]:
    """Every target."""
    return list(_core.TARGETS)


@functools.cache
def _facts(name: str) -> SimpleNamespace:
    if name not in _core.TARGETS:
        raise ValueError(f"no target {name!r}: {', '.join(_core.TARGETS)}")
    return SimpleNamespace(name=name, **_core.facts(name))


def said() -> str | None:
    """The target that a block around this says, if there is one."""
    return _SAID.get()


def target(name: str | None = None) -> SimpleNamespace:
    """What is known of a target, or of the one in force.

    That is gfx1201 where nothing says another. A thread or a process of a pool does not see what
    was said where its work comes from, and has to be told.
    """
    return _facts(name or said() or _default())


def _default() -> str:
    pools = sys.modules.get("multiprocessing")
    apart = threading.current_thread() is not threading.main_thread()
    if not apart and not (pools and pools.parent_process()):
        return "gfx1201"
    what = "nothing says here which target the kernel is for"
    note = "a thread or a process of a pool does not see the `with` blocks of the one that asks it"
    how = 'say it here: thin.compile(generator, "gfx950", ..) or `with thin.targeting("gfx950"):`'
    return fail(FormError, "no-target", what, notes=[note], help=[how])


@contextlib.contextmanager
def targeting(name: str):
    """Kernels made in the block are for this target."""
    token = _SAID.set(target(name).name)
    try:
        yield target(name)
    finally:
        _SAID.reset(token)

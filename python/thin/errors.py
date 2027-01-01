"""Refusals: what is wrong, the author's lines it is about, and what to write instead."""

from __future__ import annotations

import contextlib
import itertools
import linecache
import os
import sys
from typing import NamedTuple

from thin import _core

__all__ = [
    "AssignError",
    "Diag",
    "Disassembly",
    "ExprError",
    "Finding",
    "FlowError",
    "FormError",
    "LaunchError",
    "MemError",
    "RangeError",
    "RunError",
    "ScheduleError",
    "Sites",
    "Spot",
    "fail",
    "raised",
    "refusing",
    "spot",
]


class Finding(NamedTuple):
    """One thing that is wrong."""

    code: str
    message: str
    labels: list
    """(place, text) pairs, the line it is about first. A place is the author's call and those that
    led to it, innermost first, each a (code object, instruction offset), or its `Spot`."""
    notes: tuple = ()
    help: tuple = ()


class Diag(ValueError):
    """A refusal, with every finding of the step that refused."""

    def __init__(self, *findings: Finding):
        super().__init__(*findings)
        self.findings = findings

    def __str__(self) -> str:
        paint = _color if sys.stderr is not None and sys.stderr.isatty() else _plain
        text = "\n\n".join(_render(f, paint) for f in self.findings)
        return text if len(self.findings) == 1 else f"{text}\n\n{len(self.findings)} errors"

    def __reduce__(self):
        # A pool of processes sends its errors pickled, and code objects do not pickle.
        found = [
            f._replace(labels=[([spot(call) for call in place], t) for place, t in f.labels])
            for f in self.findings
        ]
        return type(self), tuple(found)


class FormError(Diag):
    """An instruction, a value or a declaration the target has no form for."""


class ScheduleError(Diag):
    """Waits, SCC, EXEC or writes nothing reads."""


class ExprError(ScheduleError):
    """An expression."""


class FlowError(ScheduleError):
    """Control flow."""


class AssignError(ScheduleError):
    """Registers."""


class RangeError(ScheduleError):
    """What a value may be."""


class MemError(ScheduleError):
    """The LDS."""


class LaunchError(Diag):
    """A code object, or a launch of it."""


class RunError(Diag):
    """What a run did wrong."""


KINDS = {
    "form": FormError,
    "schedule": ScheduleError,
    "assign": AssignError,
    "range": RangeError,
    "mem": MemError,
    "launch": LaunchError,
    "run": RunError,
}


def fail(kind, code: str, message: str, *, place=None, notes=(), help=()):
    """Refuses the author's call that is running, or the one at ``place``."""
    place = place or list(_calls(sys._getframe(1)))
    raise kind(Finding(code, message, [(place, "")], tuple(notes), tuple(help)))


def raised(found: list, sites: Sites) -> Diag:
    """The exception of what the compiler found."""
    findings = [
        Finding(code, message, [(sites.place(n), t) for n, t in labels if n], notes, help_)
        for _, code, message, labels, notes, help_ in found
    ]
    return KINDS[found[0][0]](*findings)


def refusing(call, *args, sites=None):
    """``call(*args)`` of the core, its refusal as the exception it is."""
    try:
        return call(*args)
    except _core.Refused as e:
        raise raised(e.args[0], sites) from None


# --- Where the author is ----------------------------------------------------------------

_THIN = os.path.dirname(__file__)
_OWN = {
    os.path.join(_THIN, d, f) for d in ("dsl", "lib", "profile") for f in os.listdir(f"{_THIN}/{d}")
}
_OWN |= {os.path.join(_THIN, f) for f in ("codegen.py", "emu.py", "gpu.py", "kernel.py")}
_PYTHON = os.path.dirname(os.__file__)
_WITH = contextlib.contextmanager.__code__.co_filename
_SKIP = _OWN | {_WITH}


def _author(frame):
    """The innermost frame outside the DSL."""
    while frame.f_code.co_filename in _SKIP:
        frame = frame.f_back
    return frame


def _installed(frame) -> bool:
    file = frame.f_code.co_filename
    return "site-packages" in file or file.startswith((_PYTHON, "<frozen"))


def _outer(frame):
    """The frames that led to an author's one, up to what runs the author's code."""
    mine = not _installed(frame)
    while frame.f_code.co_name != "<module>":
        frame = frame.f_back
        while frame is not None and frame.f_code.co_filename == _WITH:
            frame = frame.f_back
        if frame is None or frame.f_code.co_filename in _OWN or (mine and _installed(frame)):
            return
        yield frame


def _calls(frame):
    frame = _author(frame)
    yield frame.f_code, frame.f_lasti
    for f in _outer(frame):
        yield f.f_code, f.f_lasti


class Sites:
    """The author's calls by number: each a place in a code object and the call it was made in."""

    __slots__ = ("_known", "_made", "rows")

    def __init__(self):
        self.rows: list = [None]
        self._known: dict = {}
        self._made: dict = {}
        """Frame -> its caller, and the number of the call that made it."""

    def here(self) -> int:
        """The call that is running."""
        frame = sys._getframe(2)
        while frame.f_code.co_filename in _SKIP:
            frame = frame.f_back
        return self._number(frame)

    def _number(self, frame) -> int:
        # While a frame runs, its caller stands still: that is looked at once a frame.
        back, made_in = self._made.get(frame, (None, 0))
        if back is not frame.f_back or back is None:
            outer = next(_outer(frame), None)
            made_in = 0 if outer is None else self._number(outer)
            if len(self._made) > 64:
                self._made.clear()
            self._made[frame] = frame.f_back, made_in
        code, at = frame.f_code, frame.f_lasti
        key = (made_in, id(code), at)
        n = self._known.get(key)
        if n is None:
            n = self._known[key] = len(self.rows)
            self.rows.append((made_in, code, at))
        return n

    def forget_frames(self) -> None:
        """Lets go of the author's frames, and so of their variables."""
        self._made.clear()

    def place(self, n: int) -> list:
        """The (code object, offset) pairs of a number, innermost first."""
        out = []
        while n:
            n, code, at = self.rows[n]
            out.append((code, at))
        return out

    def where(self, n: int) -> str:
        """The file and the line of a number."""
        return spot(self.place(n)[0]).where


class Disassembly:
    """The code of a kernel nobody recorded: a place is an address."""

    def __init__(self, name: str, around):
        self.name, self.around = name, around
        """``around(address)`` is the instruction there and those around it, by address."""

    def place(self, address: int) -> list:
        """The one place of an address."""
        return [(self, address)]


# --- Printing ---------------------------------------------------------------------------


def _plain(text: str, style: str) -> str:
    return text


def _color(text: str, style: str) -> str:
    return f"\x1b[{style}m{text}\x1b[0m"


_RED, _BLUE, _BOLD = "1;31", "1;34", "1"


class Spot(NamedTuple):
    """A place in a file, and what is said of it."""

    file: str
    line: int
    start: int
    end: int
    text: str
    main: bool
    near: dict
    """The lines shown for it, itself among them."""
    number: type = str
    """How a line's number is written."""

    @property
    def where(self) -> str:
        """The file and the line."""
        return f"{_shown(self.file)}:{self.number(self.line)}"

    @property
    def source(self) -> str:
        """The line's text."""
        return self.near.get(self.line, "").strip()


def spot(call, text: str = "", main: bool = True) -> Spot:
    """Where a call of the author's is."""
    if isinstance(call, Spot):
        return call._replace(text=text, main=main)
    code, at = call
    if isinstance(code, Disassembly):
        near = dict(code.around(at))
        return Spot(code.name, at, 0, len(near.get(at, "")), text, main, near, hex)
    if hasattr(code, "co_positions"):
        line, last, start, end = next(itertools.islice(code.co_positions(), at // 2, None))
    else:
        line = next(n for a, b, n in code.co_lines() if a <= at < b)
        last = start = end = None
    source = linecache.getline(code.co_filename, line).rstrip()
    if start is None:
        start = len(source) - len(source.lstrip())
        end = len(source)
    else:  # columns count UTF-8 bytes
        raw = source.encode()
        start = len(raw[:start].decode())
        end = len(raw[:end].decode()) if last == line else len(source)
    near = {line: source} if source else {}
    return Spot(code.co_filename, line, start, max(end, start + 1), text, main, near)


def _spots(labels: list) -> list[Spot]:
    if not labels:
        return []
    (calls, text), *rest = labels
    out = [spot(calls[0], text, True)]
    out += [spot(c, "in this call", False) for c in calls[1:]]
    for other, text in rest:
        # A line of a function called twice explains nothing: the call that differs does.
        call = next((c for c in other if c not in calls), other[0])
        out.append(spot(call, text, False))
    return out


def _shown(file: str) -> str:
    near = os.path.relpath(file) if os.path.isabs(file) else file
    return file if near.startswith("..") else near


def _snippet(group: list[Spot], width: int, paint) -> list[str]:
    def row(margin="", text=""):
        return f"{paint(f'{margin:>{width}} |', _BLUE)} {text}".rstrip()

    file, number = group[0].file, group[0].number
    lines = {n: text for s in group for n, text in s.near.items()}
    if not lines:
        return []
    for between in [n + 1 for n in lines if n + 1 not in lines and n + 2 in lines]:
        lines[between] = linecache.getline(file, between).rstrip()
    out, before = [row()], None
    for line, text in sorted(lines.items()):
        together = any(before in s.near and line in s.near for s in group)
        if before not in (None, line - 1) and not together:
            out.append(paint("...", _BLUE))
        out.append(row(number(line), text))
        for s in sorted((s for s in group if s.line == line), key=lambda s: not s.main):
            marks = ("^" if s.main else "-") * (s.end - s.start)
            under = paint(f"{marks} {s.text}".rstrip(), _RED if s.main else _BLUE)
            out.append(row(text=" " * s.start + under))
        before = line
    return out


def _render(f: Finding, paint) -> str:
    out = [paint(f"error[{f.code}]", _RED) + paint(f": {f.message}", _BOLD)]
    spots = _spots(f.labels)
    width = max((len(s.number(n)) for s in spots for n in (s.line, *s.near)), default=1)
    edge = paint(f"{'':{width}} |", _BLUE)
    files = list(dict.fromkeys(s.file for s in spots))
    for file in files:
        group = [s for s in spots if s.file == file]
        arrow = "-->" if file == files[0] else ":::"
        at = group[0].where
        at += "" if group[0].number is hex else f":{group[0].start + 1}"
        out += [f"{'':{width}}{paint(arrow, _BLUE)} {at}", *_snippet(group, width, paint)]
        if file != files[-1] or f.notes or f.help:
            out.append(edge)
    for kind, texts in (("note", f.notes), ("help", f.help)):
        out += [f"{'':{width}} {paint('=', _BLUE)} {paint(kind, _BOLD)}: {t}" for t in texts]
    return "\n".join(out)

"""What a render read besides its files and parameters: module globals and the environment.

An address holds a generator's files, captures and parameters, but code can also depend on
module globals (a constant another module sets, one read from the environment at import) and
on the environment read while the generator runs. Both are held here:

- **globals**: the module globals the generator's code (and the user code it reaches: its
  functions, classes and modules outside the standard library, site-packages and thin) names,
  found once from the code objects, their current values read at every compile. Plain values
  (None, bool, int, float, str and tuples, lists, sets and dicts of them) go into the address.
- **the environment**: the variables a render reads, recorded while it runs. They go into the
  entry; a later compile whose environment differs on one goes to another address.

Loads only the standard library.
"""

from __future__ import annotations

import contextlib
import os
import sys
import sysconfig
import threading
import types

__all__ = ["global_values", "recording_env"]

_PLAIN = (type(None), bool, int, float, str)

_SKIP = tuple(
    {
        os.path.realpath(p)
        for p in (
            sysconfig.get_paths()["stdlib"],
            sysconfig.get_paths()["purelib"],
            sysconfig.get_paths()["platlib"],
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # thin itself
        )
    }
)


def _user_file(path) -> bool:
    if not isinstance(path, str) or not os.path.isfile(path):
        return False
    real = os.path.realpath(path)
    return not any(real == s or real.startswith(s + os.sep) for s in _SKIP)


def _codes(code: types.CodeType):
    yield code
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            yield from _codes(c)


def _plain(v, depth: int = 0):
    """The held form of plain data (nested at most 4 deep), else None."""
    if type(v) in _PLAIN:
        return ("v", v)
    if depth > 4:
        return None
    if type(v) in (tuple, list):
        ms = [_plain(m, depth + 1) for m in v]
        return None if None in ms else ("t", tuple(ms))
    if type(v) in (set, frozenset):
        ms = [_plain(m, depth + 1) for m in v]
        return None if None in ms else ("s", tuple(sorted(ms, key=repr)))
    if type(v) is dict:
        items = [(_plain(k, depth + 1), _plain(m, depth + 1)) for k, m in v.items()]
        if any(k is None or m is None for k, m in items):
            return None
        return ("d", tuple(sorted(items, key=repr)))
    return None


_REFS: dict = {}
"""Function -> ((module name, its globals dict, name), ...) its code may read, once a process."""


def _refs(fn) -> tuple:
    found = _REFS.get(fn)
    if found is None:
        seen: set = set()
        out: dict = {}
        _walk(fn, seen, out)
        found = tuple(sorted(out.values(), key=lambda r: (r[0], r[2])))
        _REFS[fn] = found
    return found


def _walk(obj, seen: set, out: dict) -> None:
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, (staticmethod, classmethod)):
        obj = obj.__func__
    if isinstance(obj, property):
        for f in (obj.fget, obj.fset):
            if f is not None:
                _walk(f, seen, out)
        return
    if isinstance(obj, type):
        if _user_file(getattr(sys.modules.get(obj.__module__), "__file__", None)):
            for base in obj.__mro__:
                for m in vars(base).values():
                    _walk(m, seen, out)
        return
    if not isinstance(obj, types.FunctionType) or not _user_file(obj.__code__.co_filename):
        return
    g = obj.__globals__
    mod = g.get("__name__", "?")
    names = {n for c in _codes(obj.__code__) for n in c.co_names}
    for cell in obj.__closure__ or ():
        with contextlib.suppress(ValueError):
            _walk(cell.cell_contents, seen, out)
    for n in sorted(names):
        if n not in g:
            continue
        v = g[n]
        if isinstance(v, types.ModuleType):
            if _user_file(getattr(v, "__file__", None)):
                vg = vars(v)
                for attr in names & vg.keys():  # module.ATTR: ATTR among the names
                    a = vg[attr]
                    if isinstance(a, (types.FunctionType, type)):
                        _walk(a, seen, out)
                    else:
                        out[(v.__name__, attr)] = (v.__name__, vg, attr)
        elif isinstance(v, (types.FunctionType, type)):
            _walk(v, seen, out)
        else:
            out[(mod, n)] = (mod, g, n)


def global_values(generator) -> tuple:
    """((module.name, its held value's repr), ...): the plain module globals it may read."""
    out = []
    for mod, g, n in _refs(generator):
        if n in g:
            held = _plain(g[n])
            if held is not None:
                out.append((f"{mod}.{n}", repr(held)))
        else:
            out.append((f"{mod}.{n}", "gone"))
    return tuple(out)


# --- the environment ---------------------------------------------------------------

_LOCK = threading.Lock()
_ACTIVE: list[dict] = []
"""The recordings open now (nested renders each get every read)."""
_ENVIRON_CLASS = type(os.environ)


class _Recording(_ENVIRON_CLASS):  # type: ignore[misc, valid-type]
    """os.environ's class while a render records: notes each variable read and its value."""

    def __getitem__(self, key):
        try:
            v = super().__getitem__(key)
        except KeyError:
            for r in _ACTIVE:
                r.setdefault(key, None)
            raise
        for r in _ACTIVE:
            r.setdefault(key, v)
        return v

    def __iter__(self):  # (a scan of the whole environment: held as a mark, `*`)
        for r in _ACTIVE:
            r.setdefault("*", None)
        return super().__iter__()


@contextlib.contextmanager
def recording_env():
    """Records the environment variables read inside: {name: value or None (unset)}."""
    reads: dict = {}
    with _LOCK:
        _ACTIVE.append(reads)
        if len(_ACTIVE) == 1:
            os.environ.__class__ = _Recording
    try:
        yield reads
    finally:
        with _LOCK:
            _ACTIVE.remove(reads)
            if not _ACTIVE:
                os.environ.__class__ = _ENVIRON_CLASS


def env_differs(reads: dict) -> list[str]:
    """The recorded variables whose value now differs (`*`: never differs by itself)."""
    return [n for n, v in reads.items() if n != "*" and os.environ.get(n) != v]

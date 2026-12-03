"""The hunt driver (design 15) and its negative controls.

A loaded kernel's launches over shapes and schedules with every check on,
findings deduplicated; and mutants of a kernel's assembly.

What a hunt shows: the findings of the runs it made, under the emulator's
model, these inputs and these schedules. A clean hunt is not a proof that
the kernel is race-free or correct on other inputs, schedules or hardware.
The mutants are negative controls: text edits that usually inject a bug
(not always: a dropped wait may be redundant, a changed comparison may be
unreachable or change the algorithm rather than a bound, a barrier's
signal and wait are paired textually, not through control flow); an
undetected mutant is unexplained until its effect is shown, not
equivalent by default.

``hunt(kernel, make_args, shapes, schedules=..., checks=...)`` launches
``kernel`` (a ``thin.emu.codeobject.LaunchSpec``) once per (shape, schedule)
with the arguments ``make_args(shape)`` returns. A finding (a run's fatal
error or a non-fatal finding) is keyed by (kind, instruction, other party):
the same bug under another shape touches other offsets but is one hit. A
``reference`` kernel, launched on the same arguments per shape, makes a run
whose arrays differ from its a ``mismatch`` finding.

``mutants(text)`` yields the negative controls of a kernel's ``.s``: a
barrier dropped, a counter wait dropped or weakened by one, a bound
comparison shifted by one, a cache write-back or invalidate (half of a
release or an acquire) dropped. ``controls(...)`` runs each through ``hunt``
against the original as reference and reports which were detected.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from thin.emu import Detail, EmuError, Finding

#: Every check on: the dynamic hazard check over all executed code when the
#: static check could not rebuild it, scoped happens-before for global
#: memory, same-address stores reported.
CHECKS = {"hazards": "dynamic", "global_races": "hb", "same_address": "report"}

#: Named schedules: the cluster's interleaving knobs.
SCHEDULES = {
    "default": {},
    "reverse": {"order": "reverse"},
    "shuffled": {"order": 7},
    "jittered": {"jitter": 11, "wave_jitter": 13},
    "one_resident": {"resident": 1},
    "fine_grained": {"quantum": 4},
}

#: Non-fatal findings that describe the launch, not the kernel.
QUIET = ("launch",)


@dataclass(frozen=True)
class Shape:
    """One launch geometry.

    Its grid and block, and the problem size (``items``) and extra values
    ``make_args`` reads.
    """

    name: str
    grid: tuple
    block: tuple
    items: int | None = None
    extra: dict = field(default_factory=dict, hash=False, compare=False)


def builtin_shapes(kernel, block, items, largest=None, partial_blocks=False) -> list[Shape]:
    """The built-in shapes of a 1-D kernel.

    The base problem of ``items`` work items in workgroups of ``block``, one
    work item, a partial wave, a wave ± 1, a block ± 1, a partial last
    workgroup and, given ``largest`` items, the largest problem. The grid
    covers the items in workgroups of ``block``: these are masked tails of
    full workgroups. ``partial_blocks`` adds workgroups that are themselves
    partial (``block:`` shapes: one work item, half a wave, a wave + 1),
    for kernels that take any block size.
    """
    wave = kernel.resources["wave"]
    sizes = {
        "base": items,
        "one_item": 1,
        "partial_wave": max(1, wave // 2),
        "wave-1": wave - 1,
        "wave+1": wave + 1,
        "block-1": block - 1,
        "block+1": block + 1,
        "partial_last_wg": -(-items // block) * block - block // 2,
    }
    if largest:
        sizes["largest"] = largest
    out, seen = [], set()
    for name, n in sizes.items():
        if n < 1 or n in seen:
            continue
        seen.add(n)
        out.append(Shape(name, (-(-n // block),), (block,), n))
    if partial_blocks and not kernel.resources.get("reqd_workgroup_size"):
        for name, b in (
            ("block:1", 1),
            ("block:half_wave", max(1, wave // 2)),
            ("block:wave+1", wave + 1),
        ):
            out.append(Shape(name, (1,), (b,), b))
    return out


def shapes_from_json(path) -> list[Shape]:
    """Shapes from a JSON launch file.

    A list of objects with ``grid``, ``block`` and optional ``name``,
    ``items`` and anything else (``extra``, for ``make_args``: scalars,
    array declarations and fills).
    """
    with open(path) as f:
        data = json.load(f)
    out = []
    for k, d in enumerate(data):
        d = dict(d)
        name = d.pop("name", f"shape{k}")
        grid, block, items = tuple(d.pop("grid")), tuple(d.pop("block")), d.pop("items", None)
        out.append(Shape(name, grid, block, items, d))
    return out


@dataclass
class Hit:
    """One deduplicated finding: its first occurrence, where it occurred.

    ``runs``: each (shape, schedule, fatal) that hit it.
    """

    finding: Finding
    fatal: bool
    shapes: list = field(default_factory=list)
    schedules: list = field(default_factory=list)
    count: int = 0
    runs: list = field(default_factory=list)

    def record(self) -> dict:
        """As a JSON-able dict."""
        f, s = self.finding, self.finding.site
        return {
            "kind": f.kind,
            "fatal": self.fatal,
            "message": f.message,
            "site": None if s is None else {"index": s.index, "text": s.text, "line": s.line},
            "other": f.detail.other,
            "shapes": self.shapes,
            "schedules": self.schedules,
            "count": self.count,
            "runs": self.runs,
        }


@dataclass
class Hunt:
    """A hunt's result: its hits and the number of runs."""

    hits: list
    runs: int

    @property
    def findings(self) -> list:
        """The first finding of each hit."""
        return [h.finding for h in self.hits]

    def kinds(self) -> set:
        """The kinds found."""
        return {h.finding.kind for h in self.hits}

    def jsonl(self) -> str:
        """One JSON line per hit."""
        return "".join(json.dumps(h.record()) + "\n" for h in self.hits)


def _key(f: Finding) -> tuple:
    site = None if f.site is None else f.site.index
    return (f.kind, site, f.detail.other, f.message if site is None else None)


def _stable_key(f: Finding) -> tuple:
    """A finding's key across programs whose instructions shift (mutants).

    The kind, the instruction's text, the other party's instruction text.
    """
    other = f.detail.other or ""
    other = other.split("`")[1] if other.count("`") >= 2 else other
    if f.site is None:
        return (f.kind, None, other, f.message)
    return (f.kind, f.site.text, other, None)


def _copy(args):
    """Fresh arguments equal to `args`, and the new buffers to release.

    Arrays copied; a ``thin.emu.Buffer`` (alone or as ``(buffer, offset)``)
    copied into a new buffer of its memory, once however many arguments
    name it.
    """
    from thin.emu.memory import Buffer

    fresh: dict = {}

    def buf(b):
        if id(b) not in fresh:
            n = b.size
            c = b.mem.alloc(f"{b.name}'", n)
            step = 1 << 24
            for o in range(0, n, step):
                c.write(o, b.read(o, min(step, n - o)))
            fresh[id(b)] = c
        return fresh[id(b)]

    def one(v):
        if isinstance(v, np.ndarray):
            return np.array(v, copy=True)
        if isinstance(v, Buffer):
            return buf(v)
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], Buffer):
            return (buf(v[0]), v[1])
        return v

    out = {k: one(v) for k, v in args.items()} if isinstance(args, dict) else [one(v) for v in args]
    return out, list(fresh.values())


def _arrays(args) -> list:
    """The arrays (and buffers' bytes) of arguments, copied."""
    from thin.emu.memory import Buffer

    vals = args.values() if isinstance(args, dict) else args
    out, seen = [], set()
    for a in vals:
        b = a[0] if isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], Buffer) else a
        if isinstance(b, Buffer):
            if id(b) not in seen:
                seen.add(id(b))
                out.append(np.frombuffer(b.read(0, b.size), np.uint8).copy())
        elif isinstance(a, np.ndarray):
            out.append(np.array(a, copy=True))
    return out


def _mismatch(got: list, want: list) -> str | None:
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        gb, wb = g.view(np.uint8).ravel(), w.view(np.uint8).ravel()
        diff = np.flatnonzero(gb != wb)
        if diff.size:
            j = int(diff[0]) // max(1, g.itemsize)
            return (
                f"array argument {i} differs from the reference first at element {j}: "
                f"{g.ravel()[j]!r}, not {w.ravel()[j]!r}"
            )
    return None


def hunt(
    kernel,
    make_args,
    shapes,
    schedules=None,
    checks=None,
    reference=None,
    stall_rounds=10**6,
    dynamic_lds=0,
) -> Hunt:
    """Launches ``kernel`` per shape and schedule; the deduplicated findings.

    ``make_args(shape)``: the launch's arguments (a list or dict; arrays are
    written back in place). ``schedules``: names of ``SCHEDULES`` or a dict
    of name to knobs (default: all of ``SCHEDULES``). ``checks``: as
    ``launch``'s (default ``CHECKS``: every check on). ``reference``: a
    kernel whose results on the same arguments each run must reproduce
    (a ``mismatch`` finding otherwise).
    """
    if schedules is None:
        schedules = SCHEDULES
    elif not isinstance(schedules, dict):
        schedules = {n: SCHEDULES[n] for n in schedules}
    checks = dict(CHECKS if checks is None else checks)
    hits: dict = {}
    runs = 0

    def add(f: Finding, fatal: bool, shape: Shape, sched: str):
        h = hits.setdefault(_key(f), Hit(f, fatal))
        h.count += 1
        h.runs.append((shape.name, sched, fatal))
        if shape.name not in h.shapes:
            h.shapes.append(shape.name)
        if sched not in h.schedules:
            h.schedules.append(sched)

    for shape in shapes:
        # One set of arguments a shape, copied for each run: a random fill
        # is the same in every run and in the reference's.
        frozen = make_args(shape)
        want = None
        if reference is not None:
            args, fresh = _copy(frozen)
            reference.launch(
                grid=shape.grid,
                block=shape.block,
                args=args,
                dynamic_lds=dynamic_lds,
                stall_rounds=stall_rounds,
            )
            want = _arrays(args)
            for b in fresh:
                b.mem.release(b)
        for name, knobs in schedules.items():
            args, fresh = _copy(frozen)
            runs += 1
            try:
                r = kernel.launch(
                    grid=shape.grid,
                    block=shape.block,
                    args=args,
                    dynamic_lds=dynamic_lds,
                    checks=checks,
                    stall_rounds=stall_rounds,
                    **knobs,
                )
            except EmuError as e:
                f = e.finding or Finding(e.cause, None, Detail(), str(e))
                add(f, True, shape, name)
                for b in fresh:
                    b.mem.release(b)
                continue
            for f in r.findings:
                if f.kind not in QUIET:
                    add(f, False, shape, name)
            if want is not None:
                why = _mismatch(_arrays(args), want)
                if why:
                    add(Finding("mismatch", None, Detail(), why), True, shape, name)
            for b in fresh:
                b.mem.release(b)
    return Hunt(list(hits.values()), runs)


_WAIT = re.compile(
    r"^\s*(s_waitcnt\b|s_wait_idle\b|"
    r"s_wait_(loadcnt|storecnt|dscnt|kmcnt|samplecnt|bvhcnt|expcnt|loadcnt_dscnt|storecnt_dscnt)\b)"
)
# The largest count each wait field encodes.
_CAP = {
    "vmcnt": 63,
    "lgkmcnt": 15,
    "expcnt": 7,
    "loadcnt": 63,
    "storecnt": 63,
    "dscnt": 63,
    "kmcnt": 31,
    "samplecnt": 63,
    "bvhcnt": 7,
}
_CMP = re.compile(r"\b(v_cmpx?_)(gt|lt|ge|le)(_[iu](32|64))")
_MAINT = re.compile(
    r"^\s*(global_inv|global_wb|global_wbinv|buffer_inv|buffer_wbl2|buffer_wbinvl1\w*|s_dcache_inv)\b"
)
_SWAP = {"gt": "ge", "ge": "gt", "lt": "le", "le": "lt"}


def _code(line: str) -> str:
    return line.split("//")[0].split(";")[0]


def _weaken(line: str) -> str | None:
    """A counter wait allowing one more operation in flight."""
    code = _code(line)
    if "s_waitcnt" in code:
        m = re.search(r"(vmcnt|lgkmcnt|expcnt)\((\d+)\)", code)
        if not m or int(m.group(2)) + 1 > _CAP[m.group(1)]:
            return None
        return line.replace(m.group(0), f"{m.group(1)}({int(m.group(2)) + 1})", 1)
    m = re.search(r"(s_wait_\w+\s+)(0x[0-9a-fA-F]+|\d+)\b", code)
    if not m or "cnt_" in m.group(1):
        # A combined wait packs two counts: not weakened.
        return None
    field = m.group(1).strip()[len("s_wait_") :]
    if int(m.group(2), 0) + 1 > _CAP.get(field, 0):
        return None
    return line.replace(m.group(0), f"{m.group(1)}{int(m.group(2), 0) + 1}", 1)


def mutants(text: str):
    """The negative controls of a kernel's ``.s``.

    (name, mutated text) pairs, one change each. Names: ``drop_barrier@N``,
    ``drop_wait@N``, ``weaken_wait@N``, ``shift_bound@N``,
    ``drop_cache_op@N`` (N: the line, from 1).
    """
    lines = text.split("\n")
    for i, line in enumerate(lines):
        code = _code(line)
        at = i + 1
        if re.match(r"^\s*s_barrier\s*$", code) or re.match(r"^\s*s_barrier_signal\b", code):
            drop = {i}
            # gfx1201: the signal and the wait that follows it (other
            # instructions may lie between).
            for j in range(i + 1, len(lines)):
                c = _code(lines[j])
                if re.match(r"^\s*s_barrier_wait\b", c):
                    drop.add(j)
                    break
                if re.match(r"^\s*s_barrier_signal\b", c):
                    break
            yield f"drop_barrier@{at}", "\n".join(x for k, x in enumerate(lines) if k not in drop)
        elif _WAIT.match(code):
            yield f"drop_wait@{at}", "\n".join(lines[:i] + lines[i + 1 :])
            weak = _weaken(line)
            if weak is not None and weak != line:
                yield f"weaken_wait@{at}", "\n".join([*lines[:i], weak, *lines[i + 1 :]])
        elif _MAINT.match(code):
            yield f"drop_cache_op@{at}", "\n".join(lines[:i] + lines[i + 1 :])
        else:
            m = _CMP.search(code)
            if m:
                new = line.replace(m.group(0), m.group(1) + _SWAP[m.group(2)] + m.group(3), 1)
                yield f"shift_bound@{at}", "\n".join([*lines[:i], new, *lines[i + 1 :]])


@dataclass
class Control:
    """One mutant's outcome.

    Detected (with the hit kinds), or not, or not buildable.
    """

    name: str
    built: bool
    detected: bool
    kinds: list = field(default_factory=list)


def controls(
    text, build, make_args, shapes, schedules=None, checks=None, lines=None, **kw
) -> list[Control]:
    """Runs ``hunt`` over each mutant of ``text`` with the original as reference.

    ``build(text)``: its ``LaunchSpec``. ``lines``: only the mutants of these
    lines (from 1; one kernel of a file of several). A mutant is detected
    when a hit the original's own hunt lacks appears (a fatal error, a new
    finding, or a ``mismatch``).
    """
    original = build(text)
    base = hunt(original, make_args, shapes, schedules, checks, **kw)
    # Keyed by instruction text: a mutant's deletions shift the indexes.
    known = {_stable_key(h.finding) for h in base.hits}
    out = []
    for name, mutated in mutants(text):
        if lines is not None and int(name.split("@")[1]) not in lines:
            continue
        try:
            k = build(mutated)
        except Exception:
            out.append(Control(name, False, False))
            continue
        h = hunt(k, make_args, shapes, schedules, checks, reference=original, **kw)
        new = [x for x in h.hits if _stable_key(x.finding) not in known]
        out.append(Control(name, True, bool(new), sorted({x.finding.kind for x in new})))
    return out


def detection_rate(results: list[Control]) -> tuple[int, int]:
    """(detected, built) over controls' results."""
    built = [r for r in results if r.built]
    return sum(r.detected for r in built), len(built)

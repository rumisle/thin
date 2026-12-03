"""Attach each tutorial Spec's contract to the certified hint file.

The kernel hints already carry the tutorial's argument ranges, extents and max_grid.
This adds only what the Spec states beyond that, in the form Bound.hints exports:

- ``noalias``: the Spec's ``distinct`` groups (output separate from each input), merged
  with any groups the file already states;
- ``pre``: ``base + (extent) <= 2^64`` for each pointer whose extent the kernel hints
  already state, appended to any clauses already there. That is the allocation-fit
  Bound.hints writes; it is not a residual the prover printed.

The export only adds or narrows: existing clauses stay, and t01's bounds are intersected
with any the file states. A hint file whose pointers, roles or extents do not match the
Spec is refused.

Extents are not rewritten. An op cannot name ``grid.x``, and the kernel's own extent
is the size the code indexes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from examples.tutorial_contracts import CASES, VADD_MAX_GRID

FIT = 1 << 64
# t01's KernelDef states neither. The Spec does, because the 32-bit index requires them.
T01_N_HI = 1 << 30


def _example_op(spec):
    """An op of spec at its fields' lower bounds (for reading its signature)."""
    from thin.opspec import Int

    kw = {k: f.lo for k, f in vars(spec).items() if isinstance(f, Int) and f.lo is not None}
    return spec(**kw)


def _check_interface(iface: dict, spec) -> None:
    """Refuse a hint file whose pointers are not the Spec's tensors with the Spec's roles."""
    sig = _example_op(spec).signature()
    ptrs = {a["name"]: a for a in iface["args"] if a.get("kind") == "ptr"}
    if set(ptrs) != set(sig):
        raise SystemExit(
            f"{spec.name()}: hint pointers {sorted(ptrs)} are not the Spec's tensors {sorted(sig)}"
        )
    for name, t in sig.items():
        want = {"out": "write", "in": "read"}.get(t.io)
        if want is None:
            raise SystemExit(
                f"{spec.name()}: {name} is {t.io}; the export handles in and out tensors"
            )
        if ptrs[name].get("role") != want:
            raise SystemExit(
                f"{spec.name()}: {name} has role {ptrs[name].get('role')}, the Spec says {want}"
            )
        if not ptrs[name].get("extent"):
            raise SystemExit(f"{spec.name()}: {name} has no extent in the kernel hints")
    for group in spec._distinct:
        for name in group:
            if name not in ptrs:
                raise SystemExit(
                    f"{spec.name()}: distinct names {name}, not a pointer of the hints"
                )


def _merge(old: list, new: list) -> list:
    """Old, then the new items not already in it (an export only adds clauses)."""
    out = list(old)
    for x in new:
        if x not in out:
            out.append(x)
    return out


def apply(hints: dict, spec) -> dict:
    """The hint document with spec's contract added (refused if the interface does not match)."""
    doc = json.loads(json.dumps(hints))
    iface = doc["interface"]
    _check_interface(iface, spec)
    groups = [list(g) for g in spec._distinct]
    if groups:
        # merge with any noalias already stated (as sets of names), never replace it
        have = [sorted(g) for g in iface.get("noalias") or []]
        iface["noalias"] = (iface.get("noalias") or []) + [
            g for g in groups if sorted(g) not in have
        ]
    pres = [
        f"{a['name']} + ({a['extent']}) <= {FIT}"
        for a in iface["args"]
        if a.get("kind") == "ptr" and a.get("extent")
    ]
    if pres:
        iface["pre"] = _merge(iface.get("pre") or [], pres)
    if spec.name() == "tutorial.vadd":
        # intersect with any bounds the hints already state: the contract can only narrow them
        for arg in iface["args"]:
            if arg["name"] == "n":
                arg["lo"] = max(arg.get("lo", 0), 0)
                arg["hi"] = min(arg.get("hi", T01_N_HI), T01_N_HI)
        grid = iface.setdefault("grid", {})
        old_max = grid.get("max")
        grid["max"] = (
            [min(a, b) for a, b in zip(old_max, VADD_MAX_GRID, strict=True)]
            if old_max
            else list(VADD_MAX_GRID)
        )
    return doc


def main() -> None:
    """Export every tutorial's contract: ``export_tutorial_contracts.py SRC_DIR DST_DIR``."""
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for tag, spec in CASES:
        doc = apply(json.loads((src / f"{tag}.json").read_text()), spec)
        (dst / f"{tag}.json").write_text(json.dumps(doc, indent=1) + "\n")
        iface = doc["interface"]
        print(f"{tag}: noalias={iface.get('noalias')} pre={len(iface.get('pre') or [])}")


if __name__ == "__main__":
    main()

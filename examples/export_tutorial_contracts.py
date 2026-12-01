"""Attach each tutorial Spec's contract to the certified hint file.

The kernel hints already carry the tutorial's argument ranges, extents and max_grid.
This adds only what the Spec states beyond that, in the form Bound.hints exports:

- ``noalias``: the Spec's ``distinct`` groups (output separate from each input);
- ``pre``: ``base + (extent) <= 2^64`` for each pointer whose extent the kernel hints
  already state. That is the allocation-fit Bound.hints writes; it is not a residual
  the prover printed.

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


def apply(hints: dict, spec) -> dict:
    doc = json.loads(json.dumps(hints))
    iface = doc["interface"]
    groups = [list(g) for g in spec._distinct]
    if groups:
        iface["noalias"] = groups
    pres = []
    for arg in iface["args"]:
        if arg.get("kind") == "ptr" and arg.get("extent"):
            pres.append(f"{arg['name']} + ({arg['extent']}) <= {FIT}")
    if pres:
        iface["pre"] = pres
    if spec.name() == "tutorial.vadd":
        for arg in iface["args"]:
            if arg["name"] == "n":
                arg["lo"] = 0
                arg["hi"] = T01_N_HI
        grid = iface.setdefault("grid", {})
        grid["max"] = list(VADD_MAX_GRID)
    return doc


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for tag, spec in CASES:
        doc = apply(json.loads((src / f"{tag}.json").read_text()), spec)
        (dst / f"{tag}.json").write_text(json.dumps(doc, indent=1) + "\n")
        iface = doc["interface"]
        print(f"{tag}: noalias={iface.get('noalias')} pre={len(iface.get('pre') or [])}")


if __name__ == "__main__":
    main()

"""Attach each tutorial Spec's contract to the certified hint file.

The kernel hints already carry the tutorial's argument ranges, extents and max_grid.
This adds only what the Spec states beyond that, in the form Bound.hints exports:

- ``noalias``: the Spec's ``distinct`` groups (output separate from each input), merged
  with any groups the file already states;
- ``pre``: ``base + (extent) <= 2^64`` for each pointer whose extent the kernel hints
  already state, appended to any clauses already there. That is the allocation-fit
  Bound.hints writes; it is not a residual the prover printed.

The export only adds or narrows: existing clauses stay, and t01's bounds are intersected
with any the file states.

The hint file must be exactly the selected tutorial's interface (``LAYOUT``): kernel
symbol, kernarg size, workgroup size, grid dimensions, LDS bytes, and every argument's
name, offset, width, kind, role and extent formula (rowsum's ``cols`` also its
``multiple``). A constant extent must also equal the byte size of the Spec's tensor, and
pointer roles must match the Spec's in/out. Any other file is refused, so a contract is
never attached to a different tutorial's kernel (e.g. transpose 64 relabelled as 4096).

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


def _ptr(name: str, offset: int, role: str, extent: str) -> dict:
    return {
        "name": name,
        "offset": offset,
        "bytes": 8,
        "kind": "ptr",
        "role": role,
        "extent": extent,
    }


def _u32(name: str, offset: int, **kw) -> dict:
    return {"name": name, "offset": offset, "bytes": 4, "kind": "u32", **kw}


def _layout(symbol, kernarg, wg, dims, lds, args) -> dict:
    return {
        "symbol": symbol,
        "kernarg_bytes": kernarg,
        "workgroup": wg,
        "grid_dims": dims,
        "lds_bytes": lds,
        "args": args,
    }


def _vadd(symbol: str) -> dict:
    p = [_ptr("x", 0, "read", "4*n"), _ptr("y", 8, "read", "4*n"), _ptr("z", 16, "write", "4*n")]
    return _layout(symbol, 28, 256, 1, 0, [*p, _u32("n", 24)])


def _rowsum(multiple: int) -> dict:
    p = [_ptr("x", 0, "read", "4*cols*grid.x"), _ptr("out", 8, "write", "4*grid.x")]
    return _layout("rowsum", 20, 32, 1, 0, [*p, _u32("cols", 16, multiple=multiple)])


def _transpose(n: int) -> dict:
    ext = str(4 * n * n)
    return _layout(
        "transpose", 16, 256, 2, 4096, [_ptr("src", 0, "read", ext), _ptr("dst", 8, "write", ext)]
    )


def _matmul(symbol: str, m: int, n: int, k: int, wg: int, lds: int) -> dict:
    p = [
        _ptr("a", 0, "read", str(2 * m * k)),
        _ptr("bt", 8, "read", str(2 * n * k)),
        _ptr("c", 16, "write", str(4 * m * n)),
    ]
    return _layout(symbol, 24, wg, 2, lds, p)


# The exact interface of each certified tutorial kernel (thin-exp hint files).
LAYOUT: dict[str, dict] = {
    "ex_vadd_b256": _vadd("vadd_b256"),
    "t01_vadd": _vadd("vadd"),
    "t03_rowsum": _rowsum(32),
    "t03_rowsum_ahead2": _rowsum(64),
    "t03_rowsum_ahead4": _rowsum(128),
    "t04_columns_pad1": _layout(
        "columns", 8, 256, 1, 33792, [_ptr("out", 0, "write", "1024*grid.x")]
    ),
    "t04_transpose64": _transpose(64),
    "t04_transpose4096": _transpose(4096),
    "t06_global_64x64x128": _matmul("matmul_global", 64, 64, 128, 32, 0),
    "t06_global_4096x4096x4096": _matmul("matmul_global", 4096, 4096, 4096, 32, 0),
    "t06_lds_64x64x128": _matmul("matmul_lds", 64, 64, 128, 128, 8192),
    "t06_lds_4096x4096x4096": _matmul("matmul_lds", 4096, 4096, 4096, 128, 8192),
    "t06_double_64x64x128_pad16": _matmul("matmul_double", 64, 64, 128, 128, 20480),
    "t06_double_4096x4096x4096_pad16": _matmul("matmul_double", 4096, 4096, 4096, 128, 20480),
}


def _spec_bytes(t) -> int:
    """The byte size of a signature tensor whose shape is constant."""
    import numpy as np

    name, shape = t.storage()
    return int(np.dtype(name).itemsize) * int(np.prod(shape, dtype=np.int64))


def _check_interface(doc: dict, spec, tag: str) -> None:
    """Refuse a hint file that is not exactly tutorial ``tag``'s interface, or not its Spec's."""

    def refuse(why: str):
        raise SystemExit(f"{tag} ({spec.name()}): {why}")

    want = LAYOUT.get(tag)
    if want is None:
        refuse("no layout for this tutorial")
    iface = doc["interface"]
    got = {
        "symbol": (doc.get("kernel") or {}).get("symbol"),
        "kernarg_bytes": iface.get("kernarg_bytes"),
        "workgroup": (iface.get("workgroup") or {}).get("size"),
        "grid_dims": (iface.get("grid") or {}).get("dims"),
        "lds_bytes": iface.get("lds_bytes"),
    }
    for key, val in got.items():
        if val != want[key]:
            refuse(f"{key} is {val!r}, the tutorial's is {want[key]!r}")
    args = iface["args"]
    if [a.get("name") for a in args] != [a["name"] for a in want["args"]]:
        refuse(
            f"arguments {[a.get('name') for a in args]},"
            f" the tutorial's are {[a['name'] for a in want['args']]}"
        )
    for a, w in zip(args, want["args"], strict=True):
        for key, val in w.items():
            if a.get(key) != val:
                refuse(f"argument {w['name']}: {key} is {a.get(key)!r}, the tutorial's is {val!r}")
        if a["kind"] == "ptr" and set(a) - set(w):
            refuse(f"pointer {w['name']}: unexpected fields {sorted(set(a) - set(w))}")
    # the Spec agrees: its tensors are the pointers, same roles, same (constant) byte sizes
    sig = _example_op(spec).signature()
    ptrs = {a["name"]: a for a in args if a["kind"] == "ptr"}
    if set(ptrs) != set(sig):
        refuse(f"hint pointers {sorted(ptrs)} are not the Spec's tensors {sorted(sig)}")
    for name, t in sig.items():
        role = {"out": "write", "in": "read"}.get(t.io)
        if role is None:
            refuse(f"{name} is {t.io}; the export handles in and out tensors")
        if ptrs[name]["role"] != role:
            refuse(f"{name} has role {ptrs[name]['role']}, the Spec says {role}")
        ext = ptrs[name]["extent"]
        if ext.isdigit() and int(ext) != _spec_bytes(t):
            refuse(f"{name} extent {ext} bytes, the Spec's tensor is {_spec_bytes(t)} bytes")
    for group in spec._distinct:
        for name in group:
            if name not in ptrs:
                refuse(f"distinct names {name}, not a pointer of the hints")


def _merge(old: list, new: list) -> list:
    """Old, then the new items not already in it (an export only adds clauses)."""
    out = list(old)
    for x in new:
        if x not in out:
            out.append(x)
    return out


def apply(hints: dict, spec, tag: str) -> dict:
    """The hint document with spec's contract added (refused unless it is tutorial ``tag``'s)."""
    doc = json.loads(json.dumps(hints))
    iface = doc["interface"]
    _check_interface(doc, spec, tag)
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
        doc = apply(json.loads((src / f"{tag}.json").read_text()), spec, tag)
        (dst / f"{tag}.json").write_text(json.dumps(doc, indent=1) + "\n")
        iface = doc["interface"]
        print(f"{tag}: noalias={iface.get('noalias')} pre={len(iface.get('pre') or [])}")


if __name__ == "__main__":
    main()

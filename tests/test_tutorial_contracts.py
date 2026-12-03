"""examples/export_tutorial_contracts.py only adds or narrows a hint file's contract (review T2)."""

from __future__ import annotations

import copy

import pytest


def _t01() -> dict:
    ptr = {"kind": "ptr", "bytes": 8, "extent": "4*n"}
    return {
        "interface": {
            "kernarg_bytes": 28,
            "args": [
                {**ptr, "name": "x", "offset": 0, "role": "read"},
                {**ptr, "name": "y", "offset": 8, "role": "read"},
                {**ptr, "name": "z", "offset": 16, "role": "write"},
                {"name": "n", "offset": 24, "bytes": 4, "kind": "u32"},
            ],
            "grid": {"dims": 1},
        }
    }


def test_export_adds_the_contract_to_a_raw_file():
    from examples.export_tutorial_contracts import apply
    from examples.tutorial_contracts import VADD_MAX_GRID, VAdd

    iface = apply(_t01(), VAdd)["interface"]
    assert iface["noalias"] == [["x", "z"], ["y", "z"]]
    assert iface["pre"] == [f"{p} + (4*n) <= {1 << 64}" for p in "xyz"]
    n = next(a for a in iface["args"] if a["name"] == "n")
    assert (n["lo"], n["hi"]) == (0, 1 << 30)
    assert iface["grid"]["max"] == list(VADD_MAX_GRID)


def test_export_keeps_and_intersects_what_the_file_states():
    from examples.export_tutorial_contracts import apply
    from examples.tutorial_contracts import VAdd

    doc = _t01()
    iface = doc["interface"]
    iface["pre"] = ["n <= 1000"]
    iface["noalias"] = [["x", "y"]]
    iface["args"][3]["hi"] = 5000
    iface["grid"]["max"] = [100]
    once = apply(doc, VAdd)
    assert apply(once, VAdd) == once
    out = once["interface"]
    assert out["pre"][0] == "n <= 1000" and ["x", "y"] in out["noalias"]
    assert out["args"][3]["hi"] == 5000 and out["grid"]["max"] == [100]


def test_export_refuses_a_file_that_does_not_match_the_spec():
    from examples.export_tutorial_contracts import apply
    from examples.tutorial_contracts import VAdd

    bad = copy.deepcopy(_t01())
    bad["interface"]["args"][2]["role"] = "read"
    with pytest.raises(SystemExit, match="role"):
        apply(bad, VAdd)


def test_rowsum_and_vadd_specs():
    from examples.tutorial_contracts import Rowsum, RowsumAhead4, VAdd

    with pytest.raises(ValueError, match="multiple of 32"):
        Rowsum(cols=129).signature()
    with pytest.raises(ValueError, match="multiple of 128"):
        RowsumAhead4(cols=192).signature()
    assert Rowsum(cols=64).inputs(0)["x"].shape == (4096, 64)
    assert VAdd(n=0).inputs(0)["x"].shape == (0,)

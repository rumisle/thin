"""examples/export_tutorial_contracts.py only adds or narrows a hint file's contract (review T2)."""

from __future__ import annotations

import copy

import pytest


def _t01() -> dict:
    ptr = {"kind": "ptr", "bytes": 8, "extent": "4*n"}
    return {
        "kernel": {"symbol": "vadd"},
        "interface": {
            "kernarg_bytes": 28,
            "args": [
                {**ptr, "name": "x", "offset": 0, "role": "read"},
                {**ptr, "name": "y", "offset": 8, "role": "read"},
                {**ptr, "name": "z", "offset": 16, "role": "write"},
                {"name": "n", "offset": 24, "bytes": 4, "kind": "u32"},
            ],
            "grid": {"dims": 1},
            "workgroup": {"size": 256},
            "lds_bytes": 0,
        },
    }


def _transpose64() -> dict:
    ptr = {"kind": "ptr", "bytes": 8, "extent": "16384"}
    return {
        "kernel": {"symbol": "transpose"},
        "interface": {
            "kernarg_bytes": 16,
            "args": [
                {**ptr, "name": "src", "offset": 0, "role": "read"},
                {**ptr, "name": "dst", "offset": 8, "role": "write"},
            ],
            "grid": {"dims": 2, "max": [2, 2]},
            "workgroup": {"size": 256},
            "lds_bytes": 4096,
        },
    }


def test_export_adds_the_contract_to_a_raw_file():
    from examples.export_tutorial_contracts import apply
    from examples.tutorial_contracts import VADD_MAX_GRID, VAdd

    iface = apply(_t01(), VAdd, "t01_vadd")["interface"]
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
    once = apply(doc, VAdd, "t01_vadd")
    assert apply(once, VAdd, "t01_vadd") == once
    out = once["interface"]
    assert out["pre"][0] == "n <= 1000" and ["x", "y"] in out["noalias"]
    assert out["args"][3]["hi"] == 5000 and out["grid"]["max"] == [100]


def test_export_refuses_a_file_that_does_not_match_the_spec():
    from examples.export_tutorial_contracts import apply
    from examples.tutorial_contracts import VAdd

    bad = copy.deepcopy(_t01())
    bad["interface"]["args"][2]["role"] = "read"
    with pytest.raises(SystemExit, match="role"):
        apply(bad, VAdd, "t01_vadd")


def test_export_refuses_another_tutorials_interface():
    from examples.export_tutorial_contracts import apply
    from examples.tutorial_contracts import Transpose64, Transpose4096

    apply(_transpose64(), Transpose64, "t04_transpose64")
    # same pointer names, roles and extent presence: still not the 4096 kernel
    with pytest.raises(SystemExit, match="extent"):
        apply(_transpose64(), Transpose4096, "t04_transpose4096")


def test_export_refuses_a_wrong_extent_or_layout():
    from examples.export_tutorial_contracts import apply
    from examples.tutorial_contracts import VAdd

    cases = [
        (lambda i: i["args"][2].__setitem__("extent", "4*n+4"), "extent"),
        (lambda i: i["args"][3].__setitem__("bytes", 8), "bytes"),
        (lambda i: i["args"].append(dict(i["args"][3])), "arguments"),  # a second n
        (lambda i: i["args"][1].__setitem__("offset", 12), "offset"),
        (lambda i: i["workgroup"].__setitem__("size", 128), "workgroup"),
        (lambda i: i["grid"].__setitem__("dims", 2), "grid_dims"),
        (lambda i: i.__setitem__("kernarg_bytes", 32), "kernarg_bytes"),
    ]
    for edit, why in cases:
        doc = _t01()
        edit(doc["interface"])
        with pytest.raises(SystemExit, match=why):
            apply(doc, VAdd, "t01_vadd")
    doc = _t01()
    doc["kernel"]["symbol"] = "vadd_b256"
    with pytest.raises(SystemExit, match="symbol"):
        apply(doc, VAdd, "t01_vadd")


def test_layouts_agree_with_the_specs():
    from examples.export_tutorial_contracts import LAYOUT, _example_op, _spec_bytes
    from examples.tutorial_contracts import CASES

    assert set(LAYOUT) == {tag for tag, _ in CASES}
    for tag, spec in CASES:
        sig = _example_op(spec).signature()
        for a in LAYOUT[tag]["args"]:
            if a["kind"] == "ptr" and a["extent"].isdigit():
                assert int(a["extent"]) == _spec_bytes(sig[a["name"]]), (tag, a["name"])


def test_rowsum_and_vadd_specs():
    from examples.tutorial_contracts import Rowsum, RowsumAhead4, VAdd

    with pytest.raises(ValueError, match="multiple of 32"):
        Rowsum(cols=129).signature()
    with pytest.raises(ValueError, match="multiple of 128"):
        RowsumAhead4(cols=192).signature()
    assert Rowsum(cols=64).inputs(0)["x"].shape == (4096, 64)
    assert VAdd(n=0).inputs(0)["x"].shape == (0,)

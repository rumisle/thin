"""The emulated device runs thin's kernels from their code objects: the .s
is laid over the decoded code as its listing, and the manifest is
cross-checked against the code object."""

import json

import numpy as np
import pytest

from thin.runtime.errors import LaunchError


@pytest.fixture(autouse=True)
def no_store():
    import thin

    before = thin.use_store(None)
    yield
    thin.use_store(before)


def _vadd():
    import thin
    from examples.vadd import build_vadd

    return thin.compile(build_vadd)


def _load(k, asm):
    from thin.runtime.device import program
    from thin.runtime.emulated import group

    (device,) = group(1)
    return program(device, k.co, asm)


def _with_manifest(asm, **changes):
    from thin.codegen import split_manifest

    body, m = split_manifest(asm)
    record = m.record() | changes
    return body.rstrip("\n") + "\n; thin.manifest " + json.dumps(record) + "\n"


def test_a_manifest_that_disagrees_with_the_code_object_is_refused():
    k = _vadd()
    _load(k, k.asm)
    with pytest.raises(LaunchError, match="the manifest's lds 1024; the code object's 0"):
        _load(k, _with_manifest(k.asm, lds=1024))
    with pytest.raises(LaunchError, match="the manifest's wgsize 32"):
        _load(k, _with_manifest(k.asm, wgsize=32))


def test_overlapping_manifest_arguments_are_refused():
    k = _vadd()
    args = [dict(a) for a in k.manifest.args]
    args[1]["offset"] = args[0]["offset"]
    with pytest.raises(LaunchError, match="overlap"):
        _load(k, _with_manifest(k.asm, args=args))


def test_a_listing_of_other_code_is_refused():
    import thin
    from examples.vadd import build_vadd

    other = thin.compile(lambda: build_vadd(BLOCK=128))
    with pytest.raises(LaunchError, match="does not encode to the code object's code section"):
        _load(_vadd(), other.asm)


def test_a_fault_names_the_listing_line():
    """The error's site carries the .s line of the faulting instruction."""
    from thin.runtime.errors import DeviceFault

    k = _vadd()
    n = 64
    x = np.zeros(n, np.float32)
    bound = k(x=x, y=x, z=np.zeros(4, np.float32), n=n)
    with pytest.raises(DeviceFault) as e:
        bound.emulate()
    f = e.value.finding
    assert f.kind == "out_of_bounds"
    line = k.asm.splitlines()[f.site.line - 1]
    assert f.site.text.startswith("global_store_b32") and f.site.text in line

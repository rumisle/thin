"""The store holds what a render read besides its files and parameters.

Module globals the generator's code reaches go into the address, the environment variables a
render reads go into its entry (another environment: another address), and THIN_STORE_VERIFY
renders a hit again to catch any other input (a file the generator opens).
"""

from __future__ import annotations

import os
import re
import types

import pytest

import thin
from thin import KernelDef
from thin.dsl import Args, O, ptr
from thin.runtime import kernel, store

SCALE = 1
TUNE = types.SimpleNamespace(v=5)  # (an object's state, as a file read: no address holds it)


def build_global(BLOCK: int = 64) -> KernelDef:  # noqa: N803
    def body(b, k):
        (z,) = k.load("z")
        b.emit(O.global_store(b.v.u32(k.tid * 4, name="off"), b.v.u32(SCALE, name="val"), z))

    return KernelDef("glob", Args(z=ptr), body, wgsize=BLOCK, max_grid=(1,))


def build_env(BLOCK: int = 64) -> KernelDef:  # noqa: N803
    def body(b, k):
        (z,) = k.load("z")
        spin = int(os.environ.get("THIN_TEST_SPIN", "5"))
        b.emit(O.global_store(b.v.u32(k.tid * 4, name="off"), b.v.u32(spin, name="val"), z))

    return KernelDef("envr", Args(z=ptr), body, wgsize=BLOCK, max_grid=(1,))


def build_file(BLOCK: int = 64) -> KernelDef:  # noqa: N803
    def body(b, k):
        (z,) = k.load("z")
        v = _tuned()
        b.emit(O.global_store(b.v.u32(k.tid * 4, name="off"), b.v.u32(v, name="val"), z))

    return KernelDef("filed", Args(z=ptr), body, wgsize=BLOCK, max_grid=(1,))


def _tuned() -> int:
    return TUNE.v


def _stored(v: int, asm: str) -> bool:
    return bool(re.search(rf"v_mov_b32\s+v\d+, {v}\b", asm))


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    before = thin.use_store(str(tmp_path), verify=False)
    kernel.forget()
    yield
    kernel.forget()
    thin.use_store(before, verify=False)


def _computed() -> int:
    return sum(v for k, v in store.report().items() if k.endswith(".computed"))


def test_a_global_goes_into_the_address(fresh, monkeypatch):
    first = thin.compile(build_global)
    monkeypatch.setitem(globals(), "SCALE", 7)
    second = thin.compile(build_global)
    assert first.address != second.address
    assert _stored(1, first.asm) and _stored(7, second.asm)
    monkeypatch.setitem(globals(), "SCALE", 1)
    assert thin.compile(build_global) is first


def test_an_environment_variable_read_goes_into_the_entry(fresh, monkeypatch):
    monkeypatch.delenv("THIN_TEST_SPIN", raising=False)
    monkeypatch.delenv("THIN_TEST_OTHER", raising=False)
    base = thin.compile(build_env)
    assert kernel._ENVS[base.address] == {"THIN_TEST_SPIN": None}
    monkeypatch.setenv("THIN_TEST_SPIN", "9")
    nine = thin.compile(build_env)
    assert nine.address != base.address and _stored(9, nine.asm)
    kernel.forget()  # (a later process: from the store)
    n = _computed()
    assert thin.compile(build_env).address == nine.address
    monkeypatch.delenv("THIN_TEST_SPIN")
    monkeypatch.setenv("THIN_TEST_OTHER", "1")  # (a variable no render read)
    assert thin.compile(build_env).address == base.address
    assert _computed() == n


def test_verify_catches_an_input_no_address_holds(fresh, monkeypatch):
    k = thin.compile(build_file)
    assert _stored(5, k.asm)
    monkeypatch.setattr(TUNE, "v", 6)
    kernel.forget()
    assert thin.compile(build_file).address == k.address  # (unseen: the old code)
    kernel.forget()
    thin.use_store(thin.use_store(None), verify=True)
    with pytest.raises(thin.StaleEntry, match=r"build_file: store entry .* is stale"):
        thin.compile(build_file)

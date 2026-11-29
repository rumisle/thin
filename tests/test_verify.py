"""A kernel's hints, its contract at bind and in an op, and the prover protocol (thin.verify)."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

import thin
from thin import KernelDef, opspec
from thin.dsl import Args, O, ptr, u32
from thin.runtime.bound import LaunchError
from thin.verify import HintsRefused, Verdict

COLS = u32.within(32, 1 << 17).multiple_of(32)


def rowsum(const=None, max_grid=(4096,)):
    """Tutorial 3's row sum: a loop of ``cols >> 5`` trips, or ``const`` trips."""

    def body(b, k):
        V, S = b.v, b.s  # noqa: N806
        x, out, cols = k.load()
        trips = const if const is not None else S.u32(cols >> 5, name="trips")
        off = V.u32((k.wgid * cols + k.tid) * 4, name="off")
        acc = V.f32(0.0, name="acc")
        v = V.f32(name="v")
        for _ in b.loop(trips):
            b.emit(O.global_load(v, off, x))
            b.wait(v)
            acc += v
            off += 32 * 4
        with b.lanes(k.tid == 0):
            b.emit(O.global_store(V.u32(k.wgid * 4, name="o"), acc, out))

    return KernelDef("rowsum", Args(x=ptr, out=ptr, cols=COLS), body, wgsize=32, max_grid=max_grid)


def scaled():
    """A trip count thin's hints cannot state: ``cols * 3``."""

    def body(b, k):
        V, S = b.v, b.s  # noqa: N806
        x, out, cols = k.load()
        trips = S.u32(cols * 3, name="trips")
        acc = V.f32(0.0, name="acc")
        v = V.f32(name="v")
        off = V.u32(k.tid * 4, name="off")
        for _ in b.loop(trips):
            b.emit(O.global_load(v, off, x))
            b.wait(v)
            acc += v
        b.emit(O.global_store(off, acc, out))

    return KernelDef("scaled", Args(x=ptr, out=ptr, cols=COLS), body, wgsize=32, max_grid=(1,))


@pytest.fixture(autouse=True)
def _no_store():
    before = thin.use_store(None)
    yield
    thin.use_store(before)


def test_hints_of_a_straight_kernel():
    from examples.vadd import build_vadd

    k = thin.compile(build_vadd)
    h = k.hints
    assert (h["format"], h["version"]) == ("amdgpu-hints", "0.1")
    assert h["kernel"]["symbol"] == k.name and h["kernel"]["code_bytes"] > 0
    i = h["interface"]
    assert [(a["name"], a.get("role")) for a in i["args"]] == [
        ("x", "read"),
        ("y", "read"),
        ("z", "write"),
        ("n", None),
    ]
    assert i["grid"] == {"dims": 1, "max": list(k.manifest.max_grid)}
    assert i["workgroup"] == {"size": 256} and "loops" not in h
    assert k.roles == {"x": "read", "y": "read", "z": "write"}


def test_a_loop_bound_in_argument_terms():
    h = thin.compile(rowsum).hints
    (loop,) = h["loops"]
    assert loop["bound"] == {"scale": 32, "max": "cols - 32"}
    assert loop["head"] < loop["latch"] < loop["exit"]
    (cut,) = h["cuts"]
    assert (cut["pc"], cut["kind"], cut["loop"]) == (loop["head"], "loop_head", "L1")
    assert cut["hazards"] == "join"
    assert cut["sregs"]["scc"] == "opaque"
    assert sorted(v for v in cut["vregs"].values()) == ["affine", "opaque", "opaque"]


def test_a_constant_trip_count():
    (loop,) = thin.compile(rowsum, const=8).hints["loops"]
    assert loop["bound"] == {"scale": 1, "max": "7"}


def test_a_trip_count_the_hints_cannot_state_is_refused():
    k = thin.compile(scaled)
    with pytest.raises(HintsRefused, match=r"pc \d+: the trip count is not an argument form"):
        _ = k.hints
    assert k.roles == {"x": "read", "out": "write"}
    v = k.verify(prover=[sys.executable, "-c", "raise SystemExit(3)"])
    assert (v.status, v.stage) == ("refused", "hints")


def test_bind_refuses_a_grid_past_the_workgroup_ids_read():
    """Without a max_grid (which bounds the dimensions it does not name by 1)."""
    k = thin.compile(rowsum)
    unbounded = thin.compile(rowsum, max_grid=())
    x = np.zeros(1024, np.float32)
    args = {"x": x, "out": x.copy(), "cols": 32}
    with pytest.raises(LaunchError, match=r"past the kernel's max_grid"):
        k.bind(grid=(4, 2), args=args)
    with pytest.raises(LaunchError, match=r"reads workgroup id x only \(wg=1\)"):
        unbounded.bind(grid=(4, 2), args=args)
    assert unbounded.bind(grid=4, args=args).grid == (4, 1, 1)


def _swapped():
    """An op whose implementation writes its In tensor."""
    from examples.vadd import build_vadd
    from thin.opspec import In, Int, Out, Spec

    class Swap(Spec, name="test.verify.swap"):
        n = Int(lo=1)

        def signature(op):  # noqa: N805
            return {"x": In("f32", op.n), "y": In("f32", op.n), "z": Out("f32", op.n)}

    @opspec.implements(Swap, serves=lambda op, **_: {"n": (1, (1 << 30) - 1)})
    def swapped(op):
        k = thin.compile(build_vadd, BLOCK=256, n=op.n.range)
        return k(x=op.z, y=op.y, z=op.x, n=op.n)

    return Swap


def test_an_op_refuses_a_kernel_writing_its_in_tensor():
    swap = _swapped()
    x = np.zeros(64, np.float32)
    op = swap(n=64, x=x, y=x.copy(), z=x.copy())
    with pytest.raises(ValueError, match=r"writes through z, given test.verify.swap's In tensor x"):
        opspec.lower(op)


def test_without_a_prover_the_verdict_is_unavailable(monkeypatch):
    monkeypatch.delenv("THIN_PROVER", raising=False)
    v = thin.compile(rowsum).verify()
    assert (v.status, v.certified) == ("unavailable", False)


def test_the_prover_protocol(tmp_path):
    fake = tmp_path / "prover.py"
    fake.write_text(
        "import json, sys\n"
        "co, sym, hints, out, _, tier = sys.argv[1:]\n"
        "h = json.load(open(hints))\n"
        "assert open(co, 'rb').read(4) == b'\\x7fELF' and h['kernel']['symbol'] == sym\n"
        "print('noise')\n"
        "print(json.dumps({'status': 'certified', 'stage': 'done', 'tier': tier,\n"
        "  'theorem': 'K.safe_elf', 'statement': 'S', 'axioms': ['propext'],\n"
        "  'derived_pre': ['p'], 'claims': [], 'elf': {'text_bytes': 4}}))\n"
    )
    v = thin.compile(rowsum).verify(prover=[sys.executable, str(fake)], keep=tmp_path / "k")
    assert v.certified and v.theorem == "K.safe_elf" and v.preconditions == ("p",)
    assert v.record["tier"] == "kernel" and str(v).startswith("certified: K.safe_elf")
    assert json.loads((tmp_path / "k" / "rowsum.hints.json").read_text())["loops"]
    with pytest.raises(ValueError, match="no status"):
        Verdict.of({"status": "fine"})


@pytest.mark.prover
def test_the_prover_certifies_tutorial_three():
    v = thin.compile(rowsum).verify()
    assert v.certified, str(v)
    assert set(v.axioms) <= {"propext", "Classical.choice", "Quot.sound"}
    assert v.statement.startswith("∃ p, decodeProgram textWords = .ok p ∧ Safe p")

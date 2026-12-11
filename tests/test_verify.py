"""A kernel's hints, its contract at bind and in an op, and the prover protocol (thin.verify)."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

import thin
from thin import KernelDef, opspec
from thin.dsl import Args, O, first_lane, ptr, u32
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


def workgroup_trips(shift=1, max_grid=(32,)):
    """A causal-style trip count in workgroup ID terms."""

    def body(b, k):
        (out,) = k.load()
        trips = b.s.u32(k.wgid >> shift, name="trips")
        v = b.v.u32(k.tid)
        for _ in b.loop(trips):
            v += 1
        address = b.v.u32(4 * (32 * k.wgid + k.tid))
        b.emit(O.global_store(address, v, out))

    return KernelDef("wg_trips", Args(out=ptr), body, wgsize=32, max_grid=max_grid)


@pytest.mark.parametrize("shift,scale,maximum", [(0, 1, "30"), (1, 2, "29")])
def test_a_wgid_loop_uses_the_grid_contract(shift, scale, maximum):
    (loop,) = thin.compile(workgroup_trips, shift=shift).hints["loops"]
    assert loop["bound"] == {"scale": scale, "max": maximum}


def test_a_wgid_loop_without_a_grid_bound_is_refused():
    k = thin.compile(workgroup_trips, max_grid=())
    with pytest.raises(HintsRefused, match=r"WGID\.x trip count needs a finite max_grid\.x"):
        _ = k.hints


def test_a_trip_count_the_hints_cannot_state_is_refused():
    k = thin.compile(scaled)
    with pytest.raises(HintsRefused, match=r"pc \d+: the trip count is not an argument form"):
        _ = k.hints
    assert k.roles == {"x": "read", "out": "write"}
    v = k.verify(prover=[sys.executable, "-c", "raise SystemExit(3)"])
    assert (v.status, v.stage) == ("refused", "hints")


def kernel_with_exit(wave_dependent=False):
    def body(b, k):
        (out,) = k.load()
        cond = first_lane(k.tid) >= 32 if wave_dependent else k.wgid >= 2
        b.exit_when(cond, to="L_end")
        b.barrier()
        off = b.v.u32(4 * (64 * k.wgid + k.tid))
        b.emit(O.global_store(off, b.v.u32(k.tid), out))
        b.put_label("L_end", from_branches=True)

    return KernelDef("kernel_exit", Args(out=ptr), body, wgsize=64, max_grid=(4,))


def test_a_workgroup_uniform_exit_is_only_advice():
    (exit_hint,) = thin.compile(kernel_with_exit).hints["exits"]
    assert exit_hint["uniform"] == "workgroup"
    assert exit_hint["pc"] < exit_hint["exit"]


def test_a_wave_dependent_exit_before_a_barrier_is_refused():
    k = thin.compile(kernel_with_exit, wave_dependent=True)
    with pytest.raises(
        HintsRefused, match="an exit before a barrier whose condition is not the same"
    ):
        _ = k.hints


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
    from thin.verify import use_prover

    before = use_prover(None)
    try:
        v = thin.compile(rowsum).verify()
    finally:
        use_prover(before)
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
        "  'derived_pre': ['p'], 'additional_conditions': [],\n"
        "  'contract_audit': {'theorem': 'K.contract_covers'},\n"
        "  'claims': [], 'elf': {'text_bytes': 4}}))\n"
    )
    v = thin.compile(rowsum).verify(prover=[sys.executable, str(fake)], keep=tmp_path / "k")
    assert v.certified and v.theorem == "K.safe_elf" and v.preconditions == ("p",)
    assert v.record["tier"] == "kernel" and str(v).startswith("certified: K.safe_elf")
    assert json.loads((tmp_path / "k" / "rowsum.hints.json").read_text())["loops"]
    with pytest.raises(ValueError, match="no status"):
        Verdict.of({"status": "fine"})


def test_a_theorem_with_an_extra_buffer_extent_is_conditional():
    record = {
        "status": "certified",
        "stage": "done",
        "theorem": "K.safe_elf",
        "derived_pre": ["size x ≥ 32831"],
        "additional_conditions": ["size.x ≥ 32831"],
        "contract_audit": {"theorem": "K.contract_covers"},
    }
    verdict = Verdict.of(record)
    assert (verdict.status, verdict.certified, verdict.theorem) == (
        "conditional",
        False,
        "K.safe_elf",
    )
    assert "size.x ≥ 32831" in str(verdict)
    legacy = Verdict.of({k: v for k, v in record.items() if k != "contract_audit"})
    assert not legacy.certified
    assert "did not check" in legacy.reason

    abi = Verdict.of(
        {
            **record,
            "additional_conditions": [],
            "abi_conditions": [["kernarg_aligned4", "ka is DWORD aligned"]],
        }
    )
    assert abi.certified
    assert abi.abi_conditions == (("kernarg_aligned4", "ka is DWORD aligned"),)
    assert "kernarg_aligned4: ka is DWORD aligned" in str(abi)


@pytest.mark.parametrize("size_key", ["size.x", "size(x)"])
def test_binding_with_a_conditional_verdict_checks_extent_and_device_address(size_key):
    from hashlib import sha256

    k = thin.compile(rowsum)
    plan = {
        "version": 1,
        "arguments": ["ka", "gx", "gy", "gz", "x", size_key, "out", "size(out)", "cols"],
        "workgroup_size": 32,
        "kernarg_bytes": k.manifest.kernarg_bytes,
        "kernarg": [[0, 8, ["arg", 4]], [8, 8, ["arg", 6]], [16, 4, ["arg", 8]]],
        "conditions": [
            ["size.x ≥ 256", ["le", ["lit", 256], ["arg", 5]]],
            ["x is 16-byte aligned", ["dvd", 16, ["arg", 4]]],
        ],
        "regions": [["x", ["lit", 256]]],
    }
    verdict = Verdict.of(
        {
            "status": "conditional",
            "symbol": k.name,
            "theorem": "K.safe_elf",
            "derived_pre": ["size.x ≥ 256", "x is 16-byte aligned"],
            "elf": {"elf_sha256": sha256(k.co).hexdigest()},
            "launch_check": plan,
        }
    )
    args = {"x": np.zeros(32, np.float32), "out": np.zeros(32, np.float32), "cols": 32}
    with pytest.raises(LaunchError, match=r"size\.x ≥ 256"):
        k.bind(grid=1, args=args, verdict=verdict)
    args["x"] = np.zeros(64, np.float32)
    b = k.bind(grid=1, args=args, verdict=verdict)
    with pytest.raises(LaunchError, match="x is 16-byte aligned"):
        b.kernarg(lambda _: 17)
    assert len(b.kernarg(lambda _: 32)) == k.manifest.kernarg_bytes
    plan["kernarg"][0][2] = ["arg", 6]
    b.require_proof(verdict)
    with pytest.raises(LaunchError, match="packed kernargs do not match"):
        b.kernarg({"x": 32, "out": 64}.__getitem__)

    plan["kernarg"][0][2] = ["arg", 4]
    ka, out = ["arg", 0], ["arg", 6]
    ka_end = ["add", ka, ["lit", k.manifest.kernarg_bytes]]
    out_end = ["add", out, ["arg", 7]]
    plan["conditions"].extend(
        [
            ["kernarg_aligned4", ["dvd", 4, ka]],
            ["kernarg_fits_u64", ["le", ka_end, ["lit", 1 << 64]]],
            ["kernarg_separate_0", ["or", ["le", ka_end, out], ["le", out_end, ka]]],
        ]
    )
    b.require_proof(verdict)
    address = {"x": 32, "out": 256}.__getitem__
    with pytest.raises(LaunchError, match="could not be established: kernarg_aligned4"):
        b.kernarg(address)
    with pytest.raises(LaunchError, match="kernarg_aligned4"):
        b.kernarg(address, kernarg_address=513)
    with pytest.raises(LaunchError, match="kernarg_fits_u64"):
        b.kernarg(address, kernarg_address=(1 << 64) - 4)
    with pytest.raises(LaunchError, match="kernarg_separate_0"):
        b.kernarg(address, kernarg_address=252)
    assert b.kernarg(address, kernarg_address=512)


@pytest.mark.prover
def test_the_prover_checks_tutorial_three_under_extra_conditions():
    v = thin.compile(rowsum).verify()
    assert v.status == "conditional", str(v)
    assert v.additional_conditions
    assert set(v.axioms) <= {"propext", "Classical.choice", "Quot.sound"}
    assert v.statement.startswith("∃ p, decodeProgram textWords = .ok p ∧ Safe p")


def test_an_op_gives_its_tensor_sizes_as_extents():
    """A served field is the kernel's argument: vadd's n; matmul's sizes are fixed."""
    from examples.matmul_op import Matmul
    from examples.vadd_op import VAdd

    x = np.zeros(777, np.float32)
    (b,) = opspec.lower(VAdd(n=777, x=x, y=x.copy(), z=x.copy()))
    assert b.extents == {"x": "4*n", "y": "4*n", "z": "4*n"}
    args = {a["name"]: a for a in b.hints["interface"]["args"]}
    assert args["x"]["extent"] == "4*n" and "extent" not in args["n"]
    assert "extent" not in {k for a in b.kernel.hints["interface"]["args"] for k in a}
    op = Matmul(m=64, n=128, k=64)
    c = np.zeros((64, 128), np.float32)
    (b,) = opspec.lower(op.with_tensors({**op.inputs(0), "c": c}))
    assert b.extents == {"a": "8192", "bt": "16384", "c": "32768"}
    assert b.kernel.bind(grid=b.grid, args=b.args).extents == {}
    assert not b.hints["interface"].get("noalias")


def test_explicit_distinct_ranges_reject_overlapping_views_and_reach_hints():
    from examples.vadd import build_vadd
    from thin.opspec import In, Int, Out, Spec

    class Distinct(Spec, name="test.verify.distinct", distinct=(("x", "z"), ("y", "z"))):
        n = Int(lo=1)

        def signature(op):  # noqa: N805
            return {"x": In("f32", op.n), "y": In("f32", op.n), "z": Out("f32", op.n)}

    @opspec.implements(Distinct, serves=lambda op, **_: {"n": (1, 1 << 20)})
    def add(op):
        return thin.compile(build_vadd, n=op.n.range)(x=op.x, y=op.y, z=op.z, n=op.n)

    storage = np.zeros(16, np.float32)
    x = storage[:8]
    for z in (x, storage[1:9]):
        with pytest.raises(ValueError, match="distinct tensors x and z overlap"):
            Distinct(n=8, x=x, y=x, z=z)
    (b,) = opspec.lower(Distinct(n=8, x=x, y=x, z=storage[8:]))
    assert b.hints["interface"]["noalias"] == [["x", "z"], ["y", "z"]]
    assert f"z + (4*n) <= {1 << 64}" in b.hints["interface"]["pre"]
    with pytest.raises(LaunchError, match="argument z's range crosses 2\\^64"):
        b.kernarg({"x": 0x200, "y": 0x200, "z": (1 << 64) - 31}.__getitem__)
    with pytest.raises(LaunchError, match="distinct arguments x and z overlap"):
        b.kernarg({"x": 0x200, "y": 0x200, "z": 0x210}.__getitem__)
    assert b.kernarg({"x": 0x200, "y": 0x200, "z": 0x220}.__getitem__)


def test_an_extent_is_a_formula_or_none():
    from thin.opspec._extent import Arg, Unstated, formula

    m, k = Arg.of("M", 3), Arg.of("K", 5)
    assert (formula(2 * m * k + 4), formula(m - 2 * k), formula(16384)) == (
        "2*K*M + 4",
        "-2*K + M",
        "16384",
    )
    assert int(2 * m * k + 4) == 34
    for op in (lambda: m // 2, lambda: m >> 1, lambda: m % 3, lambda: -m):
        with pytest.raises(Unstated):
            op()


def test_a_size_dividing_a_served_field_has_no_extent():
    from examples.vadd import build_vadd
    from thin.opspec import In, Int, Out, Spec

    class Half(Spec, name="test.verify.half"):
        n = Int(lo=2)

        def signature(op):  # noqa: N805
            return {"x": In("f32", op.n // 2), "y": In("f32", op.n), "z": Out("f32", op.n)}

    @opspec.implements(Half, serves=lambda op, **_: {"n": (2, 1 << 20)})
    def half(op):
        return thin.compile(build_vadd, n=op.n.range)(x=op.x, y=op.y, z=op.z, n=op.n)

    x = np.zeros(8, np.float32)
    (b,) = opspec.lower(Half(n=8, x=x[:4], y=x.copy(), z=x.copy()))
    assert b.extents == {}


@pytest.mark.prover
def test_the_prover_checks_an_op_with_its_extents():
    from examples.matmul_op import Matmul

    op = Matmul(m=64, n=64, k=128)
    (b,) = opspec.lower(op.with_tensors({**op.inputs(0), "c": np.zeros((64, 64), np.float32)}))
    v = b.verify()
    assert v.status in ("certified", "conditional") and v.theorem, str(v)
    assert all(not name.startswith("size(") for name in v.record["launch_check"]["arguments"])


def _lds_kernel(ordered=""):
    """Two waves store a word each, then read across waves: an epoch of stores, one of loads."""

    def body(b, k):
        V = b.v  # noqa: N806
        (out,) = k.load()
        L = b.lds()  # noqa: N806
        A = L.region("A", (64,), "u32")  # noqa: N806
        x = V.u32(k.tid * 3, name="x")
        b.emit(O.ds_write(A.at(k.tid), x, ordered=ordered))
        b.wait(A)
        b.barrier()
        y = V.u32(name="y")
        b.emit(O.ds_read(y, A.at(63 - k.tid)))
        b.wait(y)
        b.emit(O.global_store(V.u32(k.tid * 4, name="o"), y, out))

    return KernelDef("ldsk", Args(out=ptr), body, wgsize=64, max_grid=(1,))


def test_the_lds_epochs_and_their_pairs():
    """The race check's epochs at final byte offsets: the pairs with a write, and thin's reason."""
    h = thin.compile(_lds_kernel).hints
    epochs = h["lds"]["epochs"]
    stores = [e for e in epochs if any(a["kind"] == "store" for a in e["accesses"])]
    (st,) = stores
    (acc,) = st["accesses"]
    assert st["pairs"] == [{"a": acc["pc"], "b": acc["pc"], "why": "apart"}]
    reads = [e for e in epochs if e is not st and e["accesses"]]
    assert all(a["kind"] == "load" for e in reads for a in e["accesses"])
    assert all(not e["pairs"] for e in reads)
    assert not {"lds"} & set(thin.compile(rowsum).hints)


def test_an_access_ordered_by_the_author_refuses_the_hints():
    k = thin.compile(_lds_kernel, ordered="the test says so")
    # the refusal names the claim it would rest on, and the access it is about
    claim = r"author's claim about the addresses of `ds_\w+ .*`: ordered='the test says so'"
    with pytest.raises(HintsRefused, match=claim):
        _ = k.hints

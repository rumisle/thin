"""examples/gfx1201/mk (megakernels: stages over a resident grid) - the waits a build derives, the
hand-offs on the emulator, a GEMV stage, laps, the GGUF reader and the models' layer kernels."""

from __future__ import annotations

import numpy as np
import pytest

from examples.gfx1201 import mk
from examples.gfx1201.mk import All, Mail, Rows, Span, Whole


@pytest.fixture(autouse=True)
def no_store():
    """Each test's kernels compiled afresh (no store)."""
    import thin

    before = thin.use_store(None)
    yield
    thin.use_store(before)


class _Fake(mk.Stage):
    def __init__(self, name, reads=None, writes=None):
        self.name, self.reads, self.writes = name, reads or {}, writes or {}


def test_plan_kinds():
    """Each boundary's wait from the covers: none, local (All), group (its producers), full."""
    st = [
        _Fake("norm", writes={"xn": All()}),
        _Fake("q", {"xn": Whole()}, {"q": Rows(16)}),  # local: every workgroup wrote xn whole
        _Fake("k", {"xn": Whole()}, {"k": Rows(16, first=32, count=32)}),  # none: xn waited
        _Fake("attn", {"q": Span(64, length=64, count=64), "k": Span(64, 3, length=64)}),
        _Fake("o", {"q": Whole()}),  # (q waited by a group only: full)
        _Fake("mail", writes={"m": Mail(4)}),
        _Fake("read", {"m": Whole()}),  # none: the reader polls the mailboxes itself
    ]
    waits = mk.plan(st)
    assert [k for k, _ in waits] == ["local", "none", "group", "full", "none", "none"]
    (lo_q, n_q, *_), (lo_k, n_k, *_) = waits[2][1]
    # head h reads q units 4 h .. 4 h + 3 (workgroups 4 h ..) and k units of h >> 3 (32 + ..)
    assert (n_q, n_k) == (4, 4)
    assert [lo_q(h) for h in (0, 1, 31, 32)] == [0, 4, 124, 0]
    assert [lo_k(h) for h in (0, 7, 8, 63)] == [32, 32, 36, 60]


def test_plan_group_too_wide_and_unordered():
    """A group of more than 32 producers is a full wait; a buffer written twice unwaited fails."""
    st = [_Fake("a", writes={"x": Rows(16)}), _Fake("b", {"x": Span(16, length=16 * 33)})]
    assert mk.plan(st)[0][0] == "full"
    with pytest.raises(AssertionError, match="not ordered"):
        mk.plan([_Fake("a", writes={"x": All()}), _Fake("b", writes={"x": All()})])


class _Hop(mk.Stage):
    """Workgroup w writes d_i[w] = f(what it read of d_(i-1)): all of it ("full"), workgroup
    w + 1's ("group"), or the mailboxes' ("mail")."""

    def __init__(self, i, reach):
        self.i, self.reach, self.name = i, reach, f"s{i}"
        self.mails = mk.WGS if reach == "mail" else 0
        self.writes = {f"d{i}": Rows(4)} | ({f"m{i}": Mail(mk.WGS)} if self.mails else {})
        if reach == "mail":
            self.reads = {f"m{i - 1}": Whole()}
        else:
            self.reads = {f"d{i - 1}": Whole() if reach == "full" else Span(4, c=4, length=4)}
        self.reads = self.reads if i else {}

    def main(self, b, kern):
        from thin.dsl import O

        v, wg, lane = b.v, kern.wgid, kern.lane
        acc = v.u32(wg + 1, name="hacc")
        (d,) = kern.load(f"d{self.i}")
        prev = kern.load(f"d{self.i - 1}")[0] if self.i else None
        with b.waves([0]):
            if self.i and self.reach == "mail":
                base = self.mail.base[f"s{self.i - 1}"]
                reads = [(v.u32(lane + 32 * j + base, name="hidx"), 0, lane < 32) for j in range(4)]
                vals, _ = self.mail.xs.poll(reads, spin=mk.SPIN, on_timeout="leave")
                for w_ in vals:
                    acc[...] = acc + w_[0]
            elif self.i:
                xs = [v.u32(n=4, name="hp") for _ in range(4 if self.reach == "full" else 1)]
                if self.reach == "group":  # (lane 0 alone loads)
                    for e in range(4):
                        xs[0][e] = 0
                if self.reach == "full":  # (lane l: workgroups l, l + 32, l + 64, l + 96)
                    for j, x in enumerate(xs):
                        b.emit(O.global_load(x, v.u32((lane + 32 * j) * 16, name="hpo"), prev))
                else:
                    with b.lanes(lane < 1):
                        nb = v.u32(((wg + 1) & (mk.WGS - 1)) * 16, name="hpo")
                        b.emit(O.global_load(xs[0], nb, prev))
                b.wait(*xs)
                for x in xs:
                    acc[...] = acc + x[0]
            if self.reach == "mail":
                self.mail.put(self.name, wg, [acc], lanes=lane == 0)
            with b.lanes(lane == 0):
                w4 = v.u32(n=4, name="hw")
                for e in range(4):
                    w4[e] = acc
                b.emit(O.global_store(v.u32(wg * 16, name="hwo"), w4, d))


def _gen_hops(reach="full", stages=3, laps=False):
    from thin.dsl import ptr

    st = [_Hop(i, reach) for i in range(stages)]
    return mk.build(st, f"hops_{reach}", {f"d{i}": ptr for i in range(stages)}, laps=laps)


@pytest.mark.parametrize("reach", ["full", "group", "mail"])
def test_handoff_emulated(reach):
    """A 3-stage chain hands off through each wait: every workgroup's value, from what it read."""
    import thin

    stages = 3
    kern = mk.check(thin.compile(_gen_hops, reach=reach, stages=stages))
    d = {f"d{i}": np.zeros(mk.WGS * 4, np.uint32) for i in range(stages)}
    err = np.zeros(4, np.uint32)
    mails = stages * mk.WGS if reach == "mail" else 0
    args = {**d, "err": err, "m": 1, "pos": 0, **mk.sizes(stages, mails)}
    names = set(kern.definition.args.names())
    kern.bind(grid=mk.WGS, args={k: v for k, v in args.items() if k in names}).emulate()
    assert err[0] == 0
    w = np.arange(1, mk.WGS + 1, dtype=np.int64)
    got = d[f"d{stages - 1}"].reshape(-1, 4)[:, 0].astype(np.int64)
    d0 = w
    if reach == "group":
        d1 = w + np.roll(d0, -1)
        want = w + np.roll(d1, -1)
    else:  # (full, mail) lane l of wave 0 sums workgroups l, l + 32, l + 64, l + 96
        d1 = w + d0.reshape(4, 32).sum(0)[0]  # (lane 0's sum: the stores come from lane 0)
        want = w + d1.reshape(4, 32).sum(0)[0]
    assert np.array_equal(got, want % 2**32)


class _Copy(mk.Stage):
    """Every workgroup copies src (n f16) to dst: the same bits (All)."""

    name = "copy"

    def __init__(self, n):
        self.n = n
        self.writes = {"a": All()}

    def main(self, b, kern):
        from thin.dsl import O

        v, tid = b.v, kern.tid
        src, dst = kern.load("src", "a")
        with b.lanes(tid < self.n // 8):
            x = v.u32(n=4, name="cx")
            b.emit(O.global_load(x, v.u32(tid * 16, name="co"), src))
            b.wait(x)
            b.emit(O.global_store(v.u32(tid * 16, name="cs"), x, dst))


def _gemv_bp(n, k):
    from examples.gfx1201.gemm import plan, weight

    w = weight.facts("f16", n, k, "f16")
    bp = dict(plan.skinny_plan(w, 1, "f16", plan.Options()).build_params())
    return tuple(sorted((bp | {"sl": 8}).items()))


def _gen_gemv(bp=(), n=0, laps=False, claim=None, k=512):
    from thin.dsl import ptr

    st = [_Copy(k), mk.Gemv("g", bp, "a", "d", n, claim=claim)]
    bufs = {x: ptr for x in ("src", "a", "d")}
    return mk.build(st, "mk_gemv" + ("_claimed" if claim is not None else ""), bufs, laps=laps)


@pytest.mark.parametrize("laps", [False, True])
def test_gemv_stage(laps):
    """A copy then a GEMV (a local wait: the copy is every workgroup's), d = a W^T; with laps,
    every stage's work and wait clocked (lap_report: one row a stage, times >= 0)."""
    import thin
    from examples.gfx1201.gemm.formats import layout

    n, k = 128 * 16, 512
    rng = np.random.default_rng(3)
    a = layout.codes(rng.standard_normal(k), "f16")
    w = layout.codes(rng.standard_normal((n, k)) * 0.1, "f16")
    bp = _gemv_bp(n, k)
    kern = mk.check(thin.compile(_gen_gemv, bp=bp, n=n, laps=laps))
    assert mk.plan([_Copy(k), mk.Gemv("g", bp, "a", "d", n)]) == [("local", [])]
    d, err = np.zeros(n, np.uint16), np.zeros(4, np.uint32)
    args = {"src": a, "a": np.zeros(k, np.uint16), "d": d, "err": err, "m": 1, "pos": 0}
    args |= {"B_g": layout.stripe(w, n), "n_g": n, **mk.sizes(2)}
    st = [_Copy(k), mk.Gemv("g", bp, "a", "d", n)]
    decl = mk.lap_decl(st, laps)
    if laps:
        args |= decl.sizes(mk.WGS)
    bound = kern.bind(grid=mk.WGS, args=args)
    bound.emulate()
    want = layout.values(a, "f16") @ layout.values(w, "f16").T
    got = layout.values(d, "f16")
    assert np.abs(got - want).max() < 1e-2 * np.abs(want).max() and err[0] == 0
    if laps:
        rows, med, mx, _ = mk.lap_report(decl, bound.owned["laps"], st)
        assert [r[0] for r in rows] == ["copy", "g"]
        assert all(x >= 0 for r in rows for x in r[1:]) and 0 < med <= mx


def test_claimed_gemv_stage():
    """A claimed walk (skinny.Body.claims): 2 row groups a workgroup on average, the first its own,
    the rest claimed from a zeroed counter - every row group computed once (d = a W^T), the count
    at the claims made."""
    import thin
    from examples.gfx1201.gemm.formats import layout

    n, k = 2 * 128 * 16, 256
    rng = np.random.default_rng(4)
    a = layout.codes(rng.standard_normal(k), "f16")
    w = layout.codes(rng.standard_normal((n, k)) * 0.1, "f16")
    bp = _gemv_bp(n, k)
    kern = mk.check(thin.compile(_gen_gemv, bp=bp, n=n, claim=0, k=k))
    d, err, claims = np.zeros(n, np.uint16), np.zeros(4, np.uint32), np.zeros(1, np.uint32)
    args = {"src": a, "a": np.zeros(k, np.uint16), "d": d, "err": err, "m": 1, "pos": 0}
    args |= {"B_g": layout.stripe(w, n), "n_g": n, "claims": claims, **mk.sizes(2)}
    kern.bind(grid=mk.WGS, args=args).emulate()
    want = layout.values(a, "f16") @ layout.values(w, "f16").T
    got = layout.values(d, "f16")
    assert np.abs(got - want).max() < 1e-2 * np.abs(want).max() and err[0] == 0
    assert claims[0] == 3 * mk.WGS + n // 16  # (3 a workgroup at setup, 1 a row group's end)


def _gguf_bytes(fields, tensors, align=32):
    """A GGUF v3 file's bytes: fields (key -> (type, value)), tensors (name -> (ggml type, ne0-first
    dims, raw bytes))."""
    import struct

    def string(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    def value(typ, v):
        if typ == 8:
            return string(v)
        if typ == 9:
            inner, items = v
            return struct.pack("<IQ", inner, len(items)) + b"".join(value(inner, x) for x in items)
        return struct.pack({4: "<I", 6: "<f", 10: "<Q"}[typ], v)

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(fields))
    for k, (typ, v) in fields.items():
        out += string(k) + struct.pack("<I", typ) + value(typ, v)
    data, offs = b"", []
    for _, (_, _, raw) in tensors.items():
        data += b"\0" * (-len(data) % align)
        offs.append(len(data))
        data += raw
    for (name, (typ, dims, _)), off in zip(tensors.items(), offs, strict=True):
        out += string(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", typ, off)
    return out + b"\0" * (-len(out) % align) + data


def test_gguf_reader(tmp_path):
    """Fields (scalars, strings, arrays), an F32 tensor's values and a Q8_0 tensor's blocks."""
    from examples.gfx1201.mk.gguf import Gguf, detokenize

    rng = np.random.default_rng(4)
    a = rng.standard_normal((2, 3)).astype(np.float32)  # (ne0 3, ne1 2)
    q = rng.integers(0, 256, (4, 2 * 34)).astype(np.uint8)  # 4 rows of K 64: 2 blocks
    toks = ["Hello", "Ġworld", "!"]
    fields = {
        "general.name": (8, "tiny"),
        "tiny.block_count": (4, 2),
        "tiny.rope.freq_base": (6, 10000.0),
        "tiny.scales": (9, (6, [0.5, 2.0])),
        "tokenizer.ggml.tokens": (9, (8, toks)),
    }
    tensors = {"a": (0, [3, 2], a.tobytes()), "w": (8, [64, 4], q.tobytes())}
    path = tmp_path / "tiny.gguf"
    path.write_bytes(_gguf_bytes(fields, tensors))
    g = Gguf(str(path))
    assert g.field("general.name") == "tiny" and g.field("tiny.block_count") == 2
    assert g.field("tiny.rope.freq_base") == 10000.0
    assert list(g.field("tiny.scales")) == [0.5, 2.0] and g.vocab() == toks
    assert g.info("a") == ("F32", [3, 2]) and g.info("w") == ("q8_0", [64, 4])
    fa, ra = g.raw("a")
    fw, rw = g.raw("w")
    assert fa == "F32" and np.array_equal(ra, a) and fw == "q8_0" and np.array_equal(rw, q)
    assert detokenize(toks, [0, 1, 2]) == "Hello world!"


def _records(fmt, n, k):
    """A random tensor's records (its build facts: gemm.convert.to_records)."""
    from examples.gfx1201.gemm import convert
    from examples.gfx1201.gemm.formats.records import TYPES

    t = TYPES[fmt]
    raw = np.random.default_rng(5).integers(0, 256, (n, k // t.k * t.bytes)).astype(np.uint8)
    if fmt == "mxfp4":
        raw.reshape(n, -1, t.bytes)[..., 0] = 127  # (e8m0 >= 2)
    return convert.to_records(fmt, raw)


@pytest.mark.parametrize(("window", "batch"), [(0, 1), (128, 1), (0, 8)])
def test_gptoss_layer_kernel(window, batch):
    """gpt-oss's layer kernel builds from the file's formats (Q8_0 attention, MXFP4 experts) at its
    real shapes and holds the grid (its VGPRs and LDS let 128 workgroups be resident)."""
    import dataclasses

    from examples.gfx1201.gemm import plan
    from examples.gfx1201.mk import gptoss as g

    ks = {"q": g.H, "k": g.H, "v": g.H, "o": g.HEADS * g.HD, "gu": g.H, "down": g.FF}
    bps = []
    for n in ("q", "k", "v", "o", "gu", "down"):
        w = _records("mxfp4" if n in ("gu", "down") else "q8_0", 16, ks[n])
        rows, m = g.VIRT[n]
        bp = g.planned(dataclasses.replace(w, n=rows), m, plan.Options(g.ROLE[n]))
        bps.append((n, tuple(sorted(bp.items()))))
    kern = mk.compile(g.gen_layer, bps=tuple(bps), window=window, batch=batch)
    assert kern.manifest.vgpr <= mk.vgpr_budget()
    assert kern.asm.count("s_prefetch_inst_pc_rel") > 10
    assert [k for k, _ in mk.plan(g.stages(tuple(bps), window, batch))] == [
        "local", "none", "none", "group", "full", "full", "local", "none", "full"
    ]  # fmt: skip


def test_llama_layer_kernel():
    """Llama's layer kernel builds from Q4_K_M's formats (Q4_K, Q6_K) and holds the grid."""
    import dataclasses

    from examples.gfx1201.gemm import convert, plan
    from examples.gfx1201.gemm.formats.records import TYPES
    from examples.gfx1201.mk import llama

    shapes = {"q": (2048, 2048), "k": (512, 2048), "v": (512, 2048), "o": (2048, 2048)}
    shapes |= {"gu": (2 * llama.FFN, 2048), "down": (2048, llama.FFN)}
    bps = []
    for n, (rows, k) in shapes.items():
        fmt = "q6_k" if n in ("v", "down") else "q4_k"
        t = TYPES[fmt]
        raw = np.random.default_rng(6).integers(0, 256, (16, k // t.k * t.bytes)).astype(np.uint8)
        w = dataclasses.replace(convert.to_kquant(fmt, raw), n=rows)
        epi = plan.Options(llama.EPI[llama.ROLE[n]])
        bp = dict(plan.plan(w, 1, "f16", epi).build_params()) | ({"lb": 1} if n == "gu" else {})
        bps.append((n, tuple(sorted(bp.items()))))
    kern = mk.compile(llama.gen_layer, bps=tuple(bps))
    assert kern.manifest.vgpr <= mk.vgpr_budget()

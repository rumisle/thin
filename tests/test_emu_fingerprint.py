"""The finite-field fingerprint shadow (`launch(field=...)`): field values travel with the data,
arithmetic acts on them, and a wrong dataflow shows."""

import re

import numpy as np
import pytest

from tests.test_emu_codeobject import VADD, VADD_ARGS, build
from thin.emu import fingerprint as ff
from thin.emu.codeobject import CodeObject


def _embed_q(x):
    m, e = np.frexp(x)
    mi, e = int(m * (1 << 53)), int(e) - 53
    return mi * pow(2, e, ff.Q) % ff.Q if e >= 0 else mi * pow((ff.Q + 1) // 2, -e, ff.Q) % ff.Q


def _run(body, field, n=200):
    co = CodeObject.read(build("vadd", body, args=VADD_ARGS, kernarg_size=28))
    k = co.kernel("vadd")
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n).astype(np.float32)
    y = rng.standard_normal(n).astype(np.float32)
    out = np.zeros(n, np.float32)
    run = k.launch(grid=4, block=64, args=[x, y, out, np.int32(n)], field=field(n, rng))
    return x, y, out, run


def _tags(n, rng):
    ax, yx = rng.integers(0, ff.N, n), rng.integers(0, ff.Q, n)
    # y public: untagged, its field value the embedding of its float value
    return {"tags": {0: ff.encode(ax, yx, 4), 1: np.zeros(4 * n, np.int64)}}, yx


def test_an_add_adds_field_values_and_embeds_public_ones():
    held = {}

    def field(n, rng):
        spec, held["yx"] = _tags(n, rng)
        return spec

    x, y, out, run = _run(VADD, field)
    np.testing.assert_array_equal(out, x + y)
    _, v, st = ff.decode(run.field[2], 4)
    assert (st == 0).all()
    want = [(held["yx"][i] + _embed_q(float(y[i]))) % ff.Q for i in range(len(x))]
    assert [int(t) for t in v] == want
    assert run.reports["field"] == {}


def test_a_wrong_operand_shows():
    # x + x instead of x + y: the floats of y and x differ, and so do the field values
    wrong = VADD.replace("v_add_f32_e32 v2, v2, v3", "v_add_f32_e32 v2, v2, v2")
    held = {}

    def field(n, rng):
        spec, held["yx"] = _tags(n, rng)
        return spec

    x, y, _, run = _run(wrong, field)
    _, v, _ = ff.decode(run.field[2], 4)
    want = [(held["yx"][i] + _embed_q(float(y[i]))) % ff.Q for i in range(len(x))]
    assert all(int(v[i]) != want[i] for i in range(len(x)))


def test_field_off_changes_nothing():
    x, y, out, run = _run(VADD, lambda n, rng: None)
    np.testing.assert_array_equal(out, x + y)
    assert "field" not in run.reports and run.field == {}


def test_encode_decode_round_trip():
    a = np.array([0, 1, ff.N - 1, ff.BOT])
    y = np.array([0, 5, ff.Q - 1, 7])
    for w in (1, 2, 4):
        a2, y2, st = ff.decode(ff.encode(a, y, w), w)
        assert (a2 == a).all() and (y2 == y).all() and (st == 0).all()
    # a bf16 widened into an f32's high half reads as the bf16's value
    wide = np.zeros((len(a), 4), np.int64)
    wide[:, 2:] = ff.encode(a, y, 2).reshape(-1, 2)
    _, y3, st = ff.decode(wide.reshape(-1), 4, np.zeros(4 * len(a), np.uint8))
    assert (st == 0).all() and (y3 == y).all()


def test_an_atomic_add_adds_field_values():
    # out[i] (preloaded with y[i]'s field value) += x[i] by a global float atomic: the stored
    # field value is the sum's (the machine's atomic hook)
    body = VADD.replace(
        "\tglobal_load_b32 v3, v1, s[6:7]\n\ts_wait_loadcnt 0x0\n\tv_add_f32_e32 v2, v2, v3\n"
        "\tglobal_store_b32 v1, v2, s[8:9]",
        "\ts_wait_loadcnt 0x0\n\tglobal_atomic_add_f32 v1, v2, s[8:9]\n\ts_wait_storecnt 0x0",
    )
    n = 200
    co = CodeObject.read(build("vadd", body, args=VADD_ARGS, kernarg_size=28))
    k = co.kernel("vadd")
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n).astype(np.float32)
    y = rng.standard_normal(n).astype(np.float32)
    out = y.copy()
    ax, yx = rng.integers(0, ff.N, n), rng.integers(0, ff.Q, n)
    ay, yy = rng.integers(0, ff.N, n), rng.integers(0, ff.Q, n)
    tags = {0: ff.encode(ax, yx, 4), 1: np.zeros(4 * n, np.int64), 2: ff.encode(ay, yy, 4)}
    run = k.launch(grid=4, block=64, args=[x, y, out, np.int32(n)], field={"tags": tags})
    np.testing.assert_array_equal(out, y + x)
    a, v, st = ff.decode(run.field[2], 4)
    assert (st == 0).all()
    assert ((v - (yx + yy)) % ff.Q == 0).all() and ((a - (ax + ay)) % ff.N == 0).all()


def test_field_options_are_checked():
    co = CodeObject.read(build("vadd", VADD, args=VADD_ARGS, kernarg_size=28))
    k = co.kernel("vadd")
    x = np.zeros(64, np.float32)
    args = [x, x.copy(), x.copy(), np.int32(64)]
    for bad in ({"mode": "exact"}, {"modes": "errors"}, {"tags": {7: np.zeros(256, np.int64)}}):
        try:
            k.launch(grid=1, block=64, args=args, field=bad)
        except TypeError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_only_runs_the_named_workgroups():
    # workgroups 1 and 3 of 4: the other elements keep their unwritten marker tags
    n = 256
    co = CodeObject.read(build("vadd", VADD, args=VADD_ARGS, kernarg_size=28))
    k = co.kernel("vadd")
    rng = np.random.default_rng(1)
    ax, yx, tx = ff.random(n, rng)
    x = rng.standard_normal(n).astype(np.float32)
    y = np.zeros(n, np.float32)
    out = np.full(n, 7.0, np.float32)
    run = k.launch(
        grid=4,
        block=64,
        args=[x, y, out, np.int32(n)],
        field={"tags": {0: tx, 1: np.zeros(4 * n, np.int64)}},
        only=[(1, 0, 0), (3, 0, 0)],
    )
    ran = np.zeros(n, bool)
    ran[64:128] = ran[192:256] = True
    np.testing.assert_array_equal(out[ran], x[ran])
    assert (out[~ran] == 7.0).all()
    a, v, st = ff.decode(run.field[2], 4)
    assert (st[ran] == 0).all() and (v[ran] == yx[ran]).all() and (a[ran] == ax[ran]).all()


WMMA = """\
\ts_load_b128 s[4:7], s[0:1], 0x0
\ts_wait_kmcnt 0x0
\tv_lshlrev_b32_e32 v1, 4, v0
\tglobal_load_b128 v[2:5], v1, s[4:5]
\tv_mov_b32_e32 v6, 0x3c003c00
\tv_mov_b32_e32 v7, 0x3c003c00
\tv_mov_b32_e32 v8, 0x3c003c00
\tv_mov_b32_e32 v9, 0x3c003c00
\ts_wait_loadcnt 0x0
\tv_wmma_f32_16x16x16_f16 v[10:17], v[2:5], v[6:9], 0
\tv_lshlrev_b32_e32 v1, 5, v0
\tglobal_store_b128 v1, v[10:13], s[6:7]
\tglobal_store_b128 v1, v[14:17], s[6:7] offset:16
\ts_endpgm"""


def test_a_matrix_unit_sums_field_values():
    # D = A·ones (gfx1201 WMMA layout): row i of A is lane i's eight elements (k 0-7) and lane
    # i + 16's (k 8-15); D[i][j] is in lane j + 16·(i // 8), dword i % 8. Every output's field
    # value is its own row's sum.
    co = CodeObject.read(
        build(
            "wmma", WMMA, args=((0, 8, "global_buffer"), (8, 8, "global_buffer")), kernarg_size=16
        )
    )
    k = co.kernel("wmma")
    rng = np.random.default_rng(3)
    a = rng.standard_normal(256).astype(np.float16)
    ax, yx, ta = ff.random(256, rng, width=2)
    out = np.zeros(256, np.float32)
    run = k.launch(grid=1, block=32, args=[a, out], field={"tags": {0: ta}})
    fa, fy, st = ff.decode(run.field[1], 4)
    assert (st == 0).all()
    lane = np.arange(256) // 8
    row = np.arange(256) % 8 + 8 * (lane // 16)

    def rowsum(v, m=None):
        per_lane = v.reshape(32, 8).sum(1)
        s = per_lane[:16] + per_lane[16:]
        return s if m is None else s % m

    np.testing.assert_array_equal(fa, rowsum(ax, ff.N)[row])
    np.testing.assert_array_equal(fy, rowsum(yx, ff.Q)[row])


# ---- review regressions: each a counterexample the shadow once got wrong

# x = in0, y = in1, z = in2 (one f32 per lane, lane = v0) → out = v5
EW = """\
\ts_load_b256 s[4:11], s[0:1], 0x0
\ts_wait_kmcnt 0x0
\tv_lshlrev_b32_e32 v1, 2, v0
\tglobal_load_b32 v2, v1, s[4:5]
\tglobal_load_b32 v3, v1, s[6:7]
\tglobal_load_b32 v4, v1, s[8:9]
\ts_wait_loadcnt 0x0
{body}
\tglobal_store_b32 v1, v5, s[10:11]
\ts_endpgm"""
EW_ARGS = tuple((8 * i, 8, "global_buffer") for i in range(4))
LANES = 32


def _ew(body, xs, mode="fingerprint", tags=None, out=None, store=True, lds=0):
    """Runs ``body`` over one wave32: inputs x, y, z (f32 arrays or None: zeros), public unless
    ``tags`` says otherwise; the output array and the run."""
    src = EW.format(body=body)
    if not store:
        src = src.replace("\tglobal_store_b32 v1, v5, s[10:11]\n", "")
    co = CodeObject.read(
        build("ew", src, args=EW_ARGS, kernarg_size=32, group_segment_fixed_size=lds)
    )
    k = co.kernel("ew")
    arrs = [
        np.zeros(LANES, np.float32) if x is None else np.asarray(x).astype(np.float32) for x in xs
    ]
    arrs += [np.zeros(LANES, np.float32)] * (3 - len(arrs))
    arrs = [a.copy() for a in arrs]
    out = np.zeros(LANES, np.float32) if out is None else out
    # the output starts public (untagged), not with the allocation's memory tags
    t = {i: np.zeros(4 * LANES, np.int64) for i in range(4)}
    t.update(tags or {})
    run = k.launch(grid=1, block=LANES, args=[*arrs, out], field={"mode": mode, "tags": t})
    return out, run


def _full(x):
    return np.full(LANES, x, np.float32)


def test_same_address_atomic_adds_accumulate_and_return_tags():
    # every lane adds into word 0: the field value is the sum of all 32, the returned old values
    # the partial sums in lane order
    body = """\
\tv_mov_b32_e32 v6, 0
\tglobal_atomic_add_f32 v7, v6, v2, s[10:11] th:TH_ATOMIC_RETURN
\ts_wait_loadcnt 0x0
\tglobal_store_b32 v1, v7, s[8:9]"""
    co = CodeObject.read(
        build(
            "ew",
            EW.format(body=body).replace("\tglobal_store_b32 v1, v5, s[10:11]\n", ""),
            args=EW_ARGS,
            kernarg_size=32,
        )
    )
    k = co.kernel("ew")
    ones = np.ones(LANES, np.float32)
    ret = np.zeros(LANES, np.float32)
    out = np.zeros(LANES, np.float32)
    a = np.ones(LANES, np.int64)
    run = k.launch(
        grid=1,
        block=LANES,
        args=[ones, np.zeros(LANES, np.float32), ret, out],
        field={"tags": {0: ff.encode(a, a, 4), 3: np.zeros(4 * LANES, np.int64)}},
    )
    assert out[0] == 32
    fa, fy, st = ff.decode(run.field[3][:4], 4)
    assert st[0] == 0 and fa[0] == 32 and fy[0] == 32
    ra, _ry, rst = ff.decode(run.field[2], 4)
    assert rst[0] == 1  # the initial zero, public
    assert (rst[1:] == 0).all()
    np.testing.assert_array_equal(np.sort(ra[1:]), np.arange(1, LANES))
    np.testing.assert_array_equal(np.sort(ret[1:]), np.arange(1, LANES))


def test_dot2_sign_modifiers_reach_the_fingerprint():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(2 * LANES).astype(np.float16).view(np.float32)
    y = rng.standard_normal(2 * LANES).astype(np.float16).view(np.float32)
    _, _, tx = ff.random(2 * LANES, rng, width=2)
    _, _, ty = ff.random(2 * LANES, rng, width=2)
    got = []
    for mods in ("", " neg_lo:[1,0]", " neg_hi:[0,1]"):
        out, run = _ew(
            f"\tv_dot2_f32_f16 v5, v2, v3, v4{mods}",
            [x, y],
            mode="fingerprint",
            tags={0: tx, 1: ty},
        )
        _a, yv, st = ff.decode(run.field[3], 4)
        assert (st == 0).all()
        got.append((out.copy(), yv))
    assert not np.array_equal(got[0][1], got[1][1]) and not np.array_equal(got[0][1], got[2][1])
    assert not np.array_equal(got[1][1], got[2][1])


F64K = """\
\ts_load_b256 s[4:11], s[0:1], 0x0
\ts_wait_kmcnt 0x0
\tv_lshlrev_b32_e32 v1, 3, v0
\tglobal_load_b64 v[2:3], v1, s[4:5]
\tglobal_load_b64 v[4:5], v1, s[6:7]
\ts_wait_loadcnt 0x0
\tv_mul_f64 v[6:7], v[2:3], v[4:5]
\tglobal_store_b64 v1, v[6:7], s[10:11]
\ts_endpgm"""


def test_f64_elements_round_trip():
    a = np.arange(5, dtype=np.int64)
    fa, fy, st = ff.decode(ff.encode(a, a + 7, 8), 8)
    assert (st == 0).all() and (fa == a).all() and (fy == a + 7).all()
    # an f64 multiply's result: eight tags, positions 0-7 over both dwords
    co = CodeObject.read(build("f64", F64K, args=EW_ARGS, kernarg_size=32))
    k = co.kernel("f64")
    rng = np.random.default_rng(8)
    x = rng.standard_normal(LANES)
    ax, yx = rng.integers(0, ff.N, LANES), rng.integers(0, ff.Q, LANES)
    out = np.zeros(LANES)
    run = k.launch(
        grid=1,
        block=LANES,
        args=[x, np.full(LANES, 2.0), np.zeros(LANES), out],
        field={"tags": {0: ff.encode(ax, yx, 8), 1: np.zeros(8 * LANES, np.int64)}},
    )
    fa, fy, fst = ff.decode(run.field[3], 8)
    assert (fst == 0).all() and (fa == 2 * ax % ff.N).all() and (fy == 2 * yx % ff.Q).all()


F64C = """\
\ts_load_b256 s[4:11], s[0:1], 0x0
\ts_wait_kmcnt 0x0
\tv_lshlrev_b32_e32 v1, 3, v0
\tglobal_load_b64 v[2:3], v1, s[4:5]
\tglobal_load_b64 v[4:5], v1, s[6:7]
\ts_wait_loadcnt 0x0
\tv_mul_f64 v[6:7], v[2:3], v[4:5]
\tv_cvt_f32_f64_e32 v8, v[6:7]
\tv_lshlrev_b32_e32 v1, 2, v0
\tglobal_store_b32 v1, v8, s[10:11]
\ts_endpgm"""


def test_loaded_f64_data_is_never_taken_for_a_constant():
    # 1 and nextafter(f32(1)) loaded as f64, times a tagged x: different field values
    co = CodeObject.read(build("f64c", F64C, args=EW_ARGS, kernarg_size=32))
    k = co.kernel("f64c")
    rng = np.random.default_rng(9)
    ax, yx = rng.integers(0, ff.N, LANES), rng.integers(0, ff.Q, LANES)
    ys = []
    for c in (1.0, float(np.nextafter(np.float32(1), np.float32(2)))):
        out = np.zeros(LANES, np.float32)
        run = k.launch(
            grid=1,
            block=LANES,
            args=[np.ones(LANES), np.full(LANES, c), np.zeros(LANES), out],
            field={
                "tags": {
                    0: ff.encode(ax, yx, 8),
                    1: np.zeros(8 * LANES, np.int64),
                    3: np.zeros(4 * LANES, np.int64),
                }
            },
        )
        ys.append(ff.decode(run.field[3], 4)[1])
    assert not np.array_equal(ys[0], ys[1])


def test_loaded_data_is_never_taken_for_a_constant():
    # x + 1 and x + nextafter(1): different outputs, different field values
    rng = np.random.default_rng(2)
    x = rng.standard_normal(LANES).astype(np.float32)
    _ax, _yx, tx = ff.random(LANES, rng)
    ys = []
    for one in (np.float32(1), np.nextafter(np.float32(1), np.float32(2))):
        _, run = _ew("\tv_add_f32_e32 v5, v2, v3", [x, _full(one)], "fingerprint", {0: tx})
        ys.append(ff.decode(run.field[3], 4)[1])
    assert not np.array_equal(ys[0], ys[1])
    # a literal log2(e) is the named constant; the same bits loaded are their exact value
    l2e = np.full(LANES, 0x3FB8AA3B, np.uint32).view(np.float32)
    _, r1 = _ew("\tv_mul_f32_e32 v5, 0x3fb8aa3b, v2", [x], "fingerprint", {0: tx})
    _, r2 = _ew("\tv_mul_f32_e32 v5, v3, v2", [x, l2e], "fingerprint", {0: tx})
    assert not np.array_equal(ff.decode(r1.field[3], 4)[1], ff.decode(r2.field[3], 4)[1])


def test_bf8_conversions_use_bf8():
    # 2.265625 as bf8 (E5M2) is 2.5 (code 0x41)
    body = """\
\ts_load_dwordx8 s[4:11], s[0:1], 0x0
\ts_waitcnt lgkmcnt(0)
\tv_lshlrev_b32_e32 v1, 2, v0
\tglobal_load_dword v2, v1, s[4:5]
\tglobal_load_dword v3, v1, s[6:7]
\tglobal_load_dword v4, v1, s[8:9]
\ts_waitcnt vmcnt(0)
\tv_mov_b32_e32 v5, 0
\tv_cvt_scalef32_pk_bf8_f32 v5, v2, v3, v4
\tglobal_store_dword v1, v5, s[10:11]
\ts_endpgm"""
    co = CodeObject.read(
        build("bf8", body, args=EW_ARGS, kernarg_size=32, target="gfx950", next_free_vgpr=16)
    )
    k = co.kernel("bf8")
    n = 64
    x = np.full(n, 2.265625, np.float32)
    ax, yx, tx = ff.random(n, np.random.default_rng(10))
    out = np.zeros(n, np.float32)
    run = k.launch(
        grid=1,
        block=n,
        args=[x, x.copy(), np.ones(n, np.float32), out],
        field={"tags": {0: tx, 1: tx.copy(), 2: np.zeros(4 * n, np.int64)}},
    )
    b = out.view(np.uint8).reshape(n, 4)
    assert (b[:, 0] == 0x41).all()
    # a conversion is the identity on field values (times the scale's 2^0)
    fa, fy, st = ff.decode(run.field[3].reshape(n, 4)[:, :1].reshape(-1), 1)
    assert (st == 0).all() and (fa == ax).all() and (fy == yx).all()


def test_field_configs_and_options_are_checked_before_allocation():
    co = CodeObject.read(build("vadd", VADD, args=VADD_ARGS, kernarg_size=28))
    k = co.kernel("vadd")
    x = np.zeros(64, np.float32)
    args = [x, x.copy(), x.copy(), np.int32(64)]
    before = co.memory._native.count()
    bad = [
        {"config": ff.CONFIG[:3]},
        {"config": (*ff.CONFIG, 1)},
        {"config": (0, 0, 0, 0)},
        {"config": (7, 3, 2, 1)},  # 2 has order 3 mod 7: fine; q = 7 = 2·3 + 1
        {"mode": "errors"},
        {"config": (5, 2, 4, 1)},  # n = 2: 2 is not invertible mod n
    ]
    for spec in bad[:3] + bad[4:]:
        with pytest.raises(TypeError):
            k.launch(grid=1, block=64, args=args, field=spec)
    for only in ([(1, 0, 0)], [(0, 0)], [(0.0, 0, 0)]):
        with pytest.raises(TypeError):
            k.launch(grid=1, block=64, args=args, field=True, only=only)
    assert co.memory._native.count() == before
    k.launch(grid=1, block=64, args=args, field=bad[3])
    # a caller's buffer keeps its tags when an option is refused
    buf = co.memory.alloc("x", 256)
    held = buf.tags_span(0, 256).copy()
    with pytest.raises(ValueError):
        k.launch(
            grid=1,
            block=64,
            args=[(buf, 0), x, x.copy(), np.int32(64)],
            field={"tags": {0: np.full(256, 5, np.int64)}},
            resident="bad",
        )
    np.testing.assert_array_equal(buf.tags_span(0, 256), held)


def test_run_field_covers_buffer_arguments():
    co = CodeObject.read(build("vadd", VADD, args=VADD_ARGS, kernarg_size=28))
    k = co.kernel("vadd")
    rng = np.random.default_rng(4)
    n = 64
    _, yx, tx = ff.random(n, rng)
    out = co.memory.alloc("out", 4 * n + 16)
    x = rng.standard_normal(n).astype(np.float32)
    run = k.launch(
        grid=1,
        block=n,
        args=[x, np.zeros(n, np.float32), (out, 16), np.int32(n)],
        field={"tags": {0: tx, 1: np.zeros(4 * n, np.int64)}},
    )
    t = run.field[2]
    assert len(t) == 4 * n
    assert (ff.decode(t, 4)[1] == yx).all()
    assert (ff.decode(t[:8], 4)[1] == yx[:2]).all() and t[3] == np.asarray(t)[3]


def test_packed_atomic_adds_add_field_values():
    # every lane adds its two bf16 halves into word 0: each half's field value is the sum
    body = """\
\tv_mov_b32_e32 v6, 0
\ts_mov_b32 s12, s10
\ts_and_b32 s13, s11, 0xffff
\ts_mov_b32 s14, 0x100
\ts_mov_b32 s15, 0
\tbuffer_atomic_pk_add_bf16 v2, v6, s[12:15], null offen"""
    rng = np.random.default_rng(11)
    x = rng.standard_normal(2 * LANES).astype(np.float32)
    halves = (x.view(np.uint32) >> 16).astype(np.uint16).view(np.float32)
    ax, yx, tx = ff.random(2 * LANES, rng, width=2)
    a0, y0, t0 = ff.random(2 * LANES, rng, width=2)
    out = np.zeros(LANES, np.float32)
    _, run = _ew(body, [halves], tags={0: tx, 3: t0}, out=out, store=False)
    fa, fy, st = ff.decode(run.field[3][:4], 2)
    assert (st == 0).all()
    for h in range(2):
        assert fa[h] == (a0[h] + ax[h::2].sum()) % ff.N
        assert fy[h] == (y0[h] + yx[h::2].sum()) % ff.Q


def test_an_sdwa_selection_follows_the_mask():
    # equal values, different field values: the mask, not the value, picks the operand
    body = """\
\ts_load_dwordx8 s[4:11], s[0:1], 0x0
\ts_waitcnt lgkmcnt(0)
\tv_lshlrev_b32_e32 v1, 2, v0
\tglobal_load_dword v2, v1, s[4:5]
\tglobal_load_dword v3, v1, s[6:7]
\ts_waitcnt vmcnt(0)
\tv_cmp_gt_u32_e32 vcc, 32, v0
\tv_cndmask_b32_sdwa v5, v2, v3, vcc dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD\
\tsrc1_sel:DWORD
\tglobal_store_dword v1, v5, s[10:11]
\ts_endpgm"""
    co = CodeObject.read(
        build("sel", body, args=EW_ARGS, kernarg_size=32, target="gfx950", next_free_vgpr=16)
    )
    k = co.kernel("sel")
    n = 64
    rng = np.random.default_rng(12)
    x = rng.standard_normal(n).astype(np.float32)
    _, y0, t0 = ff.random(n, rng)
    _, y1, t1 = ff.random(n, rng)
    out = np.zeros(n, np.float32)
    run = k.launch(
        grid=1,
        block=n,
        args=[x, x.copy(), np.zeros(n, np.float32), out],
        field={"tags": {0: t0, 1: t1, 3: np.zeros(4 * n, np.int64)}},
    )
    _, fy, st = ff.decode(run.field[3], 4)
    assert (st == 0).all()
    np.testing.assert_array_equal(fy[:32], y1[:32])
    np.testing.assert_array_equal(fy[32:], y0[32:])


def test_a_compare_keeps_its_scalar_sources_fingerprint():
    # s12 is read by the compare, not written: v5 still carries lane 0's value
    body = """\
\tv_readfirstlane_b32 s12, v2
\tv_cmp_gt_f32_e32 vcc_lo, s12, v3
\tv_add_co_u32 v6, s13, s12, v3
\tv_mov_b32_e32 v5, s12"""
    rng = np.random.default_rng(13)
    x = rng.standard_normal(LANES).astype(np.float32)
    _, yx, tx = ff.random(LANES, rng)
    _, run = _ew(body, [x], tags={0: tx})
    _, fy, st = ff.decode(run.field[3], 4)
    assert (st == 0).all()
    assert (fy == yx[0]).all()


def test_a_failed_lds_compare_and_swap_keeps_the_old_values_fingerprint():
    # LDS holds 1 (x's field values); 1 with other field values replaces it where the
    # comparator matches (lanes below 16): equal bytes either way, the tags tell
    body = """\
\tds_store_b32 v1, v2
\ts_wait_dscnt 0x0
\tds_cmpstore_rtn_b32 v6, v1, v3, v4
\ts_wait_dscnt 0x0
\tds_load_b32 v5, v1
\ts_wait_dscnt 0x0"""
    rng = np.random.default_rng(14)
    _, yx, tx = ff.random(LANES, rng)
    _, yr, tr = ff.random(LANES, rng)
    cmp = np.where(np.arange(LANES) < 16, 1.0, 0.0)
    out, run = _ew(body, [_full(1), _full(1), cmp], tags={0: tx, 1: tr}, lds=4 * LANES)
    np.testing.assert_array_equal(out, _full(1))
    _, fy, st = ff.decode(run.field[3], 4)
    assert (st == 0).all()
    np.testing.assert_array_equal(fy[:16], yr[:16])
    np.testing.assert_array_equal(fy[16:], yx[16:])
    assert run.reports["field"] == {}


def test_a_named_constant_with_no_field_value_is_its_exact_value():
    # 1/7 has no value modulo 7: the rounded literal is its exact value, counted
    rng = np.random.default_rng(15)
    x = rng.standard_normal(LANES).astype(np.float32)
    cfg = (7, 3, 2, 1)
    tx = ff.encode(rng.integers(0, 3, LANES), rng.integers(1, 7, LANES), 4)
    co = CodeObject.read(
        build(
            "ew",
            EW.format(body="\tv_mul_f32_e32 v5, 0x3e124925, v2"),
            args=EW_ARGS,
            kernarg_size=32,
        )
    )
    out = np.zeros(LANES, np.float32)
    z = np.zeros(LANES, np.float32)
    run = co.kernel("ew").launch(
        grid=1,
        block=LANES,
        args=[x, z, z.copy(), out],
        field={"config": cfg, "tags": {0: tx, 3: np.zeros(4 * LANES, np.int64)}},
    )
    _, fy, _ = ff.decode(run.field[3], 4)
    _, xy, _ = ff.decode(tx, 4)
    assert (fy != 0).any()
    assert all(
        int(f) == int(v) * _embed_mod(float(np.float32(1 / 7)), 7) % 7
        for f, v in zip(fy, xy, strict=True)
    )
    assert any("no field value" in k for k in run.reports["field"])


def _embed_mod(x, q):
    m, e = np.frexp(x)
    mi, e = int(m * (1 << 53)), int(e) - 53
    return mi * pow(2, e, q) % q if e >= 0 else mi * pow((q + 1) // 2, -e, q) % q


def _lint(body):
    rng = np.random.default_rng(16)
    xs = [rng.standard_normal(LANES).astype(np.float32) for _ in range(2)]
    _, run = _ew(body, xs, mode="precision")
    # (the source lines dropped from the instruction texts)
    lint = {
        re.sub(r" \(line \d+\)", "", k): v
        for k, v in run.reports["field"].items()
        if k.startswith("precision")
    }
    return lint, ff.decode_precision(run.field[3], 4)


ADD = "\tv_add_f32_e32 v4, v2, v3\n"


@pytest.mark.parametrize(
    ("narrow", "at"),
    [
        ("\tv_cvt_f16_f32_e32 v6, v4\n\tv_cvt_f32_f16_e32 v6, v6\n", "v_cvt_f16_f32_e32 v6, v4"),
        (
            "\tv_bfe_u32 v6, v4, 16, 1\n\tv_add3_u32 v6, v4, v6, 0x7fff\n"
            "\tv_and_b32_e32 v6, 0xffff0000, v6\n",
            "v_add3_u32 v6, v4, v6, 0x7fff",
        ),
        (
            "\tv_lshrrev_b32_e32 v6, 16, v4\n\tv_lshlrev_b32_e32 v6, 16, v6\n",
            "v_lshrrev_b32_e32 v6, 16, v4",
        ),
        ("\tv_and_b32_e32 v6, 0xffff0000, v4\n", "v_and_b32_e32 v6, 0xffff0000, v4"),
    ],
)
def test_the_lint_locates_a_narrowing_that_re_enters_arithmetic(narrow, at):
    lint, pr = _lint(ADD + narrow + "\tv_add_f32_e32 v5, v6, v2")
    key = f"precision: narrowed at `{at}` re-enters arithmetic at `v_add_f32_e32 v5, v6, v2`"
    assert lint == {key: LANES}
    assert pr["influenced"].all() and not pr["narrowed"].any()


def test_the_lint_lets_a_narrowed_output_and_f32_arithmetic_pass():
    lint, pr = _lint(ADD + "\tv_mul_f32_e32 v4, 0x3fb8aa3b, v4\n\tv_cvt_f16_f32_e32 v5, v4")
    assert lint == {}
    assert pr["narrowed"].all() and not pr["influenced"].any()
    # an abs by the sign-bit mask keeps an f32 whole
    lint, pr = _lint(ADD + "\tv_and_b32_e32 v4, 0x7fffffff, v4\n\tv_mul_f32_e32 v5, v4, v2")
    assert lint == {}
    assert not (pr["narrowed"] | pr["influenced"]).any()


def test_the_lint_reports_a_constant_off_its_nearest_f32():
    lint, _ = _lint("\ts_mov_b32 s20, 0x3fb8aa3c\n\tv_mul_f32_e32 v5, s20, v2")
    assert lint == {
        "precision: constant 0x3fb8aa3c at `v_mul_f32_e32 v5, s20, v2` (loaded by "
        "`s_mov_b32 s20, 0x3fb8aa3c`) looks like (1/1)·log2 e but is not its nearest f32 "
        "(0x3fb8aa3b)": 1
    }


def test_the_lint_reports_16_bit_arithmetic():
    lint, pr = _lint(
        "\tv_cvt_f16_f32_e32 v6, v2\n\tv_add_f16_e32 v6, v6, v6\n\tv_cvt_f32_f16_e32 v5, v6"
    )
    assert lint == {
        "precision: narrowed at `v_cvt_f16_f32_e32 v6, v2` re-enters arithmetic at "
        "`v_add_f16_e32 v6, v6, v6`": LANES,
        "precision: 16-bit arithmetic at `v_add_f16_e32 v6, v6, v6`": LANES,
    }
    assert pr["influenced"].all()


NARROW = ADD + "\tv_cvt_f16_f32_e32 v6, v4\n\tv_cvt_f32_f16_e32 v6, v6\n"
AT_CVT = "narrowed at `v_cvt_f16_f32_e32 v6, v4`"


def test_a_mixed_fma_sanctions_only_its_f16_sources():
    # read as an f32 (no op_sel_hi): arithmetic on a narrowed value
    lint, pr = _lint(NARROW + "\tv_fma_mix_f32 v5, v6, v2, v3")
    assert lint == {
        f"precision: {AT_CVT} re-enters arithmetic at `v_fma_mix_f32 v5, v6, v2, v3`": 32
    }
    assert pr["influenced"].all() and not pr["sanctioned"].any()
    # read as an f16 product source: the instruction's own input format
    body = ADD + "\tv_cvt_f16_f32_e32 v6, v4\n\tv_fma_mix_f32 v5, v6, v2, v3 op_sel_hi:[1,0,0]"
    lint, pr = _lint(body)
    assert list(lint) == [
        "precision (sanctioned): narrowed at `v_cvt_f16_f32_e32 v6, v4` read as an input format "
        "by `v_fma_mix_f32 v5, v6, v2, v3 op_sel_hi:[1,0,0]`"
    ]
    assert pr["sanctioned"].all() and not pr["influenced"].any()


def test_a_half_read_sees_only_its_own_half():
    # the narrowed half moved to the high half; the low half (zero) is converted and added
    body = (
        ADD + "\tv_cvt_f16_f32_e32 v6, v4\n\tv_lshlrev_b32_e32 v6, 16, v6\n"
        "\tv_cvt_f32_f16_e32 v7, v6\n\tv_add_f32_e32 v5, v7, v2"
    )
    lint, pr = _lint(body)
    assert lint == {}
    assert not (pr["influenced"] | pr["narrowed"]).any()


def test_a_masked_dpp_tags_only_the_lanes_it_writes():
    body = NARROW + (
        "\tv_mov_b32_e32 v5, 0\n"
        "\tv_add_f32_dpp v5, v6, v2 quad_perm:[0,1,2,3] row_mask:0x1 bank_mask:0xf"
    )
    lint, pr = _lint(body)
    assert list(lint.values()) == [16]
    np.testing.assert_array_equal(pr["influenced"], np.arange(LANES) < 16)


def test_matrix_inputs_are_sanctioned_and_the_accumulator_is_not():
    regs = "".join(f"\tv_mov_b32_e32 v{r}, v6\n" for r in (7, 8, 9))
    ones = "".join(f"\tv_mov_b32_e32 v{r}, 0x3c003c00\n" for r in (10, 11, 12, 13))
    a = ADD + "\tv_cvt_pk_rtz_f16_f32 v6, v4, v4\n" + regs + ones
    lint, pr = _lint(
        a + "\tv_wmma_f32_16x16x16_f16 v[14:21], v[6:9], v[10:13], 0\n\tv_mov_b32_e32 v5, v14"
    )
    assert all(k.startswith("precision (sanctioned)") for k in lint) and lint
    assert pr["sanctioned"].all() and not pr["influenced"].any()
    c = "".join(f"\tv_mov_b32_e32 v{r}, v22\n" for r in range(14, 22))
    body = (
        a
        + "\tv_cvt_f16_f32_e32 v22, v4\n\tv_cvt_f32_f16_e32 v22, v22\n"
        + c
        + "\tv_wmma_f32_16x16x16_f16 v[14:21], v[6:9], v[10:13], v[14:21]\n\tv_mov_b32_e32 v5, v14"
    )
    lint, pr = _lint(body)
    assert any(k.startswith("precision: narrowed at `v_cvt_f16_f32_e32 v22, v4`") for k in lint)
    assert pr["influenced"].all()


def test_dot2_products_are_sanctioned_and_its_addend_is_not():
    lint, pr = _lint(ADD + "\tv_cvt_pk_rtz_f16_f32 v6, v4, v4\n\tv_dot2_f32_f16 v5, v6, v6, v2")
    assert all(k.startswith("precision (sanctioned)") for k in lint) and lint
    assert not pr["influenced"].any()
    lint, pr = _lint(NARROW + "\tv_dot2_f32_f16 v5, v2, v3, v6")
    assert lint == {
        f"precision: {AT_CVT} re-enters arithmetic at `v_dot2_f32_f16 v5, v2, v3, v6`": 32
    }
    assert pr["influenced"].all()


def test_a_partial_write_keeps_the_other_bytes_tags():
    # the high half written (16-bit arithmetic, an fp8 pair): the low half keeps the f32's tags
    for op in ("\tv_fma_mixhi_f16 v5, v2, v3, v2", "\tv_cvt_pk_fp8_f32 v5, v2, v3 op_sel:[0,0,1]"):
        rng = np.random.default_rng(17)
        xs = [rng.standard_normal(LANES).astype(np.float32) for _ in range(2)]
        _, run = _ew(ADD + "\tv_mov_b32_e32 v5, v4\n" + op, xs, mode="precision")
        t = np.asarray(run.field[3]).reshape(-1, 4)
        pr = ff.decode_precision(t[:, 2:], 2)
        assert pr["narrowed"].all()
        low = ff.decode_precision(t[:, :2], 2)
        assert low["truncated"].all() and not low["narrowed"].any()


def test_atomic_adds_of_narrowed_values_are_accumulator_findings():
    rng = np.random.default_rng(18)
    xs = [rng.standard_normal(LANES).astype(np.float32) for _ in range(2)]
    out = np.zeros(LANES, np.float32)
    _, run = _ew(
        NARROW + "\tglobal_atomic_add_f32 v1, v6, s[10:11]",
        xs,
        mode="precision",
        out=out,
        store=False,
    )
    keys = [k for k in run.reports["field"] if k.startswith("precision")]
    assert (
        len(keys) == 1 and "re-enters an accumulator" in keys[0] and "(the added value)" in keys[0]
    )
    assert ff.decode_precision(run.field[3], 4)["influenced"].all()
    _, run = _ew(
        ADD + "\ts_mov_b32 s12, s10\n\ts_and_b32 s13, s11, 0xffff\n\ts_mov_b32 s14, 0x100\n"
        "\ts_mov_b32 s15, 0\n\tbuffer_atomic_pk_add_bf16 v4, v1, s[12:15], null offen",
        xs,
        mode="precision",
        out=np.zeros(LANES, np.float32),
        store=False,
    )
    assert any("16-bit atomic accumulation" in k for k in run.reports["field"])


def test_bit_patterns_that_are_not_narrowings_or_f32_reads_are_not_findings():
    # an integer exponent that looks like log2 e; an integer add of 0 to an f32's bits
    lint, _ = _lint("\tv_ldexp_f32 v5, v2, 0x3fb8aa3c")
    assert lint == {}
    lint, pr = _lint(ADD + "\tv_add_nc_u32_e32 v6, 0, v4\n\tv_add_f32_e32 v5, v6, v2")
    assert lint == {}
    assert not pr["influenced"].any()


def test_the_modes_refuse_each_others_tags():
    co = CodeObject.read(build("vadd", VADD, args=VADD_ARGS, kernarg_size=28))
    k = co.kernel("vadd")
    n = 64
    rng = np.random.default_rng(19)
    x = rng.standard_normal(n).astype(np.float32)
    _, _, tx = ff.random(n, rng)
    assert not ff.is_precision(tx).any()
    out = co.memory.alloc("out", 4 * n)
    args = [x, x.copy(), (out, 0), np.int32(n)]
    # a fingerprint leaves field values in the live buffer: a precision launch refuses them
    k.launch(grid=1, block=n, args=args, field={"tags": {0: tx}})
    with pytest.raises(Exception, match="fingerprint tags"):
        k.launch(grid=1, block=n, args=args, field={"mode": "precision"})
    # given tags clear it; then a precision run leaves lint tags a fingerprint refuses
    z = {2: np.zeros(4 * n, np.int64)}
    k.launch(grid=1, block=n, args=args, field={"mode": "precision", "tags": z})
    # (vadd's add of loaded data writes A tags)
    assert ff.is_precision(out.tags_span(0, 4 * n)).all()
    with pytest.raises(Exception, match="precision-lint tags"):
        k.launch(grid=1, block=n, args=args, field=True)
    # given tags of the other mode are refused before any is written
    with pytest.raises(TypeError, match="fingerprint tags"):
        k.launch(grid=1, block=n, args=args, field={"mode": "precision", "tags": {0: tx}})
    with pytest.raises(TypeError, match="precision-lint tags"):
        k.launch(grid=1, block=n, args=args, field={"tags": {2: out.tags_span(0, 4 * n)}})
    with pytest.raises(TypeError, match="no config"):
        k.launch(grid=1, block=n, args=args, field={"mode": "precision", "constants": [1.0]})
    # array arguments are fresh: modes alternate freely
    arr = [x, x.copy(), np.zeros(n, np.float32), np.int32(n)]
    for f in ({"tags": {0: tx}}, {"mode": "precision"}, {"tags": {0: tx}}):
        k.launch(grid=1, block=n, args=arr, field=f)
    _ = ff.decode_precision(np.zeros(8, np.int64), 4)
    _ = ff.decode_precision(ff.encode(np.array([1 << 27]), np.array([123]), 4), 4)
    assert not ff.decode_precision(ff.encode(np.array([1 << 27]), np.array([123]), 4), 4)[
        "narrowed"
    ].any()


def test_a_dpp_bit_op_reads_its_routed_lane():
    # lanes of each row take x from the lane 8 below (row_shr:8): or with a zero is x itself
    body = "\tv_mov_b32_e32 v5, 0\n\tv_or_b32_dpp v5, v2, v5 row_shr:8 row_mask:0xf bank_mask:0xf"
    rng = np.random.default_rng(20)
    x = rng.standard_normal(LANES).astype(np.float32)
    _, yx, tx = ff.random(LANES, rng)
    out, run = _ew(body, [x], tags={0: tx})
    _, fy, st = ff.decode(run.field[3], 4)
    lanes = np.arange(LANES) % 16 >= 8
    src = np.arange(LANES) - 8
    assert (st[lanes] == 0).all() and run.reports["field"] == {}
    np.testing.assert_array_equal(fy[lanes], yx[src[lanes]])
    np.testing.assert_array_equal(out[lanes], x[src[lanes]])


def test_an_or_of_two_tagged_values_one_zero_is_the_other():
    body = "\tv_mul_f32_e32 v6, 0, v3\n\tv_or_b32_e32 v5, v2, v6"
    rng = np.random.default_rng(21)
    x = rng.standard_normal(LANES).astype(np.float32)
    _, yx, tx = ff.random(LANES, rng)
    _, _, ty = ff.random(LANES, rng)
    _, run = _ew(body, [x, np.abs(x) + 1], tags={0: tx, 1: ty})
    _, fy, st = ff.decode(run.field[3], 4)
    assert (st == 0).all() and run.reports["field"] == {}
    np.testing.assert_array_equal(fy, yx)


def test_dpp_bit_op_invalid_sources_follow_bound_ctrl_and_masks():
    rng = np.random.default_rng(22)
    x = rng.standard_normal(LANES).astype(np.float32)
    z = rng.standard_normal(LANES).astype(np.float32)
    _, yx, tx = ff.random(LANES, rng)
    _, yz, tz = ff.random(LANES, rng)
    src = np.arange(LANES) - 8
    valid = np.arange(LANES) % 16 >= 8
    for mods, written in (
        ("row_mask:0xf bank_mask:0xf", np.ones(LANES, bool)),
        ("row_mask:0x1 bank_mask:0xf", np.arange(LANES) < 16),
        ("row_mask:0xf bank_mask:0xf bound_ctrl:1", np.ones(LANES, bool)),
    ):
        body = (
            "\tv_mov_b32_e32 v5, v4\n\tv_mov_b32_e32 v6, 0\n"
            f"\tv_or_b32_dpp v5, v2, v6 row_shr:8 {mods}"
        )
        out, run = _ew(body, [x, None, z], tags={0: tx, 2: tz})
        _, fy, st = ff.decode(run.field[3], 4)
        assert run.reports["field"] == {}
        took = written & valid
        np.testing.assert_array_equal(fy[took], yx[src[took]])
        # without bound_ctrl (or not written) the destination keeps z and its fingerprint
        kept = ~written | (~valid & ("bound_ctrl" not in mods))
        np.testing.assert_array_equal(fy[kept], yz[kept])
        np.testing.assert_array_equal(out[kept], z[kept])
        if "bound_ctrl" in mods:
            assert (st[~valid] == 1).all() and (out[~valid] == 0).all()


def test_dpp_fi_reads_inactive_lanes_with_their_tags():
    # lanes 0-7 inactive; fi:1 lets lanes 8-15 read them: or with the sign bit is -|x|
    body = (
        "\tv_mov_b32_e32 v5, 0\n\tv_mov_b32_e32 v6, 0x80000000\n\ts_mov_b32 s20, exec_lo\n"
        "\ts_mov_b32 exec_lo, 0xffffff00\n"
        "\tv_or_b32_dpp v5, v2, v6 row_shr:8 row_mask:0xf bank_mask:0xf fi:1\n"
        "\ts_mov_b32 exec_lo, s20"
    )
    rng = np.random.default_rng(23)
    x = rng.standard_normal(LANES).astype(np.float32)
    _, yx, tx = ff.random(LANES, rng)
    out, run = _ew(body, [x], tags={0: tx})
    _, fy, _ = ff.decode(run.field[3], 4)
    lanes = np.arange(8, 16)
    s = lanes - 8
    want = np.where(x[s] < 0, yx[s], (ff.Q - yx[s]) % ff.Q)
    np.testing.assert_array_equal(out[lanes], -np.abs(x[s]))
    np.testing.assert_array_equal(fy[lanes], want)


def test_an_or_dropping_a_zero_word_with_a_field_value_is_counted():
    rng = np.random.default_rng(24)
    x = rng.standard_normal(LANES).astype(np.float32)
    zero = np.zeros(LANES, np.float32)
    _, _, tx = ff.random(LANES, rng)
    _, _, t0 = ff.random(LANES, rng)
    _, _, t1 = ff.random(LANES, rng)
    for op, xs, tags in (
        ("v_or_b32_e32", [x, zero], {0: tx, 1: t0}),
        ("v_xor_b32_e32", [x, zero], {0: tx, 1: t0}),
        ("v_or_b32_e32", [zero, zero.copy()], {0: t0, 1: t1}),
        ("v_or_b32_e32", [zero.copy(), zero], {1: t0, 0: t1}),
    ):
        _, run = _ew(f"\t{op} v5, v2, v3", xs, tags=tags)
        assert any(
            "a zero word with a nonzero field value dropped" in k for k in run.reports["field"]
        )
    # overlapping nonzero operands: the counted fallback
    _, run = _ew("\tv_or_b32_e32 v5, v2, v3", [x, x + 1], tags={0: tx, 1: t0})
    assert any("two tagged operands" in k for k in run.reports["field"])


# ---- integers: quantisation, int8 matrix units, conversions back

# x (one f32 a lane) → {cvt} → its low byte in all four bytes (v_perm) → A of
# v_mfma_i32_16x16x32_i8 (B every byte b, C every element c, public) → {back} of D's dword 0
I8 = """\
\ts_load_dwordx4 s[4:7], s[0:1], 0x0
\ts_waitcnt lgkmcnt(0)
\tv_lshlrev_b32_e32 v1, 2, v0
\tglobal_load_dword v2, v1, s[4:5]
\ts_waitcnt vmcnt(0)
{cvt}
\tv_perm_b32 v4, v2, v2, 0
\tv_mov_b32_e32 v5, v4
\tv_mov_b32_e32 v6, {b:#x}
\tv_mov_b32_e32 v7, {b:#x}
\tv_mov_b32_e32 v8, {c}
\tv_mov_b32_e32 v9, {c}
\tv_mov_b32_e32 v10, {c}
\tv_mov_b32_e32 v11, {c}
\ts_nop 1
\tv_mfma_i32_16x16x32_i8 v[8:11], v[4:5], v[6:7], v[8:11]
\ts_nop 7
\ts_nop 7
{back}
\tglobal_store_dword v1, v12, s[6:7]
\ts_endpgm"""
CVT = "\tv_cvt_i32_f32_e32 v2, v2"
BACK = "\tv_cvt_f32_i32_e32 v12, v8"


def _int_run(body, x, seed=25):
    """Runs a gfx950 body on one wave64: x (f32, one a lane, tagged with a random field value a
    lane) → out (f32); returns (out, its field values, x's, the field report)."""
    co = CodeObject.read(
        build(
            "i8",
            body,
            target="gfx950",
            args=((0, 8, "global_buffer"), (8, 8, "global_buffer")),
            kernarg_size=16,
        )
    )
    rng = np.random.default_rng(seed)
    a, y = rng.integers(0, ff.N, 64), rng.integers(0, ff.Q, 64)
    out = np.zeros(64, np.float32)
    run = co.kernel().launch(
        grid=1,
        block=64,
        args=[np.asarray(x, np.float32), out],
        field={"tags": {0: ff.encode(a, y, 4), 1: np.zeros(256, np.int64)}},
    )
    fa, fy, st = ff.decode(run.field[1], 4)
    return out, (fa, fy, st), (a, y), run.reports["field"]


def _counted(report, what):
    return any(what in k for k in report)


def test_int8_matrix_sums_each_row_of_signed_quantised_data():
    # x a lane in -3..3 (each lane its own field value) → i8; B every byte 0x81 (-127), C -5.
    # A[i][k] is lane i + 16·(k // 8)'s byte, so D[i][j] = C + 8·B·Σ_g x[i + 16g]; lane l's
    # dword 0 holds row 4·(l // 16)
    x = (np.arange(64) % 7 - 3).astype(np.float32)
    out, (fa, fy, st), (a, y), rep = _int_run(I8.format(cvt=CVT, back=BACK, b=0x81818181, c=-5), x)
    row = 4 * (np.arange(64) // 16)
    lanes = row[:, None] + 16 * np.arange(4)
    np.testing.assert_array_equal(out, -5 + 8 * -127 * x[lanes].sum(1))
    assert (st == 0).all() and rep == {}
    np.testing.assert_array_equal(fa, (-5 + 8 * -127 * a[lanes].sum(1)) % ff.N)
    np.testing.assert_array_equal(fy, (-5 + 8 * -127 * y[lanes].sum(1)) % ff.Q)


def test_an_integer_packed_to_a_byte_it_does_not_fit_is_counted():
    # 130 packs to the byte 0x82, which the i8 matrix reads as -126: no fingerprint of 130
    _, _, _, rep = _int_run(I8.format(cvt=CVT, back=BACK, b=0x01010101, c=0), np.full(64, 130.0))
    assert _counted(rep, "packed to bytes it does not fit")


def test_an_int8_sum_that_wraps_is_counted():
    # C = INT32_MAX: C + 32·3 wraps to a negative integer
    out, _, _, rep = _int_run(
        I8.format(cvt=CVT, back=BACK, b=0x01010101, c=hex(0x7FFFFFFF)), np.full(64, 3.0)
    )
    assert (out < 0).all()
    assert _counted(rep, "integer sum wraps or saturates")


def _cvt_back(cvt, back, x):
    return _int_run(
        I8.split("{cvt}")[0]
        + cvt
        + "\n"
        + back.replace("v8", "v2")
        + """
\tglobal_store_dword v1, v12, s[6:7]
\ts_endpgm""",
        x,
    )


@pytest.mark.parametrize(
    ("x", "want", "kept"),
    [
        (-3.0, -3.0, True),
        (3.5, 3.0, True),
        (np.nan, 0.0, False),
        (np.inf, 2.0**31 - 1, False),
        (2.0**31, 2.0**31 - 1, False),
    ],
)
def test_float_to_int_keeps_a_fingerprint_only_in_range(x, want, kept):
    # exact and truncated finite values in range keep x's field value (truncation is elided
    # quantisation); NaN, an infinity and a clamp are counted
    out, (fa, _, _), (a, _), rep = _cvt_back(CVT, BACK, np.full(64, x))
    np.testing.assert_array_equal(out, np.full(64, want, np.float32))
    assert _counted(rep, "float-to-int not finite or out of range") == (not kept)
    if kept:
        assert rep == {} and (fa == a).all()


def test_float_to_int_honours_abs_and_neg():
    out, (fa, _, _), (a, _), rep = _cvt_back(
        "\tv_cvt_i32_f32_e64 v2, |v2|", BACK, np.full(64, -3.0)
    )
    np.testing.assert_array_equal(out, np.full(64, 3.0, np.float32))
    assert rep == {} and (fa == (-a) % ff.N).all()
    out, (fa, _, _), (a, _), rep = _cvt_back(
        "\tv_cvt_i32_f32_e64 v2, -|v2|", BACK, np.full(64, 3.0)
    )
    np.testing.assert_array_equal(out, np.full(64, -3.0, np.float32))
    assert rep == {} and (fa == (-a) % ff.N).all()


def test_a_signed_integer_read_unsigned_is_counted():
    # -2 → i32 → u32-as-f32 is about 2^32, no fingerprint of -2
    out, _, _, rep = _cvt_back(CVT, "\tv_cvt_f32_u32_e32 v12, v8", np.full(64, -2.0))
    assert (out > 4e9).all()
    assert _counted(rep, "read as another (signedness)")


def test_a_float_constant_read_as_an_integer_is_counted():
    # a literal that matches a named float constant carries that constant's field value; as the
    # bits of an integer it is no integer an integer op made
    _, _, _, rep = _cvt_back(
        "\tv_mov_b32_e32 v2, 0x3fb8aa3c", "\tv_cvt_f32_u32_e32 v12, v8", np.ones(64)
    )
    assert _counted(rep, "no integer op made")


# gfx1201 v_wmma_i32_16x16x16_iu8: A from a one-byte input (declared elements), B every byte
# {b}, C every element {c} (public); D's eight dwords stored
WMMA_IU8 = (
    """\
\ts_load_b128 s[4:7], s[0:1], 0x0
\ts_wait_kmcnt 0x0
\tv_lshlrev_b32_e32 v1, 3, v0
\tglobal_load_b64 v[2:3], v1, s[4:5]
\tv_mov_b32_e32 v6, {b:#x}
\tv_mov_b32_e32 v7, {b:#x}
"""
    + "".join(f"\tv_mov_b32_e32 v{10 + i}, {{c:#x}}\n" for i in range(8))
    + """\
\ts_wait_loadcnt 0x0
\tv_wmma_i32_16x16x16_iu8 v[10:17], v[2:3], v[6:7], v[10:17]{mods}
\tv_lshlrev_b32_e32 v1, 5, v0
\tglobal_store_b128 v1, v[10:13], s[6:7]
\tglobal_store_b128 v1, v[14:17], s[6:7] offset:16
\ts_endpgm"""
)


def _wmma_iu8(b, c, mods, xs):
    co = CodeObject.read(
        build(
            "w",
            WMMA_IU8.format(b=b, c=c, mods=mods),
            args=((0, 8, "global_buffer"), (8, 8, "global_buffer")),
            kernarg_size=16,
        )
    )
    rng = np.random.default_rng(9)
    a, y = rng.integers(0, ff.N, 256), rng.integers(0, ff.Q, 256)
    out = np.zeros(256, np.int32)
    run = co.kernel("w").launch(
        grid=1,
        block=32,
        args=[np.asarray(xs, np.uint8), out],
        field={"tags": {0: ff.encode(a, y, 1)}},
    )
    fa, fy, st = ff.decode(run.field[1], 4)
    assert (st == 0).all()
    lane = np.arange(256) // 8
    row = np.arange(256) % 8 + 8 * (lane // 16)

    def rowsum(v):
        r = v.reshape(32, 8).sum(1)
        return (r[:16] + r[16:])[row]

    return out, (fa, fy), (rowsum(a), rowsum(y)), run.reports["field"]


@pytest.mark.parametrize(("mods", "bval"), [("", 128), (" neg_lo:[0,1,0]", -128)])
def test_wmma_iu8_reads_a_public_byte_by_its_signedness(mods, bval):
    out, (fa, fy), (ra, ry), rep = _wmma_iu8(0x80808080, 0, mods, np.ones(256))
    assert (out == 16 * bval).all() and rep == {}
    np.testing.assert_array_equal(fa, bval * ra % ff.N)
    np.testing.assert_array_equal(fy, bval * ry % ff.Q)


@pytest.mark.parametrize("mods", ["", " clamp"])
def test_wmma_iu8_saturating_or_wrapping_at_half_k_is_counted(mods):
    # C = INT32_MAX - 4: the first half's 8 products (1·1) already pass INT32_MAX
    out, _, _, rep = _wmma_iu8(0x01010101, 0x7FFFFFFB, mods, np.ones(256))
    assert (out == (2**31 - 1 if mods else -(2**31) + 11)).all()
    assert _counted(rep, "integer sum wraps or saturates")

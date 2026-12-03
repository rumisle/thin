"""The hunt driver (design 15) and its negative controls."""

import json

import numpy as np
import pytest

from tests.test_emu_codeobject import VADD, VADD_ARGS, build, codegen, kernel_s
from tests.test_emu_global_races import flag_kernel
from thin.emu import hunt
from thin.emu.codeobject import CodeObject
from thin.emu.hunting import SCHEDULES, builtin_shapes, controls, detection_rate, mutants


def vadd_args(shape):
    n = shape.items
    a = np.arange(n, dtype=np.float32)
    return [a, 2 * a, np.zeros(n, np.float32), n]


def vadd_build(text):
    return CodeObject.read(codegen.code_object(text)).kernel()


VADD_S = kernel_s("vadd", VADD, args=VADD_ARGS, kernarg_size=28)


def test_a_correct_kernel_hunts_clean_over_every_shape_and_schedule():
    k = vadd_build(VADD_S)
    shapes = builtin_shapes(k, 64, 1000)
    assert [s.name for s in shapes][:3] == ["base", "one_item", "partial_wave"]
    h = hunt(k, vadd_args, shapes)
    assert h.hits == [] and h.runs == len(shapes) * len(SCHEDULES)


def test_one_bug_is_one_hit_with_every_shape_and_schedule_that_hit_it():
    body = (
        "\ts_load_b64 s[4:5], s[0:1], 0x0\n\ts_wait_kmcnt 0\n\ts_mov_b32 exec_lo, 1\n"
        "\tv_mov_b32 v1, 0\n\tv_mov_b32 v2, ttmp9\n\tglobal_store_b32 v1, v2, s[4:5]\n\ts_endpgm"
    )
    k = CodeObject.read(build("k", body)).kernel()
    shapes = builtin_shapes(k, 32, 96)
    h = hunt(k, lambda s: [np.zeros(4, np.uint32)], shapes, schedules=["default", "reverse"])
    assert [x.finding.kind for x in h.hits] == ["global_race"]
    hit = h.hits[0]
    # One workgroup races with nobody.
    assert "base" in hit.shapes and "one_item" not in hit.shapes
    assert hit.schedules == ["default", "reverse"] and hit.fatal
    line = json.loads(h.jsonl())
    assert line["kind"] == "global_race" and line["site"]["text"].startswith("global_store_b32")


def test_mutants_are_one_change_each():
    names = [n for n, _ in mutants(VADD_S)]
    assert {n.split("@")[0] for n in names} == {"drop_wait", "weaken_wait", "shift_bound"}
    for _, text in mutants(VADD_S):
        assert len(text.split("\n")) in (len(VADD_S.split("\n")), len(VADD_S.split("\n")) - 1)


def check_all_detected(results):
    found, built = detection_rate(results)
    survivors = [r.name for r in results if r.built and not r.detected]
    assert found == built and built > 0, survivors
    return results


def test_negative_controls_vadd():
    k = vadd_build(VADD_S)
    rs = check_all_detected(
        controls(VADD_S, vadd_build, vadd_args, builtin_shapes(k, 64, 200), ["default"])
    )
    by = {r.name.split("@")[0]: r.kinds for r in rs}
    assert "out_of_bounds" in by["shift_bound"]


def test_negative_controls_release_acquire_and_barrier():
    import tests.test_emu_global_races as g

    texts = {}
    real = g.across

    def keep(body):
        texts["s"] = kernel_s("k", body)
        return real(body)

    g.across = keep
    try:
        # The poll's wait retires the flag read: no second wait before the
        # invalidate (dropping it would be an equivalent mutant).
        flag_kernel(acquire="\tglobal_inv scope:SCOPE_DEV")
    finally:
        g.across = real
    from thin.emu.hunting import Shape

    one = [Shape("two_wgs", (2,), (32,))]
    rs = controls(
        texts["s"],
        lambda t: CodeObject.read(codegen.code_object(t)).kernel("k"),
        lambda s: [np.zeros(4, np.uint32)],
        one,
        ["default", "reverse"],
    )
    check_all_detected(rs)
    kinds = {r.name.split("@")[0] for r in rs}
    assert {"drop_wait", "drop_cache_op"} <= kinds


LDS_EXCHANGE = """\ts_load_b64 s[4:5], s[0:1], 0x0
\tv_lshlrev_b32 v1, 2, v0
\tds_store_b32 v1, v0
\ts_wait_dscnt 0
\ts_barrier_signal -1
\ts_barrier_wait 65535
\tv_xor_b32 v2, 0x80, v1
\tds_load_b32 v3, v2
\ts_wait_dscnt 0
\ts_wait_kmcnt 0
\tglobal_store_b32 v1, v3, s[4:5]
\ts_endpgm"""


def test_negative_controls_lds_exchange_across_a_barrier():
    # Two waves swap their work-item ids through LDS.
    from thin.emu.hunting import Shape

    text = kernel_s("x", LDS_EXCHANGE, group_segment_fixed_size=256)
    rs = check_all_detected(
        controls(
            text,
            lambda t: CodeObject.read(codegen.code_object(t)).kernel(),
            lambda s: [np.zeros(64, np.uint32)],
            [Shape("two_waves", (1,), (64,))],
            ["default", "reverse"],
        )
    )
    by = {r.name.split("@")[0]: r.kinds for r in rs if r.name.startswith("drop_barrier")}
    assert by == {"drop_barrier": ["lds_race"]}


def test_a_split_barrier_wait_needs_its_signal_and_work_between_is_flagged():
    from thin.emu import Deadlock

    no_signal = LDS_EXCHANGE.replace("\ts_barrier_signal -1\n", "")
    k = CodeObject.read(build("x", no_signal, group_segment_fixed_size=256)).kernel()
    with pytest.raises(Deadlock, match="no s_barrier_signal"):
        k.launch(block=64, args=[np.zeros(64, np.uint32)])
    # A store between the signal and the wait: not ordered by the barrier,
    # counted before it by the race checks: a `limit` finding.
    split = LDS_EXCHANGE.replace(
        "\ts_barrier_signal -1\n", "\ts_barrier_signal -1\n\tds_store_b32 v1, v0 offset:256\n"
    )
    k = CodeObject.read(build("x", split, group_segment_fixed_size=512)).kernel()
    r = k.launch(block=64, args=[np.zeros(64, np.uint32)])
    assert [f.site.text for f in r.findings if f.kind == "limit"] == [
        "ds_store_b32 v1, v0 offset:0x100"
    ]
    # The mutant drops the signal and its wait even with work between.
    (_, text), *_ = [m for m in mutants(kernel_s("x", split)) if m[0].startswith("drop_barrier")]
    assert "s_barrier_wait" not in text and "s_barrier_signal" not in text

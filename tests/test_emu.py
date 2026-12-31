"""The emulator from Python: arrays in place, arguments packed, and what an error says."""

from __future__ import annotations

import re
import struct

import numpy as np
import pytest

import thin
from tests.emu.objects import assemble
from tests.kernels import noise
from thin import KernelDef, codegen, emu
from thin.dsl import Args, O, f32, first_lane, ptr, u32
from thin.dsl import max as vmax
from thin.errors import LaunchError, RunError
from thin.target import target_names, targeting


def scale(b, k):
    x, z, n, by = k.load("x", "z", "n", "by")
    i = b.v.u32(k.wgid * 64 + k.tid, name="i")
    with b.lanes(i < n):
        off = b.v.u32(i * 4, name="off")
        a = b.v.f32(name="a")
        b.emit(O.global_load(a, off, x))
        b.wait(a)
        a *= by
        b.emit(O.global_store(off, a, z))


def build(target="gfx1201"):
    with targeting(target):
        return codegen.build("scale", Args(x=ptr, z=ptr, n=u32, by=f32), scale, 64)


@pytest.mark.parametrize("target", target_names())
@pytest.mark.parametrize("how", [{}, {"seed": 3}, {"threads": 1}])
def test_a_run_uses_the_arrays_in_place(target, how):
    x, z = np.arange(1001, dtype=np.float32), noise(1001, np.float32)
    first, last = z[[0, -1]]
    run = emu.CodeObject(build(target)).kernel().launch(x[1:], z[1:], 999, 0.5, grid=1024, **how)
    assert np.array_equal(z, np.r_[first, x[1:1000] / 2, last])
    waves = 1024 // (32 if target == "gfx1201" else 64)
    assert set(run.counts.values()) == {waves}
    assert run.unverified == {}


def test_a_foreign_kernel_takes_what_its_metadata_says(tmp_path):
    file = tmp_path / "scale.co"
    file.write_bytes(build().co)
    x = np.ones(64, np.float32)
    memory = emu.Memory()
    block = struct.pack("<QQIf", memory.add(x), memory.add(x), 64, 3)
    co = emu.CodeObject(str(file))
    assert (co.target, co.kernels) == ("gfx1201", ["scale"])
    co.kernel("scale").launch(block, grid=64, group=64, memory=memory)
    assert (x == 3).all()


def error(kernel, *args, **how) -> str:
    with pytest.raises(RunError) as e:
        kernel.launch(*args, **how)
    assert e.value.run.counts
    return re.sub(r"\S*test_emu", "test_emu", str(e.value))


def test_what_is_wrong_is_at_the_authors_line():
    x, z = np.ones(256, np.float32), np.ones(16, np.float32)
    got = error(emu.CodeObject(build()).kernel(), x, z, 256, 1.0, grid=256)
    line = scale.__code__.co_firstlineno + 9
    assert (
        got
        == f"""\
error[out-of-bounds]: `global_store_b32` writes past the end of `z`, which has 64 bytes
  --> test_emu.py:{line}:9
   |
{line} |         b.emit(O.global_store(off, a, z))
   |         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ `z` + 64: 4 bytes
   |
   = note: lane 16 of wave 0, workgroup (0, 0, 0): `off` is 64
   = note: the same in 3 more workgroups"""
    )


def test_what_is_wrong_in_foreign_code_is_at_its_address():
    x, z = np.ones(256, np.float32), np.ones(16, np.float32)
    memory = emu.Memory()
    block = struct.pack("<QQIf", memory.add(x, "x"), memory.add(z, "z"), 256, 1)
    kernel = emu.CodeObject(build().co).kernel()
    got = error(kernel, block, grid=256, group=64, memory=memory)
    assert (
        got
        == """\
error[out-of-bounds]: `global_store_b32` writes past the end of `z`, which has 64 bytes
      --> scale:0x1540
       |
0x152c | global_load_b32 v1, v0, s[4:5]
0x1538 | s_wait_loadcnt 0
0x153c | v_mul_f32_e32 v1, s3, v1
0x1540 | global_store_b32 v0, v1, s[6:7]
       | ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ `z` + 64: 4 bytes
0x154c | s_endpgm
       |
       = note: lane 16 of wave 0, workgroup (0, 0, 0): `s[6:7]` is `z`, `v0` is 64
       = note: the same in 3 more workgroups"""
    )


@pytest.mark.parametrize(
    ("args", "why"),
    [
        ((1, 2), "`scale` takes 4 arguments, not 2"),
        ((0, 0, 1.5, 1.0), "argument `n` is a whole number from 0 to 4294967295, not 1.5"),
        (
            (0, 0, 1 << 32, 1.0),
            "argument `n` is a whole number from 0 to 4294967295, not 4294967296",
        ),
        (("x", 0, 1, 1.0), "argument `x` is an array, not str"),
        ((np.ones((4, 4))[:, 0], 0, 1, 1.0), "argument `x` is not in one piece"),
    ],
)
def test_an_argument_that_does_not_fit_is_refused(args, why):
    with pytest.raises(LaunchError, match=re.escape(why)):
        emu.CodeObject(build()).kernel().launch(*args, grid=64)


def test_an_array_that_numpy_says_is_read_only():
    x, z = np.ones(64, np.float32), noise(64, np.float32)
    fixed = np.frombuffer(x.tobytes(), np.float32)
    kernel = emu.CodeObject(build()).kernel()
    kernel.launch(fixed, z, 64, 2.0, grid=64)
    assert (z == 2).all()
    got = error(kernel, x, fixed, 64, 2.0, grid=64)
    assert got.startswith("error[read-only]: `global_store_b32` writes `z`, which nobody may")


def test_some_workgroups_alone_and_lds_beside_the_kernels():
    x, z = np.ones(256, np.float32), noise(256, np.float32)
    kernel = emu.CodeObject(build()).kernel()
    before = z.copy()
    kernel.launch(x, z, 256, 2.0, grid=256, only=[(2, 0, 0)], lds=64)
    assert np.flatnonzero(z != before).tolist() == list(range(128, 192))


def test_arrays_that_share_part_of_their_memory():
    memory, x = emu.Memory(), np.ones(64, np.float32)
    whole = memory.add(x, "x")
    assert memory.add(x[4:8]) == whole + 16
    y = np.ones(64, np.float32)
    memory.add(y[:8], "part")
    with pytest.raises(LaunchError, match="shares part of its memory with part"):
        memory.add(y, "y")


def test_a_grid_is_whole_workgroups():
    with pytest.raises(LaunchError, match="no whole number of workgroups"):
        emu.CodeObject(build()).kernel().launch(0, 0, 1, 1.0, grid=100)


def claims(what, target="gfx1201", most_lanes=127):
    """Two waves, and a claim: that each wave's first lane, or what an argument makes, is alike."""

    def body(b, k):
        x, most = k.load("x", "most")
        lane = b.v.u32(k.tid, name="lane")
        first = b.s.u32(first_lane(lane), name="first")
        alike = b.s.u32(most * 2, name="alike")
        for _ in b.loop(3):
            b.uniform(first if what == "first" else alike, why="it is an argument's")
            alike += 1
        if what == "most":
            b.assume(lane, hi=most_lanes, why="so many lanes")
        b.emit(O.global_store(lane * 4, b.v.u32(lane + alike), x))

    with targeting(target):
        art = codegen.build("claims", Args(x=ptr, most=u32), body, 128)
    return emu.CodeObject(art).kernel()


@pytest.mark.parametrize("target", target_names())
def test_a_claim_is_checked_where_it_stands(target):
    x = np.zeros(128, np.uint32)
    claims("alike", target).launch(x, 4, grid=128)
    assert (x == np.arange(128) + 11).all()
    got = error(claims("first", target), x, 4, grid=128)
    wave = 32 if target == "gfx1201" else 64
    assert got.startswith(
        f"error[false-claim]: `first` is {wave} here and 0 in wave 0, and is claimed"
    )
    assert "^ it is an argument's\n" in got
    claims("most", target).launch(x, 4, grid=128)
    got = error(claims("most", target, most_lanes=99), x, 4, grid=128)
    assert got.startswith("error[false-claim]: `lane` is 100, and is claimed to be in 0 .. 99")


def test_parts_of_the_lds_are_arguments():
    body = """
        s_load_b128 s[4:7], s[0:1], 0
        s_wait_kmcnt 0
        v_mov_b32 v0, 0
        v_mov_b32 v1, s6
        v_mov_b32 v2, s7
        global_store_b64 v0, v[1:2], s[4:5]
        s_endpgm"""
    kernel = emu.CodeObject(assemble("gfx1201", body, ("ptr", "lds", "lds"), lds=20)).kernel()
    x = np.zeros(2, np.uint32)
    kernel.launch(x, 40, 4000, grid=1, group=1)
    assert x.tolist() == [32, 80]  # each at a multiple of 16


def test_what_runs_missed_is_at_the_authors_line():
    def body(b, k):
        z, n = k.load("z", "n")
        x = b.v.u32(1, name="x")
        with b.when(n > 5):
            x += 1
        with b.when(n > 1):
            x += 2
        b.emit(O.global_store(b.v.u32(k.tid * 4, name="off"), x, z))

    kernel = emu.CodeObject(codegen.build("steps", Args(z=ptr, n=u32), body, 32)).kernel()
    z, first = noise(32, np.uint32), body.__code__.co_firstlineno
    few, many = (kernel.launch(z, n, grid=32) for n in (2, 9))
    said = [(int(m.where.split(":")[-1]) - first, m.what) for m in emu.missed(kernel, [few])]
    assert said == [(3, "always taken"), (4, "never ran"), (5, "never taken")]
    assert [m.what for m in emu.missed(kernel, [few, many])] == ["never taken"]


def test_a_seed_shows_a_maximum_begun_from_what_nobody_wrote():
    def body(b, k):
        z = k.load("z")[0]
        best = b.v.f32(name="best")
        with b.lanes(k.tid < 32):
            best[...] = 1.0
        best[...] = vmax(best, 2.0)
        b.emit(O.global_store(b.v.u32(k.tid * 4, name="off"), best, z))

    kernel = emu.CodeObject(codegen.build("most", Args(z=ptr), body, 64)).kernel()
    z = noise(64, np.float32)
    kernel.launch(z, grid=64)
    assert (z == 2).all()  # (a NaN, which the maximum drops)
    kernel.launch(z, grid=64, seed=0)
    assert (z[:32] == 2).all() and (z[32:] > 1e6).all()


@pytest.mark.parametrize("how", [{}, *({"seed": n} for n in range(8))])
def test_who_waits_for_a_workgroup_that_has_not_started_says_so(how):
    """The first waits until the second has been there."""

    def gen(says):
        def body(b, k):
            if says:
                b.need("room", "the first waits for the second")
            n, far = k.load("n")[0], b.target.reach["agent"]
            with b.when(k.wgid == 1):
                b.global_atomic("add", b.v.u32(0), b.v.u32(1), n, **b.target.atomic_reach["agent"])
            with b.when(k.wgid == 0):
                for lp in b.loop(name="wait"):
                    seen = b.v.u32()
                    b.emit(O.global_load(seen, b.v.u32(0), n, **far))
                    b.wait(seen)
                    lp.break_when(first_lane(seen) != 0)

        return KernelDef("waits", Args(n=ptr), body, wgsize=32, grid=(2,))

    def run(says):
        n = np.zeros(1, np.uint32)
        thin.compile(gen, says=says).bind(args={"n": n}).emulate(**how)
        return n[0]

    assert run(True) == 32
    if not how:
        with pytest.raises(
            RunError, match=r"(?s)no wave gets any further.*b\.need\(\"room\", why\)"
        ):
            run(False)

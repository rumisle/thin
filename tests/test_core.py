"""The door: what ``thin._core`` does with a record beside compiling it."""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pytest

import thin
from tests.kernels import noise
from thin import codegen, emu
from thin.dsl import Args, Builder, O, first_lane, ptr, u32
from thin.errors import Diag
from thin.target import target, target_names, targeting

LINE, MARGIN = 128, 256


def long(b, k):
    x, z = k.load("x", "z")
    off, a = b.v.u32(k.tid * 4, name="off"), b.v.u32(name="a")
    b.emit(O.global_load(a, off, x))
    b.wait(a)
    for _ in range(400):
        a[...] = a + 1000
    b.emit(O.global_store(off, a, z))


def build(**options):
    with codegen.using(**options):
        return codegen.build("k", Args(x=ptr, z=ptr), long, 64)


def test_prefetches_read_ahead_and_stop_before_the_end():
    plain, art = build(), build(inst_prefetch=512)
    lines = [x for x in re.findall(r"^\t([sv]_.*|global.*)", art.asm, re.M) if "code_end" not in x]
    assert lines[0].startswith("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 24, 1), 1")
    at = [k for k, x in enumerate(lines) if "s_prefetch_inst" in x]
    assert len(at) >= 4 and len(art.co) >= len(plain.co)
    # Nearly all of the code is adds of 8 bytes: v_add_nc_u32 and its literal.
    end = 8 * len(lines)
    for k in at:
        far, more = map(int, re.match(r"\S+ (\d+), null, (\d+)", lines[k]).groups())
        assert far == 512 and more < 32
        assert 8 * k + far + LINE * (more + 1) <= end - MARGIN


@pytest.mark.parametrize(
    ("name", "every", "why"),
    [("gfx942", 512, "no instruction prefetch"), ("gfx1201", 128, "at least 256 bytes")],
)
def test_prefetches_no_target_has(name, every, why):
    with targeting(name), pytest.raises(Diag, match=why):
        build(inst_prefetch=every)


@pytest.mark.parametrize("name", target_names())
def test_a_wait_names_the_targets_counters(name):
    with targeting(name):
        for counter in (*target().counters, "vm", "lgkm", "smem"):
            b = Builder()
            b.wait(counter)
            codegen.compile_kernel(b, "k")
        b = Builder()
        b.items.append(("wait", [], [], [], ["loads"], None, 0, None))
        with pytest.raises(Diag, match=f"{name} has no counter `loads`"):
            codegen.compile_kernel(b, "k")


@pytest.mark.parametrize("name", ["gfx942", "gfx950"])
def test_arguments_come_in_registers(name):
    def add(b, k):
        n, x, z = k.load("n", "x", "z")
        off, a = b.v.u32(k.tid * 4, name="off"), b.v.u32(name="a")
        b.emit(O.global_load(a, off, x))
        b.wait(a)
        a += n
        b.emit(O.global_store(off, a, z))

    with targeting(name):
        art = codegen.build("k", Args(n=u32, m=u32, x=ptr, z=ptr), add, 64, preload=5)
    x, z = np.arange(64, dtype=np.uint32), noise(64)
    emu.CodeObject(art).kernel().launch(7, 0, x, z, grid=64)
    assert np.array_equal(z, x + 7)


def test_the_listing_says_what_is_encoded():
    b = Builder()
    f = b.v.f32(name="f", at=1)
    for x in (0.5, 0.1, 3.0, 0.15915494, float("inf")):
        b.emit(O.op("v_mul_f32", f, x, f))
    b.emit(O.op("v_add_f16", f, 0.1, f))
    asm = codegen.compile_kernel(b, "k").asm
    read = re.findall(r"v_(?:mul_f32|add_f16) v1, (\S+), v1", asm)
    assert read == ["0.5", "0x3dcccccd", "3.0", "0x3e22f983", "0x7f800000", "0x2e66"]


@pytest.mark.parametrize("target", target_names())
@pytest.mark.parametrize("on", [5, 0xFF, 0xF0F0F0F0, 0xFF00FF00FF, -1 << 8])
def test_a_constant_says_which_lanes_are_on(target, on):
    def body(b, k):
        (x,) = k.load("x")
        ran = b.v.u32(0)
        with b.lanes(on):
            ran[...] = 1
            with b.lanes(0x3FFFF, on):
                ran += 2
        b.global_store(x + k.tid * 4, ran)

    with targeting(target) as t:
        x = np.zeros(t.wave, np.uint32)
        art = codegen.build("on", Args(x=ptr), body, t.wave)
        emu.CodeObject(art).kernel().launch(x, grid=t.wave)
    lane = np.arange(t.wave)
    wanted = [on >> n & 1 for n in lane.tolist()]
    assert (x == np.array(wanted) * np.where(lane < 18, 3, 1)).all()


def test_a_wait_may_end_a_lane_region():
    """It stands before the instruction that turns the lanes on again."""

    def body(b, k):
        x, z = k.load("x", "z")
        off, a = b.v.u32(k.tid * 4, name="off"), b.v.u32(0, name="a")
        with b.lanes(k.tid < 32), b.lanes(k.tid > 3):
            b.emit(O.global_load(a, off, x))
            b.wait(a)
        b.emit(O.global_store(off, a, z))

    asm = codegen.build("k", Args(x=ptr, z=ptr), body, 64).asm
    assert re.search(r"global_load_b32.*\n\ts_wait_loadcnt 0.*\n(.*\n)?\ts_mov_b32 exec_lo", asm)


def test_an_old_cpu_is_told_so(monkeypatch):
    flags = "flags\t\t: fpu sse2 avx fma bmi2 {}\n"
    assert thin._lacking("processor\t: 0\n" + flags.format("avx2")) == []
    assert thin._lacking("Features\t: fp asimd\n") == []
    monkeypatch.setattr("builtins.open", lambda _: io.StringIO(flags.format("")))
    with pytest.raises(ImportError, match=r"this one has no AVX2$"):
        thin._check_cpu()


def test_the_summary_names_what_nothing_proves():
    def body(b, k):
        lds = b.lds().region("R", (32,), "u32")
        (x,) = k.load()
        word = b.v.u32(name="word")
        for _ in range(2):
            b.global_load(word, k.tid * 4, x)
            b.wait(word)
            b.ds_write(lds.at(word), k.tid, ordered="each lane loads another")
        same = b.s.u32(first_lane(word), name="same")
        b.uniform(same, why="they load one word")

    art = codegen.build("k", Args(x=ptr), body, 32)
    lines = art.summary.splitlines()
    assert "  note: no max_grid, so nothing bounds the workgroup's number" in lines
    at = lines.index("  not known to stay in 32 bits:")
    here = re.escape(str(Path(__file__).name))
    assert re.fullmatch(rf"    \S*{here}:\d+: `ds_store_b32` at `adr` \(2 times\)", lines[at + 1])
    assert lines[at + 2] == "  claimed:"
    assert lines[at + 3].endswith(": ordered `R + word * 4`: each lane loads another (2 times)")
    assert lines[at + 4].endswith(": uniform `same`: they load one word")

"""The door: what ``thin._core`` does with a record beside compiling it."""

from __future__ import annotations

import io
import re
import struct

import numpy as np
import pytest

import thin
from tests import old
from thin import codegen
from thin.dsl import Args, Builder, O, ptr, u32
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
def test_arguments_in_registers_come_with_firmware_and_without(name):
    def add(b, k):
        n, x, z = k.load("n", "x", "z")
        off, a = b.v.u32(k.tid * 4, name="off"), b.v.u32(name="a")
        b.emit(O.global_load(a, off, x))
        b.wait(a)
        a += n
        b.emit(O.global_store(off, a, z))

    with targeting(name):
        art = codegen.build("k", Args(n=u32, m=u32, x=ptr, z=ptr), add, 64, preload=5)
    from thin.emu.codeobject import CodeObject

    with old.emulator():
        co = CodeObject.read(art.co)
        data = np.arange(64, dtype=np.uint32)
        for firmware in (True, False):
            x, z = (co.memory.alloc(f"{v} {firmware}", 256) for v in "xz")
            x.write(0, data)
            args = struct.pack("<IIQQ", 7, 0, x.base, z.base)
            co.kernel("k").launch(grid=1, block=64, args=[args], preload_firmware=firmware)
            assert np.array_equal(np.frombuffer(z.read(0, 256), np.uint32), data + 7)


def test_the_listing_says_what_is_encoded():
    b = Builder()
    f = b.v.f32(name="f", at=1)
    for x in (0.5, 0.1, 3.0, 0.15915494, float("inf")):
        b.emit(O.op("v_mul_f32", f, x, f))
    b.emit(O.op("v_add_f16", f, 0.1, f))
    asm = codegen.compile_kernel(b, "k").asm
    read = re.findall(r"v_(?:mul_f32|add_f16) v1, (\S+), v1", asm)
    assert read == ["0.5", "0x3dcccccd", "3.0", "0x3e22f983", "0x7f800000", "0x2e66"]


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

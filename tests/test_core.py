"""The door: what ``thin._core`` does with a record beside compiling it."""

from __future__ import annotations

import re

import pytest

from thin import codegen
from thin.dsl import Args, Builder, O, ptr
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

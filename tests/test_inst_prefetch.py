"""codegen.using(inst_prefetch=n): RDNA 4 instruction prefetches placed in a.s after the pipeline.

The prefetches turn on with MODE.SCALAR_PREFETCH_EN at the entry, sit every n bytes of code (none
reaching the code's last 256 bytes), and change no result.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from thin import KernelDef
from thin.dsl import Args, O, ptr

STEPS = 400


def build_chain(BLOCK: int = 64, STEPS: int = STEPS) -> KernelDef:  # noqa: N803 - build parameters
    """z = x + STEPS * y, one add at a time: straight-line code of STEPS instructions."""

    def body(b, k):
        V = b.v  # noqa: N806 - the DSL's spelling
        x, y, z = k.load("x", "y", "z")
        off = V.u32(k.tid * 4, name="off")
        a, c = V.u32(name="a"), V.u32(name="c")
        b.emit(O.global_load(a, off, x))
        b.emit(O.global_load(c, off, y))
        b.wait(a, c, "x, y landed")
        for _ in range(STEPS):
            a += c
        b.emit(O.global_store(off, a, z))

    return KernelDef("chain", Args(x=ptr, y=ptr, z=ptr), body, wgsize=BLOCK, max_grid=(1,))


def _instructions(asm):
    """The mnemonics of the kernel's instructions, its label to s_endpgm."""
    lines = asm.splitlines()
    at = lines.index("chain:")
    out = []
    for ln in lines[at + 1 :]:
        if ln.startswith("\t") and not ln.strip().startswith((".", ";")):
            out.append(ln.split()[0])
            if out[-1] == "s_endpgm":
                return out
    raise AssertionError("no s_endpgm")


def test_prefetches_are_placed_and_change_no_result():
    import thin

    with thin.codegen.using(inst_prefetch=256):
        k = thin.compile(build_chain)
    plain = thin.compile(build_chain)
    ins = _instructions(k.asm)
    assert re.search(r"s_setreg_imm32_b32 hwreg\(HW_REG_WAVE_MODE, 24, 1\), 1", k.asm)
    assert ins.index("s_setreg_imm32_b32") == 0
    pf = re.findall(r"s_prefetch_inst_pc_rel (\d+), 0, (\d+)", k.asm)
    assert len(pf) >= 3 and all(int(o) == 256 and 0 <= int(c) <= 31 for o, c in pf)
    assert "s_prefetch_inst_pc_rel" not in plain.asm
    from thin import _native

    spec = _native.emu_load(k.co, k.name, None)
    starts, texts = list(spec.starts()), list(spec.texts())
    end = starts[-1] + 8
    for a, s in zip(starts, texts, strict=True):  # (each prefetch's lines short of the last 256 B)
        if s.startswith("s_prefetch_inst_pc_rel"):
            off, _, chunks = (int(v, 0) for v in s.split(None, 1)[1].split(", "))
            assert (a + 8 + off) // 128 * 128 + (chunks + 1) * 128 <= end - 256
    assert len(ins) == len(_instructions(plain.asm)) + 1 + len(pf)
    rng = np.random.default_rng(0)
    x, y = (rng.integers(0, 1 << 32, 64, dtype=np.uint32) for _ in range(2))
    want = x + np.uint32(STEPS) * y
    for kern in (k, plain):
        z = np.zeros(64, np.uint32)
        kern.bind(grid=1, args={"x": x, "y": y, "z": z}).emulate()
        assert np.array_equal(z, want)


def test_a_clause_is_refused():
    """thin's pipeline writes no s_clause; a.s with one (a prefetch could split it) is refused."""
    import thin
    from thin import codegen

    k = thin.compile(build_chain, BLOCK=32)
    text = k.asm.replace("\tglobal_load_b32", "\ts_clause 0x1\n\tglobal_load_b32", 1)
    with pytest.raises(ValueError, match="s_clause"):
        codegen.prefetched(text, k.name, 256)


def test_prefetch_spacing_is_refused_under_256_bytes():
    import thin

    with thin.codegen.using(inst_prefetch=128), pytest.raises(ValueError, match="at least 256"):
        thin.compile(build_chain, BLOCK=32)


def test_a_target_without_prefetch_refuses_it():
    import thin
    from thin.target import targeting

    with (
        targeting("gfx942"),
        thin.codegen.using(inst_prefetch=2048),
        pytest.raises(ValueError, match="no instruction prefetch"),
    ):
        thin.compile(build_chain, BLOCK=64)


def _rsrc3(k):
    from thin import codegen, formats

    obj = formats.read(k.co)
    return int.from_bytes(bytes(obj.descriptor)[44:48], "little"), len(codegen.encode(k.asm))


def test_the_launch_prefetch_covers_the_code():
    """INST_PREF_SIZE (COMPUTE_PGM_RSRC3 bits 4 - 11): the code's 128-byte lines, as LLVM sets it
    for gfx11+; the code object's resource words are codegen.descriptor's."""
    import thin
    from thin import codegen

    k = thin.compile(build_chain)
    rsrc3, code = _rsrc3(k)
    assert rsrc3 == -(-code // 128) << 4 and 0 < rsrc3 >> 4 < 255
    words = bytes(thin.formats.read(k.co).descriptor)[44:64]  # (rsrc3, rsrc1, rsrc2, properties)
    assert bytes(codegen.descriptor(k.asm))[44:64] == words


def test_the_launch_prefetch_stops_at_its_field():
    """Past 255 lines (32 KB of code) the field's most."""
    import thin

    k = thin.compile(build_chain, STEPS=9000)
    rsrc3, code = _rsrc3(k)
    assert code > 255 * 128 and rsrc3 == 255 << 4


def test_the_code_ends_in_three_lines_of_s_code_end():
    """LLVM's padding for gfx11+: the code aligned to a 128-byte line with s_code_end, then 384
    bytes of it (instruction prefetch past the code finds it, not what follows)."""
    import thin
    from thin import codegen, formats

    k = thin.compile(build_chain)
    code, text = codegen.encode(k.asm), bytes(formats.read(k.co).text)
    assert text[: len(code)] == code
    assert len(text) == -(-len(code) // 128) * 128 + 384
    assert text[len(code) :] == (0xBF9F0000).to_bytes(4, "little") * ((len(text) - len(code)) // 4)

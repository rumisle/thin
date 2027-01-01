"""How a refusal is printed: rustc's look, the author's own lines."""

from __future__ import annotations

import pickle
import re
import sys
import textwrap

import pytest

from thin import codegen, dsl
from thin.dsl import Args, ptr
from thin.errors import Diag, FlowError, raised
from thin.target import targeting

COLUMNS = pytest.mark.skipif(sys.version_info < (3, 11), reason="Python 3.10 knows lines only")
"""For what prints the author's columns."""


def refusal(tmp_path, code: str, b=None) -> str:
    """What a kernel body is refused with, its file named kernel.py."""
    file = tmp_path / "kernel.py"
    file.write_text(textwrap.dedent(code).lstrip())
    b = b or dsl.Builder()
    scope = {"O": dsl.O, "b": b, "V": b.v, "S": b.s, "select": dsl.select}
    with pytest.raises(Diag) as e:
        exec(compile(file.read_text(), str(file), "exec"), scope)
        b.record()
    return str(e.value).replace(str(file), "kernel.py")


@COLUMNS
def test_a_formula(tmp_path):
    got = refusal(
        tmp_path,
        """
        x = V.i32(name="x")
        y = V.u32(name="y")
        z = V.u32((x + y) * 2)
        """,
    )
    assert got == textwrap.dedent("""\
        error[mixed-types]: `x + y` mixes i32 and u32
         --> kernel.py:3:12
          |
        3 | z = V.u32((x + y) * 2)
          |            ^^^^^
          |
          = help: read one as the other's type (no instruction): i32(..) or u32(..)""")


@COLUMNS
def test_the_calls_that_led_to_it(tmp_path):
    got = refusal(
        tmp_path,
        """
        def double(x):
            return S.u32(x * 2, name="d")


        v = V.u32(name="v")
        d = double(v)
        """,
    )
    assert got == textwrap.dedent("""\
        error[lanes-into-scalar]: `v * 2` has a value in every lane, and `d` is one scalar
         --> kernel.py:2:12
          |
        2 |     return S.u32(x * 2, name="d")
          |            ^^^^^^^^^^^^^^^^^^^^^^
        ...
        6 | d = double(v)
          |     --------- in this call
          |
          = help: say which lane's: first_lane(x) or lane_read(x, k), of a VGPR value""")


def test_it_comes_back_from_a_process():
    def double(b, x):
        return b.s.u32(x * 2, name="d")

    b = dsl.Builder()
    with pytest.raises(Diag) as e:
        double(b, b.v.u32(name="v"))
    sent = pickle.loads(pickle.dumps(e.value))
    assert type(sent) is type(e.value)
    assert str(sent) == str(e.value)
    assert "in this call" in str(sent)


@COLUMNS
def test_a_loop_python_left(tmp_path):
    got = refusal(tmp_path, "for it in b.loop(4):\n    break\n")
    assert got.startswith("error[loop-left]")
    assert "\n1 | for it in b.loop(4):\n  |           ^^^^^^^^^\n" in got


def test_what_the_compiler_found(tmp_path):
    file = tmp_path / "kernel.py"
    file.write_text('a = V.u32(name="a")\nb.comment("between")\na += 1\n')
    b = dsl.Builder()
    b.nop()
    exec(compile(file.read_text(), str(file), "exec"), {"b": b, "V": b.v})
    write = b.items[-1][4]
    found = [
        ("schedule", "one", "first", [(write, "here"), (write, "")], ["a fact"], []),
        ("schedule", "two", "second", [], [], ["a way out"]),
    ]
    text = str(raised(found, b.sites)).replace(str(file), "kernel.py")
    assert text == textwrap.dedent("""\
        error[one]: first
         --> kernel.py:3:1
          |
        3 | a += 1
          | ^^^^^^ here
          | ------
          |
          = note: a fact

        error[two]: second
          = help: a way out

        2 errors""")


@pytest.mark.parametrize("target", ["gfx942", "gfx950"])
@pytest.mark.parametrize(
    ("what", "how", "lands"),
    [
        (["whole"], {}, True),
        (["half"], {}, True),
        (["vm"], {}, True),
        (["vm"], {"left": 1}, True),
        (["vm"], {"left": 2}, False),
        (["lgkm"], {}, False),
        ([], {"tags": ["copy"]}, True),
        ([], {"tags": ["other"]}, False),
        ([], {}, False),
    ],
)
def test_a_wave_waits_for_its_own_copy_into_the_lds(target, what, how, lands):
    def body(b, k):
        x, y = k.load()
        whole = b.lds().region("whole", (2, 64), "u32")
        half, _ = whole.parts("half", "rest")
        offset = b.v.u32(k.tid * 4, name="offset")
        c, more, other = (b.v.u32(name=name) for name in ("c", "more", "other"))
        b.ds_read(other, whole.at(1, k.tid), tag="other")
        b.global_load(half, offset, x, tag="copy")
        b.global_load(more, offset, x)
        if what or how:
            b.wait(*[{"whole": whole, "half": half}.get(w, w) for w in what], **how)
        b.ds_read(c, half.at(k.tid))
        b.wait(c, more, other)
        c[...] = c + more + other
        b.global_store(offset, c, y)

    with targeting(target):
        if lands:
            codegen.build("own", Args(x=ptr, y=ptr), body, 64)
            return
        with pytest.raises(Diag) as e:
            codegen.build("own", Args(x=ptr, y=ptr), body, 64)
    (found,) = e.value.findings
    assert (found.code, found.help) == ("missing-wait", ["wait before it: b.wait(half)"])


def test_an_arm_after_the_chain_ended():
    b = dsl.Builder()
    s = b.s.u32(name="s", at=0)
    with b.when(s == 1):
        pass
    b.nop()
    with pytest.raises(FlowError, match="no when or elif_ block ends right before"), b.otherwise():
        pass


@pytest.mark.parametrize(
    ("condition", "code"),
    [("w < 5", "no-scalar-order"), ("w == x", "mixed-types"), ("V.u64(w) < 5", "lane-condition")],
)
def test_64_bits_in_order(condition, code):
    b = dsl.Builder()
    scope = {"w": b.s.u64(name="w"), "x": b.s.u32(name="x"), "V": b.v}
    with pytest.raises(Diag, match=re.escape(f"error[{code}]")), b.when(eval(condition, scope)):
        pass


@pytest.mark.parametrize(
    ("call", "code"),
    [
        ("b.ds_atomic('nand', r.at(0), v)", "no-such-atomic"),
        ("b.ds_atomic('cmpswap', r.at(0), v)", "bad-atomic"),
        ("b.ds_atomic('add', r.at(0), v, cmp=v)", "bad-atomic"),
        ("b.ds_atomic('sub', r.at(0), dsl.f32(v))", "formula-operand"),
        ("b.ds_write(r.at(0), 1)", "not-registers"),
        ("b.waves([0]).__enter__()", "no-wave-index"),
        ("dsl.u64(b.s.mask(name='m', at=0))", "bad-cast"),
    ],
)
def test_memory_and_masks(call, code):
    b = dsl.Builder()
    scope = {"b": b, "dsl": dsl, "r": b.lds().region("r", (4,), "u32"), "v": b.v.u32(name="v")}
    with pytest.raises(Diag, match=re.escape(f"error[{code}]")):
        eval(call, scope)

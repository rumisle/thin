"""What a profile says, by a trace written by hand, and what is refused before the GPU is asked."""

from __future__ import annotations

import re

import numpy as np
import pytest

from thin import _core, codegen
from thin.dsl import Args, ptr, u32
from thin.errors import LaunchError
from thin.kernel import Kernel
from thin.profile import Profile
from thin.profile.drm import keeps_level
from thin.profile.hsa import Queue
from thin.target import targeting


def body(b, k):
    x, z, n = k.load()
    off = b.v.u32(k.tid * 4, name="off")
    a = b.v.f32(0.0, name="a")
    for _ in b.loop(3):
        c = b.v.f32(name="c")
        b.global_load(c, off, x)  # loads
        b.wait(c)
        a += c  # adds
    b.barrier()  # meets
    with b.lanes(k.tid < n):
        b.global_store(off, a, z)


def chase(target: str = "gfx1201") -> Kernel:
    """Loads a word three times, waited for where it is added."""
    with targeting(target):
        art = codegen.build("chase", Args(x=ptr, z=ptr, n=u32), body, 64)
        return Kernel(art.co, artifact=art)


class Trace:
    """A thread trace of one SIMD, written token by token."""

    def __init__(self, layout: int = 4):
        self.bits = self.at = 0
        self.put(16, 0b0010001 | layout << 7)

    def put(self, nibbles: int, bits: int) -> None:
        self.bits |= bits << self.at
        self.at += 4 * nibbles

    def later(self, clocks: int) -> None:
        self.put(16, 0b0000001 | clocks << 12)

    def wave(self, steps: list, taken: list, clocks, slot: int = 3) -> None:
        """A wave through these instructions: ``taken`` says of each branch in turn what it does,
        ``clocks(text)`` how long it stands before one."""
        taken, (addresses, texts) = iter(taken), zip(*steps, strict=True)
        self.put(8, 0b01100 | slot << 15)
        k = 0
        while texts[k] != "s_endpgm":
            text, k = texts[k], k + 1
            if text.startswith(("s_barrier_wait", "s_delay_alu", "s_wait_alu")):
                self.later(clocks(text))
                continue
            self.later(clocks(text))
            op = 0
            if "branch" in text:
                jump = next(taken)
                op = 3 if jump else 4
                k = addresses.index(self.to) if jump else k
            self.put(5, 0b010 | slot << 7 | op << 12)
        self.put(5, 0b10101 | slot << 15)

    def bytes(self) -> bytes:
        return self.bits.to_bytes(self.at // 8 + 1, "little")


def follow(kernel, trace: Trace):
    return _core.costs(kernel._core, [(0, trace.bytes())])


def steps(kernel) -> list:
    return [(row[1], row[2]) for row in _core.costs(kernel._core, [])[2]]


@pytest.fixture(scope="module")
def kernel():
    return chase()


def report(kernel, waves: int = 2) -> Profile:
    """A profile of so many waves that stand 100 clocks before each wait for a load, 40 at the
    barrier, and 1 before all else."""
    code, trace = steps(kernel), Trace()
    trace.to = next(at for at, text in code if text.startswith("global_load"))

    def clocks(text: str) -> int:
        return 100 if "loadcnt" in text else 40 if "barrier_wait" in text else 1

    for slot in range(waves):
        trace.wave(code, [True, True, False], clocks, slot)
    counted = {"SQ_WAVES": waves, "SQ_WAVE_CYCLES": 1000 * waves, "GL2C_HIT": 3, "GL2C_MISS": 1}
    traced, around, rows = follow(kernel, trace)
    return Profile(kernel, counted, traced, 0, around, rows)


def test_the_clocks_of_a_wait_are_of_the_line_that_loads(kernel):
    first, second, *rest = report(kernel).lines()
    adds = next(x for x in rest if x.text.endswith("# adds"))
    assert (first.text[-7:], first.times) == ("# loads", 3)
    assert first.clocks == 303 and first.waited == adds.where
    assert second.text.endswith("# meets") and 40 <= second.clocks <= 42
    assert (adds.clocks, adds.times, adds.waited) == (3, 3, "")
    assert {x.text: x.clocks for x in rest if not x.where} == {
        "(before its first instruction)": 1,
        "(after its last)": 0,
    }
    assert abs(first.share + second.share + sum(x.share for x in rest) - 1) < 1e-9


def test_what_it_prints(kernel):
    said = str(report(kernel)).splitlines()
    assert said[0] == "`chase`: 2 waves of 1,000 clocks; the L2 had 75% of what they asked it for"
    assert re.match(r"2 of them traced, of \d+ clocks$", said[1])
    where = r"\S+:\d+, waited for at \d+$"
    line = r" *\d+\.\d% +303 +3 \| b.global_load\(c, off, x\) +# loads +"
    assert re.match(line + where, said[4])


def test_waves_that_ran_elsewhere_are_said_to(kernel):
    assert "give it more workgroups" in str(report(kernel, waves=0))


def test_a_listing_has_every_instruction_and_its_line(kernel):
    listing = report(kernel).listing().splitlines()[1:]
    assert len(listing) == len(steps(kernel))
    wait = next(x for x in listing if "s_wait_loadcnt" in x)
    assert re.match(r" *\d+\.\d% +100 +3  0x\w+ s_wait_loadcnt 0 .*test_profile.py:\d+$", wait)


@pytest.mark.parametrize(
    ("trace", "why"),
    [
        (Trace(layout=3), "has layout 3, not 4"),
        (lambda t: t.put(8, 0b01100) or t.put(5, 0b10101), "does not fit the kernel at 0x"),
        (lambda t: t.put(8, 0b01100) or t.put(5, 0b010 | 3 << 12), "does not fit the kernel at 0x"),
        (lambda t: t.put(4, 0b1000001), "has a token of no known kind"),
    ],
)
def test_a_trace_of_something_else_is_refused(kernel, trace, why):
    if not isinstance(trace, Trace):
        write, trace = trace, Trace()
        write(trace)
    with pytest.raises(_core.Refused) as e:
        follow(kernel, trace)
    assert why in e.value.args[0][0][2]


def bind(kernel):
    x = np.ones(64, np.float32)
    return kernel.bind(grid=1, args={"x": x, "z": x.copy(), "n": 64})


def test_what_cannot_be_counted_is_refused_first(kernel):
    call = bind(kernel)
    with pytest.raises(LaunchError, match="gfx1201 has no counter `SQ_WAVE`"):
        call.profile(["SQ_WAVE"])
    many = ["GL2C_HIT", "GL2C_MISS", "GL2C_EA_RDREQ", "GL2C_EA_WRREQ", "GL2C_EA_WRREQ_64B"]
    with pytest.raises(LaunchError, match="GL2C counts 4 things at once, not 5"):
        call.profile(many)
    other = bind(chase("gfx950"))
    with pytest.raises(LaunchError, match="no run on gfx950 can be measured"):
        other.profile()


def test_a_queue_ends_before_what_it_runs_is_given_back():
    done = []

    class Library:
        def __getitem__(self, name):
            def call(*args):
                done.append(name)

            return call

    queue = Queue(Library(), "0000:03:00.0", "x")
    names = ["hsa_shut_down", "hsa_queue_destroy", "hsa_signal_destroy", "hsa_amd_memory_pool_free"]
    queue._undo = [(name,) for name in names]
    queue.__exit__()
    assert done == ["hsa_queue_destroy", *reversed([n for n in names if "queue" not in n])]


@pytest.mark.parametrize("level", ["auto", "profile_peak", "manual", "low", "high", None])
def test_a_level_set_by_hand_is_kept(tmp_path, level):
    file = tmp_path / "power_dpm_force_performance_level"
    if level:
        file.write_text(f"{level}\n")
    if level in ("manual", "low", "high"):
        with pytest.raises(LaunchError, match=f"set by hand, to `{level}`") as e:
            keeps_level(file)
        assert "test_profile.py" in str(e.value).splitlines()[1]  # the author's line, not thin's
    else:
        keeps_level(file)

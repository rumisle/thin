"""The library on the emulator, which knows what `xwg` promises: on every target the kernels run
clean under any order of the waves, and without any one part of a protocol they do not."""

import dataclasses
import functools

import numpy as np
import pytest

import thin
from tests import kernels
from thin import KernelDef
from thin.dsl import Args, O, ptr
from thin.errors import FormError, RunError, ScheduleError
from thin.lib import Laps, xwg
from thin.target import target, target_names, targeting

GROUPS = 4
ORDERS = [None, *range(5)]
ON = pytest.mark.parametrize("name", target_names())


@functools.cache
def compiled(name: str, gen, without: str | None = None, **more):
    """A generator's kernel for a target, without what is of a class."""

    def ablated():
        d = gen(**more)

        def less(b, k):
            b.ablate = {without}
            d.body(b, k)

        return dataclasses.replace(d, body=less)

    with targeting(name):
        return thin.compile(ablated if without else gen, **({} if without else more))


def launched(kernel, args, launches=5, **how) -> list:
    """`out` after each of some launches on the same arrays."""
    args = {n: a.copy() for n, a in args.items()}
    outs = []
    for n in range(launches):
        if "round" in args:
            args["round"][:] = n + 1
        call = kernel.bind(GROUPS, args | kernel.definition.meta["sizes"])
        call.emulate(**how)
        outs.append(args["out"].copy())
    return outs


def words(data, out, **more):
    """The arrays of a kernel, by how many words they have."""
    given = {n: np.zeros(size, np.uint32) for n, size in {"data": data, **more}.items()}
    return given | {"out": kernels.noise(out)}


HAND_OVER = words(4 * 264 * 2, 1024, round=1)
ARRIVALS = words(4096, 128)


def handed_over(launches=5) -> list:
    """What it should leave: the rounds so far, and what the next workgroup said."""
    near = np.repeat([1, 2, 3, 0], 256)
    return [n * (n + 1) // 2 + 10 * n + near for n in range(1, launches + 1)]


def arrived(name) -> np.ndarray:
    wave = target(name).wave
    rows = [[np.arange(256) + g + t for g in range(4)] for t in range(2)]
    return np.array(rows).reshape(2, -1, wave).sum(1).reshape(-1)


@ON
def test_a_slot_hands_over_what_was_stored(name):
    for seed in ORDERS:  # (The word that counts the launches goes past 2^32 on the way.)
        outs = launched(compiled(name, kernels.hand_over), HAND_OVER, seed=seed)
        assert all(map(np.array_equal, outs, handed_over()))


@ON
def test_the_last_to_arrive_sees_what_all_stored(name):
    kernel = compiled(name, kernels.arrivals)
    for seed in ORDERS:
        for out in launched(kernel, ARRIVALS, seed=seed):
            sums = arrived(name)
            assert np.array_equal(out[: sums.size], sums)


RACE, STALE, LEFT = "global-race", "stale-read", "kept-changed"
CASES = [
    (kernels.hand_over, *x)
    for x in [("tag", RACE), ("reach", RACE), ("release", RACE), ("acquire", STALE)]
]
CASES += [
    (kernels.arrivals, *x)
    for x in [("reach", RACE), ("release", RACE), ("acquire", STALE), ("reset", LEFT)]
]


@ON
@pytest.mark.parametrize("gen, part, code", CASES)
def test_nothing_can_be_left_out(name, gen, part, code):
    """The emulator says what is wrong without it."""
    handing = gen is kernels.hand_over
    kernel = compiled(name, gen, f"xwg_{part}", **({"spin": 1 << 10} if handing else {}))
    if part == "reach" and not handing and name != "gfx1201":
        assert kernel.asm == compiled(name, gen).asm  # (Atomics are seen that far anyway.)
        return
    with pytest.raises(RunError) as e:
        launched(kernel, HAND_OVER if handing else ARRIVALS)
    assert e.value.findings[0].code == code


def test_a_kernel_looks_whether_all_came():
    slots = xwg.Slots(slots=2)

    def body(b, k):
        (value,), _ = slots.begin(b, k, 5).poll([(0, k.lane < 1)], spin=7)
        b.emit(O.global_store(b.v.u32(k.lane * 4), value, k.load("out")[0]))

    args = Args(out=ptr, **slots.args())
    with pytest.raises(ScheduleError, match=r"(?s)nothing looks at `xwg_in`.*if some did not come"):
        thin.compile(lambda: KernelDef("trusts", args, body, wgsize=32))


def test_a_poll_gives_up():
    def nobody():
        slots = xwg.Slots(slots=2)

        def body(b, k):
            _, there = slots.begin(b, k, 5).poll([(0, k.lane < 3)], spin=7)
            b.emit(O.global_store(b.v.u32(k.lane * 4), b.v.u32(there + 1), k.load("out")[0]))

        args = Args(out=ptr, **slots.args())
        return KernelDef("nobody", args, body, wgsize=32, meta={"sizes": slots.sizes()})

    out = kernels.noise(32)
    kernel = compiled("gfx1201", nobody)
    kernel.bind(1, {"out": out, **kernel.definition.meta["sizes"]}).emulate()
    assert (out == 1).all()


@ON
@pytest.mark.parametrize("keep, records, n", [("last", 4, 7), ("first", 4, 7), ("last", None, 3)])
def test_laps(name, keep, records, n):
    with targeting(name):
        laps = Laps(["begun", "even"], wgsize=256, keep=keep, records=records)
    out = kernels.noise(1024)
    call = compiled(name, kernels.rounds, laps=laps).bind(4, {"n": n, "out": out, **laps.sizes(4)})
    call.emulate()
    t = laps.decode(call.owned["laps"], 4)
    waves, kept = 256 // target(name).wave, min(records or n, n)
    assert t.rounds.shape == (4, waves) and (t.rounds == n).all()
    begun, even = t.laps["begun"], t.laps["even"]
    assert begun.shape == even.shape == (4, waves, kept)
    rounds = np.arange(n)[-kept:] if keep == "last" else np.arange(kept)
    assert ((even != 0) == (rounds % 2 == 0)).all()
    assert (np.diff(begun) > 0).all()
    took = t.phases()["even"]
    assert took.size == 4 * waves * (rounds % 2 == 0).sum() and (took > 0).all()
    assert t.clock and "begun" in str(t) and "even" in str(t)


def test_laps_that_are_off_add_nothing():
    laps = Laps(["begun", "even"], wgsize=256, on=False)
    assert not laps.args() and not laps.sizes(4)
    assert "s_getreg" not in compiled("gfx1201", kernels.rounds, laps=laps).asm
    with pytest.raises(FormError, match="without its laps"):
        laps.decode(np.zeros(4), 1)


@pytest.mark.parametrize(
    "why, make",
    [
        ("whole waves, of 32", lambda: xwg.Gens(words=1, wgsize=48)),
        ("words is 0", lambda: xwg.Gens(words=0, wgsize=32)),
        ("slots is 2.0", lambda: xwg.Slots(slots=2.0)),
        ("counts is None", lambda: xwg.Counts().sizes(None)),
        ("each once", lambda: Laps(["a", "a"], wgsize=32)),
        ('"last" or "first"', lambda: Laps(["a"], wgsize=32, keep="sum")),
        ("records is 40: 1 to 32", lambda: Laps(["a"], wgsize=32, records=40)),
        ("no lap 'begun'", lambda: kernels.rounds(Laps(["a"], wgsize=32)).compile()),
    ],
)
def test_wrong_use_is_said_at_its_line(why, make):
    with pytest.raises(FormError, match=why) as e:
        make()
    assert "thin/lib" not in str(e.value) and "tests/" in str(e.value)

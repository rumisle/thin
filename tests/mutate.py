"""Breaks kernels that are right, one way at a time, and counts which check notices.

    uv run python -m tests.mutate [mutants of a kind] [processes] [what pytest runs]

The kernels are those that `tests/test_examples.py` compiles, each with the launches it makes there.
A mutant is refused by the compiler, or found by the emulator in the test's launch, or found with
one of 16 other orders of the waves (``seeds``), or gives other bytes, or the same: `docs/checks.md`.
"""

import collections
import dataclasses
import json
import os
import random
import re
import signal
import sys
import time
import warnings

import numpy as np

from thin import _core, codegen, emu, kernel
from thin.errors import Diag

SEEDS = 16
SLOWEST = 0.4
"""Seconds that the launches of a kernel may take, or it is left out."""
GATES = "refused", "default", "seeds", "differs", "same", "same code", "hang", "crash"
NEXT = {"lt": "le", "le": "lt", "gt": "ge", "ge": "gt", "eq": "ne", "ne": "eq", "lg": "eq"}
MASKS = "s.mov.b32", "s.mov.b64", "s.and.b32", "s.and.b64", "s.and.saveexec.b32"
OTHER_WIDTH = {
    ".b128": (".b64", 2), ".b64": (".b32", 2), ".b32": (".u16", 1), ".b16": (".u8", 1),
    ".u16": (".b32", 1), ".u8": (".u16", 1),
}  # fmt: skip


# --- The kernels ------------------------------------------------------------------------


class Gather:
    """Keeps what a run of pytest compiles and launches: a plugin of it."""

    def __init__(self):
        self.kernels, self.test = {}, ""

    def pytest_runtest_setup(self, item):
        self.test = item.nodeid

    def pytest_sessionstart(self):
        compiles, runs = codegen.compile_kernel, emu.run

        def compile_kernel(b, symbol, *, wgsize=None, **shape):
            art = compiles(b, symbol, wgsize=wgsize, **shape)
            launch = b.record() | {"max_grid": [], "grid": [], "build": {}}
            launch |= {k: list(v) if k != "build" else v or {} for k, v in shape.items()}
            launch |= dataclasses.asdict(codegen._OPTIONS.get())
            launch["wgsize"] = wgsize or launch["wgsize"]
            given = b.target.name, symbol, list(b.values), list(b.items), launch
            self.kernels.setdefault(art.co, {"test": self.test, "given": given, "calls": []})
            return art

        def run(ranks, **how):
            for c in ranks:
                known = self.kernels.get(c.kernel.co) if isinstance(c, kernel.Call) else None
                if known and len(ranks) == 1 and "memory" not in how and len(known["calls"]) < 3:
                    pointers = [(a, copied(v)) for a, v in c.pointers]
                    known["calls"].append((c.grid, c.group, bytes(c._block), pointers))
            return runs(ranks, **how)

        codegen.compile_kernel, emu.run = compile_kernel, run


def copied(value):
    """An argument's arrays, copied."""
    if isinstance(value, np.ndarray):
        return value.copy()
    return [copied(v) for v in value] if isinstance(value, list | tuple) else value


# --- The ways to break one ----------------------------------------------------------------


def is_reg(a) -> bool:
    return isinstance(a, tuple) and len(a) == 4 and isinstance(a[0], int)


def with_arg(item, n, value):
    args = list(item[2])
    args[n] = value
    return (*item[:2], tuple(args), *item[3:])


def put(items, k, *new):
    return items[:k] + list(new) + items[k + 1 :]


def writes(item) -> bool:
    """Whether its first operand is what it writes."""
    n = item[1].replace("_", ".")
    no = ".store.", ".cmp.", "branch", "barrier"
    return bool(item[2]) and is_reg(item[2][0]) and not any(x in n for x in no)


def ways(items) -> dict:
    """By kind of bug, the places for it: each a function that gives the broken kernel's items."""
    found = collections.defaultdict(list)
    labels = {x[1]: k for k, x in enumerate(items) if x[0] == "label"}
    trips = set()
    for k, x in enumerate(items):
        if x[0] == "i" and "cbranch" in x[1] and labels.get(x[2][0][0], k) < k:
            before = [j for j in range(max(0, k - 5), k) if items[j][0] == "i"]
            trips |= {next((j for j in reversed(before) if "cmp" in items[j][1]), None)}
    for k, x in enumerate(items):
        if x[0] == "wait":
            found["a wait left out"].append(lambda k=k: put(items, k))
        if x[0] == "i":
            for kind, new in instruction(items, k, k in trips):
                found[kind].append(new)
    return found


def instruction(items, k, ends_trip):
    """The ways to break instruction `k`."""
    x, n = items[k], items[k][1].replace("_", ".")
    args, fields = x[2], x[3] or {}

    def one(*new):
        return lambda: put(items, k, *new)

    if k + 1 < len(items) and items[k + 1][0] == "enter" and n in MASKS:
        yield "a lane condition left out", one(with_arg(x, len(args) - 1, -1))
    if n in ("s.barrier", "s.barrier.signal"):
        wait = k + 1 < len(items) and items[k + 1][1] in ("s.barrier.wait", "s_barrier_wait")
        yield "a barrier left out", lambda: items[:k] + items[k + 1 + wait :]
    if "scope" in fields:
        less = {f: v for f, v in fields.items() if f != "scope"}
        yield "a scope left out", one((*x[:3], less or None, *x[4:]))
    if n in ("global.inv", "global.wb"):
        yield "a cache op left out", one()
    if compare := re.search(r"cmp([._])(\w\w)\1", x[1]):
        to = NEXT.get(compare[2])
        to = "lg" if to == "ne" and n.startswith("s.") else to
        if to:
            name = x[1].replace(compare[0], f"cmp{compare[1]}{to}{compare[1]}")
            kind = "a loop trip more or less" if ends_trip else "a comparison off by one"
            yield kind, one((x[0], name, *x[2:]))
    if n.startswith(("ds.", "global.", "buffer.")) and re.search(r"\.(load|store|atomic)\.", n):
        yield from memory(items, k, n, one)
    elif n.startswith(("v.", "s.")) and "branch" not in n and "barrier" not in n:
        for j, a in enumerate(args[1:], 1):
            if type(a) is int and args != (args[0], -1) and "cmp" not in n:
                kind = "a shift by one more or less" if "sh" in n else "a constant off by one"
                yield from ((kind, one(with_arg(x, j, a + d))) for d in (1, -1))
        regs = [j for j, a in enumerate(args) if j and is_reg(a)]
        ordered = re.search(r"sub|sh[lr]|select|cndmask|f?mad?|mma|perm|pack|andn2", n)
        if len(regs) > 1 and ordered and args[regs[0]] != args[regs[1]]:
            a, b = regs[:2]
            yield "two operands swapped", one(with_arg(with_arg(x, a, args[b]), b, args[a]))
    if writes(x):
        yield "an instruction left out", one()
        for j in range(k + 1, min(k + 6, len(items))):
            y = items[j]
            if y[0] != "i" or "branch" in y[1]:
                break
            if any(is_reg(a) and a[0] == args[0][0] for a in y[2][int(writes(y)) :]):
                late = items[:k] + items[k + 1 : j + 1] + [x] + items[j + 1 :]
                yield "a register read before its write", lambda late=late: late
                break


def memory(items, k, n, one):
    """The ways to break a load or store."""
    x, args = items[k], items[k][2]
    fields, space = x[3] or {}, "LDS" if n.startswith("ds.") else "global"
    for by in (4, -4, 16):
        moved = fields | {"offset": fields.get("offset", 0) + by}
        yield f"{space}: another offset", one((*x[:3], moved, *x[4:]))
    loads = ".load." in n
    data = 0 if loads or n.startswith("buffer.") else 1
    if "atomic" in n:
        return
    for end, (to, less) in OTHER_WIDTH.items():
        if n.endswith(end) and is_reg(args[data]):
            to = to.replace("u", "b") if not loads and to != ".b32" else to
            reg, at, size, mods = args[data]
            new = with_arg(x, data, (reg, at, size // less, mods))
            yield "an access narrower or wider", one((x[0], x[1][: -len(end)] + to, *new[2:]))
    made = set()
    for j in range(k + 1, min(k + 8, len(items))):
        y = items[j]
        if y[0] != "i":
            break
        made |= {y[2][0][0]} if writes(y) else set()
        if y[1] == x[1] and is_reg(args[1 - data]) and is_reg(y[2][1 - data]):
            mine, other = args[1 - data], y[2][1 - data]
            if mine != other and other[0] not in made:
                new = with_arg(x, 1 - data, other), with_arg(y, 1 - data, mine)
                both = put(put(items, k, new[0]), j, new[1])
                yield f"{space}: two accesses' addresses swapped", lambda both=both: both
                break


# --- What notices -------------------------------------------------------------------------


class Nowhere:
    """The places of code that has none."""

    def place(self, n):
        return []


def run(known, items, seed=None):
    """What the emulator finds, or what the arrays of the launches hold then."""
    target, symbol, values, _, launch = known["given"]
    asm, co, facts, summary, listing = _core.compile(target, symbol, values, items, launch)
    shape = {k: launch[k] for k in ("args", "build", "grid", "max_grid", "needs")}
    facts = {"symbol": symbol, **facts, **shape}
    art, out = codegen.Artifact(asm, co, facts, summary, listing, Nowhere()), []
    k = kernel.Kernel(co, artifact=art)
    for grid, group, block, pointers in known["calls"]:
        call = kernel.Call(k, grid, group, b"\0" * len(block))
        call._block, call.pointers = bytearray(block), [(a, copied(v)) for a, v in pointers]
        try:
            emu.run([call], seed=seed, threads=1)
        except Diag as d:
            return d.findings[0].code, []
        out += [v.tobytes() for a, v in call.pointers if not a.own and isinstance(v, np.ndarray)]
    return None, out


def judge(known, items, want) -> tuple:
    """The gate that notices a mutant, and what that says."""
    try:
        code, got = run(known, items)
    except _core.Refused as e:
        return "refused", e.args[0][0][1]
    if code:
        return "default", code
    for seed in range(SEEDS):
        if code := run(known, items, seed)[0]:
            return "seeds", code
    return ("same" if got == want else "differs"), ""


def alone(what, seconds: int):
    """``what()`` of a process of its own: a mutant may never end, or take the process with it."""
    read, write = os.pipe()
    if not (pid := os.fork()):
        signal.alarm(seconds)
        try:
            os.write(write, json.dumps(what()).encode())
        finally:
            os._exit(0)
    os.close(write)
    with open(read) as f:
        answer = f.read()
    _, status = os.waitpid(pid, 0)
    late = os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGALRM
    return json.loads(answer) if answer else ("hang" if late else "crash", "")


def main(each=100, processes=4, *what) -> None:
    """Prints the table: so many mutants of each kind, each of a kernel by chance."""
    import pytest

    warnings.simplefilter("ignore")
    gather, chance = Gather(), random.Random(0)
    pytest.main(["-q", "-p", "no:cacheprovider", *(what or ["tests/test_examples.py"])], [gather])
    kernels = []
    for known in (k for k in gather.kernels.values() if k["calls"]):
        items = known["given"][3]
        start = time.time()
        first, again = (alone(lambda s=s: digests(run(known, items, s)), 10) for s in (None, 1))
        if first == again and first[0] is None and time.time() - start < SLOWEST:
            kernels.append((known, run(known, items)[1], ways(items)))
    print(f"{len(kernels)} kernels")
    table, codes = collections.defaultdict(collections.Counter), collections.Counter()
    children = {}
    for kind in sorted({k for _, _, all_ways in kernels for k in all_ways}):
        having = [k for k in kernels if kind in k[2]]
        for _ in range(int(each)):
            known, want, all_ways = chance.choice(having)
            new = chance.choice(all_ways[kind])
            read, write = os.pipe()
            if not os.fork():
                got = alone(lambda: judge(known, new(), want), 40)
                os.write(write, json.dumps(got).encode())
                os._exit(0)
            os.close(write)
            children[read] = kind
            while len(children) >= int(processes) or _ == int(each) - 1 and children:
                read = next(iter(children))
                gate, code = json.loads(os.read(read, 1 << 12))
                os.close(read)
                os.wait()
                table[children.pop(read)][gate] += 1
                codes[gate, code] += 1
    print(f"{'':42}" + "".join(f"{g:>10}" for g in GATES))
    for kind, row in table.items():
        print(f"{kind:42}" + "".join(f"{row[g]:10}" for g in GATES))
    print(*(f"{gate}: {code} {n}" for (gate, code), n in codes.most_common(20)), sep="\n")


def digests(ran):
    """What a run found, and the arrays in short."""
    import hashlib

    return ran[0], [hashlib.md5(x).hexdigest() for x in ran[1]]


if __name__ == "__main__":
    main(*sys.argv[1:])

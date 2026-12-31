"""Random programs, compiled and run on the emulator: what cannot be right is shrunk and shown, once
a cause.

    uv run python -m tests.fuzz [seconds] [processes] [first seed]

A program is right by construction, but for a load used before its wait now and then. So

- the compiler refuses it with a code, or compiles it,
- LLVM, if ``llvm-mc`` is there, assembles the listing to the same bytes,
- the emulator finds nothing, and in another order of the waves the same is stored,
- and one that does not ask how wide a wave is (of two seeds one) stores the same on every target.
"""

from __future__ import annotations

import collections
import itertools
import multiprocessing
import queue
import random
import re
import shutil
import signal
import sys
import time

import numpy as np

from tests.emu import objects

TARGETS = "gfx1201", "gfx942", "gfx950"
INTS = [0, 1, 2, 3, 5, 16, 17, 63, 64, 65, 255, 0xFFFF, 0x10000, 0x7FFFFFFF]
CONST = {"u32": [*INTS, 1 << 31, 0xFFFFFFFF, 0xFFFFFFF0], "i32": [*INTS, -1, -16, -17, -(1 << 31)]}
CONST |= {"u64": [0, 1, 64, 65, 0x7FFFFFFF], "f32": [0.0, 0.5, 1.0, -2.0, 3.25, 0.1]}
VARS = [
    ("i", "v", "u32"),
    ("n", "s", "u32"),
    ("j", "v", "i32"),
    ("h", "s", "i32"),
    ("w", "s", "u64"),
]
VARS += [
    ("q", "v", "u64"),
    ("f", "v", "f32"),
    ("m", "v", "cond"),
    ("e", "v", "quad"),
    ("g", "v", "oct"),
]
# What a form gives | the file it is computed in | its text | its parts (of the form's file, or v:
# of the lanes, or l: a variable of theirs) | for ? | the targets that have it, if not all
FORMS = """
u32 i32 | vs | ({} ? {}) | same same | + - * & ^ OR
u32 i32 | vs | ({} ? same({} & 31)) | same u32 | << >>
u32 i32 | vs | ({} ?) | same | <<1 <<2 >>5 >>31
u32 i32 | vs | (~{}) | same |
u32 i32 f32 | vs | ?({}, {}) | same same | min max
u32 i32 f32 | v | ?({}, {}, {}) | l:same same same | min3 max3 med3
u32 i32 f32 | vs | select({}, {}, {}) | cond same same |
u32 i32 | s | first_lane({}) | v:same |
f32 | v | across({}, "?", 8) | l:f32 | add max
u32 i32 | s | lane_read({}, ?) | l:same | 5 (n&31)
u32 | vs | ({} ?) | u32 | //1 //3 //7 //64 //641 //d %3 %7 %64 %d
u32 | vs | mulhi({}, {}) | u32 u32 |
u32 | vs | mad24({} & 0xfff, {} & 0xffff, {}) | u32 u32 u32 |
u32 | vs | popcount({}) | ? | u32 v:cond
u32 | v | shuffle({}, {} & 31) | l:u32 u32 |
u32 | v | (rank({}, {}) + {}) | l:cond l:u32 u32 |
u32 | v | cvt_u32({}) | f32 |
u32 i32 | vs | same({}) | ? | u32 i32
f32 | v | ({} ? {}) | f32 f32 | + - *
f32 | v | ?({}) | f32 | - abs sqrt rcp exp2
f32 | v | fma({}, {}, 1.5) | f32 f32 |
f32 | v | {}[?] | l:oct | 0 7
f32 | v | {}[?] | l:quad | 0 1 3
f32 | v | cvt_f32({} & 0xffff) | l:u32 |
u64 | vs | mul_wide({}, {}) | u32 u32 |
u64 | vs | ({} + {}) | u64 ? | u64 u32 i32
u64 | vs | ({} - {}) | u64 ? | u64 u32 i32
u64 | s | select({}, {}, {}) | cond same same |
cond | vs | ({} < {}) | ? ? | u32 i32
cond | v | ({} ? {}) | l:u64 u64 | < >=
cond | vs | ({} != {}) | ? ? | u32 i32 u64
cond | v | ({} ? {}) | f32 f32 | < <= > >= == !=
cond | vs | ({} ? {}) | u32 u32 | <= > >= ==
cond | v | (~{}) | cond |
cond | v | ({} ? {}) | cond cond | & OR ^
cond | s | ?({}) | v:cond | any all
branch | s | {} | cond |
branch | s | ({} ? {}) | cond cond | & OR
"""
# What a statement declares and how ($ is its name) | where it can be | ...
STATEMENTS = """
V.? | any | $ = V.?({}, name='$') | v:? | u32 u32 i32 f32 u64
S.? | any | $ = S.?({}, name='$') | s:? | u32 i32 u64
V.cond | any | $ = S.mask({}, name='$') | v:cond |
late.u32 | any | $ = V.u32(name='$'); b.emit(O.global_load($, V.u32(({} & 63) * 4), x?)) | v:u32 | \
,bytes=1 ,offset=4
late.quad | any | $ = V.f32(n=4, name='$'); b.emit(O.global_load($, V.u32(({} & 15) * 16), x)) | \
v:u32 |
| any | b.emit(O.global_store(at, {}[0:4], out, offset=?)) | l:quad | 96 112
| any | b.emit(O.op('v_wmma_f32_16x16x16_?', g, {}, {}, g)) | l:quad l:quad | f16 bf16 | gfx1201
V.quad | any | $ = b.mfma_acc('?'); b.emit(O.mfma('?', $, {}, {})); $ = b.read_acc($) | \
l:f32 l:f32 | f32_4x4x1_16b_f32 f32_16x16x1_4b_f32 | gfx942 gfx950
V.u32 | top | b.emit(O.ds_write(R.at(k.tid), V.u32({}))); b.wait(R); b.barrier(); $ = V.u32(); \
b.emit(O.ds_read($, R.at((k.tid + ?) & 127))); b.wait($, R); b.barrier() | v:u32 | 0 5 64
| region | b.narrow({}) | v:cond |
| any | with b.?({}): | s:branch | when unless
| any | for $ in b.loop(?): | | 1 2 3 S.u32(n&3) 3,peel=1
| any | $ = S.u32(0)NLfor $i in b.loop(until=$>?):NL    $ += 1 | | 0 1 2
| any | $ = S.u32(0)NLfor $i in b.loop():NL    $ += 1NL    $i.break_when($ >= ?) | | 1 2 3
| any | with b.lanes({}?): | v:cond | , ,save=True ,skip=True
| else | with b.elif_({}): | s:branch |
| else | with b.otherwise(): | |
"""


def table(rows: str) -> list:
    """Rows as (gives, where, text, parts, choices, targets)."""
    cells = [
        [x.strip().replace("OR", "|") for x in f"{r}| | ".split("|")]
        for r in rows.split("\n")[1:-1]
    ]
    return [(g.split(), w, x, p.split(), c.split() or [""], t.split() or TARGETS)
            for g, w, x, p, c, t, *_ in cells]  # fmt: skip


FORMS, STATEMENTS = table(FORMS), table(STATEMENTS)
OWN = re.compile(r"first_lane|lane_read|shuffle|rank|popcount|\?\(\{\}\)$|w?mma|mfma")
"""What gives other numbers on another target: it asks for a wave's lanes, or approximates."""


class Program(random.Random):
    """Makes a program: statements and expressions, ``[text, parts, block or None, type]``."""

    def __new__(cls, seed: int, *_, **__):
        """(Python 3.10's takes no more than the seed.)"""
        return super().__new__(cls, seed)

    def __init__(self, seed: int, target: str, alike: bool = False):
        """One for a target, or one that gives the same on all."""
        super().__init__(seed)
        self.alike = alike
        self.forms, self.statements = (
            [r for r in rows if not alike or (r[5] == TARGETS and not OWN.search(r[2]))]
            for rows in (FORMS, STATEMENTS)
        )
        self.names, self.vars, self.target = map("a{}".format, itertools.count()), [*VARS], target
        self.depth, self.outer = 0, None  # in a lane region, how many variables every lane has
        body = self.block(self.randint(2, 9))
        kept = [v for v in self.vars if v[2] in CONST][-12:]
        self.body = [
            *body,
            *([f"put({k}, {v}, '{t}')", [], None, ""] for k, (v, _, t) in enumerate(kept)),
        ]

    def fill(self, row, file="", t="", depth=3) -> list:
        """A row's text with the choices made and its parts computed."""
        choice = self.choice(row[4])
        fix = lambda x: x.replace("?", choice).replace("same", t).replace("$", self.name)  # noqa: E731
        parts = [fix(p).split(":") for p in row[3]]
        last = len(parts) - 1 if "&" not in row[2] else 0  # which may be a constant
        kids = [
            self.expr(p[-1], p[0] if p[1:] else file, depth, 0 < k == last)
            for k, p in enumerate(parts)
        ]
        return [fix(row[2]).replace("NL", "\n"), kids, None, t], fix(" ".join(row[0]))

    def expr(self, t, file, depth=3, constant=False) -> list:
        known = self.vars[: self.outer if file == "l" else None]
        names = [
            v
            for v, f, vt in known
            if vt == t and (file == "v" or f == ("v" if file == "l" else file))
        ]
        if names and (depth <= 0 or file == "l" or self.random() < 0.3):
            constant = constant and file != "l" and t in CONST and self.random() < 0.5
            return [repr(self.choice(CONST[t])) if constant else self.choice(names), [], None, t]
        rows = [r for r in self.forms if t in r[0] and file in r[1] and self.target in r[5]]
        rows = [r for r in rows if not (self.outer and re.match("first|across", r[2]))]
        return self.fill(self.choice(rows), file, t, depth - 1)[0]

    def block(self, n, region=False) -> list:
        known, out, late = len(self.vars), [], []
        self.depth += 1
        for _ in range(n):
            where = ("any", *["top"] * (self.depth == 1), *["region"] * region)
            out += self.statement(where, late)
            while late and self.random() < 0.6:  # a wait comes right after its load, or later
                self.vars.append(late.pop(0))
                out.append([f"b.wait({self.vars[-1][0]})", [], None, ""])
        self.depth -= 1
        del self.vars[known if self.depth else len(self.vars) :]
        return out + [[f"b.wait({v[0]})", [], None, ""] for v in late]

    def statement(self, where, late=()) -> list:
        self.name = next(self.names)
        if self.random() < 0.25 and "else" not in where:
            # (Whether a wave does what is in a region depends on how many lanes it has.)
            own = self.alike and self.outer
            v, file, t = self.choice(
                [v for v in self.vars if v[2] in CONST and not (own and v[1] == "s")]
            )
            return [[f"{v}[...] = {v} {self.choice('+-')} {{}}", [self.expr(t, file)], None, ""]]
        rows = [r for r in self.statements if r[1] in where and self.target in r[5]]
        if self.depth > 4 or (self.outer and self.random() < 0.7):
            rows = [r for r in rows if "loop" not in r[2] and (self.depth < 5 or r[2][-1] != ":")]
        node, gives = self.fill(self.choice(rows))
        file, _, t = gives.lower().partition(".")
        if t:
            (late if file == "late" else self.vars).append(
                (self.name, file[0].replace("l", "v"), t)
            )
            self.vars += (
                late[-1:] if file == "late" and self.random() < 0.03 else []
            )  # used too early
        if ":" not in node[0][-1:] + node[0].partition("\n")[2]:
            return [node]
        region, outer = "b.lanes" in node[0], self.outer
        if region:
            self.outer = outer or len(self.vars)
        node[2], self.outer = self.block(self.randint(1, 3), region), outer
        more = self.random() < 0.5 and any(x in node[0] for x in ("b.when", "b.unless", "b.elif_"))
        return [node, *(self.statement(["else"]) if more else [])]


def text(node, indent="") -> str:
    """A program, a statement or an expression as Python."""
    if not node or not isinstance(node[0], str):
        return "".join(text(s, indent) for s in node)
    line = node[0].format(*map(text, node[1]))
    if node[3]:
        return line
    block = "" if node[2] is None else text(node[2], indent + "    ") or f"{indent}    pass\n"
    return "".join(f"{indent}{x}\n" for x in line.split("\n")) + block


def smaller(nodes: list):
    """Programs with one thing less."""
    for k, (line, parts, block, t) in enumerate(nodes):
        leaves = [v for v, _, vt in VARS if vt == t] + ["(n > 7)"] * (t == "branch")
        news = [[p] for p in parts if p[3] == t] if t else [[], block or []]
        news += [[[v, [], None, t]] for v in leaves if parts]
        news += [[[line, parts, b, t]] for b in smaller(block or [])]
        for new in [*news, *([[line, p, block, t]] for p in smaller(parts))]:
            yield [*nodes[:k], *new, *nodes[k + 1 :]]


PRELUDE = """
x, out, w, n, d = k.load()
V, S, i, R = b.v, b.s, b.v.u32(k.wgid * 128 + k.tid), b.lds().region("R", (128,), "u32")
n, w, at, j, q = S.u32(n), S.u64(w), V.u32(i * 128), V.i32(i32(i) - 100), V.u64(w + i)
h, f, m, e = S.i32(i32(n) - 9), V.f32(cvt_f32(i) * 0.5), S.mask((i & 3) == 1), V.f32(n=4)
g = V.f32(n=8)
for a, r in enumerate([*e, *g]):
    r[...] = cvt_f32(i & 7) + float(a)
def put(slot, v, t):
    b.emit(O.global_store(at, getattr(V, t)(v), out, offset=8 * slot))
"""


GIVEN = {"w": 0xFFFFFFF0, "n": 154320, "d": 37}


def define(name: str, code: str):
    """A program's kernel."""
    from thin import KernelDef, dsl

    def body(b, k):
        names = {n: getattr(dsl, n) for n in dsl.__all__} | {"b": b, "k": k}
        exec(PRELUDE, names)
        exec(compile(code, "program", "exec"), names)

    n, d = dsl.u32.within(1, 1 << 20), dsl.u32.within(1, 1000).divisor()
    args = dsl.Args(x=dsl.ptr, out=dsl.ptr, w=dsl.u64, n=n, d=d)
    return KernelDef(name, args, body, wgsize=128, max_grid=(2,))


def buffers() -> tuple:
    """What the buffers ``x`` and ``out`` hold at the start."""
    out = np.zeros(64 * 128, np.uint32)
    return np.arange(128, dtype=np.uint32) * 0x01234567, out


def stored(target: str, code: str) -> np.ndarray:
    """What a program leaves in ``out``, or an `AssertionError` of what is wrong."""
    import thin

    with thin.targeting(target):
        kernel = thin.compile(lambda: define("k", code))
    if shutil.which("llvm-mc"):
        theirs = objects.llvm(target, re.sub(r" +//.*", "", kernel.asm))
        assert code_of(theirs) == code_of(kernel.co), "LLVM gives other bytes"
    outs = []
    for seed in (None, 1):
        x, out = buffers()
        kernel.bind(2, {"x": x, "out": out, **GIVEN}).emulate(seed=seed)
        outs.append(out)
    assert np.array_equal(*outs), "another order of the waves, other output"
    return outs[0]


def code_of(file: bytes) -> bytes:
    """The code of the one kernel of an ELF file."""
    at, size = objects.symbols(file)["k"]
    return file[at : at + size]


def judge(targets, code: str) -> str | None:
    """What is wrong with a program, as a short name of its cause: a code of the compiler's is in
    parentheses."""
    from thin.errors import Diag, RunError

    outs = {}
    for target in targets:
        try:
            outs[target] = stored(target, code)
        except RunError as e:
            return f"the emulator: {e.findings[0].code}"
        except Diag as e:
            return f"({e.findings[0].code})"
        except AssertionError as e:
            return str(e).split("\n")[0]
        except BaseException as e:  # (what a panic is)
            if isinstance(e, KeyboardInterrupt):
                raise
            return f"crash: {type(e).__name__} {re.sub('[0-9]+', '#', str(e))[:80]}"
    first, *others = outs.values()
    if all(np.array_equal(first, x) for x in others):
        return None
    return "other output on " + " and ".join(t for t, x in outs.items() if not (x == first).all())


SECONDS = 60
"""That a program may take before it counts as one that never ends."""


def work(first: int, step: int, end: float, now, told) -> None:
    """Judges every ``step``th program until it is time."""
    counts, seen = collections.Counter(), set()
    for seed in itertools.count(first, step):
        if time.time() > end:
            break
        now.value = seed
        signal.alarm(SECONDS)
        targets = TARGETS if seed % 2 else [TARGETS[seed // 2 % 3]]
        body = Program(seed, targets[0], alike=len(targets) > 1).body
        cause = judge(targets, text(body))
        counts[cause] += 1
        if cause and cause[0] != "(" and cause not in seen:
            seen.add(cause)
            while less := next(
                (b for b in smaller(body) if judge(targets, text(b)) == cause), None
            ):
                signal.alarm(SECONDS)
                body = less
            told.put((cause, targets, seed, text(body)))
    told.put(counts)


def main(seconds: int = 60, processes: int = 16, first: int = 0) -> int:
    """Makes programs for so long; prints each cause's first program, and the counts."""
    fork = multiprocessing.get_context("fork")
    told, counts, seen = fork.Queue(), collections.Counter(), set()
    places = [fork.Value("q") for _ in range(processes)]
    all_ = [
        fork.Process(target=work, args=(first + k, processes, time.time() + seconds, p, told))
        for k, p in enumerate(places)
    ]
    for p in all_:
        p.start()
    while any(p.is_alive() for p in all_) or not told.empty():
        try:
            said = told.get(timeout=1)
        except queue.Empty:
            continue
        if isinstance(said, collections.Counter):
            counts += said
        elif said[0] not in seen:
            seen.add(said[0])
            print(f"== {said[0]} ({' '.join(said[1])}, seed {said[2]})\n{said[3]}", flush=True)
    for p, at in zip(all_, places, strict=True):
        if p.exitcode:
            counts[why := f"it died, or never ended: seed {at.value}"] += 1
            seen.add(why)
    print(f"{counts.total()} programs")
    print(*(f"{n:7} {c or 'right'}" for c, n in counts.most_common()), sep="\n")
    return len(seen)


if __name__ == "__main__":
    sys.exit(bool(main(*map(int, sys.argv[1:]))))

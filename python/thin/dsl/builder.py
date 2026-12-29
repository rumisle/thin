"""The Builder: records a kernel as its body runs."""

from __future__ import annotations

import contextlib
import functools
import itertools
import operator
import re
from dataclasses import dataclass

from thin.dsl.address import ADDRESSES, place, plus
from thin.dsl.expr import Expr, Named, Tree, file_of, first_lane, text, type_of
from thin.dsl.lds import Layout, Pointer, Region
from thin.dsl.lower import EXEC, VCC, Lowering
from thin.dsl.ops import COUNTERS, Ins, Memory, O
from thin.dsl.types import Args, f32, i32, mask, mask32, ptr, u32, u64
from thin.dsl.values import RegFile, TypedValue
from thin.errors import ExprError, FlowError, FormError, MemError, ScheduleError, Sites, fail
from thin.target import target


def _statement(method):
    """A call of the author's that is on every path: it ends the arms before it."""

    @functools.wraps(method)
    def call(self, *args, **kw):
        self._at()
        self._settle()
        return method(self, *args, **kw)

    return call


class Builder(Lowering):
    """A kernel being recorded.

    ``items`` and ``values`` are what the compiler takes. Every statement of the author starts with
    ``_at``, which notes where it is; ``ins`` appends.
    """

    def __init__(self, *, vgprs: int | None = None, sgprs: int | None = None):
        self.target = t = target()
        self.mask_type = mask32 if t.wave == 32 else mask
        self.values: list[tuple] = []
        self.items: list[tuple] = []
        self.sites = Sites()
        self.limits = (vgprs or t.vgprs, sgprs or t.sgprs)
        self.v, self.s = RegFile(self, "v", self.limits[0]), RegFile(self, "s", self.limits[1])
        self.a = RegFile(self, "a", t.agprs)
        self.files = {"v": self.v, "s": self.s, "a": self.a}
        self.ablate: set[str] = set()
        """The ablation classes this build leaves out."""
        self.layout: Layout | None = None
        self.entered: Entry | None = None
        self.wave_reg, self.nwaves, self.by_wave = None, 0, False
        self.needs: dict = {}
        self._loc = 0
        self._note: str | None = None
        self._open_classes: list[tuple] = []
        self._raw = self._labels = 0
        self._numbers = itertools.count(1)
        self._path: list[int] = []
        """The blocks being recorded that some wave may not run."""
        self._regions: list[_Lanes] = []
        self._chain: _Chain | None = None
        self._left: _Loop | None = None

    # --- The stream

    def _at(self) -> None:
        self._loc = self.sites.here()

    def ins(self, op: str, args: tuple, fields=None, extra=None) -> None:
        """Records an instruction."""
        if self._chain or self._left:
            self._settle()
        if self._open_classes and self.ablated():
            return
        if self._raw:
            extra = {**(extra or {}), "raw": True}
        note, self._note = self._note, None
        self.items.append(("i", op, args, fields, self._loc, note or "", extra))

    def emit(self, x: Ins, abl=()) -> None:
        """Records an instruction ``O`` made."""
        if not isinstance(x, Ins):
            fail(FormError, "not-an-instruction", f"{x!r} is no instruction: O.op(..) makes one")
        self._at()
        if (x.abl or abl) and self.ablated((*x.abl, *abl)):
            return self._flows() if "branch" in x.op else None
        args, fields, note, extra = x.args, x.fields, x.comment, x.extra
        if not ADDRESSES.isdisjoint(map(type, args)):
            args, fields, note, extra = place(self, x)
        self._note = note
        self.ins(x.op, tuple(args), fields, extra)

    def temp(self, file: str, dwords: int = 1) -> tuple:
        """Registers of the Builder's own."""
        self.values.append((file, dwords, 2 if dwords == 2 else 1, None, None, ("t",)))
        return (len(self.values) - 1, 0, dwords, 0)

    def let(self, x) -> TypedValue:
        """A formula's value."""
        if isinstance(x, TypedValue):
            return x
        value = self.files[file_of(x)].make(type_of(x) or u32, 1, None)
        self.lower(x, value.reg)
        return value

    def assign(self, to: TypedValue, x) -> None:
        """The statement ``to[...] = x``."""
        if isinstance(x, TypedValue) and x.reg == to.reg:
            return
        self._at()
        name, ours, t = to.name, type_of(to), type_of(x)
        if t is None:
            fits = ours.sort != "lanes"
        else:
            fits = t is ours or t.sort == ours.sort in ("wide", "lanes")
        if not fits:
            how = "select(c, 1, 0)" if t and t.sort == "lanes" else f"{ours}(..) reads its bits"
            what = f"`{text(x)}` is {t or 'a constant'}, and `{name}` is {ours}"
            fail(ExprError, "mixed-types", what, help=[] if ours.sort == "lanes" else [how])
        if to.file == "s" and file_of(x) == "v" and ours.sort != "lanes":
            what = f"`{text(x)}` has a value in every lane, and `{name}` is one scalar"
            how = ["say which lane's: first_lane(x) or lane_read(x, k), of a VGPR value"]
            fail(ExprError, "lanes-into-scalar", what, help=how)
        self._note = f"{name} = {text(x)}"
        self.lower(x, to.reg, to.type)
        self._note = None

    def comment(self, line: str) -> None:
        """A comment line."""
        self._settle()
        self.items.append(("comment", line))

    def put_label(self, name: str, from_branches: bool = False) -> None:
        """Places a label."""
        self._at()
        self._label(name)

    def _label(self, name: str, conservative: bool = False) -> None:
        self._settle()
        self.items.append(("label", name, self._loc, conservative))

    def _flows(self) -> None:
        what = "control flow is not left out of a build"
        how = ["mark the instructions inside it, not the block around it"]
        fail(FlowError, "ablated-flow", what, help=how)

    def new_label(self, stem: str) -> str:
        """A label's name no other label has."""
        if self._open_classes and self.ablated():
            self._flows()
        self._labels += 1
        return f".L{stem}_{self._labels}"

    def nop(self, n: int = 0) -> None:
        """``s_nop n``."""
        self.emit(O.op("s.nop", n))

    def barrier(self, comment: str = "", abl=()) -> None:
        """Waits for every wave of the workgroup."""
        for op, args in self.target.barrier:
            self.emit(O.op(op, *args, comment=comment, abl=abl))
            comment = ""

    # --- Ablation, claims and needs

    @contextlib.contextmanager
    def ablatable(self, *classes):
        """The block's instructions are of these classes."""
        self._open_classes.append(classes)
        try:
            yield
        finally:
            self._open_classes.pop()

    def ablated(self, abl=()) -> bool:
        """Whether an instruction of these classes would be left out here."""
        return not self.ablate.isdisjoint((*abl, *(c for cs in self._open_classes for c in cs)))

    @_statement
    def _claim(self, kind: str, regs, why: str, lo=0, hi=0) -> None:
        if not why:
            fail(ScheduleError, "no-reason", f"{kind}(..) claims what no check can see: say why")
        self.items.append(("claim", kind, [x.reg[:3] for x in regs], lo, hi, self._loc, why))

    def uniform(self, *regs, why: str) -> None:
        """Claims that every wave holds the same in these registers."""
        self._claim("uniform", regs, why)

    def undefined(self, *regs, why: str) -> None:
        """Claims that nothing reads what these registers hold now."""
        self._claim("undefined", regs, why)

    def discard(self, reg, why: str) -> None:
        """Claims that the write before is not read on purpose."""
        self._claim("discard", (reg,), why)

    def assume(self, x, *, lo: int = 0, hi: int, why: str) -> None:
        """Claims that each dword of ``x`` is in ``lo .. hi``."""
        if not 0 <= lo <= hi < 1 << 32:
            fail(ScheduleError, "bad-range", f"assume lo={lo}, hi={hi}: a range of u32 values")
        self._claim("assume", (x,), why, lo, hi)

    def need(self, what: str, why: str, arg: str | None = None) -> None:
        """Asks something of the launch: ``co_resident``, or ``same_grid`` for an argument."""
        if what not in ("same_grid", "co_resident") or (arg is None) == (what == "same_grid"):
            how = ['need("co_resident", why)', 'need("same_grid", why, argument)']
            fail(ScheduleError, "bad-need", f"no launch honours {what!r} of {arg}", help=how)
        if what == "same_grid":
            self.needs.setdefault(what, {})[arg] = why
        else:
            self.needs[what] = why

    # --- Waits

    @_statement
    def wait(self, *what, left: int | None = None, tags=(), comment: str = "", abl=()) -> None:
        """Waits until what it names has landed."""
        things = list(_flat(what))
        if not comment and things and type(things[-1]) is str and things[-1] not in COUNTERS:
            comment = things.pop()
        regs, regions, counters = [], [], []
        for x in things:
            if isinstance(x, (TypedValue, Pointer)):
                regs.append(x.reg[:3])
            elif isinstance(x, Region):
                regions.append(x.number)
            elif isinstance(x, str) and x in COUNTERS:
                counters.append(x)
            else:
                how = ["a wait names values, LDS regions, counters or tags="]
                fail(ScheduleError, "bad-wait", f"nothing lands in {x!r}", notes=how)
        if left is not None and len(counters) != 1:
            fail(ScheduleError, "bad-wait", "left= is of one counter")
        if not (things or tags):
            fail(ScheduleError, "bad-wait", "the wait names nothing")
        if not self.ablated(abl):
            tags = [repr(t) for t in tags]
            self.items.append(("wait", regs, regions, tags, counters, left, self._loc, comment))

    # --- Branches

    def _settle(self) -> None:
        """Ends an open chain of arms: what comes next is on every path."""
        if self._left:
            left, self._left = self._left, None
            what = f"the loop {left._name} was left by a Python break or return"
            why = ["its body is recorded once, and its end was never reached"]
            how = ["it.break_when(c) leaves it when the kernel runs"]
            fail(
                FlowError, "loop-left", what, place=self.sites.place(left.loc), notes=why, help=how
            )
        chain, self._chain = self._chain, None
        if chain:
            if chain.skip:
                self._label(chain.skip)
            if chain.used:
                self._label(chain.end)

    def _branch(self, c, taken: bool, to: str, comment: str | None = None) -> None:
        """Goes to ``to`` when ``c`` is ``taken``."""
        if isinstance(c, Tree) and c.file == "s" and c.op == "not":
            self._branch(c.args[0], not taken, to, comment)
            return
        if isinstance(c, Tree) and c.file == "s" and c.op in ("and", "or"):
            a, b = c.args
            if (c.op == "or") == taken:
                self._branch(a, taken, to, comment)
                self._branch(b, taken, to)
                return
            over = self.new_label("over")
            self._branch(a, not taken, over, comment)
            self._branch(b, taken, to)
            self._label(over)
            return
        if isinstance(c, Ins):
            self.emit(c)
        elif isinstance(c, Expr) and type_of(c).sort == "lanes":
            self._note = comment or text(c)
            self.scc(c)
        else:
            fail(FlowError, "not-a-condition", f"{c!r} is no condition: a compare, any(c), all(c)")
        self.ins("s.cbranch.scc1" if taken else "s.cbranch.scc0", ((to, 0),))

    @contextlib.contextmanager
    def _block(self, stack: list, what):
        """A block of the author's, on a stack while it runs; what ends it is at its opening."""
        loc = self._loc
        stack.append(what)
        try:
            yield
        finally:
            stack.pop()
        self._settle()
        self._loc = loc

    def _around(self):
        """A block that some path goes around."""
        return self._block(self._path, next(self._numbers))

    @contextlib.contextmanager
    def _arm(self, chain: _Chain, c, holds: bool = True, comment: str | None = None):
        if c is not None:
            chain.skip = self.new_label(chain.name)
            self._branch(c, not holds, chain.skip, comment)
        with self._around():
            yield
        self._chain = chain
        if c is None:
            self._settle()

    @_statement
    def when(self, c, name: str = "if", comment: str | None = None, end: str | None = None):
        """Runs the block in the waves where the condition holds."""
        return self._arm(_Chain(name, end), c, True, comment)

    @_statement
    def unless(self, c, name: str = "if", comment: str | None = None, end: str | None = None):
        """Runs the block in the waves where the condition does not hold."""
        return self._arm(_Chain(name, end), c, False, comment)

    def elif_(self, c, comment: str | None = None):
        """Runs the block where no arm before it ran and the condition holds."""
        self._at()
        chain, self._chain = self._chain, None
        if chain is None:
            what = "no when or elif_ block ends right before this one"
            why = ["an instruction, a label or a comment between them ends the chain"]
            fail(FlowError, "no-arm-before", what, notes=why)
        chain.end = chain.end or self.new_label(f"{chain.name}_end")
        self.ins("s.branch", ((chain.end, 0),))
        self._label(chain.skip)
        chain.skip, chain.used = None, True
        return self._arm(chain, c, comment=comment)

    def otherwise(self):
        """Runs the block where no arm before it ran."""
        return self.elif_(None)

    @_statement
    def exit_when(self, c, to: str = "L_end", comment: str | None = None) -> None:
        """Goes to the label ``to`` when the condition holds."""
        self._branch(c, True, to, comment)

    # --- Loops

    @_statement
    def loop(
        self,
        n=None,
        *,
        until=None,
        i=None,
        start=0,
        peel: int = 0,
        end: str | None = None,
        name: str | None = None,
        conservative: bool = False,
    ):
        """A loop: of ``n`` trips, until a condition holds, or until a break.

        ``peel`` trips are written out before it.
        """
        name = name or ("loop" if n is not None else "until" if until is not None else "repeat")
        if n is not None and until is not None:
            fail(FlowError, "bad-loop", f"loop {name} has a count and a condition: one of them")
        if n is None and (i is not None or start != 0 or (peel and until is not None)):
            what = f"loop {name}: start=, i=, and peel= beside until=, are of a loop with a count"
            fail(FlowError, "bad-loop", what)
        trips = n - start if type(n) is int and type(start) is int else None
        if trips is not None and trips < 1:
            fail(FlowError, "bad-loop", f"loop {name} runs no trip: from {start} to {n}")
        it, top = _Loop(self, name, end), self.new_label(name)
        if n is not None:
            n = self.s.u32(n, name=f"{name}.n") if isinstance(n, Tree) else n
            it.i = self.s.u32(name=f"{name}.i") if i is None else i
            self.lower(start, it.i.reg, u32)
        maybe_none = n is not None and trips is None
        copies = peel if trips is None else min(peel, trips)
        for _ in range(copies):
            if maybe_none:
                self._branch(it.i < n, False, it.end())
            yield from self._trip(it)
        if copies != trips:
            if maybe_none:
                self._branch(it.i < n, False, it.end())
            self._label(top, conservative)
            yield from self._trip(it)
            if n is not None:
                self._branch(it.i < n, True, top)
            elif until is not None:
                self._branch(until, False, top)
            else:
                self.ins("s.branch", ((top, 0),))
        if it.used:
            self._label(it.end())

    def _trip(self, it: _Loop):
        with self._around():
            try:
                yield it
            except GeneratorExit:
                self._left = it
                raise
        if it.i is not None:
            self.salu("s.add.u32", it.i.reg, [it.i.reg, 1])

    # --- Lanes

    def _mask_temp(self) -> tuple:
        return self.temp("s", self.mask_type.dwords)

    def _lanes_where(self, c, last: bool):
        """The lanes where a region's condition holds: in VCC only if nothing is computed after."""
        if isinstance(c, Ins):
            self.emit(c)
            to = VCC if last else self._mask_temp()
            if c.args[0] == VCC:
                return self.mov(to, VCC)
            return self.salu(f"s.cselect.b{self.target.wave}", to, [-1, 0])
        if type(c) is int:
            return c - (c >> (self.target.wave - 1) << self.target.wave)
        if not isinstance(c, Expr) or type_of(c).sort != "lanes":
            how = ["a compare, a mask, or a constant with a bit a lane"]
            fail(ScheduleError, "not-a-condition", f"{c!r} is no lane condition", help=how)
        self._note = text(c)
        return self.lane_mask(c, VCC if last else None)

    def _narrow(self, conds: list, save, comment: str) -> None:
        """Leaves on the lanes where every condition holds."""
        masks = [self._lanes_where(c, k == len(conds) - 1) for k, c in enumerate(conds)]
        both = f"s.and.b{self.target.wave}"
        while len(masks) > (1 if save else 2):
            masks[:2] = [self.salu(both, self._mask_temp(), masks[:2])]
        self._note = comment or self._note
        if save:
            self.ins(f"s.and.saveexec.b{self.target.wave}", (save, masks[0]))
        elif len(masks) == 2:
            self.salu(both, EXEC, masks)
        else:
            self.mov(EXEC, masks[0])
        self.items.append(("enter", self._loc))

    @_statement
    @contextlib.contextmanager
    def lanes(self, *conds, save=None, skip: bool = False, comment: str = ""):
        """Runs the block in the lanes where every condition holds."""
        full = (1 << self.target.wave) - 1
        conds = [c for c in conds if c is not None and not (type(c) is int and c & full == full)]
        if not conds:
            yield
            return
        if save is None or type(save) is bool:
            save = self._mask_temp() if save or self._regions else None
        else:
            save = save.reg
        self._narrow(conds, save, comment)
        region = _Lanes(next(self._numbers), len(self._path))
        over = self.new_label("no_lane") if skip else None
        if skip:
            self.ins("s.cbranch.execz", ((over, 0),))
        with self._block(self._regions, region):
            yield
        if skip:
            self._label(over)
        self.items += [("leave", self._loc)] * region.depth
        self.ins(f"s.mov.b{self.target.wave}", (EXEC, save or -1), None, {"droppable": True})

    @_statement
    def narrow(self, c, comment: str = "") -> None:
        """Turns off, to the region's end, the lanes where the condition does not hold."""
        if not self._regions or self._regions[-1].path != len(self._path):
            what = "narrow(..) stands in no region's own block"
            why = ["the lanes left on must not depend on the path"]
            how = ["with b.lanes(c): opens a region of its own"]
            fail(FlowError, "narrow-place", what, notes=why, help=how)
        self._narrow([EXEC_LANES, c], None, comment)
        self._regions[-1].depth += 1

    @contextlib.contextmanager
    def raw_exec(self, why: str):
        """The block writes EXEC itself."""
        if not why:
            fail(ScheduleError, "no-reason", "raw_exec(..) turns checks off: say why")
        self._raw += 1
        try:
            yield
        finally:
            self._raw -= 1

    def scope(self) -> tuple:
        """Where a value made now is written: the blocks some path goes around, the regions."""
        return tuple(self._path), tuple(r.number for r in self._regions)

    # --- Waves

    def wave_index(self, reg: TypedValue, nwaves: int, by_wave: bool = False) -> None:
        """Says which SGPR holds the wave's number of ``nwaves`` in its workgroup."""
        self.wave_reg, self.nwaves, self.by_wave = reg, nwaves, by_wave

    @_statement
    @contextlib.contextmanager
    def waves(self, waves):
        """Runs the block in these waves of the workgroup, one after another in number."""
        waves, k = list(waves), self.entered
        if self.wave_reg is not None:
            at, n = self.wave_reg, self.nwaves
        elif k and k.wgsize:
            at, n = k.wave, -(-k.wgsize // self.target.wave)
        else:
            how = ["give the entry the size of the workgroup: b.entry(args, wgsize=256)"]
            how.append("or say which SGPR holds the wave's number: b.wave_index(reg, nwaves)")
            fail(FlowError, "no-wave-index", "nothing says how many waves there are", help=how)
        if not waves or waves != list(range(max(waves[0], 0), min(waves[-1] + 1, n))):
            why = [f"waves of one range, of the {n} in the workgroup"]
            fail(FlowError, "bad-waves", f"waves {waves} of {n}", notes=why)
        first, last = waves[0], waves[-1]
        others = (
            [("ne", "lg", first)] if first == last else [("lt", "lt", first), ("gt", "gt", last)]
        )
        over = self.new_label("waves")
        for how, name, w in others:
            gone = sum(1 << k for k in range(n) if getattr(operator, how)(k, w))
            if gone:
                self.salu(f"s.cmp.{name}.u32", None, [at.reg, w])
                self.ins("s.cbranch.scc1", ((over, 0),), None, {"waves": gone})
        with self._around():
            yield
        self._label(over)

    # --- Entry, LDS, matrix accumulators

    def entry(
        self, args: Args | None = None, *, wg: int = 1, preload: int = 0, wgsize: int | None = None
    ) -> Entry:
        """The kernel's entry: its arguments and the registers the hardware fills."""
        self._at()
        if self.entered:
            fail(ScheduleError, "bad-entry", "the kernel has its entry already")
        if wg not in (1, 2):
            fail(ScheduleError, "bad-entry", f"wg={wg}: a kernel reads 1 or 2 workgroup ids")
        self.entered = Entry(self, args or Args(), wg, preload, wgsize)
        return self.entered

    def lds(self, budget: int | None = None) -> Layout:
        """The kernel's LDS layout."""
        self._at()
        if self.layout:
            fail(MemError, "two-layouts", "the kernel has its LDS layout already: b.layout")
        self.layout = Layout(self, budget, self.sites.place(self._loc))
        return self.layout

    def mfma_acc(
        self,
        form: str,
        init=0,
        *,
        acc: str | None = None,
        name: str | None = None,
        at: int | None = None,
        same_as=None,
    ) -> TypedValue:
        """A lane's part of what a matrix instruction accumulates, by default in AGPRs."""
        shape = _MATRIX.match(form)
        if not shape:
            fail(FormError, "bad-form", f"no result in {form!r}", help=['"f32_16x16x32_bf16"'])
        ty, rows, cols, blocks = shape.groups()
        n = int(rows) * int(cols) * int(blocks or 1) // self.target.wave
        file = self.files[acc or ("a" if self.target.agprs else "v")]
        value = file.make({"f32": f32, "i32": i32, "f64": u64}[ty], n, name, at, same_as)
        if init is not None:
            for e in value:
                self.assign(e, init)
        return value

    def read_acc(
        self, x: TypedValue, *, dst: TypedValue | None = None, name: str | None = None
    ) -> TypedValue:
        """An accumulator's elements in VGPRs."""
        if dst is None:
            if x.file == "v":
                return x
            dst = self.v.make(x.type, x.n, name)
        for to, e in zip(dst, x, strict=True):
            self.assign(to, e)
        return dst

    # --- The end

    def record(self) -> dict:
        """Ends the kernel; what it asks of a launch, for the compiler."""
        self._settle()
        self.sites.forget_frames()
        k, lay, r = self.entered, self.layout, self.wave_reg
        regions = lay.regions.values() if lay else ()
        return {
            "args": k.args.records() if k else [],
            "kernarg": k.args.size if k else 0,
            "wgsize": (k and k.wgsize) or self.target.wave,
            "wg": k.wg if k else 1,
            "preload": k.preload if k else 0,
            "lds": lay.size if lay else 0,
            "regions": [
                {"name": r.name, "base": r.base, "size": r.size, "within": r.whole} for r in regions
            ],
            "layout": lay.table() if lay else [],
            "wave_reg": None if r is None else r.reg[:3],
            "by_wave": self.by_wave,
            "limits": self.limits,
            "ablated": bool(self.ablate),
            "needs": self.needs,
        }


EXEC_LANES = Named("exec")
_MATRIX = re.compile(r"(?:v_)?(?:mfma_)?([fi]\d+)_(\d+)x(\d+)x\d+(?:_(\d+)b)?_")


def _flat(xs):
    for x in xs:
        if isinstance(x, (list, tuple)):
            yield from _flat(x)
        else:
            yield x


@dataclass
class _Lanes:
    """A lane region: its number, the blocks around it, how often EXEC was narrowed."""

    number: int
    path: int
    depth: int = 1


@dataclass
class _Chain:
    """The arms of one branch: the next arm's label, and the label after them all."""

    name: str
    end: str | None
    skip: str | None = None
    used: bool = False


class _Loop:
    """A loop, to the author: its index and the ways out."""

    def __init__(self, b: Builder, name: str, end: str | None):
        self._b, self._name, self._end = b, name, end
        self.i: TypedValue | None = None
        self.loc = b._loc
        self.used = False

    def end(self) -> str:
        """The label after the loop."""
        self._end = self._end or self._b.new_label(f"{self._name}_end")
        self.used = True
        return self._end

    def break_when(self, c, comment: str | None = None) -> None:
        """Leaves the loop when the condition holds."""
        self._b.exit_when(c, self.end(), comment)


class Ranked(tuple):
    """Every rank's pointer, and ``own``: this rank's."""

    own: TypedValue


class Entry:
    """The registers the hardware fills, and the arguments."""

    def __init__(self, b: Builder, args: Args, wg: int, preload: int, wgsize: int | None):
        self._b, self.args, self.wg, self.wgsize = b, args, wg, wgsize
        self._made: dict = {}
        """What was made once, by name, and the path it was made on."""
        self.karg = b.s.make(ptr, 1, "karg", at=0)
        self.preload, room = 0, min(preload, b.target.preload)
        for a in sorted(args.records(), key=lambda a: a["offset"]):
            end = self.preload + a["bytes"] // 4
            if a["offset"] != 4 * self.preload or end > room:
                break
            self._hold([a], at=2 + self.preload)
            self.preload = end
        ids = []
        for k, name in enumerate(("wgid", "wgid_y")[:wg]):
            in_ttmp = b.target.wgids
            v = b.s.make(u32, 1, name, at=None if in_ttmp else 2 + self.preload + k)
            if in_ttmp:
                b._note = name
                b.ins("s.mov.b32", (v.reg, (in_ttmp[k], 0)), None, {"droppable": True})
            ids.append(v)
        self.wgid, self.wgid_y = (*ids, None)[:2]
        self.tid = b.v.make(u32, 1, "tid", at=0)

    def _have(self, name: str) -> bool:
        """Whether every path to here made it."""
        path = self._made.get(name, (None, None))[1]
        return path is not None and self._b._path[: len(path)] == path

    def _once(self, name: str, make):
        if not self._have(name):
            self._made[name] = make(), list(self._b._path)
        return self._made[name][0]

    @property
    def lane(self) -> TypedValue:
        """The lane's number in its wave."""
        b, wave = self._b, self._b.target.wave
        if self.wgsize == wave:
            return self.tid

        def make():
            return b.v.u32(self.tid & (wave - 1), name="lane")

        return make() if b._regions else self._once("the lane", make)

    @property
    def wave(self):
        """The wave's number in its workgroup, a scalar."""
        b, wave = self._b, self._b.target.wave
        if self.wgsize == wave:
            return 0

        def make():
            return b.s.u32(first_lane(self.tid) >> (wave.bit_length() - 1), name="wave")

        return self._once("the wave", make)

    def _record(self, name: str):
        if name not in self.args:
            have = [f"its arguments: {', '.join(self.args) or 'none'}"]
            what = f"the kernel has no argument {name!r}"
            fail(ScheduleError, "no-argument", what, notes=have)
        return self.args[name]

    def load(self, *names: str, comment: str = "") -> list:
        """The named arguments, or all of them, loaded into SGPRs."""
        wanted = [self._record(n) for n in dict.fromkeys(names or self.args)]
        missing = [a for a in wanted if not self._have(a["name"])]
        missing.sort(key=lambda a: a["offset"])
        while missing:
            args = _together(missing)
            del missing[: len(args)]
            held, said = self._hold(args), comment or ", ".join(a["name"] for a in args)
            at = 0
            while at < held.n:
                n = 1 << min((held.n - at).bit_length() - 1, 4)
                self._load(held[at : at + n], args[0]["offset"] + 4 * at, said)
                at += n
        return [self._made[n][0] for n in names or self.args.own()]

    def load_rank(self, name: str, d, comment: str = "") -> TypedValue:
        """Rank ``d``'s pointer of an argument that has one for each."""
        a = self._record(name)
        if not a["ranks"]:
            fail(ScheduleError, "no-argument", f"{name!r} is no mapped or peers argument")
        p = self._b.s.ptr(name=f"{name}_d")
        self._load(p, plus(a["offset"], d * 8), comment)
        return p

    def _load(self, to: TypedValue, offset, comment: str) -> None:
        load = O.s_load(to, self.karg, offset, comment=comment)
        load.extra = {"auto": True}
        self._b.emit(load)

    def _hold(self, args: list, at: int | None = None) -> TypedValue:
        """Registers for arguments next to one another, each argument a view of them."""
        b, start = self._b, args[0]["offset"]
        n = (args[-1]["offset"] + args[-1]["bytes"] - start) // 4
        held = b.s.make(u32, n, args[0]["name"], at)
        names = tuple(a["name"] for a in args for _ in range(a["bytes"] // 4))
        b.values[-1] = (*b.values[-1][:-1], names)
        for a in args:
            self._made[a["name"]] = self._view(held, a, start), list(b._path)
        return held

    def _view(self, held: TypedValue, a: dict, start: int):
        name, ty, first = a["name"], ARGUMENTS[a["kind"]], (a["offset"] - start) // 4

        def view(k, name):
            reg = (held.reg[0], first + k * ty.dwords, ty.dwords, 0)
            return TypedValue(self._b, "s", ty, 1, name, reg, a["divisor"])

        if not a["ranks"]:
            return view(0, name)
        ranks = Ranked(view(q, f"{name}[{q}]") for q in range(a["ranks"]))
        ranks.own = view(a["ranks"], f"{name}.own")
        return ranks


ARGUMENTS = {t.name: t for t in (u32, i32, f32, u64, ptr)}


def _together(args: list) -> list:
    """The first arguments the widest load covers: adjacent, each aligned in it."""
    start = end = args[0]["offset"]
    n = 1
    for k, a in enumerate(args):
        if a["offset"] != end or (end - start) % min(a["bytes"], 8):
            break
        end += a["bytes"]
        if end - start in (4, 8, 16, 32, 64):
            n = k + 1
    return args[:n]


def _emitted(make):
    """The Builder's method for an instruction ``O`` makes."""

    @functools.wraps(make)
    def method(self, *args, **more) -> None:
        self.emit(make(O, *args, **more))

    return method


for _name, _make in vars(Memory).items():
    if not _name.startswith("_"):
        setattr(Builder, _name, _emitted(_make))

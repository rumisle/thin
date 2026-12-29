"""The Builder: records a kernel as its body runs."""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass

from thin.dsl.expr import Expr, Named, Tree, file_of, first_lane, text, type_of
from thin.dsl.lds import Layout, Pointer, Region, plus
from thin.dsl.lower import EXEC, VCC, Lowering
from thin.dsl.ops import Counter, Ins, O
from thin.dsl.types import Args, f32, i32, mask, mask32, ptr, u32, u64
from thin.dsl.values import RegFile, TypedValue
from thin.errors import ExprError, FlowError, FormError, MemError, ScheduleError, Sites, fail
from thin.target import target

COUNTERS = {"load", "store", "ds", "km", "vm", "lgkm", "smem"}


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
        self._raw = self._labels = self._blocks = 0
        self._path: list[int] = []
        """The blocks being recorded that some wave may not run."""
        self._regions: list[_Lanes] = []
        self._chain: _Chain | None = None
        self._left: _Loop | None = None
        self._loads = False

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
            return
        args, fields, note, extra = x.args, x.fields, x.comment, x.extra
        if x.late:
            args, fields, note, more = x.late(self, x)
            extra = {**(extra or {}), **more} if more else extra
        self._note = note
        self.ins(x.op, tuple(args), fields, extra)

    def temp(self, file: str, dwords: int = 1) -> tuple:
        """Registers of the Builder's own."""
        self.values.append((file, dwords, 2 if dwords == 2 else 1, None, None, "t"))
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
        t, name = type_of(x), to.name
        if to.n != 1:
            fail(
                ExprError,
                "many-elements",
                f"a statement writes one element, and `{name}` is {to.n}",
                help=[f"for e in {name}: e[...] = .."],
            )
        if to.type.sort == "lanes":
            if t is None or t.sort != "lanes":
                fail(ExprError, "mixed-types", f"`{name}` is a mask, and `{text(x)}` no condition")
        elif t is not None and t is not to.type and not t.sort == to.type.sort == "wide":
            how = "select(c, 1, 0)" if t.sort == "lanes" else f"{to.type}(..) reads its bits as one"
            fail(
                ExprError,
                "mixed-types",
                f"`{text(x)}` is {t}, and `{name}` is {to.type}",
                help=[how],
            )
        elif to.file == "s" and file_of(x) == "v":
            fail(
                ExprError,
                "lanes-into-scalar",
                f"`{text(x)}` has a value in every lane, and `{name}` is one scalar",
                help=["say which lane's: first_lane(x) or lane_read(x, k), of a VGPR value"],
            )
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

    def new_label(self, stem: str) -> str:
        """A label's name no other label has."""
        if self._open_classes and self.ablated():
            fail(
                FlowError,
                "ablated-flow",
                "control flow is not left out of a build",
                help=["mark the instructions inside it, not the block around it"],
            )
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

    def _claim(self, kind: str, regs, why: str, lo=0, hi=0) -> None:
        if not why:
            fail(ScheduleError, "no-reason", f"{kind}(..) claims what no check can see: say why")
        self._at()
        self._settle()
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
        if what == "same_grid":
            self.needs.setdefault(what, {})[arg] = why
        else:
            self.needs[what] = why

    # --- Waits

    def wait(self, *what, left: int | None = None, tags=(), comment: str = "", abl=()) -> None:
        """Waits until what it names has landed."""
        self._at()
        self._settle()
        things = list(_flat(what))
        if things and type(things[-1]) is str and things[-1] not in COUNTERS:
            if comment:
                fail(ScheduleError, "bad-wait", "the wait has two comments")
            comment = things.pop()
        regs, regions, counters = [], [], []
        for x in things:
            if isinstance(x, (TypedValue, Pointer)):
                regs.append(x.reg[:3])
            elif isinstance(x, Region):
                regions.append(x.number)
            elif isinstance(x, Counter) or x in COUNTERS:
                counters.append(str(x))
            else:
                fail(
                    ScheduleError,
                    "bad-wait",
                    f"nothing lands in {x!r}",
                    notes=["a wait names values, LDS regions, counters or tags="],
                )
        if not (things or tags) or (left is not None and len(counters) != 1):
            fail(
                ScheduleError,
                "bad-wait",
                "the wait names nothing" if left is None else "left= is of one counter",
            )
        if not self.ablated(abl):
            tags = tuple(repr(t) for t in tags)
            self._wait(regs, regions, tags, counters, left, comment)

    def _wait(self, regs, regions, tags, counters, left, comment) -> None:
        self.items.append(("wait", regs, regions, tags, counters, left, self._loc, comment))

    # --- Branches

    def _settle(self) -> None:
        """Ends an open chain of arms: what comes next is on every path."""
        if self._left:
            left, self._left = self._left, None
            fail(
                FlowError,
                "loop-left",
                f"the loop {left._name} was left by a Python break or return",
                place=self.sites.place(left.loc),
                notes=["its body is recorded once, and its end was never reached"],
                help=["it.break_when(c) leaves it when the kernel runs"],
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
    def _block(self):
        """A block that some path goes around."""
        self._blocks += 1
        self._path.append(self._blocks)
        try:
            yield
        finally:
            self._path.pop()

    @contextlib.contextmanager
    def _arm(self, chain: _Chain, c, holds: bool, comment):
        if c is not None:
            chain.skip = self.new_label(chain.name)
            self._branch(c, not holds, chain.skip, comment)
        with self._block():
            yield
        self._at()
        self._settle()
        self._chain = chain
        if c is None:
            self._settle()

    @contextlib.contextmanager
    def when(self, c, name: str = "if", comment: str | None = None, end: str | None = None):
        """Runs the block in the waves where the condition holds."""
        self._at()
        self._settle()
        with self._arm(_Chain(name, end), c, True, comment):
            yield

    @contextlib.contextmanager
    def unless(self, c, name: str = "if", comment: str | None = None, end: str | None = None):
        """Runs the block in the waves where the condition does not hold."""
        self._at()
        self._settle()
        with self._arm(_Chain(name, end), c, False, comment):
            yield

    @contextlib.contextmanager
    def _another(self, c, comment=None):
        self._at()
        chain, self._chain = self._chain, None
        if chain is None:
            fail(
                FlowError,
                "no-arm-before",
                "no when or elif_ block ends right before this one",
                notes=["an instruction, a label or a comment between them ends the chain"],
            )
        if chain.end is None:
            chain.end = self.new_label(f"{chain.name}_end")
        self.ins("s.branch", ((chain.end, 0),))
        self._label(chain.skip)
        chain.skip, chain.used = None, True
        with self._arm(chain, c, True, comment):
            yield

    def elif_(self, c, comment: str | None = None):
        """Runs the block where no arm before it ran and the condition holds."""
        return self._another(c, comment)

    def otherwise(self):
        """Runs the block where no arm before it ran."""
        return self._another(None)

    def exit_when(self, c, to: str = "L_end", comment: str | None = None) -> None:
        """Goes to the label ``to`` when the condition holds."""
        self._at()
        self._settle()
        self._branch(c, True, to, comment)

    # --- Loops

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
        self._at()
        self._settle()
        name = name or ("loop" if n is not None else "until" if until is not None else "repeat")
        if n is not None and until is not None:
            fail(FlowError, "bad-loop", f"loop {name} has a count and a condition: one of them")
        if type(n) is int and type(start) is int and n <= start:
            fail(FlowError, "bad-loop", f"loop {name} runs no trip: from {start} to {n}")
        it = _Loop(self, name, end)
        if n is not None:
            n = self.s.u32(n, name=f"{name}.n") if isinstance(n, Tree) else n
            it.i = self.s.u32(name=f"{name}.i") if i is None else i
            self.lower(start, it.i.reg, u32)
        counted = type(n) is not int or type(start) is not int
        for _ in range(peel):
            if n is not None:
                self._branch(it.i < n, False, it.end())
            yield from self._trip(it)
        if n is not None and (counted or peel):
            self._branch(it.i < n, False, it.end())
        if self._loads:
            self._wait([], [], ("auto",), [], None, f"the arguments, before the loop {name}")
        top = self.new_label(name)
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
        with self._block():
            try:
                yield it
            except GeneratorExit:
                self._left = it
                raise
        self._at()
        self._settle()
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
            fail(
                ScheduleError,
                "not-a-condition",
                f"{c!r} is no lane condition",
                help=["a compare, a mask, or a constant with a bit a lane"],
            )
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

    @contextlib.contextmanager
    def lanes(self, *conds, save=None, skip: bool = False, comment: str = ""):
        """Runs the block in the lanes where every condition holds."""
        self._at()
        self._settle()
        full = (1 << self.target.wave) - 1
        conds = [c for c in conds if c is not None and not (type(c) is int and c & full == full)]
        if not conds:
            yield
            return
        if save is None or save is False:
            save = bool(self._regions)
        save = self._mask_temp() if save is True else save.reg if save else None
        self._narrow(conds, save, comment)
        self._blocks += 1
        region = _Lanes(self._blocks, len(self._path))
        self._regions.append(region)
        over = self.new_label("no_lane") if skip else None
        if skip:
            self.ins("s.cbranch.execz", ((over, 0),))
        try:
            yield
        finally:
            self._regions.pop()
        self._at()
        self._settle()
        if skip:
            self._label(over)
        self.items += [("leave", self._loc)] * region.depth
        self.ins(f"s.mov.b{self.target.wave}", (EXEC, save or -1), None, {"droppable": True})

    def narrow(self, c, comment: str = "") -> None:
        """Turns off, to the region's end, the lanes where the condition does not hold."""
        self._at()
        self._settle()
        if not self._regions or self._regions[-1].path != len(self._path):
            fail(
                FlowError,
                "narrow-place",
                "narrow(..) stands in no region's own block",
                notes=["the lanes left on must not depend on the path"],
                help=["with b.lanes(c): opens a region of its own"],
            )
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

    @contextlib.contextmanager
    def waves(self, waves):
        """Runs the block in these waves of the workgroup, one after another in number."""
        self._at()
        self._settle()
        waves, n = list(waves), self.nwaves
        if (
            not waves
            or waves != list(range(waves[0], waves[0] + len(waves)))
            or not (waves[0] >= 0 and waves[-1] < n)
        ):
            fail(
                FlowError,
                "bad-waves",
                f"waves {waves} of {n}",
                notes=["waves of one range, of the number b.wave_index(..) said"],
            )
        first, last = waves[0], waves[-1]
        skips = [("lt", first, range(first)), ("gt", last, range(last + 1, n))]
        if first == last:
            skips = [("lg", first, [w for w in range(n) if w != first])]
        over = self.new_label("waves")
        for how, w, out in skips:
            if len(out):
                self.salu(f"s.cmp.{how}.u32", None, [self.wave_reg.reg, w])
                taken = {"waves": sum(1 << w for w in out)}
                self.ins("s.cbranch.scc1", ((over, 0),), None, taken)
        with self._block():
            yield
        self._at()
        self._label(over)

    # --- Entry, LDS, matrix accumulators

    def entry(
        self, args: Args | None = None, *, wg: int = 1, preload: int = 0, wgsize: int | None = None
    ) -> Entry:
        """The kernel's entry: its arguments and the registers the hardware fills."""
        self._at()
        if self.entered or wg not in (1, 2):
            what = "has its entry already" if self.entered else f"reads {wg} workgroup ids"
            fail(ScheduleError, "bad-entry", f"the kernel {what}")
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
                (r.name, r.base, r.size, [r.parent.name] if r.parent else []) for r in regions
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
        self.karg = b.s.make(ptr, 1, "karg", at=0)
        self.preload = 0
        for a in sorted(args.records(), key=lambda a: a["offset"]):
            dwords = a["bytes"] // 4
            if a["offset"] != 4 * self.preload:
                break
            if self.preload + dwords > min(preload, b.target.preload):
                break
            held = b.s.make(u32, dwords, a["name"], at=2 + self.preload)
            self._made[a["name"]] = self._argument(held, a, 0), ()
            self.preload += dwords
        ids = []
        for k, name in enumerate(("wgid", "wgid_y")[:wg]):
            if b.target.wgids:
                v = b.s.make(u32, 1, name)
                b.ins("s.mov.b32", (v.reg, (b.target.wgids[k], 0)), None, {"droppable": True})
            else:
                v = b.s.make(u32, 1, name, at=2 + self.preload + k)
            ids.append(v)
        self.wgid, self.wgid_y = (*ids, None)[:2]
        self.tid = b.v.make(u32, 1, "tid", at=0)

    def _once(self, key: str, make):
        """What ``make`` gave where every path to here ran it, or gives now."""
        value, where = self._made.get(key, (None, None))
        if value is None or self._b._path[: len(where)] != list(where):
            value = make()
            self._made[key] = value, tuple(self._b._path)
        return value

    @property
    def lane(self) -> TypedValue:
        """The lane's number in its wave."""
        b, wave = self._b, self._b.target.wave
        if self.wgsize == wave:
            return self.tid
        if b._regions:
            return b.v.u32(self.tid & (wave - 1), name="lane")
        return self._once("the lane", lambda: b.v.u32(self.tid & (wave - 1), name="lane"))

    @property
    def wave(self):
        """The wave's number in its workgroup, a scalar."""
        b, wave = self._b, self._b.target.wave
        if self.wgsize == wave:
            return 0

        def make():
            w = b.s.u32(first_lane(self.tid) >> (wave.bit_length() - 1), name="wave")
            if b.wave_reg is None and self.wgsize:
                b.wave_index(w, self.wgsize // wave)
            return w

        return self._once("the wave", make)

    def load(self, *names: str, comment: str = "") -> list:
        """The named arguments, or all of them, loaded into SGPRs."""
        b, wanted = self._b, names or self.args.names()
        for n in wanted:
            if n not in self.args:
                have = ", ".join(self.args) or "none"
                fail(
                    ScheduleError,
                    "no-argument",
                    f"the kernel has no argument {n!r}",
                    notes=[f"its arguments: {have}"],
                )
        b._at()
        path = b._path
        missing = [
            self.args[n]
            for n in dict.fromkeys(wanted)
            if n not in self._made or path[: len(self._made[n][1])] != list(self._made[n][1])
        ]
        missing.sort(key=lambda a: a["offset"])
        while missing:
            together = _together(missing)
            del missing[: len(together)]
            self._fetch(together, comment or ", ".join(a["name"] for a in together))
        return [self._made[n][0] for n in names or self.args.own()]

    def _fetch(self, args: list, comment: str) -> None:
        b, start = self._b, args[0]["offset"]
        size = args[-1]["offset"] + args[-1]["bytes"] - start
        held = b.s.make(u32, size // 4, args[0]["name"] if len(args) == 1 else "args")
        at = 0
        while at < size:
            piece = 1 << min((size - at).bit_length() - 1, 6)
            reg = (held.reg[0], at // 4, piece // 4, 0)
            b._note = comment
            args_ = reg, self.karg.reg, start + at
            b.ins(f"s.load.b{8 * piece}", args_, None, {"auto": True})
            at += piece
        b._loads = True
        for a in args:
            view = self._argument(held, a, (a["offset"] - start) // 4)
            self._made[a["name"]] = view, tuple(b._path)

    def _argument(self, held: TypedValue, a: dict, at: int):
        """The argument's view of the registers that hold it."""

        def view(ty, at, name, divisor=False):
            reg = (held.reg[0], at, ty.dwords, 0)
            return TypedValue(self._b, "s", ty, 1, name, reg, divisor)

        name, ty = a["name"], ARGUMENTS[a["kind"]]
        if a["ranks"]:
            ranks = Ranked(view(ty, at + 2 * q, f"{name}[{q}]") for q in range(a["ranks"]))
            ranks.own = view(ty, at + 2 * a["ranks"], f"{name}.own")
            return ranks
        return view(ty, at, name, a["divisor"])

    def load_rank(self, name: str, d, comment: str = "") -> TypedValue:
        """Rank ``d``'s pointer of an argument that has one for each."""
        b = self._b
        if not (name in self.args and self.args[name]["ranks"]):
            fail(ScheduleError, "no-argument", f"{name!r} is no mapped or peers argument")
        p = b.s.ptr(name=f"{name}_d")
        load = O.s_load(p, self.karg, plus(self.args[name]["offset"], d * 8), comment=comment)
        load.extra = {"auto": True}
        b.emit(load)
        b._loads = True
        return p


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

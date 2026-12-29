"""mk: a megakernel - stages run in order by one launch of a resident grid (gfx1201).

A kernel runs its stages on WGS workgroups of W lanes, every one resident at once (they wait on
each other). Each stage declares what it reads and writes; the build derives at each stage
boundary the weakest wait that orders the writes the next stage reads:

  none   it reads nothing written since the waits it needed (k after q: both read xn)
  local  it reads only what its own workgroup wrote (a vector every workgroup writes whole)
  group  it reads rows a few workgroups wrote: it polls their flags (attention: its head's q, k, v)
  full   it reads rows of every workgroup: it polls every flag

A flag is a tagged slot (thin.lib.xwg) a workgroup publishes once its stores are acked; polls are
bounded, and a workgroup that leaves one counts it into err[0]: nonzero means the grid was not
resident, and the outputs are not to be trusted. The occupancy check (check()) holds the grid on an
idle GPU; other work on it can take slots: with a display driven by the same GPU, about one
batch-8 gpt-oss step in 3000 had its highest workgroups start ~4 s late (after the others' polls
left), measured.

A stage's prologue (its loads that wait on nothing: a GEMV's first weights) is issued at the
boundary before it, ahead of the boundary's poll. The register budget is the grid's: build() gives
the Builder the VGPRs that let WGS workgroups of W lanes share the GPU's SIMDs, and check() refuses
a compiled kernel whose occupancy does not hold the grid.

Covers. A writer: All() - every workgroup writes the whole buffer (the same bits); Rows(unit,
first, count) - workgroup first + i writes the units i, i + count, ... of `unit` rows; Mail(n) - n
values put in mailboxes (a value and its launch's tag in one store), which a reader polls itself
(no wait at the boundary: one round trip). A reader: Whole() - all of it; Span(a, shift, c,
length, first, count) - workgroup first + i (i < count) reads rows a (i >> shift) + c .. + length.

A dynamic stage (dynamic = True: what it loads depends on data, an MoE's experts) issues its
prologue after the boundary's wait, not ahead of it.

Gemv is the GEMM family's skinny body (gemm.skinny.Body) as a stage; a subclass of its split
(Gemv.split) takes Body's hooks: map_unit (a virtual matrix's row groups) and store.

Laps (build(laps=True)): each workgroup's wave 0 clocks every stage's work and its boundary's wait
(thin.lib.laps); lap_report gives them per stage. compile() builds with instruction prefetches and
checks. The models: mk.llama (Llama 3.2 1B) and
mk.gptoss (gpt-oss-20b), from their GGUF files (mk.gguf).
"""

from dataclasses import dataclass

from examples.gfx1201.gemm import model, skinny
from thin import KernelDef
from thin.dsl import Args, Counter, O, ptr, select, u32
from thin.dsl import max as vmax
from thin.dsl import min as vmin
from thin.lib import xwg

WGS, W = skinny.WGS, 256  # workgroups (4 a WGP), lanes a workgroup (8 waves)
SIMDS_A_WGP = 4
SPIN = 1 << 22  # poll rounds before a workgroup leaves a wait (and counts it)
STORE = Counter("store")
KINDS = ("none", "local", "group", "full")


# ---- covers ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class All:
    """Every workgroup writes the whole buffer (the same bits)."""


@dataclass(frozen=True)
class Rows:
    """Workgroup first + i writes the units i, i + count, ... (unit rows each)."""

    unit: int
    first: int = 0
    count: int = WGS


@dataclass(frozen=True)
class Mail:
    """n values in mailboxes: a reader polls them itself."""

    n: int


@dataclass(frozen=True)
class Whole:
    """A reader of all of the buffer."""


@dataclass(frozen=True)
class Span:
    """Workgroup first + i (i < count) reads rows a (i >> shift) + c .. + length."""

    a: int
    shift: int = 0
    c: int = 0
    length: int = 0
    first: int = 0
    count: int = WGS


def need(read, wrote):
    """The wait a read needs after a write: (kind, producers); a group's (lo, n, first, count)."""
    if isinstance(wrote, All):
        return "local", None
    if isinstance(wrote, Mail):
        return "none", None
    if isinstance(read, Whole):
        return "full", None
    u = wrote.unit
    assert read.a % u == 0 and read.c % u == 0 and read.length % u == 0, (read, wrote)
    n = read.length // u
    if n >= wrote.count:
        return "full", None
    assert wrote.count & (wrote.count - 1) == 0, "Rows.count a power of 2"

    def lo(i):  # (i: the reader's index, a scalar expression)
        first_unit = (i >> read.shift) * (read.a // u) + read.c // u
        return wrote.first + (first_unit & (wrote.count - 1))

    return "group", (lo, n, read.first, read.count)


# ---- stages ------------------------------------------------------------------------------------


class Stage:
    """A stage: its arguments, LDS, setup, prologue (loads that wait on nothing) and work.

    reads and writes: buffer name -> cover. mails: the mailboxes it puts (self.mail at begin: the
    kernel's MailBox, every stage's by name).
    """

    name = "stage"
    reads: dict = {}  # noqa: RUF012 (a subclass's instance sets its own)
    writes: dict = {}  # noqa: RUF012
    dynamic = False
    mails = 0

    def fields(self):
        """Its own arguments: name -> kind."""
        return {}

    def declare(self, lds):
        """Its LDS regions (an Lds: declared before any stage's code)."""

    def begin(self, b, kern):
        """Its setup: the Builder and the kernel's entry, before any stage's code."""
        self.b, self.kern = b, kern

    def prologue(self):
        """Its loads that wait on nothing (at the boundary before it)."""

    def main(self, b, kern):
        """Its work."""
        raise NotImplementedError


class Lds:
    """Every stage's LDS regions, declared up front; one region a name and shape, shared."""

    def __init__(self, lds):
        self._l, self._made = lds, {}

    def region(self, name, *a, **kw):
        """The region of this name and shape (made once)."""
        key = (name, repr(a), repr(sorted(kw.items())))
        if key not in self._made:
            self._made[key] = self._l.region(f"{name}{len(self._made)}", *a, **kw)
        return self._made[key]


class MailBox:
    """The kernel's mailboxes: a 16-byte piece each (3 payload dwords, the launch's tag)."""

    def __init__(self, xs, base):
        self.xs, self.base = xs, base  # (base: stage name -> its first mailbox)

    def put(self, owner, i, words, lanes):
        """Mailbox i of stage `owner`: words (up to 3 u32 values) from the lanes `lanes`."""
        w = self.xs.piece()
        for j in range(3):  # (the payload's unused words written too: the piece is stored whole)
            w[j] = words[j] if j < len(words) else 0
        self.xs.put(self.base[owner] + i, 0, w, lanes=lanes)

    def get(self, owner, idx, lanes, spin=SPIN):
        """Each lane's mailbox base[owner] + idx (a vector) once its tag is this launch's.

        Returns (words, arrived).
        """
        reads = [(idx + self.base[owner], 0, lanes)]
        vals, arrived = self.xs.poll(reads, spin=spin, on_timeout="leave")
        return vals[0], arrived


# ---- the GEMV stage (the GEMM family's skinny body) --------------------------------------------


class _Split(skinny.Body):
    """The skinny body as a stage.

    prologue: setup on mk's grid and the first unit's W (ahead of the boundary's wait); main: its
    A and the walk. A subclass's map_unit / store: a custom walk or store (skinny.Body's hooks).
    """

    def prologue(self):
        self.setup(grid=WGS)
        self.prefetch()

    def main(self):
        self.run()

    def claims(self):
        """The stage's counter in `claims`, or None."""
        if self.stage.claim is None:
            return None
        (base,) = self.kern.load("claims")
        return base, 4 * self.stage.claim


class Gemv(Stage):
    """d = a W^T (+ r) by the skinny body of build parameters bp.

    N rows in units of the layout's row groups, on workgroups first .. first + units (all WGS if
    units >= WGS); a workgroup past its units still fetches the nearest's first W (so the prologue
    needs no branch) and waits it out. m > 1: A's rows (an argument m_<name>). claim: the index of
    its counter in the buffer `claims` (zeroed before it runs): a claimed walk (skinny.Body.claims),
    each workgroup's units past its first claimed as it goes.
    """

    split = None  # (a _Split subclass: a custom walk or store)

    def __init__(self, name, bp, a, d, n, r=None, first=0, m=1, claim=None):
        self.name, self.bp, self.a, self.d, self.r, self.first, self.m = name, bp, a, d, r, first, m
        self.claim = claim
        self.parts = skinny.body_parts(**dict(bp))
        lay = self.parts.lay
        assert lay.wgs >= min(WGS, n // lay.rows), (name, lay.wgs)
        assert lay.waves * 32 == W, (name, lay.waves)
        self.units = n // lay.rows
        out_rows = lay.rows // 2 if self.parts.epilogue.glu else lay.rows
        self.reads = {a: Whole()} | ({r: Whole()} if r else {})
        self.writes = {d: Rows(out_rows, first, min(self.units, WGS))}

    def fields(self):
        """Its weight planes (<plane>_<name>), n_<name> and m_<name> (m > 1)."""
        own = [n for n in self.parts.names if n not in ("A", "D", "R")]
        rows = self.parts.lay.rows
        out = {f"{n}_{self.name}": ptr for n in own}
        out[f"n_{self.name}"] = u32.within(rows, 1 << 22).multiple_of(rows)
        if self.m > 1:
            out[f"m_{self.name}"] = u32.within(self.m, self.m)
        if self.claim is not None:
            out["claims"] = ptr
        return out

    def declare(self, lds):
        """The waves' partial sums (and a claimed walk's ring of units)."""
        lay = self.parts.lay
        lds.region("part", (lay.waves, lay.w_blocks * lay.a_blocks * 2, 32), "b128")
        if self.claim is not None:
            lds.region("claims", (4,), "b32")

    def begin(self, b, kern):
        """The body, on an entry that renames its arguments and clamps the workgroup index."""
        self.b, self.kern = b, kern
        ren = {n: f"{n}_{self.name}" for n in self.parts.names}
        ren |= {"A": self.a, "D": self.d, "n": f"n_{self.name}"}
        if self.m > 1:
            ren["m"] = f"m_{self.name}"
        if self.r:
            ren["R"] = self.r
        self.st = (self.split or _Split)(b, _Entry(kern, ren, self), self.parts)
        self.st.stage = self

    def prologue(self):
        """The first unit's W."""
        self.st.prologue()

    def main(self, b, kern):
        """A, the walk and the stores."""
        if self.units >= WGS:
            self.st.main()
        else:
            rel = b.s.u32(kern.wgid - self.first, name=f"{self.name}_rel")  # (below first: wraps)
            with b.when(rel < self.units, name=f"{self.name}_main"):
                self.st.main()
        b.wait(O.VM, comment=f"{self.name}: its last fetch (past its end), a skipper's first W")


class _Entry:
    """A Gemv's view of the kernel's entry: its own argument names, its workgroup index.

    The index is clamped into first .. first + units - 1 (a workgroup past them repeats the last).
    """

    def __init__(self, kern, ren, gemv):
        self._kern, self._ren = kern, ren
        self._lo, self._hi = gemv.first, gemv.first + gemv.units - 1
        self._clamp = gemv.units < WGS

    @property
    def wgid(self):
        """The workgroup's unit index."""
        k = self._kern
        return vmin(vmax(k.wgid, self._lo), self._hi) - self._lo if self._clamp else k.wgid

    def load(self, *names):
        """The arguments of these names (the stage's own renamed)."""
        return self._kern.load(*[self._ren.get(n, n) for n in names])

    def __getattr__(self, a):
        return getattr(self._kern, a)


# ---- the kernel --------------------------------------------------------------------------------


SIMD_VGPRS, VGPR_GRANULE = 1536, 24  # a SIMD's, for each lane, and how many it allots at once


def vgpr_budget(wgs=WGS, w=W):
    """The VGPRs a wave may hold so that wgs workgroups of w lanes are resident at once."""
    per_simd = -(-wgs * (w // 32) // (model.WGPS * SIMDS_A_WGP))
    return min(256, SIMD_VGPRS // per_simd // VGPR_GRANULE * VGPR_GRANULE)


def plan(stages):
    """Each boundary's wait (after stage i, before i + 1): (kind, [group producers])."""
    pending = {}  # buffer -> (writer cover, satisfied kinds)
    waits = []
    for i, st in enumerate(stages):
        if i:
            kind, groups = "none", []
            for buf, cov in st.reads.items():
                if buf not in pending:
                    continue
                wrote, ok = pending[buf]
                k, g = need(cov, wrote)
                if k in ok:
                    continue
                if KINDS.index(k) > KINDS.index(kind):
                    kind = k
                if g:
                    groups.append(g)
            if kind == "group" and sum(g[1] for g in groups) > 32:
                kind = "full"  # (a group poll is one wave's lanes)
            waits.append((kind, groups if kind == "group" else []))
            if kind == "full":
                pending.clear()
            elif kind == "local":
                for buf, (wrote, ok) in pending.items():
                    pending[buf] = (wrote, ok | {"local"})
        for buf, cov in st.writes.items():
            assert buf not in pending, f"{st.name} writes {buf} a stage before wrote (not ordered)"
            pending[buf] = (cov, {"none"})
    return waits


def lap_decl(stages, on=True):
    """Laps of a kernel's stages: c<i> when stage i's work is done, w<i> when its wait is."""
    from thin.lib import laps

    names = ["start", *[f"{k}{i}" for i in range(len(stages)) for k in "cw"][:-1]]
    return laps.Laps(names, W, records=1, on=on)


def build(stages, name, buffers, vgprs=None, laps=False):
    """The KernelDef of `stages` on WGS workgroups.

    Its arguments: buffers (name -> kind), each stage's own, err (err[0]: the waits left), m and
    pos; the boundaries' waits from plan; the register budget vgpr_budget. laps: each workgroup's
    wave 0 clocks its stages (lap_decl; an argument "laps").
    """
    waits = plan(stages)
    ld = lap_decl(stages, laps)
    gd, sd, md = decls(stages)
    fields = dict(buffers) | {"err": ptr, "m": u32.within(1, 1), "pos": u32.within(0, 1 << 16)}
    for st in stages:
        fields |= st.fields()
    fields |= gd.args() | sd.args() | (md.args() if md else {}) | ld.args()
    mbase, at = {}, 0
    for st in stages:
        if st.mails:
            mbase[st.name], at = at, at + st.mails

    def body(b, kern):
        lds = Lds(b.lds())
        for st in stages:
            st.declare(lds)
        b.lds = lambda budget=None: lds
        g = gd.begin(b, kern, at=kern.wgid)
        xs = sd.begin(b, kern, g)
        mail = MailBox(md.begin(b, kern, g), mbase) if md else None
        for st in stages:
            st.mail = mail
            st.begin(b, kern)
        missed = b.s.u32(0, name="missed")  # (waits this workgroup left: 0 in a resident grid)
        lp = ld.begin(b, kern)
        lp.lap("start")
        stages[0].prologue()
        for i, st in enumerate(stages):
            st.main(b, kern)
            if laps:
                b.wait(STORE, comment="laps: the stage's stores in its time")
            lp.lap(f"c{i}")
            if i < len(stages) - 1:
                _boundary(b, kern, xs, missed, lp, i, st, stages[i + 1], *waits[i])
        lp.end()
        with b.waves([0]):
            (err,) = kern.load("err")
            with b.when(missed != 0, name="report"), b.lanes(kern.lane == 0):
                b.emit(O.global_store(b.v.u32(0, name="eoff"), b.v.u32(missed, name="ev"), err))
        del b.lds

    vgprs = vgprs or vgpr_budget()
    return KernelDef(name, Args(**fields), body, wgsize=W, max_grid=(WGS,), wg=2, vgprs=vgprs)


def _boundary(b, kern, xs, missed, lp, i, st, nxt, kind, groups):
    """The wait after stage i (st) before nxt, and nxt's prologue.

    The prologue goes ahead of the poll unless nxt is dynamic.
    """
    if kind == "none":
        lp.lap(f"w{i}")
        nxt.prologue()
        return
    b.wait(STORE, comment=f"{st.name}: its stores acked")
    b.barrier(f"{st.name}: every wave's stores acked")
    if not nxt.dynamic:
        nxt.prologue()  # (ahead of the poll: weights wait on nothing)
    if kind == "local":
        lp.lap(f"w{i}")
        if nxt.dynamic:
            nxt.prologue()
        return
    v, lane = b.v, kern.lane
    with b.waves([0]):
        w_ = xs.piece()
        for j in range(3):
            w_[j] = v.u32(i, name="pay")
        xs.put(i * WGS + kern.wgid, 0, w_, lanes=lane == 0)
        if kind == "full":
            reads = [
                (v.u32(i * WGS + 32 * j + lane, name="src"), 0, lane < 32) for j in range(WGS // 32)
            ]
        else:  # lanes 0 .. n0 - 1: group 0's producers, then group 1's, ...
            reads, at = [], 0
            for lo, n, rfirst, rcount in groups:
                rel = b.s.u32(kern.wgid - rfirst, name="grel")  # (below rfirst: wraps past rcount)
                lo_ = b.s.u32(lo(rel), name="glo")
                top = at + n
                if rcount < WGS:  # (a workgroup that does not read polls none of its producers)
                    top = b.s.u32(select(rel < rcount, at + n, at), name="gtop")
                src = v.u32(i * WGS + lo_ + lane - at, name="gsrc")
                reads.append((src, 0, (lane >= at) & (lane < top)))
                at += n
        _, arrived = xs.poll(reads, spin=SPIN, on_timeout="leave")
        missed[...] = missed + (1 - arrived)
    b.barrier(f"{st.name}: the {kind} wait seen")
    lp.lap(f"w{i}")
    if nxt.dynamic:
        nxt.prologue()


def decls(stages):
    """The generations, the boundary slots and the mailboxes (None: no stage mails) of `stages`."""
    gd = xwg.Gens(per="member", words=WGS, wgsize=W)
    sd = xwg.Slots(slots=len(stages) * WGS, pieces=1, piece=16, tag="dword", wgsize=W)
    mails = sum(st.mails for st in stages)
    md = None
    if mails:
        md = xwg.Slots("mk_mail", slots=mails, pieces=1, piece=16, tag="dword", wgsize=W)
    return gd, sd, md


def sizes(stages, mails=0):
    """The xwg memory (argument -> bytes) of a kernel of `stages` stages and `mails` mailboxes."""
    gd = xwg.Gens(per="member", words=WGS, wgsize=W)
    sd = xwg.Slots(slots=stages * WGS, pieces=1, piece=16, tag="dword", wgsize=W)
    out = {**gd.sizes(), **sd.sizes()}
    if mails:
        md = xwg.Slots("mk_mail", slots=mails, pieces=1, piece=16, tag="dword", wgsize=W)
        out["mk_mail"] = md.bytes()
    return out


def lap_report(decl, data, stages, wgs=WGS):
    """Per stage: its work (from the last wait, or the start) and its boundary's wait.

    Returns (rows, span median, span max, clock MHz); a row (name, work median, work max, wait
    median, wait max) in us, over the workgroups (wave 0's clock).
    """
    import numpy as np

    tl = decl.decode(data, wgs)
    mhz = tl.clock
    at = {n: np.array([tl.laps[n][g][0][0] for g in range(wgs)], np.int64) for n in decl.names}

    def us(a, z):
        return (a - z) % 2**32 / mhz

    rows, prev = [], at["start"]
    for i, st in enumerate(stages):
        c = us(at[f"c{i}"], prev)
        w = us(at[f"w{i}"], at[f"c{i}"]) if f"w{i}" in at else np.zeros(wgs)
        prev = at[f"w{i}"] if f"w{i}" in at else at[f"c{i}"]
        rows.append((st.name, *(float(f(x)) for x in (c, w) for f in (np.median, np.max))))
    span = us(at[f"c{len(stages) - 1}"], at["start"])
    return rows, float(np.median(span)), float(span.max()), mhz


PREFETCH = 2048
"""Bytes of code between instruction prefetches (thin.codegen.prefetched): the stages run their
straight-line code once a launch, and without them each 256 bytes or so waits on a fetch (gpt-oss
at batch 8: Norm 16.7 -> 6.9 us, the step 6567 -> 5426 us)."""


def compile(gen, **params):
    """thin.compile under codegen.using(inst_prefetch=PREFETCH), then check."""
    import thin

    with thin.codegen.using(inst_prefetch=PREFETCH):
        return check(thin.compile(gen, **params))


def check(kern):
    """Refuses a compiled kernel whose occupancy does not hold the grid at once."""
    per_wgp = kern.manifest.resident
    if per_wgp * model.WGPS < WGS:
        raise ValueError(
            f"{kern.name}: {per_wgp} workgroups a WGP x {model.WGPS} WGPs < the grid's {WGS}: "
            "its waits would never end"
        )
    return kern

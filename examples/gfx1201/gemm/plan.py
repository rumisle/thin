"""The planning side of the GEMM family on gfx1201: the dispatch table and the plans.

The table. The table is measured offline (one JSON file a GPU, tables/<arch>.json) and looked up
once when a layer's plan is bound, never per call. A shape the table lacks gets the defaults: the
skinny kernel up to M 64 (skinny_plan), the tiled kernel past it (tile_plan).

    p = plan(pw, 128)         # a DensePlan: tile (bm, g, 1, depth, bn, wm, wn), stream
    p = plan(pw, 16, "f16", Options(epilogue=(True, "silu", False, False)))   # a SkinnyPlan
    kernel = p.build()

The cost model is model.py's, the launch path launch.py's (re-exported here).
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
from dataclasses import astuple, dataclass, replace

import thin
from examples.gfx1201.gemm import model
from examples.gfx1201.gemm.dense import FORMS, Tile, bk, build_gemm, stream_fits
from examples.gfx1201.gemm.epilogue import Epilogue, Output
from examples.gfx1201.gemm.formats import BITS, EIGHT, WeightFormat, plumbing
from examples.gfx1201.gemm.formats.grid import FORMS as GRID_FORMS
from examples.gfx1201.gemm.formats.grid import IQ1
from examples.gfx1201.gemm.formats.layout import STRIPED
from examples.gfx1201.gemm.launch import *  # noqa: F403 - plan's names, as before
from examples.gfx1201.gemm.launch import fits, occupancy
from examples.gfx1201.gemm.model import *  # noqa: F403
from examples.gfx1201.gemm.model import (
    BW,
    L_UNIT,
    WGPS,
    chain_bound,
    lockstep_conflict,
)
from examples.gfx1201.gemm.skinny import PLAIN, WGS, a_bytes, build_skinny, grid_x, kb, lane
from examples.gfx1201.gemm.weight import PackedWeight, code_bits
from thin.runtime.kernel import compile as thin_compile

# M buckets: a kernel of a bucket takes any M in it
BUCKETS = (
    (1, 1),
    (2, 2),
    (3, 4),
    (5, 8),
    (9, 16),
    (17, 32),
    (33, 64),
    (65, 128),
    (129, 256),
    (257, 512),
    (513, 1024),
    (1025, 2048),
    (2049, 4096),
    (4097, 16384),
)
SKINNY = 64  # the default's largest M on the skinny kernel


def bucket(m: int) -> tuple:
    """Return the bucket (lo, hi) of M."""
    for lo, hi in BUCKETS:
        if lo <= m <= hi:
            return lo, hi
    raise ValueError(f"M = {m}: past the largest bucket")


@functools.cache
def entries(arch: str = "gfx1201") -> dict:
    """Return the table of `arch`: {(form, n, k, bucket hi): (skeleton, config)}."""
    path = os.path.join(os.path.dirname(__file__), "tables", f"{arch}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        doc = json.load(f)
    assert doc.get("version") == 1, path
    out = {}
    for e in doc["entries"]:
        cfg = tuple(e["tile"]) if e["skeleton"] == "dense" else dict(e["plan"])
        out[(e["form"], e["n"], e["k"], e["m"])] = (e["skeleton"], cfg)
    return out


# ================================================================================================
# skinny's plan: which build parameters for a shape (M 1 - 64)
# ================================================================================================

# Waves and unit sizes with odd factors (K 2880 has 180 blocks) pay only where the last round of
# row groups waits on its chain of units rather than on its bytes (model.chain_bound; K 2880's
# chain of 45: gptoss.qkv f16 0.91, fp8 0.74, router 0.46; chains of 15 and 7 lost 2 - 30 %).


def latency_bound(chain: int, groups: int, rows: int, row_bytes: float, inflight: float) -> bool:
    """Whether the last round of `groups` row groups (of `rows` rows) waits on its chain.

    Past two rounds it never does: odd waves cost every round (w4 N 4096: 3 - 13 %), the chain
    only the last.
    """
    if groups > 2 * WGS:
        return False
    g = groups % WGS or min(groups, WGS)
    return chain_bound(chain, g, g * rows * row_bytes, inflight)


def _skinny_cfg(dtype, k, m, half, n, pairs, ldb, rows, fmt) -> dict:
    """Return skinny's build parameters (bar the format's and the options') at K, N and M <= 64.

    a_blocks and w_blocks by M; then the most units K takes (8 waves at most, 4 blocks a unit at
    most, a register estimate of 216 at most, the waves' partial sums within 64 KiB of LDS). The
    estimate does not know a decode's temporaries, so each candidate is compiled with the format's
    build parameters `fmt` (g, zero, kscale, table) and the first that fits is returned.

    If 32-row groups would leave workgroups idle, 16-row groups, unless the epilogue needs whole
    32-row groups (pairs: glu, an output quantization of 32 columns); rows: a row group's rows at
    least (an output quantization of 64). ldb: W's padded row stride (the stagger decision).
    """
    form, dtype = dtype, plumbing(dtype)
    blocks = k // kb(dtype)
    dq = 0 if dtype in (*EIGHT, *PLAIN) else 64 if half == "bf16" else 32  # decode's registers

    def units(mt, r, blocks=blocks, odd=False):
        """(waves, unit_blocks) candidates: those the register estimate admits first."""
        regs = kb(dtype) // 2 * a_bytes(dtype) // 4 * mt + lane(dtype) // 4 * r  # a block's A, W
        # striped packed W at one A block (M <= 16): 2 blocks a unit at most. The decode is
        # VALU-bound and fewer registers hold more waves to hide it (lb 2: 8 waves a SIMD, lb 4:
        # 5), while a stripe's load asks for whole lines, so fewer in flight still stream W (8-bit
        # W, not VALU-bound, keeps its units: lb 2 1.10 at mistral24b.down M 1 - 4; row-major's 16
        # rows' pieces need more: lb 2 1.08 there). w4 B/A 0.87 - 0.97 on llama1b / llama8b qkv,
        # o, down, 0.99 - 1.014 on llama8b.gateup / mistral24b.down
        top = 2 if dtype in STRIPED and dtype in BITS and mt == 1 else 16  # (decoded: packed)
        lbs = [lb for lb in ((5, 4, 3, 2, 1) if odd else (4, 2, 1)) if mt * lb <= 16 and lb <= top]
        cands = [
            (sl, lb)
            for sl in ((8, 7, 6, 5, 4, 3, 2, 1) if odd else (8, 4, 2, 1))
            for lb in lbs
            if blocks % (sl * lb) == 0 and sl * mt * r * 1024 <= 32 * 1024
        ]
        est = [c for c in cands if 8 * mt * r + dq + c[1] * regs <= 216]
        # the most units first; odd waves after the SIMDs a workgroup reaches (min(sl, 4): 3 waves
        # leave one without, worse than one with two: K 2880's 45 blocks, 5 x 3 against 3 x 5 0.95 -
        # 0.98, w2 / w1), then the share of their wave slots they fill (5 waves leave 3 of 4 a wave
        # behind: K 3840, 4 x 5 against 5 x 4 or 6 x 5 0.88 - 0.92, Q3_K / IQ4_XS / Q4_K / w2)
        bal = (lambda sl: (min(sl, 4), sl / (4 * -(-sl // 4)))) if odd else (lambda sl: (4, 1))
        est.sort(key=lambda c: (bal(c[0]), c[0] * c[1], c[0]), reverse=True)
        return est + sorted(set(cands) - set(est), key=lambda c: (c[1], -c[0]))

    mt, r = (1, 2) if m <= 16 else (2, 2) if m <= 32 else (4, 2)
    wbits = 16 if dtype in PLAIN else BITS.get(dtype, 8)  # a k's bits in W's codes plane
    # W's bytes a k of a row, its scales' too (a grouped pair: 4 B a group; a record a span)
    side = 4 / fmt.get("g", 128) if dtype in BITS or form == "w8g" else 0
    if fmt.get("kscale"):
        from examples.gfx1201.gemm.formats.records import SPEC

        side = SPEC[fmt["kscale"]][0] / SPEC[fmt["kscale"]][4]
    # more, smaller row groups (16 rows) where 32-row ones leave workgroups idle, unless A's reads
    # outgrow W's: each group reads A's 16 mt rows for its rows of W. At mt 1 that is one block
    # the groups of a WGP share (16-row groups win in every form, w1's 11 x W's bytes too); at mt
    # 4 it is not (32-row groups 0.49 - 0.95 at M 64 in every form); at mt 2 it depends on A's bytes
    # a byte of W (f16 2 and w8 4: 16-row groups 1.00 - 1.04; w4 7.5, w2, w1: 32-row 0.69 - 0.90)
    a_per_w = mt * a_bytes(dtype) / (wbits / 8 + side)
    # At M <= 4 (A's few rows: its re-reads cost nothing) 16-row groups pay up to twice as many
    # 32-row groups as WGS: decoded W's workgroups are VALU-bound, and twice the groups share it
    # (w4 / w2 N 4096 - 6144, M 1 - 4: 0.83 - 0.97; N 8192 and up: 1.03 - 1.07; f16 / fp8 even)
    room = 2 * WGS if m <= 4 else WGS
    if r == 2 and not pairs and n // 32 < room and n % 16 == 0:
        r = 1 if mt == 1 or (mt == 2 and a_per_w < 6) else 2
    if r == 2 and n % 32 and not pairs:  # (32-row groups need N in 32s)
        r = 1
    r = max(r, rows // 16)
    base = {"dtype": form, "k": k, "mt": mt, "wr": r}
    iql = form in GRID_FORMS and form not in IQ1 and half == "f16"
    row_bytes = (ldb or k) * wbits // 8  # W's row stride

    def pick():
        """The first fitting waves and unit size.

        Powers of 2 first; odd ones where those leave a latency-bound chain.
        """
        p = pick_of(False)
        if p is None:
            return p
        chain = blocks // (p["sl"] * p["lb"])
        wbytes = BITS[dtype] / 8 if dtype in BITS else a_bytes(dtype)
        inflight = 2 * p["sl"] * p["lb"] * 16 * r * 2 * lane(dtype)  # two units a wave
        long = latency_bound(chain, -(-n // (16 * r)), 16 * r, k * wbytes, inflight)
        if long or p["sl"] * p["lb"] < 8:  # (or tiny power-of-2 units: 45 = 1 x 1)
            q = pick_of(True)
            p = q if q is not None and q["sl"] * q["lb"] > p["sl"] * p["lb"] else p
        return p

    def pick_of(odd):
        cands = []
        for sl, lb in units(mt, r, blocks, odd):
            if blocks % (sl * lb):
                continue
            # stagger where W's rows, read in lockstep (one round of row groups at the same k),
            # conflict in DRAM with this plan's window of a row in flight (plan.lockstep_conflict)
            st = lockstep_conflict(row_bytes, sl * lb * 2 * lane(dtype))
            cands.append({**base, "sl": sl, "lb": lb, "half": half, "stagger": st})
        # an I-quant's tables in the LDS where they fit, before more waves without them (A/B: at
        # M 1 - 32 0.70 - 0.97, IQ2/IQ3; at M 64, 4 waves with them against 8 without: 0.74 - 0.94)
        tries = cands
        first = next((p for p in tries if fits(build_skinny, **p, **fmt)), None)
        # its waves with fewer blocks a unit where a WGP would not hold its grid at once (persistent
        # workgroups past the resident start only as others end; the LDS's limit is the build's
        # grid cap, skinny.grid_x): fewer registers, not fewer waves (Q4_K M 24 - 32 lb 2 -> 1
        # 0.95 - 0.96; IQ2_XXS M 48 sl 4 -> 2 1.3 - 1.45)
        groups = -(-n // (16 * r)) * -(-m // (16 * mt))
        for p in [q for q in tries if first and q["sl"] == first["sl"] and q["lb"] <= first["lb"]]:
            cap = grid_x(form, mt, r, p["sl"], iql)
            if fits(build_skinny, **p, **fmt) and resident(p) >= -(-min(groups, cap) // WGPS):
                return p
        return first

    def deepen(p):
        """More blocks a unit where the plan's waves keep too few bytes in flight (Little's law).

        A wave loads a unit's lb blocks at once and waits for each in turn, so lb blocks of W are in
        flight a wave; streaming W at BW takes BW L_UNIT bytes in flight over the chip. Where the
        plan's waves hold fewer (few row groups: routers, small N), lb grows to the least divisor of
        the wave's blocks that holds enough, within the register estimate (units' 216), else the
        largest that fits, while a WGP still holds the grid's workgroups at once (launch.occupancy:
        a deeper unit's registers cost the waves that hide the VALU's latency).
        gptoss.router f16 (10 waves): lb 4 -> 18, 0.77 - 0.81; fp8 / w8 / w2 / w1 routers and small
        N 0.85 - 0.98 (a veto on the waves' compute instead kept these shallow).
        """
        sl, lb, r_ = p["sl"], p["lb"], p["wr"]
        wgs = min(-(-n // (16 * r_)) * -(-m // (16 * p["mt"])), WGS)
        wblock = 16 * r_ * kb(dtype) * (wbits / 8 + side)  # (a block's W bytes)
        need = -(-int(BW * L_UNIT * 1e-6) // int(wgs * sl * wblock))
        if need <= lb:
            return p
        regs = kb(dtype) // 2 * a_bytes(dtype) // 4 * p["mt"] + lane(dtype) // 4 * r_
        cap = (216 - 8 * p["mt"] * r_ - dq) // regs
        per = blocks // sl
        divs = [x for x in range(lb + 1, per + 1) if per % x == 0 and x <= cap]
        for x in sorted(divs, key=lambda x: (x < need, x if x >= need else -x)):
            q = {**p, "lb": x, "stagger": lockstep_conflict(row_bytes, sl * x * 2 * lane(dtype))}
            if fits(build_skinny, **q, **fmt) and resident(q) >= -(-wgs // WGPS):
                return q
        return p

    def resident(q):
        """The plan's workgroups a WGP holds at once (launch.occupancy of its kernel)."""
        try:
            return occupancy(thin_compile(build_skinny, **q, **fmt))
        except Exception:  # (no kernel to judge: the planner asked without its build parameters)
            return WGS

    best = pick()
    if best is not None:
        return deepen(best)
    raise PlanError(f"skinny: no SL, LB of {form} at K {k}, M {m} fits the registers")


def skinny_plan(weight: PackedWeight, m: int, half: str = "f16", options=None) -> SkinnyPlan:
    """Return skinny's plan of a weight at M up to m (its bucket's top)."""
    w, o = weight, options or Options()
    pairs = o.epi.glu or bool(o.oquant)
    rows = 64 if o.oquant and o.oquant[1] == 64 else 32 if pairs else 16
    cfg = _skinny_cfg(w.dtype, w.k, bucket(m)[1], half, w.n, pairs, w.ldb, rows, w.fmt)
    knobs = {x: cfg[x] for x in ("mt", "wr", "sl", "lb")}
    return SkinnyPlan(w, half, bucket(m), options=o, **knobs, stagger=bool(cfg.get("stagger")))


# ================================================================================================
# dense's plan: which tile for a shape (model.tile_us)
# ================================================================================================

# The default tile's rate at M = N = K = 4096 (TFLOPS or TOP/s), B's bytes an element (plane forms).
RATE = {"f16": 147, "w4": 137, "w2": 137, "w1": 137, "w8": 137, "fp8": 262, "bf8": 262, "i8": 259}
B_BYTES = {"f16": 2, "w4": 0.53, "w2": 0.28, "w1": 0.16, "w8": 1, "fp8": 1, "bf8": 1, "i8": 1}


def schedule(weight, half, m, tile, options, stream=None) -> tuple:
    """(tile, stream, slots) of dense for a weight, M's bucket and a tile.

    A table tile's split runs as stream-K; else stream-K where the model says it pays
    (model.stream_pays) and the build takes it (dense.stream_fits), over one workgroup a WGP.
    stream: forced where given.
    """
    w, o = weight, options
    wf = WeightFormat(w.dtype, half, w.g or 128, w.zero or "sz", w.kscale, w.table, w.side16)
    tl = Tile(*tile)
    ok = _stream_ok(w, half, o)
    if tl.split > 1:  # (stream-K where the build takes it, else data-parallel: f32 D, ...)
        tl = Tile(tl.bm, tl.g, 1, *tuple(tile)[3:])
        stream = True if ok and stream is not False else stream
    if stream is None:
        form = wf.name if wf.name in RATE else wf.plumb
        eight, decode = form in ("fp8", "bf8", "i8"), form not in ("f16", "fp8", "bf8", "i8")
        pays = model.stream_pays(m[1], w.n, w.k, astuple(tl), B_BYTES[form], eight, decode)
        stream = ok and pays
    return astuple(tl), stream, (model.WGPS if stream else None)


def _stream_ok(w: PackedWeight, half: str, o) -> bool:
    """Whether the build takes stream-K for the weight and options (dense.stream_fits)."""
    wf = WeightFormat(w.dtype, half, w.g or 128, w.zero or "sz", w.kscale, w.table, w.side16)
    out = Output(half, o.out, o.oquant) if o else Output(half, None, None)
    return stream_fits(wf, FORMS[wf.plumb][1], (w.k, w.k), out, o.oquant if o else None)


# The tiles tile_plan ranks (bm, g, split, depth, bn, wm, wn): those the measured table picks, in
# the order of how often it does (the model's ties: the first); g the model's (model.group).
TILES = (
    (256, 1, 1, 2, 256, 64, 64),
    (128, 1, 1, 2, 256, 64, 32),
    (64, 1, 1, 2, 128, 32, 32),
    (64, 1, 1, 2, 64, 32, 32),
    (128, 1, 1, 2, 128, 64, 32),
    (256, 1, 1, 2, 128, 64, 32),
    (128, 1, 1, 2, 64, 32, 32),
    (128, 1, 1, 2, 128, 32, 64),
    (256, 1, 1, 2, 128, 32, 64),
    (128, 1, 1, 2, 128, 32, 32),
)


def _tiles(weight: PackedWeight, options) -> list:
    """Return the TILES dense takes for the weight.

    K in its blocks and tail, an output quantization's group whole in a wave's columns, decoded W
    a lane's B rows (1 at least; build_gemm's assert).
    """
    key = weight.dtype if weight.dtype in RATE else plumbing(weight.dtype)
    kb, k = bk(key), weight.k
    wn_mult = options.oquant[1] if options and options.oquant else 1
    tail = Tile(*TILES[0][:3], 1, *TILES[0][4:]).tail  # (depth 1's: the least)
    cands = [t for t in TILES if k % kb == 0 and k >= tail * kb and t[6] % wn_mult == 0]
    if key in BITS or key == "w8":
        cands = [t for t in cands if Tile(*t).threads <= 2 * t[4]]
    return cands


def _decode_us(weight: PackedWeight, m: int, half: str, tile) -> float:
    """model.tile_mem_us of dense with this tile at M up to m (decode M: memory-bound)."""
    wf = WeightFormat(weight.dtype, half, weight.g or 128, weight.zero or "sz", weight.kscale)
    ab = 1 if wf.native8 else 2
    return model.tile_mem_us(m, weight.n, weight.k, tile, _w_bytes(weight), ab, wf.decoded)


def _grouped(w: PackedWeight, m: int, tile) -> tuple:
    """The tile with the model's g for the weight at M up to m (model.group)."""
    key = w.dtype if w.dtype in RATE else plumbing(w.dtype)
    eight, decode = key in ("fp8", "bf8", "i8"), key not in ("f16", "fp8", "bf8", "i8")
    return model.group(m, w.n, w.k, tuple(tile), B_BYTES[key], eight, decode)


def tile_plan(weight: PackedWeight, m: int, half: str = "f16", options=None, decode_m=False):
    """Return dense's tile (bm, g, 1, depth, bn, wm, wn) of least modelled time at M up to m.

    model.scheduled_us ranks TILES, each at its g (model.group) and its schedule (stream-K where it
    pays and is built; decode_m: model.tile_mem_us, the smaller bm first on a tie: less of its
    WMMAs wasted); the first whose registers fit with the weight's format is returned, at depth 2
    or else 1 (a K of depth 1's tail only: 2 blocks).
    """
    dtype, n, k, fmt = weight.dtype, weight.n, weight.k, weight.fmt
    key = dtype if dtype in RATE else plumbing(dtype)  # (its plane form's bytes)
    kb = bk(key)
    eight, decode = key in ("fp8", "bf8", "i8"), key not in ("f16", "fp8", "bf8", "i8")
    cands = [_grouped(weight, m, t) for t in _tiles(weight, options)]
    if decode_m:
        cands.sort(key=lambda t: (round(_decode_us(weight, m, half, t), 1), t[0]))
    else:  # (each at its schedule: stream-K where it pays and is built)
        ok = _stream_ok(weight, half, options)
        cands.sort(key=lambda t: model.scheduled_us(m, n, k, t, B_BYTES[key], eight, decode, ok))
    for t in cands:
        for depth in (2, 1):
            tile = (*t[:3], depth, *t[4:])
            if k < Tile(*tile).tail * kb:
                continue
            kw = {"dtype": dtype, "half": half, **fmt}
            if fits(build_gemm, m=(1, m), n=(n, n), k=(k, k), tile=tile, **kw):
                return tile
    raise ValueError(f"dense: no tile of {dtype} at {m} x {n} x {k} fits")


# ================================================================================================
# A GEMM's plan: the weight, the problem's options, the skeleton and every knob, checked
# ================================================================================================


class PlanError(ValueError):
    """A combination the family does not take (a plan's check, before any build)."""


def _weight_why(w: PackedWeight) -> list:
    """What neither skeleton takes of a weight: K in whole groups and records."""
    wf = WeightFormat(w.dtype, "f16", w.g or 128, w.zero or "sz", w.kscale, w.table)
    unit = max(w.g if wf.grouped else 1, wf.record[4] if wf.record else 1)
    what = "records" if wf.record else "groups"
    return [f"K {w.k} not whole {what} of {unit}"] * (w.k % unit > 0)


@dataclass(frozen=True)
class Options:
    """What a GEMM asks for besides its weight and M.

    epilogue: Epilogue's key (bias, act, residual, glu); out "f32": D in f32; oquant (qtype, G): D
    quantized by groups of G columns.
    """

    epilogue: tuple = ()
    out: str | None = None
    oquant: tuple | None = None

    @property
    def epi(self) -> Epilogue:
        """The epilogue."""
        return Epilogue(*self.epilogue)

    def build_params(self) -> dict:
        """The builds' parameters these options set."""
        out = {"epilogue": self.epi.key}
        out |= {"out": self.out} if self.out else {}
        return out | ({"oquant": tuple(self.oquant)} if self.oquant else {})


@dataclass(frozen=True)
class SkinnyPlan:
    """skinny's plan (M 1 - 64): the weight, the activations' half, M's bucket, its knobs."""

    weight: PackedWeight
    half: str
    m: tuple
    mt: int
    wr: int
    sl: int
    lb: int
    stagger: bool = False
    options: Options = Options()
    skeleton = "skinny"

    def check(self) -> None:
        """Refuse what skinny does not take, with its reason (PlanError)."""
        w, o, e = self.weight, self.options, self.options.epi
        rows = 16 * self.wr
        why = _weight_why(w)
        if w.n % rows:
            why.append(f"N {w.n} not in its row groups of {rows}")
        if self.m[1] > SKINNY:
            why.append(f"M up to {self.m[1]}: skinny takes M <= {SKINNY}")
        if e.glu and (self.wr % 2 or w.n % 32):
            why.append("glu: gate and up blocks in one wave (wr even, N in 32s)")
        if o.oquant and (o.oquant[1] > rows or e.glu):
            why.append(f"an output quantization of {o.oquant[1]}: row groups of it, no glu")
        if why:
            raise PlanError(f"skinny {w.form} {w.n} x {w.k} M {self.m}: " + "; ".join(why))

    def build_params(self) -> dict:
        """build_skinny's parameters."""
        w = self.weight
        p = {"dtype": w.dtype, "k": w.k, "half": self.half, "m": self.m, **w.fmt}
        p |= {x: getattr(self, x) for x in ("mt", "wr", "sl", "lb", "stagger")}
        p |= {"ldb": w.ldb} if w.ldb else {}
        return p | self.options.build_params()

    def build(self):
        """The compiled kernel (checked first)."""
        self.check()
        return thin.compile(build_skinny, **self.build_params())

    def sizes(self, m: int) -> dict:
        """The launch values a call gives besides the tensors."""
        return {"m": m, "n": self.weight.n}


@dataclass(frozen=True)
class DensePlan:
    """dense's plan: the weight, the activations' half, M's bucket, its tile and schedule."""

    weight: PackedWeight
    half: str
    m: tuple
    tile: tuple
    stream: bool
    slots: int | None = None
    options: Options = Options()
    skeleton = "dense"

    def check(self) -> None:
        """Refuse what dense does not take, with its reason (PlanError)."""
        w, o, e, tl = self.weight, self.options, self.options.epi, Tile(*self.tile)
        kb_ = bk(plumbing(w.dtype))
        why = _weight_why(w)
        if w.k % kb_ or w.k < tl.tail * kb_:
            why.append(f"K {w.k}: whole blocks of {kb_}, at least its tail of {tl.tail} blocks")
        if o.oquant and (tl.wn % o.oquant[1] or e.glu):
            why.append(f"an output quantization of {o.oquant[1]}: wave columns in it, no glu")
        if e.glu and tl.wn % 32:
            why.append("glu: gate and up blocks in one wave (wn in 32s)")
        if self.stream and (o.out == "f32" or o.oquant):
            why.append("stream-K: no f32 D, output quantization")
        if why:
            raise PlanError(f"dense {w.form} {w.n} x {w.k} M {self.m}: " + "; ".join(why))

    def build_params(self) -> dict:
        """build_gemm's parameters."""
        w = self.weight
        p = {"dtype": w.dtype, "half": self.half, "m": self.m, "n": (w.n, w.n), "k": (w.k, w.k)}
        p |= {"tile": tuple(self.tile), "stream": self.stream, **w.fmt}
        p |= {"slots": self.slots} if self.slots else {}
        p |= {"ldb": w.ldb} if w.ldb else {}
        return p | self.options.build_params()

    def build(self):
        """The compiled kernel (checked first)."""
        self.check()
        return thin.compile(build_gemm, **self.build_params())

    def sizes(self, m: int) -> dict:
        """The launch values a call gives besides the tensors."""
        w = self.weight
        return {"m": m, "n": w.n, "k": w.k} | ({"ldb": w.ldb} if w.ldb else {})


def plan(
    weight: PackedWeight,
    m: int,
    half: str | None = None,
    options: Options = Options(),
    arch: str = "gfx1201",
):
    """The plan of an M x N x K GEMM of a packed weight (M up to m: its bucket's kernel).

    half: the activations' 16-bit type (a 16-bit W's own; else f16 by default). The skeleton and
    its knobs from the table (tables/<arch>.json, measured) or the model (skinny_plan up to M 64,
    tile_plan past it); every knob explicit, the plan checked.
    """
    w, o = weight, options
    half = half or w.half or "f16"
    if w.dtype == "f16" and w.half and half != w.half:
        raise PlanError(f"a {w.half} W with {half} activations")
    if w.n % 16 and plumbing(w.dtype) in STRIPED:
        raise PlanError(f"{w.dtype}: N {w.n} not in 16s")
    if _weight_why(w):
        raise PlanError(f"{w.form} {w.n} x {w.k}: " + "; ".join(_weight_why(w)))
    lo, hi = bucket(m)
    group = o.oquant[1] if o.oquant else 0
    form = "bf16" if w.dtype == "f16" and half == "bf16" else w.dtype
    rows = 64 if group == 64 else 32 if o.epi.glu or o.oquant else 16  # (whole output groups)
    # the table's entries are measured for their key's format: a plain form's (w4: g 128
    # (s, z)), or a GGUF type's (key: the type). Another format of a plane form (GPTQ g 32, NF4,
    # ...) takes the model's plan: the plain format's tiles for Q4_K / IQ4_XS / MXFP4, over 58
    # points at M 128 - 1024, 1.022 x the model's (down projections at M 128 1.11 - 1.35)
    fmt = {x: v for x, v in w.fmt.items() if x != "side16" and (x, v) != ("zero", "sz")}
    if w.kscale:  # (a GGUF type's entries are measured as it: their key, the type)
        hit = entries(arch).get((w.kscale, w.n, w.k, hi))
    else:
        hit = entries(arch).get((form, w.n, w.k, hi)) if fmt in ({}, {"g": 128}) else None
    if hit and hit[0] == "dense" and group and hit[1][6] % group:
        hit = None  # (a table tile whose waves' columns are not whole groups)
    if hit and hit[0] == "skinny":
        cfg = hit[1]
        knobs = {x: cfg[x] for x in ("mt", "wr", "sl", "lb")}
        p = SkinnyPlan(w, half, (lo, hi), options=o, **knobs, stagger=bool(cfg.get("stagger")))
    else:
        p = None
        if not hit and hi <= SKINNY and w.n % rows == 0:  # (skinny takes N in row groups)
            with contextlib.suppress(PlanError):  # (no waves / units fit: dense takes any M)
                p = skinny_plan(w, hi, half, o)
        decode_m = p is not None and _dense_faster(p, w, half, o)  # (the model's memory terms)
        p = None if decode_m else p
        p = p or _dense(w, half, (lo, hi), o, hit[1] if hit else None, decode_m)
    p.check()
    return p


def _w_bytes(w: PackedWeight) -> float:
    """W's bytes an element: its codes and its side plane's (a group's pair, a record's bytes)."""
    wf = WeightFormat(w.dtype, "f16", w.g or 128, w.zero or "sz", w.kscale, w.table)
    side = 4 / (w.g or 128) if wf.grouped else 0
    return code_bits(w.dtype) / 8 + (wf.record[0] / wf.record[4] if wf.record else side)


def _dense_faster(sp: SkinnyPlan, w, half, o) -> bool:
    """Whether dense's model tile beats skinny's plan at M up to its bucket's top.

    model.skinny_us against model.tile_mem_us (both memory-bound at decode M). Measured (cold W):
    at M 64 f16 / fp8 dense 0.82 - 0.98 on narrow N, skinny on the wide gateups and decoded W; at
    M <= 32 skinny or even (dense's fixed cost and its 64-row tiles' A).
    """
    wf = WeightFormat(w.dtype, half, w.g or 128, w.zero or "sz", w.kscale, w.table)
    m, ab, wb = sp.m[1], 1 if wf.native8 else 2, _w_bytes(w)
    chain = w.k // kb(plumbing(w.dtype)) // (sp.sl * sp.lb)  # (a wave's units)
    sk = model.skinny_us(m, w.n, w.k, 16 * sp.wr, sp.mt, wb, ab, chain)
    return min((_decode_us(w, m, half, t) for t in _tiles(w, o)), default=sk) < sk


def _dense(w, half, m, o, table_tile, decode_m=False) -> DensePlan:
    """Return dense's plan: the table's tile, else the model's; scheduled, its registers fitting.

    (stream-K's registers are the schedule's, the stage's the tile's: where they do not fit, depth
    1 first, which frees a register set (and takes stage 1), then without stream-K. Q4_K
    mistral24b.down M 256, 256 x 256: depth 1 with stream-K 830 us, depth 2 without 1110.)
    """
    for tile in (table_tile, None) if table_tile else (None,):
        own_g = tile[1] if tile else 1  # (the table's g, or TILES')
        tile = _grouped(w, m[1], tile) if tile else tile_plan(w, m[1], half, o, decode_m)
        tile, stream, slots = schedule(w, half, m, tuple(tile), o)
        # the model's g is a data-parallel grid's (model.tile_us): stream-K's order of tiles by g
        # also decides which are shared pieces, so it keeps its tile's own g (the model's g 2 at
        # M 256 - 512: 0.95 - 1.13)
        tile = (tile[0], own_g, *tile[2:]) if stream else tile
        p = DensePlan(w, half, m, tile, stream, slots, options=o)
        shallow = replace(p, tile=(*p.tile[:3], 1, *p.tile[4:]))
        deep_only = w.k < Tile(*shallow.tile).tail * bk(plumbing(w.dtype)) or p.tile[3] == 1
        for q in (p, *(() if deep_only else (shallow,)), replace(p, stream=False)):
            if fits(build_gemm, **replace(q, slots=q.slots if q.stream else None).build_params()):
                return replace(q, slots=q.slots if q.stream else None)
    raise PlanError(f"dense {w.form} {w.n} x {w.k} M {m}: no tile's registers fit")

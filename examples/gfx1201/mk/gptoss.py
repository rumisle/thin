"""gpt-oss-20b decode (GGUF: MXFP4 experts, Q8_0 attention) as mk megakernels, one a layer.

A layer: norm1 (x = f16(h1 + acc) of the last layer; acc zeroed) | q k v (+ bias) | attention (YaRN
NeoX rope, sinks, a 128-position window on even layers) | o (+ bias + x) | norm2 | router (32
logits, put in mailboxes) | gu: the 4 chosen experts' gate and up rows as one matrix (a row group's
expert from the routing, after its wait), bias and the clamped SwiGLU in the store | down: the 4
experts' rows on the 4 act vectors (M 4), each row group's own slot weighted (routing weight) and
added with its bias into acc (f32 atomics: 4 a row). The tail: the final norm and the LM head (f32
logits). K 2880 is walked ragged by the GEMVs' 8 waves (gemm.skinny).

Batched (batch 1, 2, 4 or 8 sequences, a token each a step): the GEMVs take the batch as A's rows;
each token's attention its own position and caches; the router's logits go a mailbox a token and
expert; the routing numbers the experts any token chose (slots): gu runs the slots' experts on
every token, down each slot's act rows (Body.a_row0), a token's row weighted by its routing
weight (0: skipped).

Measured (RX 9070 XT), tokens/s: batch 1: 205 (4889 us; llama.cpp 144; the weights' roofline
4.06 ms); 8 distinct prompts: 298, 419, 548 at batch 2, 4, 8 (86 - 91% of the roofline of the
experts they choose); one prompt repeated: 396, 736, 1262 (llama-batched-bench: 240, 369, 554).
run_gptoss runs it, check_gptoss checks a layer's tokens against numpy.
"""

import math

import numpy as np

from examples.gfx1201 import mk
from examples.gfx1201.gemm import convert, plan
from examples.gfx1201.gemm.epilogue import to_half
from examples.gfx1201.mk import All, Mail, Rows, Span, Whole
from examples.gfx1201.mk.gguf import Gguf, detokenize
from thin.dsl import (
    O,
    across,
    cvt_f32,
    cvt_u32,
    exp2,
    first_lane,
    popcount,
    ptr,
    rank,
    rcp,
    rsq,
    select,
    shuffle,
    u32,
    unpack,
)
from thin.dsl import f32 as as_f32
from thin.dsl import max as vmax
from thin.dsl import min as vmin
from thin.lib import _hooks

H, HEADS, KV, HD, NE, TOPK, FF, NLAYER, VOCAB = 2880, 64, 8, 64, 32, 4, 2880, 24, 201088
SWA = 128  # (the window of the even layers' attention)
LMAX = 1024  # (a token's cache positions)
EPS, LOG2E = 1e-5, 1.4426950408889634
W, WGS = mk.W, mk.WGS
CHUNKS = H // 8  # (8 elements a lane chunk: 360)


class Norm(mk.Stage):
    """dst = rmsnorm(x) gamma over H, every workgroup the whole of each of the batch's rows.

    With add: x = f16(src + add) (f32), written to xout. zero: (f32 buffer, n) pairs, workgroup w
    zeroing its share of each (atomics' sums, next written after waits that order it). Lane t
    takes chunks t and t + 256 (8 elements each) of every row: gamma's loaded once for all rows.
    """

    def __init__(self, name, src, gamma, dst, add=None, xout=None, zero=None, batch=1):
        self.name, self.src, self.gamma, self.dst = name, src, gamma, dst
        self.add, self.xout, self.zero, self.batch = add, xout, zero, batch
        self.reads = {src: Whole()} | ({add: Whole()} if add else {})
        self.writes = {dst: All()} | ({xout: All()} if xout else {})

    def declare(self, lds):
        """The waves' sums of squares, a row's each."""
        self.red = lds.region("red", (W // 32 * self.batch,), "b32")

    def main(self, b, kern):
        """The batch's rows at once: every load issued, then one wait."""
        v, s = b.v, b.s
        src, gamma, dst = kern.load(self.src, self.gamma, self.dst)
        tid, lane, nb, nw = kern.tid, kern.lane, self.batch, W // 32
        for zname, zn in self.zero or ():
            (zb,) = kern.load(zname)
            per = -(-zn // WGS)
            for r in range(-(-per // W)):
                e = v.u32(kern.wgid * per + tid + W * r, name="nze")
                with b.lanes(tid + W * r < per, e < zn):
                    b.emit(O.global_store(v.u32(e * 4, name="nzo"), v.u32(0, name="nzv"), zb))
        cs, gs = [], []
        for r in range(2):  # (chunks t and t + 256)
            c = v.u32(tid + 256 * r, name="nc")
            g = v.f32(n=8, name="ng")
            for e in range(8):
                g[e] = 0.0
            with b.lanes(c < CHUNKS):
                b.emit(O.global_load(g[0:4], v.u32(c * 32, name="ng0"), gamma))
                b.emit(O.global_load(g[4:8], v.u32(c * 32 + 16, name="ng1"), gamma))
            cs.append(c)
            gs.append(g)
        xs = {}  # (chunk, row) -> (x, its offset)
        group = 4 if self.add else nb  # (rows whose loads are in flight at once: the VGPRs)
        xo_b = kern.load(self.xout)[0] if self.xout else None
        for r0 in range(0, nb, group):
            pend = []
            for r, c in enumerate(cs):
                for row in range(r0, min(nb, r0 + group)):
                    x = v.u32(n=4, name="nx")
                    for e in range(4):
                        x[e] = 0
                    xo = v.u32(row * (H * 2) + c * 16, name="nxo")
                    a = None
                    with b.lanes(c < CHUNKS):
                        b.emit(O.global_load(x, xo, src))
                        if self.add:
                            (ab,) = kern.load(self.add)
                            a = v.f32(n=8, name="na")
                            ao = v.u32(row * (H * 4) + c * 32, name="na0")
                            b.emit(O.global_load(a[0:4], ao, ab))
                            b.emit(O.global_load(a[4:8], v.u32(ao + 16, name="na1"), ab))
                    xs[r, row] = (x, xo)
                    pend.append((c, x, xo, a))
            for c, x, xo, a in pend if self.add else ():
                with b.lanes(c < CHUNKS):
                    b.wait(x, a)
                    sums = [
                        v.f32(unpack(x[e // 2], "f16", at=e % 2) + a[e], name="nxa")
                        for e in range(8)
                    ]
                    hx = to_half(b, sums, "f16")
                    for e in range(4):
                        x[e] = hx[e]
                    if xo_b is not None:
                        b.emit(O.global_store(xo, x, xo_b))
        chunks = [
            (c, g, [xs[r, row] for row in range(nb)])
            for r, (c, g) in enumerate(zip(cs, gs, strict=True))
        ]
        wave = s.u32(kern.wave, name="nwave")
        for row in range(nb):
            ss = v.f32(0.0, name="ss")
            for _, _, rows in chunks:
                x = rows[row][0]
                if not self.add:
                    b.wait(x)
                for e in range(8):
                    xe = v.f32(unpack(x[e // 2], "f16", at=e % 2), name="nxe")
                    ss += xe * xe
            ws = v.f32(across(ss, "add", 32), name="nws")
            with b.lanes(lane == 0):
                b.emit(O.ds_write(self.red.at(v.u32(row * nw + wave, name="nri")), ws))
        b.wait(self.red)
        b.barrier(f"{self.name}: the waves' sums")
        invs = []
        for row in range(nb):
            parts = [v.f32(name="nt") for _ in range(nw)]
            for i, pt in enumerate(parts):
                b.emit(O.ds_read(pt, self.red.at(row * nw + i)))
            b.wait(*parts)
            tot = v.f32(0.0, name="ntot")
            for pt in parts:
                tot += pt
            invs.append(v.f32(rsq(tot * (1.0 / H) + EPS), name="ninv"))
        for c, g, rows in chunks:
            b.wait(g)
            with b.lanes(c < CHUNKS):
                for (x, xo), inv in zip(rows, invs, strict=True):
                    ys = [
                        v.f32(unpack(x[e // 2], "f16", at=e % 2) * inv * g[e], name="ny")
                        for e in range(8)
                    ]
                    b.emit(O.global_store(xo, to_half(b, ys, "f16"), dst))
        b.barrier(f"{self.name}: the reads of red done")


class Attention(mk.Stage):
    """Head h (kv head h / 8) of a token over its positions start .. pos.

    Workgroup w takes head w % HEADS of the tokens w / HEADS, w / HEADS + WGS / HEADS, ...: each
    token its own position (poss), rope table (cs [batch][64]) and caches (kc, vc [batch][LMAX]).

    start: pos - 127 with a window, else 0. NeoX rope (dim d with d +- 32: the lane ^ 4 partner's
    slice) from a host table of YaRN cos and sin (32 each, mscale applied); this position's k and v
    kept in registers and appended by the group's first head; the softmax's denominator takes the
    head's sink. Lanes as llama's: a position group (lane / 8, 4 a wave) x an 8-dim slice.
    """

    name = "attn"

    def __init__(self, window, kc="kc", vc="vc", batch=1):
        self.window, self.kc, self.vc, self.batch = window, kc, vc, batch
        sh = (HEADS // KV).bit_length() - 1
        # (q, k, v: the units of D's columns; a workgroup past HEADS wraps to its head's)
        self.reads = {
            "q": Span(HD, length=HD),
            "k": Span(HD, sh, length=HD),
            "v": Span(HD, sh, length=HD),
        }
        self.writes = {"attn": Rows(HD, 0, HEADS)}

    def declare(self, lds):
        """The waves' maxima and denominators, and their partial outputs."""
        nw = W // 32
        self.red = lds.region("ared", (2 * nw,), "b32")
        self.pv = lds.region("apv", (nw, HD), "b32")

    def main(self, b, kern):
        """The workgroup's tokens at once, head w % HEADS: a group of waves a token.

        G groups (the tokens, to a power of 2) of W / 32 / G waves; a group past the batch takes the
        last token again and stores nothing.
        """
        s = b.s
        wg, nw, step = kern.wgid, W // 32, WGS // HEADS
        hh = s.u32(wg & (HEADS - 1), name="ahead")
        t0 = s.u32(wg >> (HEADS.bit_length() - 1), name="atok0")
        g = 1 << (-(-self.batch // step) - 1).bit_length()  # (groups: the tokens, a power of 2)
        assert g <= nw, (self.batch, g)
        nwg = nw // g
        wave = s.u32(kern.wave, name="awave")
        lw = s.u32(wave & (nwg - 1), name="alw")  # (the wave in its group)
        tok = s.u32(t0 + (wave >> (nwg.bit_length() - 1)) * step, name="atok")
        valid = s.u32(select(tok < self.batch, 1, 0), name="avalid")
        tokc = s.u32(vmin(tok, self.batch - 1), name="atokc")
        with b.when(t0 < self.batch, name="attn_tok"):  # (group 0's token: the workgroup's)
            self._head(b, kern, hh, tokc, valid, wave, lw, nwg)

    def _head(self, b, kern, hh, tok, valid, wave, lw, nwg):
        """Head hh of token tok, by this wave's group (lw its place, nwg its waves)."""
        v, s = b.v, b.s
        qb, kb, vb, cs, kc, vc, attn, poss, sk = kern.load(
            "q", "k", "v", "cs", self.kc, self.vc, "attn", "poss", "sinks"
        )
        nw, group = W // 32, HEADS // KV
        lane = kern.lane
        gfirst = s.u32(wave & (nw - nwg), name="agfirst")  # (the group's first wave)
        span = 4 * nwg  # (positions a trip)
        pv = v.u32(name="apv")
        b.emit(O.global_load(pv, v.u32(tok * 4, name="apo"), poss))
        b.wait(pv)
        pos = s.u32(first_lane(pv) & (LMAX - 1), name="apos")
        b.uniform(pos, why="every lane loaded the token's one position")
        if True:
            kvh = s.u32(hh // group, name="kvh")
            pg, dc = v.u32(lane >> 3, name="apg"), v.u32(lane & 7, name="adc")
            qraw, kraw, vcur = (
                v.u32(n=4, name="aqraw"),
                v.u32(n=4, name="akraw"),
                v.u32(n=4, name="avcur"),
            )
            cosv, sinv = v.f32(n=8, name="acos"), v.f32(n=8, name="asin")
            sink = v.f32(name="asink")
            slot = v.u32(kvh * HD * 2 + dc * 16, name="aslot")
            ti = v.u32(
                tok * 256 + (dc & 3) * 32, name="ati"
            )  # (the table's 8 entries of dims d mod 32)
            b.emit(
                O.global_load(qraw, v.u32((tok * HEADS + hh) * HD * 2 + dc * 16, name="aqo"), qb)
            )
            kvo = v.u32(tok * (KV * HD * 2) + slot, name="akvo")
            b.emit(O.global_load(kraw, kvo, kb))
            b.emit(O.global_load(vcur, kvo, vb))
            b.emit(O.global_load(cosv[0:4], ti, cs))
            b.emit(O.global_load(cosv[4:8], v.u32(ti + 16, name="ati2"), cs))
            b.emit(O.global_load(sinv[0:4], v.u32(ti + 128, name="ats"), cs))
            b.emit(O.global_load(sinv[4:8], v.u32(ti + 144, name="ats2"), cs))
            b.emit(O.global_load(sink, v.u32(hh * 4, name="asko"), sk))
            if self.window:
                start = s.u32(
                    vmax(pos, self.window - 1) - (self.window - 1), name="astart"
                )  # (max: the range proof)
            else:
                start = s.u32(0, name="astart")
            npos = s.u32(pos + 1 - start, name="anpos")
            trips = s.u32((npos + span - 1) >> (span.bit_length() - 1), name="atrips")
            row = KV * HD * 2
            cbase = s.u32(tok * (LMAX * KV * HD * 2), name="acb")
            kw, vw = v.u32(n=4, name="akw"), v.u32(n=4, name="avw")
            j = s.u32(0, name="aj")

            before = s.u32(pos - start, name="abefore")

            def issue():  # trip j's cache rows (this position's is in registers, and stored below)
                rel = v.u32(j * span + lw * 4 + pg, name="arel")
                with b.lanes(rel < before):
                    off = v.u32(cbase + (start + rel) * row + kvh * HD * 2 + dc * 16, name="aoff")
                    b.emit(O.global_load(kw, off, kc))
                    b.emit(O.global_load(vw, off, vc))

            issue()
            b.wait(qraw, kraw, cosv, sinv)
            x4 = v.u32(lane ^ 4, name="ax4")

            def rope(
                raw, nm
            ):  # y_d = x_d cos - x_(d+32) sin (d < 32), x_d cos + x_(d-32) sin (d >= 32)
                out = v.u32(n=4, name=nm)
                for e in range(4):
                    pr = v.u32(shuffle(raw[e], x4), name="apr4")
                    ys = []
                    for h in range(2):
                        i = 2 * e + h
                        x0, xp = unpack(raw[e], "f16", at=h), unpack(pr, "f16", at=h)
                        sp = v.f32(select(dc < 4, -1.0, 1.0) * sinv[i], name="asp")
                        ys.append(v.f32(x0 * cosv[i] + xp * sp, name="ary"))
                    (out[e],) = to_half(b, ys, "f16")
                return out

            qw, kcur = rope(qraw, "aqw"), rope(kraw, "akcur")
            first = (hh & (group - 1)) == 0
            appends = b.when(first & (valid != 0), name="attn_append")
            with appends, b.when(lw == 0, name="attn_first"), b.lanes(lane < 8):
                b.wait(vcur)
                crow = v.u32(cbase + pos * row + slot, name="acrow")
                b.emit(O.global_store(crow, kcur, kc))
                b.emit(O.global_store(crow, vcur, vc))
            m = v.f32(-1e30, name="am")
            den = v.f32(0.0, name="aden")
            acc = [v.f32(0.0, name=f"aacc{d}") for d in range(8)]
            for _ in b.loop(trips, name="apass"):
                rel = v.u32(j * span + lw * 4 + pg, name="arel2")
                with b.lanes(rel < npos):
                    b.wait(kw)
                    now = (start + rel) == pos
                    for e in range(4):
                        kw[e] = select(now, kcur[e], kw[e])
                    part = v.f32(0.0, name="apart")
                    for e in range(4):
                        for h in range(2):
                            part[...] = part + unpack(qw[e], "f16", at=h) * unpack(
                                kw[e], "f16", at=h
                            )
                    sc = v.f32(across(part, "add", 8) * (0.125 * LOG2E), name="asc")
                    mn = v.f32(vmax(m, sc), name="amn")
                    sf, pr_ = v.f32(exp2(m - mn), name="asf"), v.f32(exp2(sc - mn), name="apr")
                    m[...] = mn
                    den[...] = den * sf + pr_
                    b.wait(vw, vcur)
                    for e in range(4):
                        vw[e] = select(now, vcur[e], vw[e])
                    for e in range(4):
                        for h in range(2):
                            acc[2 * e + h][...] = acc[2 * e + h] * sf + pr_ * unpack(
                                vw[e], "f16", at=h
                            )
                j[...] = j + 1
                issue()
            b.wait(kw, vw)
            x8, x16 = v.u32(lane ^ 8, name="ax8"), v.u32(lane ^ 16, name="ax16")
            gm = v.f32(vmax(m, shuffle(m, x8)), name="aM")
            gm[...] = vmax(gm, shuffle(gm, x16))
            f = v.f32(exp2(m - gm), name="af")
            vals = [v.f32(den * f, name="adf")] + [v.f32(a * f, name="aaf") for a in acc]
            for x in (x8, x16):
                for val in vals:
                    val[...] = val + shuffle(val, x)
            with b.lanes(lane < 8):
                with b.lanes(lane == 0):
                    b.emit(O.ds_write(self.red.at(wave), gm))
                    b.emit(O.ds_write(self.red.at(nw + wave), vals[0]))
                for k_ in range(8):
                    b.emit(O.ds_write(self.pv.at(wave, dc * 8 + k_), vals[1 + k_]))
            b.wait(self.red, self.pv)
            b.barrier("attn: the waves' partials")
            with b.when(lw == 0, name="attn_reduce"):  # (each group's first wave: its partials)
                ms, ds_ = (
                    [v.f32(name="ami") for _ in range(nwg)],
                    [v.f32(name="adi") for _ in range(nwg)],
                )
                ws = [v.u32(gfirst + i, name="awi") for i in range(nwg)]
                for i in range(nwg):
                    b.emit(O.ds_read(ms[i], self.red.at(ws[i])))
                    b.emit(O.ds_read(ds_[i], self.red.at(v.u32(ws[i] + nw, name="awd"))))
                b.wait(*ms, *ds_, sink)
                sk2 = v.f32(sink * LOG2E, name="aS")
                wm = v.f32(sk2, name="aMx")  # (the sink in the max and the denominator: no value)
                for i in range(nwg):
                    wm[...] = vmax(wm, ms[i])
                tot = v.f32(exp2(sk2 - wm), name="atot")
                y0, y1 = v.f32(0.0, name="ay0"), v.f32(0.0, name="ay1")
                for i in range(nwg):  # lane l: dims 2 l, 2 l + 1
                    gw = v.f32(exp2(ms[i] - wm), name="ag")
                    a0, a1 = v.f32(name="aa0"), v.f32(name="aa1")
                    b.emit(O.ds_read(a0, self.pv.at(ws[i], 2 * lane)))
                    b.emit(O.ds_read(a1, self.pv.at(ws[i], 2 * lane + 1)))
                    b.wait(a0, a1)
                    tot += ds_[i] * gw
                    y0 += a0 * gw
                    y1 += a1 * gw
                inv = v.f32(rcp(tot), name="ainv")
                (out,) = to_half(
                    b, [v.f32(y0 * inv, name="ao0"), v.f32(y1 * inv, name="ao1")], "f16"
                )
                ao = v.u32(((tok * HEADS + hh) * HD + 2 * lane) * 2, name="aoo")
                with b.when(valid != 0, name="attn_store"):
                    b.emit(O.global_store(ao, out, attn))
            b.barrier("attn: the reads done")


class Router(mk.Stage):
    """Workgroup e < NE: token b's logit e = hn[b] . Wr[e] + br[e] (f32), in mailbox e batch + b."""

    name = "router"

    def __init__(self, batch=1):
        self.batch, self.mails = batch, NE * batch
        self.reads, self.writes = {"hn": Whole()}, {"logits": Mail(NE * batch)}

    def declare(self, lds):
        """The waves' partial dot products, a token's each."""
        self.red = lds.region("red", (W // 32 * self.batch,), "b32")

    def main(self, b, kern):
        """Workgroups 0 .. NE - 1, an expert's logits each."""
        v, s = b.v, b.s
        hn, wr, br = kern.load("hn", "wr", "br")
        tid, lane, wg = kern.tid, kern.lane, kern.wgid
        nb, nw = self.batch, W // 32
        with b.when(wg < NE, name="router_mine"):
            parts = [v.f32(0.0, name="rpart") for _ in range(nb)]
            for r in range(2):
                c = v.u32(tid + 256 * r, name="rc")
                with b.lanes(c < CHUNKS):
                    w8 = v.f32(n=8, name="rw")
                    wo = v.u32((wg * H + c * 8) * 4, name="rwo")
                    b.emit(O.global_load(w8[0:4], wo, wr))
                    b.emit(O.global_load(w8[4:8], v.u32(wo + 16, name="rwo2"), wr))
                    xs = [v.u32(n=4, name="rx") for _ in range(nb)]
                    for tok, x in enumerate(xs):
                        b.emit(O.global_load(x, v.u32(tok * H * 2 + c * 16, name="rxo"), hn))
                    b.wait(w8, *xs)
                    for tok, x in enumerate(xs):
                        for e in range(8):
                            parts[tok] += unpack(x[e // 2], "f16", at=e % 2) * w8[e]
            wave = s.u32(kern.wave, name="rwave")
            for tok, pt in enumerate(parts):
                ws = v.f32(across(pt, "add", 32), name="rws")
                with b.lanes(lane == 0):
                    b.emit(O.ds_write(self.red.at(v.u32(tok * nw + wave, name="rri")), ws))
            b.wait(self.red)
            b.barrier("router: the waves' sums")
            with b.waves([0]):
                bias = v.f32(name="rbias")
                b.emit(O.global_load(bias, v.u32(wg * 4, name="rbo"), br))
                tok = v.u32(vmin(lane, nb - 1), name="rtok")  # (lane b < batch: token b's)
                got = [v.f32(name="rt") for _ in range(nw)]
                logit = v.f32(0.0, name="rlogit")
                with b.lanes(lane < nb):
                    for i, gt in enumerate(got):
                        b.emit(O.ds_read(gt, self.red.at(v.u32(tok * nw + i, name="rro"))))
                    b.wait(bias, *got)
                    logit[...] = bias
                    for gt in got:
                        logit += gt
                bits = v.u32(u32(logit), name="rbits")
                self.mail.put("router", v.u32(wg * nb + tok, name="rmb"), [bits], lanes=lane < nb)
            b.barrier("router: the reads of red done")


class Routing:
    """Each token's 4 chosen experts and their weights, the batch's chosen experts as slots.

    Wave 0 polls the NE batch mailboxes (lane e: expert e's logits), picks each token's 4 (ties:
    the lower expert; their softmax the weights) and numbers the experts any token chose: slot
    s < U holds expert E[s] and its weight for each token (0: the token did not choose it). LDS
    hands them to the waves: U in an SGPR of every wave, E and the weights read from the LDS.
    """

    def __init__(self, batch=1):
        self.batch = batch

    def lds_words(self):
        """The LDS words: U, E[NE], the weights [NE][batch]."""
        return 1 + NE + NE * self.batch

    def fetch(self, b, kern, mail, lds):
        """The routing into lds (an LDS region of lds_words); self.u: the slots."""
        v, s = b.v, b.s
        lane, nb = kern.lane, self.batch
        self.lds = lds
        (err,) = kern.load("err")  # (outside the wave block: the kernel loads it again after)
        with b.waves([0]):
            reads = [
                (v.u32(lane * nb + tok + mail.base["router"], name="ridx"), 0, lane < NE)
                for tok in range(nb)
            ]
            vals, arrived = mail.xs.poll(reads, spin=mk.SPIN, on_timeout="leave")
            chose = v.u32(0, name="rchose")  # (bit b: token b chose this lane's expert)
            wts = []
            for tok in range(nb):
                x = v.f32(select(lane < NE, as_f32(vals[tok][0]), -3.0e38), name="rx")
                es, ls = [], []
                for _ in range(TOPK):
                    mx = v.f32(across(x, "max", 32), name="rmx")
                    cand = v.f32(select(x == mx, cvt_f32(lane), 64.0), name="rcand")
                    e = v.u32(cvt_u32(across(cand, "min", 32)), name="re")
                    es.append(e)
                    ls.append(mx)
                    x[...] = select(lane == e, -3.0e38, x)
                ws = [v.f32(exp2((lg - ls[0]) * LOG2E), name="rwe") for lg in ls]
                tot = v.f32(ws[0] + ws[1] + ws[2] + ws[3], name="rtot")
                inv = v.f32(rcp(tot), name="rinv")
                wt = v.f32(0.0, name="rwt")
                for r in range(TOPK):
                    wt[...] = select(lane == es[r], ws[r] * inv, wt)
                    chose[...] = select(lane == es[r], chose | (1 << tok), chose)
                wts.append(wt)
            used = s.mask(chose != 0, name="rused")
            slot = v.u32(rank(used), name="rslot")
            nu = s.u32(popcount(used), name="rnu")
            with b.lanes(chose != 0):
                b.emit(O.ds_write(lds.at(v.u32(1 + slot, name="reo")), v.u32(lane, name="rln")))
                for tok, wt in enumerate(wts):
                    wo = v.u32(1 + NE + slot * nb + tok, name="rwo")
                    b.emit(O.ds_write(lds.at(wo), wt))
            with b.lanes(lane == 0):
                b.emit(O.ds_write(lds.at(0), v.u32(nu, name="rnuv")))
                with b.when(arrived == 0, name="route_late"):
                    b.emit(O.global_store(v.u32(4, name="reo2"), v.u32(1, name="rev"), err))
                with b.when(kern.wgid == 0, name="route_stat"):  # (err[2]: the slots, a statistic)
                    b.emit(O.global_store(v.u32(8, name="reo3"), v.u32(nu, name="rnus"), err))
        b.wait(lds)
        b.barrier("routing: the slots in LDS")
        got = v.u32(name="rget")
        b.emit(O.ds_read(got, lds.at(0)))
        b.wait(got)
        self.u = s.u32(first_lane(got), name="rU")
        b.uniform(self.u, why="every wave read wave 0's LDS word after a barrier")

    def eid(self, b, slot):
        """Slot slot's expert (an SGPR: the LDS word every lane read)."""
        v, s = b.v, b.s
        x = v.u32(name="reid")
        b.emit(O.ds_read(x, self.lds.at(v.u32(1 + slot, name="reidx"))))
        b.wait(x)
        e = s.u32(first_lane(x), name="rE")
        b.uniform(e, why="every lane read one LDS word")
        return e

    def weight(self, b, slot, tok):
        """Token tok's weight of slot slot (per lane: tok a vector)."""
        v = b.v
        x = v.f32(name="rwgt")
        b.emit(O.ds_read(x, self.lds.at(v.u32(1 + NE + slot * self.batch + tok, name="rwix"))))
        b.wait(x)
        return x


def _div(s, u, d, top, name):
    """U // d (a scalar u < top) by a multiply and a shift, checked exact over 0 .. top - 1."""
    if d & (d - 1) == 0:
        return s.u32(u >> (d.bit_length() - 1), name=name)
    for sh in range(16, 32):
        m = -(-(1 << sh) // d)
        if top * m < 1 << 32 and all((x * m) >> sh == x // d for x in range(top)):
            return s.u32((u * m) >> sh, name=name)
    raise ValueError(f"no multiply-shift for // {d} below {top}")


class _ExpertSplit(mk._Split):
    """The routed experts' rows as one matrix: unit u -> slot u / per's expert's row group.

    The units: U per (the routing's slots, after its wait); a unit past them (a workgroup with
    none) reads the last slot's.
    """

    EXTRA = ()

    def _setup(self):
        super()._setup()
        st = self.stage
        self.units[...] = st.routing.u * st.per

    def _slot(self, u):
        st = self.stage
        slot = _div(self.b.s, u, st.per, NE * st.per + WGS, "slot")
        return self.b.s.u32(vmin(slot, st.routing.u - 1), name="slotc")

    def _phys(self, u, slot=None):
        s, st = self.b.s, self.stage
        slot = self._slot(u) if slot is None else slot
        e = st.routing.eid(self.b, slot)
        return s.u32(e * st.per + u - slot * st.per, name="pgrp")

    def map_unit(self, u):
        """Unit u's expert's row group."""
        return self._phys(u)

    def prologue(self):  # (the store's pointers, once: store runs in the walk's loop)
        self.extra = dict(zip(self.EXTRA, self.kern.load(*self.EXTRA), strict=True))
        super().prologue()


class _GUSplit(_ExpertSplit):
    """gu's store: gate and up (+ their expert's bias), the clamped SwiGLU.

    act[slot][token][FF]: every token's (the GEMV's rows of A are the batch).
    """

    EXTRA = ("gub", "act")

    def store(self, n0):
        b, lay, st = self.b, self.lay, self.stage
        v, s = b.v, b.s
        gb, act = self.extra["gub"], self.extra["act"]
        unit = s.u32(n0 >> (lay.rows.bit_length() - 1), name="gunit")
        slot = self._slot(unit)
        pbase = s.u32(self._phys(unit, slot) * lay.rows, name="gprow")  # (physical rows' first)
        for j, c, row, col, gate, up in self.fragments(n0, glu=True):
            pc = v.u32(col - n0 + pbase, name="gpc")
            bg, bu = v.f32(n=4, name="gbg"), v.f32(n=4, name="gbu")
            b.emit(O.global_load(bg, v.u32(pc * 4, name="gbo"), gb))
            b.emit(O.global_load(bu, v.u32((pc + 16) * 4, name="gbo2"), gb))
            b.wait(bg, bu)
            ys = []
            for e in range(4):
                g = v.f32(vmin(gate[e] + bg[e], 7.0), name="gg")
                uu = v.f32(vmax(vmin(up[e] + bu[e], 7.0), -7.0), name="gu")
                sig = v.f32(rcp(1.0 + exp2(g * (-1.702 * LOG2E))), name="gsig")
                ys.append(v.f32(g * sig * (uu + 1.0), name="gy"))
            # (the expert's column: its slot's act rows, a token's row each)
            ecol = v.u32((n0 >> 1) + 16 * (j // 2) + self.h * 8 + 4 * c - slot * FF, name="gec")
            with b.lanes(row < st.batch):
                off = v.u32(((slot * st.batch + row) * FF + ecol) * 2, name="goff")
                b.emit(O.global_store(off, to_half(b, ys, "f16"), act))


class _DownSplit(_ExpertSplit):
    """down's store: a unit's rows of A its slot's act rows (a_row0), into acc[token].

    Each token's row weighted (its weight of the slot; 0: not routed, skipped), the bias added.
    """

    EXTRA = ("dnb", "acc")

    def a_row0(self, u):
        """The slot's act rows."""
        return self.b.s.u32(self._slot(u) * self.stage.batch, name="darow")

    def store(self, n0):
        b, lay, st = self.b, self.lay, self.stage
        v, s = b.v, b.s
        db, acc = self.extra["dnb"], self.extra["acc"]
        unit = s.u32(n0 >> (lay.rows.bit_length() - 1), name="dunit")
        slot = self._slot(unit)
        eid = st.routing.eid(b, slot)
        for _, _, row, col, tot, _ in self.fragments(n0):
            rr = v.u32(col - slot * H, name="drr")  # (the expert's output row)
            with b.lanes(row < st.batch):
                wgt = st.routing.weight(b, slot, row)
                bias = v.f32(n=4, name="dbias")
                with b.lanes(wgt != 0.0):
                    b.emit(O.global_load(bias, v.u32((eid * H + rr) * 4, name="dbo"), db))
                    b.wait(bias)
                    for e in range(4):
                        val = v.f32((tot[e] + bias[e]) * wgt, name="dval")
                        b.emit(
                            O.op(
                                "global_atomic_add_f32",
                                v.u32((row * H + rr + e) * 4, name="dacc"),
                                val,
                                acc,
                                **_hooks.coherent(),
                                comment="the expert's weighted row into the token's acc",
                            )
                        )


class ExpertGU(mk.Gemv):
    """The routed experts' gate and up (interleaved by 16 rows) on hn: act [slot][token][FF]."""

    dynamic = True  # (its weights are the routing's experts: fetched after the wait)
    split = _GUSplit

    def __init__(self, bp, routing, batch=1):
        super().__init__("gu", bp, "hn", "actdummy", NE * 2 * FF, m=batch, claim=0)
        self.routing, self.batch = routing, batch
        self.per = 2 * FF // self.parts.lay.rows
        self.reads = {"hn": Whole(), "logits": Whole()}
        self.writes = {"act": Rows(self.parts.lay.rows // 2, 0, WGS)}

    def fields(self):
        """Its own and the experts' gate and up biases."""
        return super().fields() | {"gub": ptr}

    def declare(self, lds):
        """Its own and the routing's hand-off."""
        super().declare(lds)
        self.lroute = lds.region("route", (self.routing.lds_words(),), "b32")

    def prologue(self):
        """The routing, then the first unit's W (its expert's)."""
        self.routing.fetch(self.b, self.kern, self.mail, self.lroute)
        super().prologue()


class ExpertDown(mk.Gemv):
    """The routed experts' down on their act rows (M batch), weighted into acc [token][H]."""

    split = _DownSplit

    def __init__(self, bp, routing, batch=1):
        super().__init__("down", bp, "act", "actdummy", NE * H, m=batch)
        self.routing, self.batch = routing, batch
        self.per = H // self.parts.lay.rows
        self.reads = {"act": Whole()}
        self.writes = {}  # (acc, by atomics; read by the next launch)

    def fields(self):
        """Its own and the experts' down biases."""
        return super().fields() | {"dnb": ptr}


CLAIMS = 1
"""The claimed walks' counters, zeroed by norm1: gu's. The co-resident workgroups of a WGP run at
different rates (the oldest's waves first): at batch 8, gu's last workgroup ended 41 us after its
first with the static split, 4 - 7 us claimed; the step 12689 -> 12557 us (most of the spread was
the WGP's own time, its younger workgroups running alone at the end). down's units are fewer (3 a
workgroup at batch 1): claimed two row groups ahead, its tail grew (batch 1: 4606 -> 4738 us)."""

BUFFERS = (
    "hin",
    "accin",
    "x",
    "xn",
    "q",
    "k",
    "v",
    "attn",
    "h1",
    "hn",
    "act",
    "actdummy",
    "acc",
    "claims",
    "g1",
    "g2",
    "cs",
    "kc",
    "vc",
    "sinks",
    "wr",
    "br",
    "poss",
)


def stages(bps, window, batch=1):
    """A layer's stages (hin, accin in; h1, acc out) for batch tokens (rows).

    window: the attention's (0: all positions).
    """
    bps = dict(bps)
    nb = batch
    routing = Routing(nb)
    return [
        Norm(
            "norm1",
            "hin",
            "g1",
            "xn",
            add="accin",
            xout="x",
            zero=[("acc", nb * H), ("claims", CLAIMS)],
            batch=nb,
        ),
        mk.Gemv("q", bps["q"], "xn", "q", HEADS * HD, m=nb),
        mk.Gemv("k", bps["k"], "xn", "k", KV * HD, first=32, m=nb),
        mk.Gemv("v", bps["v"], "xn", "v", KV * HD, first=64, m=nb),
        Attention(window, batch=nb),
        mk.Gemv("o", bps["o"], "attn", "h1", H, r="x", m=nb),
        Norm("norm2", "h1", "g2", "hn", batch=nb),
        Router(nb),
        ExpertGU(bps["gu"], routing, nb),
        ExpertDown(bps["down"], routing, nb),
    ]


def gen_layer(bps=(), window=0, laps=False, batch=1):
    """A layer's kernel for batch tokens (bps: Checkpoint.layer's build parameters)."""
    name = f"gptoss_layer_w{window}_b{batch}" + ("_laps" if laps else "")
    return mk.build(stages(bps, window, batch), name, {n: ptr for n in BUFFERS}, laps=laps)


def gen_tail(bp=(), batch=1):
    """The tail's kernel: the final norm (of h1 + acc) and the LM head (f32 logits [batch])."""
    st = [
        Norm("normf", "hin", "gf", "xn", add="accin", batch=batch),
        mk.Gemv("lm", bp, "xn", "logits", VOCAB, m=batch),
    ]
    bufs = {n: ptr for n in ("hin", "accin", "xn", "gf", "logits")}
    return mk.build(st, f"gptoss_tail_b{batch}", bufs)


# ---- the checkpoint ----------------------------------------------------------------------------


def ragged(bp, k=H):
    """Build parameters planned at a K of whole rounds, walked at k (gemm.skinny's ragged K).

    Unstaggered, lb the largest up to the planned that divides k's blocks.
    """
    from examples.gfx1201.gemm.skinny import kb

    units = k // kb(bp["dtype"])
    lb = max(x for x in range(1, bp["lb"] + 1) if units % x == 0)
    return bp | {"k": k, "stagger": False, "lb": lb}


def planned(w, m, options=None):
    """Skinny's build parameters for weight w at M m.

    Planned at K of whole rounds (a multiple of 512), walked ragged at w's K.
    """
    import dataclasses

    kr = -(-w.k // 512) * 512
    opts = options or plan.Options()
    bp = dict(plan.plan(dataclasses.replace(w, k=kr), m, "f16", opts).build_params())
    return ragged(bp, w.k) if kr != w.k else bp


def interleave(g, u):
    """Gate and up [E][N][...] -> [E * 2N][...]: per expert 16-row blocks gate, up, gate, up, .."""
    e, n = g.shape[:2]
    return np.stack(
        [g.reshape(e, n // 16, 16, *g.shape[2:]), u.reshape(e, n // 16, 16, *u.shape[2:])], 2
    ).reshape(e * 2 * n, *g.shape[2:])


ROLE = {
    "q": (True, None, False, False),
    "k": (True, None, False, False),
    "v": (True, None, False, False),
    "o": (True, None, True, False),
    "gu": (False, None, False, False),
    "down": (False, None, False, False),
}


# the virtual matrices' rows and M: the 4 chosen experts' rows as one
VIRT = {
    "q": (HEADS * HD, 1),
    "k": (KV * HD, 1),
    "v": (KV * HD, 1),
    "o": (H, 1),
    "gu": (TOPK * 2 * FF, 1),
    "down": (TOPK * H, TOPK),
}


class Checkpoint:
    """A gpt-oss GGUF file: the layers' weights and build parameters, head, embedding, rope."""

    def __init__(self, path):
        self.g = Gguf(path)

    def f32(self, name):
        """A tensor's values as f32."""
        return np.ascontiguousarray(self.g.raw(name)[1].astype(np.float32))

    def packed(self, name):
        """A block-type tensor converted (gemm.convert's records: the file's bytes)."""
        fmt, raw = self.g.raw(name)
        return convert.to_records(fmt, np.asarray(raw).reshape(-1, raw.shape[-1]))

    def layer(self, li):
        """Layer li's packed weights {q k v o gu down}, its f32 / f16 tensors, build parameters."""
        p = {n: self.packed(f"blk.{li}.attn_{n}.weight") for n in ("q", "k", "v")}
        p["o"] = self.packed(f"blk.{li}.attn_output.weight")
        fmt, gr = self.g.raw(f"blk.{li}.ffn_gate_exps.weight")
        _, ur = self.g.raw(f"blk.{li}.ffn_up_exps.weight")
        p["gu"] = convert.to_records(fmt, interleave(gr, ur))
        _, dr = self.g.raw(f"blk.{li}.ffn_down_exps.weight")
        p["down"] = convert.to_records(fmt, np.asarray(dr).reshape(-1, dr.shape[-1]))
        exps = (self.f32(f"blk.{li}.ffn_{x}_exps.bias") for x in ("gate", "up"))
        t = {
            "g1": self.f32(f"blk.{li}.attn_norm.weight"),
            "g2": self.f32(f"blk.{li}.post_attention_norm.weight"),
            "sinks": self.f32(f"blk.{li}.attn_sinks.weight"),
            "wr": self.f32(f"blk.{li}.ffn_gate_inp.weight"),
            "br": self.f32(f"blk.{li}.ffn_gate_inp.bias"),
            "gub": interleave(*exps).reshape(-1),
            "dnb": self.f32(f"blk.{li}.ffn_down_exps.bias").reshape(-1),
        }
        for n, x in (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output")):
            bias = self.f32(f"blk.{li}.{x}.bias")
            t[f"BIAS_{n}"] = bias.astype(np.float16)  # (the skinny epilogue reads f16)
        bps = []
        for n in ("q", "k", "v", "o", "gu", "down"):
            import dataclasses

            nv, m = VIRT[n]
            w = dataclasses.replace(p[n], n=nv)
            bps.append((n, tuple(sorted(planned(w, m, plan.Options(ROLE[n])).items()))))
        return p, t, tuple(bps)

    def head(self):
        """The LM head (f32 logits: near-ties broken as llama.cpp's f32 logits break them)."""
        p = self.packed("output.weight")
        return p, tuple(sorted((planned(p, 1) | {"out": "f32"}).items()))

    def embedding(self, tok):
        """Token tok's embedding row (f16)."""
        fmt, raw = self.g.raw("token_embd.weight")
        row = np.asarray(raw[tok : tok + 1])
        return getattr(convert, f"decode_{fmt}")(row)[0].astype(np.float16)

    def detokenize(self, toks):
        """The tokens' text."""
        return detokenize(self.g.vocab(), toks)

    def rope_table(self, pos):
        """YaRN NeoX cos and sin for dims 0 .. 31 (ggml's rope_yarn, llama.cpp's constants)."""
        f = self.g.field
        base, factor = f("gpt-oss.rope.freq_base"), f("gpt-oss.rope.scaling.factor")
        n_orig = f("gpt-oss.rope.scaling.original_context_length")
        bf = f("gpt-oss.rope.scaling.yarn_beta_fast")
        bs = f("gpt-oss.rope.scaling.yarn_beta_slow")
        nd, fs = HD, 1.0 / factor

        def corr_dim(nrot):
            return nd * math.log(n_orig / (nrot * 2 * math.pi)) / (2 * math.log(base))

        lo, hi = max(0.0, math.floor(corr_dim(bf))), min(nd - 1.0, math.ceil(corr_dim(bs)))
        mscale = 1.0 + 0.1 * math.log(1.0 / fs)  # (llama.cpp's attn_factor 1, ggml's yarn factor)
        cs, sn = [], []
        for i in range(nd // 2):
            i0 = 2 * i
            te = pos * base ** (-i0 / nd)
            ramp = 1 - min(1.0, max(0.0, (i0 / 2 - lo) / max(0.001, hi - lo)))
            th = fs * te * (1 - ramp) + te * ramp
            cs.append(math.cos(th) * mscale)
            sn.append(math.sin(th) * mscale)
        return np.array(cs + sn, np.float32)

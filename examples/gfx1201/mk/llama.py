"""Llama 3.2 1B decode (GGUF k-quants) as mk megakernels: one a layer, one for the tail.

A layer: norm1 | q k v | attention (rope, this position's k v appended) | o (+ x) | norm2 | gu
(glu) | down (+ h1). The GEMVs are mk.Gemv in each tensor's own GGUF type; gate and up interleaved
by 16-row blocks on the host (the glu epilogue's order). The waits between are mk's: local after
the norms (every workgroup writes the whole normalized vector), none between q, k and v, a group
wait before the attention (its head's q, k, v rows), full before o, norm2 and down.

Measured (RX 9070 XT, Llama-3.2-1B-Instruct Q4_K_M): 1576 us a token (634 tokens/s; llama.cpp
357), the weights' roofline 1263 us. run_llama runs it, check_llama checks a layer on the emulator.
"""

import numpy as np

from examples.gfx1201 import mk
from examples.gfx1201.gemm import convert, plan
from examples.gfx1201.gemm.epilogue import to_half
from examples.gfx1201.mk import All, Rows, Span, Whole
from examples.gfx1201.mk.gguf import Gguf, detokenize
from thin.dsl import O, across, exp2, ptr, rcp, rsq, select, shuffle, unpack
from thin.dsl import max as vmax

H, HEADS, KV, HD, FFN, NLAYER, VOCAB = 2048, 32, 8, 64, 8192, 16, 128256
EPS, LOG2E = 1e-5, 1.4426950408889634
W = mk.W


class Norm(mk.Stage):
    """dst = rmsnorm(src) gamma (f32): every workgroup the whole vector (a reader waits on none)."""

    def __init__(self, name, src, gamma, dst):
        self.name, self.src, self.gamma, self.dst = name, src, gamma, dst
        self.reads, self.writes = {src: Whole()}, {dst: All()}

    def declare(self, lds):
        """The waves' sums of squares."""
        self.red = lds.region("red", (W // 32,), "b32")

    def main(self, b, kern):
        """Lane t: elements 8 t .. 8 t + 7."""
        v, s = b.v, b.s
        src, gamma, dst = kern.load(self.src, self.gamma, self.dst)
        tid, lane = kern.tid, kern.lane
        x, g = v.u32(n=4, name="nx"), v.f32(n=8, name="ng")  # (lane t: elements 8 t .. 8 t + 7)
        b.emit(O.global_load(x, v.u32(tid * 16, name="nxo"), src))
        b.emit(O.global_load(g[0:4], v.u32(tid * 32, name="ng0"), gamma))
        b.emit(O.global_load(g[4:8], v.u32(tid * 32 + 16, name="ng1"), gamma))
        b.wait(x)
        ss = v.f32(0.0, name="ss")
        for e in range(4):
            for h in range(2):
                xe = v.f32(unpack(x[e], "f16", at=h), name="nxe")
                ss += xe * xe
        ws = v.f32(across(ss, "add", 32), name="nws")  # (every lane in: outside the lane-0 region)
        with b.lanes(lane == 0):
            b.emit(O.ds_write(self.red.at(s.u32(kern.wave, name="nwave")), ws))
        b.wait(self.red)
        b.barrier(f"{self.name}: the waves' sums")
        parts = [v.f32(name="nt") for _ in range(W // 32)]
        for i, t in enumerate(parts):
            b.emit(O.ds_read(t, self.red.at(i)))
        b.wait(*parts)
        tot = v.f32(0.0, name="ntot")
        for t in parts:
            tot += t
        inv = v.f32(rsq(tot * (1.0 / H) + EPS), name="ninv")
        b.wait(g)
        ys = [
            v.f32(unpack(x[e], "f16", at=h) * inv * g[2 * e + h], name="ny")
            for e in range(4)
            for h in range(2)
        ]
        b.emit(O.global_store(v.u32(tid * 16, name="nso"), to_half(b, ys, "f16"), dst))
        b.barrier(f"{self.name}: the reads of red done")


class Attention(mk.Stage):
    """Workgroup h < HEADS: head h's output over positions 0 .. pos.

    Rope here (q_h, this position's k), the position's k and v kept in registers and appended to
    the caches by the group's first head. A wave's lane: position group lane / 8 (4 a wave, 32 a
    trip) x an 8-dim slice lane % 8; a score is an 8-lane sum; each lane an online softmax; the 4
    groups combined by shuffles, the waves in LDS.
    """

    name = "attn"

    def __init__(self, kc="kc", vc="vc"):
        self.kc, self.vc = kc, vc
        sh = (HEADS // KV).bit_length() - 1  # (head h: q rows of h, k and v of kv head h >> sh)
        self.reads = {
            "q": Span(HD, length=HD, count=HEADS),
            "k": Span(HD, sh, length=HD, count=HEADS),
            "v": Span(HD, sh, length=HD, count=HEADS),
        }
        self.writes = {"attn": Rows(HD, 0, HEADS)}

    def declare(self, lds):
        """The waves' maxima and denominators, and their partial outputs."""
        nw = W // 32
        self.red = lds.region("ared", (2 * nw,), "b32")
        self.pv = lds.region("apv", (nw, HD), "b32")

    def main(self, b, kern):
        """Workgroups 0 .. HEADS - 1, a head each."""
        v, s = b.v, b.s
        qb, kb, vb, cs, kc, vc, attn, pos = kern.load(
            "q", "k", "v", "cs", self.kc, self.vc, "attn", "pos"
        )
        nw, group = W // 32, HEADS // KV
        wg, lane = kern.wgid, kern.lane
        wave = s.u32(kern.wave, name="awave")
        with b.when(wg < HEADS, name="attn_mine"):
            kvh = s.u32(wg // group, name="kvh")
            pg, dc = v.u32(lane >> 3, name="apg"), v.u32(lane & 7, name="adc")
            qraw, kraw, vcur = (
                v.u32(n=4, name="aqraw"),
                v.u32(n=4, name="akraw"),
                v.u32(n=4, name="avcur"),
            )
            cosv, sinv = v.f32(n=4, name="acos"), v.f32(n=4, name="asin")
            slot = v.u32(kvh * HD * 2 + dc * 16, name="aslot")
            b.emit(O.global_load(qraw, v.u32(wg * HD * 2 + dc * 16, name="aqo"), qb))
            b.emit(O.global_load(kraw, slot, kb))
            b.emit(O.global_load(vcur, slot, vb))
            b.emit(O.global_load(cosv, v.u32(dc * 16, name="aco"), cs))
            b.emit(O.global_load(sinv, v.u32(HD * 2 + dc * 16, name="aso"), cs))
            npos = s.u32(pos + 1, name="anpos")
            trips = s.u32((npos + 31) // 32, name="atrips")
            row = KV * HD * 2
            kw, vw = v.u32(n=4, name="akw"), v.u32(n=4, name="avw")
            j = s.u32(0, name="aj")

            def issue():  # trip j's cache rows (this position's is in registers, and stored below)
                pn = v.u32(j * 32 + wave * 4 + pg, name="apn")
                with b.lanes(pn < pos):
                    off = v.u32(pn * row + kvh * HD * 2 + dc * 16, name="aoff")
                    b.emit(O.global_load(kw, off, kc))
                    b.emit(O.global_load(vw, off, vc))

            issue()  # (before the waits below: the cache does not wait on the rope)
            b.wait(qraw, kraw, cosv, sinv)

            def rope(raw, nm):
                out = v.u32(n=4, name=nm)
                for e in range(4):
                    x0, x1 = unpack(raw[e], "f16", at=0), unpack(raw[e], "f16", at=1)
                    (out[e],) = to_half(
                        b,
                        [
                            v.f32(x0 * cosv[e] - x1 * sinv[e], name="ar0"),
                            v.f32(x0 * sinv[e] + x1 * cosv[e], name="ar1"),
                        ],
                        "f16",
                    )
                return out

            qw, kcur = rope(qraw, "aqw"), rope(kraw, "akcur")
            first = (wg & (group - 1)) == 0
            with b.when(first, name="attn_append"), b.waves([0]), b.lanes(lane < 8):
                b.wait(vcur)
                crow = v.u32(pos * row + slot, name="acrow")
                b.emit(O.global_store(crow, kcur, kc))
                b.emit(O.global_store(crow, vcur, vc))
            m = v.f32(-1e30, name="am")  # (scores in log2 units)
            den = v.f32(0.0, name="aden")
            acc = [v.f32(0.0, name=f"aacc{d}") for d in range(8)]
            for _ in b.loop(trips, name="apass"):
                p = v.u32(j * 32 + wave * 4 + pg, name="ap")
                with b.lanes(p < npos):
                    b.wait(kw)
                    now = p == pos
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
                    sf, pr = v.f32(exp2(m - mn), name="asf"), v.f32(exp2(sc - mn), name="apr")
                    m[...] = mn
                    den[...] = den * sf + pr
                    b.wait(vw, vcur)
                    for e in range(4):
                        vw[e] = select(now, vcur[e], vw[e])
                    for e in range(4):
                        for h in range(2):
                            acc[2 * e + h][...] = acc[2 * e + h] * sf + pr * unpack(
                                vw[e], "f16", at=h
                            )
                j[...] = j + 1
                issue()
            b.wait(kw, vw)
            # the wave's 4 groups: their common max, then the rescaled sums (lanes ^ 8, ^ 16)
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
            with b.waves([0]):
                ms, ds_ = (
                    [v.f32(name="ami") for _ in range(nw)],
                    [v.f32(name="adi") for _ in range(nw)],
                )
                for i in range(nw):
                    b.emit(O.ds_read(ms[i], self.red.at(i)))
                    b.emit(O.ds_read(ds_[i], self.red.at(nw + i)))
                b.wait(*ms, *ds_)
                wm = v.f32(ms[0], name="aMx")
                for i in range(1, nw):
                    wm[...] = vmax(wm, ms[i])
                tot, y0, y1 = (
                    v.f32(0.0, name="atot"),
                    v.f32(0.0, name="ay0"),
                    v.f32(0.0, name="ay1"),
                )
                for i in range(nw):  # lane l: dims 2 l, 2 l + 1
                    gw = v.f32(exp2(ms[i] - wm), name="ag")
                    a0, a1 = v.f32(name="aa0"), v.f32(name="aa1")
                    b.emit(O.ds_read(a0, self.pv.at(i, 2 * lane)))
                    b.emit(O.ds_read(a1, self.pv.at(i, 2 * lane + 1)))
                    b.wait(a0, a1)
                    tot += ds_[i] * gw
                    y0 += a0 * gw
                    y1 += a1 * gw
                inv = v.f32(rcp(tot), name="ainv")
                (out,) = to_half(
                    b, [v.f32(y0 * inv, name="ao0"), v.f32(y1 * inv, name="ao1")], "f16"
                )
                b.emit(O.global_store(v.u32((wg * HD + 2 * lane) * 2, name="aoo"), out, attn))
            b.barrier("attn: the reads done")


BUFFERS = ("x", "xn", "q", "k", "v", "attn", "h1", "hn", "act", "out", "g1", "g2", "cs", "kc", "vc")


def stages(bps):
    """A layer's stages (x in, out out), the GEMVs of build parameters bps (name -> parameters)."""
    bps = dict(bps)
    return [
        Norm("norm1", "x", "g1", "xn"),
        mk.Gemv("q", bps["q"], "xn", "q", HEADS * HD),
        mk.Gemv("k", bps["k"], "xn", "k", KV * HD, first=32),
        mk.Gemv("v", bps["v"], "xn", "v", KV * HD, first=64),
        Attention(),
        mk.Gemv("o", bps["o"], "attn", "h1", H, r="x"),
        Norm("norm2", "h1", "g2", "hn"),
        mk.Gemv("gu", bps["gu"], "hn", "act", 2 * FFN),
        mk.Gemv("down", bps["down"], "act", "out", H, r="h1"),
    ]


def gen_layer(bps=(), laps=False):
    """A layer's kernel (bps: Checkpoint.layer's build parameters)."""
    tag = "_".join(
        dict(dict(bps)[n]).get("kscale") or "x" for n in ("q", "k", "v", "o", "gu", "down")
    )
    name = f"llama_layer_{tag}" + ("_laps" if laps else "")
    return mk.build(stages(bps), name, {n: ptr for n in BUFFERS}, laps=laps)


def gen_tail(bp=()):
    """The tail's kernel: the final norm and the LM head (f16 logits)."""
    st = [Norm("normf", "x", "gf", "xn"), mk.Gemv("lm", bp, "xn", "logits", VOCAB)]
    return mk.build(st, "llama_tail", {n: ptr for n in ("x", "xn", "gf", "logits")})


# ---- the checkpoint ----------------------------------------------------------------------------

EPI = {
    "plain": (False, None, False, False),
    "res": (False, None, True, False),
    "glu": (False, "silu", False, True),
}
ROLE = {"q": "plain", "k": "plain", "v": "plain", "o": "res", "gu": "glu", "down": "res"}
TENSOR = {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output", "down": "ffn_down"}


class Checkpoint:
    """A Llama GGUF file: each layer's packed weights and build parameters, the head, the rope."""

    def __init__(self, path):
        self.g = Gguf(path)

    def tensor(self, name):
        """F32 / F16 values, or a block type's (fmt, raw rows)."""
        fmt, raw = self.g.raw(name)
        return np.asarray(raw) if fmt in ("F32", "F16") else (fmt, raw)

    def packed(self, name):
        """A k-quant (or legacy) tensor converted (gemm.convert)."""
        fmt, raw = self.tensor(name)
        return convert.to_kquant(fmt, np.asarray(raw))

    def gate_up(self, li):
        """Layer li's gate and up interleaved by 16-row blocks (the glu epilogue's order)."""
        fg, rg = self.tensor(f"blk.{li}.ffn_gate.weight")
        fu, ru = self.tensor(f"blk.{li}.ffn_up.weight")
        assert fg == fu
        k = rg.shape[1]
        inter = np.stack([rg.reshape(-1, 16, k), ru.reshape(-1, 16, k)], 1).reshape(-1, k)
        return convert.to_kquant(fg, np.ascontiguousarray(inter))

    def layer(self, li, gu_lb=1):
        """Layer li's packed weights and their build parameters (gu at gu_lb unit blocks)."""
        p = {n: self.packed(f"blk.{li}.{t}.weight") for n, t in TENSOR.items()}
        p["gu"] = self.gate_up(li)
        bps = []
        for n in ("q", "k", "v", "o", "gu", "down"):
            bp = dict(plan.plan(p[n], 1, "f16", plan.Options(EPI[ROLE[n]])).build_params())
            if n == "gu":
                bp["lb"] = gu_lb  # (fewer VGPRs)
            bps.append((n, tuple(sorted(bp.items()))))
        return p, tuple(bps)

    def head(self):
        """The LM head (the tied embedding) and its build parameters."""
        p = self.packed("token_embd.weight")
        return p, tuple(sorted(plan.plan(p, 1, "f16").build_params().items()))

    def rope_table(self, pos):
        """Cos and sin (32 each, f32) at pos, llama 3's rope_freqs applied."""
        base = self.g.field("llama.rope.freq_base")
        freqs = self.tensor("rope_freqs.weight").astype(np.float64)
        i = np.arange(HD // 2)
        ang = pos * base ** (-2 * i / HD) / freqs
        return np.concatenate([np.cos(ang), np.sin(ang)]).astype(np.float32)

    def embedding(self, tok):
        """Token tok's embedding row (f16)."""
        fmt, raw = self.tensor("token_embd.weight")
        row = np.asarray(raw[tok : tok + 1])
        return getattr(convert, f"decode_{fmt}")(row)[0].astype(np.float16)

    def detokenize(self, toks):
        """The tokens' text."""
        return detokenize(self.g.vocab(), toks)

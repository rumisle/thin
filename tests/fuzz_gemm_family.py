"""A fuzzer for the gfx1201 GEMM family (examples/gfx1201/gemm) on the emulator.

Each case draws a random valid combination: a weight form (16-bit, 8-bit with scales, the pairs,
every GGUF type through the converters), half, K (odd factors too: 960, 1152, 2880, ...), runtime M
and N within their bucket (edges, non-multiples), an epilogue, an output quantization or f32 out,
W's rows padded (ldb) and side16 as the converters make them, and plan knobs forced off their
defaults (skinny's waves / units / row blocks / stagger; dense's tile, stream-K and its slots). It
is planned and bound through the production path (plan.plan, the kernel's host binding), emulated
under four schedules (default; reversed with jitter; every workgroup resident at once in fine
quanta; one at a time), with exact-size buffers, D filled with a different sentinel each run and
the kernel's scratch poisoned (a read of a byte of it the kernel did not write, a failure), then
checked (a fifth of the cases instead plan a model's N x K in the drawn format: production's plan
must build, or refuse with its reason):

- bit for bit equal across the schedules (an unwritten output byte keeps its run's sentinel);
- against the f64 reference within the half's tolerance (the integer paths' sums exactly);
- the frame: inputs left as they were, bytes past an output untouched.

A failure is shrunk to a smaller failing case and printed as a one-line repro.

    uv run python tests/fuzz_gemm_family.py --seconds 180 --seed 1      # a budget run, in parallel
    uv run python tests/fuzz_gemm_family.py --seconds 180 --jobs 1      # one process
    uv run python tests/fuzz_gemm_family.py --case '{...}'               # one case (a repro)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import warnings
from math import gcd

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 2)[0])

from examples.gfx1201.gemm.formats import layout

# ---- the forms ----------------------------------------------------------------------------------

PAIRS = {  # pair form: (code range, groups)
    "w4": (16, (32, 64, 128)),
    "w2": (4, (32, 64, 128)),
    "w1": (2, (64, 128)),
    "w8g": (256, (32, 128)),
    "w3": (8, (16, 32, 64)),
    "w5": (32, (16, 32, 64)),
    "w6": (64, (16, 32, 64)),
}
KQ = ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k")
BLOCKS = ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl", "iq4_xs", "mxfp4")
GRIDS = ("iq2_xxs", "iq3_xxs", "iq2_xs", "iq2_s", "iq3_s", "iq1_s", "iq1_m")
GGUF = (*KQ, *BLOCKS, *GRIDS, "tq1_0", "tq2_0", "nvfp4")
CKPT = ("gptq_sym", "gptq_v2", "awq", "ct")  # (4-bit checkpoints through their converters)
FORMS = ("f16", "bf16", "fp8", "i8", *(f"pair:{p}" for p in PAIRS), *GGUF, "nf4")
FORMS += tuple(f"ckpt:{c}" for c in CKPT)
NF4 = (
    -1.0,
    -0.6962,
    -0.5251,
    -0.3949,
    -0.2844,
    -0.1848,
    -0.0911,
    0.0,
    0.0796,
    0.1609,
    0.2461,
    0.3379,
    0.4407,
    0.5626,
    0.7230,
    1.0,
)  # (bitsandbytes' code: the 16-bit table path)
SPAN = 256  # (a GGUF super-block's k; the block types' 32 divides it)

MS = (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 200)
KF = (1, 2, 3, 4, 5, 6, 8, 9, 12, 15, 18, 21, 24, 30, 36, 45, 48)  # K = 64 f (2880 = 64 x 45)
SCHEDS = (
    None,
    {"order": "reverse", "wave_jitter": 13},
    {"resident": 0, "quantum": 4, "jitter": 11},  # (every workgroup at once, interleaved finely)
    {"resident": 1},
)
BUDGET = 1 << 19  # N K at most (keeps a case near a second)


def _lcm(a, b):
    return a * b // gcd(a, b)


WIDE = 0.1  # (the share of wide grids: N to 4096, short K)
REAL = 0.2  # (the share of plan cases: a model's N x K, the production plan built, not emulated)


def draw(rng) -> dict:
    """A random case (JSON-able): the parameters only; the data comes from its seed."""
    form = str(rng.choice(FORMS))
    case = {"form": form, "seed": int(rng.integers(1 << 30))}
    case["half"] = "bf16" if form == "bf16" else str(rng.choice(["f16", "bf16"], p=[0.75, 0.25]))
    if form in ("f16", "fp8", "i8"):
        case["half"] = "f16" if form != "f16" or rng.random() < 0.75 else "bf16"
    if form.startswith("pair:"):
        gs = PAIRS[form[5:]][1]
        case["g"] = int(rng.choice(gs))
        case["zero"] = str(rng.choice(["ab", "sz"])) if form[5:] != "w8g" else "sz"
    if form.startswith("ckpt:"):  # (a group of 32 .. 128, or -1: one across K; act-order)
        case["g"] = int(rng.choice([32, 64, 128] + ([-1] if form != "ckpt:awq" else [])))
        if form != "ckpt:awq" and case["g"] != -1 and rng.random() < 0.5:
            case["act"] = True
    unit = 64
    if form.startswith("ckpt:") and case["g"] > 0:
        unit = _lcm(64, case["g"])
    elif form in GGUF:
        unit = SPAN if form in (*KQ, *GRIDS, "iq4_xs", "tq1_0", "tq2_0") else 64
    elif form.startswith("pair:"):
        unit = _lcm(64, case["g"])
    ks = [64 * f for f in KF if (64 * f) % unit == 0 and 64 * f <= 4096]
    wide = rng.random() < WIDE and min(ks) <= 256  # (a wide grid: many workgroups, short K)
    case["k"] = int(rng.choice([x for x in ks if x <= 256] if wide else ks))
    case["m"] = int(rng.choice(MS))
    nmax = max(16, min(4096 if wide else 512, BUDGET * (2 if wide else 1) // case["k"]) // 16 * 16)
    n = 16 * int(rng.integers(nmax // 32 if wide else 1, max(1, nmax // 16) + 1))
    case["n"] = n
    epi = {}
    if rng.random() < 0.3:
        epi["bias"] = True
    if rng.random() < 0.3:
        epi["act"] = str(rng.choice(["silu", "gelu_tanh"]))
    if rng.random() < 0.2:
        epi["res"] = True
    if rng.random() < 0.08 and "act" in epi:
        epi["glu"] = True
    case["epi"] = epi
    if rng.random() < 0.08:
        case["oquant"] = [str(rng.choice(["i8", "fp8"])), int(rng.choice([32, 64]))]
    elif rng.random() < 0.08:
        case["out"] = "f32"
    if rng.random() < 0.25:
        case["ldb"] = True
    knobs = {}
    if rng.random() < 0.6:  # (knobs: each forced at random; the build refuses what it can't)
        if rng.random() < 0.4:
            knobs["sl"] = int(rng.integers(1, 9))
        if rng.random() < 0.4:
            knobs["lb"] = int(rng.choice([1, 2, 3, 4, 5, 6, 8]))
        if rng.random() < 0.25:
            knobs["wr"] = int(rng.choice([1, 2, 4]))
        if rng.random() < 0.25:
            knobs["stagger"] = bool(rng.random() < 0.5)
        if rng.random() < 0.3:
            from examples.gfx1201.gemm import plan

            knobs["tile"] = [int(x) for x in plan.TILES[int(rng.integers(len(plan.TILES)))]]
        if rng.random() < 0.25:
            knobs["stream"] = bool(rng.random() < 0.5)
        if knobs.get("stream") and rng.random() < 0.5:  # (stream-K's workgroups: few to many)
            knobs["slots"] = int(rng.choice([1, 2, 3, 4, 5, 8, 16, 33, 48]))
    case["knobs"] = knobs
    if rng.random() < REAL:  # (production's plan at a model's shape, built, not run)
        import test_gemm_family as tgf

        n, k = tgf.MODEL_SHAPES[int(rng.integers(len(tgf.MODEL_SHAPES)))]
        m = int(np.exp(rng.uniform(0, np.log(4096))))
        case |= {"real": [n, k], "m": m, "knobs": {}, "ldb": None}
    return case


# ---- the data and the reference ----------------------------------------------------------------


class Skip(Exception):  # noqa: N818 (a case's verdict, not an error)
    """The case is not a valid combination (a build's or a planner's refusal)."""


def weights(case):
    """(the PackedWeight, W [N][K] f64 exact, A codes, A f64, extra arguments, a scale (f64
    [M][N]) on the sums or None): packed as production packs it (weight.pack: the converters, a
    16-bit or 8-bit W), its rows padded (ldb K + 64, the pad 0xFF) where the case asks."""
    from examples.gfx1201.gemm import weight

    c, wv, a, av, extra, scale = _weights(case)
    n, k = case["n"], case["k"]
    if not isinstance(c, weight.PackedWeight):
        c = weight.pack(c, n, k, case["half"] if c["dtype"] == "f16" else None)
    if case.get("ldb") and c.ldb is None:
        c = weight.padded(c, k + 64, 0xFF)
    return c, wv, a, av, extra, scale


def _weights(case):
    from examples.gfx1201.gemm import convert
    from examples.gfx1201.gemm.formats import iq_tables

    rng = np.random.default_rng(case["seed"])
    form, half, m, n, k = case["form"], case["half"], case["m"], case["n"], case["k"]
    a = layout.codes(rng.standard_normal((m, k)), half)
    av = layout.values(a, half)
    extra, scale = {}, None
    if form in ("f16", "bf16"):
        w = layout.codes(rng.standard_normal((n, k)) * 0.1, half)
        return {"B": w, "dtype": "f16"}, layout.values(w, half), a, av, extra, None
    if form in ("fp8", "i8"):
        import test_gemm_family as tgf

        a8, w8, sa, sb, _ = tgf._scaled_inputs(rng, form, m, n, k)
        w8h = layout.host_plane(w8, n, 8).reshape(n, k)  # (W's values: [N][K])
        if form == "i8":
            av = a8.view(np.int8).astype(np.float64)
            wv = w8h.view(np.int8).astype(np.float64)
        else:
            import ml_dtypes

            av = a8.view(ml_dtypes.float8_e4m3fn).astype(np.float64)
            wv = w8h.view(ml_dtypes.float8_e4m3fn).astype(np.float64)
        extra |= {"SA": sa, "SB": sb}
        scale = sa.astype(np.float64)[:, None] * sb.astype(np.float64)[None, :]
        return {"B": w8h, "dtype": form}, wv, a8, av, extra, scale
    if form.startswith("ckpt:"):
        return _checkpoint(case, rng, a, av, half)
    if form.startswith("pair:"):
        p = form[5:]
        qmax = PAIRS[p][0]
        g, zero = case["g"], case["zero"]
        q = rng.integers(0, qmax, (n, k))
        if zero == "ab":
            sa = rng.random((n, k // g)) * 0.02 / qmax + 1e-4
            sb = rng.standard_normal((n, k // g)) * 0.01
            c = convert.pairs(p, q, sa, sb, g, half, "ab")
            s16 = layout.values(layout.codes(sa, half), half)
            b16 = layout.values(layout.codes(sb, half), half)
            wv = q * np.repeat(s16, g, 1) + np.repeat(b16, g, 1)
        else:
            s = rng.random((n, k // g)) * 0.02 / qmax + 1e-4
            z = rng.integers(0, qmax, (n, k // g)).astype(np.float64)
            c = convert.pairs(p, q, s, z, g, half, "sz")
            s16 = layout.values(layout.codes(s, half), half)
            wv = (q - np.repeat(z, g, 1)) * np.repeat(s16, g, 1)
        return c, wv, a, av, extra, None
    if form == "nf4":  # (blocks of 64, absmax f32: the w4 form with the 16-bit table)
        packed = rng.integers(0, 256, n * k // 2).astype(np.uint8)
        absmax = (rng.random(n * k // 64) * 0.1 + 0.01).astype(np.float32)
        wv = convert.decode_bnb4(packed, absmax, NF4, (n, k))
        return convert.bnb4_to_w4(packed, absmax, NF4, (n, k), half=half), wv, a, av, extra, None
    raw = convert.random_gguf(rng, form, n, k)
    if form in KQ:
        c, wv = convert.to_kquant(form, raw), getattr(convert, f"decode_{form}")(raw)
    elif form in BLOCKS:
        c = convert.to_records(form, raw)
        if form == "q8_0":
            wv = convert.decode_q8_0(raw)
        elif form in ("iq4_nl", "iq4_xs"):
            wv = convert.decode_iq4(form, raw)
        elif form == "mxfp4":
            wv = convert.decode_mxfp4(raw)
        else:
            wv = convert.decode_legacy(form, raw)
    elif form in GRIDS:
        if form.startswith("iq1"):
            c, wv = convert.to_iq1(form, raw), convert.decode_iq1(form, raw)
            extra["GRID"] = iq_tables.iq1_table("f16")  # (bytes c + 16 for either half)
        elif form.endswith("_xxs"):
            c, wv = convert.to_iq_xxs(form, raw), convert.decode_iq_xxs(form, raw)
        else:
            c, wv = convert.to_iq_s(form, raw), convert.decode_iq_s(form, raw)
        if "GRID" not in extra:
            extra["GRID"] = np.ascontiguousarray(iq_tables.grid(form.replace("_", "")))
    elif form.startswith("tq"):
        c, wv = convert.to_tq(form, raw), convert.decode_tq(form, raw)
    else:
        c, wv = convert.to_nvfp4(raw), convert.decode_nvfp4(raw)
    return c, np.asarray(wv, np.float64), a, av, extra, None


def _checkpoint(case, rng, a, av, half):
    """A GPTQ / AWQ / compressed-tensors layer through its converter; act-order: W's columns
    permuted by the converter, A gathered the same way (the gather kernel checked bit for bit)."""
    import test_gemm_family as tgf

    from examples.gfx1201.gemm import convert

    fmt, n, k, g = case["form"][5:], case["n"], case["k"], case["g"]
    layer, _ = tgf._source_layer(fmt, rng, n, k, g)
    g_idx = None
    if case.get("act"):  # (each group g columns, scattered)
        g_idx = np.repeat(np.arange(k // g), g)[rng.permutation(k)]
    if fmt == "awq":
        exact, c = convert.decode_awq(**layer), convert.awq_to_w4(**layer, half=half)
    elif fmt == "ct":
        exact = convert.decode_ct_w4a16(**layer, g_idx=g_idx)
        c = convert.ct_w4a16_to_w4(**layer, half=half, g_idx=g_idx)
    else:
        v2 = fmt == "gptq_v2"
        exact = convert.decode_gptq(**layer, v2=v2, g_idx=g_idx)
        c = convert.gptq_to_w4(**layer, v2=v2, g_idx=g_idx, half=half)
    perm = c.perm
    if perm is None:
        return c, exact, a, av, {}, None
    import thin
    from examples.gfx1201.gemm import activations

    m = a.shape[0]
    gk = thin.compile(activations.build_gather)  # (16-bit values: either half)
    ag = gk(A=a, PERM=perm.astype(np.uint32), D=np.zeros((m, k), np.uint16), m=m, k=k)
    ag = ag.emulate()["D"]
    if not np.array_equal(ag, a[:, perm]):
        raise AssertionError("act-order: the gather kernel's A is not A[:, perm]")
    return c, exact[:, perm], ag, av[:, perm], {}, None


def reference(case, wv, av, scale, extra_vals):
    """The f64 result: (A W^T) scaled, the epilogue (glu: gate / up blocks of 16 rows)."""
    import test_gemm_family as tgf

    x = av @ wv.T
    if scale is not None:
        x = x * scale
    mag = np.abs(av) @ np.abs(wv).T * (1 if scale is None else scale)  # (the sums' magnitudes)
    if case["epi"].get("glu"):  # (the product's: gate's and up's, each times the other's size)
        g4 = mag.reshape(mag.shape[0], -1, 2, 16)
        gx = np.abs(x).reshape(x.shape[0], -1, 2, 16)
        mag = (g4[:, :, 0] * gx[:, :, 1] + g4[:, :, 1] * (np.abs(gx[:, :, 0]) + 1)).reshape(
            mag.shape[0], -1
        )
    reference.mag = mag
    reference.asum = np.abs(av).sum(1)[:, None] * np.ones(x.shape[1])
    if case["epi"].get("glu"):
        reference.asum = reference.asum[:, : x.shape[1] // 2] * (np.abs(x).max() + 1)
    epi = case["epi"]
    bias, res = extra_vals.get("BIAS"), extra_vals.get("R")
    # (the activation's conditioning: its exponent's argument z rounded in f32 moves the result by
    # |z| 2^-24 relative, the gate's for glu)
    gx = x + bias if bias is not None else x
    if epi.get("glu"):
        gx = gx.reshape(x.shape[0], -1, 2, 16)[:, :, 0].reshape(x.shape[0], -1)
    z = {"silu": gx, "gelu_tanh": 2 * np.sqrt(2 / np.pi) * (gx + 0.044715 * gx**3)}
    reference.cond = np.abs(z[epi["act"]]) if epi.get("act") else 0
    if epi.get("glu"):
        n = x.shape[1]
        if bias is not None:
            x = x + bias
        blocks = x.reshape(x.shape[0], n // 32, 2, 16)
        gate, up = (
            blocks[:, :, 0, :].reshape(x.shape[0], -1),
            blocks[:, :, 1, :].reshape(x.shape[0], -1),
        )
        y = tgf._epilogue_ref(gate, None, epi["act"], None) * up
        return y + res if res is not None else y
    return tgf._epilogue_ref(x, bias, epi.get("act"), res)


# ---- the production path ------------------------------------------------------------------------


def build(case, c):
    """(compiled kernel, skeleton, launch sizes): plan.plan (the production plan), the knobs forced
    on it, its build."""
    import dataclasses

    from examples.gfx1201.gemm import plan, skinny

    half, m, k = case["half"], case["m"], case["k"]
    epi = case["epi"]
    ekey = (bool(epi.get("bias")), epi.get("act"), bool(epi.get("res")), bool(epi.get("glu")))
    oq = tuple(case["oquant"]) if case.get("oquant") else None
    opts = plan.Options(ekey, case.get("out"), oq)
    try:
        p = plan.plan(c, m, half, opts)
    except (ValueError, AssertionError) as e:  # (PlanError: a combination refused, by design)
        raise Skip(f"plan: {e}") from e
    knobs = case["knobs"]
    if knobs and p.skeleton == "skinny":
        kn = {x: knobs[x] for x in ("sl", "lb", "wr", "stagger") if x in knobs}
        q = {**p.__dict__, **kn}
        # (forced waves and units: down to divisors of K's blocks, so they build)
        blocks = max(1, k // skinny.kb(layout_form(c.dtype)))
        while q["sl"] > 1 and blocks % q["sl"]:
            q["sl"] -= 1
        while q["lb"] > 1 and blocks % (q["sl"] * q["lb"]):
            q["lb"] -= 1
        p = dataclasses.replace(p, **{x: q[x] for x in ("sl", "lb", *kn)})
    elif knobs:  # (a forced tile: its schedule, unless forced too)
        tile, stream, slots = plan.schedule(
            c, half, p.m, tuple(knobs.get("tile", p.tile)), opts,
            knobs.get("stream"),
        )  # fmt: skip
        slots = knobs.get("slots", slots) if stream else slots
        p = dataclasses.replace(p, tile=tile, stream=stream, slots=slots)
    try:
        kern = p.build()
    except Exception as e:
        if type(e).__name__ == "ScheduleError":  # (thin's checks of the code: the kernel's)
            raise
        if knobs or isinstance(e, ValueError):
            raise Skip(f"build: {type(e).__name__}: {str(e)[:120]}") from e
        raise  # (the production plan's kernel does not build: a failure)
    return kern, p.skeleton, p.sizes(m)


def layout_form(dtype):
    from examples.gfx1201.gemm.formats import plumbing

    return plumbing(dtype)


# ---- one case -----------------------------------------------------------------------------------


def _plan_case(case) -> str | None:
    """A model's N x K in the case's format: production's plan (or its PlanError) builds."""
    from examples.gfx1201.gemm import plan, weight

    c = weights({**case, "m": 1})[0]  # (the form's format, from the case's small instance)
    n, k = case["real"]
    fmt = {x: v for x, v in c.fmt.items() if x != "side16"}
    w = weight.facts(c.dtype, n, k, c.half, **fmt)
    epi = case["epi"]
    ekey = (bool(epi.get("bias")), epi.get("act"), bool(epi.get("res")), bool(epi.get("glu")))
    oq = tuple(case["oquant"]) if case.get("oquant") else None
    try:
        p = plan.plan(w, case["m"], case["half"], plan.Options(ekey, case.get("out"), oq))
    except plan.PlanError as e:  # (refused with its reason: by design)
        raise Skip(f"plan: {e}") from e
    try:
        p.build()
    except Exception as e:
        return f"the production plan does not build: {type(e).__name__}: {str(e)[:200]}"
    return None


def run_case(case) -> str | None:
    """None if the case passes; else what failed. Raises Skip for an invalid combination."""
    from examples.gfx1201.gemm import activations

    if case.get("real"):
        return _plan_case(case)

    c, wv, a, av, extra, scale = weights(case)
    m, n, half = case["m"], case["n"], case["half"]
    epi = case["epi"]
    rng = np.random.default_rng(case["seed"] + 1)
    if epi.get("glu") and (n % 32 or case.get("oquant")):
        raise Skip("glu: N a multiple of 32, no output quantization")
    nd = n // 2 if epi.get("glu") else n
    vals = {}
    if epi.get("bias"):
        extra["BIAS"] = layout.codes(rng.standard_normal(n), half)
        vals["BIAS"] = layout.values(extra["BIAS"], half)
    if epi.get("res"):
        extra["R"] = layout.codes(rng.standard_normal((m, nd)), half)
        vals["R"] = layout.values(extra["R"], half)
    kern, skel, sizes = build(case, c)
    planes = dict(c.planes)
    want = reference(case, wv, av, scale, vals)
    oq = case.get("oquant")
    out_bytes = 4 if case.get("out") == "f32" else 1 if oq else 2
    ldd = nd
    tail = 64  # (bytes past D's last row: untouched)
    inputs = {"A": a, **planes, **extra}
    originals = {x: np.array(v, copy=True) for x, v in inputs.items() if isinstance(v, np.ndarray)}
    outs = []
    for i, sc in enumerate(SCHEDS):
        fill = (0xA5, 0x5A, 0x3C, 0xC3)[i]
        d = np.full(m * ldd * out_bytes + tail, fill, np.uint8)
        args = {**{x: np.array(v, copy=True) for x, v in inputs.items()}, "D": d, **sizes}
        if oq:
            args["DS"] = np.full(m * -(-nd // oq[1]), np.float32(fill), np.float32)
        try:
            b = kern(**args)
        except Exception as e:
            if case["knobs"]:  # (a forced knob's kernel may not take the shape)
                raise Skip(f"bind: {e}") from e
            return f"bind: {type(e).__name__}: {str(e)[:200]}"
        try:
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                res = b.emulate(sc, poison=True)  # (scratch: read before written, a finding)
        except Exception as e:
            return f"emulate {sc}: {type(e).__name__}: {str(e)[:300]}"
        for w_ in seen:  # (the emulator's warnings: stale reads, ...)
            if w_.category.__name__ in ("StaleReads", "UninitializedReads"):
                return f"emulate {sc}: {w_.category.__name__}: {str(w_.message)[:300]}"
        for x, v in originals.items():  # the frame: inputs untouched
            if x in res and not np.array_equal(np.asarray(res[x]).view(np.uint8), v.view(np.uint8)):
                return f"frame: input {x} written ({sc})"
        dd = np.asarray(res["D"]).view(np.uint8)
        if not (dd[m * ldd * out_bytes :] == fill).all():
            return f"frame: bytes past D written ({sc})"
        body = dd[: m * ldd * out_bytes].reshape(m, ldd * out_bytes)
        outs.append({"D": body[:, : nd * out_bytes].copy(), **({"DS": res["DS"]} if oq else {})})
    for i, o in enumerate(outs[1:], 1):
        for x in o:
            if not np.array_equal(
                np.asarray(o[x]).view(np.uint8), np.asarray(outs[0][x]).view(np.uint8)
            ):
                diff = int(
                    (np.asarray(o[x]).view(np.uint8) != np.asarray(outs[0][x]).view(np.uint8)).sum()
                )
                return f"schedules: {x} differs between {SCHEDS[0]} and {SCHEDS[i]} ({diff} bytes)"
    d = outs[0]["D"]
    if oq:
        qtype, g = oq
        import test_gemm_family as tgf

        codes = tgf._q8_values(d.reshape(m, nd), qtype)
        ng = -(-nd // g)
        s = np.asarray(outs[0]["DS"], np.float64).reshape(m, ng)
        got = codes * np.repeat(s, g, axis=1)[:, :nd]
        tol = 3e-2 + (1 / 127 if qtype == "i8" else 2.0**-3)
    else:
        typ = "f32" if case.get("out") == "f32" else half
        got = d.view(np.float32 if typ == "f32" else np.uint16).reshape(m, nd)
        got = got.astype(np.float64) if typ == "f32" else layout.values(got, half)
        tol = 3e-2 if half == "bf16" else 1e-2
    # (past the half's largest finite value an f16 output rounds to infinity: its sign checked)
    top = 65520.0 if not oq and case.get("out") != "f32" and half == "f16" else np.inf
    # (within the tolerance of the top an output may round either way: the half's largest
    # finite value, checked against the bound below, or infinity of its sign)
    over = np.abs(want) >= top * (1 + tol)
    if (np.isfinite(got[over]) | (np.sign(got[over]) != np.sign(want[over]))).any():
        return f"reference: {int(over.sum())} outputs past the half's range not infinite"
    near = ~over & (np.abs(want) >= top * (1 - tol)) & np.isinf(got)
    near &= np.sign(got) == np.sign(want)
    got = np.where(near, want, got)
    if not np.isfinite(got[~over]).all() and np.isfinite(want).all():
        return f"reference: {int((~np.isfinite(got[~over])).sum())} non-finite outputs"
    got, want = np.where(over, 0.0, got), np.where(over, 0.0, want)
    # each element within the model's bound: W and A rounded to the half once each (eps a term:
    # eps times the sums' magnitudes), the f32 sums, the epilogue's slope (< 1.2), the activation's
    # conditioning, the output's rounding (eps |want|, a residual's too); a quantized output: half
    # its code step besides
    eps = (
        {"f16": 2.0**-11, "bf16": 2.0**-8}[half] if case["form"] not in ("fp8", "i8") else 2.0**-11
    )
    out_eps = (
        2.0**-24
        if case.get("out") == "f32" and not oq
        else {"f16": 2.0**-11, "bf16": 2.0**-8}[half]
    )
    w_eps = 0 if case["form"] in ("fp8", "i8") else eps
    res = np.abs(vals["R"]) if "R" in vals else 0
    sub = 2.0**-24 if (case.get("out") != "f32" and half == "f16") or oq else 0  # (f16 subnormals)
    # (a decoded W in f16: a tiny scale's W subnormal, absolute errors up to 64 half-ulps of it;
    # the f32 sums' roundings, the 8-bit forms' K slices scaled too: 2^-22 the magnitudes)
    wsub = 64 * 2.0**-25 * reference.asum if half == "f16" and w_eps else 0
    bound = (
        1.2 * (2 * w_eps * reference.mag + wsub + 2.0**-22 * reference.mag)
        + 2 * out_eps * (np.abs(want) + res)
        + 2.0**-23 * reference.cond * np.abs(want)
        + sub
        + 1e-30
    )
    if oq:
        step = np.repeat(s, oq[1], axis=1)[:, :nd]
        bound = bound * 2 + (
            0.5 * step if oq[0] == "i8" else 2.0**-3 * np.abs(want) + step * 2.0**-9
        )
    excess = np.abs(got - want) / bound
    worst = float(excess.max())
    if worst > 4:  # (4 x the bound: a generous margin for the model's roundness, not for a bug)
        i = np.unravel_index(int(excess.argmax()), excess.shape)
        return (
            f"reference: {int((excess > 4).sum())} elements past 4 x the bound, worst {worst:.3g} x"
            f" at {tuple(int(x) for x in i)} ({skel}; got {got[i]:.6g} want {want[i]:.6g})"
        )
    _ = (activations, tol)
    return None


# ---- shrinking and the runner --------------------------------------------------------------------


def _smaller(case):
    """Candidate cases each one step simpler."""
    out = []
    for x in ("oquant", "out", "ldb"):
        if case.get(x):
            out.append({**case, x: None})
    for x in list(case["epi"]):
        out.append({**case, "epi": {e: v for e, v in case["epi"].items() if e != x}})
    for x in list(case["knobs"]):
        out.append({**case, "knobs": {e: v for e, v in case["knobs"].items() if e != x}})
    for mm in sorted({1, 4, 16, 17, 64, 65} | {case["m"] // 2}):
        if 0 < mm < case["m"]:
            out.append({**case, "m": mm})
    for nn in (16, 32, 64, case["n"] // 2 // 16 * 16):
        if 0 < nn < case["n"]:
            out.append({**case, "n": nn})
    return out


def _kind(why: str) -> str:
    """A failure's kind: its message with kernel names and numbers taken out."""
    import re

    why = re.sub(r"\b(skinny|wmma)_\S+", "K", why)
    return re.sub(r"-?\d+(\.\d+)?(e[-+]?\d+)?", "#", why.split(" (")[0])[:100]


def shrink(case, why, deadline):
    """A smaller case that fails the same way (its kind), within the deadline."""
    kind = _kind(why)
    improved = True
    while improved and time.time() < deadline:
        improved = False
        for cand in _smaller(case):
            cand = {x: v for x, v in cand.items() if v is not None}
            try:
                got = run_case(cand)
            except Skip:
                continue
            except Exception as e:
                got = f"error: {type(e).__name__}: {e}"
            if got and _kind(got) == kind:
                case, why, improved = cand, got, True
                break
    return case, why


# Findings filed and not yet fixed: counted and logged once, not shrunk or failed (each a substring
# of the failure and the note filed). Remove one when its fix lands.
KNOWN: dict = {}  # (failure text: its note, for failures known and reported elsewhere)


def known(why: str):
    return next((note for k, note in KNOWN.items() if k in why), None)


def repro(case) -> str:
    js = json.dumps(case, separators=(",", ":"))
    return f"uv run python tests/fuzz_gemm_family.py --case '{js}'"


def _append(out, rec) -> None:
    """One line onto the failures' file, whole (the workers share it)."""
    import fcntl

    with open(out, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec) + "\n")


def _loop(rng, seconds, cases, shrink_s, log, out, cur=None) -> dict:
    """Cases from `rng` until `seconds` (or `cases` of them): the counts, the failures (shrunk).
    cur: a file holding the case being run (a worker that dies names it)."""
    t0, done, skipped, fails, seen_known = time.time(), 0, 0, [], {}
    while (seconds and time.time() - t0 < seconds) or (cases and done + skipped < cases):
        case = draw(rng)
        if cur:
            with open(cur, "w") as f:
                f.write(json.dumps(case))
        t = time.time()
        try:
            why = run_case(case)
        except Skip:
            skipped += 1
            continue
        except Exception as e:
            why = f"error: {type(e).__name__}: {str(e)[:300]}"
            traceback.print_exc()
        done += 1
        if why and known(why):
            note = known(why)
            if note not in seen_known:
                log(f"known: {note}\n  {repro(case)}")
            seen_known[note] = seen_known.get(note, 0) + 1
            continue
        if why:
            small, why2 = shrink(case, why, time.time() + shrink_s)
            fails.append((small, why2))
            if out:
                _append(out, {"why": why2, "case": small, "found": case, "first": why})
            log(f"FAIL {why2}\n  {repro(small)}\n  (found as {json.dumps(case)}: {why})")
        elif done % 20 == 0:
            log(
                f"{done} cases ({skipped} skipped), {time.time() - t0:.0f} s,"
                f" last {time.time() - t:.2f} s"
            )
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return dict(done=done, skipped=skipped, fails=fails, known=seen_known, rss_mb=rss)


def _report(seed, st, seconds, log) -> None:
    log(
        f"seed {seed}: {st['done']} cases run, {st['skipped']} invalid,"
        f" {len(st['fails'])} failures, {seconds:.0f} s, peak RSS {st['rss_mb']:.0f} MB"
    )
    for note, cnt in st["known"].items():
        log(f"  {cnt} x known: {note}")
    kinds = {}
    for small, why in st["fails"]:
        kinds.setdefault(_kind(why), []).append(small)
    for kind, cs in sorted(kinds.items(), key=lambda x: -len(x[1])):
        log(f"  {len(cs)} x {kind}\n    {repro(min(cs, key=lambda c: c['m'] * c['n'] * c['k']))}")


def fuzz(seed, seconds=0, cases=0, shrink_s=60, log=print, out=None) -> list:
    """Run cases from `seed` until `seconds` (or `cases` of them); return the failures (shrunk)."""
    t0 = time.time()
    st = _loop(np.random.default_rng(seed), seconds, cases, shrink_s, log, out)
    _report(seed, st, time.time() - t0, log)
    return st["fails"]


def _worker(seed, i, seconds, cases, shrink_s, out, cur, q) -> None:
    """Worker `i` of a parallel run: its own stream of `seed`, its failures onto `out`, its counts
    onto the queue."""
    import thin

    thin.use_store(None)

    def log(msg):
        print("\n".join(f"[{i}] {line}" for line in str(msg).splitlines()), flush=True)

    rng = np.random.default_rng([seed, i])
    q.put((i, _loop(rng, seconds, cases, shrink_s, log, out, cur)))


def default_jobs(per_worker_gb=2.0) -> int:
    """The cores not busy, within the memory available (a worker peaks at 0.5 - 1.75 GB: a 30 min
    run's 16 workers on 15 GB lost six to the memory pressure killer, SIGTERM)."""
    import os

    cores = len(os.sched_getaffinity(0)) - round(os.getloadavg()[0])
    with open("/proc/meminfo") as f:
        avail = next(int(ln.split()[1]) for ln in f if ln.startswith("MemAvailable:")) / 2**20
    return max(1, min(cores, int(avail / per_worker_gb)))


def fuzz_parallel(seed, jobs, seconds=0, cases=0, shrink_s=60, out=None) -> list:
    """`jobs` processes, each its own stream of `seed` (and a share of `cases`), shrinking its own
    failures; the counts and failures merged. A worker that dies (a crash, the OOM killer) is a
    failure naming the case it was running; the others go on."""
    import multiprocessing as mp
    import os
    import tempfile

    t0 = time.time()
    share = -(-cases // jobs) if cases else 0
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    tmp = tempfile.mkdtemp(prefix="fuzz-")
    curs = [os.path.join(tmp, f"w{i}.json") for i in range(jobs)]
    procs = [
        ctx.Process(target=_worker, args=(seed, i, seconds, share, shrink_s, out, curs[i], q))
        for i in range(jobs)
    ]
    for p in procs:
        p.start()
    got, left = {}, set(range(jobs))
    while left:
        try:
            i, st = q.get(timeout=5)
            got[i] = st
        except Exception:  # (queue.Empty: look for the dead)
            pass
        for i in list(left):
            if i in got or not procs[i].is_alive():
                left.discard(i)
    st = dict(done=0, skipped=0, fails=[], known={}, rss_mb=0.0)
    for i, p in enumerate(procs):
        p.join(timeout=30)
        if i in got:
            w = got[i]
            st["done"] += w["done"]
            st["skipped"] += w["skipped"]
            st["fails"] += w["fails"]
            st["rss_mb"] = max(st["rss_mb"], w["rss_mb"])
            for note, cnt in w["known"].items():
                st["known"][note] = st["known"].get(note, 0) + cnt
            continue
        case = {}
        if os.path.exists(curs[i]):
            with open(curs[i]) as f:
                case = json.loads(f.read())
        why = f"worker {i} died (exit {p.exitcode}) running this case"
        print(f"FAIL {why}\n  {repro(case)}", flush=True)
        st["fails"].append((case, why))
        if out:
            _append(out, {"why": why, "case": case, "found": case, "first": why})
    print(f"{jobs} workers:", flush=True)
    _report(seed, st, time.time() - t0, print)
    return st["fails"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--cases", type=int, default=0)
    ap.add_argument("--case", default="")
    ap.add_argument("--out", default="", help="failures appended here (JSON lines)")
    ap.add_argument(
        "--jobs", type=int, default=0, help="worker processes (default: idle cores within memory)"
    )
    a = ap.parse_args()
    import thin

    thin.use_store(None)
    if a.case:
        case = json.loads(a.case)
        case.setdefault("epi", {})
        case.setdefault("knobs", {})
        why = run_case(case)
        print("PASS" if why is None else f"FAIL {why}")
        sys.exit(0 if why is None else 1)
    jobs = a.jobs or default_jobs()
    seconds = a.seconds if not a.cases else 0
    if jobs == 1:
        fails = fuzz(a.seed, seconds, a.cases, out=a.out or None)
    else:
        fails = fuzz_parallel(a.seed, jobs, seconds, a.cases, out=a.out or None)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    main()

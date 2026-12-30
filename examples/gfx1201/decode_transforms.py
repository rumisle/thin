"""Wave-local MoE routing and per-token E4M3FN quantization for gfx1201."""

from thin import KernelDef, cdiv
from thin.dsl import Args, O, across, exp2, first, pack2, ptr, rcp, select, u32, unpack
from thin.dsl import max as vmax
from thin.dsl import min as vmin

LOG2E = 1.4426950408889634


def build_routing(experts=256, topk=8, max_tokens=65536):
    """FP32 logits -> sorted int32 expert IDs and FP32 softmax weights, ties by smaller ID.

    Finite logits; probabilities use the full softmax denominator (no renormalization
    over the selected experts). Four independent rows per workgroup, no LDs.
    """
    if not (1 <= topk <= min(experts, 32) and experts <= 512):
        raise ValueError("require 1 <= topk <= min(experts, 32), experts <= 512")

    def host(bind, logits, ids, weights):
        tokens = logits.shape[0]
        return bind(
            grid=cdiv(tokens, 4), args=dict(logits=logits, ids=ids, weights=weights, tokens=tokens)
        )

    def body(b, k):
        v, s = b.v, b.s
        logits, ids, weights, tokens = k.load()
        lane = k.lane
        row = s.u32(k.wgid * 4 + k.wave, name="token")
        b.exit_when(row >= tokens, comment="no token for this wave")
        neg_inf = float("-inf")
        xs = []
        off = v.u32((row * experts + lane) * 4, name="logit_byte")
        for e in range(0, experts, 32):
            x = v.f32(name=f"x{e}")
            if e + 32 > experts:
                x[...] = neg_inf
                with b.lanes(lane < experts - e):
                    b.emit(O.global_load(x, off, logits, offset=e * 4))
            else:
                b.emit(O.global_load(x, off, logits, offset=e * 4))
            xs.append(x)
        b.wait(*xs)
        local_max = xs[0]
        for x in xs[1:]:
            local_max = v.f32(vmax(local_max, x))
        base = v.f32(across(local_max, "max", 32), name="max_logit")
        total = v.f32(0.0)
        for x in xs:
            total += exp2((x - base) * LOG2E)
        inv = v.f32(rcp(across(total, "add", 32)), name="inv_normalizer")
        route_ids, route_probs = v.u32(0), v.f32(0.0)
        best = base
        for i in range(topk):
            if i:
                local_max = xs[0]
                for x in xs[1:]:
                    local_max = v.f32(vmax(local_max, x))
                best = v.f32(across(local_max, "max", 32))
            # Ballot + ctz identifies the first equal logit in each 32-expert chunk.
            # Empty ballots become a sentinel after the unsigned addition is avoided.
            ballots = [s.mask(x == best) for x in xs]
            winner = s.u32(0xFFFFFFFF, name="winner")
            for j, mask in enumerate(ballots):
                hit = s.u32(first(mask))
                candidate = s.u32(select(hit < 32, hit + j * 32, 0xFFFFFFFF))
                winner[...] = vmin(winner, candidate)
            prob = v.f32(inv if i == 0 else exp2((best - base) * LOG2E) * inv)
            route_ids[...] = select(lane == i, winner, route_ids)
            route_probs[...] = select(lane == i, prob, route_probs)
            if i + 1 < topk:
                for j, x in enumerate(xs):
                    x[...] = select(lane + j * 32 == winner, neg_inf, x)

        out = v.u32((row * topk + lane) * 4, name="out_byte")
        with b.lanes(lane < topk):
            b.emit(O.global_store(out, route_ids, ids))
            b.emit(O.global_store(out, route_probs, weights))
        b.put_label("L_end", from_branches=True)

    row, best = ptr(lambda tokens: tokens * experts * 4), ptr(lambda tokens: tokens * topk * 4)
    args = Args(logits=row, ids=best, weights=best, tokens=u32.within(1, max_tokens))
    return KernelDef(
        "moe_routing", args, body, wgsize=128, max_grid=(cdiv(max_tokens, 4),), host=host
    )


def build_token_fp8(width=4096, max_tokens=65536):
    """FP16 [T, width] -> E4M3FN bytes [T, width], FP32 dequant scales [T].

    Each lane keeps 8 FP16 values per 256-column stripe (one b128) until
    the wave max is known. No reread, no LDS; a masked final stripe may
    use 4-element pieces. Finite input; all-zero rows have scale 1.
    """
    if width < 4 or width % 4 or width > 8192:
        raise ValueError("width must be a positive multiple of 4, at most 8192")

    def host(bind, x, codes, scale):
        tokens = x.shape[0]
        return bind(grid=cdiv(tokens, 4), args=dict(x=x, codes=codes, scale=scale, tokens=tokens))

    def body(b, k):
        v, s = b.v, b.s
        x, codes, scale, tokens = k.load()
        lane = k.lane
        row = s.u32(k.wgid * 4 + k.wave, name="token")
        b.exit_when(row >= tokens, comment="no token for this wave")
        vec = 8 if width % 8 == 0 else 4
        col = v.u32(lane * vec, name="column")
        at = v.u32((row * width + col) * 2, name="input_byte")
        tiles = []
        for c in range(0, width, 32 * vec):
            words = v.u32(n=vec // 2, name=f"x{c}")
            remainder = min(width - c, 32 * vec)
            if remainder < 32 * vec:
                for j in range(vec // 2):
                    words[j] = 0
            if remainder < 32 * vec:
                with b.lanes(col < remainder):
                    b.emit(O.global_load(words, at, x, offset=c * 2))
            else:
                b.emit(O.global_load(words, at, x, offset=c * 2))
            tiles.append((c, words, remainder))
        local = v.u32(0, name="local_amax")
        for _, words, _ in tiles:
            b.wait(words)
            for word in words:
                # Max by unsigned FP16 magnitude; each half is finite and ordered.
                lo = v.u32(word & 0x7FFF)
                hi = v.u32((word >> 16) & 0x7FFF)
                local[...] = vmax(local, vmax(lo, hi))
        amax = v.f32(across(unpack(local, "f16"), "max", 32))
        sc = v.f32(select(amax > 0.0, amax * (1.0 / 448.0), 1.0), name="scale")
        inv = v.f32(rcp(sc), name="inv_scale")
        with b.lanes(lane == 0):
            b.emit(O.global_store(v.u32(row * 4), sc, scale))
        out = v.u32(row * width + col, name="code_byte")

        def convert_store(c, words):
            packed = v.u32(n=vec // 4, name="packed")
            for i in range(vec // 4):
                packed[i] = 0
                for j in range(2):
                    w = words[2 * i + j]
                    # Reciprocal approximation can overshoot 448 slightly, but
                    # nowhere near the next E4M3 rounding midpoint (464).
                    a = v.f32(unpack(w, "f16") * inv)
                    d = v.f32(unpack(w, "f16", at=1) * inv)
                    packed[i] = pack2(a, d, "e4m3fn", into=packed[i], at=j)
            b.emit(O.global_store(out, packed, codes, offset=c))

        for c, words, remainder in tiles:
            if remainder < 32 * vec:
                with b.lanes(col < remainder):
                    convert_store(c, words)
            else:
                convert_store(c, words)
        b.put_label("L_end", from_branches=True)

    args = Args(
        x=ptr(lambda tokens: tokens * width * 2),
        codes=ptr(lambda tokens: tokens * width),
        scale=ptr(lambda tokens: tokens * 4),
        tokens=u32.within(1, max_tokens),
    )
    return KernelDef(
        "token_fp8", args, body, wgsize=128, max_grid=(cdiv(max_tokens, 4),), host=host
    )

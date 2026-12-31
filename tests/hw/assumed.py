"""What `docs/emu.md` assumes and this chip can say.

THIN_GPU=.. tools/gpu.sh -- python -m tests.hw.assumed [lds|whole|dot2|divides|atomics|f64 ..]
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

from tests.emu.emulators import Launch
from tests.emu.objects import assemble

HEAD = "s_load_b128 s[4:7], s[0:1], 0\nv_and_b32_e32 v0, 0x3ff, v0\ns_wait_kmcnt 0\n"
KEPT = Path.home() / ".cache/thin-tests"
"""Where what the chip gave goes: `f64.npz` and `dot2.npz`."""


def past_the_lds() -> Launch:
    """Each lane loads a dword 32 bytes after the last one's, from 512 bytes that all hold 7."""
    body = """
v_lshl_add_u32 v6, ttmp9, 6, v0
v_lshlrev_b32_e32 v6, 2, v6
v_mov_b32_e32 v2, 7
v_lshlrev_b32_e32 v3, 2, v0
ds_store_b32 v3, v2
ds_store_b32 v3, v2 offset:256
s_wait_dscnt 0
s_barrier_signal -1
s_barrier_wait -1
v_lshlrev_b32_e32 v3, 5, v0
ds_load_b32 v4, v3
s_wait_dscnt 0
global_store_b32 v6, v4, s[4:5]
s_endpgm"""
    image = assemble("gfx1201", HEAD + body, ("ptr", "ptr"), 512, 64, strip="-x")
    return Launch(image, [np.zeros(64 * 64, np.uint32), np.zeros(4, np.uint32)], 64, 64)


def dirty_lds() -> Launch:
    """Leaves a number in 32 KB of LDS a workgroup."""
    body = """
v_mov_b32_e32 v2, 0xdeadbeef
s_mov_b32 s8, 0
.Lx:
v_lshl_add_u32 v3, v0, 2, s8
ds_store_b32 v3, v2
s_add_u32 s8, s8, 256
s_wait_alu depctr_sa_sdst(0)
s_cmp_lt_u32 s8, 32768
s_cbranch_scc1 .Lx
s_wait_dscnt 0
s_endpgm"""
    image = assemble("gfx1201", HEAD + body, ("ptr", "ptr"), 32768, 64, strip="-x")
    return Launch(image, [np.zeros(4, np.uint32), np.zeros(4, np.uint32)], 512, 64)


PLACES = 4096


def pieces() -> Launch:
    """Workgroup 0 stores 16 bytes in one place after another, a number in all four dwords. The
    others wait for the last dword of each and count where the first three are not there yet."""
    body = f"""
s_mov_b32 s8, 1
s_mov_b32 s10, 0
s_mov_b32 exec_lo, 1
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v10, 0
s_cmp_eq_u32 ttmp9, 0
s_cbranch_scc0 .Lread
.Lwrite:
v_mov_b32_e32 v4, s8
v_mov_b32_e32 v5, s8
v_mov_b32_e32 v6, s8
v_mov_b32_e32 v7, s8
global_store_b128 v1, v[4:7], s[4:5] scope:SCOPE_DEV
v_add_nc_u32_e32 v1, 16, v1
s_add_u32 s8, s8, 1
s_cmp_le_u32 s8, {PLACES}
s_cbranch_scc1 .Lwrite
s_endpgm
.Lread:
global_load_b128 v[4:7], v1, s[4:5] scope:SCOPE_DEV
s_wait_loadcnt 0
v_readfirstlane_b32 s9, v7
s_add_u32 s10, s10, 1
s_cmp_gt_u32 s10, 4000000
s_cbranch_scc1 .Lout
s_cmp_eq_u32 s9, s8
s_cbranch_scc0 .Lread
v_xor_b32_e32 v4, v4, v7
v_xor_b32_e32 v5, v5, v7
v_xor_b32_e32 v6, v6, v7
v_or3_b32 v4, v4, v5, v6
v_cmp_ne_u32_e64 s11, 0, v4
v_add_co_ci_u32_e64 v10, s11, 0, v10, s11
v_add_nc_u32_e32 v1, 16, v1
s_add_u32 s8, s8, 1
s_cmp_le_u32 s8, {PLACES}
s_cbranch_scc1 .Lread
.Lout:
v_mov_b32_e32 v11, s8
v_lshlrev_b32_e64 v3, 3, ttmp9
global_store_b64 v3, v[10:11], s[6:7]
s_endpgm"""
    # (No SGPR here is read by the VALU and then written: `check` says when one is.)
    for scalar in (
        "s_cmp_eq_u32 s9",
        "s_cmp_le_u32 s8",
        "s_cmp_gt_u32 s10",
        "v_mov_b32_e32 v11, s8",
        "v_mov_b32_e32 v4, s8",
        "v_add_co_ci",
    ):
        body = body.replace(
            f"\n{scalar}", f"\ns_wait_alu depctr_sa_sdst(0) depctr_va_sdst(0)\n{scalar}"
        )
    image = assemble("gfx1201", HEAD + body, ("ptr", "ptr"), 0, 32, strip="-x")
    return Launch(image, [np.zeros(4 * PLACES, np.uint32), np.zeros(128, np.uint32)], 64, 32)


def f64(x: np.ndarray) -> Launch:
    """rcp, rsq and sqrt of each number."""
    body = """
v_lshl_add_u32 v1, ttmp9, 6, v0
v_lshlrev_b32_e32 v2, 3, v1
global_load_b64 v[4:5], v2, s[4:5]
s_wait_loadcnt 0
v_rcp_f64_e32 v[6:7], v[4:5]
v_rsq_f64_e32 v[8:9], v[4:5]
v_sqrt_f64_e32 v[10:11], v[4:5]
v_mul_u32_u24_e32 v2, 24, v1
s_nop 7
global_store_b64 v2, v[6:7], s[6:7]
global_store_b128 v2, v[8:11], s[6:7] offset:8
s_endpgm"""
    image = assemble("gfx1201", HEAD + body, ("ptr", "ptr"), 0, 64, strip="-x")
    return Launch(image, [x, np.zeros((x.size, 3), np.float64)], x.size // 64, 64)


def dot2(x: np.ndarray, op: str, mode: int = 0xF0) -> Launch:
    """``op`` of each three dwords."""
    body = f"""
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 0, 8), {mode:#x}
v_lshl_add_u32 v1, ttmp9, 6, v0
v_lshlrev_b32_e32 v2, 4, v1
global_load_b96 v[4:6], v2, s[4:5]
s_wait_loadcnt 0
v_lshlrev_b32_e32 v2, 2, v1
v_mov_b32_e32 v7, 0
{op} v7, v4, v5, v6
global_store_b32 v2, v7, s[6:7]
s_endpgm"""
    image = assemble("gfx1201", HEAD + body, ("ptr", "ptr"), 0, 64, strip="-x")
    return Launch(image, [x, np.zeros(len(x), np.uint32)], len(x) // 64, 64)


def halves() -> np.ndarray:
    """Three dwords of two f16 or bf16 each, four for the row's size: any bits, numbers near each
    other, and the special ones."""
    rng = np.random.default_rng(5)
    out = rng.integers(0, 1 << 32, (1 << 17, 4), dtype=np.uint32)
    near = rng.integers(0x3000, 0x4800, (1 << 16, 4, 2), dtype=np.uint32)
    near |= rng.integers(0, 2, near.shape, dtype=np.uint32) << 15
    out[: 1 << 16] = near[..., 0] | near[..., 1] << 16
    special = (
        "0 8000 1 8001 3ff 400 3c00 bc00 7bff 7c00 fc00 7c01 7e00 fe55 7f80 ff80 7fc0 7f 80".split()
    )
    special = np.array([int(x, 16) for x in special], np.uint32)
    some = rng.choice(special, (1 << 14, 4, 2))
    out[-(1 << 14) :] = some[..., 0] | some[..., 1] << 16
    return out


DIVIDES = ("v_div_scale_{t} {d}, s10, {b}, {b}, {c}", "v_div_scale_{t} {d}, s10, {c}, {b}, {c}",
           "v_div_scale_{t} {d}, s10, {a}, {b}, {c}", "v_div_fmas_{t} {d}, {a}, {b}, {c}",
           "v_div_fixup_{t} {d}, {a}, {b}, {c}")  # fmt: skip
MODES = [k % 4 * 5 | k // 4 * 0x50 for k in range(16)]
"""Each rounding with each flushing, for f32 and the others alike."""


def divides(kind: str, x: np.ndarray) -> Launch:
    """The steps of a division, of each eight dwords: three numbers, and one whose lowest bit is the
    lane's in VCC. All of them under each MODE."""
    n = 2 if kind == "f64" else 1
    names = {k: f"v[{at}:{at + 1}]" if n > 1 else f"v{at}"
             for k, at in zip("dabc", (12, 4, 6, 8), strict=True)}  # fmt: skip
    ops = DIVIDES[4:] if kind == "f16" else DIVIDES
    body = """
v_lshl_add_u32 v1, ttmp9, 6, v0
v_lshlrev_b32_e32 v2, 5, v1
global_load_b128 v[4:7], v2, s[4:5]
global_load_b128 v[8:11], v2, s[4:5] offset:16
v_lshlrev_b32_e32 v1, 2, v1
s_wait_loadcnt 0
v_and_b32_e32 v10, 1, v10
"""
    each, out = 4 * len(x), 0
    for mode in MODES:
        for op in ops:
            body += f"""
v_mov_b32_e32 v12, 0
v_mov_b32_e32 v13, 0
v_mov_b32_e32 v14, 0
s_mov_b32 s10, 0
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 0, 8), {mode:#x}
v_cmp_ne_u32_e32 vcc_lo, 0, v10
s_wait_alu depctr_va_sdst(0) depctr_va_vcc(0) depctr_sa_sdst(0)
{op.format(t=kind, **names)}
s_wait_alu depctr_va_sdst(0) depctr_va_vcc(0) depctr_sa_sdst(0)
v_cndmask_b32_e64 v14, 0, 1, s10
"""
            for row in (12, 13, 14):
                body += f"s_add_u32 s8, s6, {out}\ns_addc_u32 s9, s7, 0\n"
                body += f"global_store_b32 v1, v{row}, s[8:9]\n"
                out += each
    image = assemble("gfx1201", HEAD + body + "s_endpgm", ("ptr", "ptr"), 0, 64, strip="-x")
    return Launch(image, [x, np.zeros(out // 4, np.uint32)], len(x) // 64, 64)


def triples(kind: str, seed: int) -> np.ndarray:
    """Eight dwords of three numbers: any, or with exponents where the steps change what they do."""
    rng, n = np.random.default_rng(seed), 1 << 14
    exp, frac = {"f16": (5, 10), "f32": (8, 23),
                       "f64": (11, 52)}[kind]  # fmt: skip
    top, by = (1 << exp) - 1, {"f16": 8, "f32": 64, "f64": 128}[kind]
    marks = np.array([0, 1, frac, by, top // 2, 3 << (exp - 3), top - by, top - frac, top - 2, top])
    e = np.clip(rng.choice(marks, (n, 3)) + rng.integers(-3, 4, (n, 3)), 0, top)
    any_ = rng.integers(0, top + 1, (n, 3))
    e = np.where(rng.random((n, 3)) < 0.3, any_, e).astype(np.uint64)
    f = rng.integers(0, 1 << frac, (n, 3), dtype=np.uint64)
    f = np.where(rng.random((n, 3)) < 0.3, f & 1, f)
    f = np.where(rng.random((n, 3)) < 0.2, (1 << frac) - 1 - f % 2, f).astype(np.uint64)
    sign = rng.integers(0, 2, (n, 3), dtype=np.uint64) << np.uint64(exp + frac)
    code = sign | e << np.uint64(frac) | f
    out = np.zeros((n, 8), np.uint32)
    out[:, :6] = code.astype(np.uint64).view(np.uint32).reshape(n, 6)
    out[:, 6] = rng.integers(0, 2, n)
    return out


def division(chip) -> list[str]:
    """Where the steps of a division are not as on the emulator: the first of each step and MODE."""
    out = []
    for kind, seed in itertools.product(("f16", "f32", "f64"), range(4)):
        x, ops = triples(kind, seed), DIVIDES[4:] if kind == "f16" else DIVIDES
        ours, ran = chip.both(divides(kind, x))
        a, b = (r.memory[1].reshape(16, len(ops), 3, len(x)) for r in (ours, ran))
        wrong = (a != b).any(2)
        for m, op in np.argwhere(wrong.any(2)):
            k = np.flatnonzero(wrong[m, op])[0]
            given, one, two = ([hex(v) for v in y] for y in (x[k], a[m, op, :, k], b[m, op, :, k]))
            out.append(f"{ops[op]} in {kind}, MODE {MODES[m]:#x}, {wrong[m, op].sum()} times: "
                       f"{given}: ours {one}, chip {two}")  # fmt: skip
    return out


ATOMICS = {
    "ds_add_f32": "f32", "ds_min_num_f32": "f32", "ds_max_num_f32": "f32", "ds_min_num_f64": "f64",
    "ds_max_num_f64": "f64", "ds_pk_add_f16": "f16", "ds_pk_add_bf16": "bf16",
    "global_atomic_add_f32": "f32", "global_atomic_min_num_f32": "f32",
    "global_atomic_max_num_f32": "f32", "global_atomic_pk_add_f16": "f16",
    "global_atomic_pk_add_bf16": "bf16",
}  # fmt: skip


def atomics(ops: list[str], mode: int, x: np.ndarray) -> Launch:
    """Each on the first and the second of each lane's numbers, of two dwords each, in memory of the
    lane's own: what is there then."""
    body = f"""
v_lshl_add_u32 v1, ttmp9, 6, v0
v_lshlrev_b32_e32 v2, 4, v1
global_load_b128 v[4:7], v2, s[4:5]
v_lshlrev_b32_e32 v3, 3, v0
v_lshlrev_b32_e32 v1, 3, v1
s_wait_loadcnt 0
s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 0, 8), {mode:#x}
"""
    for k, op in enumerate(ops):
        more = "v[6:7]" if ATOMICS[op] == "f64" else "v6"
        body += f"s_add_u32 s8, s6, {8 * len(x) * k}\ns_addc_u32 s9, s7, 0\n"
        if op.startswith("ds"):
            body += f"ds_store_b64 v3, v[4:5]\n{op} v3, {more}\nds_load_b64 v[8:9], v3\n"
            body += "s_wait_dscnt 0\nglobal_store_b64 v1, v[8:9], s[8:9]\n"
        else:
            body += f"global_store_b64 v1, v[4:5], s[8:9]\n{op} v1, {more}, s[8:9]\n"
    image = assemble("gfx1201", HEAD + body + "s_endpgm", ("ptr", "ptr"), 512, 64, strip="-x")
    return Launch(image, [x, np.zeros(2 * len(ops) * len(x), np.uint32)], len(x) // 64, 64)


def sums(kind: str, seed: int) -> np.ndarray:
    """Four dwords of two numbers or two pairs: any, small ones and those near each other."""
    rng, n = np.random.default_rng(seed), 1 << 13
    exp, frac = {"f16": (5, 10), "bf16": (8, 7), "f32": (8, 23), "f64": (11, 52)}[kind]
    count = 4 if frac < 11 else 1
    e = rng.integers(0, 1 << exp, (n, 1, count)) + rng.integers(-2, 3, (n, 2, count))
    e = np.where(rng.random((n, 1, count)) < 0.5, rng.integers(0, 3, (n, 2, count)), e)
    top = rng.random((n, 1, count)) < 0.1
    e = np.where(top, (1 << exp) - 1 - rng.integers(0, 2, (n, 2, count)), e)
    f = rng.integers(0, 1 << frac, (n, 2, count), dtype=np.uint64)
    f = np.where(rng.random(f.shape) < 0.2, f % 2, f)
    sign = rng.integers(0, 2, f.shape, dtype=np.uint64) << np.uint64(exp + frac)
    code = np.clip(e, 0, (1 << exp) - 1).astype(np.uint64) << np.uint64(frac) | f | sign
    width = {4: np.uint16, 1: np.uint32}[count] if kind != "f64" else np.uint64
    out = np.zeros((n, 2, 8 // width().nbytes), width)
    out[:, :, :count] = code.astype(width)
    return out.view(np.uint32).reshape(n, 4)


def adds(chip) -> list[str]:
    """Which float atomics are not as on the emulator under which MODE."""
    out, rng = [], np.random.default_rng(6)
    for kind in ("f16", "bf16", "f32", "f64"):
        ops = [op for op, k in ATOMICS.items() if k == kind]
        for denormals in range(16):
            mode = denormals << 4 | int(rng.integers(16))
            x = sums(kind, denormals)
            ours, ran = chip.both(atomics(ops, mode, x))
            a, b = (r.memory[1].reshape(len(ops), len(x), 2) for r in (ours, ran))
            for op, k in zip(ops, range(len(ops)), strict=True):
                wrong = np.flatnonzero((a[k] != b[k]).any(1))
                if wrong.size:
                    given, one, two = ([hex(v) for v in y[wrong[0]]] for y in (x, a[k], b[k]))
                    out.append(f"{op}, MODE {mode:#x}, {wrong.size} times: "
                               f"{given}: ours {one}, chip {two}")  # fmt: skip
    return out


def numbers() -> np.ndarray:
    """A million: random mantissas over a few exponents, runs of neighbours, and the ends."""
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 1 << 52, 1 << 20, dtype=np.uint64)
    bits[1 << 18 : 1 << 19] = np.arange(1 << 18, dtype=np.uint64) << np.uint64(34)
    bits[1 << 19 : 3 << 18] = (np.arange(1 << 18, dtype=np.uint64) << np.uint64(15)) + np.uint64(
        0x5A5A5 << 32
    )
    exponent = np.full(bits.size, 1023, np.uint64)
    exponent[1::2] = 1024
    exponent[-(1 << 16) :] = rng.integers(0, 2047, 1 << 16)
    return (bits | exponent << np.uint64(52)).view(np.float64)


def main(which: list[str]) -> None:
    """Runs them and prints what came of it."""
    from tests.hw.chip import Chip

    with Chip() as chip:
        if "lds" in which:
            ours, ran = chip.both(dirty_lds()) and chip.both(past_the_lds())
            got = ran.memory[0].reshape(64, 64)
            for lane in range(64):
                kinds, n = np.unique(got[:, lane], return_counts=True)
                if lane in (0, 15, 16, 17, 31, 32, 33, 63):
                    print(f"512 bytes, a load at {32 * lane}: ",
                          {hex(k): int(c) for k, c in zip(kinds, n, strict=True)})  # fmt: skip
            wrong = np.flatnonzero((ours.memory[0].reshape(64, 64) != got).any(0))
            print("not as on the emulator, at", (32 * wrong).tolist())
        if "whole" in which:
            counts = np.zeros(2, np.int64)
            for _ in range(500):
                # (The emulator finds the race that this asks about. No address depends on it,
                # and no loop goes on for ever.)
                ran = chip.races(pieces())
                seen = ran.memory[1].reshape(64, 2)[1:]
                assert (seen[:, 1] == PLACES + 1).all(), "a reader gave up"
                counts += seen.sum(0, dtype=np.int64)
            print(f"16 bytes, not whole {counts[0]} times of {500 * 63 * PLACES}")
        if "dot2" in which:
            x, out = halves(), {}
            for op in "v_dot2_f16_f16", "v_dot2_bf16_bf16":
                for mode in 0xF0, 0x00, 0xF5, 0xFA, 0xFF:
                    ran = chip.unknown(dot2(x, op, mode), dot2(x, "v_dot2_f32_f16", mode))
                    out[f"{op} {mode:#x}"] = ran.memory[1]
            np.savez_compressed(KEPT / "dot2.npz", x=x, **out)
        if "divides" in which:
            print("divisions:", *division(chip), sep="\n")
        if "atomics" in which:
            print("atomics:", *adds(chip), sep="\n")
        if "f64" in which:
            x = numbers()
            ours, ran = chip.both(f64(x))
            np.savez_compressed(KEPT / "f64.npz", x=x, chip=ran.memory[1], ours=ours.memory[1])
            for k, name in enumerate(("rcp", "rsq", "sqrt")):
                a, b = (r.memory[1][:, k].view(np.uint64) for r in (ours, ran))
                same = a == b
                most, half = (np.log2(f(np.abs((a - b).view(np.int64))[~same]))
                              for f in (np.max, np.median))  # fmt: skip
                print(f"v_{name}_f64: {same.mean():.1%} of {x.size} alike, the others up to "
                      f"2^{most:.1f} apart, half of them 2^{half:.1f}")  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1:] or ["lds", "whole", "dot2", "divides", "atomics", "f64"])

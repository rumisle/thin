"""What `docs/emu.md` assumes and this chip can say.

THIN_GPU=.. tools/gpu.sh -- python -m tests.hw.assumed [lds|whole|dot2|f64 ..]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from tests.emu.emulators import Launch
from tests.emu.objects import assemble

HEAD = "s_load_b128 s[4:7], s[0:1], 0\nv_and_b32_e32 v0, 0x3ff, v0\ns_wait_kmcnt 0\n"
KEPT = Path.home() / ".cache/thin-next"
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
    main(sys.argv[1:] or ["lds", "whole", "dot2", "f64"])

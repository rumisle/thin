"""The cost model of the GEMM family on gfx1201: its measured constants and terms.

A few physical terms, each constant measured once (the measurement
beside it). A time is the largest of its terms, plus the overheads that add. The planners evaluate
it instead of growing a rule per feature; where the model and the measured table disagree, the table
is the check and a term is missing.
"""

from __future__ import annotations

import functools

# ---- measured constants
WGPS = 32  # the WGPs (a WGP's throughput is the unit of balance: stream-K A/B, 2026-12-05)
SIMDS = 4  # a WGP's SIMDs
BW = 576e9  # DRAM bytes a second (skinny f16 M 1, 4096 x 4096: 33.5 MB in 58.2 us)
CLK_WMMA = 17  # a SIMD's clocks a 16 x 16 x 16 WMMA, stall-free (thread trace, 256^2 f16: 16.9)
F_CAP = 1.82e9  # the clock all WGPs busy hold at the 221 W cap (sustained runs of the 256^2 kernel)
F_MAX = 2.4e9  # the clock with headroom (GRBM_GUI_ACTIVE over a burst's time: 2.37-2.41 GHz)
L_UNIT = 0.35  # us: a memory round trip a workgroup waits out unhidden (skinny N 32 K 2880: 0.37 a
#                unit; w4 K 3840: 0.33)
# A tile's row work: each 32-k step its bm + bn rows' loads, LDS stores and addresses take C_ROW
# clocks a row on the SIMDs that also run its WMMAs. CLK_WMMA and RATE8 are the 256 x 256 tile's
# loop rates, its row work in them: tile_us scales the others by their row work relative to it.
# With E_L0 the two split small tiles' cost (fitted together with `resident`'s W term over the
# results221 sweeps, 748 points, 12 tiles x M 128 / 256 / 512 and 12 tiles x M 2048 / 4096: either
# alone misfits, E_L0 alone at 4.6 misses mid M, C_ROW alone at 4 lost there on the GPU).
C_ROW = 2.0
# Energy at the cap: a kernel's time there is its energy over the power, so a byte
# moved costs like MACs do. In MACs' energy (one 16-bit MAC = 1):
E_L0 = 2.3  # a byte into L0 (with C_ROW: see above)
E_DRAM = 14.0  # a byte from beyond L2 (W read again by each group of g rows of tiles): 28672 x
#                4096 x 4096 f16, 256 x 256 g 1 against g 4, 8308 / 7733 us
# The last-level caches' bytes: L2 (8 MB) and the Infinity Cache (64 MB), the chip's. A group of
# tiles' A rows are read again by each round of its sweep along N where they pass it (dense's g:
# scans of g, f16 / fp8 / w4 / Q4_K at M 1024 - 8192)
LLC = 72 << 20
# A byte from beyond L2 (the Infinity Cache or DRAM; DRAM's own E_DRAM besides), in MACs' energy: a
# round of a group reads its g rows of tiles' A and its columns' W from there. Fitted (the g scans,
# 256 points, f16 / fp8 / w4 / Q4_K at M 1024 - 8192: the same choices from 1 to 5); it keeps g at
# 4 - 8 where W re-read once a group is cheap (8-bit and decoded W, and short K)
E_LLC = 3.0
RATE8 = 262 / 147  # 8-bit WMMA's rate against 16-bit's (the 256 x 256 tile, M = N = K = 4096)
DECODE = (
    1 - 137 / 147
)  # W's decode (w4, w8) against its WMMAs at bm 256: its share grows as 256 / bm
# DRAM slots (measured with a probe reading rows in the planners' orders): a request's channel
# slot is its address's bits 8-9 (256 B interleave) and a 3-bit fold of bits 10-15 (b10^b13,
# b11^b14, b12^b15): 32 slots. Rows read in lockstep (every row group at the same k, as one round
# of skinny's workgroups starts) whose requests in flight (the rows x each row's window) cover
# fewer than all 32 conflict. The probe, skinny's order in one round: 32 B blocks (a 1 KB window)
# conflict at rows of 16 / 32 / 48 / 64 KB only (1.07-1.23); 16 B blocks (512 B) at rows of a
# multiple of 1 KB (1.05-1.24), not odd multiples of 256 or 512 B: 22 of 23 decisive points.
# Staggering the row groups' walks or padding the rows (16-128 B) removes it. Overcalls: 16 B
# blocks at multiples of 1 KB past 9 KB measure only 1.00-1.05.
SLOTS, LOCKSTEP_ROWS = 32, 2048
# A workgroup's DRAM rate (Little's law): its bytes in flight over a round trip, L_UNIT plus those
# bytes over its own link at B_LINK (the probe, skinny's order, 1-128 workgroups: 4 / 8
# / 16 KB in flight move 9.3 / 16.3 / 26.5 GB/s a workgroup, flat until the chip's ~610 GB/s; the
# law with L_UNIT gives 9.7 / 16.4 / 25.3)
B_LINK = 55e9


@functools.cache
def dram_slots(stride: int, window: int) -> int:
    """The DRAM slots rows `stride` bytes apart cover, `window` bytes of each in flight at once.

    Over a round of LOCKSTEP_ROWS rows (128 workgroups of 16 rows).
    """
    seen = set()
    for r in range(LOCKSTEP_ROWS):
        for x in range(0, max(window, 1), 256):
            a = r * stride + x
            seen.add(((a >> 8) & 3) | ((((a >> 10) ^ (a >> 13)) & 7) << 2))
    return len(seen)


def lockstep_conflict(stride: int, window: int) -> bool:
    """Whether rows read in lockstep, `window` bytes of each in flight, conflict in DRAM."""
    return dram_slots(stride, window) < SLOTS


def coresident(workgroups: int) -> bool:
    """Whether workgroups share a WGP (and its L0s): more of them than WGPs.

    One alone keeps its lines; shared, a 128 B line's second half (a 32-k block later) is evicted
    in between and fetched again (dense's pair fetches both halves at once: 0.92-1.006 there,
    0.996-1.024 at one workgroup a WGP).
    """
    return workgroups > WGPS


def wg_rate(inflight: float) -> float:
    """A workgroup's DRAM bytes a second with `inflight` bytes in flight (Little's law)."""
    return inflight / (L_UNIT * 1e-6 + inflight / B_LINK)


def chain_bound(chain: int, g: int, nbytes: float, inflight: float) -> bool:
    """Whether a round of g workgroups, each a chain of `chain` units, waits on the chain.

    The chain's units cost L_UNIT each unhidden (a wave loads one unit ahead); the round's bytes
    (nbytes, all g workgroups') move at min(BW, g wg_rate(inflight)).
    """
    return chain * L_UNIT * 1e-6 > nbytes / min(BW, g * wg_rate(inflight))


# Memory-bound times at decode M (a row of dense's tiles), fitted together on skinny and dense at
# M 4 / 16 / 32 / 64 (24 - 26 model shapes x f16 / fp8, and w4 / Q4_K at M 64; cold W; 336 times,
# rms 5.8 %). One DRAM: W streams at BW_STREAM (BW above is skinny's M 1
# time over its bytes, its launch and finish included). Skinny re-reads A (16 mt rows) for each
# row group from L2, dense each tile's A rows; both read W through L2 too. Dense decodes W once a
# row of tiles. The fixed costs: the launch, the first loads' round trips and the finish (skinny's
# merges 2 wr mt parts of its waves).
BW_STREAM = 615e9
B_L2 = 2.7e12  # L2's bytes a second to the WGPs (skinny's A re-reads at M 64: 1.8 - 2.4 TB/s seen)
R_DECODE = 5e11  # dense's decoded W elements a second (w4 / Q4_K into the LDS)
C_SKINNY, C_SKINNY_MT, C_DENSE = 3.0, 0.75, 5.5  # us (skinny's: and a 16-row block of A's)


def skinny_us(m, n, k, rows, mt, w_bytes, a_bytes, chain) -> float:
    """Skinny's modelled time at decode M.

    W from DRAM, each row group's A and W through L2, or a workgroup's chain of `chain` units (a
    wave loads one ahead: L_UNIT each; tiny grids).
    """
    w = n * k * w_bytes
    a = -(-n // rows) * 16 * mt * -(-m // (16 * mt)) * k * a_bytes
    mem = max(w / BW_STREAM, (w + a) / B_L2) * 1e6
    return max(mem, chain * L_UNIT) + C_SKINNY + C_SKINNY_MT * mt


def tile_mem_us(m, n, k, tile, w_bytes, a_bytes, decode) -> float:
    """Dense's modelled time where memory bounds it (decode M).

    W from DRAM, each tile's A rows and W through L2, decoded W at R_DECODE (a row of tiles
    decodes all of W), or a tile's chain of blocks (two in flight: L_UNIT a pair; tiny grids:
    gptoss.router f16 M 64, 21 us modelled, 20.9 measured).
    """
    bm, bn = tile[0], tile[4]
    w, mt = n * k * w_bytes, -(-m // bm)
    a = mt * -(-n // bn) * bm * k * a_bytes
    dec = mt * n * k / R_DECODE if decode else 0
    chain = k * a_bytes / 64 / 2 * L_UNIT  # (a block: 64 B of a row of A)
    return max(max(w / BW_STREAM, (mt * w + a) / B_L2, dec) * 1e6, chain) + C_DENSE


def tile_us(m, n, k, tile, w_bytes, eight=False, decode=False) -> float:
    """Dense's modelled data-parallel time of a tile (bm, g, split, depth, bn, wm, wn).

    The rounds of its grid over the WGPs (rounds_us: the cap's clock headroom), each tile's WMMA
    clocks with its row work (C_ROW, relative to 256 x 256's) and scaled by its energy a MAC: 1 +
    E_L0 x its bytes a MAC into L0 (2 (bm + bn) / (bm bn) elements) + E_DRAM x the bytes a MAC from
    beyond L2 (W read once a group of g rows of tiles; once a row in a resident grid; A once, or
    once a round of its group's sweep where the group's A rows pass the last-level caches, LLC) +
    E_LLC x the bytes a round reads from beyond L2 (its group's A rows and its columns' W) + the
    decode's share; or DRAM, if longer. The grid has g rows of tiles a group, the last group
    padded (launch contract): those tiles count.
    """
    bm, g, _, _, bn = tile[:5]
    ab = 1 if eight else 2  # (A's bytes an element: W's decoded or 8-bit elements alike)
    mt, nt = -(-m // bm), -(-n // bn)
    # W from DRAM once a group of g rows of tiles where the grid runs in rounds (a group's rows
    # follow each other through L2); a resident grid's rows all run at once, a group's out of phase
    # (dense's odd workgroups start halfway round K): W once a row of tiles (4096^2 M 512 g 2 1.28 x
    # g 1; sharing in phase measured partial: 128 x 256 1.16 x 256 x 128 at M 256)
    per_round = WGPS * resident(tile)
    reads = mt if mt * nt <= per_round else -(-mt // g)
    # (a round holds g rows of tiles of each of per_round / g columns; the group sweeps N's)
    cols = max(1, per_round // g)
    a_reads = 1 if g * bm * k * ab <= LLC else -(-nt // cols)
    moved = n * k * w_bytes * reads + m * k * ab * a_reads + m * n * 2
    beyond = -(-mt // g) * g * nt / per_round * (g * bm * ab + cols * bn * w_bytes) * k
    energy = 1 + E_L0 * (bm + bn) / (bm * bn) * ab + (DECODE * 256 / bm if decode else 0)
    energy += (E_DRAM * moved + E_LLC * beyond) / (m * n * k)
    kappa = C_ROW * 128 / CLK_WMMA * (RATE8 if eight else 1)  # (row work against WMMAs)
    rows = (1 + kappa * (bm + bn) / (bm * bn)) / (1 + kappa / 128)  # (relative to 256 x 256)
    cyc = tile_cycles(bm, bn, k) / (RATE8 if eight else 1) * rows * energy
    return max(moved / BW * 1e6, rounds_us(-(-mt // g) * g * nt, cyc))


# Dense's g: rows of tiles a group. Not 2: workgroup x is row x % g of its group, and odd
# workgroups start halfway round K, so at g 2 the two tiles of a column of W read it half a slice
# apart, never together (g 2 1.02 - 1.11 x g 1 and g 4 in every scan, M 256 - 8192)
GROUPS = (1, 4, 8, 16)


def group(m, n, k, tile, w_bytes, eight=False, decode=False) -> tuple:
    """The tile with the g of least modelled time (tile_us; the smaller on a tie).

    A grid of fewer than 4 rows of tiles keeps its tile's g: there a group pads (its tiles past M
    exit at once, which the model counts as tiles), measured both ways (the table's padded g 4 / 2
    on the gateups at M 512 1.03 - 1.07 x faster than g 1; g 8 at 4 rows 1.16 - 1.23 x slower).
    """
    if -(-m // tile[0]) < 4:
        return tuple(tile)
    return min(
        ((tile[0], g, *tile[2:]) for g in GROUPS),
        key=lambda t: (tile_us(m, n, k, t, w_bytes, eight, decode), t[1]),
    )


def resident(tile) -> int:
    """Dense's workgroups a WGP holds at once (the manifest's `resident`, estimated).

    Equal to the manifest's on the 12 tiles of TILES in f16, fp8 and w4. The least of: the LDS (two
    slots of bm + bn rows of 64 B in 128 KB), the wave slots (64), and the VGPRs (1536 a SIMD lane;
    a wave's ~ its accumulators, fragments and 32 more).
    """
    bm, _, _, _, bn, wm, wn = tile
    waves = bm // wm * (bn // wn)
    vgpr = wm * wn // 32 + (wm + wn) // 2 + 32
    return max(1, min(131072 // (128 * (bm + bn)), 64 // waves, SIMDS * (1536 // vgpr) // waves))


def dram_us(m: int, n: int, k: int, w_bytes: float, a_bytes: int = 2, d_bytes: int = 2) -> float:
    """W, A and D each moved once (the caches' reuse assumed whole)."""
    return (n * k * w_bytes + m * k * a_bytes + m * n * d_bytes) / BW * 1e6


def tile_cycles(bm: int, bn: int, k: int) -> float:
    """A tile's WMMA clocks on one WGP (its 4 SIMDs at once)."""
    return bm * bn * k / (16 * 16 * 16) / SIMDS * CLK_WMMA


def rounds_us(tiles: int, cycles: float) -> float:
    """Data-parallel tiles over the WGPs at the cap.

    Whole rounds at F_CAP; a last round with a fraction a of the WGPs busy clocks up into the
    cap's headroom: cycles x max(a / F_CAP, 1 / F_MAX), no longer than a whole round, no shorter
    than at F_MAX.
    """
    full, rest = divmod(tiles, WGPS)
    t = full * cycles / F_CAP
    if rest:
        t += cycles * max(rest / WGPS / F_CAP, 1 / F_MAX)
    return t * 1e6


def dense_us(m, n, k, bm, bn, w_bytes, stream: bool) -> float:
    """Dense's modelled time: data-parallel, or stream-K.

    Stream-K: the tiles past whole multiples of the WGPs shared out, plus the cut tiles' partials
    written and read twice at BW.
    """
    tiles = -(-m // bm) * -(-n // bn)
    cyc = tile_cycles(bm, bn, k)
    mem = dram_us(m, n, k, w_bytes)
    if not stream or tiles % WGPS == 0:
        return max(mem, rounds_us(tiles, cyc))
    shared = tiles if tiles < WGPS else tiles % WGPS + WGPS
    # (a cut tile: its partials written and read twice over at BW, and three round trips: the
    #  store's wait, the arrival's return, the partials' load)
    fix = min(shared, WGPS) * 2 * 2 * bm * bn * 4 / BW * 1e6 + 3 * L_UNIT
    return max(mem, tiles / WGPS * cyc / F_CAP * 1e6) + fix


STREAM_MARGIN = 0.03  # (fitted: the gain stream-K must show)


def stream_pays(m, n, k, bm, bn, w_bytes) -> bool:
    """Whether stream-K's modelled time beats data-parallel's by STREAM_MARGIN."""
    dp = dense_us(m, n, k, bm, bn, w_bytes, False)
    return dense_us(m, n, k, bm, bn, w_bytes, True) < dp * (1 - STREAM_MARGIN)


# W rows (their codes plane's) that conflict in DRAM read in lockstep with the planners' widest
# window, 1 KB of a row in flight (plan.lockstep_conflict: rows of a multiple of 16 KB), put a
# tile's (and a row group's) rows on too few slots; padding the rows by PAD k spreads them. A/B,
# B/A: mistral24b.down (K 32768) f16 / bf16 0.52-0.68 at M 128-4096 (dense), fp8 0.69-0.99, w4
# 0.75-0.93 at M 1-512, Q4_K 0.67-0.99, Q8_0 0.59-0.97; llama1b.down (K 8192) f16 0.89-1.00.
# Rows that do not conflict (8 KB or less: K 4096 f16, llama1b.down w4, IQ2_XXS at K 32768)
# measured 1.01-1.11 padded at decode M (skinny), so they stay.
PAD, LDB_WINDOW = 64, 1024


def ldb_of(k: int, bits: int) -> int | None:
    """The padded row stride (in k) of a W of K columns, `bits` bits a k in its codes plane B.

    None where its rows stay K apart. Else store B's rows ldb k's bytes apart and pass it as
    dense.build_gemm's / skinny.build_skinny's ldb (and dense's launch argument ldb). A striped
    codes plane (layout.STRIPED) is not padded: its 16-row groups padded, B/A 1.00 - 1.025 at
    K 32768 (w4, M 1 - 1024; the stripes spread a group's rows themselves).
    """
    from examples.gfx1201.gemm.formats.layout import STRIPED_BITS

    if bits in STRIPED_BITS:
        return None
    return k + PAD if lockstep_conflict(k * bits // 8, LDB_WINDOW) else None

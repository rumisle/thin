"""gfx12 (RDNA 4) profiling.

The counters' registers and instances, and the PM4 sequences around a dispatch.

The perf-counter sequence follows Mesa's ac_perfcounter.c / radv (select, reset, start;
stop and sample; COPY_DATA of every instance); the thread-trace sequence follows Mesa's
ac_sqtt.c (ac_sqtt_emit_start / _stop / _wait, gfx12). A target names its family's module
(``Target.profile``); another family adds a module of the same names (COUNTERS, LIMITS,
plan, pmc_start, pmc_stop, sqtt_start, sqtt_stop, UNTRACED).
"""

from __future__ import annotations

from dataclasses import dataclass

from thin.profile import tables_gfx12 as tables
from thin.profile.pm4 import (
    EVENT_INDEX_PARTIAL_FLUSH,
    WAIT_EQUAL,
    Stream,
    acquire_all_gcr,
)

COUNTERS = tables.COUNTERS
"""Each counter thin reads: (block, event select)."""

LIMITS = {"SQ": 8, "GL2C": 4, "GRBM": 2}
"""Counters a block counts at once: SQ's selects are its even registers (gfx11+), 32-bit."""

SQTT_WINDOW = 64 << 20
"""Thread-trace bytes per shader engine."""


@dataclass(frozen=True)
class Topology:
    """Shader engines, arrays (SAs) per engine, WGPs per array, and the L2 channels."""

    se: int
    sa: int
    wgp: int
    l2: tuple

    @staticmethod
    def of_node(node: int) -> Topology:
        """From the KFD topology node's properties and its render node's device info."""
        from thin.profile.drm import l2_channels, render_node

        path = f"/sys/class/kfd/kfd/topology/nodes/{node}/properties"
        with open(path) as f:
            p = dict(line.split() for line in f if line.strip())
        sa = int(p["simd_arrays_per_engine"])
        se, wgp = int(p["array_count"]) // sa, int(p["cu_per_simd_array"]) // 2
        return Topology(se, sa, wgp, tuple(l2_channels(render_node(node))))


@dataclass(frozen=True)
class Sample:
    """One counter.

    Its block, select, index in its block and its instances, whose values land at ``8 * (slot + i)``
    of the output (GRBM_GFX_INDEX (se, sa, instance) each).
    """

    name: str
    block: str
    select: int
    index: int
    instances: tuple
    slot: int


def plan(names, topo: Topology) -> list[Sample]:
    """The samples of the counters named; refuses an unknown name or a full block."""
    used: dict = {}
    out, slot = [], 0
    for n in names:
        if n not in COUNTERS:
            raise ValueError(
                f"no counter {n!r} on gfx12 (thin reads: {', '.join(sorted(COUNTERS))})"
            )
        if n in [s.name for s in out]:
            raise ValueError(f"counter {n} named twice")
        block, select = COUNTERS[n]
        index = used.get(block, 0)
        used[block] = index + 1
        if index >= LIMITS[block]:
            same = [s.name for s in out if s.block == block] + [n]
            raise ValueError(
                f"{len(same)} {block} counters ({', '.join(same)}): {block} counts "
                f"{LIMITS[block]} at once on gfx12 (profile twice for more)"
            )
        if block == "SQ":  # an SQ per WGP; its GRBM instance is wgp << 2
            inst = tuple(
                (se, sa, w << 2)
                for se in range(topo.se)
                for sa in range(topo.sa)
                for w in range(topo.wgp)
            )
        elif block == "GL2C":
            inst = tuple((None, None, i) for i in topo.l2)
        else:
            inst = ((None, None, None),)
        out.append(Sample(n, block, select, index, inst, slot))
        slot += len(inst)
    return out


def _grbm(c: Stream, se=None, sa=None, instance=None) -> None:
    fields = {}
    for key, v in (("se", se), ("sa", sa), ("instance", instance)):
        fields.update({f"{key}_index": v} if v is not None else {f"{key}_broadcast_writes": 1})
    c.set("GRBM_GFX_INDEX", **fields)


def _flush_caches(c: Stream) -> None:
    c.packet(c.t.PM4["ACQUIRE_MEM"], 0, 0xFFFFFFFF, 0xFFFFFFFF, 0, 0, 0, acquire_all_gcr())


def _select(s: Sample) -> str:
    return f"{s.block}_PERFCOUNTER{2 * s.index if s.block == 'SQ' else s.index}_SELECT"


def pmc_start(c: Stream, samples: list[Sample]) -> None:
    """Selects the counters, resets and starts them (before the dispatch)."""
    _grbm(c)
    c.set("CP_PERFMON_CNTL_1", perfmon_state=0)  # disable and reset
    c.set("SQ_PERFCOUNTER_CTRL", cs_en=1, ps_en=1, gs_en=1, hs_en=1)
    c.set("SQ_PERFCOUNTER_CTRL2", force_en=1, vmid_en=0xFFFF)
    for s in samples:
        c.set(_select(s), perf_sel=s.select)
    c.set("COMPUTE_PERFCOUNT_ENABLE", perfcount_enable=1)
    c.set("CP_PERFMON_CNTL_1", perfmon_state=1)  # start


def pmc_stop(c: Stream, samples: list[Sample], out: int) -> None:
    """Waits for the dispatch, stops and samples the counters, copies every instance to out."""
    c.event("CS_PARTIAL_FLUSH", EVENT_INDEX_PARTIAL_FLUSH)
    _grbm(c)
    c.set("CP_PERFMON_CNTL_1", perfmon_state=2, perfmon_sample_enable=1)  # stop, sample
    for s in samples:
        lo, hi = f"{s.block}_PERFCOUNTER{s.index}_LO", f"{s.block}_PERFCOUNTER{s.index}_HI"
        for k, (se, sa, inst) in enumerate(s.instances):
            _grbm(c, se, sa, inst)
            at = out + 8 * (s.slot + k)
            c.copy(lo, at)
            if hi in tables.REGS:
                c.copy(hi, at + 4)
    _grbm(c)


def _sqtt_ctrl(c: Stream, enable: bool) -> None:
    c.set(
        "SQ_THREAD_TRACE_CTRL",
        mode=int(enable),
        util_timer=1,
        lowater_offset=4,
        hiwater=5,
        draw_event_en=1,
        spi_stall_en=1,
        sq_stall_en=1,
        reg_at_hwm=2,
    )


def _spi_config(c: Stream, tracing: bool) -> None:
    c.set(
        "SPI_CONFIG_CNTL",
        ps_pkr_priority_cntl=3,
        exp_priority_order=3,
        gpr_write_priority=0x2C688,
        enable_sqg_bop_events=int(tracing),
        enable_sqg_top_events=int(tracing),
    )


TOKEN_EXCLUDE = (1 << 0) | (1 << 1)
"""VMEMEXEC and ALUEXEC: the instruction listing does not use them (as Mesa leaves them out)."""
REG_INCLUDE = 0x3F
"""SQDEC, SHDEC, GFXUDEC, COMP, CONTEXT, CONFIG."""


def sqtt_start(c: Stream, topo: Topology, base: int, window: int = SQTT_WINDOW) -> None:
    """Starts a thread trace on every shader engine, into ``base + se * window``.

    Instruction tokens of SIMD 0 of WGP 0 of array 0 on each, compute waves only.
    """
    _flush_caches(c)
    _spi_config(c, True)
    for se in range(topo.se):
        _grbm(c, se=se, sa=0)
        va = (base + se * window) >> 12
        c.set("SQ_THREAD_TRACE_BUF0_SIZE", size=window >> 12)
        c.set("SQ_THREAD_TRACE_BUF0_BASE_LO", va & 0xFFFFFFFF)
        c.set("SQ_THREAD_TRACE_BUF0_BASE_HI", base_hi=va >> 32)
        c.set("SQ_THREAD_TRACE_WPTR", 0)
        c.set("SQ_THREAD_TRACE_MASK", wtype_include=1 << 6, sa_sel=0, wgp_sel=0, simd_sel=0)
        c.set(
            "SQ_THREAD_TRACE_TOKEN_MASK",
            reg_include=REG_INCLUDE,
            token_exclude=TOKEN_EXCLUDE,
            bop_events_token_include=1,
            exclude_barrier_wait=1,
            reg_exclude=2,
        )
        _sqtt_ctrl(c, True)
    _grbm(c)
    c.set("COMPUTE_THREAD_TRACE_ENABLE", thread_trace_enable=1)
    _flush_caches(c)


def sqtt_stop(c: Stream, topo: Topology, info: int) -> None:
    """Waits for the dispatch and stops the trace.

    Per engine it waits for the trace to drain and copies (WPTR, STATUS, DROPPED_CNTR) to
    ``info + 12 * se``.
    """
    c.event("CS_PARTIAL_FLUSH", EVENT_INDEX_PARTIAL_FLUSH)
    _flush_caches(c)
    _grbm(c)
    c.set("COMPUTE_THREAD_TRACE_ENABLE", thread_trace_enable=0)
    c.event("THREAD_TRACE_FINISH")
    for se in range(topo.se):
        _grbm(c, se=se, sa=0)
        # (Mesa waits for finish_done != 0; on a gfx1201 it stays 0 - STATUS reads 0x82000000
        # here, busy and no finish pending - and that wait never returned: wait for no finish
        # pending instead, then for the engine to go idle once disabled)
        c.wait("SQ_THREAD_TRACE_STATUS", "finish_pending", WAIT_EQUAL)
        _sqtt_ctrl(c, False)
        c.wait("SQ_THREAD_TRACE_STATUS", "busy", WAIT_EQUAL)
        for i, reg in enumerate(
            ("SQ_THREAD_TRACE_WPTR", "SQ_THREAD_TRACE_STATUS", "SQ_THREAD_TRACE_DROPPED_CNTR")
        ):
            c.copy(reg, info + 12 * se + 4 * i, confirm=True)
    _grbm(c)
    _spi_config(c, False)
    _flush_caches(c)


def trace_bytes(wptr: int, window: int = SQTT_WINDOW) -> int:
    """The bytes an engine wrote, from its WPTR (in 32-byte units)."""
    return min((wptr & 0x1FFFFFFF) * 32, window)


UNTRACED = ("s_delay_alu", "s_wait_alu", "s_barrier_wait")
"""Instructions the thread trace gives no token (barrier waits: the token mask leaves them out)."""

"""The emulator's side of the profile tests: what the SQ instruction counters of a launch must
read and which instruction sequences its traced waves may issue.

The emulator counts every instruction a wave issues by index (``Reports.pcs``) and keeps each
wave's sequence (``Reports.sequences``); the counters' classes are by mnemonic, as measured on
gfx1201 (an instruction of unmeasured class leaves the counters it could land in unchecked).
"""

from __future__ import annotations

CLASSES = {
    "SQ_INSTS_VALU": "valu",
    "SQ_INSTS_SALU": "salu",
    "SQ_INSTS_SMEM": "smem",
    "SQ_INSTS_LDS": "lds",
    "SQ_INSTS_TEX_LOAD": "load",
    "SQ_INSTS_TEX_STORE": "store",
    "SQ_INSTS_FLAT": "flat",
}
"""The SQ counters the emulator predicts, by instruction class (and SQ_WAVES: its waves)."""

NOT_SALU = ("s_wait", "s_delay_alu", "s_cbranch_", "s_barrier_signal", "s_barrier_wait", "s_endpgm")
"""Scalar instructions SQ_INSTS_SALU leaves out (measured)."""

UNMEASURED_SCALAR = (
    "s_nop", "s_branch", "s_sleep", "s_sendmsg", "s_setprio", "s_trap", "s_icache", "s_getpc",
    "s_setpc", "s_swappc", "s_call", "s_rfe", "s_barrier", "s_set_inst_prefetch", "s_ttrace",
    "s_clause", "s_code_end", "s_version", "s_wakeup", "s_sethalt", "s_singleuse",
)  # fmt: skip
"""Program-control scalar instructions whose counter class is not measured."""

UNMEASURED = {
    "global_atomic": ("SQ_INSTS_TEX_LOAD", "SQ_INSTS_TEX_STORE"),
    "buffer_atomic": ("SQ_INSTS_TEX_LOAD", "SQ_INSTS_TEX_STORE"),
    "flat_": ("SQ_INSTS_FLAT", "SQ_INSTS_LDS", "SQ_INSTS_TEX_LOAD", "SQ_INSTS_TEX_STORE"),
    "scratch_": ("SQ_INSTS_FLAT", "SQ_INSTS_TEX_LOAD", "SQ_INSTS_TEX_STORE"),
    "s_store": ("SQ_INSTS_SMEM",),
    "s_atomic": ("SQ_INSTS_SMEM",),
}
"""For an instruction of unmeasured class, the counters it may land in."""


def classify(m: str) -> str | None:
    """A mnemonic's class: a CLASSES value, ``none`` (no class counts it), None (unmeasured)."""
    if m.startswith("v_"):
        return "valu"
    if m.startswith(("s_load", "s_buffer_load")):
        return "smem"
    if m.startswith("ds_"):
        return "lds"
    if m.startswith(("global_load", "buffer_load")):
        return "load"
    if m.startswith(("global_store", "buffer_store")):
        return "store"
    if m.startswith(NOT_SALU):
        return "none"
    if m.startswith(tuple(UNMEASURED)) or m.startswith(UNMEASURED_SCALAR):
        return None
    return "salu" if m.startswith("s_") else None


def unchecked_by(m: str) -> tuple:
    """The counters an instruction of unmeasured class leaves unchecked."""
    for prefix, names in UNMEASURED.items():
        if m.startswith(prefix):
            return names
    return ("SQ_INSTS_SALU",) if m.startswith("s_") else ("SQ_INSTS_SALU", "SQ_INSTS_VALU")


def emulate(bound, sequences: bool = False) -> dict:
    """The emulator's run of the launch: {"pcs", "texts", "sequences"}.

    Through thin.emu's code-object API: the kernel's code object, its buffers copied into the
    emulator's memory, its kernarg packed with their addresses (thin's code objects take the
    kernarg as one by-value argument).
    """
    from thin.emu.codeobject import CodeObject
    from thin.runtime.bound import host_bytes

    k = bound.kernel
    co = CodeObject.read(bytes(k.co))
    spec = co.kernel(k.name)
    buffers = {}
    for name, rec in k.args.items():
        if rec["kind"] == "ptr":
            v = bound.args[name]
            if isinstance(v, (int, bytes, bytearray)):  # own memory: its size or first bytes
                data = bytes(v)
            else:
                data = host_bytes(v) + b"\xff" * bound.overread.get(name, 0)
            buffers[name] = co.memory.alloc(name, max(len(data), 1))
            buffers[name].write(0, data)
    blob = bound.kernarg(lambda n: buffers[n].base)
    block = (k.manifest.wgsize, 1, 1)
    run = spec.launch(grid=bound.grid, block=block, args=[blob], wave_sequences=sequences)
    r = run.reports
    return {"pcs": list(r["pcs"]), "texts": spec.texts(), "sequences": r["sequences"]}


def complete(trace, se: int) -> bool:
    """Whether an engine's trace lost nothing (no drop, no write error, its window not full)."""
    from thin.profile import gfx12

    data, status, dropped = trace.engines[se]
    return not dropped and not status >> 24 & 1 and len(data) < gfx12.SQTT_WINDOW - 32


def predicted(emu: dict) -> tuple[dict, dict]:
    """(counter → the emulator's count, counter → why it is not predicted)."""
    counts = dict.fromkeys(CLASSES.values(), 0)
    unchecked: dict = {}
    for i, n in enumerate(emu["pcs"]):
        if n:
            m = emu["texts"][i].split()[0]
            cls = classify(m)
            if cls is None:
                for name in unchecked_by(m):
                    unchecked.setdefault(name, f"{m} ran; its counter class is not measured")
            elif cls in counts:
                counts[cls] += n
    want = {name: counts[cls] for name, cls in CLASSES.items() if name not in unchecked}
    want["SQ_WAVES"] = emu["pcs"][0] if emu["pcs"] else 0
    return want, unchecked


def compare_counters(counters: dict, emu: dict) -> dict:
    """The read counters the emulator predicts, each equal to its count (else AssertionError)."""
    want, _ = predicted(emu)
    checked = {n: want[n] for n in counters if n in want}
    bad = [
        f"{n}: hardware {counters[n]}, emulator {v}" for n, v in checked.items() if counters[n] != v
    ]
    assert not bad, "the hardware's counts differ from the emulator's\n  " + "\n  ".join(bad)
    return checked


def _common(a, b) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def compare_trace(trace, emu: dict, untraced) -> int:
    """The traced waves compared: each of a complete engine issues an emulated wave's instructions.

    Those with a token (``untraced`` left out); else AssertionError naming the first that parts.
    """
    texts = emu["texts"]
    assert len(texts) == len(trace.program.starts), "the emulator's program is not the traced one"
    known = {
        tuple(i for i in seq if not texts[i].startswith(untraced)) for seq, _, _ in emu["sequences"]
    }
    compared = 0
    for k, w in enumerate(trace.waves):
        if not complete(trace, w.se):
            continue
        got = tuple(i for _, i in w.issued)
        if got not in known:
            best = max(known, key=lambda s: _common(s, got), default=())
            at = _common(best, got)
            hw = trace.program.texts[got[at]] if at < len(got) else "(the end)"
            em = texts[best[at]] if at < len(best) else "(the end)"
            raise AssertionError(
                f"traced wave {k} (SE{w.se} slot {w.slot}) issued no emulated wave's instructions: "
                f"after {at} in common, the hardware's next is {hw!r}, the closest emulated "
                f"wave's {em!r}"
            )
        compared += 1
    return compared

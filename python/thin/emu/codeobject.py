"""Code objects on the emulator: load any AMDHSA code object and launch its kernels.

>>> co = CodeObject.read("kernel.hsaco")  # doctest: +SKIP
>>> run = co.kernel("vadd").launch(grid=4, block=256, args=[x, y, z, n])  # doctest: +SKIP

The code object is the source of truth: the code is decoded from its bytes,
the resources and the wave state at dispatch come from its kernel descriptor,
the argument table from its metadata. Hidden arguments are filled from the
launch's geometry. See docs/dev/emu-code-objects.md.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field

import numpy as np

from thin import _native

__all__ = ["CodeObject", "LaunchSpec", "Run"]


def _image(data, target):
    if isinstance(data, (str, os.PathLike)):
        path = os.fspath(data)
        with open(path, "rb") as f:
            raw = f.read()
        if path.endswith(".s"):
            from thin import codegen

            return codegen.code_object(raw.decode())
    else:
        raw = bytes(data)
    if raw.lstrip()[:1] in (b"\t", b".") and b".amdhsa_kernel" in raw:
        from thin import codegen

        return codegen.code_object(raw.decode())
    if raw.startswith((b"__CLANG_OFFLOAD_BUNDLE__", b"CCOB")):
        if target is None:
            from thin.target import target as active

            target = active().name
        return _native.emu_unbundle(raw, target)
    return raw


class CodeObject:
    """A loaded code object: its kernels and one emulated device memory.

    Data symbols (`global_`) and the kernels' launches share the memory, as
    they share a device: a value written to a global persists across
    launches of this code object.
    """

    def __init__(self, image: bytes):
        from thin.emu import Memory

        self.image = image
        self.target = _native.emu_image_target(image)
        self.memory = Memory()
        self._origin = None
        self._specs: dict = {}

    @classmethod
    def read(cls, data, target=None) -> CodeObject:
        """A code object from a path (`.co`, `.hsaco`, `.s`), bytes or a bundle."""
        return cls(_image(data, target))

    @property
    def kernels(self) -> list[str]:
        """The kernels' symbols."""
        return _native.emu_kernels(self.image)

    def kernel(self, name: str | None = None) -> LaunchSpec:
        """The named kernel (or the only one), loaded for launch."""
        key = name
        if key not in self._specs:
            self._specs[key] = LaunchSpec(self, _native.emu_load(self.image, name))
        return self._specs[key]

    def _placed(self, native) -> int:
        if self._origin is None:
            self._image_buf, self._origin = native.place(self.memory._native, "code object")
        return self._origin

    def global_(self, name: str) -> np.ndarray:
        """A writable byte view of a data symbol (``hipMemcpyToSymbol``)."""
        from thin.emu.memory import Buffer

        spec = self.kernel(self.kernels[0])
        for n, vaddr, size in spec._n.globals:
            if n == name:
                origin = self._placed(spec._n)
                buf = Buffer(self.memory, self._image_buf, {})
                off = origin + vaddr - buf.base
                data = np.frombuffer(bytearray(buf.read(off, size)), np.uint8)
                return _Writeback(data, buf, off)
        raise KeyError(f"no data symbol {name}")


class _Writeback(np.ndarray):
    """A byte array that writes itself back to the emulator on assignment.

    Its views do too: `g.view(np.uint32)[3] = 7`.
    """

    def __new__(cls, data, buf, off):
        obj = np.asarray(data).view(cls)
        obj._back = (buf, off, np.asarray(data))
        return obj

    def __array_finalize__(self, obj):
        self._back = getattr(obj, "_back", None)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if self._back is not None:
            buf, off, whole = self._back
            buf.write(off, whole)


@dataclass
class Run:
    """A finished launch: its notes, non-fatal findings and the machine's counts.

    ``findings`` lists the non-fatal ``thin.emu.Finding``s: the load's
    (``encoding``), the launch notes (``launch``) and the run's own (as
    ``global_race_unverified``).
    """

    notes: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    reports: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    continued: list = field(default_factory=list)
    """With ``checks={"fatal": "continue"}``: the fatal findings the launch went
    past (``thin.emu.Finding``), one per (kind, instruction), in the order found;
    ``reports["continued_counts"]`` counts each one's executions."""
    tainted: bool = False
    """The results are not the hardware's: an illegal dual issue ran as if legal
    (``checks={"vopd": "run"}``), or the launch went past a fatal finding
    (``checks={"fatal": "continue"}``)."""
    field: dict = field(default_factory=dict)
    """With ``launch(field=...)``: each buffer argument's tags after the run.

    See ``thin.emu.fingerprint``."""


_CHECKS = {
    "vopd": ("refuse", "run"),
    "hazards": ("auto", "dynamic", "off"),
    "hazards_hw": ("measured", "all", "off"),
    "same_address": ("off", "report"),
    "global_races": ("off", "base", "hb"),
    "plain_accesses": ("ambiguous", "data"),
    "fatal": ("stop", "continue", "assume"),
    "buffer_range": ("off", "report"),
    "fp8_subnormal": ("refuse", "keep"),
}


def _checks(checks) -> dict:
    """``checks`` with their defaults (each value's first choice in ``_CHECKS``)."""
    out = {k: v[0] for k, v in _CHECKS.items()}
    for k, v in dict(checks or {}).items():
        if k not in _CHECKS or v not in _CHECKS[k]:
            want = ", ".join(f"{k!r}: {' or '.join(map(repr, v))}" for k, v in _CHECKS.items())
            raise ValueError(f"checks {{{k!r}: {v!r}}}: only {{{want}}}")
        out[k] = v
    return out


def _dims(v, what) -> list:
    if isinstance(v, int):
        v = (v,)
    v = list(v)
    if not 1 <= len(v) <= 3 or not all(isinstance(x, int) and x >= 1 for x in v):
        raise ValueError(f"{what} {v!r}: one to three positive ints")
    return v + [1] * (3 - len(v))


def _as_array(v):
    """(numpy array, write back) of a buffer argument."""
    if isinstance(v, np.ndarray):
        return v, None
    if type(v).__module__.startswith("torch"):
        if v.device.type == "cpu":
            return v.detach().numpy(), None
        host = v.detach().cpu().numpy()
        return host, lambda h, t=v: t.copy_(type(v).__new__(type(v)).new_tensor(h))
    if isinstance(v, (bytes, bytearray, memoryview)):
        return np.frombuffer(bytearray(v), np.uint8), None
    if hasattr(v, "__array__"):
        return np.asarray(v), None
    raise TypeError(f"a buffer argument: an array, a tensor, bytes or a byte count, not {v!r}")


def _root(a: np.ndarray):
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a.base if a.base is not None else a


class LaunchSpec:
    """A kernel loaded for launch (its decoded code, resources, entry state, arguments)."""

    def __init__(self, co: CodeObject, native):
        self.co, self._n = co, native
        self._static = None

    def _watch(self):
        """The dynamic hazard check's watched instructions (virtual addresses).

        Those the static check flags, or None (every one) when it could not
        check the code. An instruction it passes needs nothing on any path.
        """
        if self._static is None:
            try:
                self._static = self.hazards()
            except ValueError as e:
                from thin.emu import Detail, Finding

                self._static = [Finding("unsupported", None, Detail(), str(e))]
        if any(f.kind == "unsupported" for f in self._static):
            return None
        return [f.site.offset for f in self._static if f.kind == "hazard"]

    @property
    def symbol(self) -> str:
        """The kernel's symbol."""
        return self._n.symbol

    @property
    def args(self) -> list[dict]:
        """The metadata's argument table."""
        keys = ("name", "offset", "size", "kind", "type_name", "read_only")
        return [dict(zip(keys, a, strict=True)) for a in self._n.args]

    @property
    def resources(self) -> dict:
        """VGPRs, AGPRs, LDS, private bytes, wave size and workgroup-size limits."""
        return self._n.resources

    @property
    def entry(self) -> dict:
        """The wave state at dispatch the descriptor asks for."""
        return self._n.entry

    @property
    def notes(self) -> list[str]:
        """Non-fatal notes of the load."""
        return self._n.notes

    def hazards(self) -> list:
        """The static hazard check of the kernel's code: its ``thin.emu.Finding``s.

        A ``hazard`` finding is an instruction whose wait states, ``s_wait_alu``
        counts or VALU op the stream does not provide (the ``s_nop``,
        ``s_wait_alu`` and ``s_delay_alu`` already there count); an
        ``unsupported`` one says the code could not be checked. Delay hints
        are hints, not hazards.
        """
        return _native.emu_hazards(self.co.image, self.symbol)

    @property
    def findings(self) -> list:
        """The load's findings (``thin.emu.Finding``): an illegal dual issue (``encoding``)."""
        return self._n.findings()

    def texts(self) -> list[str]:
        """The decoded instructions."""
        return self._n.texts()

    def _explicit(self, values) -> tuple[bytes, list]:
        explicit = [a for a in self.args if not a["kind"].startswith("hidden")]
        if isinstance(values, dict):
            missing = [a["name"] for a in explicit if a["name"] not in values]
            if missing:
                raise TypeError(f"{self.symbol}: no value for {missing}")
            values = [values[a["name"]] for a in explicit]
        values = list(values)
        if len(values) != len(explicit):
            raise TypeError(
                f"{self.symbol}: {len(values)} arguments for {len(explicit)} "
                f"({[a['name'] for a in explicit]})"
            )
        blob = bytearray(self._n.kernarg_size)
        buffers = []
        for i, (a, v) in enumerate(zip(explicit, values, strict=True)):
            if a["kind"] == "global_buffer":
                buffers.append((dict(a, index=i), v))
                continue
            if a["kind"] != "by_value":
                raise TypeError(f"{self.symbol}: argument {a['name']}: {a['kind']} not passable")
            blob[a["offset"] : a["offset"] + a["size"]] = _by_value(self.symbol, a, v)
        return blob, buffers

    def launch(
        self,
        grid=1,
        block=None,
        args=(),
        dynamic_lds=0,
        heap=0,
        preload_firmware=True,
        checks=None,
        field=None,
        fresh=0,
        unwritten=(),
        **sched,
    ) -> Run:
        """Runs the kernel over the whole grid (workgroups) on the emulator.

        Array arguments are copied in and written back in place; a
        ``thin.emu.Buffer`` of the code object's memory (or ``(buffer, byte
        offset)``) is passed by its address, as it is; ``None`` is a null
        pointer. ``checks``:
        ``{"vopd": "run"}`` runs an illegal dual issue as if legal, marking the
        run ``tainted``, where by default executing one is an ``encoding``
        error.

        ``hazards``: the dynamic hazard check runs the target's hazard model
        over what the launch executed (each distinct window of a wave's recent
        instructions, along the paths taken) and adds a ``hazard`` finding,
        not fatal, to ``Run.findings`` for each instruction that lacks wait
        states, ``s_wait_alu`` counts or a VALU op as executed. ``"auto"``
        (default) checks the instructions the static check
        (``LaunchSpec.hazards()``, every path) flags, and nothing when it
        flags none; ``"dynamic"`` checks every executed instruction when the
        static check could not rebuild the code (slower: a fixed cost per
        distinct window); ``"off"`` checks nothing.
        ``Run.reports["hazards_checked"]`` counts the instructions checked.
        ``{"hazards_hw": "measured"}`` (default) models reads inside the
        hardware's measured hazard bounds (docs/dev/hazard-rules.md, "Hardware
        bounds"): such a read is a fatal ``hazard_hw`` finding; continuing, it
        reads POISON (``"continue"``) or the value from before the write
        (``"assume"``, the hardware's behaviour). ``"all"`` takes the unmeasured
        bounds (the rules' own) as the hardware's too; ``"off"`` none. Needs the
        hazard check on.

        Lanes of one store writing the same bytes: each byte takes the highest
        active lane's value (measured on gfx1201; provisional on gfx942 and
        gfx950), its tags with it. ``{"same_address": "report"}`` adds a
        ``same_address_store`` finding, not fatal, for each store instruction
        whose lanes write different values to one byte.

        ``{"fatal": "continue"}`` goes past the kernel's fatal findings whose
        effect is undefined state (``missing_wait``, ``out_of_bounds``,
        ``uninitialized_read``, ``lds_race``, ``global_race``, ``hazard_hw``) instead of stopping
        at the first, so that one finding does not hide later ones. Each is
        recorded once per (kind, instruction) in ``Run.continued`` (executions
        in ``reports["continued_counts"]``, at most 1000 distinct) and the run is
        ``tainted``. What it leaves undefined is poisoned (registers hold
        ``POISON``, LDS bytes its byte pattern): a register read while a load
        into it is in flight lands the load early (a legal timing) and the
        overlapping registers become POISON, before the instruction and, for its
        destination, after it too (the load may land after the write); a raced LDS
        read's result and a raced LDS write's bytes become poison; any other such
        instruction is skipped, its destination registers POISON and its store not
        done (a skipped memory op still counts on its wait counter). Deadlocks,
        limits and what the emulator does not model still stop the run.
        ``{"fatal": "assume"}`` records the same findings but assumes the
        program right where it can: the in-flight load lands as if waited
        for and a raced LDS access goes ahead, unpoisoned (a skipped instruction's
        destination is still POISON), so that what remains are the findings
        independent of the earlier ones.

        ``{"buffer_range": "report"}`` adds a ``buffer_range_short`` finding, not
        fatal (a warning), once per instruction, for a buffer access past its
        descriptor's num_records whose address still lies in the allocation of the
        descriptor's base: legal (a read gives zero, a write is dropped), but
        usually a size truncated to 32 bits or computed short. A kernel that pads
        by reading past an exact logical size inside a larger allocation also gets
        it, hence a warning.

        ``{"fp8_subnormal": "keep"}``: ``v_cvt_pk_{fp8,bf8}_f32`` under an f32
        denormal flush (MODE[5:4] not 3, rounding to nearest even) runs as without
        it: an f32 denormal input gives the same byte flushed or not. Whether the
        flush also flushes an fp8 / bf8 subnormal result is not measured: by default
        (``"refuse"``) an active lane producing one stops the run (``EmuLimit``);
        ``"keep"`` assumes it kept and counts the bytes in
        ``Run.reports["assumed"]`` (``"fp8_subnormal_kept@<instruction>"``), so a
        result resting on the assumption shows it.

        An error that stops a running launch (a limit, a deadlock, a fault) carries
        the run so far as ``partial``, a ``Run`` with the findings recorded before
        it (no dynamic hazard check), when the launch got as far as running.

        Fresh buffers: a buffer passed by its size, and the buffer arguments named
        in ``unwritten`` (argument names or explicit-argument indices: their
        contents, a poisoned array say, count as never written), are tracked; the
        kernel's first read (a load or an atomic) of a byte nothing wrote since is
        an ``uninitialized_read`` finding, not fatal, once per instruction and
        buffer.

        ``fresh``: the bytes of a buffer passed by its size (an int argument):
        0 (default) or another byte value, or ``"poison"`` for the POISON
        pattern (``thin.emu.memory.POISON``: an f32, bf16 and f16 NaN at every
        aligned position), so that a kernel reading bytes it never wrote shows
        it in its results.

        ``{"global_races": "base"}`` checks global memory for races (design
        12.1): accesses of different waves to one byte, one a write, not both
        atomic, ordered neither by a launch boundary nor, within a workgroup,
        by a barrier after the earlier one completed (and, for a read, the
        reader's cache invalidate after it: ``s_dcache_inv`` for a scalar load,
        ``global_inv`` of scope SE or wider for a vector load in WGP mode). A
        conflict no synchronisation could order (no atomic or cache
        write-back / invalidate after the earlier access or before the later)
        is a fatal ``global_race``; otherwise a ``global_race_unverified``
        finding, once per instruction pair. ``{"global_races": "hb"}`` decides
        those by scoped happens-before (design 12.2): atomics and scoped loads
        and stores synchronise; a release covers the wave's retired accesses;
        an acquire joins once its read retired and, unless the two waves share
        an L0, the reader invalidated its cache at a scope covering both. Every
        unordered conflict is then a fatal ``global_race`` naming the missing
        edge.
        ``field``: runs the finite-field fingerprint shadow
        (``thin.emu.fingerprint``; docs/dev/emulator.md, "Fingerprints"):
        ``True``, or a dict with ``mode`` (``"fingerprint"``, the default, or ``"precision"``:
        the precision lint instead of field values, docs/dev/emulator.md, "Precision lint";
        its findings in ``Run.reports["field"]``, ``thin.emu.fingerprint.decode_precision``
        reads an output's tags), ``config`` (exactly four integers q, n, g, seed, checked by
        ``thin.emu.fingerprint.check_config``; default
        ``thin.emu.fingerprint.CONFIG``), ``constants`` (f32 values of data,
        such as a scale argument the host computed, that may stand for the
        named constants they match as an instruction's literal does; counted
        ``constant: declared data``) and ``tags`` (argument name, or its
        index among the explicit arguments when unnamed → int64 tags, one per
        byte of the argument, written into its buffer before the run; a
        buffer not named keeps its memory tags; arguments whose memory overlaps
        are written in order, the last write winning). ``Run.field`` maps every
        buffer argument (array, ``Buffer`` or ``(Buffer, offset)``: from the
        offset to the buffer's end, a live ``FieldTags`` view read on demand
        (a later launch can change it); a null pointer has none) to its tags
        after the run; ``Run.reports["field"]`` holds the shadow's counters.
        ``only=[(x, y, z), ...]`` runs only those workgroups of the grid (the
        dispatch still describes the whole grid; one outside it is an error).
        """
        from thin.emu.cluster import _options

        grid = _dims(grid, "grid")
        block = _dims(block if block is not None else self._default_block(), "block")
        blob, buffers = self._explicit(args)
        # everything checked before the arguments are copied in
        from thin.emu import fingerprint as ff

        fcfg, ftags, fconsts, fprec = _field_spec(self.symbol, field, buffers)
        if "only" in sched:
            sched["only"] = _only(sched["only"], grid)
        checks = _checks(checks)
        window, watch = 0, None
        if checks["hazards"] != "off":
            watch = self._watch()
            if watch is None and checks["hazards"] == "auto":
                watch = []
            if watch != []:
                window = _native.emu_hazard_window(self.co.target)
        hw = 0
        if window and checks["hazards_hw"] != "off" and self._n.hw_prepare(self.co.image):
            hw = 1 if checks["hazards_hw"] == "measured" else 2
        options = _options(
            vopd_run=checks["vopd"] == "run",
            hazard_window=window,
            hazard_watch=watch,
            hazard_hw=hw,
            same_address_report=checks["same_address"] == "report",
            keep_going=checks["fatal"] != "stop",
            keep_going_poison=checks["fatal"] == "continue",
            buffer_range_report=checks["buffer_range"] == "report",
            fp8_subnormal_keep=checks["fp8_subnormal"] == "keep",
            global_races=checks["global_races"] != "off",
            global_races_hb=checks["global_races"] == "hb",
            plain_data=checks["plain_accesses"] == "data",
            field=fcfg,
            field_constants=fconsts,
            field_precision=fprec,
            **sched,
        )
        mem = self.co.memory
        origin = self.co._placed(self._n)
        placed = {} if fcfg is not None else None
        backs = _place_buffers(self.symbol, mem, blob, buffers, placed, fresh, set(unwritten))
        try:
            # every length checked before any tag is written (a caller's buffer is
            # left as it was when the launch is refused)
            writes = []
            for name, tags in ftags.items():
                buf, off, nbytes = placed[name][:3]
                t = np.ascontiguousarray(tags, np.int64).reshape(-1)
                if len(t) != nbytes:
                    raise TypeError(
                        f"{self.symbol}: field tags for {name!r}: {len(t)} for {nbytes} bytes"
                    )
                lint = ff.is_precision(t)
                flagged = (t > 0) & ((t >> 62) & 1 == 1)
                if (lint if not fprec else flagged & ~lint).any():
                    other = "precision-lint" if not fprec else "fingerprint"
                    raise TypeError(f"{self.symbol}: field tags for {name!r}: {other} tags")
                writes.append((buf, off, nbytes, t))
            # a buffer the caller keeps: no tags of the other field mode left in it
            for name, (buf, _, _, *caller) in (placed or {}).items():
                if caller and name not in ftags:
                    buf.mem._native.field_tags_check(buf.index, fprec)
            for buf, off, nbytes, t in writes:
                buf.set_tags(np.arange(off, off + nbytes), t)
        except BaseException:
            for back in backs:
                back.release()
            raise
        try:
            reports, notes = self._n.launch(
                mem._native,
                origin,
                bytes(blob),
                (grid, block, int(dynamic_lds), int(heap)),
                bool(preload_firmware),
                options,
            )
        except BaseException as ex:
            for back in backs:
                back.release()
            part = getattr(ex, "partial", None)
            if isinstance(part, dict):
                # what the run found before it stopped (no dynamic hazard check)
                ex.partial = Run(
                    notes=[],
                    stats=part["stats"],
                    reports=part,
                    findings=self.findings + list(part["findings"]),
                    continued=list(part["continued"]),
                    tainted=part["tainted"],
                    field={},
                )
            raise
        windows = reports.pop("windows")
        reports["hazards_checked"] = 0
        if window:
            found, checked = self._n.hazards_dynamic(self.co.image, windows)
            reports["findings"] = list(reports["findings"]) + list(found)
            reports["hazards_checked"] = checked
        tags = {}
        if fcfg is not None:
            for name, (buf, off, nbytes, *caller) in placed.items():
                if caller:
                    # the caller's buffer outlives the launch: its tags read on demand
                    tags[name] = FieldTags(buf, off, nbytes)
                else:
                    t = buf.tags_span(off, nbytes)
                    tags[name] = t
        for back in backs:
            back()
        from thin.emu import Detail, Finding

        findings = self.findings + [Finding("launch", None, Detail(), n) for n in notes]
        findings += reports["findings"]
        return Run(
            notes=notes,
            stats=reports["stats"],
            reports=reports,
            findings=findings,
            continued=list(reports["continued"]),
            tainted=reports["tainted"],
            field=tags,
        )

    def _default_block(self):
        reqd = self.resources["reqd_workgroup_size"]
        if reqd:
            return tuple(reqd)
        raise TypeError(f"{self.symbol}: give block= (the kernel requires no block size)")


def _by_value(symbol, a, v) -> bytes:
    size, name = a["size"], a["name"]
    if isinstance(v, (bytes, bytearray)):
        if len(v) != size:
            raise TypeError(f"{symbol}: argument {name}: {len(v)} bytes, not {size}")
        return bytes(v)
    if isinstance(v, np.generic):
        b = v.tobytes()
        if len(b) != size:
            raise TypeError(f"{symbol}: argument {name}: a {v.dtype} for {size} bytes")
        return b
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TypeError(f"{symbol}: argument {name}: an int, a float, a NumPy scalar or bytes")
    if isinstance(v, float):
        if size not in (4, 8):
            raise TypeError(f"{symbol}: argument {name}: a float into {size} bytes")
        return struct.pack("<f" if size == 4 else "<d", v)
    lo, hi = -(1 << (8 * size - 1)), (1 << (8 * size)) - 1
    if not lo <= v <= hi:
        raise TypeError(f"{symbol}: argument {name} = {v}: does not fit {size} bytes")
    return (v % (1 << (8 * size))).to_bytes(size, "little")


class FieldTags:
    """``Run.field``'s tags of a ``Buffer`` argument, from its offset to the buffer's end.

    Read from the buffer on demand: index or slice it, or ``numpy.asarray`` it for all of them.
    """

    def __init__(self, buf, off, n):
        self.buf, self.off, self.n = buf, off, n

    def __len__(self):
        return self.n

    def _read(self, lo, hi):
        return self.buf.tags_span(self.off + lo, max(hi - lo, 0))

    def __getitem__(self, k):
        if isinstance(k, slice) and k.step in (None, 1):
            lo, hi, _ = k.indices(self.n)
            return self._read(lo, hi)
        if isinstance(k, (int, np.integer)):
            i = int(k) + (self.n if k < 0 else 0)
            if not 0 <= i < self.n:
                raise IndexError(k)
            return self._read(i, i + 1)[0]
        return np.asarray(self)[k]

    def __array__(self, dtype=None, copy=None):
        t = self._read(0, self.n)
        return t if dtype is None else t.astype(dtype)


def _field_spec(symbol, field, buffers):
    """``launch(field=...)`` checked: the native config (none: off) and the tags by argument."""
    if field is None or field is False:
        return None, {}, [], False
    from thin.emu import fingerprint as ff

    if field is True:
        spec = {}
    elif isinstance(field, dict):
        spec = dict(field)
    else:
        raise TypeError(f"{symbol}: field: True or a dict")
    unknown = set(spec) - {"mode", "config", "tags", "constants"}
    if unknown:
        raise TypeError(f"{symbol}: field: unknown keys {sorted(unknown)}")
    mode = spec.get("mode", "fingerprint")
    if mode not in ("fingerprint", "precision"):
        raise TypeError(f"{symbol}: field mode {mode!r}: 'fingerprint' or 'precision'")
    if mode == "precision" and {"config", "constants"} & set(spec):
        raise TypeError(f"{symbol}: field mode 'precision' takes no config or constants")
    try:
        config = ff.check_config(spec.get("config", ff.CONFIG))
    except ValueError as e:
        raise TypeError(f"{symbol}: {e}") from None
    names = {
        a["name"] if a["name"] is not None else a["index"] for a, v in buffers if v is not None
    }
    tags = dict(spec.get("tags", {}))
    for name in tags:
        if name not in names:
            raise TypeError(f"{symbol}: field tags for {name!r}: not a buffer argument")
    consts = []
    for c in spec.get("constants", ()):
        if not isinstance(c, (float, int, np.floating, np.integer)) or isinstance(c, bool):
            raise TypeError(f"{symbol}: field constants: floats, not {c!r}")
        consts.append(int(np.array(c, np.float32).view(np.uint32)))
    return config, tags, consts, mode == "precision"


def _only(only, grid):
    """``only=`` checked: integral workgroup ids inside the grid."""
    out = []
    for w in only:
        ids = tuple(w)
        if len(ids) != 3 or not all(
            isinstance(c, (int, np.integer)) and not isinstance(c, bool) for c in ids
        ):
            raise TypeError(f"only: {w!r} is not an (x, y, z) of integers")
        if not all(0 <= c < g for c, g in zip(ids, grid, strict=True)):
            raise TypeError(f"only: workgroup {ids} is outside the grid {tuple(grid)}")
        out.append(tuple(int(c) for c in ids))
    return out


def _place_buffers(symbol, mem, blob, buffers, placed=None, fresh=0, unwritten=frozenset()) -> list:
    """Allocates the buffer arguments (views of one allocation share one buffer).

    ``None`` passes a null pointer; a ``thin.emu.Buffer`` of the code object's
    memory, or ``(buffer, byte offset)``, passes its address as is (no copy,
    no write-back: the caller reads it).
    """
    from thin.emu.memory import Buffer, filled

    groups: dict = {}
    order = []
    for a, v in buffers:
        if v is None:  # a null pointer
            blob[a["offset"] : a["offset"] + 8] = bytes(8)
            continue
        # a buffer already in the code object's memory (or (buffer, byte offset)): its address
        pair = isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], Buffer)
        if isinstance(v, Buffer) or pair:
            buf, off = (v, 0) if isinstance(v, Buffer) else v
            off = int(off)
            if buf.mem is not mem:
                raise TypeError(f"{symbol}: argument {a['name']}: a buffer of another memory")
            if not 0 <= off <= buf.size:
                raise TypeError(
                    f"{symbol}: argument {a['name']}: offset {off} outside its {buf.size} bytes"
                )
            blob[a["offset"] : a["offset"] + 8] = (buf.base + off).to_bytes(8, "little")
            if placed is not None:
                key = a["name"] if a["name"] is not None else a["index"]
                placed[key] = (buf, off, buf.size - off, True)
            continue
        if isinstance(v, int) and not isinstance(v, bool):
            arr, back = filled(v, fresh), None
            unwritten = unwritten | {a["name"], a["index"]}
        else:
            arr, back = _as_array(v)
        start = arr.__array_interface__["data"][0]
        key = id(_root(arr)) if isinstance(v, np.ndarray) or back else id(arr)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((a, arr, start, back, v))
    backs = []
    for key in order:
        members = groups[key]
        lo = min(m[2] for m in members)
        hi = max(m[2] + m[1].nbytes for m in members)
        name = "+".join(m[0]["name"] or f"arg@{m[0]['offset']}" for m in members)
        buf = mem.alloc(name, hi - lo)  # (at least 16 bytes: the emulator rounds up)
        for a, arr, start, _, _ in members:
            buf.write(start - lo, np.ascontiguousarray(arr))
            ptr = buf.base + (start - lo)
            blob[a["offset"] : a["offset"] + 8] = ptr.to_bytes(8, "little")
            if placed is not None:
                key = a["name"] if a["name"] is not None else a["index"]
                placed[key] = (buf, start - lo, arr.nbytes)
        fresh_members = [m for m in members if {m[0]["name"], m[0]["index"]} & unwritten]
        if fresh_members:
            # tracked as unwritten; the other members' bytes are written again
            mem.mark_fresh(buf)
            for a, arr, start, _, _ in members:
                if not any(a is m[0] for m in fresh_members):
                    buf.write(start - lo, np.ascontiguousarray(arr))
        backs.append(_writer(buf, members, lo))
    return backs


def _writer(buf, members, lo):
    def back():
        for _, arr, start, host_back, original in members:
            if arr.flags.writeable and arr.flags.c_contiguous:
                # Straight into the array: no second host copy.
                buf.read_into(start - lo, arr.reshape(-1).view(np.uint8))
            if host_back is not None:
                host_back(arr)
            del original
        # The launch's copy of the arguments: freed once written back.
        buf.mem.release(buf)

    back.release = lambda: buf.mem.release(buf)
    return back

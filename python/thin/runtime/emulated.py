"""The emulated device and its groups.

The device owns allocation (tagged buffers ``b<k>``, no guard), loading
with its refusals, and the queue a group runs at a wait. The machine that
runs a group's queue is the emulator's: ``Emulator``
holds its memory and runs a queue as one cluster run. The emulator loads
on first use, so importing the runtime loads no compiler.
"""

from __future__ import annotations

import warnings

from thin.runtime.device import Device
from thin.runtime.errors import DeviceFault, LaunchError, NotEmulated

__all__ = ["INTERLEAVING", "BankConflicts", "EmulatedDevice", "Emulator", "group"]

INTERLEAVING = [
    "skew",
    "speed",
    "jitter",
    "wave_jitter",
    "quantum",
    "resident",
    "order",
    "wg_speed",
    "lockstep",
]
"""The Cluster's interleaving keys."""


class BankConflicts(UserWarning):
    """LDS bank conflicts under the emulator's bank model."""


class StaleReads(UserWarning):
    """Reads the flight model served a previous value.

    The program read memory another workgroup was still writing, with nothing
    ordering the two.
    """


class UninitializedReads(UserWarning):
    """A launch read bytes nothing wrote since they were marked never written.

    Device.poison marks them; Bound.emulate(poison=True) marks the kernel's scratch.
    """


class Emulator:
    """The emulator as the device sees it: its target, wave width, memory and run."""

    def __init__(self, target=None):
        from thin import _native
        from thin.emu import Memory
        from thin.target import target as active_target

        self.target = target or active_target().name
        """The emulator's target name (defaults to the active target)."""
        self.wave = _native.target_info(self.target)[0]
        """The emulated wave width (the target's)."""
        self.memory = Memory()
        self.buffers: list = []
        self.staged: list = []
        self.stale_seen = 0
        self.images: dict = {}
        """Placed code-object images: their origin in the memory."""

    def alloc(self, nbytes: int, fill: int, meta, rank=0) -> int:
        """A buffer ``b<k>`` (tagged unless meta says ``tagged: False``); returns its index."""
        meta = dict(meta or {})
        name = meta.pop("name", f"b{len(self.buffers)}")
        staged = meta.pop("staged", None)
        tagged = meta.pop("tagged", True)
        b = self.memory.alloc(name, nbytes, tagged, fill, **meta)
        self.buffers.append(b)
        if staged is not None:
            self.staged.append((rank, len(self.buffers) - 1, bytes(staged)))
        return len(self.buffers) - 1

    def read(self, k: int, offset: int, n: int) -> bytes:
        """N bytes of buffer k."""
        return self.buffers[k].read(offset, n)

    def write(self, k: int, offset: int, data) -> None:
        """Writes bytes into buffer k."""
        self.buffers[k].write(offset, data)

    def place(self, spec, image: bytes) -> int:
        """Places a code object's image in the memory once; returns its origin."""
        origin = self.images.get(image)
        if origin is None:
            _, origin = spec.place(self.memory._native, f"image {len(self.images)}")
            self.images[image] = origin
        return origin

    def run(self, launches, stall_rounds, interleaving, staged=None) -> None:
        """Runs a group's queued launches in one emulator run, from the code object."""
        from types import SimpleNamespace

        from thin.emu import EmuError, EmuLimit
        from thin.emu.cluster import RankMachine, _options

        whats = "; ".join(x[5] for x in launches)
        (spec, origin, block), grid = launches[0][2], launches[0][3]
        world = max(x[0] or 0 for x in launches) + 1
        queues = [[x[4] for x in launches if (x[0] or 0) == r] for r in range(world)]
        options = {k: v for k, v in interleaving.items() if k in INTERLEAVING}
        geometry = (list(grid), [block[0], block[1], 1], 0, 0)
        try:
            c, _notes = spec.cluster(
                self.memory._native,
                origin,
                queues,
                geometry,
                True,
                _options(
                    stall_rounds=stall_rounds,
                    cooperative=any(len(x) > 6 and x[6] for x in launches),
                    **options,
                ),
            )
            # A staged copy takes its bytes as its rank's first launch starts:
            # later launches find what the earlier ones left in it.
            staged = [
                (r, 0, self.buffers[k].index, 0, data)
                for r, k, data in self.staged
                if r < world and queues[r]
            ]
            c.run(self.memory._native, staged, None)
        except EmuLimit as e:
            refused = NotEmulated(f"{whats}: {e}")
            refused.finding = e.finding
            raise refused from None
        except EmuError as e:
            if e.finding is not None and e.finding.kind == "launch":
                raise LaunchError(f"{whats}: {e}") from None
            fault = DeviceFault(f"{whats}: {e}", e.cause)
            fault.finding = e.finding
            raise fault from None
        machines = [RankMachine(SimpleNamespace(_native=c), r) for r in range(world)]
        _bank_warning(whats, machines, c.texts(), self.target)
        unread = [
            f.message
            for m in machines
            for f in (m._reports or {}).get("findings", ())
            if f.kind == "uninitialized_read"
        ]
        if unread:
            shown = "\n  ".join(unread[:8])
            more = f"\n  ({len(unread) - 8} more)" if len(unread) > 8 else ""
            text = f"{whats}: {len(unread)} reads of bytes never written\n  {shown}{more}"
            warnings.warn(text, UninitializedReads, stacklevel=3)
        events = self.memory.flight.events
        new, self.stale_seen = events[self.stale_seen :], len(events)
        if new:
            shown = "\n  ".join(new[:8])
            more = f"\n  ({len(new) - 8} more)" if len(new) > 8 else ""
            text = f"{whats}: {len(new)} stale reads served\n  {shown}{more}"
            warnings.warn(text, StaleReads, stacklevel=3)


def _bank_warning(whats, machines, texts, target) -> None:
    """Report BankConflicts when LDS instructions have bank conflicts."""
    total: dict = {}
    for m in machines:
        for pc, (e, cyc, conf) in m.banks.items():
            t = total.setdefault(pc, [0, 0, 0])
            t[0], t[1], t[2] = t[0] + e, t[1] + cyc, t[2] + conf
    hot = sorted((v[2], pc) for pc, v in total.items() if v[2])
    if not hot:
        return
    cycles = sum(v[1] for v in total.values())
    conflicts = sum(v[2] for v in total.values())
    lines = [
        f"{whats}: LDS bank conflicts (the {target} bank model) at {len(hot)} of "
        f"{len(total)} ds instructions, {conflicts:g} of {cycles:g} cycles"
    ]
    for _, pc in sorted(hot, key=lambda x: (-x[0], x[1]))[:8]:
        e, cyc, conf = total[pc]
        text, line, comment = texts[pc]
        note = f"  // {comment}" if comment else ""
        lines.append(
            f"  .s line {line}: `{text}`{note}: {e:g} executions, {cyc / e:g} cycles an "
            f"execution, {conf / e:g} of them conflicts"
        )
    if len(hot) > 8:
        lines.append(f"  ({len(hot) - 8} more)")
    warnings.warn("\n".join(lines), BankConflicts, stacklevel=4)


class _Shared:
    """A group's one memory and one queue."""

    def __init__(self, world, stall_rounds, interleaving, emulator=None, target=None):
        self.emu = emulator or Emulator(target)
        self.world, self.stall_rounds, self.interleaving = world, stall_rounds, interleaving
        self.queue: list = []
        self.after: list = []
        """Copies and fills enqueued behind queued launches, done once those run."""
        self.devices: list[EmulatedDevice] = []


class EmulatedDevice(Device):
    """A device over the emulator's memory: guard 0."""

    guard = 0

    def __init__(self, shared=None, rank=None, *, target=None):
        super().__init__(rank)
        self.shared = shared or _Shared(1, 20000, {}, target=target)
        self.shared.devices.append(self)

    def alloc_bytes(self, n, fill, meta):
        """A tagged buffer ``b<k>`` of the emulator's memory, at its address."""
        k = self.shared.emu.alloc(n, fill, meta, self.rank or 0)
        return k, self.shared.emu.buffers[k].base

    def write_bytes(self, allocation, offset, data):
        """Writes into the buffer at once."""
        self.shared.emu.write(allocation, offset, data)

    def read_bytes(self, allocation, offset, n):
        """Reads the buffer (the launches before it have run)."""
        return self.shared.emu.read(allocation, offset, n)

    def copy_bytes(self, dst, dst_offset, src, src_offset, n):
        """A copy, after the launches enqueued before it."""
        emu = self.shared.emu
        self._after(lambda: emu.write(dst, dst_offset, emu.read(src, src_offset, n)))

    def fill_bytes(self, allocation, offset, n, byte):
        """A fill, after the launches enqueued before it."""
        emu = self.shared.emu
        self._after(lambda: emu.write(allocation, offset, bytes([byte]) * n))

    def poison_bytes(self, allocation, offset, n):
        """The poison pattern, its bytes tracked as never written, after the queued launches.

        The whole buffer is tracked: an emulated buffer has no guards.
        """
        from thin.emu.memory import filled

        emu = self.shared.emu

        def op():
            emu.write(allocation, offset, filled(n, "poison"))
            emu.memory.mark_fresh(emu.buffers[allocation])

        self._after(op)

    def _after(self, op):
        """Does op once the launches queued before it ran.

        At once when none is queued (a group of one runs its launches at
        once); else when the group's queue next runs, in order.
        """
        if self.shared.queue:
            self.shared.after.append(op)
        else:
            op()

    def free(self):
        """The emulator's memory lives as long as the group."""

    def load(self, image, code_object, asm, block, key):
        """The code object loaded for launch: (spec, origin, block).

        Its .s is laid over it as its listing and its manifest cross-checked.
        """
        emu, obj = self.shared.emu, code_object
        if obj.target != emu.target:
            raise LaunchError(
                f"{key}: a code object for {obj.target}, the emulated device is {emu.target}"
            )
        spec = _spec(key, bytes(image), obj.symbol, asm)
        return (spec, emu.place(spec, bytes(image)), tuple(block))

    def run(self, code, key, grid, block, kernarg, what, cooperative):
        """Queues the launch; a group of one runs it at once."""
        resident = self.shared.interleaving.get("resident")
        workgroups = grid[0] * grid[1] * grid[2]
        if cooperative and resident is not None and workgroups > resident:
            raise LaunchError(
                f"{what}: a cooperative launch of {workgroups} workgroups; the group's residency "
                f"{resident}"
            )
        self.shared.queue.append((self.rank, key, code, grid, bytes(kernarg), what, cooperative))
        if self.shared.world == 1:
            self._drain()

    def _drain(self):
        queue, self.shared.queue = self.shared.queue, []
        if not queue:
            return
        whats = "; ".join(x[5] for x in queue)
        rank0, key, code, grid = queue[0][:4]
        for rank, key2, code2, grid2, *_ in queue[1:]:
            if (key2, grid2) != (key, grid):
                raise LaunchError(
                    f"{whats}: one kernel and one grid a group's run, not {key2} at {grid2} "
                    f"beside {key} at {grid}"
                )
            if code2 != code:
                raise LaunchError(
                    f"{whats}: rank {rank} loaded other code under {key} than rank {rank0}: one "
                    "program a group's run"
                )
        self.shared.emu.run(queue, self.shared.stall_rounds, self.shared.interleaving)
        after, self.shared.after = self.shared.after, []
        for op in after:
            op()

    def sync(self, what):
        """Runs the group's queue."""
        self._drain()


_SPECS: dict = {}


def _spec(key, image: bytes, symbol: str, asm):
    """The kernel loaded for launch with its listing, cross-checked with its manifest.

    A spec is immutable: one per (image, .s).
    """
    from thin import _native
    from thin.codegen import split_manifest

    spec = _SPECS.get((image, asm))
    if spec is not None:
        return spec
    try:
        spec = _native.emu_load(image, symbol, asm)
        _, m = split_manifest(asm) if asm else (None, None)
        if m is not None:
            spec.cross_check(
                (
                    m.symbol,
                    m.kernarg_bytes,
                    m.lds,
                    m.wgsize,
                    bool(m.wgy),
                    (m.vgpr, m.agpr, m.sgpr),
                    m.build.get("preload"),
                    [(a["name"], a["offset"], a["bytes"]) for a in m.args],
                )
            )
    except ValueError as e:
        raise LaunchError(f"{key}: {e}") from None
    _SPECS[(image, asm)] = spec
    return spec


def group(world, stall_rounds=20000, *, target=None, **interleaving) -> list[EmulatedDevice]:
    """``world`` emulated devices on one memory and one queue."""
    if type(world) is not int or world < 1:
        raise LaunchError(f"a group of {world!r} ranks: a positive int")
    bad = sorted(set(interleaving) - set(INTERLEAVING))
    if bad:
        raise LaunchError(f"a group's interleaving {bad}: the Cluster's are {INTERLEAVING}")
    if type(stall_rounds) is not int or stall_rounds < 1:
        raise LaunchError(f"a group's stall_rounds {stall_rounds!r}: a positive int")
    shared = _Shared(world, stall_rounds, interleaving, target=target)
    return [EmulatedDevice(shared, rank) for rank in range(world)]

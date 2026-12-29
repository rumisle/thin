"""Runs the old thin's runtime, library, emulator and kernels on this core.

The old packages come after ours on ``thin.__path__``: only what we do not have is taken from there.
What the old runtime asks of a compiler, and our package has no reason to offer, is made here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import importlib.util
import itertools
import json
import os
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(os.environ.get("THIN_OLD", Path.home() / "work" / "thin-public"))
OLD = ROOT / "python" / "thin"


EMU = None
"""The old emulator's package."""


@contextlib.contextmanager
def emulator():
    """Makes ``thin.emu`` the old emulator, for tests that run it by itself."""
    import thin

    ours = thin.emu
    sys.modules["thin.emu"] = thin.emu = EMU
    try:
        yield
    finally:
        sys.modules["thin.emu"] = thin.emu = ours


def _load(name: str, file: str):
    """One of the old modules our own hides, under another name."""
    parts = [str((OLD / file).parent)] if file.endswith("/__init__.py") else None
    spec = importlib.util.spec_from_file_location(
        name, OLD / file, submodule_search_locations=parts
    )
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def library() -> None:
    """Has ``thin.lib`` from the old thin, as long as ours has none."""
    import thin

    if str(OLD) in thin.__path__:
        return
    thin.__path__.append(str(OLD))
    import thin.codegen
    import thin.dsl
    import thin.errors
    import thin.target

    sys.modules["thin.ir"] = thin.errors
    thin.errors.LdsAccess = lambda region, text: (region.number, text, "")
    thin.dsl.ops.Ins.put = lambda ins, access: setattr(ins, "extra", {"access": access})
    thin.dsl.VM, thin.dsl.LGKM = thin.dsl.O.VM, thin.dsl.O.LGKM
    sys.modules["thin.dsl._maker"] = thin.dsl.ops
    thin.dsl.Builder._n = property(lambda b: b)
    for method in (write_acc, mfma, mfma_scale, smfmac):
        setattr(thin.dsl.Builder, method.__name__, method)
    _targets()


def install() -> None:
    """Puts the old thin under ours, once a process."""
    if "thin.old_init" in sys.modules:
        return
    library()
    import thin

    sys.path.append(str(ROOT))
    thin.__getattr__ = _load("thin.old_init", "__init__.py").__getattr__
    _emulator(_compiler())
    thin.use_store(None)  # its addresses do not tell one build of our core from another


# The Builder's ways to say a matrix instruction, which the old hardware tests' kernels use.

FORMATS = {None: 0, "fp8": 0, "bf8": 1, "fp6": 2, "bf6": 3, "fp4": 4}


def write_acc(b, x, *, dst=None, acc=None, name=None):
    """A copy of an accumulator, by default in AGPRs."""
    dst = b.files[acc or "a"].make(x.type, x.n, name) if dst is None else dst
    for to, e in zip(dst, x, strict=True):
        b.assign(to, e)
    return dst


def _accumulate(b, op, form, x, y, c, dst, more=(), acc=None, agpr=None, name=None, **fields):
    from thin.dsl import O, TypedValue

    if dst is None:
        acc = acc or {None: None, True: "a", False: "v"}[agpr]
        dst = c if isinstance(c, TypedValue) else b.mfma_acc(form, None, acc=acc, name=name)
    source = () if op == "smfmac" else (c,)
    fields = {k: v for k, v in fields.items() if v}
    b.emit(O.op(f"v_{op}_{form}", dst, x, y, *source, *more, **fields))
    return dst


def mfma(b, form, x, y, c=0, *, dst=None, fmt_a=None, fmt_b=None, **more):
    """A matrix multiply-accumulate."""
    more = {"cbsz": FORMATS[fmt_a], "blgp": FORMATS[fmt_b], **more}
    return _accumulate(b, "mfma", form, x, y, c, dst, **more)


def mfma_scale(b, form, x, y, sx, sy, c=0, *, dst=None, sel_a=0, sel_b=0, **more):
    """One of MX-scaled operands."""
    if sel_a or sel_b:
        more |= {"op_sel": [sel_a & 1, sel_b & 1, 0], "op_sel_hi": [sel_a >> 1, sel_b >> 1, 1]}
    more = {
        "cbsz": FORMATS[more.pop("fmt_a", None)],
        "blgp": FORMATS[more.pop("fmt_b", None)],
    } | more
    return _accumulate(b, "mfma_scale", form, x, y, c, dst, (sx, sy), **more)


def smfmac(b, form, x, y, index, c, **more):
    """A sparse one, into ``c``."""
    return _accumulate(b, "smfmac", form, x, y, c, c, (index,), **more)


def _targets() -> None:
    """The facts the old runtime and library read from a target."""
    import thin.target

    old = _load("thin.old_target", "target.py")
    for name in thin.target.target_names():
        t = old.target(name)
        thin.target.target(name).__dict__.update(
            {
                k: getattr(t, k)
                for k in ("lib_hooks", "icache_inv", "profile", "fp8", "bf8", "forms")
            }
        )


def _compiler() -> dict:
    """KernelDef.compile through ours; its text and code object as the old runtime keeps them.

    Gives what it will have compiled, by code object.
    """
    import thin.codegen as ours
    from thin import _options
    from thin.runtime.kernel import KernelDef

    old = _load("thin.old_codegen", "codegen.py")
    objects: dict[str, bytes] = {}
    compiled: dict[bytes, ours.Artifact] = {}
    using = ours.using

    def compile_(d, build=None):
        art = ours.build(
            d.symbol,
            d.args,
            d.body,
            d.wgsize,
            wg=d.wg,
            preload=d.preload,
            vgprs=d.vgprs,
            grid=d.grid,
            max_grid=d.max_grid,
            build=build,
        )
        for epoch in art.manifest["lds_epochs"]:
            stated = {tuple(p[:2]) for p in epoch["pairs"]}
            pairs = itertools.combinations_with_replacement(epoch["accesses"], 2)
            apart = [(a, b) for (a, x), (b, y) in pairs if (x or y) and (a, b) not in stated]
            epoch["pairs"] += [(a, b, "apart") for a, b in apart]
        manifest = old.Manifest(**art.manifest)
        text = f"{art.asm.rstrip()}\n; thin.manifest {json.dumps(art.manifest)}\n"
        objects[text] = art.co
        compiled[art.co] = art
        return old.Artifact(text, manifest, art.summary)

    @contextlib.contextmanager
    def both(**changes):
        kept = {f.name for f in dataclasses.fields(ours.Options)}
        with (
            _options.using(**changes),
            using(**{k: v for k, v in changes.items() if k in kept}) as now,
        ):
            yield now

    KernelDef.compile = compile_
    ours.using = both
    ours.Manifest, ours.split_manifest = old.Manifest, old.split_manifest
    ours.code_object = lambda text: objects.get(text) or old.code_object(text)
    return compiled


CAUSES = {"deadlock": "deadlock"}
KINDS = {"lds-race": "lds_race", "stale-read": "scope"}
"""What the old emulator called our findings, where that is not the same name."""


def _emulator(compiled: dict) -> None:
    """The old runtime's emulated device on our emulator."""
    import numpy as np

    import thin
    from thin import emu
    from thin.errors import LaunchError, RunError
    from thin.target import target as facts

    # The old emulator's modules are at their names, and what is in it and not in ours, too.
    global EMU
    EMU = _load("thin.emu", "emu/__init__.py")
    for part in ("codeobject", "cluster", "hunting", "gemm", "numbers", "fingerprint"):
        importlib.import_module(f"thin.emu.{part}")
    sys.modules["thin.emu"] = thin.emu = emu
    emu.__getattr__ = lambda name: getattr(EMU, name)
    from thin.runtime import emulated
    from thin.runtime.errors import DeviceFault, NotEmulated
    from thin.runtime.errors import LaunchError as OldLaunchError

    class Emulator:
        """Memory and a way to run a group's queue on it."""

        def __init__(self, target=None):
            self.target = target or facts().name
            self.wave = facts(self.target).wave
            self.memory = emu.Memory()
            self.buffers: list[SimpleNamespace] = []
            self.staged: list = []

        def alloc(self, nbytes, fill, meta, rank=0):
            """A buffer by its number; ``staged`` bytes are there from the first launch on."""
            data = np.full(nbytes, fill, np.uint8)
            self.buffers.append(SimpleNamespace(base=self.memory.add(data), data=data))
            k = len(self.buffers) - 1
            if (meta or {}).get("staged") is not None:
                self.staged.append((k, bytes(meta["staged"])))
            return k

        def read(self, k, offset, n):
            """Bytes of a buffer."""
            return self.buffers[k].data[offset : offset + n].tobytes()

        def write(self, k, offset, data):
            """Writes them."""
            raw = np.frombuffer(bytes(data), np.uint8)
            self.buffers[k].data[offset : offset + len(raw)] = raw

        def place(self, spec, image):
            """The launch places it."""
            return 0

        def run(self, launches, stall_rounds, interleaving, staged=None):
            """Runs a group's queue: a rank's launches after one another."""
            for k, data in self.staged:
                self.write(k, 0, data)
            self.staged.clear()
            # Any other schedule is as good as the one asked for.
            seed = zlib.crc32(repr(sorted(interleaving.items())).encode()) if interleaving else None
            ranks: list = [[] for _ in range(1 + max(x[0] or 0 for x in launches))]
            what = "; ".join(x[5] for x in launches)
            try:
                for rank, _, (kernel, _, block), grid, kernarg, *_ in launches:
                    self._name(kernel, kernarg)
                    group = [*block, 1]
                    lanes = [n * g for n, g in zip(grid, group, strict=True)]
                    one = emu.Launch(kernel, kernarg, grid=lanes, group=group)
                    ranks[rank or 0].append(one)
                emu.run(*ranks, memory=self.memory, seed=seed)
            except LaunchError as e:
                raise OldLaunchError(f"{what}: {e}") from None
            except RunError as e:
                code = e.findings[0].code
                if code == "not-modelled":
                    raise NotEmulated(f"{what}: {e}") from None
                fault = DeviceFault(f"{what}: {e}", CAUSES.get(code, "fault"))
                kind = KINDS.get(code, code.replace("-", "_"))
                fault.finding = SimpleNamespace(kind=kind, message=str(e))
                raise fault from None

        def _name(self, kernel, kernarg):
            """Calls the arrays as the arguments that have their addresses."""
            args = kernel.args if kernel.manifest else ()
            at = {
                int.from_bytes(kernarg[a.at : a.at + 8], "little"): a.name
                for a in args
                if a.kind in ("ptr", "ranks")
            }
            rows = self.memory.arrays
            rows[:] = [(at.get(row[1], row[0]), *row[1:]) for row in rows]

    def spec(key, image, symbol, asm):
        # (A group's ranks must have one.)
        known = emulated._SPECS
        try:
            if (image, asm) not in known:
                co = emu.CodeObject(compiled.get(image, image))
                known[image, asm] = co.kernel(symbol)
            return known[image, asm]
        except LaunchError as e:
            raise OldLaunchError(f"{key}: {e}") from None

    emulated.Emulator, emulated._spec = Emulator, spec

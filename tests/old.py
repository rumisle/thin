"""Runs the old thin's runtime, library, emulator and kernels on this core.

The old packages come after ours on ``thin.__path__``: only what we do not have is taken from there.
What the old runtime asks of a compiler, and our package has no reason to offer, is made here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("THIN_OLD", Path.home() / "work" / "thin-public"))
OLD = ROOT / "python" / "thin"


def _load(name: str, file: str):
    """One of the old modules our own hides, under another name."""
    spec = importlib.util.spec_from_file_location(name, OLD / file)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install() -> None:
    """Puts the old thin under ours, once a process."""
    import thin

    if str(OLD) in thin.__path__:
        return
    thin.__path__.append(str(OLD))
    sys.path.append(str(ROOT))
    import thin.codegen
    import thin.dsl
    import thin.errors
    import thin.target

    thin.__getattr__ = _load("thin.old_init", "__init__.py").__getattr__
    sys.modules["thin.ir"] = thin.errors
    thin.errors.LdsAccess = lambda region, text: (region.number, text, "")
    thin.dsl.ops.Ins.put = lambda ins, access: setattr(ins, "extra", {"access": access})
    thin.dsl.ops.Counter = str
    thin.dsl.VM, thin.dsl.LGKM = thin.dsl.O.VM, thin.dsl.O.LGKM
    sys.modules["thin.dsl._maker"] = thin.dsl.ops
    thin.dsl.Builder._n = property(lambda b: b)
    for method in (write_acc, mfma, mfma_scale, smfmac):
        setattr(thin.dsl.Builder, method.__name__, method)
    _targets()
    _compiler()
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


def _compiler() -> None:
    """KernelDef.compile through ours; its text and code object as the old runtime keeps them."""
    from thin.runtime.kernel import KernelDef

    import thin.codegen as ours
    from thin import _options

    old = _load("thin.old_codegen", "codegen.py")
    objects: dict[str, bytes] = {}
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

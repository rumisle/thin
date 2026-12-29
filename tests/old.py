"""Runs the old thin's runtime, library, emulator and kernels on this core.

The old packages come after ours on ``thin.__path__``: only what we do not have is taken from there.
What the old runtime asks of a compiler, and our package has no reason to offer, is made here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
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
    thin.dsl.ops.Counter = str
    thin.dsl.VM, thin.dsl.LGKM = thin.dsl.O.VM, thin.dsl.O.LGKM
    sys.modules["thin.dsl._maker"] = thin.dsl.ops
    thin.dsl.Builder._n = property(lambda b: b)
    _targets()
    _compiler()
    thin.use_store(None)  # its addresses do not tell one build of our core from another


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

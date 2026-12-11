"""KernelDef, compile and the Kernel."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from thin.runtime.params import bind_params, declare, held_pairs

__all__ = ["FORMAT", "Kernel", "KernelDef", "cdiv", "compile", "render_address", "use_store"]

# Cache-identity encoding version, independent of the package version.
FORMAT = 4
"""The format of a stored render: members ``s``, ``co``, ``hints`` and ``inputs``."""

_WAIT = 1800
"""How long a compile waits for another process's render (seconds)."""


@dataclass(frozen=True, eq=False)
class KernelDef:
    """What a generator returns."""

    symbol: str
    """The kernel's symbol."""
    args: object
    """Its argument block."""
    body: object
    """``body(b, k)``: its code, b the Builder and k the Entry of ``args``."""
    wgsize: int
    """Lanes per workgroup."""
    max_grid: tuple = ()
    """The largest grid its ranges are proven for (empty: no bound)."""
    host: object = None
    """``host(bind, **given) -> Bound``, the kernel's own binding, or None."""
    wg: int = 1
    """Workgroup ids: 1 (x) or 2 (x and y)."""
    preload: int = 0
    """Argument dwords in SGPRs at entry."""
    meta: dict = field(default_factory=dict)
    """What a library keeps with the definition."""
    grid: tuple = ()
    """The grid a bind without one launches (empty: bind needs a grid)."""
    vgprs: int | None = None
    """The VGPR file the Builder takes (None: the target's): a kernel whose workgroups must be
    resident together keeps under the budget their count sets."""

    def compile(self, build=None):
        """Builds and renders: derive, then compile_kernel; returns the Artifact.

        ``build`` is the build parameters' record for the manifest.
        """
        from thin import codegen, dsl

        def build_kernel():
            b = dsl.Builder(vgprs=self.vgprs)
            k = b.entry(self.args, wg=self.wg, preload=self.preload, wgsize=self.wgsize)
            self.body(b, k)
            return b

        return codegen.compile_kernel(
            codegen.derive(build_kernel),
            self.symbol,
            wgsize=self.wgsize,
            build=build,
            grid=tuple(self.grid),
            max_grid=tuple(self.max_grid),
        )

    def render(self, path) -> None:
        """Compiles, writes the text to path and prints the summary."""
        art = self.compile()
        with open(path, "w") as f:
            f.write(art.text)
        print(f"{path}: {art.summary}")

    def accepts(self, **given):
        """None when the host would bind these values, else why not."""
        from thin.runtime.bound import accepts

        return accepts(self, given)


@dataclass(frozen=True, eq=False)
class Kernel:
    """A rendered kernel."""

    name: str
    """The manifest's symbol."""
    asm: str
    """The .s text, its last line the manifest line."""
    manifest: object
    """The parsed manifest."""
    co: bytes
    """The code object."""
    params: dict
    """The bound build parameters."""
    address: str
    """The render's address: the kernel's identity."""
    definition: KernelDef
    """The KernelDef the generator returned."""
    hints_text: str = ""
    """The stored hints member: the amdgpu-hints JSON, or ``{"refused": why}``."""

    @property
    def hints(self) -> dict:
        """The kernel's amdgpu-hints document (thin.verify).

        HintsRefused when a fact it needs could not be recovered from the code object.
        """
        from thin.verify import HintsRefused, hints_of

        if not self.hints_text:
            return hints_of(self.co, self.manifest)
        doc = json.loads(self.hints_text)
        if "refused" in doc:
            raise HintsRefused(doc["refused"])
        return doc

    @property
    def roles(self) -> dict:
        """{pointer argument: "read", "write" or "inout"}, from the memory ops (thin-lift).

        What the code does through each pointer it uses.
        """
        from thin import _native

        return json.loads(_native.lift_roles(self.co, json.dumps(self.manifest.record())))

    def verify(self, *, prover=None, tier="kernel", timeout=None, keep=None):
        """The prover's Verdict (thin.verify.verify)."""
        from thin.verify import verify

        return verify(self, prover=prover, tier=tier, timeout=timeout, keep=keep)

    @property
    def args(self) -> dict:
        """{name: argument record} from the manifest, in its order."""
        from thin.codegen import Manifest

        defaults = {"lo": None, "hi": None, "divisor": False, "multiple": 1, "owned": None}
        defaults.update(library=None, mem=None, ranks=None)
        recs = self.manifest.args if isinstance(self.manifest, Manifest) else self.manifest["args"]
        return {a["name"]: {**defaults, **a} for a in recs}

    def bind(self, grid=None, args=None, *, co_resident=False, overread=None, verdict=None):
        """A Bound, optionally restricted by a machine-code prover's verdict."""
        from thin.runtime.bound import bind

        return bind(self, grid, args, co_resident=co_resident, overread=overread, verdict=verdict)

    def __call__(self, **given):
        """The kernel's own host."""
        host = self.definition.host
        if host is None:
            raise TypeError(
                f"{self.name}: no host function (KernelDef(host=)): bind it by hand, "
                "bind(grid=, args=)"
            )
        return host(self.bind, **given)

    def run(self, grid=None, args=None, **needs):
        """``bind(grid, args, **needs).run()``."""
        return self.bind(grid, args, **needs).run()


def cdiv(a, b):
    """``a / b`` rounded up (toward +inf), no zero check."""
    return -(-a // b)


_UNSET = object()
_STORE: list = [_UNSET]
"""The store's root, None, or not yet read (THIN_STORE is read when first needed)."""
_VERIFY: list = [_UNSET]
"""Whether a store hit is rendered again and compared (THIN_STORE_VERIFY), or not yet read."""


class StaleEntry(RuntimeError):  # noqa: N818 (as Collision, Refused)
    """A store entry whose .s the generator no longer renders: it read an input no address holds."""


def _default_store():
    """The default store.

    THIN_STORE when set and non-empty (``~`` expanded, ``off``: none), else
    ``~/.cache/thin-store``.
    """
    v = os.environ.get("THIN_STORE", "")
    if not v:
        return os.path.expanduser("~/.cache/thin-store")
    return None if v == "off" else os.path.expanduser(v)


def _store():
    if _STORE[0] is _UNSET:
        _STORE[0] = _default_store()
    return _STORE[0]


def _verify() -> bool:
    if _VERIFY[0] is _UNSET:
        _VERIFY[0] = os.environ.get("THIN_STORE_VERIFY", "") not in ("", "0")
    return _VERIFY[0]


def use_store(root, *, verify=None):
    """Sets the store compile reads and writes; returns the previous one.

    ``verify``: True renders every store hit again and raises StaleEntry when its .s differs
    (None: unchanged; by default THIN_STORE_VERIFY).
    """
    before = _store()
    _STORE[0] = None if root is None else os.path.expanduser(root)
    if verify is not None:
        _VERIFY[0] = bool(verify)
    return before


def _tupled(x):
    return tuple(_tupled(m) for m in x) if isinstance(x, (list, tuple)) else x


_ADDRESSES: dict = {}
"""Parts -> address, for parts that are hashable (a compile's are: tuples)."""


def render_address(identity, pairs, options, target, digest) -> str:
    """A render's address.

    ``address("render", FORMAT, identity, held pairs, options pairs, target, packages digest)``.
    """
    key = (identity, pairs, options, target, digest)
    try:
        found = _ADDRESSES.get(key)
    except TypeError:  # lists (as JSON test data passes them): not kept
        found, key = None, None
    if found is None:
        from thin.runtime.store import address

        parts = (_tupled(identity), _tupled(pairs), _tupled(options), target, digest)
        found = address("render", FORMAT, *parts)
        if key is not None:
            _ADDRESSES[key] = found
    return found


_SOURCES: dict = {}
"""Generator -> (packages digest, hashed files), once a process."""
_DIGESTS: dict = {}
"""The packages digest and hashes of a set of hashed tops, once a process."""


def _sources(generator) -> tuple[tuple, str, dict]:
    """(identity, packages digest, hashed files) of a generator.

    The file part and the digest once a process, the captures at every call.
    """
    from thin.runtime.identity import generator_identity

    identity = generator_identity(generator)
    found = _SOURCES.get(generator)
    if found is None:
        from thin.runtime import packages

        path = generator.__code__.co_filename
        hashed, versions = packages.packages_for([__file__, path])
        key = (tuple(sorted(hashed)), tuple(sorted(versions)))
        found = _DIGESTS.get(key)
        if found is None:
            memo: dict = {}
            digest = packages.packages_digest(hashed, versions, memo)
            found = (digest, packages.hashes(hashed, memo))
            _DIGESTS[key] = found
        _SOURCES[generator] = found
    return (identity, *found)


_KERNELS: dict[str, Kernel] = {}
_ENVS: dict[str, dict] = {}
"""Address -> the environment variables its render read, for this process's Kernels."""
_NAMES = ("s", "co", "hints", "inputs")
_HOPS = 8


def compile(generator, **params) -> Kernel:
    """The Kernel of a generator at these parameters, through the store."""
    from thin.target import target

    bound = bind_params(generator, params)
    pairs = held_pairs(bound)
    identity, digest, sources = _sources(generator)
    from thin._options import output_pairs
    from thin.runtime import inputs

    held = inputs.global_values(generator)
    addr = render_address((identity, held) if held else identity, pairs, output_pairs(),
                          target().name, digest)  # fmt: skip
    a = addr
    for _ in range(_HOPS):  # (a Kernel per environment its render read)
        found = _KERNELS.get(a)
        if found is None:
            break
        moved = inputs.env_differs(_ENVS[a])
        if not moved:
            return found
        a = _env_address(a, _ENVS[a])
    d = declare(generator, **params)
    rendered = []

    def render():
        from thin import codegen

        with inputs.recording_env() as reads:
            text = d.compile(build=dict(pairs)).text
        co = codegen.code_object(text)
        rendered.append(text)
        env = json.dumps({"env": reads}, sort_keys=True).encode()
        return {"s": text.encode(), "co": co, "hints": _hints_member(co, text), "inputs": env}

    root = _store()
    if root is None:
        return _keep(generator, bound, a, d, render())
    from thin.runtime import store

    a = addr
    for _ in range(_HOPS):
        members = store.get(root, a, render, _NAMES, wait=_WAIT, sources=sources)
        reads = json.loads(members["inputs"])["env"]
        if not inputs.env_differs(reads):
            break
        a = _env_address(a, reads)
    else:
        raise RuntimeError(f"{generator.__qualname__}: {_HOPS} renders and the environment "
                           "they read still differs")  # fmt: skip
    if not rendered and _verify():
        render()
        if rendered[0].encode() != members["s"]:
            raise StaleEntry(_stale(generator, a, members["s"].decode(), rendered[0]))
    return _keep(generator, bound, a, d, members)


def _env_address(addr: str, reads: dict) -> str:
    """The address for this environment: addr's, on the current values of what its render read."""
    from thin.runtime.store import address

    now = []
    for n in sorted(reads):
        v = os.environ.get(n)
        if n != "*":
            now.append((n,) if v is None else (n, v))  # (unset: the name alone)
    return address("render_env", FORMAT, addr, tuple(now))


def _stale(generator, addr: str, kept: str, now: str) -> str:
    a, b = kept.splitlines(), now.splitlines()
    line = next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )
    return (
        f"{generator.__qualname__}: store entry {addr} is stale: the generator now renders "
        f"different code (first difference at .s line {line + 1}); it reads an input its "
        "address does not hold (a file it opens, an object's state, ...): make it a parameter"
    )


def _hints_member(co: bytes, text: str) -> bytes:
    """The hints member of a render: the hints' JSON, or why there are none."""
    from thin.codegen import split_manifest
    from thin.verify import HintsRefused, hints_of

    _, manifest = split_manifest(text)
    try:
        return json.dumps(hints_of(co, manifest)).encode()
    except HintsRefused as e:
        return json.dumps({"refused": str(e)}).encode()


def _keep(generator, bound, addr, d, members) -> Kernel:
    from thin.codegen import split_manifest

    asm = members["s"].decode()
    _, manifest = split_manifest(asm)
    if manifest is None:
        raise ValueError(
            f"{generator.__qualname__}: the .s has no manifest line (emit_kernel writes it)"
        )
    hints = members.get("hints", b"").decode()
    k = Kernel(manifest.symbol, asm, manifest, members["co"], bound, addr, d, hints)
    _KERNELS[addr] = k
    _ENVS[addr] = json.loads(members["inputs"])["env"] if "inputs" in members else {}
    return k


def forget() -> None:
    """Forgets this process's Kernels (a test's second process in this one)."""
    _KERNELS.clear()
    _ENVS.clear()

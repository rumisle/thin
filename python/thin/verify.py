"""Proving a kernel safe: its hints, the prover and the verdict.

thin is one producer of hints for a machine-code prover. ``Kernel.hints`` is
the kernel's ``amdgpu-hints`` document,
recovered from its code object by thin-lift: every location in it is a byte
offset of the code the prover decodes. ``kernel.verify()`` hands the code
object and the hints to the prover (``prover=``, or ``use_prover``) and reports what it
proved. thin neither imports nor depends on the prover, and the prover trusts
nothing thin says: a hint it cannot check is a failed or refused proof, never
a wrong one.

The prover protocol: ``PROVER CO SYMBOL HINTS OUT --tier TIER`` (PROVER is a
command line), printing one JSON object last on stdout, the verdict.

``python -m thin.verify --prover CMD module:generator [name=value ...] [--tier compiled]``
compiles a generator and prints the verdict.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["HintsRefused", "Verdict", "main", "use_prover", "verify"]

_PROVER: list = [None]
"""The prover's command line when ``prover=`` is not given (``use_prover``)."""

STATUSES = ("certified", "conditional", "checked", "failed", "refused", "unavailable")
"""Certified under the stated contract, a theorem with extra conditions, the
compiled checker (no theorem), failure, refusal, or no prover."""


class HintsRefused(ValueError):
    """thin could not recover a fact its hints need (the instruction and why)."""


@dataclass(frozen=True)
class Verdict:
    """What the prover says of a kernel."""

    status: str
    """One of ``STATUSES``."""
    stage: str = ""
    """Where it stopped (``done`` when certified)."""
    reason: str = ""
    """Why, when not certified."""
    theorem: str | None = None
    """The theorem's name, for certified and conditional proofs."""
    statement: str | None = None
    """What it states: the kernel's ELF code words decode to a program that is
    safe under the preconditions."""
    axioms: tuple = ()
    """The axioms the theorem depends on."""
    preconditions: tuple = ()
    """The preconditions the theorem assumes: the contract and what the prover
    derived (a launch must satisfy them)."""
    claims: tuple = ()
    """Each claim of the hints and its fate."""
    elf: dict = field(default_factory=dict)
    """The code object the theorem is about (its SHA-256, the code's range)."""
    record: dict = field(default_factory=dict)
    """The prover's whole verdict record."""
    additional_conditions: tuple = ()
    """Readable conditions not discharged by the kernel's contract or named ABI premises."""
    abi_conditions: tuple = ()
    """Named launch ABI premises: (name, readable condition) pairs."""

    @property
    def certified(self) -> bool:
        """Whether the checked theorem suffices under the contract and named ABI premises."""
        return self.status == "certified"

    @classmethod
    def of(cls, record: dict) -> Verdict:
        """The verdict of a prover's record."""
        status = record.get("status")
        if status not in STATUSES:
            raise ValueError(f"the prover's verdict has no status of {STATUSES}: {record!r}")
        reason = str(record.get("reason", ""))
        derived = tuple(record.get("derived_pre") or ())
        extra = record.get("additional_conditions")
        audit = record.get("contract_audit")
        audited = isinstance(audit, dict) and bool(audit.get("theorem")) and isinstance(extra, list)
        if status in ("certified", "conditional"):
            if not audited and (derived or "derived_pre" not in record):
                # Older provers can prove safety under a strengthened contract but cannot
                # distinguish its original conditions from extra ones.
                status = "conditional"
                reason = "the prover did not check that the contract implies the derived conditions"
                extra = record.get("derived_pre_readable") or derived
            elif audited and extra:
                status = "conditional"
                reason = reason or "requires additional launch conditions"
        pre = record.get("precondition")
        if pre is None:
            pre = (*tuple(record.get("spec_pre") or ()), *derived)
        return cls(
            status=status,
            stage=str(record.get("stage", "")),
            reason=reason,
            theorem=record.get("theorem"),
            statement=record.get("statement"),
            axioms=tuple(record.get("axioms") or ()),
            preconditions=tuple(pre),
            claims=tuple(record.get("claims") or ()),
            elf=dict(record.get("elf") or {}),
            record={**record, "status": status},
            additional_conditions=tuple(extra or ()),
            abi_conditions=tuple(
                (a[0], a[1])
                for a in record.get("abi_conditions", ()) or ()
                if isinstance(a, (list, tuple))
                and len(a) == 2
                and all(isinstance(s, str) for s in a)
            ),
        )

    def __str__(self) -> str:
        if self.status in ("certified", "conditional"):
            msg = (
                f"{self.status}: {self.theorem}\n  {self.statement}\n"
                f"  axioms {', '.join(self.axioms)}; {len(self.preconditions)} preconditions"
            )
            if self.abi_conditions:
                msg += "\n  launch ABI:" + "".join(
                    f"\n  - {name}: {c}" for name, c in self.abi_conditions
                )
            if self.status == "conditional":
                msg += f"\n  {self.reason}"
                msg += "".join(f"\n  - {c}" for c in self.additional_conditions)
            return msg
        return f"{self.status} ({self.stage}): {self.reason}"


@dataclass(frozen=True)
class _CheckedLaunch:
    plan: str
    names: tuple[str, ...]

    def check(self, bound, address=None, kernarg=None, *, kernarg_address=None):
        import operator
        import struct

        from thin import _native
        from thin.runtime.bound import LaunchError

        def integer(x):
            try:
                return operator.index(x)
            except TypeError:
                return None

        # HIP does not expose the segment's device address through its packed
        # launch call. A launcher with the real address can check it here.
        values = [integer(kernarg_address), *bound.grid]
        logical = {}
        sizes = {}
        for name, arg in bound.kernel.args.items():
            v = bound.args.get(name)
            kind = arg["kind"]
            if kind == "ptr":
                ptr = None if address is None else integer(address(name))
                actual = bound.owned.get(name, v)
                size = integer(getattr(actual, "nbytes", None))
                if size is None and arg["owned"]:
                    size = (
                        len(actual) if isinstance(actual, (bytes, bytearray)) else integer(actual)
                    )
                if size is not None:
                    size += bound.overread.get(name, 0)
                sizes[name] = size
                logical[name] = ptr
                logical[f"size({name})"] = size
                logical[f"size.{name}"] = size  # older launch plans
            elif kind == "f32" and v is not None:
                logical[name] = int.from_bytes(struct.pack("<f", float(v)), "little")
            elif kind == "i32" and (word := integer(v)) is not None:
                logical[name] = word & 0xFFFF_FFFF
            else:
                logical[name] = integer(v)
        values.extend(logical.get(name) for name in self.names[4:])
        try:
            _native.check_proof_launch(self.plan, json.dumps(values), json.dumps(sizes), kernarg)
        except ValueError as e:
            raise LaunchError(f"{bound.kernel.name}: {e}") from None


def checked_launch(bound, verdict: Verdict) -> _CheckedLaunch:
    """A verdict's launch checks, bound to this exact code object and kernel symbol."""
    from hashlib import sha256

    from thin.runtime.bound import LaunchError

    k = bound.kernel
    if (
        not isinstance(verdict, Verdict)
        or verdict.status not in ("certified", "conditional")
        or not verdict.theorem
        or verdict.record.get("symbol") != k.name
        or verdict.elf.get("elf_sha256") != sha256(k.co).hexdigest()
    ):
        raise LaunchError(f"{k.name}: no kernel-tier verdict for this code object and symbol")
    plan = verdict.record.get("launch_check")
    names = plan.get("arguments") if isinstance(plan, dict) else None
    if not isinstance(names, list) or names[:4] != ["ka", "gx", "gy", "gz"]:
        raise LaunchError(f"{k.name}: the verdict has no structured launch checks")
    if (
        plan.get("workgroup_size") != k.manifest.wgsize
        or plan.get("kernarg_bytes") != k.manifest.kernarg_bytes
    ):
        raise LaunchError(f"{k.name}: the proof has a different workgroup size or kernarg layout")
    return _CheckedLaunch(json.dumps(plan), tuple(names))


def hints_of(co: bytes, manifest) -> dict:
    """The hints of a manifest's kernel in its code object.

    HintsRefused when thin-lift cannot recover a fact they need.
    """
    from thin import __version__, _native

    record = manifest.record() if hasattr(manifest, "record") else dict(manifest)
    try:
        return json.loads(_native.lift_hints(co, json.dumps(record), __version__))
    except ValueError as e:
        raise HintsRefused(f"{record.get('symbol')}: {e}") from None


def use_prover(prover):
    """Sets the prover verify calls when given none; returns the previous one.

    A command line: a string or a list, or None (no prover).
    """
    before = _PROVER[0]
    _PROVER[0] = prover
    return before


def prover_command(prover=None) -> list[str] | None:
    """The prover's command line: ``prover`` (a string or a list) or the one ``use_prover`` set."""
    given = prover if prover is not None else _PROVER[0]
    if given is None:
        return None
    if isinstance(given, str):
        return shlex.split(given) or None
    return list(given) or None


def verify(kernel, *, prover=None, tier="kernel", timeout=None, keep=None, hints=None) -> Verdict:
    """The prover's verdict on a Kernel: its code object and its hints.

    ``tier``: ``"kernel"`` for a kernel-checked theorem, ``"compiled"`` for the
    prover's checker run compiled (faster, no theorem). ``keep``: a directory
    for the prover's files (default: a temporary one). ``hints``: the document
    to give (default ``kernel.hints``; a Bound's carry its extents).
    """
    if tier not in ("kernel", "compiled"):
        raise ValueError(f"tier {tier!r}: 'kernel' or 'compiled'")
    cmd = prover_command(prover)
    if cmd is None:
        return Verdict("unavailable", "prover", "no prover: pass prover= or call use_prover")
    try:
        hints = kernel.hints if hints is None else hints
    except HintsRefused as e:
        return Verdict("refused", "hints", str(e))
    with tempfile.TemporaryDirectory(prefix="thin-verify-") as tmp:
        d = Path(keep) if keep is not None else Path(tmp)
        d.mkdir(parents=True, exist_ok=True)
        co, hp = d / f"{kernel.name}.co", d / f"{kernel.name}.hints.json"
        co.write_bytes(kernel.co)
        hp.write_text(json.dumps(hints, indent=1))
        call = [*cmd, str(co), kernel.name, str(hp), str(d / "proof"), "--tier", tier]
        try:
            p = subprocess.run(call, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as e:
            return Verdict("unavailable", "prover", f"{cmd[0]}: {e.strerror}")
        except subprocess.TimeoutExpired:
            return Verdict("failed", "prover", f"no verdict within {timeout} s")
    line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith("{")), None)
    if line is None:
        tail = (p.stderr or p.stdout)[-400:]
        return Verdict("failed", "prover", f"no verdict (exit {p.returncode}): {tail}")
    return Verdict.of(json.loads(line))


def _param(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main(argv=None) -> int:
    """``python -m thin.verify --prover CMD module:gen [name=value ...] [--tier compiled]``."""
    import importlib

    import thin

    args = list(sys.argv[1:] if argv is None else argv)
    tier = "kernel"
    if "--tier" in args:
        k = args.index("--tier")
        tier = args[k + 1]
        del args[k : k + 2]
    prover = None
    if "--prover" in args:
        k = args.index("--prover")
        prover = args[k + 1]
        del args[k : k + 2]
    if not args or ":" not in args[0]:
        print(main.__doc__, file=sys.stderr)
        return 2
    mod, _, name = args[0].partition(":")
    generator = getattr(importlib.import_module(mod), name)
    params = dict(a.split("=", 1) for a in args[1:])
    kernel = thin.compile(generator, **{k: _param(v) for k, v in params.items()})
    v = kernel.verify(prover=prover, tier=tier)
    print(v)
    return 0 if v.status in ("certified", "checked") else 1


if __name__ == "__main__":
    sys.exit(main())

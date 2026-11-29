"""Proving a kernel safe: its hints, the prover and the verdict.

thin is one producer of hints for a machine-code prover. ``Kernel.hints`` is
the kernel's ``amdgpu-hints`` document (the format amdgpu-proofs reads),
recovered from its code object by thin-lift: every location in it is a byte
offset of the code the prover decodes. ``kernel.verify()`` hands the code
object and the hints to the prover ``THIN_PROVER`` names and reports what it
proved. thin neither imports nor depends on the prover, and the prover trusts
nothing thin says: a hint it cannot check is a failed or refused proof, never
a wrong one.

The prover protocol: ``$THIN_PROVER CO SYMBOL HINTS OUT --tier TIER`` (the
variable is a command line), printing one JSON object last on stdout, the
verdict (amdgpu-proofs ``scripts/runner/prove_hints.py``).

``python -m thin.verify module:generator [name=value ...] [--tier compiled]``
compiles a generator and prints the verdict.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["PROVER", "HintsRefused", "Verdict", "main", "verify"]

PROVER = "THIN_PROVER"
"""The environment variable naming the prover's command line."""

STATUSES = ("certified", "checked", "failed", "refused", "unavailable")
"""A verdict's status: a kernel-checked theorem, the checker run compiled (no
theorem), a proof that did not go through, a fact the prover will not take,
or no prover."""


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
    """The theorem's name, when certified."""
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

    @property
    def certified(self) -> bool:
        """Whether a kernel-checked theorem says the kernel is safe."""
        return self.status == "certified"

    @classmethod
    def of(cls, record: dict) -> Verdict:
        """The verdict of a prover's record."""
        status = record.get("status")
        if status not in STATUSES:
            raise ValueError(f"the prover's verdict has no status of {STATUSES}: {record!r}")
        return cls(
            status,
            str(record.get("stage", "")),
            str(record.get("reason", "")),
            record.get("theorem"),
            record.get("statement"),
            tuple(record.get("axioms") or ()),
            tuple(record.get("derived_pre") or ()),
            tuple(record.get("claims") or ()),
            dict(record.get("elf") or {}),
            dict(record),
        )

    def __str__(self) -> str:
        if self.certified:
            return (
                f"certified: {self.theorem}\n  {self.statement}\n"
                f"  axioms {', '.join(self.axioms)}; {len(self.preconditions)} preconditions"
            )
        return f"{self.status} ({self.stage}): {self.reason}"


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


def prover_command(prover=None) -> list[str] | None:
    """The prover's command line: ``prover`` (a string or a list) or ``$THIN_PROVER``."""
    given = prover if prover is not None else os.environ.get(PROVER, "")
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
        return Verdict("unavailable", "prover", f"no prover: set {PROVER} to its command line")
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
    """``python -m thin.verify module:generator [name=value ...] [--tier compiled]``."""
    import importlib

    import thin

    args = list(sys.argv[1:] if argv is None else argv)
    tier = "kernel"
    if "--tier" in args:
        k = args.index("--tier")
        tier = args[k + 1]
        del args[k : k + 2]
    if not args or ":" not in args[0]:
        print(main.__doc__, file=sys.stderr)
        return 2
    mod, _, name = args[0].partition(":")
    generator = getattr(importlib.import_module(mod), name)
    params = dict(a.split("=", 1) for a in args[1:])
    kernel = thin.compile(generator, **{k: _param(v) for k, v in params.items()})
    v = kernel.verify(tier=tier)
    print(v)
    return 0 if v.status in ("certified", "checked") else 1


if __name__ == "__main__":
    sys.exit(main())

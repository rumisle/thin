"""The GEMM family's assembly-identity check: a pytest plugin.

Every kernel a test compiles (through ``thin.compile``) is reduced to a digest of what runs: the
code object's ``.text`` and ``.rodata`` (the kernel descriptor) and the kernarg layout. A
restructuring of examples/gfx1201/gemm must leave every test's digests as they were:

    pytest tests/test_gemm_family.py -p tests.gemm_asm --gemm-asm-record ~/.cache/gemm-asm/base
    ... change the code ...
    pytest tests/test_gemm_family.py -p tests.gemm_asm --gemm-asm-check ~/.cache/gemm-asm/base

A record is a directory: ``digests.json`` ({test id: sorted digests}) and one normalized ``.s`` per
digest (comments, the symbol and the manifest dropped), so that a mismatch can be read as a diff
(the check writes the new ones beside, ``<digest>.new.s``). The check fails on a test whose
digests differ; tests only in one of the two runs are listed (removed or added tests).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct

import pytest

_RECORD: dict[str, list] = {}
_ASM: dict[str, str] = {}
_CURRENT = [None]


def pytest_addoption(parser):
    g = parser.getgroup("gemm-asm")
    g.addoption("--gemm-asm-record", default=None, help="write the kernels' digests to this dir")
    g.addoption("--gemm-asm-check", default=None, help="compare the kernels' digests to this dir")


def _sections(co: bytes) -> dict:
    """An ELF64's sections by name: their bytes."""
    shoff = struct.unpack_from("<Q", co, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", co, 0x3A)
    heads = [struct.unpack_from("<IIQQQQIIQQ", co, shoff + i * shentsize) for i in range(shnum)]
    strtab = heads[shstrndx]
    names = co[strtab[4] : strtab[4] + strtab[5]]
    out = {}
    for h in heads:
        name = names[h[0] : names.index(b"\0", h[0])].decode()
        out[name] = co[h[4] : h[4] + h[5]] if h[1] != 8 else b""  # (SHT_NOBITS: none)
    return out


def digest(kernel) -> str:
    """What runs: .text, .rodata and the kernarg layout."""
    sec = _sections(kernel.co)
    layout = sorted(
        (r["name"], r.get("offset"), r.get("size"), r.get("kind")) for r in kernel.args.values()
    )
    h = hashlib.sha256()
    h.update(sec.get(".text", b""))
    h.update(sec.get(".rodata", b""))
    h.update(json.dumps(layout, default=str).encode())
    return h.hexdigest()[:20]


def normalized(kernel) -> str:
    """The .s without comments, the symbol's name or the manifest: a readable diff."""
    out = []
    for line in kernel.asm.splitlines():
        s = line.split("//")[0].rstrip()
        if not s.strip() or s.lstrip().startswith(";"):
            continue
        out.append(s.replace(kernel.name, "KERNEL"))
    return "\n".join(out) + "\n"


def pytest_configure(config):
    if not (config.getoption("--gemm-asm-record") or config.getoption("--gemm-asm-check")):
        return
    import thin
    import thin.runtime as rt

    inner = rt.compile

    def compile(generator, **params):
        k = inner(generator, **params)
        if _CURRENT[0] is not None:
            d = digest(k)
            _RECORD.setdefault(_CURRENT[0], []).append(d)
            _ASM.setdefault(d, normalized(k))
        return k

    rt.compile = compile
    thin.compile = compile


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    _CURRENT[0] = item.nodeid
    yield
    _CURRENT[0] = None


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    rec, chk = config.getoption("--gemm-asm-record"), config.getoption("--gemm-asm-check")
    if not (rec or chk):
        return
    got = {t: sorted(ds) for t, ds in _RECORD.items()}
    if rec:
        root = os.path.expanduser(rec)
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "digests.json"), "w") as f:
            json.dump(got, f, indent=0, sort_keys=True)
        for d, text in _ASM.items():
            with open(os.path.join(root, f"{d}.s"), "w") as f:
                f.write(text)
        n = len({d for ds in got.values() for d in ds})
        print(f"\ngemm-asm: recorded {n} kernels of {len(got)} tests in {root}")
        return
    root = os.path.expanduser(chk)
    with open(os.path.join(root, "digests.json")) as f:
        want = json.load(f)
    bad = [t for t in got if t in want and got[t] != want[t]]
    for t in bad:
        for d in set(got[t]) - set(want[t]):
            with open(os.path.join(root, f"{d}.new.s"), "w") as f:
                f.write(_ASM[d])
    gone = sorted(set(want) - set(got))
    new = sorted(set(got) - set(want))
    same = sum(1 for t in got if t in want and got[t] == want[t])
    kernels = len({d for t in got if t in want for d in got[t]})
    lines = [f"\ngemm-asm: {same} tests ({kernels} kernels) identical"]
    if gone:
        lines.append(f"gemm-asm: {len(gone)} tests of the record not run: " + ", ".join(gone[:8]))
    if new:
        lines.append(f"gemm-asm: {len(new)} tests not in the record: " + ", ".join(new[:8]))
    for t in bad:
        lines.append(
            f"gemm-asm: DIFFERENT {t}: {sorted(set(want[t]) - set(got[t]))} -> "
            f"{sorted(set(got[t]) - set(want[t]))}"
        )
    print("\n".join(lines))
    if bad:
        session.exitstatus = 1

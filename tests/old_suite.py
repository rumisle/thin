"""The old repository's own tests on this core: the kernels and all that runs them.

    uv run tests/old_suite.py [arguments of pytest]

Run whole, or by ``-k``. What is not about kernels is not run, and what this core does on
purpose otherwise is skipped, with why.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import old
import pytest

RUN = """
    test_gemm_family test_gemm_bf16 test_gemm_bf16_gfx950 test_gemm_api test_mk
    test_lib test_lib_emulated test_decode_transforms test_peel test_wmma_model
    test_dsl_emulated test_gfx942 test_gfx950 test_partial_writes test_closing_endpgm
    test_entry_moves test_load_invariant test_inst_prefetch test_occupancy
    test_runtime test_runtime_unit test_store_inputs test_emulated_codeobject
    test_opspec test_opspec_unit test_profile test_verify metron
""".split()

SKIP: dict[str, str] = {}
"""Tests that ask what this core does not have or does otherwise, by what their ids match."""


def pytest_configure() -> None:
    """Puts the old thin on this core before its tests are imported."""
    old.install()


def pytest_collection_modifyitems(items) -> None:
    """Marks what is skipped."""
    for item in items:
        why = next((why for ids, why in SKIP.items() if re.search(ids, item.nodeid)), None)
        if why:
            item.add_marker(pytest.mark.skip(reason=why))


def main() -> int:
    """Runs pytest where the old tests are."""
    paths = [old.ROOT / "python/metron/src", Path(__file__).resolve().parent]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, paths)),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    files = [f"tests/{f}" if (old.ROOT / "tests" / f).is_dir() else f"tests/{f}.py" for f in RUN]
    plain = ["-q", "-p", "old_suite", "-p", "no:cacheprovider"]
    command = [sys.executable, "-m", "pytest", *plain, *files, *sys.argv[1:]]
    return subprocess.call(command, cwd=old.ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())

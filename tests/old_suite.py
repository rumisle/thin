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
    test_gemm_bf16 test_gemm_bf16_gfx950 test_gemm_api
    test_decode_transforms test_peel test_wmma_model
    test_dsl_emulated test_gfx942 test_gfx950 test_partial_writes test_closing_endpgm
    test_entry_moves test_load_invariant test_inst_prefetch test_occupancy
    test_runtime test_runtime_unit test_store_inputs test_emulated_codeobject
    test_opspec test_opspec_unit test_verify metron
""".split()

OLD_RECORD = "reads the old core's record of a kernel, or its passes"
OLD_FACTS = "asks the old thin.target for forms and flags"
BYTES = "compares whole files with the old core's"
WORDS = "matches the words or the spelling of the old core, or where it refuses"
CHILD = "imports thin in a process of its own, which this bridge is not in"
BUILDER = "says matrix instructions by methods that the Builder has no more"
LIBRARY = "uses the old library, or asks a launch what nothing asks any more"
EMULATOR = "asks the old emulator for what ours has no such thing as"

SKIP = {
    "test_lib.py::test_gfx1201|test_entry_moves|test_load_hold|without_the_load_hold": OLD_RECORD,
    "test_inst_prefetch.*(clause|launch_prefetch|code_ends)|output_option_flipped": OLD_RECORD,
    "target_facts|target_matrix_form|cdna[34]_.*hazards|mfma_scale_transpose": OLD_FACTS,
    r"test_kernel\[.*(vadd|needs)\[|rebuilds_the_kept_kernels|counts_by_class": BYTES,
    "still_dead|u64_constant_out|encoding_moves|sign_of_zero|peeled_loop_compiles": WORDS,
    "vadd_wave64|test_occupancy|prefetches_are_placed|vgprs_is_the_builders_file": WORDS,
    "public_language|high_level_mfma|mfma_validation|a_preload_kernel_runs": WORDS,
    "lds_dma_multiwave|wave_dependent_exit_before": WORDS,
    "thin_store|evict|processes|killed_holder|another_process|busy_folder|helpers_edit": CHILD,
    "poisoned_scratch|stale_read_the_flight|staged_copy_takes|past_what_the_chip": EMULATOR,
    "manifest_that_disagrees|overlapping_manifest|listing_(of|line)": EMULATOR,
    "vadd_with_laps|atomics_and_xwg_gens|same_grid": LIBRARY,
    "pass_aware_mfma_hazards|gfx942_hw_suite_compiles": BUILDER,
    "bank_|under_slow|gfx950_hw_suite|inputs_are_staged|refused_its_ipc": EMULATOR,
    "loads?_no|loads_only|root_exposes|reads?_nothing|reads_metadata": CHILD,
}
"""Tests that ask what this core does not have or does otherwise, by what their ids match."""


OLD_EMULATOR = old.emulator()


def pytest_configure() -> None:
    """Puts the old thin on this core before its tests are imported."""
    old.install()
    OLD_EMULATOR.__enter__()


def pytest_collection_modifyitems(items) -> None:
    """Marks what is skipped."""
    for item in items:
        why = next((why for ids, why in SKIP.items() if re.search(ids, item.nodeid)), None)
        if why:
            item.add_marker(pytest.mark.skip(reason=why))


def main() -> int:
    """Runs pytest where the old tests are."""
    paths = [old.ROOT / "python/metron/src", Path(__file__).resolve().parent]
    paths += [p for p in [os.environ.get("PYTHONPATH")] if p]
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

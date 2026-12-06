#!/usr/bin/env bash
# The GEMM family's gate: the emulator suite and the assembly-identity check (tests/gemm_asm.py).
#   tools/gemm_check.sh record [DIR]   record every test's kernel digests (default ~/.cache/gemm-asm/base)
#   tools/gemm_check.sh [DIR]          run the suite and compare against the record
# Exits 0 when every test passed and no test's kernels changed (the session's RSS budget line,
# which conftest also turns into a failing exit status, is reported but not gated here).
set -uo pipefail
cd "$(dirname "$0")/.."
mode=--gemm-asm-check
if [[ "${1:-}" == record ]]; then mode=--gemm-asm-record; shift; fi
dir="${1:-$HOME/.cache/gemm-asm/base}"
log=$(mktemp)
PYTHONPATH=. uv run pytest tests/test_gemm_family.py -q -p no:cacheprovider -p tests.gemm_asm \
    "$mode" "$dir" 2>&1 | tee "$log" | grep -E "gemm-asm|passed|failed|error|OVER BUDGET"
status=0
grep -qE "^[0-9]+ passed" "$log" && ! grep -qE "[0-9]+ (failed|error)" "$log" || status=1
grep -q "gemm-asm: DIFFERENT" "$log" && status=1
[[ $status == 0 ]] || echo "gate FAILED (full log: $log)"
exit $status

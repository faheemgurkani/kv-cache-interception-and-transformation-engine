#!/usr/bin/env bash
# Launch RocketKV Modal sweep (3 configs × 3 context lengths = 9 jobs).
# Legacy (2026-07/09, pre-audit Phase-5 era; kept for learning): not part of the R13 workflow,
# which uses modal_app/sweep.py with the c2_grid preset (docs/reproducibility/REPRODUCIBILITY.md §11).
set -euo pipefail
"$(dirname "$0")/../.venv/bin/python" "$(dirname "$0")/modal_assert_profile.py" || exit 1
cd "$(dirname "$0")/.."

PRESET=rocketkv \
OUTPUT="${OUTPUT:-olmo2_phase5_rocketkv}" \
CONTEXT_LENGTHS="${CONTEXT_LENGTHS:-128,256,512}" \
LABELS="${LABELS:-}" \
NO_RESUME="${NO_RESUME:-1}" \
bash scripts/modal_run_sweep.sh

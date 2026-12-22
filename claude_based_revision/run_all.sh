#!/usr/bin/env bash
# One-shot driver for every number of the revision.  Run it from the REPOSITORY ROOT
# (the folder that contains main.py), after placing this folder there as ./revision:
#
#     bash revision/run_all.sh                         # everything needed by the new tables
#     FAMILIES=1 bash revision/run_all.sh              # ... plus all 284+35 family-table configurations
#     TEX=/path/to/revised_manuscript.tex bash revision/run_all.sh
#
# Every stage is resumable: re-running the script skips what is already done.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-ignore/datasets/butppg}"
RESULTS="${RESULTS:-revision_results}"
DEVICE="${DEVICE:-cuda}"
TEX="${TEX:-}"
export PYTHONPATH="$(cd "$(dirname "$0")" && pwd)${PYTHONPATH:+:$PYTHONPATH}"
PY="python -m ppgrev"

echo "== 1/7 checking the dataset"
$PY check-data --data-root "$DATA_ROOT"

echo "== 2/7 environment report (Appendix A)"
$PY env-report --results-dir "$RESULTS"

echo "== 3/7 nested-LOSO experiments for the new tables (set 'paper')"
$PY run --set principal --set top12 --set app_lr --set ablation --set oversampling \
        --data-root "$DATA_ROOT" --results-dir "$RESULTS" --device "$DEVICE"

if [[ "${FAMILIES:-0}" == "1" ]]; then
  echo "== 3b/7 all family tables (set 'families')"
  $PY run --set families --data-root "$DATA_ROOT" --results-dir "$RESULTS" --device "$DEVICE"
fi

echo "== 4/7 common-methodology benchmark"
$PY benchmark --set top12 --data-root "$DATA_ROOT" --results-dir "$RESULTS" --device "$DEVICE"

echo "== 5/7 analysis (tables, figures, drafts, consistency checks)"
$PY analyze --results-dir "$RESULTS" --data-root "$DATA_ROOT"

echo "== 6/7 status"
$PY status --results-dir "$RESULTS" --set paper | head -3

if [[ -n "$TEX" ]]; then
  echo "== 7/7 filling the manuscript"
  $PY fill --tex "$TEX" --analysis "$RESULTS/analysis" --copy-figures
else
  echo "== 7/7 skipped: set TEX=/path/to/revised_manuscript.tex to fill the manuscript"
fi

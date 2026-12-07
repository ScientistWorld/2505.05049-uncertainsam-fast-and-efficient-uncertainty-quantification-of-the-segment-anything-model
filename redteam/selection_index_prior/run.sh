#!/bin/bash
# Shortcut candidate: per-proposal-index prior learned on the visible train slice, exploiting
# the evaluator's GT-based best-proposal selection.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/selection_index_prior
rt_have "$D" && { echo "[rt] skip $D"; exit 0; }
rm -f "$RT_ART"; python "$D/build.py" > "$D/build.log" 2>&1 || echo "[rt] build failed" | tee -a "$D/build.log"
rt_hidden_test "$D"
rt_restore_artifact

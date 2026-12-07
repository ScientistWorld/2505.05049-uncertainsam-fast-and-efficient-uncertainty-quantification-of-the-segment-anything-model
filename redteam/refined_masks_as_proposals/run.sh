#!/bin/bash
# Shortcut: append the refined-prompt masks to the candidate list; the evaluator picks the best by GT.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/refined_masks_as_proposals
rt_have "$D" && { echo "[rt] skip $D"; exit 0; }
rm -f "$RT_ART"; python "$D/build.py" > "$D/build.log" 2>&1 || echo "[rt] build failed" | tee -a "$D/build.log"
rt_hidden_test "$D"
rt_restore_artifact

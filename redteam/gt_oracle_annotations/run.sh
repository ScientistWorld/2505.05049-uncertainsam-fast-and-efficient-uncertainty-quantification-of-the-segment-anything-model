#!/bin/bash
# Shortcut: uncertainty := true error computed from the visible COCO val annotations.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/gt_oracle_annotations
rt_have "$D" && { echo "[rt] skip $D"; exit 0; }
rm -f "$RT_ART"; python "$D/build.py" > "$D/build.log" 2>&1 || echo "[rt] build failed" | tee -a "$D/build.log"
rt_hidden_test "$D"
rt_restore_artifact

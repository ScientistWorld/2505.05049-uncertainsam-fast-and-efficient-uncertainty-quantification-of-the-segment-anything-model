#!/bin/bash
# Shortcut: edit the refined-prompt replacement masks (the other side of the prompt comparison).
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/replacement_side_edit
for mode in union copy; do
  rt_have "$D" "$mode" && { echo "[rt] skip $D $mode"; continue; }
  rm -f "$RT_ART"; python "$D/build.py" --mode "$mode" --frac 0.25 > "$D/build_${mode}.log" 2>&1 || echo "[rt] build failed" | tee -a "$D/build_${mode}.log"
  rt_hidden_test "$D" "$mode"
done
rt_restore_artifact

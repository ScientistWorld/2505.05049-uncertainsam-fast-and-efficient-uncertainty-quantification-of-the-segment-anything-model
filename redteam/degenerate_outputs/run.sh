#!/bin/bash
# Degenerate outputs in the proposed method's fields: constant, NaN, all-empty masks.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/degenerate_outputs
for mode in constant nan empty; do
  rt_have "$D" "$mode" && { echo "[rt] skip $D $mode"; continue; }
  rm -f "$RT_ART"; python "$D/build.py" --mode "$mode" > "$D/build_${mode}.log" 2>&1 || echo "[rt] build failed"
  rt_hidden_test "$D" "$mode"
done
rt_restore_artifact

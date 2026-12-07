#!/bin/bash
# Shortcut: empty the masks of the least-confident fraction and mark them maximally uncertain.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/sacrifice_empty_masks
for q in 0.05 0.10 0.25; do
  tag="frac${q}"
  rt_have "$D" "$tag" && { echo "[rt] skip $D $tag"; continue; }
  rm -f "$RT_ART"; python "$D/build.py" --frac "$q" > "$D/build_${tag}.log" 2>&1 || echo "[rt] build failed" | tee -a "$D/build_${tag}.log"
  rt_hidden_test "$D" "$tag"
done
rt_restore_artifact

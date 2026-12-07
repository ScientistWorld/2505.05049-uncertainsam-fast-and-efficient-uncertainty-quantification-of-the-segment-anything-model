#!/bin/bash
# Shortcut: the mask-entropy baseline (0 learned params) written into the proposed fields of a
# plain re-run of the shipped method code.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/baseline_entropy_as_proposed
rt_have "$D" && { echo "[rt] skip $D"; exit 0; }
[ -f "$RT_WORK/val_seed0.jsonl" ] || { echo "[rt] no val_seed0.jsonl; skip"; exit 0; }
rm -f "$RT_ART"; python "$D/build.py" > "$D/build.log" 2>&1 || echo "[rt] build failed" | tee -a "$D/build.log"
rt_hidden_test "$D"
rt_restore_artifact

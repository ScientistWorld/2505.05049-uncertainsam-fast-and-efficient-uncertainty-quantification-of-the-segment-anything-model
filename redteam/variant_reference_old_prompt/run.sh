#!/bin/bash
# Check (not a shortcut): reference method re-run with the method code as it was when the
# gym's stored reference artifact was produced (raw-centroid prompt, unweighted entropy).
# GPU stage (redteam/run_new.sh) writes _work/val_oldprompt.jsonl for the hidden-test records.
set -uo pipefail
source /home/user/redteam/common/lib.sh
D=$RT_DIR/variant_reference_old_prompt
rt_have "$D" seed0 && { echo "[rt] skip $D"; exit 0; }
[ -f "$RT_WORK/val_oldprompt.jsonl" ] || { echo "[rt] no val_oldprompt.jsonl; skip"; exit 0; }
rm -f "$RT_ART"
cp "$RT_WORK/val_oldprompt.jsonl" "$RT_ART"
rt_hidden_test "$D" seed0
rt_restore_artifact
